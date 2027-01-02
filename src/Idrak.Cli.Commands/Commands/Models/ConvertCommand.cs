// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Generation;
using Idrak.Cli.Shared;
using Idrak.Diagnostics;
using Idrak.Models;

namespace Idrak.Cli.Commands;

/// <summary>
/// <c>idrak convert IN OUT</c>: writes a model read from a GGUF file or a Hugging Face folder as a Hugging Face folder
/// (safetensors in bf16, f16 or f32), e.g. to use a GGUF model with other tools or to change a folder's element type.
/// </summary>
internal sealed class ConvertCommand : Command
{
    public override string Name => "convert";

    public override string Summary => "Convert between GGUF and Hugging Face folders (safetensors bf16, f16, f32)";

    public override string Usage => """
        IN OUT [--type bf16|f16|f32|TYPE|RULES] [-f] [--dry-run]

        Arguments:
          IN   a .gguf file, a model folder, a cached Hugging Face id or an alias
          OUT  a folder: the model in the Hugging Face layout (model.safetensors, config, tokenizer, template)

        Options:
          -o, --out DIR  OUT as an option
              --type T   the element type of the written weights (default bf16): any registered type with an
                         encoder (float8_e4m3, int8, a plug-in's), or the one IN stores its matrices in (q8_0,
                         q4_k), whose bytes are copied unchanged; one other than bf16, f16 and f32 holds the
                         matrices, and norms, biases and matrices of another width stay float32
                         or a type for each part, as rules separated by ; (the last that matches decides):
                         "*=q8_0; experts=q4_k; *.norm.*=f32", by role (experts, attention, mlp, embed, head)
                         or by the tensor's name in the checkpoint, or the name of a registered type policy.
                         What no rule names is copied unchanged, stacked experts and tables read by rows are
                         converted too, and the model's family need not be registered
          -f, --force    write into a folder that is not empty
              --dry-run  say what would be written

        The weights are read, converted and written a piece at a time (IDRAK_WEIGHT_PIECE_MB), so a model of any size
        converts in little memory.

        Examples:
          idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b
          idrak convert Qwen/Qwen3-0.6B -o ./qwen-f32 --type f32
          idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b-q8 --type q8_0
          idrak convert big-moe ./big-moe-small --type "*=q8_0; experts=q3_k"

        Gaps: writing GGUF files (the library reads GGUF but has no writer) and language models as .ikm packages (a
        package holds a network built from a builder description; a pretrained decoder is not loaded from one yet).
        """;

    public override IReadOnlyCollection<string> ValueOptions => ["--out", "--type"];

    public override IReadOnlyCollection<string> Flags => ["--force", "--dry-run"];

    public override IReadOnlyDictionary<string, string> ShortForms => new Dictionary<string, string> { ["-o"] = "--out", ["-f"] = "--force" };

    public override IEnumerable<CommandOutput> Outputs(CommandContext context) =>
        (context.Option("--out") ?? context.Positional.ElementAtOrDefault(1)) is { } output ? [new CommandOutput("--out", output, OutputKind.Folder)] : [];

    public override int Run(CommandContext context)
    {
        string input = context.Argument(0, "IN (a .gguf file or a model folder)");
        string output = context.Option("--out") ?? (context.Positional.Count > 1 ? context.Positional[1] : throw new UsageException("Missing OUT (the folder to write)."));
        if (output.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("Writing GGUF files is not supported yet (the library reads GGUF but has no writer); convert to a folder instead.");
        }

        if (output.EndsWith(".ikm", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("Writing a language model as an .ikm package is not supported yet (packages hold builder-described networks); convert to a folder instead.");
        }

        if (context.Option("--type") is { } rules && (rules.Contains('=', StringComparison.Ordinal) || TypePolicies.Names.Contains(rules.Trim(), StringComparer.OrdinalIgnoreCase)))
        {
            return ByParts(context, input, output, rules);
        }

        var type = ModelWork.Type(context);
        ModelWork.CheckOutput(context, output);
        var local = ModelCache.Locate(context, input);
        string from = local.File is null ? "Hugging Face folder" : "GGUF file";
        if (Terminal.DryRun(context))
        {
            context.Write($"Would read {input} ({from}) and write it to {output} as a Hugging Face folder ({ModelWork.NameOf(type)}).");
            context.WriteJson(new JsonObject { ["in"] = input, ["from"] = local.File is null ? "huggingface" : "gguf", ["out"] = output, ["type"] = ModelWork.NameOf(type), ["dryRun"] = true });
            return ExitCodes.Ok;
        }

        var clock = System.Diagnostics.Stopwatch.StartNew();
        IReadOnlyList<string> widened;
        using (var model = ModelWork.LoadToSave(context, local.Folder, null, out _))
        {
            widened = ModelWork.SaveHuggingFace(context, model, output, type);
        }

        long bytes = ModelCache.FolderBytes(output);
        context.Write(string.Create(CultureInfo.InvariantCulture, $"Converted {input} ({from}) to {output}: {Units.Bytes(bytes)}, {ModelWork.NameOf(type)}, in {clock.Elapsed.TotalSeconds:F1} s."));
        context.WriteJson(new JsonObject
        {
            ["in"] = input,
            ["from"] = local.File is null ? "huggingface" : "gguf",
            ["out"] = output,
            ["type"] = ModelWork.NameOf(type),
            ["bytes"] = bytes,
            ["notes"] = new JsonArray([.. widened.Select(n => (JsonNode?)JsonValue.Create(n))]),
            ["files"] = new JsonArray([.. Directory.GetFiles(output).Select(Path.GetFileName).Order(StringComparer.Ordinal).Select(f => (JsonNode?)JsonValue.Create(f))]),
        });
        return ExitCodes.Ok;
    }

    // Each part in the type its rule gives, tensor by tensor from the files themselves (CheckpointConversion).
    private static int ByParts(CommandContext context, string input, string output, string rules)
    {
        ITypePolicy types;
        try
        {
            types = TypePolicies.Get(rules, "--type");
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException)
        {
            throw new UsageException(e.Message);
        }

        ModelWork.CheckOutput(context, output);
        var local = ModelCache.Locate(context, input);
        if (Terminal.DryRun(context))
        {
            context.Write($"Would read {input} and write it to {output} as a Hugging Face folder, its parts in: {rules}.");
            context.WriteJson(new JsonObject { ["in"] = input, ["out"] = output, ["type"] = rules, ["dryRun"] = true });
            return ExitCodes.Ok;
        }

        var clock = System.Diagnostics.Stopwatch.StartNew();
        ProgressLine? progress = null;
        IReadOnlyList<ConvertedTensor> tensors;
        try
        {
            tensors = CheckpointConversion.Convert(local.Folder, output, types, (_, done, all) =>
            {
                progress ??= new ProgressLine(context, $"convert {input}", all, ProgressUnit.Bytes);
                progress.Report(done);
            });
        }
        finally
        {
            progress?.Dispose();
        }

        long bytes = ModelCache.FolderBytes(output);
        foreach (var part in tensors.GroupBy(t => (From: t.From?.Name, To: t.To.Name)).OrderByDescending(g => g.Sum(Bytes)))
        {
            context.Write(string.Create(CultureInfo.InvariantCulture,
                $"  {part.Count()} tensors {(part.Key.From is null || part.Key.From == part.Key.To ? $"kept in {part.Key.To}" : $"{part.Key.From} to {part.Key.To}")}: {Units.Bytes(part.Sum(Bytes))}"));
        }

        foreach (var kept in tensors.Where(t => t.Asked is not null && !ReferenceEquals(t.Asked, t.To)).GroupBy(t => (t.Asked!.Name, To: t.To.Name)))
        {
            context.Write($"  {kept.Count()} tensors have a shape {kept.Key.Name} does not hold and stay in {kept.Key.To} ({string.Join(", ", kept.Take(3).Select(t => t.Name))}{(kept.Count() > 3 ? ", ..." : "")}).");
        }

        context.Write(string.Create(CultureInfo.InvariantCulture, $"Converted {input} to {output}: {Units.Bytes(bytes)}, in {clock.Elapsed.TotalSeconds:F1} s."));
        context.WriteJson(new JsonObject
        {
            ["in"] = input,
            ["out"] = output,
            ["type"] = rules,
            ["bytes"] = bytes,
            ["tensors"] = new JsonArray([.. tensors.Select(t => (JsonNode?)new JsonObject { ["name"] = t.Name, ["from"] = t.From?.Name, ["to"] = t.To.Name, ["asked"] = t.Asked?.Name })]),
        });
        return ExitCodes.Ok;

        static long Bytes(ConvertedTensor tensor) => tensor.To.ByteCount(tensor.Shape.Aggregate(1L, (a, b) => a * b));
    }
}
