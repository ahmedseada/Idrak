// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands;

/// <summary>
/// <c>idrak convert IN OUT</c>: writes a model read from a GGUF file or a Hugging Face folder as a Hugging Face folder,
/// e.g. to use a GGUF model with other tools; or a GGUF file as another GGUF file with its weights written as another type
/// (<c>-w TYPE</c>: PretrainedModel.ConvertGguf).
/// </summary>
internal sealed class ConvertCommand : Command
{
    public override string Name => "convert";

    public override string Summary => "Convert between GGUF and Hugging Face folders";

    public override string Usage => """
        IN OUT [-f] [--float32] [--dry-run]
               IN OUT.gguf -w TYPE [-f] [--dry-run]

        Arguments:
          IN   a .gguf file, a model folder, a cached Hugging Face id or an alias
          OUT  a folder: the model in the Hugging Face layout (model.safetensors, config, tokenizer, template);
               or a .gguf file (IN a .gguf file, with -w): IN with every projection's weight and the token table
               written as TYPE, as a load with -w writes them (the same bytes), the rest and the metadata as IN holds them

        Options:
          -o, --out DIR      OUT as an option
          -w, --weights TYPE the type a .gguf OUT's weights are written as (a built-in type's name: q2_k, q3_k, q4_k,
                             q8_0, ...); below 4 bits a value, each group of matrices as a plan measured on the model
                             gives it within the roles mix's bytes (IDRAK_WEIGHT_MIX: measured by default, roles or
                             pure), the same plan a load with -w takes
          -f, --force        write into a folder that is not empty, or over a .gguf file that exists
              --float32      write every weight as float32 (default: each in the type the model stores it in; a type
                             safetensors does not hold, such as a GGUF file's q8_0 or q4_k blocks, needs it)
              --dry-run      say what would be written

        Examples:
          idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b
          idrak convert ./qwen3-30b-a3b-q4_k_m.gguf ./qwen3-30b-a3b-q2_k.gguf -w q2_k

        A load with -w keeps its converted copy in the cache by itself (IDRAK_CONVERTED_CACHE_MB) and reads it next
        time; convert writes one where you name it. The measured plan is made once a source and type, on the default
        device, from the calibration text the library ships (weight-calibration.en.txt; IDRAK_WEIGHT_PROBE_TEXT for
        another), and kept in the cache folder's weight-plans: convert measures every group, with its progress shown
        (IDRAK_WEIGHT_PROBE_SECONDS bounds it; stopped short, the roles mix is written and the next run resumes); a
        load measures for at most 15 minutes and resumes the next time.

        Gaps: language models as .ikm packages (a package holds a network built from a builder description; a
        pretrained decoder is not loaded from one yet).
        """;

    public override IReadOnlyCollection<string> ValueOptions => ["--out", Shared.ModelChoices.WeightsOption];

    public override IReadOnlyCollection<string> Flags => ["--force", "--float32", "--dry-run"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = ShortFormTable.Of(("-o", "--out"), ("-f", "--force"), ("-w", Shared.ModelChoices.WeightsOption));

    public override int Run(CommandContext context)
    {
        string input = context.Argument(0, "IN (a .gguf file or a model folder)");
        string output = context.Option("--out") ?? (context.Positional.Count > 1 ? context.Positional[1] : throw new UsageException("Missing OUT (the folder to write)."));
        if (output.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            return ConvertGguf(context, input, output);
        }

        if (output.EndsWith(".ikm", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("Writing a language model as an .ikm package is not supported yet (packages hold builder-described networks); convert to a folder instead.");
        }

        ModelWork.CheckOutput(context, output);
        var local = ModelCache.Locate(context, input);
        string from = local.File is null ? "Hugging Face folder" : "GGUF file";
        if (Terminal.DryRun(context))
        {
            context.Write($"Would read {input} ({from}) and write it to {output} as a Hugging Face folder.");
            context.WriteJson(new JsonObject { ["in"] = input, ["from"] = local.File is null ? "huggingface" : "gguf", ["out"] = output, ["dryRun"] = true });
            return ExitCodes.Ok;
        }

        var clock = System.Diagnostics.Stopwatch.StartNew();
        using (var model = Shared.ModelChoices.Load(context, new Shared.ModelChoices.ModelChoice(local.Folder, null, null, null)))
        {
            ModelWork.SaveHuggingFace(model, output, context.Flag("--float32"));
        }

        long bytes = ModelCache.FolderBytes(output);
        context.Write(string.Create(CultureInfo.InvariantCulture, $"Converted {input} ({from}) to {output}: {Units.Bytes(bytes)}, in {clock.Elapsed.TotalSeconds:F1} s."));
        context.WriteJson(new JsonObject
        {
            ["in"] = input,
            ["from"] = local.File is null ? "huggingface" : "gguf",
            ["out"] = output,
            ["bytes"] = bytes,
            ["files"] = new JsonArray([.. Directory.GetFiles(output).Select(Path.GetFileName).Order(StringComparer.Ordinal).Select(f => (JsonNode?)JsonValue.Create(f))]),
        });
        return ExitCodes.Ok;
    }

    // IN (a .gguf file) written as OUT (a .gguf file), its weights as -w TYPE (PretrainedModel.ConvertGguf).
    private static int ConvertGguf(CommandContext context, string input, string output)
    {
        var weights = Shared.ModelChoices.TypeNamed(context.Option(Shared.ModelChoices.WeightsOption)
            ?? throw new UsageException($"Writing a .gguf file converts its weights: give the type with -w (for example -w q2_k)."));
        var local = ModelCache.Locate(context, input);
        string source = local.File ?? throw new UsageException($"{input}: writing a .gguf file needs a .gguf file to read (IN is a Hugging Face folder).");
        if (File.Exists(output) && !context.Flag("--force"))
        {
            throw new UsageException($"{output} exists: give -f to write over it.");
        }

        if (Terminal.DryRun(context))
        {
            context.Write($"Would read {source} and write it to {output} with its weights as {weights.Name}.");
            context.WriteJson(new JsonObject { ["in"] = source, ["out"] = output, ["weights"] = weights.Name, ["dryRun"] = true });
            return ExitCodes.Ok;
        }

        var clock = System.Diagnostics.Stopwatch.StartNew();
        string said = Idrak.Models.PretrainedModel.ConvertGguf(source, output, weights, Shared.ModelChoices.Families(context));
        long bytes = new FileInfo(output).Length;
        context.Detail(said);
        context.Write(string.Create(CultureInfo.InvariantCulture, $"Converted {source} to {output} as {weights.Name}: {Units.Bytes(bytes)}, in {clock.Elapsed.TotalSeconds:F1} s."));
        context.WriteJson(new JsonObject { ["in"] = source, ["out"] = output, ["weights"] = weights.Name, ["bytes"] = bytes, ["seconds"] = clock.Elapsed.TotalSeconds });
        return ExitCodes.Ok;
    }
}
