// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands;

/// <summary>
/// <c>idrak convert IN OUT</c>: writes a model read from a GGUF file or a Hugging Face folder as a Hugging Face folder,
/// e.g. to use a GGUF model with other tools.
/// </summary>
internal sealed class ConvertCommand : Command
{
    public override string Name => "convert";

    public override string Summary => "Convert between GGUF and Hugging Face folders";

    public override string Usage => """
        IN OUT [-f] [--float32] [--dry-run]

        Arguments:
          IN   a .gguf file, a model folder, a cached Hugging Face id or an alias
          OUT  a folder: the model in the Hugging Face layout (model.safetensors, config, tokenizer, template)

        Options:
          -o, --out DIR  OUT as an option
          -f, --force    write into a folder that is not empty
              --float32  write every weight as float32 (default: each in the type the model stores it in; a type
                         safetensors does not hold, such as a GGUF file's q8_0 or q4_k blocks, needs it)
              --dry-run  say what would be written

        Examples:
          idrak convert ./qwen3-0.6b-q8_0.gguf ./qwen3-0.6b

        Gaps: writing GGUF files (the library reads GGUF but has no writer) and language models as .ikm packages (a
        package holds a network built from a builder description; a pretrained decoder is not loaded from one yet).
        """;

    public override IReadOnlyCollection<string> ValueOptions => ["--out"];

    public override IReadOnlyCollection<string> Flags => ["--force", "--float32", "--dry-run"];

    public override IReadOnlyDictionary<string, string> ShortForms => new Dictionary<string, string> { ["-o"] = "--out", ["-f"] = "--force" };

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
}
