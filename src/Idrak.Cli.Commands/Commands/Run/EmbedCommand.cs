// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Layers;
using Idrak.Text.Retrieval;

namespace Idrak.Cli.Commands.Run;

/// <summary><c>idrak embed MODEL --input FILE</c>: embeddings of lines or files, to JSON or .npy.</summary>
internal sealed class EmbedCommand : Command
{
    public override string Name => "embed";

    public override string Summary => "Embeddings of lines or files to JSON or .npy";

    public override string Usage => """
        MODEL ["text" ...] [options]

        Each text is embedded as the mean of the model's last hidden states over its tokens, scaled to length 1 (so a
        dot product is the cosine similarity). Texts are the arguments after MODEL and every line of the --input files
        (or each whole file with --whole). Without --out the vectors are printed as JSON.

        Options:
          -i, --input FILE      texts, one per line (repeatable)
              --whole           each --input file is one text instead of one per line
          -o, --out FILE        write the vectors: FILE.npy (float32, one row per text) or FILE.json
              --max-length N    tokens per text (default 512, at most the model's context)
              --batch-size N    texts per batch (default 32)
          -w, --weights FORMAT  int8, int4, bf16 or a registered packed format (default: auto)
              --head-weights F  the output head's format beside -w (bf16: the checkpoint's own scores, less memory than
                                int8/int4 heads, slower)
              --context N       the longest input the model is loaded for (default: the model's own)
              --adapter DIR     merge a LoRA adapter into the weights as they are read

        Examples:
          idrak embed Qwen/Qwen3-0.6B "first text" "second text"
          idrak embed qwen -i sentences.txt -o vectors.npy
          idrak embed ./model.gguf -i ./docs/a.md -i ./docs/b.md --whole -o docs.json

        Gap: the library has no pooling head for decoder models trained as embedders (last-token pooling, instruction
        prefixes); mean pooling of the hidden states is what this command does.
        """;

    public override IReadOnlyCollection<string> ValueOptions => [.. ModelChoices.ValueOptions.Where(o => o != "--kv"), "--input", "--out", "--max-length", "--batch-size"];   // no KV cache

    public override IReadOnlyCollection<string> Flags => ["--whole"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string>(
        ModelChoices.ShortForms.Where(p => p.Key != "-k").Append(KeyValuePair.Create("-i", "--input")).Append(KeyValuePair.Create("-o", "--out")));

    protected override OutputKind Out => OutputKind.File;

    public override int Run(CommandContext context)
    {
        string name = context.Argument(0, "MODEL (a Hugging Face id, a folder, a .gguf file or an alias)");
        var texts = context.Positional.Skip(1).ToList();
        foreach (string file in context.Options("--input"))
        {
            if (!File.Exists(file))
            {
                throw new UsageException($"Input file not found: {file}");
            }

            if (context.Flag("--whole"))
            {
                texts.Add(PackedFiles.ReadAllText(file));
            }
            else
            {
                texts.AddRange(PackedFiles.ReadLines(file).Where(l => l.Trim().Length > 0));
            }
        }

        if (texts.Count == 0)
        {
            throw new UsageException("Nothing to embed: give texts after MODEL or --input FILE.");
        }

        string? output = context.Option("--out");
        if (output is not null && !output.EndsWith(".npy", StringComparison.OrdinalIgnoreCase) && !output.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            throw new UsageException("--out needs a .npy or .json file name.");
        }

        int batchSize = context.IntOption("--batch-size", 32);
        var choice = ModelChoices.Choose(context, name);
        using var model = ModelChoices.Load(context, choice);
        var tokenizer = model.Tokenizer ?? throw new InvalidOperationException($"{name} has no tokenizer.json.");
        int maxLength = Math.Min(context.IntOption("--max-length", 512), model.MaxPositions);
        if (maxLength < 1 || batchSize < 1)
        {
            throw new UsageException("--max-length and --batch-size need positive whole numbers.");
        }

        model.Network.Eval();
        var encoder = new TextEncoder(new HiddenStates(model.Network), tokenizer, maxLength, padId: 0);
        var vectors = encoder.Encode(texts, batchSize);
        int dimensions = vectors.Length == 0 ? 0 : vectors[0].Length;
        if (output is not null && output.EndsWith(".npy", StringComparison.OrdinalIgnoreCase))
        {
            NpyFile.Write(output, vectors, dimensions);
        }
        else if (output is not null)
        {
            using var file = File.Create(output);
            WriteJson(file, default, choice.Model, texts, vectors, dimensions);
        }
        else
        {
            // The vectors are the result: printed as JSON with or without --json.
            var buffer = new ArrayBufferWriter<byte>();
            var options = CommandContext.JsonOutput;
            WriteJson(buffer, new JsonWriterOptions
            {
                Indented = options.WriteIndented, Encoder = options.Encoder, IndentCharacter = options.IndentCharacter, IndentSize = options.IndentSize,
                NewLine = options.NewLine,
            }, choice.Model, texts, vectors, dimensions);
            context.Output.WriteLine(Encoding.UTF8.GetString(buffer.WrittenSpan));
            return ExitCodes.Ok;
        }

        context.Write($"Wrote {texts.Count} vectors of {dimensions} dimensions to {output}.");
        context.WriteJson(new JsonObject { ["model"] = choice.Model, ["count"] = texts.Count, ["dimensions"] = dimensions, ["out"] = output });
        return ExitCodes.Ok;
    }

    /// <summary>
    /// The embeddings document (<c>{"model", "dimensions", "embeddings": [{"text", "vector"}]}</c>) written as it goes:
    /// the same bytes a JSON tree gave with the same writer options, without a node for every number.
    /// </summary>
    internal static void WriteJson(Stream stream, JsonWriterOptions options, string model, IReadOnlyList<string> texts, IReadOnlyList<float[]> vectors, int dimensions)
    {
        using var writer = new Utf8JsonWriter(stream, options);
        Write(writer, model, texts, vectors, dimensions);
    }

    private static void WriteJson(IBufferWriter<byte> buffer, JsonWriterOptions options, string model, IReadOnlyList<string> texts, IReadOnlyList<float[]> vectors, int dimensions)
    {
        using var writer = new Utf8JsonWriter(buffer, options);
        Write(writer, model, texts, vectors, dimensions);
    }

    private static void Write(Utf8JsonWriter writer, string model, IReadOnlyList<string> texts, IReadOnlyList<float[]> vectors, int dimensions)
    {
        writer.WriteStartObject();
        writer.WriteString("model", model);
        writer.WriteNumber("dimensions", dimensions);
        writer.WriteStartArray("embeddings");
        for (int i = 0; i < texts.Count; i++)
        {
            writer.WriteStartObject();
            writer.WriteString("text", texts[i]);
            writer.WriteStartArray("vector");
            foreach (float value in vectors[i])
            {
                writer.WriteNumberValue(value);
            }

            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }
}

/// <summary>A decoder's hidden states: every layer of the network but the output layer (token ids [N, T] to [N, T, D]).</summary>
internal sealed class HiddenStates(Sequential network) : Module
{
    protected override Tensor ForwardCore(Tensor input) => network.ForwardFirst(input, network.Count - 1);

    public override IEnumerable<Module> Children() => [network];
}
