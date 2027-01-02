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
          -o, --out FILE        write the vectors, batch by batch: FILE.npy (float32, one row per text) or FILE.json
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

        int batchSize = context.IntOption("--batch-size", 32), maxLength = context.IntOption("--max-length", 512);
        if (maxLength < 1 || batchSize < 1)
        {
            throw new UsageException("--max-length and --batch-size need positive whole numbers.");
        }

        var choice = ModelChoices.Choose(context, name);
        using var model = ModelChoices.Load(context, choice);
        var tokenizer = model.Tokenizer ?? throw new InvalidOperationException($"{name} has no tokenizer.json.");
        maxLength = Math.Min(maxLength, model.MaxPositions);
        model.Network.Eval();
        var encoder = new TextEncoder(new HiddenStates(model.Network), tokenizer, maxLength, padId: 0);
        int dimensions = 0;
        if (output is null)
        {
            // The vectors are the result: printed as JSON with or without --json.
            var vectors = encoder.Encode(texts, batchSize);
            var buffer = new ArrayBufferWriter<byte>();
            var options = CommandContext.JsonOutput;
            WriteJson(buffer, new JsonWriterOptions
            {
                Indented = options.WriteIndented, Encoder = options.Encoder, IndentCharacter = options.IndentCharacter, IndentSize = options.IndentSize,
                NewLine = options.NewLine,
            }, choice.Model, texts, vectors, vectors[0].Length);
            context.Output.WriteLine(Encoding.UTF8.GetString(buffer.WrittenSpan));
            return ExitCodes.Ok;
        }

        // Each batch's vectors are written and let go: the file is whole after every batch, so a run that is cut off keeps what it had.
        using (var file = new VectorFile(output, choice.Model, texts.Count))
        {
            int done = 0;
            try
            {
                using var progress = new ProgressLine(context, "embedding", texts.Count);
                foreach (var batch in texts.Chunk(batchSize))
                {
                    context.Cancellation.ThrowIfCancellationRequested();
                    var vectors = encoder.Encode(batch, batchSize);
                    dimensions = vectors[0].Length;
                    file.Write(batch, vectors);
                    progress.Report(done += batch.Length);
                }

                progress.Clear();
            }
            catch when (done > 0)
            {
                context.Error(Messages.T("The vectors of the first {0} of {1} texts are in {2}.", done, texts.Count, output));
                throw;
            }
        }

        context.Write($"Wrote {texts.Count} vectors of {dimensions} dimensions to {output}.");
        context.WriteJson(new JsonObject { ["model"] = choice.Model, ["count"] = texts.Count, ["dimensions"] = dimensions, ["out"] = output });
        return ExitCodes.Ok;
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
            Write(writer, texts[i], vectors[i]);
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    private static void Write(Utf8JsonWriter writer, string text, float[] vector)
    {
        writer.WriteStartObject();
        writer.WriteString("text", text);
        writer.WriteStartArray("vector");
        foreach (float value in vector)
        {
            writer.WriteNumberValue(value);
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    /// <summary>
    /// A file of texts' vectors written batch by batch, whole after every one: a .npy, whose header says how many rows there are so
    /// far, in the room the header of all <paramref name="count"/> takes; or the embeddings document
    /// (<c>{"model", "dimensions", "embeddings": [{"text", "vector"}]}</c>), its end written after each batch and over again by
    /// the next. It is made with the first batch, so an older file stays until there is one.
    /// </summary>
    internal sealed class VectorFile(string path, string model, int count) : IDisposable
    {
        private readonly bool _npy = path.EndsWith(".npy", StringComparison.OrdinalIgnoreCase);
        private FileStream? _file;
        private long _end;                                                     // where the next batch goes
        private int _rows;

        /// <summary>Writes a batch of texts and their vectors.</summary>
        public void Write(IReadOnlyList<string> texts, IReadOnlyList<float[]> vectors)
        {
            int dimensions = vectors[0].Length;
            _file ??= new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 16);
            _file.Position = _end;
            if (_npy)
            {
                if (_rows == 0)
                {
                    Header(0, dimensions);
                }

                foreach (float[] vector in vectors)
                {
                    NpyFile.WriteFloat32(_file, vector);
                }

                _rows += vectors.Count;
                _end = _file.Position;
                _file.Position = 0;
                Header(_rows, dimensions);
            }
            else
            {
                var text = new ArrayBufferWriter<byte>();
                using var writer = new Utf8JsonWriter(text, new JsonWriterOptions { SkipValidation = true });   // items of a list begun in another batch
                if (_rows == 0)
                {
                    EmbedCommand.Write(writer, model, [], [], dimensions);
                    writer.Flush();
                    _file.Write(text.WrittenSpan[..^Close.Length]);
                }

                for (int i = 0; i < texts.Count; i++)
                {
                    text.ResetWrittenCount();
                    writer.Reset(text);
                    EmbedCommand.Write(writer, texts[i], vectors[i]);
                    writer.Flush();
                    _file.Write(_rows++ == 0 ? ""u8 : ","u8);
                    _file.Write(text.WrittenSpan);
                }

                _end = _file.Position;
                _file.Write(Close);
            }

            _file.Flush();
        }

        private static ReadOnlySpan<byte> Close => "]}"u8;

        // The header for so many rows, as long as the one for all of them.
        private void Header(int rows, int dimensions)
        {
            string Text(int n) => $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n}, {dimensions}), }}";
            int all = 10 + Text(count).Length + 1, length = Text(count).Length + (64 - all % 64) % 64;       // the data starts on a 64-byte boundary
            NpyFile.WriteHeader(_file!, Text(rows).PadRight(length) + "\n");
        }

        public void Dispose()
        {
            _file?.Dispose();
            _file = null;
        }
    }
}

/// <summary>A decoder's hidden states: every layer of the network but the output layer (token ids [N, T] to [N, T, D]).</summary>
internal sealed class HiddenStates(Sequential network) : Module
{
    protected override Tensor ForwardCore(Tensor input) => network.ForwardFirst(input, network.Count - 1);

    public override IEnumerable<Module> Children() => [network];
}
