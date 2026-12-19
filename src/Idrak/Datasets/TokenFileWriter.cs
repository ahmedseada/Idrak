// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Text;

namespace Idrak.Datasets;

/// <summary>How <see cref="TokenFileWriter.Write"/> cuts text files into documents (each encoded alone, the separator after it).</summary>
public enum TokenDocuments
{
    /// <summary>Documents between lines of <c>---</c>, as <c>idrak data text</c> writes them (a file without such lines is one document).</summary>
    Blocks,

    /// <summary>Each line is a document.</summary>
    Lines,

    /// <summary>Each file is one document.</summary>
    Files,
}

/// <summary>Settings for <see cref="TokenFileWriter.Write"/>.</summary>
public sealed record TokenFileWriterOptions
{
    /// <summary>An id written after every document (a document's end, "&lt;/s&gt;" for example), or null for none.</summary>
    public int? Separator { get; init; }

    /// <summary>How files are cut into documents.</summary>
    public TokenDocuments Documents { get; init; } = TokenDocuments.Blocks;

    /// <summary>Threads that encode documents (0: one per processor).</summary>
    public int Workers { get; init; }

    /// <summary>
    /// The type ids are stored in: one of <see cref="TokenFileRecord.IdTypes"/>, or null for the smallest unsigned one that
    /// holds the tokenizer's ids and the separator. The type is recorded beside the file (<see cref="TokenFileRecord"/>),
    /// where <see cref="TokenFileSource"/> reads it.
    /// </summary>
    public IElementType? Type { get; init; }
}

/// <summary>What <see cref="TokenFileWriter.Write"/> wrote.</summary>
/// <param name="Path">The token file.</param>
/// <param name="Documents">Documents encoded.</param>
/// <param name="Tokens">Ids written (separators included).</param>
/// <param name="Bytes">The text's bytes read.</param>
/// <param name="Type">The type the ids are stored in (the one asked, else the smallest that holds them).</param>
/// <param name="Record">The record written beside the file (<see cref="TokenFileRecord"/>).</param>
public sealed record TokenFileResult(string Path, long Documents, long Tokens, long Bytes, IElementType Type, string Record);

/// <summary>
/// Encodes text files into a token file for pretraining (read back by <see cref="TokenFileSource"/>): each document's
/// ids, then the separator, little-endian in the integer type asked or else the smallest unsigned one that holds the
/// tokenizer's ids, in the files' order, and the type in a record beside the file (<see cref="TokenFileRecord"/>).
/// Documents are encoded on every processor in batches and written in order; ids that do not fit the type asked are
/// refused before anything is written.
/// </summary>
public static class TokenFileWriter
{
    private const int Batch = 256;

    /// <summary>Writes the ids of <paramref name="inputs"/>' documents to <paramref name="output"/>.</summary>
    /// <exception cref="FileNotFoundException">An input is missing.</exception>
    /// <exception cref="ArgumentException">
    /// The separator is negative, <see cref="TokenFileWriterOptions.Type"/> is not an id type, or the tokenizer's ids (or
    /// the separator) do not fit it.
    /// </exception>
    public static TokenFileResult Write(string output, IReadOnlyList<string> inputs, ITokenizer tokenizer, TokenFileWriterOptions? options = null,
        IProgress<long>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(output);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(tokenizer);
        options ??= new TokenFileWriterOptions();
        if (options.Separator is < 0)
        {
            throw new ArgumentException($"The separator id {options.Separator} is negative.", nameof(options));
        }

        foreach (string input in inputs)
        {
            if (!File.Exists(input))
            {
                throw new FileNotFoundException($"{input} not found.", input);
            }
        }

        long needed = Math.Max(tokenizer.VocabularySize - 1L, options.Separator ?? 0);
        IElementType type;
        if (options.Type is { } asked)
        {
            if (TokenFileRecord.LargestId(asked) is not { } largest)
            {
                throw new ArgumentException($"Token ids are stored in an integer type of whole bytes ({string.Join(", ", TokenFileRecord.IdTypes.Select(t => t.Name))}), not {asked.Name}.", nameof(options));
            }

            if (largest < needed)
            {
                string smallest = Smallest(needed)?.Name ?? "none";
                throw new ArgumentException($"The tokenizer's ids (up to {needed}) do not fit {asked.Name}; ask {smallest} or no type (the smallest that holds them).", nameof(options));
            }

            type = asked;
        }
        else
        {
            type = Smallest(needed) ?? throw new ArgumentException($"No id type holds ids up to {needed}.", nameof(options));
        }

        int width = checked((int)type.ByteCount(1));
        long documents = 0, tokens = 0, bytes = 0;
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = options.Workers > 0 ? options.Workers : ComputeResources.MaxCpuThreads, CancellationToken = cancellationToken };
        string? folder = System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(output));
        if (folder is not null)
        {
            Directory.CreateDirectory(folder);
        }

        using var stream = new FileStream(output, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        var pending = new List<string>(Batch);
        var encoded = new IReadOnlyList<int>[Batch];
        void Flush()
        {
            int count = pending.Count;
            Parallel.For(0, count, parallel, i => encoded[i] = tokenizer.Encode(pending[i]));
            for (int i = 0; i < count; i++)
            {
                var ids = encoded[i];
                int n = ids.Count + (options.Separator is null ? 0 : 1);
                byte[] buffer = ArrayPool<byte>.Shared.Rent(n * width);
                double[] values = ArrayPool<double>.Shared.Rent(n);
                try
                {
                    for (int k = 0; k < ids.Count; k++)
                    {
                        values[k] = ids[k];
                    }

                    if (options.Separator is int separator)
                    {
                        values[ids.Count] = separator;
                    }

                    var span = buffer.AsSpan(0, n * width);
                    type.Write(values.AsSpan(0, n), span);                       // exact: whole numbers within the type
                    stream.Write(span);
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(buffer);
                    ArrayPool<double>.Shared.Return(values);
                }

                tokens += n;
                encoded[i] = [];
            }

            documents += count;
            pending.Clear();
            progress?.Report(bytes);
        }

        void Add(string document)
        {
            pending.Add(document);
            if (pending.Count == Batch)
            {
                Flush();
            }
        }

        foreach (string input in inputs)
        {
            bytes += new FileInfo(input).Length;
            if (options.Documents == TokenDocuments.Files)
            {
                Add(File.ReadAllText(input, Encoding.UTF8));
                continue;
            }

            using var reader = new StreamReader(input, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, 1 << 20);
            var document = new StringBuilder();
            bool any = false;
            while (reader.ReadLine() is { } line)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (options.Documents == TokenDocuments.Lines)
                {
                    Add(line);
                    continue;
                }

                if (line == "---")
                {
                    Add(document.ToString());
                    (document.Length, any) = (0, false);
                    continue;
                }

                if (any)
                {
                    document.Append('\n');
                }

                document.Append(line);
                any = true;
            }

            if (options.Documents == TokenDocuments.Blocks && (any || document.Length > 0))
            {
                Add(document.ToString());
            }
        }

        if (pending.Count > 0)
        {
            Flush();
        }

        stream.Flush();
        string record = TokenFileRecord.PathOf(System.IO.Path.GetFullPath(output));
        var described = new System.Text.Json.Nodes.JsonObject
        {
            ["format"] = TokenFileRecord.Format, ["type"] = type.Name, ["tokens"] = tokens, ["documents"] = documents, ["separator"] = options.Separator,
            ["vocabulary"] = tokenizer.VocabularySize,
        };
        File.WriteAllText(record, described.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }) + "\n");
        return new TokenFileResult(System.IO.Path.GetFullPath(output), documents, tokens, bytes, type, record);
    }

    // The smallest unsigned id type that holds ids up to `needed`, or null.
    private static IElementType? Smallest(long needed)
    {
        foreach (var type in TokenFileRecord.IdTypes)
        {
            if (type.Native is NativeKind.UInt8 or NativeKind.UInt16 or NativeKind.UInt32 or NativeKind.UInt64 && TokenFileRecord.LargestId(type) >= needed)
            {
                return type;
            }
        }

        return null;
    }
}
