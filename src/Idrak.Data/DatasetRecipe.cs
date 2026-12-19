// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Data.Abstractions;

namespace Idrak.Data;

/// <summary>What Idrak.Data does with a <see cref="DatasetSpec"/> (Idrak.Abstraction): open it, download it, map it to chat.</summary>
public static class DatasetSpecExtensions
{
    extension(DatasetSpec spec)
    {
        /// <summary>
        /// The rows of this source, with take / skip / columns applied (not yet normalized to chat or text); folders and
        /// archives skip <paramref name="skippedFolders"/> (null: <see cref="ReadOptions.DefaultSkippedFolders"/>). The
        /// source is opened by the first of <paramref name="sources"/> that takes it, else by the library's
        /// (<see cref="DatasetSources"/>); its files are read with <paramref name="formats"/> and <paramref name="codecs"/>
        /// of one's own before the library's (<see cref="ReadOptions.FileFormats"/>, <see cref="ReadOptions.ParquetCodecs"/>).
        /// </summary>
        public DatasetRows Open(IDownloader? downloader = null, IReadOnlyCollection<string>? skippedFolders = null, IReadOnlyList<IDatasetSource>? sources = null,
                                IReadOnlyList<IDataFileFormat>? formats = null, IReadOnlyList<IParquetCodec>? codecs = null)
        {
            var data = spec.OpenSource(downloader, skippedFolders, sources, formats, codecs);
            if (spec.GetInt64("skip") is { } skip)
            {
                data = data.Skip(skip);
            }

            if (spec.GetInt64("take") is { } take)
            {
                data = data.Take(take);
            }

            if (spec.Get("columns") is { } columns)
            {
                data = data.SelectColumns([.. columns.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)]);
            }

            return data;
        }

        /// <summary>
        /// Downloads the source's files into the cache (without reading rows) and returns their local paths (folders skip
        /// <paramref name="skippedFolders"/>, and the source is opened by <paramref name="sources"/> first, as <see cref="Open"/>).
        /// </summary>
        public IReadOnlyList<string> Download(IDownloader? downloader = null, IReadOnlyCollection<string>? skippedFolders = null, IReadOnlyList<IDatasetSource>? sources = null) =>
            spec.OpenSource(downloader, skippedFolders, sources, null, null).Download();

        /// <summary>The chat mapping given by the user / assistant / system options, or null to detect the layout.</summary>
        public ChatMapping? Mapping => spec.Get("user") is { } user
            ? new ChatMapping { User = user, Assistant = spec.Get("assistant") ?? throw new ArgumentException($"{spec.Source}: user= needs assistant= too."), System = spec.Get("system") }
            : null;

        private DatasetRows OpenSource(IDownloader? downloader, IReadOnlyCollection<string>? skippedFolders, IReadOnlyList<IDatasetSource>? sources,
                                       IReadOnlyList<IDataFileFormat>? formats, IReadOnlyList<IParquetCodec>? codecs)
        {
            var opener = DatasetSources.For(spec.Source, sources);
            foreach (var key in spec.Options.Keys.Where(k => !DatasetSpec.CommonOptions.Contains(k, StringComparer.OrdinalIgnoreCase)
                                                             && opener?.Options.Contains(k, StringComparer.OrdinalIgnoreCase) != true))
            {
                throw new ArgumentException($"{spec.Source}: unknown option '{key}'. Known: {string.Join(", ", DatasetSpec.CommonOptions.Concat(opener?.Options ?? []).Order())}.");
            }

            var read = new ReadOptions
            {
                Text = spec.Get("text")?.ToLowerInvariant() switch
                {
                    null or "lines" => TextRows.Lines,
                    "paragraphs" => TextRows.Paragraphs,
                    "document" or "documents" => TextRows.Document,
                    var other => throw new ArgumentException($"{spec.Source}: text={other}: use lines, paragraphs or document."),
                },

                // The format by its name: one of one's own first, else the library's (DataFormat's names).
                FileFormat = spec.Get("format") is { } named ? Named(named, formats) : null,
                FileFormats = formats ?? [],
                ParquetCodecs = codecs ?? [],
                JsonProperty = spec.Get("json_property"),
                Documents = spec.Flag("documents"),
                SkippedFolders = skippedFolders ?? ReadOptions.DefaultSkippedFolders,
            };

            var rows = opener?.Open(spec, read, downloader)
                ?? throw new FileNotFoundException($"'{spec.Source}' is not a file, a folder or a known source (hf:, github:, kaggle:, zenodo:, http(s)://"
                                                   + $"{(sources is { Count: > 0 } ? $"; handed over: {string.Join(", ", sources.Select(s => s.Name))}" : "")}).");
            return DatasetRows.From(rows);

            IDataFileFormat Named(string name, IReadOnlyList<IDataFileFormat>? own)
            {
                try
                {
                    return DataFiles.FormatNamed(name, own);
                }
                catch (NotSupportedException e)
                {
                    throw new ArgumentException($"{spec.Source}: format={name}: {e.Message}", e);
                }
            }
        }
    }
}

/// <summary>
/// A training set assembled from several sources: each is read, turned into conversations or text, then the sources are
/// concatenated (or mixed by weight), filtered, deduplicated, shuffled and split. As JSON:
/// <code>
/// {
///   "sources": [
///     "hf:HuggingFaceH4/ultrachat_200k?split=train_sft&amp;take=20000",
///     {"source": "hf:openai/gsm8k", "config": "main", "user": "{question}", "assistant": "{answer}", "weight": 0.5},
///     {"source": "data/my-examples.jsonl", "weight": 2}
///   ],
///   "kind": "chat", "system": "You are a helpful assistant.",
///   "mix": "weights", "seed": 1, "shuffle": true, "deduplicate": true,
///   "min_chars": 20, "max_chars": 40000, "max_rows": 100000, "eval_fraction": 0.02
/// }
/// </code>
/// </summary>
public sealed record DatasetRecipe
{
    /// <summary>The sources.</summary>
    public required IReadOnlyList<DatasetSpec> Sources { get; init; }

    /// <summary>Conversations, text, or whichever each row is.</summary>
    public RowKind Kind { get; init; } = RowKind.Auto;

    /// <summary>A system message added to conversations that have none.</summary>
    public string? System { get; init; }

    /// <summary>Mix the sources by their weights (default: when any weight is given) instead of one after another.</summary>
    public bool? MixByWeight { get; init; }

    /// <summary>With mixing: stop when the first source runs out (proportions hold) or when all have.</summary>
    public MixStop Stop { get; init; } = MixStop.AllExhausted;

    /// <summary>Seed of shuffling, mixing and splitting.</summary>
    public int Seed { get; init; }

    /// <summary>Shuffle the rows (buffered, see <see cref="DatasetRows.Shuffle"/>).</summary>
    public bool Shuffle { get; init; } = true;

    /// <summary>Drop repeated rows.</summary>
    public bool Deduplicate { get; init; } = true;

    /// <summary>Drop rows with fewer characters of text.</summary>
    public int MinCharacters { get; init; }

    /// <summary>Drop rows with more characters of text (0: no limit).</summary>
    public int MaxCharacters { get; init; }

    /// <summary>At most this many rows (0: all).</summary>
    public long MaxRows { get; init; }

    /// <summary>
    /// Share of rows held out for evaluation, by a hash of each row's prompt (see <see cref="DatasetRows.Split"/>): everything
    /// but the assistant's turns, lower-cased with whitespace collapsed, or a text row's text. The same question with
    /// different answers, or differently spaced or cased, lands on one side, so the evaluation holds only unseen prompts.
    /// </summary>
    public double EvaluationFraction { get; init; }

    /// <summary>
    /// Folders the sources' folders and archives skip (<see cref="ReadOptions.SkippedFolders"/>; null for
    /// <see cref="ReadOptions.DefaultSkippedFolders"/>); as JSON, "skip_folders": [...].
    /// </summary>
    public IReadOnlyCollection<string>? SkippedFolders { get; init; }

    /// <summary>Dataset sources of one's own, asked in order before the library's (<see cref="DatasetSources.Library"/>); empty: the library's only.</summary>
    public IReadOnlyList<IDatasetSource> DataSources { get; init; } = [];

    /// <summary>Data file formats of one's own, asked before the library's by extension and by name (<see cref="ReadOptions.FileFormats"/>).</summary>
    public IReadOnlyList<IDataFileFormat> FileFormats { get; init; } = [];

    /// <summary>Parquet codecs of one's own, asked by their id before the library's (<see cref="ReadOptions.ParquetCodecs"/>).</summary>
    public IReadOnlyList<IParquetCodec> ParquetCodecs { get; init; } = [];

    /// <summary>A recipe of the given sources with the defaults.</summary>
    public static DatasetRecipe Of(params string[] sources) => new() { Sources = [.. sources.Select(DatasetSpec.Parse)] };

    /// <summary>Reads a recipe file (see the class summary).</summary>
    public static DatasetRecipe Load(string path) => FromJson(JsonNode.Parse(File.ReadAllText(path)) as JsonObject
                                                               ?? throw new InvalidDataException($"{path} is not a JSON object."), Path.GetDirectoryName(Path.GetFullPath(path)));

    /// <summary>Reads a recipe; local sources are relative to <paramref name="folder"/>.</summary>
    public static DatasetRecipe FromJson(JsonObject json, string? folder = null)
    {
        var sources = new List<DatasetSpec>();
        foreach (var node in json["sources"] as JsonArray ?? throw new InvalidDataException("A recipe needs \"sources\": [...]."))
        {
            var spec = node switch
            {
                JsonValue v => DatasetSpec.Parse((string)v!),
                JsonObject o => DatasetSpec.FromJson(o),
                _ => throw new InvalidDataException("Each recipe source is a string or an object."),
            };
            if (folder is not null && !spec.Source.Contains(':', StringComparison.Ordinal) && !Path.IsPathRooted(spec.Source))
            {
                var o = new JsonObject { ["source"] = Path.Combine(folder, spec.Source) };
                foreach (var (k, v) in spec.Options)
                {
                    o[k] = v;
                }

                spec = DatasetSpec.FromJson(o);
            }

            sources.Add(spec);
        }

        return new DatasetRecipe
        {
            Sources = sources,
            Kind = (string?)json["kind"] is { } kind ? Enum.Parse<RowKind>(kind, ignoreCase: true) : RowKind.Auto,
            System = (string?)json["system"],
            MixByWeight = (string?)json["mix"] is { } mix ? mix.Equals("weights", StringComparison.OrdinalIgnoreCase) : null,
            Stop = (string?)json["stop"] is "first" ? MixStop.FirstExhausted : MixStop.AllExhausted,
            Seed = (int?)json["seed"] ?? 0,
            Shuffle = (bool?)json["shuffle"] ?? true,
            Deduplicate = (bool?)json["deduplicate"] ?? true,
            MinCharacters = (int?)json["min_chars"] ?? 0,
            MaxCharacters = (int?)json["max_chars"] ?? 0,
            MaxRows = (long?)json["max_rows"] ?? 0,
            EvaluationFraction = (double?)json["eval_fraction"] ?? 0,
            SkippedFolders = json["skip_folders"] is JsonArray skip ? [.. skip.Select(n => (string?)n ?? throw new InvalidDataException("\"skip_folders\" holds folder names."))] : null,
        };
    }

    /// <summary>
    /// The training rows and, with <see cref="EvaluationFraction"/> &gt; 0, the evaluation rows: conversations
    /// ({"messages", "tools"}) and / or texts ({"text"}), as <see cref="ChatRows"/> normalizes them.
    /// </summary>
    public (DatasetRows Train, DatasetRows? Evaluation) Build(IDownloader? downloader = null) => Build(downloader, null);

    /// <summary>
    /// <see cref="Build(IDownloader?)"/>, with <paramref name="counts"/> filled as the rows are read: how many the
    /// sources gave, and how many the length limits and the deduplication dropped (for the last pass over the rows).
    /// </summary>
    public (DatasetRows Train, DatasetRows? Evaluation) Build(IDownloader? downloader, RecipeCounts? counts)
    {
        if (Sources.Count == 0)
        {
            throw new InvalidOperationException("The recipe has no sources.");
        }

        var parts = Sources.Select(s => (Data: ChatRows.Normalize(s.Open(downloader, SkippedFolders, DataSources, FileFormats, ParquetCodecs), Kind, s.Mapping, System), s.Weight)).ToList();
        bool mix = MixByWeight ?? Sources.Any(s => s.Options.ContainsKey("weight"));
        var data = parts.Count == 1 ? parts[0].Data : mix ? DatasetRows.Mix(parts, Seed, Stop) : DatasetRows.Concat([.. parts.Select(p => p.Data)]);
        if (counts is not null)
        {
            var sources = data;
            data = new DatasetRows(() => Count(sources, counts), sources.Name);
        }

        if (MinCharacters > 0 || MaxCharacters > 0)
        {
            data = data.Where(row =>
            {
                long length = Length(row);
                bool kept = length >= MinCharacters && (MaxCharacters <= 0 || length <= MaxCharacters);
                if (!kept && counts is not null)
                {
                    counts.OutsideLengths++;
                }

                return kept;
            });
        }

        if (Deduplicate)
        {
            data = data.Deduplicate();
            if (counts is not null)
            {
                var distinct = data;
                data = distinct.Select(row =>
                {
                    counts.Kept++;
                    return row;
                });
            }
        }

        if (Shuffle)
        {
            data = data.Shuffle(Seed);
        }

        if (EvaluationFraction <= 0)
        {
            return (MaxRows > 0 ? data.Take(MaxRows) : data, null);
        }

        var (train, evaluation) = data.Split(EvaluationFraction, Seed, Prompt);
        return (MaxRows > 0 ? train.Take(MaxRows) : train, evaluation);
    }

    // Each pass over the rows starts the counts again.
    private static IEnumerable<JsonObject> Count(DatasetRows rows, RecipeCounts counts)
    {
        counts.Reset();
        foreach (var row in rows)
        {
            counts.Rows++;
            yield return row;
        }
    }

    // What a row asks: every message but the assistant's (a preference row's prompt), or the text, lower-cased, whitespace
    // collapsed.
    private static string Prompt(JsonObject row)
    {
        string text = (row["messages"] ?? row["prompt"]) is JsonArray messages
            ? string.Join("\u0001", messages.Where(m => (string?)m?["role"] != "assistant").Select(m => $"{m?["role"]}:{m?["content"]}"))
            : ((string?)row["text"]) ?? row.ToJsonString();
        return string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).ToLowerInvariant();
    }

    private static long Length(JsonObject row) => row["messages"] is JsonArray messages ? Length(messages)
        : row["prompt"] is JsonArray prompt ? Length(prompt) + Length(row["chosen"] as JsonArray) + Length(row["rejected"] as JsonArray)
        : ((string?)row["text"])?.Length ?? 0;

    private static long Length(JsonArray? messages) => messages?.Sum(m => (long)(((string?)m?["content"])?.Length ?? 0)) ?? 0;
}

/// <summary>What one pass over a <see cref="DatasetRecipe"/>'s rows read and dropped (see <see cref="DatasetRecipe.Build(IDownloader?, RecipeCounts?)"/>).</summary>
public sealed class RecipeCounts
{
    /// <summary>Rows the sources gave (conversations and texts).</summary>
    public long Rows { get; internal set; }

    /// <summary>Rows dropped by the length limits.</summary>
    public long OutsideLengths { get; internal set; }

    /// <summary>Rows kept by the deduplication (when on).</summary>
    public long Kept { get; internal set; }

    /// <summary>Rows dropped as repeats of earlier ones (when deduplicating).</summary>
    public long Duplicates => Kept == 0 ? 0 : Rows - OutsideLengths - Kept;

    internal void Reset() => (Rows, OutsideLengths, Kept) = (0, 0, 0);
}
