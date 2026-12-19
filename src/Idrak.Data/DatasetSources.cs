// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Data.Abstractions;
using Idrak.Datasets;

namespace Idrak.Data;

/// <summary>
/// The sources a <see cref="DatasetSpec"/> opens: the ones a caller hands over, asked first and in order, then the
/// library's (<see cref="Library"/>: hf, github, kaggle, zenodo, http, folder, file). The first whose
/// <see cref="IDatasetSource.CanOpen"/> takes the spec's source opens it.
/// </summary>
public static class DatasetSources
{
    /// <summary>
    /// The library's sources, in the order they are asked: Hugging Face (<c>hf:</c>), GitHub (<c>github:</c>), Kaggle
    /// (<c>kaggle:</c>), Zenodo (<c>zenodo:</c>), http(s) URLs, then local folders and files.
    /// </summary>
    public static IReadOnlyList<IDatasetSource> Library { get; } = Array.AsReadOnly<IDatasetSource>(
    [
        new Prefixed("hf", "hf:", (spec, rest, read, downloader) => HuggingFace.Dataset(rest, spec.Get("config"),
            spec.Get("split") ?? "train", spec.Get("files"), spec.Get("revision") ?? "main", maxFiles: spec.GetInt32("max_files"), options: read, downloader: downloader)),
        new Prefixed("github", "github:", GitHubSource),
        new Prefixed("kaggle", "kaggle:", (spec, rest, read, downloader) => Kaggle.Dataset(rest, spec.Get("files"), options: read, downloader: downloader)),
        new Prefixed("zenodo", "zenodo:", (spec, rest, read, downloader) => Zenodo.Record(rest, spec.Get("files"), options: read, downloader: downloader)),
        new Local("http", source => source.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || source.StartsWith("https://", StringComparison.OrdinalIgnoreCase),
            (spec, read, downloader) => DatasetRows.FromUrl(spec.Source, read, downloader)),
        new Local("folder", Directory.Exists, (spec, read, _) => DatasetRows.FromFolder(spec.Source, spec.Get("files"), read)),
        new Local("file", File.Exists, (spec, read, _) => DatasetRows.FromFile(spec.Source, read with { Pattern = spec.Get("files") })),
    ]);

    /// <summary>
    /// The source that opens <paramref name="source"/> (a spec's source, without options): the first of
    /// <paramref name="own"/> whose <see cref="IDatasetSource.CanOpen"/> takes it, else the first of
    /// <see cref="Library"/>; null when none does.
    /// </summary>
    public static IDatasetSource? For(string source, IReadOnlyList<IDatasetSource>? own = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (own is not null)
        {
            foreach (var kind in own)
            {
                if (kind.CanOpen(source))
                {
                    return kind;
                }
            }
        }

        foreach (var kind in Library)
        {
            if (kind.CanOpen(source))
            {
                return kind;
            }
        }

        return null;
    }

    // github:owner/repo[@ref]: a repository's files as documents, data files when files= names them, or release assets.
    private static DatasetRows GitHubSource(DatasetSpec spec, string repo, ReadOptions read, IDownloader? downloader)
    {
        string? reference = spec.Get("ref");
        int at = repo.IndexOf('@', StringComparison.Ordinal);
        if (at > 0)
        {
            reference = repo[(at + 1)..];
            repo = repo[..at];
        }

        bool dataFiles = spec.Get("files") is { } files && DataFiles.FormatFor(files, includeCode: false, read.FileFormats) is not null && !spec.Flag("documents");
        return spec.Get("release") is { } release
            ? GitHub.Release(repo, spec.Get("asset") ?? "*", release == "latest" ? null : release, options: read, downloader: downloader)
            : dataFiles
                ? GitHub.Files(repo, spec.Get("files")!, reference, options: read, downloader: downloader)
                : GitHub.Repository(repo, reference, spec.Get("files"), downloader: downloader, options: read);
    }

    // A source written as "prefix:rest" (the prefix ignores case).
    private sealed class Prefixed(string name, string prefix, Func<DatasetSpec, string, ReadOptions, IDownloader?, DatasetRows> open) : IDatasetSource
    {
        public string Name => name;

        public bool CanOpen(string source) => source.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);

        public IDatasetRows Open(DatasetSpec spec, ReadOptions options, IDownloader? downloader) => open(spec, spec.Source[prefix.Length..], options, downloader);
    }

    // A source recognised by a test on the whole string (a URL, a folder, a file).
    private sealed class Local(string name, Func<string, bool> canOpen, Func<DatasetSpec, ReadOptions, IDownloader?, DatasetRows> open) : IDatasetSource
    {
        public string Name => name;

        public bool CanOpen(string source) => canOpen(source);

        public IDatasetRows Open(DatasetSpec spec, ReadOptions options, IDownloader? downloader) => open(spec, options, downloader);
    }
}
