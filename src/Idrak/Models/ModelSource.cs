// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// Where a model comes from: a local folder, a GGUF file, a model of the local model store ("store:qwen3:8b", see
/// <see cref="LocalStoreModel"/>), or a Hugging Face model id such as "Qwen/Qwen3-0.6B". A folder is itself; any other name
/// goes to the sources the caller hands over (<see cref="ModelSourceOptions.Sources"/>), asked in order: <see cref="Gguf"/>
/// and <see cref="Store"/> here, Idrak.Data's <c>HuggingFaceModels.Source</c> for Hugging Face ids.
/// </summary>
public static class ModelSource
{
    /// <summary>
    /// The GGUF file of a model in the local model store that another local model server keeps its pulled models in
    /// ("qwen3:8b", "llama3.2" for :latest, "user/model:tag", "hf.co/owner/repo:tag"): the folder its OLLAMA_MODELS
    /// variable names, or that server's default folder in the home folder. The model's manifest names the blob holding
    /// the weights, which is read in place.
    /// </summary>
    public static string LocalStoreModel(string name)
    {
        string store = Environment.GetEnvironmentVariable("OLLAMA_MODELS")
                       ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".ollama", "models");
        int colon = name.LastIndexOf(':');
        string tag = colon > name.LastIndexOf('/') && colon > 0 ? name[(colon + 1)..] : "latest";
        string model = colon > name.LastIndexOf('/') && colon > 0 ? name[..colon] : name;
        var parts = model.Split('/');
        string[] path = parts.Length switch
        {
            1 => ["registry.ollama.ai", "library", parts[0]],
            2 => ["registry.ollama.ai", parts[0], parts[1]],
            _ => parts,
        };
        string manifest = Path.Combine([store, "manifests", .. path, tag]);
        if (!File.Exists(manifest))
        {
            string known = Directory.Exists(Path.Combine(store, "manifests"))
                ? string.Join(", ", Directory.EnumerateFiles(Path.Combine(store, "manifests"), "*", SearchOption.AllDirectories)
                    .Select(f => Path.GetRelativePath(Path.Combine(store, "manifests"), f).Replace('\\', '/'))
                    .Select(f => f.StartsWith("registry.ollama.ai/library/", StringComparison.Ordinal) ? f["registry.ollama.ai/library/".Length..] : f)
                    .Select(f => f[..f.LastIndexOf('/')] + ":" + f[(f.LastIndexOf('/') + 1)..]).Order().Take(30))
                : "none";
            throw new FileNotFoundException($"Model '{name}' is not in the local model store ({manifest}). Models in {store}: {known}.");
        }

        var layers = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(manifest))?["layers"] as System.Text.Json.Nodes.JsonArray ?? [];
        string digest = layers.Where(l => (string?)l?["mediaType"] == "application/vnd.ollama.image.model").Select(l => (string?)l!["digest"]).FirstOrDefault()
                        ?? throw new InvalidDataException($"The manifest of '{name}' in the local model store has no model layer.");
        string blob = Path.Combine(store, "blobs", digest.Replace(':', '-'));
        return File.Exists(blob) ? blob : throw new FileNotFoundException($"'{name}' in the local model store: its weights {blob} are missing (pull the model again).");
    }

    /// <summary>Whether <paramref name="model"/> reads as a Hugging Face id ("owner/name") rather than a folder.</summary>
    public static bool IsModelId(string model) =>
        !Directory.Exists(model) && !Path.IsPathRooted(model) && model.Count(c => c == '/') == 1 && !model.StartsWith('.') && !model.Contains('\\');

    /// <summary>
    /// The local folder of <paramref name="model"/>: the folder itself, or what the first of <paramref name="sources"/> that
    /// takes the name makes of it (a .gguf file's prepared folder, a Hugging Face id found in a cache or downloaded, with
    /// Idrak.Data). With <paramref name="download"/> false, only the caches are searched.
    /// </summary>
    /// <exception cref="DirectoryNotFoundException">Not a folder, and none of the sources takes the name.</exception>
    public static string Resolve(string model, string revision = "main", string? token = null, IDownloader? downloader = null, bool download = true,
        IReadOnlyList<IModelSource>? sources = null) =>
        Resolve(model, Options(revision, token, downloader, download, sources));

    /// <summary>
    /// <see cref="Resolve(string, string, string?, IDownloader?, bool, IReadOnlyList{IModelSource}?)"/> with the source's options given whole: their
    /// <see cref="ModelSourceOptions.Progress"/> told how a download goes (a model found in a cache reports nothing).
    /// </summary>
    /// <exception cref="DirectoryNotFoundException">Not a folder, and none of the options' sources takes the name.</exception>
    public static string Resolve(string model, ModelSourceOptions options)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        if (Directory.Exists(model))
        {
            return model;
        }

        foreach (var source in options.Sources)
        {
            if (source.CanResolve(model))
            {
                return source.Resolve(model, options);
            }
        }

        string handed = options.Sources.Count == 0 ? "none" : string.Join(", ", options.Sources.Select(s => s.Name));
        throw new DirectoryNotFoundException(IsModelId(model)
            ? $"'{model}' reads as a Hugging Face model id, but none of the sources handed over resolves those ({handed}); give Idrak.Data's HuggingFaceModels.Source in ModelSourceOptions.Sources."
            : $"'{model}' is neither a folder nor a name one of the sources handed over resolves ({handed}).");
    }

    /// <summary>The options <see cref="Resolve(string, string, string?, IDownloader?, bool, IReadOnlyList{IModelSource}?)"/> passes to a source: the revision, token, downloader, download switch and the sources.</summary>
    public static ModelSourceOptions Options(string revision = "main", string? token = null, IDownloader? downloader = null, bool download = true,
        IReadOnlyList<IModelSource>? sources = null) =>
        new() { Revision = revision, Token = token, Download = download, Downloader = downloader, Sources = sources ?? [] };

    /// <summary>
    /// The source of a .gguf file: the folder describing it in the Hugging Face layout, made once (<see cref="GgufModel.Prepare"/>)
    /// under <paramref name="cacheRoot"/> (default: the library's cache folder), read through <paramref name="families"/>' GGUF mappings.
    /// </summary>
    public static IModelSource Gguf(IFamilyProvider families, string? cacheRoot = null)
    {
        ArgumentNullException.ThrowIfNull(families);
        return new DelegateModelSource("gguf", model => File.Exists(model) && model.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase),
            (model, _) => GgufModel.Prepare(model, cacheRoot, families));
    }

    /// <summary>
    /// The source of the local model store's names ("store:qwen3:8b"): the model's GGUF file (<see cref="LocalStoreModel"/>),
    /// read in place and prepared as <see cref="Gguf"/> prepares one.
    /// </summary>
    public static IModelSource Store(IFamilyProvider families, string? cacheRoot = null)
    {
        ArgumentNullException.ThrowIfNull(families);
        return new DelegateModelSource("store", model => StorePrefix(model) > 0, (model, options) =>
        {
            string blob = LocalStoreModel(model[StorePrefix(model)..]);
            options.Downloader?.Log?.Invoke($"{model}: the local model store's file {blob}");
            return GgufModel.Prepare(blob, cacheRoot, families);
        });
    }

    // The length of the local model store's prefix on a model name ("store:"), else 0.
    private static int StorePrefix(string model) => model.StartsWith("store:", StringComparison.OrdinalIgnoreCase) ? 6 : 0;

    private sealed class DelegateModelSource(string name, Func<string, bool> canResolve, Func<string, ModelSourceOptions, string> resolve) : IModelSource
    {
        public string Name => name;

        public bool CanResolve(string model) => canResolve(model);

        public string Resolve(string model, ModelSourceOptions options) => resolve(model, options);
    }
}
