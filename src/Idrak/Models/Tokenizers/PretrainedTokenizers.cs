// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// Reads the tokenizer of a model folder (or a tokenizer file) through the readers the options hand over
/// (<see cref="TokenizerOptions.Readers"/>), then the library's: "tokenizer.json", "sentencepiece", "vocab.txt", each
/// asked in turn whether it finds its file there (or the one <see cref="TokenizerOptions.Format"/> names); its model built
/// from the file's own model type (BPE, Unigram, WordPiece).
/// </summary>
public static class PretrainedTokenizers
{
    // The library's readers, in the order a folder is asked.
    private static readonly ITokenizerFileReader[] Library = [new TokenizerJsonReader(), new SentencePieceReader(), new VocabTxtReader()];

    /// <summary>
    /// The tokenizer file at <paramref name="path"/> (a model folder, or a file) and its reader: the reader
    /// <see cref="TokenizerOptions.Format"/> names when it names one, else the first of the options' readers, then the
    /// library's, that finds its file there; null where there is none.
    /// </summary>
    /// <exception cref="NotSupportedException">The options name a format no reader has: not registered (the message names them).</exception>
    public static (string File, ITokenizerFileReader Reader)? Find(string path, TokenizerOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var handed = options?.Readers ?? [];
        if (options?.ResolvedFormat() is { } format)
        {
            var named = Named(handed, format) ?? Named(Library, format) ?? throw new NotSupportedException(
                $"The tokenizer format '{format}' is not registered (the readers: {string.Join(", ", handed.Concat(Library).Select(r => r.Name))}).");
            return named.Find(path) is { } file ? (file, named) : null;
        }

        foreach (var reader in handed.Concat(Library))
        {
            if (reader.Find(path) is { } file)
            {
                return (file, reader);
            }
        }

        return null;
    }

    // The reader of `name` among `readers` (each asked by its own name, case ignored), or null.
    private static ITokenizerFileReader? Named(IEnumerable<ITokenizerFileReader> readers, string name)
    {
        foreach (var reader in readers)
        {
            if (string.Equals(reader.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                return reader;
            }
        }

        return null;
    }

    /// <summary>Whether <paramref name="path"/> holds (or is) a tokenizer file a reader reads.</summary>
    public static bool Exists(string path, TokenizerOptions? options = null) => Find(path, options) is not null;

    /// <summary>The definition of the tokenizer at <paramref name="path"/>, as its reader found it (see <see cref="Find"/>).</summary>
    /// <exception cref="FileNotFoundException">No reader finds a tokenizer file there.</exception>
    public static TokenizerDefinition Read(string path, TokenizerOptions? options = null)
    {
        options ??= new TokenizerOptions();
        var (file, reader) = Find(path, options) ?? throw new FileNotFoundException(Missing(path, options), path);
        return WithConfig(reader.Read(file, options), file);
    }

    /// <summary>The tokenizer at <paramref name="path"/> (a model folder, or a tokenizer file), built by its model type.</summary>
    /// <exception cref="FileNotFoundException">No reader finds a tokenizer file there.</exception>
    /// <exception cref="NotSupportedException">The file names a model type that is not registered.</exception>
    public static IPretrainedTokenizer Load(string path, TokenizerOptions? options = null)
    {
        options ??= new TokenizerOptions();
        return Create(Read(path, options), options);
    }

    /// <summary>The tokenizer at <paramref name="path"/> (see <see cref="Load"/>), or null when no reader finds a tokenizer file there.</summary>
    /// <exception cref="NotSupportedException">The file names a model type that is not registered.</exception>
    public static IPretrainedTokenizer? TryLoad(string path, TokenizerOptions? options = null)
    {
        options ??= new TokenizerOptions();
        return Find(path, options) is var (file, reader) ? Create(WithConfig(reader.Read(file, options), file), options) : null;
    }

    // The tokenizer of the model type the file names: a fixed switch over the library's (the format's own model types).
    private static IPretrainedTokenizer Create(TokenizerDefinition definition, TokenizerOptions options) => definition.ModelType switch
    {
        "BPE" => BpeTokenizer.FromDefinition(definition, options),
        "Unigram" => UnigramTokenizer.FromDefinition(definition, options),
        "WordPiece" => WordPieceTokenizer.FromDefinition(definition, options),
        _ => throw new NotSupportedException(
            $"{definition.Source}: the tokenizer model '{definition.ModelType}' is not registered (the library's: {TokenizerModels.Bpe}, {TokenizerModels.Unigram}, {TokenizerModels.WordPiece})."),
    };

    // What the model's tokenizer_config.json beside the file says of the decoded text's spaces (clean_up_tokenization_spaces),
    // unless the reader set it.
    private static TokenizerDefinition WithConfig(TokenizerDefinition definition, string file)
    {
        string config = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(file)) ?? ".", "tokenizer_config.json");
        if (definition.CleanUpTokenizationSpaces is null && File.Exists(config))
        {
            System.Text.Json.Nodes.JsonNode? json;
            try
            {
                json = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(config));
            }
            catch (System.Text.Json.JsonException e)
            {
                throw new InvalidDataException($"{config} is not JSON: {e.Message}", e);
            }

            if (json?["clean_up_tokenization_spaces"] is System.Text.Json.Nodes.JsonValue value && value.TryGetValue(out bool clean))
            {
                definition.CleanUpTokenizationSpaces = clean;
            }
        }

        return definition;
    }

    // What a folder lacks.
    private static string Missing(string path, TokenizerOptions options) =>
        options.ResolvedFormat() is { } format ? $"No {format} tokenizer file at {path}." : $"No tokenizer file at {path}.";
}
