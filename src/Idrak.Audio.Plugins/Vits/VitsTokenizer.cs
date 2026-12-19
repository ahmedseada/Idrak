// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using System.Text.Json.Nodes;
using Idrak.Audio;

namespace Idrak.Audio.Plugins.Vits;

/// <summary>
/// The character tokenizer of a VITS checkpoint (transformers' <c>VitsTokenizer</c>): <c>vocab.json</c> maps each
/// symbol to its id; <c>tokenizer_config.json</c> (optional) says whether the text is lower-cased
/// (<c>normalize</c>), whether a blank is put between symbols (<c>add_blank</c>, the pad token's id), whether the
/// checkpoint expects phonemes (<c>phonemize</c>: the text phonemized first by a phonemizer) or romanised text
/// (<c>is_uroman</c>: non-Latin text is romanised first by the romanizer that covers its script; a script none covers is
/// refused), each among <see cref="Phonemizers"/> and <see cref="Romanizers"/> (this package's, unless the caller sets its
/// own). Each flag can be changed after loading.
/// </summary>
public sealed class VitsTokenizer
{
    private readonly Dictionary<string, int> _ids;
    private readonly string[] _symbols;

    /// <summary>A tokenizer over <paramref name="vocabulary"/> (symbol to id).</summary>
    public VitsTokenizer(IReadOnlyDictionary<string, int> vocabulary)
    {
        ArgumentNullException.ThrowIfNull(vocabulary);
        _ids = new Dictionary<string, int>(vocabulary, StringComparer.Ordinal);
        int size = _ids.Count == 0 ? 0 : _ids.Values.Max() + 1;
        _symbols = new string[size];
        foreach (var (symbol, id) in _ids)
        {
            if (id < 0)
            {
                throw new InvalidDataException($"vocab.json gives '{symbol}' the id {id}.");
            }

            _symbols[id] = symbol;
        }
    }

    /// <summary>The symbols by id (null where no symbol has that id).</summary>
    public IReadOnlyList<string?> Symbols => _symbols;

    /// <summary>The vocabulary's size (the largest id + 1).</summary>
    public int Size => _symbols.Length;

    /// <summary>Lower-case the text and drop symbols the vocabulary lacks (transformers' <c>normalize</c>).</summary>
    public bool Normalize { get; set; } = true;

    /// <summary>Put <see cref="BlankId"/> between the symbols and at both ends (transformers' <c>add_blank</c>; MMS-TTS checkpoints set it).</summary>
    public bool AddBlank { get; set; }

    /// <summary>The blank's id (the pad token's).</summary>
    public int BlankId { get; set; }

    /// <summary>
    /// The checkpoint expects phonemes (transformers' <c>phonemize</c>): the text is phonemized first by
    /// <see cref="Phonemizer"/> (among <see cref="Phonemizers"/>; by default the espeak-ng phonemizer, running the program the user installs), its
    /// white space collapsed, and the phonemes tokenized as characters.
    /// </summary>
    public bool Phonemize { get; set; }

    /// <summary>The phonemizer for <see cref="Phonemize"/> checkpoints, by name among <see cref="Phonemizers"/>, or null (the first, espeak-ng by default).</summary>
    public string? Phonemizer { get; set; }

    /// <summary>The phonemizers <see cref="Phonemizer"/> names one of: this package's (<see cref="VitsPlugin.Phonemizers"/>), or the caller's.</summary>
    public IReadOnlyList<ITextPhonemizer> Phonemizers { get; set; } = VitsPlugin.Phonemizers;

    /// <summary>The romanizers <see cref="Romanizer"/> names one of, else asked in order whether they cover a script: this package's (<see cref="VitsPlugin.Romanizers"/>), or the caller's.</summary>
    public IReadOnlyList<ITextRomanizer> Romanizers { get; set; } = VitsPlugin.Romanizers;

    /// <summary>The language the phonemizer reads the text in: tokenizer_config.json's <c>language</c>, else "en-us" (what transformers asks espeak for).</summary>
    public string PhonemeLanguage { get; set; } = "en-us";

    /// <summary>The checkpoint expects romanised (uroman) text: non-Latin text is romanised before it is tokenized.</summary>
    public bool IsUroman { get; set; }

    /// <summary>
    /// The romanizer for <see cref="IsUroman"/> checkpoints: a name among <see cref="Romanizers"/>, or null (the
    /// default) for the one that covers the text's script.
    /// </summary>
    public string? Romanizer { get; set; }

    /// <summary>Reads <c>vocab.json</c> and, when present, <c>tokenizer_config.json</c> from <paramref name="folder"/>.</summary>
    /// <exception cref="FileNotFoundException">There is no vocab.json.</exception>
    public static VitsTokenizer Read(string folder)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        string vocabPath = Path.Combine(folder, "vocab.json");
        if (!File.Exists(vocabPath))
        {
            throw new FileNotFoundException($"{folder} has no vocab.json (a VITS checkpoint's symbol-to-id map).", vocabPath);
        }

        var vocab = JsonNode.Parse(File.ReadAllText(vocabPath))?.AsObject() ?? throw new InvalidDataException($"{vocabPath} is not a JSON object.");
        var tokenizer = new VitsTokenizer(vocab.ToDictionary(p => p.Key, p => p.Value!.GetValue<int>(), StringComparer.Ordinal));
        string configPath = Path.Combine(folder, "tokenizer_config.json");
        if (File.Exists(configPath))
        {
            var config = JsonNode.Parse(File.ReadAllText(configPath))?.AsObject() ?? throw new InvalidDataException($"{configPath} is not a JSON object.");
            tokenizer.Normalize = config["normalize"]?.GetValue<bool>() ?? true;
            tokenizer.AddBlank = config["add_blank"]?.GetValue<bool>() ?? true;            // transformers' default when the file exists
            tokenizer.Phonemize = config["phonemize"]?.GetValue<bool>() ?? false;
            tokenizer.IsUroman = config["is_uroman"]?.GetValue<bool>() ?? false;
            if (config["language"] is JsonValue language && language.TryGetValue(out string? languageName) && !string.IsNullOrWhiteSpace(languageName))
            {
                tokenizer.PhonemeLanguage = languageName;
            }
            if (config["pad_token"] is JsonValue pad && pad.TryGetValue(out string? padToken) && padToken is not null && tokenizer._ids.TryGetValue(padToken, out int padId))
            {
                tokenizer.BlankId = padId;
            }
        }

        return tokenizer;
    }

    /// <summary>The ids of <paramref name="text"/> (normalised and interspersed with blanks as the flags say).</summary>
    /// <exception cref="NotSupportedException">The checkpoint expects phonemes and the phonemizer cannot run, or romanised text and no romanizer covers the text.</exception>
    public int[] Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (Phonemize)
        {
            text = Phonemes(text);
        }
        else if (IsUroman && HasNonLatin(text))
        {
            text = Romanize(text);
        }

        var symbols = new List<int>(text.Length);
        foreach (var rune in text.EnumerateRunes())
        {
            string symbol = rune.ToString();
            if (Normalize)
            {
                symbol = symbol.ToLowerInvariant();
                if (_ids.TryGetValue(symbol, out int lowered))
                {
                    symbols.Add(lowered);
                }

                continue;                                                        // a symbol outside the vocabulary is dropped
            }

            symbols.Add(_ids.TryGetValue(symbol, out int id) ? id
                : throw new ArgumentException($"'{symbol}' is not in the vocabulary (set Normalize to drop such symbols).", nameof(text)));
        }

        if (Normalize)
        {
            TrimBlanks(symbols);
        }

        if (!AddBlank)
        {
            return [.. symbols];
        }

        var ids = new int[symbols.Count * 2 + 1];
        Array.Fill(ids, BlankId);
        for (int i = 0; i < symbols.Count; i++)
        {
            ids[2 * i + 1] = symbols[i];
        }

        return ids;
    }

    // The phonemizer named among Phonemizers, or the first when none is named.
    private ITextPhonemizer PhonemizerNamed(string? name)
    {
        if (name is null && Phonemizers.Count > 0)
        {
            return Phonemizers[0];
        }

        foreach (var phonemizer in Phonemizers)
        {
            if (string.Equals(phonemizer.Name, name, StringComparison.Ordinal))
            {
                return phonemizer;
            }
        }

        throw new NotSupportedException($"The phonemizer {(name is null ? "this checkpoint reads" : $"'{name}'")} is not registered (here: {(Phonemizers.Count == 0 ? "none" : string.Join(", ", Phonemizers.Select(p => p.Name)))}).");
    }

    /// <summary>
    /// <paramref name="text"/> as a <see cref="Phonemize"/> checkpoint reads it: lower-cased (transformers' normalisation),
    /// phonemized by <see cref="Phonemizer"/> in <see cref="PhonemeLanguage"/>, white space collapsed.
    /// </summary>
    /// <exception cref="NotSupportedException">The phonemizer named is not among <see cref="Phonemizers"/> (not registered).</exception>
    public string Phonemes(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var phonemizer = PhonemizerNamed(Phonemizer);
        return TextPhonemizers.Collapse(phonemizer.Phonemize(Normalize ? text.ToLowerInvariant() : text, PhonemeLanguage));
    }

    // transformers strips the normalised text: leading and trailing spaces go.
    private void TrimBlanks(List<int> symbols)
    {
        if (!_ids.TryGetValue(" ", out int space))
        {
            return;
        }

        while (symbols.Count > 0 && symbols[^1] == space)
        {
            symbols.RemoveAt(symbols.Count - 1);
        }

        int start = 0;
        while (start < symbols.Count && symbols[start] == space)
        {
            start++;
        }

        symbols.RemoveRange(0, start);
    }

    // The romanizer named among Romanizers, or the one of them that covers the text's script when none is named.
    private ITextRomanizer? RomanizerFor(string? name, string text)
    {
        if (name is null)
        {
            return TextRomanizers.For(text, Romanizers);
        }

        foreach (var romanizer in Romanizers)
        {
            if (string.Equals(romanizer.Name, name, StringComparison.Ordinal))
            {
                return romanizer;
            }
        }

        throw new NotSupportedException($"The romanizer '{name}' is not registered (here: {(Romanizers.Count == 0 ? "none" : string.Join(", ", Romanizers.Select(r => r.Name)))}).");
    }

    /// <summary>
    /// <paramref name="text"/> as an <see cref="IsUroman"/> checkpoint reads it: romanised by <see cref="Romanizer"/> (or
    /// the romanizer that covers its script) when it holds non-Latin letters, else as it is.
    /// </summary>
    /// <exception cref="NotSupportedException">The romanizer named is not among <see cref="Romanizers"/> (not registered), or none of them covers the text's script.</exception>
    public string Romanize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!HasNonLatin(text))
        {
            return text;
        }

        var romanizer = RomanizerFor(Romanizer, text)
            ?? throw new NotSupportedException("This checkpoint's tokenizer_config.json sets \"is_uroman\": it expects romanised text, and no romanizer covers the "
                + "text's script; give it Latin text.");
        return romanizer.Romanize(text);
    }

    // A letter past Latin Extended-B: a script uroman would romanise.
    internal static bool IsNonLatinLetter(Rune rune) => TextRomanizers.IsNonLatinLetter(rune);

    private static bool HasNonLatin(string text)
    {
        foreach (var rune in text.EnumerateRunes())
        {
            if (IsNonLatinLetter(rune))
            {
                return true;
            }
        }

        return false;
    }
}
