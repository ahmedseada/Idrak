// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Audio.Plugins.Vits;

/// <summary>
/// uroman's romanisation of the Arabic script: every code point of the Arabic blocks and presentation forms uroman
/// changes, and the few sequences its table romanises together without a language code (alef + fathatan "an", maddah
/// + alef, a word-initial alef + Persian yeh), from <c>tools/audio/make_uroman_table.py</c> (the version in
/// <see cref="Version"/>). Letters become their Latin values (ب b, ع ', ة a, ئ ye), vowel marks their vowels, shadda,
/// sukun, other tanween and tatweel nothing, Arabic-Indic digits 0 to 9; other characters (Latin, spaces, emoji) stay
/// as they are. The longest sequence that applies at a position wins over the single code point. The test checks it
/// against uroman's own output on the cases the tool writes.
/// </summary>
public sealed class UromanArabicRomanizer : ITextRomanizer
{
    // The romanisations by code point, from the start of each block the table holds: the Arabic blocks (U+0600 to U+08FF)
    // and the presentation forms (U+FB00 to U+FEFF); null where uroman leaves the code point as it is.
    private const int ArabicStart = 0x600, FormsStart = 0xFB00;
    private static readonly (string?[] Arabic, string?[] Forms) Map = Parse(UromanArabicTable.Entries);
    private static readonly (int[] Source, string Target, char Where)[] Rules = ParseRules(UromanArabicTable.Rules);

    /// <summary>The uroman version the table was made from.</summary>
    public static string Version => UromanArabicTable.Version;

    /// <inheritdoc />
    public string Name => VitsPlugin.UromanArabic;

    /// <inheritdoc />
    public bool Covers(Rune rune) => Roman(rune.Value) is not null;

    /// <inheritdoc />
    public string Romanize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var runes = new List<Rune>(text.Length);
        foreach (var rune in text.EnumerateRunes())
        {
            runes.Add(rune);
        }

        var builder = new StringBuilder(text.Length + text.Length / 2);
        Span<char> units = stackalloc char[2];
        for (int i = 0; i < runes.Count;)
        {
            if (Sequence(runes, i) is { } rule)
            {
                builder.Append(rule.Target);
                i += rule.Source.Length;
                continue;
            }

            var rune = runes[i++];
            if (Roman(rune.Value) is { } roman)
            {
                builder.Append(roman);
            }
            else
            {
                builder.Append(units[..rune.EncodeToUtf16(units)]);
            }
        }

        return builder.ToString();
    }

    // What uroman writes for code point `value`, or null where it leaves it as it is.
    private static string? Roman(int value) =>
        (uint)(value - ArabicStart) < (uint)Map.Arabic.Length ? Map.Arabic[value - ArabicStart]
        : (uint)(value - FormsStart) < (uint)Map.Forms.Length ? Map.Forms[value - FormsStart]
        : null;

    // The longest sequence rule that matches at `at` and whose place in the word holds.
    private static (int[] Source, string Target, char Where)? Sequence(List<Rune> runes, int at)
    {
        (int[] Source, string Target, char Where)? best = null;
        foreach (var rule in Rules)
        {
            int n = rule.Source.Length;
            if (at + n > runes.Count || (best is { } b && b.Source.Length >= n))
            {
                continue;
            }

            bool match = true;
            for (int k = 0; k < n && match; k++)
            {
                match = runes[at + k].Value == rule.Source[k];
            }

            if (match && (rule.Where switch
                {
                    's' => at == 0 || !InWord(runes[at - 1]),
                    'e' => at + n == runes.Count || !InWord(runes[at + n]),
                    _ => true,
                }))
            {
                best = rule;
            }
        }

        return best;
    }

    // A letter or a mark on one: part of a word for the start and end conditions.
    private static bool InWord(Rune rune) => Rune.IsLetter(rune) || Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark;

    private static (int[] Source, string Target, char Where)[] ParseRules(string rules)
    {
        var parsed = new List<(int[], string, char)>();
        foreach (var line in rules.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            var fields = line.Split('\t');
            int[] source = [.. fields[0].Split(' ').Select(h => int.Parse(h, NumberStyles.HexNumber, CultureInfo.InvariantCulture))];
            parsed.Add((source, fields[1], fields[2][0]));                    // 'a'ny, 's'tart or 'e'nd of a word
        }

        return [.. parsed];
    }

    // The table's lines (a code point in hexadecimal, a tab, its romanisation), a later line over an earlier one.
    private static (string?[] Arabic, string?[] Forms) Parse(string entries)
    {
        string?[] arabic = new string?[0x900 - ArabicStart], forms = new string?[0xFF00 - FormsStart];
        foreach (var line in entries.AsSpan().EnumerateLines())
        {
            if (line.IsEmpty)
            {
                continue;
            }

            int tab = line.IndexOf('\t');
            int value = int.Parse(line[..tab], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            string roman = line[(tab + 1)..].ToString();
            if ((uint)(value - ArabicStart) < (uint)arabic.Length)
            {
                arabic[value - ArabicStart] = roman;
            }
            else if ((uint)(value - FormsStart) < (uint)forms.Length)
            {
                forms[value - FormsStart] = roman;
            }
            else
            {
                throw new InvalidDataException($"The uroman table romanises U+{value:X4}, outside the Arabic blocks (U+0600 to U+08FF) and the presentation forms (U+FB00 to U+FEFF) it is kept for.");
            }
        }

        return (arabic, forms);
    }
}
