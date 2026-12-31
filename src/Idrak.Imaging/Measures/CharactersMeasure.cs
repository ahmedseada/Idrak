// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "characters": what a document's text is written with, a row for each script and kind of character (letters, digits, marks,
/// punctuation, signs), by how many there are: the scripts, which digits, and how many marks a letter carries (vowel marks).
/// Counted from the characters the document gives; an image's text is not read.
/// </summary>
internal sealed class CharactersMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Script = "script", Kind = "kind", Digits = "digits", Marked = "marked";

    public string Name => PageMeasures.Characters;

    public string Summary => "what a document's text is written with: scripts, digits, marks and punctuation, by how many there are";

    public string Of => "characters";

    public PageMeasureReads Reads => PageMeasureReads.Content;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys();

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Script, "the characters' script, by its four-letter code (Arab, Latn; Zyyy: common to all)"),
        MeasuredColumn.Word(Kind, "letter, digit, mark, punctuation or sign"),
        MeasuredColumn.Word(Digits, "for digits: which ones, the first to the last"),
        MeasuredColumn.Number(Marked, "", 0.02, "for letters: the marks written on them over the letters (0: none; near 1: fully vowelled)") with { Tolerance = 0.05 },
    ];

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? new PageMeasureSettings(options) : throw new ArgumentException($"The page measure {Name} takes no setting, not '{options.Keys.First()}'.", nameof(options));
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        if (page.Content is not { } content || page.Source is MeasuredPageSource.Scan)
        {
            rows.Unknown("an image's text is not read");
            return;
        }

        var counts = new Dictionary<(string Script, string Kind, string? Digits), double>();
        double unread = 0;
        foreach (var run in DocumentPagePixels.Shown(page))
        {
            string letters = "Zyyy";                                           // a mark common to all scripts is its letter's
            foreach (var rune in run.Text.EnumerateRunes())
            {
                if (Rune.IsWhiteSpace(rune) || Rune.IsControl(rune) || UnicodeText.IsDefaultIgnorable(rune.Value))
                {
                    continue;
                }

                if (rune.Value == 0xFFFD || rune.Value is >= 0xE000 and < 0xF900)
                {
                    unread++;                                                  // a glyph the document gives no character
                    continue;
                }

                string script = UnicodeText.Script(rune.Value), kind = KindOf(rune);
                script = kind == "mark" && script is "Zinh" or "Zyyy" ? letters : script;
                letters = kind == "letter" && script != "Zyyy" ? script : letters;
                string? digits = kind == "digit" ? DigitsOf(rune) : null;
                CollectionsMarshal.GetValueRefOrAddDefault(counts, (kind == "digit" ? "Zyyy" : script, kind, digits), out _)++;
            }
        }

        foreach (var ((script, kind, digits), count) in counts.OrderByDescending(c => c.Value).ThenBy(c => c.Key.Script, StringComparer.Ordinal).ThenBy(c => c.Key.Kind, StringComparer.Ordinal).ThenBy(c => c.Key.Digits, StringComparer.Ordinal))
        {
            rows.Add(count, script, kind, digits is null ? MeasuredValue.None : digits,
                kind == "letter" ? Math.Round(counts.GetValueOrDefault((script, "mark", null)) / count, 3) : MeasuredValue.None);
        }

        if (unread > 0)
        {
            var unknown = MeasuredValue.Unknown("the document gives the glyph no character");
            rows.Add(unread, unknown, unknown, MeasuredValue.None, MeasuredValue.None);
        }
    }

    private static string KindOf(Rune rune) =>
        UnicodeText.IsMark(rune.Value) ? "mark" : Rune.IsDigit(rune) ? "digit" : Rune.IsLetter(rune) ? "letter" : Rune.IsPunctuation(rune) ? "punctuation" : "sign";

    // The ten digits a digit is of: "0-9".
    private static string DigitsOf(Rune digit)
    {
        int zero = digit.Value - (int)Rune.GetNumericValue(digit);
        return $"{char.ConvertFromUtf32(zero)}-{char.ConvertFromUtf32(zero + 9)}";
    }
}
