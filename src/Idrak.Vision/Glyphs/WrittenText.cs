// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Vision;

/// <summary>A letter of a page's known text, as it is written: a character, or the letters of a ligature.</summary>
/// <param name="Text">Its characters, without their marks: those whose shape is on the page, so a bracket or another sign
/// that right-to-left text shows turned round is the sign it looks like there.</param>
/// <param name="Form">Its joining form, or null.</param>
/// <param name="Marks">The marks written on it, in the text's order.</param>
/// <param name="Start">Where it starts in its row's <see cref="WrittenRow.Base"/>.</param>
internal sealed record WrittenLetter(string Text, string? Form, IReadOnlyList<string> Marks, int Start)
{
    /// <summary>Whether its stroke runs on into the letter at its left on the page.</summary>
    public bool JoinsLeft { get; init; }

    /// <summary>Whether its stroke runs on into the letter at its right.</summary>
    public bool JoinsRight { get; init; }

    /// <summary>Whether a space stands between it and the letter at its left.</summary>
    public bool SpaceLeft { get; init; }

    /// <summary>Whether it is a word by itself: a letter that could join, with no letter beside it.</summary>
    public bool Lone { get; init; }

    /// <summary>Whether the page shows it in its beginning form with a stroke drawn out of it, though it is a word by itself (the text says only the letter).</summary>
    public bool DrawnOut { get; init; }

    /// <summary>For each mark, how many of the letter's characters stand before it (a ligature's marks may follow its first).</summary>
    public IReadOnlyList<int> After { get; init; } = [];

    /// <summary>Its text with some of its marks, each after the character it is written on.</summary>
    public string With(params ReadOnlySpan<int> marks)
    {
        var text = new StringBuilder();
        for (int i = 0; i < Text.Length; i++)
        {
            text.Append(Text[i]);
            foreach (int m in marks)
            {
                if (After[m] == i + 1)
                {
                    text.Append(Marks[m]);
                }
            }
        }

        return text.ToString();
    }
}

/// <summary>A line of a page's known text: its letters as they stand on the page, left to right.</summary>
internal sealed class WrittenRow
{
    private WrittenRow(int number, string text, bool rightToLeft, WrittenLetter[] letters, List<string> skipped) => (Number, Base, RightToLeft, Letters, Skipped) = (number, text, rightToLeft, letters, skipped);

    /// <summary>The line of the text it is, from 1 (blank lines not counted).</summary>
    public int Number { get; }

    /// <summary>Its text without marks, in logical order.</summary>
    public string Base { get; }

    public bool RightToLeft { get; }

    /// <summary>The letters, left to right.</summary>
    public WrittenLetter[] Letters { get; private set; }

    /// <summary>Its characters that are no letters to find: strokes that only lengthen a join, marks with no letter.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <summary>The rows of <paramref name="text"/> with letters, top to bottom.</summary>
    public static List<WrittenRow> Of(string text)
    {
        var rows = new List<WrittenRow>();
        foreach (var line in text.EnumerateLines())
        {
            var row = Row(rows.Count + 1, line.Trim().ToString());
            if (row.Letters.Length > 0)
            {
                rows.Add(row);
            }
        }

        return rows;
    }

    private static WrittenRow Row(int number, string line)
    {
        static bool Written(string text) => Rune.IsLetter(Rune.GetRuneAt(text, 0));

        // Each character with the marks after it; the text without the marks, which is what is ordered and shaped.
        line = UnicodeNormalization.Normalize(line, NormalizationForm.FormC);
        var text = new StringBuilder();
        var letters = new List<(string Text, List<string> Marks, int Start)>();
        var skipped = new List<string>();
        foreach (var rune in line.EnumerateRunes())
        {
            var category = Rune.GetUnicodeCategory(rune);
            if (category is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark)
            {
                // On the letter before it, a lengthening stroke between them passed over.
                int on = letters.Count - 1;
                while (on >= 0 && ArabicPresentationForms.JoiningTypeOf(Rune.GetRuneAt(letters[on].Text, 0).Value) == JoiningType.C)
                {
                    on--;
                }

                (on < 0 || Rune.IsWhiteSpace(Rune.GetRuneAt(letters[on].Text, 0)) ? skipped : letters[on].Marks).Add(rune.ToString());
                continue;
            }

            letters.Add((rune.ToString(), [], text.Length));
            text.Append(rune.ToString());
        }

        string plain = text.ToString();
        var forms = JoiningForms.Of(plain);
        var (levels, classes, rightToLeft) = Bidi.Resolve(plain);
        var (order, _) = Bidi.Reorder(levels, classes, 0, plain.Length, rightToLeft);

        // Left to right as drawn; what is no letter (spaces, joiners, a lengthening stroke) leaves its trace on its neighbours.
        var at = new Dictionary<int, int>();
        for (int k = 0; k < letters.Count; k++)
        {
            at[letters[k].Start] = k;
        }

        var seen = new List<WrittenLetter>();
        bool space = false;
        foreach (int unit in order)
        {
            if (!at.TryGetValue(unit, out int k))
            {
                continue;                                                      // the second unit of a pair
            }

            var (own, marks, start) = letters[k];
            var rune = Rune.GetRuneAt(own, 0);
            if (Rune.IsWhiteSpace(rune))
            {
                space = true;
                continue;
            }

            if (Rune.GetUnicodeCategory(rune) is UnicodeCategory.Control or UnicodeCategory.Format)
            {
                continue;
            }

            if (ArabicPresentationForms.JoiningTypeOf(rune.Value) == JoiningType.C)
            {
                skipped.Add(own);
                continue;
            }

            string? form = forms[start];
            bool next = form is "init" or "medi", before = form is "medi" or "fina", leftwards = (levels[start] & 1) == 1;
            string shown = leftwards && Bidi.Mirror(rune.Value) is var mirror && mirror != rune.Value ? char.ConvertFromUtf32(mirror) : own;
            seen.Add(new WrittenLetter(shown, form, marks, start) { After = [.. marks.Select(_ => shown.Length)], JoinsLeft = leftwards ? next : before, JoinsRight = leftwards ? before : next, SpaceLeft = space,
                Lone = form == "isol" && ArabicPresentationForms.JoiningTypeOf(rune.Value) == JoiningType.D && !(k > 0 && Written(letters[k - 1].Text)) && !(k + 1 < letters.Count && Written(letters[k + 1].Text)) });
            space = false;
        }

        var row = new WrittenRow(number, plain, rightToLeft, [.. seen], skipped);

        // Letters that always make one shape when they join (Unicode gives the pair a form of its own) are one letter.
        ArabicPresentationForms.Shape([.. letters.Select(l => Rune.GetRuneAt(l.Text, 0).Value)], out int[] from);
        if (from.Length < letters.Count)
        {
            var kept = from.Select(k => letters[k].Start).ToHashSet();
            row.Join([.. row.Letters.Select(l => !kept.Contains(l.Start))]);
        }

        return row;
    }

    /// <summary>
    /// Letters that the page sets as one piece made one letter: each of <paramref name="together"/> where its letters stand one
    /// after the other and join, the longest first.
    /// </summary>
    public void Join(IReadOnlyList<string> together)
    {
        var order = Letters.Select((l, i) => (Letter: l, Index: i)).OrderBy(l => l.Letter.Start).ToList();
        var merged = new bool[order.Count];
        for (int at = 0; at < order.Count;)
        {
            int taken = 1;
            foreach (string piece in together.OrderByDescending(t => t.Length))
            {
                // One after the other in the text (a drawn-out stroke between two letters parts them), each joined to the next.
                int n = 0, length = 0;
                while (at + n < order.Count && length < piece.Length && order[at + n].Letter is var l && l.Start == order[at].Letter.Start + length && piece.AsSpan(length).StartsWith(l.Text, StringComparison.Ordinal)
                       && (length + l.Text.Length == piece.Length || l.Form is "init" or "medi"))
                {
                    length += l.Text.Length;
                    n++;
                }

                if (length == piece.Length && n > 1)
                {
                    taken = n;
                    break;
                }
            }

            for (int k = 1; k < taken; k++)
            {
                merged[order[at + k].Index] = true;
            }

            at += taken;
        }

        if (merged.Contains(true))
        {
            Join(merged);
        }
    }

    /// <summary>
    /// The letters a font draws as one glyph made one letter:
    /// <paramref name="merged"/> tells for each letter whether it belongs to the glyph of the one before it in the text.
    /// </summary>
    public void Join(bool[] merged)
    {
        var kept = new List<WrittenLetter>();
        var byStart = Letters.Select((l, i) => (Letter: l, Merged: merged[i])).OrderBy(l => l.Letter.Start).ToList();
        for (int i = 0; i < byStart.Count; i++)
        {
            var letter = byStart[i].Letter;
            if (!byStart[i].Merged || kept.Count == 0)
            {
                kept.Add(letter);
                continue;
            }

            // The whole's form: joined before as its first letter is, after as its last.
            var first = kept[^1];
            bool before = first.Form is "medi" or "fina", next = letter.Form is "init" or "medi";
            string? form = first.Form is null || letter.Form is null ? null : before && next ? "medi" : before ? "fina" : next ? "init" : "isol";
            bool leftwards = Array.IndexOf(Letters, letter) < Array.IndexOf(Letters, Letters.First(l => l.Start == first.Start));
            kept[^1] = first with
            {
                Text = first.Text + letter.Text, Form = form, Marks = [.. first.Marks, .. letter.Marks], After = [.. first.After, .. letter.After.Select(a => a + first.Text.Length)],
                JoinsLeft = leftwards ? letter.JoinsLeft : first.JoinsLeft, JoinsRight = leftwards ? first.JoinsRight : letter.JoinsRight, SpaceLeft = leftwards ? letter.SpaceLeft : first.SpaceLeft,
            };
        }

        var place = Letters.Select((l, i) => (l.Start, i)).ToDictionary(p => p.Start, p => p.i);
        Letters = [.. kept.OrderBy(l => place[l.Start])];
    }
}
