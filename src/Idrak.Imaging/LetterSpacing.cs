// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// How far apart a page's letters are set, told from the gaps between them: the room each keeps on its left and on its right,
/// and the space between words. A gap is the room of the letter on its one side and of the letter on its other, and a space
/// where the text has one; which part is whose comes from each letter standing beside many others. Shares of the em.
/// </summary>
internal sealed class LetterSpacing
{
    // How much every letter's room is drawn to the usual one, in gaps: a letter seen once or twice says little. And the least
    // a letter keeps: one that leans or reaches over its neighbour.
    private const double Drawn = 2, Least = -0.3;

    private readonly Dictionary<(string Text, string? Form), (double Left, double Right)> _rooms = [];

    /// <summary>The usual room a letter keeps on one side.</summary>
    public double Usual { get; private init; }

    /// <summary>The space between words; null when no gap has one.</summary>
    public double? Space { get; private init; }

    /// <summary>The room a letter keeps on its left and right: its own, or the usual where its gaps do not say.</summary>
    public (double Left, double Right) Of(string text, string? form) => _rooms.TryGetValue((text, form), out var room) ? room : (Usual, Usual);

    /// <summary>The spacing of glyphs by their neighbours (<see cref="LabelledGlyph.Left"/>); null when none has any.</summary>
    /// <param name="found">The glyphs.</param>
    /// <param name="sizes">The size of each, in pixels an em.</param>
    public static LetterSpacing? Of(IReadOnlyList<LabelledGlyph> found, IReadOnlyList<double> sizes)
    {
        // Each gap once: as the glyph at its left tells it.
        var gaps = new List<((string, string?) Left, (string, string?) Right, double Gap, bool Space)>();
        for (int i = 0; i < found.Count; i++)
        {
            if (found[i].Right is { } beside)
            {
                gaps.Add(((found[i].Text, found[i].Form), (beside.Text, beside.Form), beside.Gap / sizes[i], beside.Space));
            }
        }

        var close = gaps.Where(g => !g.Space).ToList();
        if (close.Count < 2 * GlyphCopies.Fewest)
        {
            return null;
        }

        double usual = InkMeasure.Median([.. close.Select(g => g.Gap)]) / 2;
        var right = new Dictionary<(string, string?), double>();              // the room on a letter's right, and on its left
        var left = new Dictionary<(string, string?), double>();
        double space = 0;
        double Room(Dictionary<(string, string?), double> rooms, (string, string?) key) => rooms.GetValueOrDefault(key, usual);

        // In turn, each from what the others leave of the gaps.
        for (int round = 0; round < 6; round++)
        {
            var apart = gaps.Where(g => g.Space).Select(g => g.Gap - Room(right, g.Left) - Room(left, g.Right)).ToList();
            space = apart.Count > 0 ? InkMeasure.Median(apart) : 0;
            Tell(right, close.GroupBy(g => g.Left, g => g.Gap - Room(left, g.Right)));
            Tell(left, close.GroupBy(g => g.Right, g => g.Gap - Room(right, g.Left)));
        }

        void Tell(Dictionary<(string, string?), double> rooms, IEnumerable<IGrouping<(string, string?), double>> told)
        {
            foreach (var letter in told.ToList())
            {
                int count = letter.Count();
                rooms[letter.Key] = Math.Max(Least, (count * InkMeasure.Median([.. letter]) + Drawn * usual) / (count + Drawn));
            }
        }

        var spacing = new LetterSpacing { Usual = usual, Space = gaps.Any(g => g.Space) ? Math.Max(0, space) : null };
        foreach (var key in left.Keys.Union(right.Keys))
        {
            spacing._rooms[key] = (Room(left, key), Room(right, key));
        }

        return spacing;
    }
}
