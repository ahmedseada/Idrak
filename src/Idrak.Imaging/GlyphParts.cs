// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Letters of print put together from parts of others. Print has one shape for several letters that differ in their dots
/// alone, and a letter has the same dots in each of its forms. So one that a page shows once or twice, and badly, takes its
/// body from a letter of the same body that it shows often, and keeps its own dots; one that is always written without its dots
/// in a form takes them from another of its forms. Whether two bodies are the same is told by laying them over each other:
/// nothing here names a letter.
/// </summary>
internal static class GlyphParts
{
    // How alike two letters are, apart from their dots, that have one body; and two forms of a letter enough to carry dots over.
    private const double SameBody = 0.8, SameLetter = 0.4;

    // The ink's edge, and the share of a piece that lies on a body for it to be the body's and no dot.
    private const float Edge = 0.5f;
    private const double On = 0.3;

    /// <summary>How many dots and small strokes stand apart from a glyph's body, its edge at a half: a tall piece is a stroke of the letter that broke off it.</summary>
    public static int Dots(LabelledGlyph glyph)
    {
        const double Tallest = 0.3, Slender = 2.1, Speck = 0.0005;
        int width = glyph.Ink.Width, count = 0;
        foreach (var piece in InkForm.Pieces(glyph.Ink.Values.Span, width, Edge).OrderByDescending(p => p.Count).Skip(1))
        {
            int tall = piece.Max(i => i / width) - piece.Min(i => i / width) + 1, wide = piece.Max(i => i % width) - piece.Min(i => i % width) + 1;
            count += piece.Count >= Speck * glyph.Size * glyph.Size && tall <= Tallest * glyph.Size && tall <= Slender * wide ? 1 : 0;
        }

        return count;
    }

    /// <summary>The likest of <paramref name="bodies"/> that has <paramref name="glyph"/>'s body, as its index, where the glyph lies on it and how alike they are; null when none has.</summary>
    /// <param name="glyph">The letter as it was scanned.</param>
    /// <param name="bodies">Others as they were scanned (null: not one to take).</param>
    public static (int Index, double Across, double Down, double Alike)? Body(LabelledGlyph glyph, IReadOnlyList<LabelledGlyph?> bodies)
    {
        (int, double, double, double)? best = null;
        double most = SameBody;
        for (int i = 0; i < bodies.Count; i++)
        {
            if (bodies[i] is not { } other || other.Size != glyph.Size)
            {
                continue;
            }

            // Laid over each other as they are, then again without what lies apart from the other's body.
            var (body, _) = Parted(other);
            var place = GlyphCopies.Place(body, glyph);
            var own = Kept(glyph, Where(glyph, body, place.Across, place.Down, on: true));
            place = GlyphCopies.Place(body, own);
            if (place.Alike > most)
            {
                (most, best) = (place.Alike, (i, place.Across, place.Down, place.Alike));
            }
        }

        return best;
    }

    /// <summary><paramref name="body"/>'s body with the dots of <paramref name="glyph"/>, which lies on it moved by so many pixels; null where the glyph has none apart from it.</summary>
    /// <param name="glyph">The letter, its edge at a half.</param>
    /// <param name="body">The one its body is taken from, its edge at a half.</param>
    /// <param name="across">How far the glyph is moved to the right to lie on it.</param>
    /// <param name="down">How far it is moved down.</param>
    /// <param name="dots">Whether it must have dots.</param>
    public static LabelledGlyph? Joined(LabelledGlyph glyph, LabelledGlyph body, double across, double down, bool dots)
    {
        var (own, _) = Parted(body);
        bool[] apart = Where(glyph, own, across, down, on: false);
        return dots && !apart.Contains(true) ? null : Together(glyph, own, Kept(glyph, apart), across, down);
    }

    /// <summary><paramref name="glyph"/> with the dots <paramref name="other"/>, another form of the same letter, has; null when the two are too unlike to tell where they go.</summary>
    /// <param name="glyph">The letter, its edge at a half.</param>
    /// <param name="scanned">The same as it was scanned.</param>
    /// <param name="other">The other form, its edge at a half.</param>
    /// <param name="otherScanned">The same as it was scanned.</param>
    public static LabelledGlyph? Dotted(LabelledGlyph glyph, LabelledGlyph scanned, LabelledGlyph other, LabelledGlyph otherScanned)
    {
        var (_, dots) = Parted(other);
        if (dots is null || glyph.Size != other.Size)
        {
            return null;
        }

        var (body, _) = Parted(otherScanned);
        var place = GlyphCopies.Place(scanned, body);
        return place.Alike < SameLetter ? null : Together(glyph, glyph, dots, place.Across, place.Down);
    }

    // A glyph's body, its piece that takes most room, and all else; null for none.
    private static (LabelledGlyph Body, LabelledGlyph? Dots) Parted(LabelledGlyph glyph)
    {
        bool[] body = Soft(JoinStrokes.Body(glyph.Ink), glyph.Ink.Width, (int)Math.Ceiling(0.02 * glyph.Size));
        bool[] rest = [.. body.Select(b => !b)];
        var values = glyph.Ink.Values.Span;
        bool any = false;
        for (int i = 0; i < rest.Length && !any; i++)
        {
            any = rest[i] && values[i] >= Edge;
        }

        return (Kept(glyph, body), any ? Kept(glyph, rest) : null);
    }

    // The places of a glyph's pieces that lie on a body, or apart from it, the glyph moved by so many pixels.
    private static bool[] Where(LabelledGlyph glyph, LabelledGlyph body, double across, double down, bool on)
    {
        int width = glyph.Ink.Width, dx = (int)Math.Round(across) + glyph.Box.X - body.Box.X, dy = (int)Math.Round(down + glyph.Box.Y - glyph.Baseline - (body.Box.Y - body.Baseline)), reach = (int)Math.Ceiling(0.05 * glyph.Size);
        bool[] near = Soft([.. body.Ink.Values.ToArray().Select(v => v >= Edge)], body.Ink.Width, reach);
        var places = new bool[width * glyph.Ink.Height];
        foreach (var piece in InkForm.Pieces(glyph.Ink.Values.Span, width, 0.35f))
        {
            int lies = piece.Count(i => (uint)(i % width + dx) < (uint)body.Ink.Width && (uint)(i / width + dy) < (uint)body.Ink.Height && near[(i / width + dy) * body.Ink.Width + i % width + dx]);
            if (lies >= On * piece.Count == on)
            {
                piece.ForEach(i => places[i] = true);
            }
        }

        return Soft(places, width, (int)Math.Ceiling(0.03 * glyph.Size));
    }

    // Places and those within reach of them.
    private static bool[] Soft(bool[] places, int width, int reach) => GlyphCopies.Near([.. places.Select(p => p ? 1f : 0f)], width, places.Length / width, reach);

    // A glyph with the ink of some places only.
    private static LabelledGlyph Kept(LabelledGlyph glyph, bool[] places)
    {
        float[] ink = glyph.Ink.Values.ToArray();
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = places[i] ? ink[i] : 0;
        }

        return With(glyph, ink, glyph.Ink.Width, glyph.Ink.Height, glyph.Box, glyph.Baseline);
    }

    // Two glyphs' ink on one sheet, the second moved by so many pixels, as `of`.
    private static LabelledGlyph Together(LabelledGlyph of, LabelledGlyph first, LabelledGlyph second, double across, double down)
    {
        int dx = (int)Math.Round(across) + second.Box.X - first.Box.X, dy = (int)Math.Round(down + second.Box.Y - second.Baseline - (first.Box.Y - first.Baseline));
        int x0 = Math.Min(0, dx), y0 = Math.Min(0, dy), width = Math.Max(first.Ink.Width, dx + second.Ink.Width) - x0, height = Math.Max(first.Ink.Height, dy + second.Ink.Height) - y0;
        var ink = new float[width * height];
        void Lay(LabelledGlyph glyph, int x, int y)
        {
            for (int r = 0; r < glyph.Ink.Height; r++)
            {
                var from = glyph.Ink.Row(r);
                var to = ink.AsSpan((r + y) * width + x, from.Length);
                for (int c = 0; c < to.Length; c++)
                {
                    to[c] = Math.Max(to[c], from[c]);
                }
            }
        }

        Lay(first, -x0, -y0);
        Lay(second, dx - x0, dy - y0);
        return With(of, ink, width, height, new PixelBox(first.Box.X + x0, first.Box.Y + y0, width, height), first.Baseline);
    }

    private static LabelledGlyph With(LabelledGlyph of, float[] ink, int width, int height, PixelBox box, float baseline) =>
        new(of.Text, of.Form, new GlyphCoverage(ink, width, height), box, box, baseline, of.Size) { Confidence = of.Confidence, Doubt = of.Doubt, Cell = of.Cell };
}
