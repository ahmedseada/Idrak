// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Vision;

/// <summary>What the glyph sources ask of written shapes: the pen's width, how alike two shapes are, and which of a character's copies does not look like the others.</summary>
internal static class InkShapes
{
    // Shapes are compared on squares of this many places a side.
    private const int Side = 24;

    /// <summary>
    /// The width of the strokes of <paramref name="pieces"/>, in pixels: twice their area over their outline's length, which
    /// their runs count (an outline crosses a row at each run's two ends, and pi / 2 times as long as it crosses rows when
    /// it runs in every direction alike). 1 at the least. <paramref name="counts"/>: which pieces are the pen's (all).
    /// </summary>
    public static double PenWidth(InkPieces pieces, Func<int, bool>? counts = null)
    {
        long area = 0, runs = 0;
        for (int p = 0; p < pieces.Count; p++)
        {
            if (pieces.Areas[p] >= 8 && counts?.Invoke(p) != false)
            {
                area += pieces.Areas[p];
                runs += pieces.Runs(p).Length;
            }
        }

        return runs == 0 ? 1 : Math.Max(1, 2.0 * area / (Math.PI * runs));
    }

    /// <summary>
    /// How thick the strokes of some <paramref name="pieces"/> are, whichever way they run, in pixels: at each of their
    /// pixels the shortest of the four runs of ink through it (across, down and both diagonals), the middle one of all.
    /// Unlike <see cref="PenWidth"/> it holds for a single letter, whose strokes may all run one way. 0 for no pieces.
    /// </summary>
    public static double Thickness(InkPieces pieces, IReadOnlyList<int> which)
    {
        if (which.Count == 0)
        {
            return 0;
        }

        const float Slant = 1.41421356f;
        var box = pieces.Boxes[which[0]];
        for (int i = 1; i < which.Count; i++)
        {
            box = box.Union(pieces.Boxes[which[i]]);
        }

        // One pixel of paper around, so runs end inside.
        int width = box.Width + 2, height = box.Height + 2, size = width * height;
        int[] run = ArrayPool<int>.Shared.Rent(size);
        float[] least = ArrayPool<float>.Shared.Rent(size), thick = ArrayPool<float>.Shared.Rent(size);
        try
        {
            Array.Fill(least, float.MaxValue, 0, size);
            Array.Clear(thick, 0, size);
            foreach (int p in which)
            {
                foreach (var row in pieces.Runs(p))
                {
                    thick.AsSpan((row.Y - box.Y + 1) * width + row.X0 - box.X + 1, row.Length).Fill(1);
                }
            }

            foreach (var (back, step) in (ReadOnlySpan<(int, float)>)[(1, 1f), (width, 1f), (width + 1, Slant), (width - 1, Slant)])
            {
                // How far the run goes on behind each pixel, then its whole length handed back from its last pixel.
                for (int i = 0; i < size; i++)
                {
                    run[i] = thick[i] > 0 ? 1 + (i >= back ? run[i - back] : 0) : 0;
                }

                for (int i = size - 1; i >= 0; i--)
                {
                    if (run[i] > 0)
                    {
                        run[i] = i + back < size && run[i + back] > 0 ? run[i + back] : run[i];
                        least[i] = Math.Min(least[i], run[i] * step);
                    }
                }
            }

            int count = 0;
            for (int i = 0; i < size; i++)
            {
                if (thick[i] > 0)
                {
                    least[count++] = least[i];
                }
            }

            least.AsSpan(0, count).Sort();
            return count > 0 ? least[count / 2] : 0;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(run);
            ArrayPool<float>.Shared.Return(least);
            ArrayPool<float>.Shared.Return(thick);
        }
    }

    /// <summary>
    /// The glyphs with a doubt where a character written three times or more has a copy unlike the others: its likeness to
    /// them under <paramref name="least"/> while theirs to each other is not.
    /// </summary>
    public static List<LabelledGlyph> Doubted(List<LabelledGlyph> glyphs, float least)
    {
        if (least <= 0)
        {
            return glyphs;
        }

        foreach (var copies in glyphs.Select((g, i) => (Glyph: g, Index: i)).GroupBy(g => (g.Glyph.Text, g.Glyph.Form)).Where(g => g.Count() >= 3).ToList())
        {
            var list = copies.ToList();
            var likeness = Likenesses([.. list.Select(c => c.Glyph)]);
            double usual = Median(likeness);
            for (int i = 0; i < list.Count; i++)
            {
                if (likeness[i] < least && usual >= least)
                {
                    glyphs[list[i].Index] = list[i].Glyph with
                    {
                        Doubt = list[i].Glyph.Doubt ?? "it does not look like the character's other copies", Confidence = Math.Min(list[i].Glyph.Confidence, 0.5f),
                    };
                }
            }
        }

        return glyphs;
    }

    /// <summary>Each glyph's median likeness to the others.</summary>
    public static double[] Likenesses(IReadOnlyList<LabelledGlyph> glyphs)
    {
        var shapes = glyphs.Select(Shape).ToArray();
        var likeness = new double[glyphs.Count];
        for (int i = 0; i < likeness.Length; i++)
        {
            likeness[i] = Median([.. Enumerable.Range(0, shapes.Length).Where(j => j != i).Select(j => Likeness(shapes[i], shapes[j]))]);
        }

        return likeness;
    }

    /// <summary>How alike two shapes (<see cref="Shape(GlyphCoverage)"/>) are, 0 to 1: the ink both have over the ink either has.</summary>
    public static double Likeness(float[] a, float[] b)
    {
        double both = 0, either = 0;
        for (int i = 0; i < a.Length; i++)
        {
            both += Math.Min(a[i], b[i]);
            either += Math.Max(a[i], b[i]);
        }

        return either > 0 ? both / either : 0;
    }

    /// <summary>
    /// A glyph's shape for comparing: its ink on a square of places, its middle in the middle and its longer side filling
    /// it, spread to the places around so that strokes a little apart still count as alike.
    /// </summary>
    public static float[] Shape(LabelledGlyph glyph) => Shape(glyph.Ink);

    /// <summary><see cref="Shape(LabelledGlyph)"/> of coverage.</summary>
    public static float[] Shape(GlyphCoverage ink)
    {
        var box = ink.InkBox;
        var shape = new float[Side * Side];
        if (box.Width == 0)
        {
            return shape;
        }

        double scale = (Side - 4) / (double)Math.Max(box.Width, box.Height), left = (Side - box.Width * scale) / 2, top = (Side - box.Height * scale) / 2;
        for (int y = 0; y < box.Height; y++)
        {
            var row = ink.Row(box.Y + y).Slice(box.X, box.Width);
            int j = Math.Clamp((int)(top + (y + 0.5) * scale), 0, Side - 1);
            for (int x = 0; x < row.Length; x++)
            {
                if (row[x] > 0)
                {
                    int i = Math.Clamp((int)(left + (x + 0.5) * scale), 0, Side - 1);
                    shape[j * Side + i] = Math.Max(shape[j * Side + i], row[x]);
                }
            }
        }

        // Each place takes three quarters of the most around it.
        var spread = new float[shape.Length];
        for (int j = 0; j < Side; j++)
        {
            for (int i = 0; i < Side; i++)
            {
                float most = shape[j * Side + i];
                for (int b = Math.Max(0, j - 1); b <= Math.Min(Side - 1, j + 1); b++)
                {
                    for (int a = Math.Max(0, i - 1); a <= Math.Min(Side - 1, i + 1); a++)
                    {
                        most = Math.Max(most, 0.75f * shape[b * Side + a]);
                    }
                }

                spread[j * Side + i] = most;
            }
        }

        return spread;
    }

    /// <summary>The middle value (the higher of the two of an even count); 0 for none.</summary>
    public static double Median(double[] values)
    {
        var sorted = values.ToArray();
        Array.Sort(sorted);
        return sorted.Length == 0 ? 0 : sorted[sorted.Length / 2];
    }
}
