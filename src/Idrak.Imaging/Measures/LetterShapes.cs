// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// What the letters of a page's ink look like, in any script, from their connected parts alone: how thick their strokes
/// are, thick against thin, how they lean, how wide the joined parts are and how much their heights differ. The same is
/// measured on text drawn in a font, so that the two compare.
/// </summary>
internal sealed class LetterShapes
{
    // A run longer than this many strokes is no stroke crossed but one followed.
    private const double Across = 2.2;

    private LetterShapes(int letters, double height, double stroke, double contrast, double slant, double wide, double spread) =>
        (Letters, Height, Stroke, Contrast, Slant, Wide, Spread) = (letters, height, stroke, contrast, slant, wide, spread);

    /// <summary>How many parts were letters (dots and marks aside).</summary>
    public int Letters { get; }

    /// <summary>The letters' height in pixels (<see cref="InkParts.LetterHeight"/>).</summary>
    public double Height { get; }

    /// <summary>The strokes' mean thickness in pixels.</summary>
    public double Stroke { get; }

    /// <summary>The upright strokes' thickness over the level ones'.</summary>
    public double Contrast { get; }

    /// <summary>How the upright strokes lean to the right, in degrees, the page's own turn taken out.</summary>
    public double Slant { get; }

    /// <summary>The middle part's width over its height: near 1 for letters apart, more where letters join.</summary>
    public double Wide { get; }

    /// <summary>How much the letters' heights differ: the middle half's spread over the middle height.</summary>
    public double Spread { get; }

    /// <summary>The letters of <paramref name="page"/>, on the first call and the same after it.</summary>
    public static LetterShapes Of(MeasuredPage page) => page.Shared(p => Of(PageInk.Of(p).Parts, PageInk.Of(p).Width, PageLines.Of(p).Slope));

    /// <summary>The letters of ink <paramref name="width"/> pixels wide whose lines climb by <paramref name="slope"/>.</summary>
    public static LetterShapes Of(InkParts ink, int width, double slope)
    {
        ReadOnlySpan<InkParts.Part> parts = ink.Parts;
        var owner = ink.Owner;
        var heights = new List<double>();
        var shapes = new List<double>();
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            if (owner[i] < 0 && ink.IsText(i) && 2 * p.Height >= ink.LetterHeight)
            {
                heights.Add(p.Height);
                shapes.Add((double)p.Width / p.Height);
            }
        }

        if (heights.Count == 0)
        {
            return new LetterShapes(0, 0, 0, 0, 0, 0, 0);
        }

        // The ink's area over the ends it has across and down: a stroke's thickness, whichever way it goes.
        long area = 0, across = 0;
        var runs = ink.Runs;
        foreach (ref readonly var run in runs)
        {
            if (ink.IsText(run.Part))
            {
                area += run.End - run.First;
                across++;
            }
        }

        var down = new long[256];                                              // upright runs by their length
        long uprights = Uprights(ink, width, down);
        double stroke = Math.Max(1, 1.1 * area / Math.Max(1, across + uprights));

        // Runs that cross a stroke, and how each moves from the row above.
        double level = 0, levels = 0, lean = 0, leans = 0;
        int most = (int)Math.Ceiling(Across * stroke), above = 0;
        for (int k = 0, row = -2, start = 0; k < runs.Length; k++)
        {
            ref readonly var run = ref runs[k];
            if (run.Row != row)
            {
                (above, start, row) = (run.Row == row + 1 ? start : k, k, run.Row);
            }

            int length = run.End - run.First;
            if (length > most || !ink.IsText(run.Part))
            {
                continue;
            }

            level += length;
            levels++;
            for (int a = above; a < start && runs[a].First < run.End; a++)
            {
                if (runs[a].End > run.First && runs[a].Part == run.Part && runs[a].End - runs[a].First <= most)
                {
                    double moved = 0.5 * (run.First + run.End - runs[a].First - runs[a].End);
                    if (Math.Abs(moved) <= 1.5)
                    {
                        lean += moved;
                        leans++;
                    }
                }
            }
        }

        double upright = 0, count = 0;
        for (int length = 1; length <= Math.Min(most, down.Length - 1); length++)
        {
            upright += length * (double)down[length];
            count += down[length];
        }

        heights.Sort();
        shapes.Sort();
        double middle = heights[heights.Count / 2];
        return new LetterShapes(heights.Count, ink.LetterHeight, stroke, levels == 0 || count == 0 ? 1 : level / levels / (upright / count),
            leans == 0 ? 0 : -Math.Atan(lean / leans + slope) * 180 / Math.PI, shapes[shapes.Count / 2], (heights[heights.Count * 3 / 4] - heights[heights.Count / 4]) / middle);
    }

    // The ink's upright runs, counted by length: each column's ink followed from row to row.
    private static long Uprights(InkParts ink, int width, long[] lengths)
    {
        var from = new int[width];
        var last = new int[width];
        Array.Fill(last, -2);
        long count = 0;
        foreach (ref readonly var run in ink.Runs)
        {
            if (!ink.IsText(run.Part))
            {
                continue;
            }

            for (int x = run.First; x < run.End; x++)
            {
                if (last[x] != run.Row - 1)
                {
                    if (last[x] >= 0)
                    {
                        lengths[Math.Min(lengths.Length - 1, last[x] - from[x] + 1)]++;
                    }

                    from[x] = run.Row;
                    count++;
                }

                last[x] = run.Row;
            }
        }

        for (int x = 0; x < width; x++)
        {
            if (last[x] >= 0)
            {
                lengths[Math.Min(lengths.Length - 1, last[x] - from[x] + 1)]++;
            }
        }

        return count;
    }

    /// <summary>The letters of <paramref name="text"/> drawn in <paramref name="face"/> at <paramref name="size"/> pixels an em, its lines <paramref name="apart"/> line heights from each other; null when the face shows none of it.</summary>
    public static LetterShapes? Drawn(IFontFace face, string text, float size, float apart = 1)
    {
        var block = TextLayout.Layout(text, new TextStyle(face, size) { LineSpacing = apart }, 40 * size);
        int width = (int)Math.Ceiling(block.Lines.Select(l => l.Width).DefaultIfEmpty(0).Max() + size), height = (int)Math.Ceiling(block.Height + size);
        if (block.Lines.Count == 0 || width <= size)
        {
            return null;
        }

        var ink = new float[width * height];
        TextRenderer.Draw(block, size / 2, size / 2, ink, width, height);
        var grey = new byte[ink.Length];
        for (int i = 0; i < grey.Length; i++)
        {
            grey[i] = (byte)(255 - Math.Clamp((int)(ink[i] * 255 + 0.5f), 0, 255));
        }

        var shapes = Of(InkParts.Find(grey, width, height, (int)(255 * InkImageOps.InkShare)), width, 0);
        return shapes.Letters == 0 ? null : shapes;
    }
}
