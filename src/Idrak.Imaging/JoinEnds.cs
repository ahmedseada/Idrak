// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Where the strokes a letter joins its neighbours with end, across its box in pixels; null on a side it joins nothing on. A
/// letter cut out of a word ends where its neighbour began, at a place that is a little different each time. Its strokes are
/// drawn out past that before copies are laid together and the scan's blur is undone, both of which wear ends away
/// (<see cref="Drawn"/>), and cut straight at last, a little past where they meet (<see cref="Trimmed"/>).
/// </summary>
/// <param name="Left">Where its stroke ends on its left.</param>
/// <param name="Right">Where its stroke ends on its right.</param>
internal readonly record struct JoinEnds(double? Left, double? Right)
{
    // How far strokes are drawn out, in ems; how deep in from its end a stroke's own columns are looked at; the share of the
    // darkest of them a column must have to be the stroke's and not its worn tip; and the ink that counts.
    private const double Out = 0.16, Deep = 0.05;

    // How deep in from a cut a neighbour's sliver goes at the most, a share of the em: less than a dot is wide.
    private const double Sliver = 0.075;
    private const float Full = 0.9f, Inked = 0.35f;

    /// <summary>Where a print's letters join: how high the middle of their strokes is above the line and how thick they are, shares of the em.</summary>
    /// <param name="Middle">The strokes' middle.</param>
    /// <param name="Thick">Their thickness.</param>
    internal readonly record struct Joint(double Middle, double Thick)
    {
        /// <summary>The rows of a glyph a stroke there takes, with a little to spare.</summary>
        public (double Top, double Bottom) Rows(LabelledGlyph glyph, double size, double spare)
        {
            double middle = glyph.Baseline - glyph.Box.Y - Middle * size, half = (0.5 + spare) * Thick * size;
            return (middle - half, middle + half);
        }
    }

    /// <summary>Where letters join, from the ends of all their joined sides: most end in the one stroke that runs on into the next.</summary>
    /// <param name="sides">Each joined glyph, the size it was written at and the sides it joins on.</param>
    public static Joint Of(IReadOnlyList<(LabelledGlyph Glyph, double Size, (bool Left, bool Right) Joins)> sides)
    {
        var middles = new List<double>();
        var thicks = new List<double>();
        foreach (var (glyph, size, joins) in sides)
        {
            foreach (bool right in (ReadOnlySpan<bool>)[false, true])
            {
                if (!(right ? joins.Right : joins.Left))
                {
                    continue;
                }

                // A little in from where its ink ends, past its soft edge: the lowest run of ink there.
                int width = glyph.Ink.Width, height = glyph.Ink.Height, deep = (int)Math.Ceiling(0.04 * size), outer = right ? width - 1 : 0, step = right ? -1 : 1;
                while ((uint)outer < (uint)width && !Enumerable.Range(0, height).Any(r => glyph.Ink.Row(r)[outer] >= Inked))
                {
                    outer += step;
                }

                int x = Math.Clamp(outer + step * deep, 0, width - 1), y = height - 1;
                while (y >= 0 && glyph.Ink.Row(y)[x] < Inked)
                {
                    y--;
                }

                int bottom = y;
                while (y >= 0 && glyph.Ink.Row(y)[x] >= Inked)
                {
                    y--;
                }

                if (bottom >= 0)
                {
                    middles.Add((glyph.Baseline - glyph.Box.Y - (y + bottom + 2) / 2.0) / size);
                    thicks.Add((bottom - y) / size);
                }
            }
        }

        return middles.Count == 0 ? default : new Joint(InkMeasure.Median(middles), InkMeasure.Median(thicks));
    }

    /// <summary><paramref name="glyph"/> at <paramref name="size"/> pixels an em, its strokes drawn out on the sides it joins on.</summary>
    /// <param name="glyph">The glyph, as it was cut.</param>
    /// <param name="size">The size it was written at.</param>
    /// <param name="joins">The sides it joins a neighbour on.</param>
    /// <param name="joint">Where the print's letters join.</param>
    /// <param name="ends">Where its strokes were cut, across the glyph given back.</param>
    public static LabelledGlyph Drawn(LabelledGlyph glyph, double size, (bool Left, bool Right) joins, Joint joint, out JoinEnds ends)
    {
        ends = default;
        var ink = glyph.Ink;
        int width = ink.Width, height = ink.Height, more = (int)Math.Ceiling(Out * size);

        // The ink at the height letters join at: a body that goes on to the cut, or a dot or mark there, is not the stroke.
        var (high, low) = joint.Rows(glyph, size, spare: 0.5);
        int top = Math.Clamp((int)Math.Floor(high), 0, height - 1), bottom = Math.Clamp((int)Math.Ceiling(low), 0, height - 1);
        float Peak(int x)
        {
            float most = 0;
            for (int y = top; y <= bottom; y++)
            {
                most = Math.Max(most, ink.Row(y)[x]);
            }

            return most;
        }

        int first = 0, last = width - 1;
        while (first < width && Peak(first) < Inked)
        {
            first++;
        }

        while (last > first && Peak(last) < Inked)
        {
            last--;
        }

        if (joins is (false, false) || joint.Thick <= 0 || first >= width)
        {
            ends = new JoinEnds(joins.Left ? 0 : null, joins.Right ? width : null);
            return new LabelledGlyph(glyph.Text, glyph.Form, ink, glyph.Box, glyph.Region, glyph.Baseline, (float)size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
        }

        if (Slices(ink, size, top, bottom, joins.Left ? first : null, joins.Right ? last : null) is { } own)
        {
            ink = own;
        }

        // The stroke's column: of those next to its end the outermost that is as dark as they get; where the letter's body goes
        // on to the cut, only as much of it as a stroke has.
        int deep = Math.Min(Math.Max(1, (int)(Deep * size)), Math.Max(0, last - first) / 3);
        float[] Column(int end, int inward)
        {
            var peaks = Enumerable.Range(0, deep + 1).Select(k => Peak(end + k * inward)).ToArray();
            int at = end + Array.FindIndex(peaks, p => p >= Full * peaks.Max()) * inward, from = top, to = bottom;

            // Its run of ink nearest to where strokes meet, with its soft edges: a dot over or under it is another's.
            double middle = (high + low) / 2;
            int core = Enumerable.Range(top, bottom - top + 1).Where(y => ink.Row(y)[at] >= Inked).DefaultIfEmpty(top).MinBy(y => Math.Abs(y + 0.5 - middle));
            (from, to) = (core, core);
            while (from > top && ink.Row(from - 1)[at] >= Inked)
            {
                from--;
            }

            while (to < bottom && ink.Row(to + 1)[at] >= Inked)
            {
                to++;
            }

            if (to - from + 1 > 1.6 * joint.Thick * size)
            {
                var (upper, lower) = joint.Rows(glyph, size, spare: 0);
                (from, to) = (Math.Max(top, (int)Math.Round(upper)), Math.Min(bottom, (int)Math.Round(lower) - 1));
            }
            else
            {
                while (from > 0 && ink.Row(from - 1)[at] > 0 && ink.Row(from - 1)[at] <= ink.Row(from)[at])
                {
                    from--;
                }

                while (to < height - 1 && ink.Row(to + 1)[at] > 0 && ink.Row(to + 1)[at] <= ink.Row(to)[at])
                {
                    to++;
                }
            }

            var column = new float[height];
            for (int y = from; y <= to; y++)
            {
                column[y] = ink.Row(y)[at];
            }

            return column;
        }

        int wider = width + 2 * more;
        var values = new float[wider * height];
        for (int y = 0; y < height; y++)
        {
            ink.Row(y).CopyTo(values.AsSpan(y * wider + more, width));
        }

        // The body's own edge may be softer than where it was cut: the stroke starts at its column.
        void Draw(int from, int to, float[] column)
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = from; x < to; x++)
                {
                    ref float at = ref values[y * wider + x];
                    at = Math.Max(at, column[y]);
                }
            }
        }

        if (joins.Left)
        {
            Draw(first, first + more + 1, Column(first, 1));
        }

        if (joins.Right)
        {
            Draw(last + more, last + more + more, Column(last, -1));
        }

        ends = new JoinEnds(joins.Left ? first + more : null, joins.Right ? last + more + 1 : null);
        var box = new PixelBox(glyph.Box.X - more, glyph.Box.Y, wider, height);
        return new LabelledGlyph(glyph.Text, glyph.Form, new GlyphCoverage(values, wider, height), box, glyph.Region.Union(box), glyph.Baseline, (float)size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
    }

    // The ink without what a cut left of the neighbour: ink over or under the stroke that starts at the cut and goes no deeper than
    // a sliver (the edge of its stem, the start of its tail). What goes on into the letter is the letter's. Null where there is none.
    private static GlyphCoverage? Slices(GlyphCoverage ink, double size, int top, int bottom, int? left, int? right)
    {
        const float Any = 0.15f;
        int width = ink.Width, height = ink.Height, deep = (int)(Sliver * size);
        float[]? values = null;
        var seen = new bool[width * height];
        var open = new Stack<(int X, int Y)>();
        var places = new List<(int X, int Y)>();
        foreach (var (end, inward) in new[] { (left, 1), (right, -1) })
        {
            if (end is not { } cut)
            {
                continue;
            }

            for (int start = 0; start < height; start++)
            {
                if (start >= top && start <= bottom || seen[start * width + cut] || ink.Row(start)[cut] < Any)
                {
                    continue;
                }

                places.Clear();
                seen[start * width + cut] = true;
                open.Push((cut, start));
                int reach = 0;
                while (open.TryPop(out var at))
                {
                    places.Add(at);
                    reach = Math.Max(reach, (at.X - cut) * inward);
                    for (int y = Math.Max(0, at.Y - 1); y <= Math.Min(height - 1, at.Y + 1); y++)
                    {
                        for (int x = Math.Max(0, at.X - 1); x <= Math.Min(width - 1, at.X + 1); x++)
                        {
                            if ((y < top || y > bottom) && !seen[y * width + x] && ink.Row(y)[x] >= Any)
                            {
                                seen[y * width + x] = true;
                                open.Push((x, y));
                            }
                        }
                    }
                }

                if (reach < deep)
                {
                    values ??= ink.Values.ToArray();
                    places.ForEach(p => values[p.Y * width + p.X] = 0);
                }
            }
        }

        return values is null ? null : new GlyphCoverage(values, width, height);
    }

    /// <summary>The glyph with its strokes cut straight where they end and <paramref name="past"/> pixels on; what is not at their height may reach further.</summary>
    public LabelledGlyph Trimmed(LabelledGlyph glyph, Joint joint, double past)
    {
        if (Left is null && Right is null || joint.Thick <= 0)
        {
            return glyph;
        }

        float[] values = glyph.Ink.Values.ToArray();
        int width = glyph.Ink.Width, height = glyph.Ink.Height;
        var (high, low) = joint.Rows(glyph, glyph.Size, spare: 0.75);
        for (int y = Math.Max(0, (int)Math.Floor(high)); y <= Math.Min(height - 1, (int)Math.Ceiling(low)); y++)
        {
            for (int x = 0; x < width; x++)
            {
                double held = Math.Min(Left is { } left ? x + 1 - (left - past) : 1, Right is { } right ? right + past - x : 1);
                values[y * width + x] *= (float)Math.Clamp(held, 0, 1);
            }
        }

        return new LabelledGlyph(glyph.Text, glyph.Form, new GlyphCoverage(values, width, height), glyph.Box, glyph.Region, glyph.Baseline, glyph.Size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
    }
}
