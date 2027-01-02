// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// The strokes a hand joins its letters with, made to meet. A joined form written by itself keeps a long stroke where its
/// neighbour would stand, each at a height and slope of its own; put side by side, words are stretched and every join is a
/// step. Each side's stroke is found as the columns, from its end inwards, where the letter is that one stroke and nothing
/// else; what comes after is the letter's body and is never touched, nor are its dots. Of the stroke a short piece is kept
/// (<see cref="JoinSettings.Length"/>), and its two edges run on smoothly from where they leave the body to the height and
/// thickness this hand's strokes have where they end, level, the same for every letter: any two meet as one stroke. The
/// letter as a whole is moved up or down by the little that brings its strokes to that height, as in joined writing the
/// joins are the line the letters stand on, and one written on a slant, its strokes leaving it higher on one side than on
/// the other, is levelled by moving its columns up or down: upright strokes stay upright.
/// </summary>
internal static class JoinStrokes
{
    /// <summary>How joins are made: lengths, heights and thicknesses as shares of the em, up being positive.</summary>
    /// <param name="Length">How far from its body a letter's stroke reaches at most.</param>
    /// <param name="Height">How high the strokes meet, their middle.</param>
    /// <param name="Thick">How thick they are there, up and down.</param>
    internal readonly record struct JoinSettings(double Length, double Height, double Thick);

    /// <summary>One side's stroke, by column from its end inwards: its top and bottom edge in pixels above the baseline.</summary>
    /// <param name="Right">Whether it ends on the glyph's right.</param>
    /// <param name="End">Its last column, in the glyph's ink.</param>
    /// <param name="Top">Its top edge.</param>
    /// <param name="Bottom">Its bottom edge.</param>
    /// <param name="Free">How many of its columns nothing else of the letter hangs over by more than a little.</param>
    /// <param name="Blunt">Whether the letter's body goes on to its end: the one column is the body's, half a pen in from it.</param>
    internal sealed record Stroke(bool Right, int End, double[] Top, double[] Bottom, int Free, bool Blunt = false)
    {
        /// <summary>Its columns: where the body begins.</summary>
        public int Length => Top.Length;

        public double Middle(int k) => (Top[k] + Bottom[k]) / 2;

        public double Thick(int k) => Top[k] - Bottom[k];
    }

    // A stroke this long needs no shortening, one shorter than the other is given room to bend, in pens; the strokes a hand
    // joins its letters with add up to 1.6 to 5 pens between two letters in the joining fonts measured, 2.3 in the middle one.
    private const double Usual = 1.25, Least = 0.8;

    // Strokes longer than this, or whose ends lie further apart in height, were written one by one, not in words, in pens.
    private const double Long = 3, Apart = 0.2;

    // The most a letter is moved up or down to bring its strokes to where they meet, a share of the em, the most it is
    // levelled, rise over run, and how far its strokes run level at their ends, a share of the em.
    private const double MostMoved = 0.1, MostLevelled = 0.25, Level = 0.02;

    // The ink's edge between pixels.
    private const float Edge = 0.5f;

    /// <summary>The pen's width of a glyph, in pixels: twice its ink over its outline's length, which its runs count.</summary>
    public static double Pen(GlyphCoverage ink)
    {
        double sum = 0;
        int runs = 0;
        for (int y = 0; y < ink.Height; y++)
        {
            var row = ink.Row(y);
            for (int x = 0; x < row.Length; x++)
            {
                sum += row[x];
                runs += row[x] >= Edge && (x == 0 || row[x - 1] < Edge) ? 1 : 0;
            }
        }

        return runs == 0 ? 0 : 2 * sum / (Math.PI * runs);
    }

    /// <summary>The glyph's largest piece, apart from its dots and marks: true where a pixel is the piece's.</summary>
    public static bool[] Body(GlyphCoverage ink)
    {
        var grey = new byte[ink.Width * ink.Height];
        for (int i = 0; i < grey.Length; i++)
        {
            grey[i] = (byte)Math.Clamp((int)(255 - 255 * ink.Values.Span[i]), 0, 255);
        }

        var parts = InkParts.Find(grey, ink.Width, ink.Height, (int)(255 * (1 - Edge)) + 1);
        var body = new bool[grey.Length];
        int largest = -1;
        for (int p = 0; p < parts.Parts.Length; p++)
        {
            largest = largest < 0 || (long)parts.Parts[p].Width * parts.Parts[p].Height > (long)parts.Parts[largest].Width * parts.Parts[largest].Height ? p : largest;
        }

        foreach (var run in parts.Runs)
        {
            if (run.Part == largest)
            {
                body.AsSpan(run.Row * ink.Width + run.First, run.End - run.First).Fill(true);
            }
        }

        return body;
    }

    /// <summary>
    /// How a hand's strokes are made to meet: at the median height and thickness of the strokes where they will end.
    /// Null when they are left as written: <paramref name="length"/> is null and they are short and meet already.
    /// </summary>
    /// <param name="strokes">Every joined side's stroke, with the size its glyph was written at.</param>
    /// <param name="pen">The hand's pen, a share of the em.</param>
    /// <param name="length">How far a stroke reaches from its body, a share of the em; null: measured.</param>
    public static JoinSettings? Measure(IReadOnlyList<(Stroke Stroke, double Size)> strokes, double pen, double? length)
    {
        if (strokes.Count == 0 || pen <= 0)
        {
            return null;
        }

        static double Share(List<double> values, double share)
        {
            values.Sort();
            return values[(int)(share * (values.Count - 1))];
        }

        strokes = [.. strokes.Where(s => !s.Stroke.Blunt)];
        if (strokes.Count == 0)
        {
            return null;
        }

        var ends = strokes.Select(s => s.Stroke.Middle(Math.Min(s.Stroke.Length - 1, 2)) / s.Size).ToList();
        if (length is null && Share([.. strokes.Select(s => s.Stroke.Length / s.Size)], 0.5) <= Long * pen && Share(ends, 0.75) - Share(ends, 0.25) <= Apart * pen)
        {
            return null;
        }

        double reach = length ?? Usual * pen;
        var heights = new List<double>();
        var thicks = new List<double>();
        foreach (var (stroke, size) in strokes)
        {
            int at = Math.Max(0, stroke.Length - 1 - (int)Math.Round(reach * size));
            heights.Add(stroke.Middle(at) / size);
            thicks.Add(stroke.Thick(at) / size);
        }

        return new JoinSettings(reach, Share(heights, 0.5), Share(thicks, 0.5));
    }

    /// <summary>The stroke on one side of a glyph (<see cref="Stroke.Blunt"/> when its letter goes on to its very end), or null for a glyph without ink.</summary>
    /// <param name="glyph">The glyph.</param>
    /// <param name="right">Which side.</param>
    /// <param name="pen">The hand's pen, in the glyph's pixels.</param>
    public static Stroke? Find(LabelledGlyph glyph, bool right, double pen)
    {
        var ink = glyph.Ink;
        var body = Body(ink);
        int width = ink.Width, height = ink.Height, first = -1, last = -1;
        for (int x = 0; x < width; x++)
        {
            for (int y = 0; y < height; y++)
            {
                if (body[y * width + x])
                {
                    (first, last) = (first < 0 ? x : first, x);
                    break;
                }
            }
        }

        if (first < 0)
        {
            return null;
        }

        int end = right ? last : first, inward = right ? -1 : 1;
        double line = glyph.Baseline - glyph.Box.Y;
        var tops = new List<double>();
        var bottoms = new List<double>();
        int thin = 0;                                                          // the end's own columns, thinner than the stroke
        for (int k = 0; k <= (last - first) * 2 / 3; k++)
        {
            int x = end + k * inward, top = -1, bottom = -1, runs = 0;
            for (int y = 0; y < height; y++)
            {
                if (body[y * width + x])
                {
                    runs += y == 0 || !body[(y - 1) * width + x] ? 1 : 0;
                    (top, bottom) = (top < 0 ? y : top, y);
                }
            }

            if (runs != 1)
            {
                break;                                                         // another stroke over or under it: the body
            }

            // Its edges to a part of a pixel, where the ink passes a half.
            float Ink(int y) => (uint)y < (uint)height ? ink.Row(y)[x] : 0;
            double above = top - Math.Clamp((Ink(top) - Edge) / Math.Max(1e-3f, Ink(top) - Ink(top - 1)), 0, 1) + 0.5;
            double below = bottom + Math.Clamp((Ink(bottom) - Edge) / Math.Max(1e-3f, Ink(bottom) - Ink(bottom + 1)), 0, 1) + 0.5;
            double thick = below - above, middle = line - (above + below) / 2;

            // As thick as it has been so far: a low tooth adds little to it.
            double so = tops.Count < pen ? double.MaxValue : Usually(tops, bottoms) + 0.35 * pen;

            // As steep as over the last half pen's width: a stroke leaves a tooth or a bowl steeper than it runs on.
            int back = Math.Max(2, (int)Math.Round(0.5 * pen));
            bool turns = k > pen && tops.Count >= back && Math.Abs(middle - (tops[^back] + bottoms[^back]) / 2) > 0.55 * back;
            if (thick > Math.Min(1.75 * pen, so) || turns)
            {
                break;                                                         // it widens or turns: the body
            }

            if (tops.Count == 0 && thick < 0.6 * pen && k < pen)
            {
                thin++;
                continue;
            }

            tops.Add(line - above);
            bottoms.Add(line - below);
        }

        if (tops.Count < 2)
        {
            // The body's own column a little in from its end, for a stroke to start from.
            int at = end + (int)Math.Min(Math.Round(0.5 * pen), last - first) * inward, high = -1, low = -1;
            for (int y = 0; y < height; y++)
            {
                (high, low) = body[y * width + at] ? (high < 0 ? y : high, y) : (high, low);
            }

            return high < 0 ? null : new Stroke(right, at, [line - high], [line - low - 1], 1, Blunt: true);
        }

        // Its dots and marks: the stroke may not be cut so short that they stand over the next letter.
        int from = end + thin * inward, free = tops.Count;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int k = (x - from) * inward;
                if (k < free && !body[y * width + x] && ink.Row(y)[x] >= Edge && !Near(body, width, height, x, y))
                {
                    free = Math.Max(0, k + (int)(0.5 * pen));
                }
            }
        }

        return new Stroke(right, from, [.. tops], [.. bottoms], free);
    }

    // The middle thickness of the columns so far.
    private static double Usually(List<double> tops, List<double> bottoms)
    {
        var thick = tops.Zip(bottoms, (t, b) => t - b).ToList();
        thick.Sort();
        return thick[thick.Count / 2];
    }

    /// <summary>Whether a pixel is the soft edge of the body.</summary>
    public static bool Near(bool[] body, int width, int height, int x, int y)
    {
        for (int b = Math.Max(0, y - 1); b <= Math.Min(height - 1, y + 1); b++)
        {
            for (int a = Math.Max(0, x - 1); a <= Math.Min(width - 1, x + 1); a++)
            {
                if (body[b * width + a])
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>The strokes a glyph has on the sides it joins a neighbour on.</summary>
    public static List<Stroke> Of(LabelledGlyph glyph, bool left, bool right, double pen)
    {
        var strokes = new List<Stroke>();
        foreach (bool side in (ReadOnlySpan<bool>)[false, true])
        {
            if ((side ? right : left) && Find(glyph, side, pen) is { } stroke)
            {
                strokes.Add(stroke);
            }
        }

        return strokes;
    }

    // The glyph's columns moved up or down by `slant` for every column from the middle.
    private static LabelledGlyph Levelled(LabelledGlyph glyph, double slant, double middle)
    {
        int width = glyph.Ink.Width, pad = (int)Math.Ceiling(Math.Abs(slant) * width) + 1, height = glyph.Ink.Height + 2 * pad;
        var values = new float[width * height];
        for (int x = 0; x < width; x++)
        {
            double up = slant * (x + 0.5 - middle);                            // how much higher this column goes
            for (int y = 0; y < height; y++)
            {
                double from = y - pad + up;
                int row = (int)Math.Floor(from);
                float part = (float)(from - row);
                float Ink(int r) => (uint)r < (uint)glyph.Ink.Height ? glyph.Ink.Row(r)[x] : 0;
                values[y * width + x] = Ink(row) * (1 - part) + Ink(row + 1) * part;
            }
        }

        var box = new PixelBox(glyph.Box.X, glyph.Box.Y - pad, width, height);
        return new LabelledGlyph(glyph.Text, glyph.Form, new GlyphCoverage(values, width, height), box, glyph.Region.Union(box), glyph.Baseline, glyph.Size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
    }

    /// <summary>The glyph with its strokes on the sides it joins on made to meet its neighbours': shorter or longer, ending as <paramref name="join"/> says.</summary>
    public static LabelledGlyph Settled(LabelledGlyph glyph, bool left, bool right, JoinSettings join, double pen)
    {
        var strokes = Of(glyph, left, right, pen);
        if (strokes is [{ Blunt: false } a, { Blunt: false } b])
        {
            // A letter joined on both sides that leaves higher on the right was written on a slant.
            double ax = a.End + Held(a, pen), bx = b.End - Held(b, pen);
            if (bx - ax > pen)
            {
                double slant = (b.Middle(Held(b, pen)) - a.Middle(Held(a, pen))) / (bx - ax);
                glyph = Levelled(glyph, -Math.Clamp(slant, -MostLevelled, MostLevelled), (ax + bx) / 2);
                strokes = Of(glyph, left, right, pen);
            }
        }

        if (strokes.Count == 0)
        {
            return glyph;
        }

        // Moved by what brings its strokes, where they leave the body, to the height they meet at.
        var telling = strokes.Where(s => !s.Blunt).DefaultIfEmpty(strokes[0]);
        double moved = join.Height * glyph.Size - telling.Average(s => s.Middle(Held(s, pen)));
        moved = Math.Clamp(moved, -MostMoved * glyph.Size, MostMoved * glyph.Size);

        // Room for a stroke that ends higher, lower or further out than it was written.
        int pad = (int)Math.Ceiling(join.Length * glyph.Size + 2 * pen) + 2, width = glyph.Ink.Width + 2 * pad;
        double line = glyph.Baseline - glyph.Box.Y, upMost = strokes.Max(s => s.Top.Max()), lowest = strokes.Min(s => s.Bottom.Min());
        int above = Math.Max(0, (int)Math.Ceiling(Math.Max(upMost, (join.Height + join.Thick) * glyph.Size) + 2 * pen - line));
        int below = Math.Max(0, (int)Math.Ceiling(line - Math.Min(lowest, (join.Height - join.Thick) * glyph.Size) + 2 * pen - glyph.Ink.Height));
        int height = glyph.Ink.Height + above + below;
        var values = new float[width * height];
        for (int y = 0; y < glyph.Ink.Height; y++)
        {
            glyph.Ink.Row(y).CopyTo(values.AsSpan((y + above) * width + pad, glyph.Ink.Width));
        }

        var body = Body(glyph.Ink);
        line += above;
        foreach (var stroke in strokes)
        {
            Settle(values, width, height, pad, above, line, moved, body, glyph, stroke, join, pen);
        }

        var box = new PixelBox(glyph.Box.X - pad, glyph.Box.Y - above, width, height);
        return new LabelledGlyph(glyph.Text, glyph.Form, new GlyphCoverage(values, width, height), box, glyph.Region.Union(box), (float)(glyph.Baseline + moved), glyph.Size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
    }

    // Next to the body a little of the stroke stays as it was written, as it widens into the letter there: its last column
    // that does.
    private static int Held(Stroke stroke, double pen) => stroke.Length - 1 - Math.Min(stroke.Length - 1, (int)Math.Round(0.35 * pen));

    private static void Settle(float[] values, int width, int height, int left, int above, double line, double moved, bool[] body, LabelledGlyph glyph, Stroke stroke, JoinSettings join, double pen)
    {
        // Heights above the line the glyph was written on; it is moved as a whole afterwards.
        double size = glyph.Size, meet = join.Height * size - moved, thick = join.Thick * size;
        int hold = Held(stroke, pen), own = stroke.Length - 1 - hold;
        double top0 = stroke.Top[hold], bottom0 = stroke.Bottom[hold];
        if (stroke.Blunt)
        {
            // Out of the body where it is nearest to where the strokes meet.
            double middle = Math.Clamp(meet, Math.Min(bottom0 + thick / 2, (top0 + bottom0) / 2), Math.Max(top0 - thick / 2, (top0 + bottom0) / 2));
            (top0, bottom0) = (middle + thick / 2, middle - thick / 2);
        }

        var (topSlope, bottomSlope) = (Slope(stroke.Top, hold, pen), Slope(stroke.Bottom, hold, pen));         // by column towards the end

        // As long as it was written, but no longer than asked; longer where the height is far, as a stroke climbs no steeper
        // than about one in two; and no shorter than its dots allow.
        double most = join.Length * size - own, climb = Math.Abs(meet - (top0 + bottom0) / 2);
        double keep = Math.Max(Math.Min(hold, most), Math.Min(most, Least * pen - own));
        keep = Math.Max(Math.Max(keep, 1.8 * climb), Math.Max(stroke.Length - stroke.Free - own, 1.5)) + (stroke.Blunt ? 0.5 * pen : 0);
        int inward = stroke.Right ? -1 : 1, from = left + stroke.End + hold * inward;                          // the last column that stays

        // The stroke as written goes, from its end to there, with what broke off its tip: ink past its end, or as high as it.
        double high0 = line - above - stroke.Top.Max() - 0.6 * pen, low0 = line - above - stroke.Bottom.Min() + 0.6 * pen;
        for (int y = 0; y < glyph.Ink.Height && !stroke.Blunt; y++)
        {
            for (int x = 0; x < glyph.Ink.Width; x++)
            {
                if ((x + left - from) * inward < 0 && (body[y * glyph.Ink.Width + x] || Near(body, glyph.Ink.Width, glyph.Ink.Height, x, y)
                    || (x - stroke.End) * inward <= 0 && y >= high0 && y <= low0))
                {
                    values[(y + above) * width + x + left] = 0;
                }
            }
        }

        // Its edges run on from where they leave it to where the strokes meet, level.
        int columns = (int)Math.Ceiling(keep);
        double bend = Math.Max(1, keep - Level * size);                        // the last of it runs level, where it lies over its neighbour's
        for (int k = 1; k <= columns; k++)
        {
            int x = from - k * inward;
            if ((uint)x >= (uint)width)
            {
                break;
            }

            double t = Math.Min(1, k / bend), cover = Math.Clamp(keep - (k - 1), 0, 1);
            double top = Curve(top0, topSlope * bend, meet + thick / 2, t), bottom = Curve(bottom0, bottomSlope * bend, meet - thick / 2, t);
            double high = line - top, low = line - bottom;
            for (int y = Math.Max(0, (int)Math.Floor(high)); y < Math.Min(height, (int)Math.Ceiling(low)); y++)
            {
                ref float value = ref values[y * width + x];
                value = Math.Max(value, (float)(cover * Math.Clamp(Math.Min(y + 1, low) - Math.Max(y, high), 0, 1)));
            }
        }
    }

    // How an edge runs where the stroke leaves the body, by column towards the end, no steeper than one in one.
    private static double Slope(double[] edge, int hold, double pen)
    {
        int reach = Math.Min(hold, Math.Max(2, (int)Math.Round(pen)));
        if (reach < 1)
        {
            return 0;
        }

        // The line through the columns by least squares.
        double n = reach + 1, sx = 0, sy = 0, xx = 0, xy = 0;
        for (int k = 0; k <= reach; k++)
        {
            double y = edge[hold - k];
            (sx, sy, xx, xy) = (sx + k, sy + y, xx + k * k, xy + k * y);
        }

        return Math.Clamp((n * xy - sx * sy) / (n * xx - sx * sx), -1, 1);
    }

    // The cubic from one height and slope to another height, level there, t from 0 to 1.
    private static double Curve(double from, double slope, double to, double t)
    {
        double u = 1 - t;
        return (1 + 2 * t) * u * u * from + t * u * u * slope + t * t * (3 - 2 * t) * to;
    }
}
