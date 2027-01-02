// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// What a scan does to print, and its undoing. A scan spreads every edge a little: a stroke thinner than the spread comes out
/// wider than it is and paler, a hair line so pale that an outline at one level loses it while the thick strokes beside it
/// grow. What it does not change is how much ink a letter has. So the letter that was scanned is looked for as black strokes on
/// white that, spread so, give the ink scanned (<see cref="Undone"/>), its edges where the black is as much as the ink and each
/// part is cut by its own darkness: a dot or a hair line that the scan left at a third of its black comes back. How far
/// the scan spread the print, and how dark its black came out, are told from many of its letters together (<see cref="Of"/>).
/// </summary>
/// <param name="Spread">How far an edge was spread: a normal spread's standard deviation, a share of the em.</param>
/// <param name="Black">How dark black came out: a wide black place's ink.</param>
internal readonly record struct ScanBlur(double Spread, double Black)
{
    /// <summary>Whether the letters are single copies and not several laid together.</summary>
    public bool One { get; init; }

    // How often the ink is set right by what is still missing of the scan's.
    private const int Rounds = 20, RoundsOne = 6;

    // How much smoothing follows, a share of the spread: one copy has the page's grain, several laid together hardly any.
    private const double Smooth = 0.2, SmoothOne = 0.5;

    // How close ink is that tells how dark ink gets at a place, a share of the em, and the levels an edge may be at.
    private const double Close = 0.05;
    private const float Lowest = 0.1f, Highest = 0.9f;

    // The largest speck, a share of the pen's square.
    private const double Speck = 0.4;

    // How many letters the scan is told from, and the largest spread there is, a share of the em.
    private const int Letters = 24;
    private const double Most = 0.08;

    // By how much the spread and the black are tried larger and smaller, from the first time to the last (as logarithms).
    private const double Widest = 0.24, Narrowest = 0.02;

    /// <summary>No scan: ink as it is.</summary>
    public static ScanBlur None => new(0, 1);

    /// <summary>
    /// The scan that made letters' ink what it is: the one under which the letters it gives back, scanned again, are nearest to
    /// the scan, place by place. A little more spread or less black looks much the same on one stroke; corners, dots and
    /// strokes of every width together tell them apart.
    /// </summary>
    /// <param name="letters">Letters of one print, each with where its strokes end.</param>
    /// <param name="one">Whether they are single copies and not several laid together.</param>
    /// <param name="threads">The threads it may use.</param>
    public static ScanBlur Of(IReadOnlyList<(LabelledGlyph Glyph, JoinEnds Ends)> letters, bool one, int threads)
    {
        if (letters.Count == 0)
        {
            return None;
        }

        // Spread over all of them, so that no one kind of letter tells it.
        int count = Math.Min(Letters, letters.Count);
        var some = Enumerable.Range(0, count).Select(k => letters[(int)((long)k * letters.Count / count)]).ToArray();
        double[] slopes = [.. some.Select(l => Slope(l.Glyph.Ink.Values.Span, l.Glyph.Ink.Width) * l.Glyph.Size)];
        double black = InkMeasure.Median([.. some.Select(l => Darkness(l.Glyph.Ink.Values.Span)).OrderDescending().Take((count + 3) / 4)]);
        var (spread, dark) = (Math.Log(Math.Clamp(black / (Math.Sqrt(2 * Math.PI) * Math.Max(1e-6, InkMeasure.Median([.. slopes]))), 0.002, Most)), Math.Log(black));
        var off = new double[count];
        double Off(double s, double b)
        {
            var tried = new ScanBlur(PortableMath.Exp(s), PortableMath.Exp(b)) { One = one };
            if (tried.Spread > Most || tried.Black is < 0.3 or > 2)
            {
                return double.MaxValue;
            }

            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, threads) }, i => off[i] = tried.Off(some[i].Glyph, some[i].Ends));
            return off.Sum();
        }

        // From step to smaller step, each time to the best of the places around.
        double least = Off(spread, dark);
        for (double step = Widest; step > Narrowest; step /= 2)
        {
            for (bool better = true; better;)
            {
                better = false;
                foreach (var (ds, db) in ((double, double)[])[(1, 0), (-1, 0), (0, 0.5), (0, -0.5), (1, 0.5), (-1, -0.5)])
                {
                    double there = Off(spread + ds * step, dark + db * step);
                    if (there < least)
                    {
                        (least, spread, dark, better) = (there, spread + ds * step, dark + db * step, true);
                        break;
                    }
                }
            }
        }

        return new ScanBlur(PortableMath.Exp(spread), PortableMath.Exp(dark)) { One = one };
    }

    // How far a glyph's ink is from its black scanned again, a share of its ink (squares), between its strokes' ends.
    private double Off(LabelledGlyph glyph, JoinEnds ends)
    {
        float[] again = Again(glyph, out int width, out int room);
        double first = (ends.Left + room) ?? 0, last = (ends.Right + room) ?? width, off = 0, all = 0;
        int height = again.Length / width;
        for (int y = 0; y < height; y++)
        {
            var own = (uint)(y - room) < (uint)glyph.Ink.Height ? glyph.Ink.Row(y - room) : default;
            for (int x = Math.Max(0, (int)first); x < Math.Min(width, last); x++)
            {
                double scanned = (uint)(x - room) < (uint)own.Length ? own[x - room] : 0, d = scanned - again[y * width + x];
                (off, all) = (off + d * d, all + scanned * scanned);
            }
        }

        return all > 0 ? off / all : 0;
    }

    /// <summary>How dark ink gets: what a twentieth of its places with ink are darker than (1 for none).</summary>
    public static double Darkness(ReadOnlySpan<float> ink)
    {
        var values = new List<float>();
        foreach (float v in ink)
        {
            if (v >= 0.2f)
            {
                values.Add(v);
            }
        }

        values.Sort();
        return values.Count > 0 ? values[(int)(0.95 * (values.Count - 1))] : 1;
    }

    // How steeply ink falls off at the steepest tenth of its edges, a pixel.
    private static double Slope(ReadOnlySpan<float> ink, int width)
    {
        var steep = new List<float>();
        for (int i = width + 1; i < ink.Length - width - 1; i++)
        {
            if (i % width == 0 || i % width == width - 1)
            {
                continue;
            }

            float across = (ink[i + 1] - ink[i - 1]) / 2, down = (ink[i + width] - ink[i - width]) / 2, slope = MathF.Sqrt(across * across + down * down);
            if (slope > 0.02f)
            {
                steep.Add(slope);
            }
        }

        steep.Sort();
        return steep.Count > 0 ? steep[(int)(0.9 * (steep.Count - 1))] : 0;
    }

    /// <summary>A glyph with the scan taken out of its ink, its edge at a half; it takes a little more room at its sides.</summary>
    /// <param name="glyph">The glyph.</param>
    /// <param name="weight">How much of its ink is the letter's.</param>
    /// <param name="pieces">How many pieces the letter and its dots are; 0 where that is not known. One in more, where the scan's ink
    /// runs on between them, is a stroke too thin to be seen whole: it is closed.</param>
    /// <param name="room">How many columns it takes more on its left.</param>
    public LabelledGlyph Undone(LabelledGlyph glyph, double weight, int pieces, out int room)
    {
        room = 0;
        if (Spread * glyph.Size < 0.3)
        {
            return glyph;                                                      // less than a pixel's own
        }

        float[] ink = Before(glyph, weight, out int width, out float[] edge, out room, out float[] scanned);
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = ink[i] < edge[i] ? 0.5f * ink[i] / edge[i] : 0.5f + 0.5f * (ink[i] - edge[i]) / (1 - edge[i]);
        }

        if (pieces > 0)
        {
            // Specks are no pieces: a dot is about as large as the pen is wide, both ways.
            double pen = JoinStrokes.Pen(new GlyphCoverage(ink, width, ink.Length / width)), speck = Speck * pen * pen;
            InkForm.Cleared(ink, width, speck, 0);
            InkForm.Closed(ink, scanned, width, pieces, speck, Math.Max(0.8, 0.011 * glyph.Size));
        }

        int height = ink.Length / width;
        var box = new PixelBox(glyph.Box.X - room, glyph.Box.Y - room, width, height);
        return new LabelledGlyph(glyph.Text, glyph.Form, new GlyphCoverage(ink, width, height), box, glyph.Region.Union(box), glyph.Baseline, glyph.Size) { Confidence = glyph.Confidence, Doubt = glyph.Doubt, Cell = glyph.Cell };
    }

    // A glyph's black as this scan gives it again.
    private float[] Again(LabelledGlyph glyph, out int width, out int room)
    {
        float[] ink = Before(glyph, 1, out width, out float[] edge, out room, out _);
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = ink[i] >= edge[i] ? (float)Black : 0;
        }

        var (half, seen) = (new float[ink.Length], new float[ink.Length]);
        Over(ink, half, seen, width, ink.Length / width, Weights(Math.Max(0.05, Spread * glyph.Size)));
        return seen;
    }

    // The ink before it was scanned, 0 to 1, and the level at each place at which the black around it is as much as the scan's ink there.
    private float[] Before(LabelledGlyph glyph, double weight, out int width, out float[] edge, out int room, out float[] scanned)
    {
        double spread = Math.Max(0.05, Spread * glyph.Size);
        float[] weights = Weights(spread);
        int reach = weights.Length / 2, height = glyph.Ink.Height + 2 * reach;
        (width, room) = (glyph.Ink.Width + 2 * reach, reach);
        scanned = new float[width * height];
        float black = (float)(1 / Black);
        for (int y = 0; y < glyph.Ink.Height; y++)
        {
            var from = glyph.Ink.Row(y);
            var to = scanned.AsSpan((y + reach) * width + reach, from.Length);
            for (int x = 0; x < to.Length; x++)
            {
                to[x] = from[x] * black;
            }
        }

        var ink = (float[])scanned.Clone();
        var (half, seen) = (new float[ink.Length], new float[ink.Length]);
        for (int round = 0; round < (One ? RoundsOne : Rounds); round++)
        {
            Over(ink, half, seen, width, height, weights);
            for (int i = 0; i < ink.Length; i++)
            {
                ink[i] = Math.Clamp(ink[i] + scanned[i] - seen[i], 0f, 1f);
            }
        }

        // The page's grain came out sharper with the edges: smoothed over much less than the spread.
        Over(ink, half, seen, width, height, Weights((One ? SmoothOne : Smooth) * spread));
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = Math.Clamp(seen[i], 0f, 1f);
        }

        // What is dark at a place is told by the darkest ink close to it: a small dot or a hair line is cut at a share of its own
        // darkness, as a wide stroke is of its; the share is the one that leaves as much black as there is ink.
        int close = (int)Math.Ceiling(Close * glyph.Size);
        Darkest(ink, half, width, height, close);
        edge = new float[ink.Length];
        Over((float[])half.Clone(), seen, edge, width, height, Weights(close / 2.0));
        double all = 0;
        const int Steps = 512;
        Span<int> over = stackalloc int[Steps + 1];
        over.Clear();
        for (int i = 0; i < ink.Length; i++)
        {
            all += scanned[i];
            edge[i] = Math.Max(edge[i], ink[i]);
            over[ink[i] < Lowest ? 0 : (int)(ink[i] / edge[i] * Steps)]++;
        }

        int step = Steps;
        for (int held = 0; step > Steps / 10 && (held += over[step]) < weight * all; step--)
        {
        }

        float share = (step + 0.5f) / Steps;
        for (int i = 0; i < edge.Length; i++)
        {
            edge[i] = Math.Clamp(share * edge[i], Lowest, Highest);
        }

        return ink;
    }

    // The darkest ink within reach of each place, across and down.
    private static void Darkest(float[] ink, float[] to, int width, int height, int reach)
    {
        var across = new float[ink.Length];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float most = 0;
                for (int k = Math.Max(0, x - reach); k <= Math.Min(width - 1, x + reach); k++)
                {
                    most = Math.Max(most, ink[y * width + k]);
                }

                across[y * width + x] = most;
            }
        }

        for (int y = 0; y < height; y++)
        {
            var row = to.AsSpan(y * width, width);
            row.Clear();
            for (int k = Math.Max(0, y - reach); k <= Math.Min(height - 1, y + reach); k++)
            {
                var from = across.AsSpan(k * width, width);
                for (int x = 0; x < width; x++)
                {
                    row[x] = Math.Max(row[x], from[x]);
                }
            }
        }
    }

    // A normal spread's weights, from as far before a place to as far after it as they matter.
    private static float[] Weights(double spread)
    {
        int reach = (int)Math.Ceiling(3 * spread);
        var weights = new float[2 * reach + 1];
        for (int k = -reach; k <= reach; k++)
        {
            weights[k + reach] = (float)PortableMath.Exp(-0.5 * k * k / (spread * spread));
        }

        float all = weights.Sum();
        for (int k = 0; k < weights.Length; k++)
        {
            weights[k] /= all;
        }

        return weights;
    }

    // Ink spread across, then down.
    private static void Over(float[] ink, float[] half, float[] to, int width, int height, float[] weights)
    {
        int reach = weights.Length / 2;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                float sum = 0;
                for (int k = Math.Max(-reach, -x); k <= Math.Min(reach, width - 1 - x); k++)
                {
                    sum += weights[k + reach] * ink[y * width + x + k];
                }

                half[y * width + x] = sum;
            }
        }

        Array.Clear(to);
        for (int y = 0; y < height; y++)
        {
            var row = to.AsSpan(y * width, width);
            for (int k = Math.Max(-reach, -y); k <= Math.Min(reach, height - 1 - y); k++)
            {
                var from = half.AsSpan((y + k) * width, width);
                float weight = weights[k + reach];
                for (int x = 0; x < row.Length; x++)
                {
                    row[x] += weight * from[x];
                }
            }
        }
    }
}
