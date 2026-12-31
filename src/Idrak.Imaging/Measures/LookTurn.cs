// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Imaging.Measures;

/// <summary>
/// How a page's text lines are turned: the angle at which the rows of its ink are parted sharpest, over the whole page and in
/// its upper and lower part (which differ on a page photographed at an angle).
/// </summary>
internal static class LookTurn
{
    // Strips the page is cut into: within one a line's climb is taken as none.
    private const int Strips = 96;

    /// <summary>The turn in degrees, counterclockwise; how much sharper the rows are at it than at the middle angle (1: no more); and how much more the lines at the page's head are turned than those at its foot, not a number where too little of the page has lines.</summary>
    internal readonly record struct Turned(double Degrees, double Sharp, double Apart);

    /// <summary>The turn of the lines of <paramref name="ink"/>, looked for up to <paramref name="most"/> degrees either way.</summary>
    public static Turned Find(LookInk ink, double most)
    {
        int width = ink.Width, height = ink.Height, pad = (int)(width * PortableMath.Tan(most * Math.PI / 180) / 2) + 4;
        int rows = height + 2 * pad;
        float[] strips = ArrayPool<float>.Shared.Rent(Strips * height), sums = ArrayPool<float>.Shared.Rent(rows);
        try
        {
            strips.AsSpan(0, Strips * height).Clear();
            var parts = ink.Parts;
            foreach (ref readonly var run in parts.Runs)
            {
                if (!parts.IsText(run.Part))
                {
                    continue;
                }

                // A run's ink goes to the strips it lies in.
                for (int x = run.First; x < run.End;)
                {
                    int strip = (int)((long)x * Strips / width), end = Math.Min(run.End, (int)(((long)(strip + 1) * width + Strips - 1) / Strips));
                    end = Math.Max(end, x + 1);
                    strips[strip * height + run.Row] += end - x;
                    x = end;
                }
            }

            var whole = Whole(strips, sums, width, height, pad, most);
            if (whole.Sharp <= 0)
            {
                return default;
            }

            double about = whole.Degrees;

            // The upper and the lower half of the lines, and what a page's whole height makes of the difference.
            var rowsOf = new double[height];
            double all = 0;
            for (int s = 0; s < Strips; s++)
            {
                for (int y = 0; y < height; y++)
                {
                    rowsOf[y] += strips[s * height + y];
                    all += strips[s * height + y];
                }
            }

            int first = Row(rowsOf, 0.02 * all), quarter = Row(rowsOf, 0.25 * all), middle = Row(rowsOf, 0.5 * all), last = Row(rowsOf, 0.98 * all), far = Row(rowsOf, 0.75 * all) - quarter;
            if (far < LeastFar * height)
            {
                return new Turned(about, whole.Sharp, double.NaN);
            }

            var upper = Best(strips, sums, width, height, pad, first, middle, about, 1);
            var lower = Best(strips, sums, width, height, pad, middle, last, about, 1);
            return new Turned(about, whole.Sharp, upper.Sharp > 1.5 && lower.Sharp > 1.5 ? (upper.Degrees - lower.Degrees) * height / far : double.NaN);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(strips);
            ArrayPool<float>.Shared.Return(sums);
        }
    }

    // The least the middles of the lines' two halves lie apart, a share of the page's height.
    private const double LeastFar = 0.15;

    // The row down to which the rows hold `part` of the ink.
    private static int Row(double[] rows, double part)
    {
        int y = 0;
        for (double seen = 0; y < rows.Length - 1 && (seen += rows[y]) < part; y++)
        {
        }

        return y;
    }

    // The sharpest angle of the whole page: first of every fifth of a degree on strips twice as wide and rows twice as high,
    // then finely round the best few of those.
    private static (double Degrees, double Sharp) Whole(float[] strips, float[] sums, int width, int height, int pad, double most)
    {
        const double Step = 0.2;
        const int Few = 3;
        int rows = (height + 1) / 2, half = Strips / 2, steps = (int)Math.Round(most / Step);
        float[] rough = ArrayPool<float>.Shared.Rent(half * rows);
        try
        {
            var to = rough.AsSpan(0, half * rows);
            to.Clear();
            for (int s = 0; s < Strips; s++)
            {
                var from = strips.AsSpan(s * height, height);
                var row = to.Slice(s / 2 * rows, rows);
                for (int y = 0; y < height; y++)
                {
                    row[y / 2] += from[y];
                }
            }

            var scores = new double[2 * steps + 1];
            for (int k = 0; k < scores.Length; k++)
            {
                scores[k] = Score(rough, sums, half, width / 2.0, rows, pad / 2 + 2, 0, rows, (k - steps) * Step);
            }

            var order = Enumerable.Range(0, scores.Length).OrderByDescending(k => scores[k]).ThenBy(k => k).ToArray();
            if (scores[order[0]] <= 0)
            {
                return default;
            }

            var sorted = (double[])scores.Clone();
            Array.Sort(sorted);
            double middle = sorted[sorted.Length / 2];
            var best = (Degrees: 0.0, Most: double.MinValue);
            for (int n = 0; n < Few; n++)
            {
                double about = (order[n] - steps) * Step;
                if (n > 0 && Math.Abs(about - best.Degrees) <= Step)
                {
                    continue;
                }

                var fine = Best(strips, sums, width, height, pad, 0, height, about, Step);
                double score = Score(strips, sums, Strips, width, height, pad, 0, height, fine.Degrees);
                best = score > best.Most ? (fine.Degrees, score) : best;
            }

            return (best.Degrees, middle > 0 ? scores[order[0]] / middle : 0);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rough);
        }
    }

    // The sharpest angle within `reach` degrees of `about`, of the rows from `top` to `bottom`: steps of a tenth, then finer
    // round the best, then the top of the curve through the best three.
    private static (double Degrees, double Sharp) Best(float[] strips, float[] sums, int width, int height, int pad, int top, int bottom, double about, double reach)
    {
        const double Step = 0.1;
        int steps = (int)Math.Round(reach / Step);
        var scores = new double[2 * steps + 1];
        int best = 0;
        for (int k = 0; k < scores.Length; k++)
        {
            scores[k] = Score(strips, sums, Strips, width, height, pad, top, bottom, about + (k - steps) * Step);
            best = scores[k] > scores[best] ? k : best;
        }

        if (scores[best] <= 0)
        {
            return default;
        }

        double degrees = about + (best - steps) * Step, most = scores[best];
        for (double step = 0.05; step > 0.01; step /= 2)
        {
            double left = Score(strips, sums, Strips, width, height, pad, top, bottom, degrees - step), right = Score(strips, sums, Strips, width, height, pad, top, bottom, degrees + step);
            (degrees, most) = left > most && left >= right ? (degrees - step, left) : right > most ? (degrees + step, right) : (degrees, most);
        }

        var sorted = (double[])scores.Clone();
        Array.Sort(sorted);
        double middle = sorted[sorted.Length / 2];
        return (degrees, middle > 0 ? scores[best] / middle : 0);
    }

    // How sharply the rows part when the page is turned back by `degrees`: the squares of the steps from row to row.
    private static double Score(float[] strips, float[] sums, int count, double width, int height, int pad, int top, int bottom, double degrees)
    {
        double slope = PortableMath.Tan(degrees * Math.PI / 180);
        int rows = height + 2 * pad;
        var total = sums.AsSpan(0, rows);
        total.Clear();
        for (int s = 0; s < count; s++)
        {
            double x = (s + 0.5) * width / count - width / 2.0, shift = x * slope;
            int whole = (int)Math.Floor(shift);
            float rest = (float)(shift - whole);
            int first = Math.Max(top, -pad - whole), last = Math.Min(bottom, height + pad - whole - 1);
            var from = strips.AsSpan(s * height + first, last - first);
            Add(from, total[(first + whole + pad)..], 1 - rest);
            Add(from, total[(first + whole + pad + 1)..], rest);
        }

        double sum = 0;
        for (int y = 1; y < rows; y++)
        {
            double step = total[y] - total[y - 1];
            sum += step * step;
        }

        return sum;
    }

    private static void Add(ReadOnlySpan<float> from, Span<float> to, float weight)
    {
        int i = 0;
        var weights = new System.Numerics.Vector<float>(weight);
        for (int lanes = System.Numerics.Vector<float>.Count; i <= from.Length - lanes; i += lanes)
        {
            (new System.Numerics.Vector<float>(to[i..]) + new System.Numerics.Vector<float>(from[i..]) * weights).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] += from[i] * weight;
        }
    }
}
