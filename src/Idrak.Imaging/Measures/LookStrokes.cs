// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// What a page's letters say of its scan, told from their straight strokes: cut across, a stroke is a band of ink of some width,
/// blurred. How much ink the cut holds, how dark it gets and how far it spreads give all three: the width, how dark the ink
/// itself is and the blur. Each is told from very many strokes, upright and level ones, wherever on the page they stand.
/// </summary>
internal sealed class LookStrokes
{
    /// <summary>A cut across a stroke: where and of which part of the ink, whether the stroke is upright, how wide it is, how dark its ink (0 the paper, 1 black) and the blur's variance (pixels squared, the pixel's own aside).</summary>
    internal readonly record struct Cut(int X, int Y, int Part, bool Upright, float Width, float Dark, float Blur);

    private LookStrokes(List<Cut> cuts) => Cuts = cuts;

    /// <summary>The cuts, upright strokes' first, each kind in the order they lie on the page.</summary>
    public List<Cut> Cuts { get; }

    /// <summary>The upright strokes read for wear.</summary>
    public int Strokes { get; private set; }

    /// <summary>The share of the upright strokes' length that is much lighter than the rest of the same stroke, or gone where the stroke goes on right below.</summary>
    public double Worn { get; private set; }

    /// <summary>The part of that share where the stroke is gone and goes on right below.</summary>
    public double Broken { get; private set; }

    /// <summary>How long such a place is in pixels, the mean.</summary>
    public double WornLength { get; private set; }

    // Rows (or columns) of a stroke taken together for a cut, the widest a cut looks beyond the stroke, and how many cuts are
    // enough for a page.
    private const int Along = 6, MostReach = 24, MostCuts = 3000;

    // The variance of a pixel itself: what a drawn or scanned edge has without any blur.
    private const double PixelVariance = 1 / 12.0;

    /// <summary>The strokes of the letters of <paramref name="text"/> in <paramref name="ink"/>.</summary>
    public static LookStrokes Find(ReadOnlySpan<byte> grey, LookInk ink, LookText text, LookPaper paper)
    {
        var parts = ink.Parts;
        var runs = parts.Runs;
        int width = ink.Width, height = ink.Height, stroke = Math.Max(1, parts.Stroke), widest = Math.Min(3 * stroke + 2, 2 * MostReach - 8);
        var cuts = new List<Cut>();
        var upright = new List<int>();
        var level = new List<int>();

        // Upright strokes: runs of about one width under one another. Level ones: long runs.
        var under = new int[runs.Length];                                        // the rows above a run that go on as it does
        var before = new int[runs.Length];                                       // and the run right above it
        for (int k = 0, above = 0; k < runs.Length; k++)
        {
            var run = runs[k];
            while (above < k && runs[above].Row < run.Row - 1)
            {
                above++;
            }

            if (!text.IsWritten(run.Part))
            {
                continue;
            }

            int wide = run.End - run.First;
            if (wide <= widest)
            {
                while (above < k && runs[above].Row == run.Row - 1 && runs[above].End <= run.First)
                {
                    above++;
                }

                if (above < k && runs[above] is var up && up.Row == run.Row - 1 && up.Part == run.Part && Math.Abs(up.First - run.First) <= 1 && Math.Abs(up.End - run.End) <= 1)
                {
                    under[k] = under[above] + 1;
                    before[k] = above;
                }

                // The rows of a stroke but for its first and last two.
                if (under[k] >= Along + 3 && (under[k] - 3) % Along == 0 && IsStraight(runs, before, k))
                {
                    upright.Add(k);
                }
            }
            else if (wide >= Along + 4)
            {
                level.Add(k);
            }
        }

        Span<float> profile = stackalloc float[2 * MostReach + 1];
        int most = MostCuts / 2;
        for (int n = 0, count = Math.Min(most, upright.Count); n < count; n++)
        {
            var run = runs[upright[(int)((long)n * upright.Count / count)]];
            int x = (run.First + run.End) / 2, y = run.Row - 2 - Along;           // the cut's rows: y to y + Along - 1
            if (y >= 0 && Across(grey, width, height, x, y, upright: true, profile, paper) && Solve(profile, (run.End - run.First + 1) / 2, out var cut))
            {
                cuts.Add(cut with { X = x, Y = y, Part = run.Part, Upright = true });
            }
        }

        for (int n = 0, count = Math.Min(8 * most, level.Count), found = 0; n < count && found < most; n++)
        {
            var run = runs[level[(int)((long)n * level.Count / count)]];
            int x = (run.First + run.End - Along) / 2, y = run.Row;
            if (Across(grey, width, height, x, y, upright: false, profile, paper) && Solve(profile, 0, out var cut) && cut.Width <= widest)
            {
                cuts.Add(cut with { X = x, Y = y, Part = run.Part, Upright = false });
                found++;
            }
        }

        var strokes = new LookStrokes(cuts);
        strokes.Wear(grey, ink, text.LetterHeight, paper, under, before);
        return strokes;
    }

    // Rows of an upright stroke read for wear, at least; how much lighter than the stroke a worn place is; the longest break and
    // the least rows after it, in letters' heights; and strokes read, at most.
    private const int LeastRows = 7, MostStrokes = 6000;

    private const float Lighter = 0.75f, Break = 0.2f, After = 0.22f;

    // Reads the upright strokes from top to bottom: where they are light, and where they stop and go on right below.
    private void Wear(ReadOnlySpan<byte> grey, LookInk ink, int letter, LookPaper paper, int[] under, int[] before)
    {
        var runs = ink.Parts.Runs;
        int width = ink.Width, height = ink.Height, longest = (int)(Break * letter), after = Math.Max(4, (int)(After * letter));
        var goesOn = new bool[runs.Length];
        for (int k = 0; k < runs.Length; k++)
        {
            if (under[k] > 0)
            {
                goesOn[before[k]] = true;
            }
        }

        var ends = new List<int>();
        for (int k = 0; k < runs.Length; k++)
        {
            if (!goesOn[k] && under[k] + 1 >= Math.Max(LeastRows, letter / 3))
            {
                ends.Add(k);
            }
        }

        Span<float> darks = stackalloc float[64], below = stackalloc float[64];
        long rows = 0, worn = 0, places = 0, breaks = 0;
        int count = Math.Min(MostStrokes, ends.Count);
        for (int n = 0; n < count; n++)
        {
            int k = ends[(int)((long)n * ends.Count / count)], steps = Math.Min(darks.Length, under[k] + 1), x = (runs[k].First + runs[k].End - 1) / 2, y = runs[k].Row;
            float white = 1 / Math.Max(1, paper.At(x, y));
            for (int i = 0, at = k; i < steps; i++, at = before[at])
            {
                darks[i] = Darkest(grey, width, runs[at].First, runs[at].End, runs[at].Row, white);
            }

            // A worn place is lighter than the stroke both above and below it; a stroke that only thins out toward an end is as
            // it was drawn.
            var stroke = darks[..steps];
            int light = 0;
            float above = 0;
            below[steps - 1] = stroke[steps - 1];
            for (int i = steps - 2; i >= 0; i--)
            {
                below[i] = Math.Max(below[i + 1], stroke[i]);
            }

            for (int i = 0; i < steps; i++)
            {
                above = Math.Max(above, stroke[i]);
                light += stroke[i] < Lighter * Math.Min(above, below[i]) ? 1 : 0;
            }

            float own = above;
            rows += steps;
            worn += light;
            places += light > 0 ? 1 : 0;

            // Below its end: lighter rows and then, before half a letter, the stroke again.
            int gone = 0, back = 0, last = Math.Min(height - 1, y + longest + after);
            for (int r = y + 1; r <= last && back < after && r - y - back <= longest + 1; r++)
            {
                float dark = Darkest(grey, width, x - 1, x + 2, r, white);
                if (dark < Lighter * own)
                {
                    gone++;
                    back = 0;
                }
                else
                {
                    back++;
                }
            }

            if (gone > 0 && back >= after)
            {
                rows += gone;
                worn += gone;
                breaks += gone;
                places++;
            }
        }

        Strokes = count;
        Worn = rows > 0 ? (double)worn / rows : 0;
        Broken = rows > 0 ? (double)breaks / rows : 0;
        WornLength = places > 0 ? (double)worn / places : 0;
    }

    // How dark the darkest pixel of a row's piece is.
    private static float Darkest(ReadOnlySpan<byte> grey, int width, int first, int end, int row, float white)
    {
        (first, end) = (Math.Max(0, first), Math.Min(width, end));
        int least = 255;
        foreach (byte v in grey.Slice(row * width + first, end - first))
        {
            least = Math.Min(least, v);
        }

        return 1 - least * white;
    }

    // Whether the rows of the cut above run `k` stand under one another.
    private static bool IsStraight(ReadOnlySpan<InkParts.Run> runs, int[] before, int k)
    {
        int last = before[before[k]], first = last;
        for (int n = 1; n < Along; n++)
        {
            first = before[first];
        }

        return Math.Abs(runs[first].First - runs[last].First) <= 1 && Math.Abs(runs[first].End - runs[last].End) <= 1;
    }

    // The darkness (0 the paper there, 1 black) across a stroke at (x, y), the mean of `Along` rows or columns of it, from
    // MostReach pixels before to as many after; false at the page's edge.
    private static bool Across(ReadOnlySpan<byte> grey, int width, int height, int x, int y, bool upright, Span<float> profile, LookPaper paper)
    {
        int reach = MostReach;
        if (upright ? x < reach || x + reach >= width || y + Along > height : y < reach || y + reach >= height || x < 0 || x + Along > width)
        {
            return false;
        }

        profile.Clear();
        if (upright)
        {
            for (int k = 0; k < Along; k++)
            {
                var row = grey.Slice((y + k) * width + x - reach, 2 * reach + 1);
                for (int i = 0; i < row.Length; i++)
                {
                    profile[i] += row[i];
                }
            }
        }
        else
        {
            for (int i = 0; i < profile.Length; i++)
            {
                int sum = 0;
                foreach (byte v in grey.Slice((y - reach + i) * width + x, Along))
                {
                    sum += v;
                }

                profile[i] = sum;
            }
        }

        float white = 1 / (Along * Math.Max(1, paper.At(x, y)));
        for (int i = 0; i < profile.Length; i++)
        {
            profile[i] = 1 - profile[i] * white;
        }

        return true;
    }

    // The stroke's width, ink and blur from the darkness across it; false when what is there is no stroke standing alone.
    private static bool Solve(ReadOnlySpan<float> profile, int half, out Cut cut)
    {
        cut = default;
        int middle = MostReach, peak = middle;
        half = Math.Min(half, MostReach - 2);
        for (int i = middle - half; i <= middle + half; i++)
        {
            peak = profile[i] > profile[peak] ? i : peak;
        }

        float top = profile[peak];
        if (top < 0.05f || (half == 0 && (profile[peak - 1] > top || profile[peak + 1] > top)))
        {
            return false;
        }

        // Down either side to the paper; a side that turns up again before has a neighbour too near.
        if (!Foot(profile, peak, -1, top, out int left) || !Foot(profile, peak, 1, top, out int right))
        {
            return false;
        }

        // The paper at the two feet is taken as none.
        double mass = 0, first = 0, second = 0, a = profile[left], b = profile[right];
        for (int i = left + 1; i < right; i++)
        {
            double value = profile[i] - (a + (b - a) * (i - left) / (right - left));
            mass += value;
            first += value * (i - middle);
            second += value * (i - middle) * (i - middle);
        }

        if (!(mass > 0))
        {
            return false;
        }

        double centre = first / mass, spread = second / mass - centre * centre;
        int near = Math.Clamp((int)Math.Round(middle + centre), left + 1, right - 1);
        double highest = profile[near] - 0.5 * (a + b), before = profile[near - 1] - 0.5 * (a + b), after = profile[near + 1] - 0.5 * (a + b);
        double bend = before - 2 * highest + after;
        highest = bend < 0 ? highest - (after - before) * (after - before) / (8 * bend) : highest;
        if (!(spread > 0) || !(highest > 0.04))
        {
            return false;
        }

        // From the band the mass and the spread give, the band whose blurred cut lies nearest to what was seen.
        double dark = Math.Clamp(highest * 1.02, 0.03, 1), wide = Math.Max(0.5, mass / dark), blur = Math.Sqrt(Math.Max(0.05, spread - wide * wide / 12));
        if (!Fit(profile[(left + 1)..right], left + 1 - middle, ref dark, ref centre, ref wide, ref blur))
        {
            return false;
        }

        cut = new Cut(0, 0, 0, false, (float)wide, (float)dark, (float)(blur * blur - PixelVariance));
        return true;
    }

    // Steps of the fit, at most, and how far it may stay off (a share of the ink's darkness, root mean square).
    private const int Steps = 12;

    private const double Off = 0.06;

    // The band of darkness `dark`, width `wide` round `centre`, blurred by `blur`, that lies nearest to `profile` (the first value
    // at `from`): least squares by Gauss and Newton with a damping that grows while a step makes it worse.
    private static bool Fit(ReadOnlySpan<float> profile, int from, ref double dark, ref double centre, ref double wide, ref double blur)
    {
        Span<double> square = stackalloc double[16], side = stackalloc double[4], step = stackalloc double[4];
        double damping = 1e-3, error = Error(profile, from, dark, centre, wide, blur);
        for (int n = 0; n < Steps; n++)
        {
            square.Clear();
            side.Clear();
            for (int i = 0; i < profile.Length; i++)
            {
                double x = from + i - centre, a = (x + wide / 2) / blur, b = (x - wide / 2) / blur;
                double band = Normal.Below(a) - Normal.Below(b), da = Normal.Density(a), db = Normal.Density(b);
                double off = profile[i] - dark * band;
                Span<double> slope = [band, dark * (db - da) / blur, dark * (da + db) / (2 * blur), dark * (b * db - a * da) / blur];
                for (int r = 0; r < 4; r++)
                {
                    side[r] += slope[r] * off;
                    for (int c = r; c < 4; c++)
                    {
                        square[r * 4 + c] += slope[r] * slope[c];
                    }
                }
            }

            bool better = false;
            for (int t = 0; t < 4 && !better; t++)
            {
                if (!Solved(square, side, damping, step))
                {
                    return false;
                }

                double nextDark = Math.Clamp(dark + step[0], 0.03, 1), nextCentre = centre + step[1], nextWide = Math.Clamp(wide + step[2], 0.3, 2 * MostReach), nextBlur = Math.Clamp(blur + step[3], 0.15, 12);
                double next = Error(profile, from, nextDark, nextCentre, nextWide, nextBlur);
                if (next < error)
                {
                    better = true;
                    bool done = error - next < 1e-3 * error;
                    (dark, centre, wide, blur, error, damping) = (nextDark, nextCentre, nextWide, nextBlur, next, damping / 5);
                    n = done ? Steps : n;
                }
                else
                {
                    damping *= 8;
                }
            }

            if (!better)
            {
                break;
            }
        }

        return error <= Off * Off * dark * dark * profile.Length;
    }

    private static double Error(ReadOnlySpan<float> profile, int from, double dark, double centre, double wide, double blur)
    {
        double sum = 0;
        for (int i = 0; i < profile.Length; i++)
        {
            double x = from + i - centre, off = profile[i] - dark * (Normal.Below((x + wide / 2) / blur) - Normal.Below((x - wide / 2) / blur));
            sum += off * off;
        }

        return sum;
    }

    // The step of four unknowns: the upper half of the square, its diagonal grown by the damping, by Cholesky.
    private static bool Solved(ReadOnlySpan<double> square, ReadOnlySpan<double> side, double damping, Span<double> step)
    {
        Span<double> lower = stackalloc double[16];
        for (int c = 0; c < 4; c++)
        {
            for (int r = c; r < 4; r++)
            {
                double value = square[c * 4 + r] + (r == c ? damping * square[c * 4 + c] + 1e-9 : 0);
                for (int k = 0; k < c; k++)
                {
                    value -= lower[r * 4 + k] * lower[c * 4 + k];
                }

                if (r == c && value <= 0)
                {
                    return false;
                }

                lower[r * 4 + c] = r == c ? Math.Sqrt(value) : value / lower[c * 4 + c];
            }
        }

        for (int r = 0; r < 4; r++)
        {
            double value = side[r];
            for (int k = 0; k < r; k++)
            {
                value -= lower[r * 4 + k] * step[k];
            }

            step[r] = value / lower[r * 4 + r];
        }

        for (int r = 3; r >= 0; r--)
        {
            double value = step[r];
            for (int k = r + 1; k < 4; k++)
            {
                value -= lower[k * 4 + r] * step[k];
            }

            step[r] = value / lower[r * 4 + r];
        }

        return true;
    }

    // The normal distribution and its density from a table (a thousandth off at most): asked for a million times a page.
    private static class Normal
    {
        private const int Fine = 128, Reach = 6;

        private static readonly double[] Belows = Make(z => 1 - LookGrain.Tail(z)), Densities = Make(z => 0.3989422804 * PortableMath.Exp(-z * z / 2));

        public static double Below(double z) => z <= -Reach ? 0 : z >= Reach ? 1 : At(Belows, z);

        public static double Density(double z) => z is <= -Reach or >= Reach ? 0 : At(Densities, z);

        private static double At(double[] table, double z)
        {
            double at = (z + Reach) * Fine;
            int whole = (int)at;
            return table[whole] + (table[whole + 1] - table[whole]) * (at - whole);
        }

        private static double[] Make(Func<double, double> value)
        {
            var table = new double[2 * Reach * Fine + 2];
            for (int i = 0; i < table.Length; i++)
            {
                table[i] = value((double)i / Fine - Reach);
            }

            return table;
        }
    }

    private static bool Foot(ReadOnlySpan<float> profile, int peak, int way, float top, out int foot)
    {
        foot = peak;
        for (int i = peak + way; i > 0 && i < profile.Length - 1; i += way)
        {
            float value = profile[i];
            if (value <= 0.04f * top || (value < 0.12f * top && profile[i + way] >= value))
            {
                foot = i;
                return true;
            }

            if (value > profile[i - way] + 0.03f * top && value < 0.7f * top)
            {
                return false;
            }
        }

        return false;
    }
}
