// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The marks a page's paper bears where nothing is printed: streaks a scanner's glass draws down the page, folds across it,
/// punch holes, and faint ink that shows through from its back.
/// </summary>
internal static class LookMarks
{
    /// <summary>A line of the paper itself, from one edge of the page to the other: where it crosses the page's middle, how it climbs, how much darker (below 0: lighter) it is than the paper beside it, on how much of its way it is seen, and how far the paper well to its one side is from that to the other.</summary>
    internal readonly record struct Line(double At, double Slope, double Dark, double Share, double Sides);

    // How far a fold may be out of true (a share of its length), and how far beside a line its paper is read.
    private const double MostSlope = 0.02;

    private const int Beside = 7, Gap = 3;

    /// <summary>
    /// The lines across the page (<paramref name="down"/>: down it) that go from edge to edge, darker or lighter than the paper
    /// beside them by <paramref name="least"/> (a share) or more, sloped up to a fiftieth when <paramref name="sloped"/>.
    /// </summary>
    public static List<Line> Lines(ReadOnlySpan<byte> grey, int width, int height, LookPaper paper, bool down, bool sloped, double least)
    {
        // Strips a cell wide across the line, each the paper's level along the way the line is looked for.
        int strips = down ? paper.Down : paper.Across, length = (down ? paper.Across : paper.Down) * paper.Side, side = paper.Side;
        float[] levels = ArrayPool<float>.Shared.Rent(strips * length), sums = ArrayPool<float>.Shared.Rent(length), counts = ArrayPool<float>.Shared.Rent(length), has = ArrayPool<float>.Shared.Rent(strips * length);
        float[] whole = ArrayPool<float>.Shared.Rent(strips * length), sides = ArrayPool<float>.Shared.Rent(strips * length);
        var found = new List<Line>();
        try
        {
            levels.AsSpan(0, strips * length).Clear();
            has.AsSpan(0, strips * length).Clear();
            for (int c = 0; c < paper.Clear.Length; c++)
            {
                if (!paper.Clear[c])
                {
                    continue;
                }

                int cx = c % paper.Across, cy = c / paper.Across, strip = down ? cy : cx, from = (down ? cx : cy) * side;
                var line = levels.AsSpan(strip * length + from, side);
                float share = 1f / (side * Math.Max(1, paper.Middle));

                for (int y = 0; y < side; y++)
                {
                    var row = grey.Slice((cy * side + y) * width + cx * side, side);
                    if (down)
                    {
                        for (int x = 0; x < side; x++)
                        {
                            line[x] += row[x] * share;
                        }
                    }
                    else
                    {
                        int sum = 0;
                        foreach (byte v in row)
                        {
                            sum += v;
                        }

                        line[y] = sum * share;
                    }
                }

                has.AsSpan(strip * length + from, side).Fill(1);
            }

            // Each strip less its own paper beside: what is left is the line's.
            levels.AsSpan(0, strips * length).CopyTo(whole);
            has.AsSpan(0, strips * length).CopyTo(sides);
            var flat = new float[length];
            for (int s = 0; s < strips; s++)
            {
                Flatten(levels.AsSpan(s * length, length), has.AsSpan(s * length, length), flat);
            }

            int reach = sloped ? (int)(MostSlope * strips * side / 2) : 0;
            var best = new (float Dark, int Shift, float Share)[length];
            for (int shift = -reach; shift <= reach; shift++)
            {
                sums.AsSpan(0, length).Clear();
                counts.AsSpan(0, length).Clear();
                for (int s = 0; s < strips; s++)
                {
                    int by = strips == 1 ? 0 : (int)Math.Round(shift * (2.0 * s / (strips - 1) - 1));
                    int first = Math.Max(0, -by), last = Math.Min(length, length - by);
                    Add(levels.AsSpan(s * length + first + by, last - first), sums.AsSpan(first, last - first));
                    Add(has.AsSpan(s * length + first + by, last - first), counts.AsSpan(first, last - first));
                }

                for (int t = 0; t < length; t++)
                {
                    float share = counts[t] / strips, dark = counts[t] > 0 ? sums[t] / counts[t] : 0;
                    if (share >= LeastShare && MathF.Abs(dark) > MathF.Abs(best[t].Dark))
                    {
                        best[t] = (dark, shift, share);
                    }
                }
            }

            for (int t = Beside + Gap; t < length - Beside - Gap; t++)
            {
                float dark = MathF.Abs(best[t].Dark);
                bool top = dark >= least;
                for (int k = -Gap; k <= Gap && top; k++)
                {
                    float other = MathF.Abs(best[t + k].Dark);
                    top = k < 0 ? other < dark : other <= dark;
                }

                if (top && Stands(whole, sides, strips, length, t, best[t].Shift, best[t].Dark, least) && Holds(levels, has, strips, length, t, best[t].Shift, best[t].Dark))
                {
                    found.Add(new Line(t, 2.0 * best[t].Shift / (strips * side), -best[t].Dark, best[t].Share, Differ(whole, sides, strips, length, t)));
                }
            }

            return found;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(levels);
            ArrayPool<float>.Shared.Return(sums);
            ArrayPool<float>.Shared.Return(counts);
            ArrayPool<float>.Shared.Return(has);
            ArrayPool<float>.Shared.Return(whole);
            ArrayPool<float>.Shared.Return(sides);
        }
    }

    // How far the paper a fold's own shade does not reach differs from one side of a line to the other.
    private static double Differ(float[] whole, float[] sides, int strips, int length, int t)
    {
        double Mean(int from, int to)
        {
            double sum = 0;
            int count = 0;
            for (int s = 0; s < strips; s++)
            {
                for (int k = Math.Max(0, from); k < Math.Min(length, to); k += 3)
                {
                    if (sides[s * length + k] > 0)
                    {
                        sum += whole[s * length + k];
                        count++;
                    }
                }
            }

            return count < 50 ? double.NaN : sum / count;
        }

        int near = (int)(0.07 * length), far = (int)(0.12 * length);
        double before = Mean(t - far, t - near), after = Mean(t + near, t + far);
        return double.IsNaN(before) || double.IsNaN(after) ? 0 : Math.Abs(before - after);
    }

    // Whether the line stands out from the middle value of the paper on both sides of it, which a shadow's fall, however it
    // bends, does not.
    private static bool Stands(float[] whole, float[] sides, int strips, int length, int t, int shift, float dark, double least)
    {
        Span<float> across = stackalloc float[2 * (Beside + Gap) + 1];
        for (int k = 0; k < across.Length; k++)
        {
            float sum = 0;
            int count = 0;
            for (int s = 0; s < strips; s++)
            {
                int middle = t + (strips == 1 ? 0 : (int)Math.Round(shift * (2.0 * s / (strips - 1) - 1))), at = middle + k - Beside - Gap;
                if (middle >= Beside + Gap && middle < length - Beside - Gap && sides[s * length + middle - Beside - Gap] > 0 && sides[s * length + middle] > 0 && sides[s * length + middle + Beside + Gap] > 0)
                {
                    sum += whole[s * length + at];
                    count++;
                }
            }

            if (count == 0)
            {
                return false;
            }

            across[k] = sum / count;
        }

        float here = across[Beside + Gap];
        across.Sort();
        return (here - across[across.Length / 2]) * MathF.Sign(dark) >= 0.75 * least;
    }

    // The least share of a line's way that must lie on clear paper, and the least share of that along which it must be seen.
    private const float LeastShare = 0.2f, LeastSeen = 0.7f;

    // Whether a line is there along its whole way: in most of the strips that show paper, and near both of its ends.
    private static bool Holds(float[] levels, float[] has, int strips, int length, int t, int shift, float dark)
    {
        const int Ends = 3;
        int seen = 0, shown = 0, first = 0, last = 0;
        for (int s = 0; s < strips; s++)
        {
            int at = t + (strips == 1 ? 0 : (int)Math.Round(shift * (2.0 * s / (strips - 1) - 1)));
            if (at < 1 || at >= length - 1 || has[s * length + at] == 0)
            {
                continue;
            }

            // Its darkest (or lightest) within a pixel: the strips round their own way.
            float value = 0;
            for (int k = -1; k <= 1; k++)
            {
                value = Math.Max(value, levels[s * length + at + k] * MathF.Sign(dark));
            }

            bool here = value > 0.35f * MathF.Abs(dark);
            shown++;
            seen += here ? 1 : 0;
            first += here && s < Ends ? 1 : 0;
            last += here && s >= strips - Ends ? 1 : 0;
        }

        return seen >= LeastSeen * shown && first > 0 && last > 0;
    }

    // Each level less the mean of the paper a few pixels to both sides of it; 0 where that is not known.
    private static void Flatten(Span<float> levels, Span<float> has, float[] flat)
    {
        int length = levels.Length;
        flat.AsSpan().Clear();
        for (int t = 0; t < length; t++)
        {
            if (has[t] == 0)
            {
                continue;
            }

            float left = 0, right = 0;
            int lefts = 0, rights = 0;
            for (int k = Gap; k <= Beside; k++)
            {
                if (t - k >= 0 && has[t - k] > 0)
                {
                    left += levels[t - k];
                    lefts++;
                }

                if (t + k < length && has[t + k] > 0)
                {
                    right += levels[t + k];
                    rights++;
                }
            }

            flat[t] = lefts > 0 && rights > 0 ? levels[t] - 0.5f * (left / lefts + right / rights) : 0;
        }

        flat.AsSpan(0, length).CopyTo(levels);
    }

    private static void Add(ReadOnlySpan<float> from, Span<float> to)
    {
        int i = 0;
        for (; i <= from.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            (new Vector<float>(to[i..]) + new Vector<float>(from[i..])).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] += from[i];
        }
    }

    // A punch hole: its least and most width (shares of the page's shorter side), how round it is (the ink of a disc in its
    // box), and how near the side edge its middle lies (a share of the page's width).
    private const double LeastHole = 0.009, MostHole = 0.03, Margin = 0.08;

    /// <summary>The punch holes in a side margin: dark discs of one size under one another.</summary>
    public static int Holes(LookInk ink)
    {
        int most = 0;
        var discs = new List<(double X, double Wide)>();
        foreach (ref readonly var part in ink.Parts.Parts)
        {
            double wide = part.Width, high = part.Height, fill = part.Ink / (wide * high), x = part.Left + wide / 2;
            if (fill is > 0.7 and < 0.9 && IsHole(ink, x, wide, high))
            {
                discs.Add((x, wide));
            }
        }

        foreach (var disc in discs)
        {
            most = Math.Max(most, discs.Count(d => Math.Abs(d.X - disc.X) < 0.5 * disc.Wide && Math.Abs(d.Wide - disc.Wide) < 0.25 * disc.Wide));
        }

        return most;
    }

    /// <summary>Whether a mark of that size round that column is as large and as round as a punch hole, in a side margin.</summary>
    public static bool IsHole(LookInk ink, double x, double wide, double high)
    {
        int width = ink.Width, side = Math.Min(width, ink.Height);
        return wide >= LeastHole * side && wide <= MostHole * side && Math.Abs(wide - high) <= 0.2 * wide && (x < Margin * width || x > (1 - Margin) * width);
    }

    /// <summary>What shows faintly on paper no ink touches: how dark it is where it is (a share of the paper), on what share of that paper, how wide its strokes are in pixels, and whether it stands in lines as writing does.</summary>
    internal readonly record struct Faint(double Dark, double Share, double Wide, bool Lined);

    // The page is looked at in so many columns, those that hold at least this share of what is faint; and that is no further
    // from grey than this.
    private const int Places = 4, Neutral = 24;

    private const double LeastPart = 0.03;

    // The page is read in squares of so many pixels. Rows of what is faint: how many a column must have, and how many columns;
    // how much of a column's height lies free between them, and how high one is at the most, in letters.
    private const int Square = 4, LeastRows = 6, LeastColumns = 2;

    private const double LeastFree = 0.15, Highest = 2.5;

    // Whether what is faint stands in rows as writing does, each about as high as the page's own: a stamp, a stain and the large
    // letters of a watermark do not. Told for each column of the page alone, as the page may be turned a little.
    private static bool IsLined(int[] places, int rows, int all, int letter)
    {
        var high = new List<int>();
        int free = 0, extent = 0, lined = 0;
        for (int column = 0; column < Places; column++)
        {
            var counts = places.AsSpan(column * rows, rows);
            int sum = 0;
            foreach (int count in counts)
            {
                sum += count;
            }

            if (sum < LeastPart * all)
            {
                continue;
            }

            // From the first to the last row but for a hundredth of what is faint at either end.
            int first = 0, last = rows - 1;
            for (int left = sum / 100; first < last && left >= counts[first]; first++)
            {
                left -= counts[first];
            }

            for (int left = sum / 100; last > first && left >= counts[last]; last--)
            {
                left -= counts[last];
            }

            double few = 0.25 * sum / (last - first + 1);
            int run = 0, before = high.Count;
            for (int row = first; row <= last + 1; row++)
            {
                if (row <= last && counts[row] > few)
                {
                    run++;
                }
                else if (run > 0)
                {
                    high.Add(run);
                    extent += run;
                    run = 0;
                }
            }

            free += last - first + 1;
            lined += high.Count - before >= LeastRows ? 1 : 0;
        }

        if (lined < LeastColumns)
        {
            return false;
        }

        high.Sort();
        return free - extent >= LeastFree * free && high[high.Count / 2] * Square <= Highest * letter;
    }

    /// <summary>The faint ink on the clear paper: what is darker than the paper by <paramref name="least"/> (a share) in squares of four pixels, but for specks and for squares <paramref name="marked"/> says are another mark's. A letter's edge reaches into the paper beside it as far as its <paramref name="blur"/> does.</summary>
    public static Faint Through(ReadOnlySpan<byte> grey, byte[][] planes, int width, LookPaper paper, LookDust dust, Func<int, int, bool> marked, double least, double blur, int letter)
    {
        int side = paper.Side, fours = side / Square, edge = 1 + (int)(2.5 * blur / Square);
        Span<float> dark = stackalloc float[fours];
        var values = new List<float>();
        int height = paper.Down * side, rows = height / Square + 1;
        var places = new int[Places * rows];                                     // a column of the page after another, each row by row
        long squares = 0, runs = 0;
        for (int c = 0; c < paper.Clear.Length; c++)
        {
            if (!paper.Clear[c] || !(paper.Level[c] > 0))
            {
                continue;
            }

            // The squares beside a cell with ink are left out.
            int cx = c % paper.Across, cy = c / paper.Across, x0 = cx * side, y0 = cy * side;
            int left = cx > 0 && !paper.Clear[c - 1] ? edge : 0, right = fours - (cx + 1 < paper.Across && !paper.Clear[c + 1] ? edge : 0);
            int top = cy > 0 && !paper.Clear[c - paper.Across] ? edge : 0, bottom = fours - (cy + 1 < paper.Down && !paper.Clear[c + paper.Across] ? edge : 0);
            float share = 1 / (Square * Square * paper.Level[c]);
            for (int r = top; r < bottom; r++)
            {
                dark.Clear();
                for (int y = 0; y < Square; y++)
                {
                    var row = grey.Slice((y0 + r * Square + y) * width + x0, side);
                    for (int x = 0; x < fours * Square; x++)
                    {
                        dark[x / Square] += row[x];
                    }
                }

                bool before = false;
                for (int x = left; x < right; x++)
                {
                    float value = 1 - dark[x] * share;
                    int px = x0 + x * Square, py = y0 + r * Square;
                    bool here = value >= least && value < 0.3f && !marked(px, py) && !IsDust(dust, px, py) && !IsColoured(planes, (py + 1) * width + px + 1);
                    if (here)
                    {
                        values.Add(value);
                        places[cx * Places / paper.Across * rows + py / Square]++;
                        runs += before ? 0 : 1;
                    }

                    before = here;
                }

                squares += Math.Max(0, right - left);
            }
        }

        static bool IsColoured(byte[][] planes, int at) => planes.Length >= 3 && LookColour.Apart(planes[0][at], planes[1][at], planes[2][at]) > Neutral;

        static bool IsDust(LookDust dust, int x, int y)
        {
            for (int k = 0; k < Square * Square; k++)
            {
                if (dust.Covers(x + k % Square, y + k / Square))
                {
                    return true;
                }
            }

            return false;
        }

        values.Sort();
        return values.Count == 0 ? default : new Faint(values[values.Count * 9 / 10], (double)values.Count / squares, (double)values.Count * Square / runs, IsLined(places, rows, values.Count, letter));
    }
}
