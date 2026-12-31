// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The ground of a page as a smooth surface: how light its bare paper would be in every cell, fitted to the cells that show
/// paper, the lighter ones first, what is darker than the surface (a tinted field, a watermark, a stain) or lighter left out.
/// Light falls on paper smoothly, so nearly all of a sheet lies on such a surface, however uneven the light; a picture does not.
/// </summary>
internal sealed class LookGround
{
    // Knots each way: as fine as the uneven light that is drawn.
    private const int Knots = 7, Unknowns = Knots * Knots;

    // How far from the surface a cell may lie and still be its paper, a share of it, from fit to fit; how stiff the surface is
    // (against the cells' own weight) in the first of them and in the others.
    private static readonly double[] Off = [0.2, 0.1, 0.06, 0.045, 0.045];

    private const double Stiff = 3, Loose = 0.02;

    // Bare paper lies within so many times the middle cell's distance from the surface, and no closer than this is asked.
    private const double Spreads = 4, Closest = 0.012;

    // A cell under the surface pulls it this much less than one over it at first: paper is the lightest there is.
    private const double Under = 0.25;

    private LookGround(int cells)
    {
        Surface = new double[cells];
        On = new bool[cells];
        Near = new bool[cells];
    }

    /// <summary>The surface at each cell.</summary>
    public double[] Surface { get; }

    /// <summary>Whether a cell's paper is bare: it lies on the surface as closely as most do.</summary>
    public bool[] On { get; }

    /// <summary>Whether a cell's paper lies on it or near it: rippled paper and pale print do.</summary>
    public bool[] Near { get; }

    /// <summary>How many cells lie on it or near it, pale print among them.</summary>
    public int Count { get; private set; }

    /// <summary>Takes away the cells that are not of the paper's own colour (light changes how light paper is, not its hue), and gives how many there were, a share of those on the surface.</summary>
    public double Keep(ReadOnlySpan<bool> alike)
    {
        int before = On.AsSpan().Count(true), kept = 0;
        for (int c = 0; c < On.Length; c++)
        {
            On[c] &= alike[c];
            Near[c] &= alike[c];
            kept += On[c] ? 1 : 0;
        }

        return before == 0 ? 0 : 1 - (double)kept / before;
    }

    /// <summary>The surface through <paramref name="levels"/> (0 for a cell that shows no paper), row by row; null when there are too few.</summary>
    public static LookGround? Find(ReadOnlySpan<double> levels, int across, int down)
    {
        int known = 0;
        foreach (double level in levels)
        {
            known += level > 0 ? 1 : 0;
        }

        if (known < Unknowns)
        {
            return null;
        }

        var ground = new LookGround(levels.Length);
        var square = new double[Unknowns * Unknowns];
        var side = new double[Unknowns];
        for (int n = 0; n < Off.Length; n++)
        {
            Array.Clear(square);
            Array.Clear(side);
            int used = 0;
            for (int c = 0; c < levels.Length; c++)
            {
                if (levels[c] <= 0)
                {
                    continue;
                }

                double weight = 1;
                if (n > 0)
                {
                    double off = levels[c] / ground.Surface[c] - 1;
                    weight = Math.Abs(off) > Off[n - 1] ? 0 : off < 0 && n < 3 ? Under : 1;
                }

                if (weight == 0)
                {
                    continue;
                }

                used++;
                var (k, fx, fy) = Place(c % across, c / across, across, down);
                ReadOnlySpan<int> knots = [k, k + 1, k + Knots, k + Knots + 1];
                ReadOnlySpan<double> shares = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy];
                for (int i = 0; i < 4; i++)
                {
                    side[knots[i]] += weight * shares[i] * levels[c];
                    for (int j = 0; j < 4; j++)
                    {
                        square[knots[i] * Unknowns + knots[j]] += weight * shares[i] * shares[j];
                    }
                }
            }

            if (used < Unknowns)
            {
                return null;
            }

            Stiffen(square, (n < 2 ? Stiff : Loose) * used / Unknowns);
            if (!Solve(square, side))
            {
                return null;
            }

            for (int c = 0; c < levels.Length; c++)
            {
                var (k, fx, fy) = Place(c % across, c / across, across, down);
                ground.Surface[c] = Math.Max(1, (side[k] * (1 - fx) + side[k + 1] * fx) * (1 - fy) + (side[k + Knots] * (1 - fx) + side[k + Knots + 1] * fx) * fy);
            }
        }

        // Bare paper lies closer to it than what is printed pale on it: as close as most of the cells do.
        var offs = new List<double>(levels.Length);
        for (int c = 0; c < levels.Length; c++)
        {
            double off = levels[c] > 0 ? Math.Abs(levels[c] / ground.Surface[c] - 1) : double.MaxValue;
            if (off <= Off[^1])
            {
                offs.Add(off);
                ground.Count++;
            }
        }

        offs.Sort();
        double most = offs.Count == 0 ? 0 : Math.Clamp(Spreads * offs[offs.Count / 2], Closest, Off[^1]);
        for (int c = 0; c < levels.Length; c++)
        {
            double off = levels[c] > 0 ? Math.Abs(levels[c] / ground.Surface[c] - 1) : double.MaxValue;
            (ground.On[c], ground.Near[c]) = (off <= most, off <= Off[^1]);
        }

        return ground;
    }

    // The knot before a cell and how far on it lies toward the next, each way.
    private static (int Knot, double X, double Y) Place(int cx, int cy, int across, int down)
    {
        double u = (cx + 0.5) / across * (Knots - 1), v = (cy + 0.5) / down * (Knots - 1);
        int x = Math.Min(Knots - 2, (int)u), y = Math.Min(Knots - 2, (int)v);
        return (y * Knots + x, u - x, v - y);
    }

    // The surface's bends cost: the square of each knot's difference from the mean of its neighbours to both sides.
    private static void Stiffen(double[] square, double weight)
    {
        ReadOnlySpan<double> bend = [1, -2, 1];
        for (int way = 0; way < 2; way++)
        {
            int step = way == 0 ? 1 : Knots;
            for (int row = 0; row < Knots; row++)
            {
                for (int n = 0; n + 2 < Knots; n++)
                {
                    int from = way == 0 ? row * Knots + n : n * Knots + row;
                    for (int i = 0; i < 3; i++)
                    {
                        for (int j = 0; j < 3; j++)
                        {
                            square[(from + i * step) * Unknowns + from + j * step] += weight * bend[i] * bend[j];
                        }
                    }
                }
            }
        }

        for (int k = 0; k < Unknowns; k++)
        {
            square[k * Unknowns + k] += 1e-6 * weight;
        }
    }

    // Solves by Cholesky, in place: the answer is left in `side`.
    private static bool Solve(double[] square, double[] side)
    {
        for (int c = 0; c < Unknowns; c++)
        {
            var column = square.AsSpan(c * Unknowns, c + 1);
            for (int r = c; r < Unknowns; r++)
            {
                var row = square.AsSpan(r * Unknowns, c + 1);
                double value = row[c];
                for (int k = 0; k < c; k++)
                {
                    value -= row[k] * column[k];
                }

                if (r == c && value <= 1e-12)
                {
                    return false;
                }

                row[c] = r == c ? Math.Sqrt(value) : value / column[c];
            }
        }

        for (int r = 0; r < Unknowns; r++)
        {
            double value = side[r];
            for (int k = 0; k < r; k++)
            {
                value -= square[r * Unknowns + k] * side[k];
            }

            side[r] = value / square[r * Unknowns + r];
        }

        for (int r = Unknowns - 1; r >= 0; r--)
        {
            double value = side[r];
            for (int k = r + 1; k < Unknowns; k++)
            {
                value -= square[k * Unknowns + r] * side[k];
            }

            side[r] = value / square[r * Unknowns + r];
        }

        return true;
    }
}
