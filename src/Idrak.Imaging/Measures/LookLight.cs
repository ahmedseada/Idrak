// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// How the light lies on a page's paper: what lies past the paper's edge (a scanner's bed), a shadow along an edge, corners
/// darker than the middle, and what is left uneven, wide or narrow. Each is told in the setting that draws it, from the level
/// of the paper alone.
/// </summary>
internal sealed class LookLight
{
    // How far in from an edge a shadow is looked for (a share of the page), and points of its profile.
    private const double ShadowReach = 0.34;

    private const int Points = 170;

    private readonly LookPaper _paper;
    private double[] _levels = [], _firm = [];
    private double _middle;

    private LookLight(LookPaper paper) => _paper = paper;

    /// <summary>The widest shadow along an edge, in shares of the page (0: none), and how dark it is at the edge.</summary>
    public (double Wide, double Dark) Shadow { get; private set; }

    /// <summary>How much darker the corners are than the middle (0: no more than elsewhere).</summary>
    public double Vignette { get; private set; }

    /// <summary>How uneven the light is besides, in the strength that draws it.</summary>
    public double Uneven { get; private set; }

    /// <summary>The paper's level where the light is full, a share of its middle level.</summary>
    public double Full { get; private set; } = 1;

    /// <summary>What lies past each edge of the paper (top, right, bottom, left).</summary>
    public LookEdge[] Edges { get; private set; } = [];

    /// <summary>The light on <paramref name="paper"/>, the paper of the page of <paramref name="grey"/>.</summary>
    public static LookLight Find(ReadOnlySpan<byte> grey, LookInk ink, LookPaper paper)
    {
        var light = new LookLight(paper);
        int width = ink.Width, height = ink.Height;
        light.Edges = [.. Enumerable.Range(0, 4).Select(_ => default(LookEdge))];
        var shadows = new (double Wide, double Dark)[4];
        var levels = new double[paper.Mean.Length];
        for (int c = 0; c < levels.Length; c++)
        {
            levels[c] = paper.IsPlain(c) ? paper.Mean[c] : 0;
        }

        KeepPaper(levels, paper);

        // A lens's dark corners first: all four of them, else what darkens is a shadow or uneven light.
        double strength = 0, explained = 0, least = 0, midX = 0.5, midY = 0.5;
        for (int k = 0; k < 25; k++)
        {
            double x = 0.4 + 0.05 * (k % 5), y = 0.4 + 0.05 * (k / 5), found = Corners(levels, paper, width, height, x, y, out double part, out double weakest);
            if (part > explained)
            {
                (strength, explained, least, midX, midY) = (found, part, weakest, x, y);
            }
        }

        if (strength > 0.04 && explained > 0.7 && least > 0.35 * strength)
        {
            light.Vignette = Math.Min(0.6, strength);
        }

        // How uneven the middle of the page is, where no shadow of an edge reaches: a shadow is darker than that.
        double inside = Inside(levels, paper, width, height);
        var profile = new double[Points];
        for (int side = 0; side < 4; side++)
        {
            light.Edges[side] = LookEdge.Find(grey, width, height, side, paper.Middle);
            int past = (int)Math.Ceiling(light.Edges[side].Most) + (light.Edges[side].Share > 0 ? 3 : 0);
            Profile(grey, width, height, side, past, profile);
            shadows[side] = FitShadow(profile, (double)past / (side % 2 == 0 ? height : width), light.Vignette + 1.5 * inside);
            light.Shadow = shadows[side].Wide > light.Shadow.Wide ? shadows[side] : light.Shadow;
        }

        // The clear cells' levels with the shadows and the corners taken back.
        var known = new List<double>();
        var firm = new double[levels.Length];
        for (int c = 0; c < levels.Length; c++)
        {
            if (levels[c] <= 0)
            {
                continue;
            }

            double u = (c % paper.Across + 0.5) * paper.Side / width, v = (c / paper.Across + 0.5) * paper.Side / height, factor = 1 - light.Vignette * Corner(u, v, midX, midY);
            for (int side = 0; side < 4; side++)
            {
                double from = side switch { 0 => v, 1 => 1 - u, 2 => 1 - v, _ => u };
                double t = shadows[side].Wide > 0 ? Math.Max(0, 1 - from / shadows[side].Wide) : 0;
                factor *= 1 - shadows[side].Dark * t * t;
            }

            levels[c] /= factor;
            firm[c] = paper.Firm[c] / factor;
            known.Add(levels[c]);
        }

        if (known.Count < 40)
        {
            light.Uneven = light.Vignette = double.NaN;
            return light;
        }

        known.Sort();
        double middle = known[known.Count / 2], sum = 0, square = 0;
        int count = 0;
        foreach (double level in known.GetRange(known.Count / 100, known.Count - known.Count / 50))
        {
            sum += level / middle;
            square += level / middle * (level / middle);
            count++;
        }

        double mean = sum / count, spread = Math.Sqrt(Math.Max(0, square / count - mean * mean));

        // A light of strength A leaves 1 - A g, g between 0 and 1.0 with the middle 0.45 and a spread of 0.148 over a page.
        double uneven = spread / (0.148 * mean + 0.45 * spread);
        light.Uneven = Math.Min(0.6, uneven);
        light.Full = 1 / Math.Max(0.5, 1 - 0.45 * light.Uneven);
        (light._levels, light._firm, light._middle) = (levels, firm, middle);
        return light;
    }

    // Leaves the cells of the page's own paper: of the regions the plain cells make, parted by print, the lightest of the large
    // ones and those as light as it nearly is; a picture's sky or a tinted field is no paper.
    private static void KeepPaper(double[] levels, LookPaper paper)
    {
        const double Large = 0.25, AsLight = 0.97;
        var region = new int[levels.Length];
        var regions = new List<(int Count, double Level)>();
        var stack = new Stack<int>();
        for (int c = 0; c < levels.Length; c++)
        {
            if (levels[c] <= 0 || region[c] != 0)
            {
                continue;
            }

            int number = regions.Count + 1, count = 0;
            double sum = 0;
            region[c] = number;
            stack.Push(c);
            while (stack.Count > 0)
            {
                int at = stack.Pop(), x = at % paper.Across, y = at / paper.Across;
                count++;
                sum += levels[at];
                for (int k = 0; k < 4; k++)
                {
                    int nx = x + (k == 0 ? -1 : k == 1 ? 1 : 0), ny = y + (k == 2 ? -1 : k == 3 ? 1 : 0), next = ny * paper.Across + nx;
                    if (nx >= 0 && ny >= 0 && nx < paper.Across && ny < paper.Down && levels[next] > 0 && region[next] == 0)
                    {
                        region[next] = number;
                        stack.Push(next);
                    }
                }
            }

            regions.Add((count, sum / count));
        }

        if (regions.Count < 2)
        {
            return;
        }

        int largest = regions.Max(r => r.Count);
        double light = regions.Where(r => r.Count >= Large * largest).Max(r => r.Level);
        for (int c = 0; c < levels.Length; c++)
        {
            levels[c] = levels[c] > 0 && regions[region[c] - 1].Level < AsLight * light ? 0 : levels[c];
        }
    }

    // The paper's level at Points places going in from an edge: at each the middle one of the pixels along the edge, which text
    // does not move. A level of 0 where the page ends.
    private static void Profile(ReadOnlySpan<byte> grey, int width, int height, int side, int past, double[] profile)
    {
        int deep = side % 2 == 0 ? height : width, along = side % 2 == 0 ? width : height, step = Math.Max(1, along / 300);
        Span<int> counts = stackalloc int[256];
        for (int k = 0; k < Points; k++)
        {
            int inside = past + (int)(k * ShadowReach * deep / Points);
            if (inside >= deep)
            {
                profile[k] = 0;
                continue;
            }

            counts.Clear();
            int total = 0;
            for (int a = step / 2; a < along; a += step, total++)
            {
                var (x, y) = side switch { 0 => (a, inside), 1 => (width - 1 - inside, a), 2 => (a, height - 1 - inside), _ => (inside, a) };
                counts[grey[y * width + x]]++;
            }

            int level = 255;
            for (int seen = 0; level > 0 && (seen += counts[level]) < 0.4 * total; level--)
            {
            }

            profile[k] = level;
        }
    }

    // The shadow whose fall (darkest at the edge, by the square of how far in) makes the profile nearest to an even or evenly
    // changing paper: its width in shares of the page and its darkness; none where a page without one fits as well, or where the
    // light is as uneven elsewhere (a wide shadow is told from it only when it is dark).
    private static (double Wide, double Dark) FitShadow(double[] profile, double past, double uneven)
    {
        (double, double) best = default;
        double plain = Fitted(profile, 0, out _, out _), least = plain;
        for (double wide = 0.01; wide <= 0.3001; wide += 0.005)
        {
            double off = Fitted(profile, wide, out double level, out double drop);
            if (off < least && level > 0 && drop > 0)
            {
                (least, best) = (off, (wide, Math.Min(0.9, drop / level)));
            }
        }

        var (width, dark) = best;
        return dark >= 0.06 + 0.6 * width + uneven && least < 0.35 * plain && plain / Points > 0.5 ? (Math.Min(0.3, width + past), dark) : default;
    }

    // Least squares of the profile by a level, a slope and a shadow's fall `wide` in (none for 0); what is left of it.
    private static double Fitted(double[] profile, double wide, out double level, out double drop)
    {
        Span<double> m = stackalloc double[9], r = stackalloc double[3], basis = stackalloc double[3];
        m.Clear();
        r.Clear();
        double all = 0;
        for (int k = 0; k < Points; k++)
        {
            if (profile[k] <= 0)
            {
                continue;
            }

            double at = k * ShadowReach / Points, t = wide > 0 ? Math.Max(0, 1 - at / wide) : 0;
            (basis[0], basis[1], basis[2]) = (1, at, -t * t);
            for (int i = 0; i < 3; i++)
            {
                r[i] += basis[i] * profile[k];
                for (int j = 0; j < 3; j++)
                {
                    m[i * 3 + j] += basis[i] * basis[j];
                }
            }

            all += profile[k] * profile[k];
        }

        // Gauss's elimination; a fall that is not there has a row of zeros.
        m[8] += 1e-9;
        m[4] += 1e-9;
        Span<double> x = stackalloc double[3];
        for (int i = 0; i < 3; i++)
        {
            for (int j = i + 1; j < 3; j++)
            {
                double by = m[j * 3 + i] / m[i * 3 + i];
                for (int k = i; k < 3; k++)
                {
                    m[j * 3 + k] -= by * m[i * 3 + k];
                }

                r[j] -= by * r[i];
            }
        }

        double left = all;
        for (int i = 2; i >= 0; i--)
        {
            double value = r[i];
            for (int j = i + 1; j < 3; j++)
            {
                value -= m[i * 3 + j] * x[j];
            }

            x[i] = value / m[i * 3 + i];
            left -= r[i] * r[i] / m[i * 3 + i];
        }

        (level, drop) = (x[0], x[2]);
        return Math.Max(0, left);
    }

    // How much darker than its middle a lens makes a place, in shares of its strength.
    private static double Corner(double u, double v, double midX, double midY)
    {
        double dx = 2 * (u - midX), dy = 2 * (v - midY), d2 = (dx * dx + dy * dy) / 2;
        return Math.Min(1, d2 * d2 * 1.5);
    }

    // How dark a lens's corners are, by least squares, the share of the levels' differences that takes away, and the darkness
    // of the least dark corner alone.
    private static double Corners(double[] levels, LookPaper paper, int width, int height, double midX, double midY, out double explained, out double least)
    {
        Span<double> sums = stackalloc double[6], quarter = stackalloc double[6 * 4];
        sums.Clear();
        quarter.Clear();
        for (int c = 0; c < levels.Length; c++)
        {
            if (levels[c] <= 0)
            {
                continue;
            }

            double u = (c % paper.Across + 0.5) * paper.Side / width, v = (c / paper.Across + 0.5) * paper.Side / height;
            double g = -Corner(u, v, midX, midY), level = levels[c] / Math.Max(1, paper.Middle);
            ReadOnlySpan<double> add = [1, g, level, g * g, g * level, level * level];
            var own = quarter.Slice(6 * ((u < 0.5 ? 0 : 1) + (v < 0.5 ? 0 : 2)), 6);
            for (int k = 0; k < 6; k++)
            {
                sums[k] += add[k];
                own[k] += add[k];
            }
        }

        double strength = Slope(sums, out explained);
        least = strength;
        for (int q = 0; q < 4; q++)
        {
            least = Math.Min(least, quarter[6 * q] < 10 ? strength : Slope(quarter.Slice(6 * q, 6), out _));
        }

        return strength;
    }

    // The slope of a level's fall over its height, and the share of the differences it takes away.
    private static double Slope(ReadOnlySpan<double> sums, out double explained)
    {
        double n = sums[0], gg = sums[3] - sums[1] * sums[1] / n, gv = sums[4] - sums[1] * sums[2] / n, vv = sums[5] - sums[2] * sums[2] / n;
        explained = gg > 1e-9 && vv > 1e-9 ? gv * gv / (gg * vv) : 0;
        double slope = gg > 1e-9 ? gv / gg : 0, level = (sums[2] - slope * sums[1]) / n;
        return level > 0 ? slope / level : 0;
    }

    // The spread of the levels in the page's middle (three to seven tenths each way), a share of their mean.
    private static double Inside(double[] levels, LookPaper paper, int width, int height)
    {
        double sum = 0, square = 0;
        int count = 0;
        for (int c = 0; c < levels.Length; c++)
        {
            double u = (c % paper.Across + 0.5) * paper.Side / width, v = (c / paper.Across + 0.5) * paper.Side / height;
            if (levels[c] > 0 && u is > 0.3 and < 0.7 && v is > 0.3 and < 0.7)
            {
                sum += levels[c];
                square += levels[c] * levels[c];
                count++;
            }
        }

        return count < 10 ? 0 : Math.Sqrt(Math.Max(0, square / count - sum / count * (sum / count))) / (sum / count);
    }

    /// <summary>
    /// How the paper's level changes from cell to cell where its light is smooth, as crumpled paper's does: how far a cell's
    /// level lies from the mean of the cells round it, a share of the middle level, as a normal spread; told from the difference
    /// most cells stay under, and not where <paramref name="crossed"/> says a fold crosses. Not a number for too little paper. Of the paper's <paramref name="firm"/> level, what is faint on it left out, when asked.
    /// </summary>
    public double Ripple(Func<int, int, bool> crossed, bool firm)
    {
        const int Round = 2;
        var (levels, paper, middle) = (firm ? _firm : _levels, _paper, _middle);
        if (levels.Length == 0)
        {
            return double.NaN;
        }

        var offs = new List<double>();
        for (int cy = Round; cy < paper.Down - Round; cy++)
        {
            for (int cx = Round; cx < paper.Across - Round; cx++)
            {
                double level = levels[cy * paper.Across + cx], round = 0;
                int beside = 0;
                for (int dy = -Round; dy <= Round && level > 0; dy++)
                {
                    for (int dx = -Round; dx <= Round; dx++)
                    {
                        double other = levels[(cy + dy) * paper.Across + cx + dx];
                        round += other;
                        beside += other > 0 ? 1 : 0;
                    }
                }

                if (beside == (2 * Round + 1) * (2 * Round + 1) && !crossed((int)((cx + 0.5) * paper.Side), (int)((cy + 0.5) * paper.Side)))
                {
                    offs.Add(Math.Abs(level - round / beside) / middle);
                }
            }
        }

        offs.Sort();
        return offs.Count < 40 ? double.NaN : offs[offs.Count * 85 / 100] / 1.44;
    }
}

/// <summary>What lies past one edge of a page's paper: a scanner's bed, a table, seen where the paper is torn, cut off or lies askew.</summary>
/// <param name="Share">The share of the edge something lies past.</param>
/// <param name="Most">The deepest it reaches into the page, in pixels, but for the corners.</param>
/// <param name="Ragged">How far its border strays from a straight line, in pixels (root mean square).</param>
/// <param name="Jagged">The share of the places (a four hundredth of the edge apart) at which its border turns by two pixels or more.</param>
/// <param name="Level">Its grey level.</param>
internal readonly record struct LookEdge(double Share, double Most, double Ragged, double Jagged, double Level)
{
    // The wedge of paper that may lie before it, and the least it is deep there (a printed line is not), shares of the shorter side.
    private const double Wedge = 0.02, Thin = 0.004;

    // How deep it is looked for (a share of the page's shorter side), the darkness past which a pixel is no paper, and places along an edge.
    private const double Reach = 0.12, Dark = 0.72;

    private const int Places = 400;

    /// <summary>What lies past edge <paramref name="side"/> (0 top, 1 right, 2 bottom, 3 left) of a page whose paper is at <paramref name="paper"/>.</summary>
    public static LookEdge Find(ReadOnlySpan<byte> grey, int width, int height, int side, float paper)
    {
        int along = side % 2 == 0 ? width : height, deepest = (int)(Reach * Math.Min(width, height)), wedge = (int)(Wedge * Math.Min(width, height));
        float dark = paper * (float)Dark;
        var depths = new List<(double At, double Depth)>();
        double levels = 0;
        int seen = 0, sharp = 0;
        for (int k = 0; k < Places; k++)
        {
            int a = (int)((k + 0.5) * along / Places), depth = 0, start = 0;
            int At(int inside, ReadOnlySpan<byte> pixels) => side switch
            {
                0 => pixels[inside * width + a],
                1 => pixels[a * width + width - 1 - inside],
                2 => pixels[(height - 1 - inside) * width + a],
                _ => pixels[a * width + inside],
            };
            // The page may have been turned since: a wedge of paper then lies before the bed.
            while (start < wedge && At(start, grey) >= dark)
            {
                start++;
            }

            double level = 0;
            depth = start;
            while (depth < deepest && At(depth, grey) < dark)
            {
                level += At(depth, grey);
                depth++;
            }

            seen++;
            if (depth == start || (start > 0 && depth - start < Thin * Math.Min(width, height)))
            {
                depths.Add((a, 0));
                continue;
            }

            // A bed ends at the paper's edge, a shadow fades: within a few pixels the page is as light as paper is there.
            int past = At(Math.Min(deepest, depth + 3), grey), before = At(Math.Max(0, depth - 3), grey);
            if (depth >= deepest || past - before < 0.22 * paper || past < 0.6 * paper)
            {
                continue;
            }

            sharp++;
            levels += level / (depth - start);
            depths.Add((a, depth));
        }

        if (sharp < 0.04 * seen || depths.Count < 0.5 * seen)
        {
            return default;
        }

        // Whether the border turns from one place to the next: a torn one everywhere, a drawn one, straight or curved, hardly.
        int beside = 0, steps = 0;
        for (int k = 2; k < depths.Count - 2; k++)
        {
            if (depths[k].Depth > 0 && depths[k - 2].Depth > 0 && depths[k + 2].Depth > 0)
            {
                beside++;
                steps += Math.Abs(depths[k - 2].Depth - 2 * depths[k].Depth + depths[k + 2].Depth) >= 2 ? 1 : 0;
            }
        }

        double most = depths.Where(d => d.At > 0.1 * along && d.At < 0.9 * along).Select(d => d.Depth).DefaultIfEmpty().Max(), at = depths.Average(d => d.At), mean = depths.Average(d => d.Depth);
        double slope = depths.Sum(d => (d.At - at) * (d.Depth - mean)) / Math.Max(1, depths.Sum(d => (d.At - at) * (d.At - at)));
        double off = Math.Sqrt(depths.Average(d => (d.Depth - mean - slope * (d.At - at)) * (d.Depth - mean - slope * (d.At - at))));
        return new LookEdge((double)sharp / seen, most, off, beside > 0 ? (double)steps / beside : 0, levels / sharp);
    }
}
