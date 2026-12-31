// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.Intrinsics;

namespace Idrak.Imaging.Measures;

/// <summary>
/// What the page's pixels say of the JPEG they were saved as and of their grain, both told in the 8 by 8 blocks a JPEG is
/// made of. The quality: a JPEG saved again at its own quality comes out the same, at any other it does not. The grain: the
/// blank paper's blocks hold as much of every frequency as the grain put there, less what the JPEG's rounding took and what
/// white cut off, and both can be reckoned back.
/// </summary>
internal static class LookGrain
{
    private const int Side = LookPaper.Block, Size = Side * Side;

    // The luminance table of the JPEG standard's annex K, row by row: what a quality scales (libjpeg's rule).
    private static ReadOnlySpan<byte> Standard =>
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ];

    // Where a DQT's zigzag places its numbers.
    private static ReadOnlySpan<byte> Zigzag =>
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    // The cosine transform's rows (orthonormal, as a JPEG's), and the same by columns.
    private static readonly float[] Forward = Cosines(columns: false), Backward = Cosines(columns: true);

    private static float[] Cosines(bool columns)
    {
        var table = new float[Size];
        for (int k = 0; k < Side; k++)
        {
            for (int n = 0; n < Side; n++)
            {
                double value = (k == 0 ? Math.Sqrt(0.125) : 0.5) * PortableMath.Cos((2 * n + 1) * k * Math.PI / 16);
                table[columns ? n * Side + k : k * Side + n] = (float)value;
            }
        }

        return table;
    }

    /// <summary>The quantization table of <paramref name="quality"/> (1 to 100), row by row.</summary>
    public static void Table(int quality, Span<float> table)
    {
        int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
        for (int k = 0; k < Size; k++)
        {
            table[k] = Math.Clamp((Standard[k] * scale + 50) / 100, 1, 255);
        }
    }

    /// <summary>The luminance table a JPEG file holds, row by row, and the quality whose table is nearest to it; 0 when there is none.</summary>
    public static int Stored(ReadOnlySpan<byte> file, Span<float> table)
    {
        for (int at = 2; at + 4 <= file.Length && file[at] == 0xFF;)
        {
            int marker = file[at + 1], length = (file[at + 2] << 8 | file[at + 3]) + 2;
            if (marker == 0xFF)
            {
                at++;
                continue;
            }

            if (marker == 0xDA || at + length > file.Length)
            {
                break;
            }

            if (marker == 0xDB)
            {
                var segment = file[(at + 4)..(at + length)];
                while (segment.Length >= Size + 1)
                {
                    int wide = segment[0] >> 4 != 0 ? 2 : 1, slot = segment[0] & 15;
                    if (segment.Length < 1 + Size * wide)
                    {
                        break;
                    }

                    if (slot == 0)
                    {
                        for (int k = 0; k < Size; k++)
                        {
                            table[Zigzag[k]] = Math.Max(1, wide == 2 ? segment[1 + 2 * k] << 8 | segment[2 + 2 * k] : segment[1 + k]);
                        }

                        return Nearest(table);
                    }

                    segment = segment[(1 + Size * wide)..];
                }
            }

            at += length;
        }

        return 0;
    }

    // The quality whose table is nearest: the least sum of differences, each beside its own size.
    private static int Nearest(ReadOnlySpan<float> table)
    {
        Span<float> tried = stackalloc float[Size];
        int best = 0;
        float least = float.MaxValue;
        for (int quality = 1; quality <= 100; quality++)
        {
            Table(quality, tried);
            float apart = 0;
            for (int k = 0; k < Size; k++)
            {
                apart += MathF.Abs(tried[k] - table[k]) / (tried[k] + table[k]);
            }

            if (apart < least)
            {
                (least, best) = (apart, quality);
            }
        }

        return best;
    }

    // Blocks read for the quality, and for the grain, at most.
    private const int QualityBlocks = 192, GrainBlocks = 2048;

    // The mean square a block saved again at its own quality is off by: the rounding of its pixels, and of the colours they
    // were read from. And how much more a quality must change a block for the block to tell it from its own.
    private const double Same = 0.35, Telling = 4;

    // How often a block's cut pixels are reckoned back, and how many of its pixels may be cut: what a black and white block
    // was before says nothing.
    private const int Rounds = 6, MostCut = 46;

    // Blocks a quality is given up after when none of them came back the same.
    private const int FirstLook = 48;

    // The least blocks that must come back the same, and the least share of those that could tell.
    private const int LeastSame = 6;

    private const double LeastShare = 0.12;

    /// <summary>
    /// The quality of the JPEG these pixels come from, told from the pixels alone: 0 when they hold no trace of one (they never
    /// were one, were changed since, or its quality is so high that nothing was lost).
    /// </summary>
    public static int Quality(ReadOnlySpan<byte> grey, byte[][] planes, int width, int height, LookPaper paper)
    {
        // Blocks with something in them, those the fewest of whose pixels were cut at black or white, or are coloured
        // (a colour is stored at half the resolution and comes back otherwise), first.
        var places = new List<(int Cut, int At)>();
        var met = new HashSet<ulong>();                                          // a straight edge makes the same block again and again: it counts once
        for (int cy = 0; cy < paper.Down; cy++)
        {
            for (int cx = 0; cx < paper.Across; cx++)
            {
                if (paper.Blank[cy * paper.Across + cx])
                {
                    continue;
                }

                for (int y = cy * paper.Side, bottom = Math.Min(height, y + paper.Side); y + Side <= bottom; y += Side)
                {
                    for (int x = cx * paper.Side + (y / Side & 1) * Side, right = Math.Min(width, (cx + 1) * paper.Side); x + Side <= right; x += 2 * Side)
                    {
                        var (range, cut, print) = Levels(grey, planes, y * width + x, width);
                        if (range >= 16 && cut <= MostCut && met.Add(print))
                        {
                            places.Add((cut, y * width + x));
                        }
                    }
                }
            }
        }

        if (places.Count < LeastSame)
        {
            return 0;
        }

        places.Sort();
        int count = Math.Min(QualityBlocks, places.Count);
        float[] pixels = ArrayPool<float>.Shared.Rent(count * Size), values = ArrayPool<float>.Shared.Rent(count * Size);
        try
        {
            Span<float> table = stackalloc float[Size], rounded = stackalloc float[Size];
            for (int b = 0; b < count; b++)
            {
                var block = pixels.AsSpan(b * Size, Size);
                Read(grey, places[b].At, width, block);
                Transform(block, values.AsSpan(b * Size, Size), Forward, Backward);
            }

            // The quality at which most of the blocks that can tell come back the same.
            int best = 0, most = 0;
            for (int quality = 5; quality <= 98; quality++)
            {
                Table(quality, table);
                int same = 0, telling = 0;
                for (int b = 0; b < count; b++)
                {
                    Round(values.AsSpan(b * Size, Size), table, rounded);
                    if (Expected(rounded, table) < Telling * Same * Size)
                    {
                        continue;
                    }

                    telling++;
                    if (telling == FirstLook && same == 0)
                    {
                        break;                                                   // plainly another quality
                    }

                    same += IsSame(pixels.AsSpan(b * Size, Size), rounded, table) ? 1 : 0;
                }

                if (same >= LeastSame && same >= LeastShare * telling && same > most)
                {
                    (best, most) = (quality, same);
                }
            }

            return best;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(pixels);
            ArrayPool<float>.Shared.Return(values);
        }
    }

    // Whether a block comes back the same when it is saved again with the table. What a JPEG makes lighter than white or darker
    // than black was cut, so there the block may have been anything beyond: it is taken as what the rounding makes of it, a
    // few times over.
    private static bool IsSame(ReadOnlySpan<float> block, Span<float> rounded, ReadOnlySpan<float> table)
    {
        Span<float> back = stackalloc float[Size], whole = stackalloc float[Size], values = stackalloc float[Size];
        for (int n = 0; n < Rounds; n++)
        {
            Transform(rounded, back, Backward, Forward);
            if (Off(block, back) <= Same * Size)
            {
                return true;
            }

            for (int k = 0; k < Size; k += Vector256<float>.Count)
            {
                Vector256<float> seen = Vector256.Create(block[k..]), made = Vector256.Create(back[k..]);
                var white = Vector256.GreaterThanOrEqual(seen, Vector256.Create(127f)) & Vector256.GreaterThan(made, seen);
                var black = Vector256.LessThanOrEqual(seen, Vector256.Create(-128f)) & Vector256.LessThan(made, seen);
                Vector256.ConditionalSelect(white | black, made, seen).CopyTo(whole[k..]);
            }

            Transform(whole, values, Forward, Backward);
            Round(values, table, rounded);
        }

        return false;
    }

    // The square difference rounding makes on values that are no multiples of the table's steps already.
    private static double Expected(ReadOnlySpan<float> rounded, ReadOnlySpan<float> table)
    {
        double sum = 0;
        for (int k = 0; k < Size; k++)
        {
            sum += rounded[k] != 0 ? table[k] * table[k] / 12 : 0;
        }

        return sum;
    }

    // A block's darkest to lightest level, and how many of its pixels are black or white, or coloured; and a number of its own for its pixels.
    private static (int Range, int Cut, ulong Print) Levels(ReadOnlySpan<byte> grey, byte[][] planes, int at, int width)
    {
        int least = 255, most = 0, cut = 0;
        ulong print = 14695981039346656037UL;
        for (int y = 0; y < Side; y++, at += width)
        {
            foreach (byte v in grey.Slice(at, Side))
            {
                least = Math.Min(least, v);
                most = Math.Max(most, v);
                cut += v is 0 or 255 ? 1 : 0;
                print = (print ^ v) * 1099511628211UL;
            }

            for (int x = at; planes.Length >= 3 && x < at + Side; x++)
            {
                cut += LookColour.Apart(planes[0][x], planes[1][x], planes[2][x]) > 12 ? 2 : 0;
            }
        }

        return (most - least, cut, print);
    }

    private static void Read(ReadOnlySpan<byte> grey, int at, int width, Span<float> block)
    {
        for (int y = 0; y < Side; y++, at += width)
        {
            var row = grey.Slice(at, Side);
            for (int x = 0; x < Side; x++)
            {
                block[y * Side + x] = row[x] - 128;
            }
        }
    }

    // first x block x second's transpose: rows of the block added with the first table's weights, then across with the second's.
    private static void Transform(ReadOnlySpan<float> block, Span<float> result, float[] first, float[] second)
    {
        Span<float> half = stackalloc float[Size];
        for (int i = 0; i < Side; i++)
        {
            var sum = Vector256<float>.Zero;
            for (int j = 0; j < Side; j++)
            {
                sum += Vector256.Create(block.Slice(j * Side, Side)) * first[i * Side + j];
            }

            sum.CopyTo(half[(i * Side)..]);
        }

        for (int i = 0; i < Side; i++)
        {
            var sum = Vector256<float>.Zero;
            for (int j = 0; j < Side; j++)
            {
                sum += Vector256.Create((ReadOnlySpan<float>)second.AsSpan(j * Side, Side)) * half[i * Side + j];
            }

            sum.CopyTo(result[(i * Side)..]);
        }
    }

    private static void Round(ReadOnlySpan<float> values, ReadOnlySpan<float> table, Span<float> rounded)
    {
        for (int k = 0; k < Size; k += Vector256<float>.Count)
        {
            var step = Vector256.Create(table[k..]);
            (Vector256.Round(Vector256.Create(values[k..]) / step) * step).CopyTo(rounded[k..]);
        }
    }

    // The square difference of a block and what it comes back as: whole levels from black to white.
    private static float Off(ReadOnlySpan<float> block, ReadOnlySpan<float> back)
    {
        var sum = Vector256<float>.Zero;
        for (int k = 0; k < Size; k += Vector256<float>.Count)
        {
            var level = Vector256.Min(Vector256.Max(Vector256.Round(Vector256.Create(back[k..])), Vector256.Create(-128f)), Vector256.Create(127f));
            var apart = level - Vector256.Create(block[k..]);
            sum += apart * apart;
        }

        return Vector256.Sum(sum);
    }

    /// <summary>
    /// The grain on the blank paper as a normal noise's sigma in grey levels, before the JPEG of <paramref name="table"/> (empty:
    /// none) and before what was over white was cut; NaN when there is too little blank paper. <paramref name="alike"/> says how
    /// much of the mean grain the calmer parts of the paper have: about 1 for a grain, far less for what lies in some places only.
    /// </summary>
    public static double Noise(ReadOnlySpan<byte> grey, int width, LookPaper paper, ReadOnlySpan<float> table, out double alike)
    {
        alike = 1;
        int across = paper.Side / Side, perCell = across * across;
        long all = (long)paper.Blanks * perCell;
        if (all < 32)
        {
            return double.NaN;
        }

        // Every so many of the blank cells' blocks, their energy at each frequency; the levels they stand at.
        int stride = (int)Math.Max(1, all / GrainBlocks);
        Span<float> block = stackalloc float[Size], values = stackalloc float[Size];
        double sum = 0, level = 0;
        int kept = 0, fine = 0, grained = 0;
        for (int f = 0; f < Size; f++)
        {
            fine += IsFine(f) ? 1 : 0;
        }

        // A grain is alike all over the paper: what a JPEG or a copier leaves beside the letters is not. So the energy of groups
        // of blocks near each other too.
        var groups = new List<double>();
        double group = 0;
        long seen = 0;
        float speck = Math.Max(12, 7 * paper.Spread);
        for (int c = 0; c < paper.Blank.Length; c++)
        {
            if (!paper.Blank[c])
            {
                continue;
            }

            int x0 = c % paper.Across * paper.Side, y0 = c / paper.Across * paper.Side;
            for (int k = 0; k < perCell; k++, seen++)
            {
                if (seen % stride != 0)
                {
                    continue;
                }

                Read(grey, (y0 + k / across * Side) * width + x0 + k % across * Side, width, block);
                float least = paper.Level[c] - 128 - speck;
                if (Vector256.LessThanAny(Vector256.Min(Lowest(block, 0), Lowest(block, 32)), Vector256.Create(least)))
                {
                    continue;                                                    // a speck, not the grain
                }

                Transform(block, values, Forward, Backward);
                float energy = 0;
                for (int f = 0; f < Size; f++)
                {
                    energy += IsFine(f) ? values[f] * values[f] : 0;
                }

                sum += energy;
                grained += energy > 1 ? 1 : 0;
                level += values[0] / Side + 128;
                kept++;
                group += energy;
                if (kept % Together == 0)
                {
                    groups.Add(group / Together);
                    group = 0;
                }
            }
        }

        if (kept < 32)
        {
            return double.NaN;
        }

        groups.Sort();
        double calm = groups[groups.Count * 3 / 10] / fine, variance = sum / kept / fine;
        alike = calm / Math.Max(1e-9, variance);
        if (variance < 0.01 || grained < LeastGrained * kept)
        {
            return 0;                                                            // no grain, or none the JPEG left; marks here and there are no grain
        }

        double sigma = Math.Sqrt(table.IsEmpty ? Math.Max(0, variance - 1 / 12.0) : BeforeRounding(variance, table));
        return Uncut(sigma, 255 - level / kept);
    }

    // So many blocks near each other make a group.
    private const int Together = 8;

    // The least share of the blank paper's blocks a grain is seen in.
    private const double LeastGrained = 0.25;

    private static Vector256<float> Lowest(ReadOnlySpan<float> block, int from) => Vector256.Min(
        Vector256.Min(Vector256.Create(block[from..]), Vector256.Create(block[(from + 8)..])), Vector256.Min(Vector256.Create(block[(from + 16)..]), Vector256.Create(block[(from + 24)..])));

    // The frequencies the grain is told from: the slowest are the light's, which is not even.
    private static bool IsFine(int f) => f % Side + f / Side >= 3;

    // The variance of a normal grain whose blocks, rounded by the table, are left with `variance` a frequency.
    private static double BeforeRounding(double variance, ReadOnlySpan<float> table)
    {
        double low = 0, high = 60;
        for (int k = 0; k < 40; k++)
        {
            double sigma = 0.5 * (low + high), left = 0;
            int fine = 0;
            for (int f = 0; f < Size; f++)
            {
                if (IsFine(f))
                {
                    left += Rounded(sigma, table[f]);
                    fine++;
                }
            }

            (low, high) = left / fine > variance ? (low, sigma) : (sigma, high);
        }

        return low * low;
    }

    // The variance a normal value of `sigma` keeps when it is rounded to steps of `step`.
    private static double Rounded(double sigma, double step)
    {
        if (sigma <= 0.05 * step)
        {
            return 0;
        }

        if (sigma > step)
        {
            return sigma * sigma + step * step / 12;
        }

        double sum = 0;
        for (int n = 1; n <= 8; n++)
        {
            sum += (2 * n - 1) * 2 * Tail((n - 0.5) * step / sigma);
        }

        return step * step * sum;
    }

    /// <summary>The share of a normal distribution above <paramref name="z"/> (Abramowitz and Stegun 26.2.17).</summary>
    internal static double Tail(double z)
    {
        if (z < 0)
        {
            return 1 - Tail(-z);
        }

        double t = 1 / (1 + 0.2316419 * z);
        return z > 8 ? 0 : 0.3989422804 * PortableMath.Exp(-z * z / 2) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    }

    // The mean under white of a grain on the lightest paper it can be told on (one sigma over white), in the sigma left of it.
    private const double Sparse = 0.36;

    // The sigma of a grain whose values over white were cut, from the sigma left and how far their mean lies under white. For
    // a paper a sigmas under white, both follow from a; the mean under white over the sigma left grows with a.
    private static double Uncut(double sigma, double under)
    {
        if (sigma <= 0 || under > 3 * sigma)
        {
            return sigma;
        }

        if (under < Sparse * sigma)
        {
            return 0;                                                            // a few marks on white, which no grain leaves
        }

        double low = -1, high = 4;
        for (int k = 0; k < 30; k++)
        {
            double a = 0.5 * (low + high);
            var (mean, spread) = Cut(a);
            (low, high) = mean / spread > under / sigma ? (low, a) : (a, high);
        }

        return sigma / Cut(low).Spread;
    }

    // How far under white a unit grain round a paper `a` under white lies when what is over white is cut, and its spread.
    private static (double Mean, double Spread) Cut(double a)
    {
        double density = 0.3989422804 * PortableMath.Exp(-a * a / 2), below = 1 - Tail(a);
        double mean = density + a * below, square = (a * a + 1) * below + a * density;
        return (mean, Math.Sqrt(Math.Max(1e-9, square - mean * mean)));
    }
}
