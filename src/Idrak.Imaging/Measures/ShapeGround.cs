// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// A page's pixels made ready to look for shapes on: a large image reduced (whole pixels averaged) to the size its shapes
/// need, and its paper made white everywhere: the light over a page (brighter in the middle, darker to one side) and the
/// paper's own tint are fitted as one smooth surface and divided out, so that a tone says the same all over the page.
/// </summary>
internal sealed class ShapeGround : IDisposable
{
    /// <summary>The width from which on an image is reduced, to at least this many pixels.</summary>
    private const int Wide = 1200;

    /// <summary>The side of a block, in pixels: what tints are told by.</summary>
    public const int Block = 8;

    // The levels a block's most common tone is counted in.
    private const int Tones = 32;

    // The light's surface: how many times it is fitted, and how much darker than it a block may be and still be paper.
    private const int Fits = 4;
    private const float Darker = 0.06f;

    private byte[]? _grey;
    private byte[][]? _colour;

    private ShapeGround(int width, int height, int factor, byte[] grey, byte[][]? colour) => (Width, Height, Factor, _grey, _colour, HasColour) = (width, height, factor, grey, colour, colour is not null);

    /// <summary>The width in reduced pixels.</summary>
    public int Width { get; }

    public int Height { get; }

    /// <summary>The image's pixels a side in a reduced one.</summary>
    public int Factor { get; }

    /// <summary>The pixels: width by height.</summary>
    public int Size => Width * Height;

    /// <summary>The grey levels, the paper 255 (of a pooled array: <see cref="Size"/> of them).</summary>
    public ReadOnlySpan<byte> Grey => _grey.AsSpan(0, Size);

    /// <summary>Whether the page is in colour.</summary>
    public bool HasColour { get; }

    /// <summary>Red (0), green (1) or blue (2) of a page in colour, the paper 255 in each.</summary>
    public ReadOnlySpan<byte> Plane(int channel) => _colour![channel].AsSpan(0, Size);

    /// <summary>The colour of a pixel.</summary>
    public ShapeColour this[int x, int y]
    {
        get
        {
            int at = y * Width + x;
            return _colour is { } c ? new ShapeColour(c[0][at] / 255f, c[1][at] / 255f, c[2][at] / 255f) : new ShapeColour(_grey![at] / 255f, _grey[at] / 255f, _grey[at] / 255f);
        }
    }

    /// <summary>Gives its arrays back.</summary>
    public void Dispose()
    {
        foreach (var plane in _colour ?? [])
        {
            ArrayPool<byte>.Shared.Return(plane);
        }

        if (_grey is not null)
        {
            ArrayPool<byte>.Shared.Return(_grey);
        }

        (_grey, _colour) = (null, null);
    }

    public static ShapeGround Of(MeasuredPage page)
    {
        var image = page.Pixels;
        int factor = Math.Max(1, image.Width / Wide), width = image.Width / factor, height = image.Height / factor;
        var grey = Reduced(page.Grey.Span, image.Width, factor, width, height, null);
        byte[][]? colour = null;
        if (image.Channels >= 3 && image.TryGetPlanes(out var planes, out var levels))
        {
            if (IsColour(planes[0].Span, planes[1].Span, planes[2].Span))
            {
                var bytes = new byte[256];
                bool same = true;
                for (int k = 0; k < Math.Min(256, levels.Length); k++)
                {
                    bytes[k] = (byte)Math.Clamp((int)(levels.Span[k] * 255 + 0.5f), 0, 255);
                    same &= bytes[k] == k;
                }

                colour = [.. Enumerable.Range(0, 3).Select(c => Reduced(planes[c].Span, image.Width, factor, width, height, same ? null : bytes))];
            }
        }
        else if (image.Channels >= 3)
        {
            var pixels = image.Pixels;
            var whole = ArrayPool<byte>.Shared.Rent(image.Width * image.Height);
            try
            {
                colour = [.. Enumerable.Range(0, 3).Select(c =>
                {
                    int size = image.Width * image.Height;
                    for (int i = 0; i < size; i++)
                    {
                        whole[i] = (byte)Math.Clamp((int)(pixels[c * size + i] * 255 + 0.5f), 0, 255);
                    }

                    return Reduced(whole, image.Width, factor, width, height, null);
                })];
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(whole);
            }

            if (!IsColour(colour[0].AsSpan(0, width * height), colour[1], colour[2]))
            {
                Array.ForEach(colour, p => ArrayPool<byte>.Shared.Return(p));
                colour = null;                                                   // a grey page kept in three planes
            }
        }

        Whiten(grey, width, height);
        foreach (var plane in colour ?? [])
        {
            Whiten(plane, width, height);
        }

        return new ShapeGround(width, height, factor, grey, colour);
    }

    // Whether a page is in colour: a few pixels in ten thousand are.
    private static bool IsColour(ReadOnlySpan<byte> red, ReadOnlySpan<byte> green, ReadOnlySpan<byte> blue)
    {
        int coloured = 0, seen = 0;
        for (int i = 0; i < red.Length; i += 13, seen++)
        {
            int most = Math.Max(red[i], Math.Max(green[i], blue[i])), least = Math.Min(red[i], Math.Min(green[i], blue[i]));
            coloured += most - least > 24 ? 1 : 0;
        }

        return coloured * 5000L > seen;
    }

    // The plane with every factor x factor pixels as their mean (its bytes through `levels` when given), in a pooled array.
    private static byte[] Reduced(ReadOnlySpan<byte> plane, int stride, int factor, int width, int height, byte[]? levels)
    {
        var small = ArrayPool<byte>.Shared.Rent(width * height);
        if (factor == 1)
        {
            plane[..(width * height)].CopyTo(small);
        }
        else
        {
            // Down the columns first, whole rows at a time, then each row's groups.
            var sums = ArrayPool<ushort>.Shared.Rent(width * factor);
            try
            {
                var down = sums.AsSpan(0, width * factor);
                int half = factor * factor / 2, area = factor * factor;
                for (int y = 0; y < height; y++)
                {
                    down.Clear();
                    for (int k = 0; k < factor; k++)
                    {
                        Add(plane.Slice((y * factor + k) * stride, down.Length), down);
                    }

                    var to = small.AsSpan(y * width, width);
                    if (factor == 2)
                    {
                        for (int x = 0; x < to.Length; x++)
                        {
                            to[x] = (byte)(down[2 * x] + down[2 * x + 1] + 2 >> 2);
                        }

                        continue;
                    }

                    for (int x = 0, at = 0; x < to.Length; x++)
                    {
                        int sum = half;
                        for (int j = 0; j < factor; j++)
                        {
                            sum += down[at++];
                        }

                        to[x] = (byte)(sum / area);
                    }
                }
            }
            finally
            {
                ArrayPool<ushort>.Shared.Return(sums);
            }
        }

        if (levels is not null)
        {
            foreach (ref byte tone in small.AsSpan(0, width * height))
            {
                tone = levels[tone];
            }
        }

        return small;
    }

    private static void Add(ReadOnlySpan<byte> row, Span<ushort> sums)
    {
        int x = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int half = Vector<ushort>.Count;
            for (; x <= row.Length - Vector<byte>.Count; x += Vector<byte>.Count)
            {
                Vector.Widen(new Vector<byte>(row[x..]), out var low, out var high);
                (new Vector<ushort>(sums[x..]) + low).CopyTo(sums[x..]);
                (new Vector<ushort>(sums[(x + half)..]) + high).CopyTo(sums[(x + half)..]);
            }
        }

        for (; x < row.Length; x++)
        {
            sums[x] += row[x];
        }
    }

    // Divides the light on the paper out of a plane: a surface of the second degree through the blocks' bright tones, those
    // much darker than it (a picture, a tinted area) left out of the next fit.
    private static void Whiten(byte[] plane, int width, int height)
    {
        const int Side = 32;
        int across = Math.Max(1, width / Side), down = Math.Max(1, height / Side);
        var bright = new float[across * down];
        Span<int> tones = stackalloc int[256];
        for (int by = 0; by < down; by++)
        {
            for (int bx = 0; bx < across; bx++)
            {
                tones.Clear();
                int count = 0;
                for (int y = by * Side; y < Math.Min(height, (by + 1) * Side); y += 2)
                {
                    foreach (byte level in plane.AsSpan(y * width + bx * Side, Math.Min(Side, width - bx * Side)))
                    {
                        tones[level]++;
                        count++;
                    }
                }

                // The tone four pixels in five are at or under.
                int seen = 0, tone = 0;
                for (int target = count * 4 / 5; tone < 255 && (seen += tones[tone]) <= target; tone++)
                {
                }

                bright[by * across + bx] = tone;
            }
        }

        var sorted = bright.Order().ToArray();
        float paper = Math.Max(32, sorted[(int)(0.9f * (sorted.Length - 1))]);
        Span<double> surface = [paper, 0, 0, 0, 0, 0];
        Span<double> basis = stackalloc double[6], matrix = stackalloc double[42];
        if (across >= 4 && down >= 4)
        {
            for (int fit = 0; fit < Fits; fit++)
            {
                matrix.Clear();
                int used = 0;
                for (int k = 0; k < bright.Length; k++)
                {
                    Basis(basis, (k % across + 0.5) / across * 2 - 1, (k / across + 0.5) / down * 2 - 1);
                    double at = Value(surface, basis);
                    // The first fit starts from one level for the whole page: it leaves room for the light.
                    if (bright[k] < at - (fit == 0 ? 0.3 : Darker) * 255 || bright[k] > at + 0.3 * 255)
                    {
                        continue;
                    }

                    used++;
                    for (int r = 0; r < 6; r++)
                    {
                        for (int c = 0; c < 6; c++)
                        {
                            matrix[r * 7 + c] += basis[r] * basis[c];
                        }

                        matrix[r * 7 + 6] += basis[r] * bright[k];
                    }
                }

                if (used < 0.25 * bright.Length || !Solve(matrix, surface))
                {
                    surface.Clear();
                    surface[0] = paper;
                    break;
                }
            }
        }

        // The surface along each row, one value for every few pixels (it changes less than a tone can show over them).
        const int Step = 32;
        int parts = (width + Step - 1) / Step;
        for (int y = 0; y < height; y++)
        {
            double v = (y + 0.5) / height * 2 - 1, level = surface[0] + surface[2] * v + surface[5] * v * v, slope = surface[1] + surface[4] * v, bend = surface[3];
            var row = plane.AsSpan(y * width, width);
            for (int k = 0; k < parts; k++)
            {
                double u = Math.Min(width, (k + 0.5) * Step) / width * 2 - 1;
                int more = (int)(255 * 256 / Math.Clamp(level + slope * u + bend * u * u, 16, 255)) - 256;
                if (more > 0)                                                    // white already, to within half a level, where not
                {
                    Lighten(row.Slice(k * Step, Math.Min(Step, width - k * Step)), more);
                }
            }
        }
    }

    // Each tone as much lighter as `more` 256ths of it, 255 at most.
    private static void Lighten(Span<byte> tones, int more)
    {
        int x = 0;
        if (Vector.IsHardwareAccelerated && more <= 256 && Vector<byte>.Count <= tones.Length)
        {
            Vector<ushort> by = new((ushort)more), half = new(128), white = new(255);
            for (; x <= tones.Length - Vector<byte>.Count; x += Vector<byte>.Count)
            {
                Vector.Widen(new Vector<byte>(tones[x..]), out var low, out var high);
                low = Vector.Min(low + Vector.ShiftRightLogical(low * by + half, 8), white);
                high = Vector.Min(high + Vector.ShiftRightLogical(high * by + half, 8), white);
                Vector.Narrow(low, high).CopyTo(tones[x..]);
            }
        }

        for (; x < tones.Length; x++)
        {
            tones[x] = (byte)Math.Min(255, tones[x] + (tones[x] * more + 128 >> 8));
        }
    }

    private static void Basis(Span<double> basis, double u, double v) => (basis[0], basis[1], basis[2], basis[3], basis[4], basis[5]) = (1, u, v, u * u, u * v, v * v);

    private static double Value(ReadOnlySpan<double> surface, ReadOnlySpan<double> basis)
    {
        double sum = 0;
        for (int k = 0; k < 6; k++)
        {
            sum += surface[k] * basis[k];
        }

        return sum;
    }

    // Six equations (rows of seven numbers) solved by elimination; false when they do not say one answer.
    private static bool Solve(Span<double> m, Span<double> answer)
    {
        for (int c = 0; c < 6; c++)
        {
            int pivot = c;
            for (int r = c + 1; r < 6; r++)
            {
                pivot = Math.Abs(m[r * 7 + c]) > Math.Abs(m[pivot * 7 + c]) ? r : pivot;
            }

            if (Math.Abs(m[pivot * 7 + c]) < 1e-9)
            {
                return false;
            }

            for (int k = 0; k < 7; k++)
            {
                (m[c * 7 + k], m[pivot * 7 + k]) = (m[pivot * 7 + k], m[c * 7 + k]);
            }

            for (int r = 0; r < 6; r++)
            {
                double by = r == c ? 0 : m[r * 7 + c] / m[c * 7 + c];
                for (int k = c; k < 7 && by != 0; k++)
                {
                    m[r * 7 + k] -= by * m[c * 7 + k];
                }
            }
        }

        for (int c = 0; c < 6; c++)
        {
            answer[c] = m[c * 7 + 6] / m[c * 7 + c];
        }

        return true;
    }

    /// <summary>A block: its most common tone (0 black to 255 paper), the share of its pixels that are dark ink (in 255ths), and its brightest tone but for a few pixels.</summary>
    public readonly record struct Tone(byte Level, byte Dark, byte Bright);

    /// <summary>The page's blocks, row by row.</summary>
    public (Tone[] Blocks, int Across, int Down) Blocks()
    {
        int across = Width / Block, down = Height / Block;
        var blocks = new Tone[across * down];
        var counts = new int[across * Tones];
        var sums = new int[across * Tones];
        var dark = new int[across];
        for (int by = 0; by < down; by++)
        {
            Array.Clear(counts);
            Array.Clear(sums);
            Array.Clear(dark);
            for (int y = by * Block; y < (by + 1) * Block; y++)
            {
                var row = Grey.Slice(y * Width, across * Block);
                for (int bx = 0; bx < across; bx++)
                {
                    int first = bx * Tones, inked = 0;
                    var eight = row.Slice(bx * Block, Block);
                    if (MemoryMarshal.Read<ulong>(eight) == ulong.MaxValue)
                    {
                        counts[first + Tones - 1] += Block;                      // paper, as most of a page is
                        sums[first + Tones - 1] += Block * 255;
                        continue;
                    }

                    foreach (byte level in eight)
                    {
                        counts[first + (level >> 3)]++;
                        sums[first + (level >> 3)] += level;
                        inked += level < 140 ? 1 : 0;
                    }

                    dark[bx] += inked;
                }
            }

            for (int bx = 0; bx < across; bx++)
            {
                // The most common tone, a tone and its neighbour counted together (a tone on the edge of two).
                int best = 0, most = -1;
                for (int t = 0; t + 1 < Tones; t++)
                {
                    int count = counts[bx * Tones + t] + counts[bx * Tones + t + 1];
                    if (count >= most)
                    {
                        (best, most) = (t, count);
                    }
                }

                int at = bx * Tones + best, level = most <= 0 ? 255 : (sums[at] + sums[at + 1]) / most, bright = Tones - 1;
                for (int seen = 0; bright > 0 && (seen += counts[bx * Tones + bright]) < Block; bright--)
                {
                }

                int own = counts[bx * Tones + bright];
                blocks[by * across + bx] = new Tone((byte)level, (byte)(dark[bx] * 255 / (Block * Block)), (byte)(own > 0 ? sums[bx * Tones + bright] / own : 255));
            }
        }

        return (blocks, across, down);
    }

    /// <summary>The mean colour of the pixels of a box that are near the grey level <paramref name="level"/>.</summary>
    public ShapeColour Mean(int left, int top, int right, int bottom, int level)
    {
        long red = 0, green = 0, blue = 0, count = 0;
        int step = Math.Max(1, Math.Min(right - left, bottom - top) / 40);
        for (int y = Math.Max(0, top); y < Math.Min(Height, bottom); y += step)
        {
            for (int x = Math.Max(0, left); x < Math.Min(Width, right); x += step)
            {
                int at = y * Width + x;
                if (Math.Abs(Grey[at] - level) > 14)
                {
                    continue;
                }

                count++;
                red += _colour is null ? Grey[at] : _colour[0][at];
                green += _colour is null ? Grey[at] : _colour[1][at];
                blue += _colour is null ? Grey[at] : _colour[2][at];
            }
        }

        return count == 0 ? new ShapeColour(level / 255f, level / 255f, level / 255f) : new ShapeColour(red / (255f * count), green / (255f * count), blue / (255f * count));
    }
}
