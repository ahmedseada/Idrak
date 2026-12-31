// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// A page's colours: whether it has any, is grey, or is black and white alone; the colour of its paper; bands of a highlighter
/// over its lines; and how far the red and the blue of its ink lie apart.
/// </summary>
internal static class LookColour
{
    /// <summary>What a page's pixels are.</summary>
    internal enum Kind
    {
        /// <summary>Two levels alone, with nothing between.</summary>
        BlackAndWhite,

        /// <summary>Greys.</summary>
        Grey,

        /// <summary>Colours.</summary>
        Colour,
    }

    /// <summary>The bytes of an image's channels, read and never written: its own where it holds bytes, else made of its values.</summary>
    public static byte[][] Planes(ImageData image)
    {
        int size = image.Width * image.Height;
        if (image.TryGetPlanes(out var planes, out var levels) && levels.Length == 256 && Array.TrueForAll([1, 64, 128, 192, 255], v => MathF.Abs(levels.Span[v] * 255 - v) < 0.01f))
        {
            var own = new byte[planes.Length][];
            int found = 0;
            for (; found < own.Length && MemoryMarshal.TryGetArray(planes[found], out var held) && held is { Offset: 0, Array: { } array } && array.Length >= size; found++)
            {
                own[found] = array;
            }

            if (found == own.Length)
            {
                return own;
            }
        }

        return PillowImageOps.Bytes(image);
    }

    // Rows read: one in so many.
    private const int Every = 3;

    /// <summary>What the pixels are: colours when more than <paramref name="least"/> of them (a share) lie further than <paramref name="far"/> levels from grey.</summary>
    public static Kind Of(byte[][] planes, ReadOnlySpan<byte> grey, int width, int height, int far, double least)
    {
        if (planes.Length >= 3)
        {
            long coloured = 0;
            int rows = 0;
            for (int y = 0; y < height; y += Every, rows++)
            {
                ReadOnlySpan<byte> red = planes[0].AsSpan(y * width, width), green = planes[1].AsSpan(y * width, width), blue = planes[2].AsSpan(y * width, width);
                int x = 0;
                var limit = new Vector<byte>((byte)far);
                for (; x <= width - Vector<byte>.Count; x += Vector<byte>.Count)
                {
                    Vector<byte> r = new(red[x..]), g = new(green[x..]), b = new(blue[x..]);
                    var apart = Vector.Max(r, Vector.Max(g, b)) - Vector.Min(r, Vector.Min(g, b));
                    if (Vector.GreaterThanAny(apart, limit))
                    {
                        for (int k = x; k < x + Vector<byte>.Count; k++)
                        {
                            coloured += Apart(red[k], green[k], blue[k]) > far ? 1 : 0;
                        }
                    }
                }

                for (; x < width; x++)
                {
                    coloured += Apart(red[x], green[x], blue[x]) > far ? 1 : 0;
                }
            }

            if (coloured > least * rows * width)
            {
                return Kind.Colour;
            }
        }

        // Black and white: next to no pixel between the two levels most are at.
        Span<int> counts = stackalloc int[256];
        counts.Clear();
        int all = 0;
        for (int y = 0; y < height; y += Every)
        {
            foreach (byte v in grey.Slice(y * width, width))
            {
                counts[v]++;
            }

            all += width;
        }

        int low = 0, high = 0;
        for (int v = 0; v < 256; v++)
        {
            low = v < 128 && counts[v] > counts[low] ? v : low;
            high = v >= 128 && counts[v] > (high == 0 ? 0 : counts[high]) ? v : high;
        }

        long near = 0;
        for (int v = 0; v < 256; v++)
        {
            near += Math.Abs(v - low) <= 3 || Math.Abs(v - high) <= 3 ? counts[v] : 0;
        }

        return high > 0 && counts[low] > 0 && all - near <= 0.0005 * all ? Kind.BlackAndWhite : Kind.Grey;
    }

    /// <summary>How far a colour's strongest channel lies from its weakest.</summary>
    public static int Apart(byte r, byte g, byte b) => Math.Max(r, Math.Max(g, b)) - Math.Min(r, Math.Min(g, b));

    /// <summary>The colour of the paper: the middle one of its clear cells' means, a channel at a time; grey three times for a grey page.</summary>
    public static (double Red, double Green, double Blue) Paper(byte[][] planes, int width, LookPaper paper)
    {
        Span<double> colour = stackalloc double[3];
        if (planes.Length < 3)
        {
            return (paper.Middle, paper.Middle, paper.Middle);
        }

        var means = new List<float>();
        int side = paper.Side;
        for (int c = 0; c < 3; c++)
        {
            means.Clear();
            for (int cell = 0; cell < paper.Clear.Length; cell++)
            {
                if (!paper.Blank[cell])
                {
                    continue;
                }

                int sum = 0, count = 0;
                for (int y = 1; y < side; y += 4)
                {
                    var row = planes[c].AsSpan((cell / paper.Across * side + y) * width + cell % paper.Across * side, side);
                    for (int x = 1; x < side; x += 2, count++)
                    {
                        sum += row[x];
                    }
                }

                means.Add((float)sum / count);
            }

            means.Sort();
            colour[c] = means.Count == 0 ? paper.Middle : means[means.Count / 2];
        }

        return (colour[0], colour[1], colour[2]);
    }

    /// <summary>Whether each clear cell has the hue of the page's paper: its channels in the same proportion, within <paramref name="most"/>. A cell with ink on it is taken as alike.</summary>
    public static bool[] Alike(byte[][] planes, int width, LookPaper paper, (double Red, double Green, double Blue) colour, double most)
    {
        var alike = new bool[paper.Clear.Length];
        Array.Fill(alike, true);
        if (planes.Length < 3)
        {
            return alike;
        }

        int side = paper.Side;
        double red = colour.Red / Math.Max(1, colour.Green), blue = colour.Blue / Math.Max(1, colour.Green);
        for (int cell = 0; cell < alike.Length; cell++)
        {
            if (!paper.Clear[cell])
            {
                continue;
            }

            int r = 0, g = 0, b = 0;
            for (int y = 1; y < side; y += 4)
            {
                int at = (cell / paper.Across * side + y) * width + cell % paper.Across * side;
                for (int x = 1; x < side; x += 3)
                {
                    r += planes[0][at + x];
                    g += planes[1][at + x];
                    b += planes[2][at + x];
                }
            }

            double green = Math.Max(1, g);
            alike[cell] = Math.Abs(r / green - red) <= most * red && Math.Abs(b / green - blue) <= most * blue;
        }

        return alike;
    }

    /// <summary>
    /// Bands of a see-through marker over text: rows of cells most of whose paper has one strong light colour the page's paper
    /// has not, longer than high and about a line high, with writing in them and no line drawn round them. Pale ones, whose
    /// weakest channel is not under <paramref name="strong"/> of the strongest, are left out: a tinted field, a pale line of
    /// print look the same.
    /// </summary>
    public static int Highlights(byte[][] planes, int width, int height, LookInk ink, LookText text, (double Red, double Green, double Blue) paper, double strong)
    {
        if (planes.Length < 3 || text.LetterHeight < 4)
        {
            return 0;
        }

        // Squares of a third of a letter: marked when most of their pixels beside the ink are light and coloured (a coloured letter
        // is not what a marker leaves).
        int side = Math.Clamp(text.LetterHeight / 3, 4, 24), across = width / side, down = height / side;
        var marked = new bool[across * down];
        double[] white = [paper.Red, paper.Green, paper.Blue];
        for (int cy = 0; cy < down; cy++)
        {
            for (int cx = 0; cx < across; cx++)
            {
                int hits = 0, read = 0;
                for (int y = 1; y < side; y += 2)
                {
                    int at = (cy * side + y) * width + cx * side;
                    for (int x = 1; x < side; x += 2)
                    {
                        if (77 * planes[0][at + x] + 150 * planes[1][at + x] + 29 * planes[2][at + x] < 256 * ink.Dark)
                        {
                            continue;
                        }

                        read++;
                        double r = planes[0][at + x] / white[0], g = planes[1][at + x] / white[1], b = planes[2][at + x] / white[2];
                        double most = Math.Max(r, Math.Max(g, b)), least = Math.Min(r, Math.Min(g, b));
                        hits += most > 0.88 && least < strong * most ? 1 : 0;
                    }
                }

                marked[cy * across + cx] = hits > 0.5 * read && 4 * read >= side / 2 * (side / 2);
            }
        }

        // Bands: squares joined side by side, and pieces of one row that large letters part, each long enough for one itself (the
        // letters of a pale line are not).
        const int LeastLong = 9;
        var pieces = new List<(int Top, int Left, int Right, int Bottom, int Count)>();
        var stack = new Stack<int>();
        for (int c = 0; c < marked.Length; c++)
        {
            if (!marked[c])
            {
                continue;
            }

            int left = across, right = 0, top = down, bottom = 0, count = 0;
            stack.Push(c);
            marked[c] = false;
            while (stack.Count > 0)
            {
                int at = stack.Pop(), x = at % across, y = at / across;
                (left, right, top, bottom, count) = (Math.Min(left, x), Math.Max(right, x), Math.Min(top, y), Math.Max(bottom, y), count + 1);
                ReadOnlySpan<int> beside = [x > 0 ? at - 1 : -1, x < across - 1 ? at + 1 : -1, y > 0 ? at - across : -1, y < down - 1 ? at + across : -1];
                foreach (int other in beside)
                {
                    if (other >= 0 && marked[other])
                    {
                        marked[other] = false;
                        stack.Push(other);
                    }
                }
            }

            if (bottom - top + 1 is >= 3 and <= 12 && right - left + 1 >= LeastLong && count >= 0.5 * (right - left + 1) * (bottom - top + 1))
            {
                pieces.Add((top, left, right, bottom, count));
            }
        }

        const int Parted = 6;                                                    // squares, two letters' heights
        for (int k = 0; k < pieces.Count; k++)
        {
            for (int n = k + 1; n < pieces.Count; n++)
            {
                var (one, other) = (pieces[k], pieces[n]);
                int shared = Math.Min(one.Bottom, other.Bottom) - Math.Max(one.Top, other.Top) + 1, gap = Math.Max(one.Left, other.Left) - Math.Min(one.Right, other.Right) - 1;
                if (gap <= Parted && 3 * shared >= 2 * Math.Min(one.Bottom - one.Top + 1, other.Bottom - other.Top + 1))
                {
                    pieces[k] = (Math.Min(one.Top, other.Top), Math.Min(one.Left, other.Left), Math.Max(one.Right, other.Right), Math.Max(one.Bottom, other.Bottom), one.Count + other.Count);
                    pieces.RemoveAt(n);
                    n = k;                                                       // it may reach further pieces now
                }
            }
        }

        int bands = 0;
        foreach (var (top, left, right, bottom, count) in pieces)
        {
            int wide = right - left + 1, high = bottom - top + 1;
            bands += high <= 12 && wide >= 2 * high && count >= 0.45 * wide * high && IsWritten(ink, text, left * side, (right + 1) * side, top * side, (bottom + 1) * side)
                && !IsField(planes[1], width, height, ink.Dark, left * side, (right + 1) * side, top * side, (bottom + 1) * side, side) ? 1 : 0;
        }

        return bands;
    }

    // Whether a band has letters in it, a few at least.
    private static bool IsWritten(LookInk ink, LookText text, int left, int right, int top, int bottom)
    {
        const int Few = 3;
        int found = 0;
        var parts = ink.Parts.Parts;
        for (int i = 0; i < parts.Length && found < Few; i++)
        {
            int x = (parts[i].Left + parts[i].End) / 2, y = (parts[i].Top + parts[i].Bottom) / 2;
            found += text.IsWritten(i) && x >= left && x < right && y >= top && y < bottom ? 1 : 0;
        }

        return found >= Few;
    }

    // Whether a band is a field of a table or a box: a line is drawn along its top or its foot.
    private static bool IsField(byte[] plane, int width, int height, int dark, int left, int right, int top, int bottom, int near)
    {
        foreach (int edge in (ReadOnlySpan<int>)[top, bottom])
        {
            for (int y = Math.Max(1, edge - near); y < Math.Min(height - 1, edge + near); y++)
            {
                int hits = 0;
                for (int x = left; x < right; x++)
                {
                    // Within a pixel up or down: the line may climb a little.
                    int at = y * width + x;
                    hits += plane[at] < dark || plane[at - width] < dark || plane[at + width] < dark ? 1 : 0;
                }

                if (hits > 0.85 * (right - left))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // How far apart the colours are looked for, and how much of a stroke's sides is compared, in pixels.
    private const int MostApart = 9, Reach = 8;

    /// <summary>How far the blue of the ink lies from its red, in pixels (across and down): the shift at which all the strokes' cuts in the one are most like those in the other; not a number for too few.</summary>
    public static (double X, double Y) Apart(byte[][] planes, int width, int height, LookStrokes strokes, int least)
    {
        if (planes.Length < 3)
        {
            return (0, 0);
        }

        const int Along = 6, Side = Reach + MostApart;
        Span<double> across = stackalloc double[2 * MostApart + 1], down = stackalloc double[2 * MostApart + 1];
        Span<int> red = stackalloc int[2 * Side + 1], blue = stackalloc int[2 * Side + 1];
        across.Clear();
        down.Clear();
        int uprights = 0, levels = 0, stride = Math.Max(1, strokes.Cuts.Count / 600);
        for (int n = 0; n < strokes.Cuts.Count; n += stride)
        {
            var cut = strokes.Cuts[n];
            if (cut.Dark < 0.4 || cut.X < Side || cut.X + Side + Along >= width || cut.Y < Side || cut.Y + Side + Along >= height)
            {
                continue;
            }

            Profile(planes[0], width, cut, red);
            Profile(planes[2], width, cut, blue);
            (uprights, levels) = cut.Upright ? (uprights + 1, levels) : (uprights, levels + 1);
            var sums = cut.Upright ? across : down;
            for (int shift = -MostApart; shift <= MostApart; shift++)
            {
                double sum = 0;
                for (int i = -Reach; i <= Reach; i++)
                {
                    double off = blue[Side + i + shift] - red[Side + i];
                    sum += off * off;
                }

                sums[shift + MostApart] += sum;
            }
        }

        return (uprights < least ? double.NaN : Lowest(across), levels < least ? double.NaN : Lowest(down));

        // The darkness across a stroke in one channel, from its own lightest.
        static void Profile(byte[] plane, int width, in LookStrokes.Cut cut, Span<int> profile)
        {
            int light = 0;
            for (int i = 0; i < profile.Length; i++)
            {
                int sum = 0;
                for (int k = 0; k < Along; k++)
                {
                    sum += cut.Upright ? plane[(cut.Y + k) * width + cut.X + i - Side] : plane[(cut.Y + i - Side) * width + cut.X + k];
                }

                profile[i] = sum;
                light = Math.Max(light, sum);
            }

            foreach (ref int value in profile)
            {
                value = light - value;
            }
        }

        // The place of the least sum, between the whole pixels by the curve through it and its neighbours.
        static double Lowest(ReadOnlySpan<double> sums)
        {
            int best = MostApart;
            for (int k = 0; k < sums.Length; k++)
            {
                best = sums[k] < sums[best] ? k : best;
            }

            if (best == 0 || best == sums.Length - 1)
            {
                return best - MostApart;
            }

            double before = sums[best - 1], after = sums[best + 1], bend = before - 2 * sums[best] + after;
            return best - MostApart + (bend > 0 ? 0.5 * (before - after) / bend : 0);
        }
    }
}
