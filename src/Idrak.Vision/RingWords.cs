// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>An oval on a picture: its middle, its half widths along and across its long way, and its tilt in radians.</summary>
internal readonly record struct Oval(double X, double Y, double A, double B, double Tilt)
{
    /// <summary>The point at an angle of the oval drawn in by some pixels, and the way out of it there.</summary>
    public (double X, double Y, double OutX, double OutY) At(double angle, double inside)
    {
        double a = A - inside, b = B - inside, cos = Math.Cos(angle), sin = Math.Sin(angle), turn = Math.Cos(Tilt), lean = Math.Sin(Tilt);
        double x = a * cos, y = b * sin, nx = b * cos, ny = a * sin, n = Math.Max(1e-9, Math.Sqrt(nx * nx + ny * ny));
        return (X + x * turn - y * lean, Y + x * lean + y * turn, (nx * turn - ny * lean) / n, (nx * lean + ny * turn) / n);
    }
}

/// <summary>
/// The words along the frame of a round or oval stamp: the frame is found in the ink of the place, and the band inside it is rolled
/// out into a straight strip, in which the line segmenter finds them as it finds any words. Those over the top read with their
/// heads outward, those under it mostly with their feet outward: on the strip they stand on their heads, and the caller turns them.
/// </summary>
internal static class RingWords
{
    // A frame is ink on at least this share of its angles; it is looked for at this many.
    private const double Least = 0.62;
    private const int Angles = 120;

    // The band is this share of the oval's lesser half width.
    private const double Band = 0.5;

    // On the strip the frame is one to MostLines lines with ink at this share of its columns, in the upper part of the strip; a second
    // frame inside the ring is one in its lower part, where only thin strokes count.
    private const double FrameLine = 0.6, InnerLine = 0.62, LongRun = 2, Upper = 0.33, Lower = 0.5;
    private const int MostLines = 3;

    // Pieces of the ring are apart where no word stands over one of these shares of the band's depth.
    private static readonly double[] Apart = [0.55, 0.34, 0.2];

    /// <summary>A strip: its picture, the oval it was rolled from and how many pixels of the place one of its pixels is; and its pieces between wide gaps, each [Left, End) and [Top, Bottom).</summary>
    public sealed record Strip(ImageData Image, Oval Oval, double[] AngleAt, int[] Shift, double Scale, IReadOnlyList<(int Left, int Top, int End, int Bottom)> Pieces)
    {
        /// <summary>The box on the place around a part of the strip.</summary>
        public (double Left, double Top, double Right, double Bottom) Box(double left, double top, double right, double bottom)
        {
            double l = double.MaxValue, t = double.MaxValue, r = double.MinValue, b = double.MinValue;
            for (int k = 0; k <= 32; k++)
            {
                foreach (double row in new[] { top, bottom })
                {
                    var (x, y) = Point(left + (right - left) * k / 32, row);
                    (l, t, r, b) = (Math.Min(l, x), Math.Min(t, y), Math.Max(r, x), Math.Max(b, y));
                }
            }

            return (l, t, r, b);
        }

        /// <summary>The place's point that a point of the strip shows.</summary>
        public (double X, double Y) Point(double column, double row)
        {
            int at = (int)Math.Clamp(column, 0, AngleAt.Length - 1);
            var (x, y, _, _) = Oval.At(AngleAt[at], (row + Shift[at]) * Scale - Margin);
            return (x, y);
        }
    }

    private const double Margin = 1;

    /// <summary>The band inside the frame of a place, rolled out; null when the place has no round or oval frame. ink: 0 to 1, 1 for paper.</summary>
    public static Strip? Unroll(ImageData ink, LineSegmentationOptions options)
    {
        int width = ink.Width, height = ink.Height, pixels = width * height;
        if (Math.Min(width, height) < 40)
        {
            return null;
        }

        byte[] levels = ArrayPool<byte>.Shared.Rent(pixels), dark = ArrayPool<byte>.Shared.Rent(pixels), light = ArrayPool<byte>.Shared.Rent(pixels);
        bool[] near = ArrayPool<bool>.Shared.Rent(pixels);
        try
        {
            for (int i = 0; i < pixels; i++)
            {
                levels[i] = (byte)(Math.Clamp(ink.Pixels[i], 0f, 1f) * 255f + 0.5f);
            }

            LineInk.Fill(levels.AsSpan(0, pixels), width, height, options, dark.AsSpan(0, pixels), light.AsSpan(0, pixels), out _);
            near.AsSpan(0, pixels).Clear();
            for (int y = 1; y < height - 1; y++)
            {
                for (int x = 1; x < width - 1; x++)
                {
                    if (dark[y * width + x] != 0)
                    {
                        int at = y * width + x;
                        near[at] = near[at - 1] = near[at + 1] = near[at - width] = near[at + width] = true;
                    }
                }
            }

            if (Frame(near, width, height) is not { } oval)
            {
                return null;
            }

            return Roll(ink, oval, Band * Math.Min(oval.A, oval.B), options);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(levels);
            ArrayPool<byte>.Shared.Return(dark);
            ArrayPool<byte>.Shared.Return(light);
            ArrayPool<bool>.Shared.Return(near);
        }
    }

    // The largest oval on which there is ink at most angles.
    private static Oval? Frame(bool[] near, int width, int height)
    {
        double a = width / 2.0, b = height / 2.0, best = 0;
        var found = default(Oval);
        foreach (double tilt in new[] { 0, -0.08, 0.08, -0.16, 0.16, -0.26, 0.26 })
        {
            for (double u = 0.66; u <= 1.02; u += 0.04)
            {
                for (double v = 0.66; v <= 1.02; v += 0.04)
                {
                    for (double x = -0.12; x <= 0.121; x += 0.04)
                    {
                        for (double y = -0.12; y <= 0.121; y += 0.04)
                        {
                            Try(new Oval(a + x * a, b + y * b, u * a, v * b, tilt), 3);
                        }
                    }
                }
            }
        }

        // Finer around the best one, ever smaller steps.
        best = 0;
        Try(found);
        for (double step = 0.02; step > 0.002; step /= 2)
        {
            for (bool again = true; again;)
            {
                double before = best;
                var o = found;
                foreach (int s in new[] { -1, 1 })
                {
                    Try(o with { X = o.X + s * step * a });
                    Try(o with { Y = o.Y + s * step * b });
                    Try(o with { A = o.A + s * step * a });
                    Try(o with { B = o.B + s * step * b });
                    Try(o with { A = o.A + s * step * a, B = o.B + s * step * b });
                    Try(o with { Tilt = o.Tilt + s * step });
                }

                again = best > before;
            }
        }

        return Share(near, width, height, found, 0) >= Least ? found : null;

        void Try(Oval o, int step = 1)
        {
            // A frame stands in its place: without a bound an oval that no ink holds would grow without end, as the larger one counts more.
            if (Math.Min(o.A, o.B) < 18 || o.A > 1.2 * a || o.B > 1.2 * b)
            {
                return;
            }

            // The outer one of two frames; of two ovals as good the larger.
            double good = Share(near, width, height, o, 0, step) + 0.05 * (o.A / a + o.B / b);
            if (good > best)
            {
                (best, found) = (good, o);
            }
        }
    }

    private static readonly (double Cos, double Sin)[] Around = [.. Enumerable.Range(0, Angles).Select(k => (Math.Cos(2 * Math.PI * k / Angles), Math.Sin(2 * Math.PI * k / Angles)))];

    // On how many of an oval's angles (every step-th of them) ink lies on it, drawn in by some pixels.
    private static double Share(bool[] near, int width, int height, Oval oval, double inside, int step = 1)
    {
        int ink = 0;
        double turn = Math.Cos(oval.Tilt), lean = Math.Sin(oval.Tilt), a = oval.A - inside, b = oval.B - inside;
        for (int k = 0; k < Angles; k += step)
        {
            double x = a * Around[k].Cos, y = b * Around[k].Sin;
            int column = (int)(oval.X + x * turn - y * lean + 0.5), row = (int)(oval.Y + x * lean + y * turn + 0.5);
            ink += column >= 0 && column < width && row >= 0 && row < height && near[row * width + column] ? 1 : 0;
        }

        return ink * step / (double)Angles;
    }

    private static Strip? Roll(ImageData ink, Oval oval, double depth, LineSegmentationOptions options)
    {
        // Equal steps along the middle of the band, from the lowest point on.
        const int Fine = 2048;
        double scale = depth < 24 ? 0.5 : 1, length = 0;
        var along = new double[Fine + 1];
        var (px, py, _, _) = oval.At(Math.PI / 2, depth / 2);
        for (int k = 1; k <= Fine; k++)
        {
            var (x, y, _, _) = oval.At(Math.PI / 2 + 2 * Math.PI * k / Fine, depth / 2);
            length += Math.Sqrt((x - px) * (x - px) + (y - py) * (y - py));
            (along[k], px, py) = (length, x, y);
        }

        int columns = (int)(length / scale), rows = (int)((depth + 2 * Margin) / scale);
        var angles = new double[columns];
        var strip = new float[columns * rows];
        var shift = new int[columns];
        float paper = Paper(ink.Pixels);
        for (int c = 0, k = 0; c < columns; c++)
        {
            double at = c * scale;
            while (k < Fine - 1 && along[k + 1] < at)
            {
                k++;
            }

            angles[c] = Math.PI / 2 + 2 * Math.PI * (k + (at - along[k]) / Math.Max(1e-9, along[k + 1] - along[k])) / Fine;
            for (int r = 0; r < rows; r++)
            {
                var (x, y, _, _) = oval.At(angles[c], r * scale - Margin);
                strip[r * columns + c] = Sample(ink, x, y);
            }
        }

        // The frame is followed along the strip and everything down from it: an oval drawn by hand or pressed askew is never one of
        // geometry, and words touch it.
        var dark = Ink(strip, columns, rows, options);
        int[]? above = null;
        for (int k = 0; k < MostLines; k++)                                                // a frame of two or three lines: the innermost
        {
            var line = Follow(dark, columns, rows, x => above is null ? 0 : above[x] + 3, (int)(Upper * rows), FrameLine);
            if (line is null)
            {
                break;
            }

            above = line;
        }

        // A frame's line that the ones above crossed over to or left in the middle: long thin runs of it.
        if (above is not null)
        {
            var rest = Follow(Thin(dark, columns, rows), columns, rows, x => above[x] + 3, (int)(Upper * rows), 0)!;
            int from = -1, to = -1;
            for (int x = 0; x <= columns; x++)
            {
                if (x < columns && dark[rest[x] * columns + x] != 0)
                {
                    from = from < 0 ? x : from;
                    to = x;
                }
                else if (from >= 0 && (x == columns || x - to > 3))
                {
                    if (to - from > LongRun * rows)
                    {
                        Array.Copy(rest, from, above, from, to + 1 - from);
                    }

                    from = -1;
                }
            }
        }

        if (above is not null)
        {
            // The line's own thickness with it, and the strip levelled along it.
            for (int x = 0; x < columns; x++)
            {
                for (int k = 0; k < 4 && above[x] + 1 < rows && dark[(above[x] + 1) * columns + x] != 0; k++)
                {
                    above[x]++;
                }
            }

            int half = rows / 2;
            for (int x = 0; x < columns; x++)
            {
                int sum = 0;
                for (int k = -half; k <= half; k++)
                {
                    sum += above[((x + k) % columns + columns) % columns];
                }

                shift[x] = (int)Math.Round(sum / (2.0 * half + 1));
            }

            Blank(strip, columns, rows, x => (0, above[x] + 2));
            strip = Levelled(strip, columns, rows, shift);
            dark = Ink(strip, columns, rows, options);
        }

        if (Follow(Thin(dark, columns, rows), columns, rows, _ => (int)(Lower * rows), rows, InnerLine) is { } below)
        {
            Blank(strip, columns, rows, x => (Math.Max(0, below[x] - 3), rows));
        }

        // What is left of the frames has no upright stroke, as every word has: it goes out, and words are counted by theirs.
        dark = Ink(strip, columns, rows, options);
        var thin = Thin(dark, columns, rows);
        var words = new int[columns];
        foreach (var p in LineInk.Parts(dark, columns, rows, 3))
        {
            int upright = 0;
            for (int y = p.Top; y < p.Bottom; y++)
            {
                for (int x = p.Left; x < p.End; x++)
                {
                    upright += dark[y * columns + x] != 0 && thin[y * columns + x] == 0 ? 1 : 0;
                }
            }

            bool word = upright > 0.12 * p.Ink || p.Width < 0.4 * rows;
            for (int y = p.Top; y < p.Bottom; y++)
            {
                for (int x = p.Left; x < p.End; x++)
                {
                    if (dark[y * columns + x] == 0)
                    {
                        continue;
                    }

                    if (word)
                    {
                        words[x] += thin[y * columns + x] == 0 || p.Width < 3 * rows ? 1 : 0;       // longer ones hang on a piece of the frame
                        continue;
                    }

                    dark[y * columns + x] = 0;
                    for (int v = Math.Max(0, y - 1); v <= Math.Min(rows - 1, y + 1); v++)
                    {
                        strip[v * columns + x] = Math.Max(strip[v * columns + x], paper);
                    }
                }
            }
        }

        // It begins in the middle of its widest gap, where no word runs across.
        int gap = 0, widest = 0, start = 0;
        for (int x = 0; x < 2 * columns; x++)
        {
            gap = words[x % columns] == 0 ? gap + 1 : 0;
            if (gap > widest)
            {
                (widest, start) = (gap, (x - gap / 2) % columns);
            }
        }

        if (widest >= columns)
        {
            return null;
        }

        strip = Shifted(strip, columns, rows, start);
        dark = Shifted(dark, columns, rows, start);
        angles = Shifted(angles, columns, 1, start);
        shift = Shifted(shift, columns, 1, start);

        // Its pieces between gaps, wide ones and narrower ones: a sign between two sentences may stand as near as a word.
        var pieces = new List<(int, int, int, int)>();
        foreach (double apart in Apart)
        {
            int wide = Math.Max(3, (int)(apart * rows)), first = -1, last = -1;
            for (int x = 0; x <= columns + wide; x++)
            {
                if (x < columns && words[(x + start) % columns] > 0)
                {
                    first = first < 0 ? x : first;
                    last = x;
                }
                else if (first >= 0 && x - last > wide)
                {
                    int top = rows, bottom = 0;
                    for (int y = 0; y < rows; y++)
                    {
                        if (dark.AsSpan(y * columns + first, last + 1 - first).IndexOfAnyExcept((byte)0) >= 0)
                        {
                            (top, bottom) = (Math.Min(top, y), y + 1);
                        }
                    }

                    if (bottom > top && !pieces.Contains((first, top, last + 1, bottom)))
                    {
                        pieces.Add((first, top, last + 1, bottom));
                    }

                    first = -1;
                }
            }
        }

        return new Strip(new ImageData(strip, 1, rows, columns), oval, angles, shift, scale, pieces);
    }

    private static byte[] Ink(float[] strip, int columns, int rows, LineSegmentationOptions options)
    {
        byte[] levels = new byte[strip.Length], dark = new byte[strip.Length], light = new byte[strip.Length];
        for (int i = 0; i < strip.Length; i++)
        {
            levels[i] = (byte)(Math.Clamp(strip[i], 0f, 1f) * 255f + 0.5f);
        }

        LineInk.Fill(levels, columns, rows, options, dark, light, out _);
        return dark;
    }

    // The line with the most ink from one end of the strip to the other, from a row of each column down to another, that hardly goes up or
    // down: its row at every column; null when there is ink on less of it than the share asked for.
    private static int[]? Follow(byte[] dark, int columns, int rows, Func<int, int> from, int to, double share)
    {
        const int Ink = 4, Step = 3, Out = -1_000_000;
        int high = Math.Min(rows, to);
        var sum = new int[high];
        var back = new sbyte[columns * high];
        for (int x = 0; x < columns; x++)
        {
            var next = new int[high];
            int least = from(x);
            for (int y = 0; y < high; y++)
            {
                int best = sum[y];
                sbyte step = 0;
                if (y > 0 && sum[y - 1] - Step > best)
                {
                    (best, step) = (sum[y - 1] - Step, -1);
                }

                if (y < high - 1 && sum[y + 1] - Step > best)
                {
                    (best, step) = (sum[y + 1] - Step, 1);
                }

                next[y] = y < least ? Out : best + (dark[y * columns + x] != 0 ? Ink : 0);
                back[x * high + y] = step;
            }

            sum = next;
        }

        int at = Array.IndexOf(sum, sum.Max()), ink = 0;
        var line = new int[columns];
        for (int x = columns - 1; x >= 0; x--)
        {
            line[x] = at;
            ink += at >= from(x) && dark[at * columns + x] != 0 ? 1 : 0;
            at += back[x * high + at];
        }

        return ink >= share * columns ? line : null;
    }

    // The ink that stands no higher than a line is thick: of letters the level strokes.
    private static byte[] Thin(byte[] dark, int columns, int rows)
    {
        var thin = new byte[dark.Length];
        int most = Math.Max(3, rows / 9);
        for (int x = 0; x < columns; x++)
        {
            for (int y = 0, first = -1; y <= rows; y++)
            {
                if (y < rows && dark[y * columns + x] != 0)
                {
                    first = first < 0 ? y : first;
                }
                else if (first >= 0)
                {
                    for (int k = first; k < y && y - first <= most; k++)
                    {
                        thin[k * columns + x] = 1;
                    }

                    first = -1;
                }
            }
        }

        return thin;
    }

    // The strip with every column moved up, so that a line on it stands at its top; paper comes in from below.
    private static float[] Levelled(float[] strip, int columns, int rows, int[] line)
    {
        var level = new float[strip.Length];
        float paper = Paper(strip);
        for (int y = 0; y < rows; y++)
        {
            for (int x = 0; x < columns; x++)
            {
                level[y * columns + x] = y + line[x] < rows ? strip[(y + line[x]) * columns + x] : paper;
            }
        }

        return level;
    }

    // The level of the paper: most of a picture is no ink.
    private static float Paper(float[] picture)
    {
        float[] sorted = [.. picture];
        Array.Sort(sorted);
        return sorted[(int)(0.75 * (sorted.Length - 1))];
    }

    // Paper over some rows of every column.
    private static void Blank(float[] strip, int columns, int rows, Func<int, (int From, int To)> where)
    {
        float paper = Paper(strip);
        for (int x = 0; x < columns; x++)
        {
            var (from, to) = where(x);
            for (int y = from; y < Math.Min(rows, to); y++)
            {
                strip[y * columns + x] = paper;
            }
        }
    }

    private static T[] Shifted<T>(T[] values, int columns, int rows, int start)
    {
        var shifted = new T[values.Length];
        for (int y = 0; y < rows; y++)
        {
            Array.Copy(values, y * columns + start, shifted, y * columns, columns - start);
            Array.Copy(values, y * columns, shifted, y * columns + columns - start, start);
        }

        return shifted;
    }

    private static float Sample(ImageData image, double x, double y)
    {
        x = Math.Clamp(x, 0, image.Width - 1.001);
        y = Math.Clamp(y, 0, image.Height - 1.001);
        int left = (int)x, top = (int)y;
        float u = (float)(x - left), v = (float)(y - top);
        int right = Math.Min(left + 1, image.Width - 1), bottom = Math.Min(top + 1, image.Height - 1);
        float[] p = image.Pixels;
        return (p[top * image.Width + left] * (1 - u) + p[top * image.Width + right] * u) * (1 - v) + (p[bottom * image.Width + left] * (1 - u) + p[bottom * image.Width + right] * u) * v;
    }
}
