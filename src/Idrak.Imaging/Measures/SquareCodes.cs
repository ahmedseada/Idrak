// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The square machine-read codes of a page's pixels, by what such a code is found by: a finder in three of its corners, across
/// whose middle, along and down, stand a dark module, a light one, three dark, a light and a dark one.
/// </summary>
internal static class SquareCodes
{
    // What is darker than this is a dark module; the least pixels a module has; how far a run may be from its length, in modules
    // and pixels.
    private const byte Dark = 128;

    // (Every grey that is dark, to search a row for: a range search boxes its bounds until it is optimized.)
    private static readonly SearchValues<byte> Darks = SearchValues.Create([.. Enumerable.Range(0, Dark).Select(grey => (byte)grey)]);

    private const float LeastModule = 1.4f, Off = 0.45f, OffPixels = 0.6f;

    // Rows a finder is seen in, at least; how unlike the three may be in size, their two sides in length, and how far their
    // corner from a right one; modules along a side; and how much of the code is dark.
    private const int FewestRows = 2, FewestModules = 19, MostModules = 80;
    private const float Unlike = 0.35f, Uneven = 0.12f, Slanting = 0.12f, LeastDark = 0.25f, MostDark = 0.75f;

    private sealed class Finder
    {
        public float X, Y, Module;
        public int Rows;
    }

    /// <summary>The boxes of the square codes on <paramref name="ground"/>, in its pixels.</summary>
    public static List<(int Left, int Top, int Width, int Height)> Find(ShapeGround ground)
    {
        ArgumentNullException.ThrowIfNull(ground);
        var finders = Finders(ground);
        finders.RemoveAll(f => f.Rows < FewestRows);
        var codes = new List<(int Left, int Top, int Width, int Height)>();
        for (int a = 0; a < finders.Count; a++)
        {
            for (int b = 0; b < finders.Count; b++)
            {
                for (int c = b + 1; c < finders.Count; c++)
                {
                    if (b != a && c != a && Code(ground, finders[a], finders[b], finders[c]) is { } code && !codes.Contains(code))
                    {
                        codes.Add(code);
                    }
                }
            }
        }

        return codes;
    }

    // The code with a finder at `corner` and one at the end of each of its two sides.
    private static (int Left, int Top, int Width, int Height)? Code(ShapeGround ground, Finder corner, Finder one, Finder other)
    {
        float module = (corner.Module + one.Module + other.Module) / 3;
        float ax = one.X - corner.X, ay = one.Y - corner.Y, bx = other.X - corner.X, by = other.Y - corner.Y;
        float a = MathF.Sqrt(ax * ax + ay * ay), b = MathF.Sqrt(bx * bx + by * by), side = (a + b) / 2;
        if (!(side > 0) || Math.Abs(a - b) > Uneven * side || Math.Abs(ax * bx + ay * by) > Slanting * a * b || side / module + 7 is < FewestModules or > MostModules
            || Math.Abs(corner.Module - module) > Unlike * module || Math.Abs(one.Module - module) > Unlike * module || Math.Abs(other.Module - module) > Unlike * module)
        {
            return null;
        }

        float past = 3.5f * module, fourthX = one.X + bx, fourthY = one.Y + by;
        int left = (int)MathF.Round(Math.Min(Math.Min(corner.X, fourthX), Math.Min(one.X, other.X)) - past), right = (int)MathF.Round(Math.Max(Math.Max(corner.X, fourthX), Math.Max(one.X, other.X)) + past);
        int top = (int)MathF.Round(Math.Min(Math.Min(corner.Y, fourthY), Math.Min(one.Y, other.Y)) - past), bottom = (int)MathF.Round(Math.Max(Math.Max(corner.Y, fourthY), Math.Max(one.Y, other.Y)) + past);
        (left, top, right, bottom) = (Math.Max(0, left), Math.Max(0, top), Math.Min(ground.Width, right), Math.Min(ground.Height, bottom));
        long dark = 0;
        for (int y = top; y < bottom; y++)
        {
            foreach (byte grey in ground.Grey.Slice(y * ground.Width + left, right - left))
            {
                dark += grey < Dark ? 1 : 0;
            }
        }

        float share = dark / (float)Math.Max(1, (long)(right - left) * (bottom - top));
        return share is >= LeastDark and <= MostDark ? (left, top, right - left, bottom - top) : null;
    }

    private static List<Finder> Finders(ShapeGround ground)
    {
        var finders = new List<Finder>();
        Span<int> edges = stackalloc int[6];
        for (int y = 0; y < ground.Height; y++)
        {
            var row = ground.Grey.Slice(y * ground.Width, ground.Width);
            int count = 0;
            for (int x = row.IndexOfAny(Darks); x >= 0 && x < row.Length;)
            {
                // The dark run from x, then the light one after it.
                int dark = row[x..].IndexOfAnyExcept(Darks), end = dark < 0 ? row.Length : x + dark;
                if (count == 6)
                {
                    edges[2..].CopyTo(edges);
                    count = 4;
                }

                (edges[count], edges[count + 1]) = (x, end);
                count += 2;
                if (count == 6 && Module(edges[1] - edges[0], edges[2] - edges[1], edges[3] - edges[2], edges[4] - edges[3], edges[5] - edges[4]) is { } module)
                {
                    Down(ground, finders, (edges[2] + edges[3]) / 2, y, module);
                }

                int light = end >= row.Length ? -1 : row[end..].IndexOfAny(Darks);
                x = light < 0 ? row.Length : end + light;
            }
        }

        return finders;
    }

    // The module of five runs that are a finder's, or null.
    private static float? Module(int a, int b, int c, int d, int e)
    {
        float module = (a + b + c + d + e) / 7f, off = Off * module + OffPixels;
        return module >= LeastModule && Math.Abs(c - 3 * module) <= 2 * off && Math.Abs(a - module) <= off && Math.Abs(b - module) <= off && Math.Abs(d - module) <= off && Math.Abs(e - module) <= off ? module : null;
    }

    // Looks down through a finder's middle: the same runs stand there.
    private static void Down(ShapeGround ground, List<Finder> finders, int x, int y, float module)
    {
        int most = (int)(5 * module) + 2;
        var grey = ground.Grey;
        int width = ground.Width, height = ground.Height;
        int Run(ReadOnlySpan<byte> grey, int from, int step, bool dark)
        {
            int k = 0;
            while (k < most && from + k * step is var at && at >= 0 && at < height && grey[at * width + x] < Dark == dark)
            {
                k++;
            }

            return k;
        }

        int up = Run(grey, y, -1, true), down = Run(grey, y + 1, 1, true), above = Run(grey, y - up, -1, false), below = Run(grey, y + 1 + down, 1, false);
        int first = Run(grey, y - up - above, -1, true), last = Run(grey, y + 1 + down + below, 1, true);
        if (Module(first, above, up + down, below, last) is not { } other || Math.Abs(other - module) > Unlike * module)
        {
            return;
        }

        float middle = y + 0.5f + (down - up) / 2f;
        foreach (var known in finders)
        {
            if (Math.Abs(known.X - x) <= 2 * module && Math.Abs(known.Y - middle) <= 2 * module)
            {
                known.X += (x - known.X) / (known.Rows + 1);
                known.Y += (middle - known.Y) / (known.Rows + 1);
                known.Module += ((module + other) / 2 - known.Module) / (known.Rows + 1);
                known.Rows++;
                return;
            }
        }

        finders.Add(new Finder { X = x, Y = middle, Module = (module + other) / 2, Rows = 1 });
    }
}
