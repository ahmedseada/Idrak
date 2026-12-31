// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// What a picture or an emblem looks like in two colours: the one most of what is on it has, the next one apart from that (null
/// when there is none), and how much of its box is covered; and whether it is a square machine-read code.
/// </summary>
internal readonly record struct ShapeTones(ShapeColour Main, ShapeColour? Other, float Cover, bool IsCode)
{
    // Places looked at across and down; levels a channel is parted in; how far a colour stands from the paper to be on it, how
    // near two are to be one, and the least share of the second.
    private const int Steps = 72, Levels = 6;
    private const float OnPaper = 0.08f, Same = 0.2f, Least = 0.1f;

    /// <summary>Of a picture <paramref name="width"/> by <paramref name="height"/> whose colour at a pixel <paramref name="at"/> says, as it looks on white paper; null when nothing is on it.</summary>
    public static ShapeTones? Of(Func<int, int, ShapeColour> at, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(at);
        if (width < 2 || height < 2)
        {
            return null;
        }

        var seen = new ShapeColour[Steps * Steps];
        var counts = new int[Levels * Levels * Levels];
        int on = 0;
        for (int k = 0; k < seen.Length; k++)
        {
            var colour = at((int)((k % Steps + 0.5f) * width / Steps), (int)((k / Steps + 0.5f) * height / Steps));
            if (colour.Apart(ShapeColour.White) >= OnPaper)
            {
                seen[on++] = colour;
                counts[Bin(colour)]++;
            }
        }

        if (on < 4)
        {
            return null;
        }

        // The fullest bin's middle, then the mean of all near it; again of what is left.
        var main = Mean(seen.AsSpan(0, on), counts, default, false, out _);
        var other = Mean(seen.AsSpan(0, on), counts, main, true, out int count);
        return new ShapeTones(main, count >= Least * on ? other : null, on / (float)seen.Length, IsSquareCode(at, width, height));
    }

    /// <summary>The share of a picture's places whose colour is near <paramref name="colour"/>: near 1 for an area of that colour.</summary>
    public static float ShareOf(Func<int, int, ShapeColour> at, int width, int height, ShapeColour colour)
    {
        ArgumentNullException.ThrowIfNull(at);
        int like = 0;
        for (int k = 0; k < Steps * Steps; k++)
        {
            like += at((int)((k % Steps + 0.5f) * width / Steps), (int)((k / Steps + 0.5f) * height / Steps)).Apart(colour) < Same ? 1 : 0;
        }

        return like / (float)(Steps * Steps);
    }

    /// <summary>Whether what is on a picture is one filled circle or ellipse as large as its box, all in <paramref name="colour"/>.</summary>
    public static bool IsDisc(Func<int, int, ShapeColour> at, int width, int height, ShapeColour colour)
    {
        ArgumentNullException.ThrowIfNull(at);
        const float Inside = 0.93f, Outside = 1.07f, Whole = 0.97f, Clear = 0.05f;
        int inside = 0, filled = 0, outside = 0, inked = 0;
        for (int k = 0; k < Steps * Steps; k++)
        {
            float x = (k % Steps + 0.5f) / Steps, y = (k / Steps + 0.5f) / Steps, way = 2 * MathF.Sqrt((x - 0.5f) * (x - 0.5f) + (y - 0.5f) * (y - 0.5f));
            var here = at((int)(x * width), (int)(y * height));
            if (way <= Inside)
            {
                (inside, filled) = (inside + 1, filled + (here.Apart(colour) < Same ? 1 : 0));
            }
            else if (way >= Outside)
            {
                (outside, inked) = (outside + 1, inked + (here.Apart(ShapeColour.White) >= Same ? 1 : 0));
            }
        }

        return filled >= Whole * inside && inked <= Clear * outside;
    }

    private static int Bin(ShapeColour colour)
    {
        static int Level(float part) => Math.Clamp((int)(part * Levels), 0, Levels - 1);
        return (Level(colour.Red) * Levels + Level(colour.Green)) * Levels + Level(colour.Blue);
    }

    // The colour most of `seen` has; without what is near `known` when that is told already.
    private static ShapeColour Mean(ReadOnlySpan<ShapeColour> seen, int[] counts, ShapeColour known, bool told, out int count)
    {
        if (told)
        {
            Array.Clear(counts);
            foreach (var colour in seen)
            {
                counts[Bin(colour)] += colour.Apart(known) >= Same ? 1 : 0;
            }
        }

        int most = Array.IndexOf(counts, counts.Max());
        var middle = new ShapeColour((most / (Levels * Levels) + 0.5f) / Levels, (most / Levels % Levels + 0.5f) / Levels, (most % Levels + 0.5f) / Levels);
        float red = 0, green = 0, blue = 0;
        count = 0;
        foreach (var colour in seen)
        {
            if (colour.Apart(middle) < Same && (!told || colour.Apart(known) >= Same))
            {
                (red, green, blue, count) = (red + colour.Red, green + colour.Green, blue + colour.Blue, count + 1);
            }
        }

        return count == 0 ? middle : new ShapeColour(red / count, green / count, blue / count);
    }

    // A square code has a finder in three of its corners: across the middle of each, a dark module, a light one, three dark, a
    // light and a dark one.
    private static bool IsSquareCode(Func<int, int, ShapeColour> at, int width, int height)
    {
        if (width < 21 || height < 21 || width > 1.2f * height || height > 1.2f * width)
        {
            return false;
        }

        float darkest = 1, lightest = 0;
        for (int k = 0; k < 32 * 32; k++)
        {
            float light = 1 - at((k % 32) * (width - 1) / 31, k / 32 * (height - 1) / 31).Darkness;
            (darkest, lightest) = (Math.Min(darkest, light), Math.Max(lightest, light));
        }

        float middle = (darkest + lightest) / 2;
        if (lightest - darkest < 0.5f)
        {
            return false;
        }

        // Across the finders of the left and of the right side, near the top; and of the left one near the bottom.
        return Finder(true, true) && Finder(false, true) && Finder(true, false);

        bool Finder(bool left, bool top)
        {
            for (float down = 0.05f; down <= 0.22f; down += 0.01f)
            {
                int y = (int)((top ? down : 1 - down) * (height - 1));
                if (Crosses(k => 1 - at(left ? k : width - 1 - k, y).Darkness < middle, width))
                {
                    return true;
                }
            }

            return false;
        }

        static bool Crosses(Func<int, bool> dark, int width)
        {
            int k = 0;
            while (k < 0.06f * width && !dark(k))
            {
                k++;
            }

            Span<int> runs = stackalloc int[5];
            int from = k;
            for (int r = 0; r < 5; r++)
            {
                int start = k;
                while (k < width && dark(k) == (r % 2 == 0))
                {
                    k++;
                }

                runs[r] = k - start;
            }

            float module = (k - from) / 7f;
            return module >= 1 && k - from >= 0.12f * width && k - from <= 0.4f * width && Math.Abs(runs[2] - 3 * module) <= 1.1f * module
                   && Math.Abs(runs[0] - module) <= 0.75f * module && Math.Abs(runs[1] - module) <= 0.75f * module && Math.Abs(runs[3] - module) <= 0.75f * module && Math.Abs(runs[4] - module) <= 0.75f * module;
        }
    }
}
