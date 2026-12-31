// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// The upright rectangles of a page put on whole pixels (<see cref="DocumentDrawOptions.WholePixels"/>), as viewers draw
/// them, all in a surface's pixels, y down: a filled one's edges to the nearest ones, one narrower than a few pixels keeping
/// its width and its middle and never less than a pixel (a table's rule is one dark line, not two pale ones, and two cells
/// that share an edge leave no gap); a clip's and an image's outwards, so what they show meets what is beside it.
/// </summary>
internal static class WholePixels
{
    /// <summary>A side this far from level or upright, in pixels, is.</summary>
    private const float Level = 1f / 64;

    /// <summary>How much of a pixel an edge must reach into it to touch it.</summary>
    private const float Touch = 1f / 64;

    /// <summary>A side shorter than this many pixels keeps its width, not its two edges.</summary>
    private const float Narrow = 4f;

    /// <summary>
    /// A fill's rectangles on whole pixels: one alone, or several drawn as one path that turn the same way; null when the
    /// path is anything else, or its rule makes holes of them (<paramref name="evenOdd"/> with several).
    /// </summary>
    public static PixelOutline? Filled(PixelOutline path, bool evenOdd)
    {
        if (Rectangles(path) is not { } boxes || (boxes.Count > 1 && evenOdd))
        {
            return null;
        }

        if (boxes.Exists(b => b.Turn > 0f) && boxes.Exists(b => b.Turn < 0f))
        {
            return null;                                                       // a hole, or a frame's inside
        }

        var into = new PixelOutline();
        foreach (var (minX, minY, maxX, maxY, _) in boxes)
        {
            if (minX == maxX && minY == maxY)
            {
                continue;                                                      // a point fills nothing
            }

            var (left, right) = Nearest(minX, maxX);
            var (top, bottom) = Nearest(minY, maxY);
            into.Polygon([left, top, right, top, right, bottom, left, bottom]);
        }

        return into;
    }

    /// <summary>A rectangular clip out to the pixels it touches; null when the path is not one upright rectangle that shows something.</summary>
    public static PixelOutline? Clipped(PixelOutline path)
    {
        if (Rectangles(path) is not [var (minX, minY, maxX, maxY, _)] || !(maxX > minX) || !(maxY > minY))
        {
            return null;
        }

        var (left, right) = Outwards(minX, maxX);
        var (top, bottom) = Outwards(minY, maxY);
        var into = new PixelOutline();
        into.Polygon([left, top, right, top, right, bottom, left, bottom]);
        return into;
    }

    /// <summary>The pixels [first, end) of a line of <paramref name="size"/> that a span touches: one at least where it is on it.</summary>
    public static (int First, int End) Touched(float from, float to, int size)
    {
        var (first, end) = Outwards(from, to);
        return ((int)Math.Clamp(first, 0f, size), (int)Math.Clamp(end, 0f, size));
    }

    /// <summary>Whether four corners (x, y pairs, in turn) are an upright rectangle's.</summary>
    public static bool Upright(ReadOnlySpan<float> c) =>
        (Near(c[1], c[3]) && Near(c[2], c[4]) && Near(c[5], c[7]) && Near(c[6], c[0])) || (Near(c[0], c[2]) && Near(c[3], c[5]) && Near(c[4], c[6]) && Near(c[7], c[1]));

    private static bool Near(float a, float b) => MathF.Abs(a - b) <= Level;

    private static (float First, float End) Outwards(float from, float to)
    {
        float first = MathF.Floor(from + Touch), end = MathF.Ceiling(to - Touch);
        return end > first ? (first, end) : (MathF.Floor((from + to) / 2), MathF.Floor((from + to) / 2) + 1f);
    }

    private static (float First, float End) Nearest(float from, float to)
    {
        float size = to - from;
        if (size >= Narrow)
        {
            return (MathF.Floor(from + 0.5f), MathF.Floor(to + 0.5f));
        }

        float whole = MathF.Max(1f, MathF.Floor(size + 0.5f)), first = MathF.Floor((from + to - whole) / 2 + 0.5f);
        return (first, first + whole);
    }

    // The path's contours as boxes (y down), each with the way it turns (its area, signed), when every one is an upright
    // rectangle; else null. A path of anything else is given up at its first contour that is not.
    private static List<(float MinX, float MinY, float MaxX, float MaxY, float Turn)>? Rectangles(PixelOutline path)
    {
        var verbs = path.Verbs;
        var points = path.Points;
        if (verbs.Length < 4 || verbs[1..4].ContainsAnyExcept(OutlineVerb.Line))
        {
            return null;
        }

        var boxes = new List<(float, float, float, float, float)>();
        int v = 0, at = 0;
        while (v < verbs.Length)
        {
            if (verbs[v++] != OutlineVerb.Move)
            {
                return null;
            }

            int lines = 0;
            while (v < verbs.Length && verbs[v] == OutlineVerb.Line)
            {
                (lines, v) = (lines + 1, v + 1);
            }

            if (v < verbs.Length && verbs[v] == OutlineVerb.Close)
            {
                v++;
            }

            if (lines is not (3 or 4))
            {
                return null;
            }

            var p = points.Slice(at, 2 * (lines + 1));
            at += p.Length;
            float minX = MathF.Min(MathF.Min(p[0], p[2]), MathF.Min(p[4], p[6])), maxX = MathF.Max(MathF.Max(p[0], p[2]), MathF.Max(p[4], p[6]));
            float minY = MathF.Min(MathF.Min(p[1], p[3]), MathF.Min(p[5], p[7])), maxY = MathF.Max(MathF.Max(p[1], p[3]), MathF.Max(p[5], p[7]));
            if (!float.IsFinite(maxX - minX + maxY - minY) || !Upright(p) || (lines == 4 && !(Near(p[8], p[0]) && Near(p[9], p[1]))))
            {
                return null;
            }

            // The outline is held with y up.
            boxes.Add((minX, -maxY, maxX, -minY, (p[2] - p[0]) * (p[5] - p[3]) - (p[4] - p[2]) * (p[3] - p[1])));
        }

        return boxes;
    }
}
