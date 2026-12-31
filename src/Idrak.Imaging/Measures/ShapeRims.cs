// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// A ring, an oval or a rectangle, turned a little or not, in ink that is more than it: a stamp's rim with a hand's strokes or
/// text across it. The ink's own box says how large it is (a rim is as tall or as wide as all of it), so only its form, its
/// turn and its place along the other way are tried: it is there when nearly all of its line is on ink and its inside is
/// not.
/// </summary>
internal static class ShapeRims
{
    /// <summary>A rim's box and its turn, counterclockwise in degrees.</summary>
    internal readonly record struct Rim(float Left, float Top, float Width, float Height, float Turn);

    // The places of a line that are looked at, and the share of them on ink from which on it is there.
    private const int Places = 72;
    private const float OnInk = 0.9f;

    // The forms tried: widths over heights, and turns in degrees.
    private static readonly float[] Wide = [1, 1.15f, 1.3f, 1.45f, 1.6f, 1.8f, 2, 2.2f];
    private static readonly float[] Turns = [0, -3, 3, -6, 6, -9, 9, -12, 12];

    /// <summary>The rim in the parts <paramref name="own"/> (null: all) of <paramref name="ink"/> within <paramref name="box"/>, or null.</summary>
    public static Rim? Find(InkParts ink, HashSet<int>? own, InkParts.Part box)
    {
        int w = box.Width, h = box.Height;
        if (Math.Min(w, h) < 24)
        {
            return null;
        }

        // The ink as a picture of its own, each pixel with its neighbours: a line's place is right to a pixel or so.
        var on = new bool[w * h];
        foreach (ref readonly var run in ink.Runs)
        {
            if (own?.Contains(run.Part) != false && run.Row >= box.Top && run.Row < box.Bottom)
            {
                for (int y = Math.Max(0, run.Row - box.Top - 1); y <= Math.Min(h - 1, run.Row - box.Top + 1); y++)
                {
                    int from = Math.Max(0, run.First - box.Left - 1), to = Math.Min(w, run.End - box.Left + 1);
                    if (to > from)
                    {
                        on.AsSpan(y * w + from, to - from).Fill(true);
                    }
                }
            }
        }

        Rim? best = null;
        float most = OnInk;
        Span<(float X, float Y)> line = stackalloc (float, float)[Places];
        foreach (bool oval in (ReadOnlySpan<bool>)[true, false])
        {
            foreach (float wide in Wide)
            {
                foreach (float turn in Turns)
                {
                    if (oval && wide == 1 && turn != 0)
                    {
                        continue;                                                // a ring has no turn
                    }

                    // The form with a height of 1, and how far it reaches once turned.
                    var (reachX, reachY) = Line(line, oval, wide, turn);
                    foreach (bool tall in (ReadOnlySpan<bool>)[true, false])
                    {
                        float size = tall ? (h - 3) / (2 * reachY) : (w - 3) / (2 * reachX), halfX = size * reachX, halfY = size * reachY;
                        float room = tall ? w - 2 * halfX : h - 2 * halfY;
                        if (room < -4 || size < 12)
                        {
                            continue;
                        }

                        for (float off = 0; off <= Math.Max(0, room); off += 2)
                        {
                            float cx = tall ? halfX + off : w / 2f, cy = tall ? h / 2f : halfY + off;
                            float share = Share(on, w, h, line, cx, cy, size, 1);
                            // The line itself, and not solid ink: a little inside it (or inside a second line there) is much less.
                            if (share > most && Math.Min(Share(on, w, h, line, cx, cy, size, 0.9f), Share(on, w, h, line, cx, cy, size, 0.78f)) < 0.62f)
                            {
                                most = share;
                                best = new Rim(box.Left + cx - halfX, box.Top + cy - halfY, 2 * halfX, 2 * halfY, turn);
                            }
                        }
                    }
                }
            }
        }

        return best;
    }

    // The places of a form's line about its middle, for a height of 1, turned; gives how far they reach each way.
    private static (float X, float Y) Line(Span<(float X, float Y)> line, bool oval, float wide, float turn)
    {
        float cos = MathF.Cos(turn * MathF.PI / 180), sin = MathF.Sin(turn * MathF.PI / 180), reachX = 0, reachY = 0;
        for (int k = 0; k < line.Length; k++)
        {
            float x, y;
            if (oval)
            {
                float a = 2 * MathF.PI * k / line.Length;
                (x, y) = (wide / 2 * MathF.Cos(a), MathF.Sin(a) / 2);
            }
            else
            {
                // Round the rectangle, from its top-left corner.
                float along = (k + 0.5f) / line.Length * 2 * (wide + 1);
                (x, y) = along < wide ? (along - wide / 2, -0.5f) : along < wide + 1 ? (wide / 2, along - wide - 0.5f)
                    : along < 2 * wide + 1 ? (wide / 2 - (along - wide - 1), 0.5f) : (-wide / 2, 0.5f - (along - 2 * wide - 1));
            }

            line[k] = (x * cos + y * sin, -x * sin + y * cos);
            (reachX, reachY) = (Math.Max(reachX, Math.Abs(line[k].X)), Math.Max(reachY, Math.Abs(line[k].Y)));
        }

        return (reachX, reachY);
    }

    private static float Share(bool[] on, int w, int h, ReadOnlySpan<(float X, float Y)> line, float cx, float cy, float size, float scale)
    {
        int hits = 0, missed = 0, allowed = (int)((1 - OnInk) * line.Length) + 1;
        foreach (var (dx, dy) in line)
        {
            int x = (int)(cx + dx * size * scale), y = (int)(cy + dy * size * scale);
            if (x >= 0 && x < w && y >= 0 && y < h && on[y * w + x])
            {
                hits++;
            }
            else if (++missed > allowed && scale == 1)
            {
                return 0;
            }
        }

        return hits / (float)line.Length;
    }
}
