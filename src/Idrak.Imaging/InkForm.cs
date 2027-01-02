// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// What tells a letter's ink from another's however alike they are laid over each other: how many pieces it is in and how many
/// holes it has. A dot that touches its letter or a hole full of ink makes another letter, or none.
/// </summary>
internal static class InkForm
{
    // The levels holes are looked for at, and how much paler than the ink around it a hole is at the least.
    private static readonly float[] Levels = [0.35f, 0.45f, 0.55f, 0.65f, 0.75f];
    private const float Paler = 0.12f;

    /// <summary>How many holes ink has, those half full of ink among them: places paler than all the ink around them.</summary>
    /// <param name="ink">The ink, row by row, its darkest about 1.</param>
    /// <param name="width">Its rows' length.</param>
    /// <param name="least">The smallest hole that counts, in pixels.</param>
    public static int Holes(ReadOnlySpan<float> ink, int width, double least)
    {
        int most = 0;
        foreach (float level in Levels)
        {
            most = Math.Max(most, Areas(ink, width, level, inked: false).Count(a => !a.Edge && a.Size >= least && a.Palest <= level - Paler));
        }

        return most;
    }

    /// <summary>The most pieces ink is in at any of the levels holes are looked for at, no piece smaller than <paramref name="least"/> pixels: those tied by pale ink stand apart at one.</summary>
    public static int Apart(ReadOnlySpan<float> ink, int width, double least)
    {
        int most = 0;
        foreach (float level in Levels)
        {
            most = Math.Max(most, Areas(ink, width, level, inked: true).Count(a => a.Size >= least));
        }

        return most;
    }

    /// <summary>The pieces and holes of ink whose edge is at a half, no piece or hole smaller than <paramref name="least"/> pixels.</summary>
    public static (int Pieces, int Holes) Of(ReadOnlySpan<float> ink, int width, double least) =>
        (Areas(ink, width, 0.5f, inked: true).Count(a => a.Size >= least), Areas(ink, width, 0.5f, inked: false).Count(a => !a.Edge && a.Size >= least));

    /// <summary>How long the outline of ink is, in pixels: how often rows and columns cross it, for lines every way.</summary>
    public static double Outline(ReadOnlySpan<float> ink, int width)
    {
        int crossed = 0;
        for (int i = 0; i < ink.Length; i++)
        {
            crossed += i % width > 0 && ink[i] >= 0.5f != ink[i - 1] >= 0.5f ? 1 : 0;
            crossed += i >= width && ink[i] >= 0.5f != ink[i - width] >= 0.5f ? 1 : 0;
        }

        return Math.PI / 4 * crossed;
    }

    /// <summary>The pieces of ink over a level, each as its places.</summary>
    public static IEnumerable<List<int>> Pieces(ReadOnlySpan<float> ink, int width, float level) => Areas(ink, width, level, inked: true).Select(a => a.Places);

    /// <summary>Ink without its pieces smaller than <paramref name="least"/> pixels and its holes smaller than <paramref name="hole"/>, its edge at a half.</summary>
    public static void Cleared(float[] ink, int width, double least, double hole)
    {
        foreach (var area in Areas(ink, width, 0.5f, inked: false).Where(a => !a.Edge && a.Size < hole))
        {
            area.Places.ForEach(i => Filled(ink, i));
        }

        foreach (var area in Areas(ink, width, 0.5f, inked: true).Where(a => a.Size < least))
        {
            foreach (int i in area.Places)
            {
                ink[i] = Math.Min(ink[i], 0.45f);
            }
        }
    }

    /// <summary>
    /// Ink in more pieces than it should be (its edge at a half) closed along the scan's ink: from its largest piece to the one
    /// that is reached by the way with the most ink at its palest place (a stroke the scan thinned has ink all along it, the gap
    /// between a letter and its dot has hardly any), the shortest of these, until it is in <paramref name="pieces"/> or no ink leads on.
    /// </summary>
    /// <param name="ink">The ink.</param>
    /// <param name="scanned">The ink scanned, the same places.</param>
    /// <param name="width">Their rows' length.</param>
    /// <param name="pieces">How many pieces there should be.</param>
    /// <param name="least">The smallest piece that counts.</param>
    /// <param name="pen">Half the width of the stroke that closes a gap.</param>
    public static void Closed(float[] ink, float[] scanned, int width, int pieces, double least, double pen)
    {
        const float Leads = 0.07f;
        int height = ink.Length / width;
        for (int closed = 0; closed < 6; closed++)
        {
            var areas = Areas(ink, width, 0.5f, inked: true).Where(a => a.Size >= least).OrderByDescending(a => a.Size).ToList();
            if (areas.Count <= pieces)
            {
                return;
            }

            // The ways from the largest piece over ink, by their palest place and then their length, the darker the shorter.
            var goal = new bool[ink.Length];
            areas.Skip(1).ToList().ForEach(a => a.Places.ForEach(i => goal[i] = true));
            var cost = new (float Pale, float Way)[ink.Length];
            var from = new int[ink.Length];
            Array.Fill(cost, (float.MaxValue, 0));
            var open = new PriorityQueue<int, (float Pale, float Way)>();
            foreach (int i in areas[0].Places)
            {
                (cost[i], from[i]) = ((0, 0), -1);
                open.Enqueue(i, (0, 0));
            }

            int end = -1;
            while (open.TryDequeue(out int i, out var at))
            {
                if (at.CompareTo(cost[i]) > 0)
                {
                    continue;
                }

                if (goal[i])
                {
                    end = i;
                    break;
                }

                int x = i % width, y = i / width;
                for (int b = Math.Max(0, y - 1); b <= Math.Min(height - 1, y + 1); b++)
                {
                    for (int a = Math.Max(0, x - 1); a <= Math.Min(width - 1, x + 1); a++)
                    {
                        int next = b * width + a;
                        var way = (Math.Max(at.Pale, 1 - scanned[next]), at.Way + (a == x || b == y ? 1f : 1.414f) / scanned[next]);
                        if (scanned[next] >= Leads && way.CompareTo(cost[next]) < 0)
                        {
                            (cost[next], from[next]) = (way, i);
                            open.Enqueue(next, way);
                        }
                    }
                }
            }

            if (end < 0)
            {
                return;
            }

            for (int i = end; i >= 0; i = from[i])
            {
                int x = i % width, y = i / width, reach = (int)Math.Ceiling(pen + 0.5);
                for (int b = Math.Max(0, y - reach); b <= Math.Min(height - 1, y + reach); b++)
                {
                    for (int a = Math.Max(0, x - reach); a <= Math.Min(width - 1, x + reach); a++)
                    {
                        float held = (float)Math.Clamp(pen + 0.5 - Math.Sqrt((a - x) * (a - x) + (b - y) * (b - y)), 0, 1);
                        ink[b * width + a] = Math.Max(ink[b * width + a], held);
                    }
                }
            }
        }
    }

    private static void Filled(float[] ink, int i) => ink[i] = Math.Max(ink[i], 0.55f);

    // Connected places over a level (corners joining them), or under it (corners not), with whether they reach the edge.
    private sealed record Area(List<int> Places, bool Edge, float Palest)
    {
        public int Size => Places.Count;
    }

    private static List<Area> Areas(ReadOnlySpan<float> ink, int width, float level, bool inked)
    {
        int height = ink.Length / width;
        var seen = new bool[ink.Length];
        var open = new Stack<int>();
        var areas = new List<Area>();
        for (int start = 0; start < ink.Length; start++)
        {
            if (seen[start] || ink[start] >= level != inked)
            {
                continue;
            }

            var places = new List<int>();
            bool edge = false;
            float palest = 1;
            seen[start] = true;
            open.Push(start);
            while (open.TryPop(out int i))
            {
                places.Add(i);
                palest = Math.Min(palest, ink[i]);
                int x = i % width, y = i / width;
                edge |= x == 0 || y == 0 || x == width - 1 || y == height - 1;
                for (int b = Math.Max(0, y - 1); b <= Math.Min(height - 1, y + 1); b++)
                {
                    for (int a = Math.Max(0, x - 1); a <= Math.Min(width - 1, x + 1); a++)
                    {
                        int next = b * width + a;
                        if (!seen[next] && (inked || a == x || b == y) && ink[next] >= level == inked)
                        {
                            seen[next] = true;
                            open.Push(next);
                        }
                    }
                }
            }

            areas.Add(new Area(places, edge, palest));
        }

        return areas;
    }
}
