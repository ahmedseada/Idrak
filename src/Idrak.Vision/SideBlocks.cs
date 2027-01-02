// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Vision;

/// <summary>What of a page lies on its side: all of it, or the boxes of some blocks.</summary>
internal sealed class SideLook
{
    /// <summary>Whether the whole page does, and whether its ink leaves no doubt of it.</summary>
    public bool Whole, Sure;

    /// <summary>The boxes of the blocks; Strong is 1 where the ink leaves no doubt.</summary>
    public List<InkPart> Blocks = [];
}

/// <summary>
/// The places of a page whose words lie on their side: a page scanned on its side, a wide table turned to fit a page that is
/// upright otherwise. Letters of a row stand beside each other at a small gap with their feet or their heads on one line; those of
/// words on their side do so one over the other. Every part of ink counts for the direction in which its neighbour stands so, and
/// where one direction has nearly all the counts, the words run in it. Which way up they stand the ink does not say.
/// </summary>
internal static class SideBlocks
{
    // Letters stand no further apart than this share of their height, their feet or heads on one line to this share of it.
    private const double Gap = 1.1, Level = 0.1;

    // Parts lower than this are points and noise; a part's neighbour is at least this share of its height.
    private const int Lowest = 6;
    private const double Alike = 0.4;

    // Counts are summed over squares of this many letters' heights, and looked at with the squares around them.
    private const double Square = 3;

    // Words lie on their side where there are this many counts for it, and so many times as many as for level ones: with nobody to
    // ask only where nearly all are; with a reader who is asked afterwards, wherever it may be.
    private const double Least = 12, Sure = 4, Maybe = 1.5;

    // Blocks up to this many letters' heights apart are one when hardly a level row stands in what holds both.
    private const double Apart = 40;

    /// <summary>Looks at a page's parts of ink; asked: whether a reader is asked about what is found.</summary>
    public static SideLook Find(List<InkPart> ink, int width, int height, bool asked)
    {
        var look = new SideLook();
        double times = asked ? Maybe : Sure;
        var parts = ink.FindAll(p => p.Height > 1 && p.Width > 1 && ((p.Height < 0.12 * height && p.Width < 0.3 * width) || (p.Width < 0.12 * width && p.Height < 0.3 * height)));
        if (parts.Count < Least)
        {
            return look;
        }

        var turned = parts.ConvertAll(p => new InkPart(p.Top, p.Left, p.Bottom, p.End, p.Ink, p.Strong));
        float letter = Math.Min(LineLinker.TypicalHeight(CollectionsMarshal.AsSpan(parts), height), LineLinker.TypicalHeight(CollectionsMarshal.AsSpan(turned), width));
        double[] level = Votes(parts, letter), side = Votes(turned, letter);
        double allLevel = level.Sum(), allSide = side.Sum();
        if (allSide < Least)
        {
            return look;
        }

        look.Blocks = Blocks(parts, level, side, letter, width, height);
        for (double reach = 2 * letter; reach < Apart * letter; reach *= 2)
        {
            for (int a = 0; a < look.Blocks.Count; a++)
            {
                for (int b = look.Blocks.Count - 1; b > a; b--)
                {
                    var (p, q) = (look.Blocks[a], look.Blocks[b]);
                    var both = Hull(p, q);
                    if (Away(p, q) <= reach && Sum(both) is var (l, s) && s > times * l)
                    {
                        look.Blocks[a] = both;
                        look.Blocks.RemoveAt(b);
                        b = look.Blocks.Count;                                             // others may be within its reach now
                    }
                }
            }
        }

        look.Blocks.RemoveAll(b => Sum(b) is var (l, s) && (s < Least || s <= times * l));
        for (int k = 0; k < look.Blocks.Count; k++)
        {
            var grown = Grow(look.Blocks[k]);
            look.Blocks[k] = grown with { Strong = Sum(grown) is var (l, s) && s > Sure * l ? 1 : 0 };
        }

        if (allSide >= 2 * Least && allSide > times * allLevel && look.Blocks.Count > 0)
        {
            // Nearly all of the page: it lies on its side itself, unless level words stand around its largest block (the head and the
            // number of a page that is upright).
            var (l, s) = look.Blocks.Select(Sum).MaxBy(v => v.Side);
            look.Whole = allLevel - l < 3 || allLevel - l < 2 * (allSide - s);
            look.Sure = allSide > Sure * allLevel;
        }

        return look;

        // The counts of the parts in a box.
        (double Level, double Side) Sum(InkPart box)
        {
            double l = 0, s = 0;
            for (int i = 0; i < parts.Count; i++)
            {
                if (IsIn(parts[i], box))
                {
                    l += level[i];
                    s += side[i];
                }
            }

            return (l, s);
        }

        // A block with the parts close around it that are in no level row (words of one letter or two, which count for neither).
        InkPart Grow(InkPart box)
        {
            for (bool again = true; again;)
            {
                again = false;
                for (int i = 0; i < parts.Count; i++)
                {
                    if (level[i] == 0 && parts[i].Height >= Lowest && !IsIn(parts[i], box) && Away(parts[i], box) <= 2 * letter)
                    {
                        var more = Hull(box, parts[i]);
                        if (Sum(more) is var (l, s) && s > times * l)
                        {
                            (box, again) = (more, true);
                        }
                    }
                }
            }

            return box;
        }
    }

    private static bool IsIn(InkPart p, InkPart box) => p.MiddleX >= box.Left && p.MiddleX < box.End && p.MiddleY >= box.Top && p.MiddleY < box.Bottom;

    private static InkPart Hull(InkPart p, InkPart q) => new(Math.Min(p.Left, q.Left), Math.Min(p.Top, q.Top), Math.Max(p.End, q.End), Math.Max(p.Bottom, q.Bottom), 0, 0);

    private static int Away(InkPart p, InkPart q) => Math.Max(Math.Max(p.Left, q.Left) - Math.Min(p.End, q.End), Math.Max(p.Top, q.Top) - Math.Min(p.Bottom, q.Bottom));

    // The boxes of the squares beside each other where the side has most of the counts.
    private static List<InkPart> Blocks(List<InkPart> parts, double[] level, double[] side, float letter, int width, int height)
    {
        double size = Math.Max(8, Square * letter);
        int across = (int)(width / size) + 1, down = (int)(height / size) + 1;
        double[] levels = new double[across * down], sides = new double[across * down];
        int At(InkPart p) => (int)(p.MiddleY / size) * across + (int)(p.MiddleX / size);
        for (int i = 0; i < parts.Count; i++)
        {
            levels[At(parts[i])] += level[i];
            sides[At(parts[i])] += side[i];
        }

        var block = new int[across * down];                                                // 0: level or empty; -1: on its side, in no block yet
        for (int y = 0; y < down; y++)
        {
            for (int x = 0; x < across; x++)
            {
                double l = 0, s = 0;
                foreach (int n in Around(x, y))
                {
                    l += levels[n];
                    s += sides[n];
                }

                block[y * across + x] = s >= 3 && s > 2 * l ? -1 : 0;
            }
        }

        int count = 0;
        var next = new Stack<int>();
        for (int i = 0; i < block.Length; i++)
        {
            if (block[i] != -1)
            {
                continue;
            }

            count++;
            block[i] = count;
            next.Push(i);
            while (next.TryPop(out int at))
            {
                foreach (int n in Around(at % across, at / across))
                {
                    if (block[n] == -1)
                    {
                        block[n] = count;
                        next.Push(n);
                    }
                }
            }
        }

        var boxes = new InkPart?[count + 1];
        for (int i = 0; i < parts.Count; i++)
        {
            int k = block[At(parts[i])];
            if (k > 0 && side[i] > level[i])
            {
                boxes[k] = boxes[k] is { } box ? Hull(box, parts[i]) : parts[i];
            }
        }

        return [.. boxes.OfType<InkPart>()];

        IEnumerable<int> Around(int x, int y)
        {
            for (int v = Math.Max(0, y - 1); v <= Math.Min(down - 1, y + 1); v++)
            {
                for (int u = Math.Max(0, x - 1); u <= Math.Min(across - 1, x + 1); u++)
                {
                    yield return v * across + u;
                }
            }
        }
    }

    // For every part, how often it stands on one line with the nearest part to its right, or is that part: a half each.
    private static double[] Votes(List<InkPart> all, float letter)
    {
        var votes = new double[all.Count];
        int[] order = [.. Enumerable.Range(0, all.Count).Where(i => all[i].Height >= Math.Max(Lowest, 0.45 * letter) && all[i].Width < 12 * all[i].Height).OrderBy(i => all[i].Left).ThenBy(i => all[i].Top)];
        for (int a = 0; a < order.Length; a++)
        {
            var p = all[order[a]];
            int best = -1;
            double least = Gap * p.Height;
            for (int b = a + 1; b < order.Length && all[order[b]].Left < p.End + least; b++)
            {
                var q = all[order[b]];
                int low = Math.Min(p.Height, q.Height), high = Math.Max(p.Height, q.Height), gap = q.Left - p.End;
                if (low >= Alike * high && gap > -0.3 * low && gap < 1.5 * Gap * low && Math.Min(p.Bottom, q.Bottom) - Math.Max(p.Top, q.Top) > 0.5 * low)
                {
                    (best, least) = (b, Math.Max(0, gap));
                }
            }

            if (best >= 0)
            {
                var q = all[order[best]];
                double slack = Math.Max(1, Level * Math.Min(p.Height, q.Height));
                if (Math.Abs(p.Bottom - q.Bottom) <= slack || Math.Abs(p.Top - q.Top) <= slack)
                {
                    votes[order[a]] += 0.5;
                    votes[order[best]] += 0.5;
                }
            }
        }

        return votes;
    }
}
