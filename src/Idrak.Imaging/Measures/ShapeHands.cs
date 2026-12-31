// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// A hand's writing among the ink of an image: a signature or initials. It is one group of a few joined strokes that stands
/// away from the running text, on paper, drawn with a pen's thin line: long for its size, little ink for its box, its parts
/// not set on one line as letters are. In a colour of its own it may be as small as the text; in the text's colour it has to
/// be taller than it.
/// </summary>
internal static class ShapeHands
{
    // Parts no further apart than this, in letters' heights, across and down, are of one hand.
    private const float Across = 1.3f, Down = 0.5f;

    // Its size in letters' heights; its width over its height; its ink's share of its box.
    private const float Lowest = 0.9f, Tallest = 14, Shortest = 1.6f, Narrowest = 0.4f, Widest = 12, LeastInk = 0.045f, MostInk = 0.385f;

    // The letters it is measured by: at least these pixels, at most this share of the page's width (else there is no text).
    private const float SmallestLetter = 7, LargestLetter = 0.029f;

    // It ends above the page's last strip, and this share of its place is light: paper, not a photograph.
    private const float LastStrip = 0.955f, Paper = 0.45f;
    private const byte Light = 225;

    // Letters set on a line: this many parts whose feet lie no further apart than this, in letters' heights, no taller than this.
    private const int SetLetters = 5;
    private const float SetApart = 0.15f, SetTallest = 2.2f;

    // Its pen's line against the text's strokes: no wider than this, and than this where it is this tall.
    private const float WidestPen = 2.7f, BroadPen = 3.6f, BroadFrom = 4;

    // How long its line is, over its longer side: all of it, and its large strokes. One stroke alone is not straight.
    private const float LongLine = 1.12f, LongStroke = 1.6f, Winding = 1.9f, NotStraight = 1.7f;

    // A hand's ink is at least this dark.
    private const float Faintest = 0.3f;

    // Coloured ink: this strong. Print in that ink too, more letters of it than this on the page, and a small group may be a
    // word; twice as many, and a large one over text may be a heading.
    private const float Tinted = 0.12f;
    private const int PrintedLetters = 14;

    // It stands this far from what is beside it, in letters' heights: a small one, a large one.
    private const float ApartSmall = 2.5f, ApartLarge = 1.5f;

    /// <summary>
    /// The hands in <paramref name="ink"/> (one kind of the page's ink; <paramref name="coloured"/>: the coloured), each with its
    /// box, its parts and its look; <paramref name="all"/> is all the page's ink, <paramref name="black"/> its ink of no colour,
    /// <paramref name="told"/> says which parts are something else already.
    /// </summary>
    public static List<(InkParts.Part Box, List<int> Parts, MarkLook Look)> Find(ShapeInk ink, ShapeInk all, ShapeInk black, bool coloured, ShapeView view, Func<InkParts.Part, bool> told)
    {
        var hands = new List<(InkParts.Part, List<int>, MarkLook)>();
        float letter = all.Parts.LetterHeight;
        if (letter < SmallestLetter || letter > LargestLetter * view.Width)
        {
            return hands;
        }

        int printed = -1;
        var boxes = ink.Boxes;
        var groups = Groups(ink, letter, Across, Down, told);
        foreach (var group in groups.ToArray())
        {
            // A tall scrawl that touches words is looked at alone too.
            if (group.Count > 1)
            {
                groups.AddRange(group.Where(i => boxes[i].Height > 2.4f * letter && boxes[i].Width > 1.25f * boxes[i].Height).Select(i => new List<int> { i }));
            }
        }

        foreach (var own in groups)
        {
            if (own.Exists(i => hands.Exists(h => h.Item2.Contains(i))))
            {
                continue;
            }

            var box = boxes[own[0]];
            long area = 0;
            foreach (int i in own)
            {
                box = new InkParts.Part(Math.Min(box.Left, boxes[i].Left), Math.Min(box.Top, boxes[i].Top), Math.Max(box.End, boxes[i].End), Math.Max(box.Bottom, boxes[i].Bottom), 0);
                area += boxes[i].Ink;
            }

            box = box with { Ink = (int)area };
            float w = box.Width / letter, h = box.Height / letter, aspect = w / h, density = area / ((float)box.Width * box.Height), side = Math.Max(box.Width, box.Height);
            var (x, y) = view.Upright(box.Left, box.Top);
            if (h < Lowest || h > Tallest || w < Shortest || side < view.Settings.MarkLeast * view.Width || side > view.Settings.MarkMost * view.Width || aspect < Narrowest || aspect > Widest
                || density < LeastInk || density > MostInk || y < view.Settings.Foot * view.Height || y > LastStrip * view.Height || IsSet(boxes, own, letter, h))
            {
                continue;
            }

            // What stands inside an outline of the same ink is a part of that mark: the words and the drawing of a stamp.
            if (Array.Exists(boxes, b => b.Left < box.Left && b.Top < box.Top && b.End > box.End && b.Bottom > box.Bottom && Math.Max(b.Width, b.Height) <= view.Settings.MarkMost * view.Width))
            {
                continue;
            }

            // A paler one is a stroke of the mark behind the text.
            var colour = ink.ColourOf(own);
            if (colour.Darkness < Faintest)
            {
                continue;
            }

            bool tinted = coloured && colour.Named(0).Saturation >= Tinted;
            if (own.Count > (tinted ? 14 : 10) || LightShare(view.Ground, box) < Paper)
            {
                continue;
            }

            var look = ShapeMarks.Of(ink.Parts, [.. own], box) with { X = x, Y = y, Ink = colour };
            float pen = look.Stroke / Math.Max(1, all.Parts.Stroke), way = area / Math.Max(look.Stroke, 1) / side;
            if (look.Rim || IsOutline(ink.Parts, own, box) || ShapeRims.Find(ink.Parts, [.. own], box) is not null || pen > (h > BroadFrom ? BroadPen : WidestPen) || way < LongLine || own.Count == 1 && way < NotStraight)
            {
                continue;
            }

            bool large = look.Reach > LongStroke && density <= 0.255f;
            float beside = Beside(all.Boxes, box, letter);
            if (tinted)
            {
                // A colour of its own says something only where the page is printed in another.
                printed = printed >= 0 ? printed : !IsPrinted(black, letter, view.Height) ? int.MaxValue : Printed(ink, letter, view.Height);
                if (own.Count <= 12 && beside > ApartSmall && printed <= PrintedLetters || h > 3 && large && look.Reach > Winding && aspect > 0.9f && printed <= 2 * PrintedLetters)
                {
                    hands.Add((box, own, look));
                    continue;
                }
            }

            if (large && (h > 2.4f && aspect > 1.25f && beside > ApartLarge || h > 1.7f && own.Count <= 5 && aspect > 2 && beside > ApartSmall))
            {
                hands.Add((box, own, look));
            }
        }

        return hands;
    }

    /// <summary>Whether a page is printed in the ink <paramref name="black"/>: it has more letters of it than a few words have.</summary>
    public static bool IsPrinted(ShapeInk black, float letter, int height) => Printed(black, letter, height) > PrintedLetters;

    // Whether the parts are letters set on a line: several, their feet at one height.
    private static bool IsSet(InkParts.Part[] boxes, List<int> own, float letter, float tall)
    {
        if (tall > SetTallest || own.Count < SetLetters)
        {
            return false;
        }

        var feet = own.Where(i => Math.Max(boxes[i].Width, boxes[i].Height) >= 0.6f * letter).Select(i => (float)boxes[i].Bottom).Order().ToList();
        return feet.Count >= SetLetters && feet.Average(f => Math.Abs(f - feet[feet.Count / 2])) <= SetApart * letter;
    }

    // Whether its largest part is a closed outline: it spans the box, and next to none of its ink is in the box's middle, which
    // a scrawl crosses.
    private static bool IsOutline(InkParts parts, List<int> own, in InkParts.Part box)
    {
        int largest = own.MaxBy(i => (long)parts.Parts[i].Width * parts.Parts[i].Height);
        var part = parts.Parts[largest];
        if (part.Width < 0.85f * box.Width || part.Height < 0.85f * box.Height)
        {
            return false;
        }

        int left = part.Left + part.Width / 4, end = part.End - part.Width / 4, top = part.Top + part.Height / 4, bottom = part.Bottom - part.Height / 4;
        long middle = 0;
        foreach (ref readonly var run in parts.Runs)
        {
            if (run.Row >= bottom)
            {
                break;
            }

            middle += run.Part == largest && run.Row >= top ? Math.Max(0, Math.Min(run.End, end) - Math.Max(run.First, left)) : 0;
        }

        return middle < 0.03f * part.Ink;
    }

    /// <summary>The share of a place, with a little round it, that is light: next to all of it on paper, little in a photograph.</summary>
    public static float LightShare(ShapeGround ground, in InkParts.Part box)
    {
        int light = 0, seen = 0;
        for (int y = Math.Max(0, box.Top - 4); y < Math.Min(ground.Height, box.Bottom + 4); y += 2)
        {
            var row = ground.Grey.Slice(y * ground.Width, ground.Width);
            for (int x = Math.Max(0, box.Left - 4); x < Math.Min(ground.Width, box.End + 4); x += 2, seen++)
            {
                light += row[x] >= Light ? 1 : 0;
            }
        }

        return (float)light / Math.Max(1, seen);
    }

    // How far the nearest other ink on a group's level is from it, in letters' heights.
    private static float Beside(InkParts.Part[] all, in InkParts.Part box, float letter)
    {
        float least = float.MaxValue;
        foreach (ref readonly var other in all.AsSpan())
        {
            if (other.Height >= 0.4f * letter && other.Height < 6 * letter && other.Width < 20 * letter && Math.Min(other.Bottom, box.Bottom) - Math.Max(other.Top, box.Top) >= 0.3f * Math.Min(other.Height, box.Height)
                && !(other.Left >= box.Left - 2 && other.End <= box.End + 2))
            {
                least = Math.Min(least, Math.Max(0, Math.Max(other.Left - box.End, box.Left - other.End)));
            }
        }

        return least / letter;
    }

    // How many letters are printed in this ink between the page's head and its foot (counted no further than is asked).
    private static int Printed(ShapeInk ink, float letter, int height)
    {
        int count = 0;
        for (int i = 0; i < ink.Boxes.Length && count <= 2 * PrintedLetters; i++)
        {
            ref readonly var part = ref ink.Boxes[i];
            count += part.Height >= 0.5f * letter && part.Height <= 1.8f * letter && part.Top > 0.22f * height && part.Bottom < 0.92f * height && ink.InRow(i) ? 1 : 0;
        }

        return count;
    }

    /// <summary>The parts of <paramref name="ink"/> not told yet, in groups of those no further apart than <paramref name="across"/> and <paramref name="down"/>, in letters' heights.</summary>
    public static List<List<int>> Groups(ShapeInk ink, float letter, float across, float down, Func<InkParts.Part, bool> told)
    {
        var parts = ink.Boxes;
        (across, down) = (across * letter, down * letter);
        var order = Enumerable.Range(0, parts.Length).Where(i => !ink.Used[i] && !told(parts[i])).ToArray();
        Array.Sort(order, (a, b) => parts[a].Top != parts[b].Top ? parts[a].Top.CompareTo(parts[b].Top) : a.CompareTo(b));
        float tallest = 0;
        var set = new int[order.Length];
        for (int a = 0; a < order.Length; a++)
        {
            set[a] = a;
            var p = parts[order[a]];
            for (int b = a - 1; b >= 0 && p.Top - parts[order[b]].Top <= tallest + down; b--)
            {
                ref readonly var q = ref parts[order[b]];
                if (q.Bottom + down >= p.Top && q.Left <= p.End + across && p.Left <= q.End + across)
                {
                    int x = Root(a), y = Root(b);
                    set[Math.Max(x, y)] = Math.Min(x, y);
                }
            }

            tallest = Math.Max(tallest, p.Height);
        }

        var groups = new Dictionary<int, List<int>>();
        for (int a = 0; a < order.Length; a++)
        {
            int root = Root(a);
            if (!groups.TryGetValue(root, out var group))
            {
                groups[root] = group = [];
            }

            group.Add(order[a]);
        }

        return [.. groups.OrderBy(g => g.Key).Select(g => g.Value)];

        int Root(int i)
        {
            while (set[i] != i)
            {
                i = set[i] = set[set[i]];
            }

            return i;
        }
    }
}
