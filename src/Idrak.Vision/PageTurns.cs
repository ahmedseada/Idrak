// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// The lines of a page that lies on its side or stands on its head, and of blocks on their side on an upright one (<see cref="LineSegmentationOptions.Turns"/>):
/// what lies on its side the ink tells (<see cref="SideBlocks"/>); which way up it stands, a reader that is asked how sure it is of a
/// few lines (<see cref="LineSegmentationOptions.Sureness"/>). The lines are found on the picture laid level and given with their
/// boxes on the page as it is.
/// </summary>
internal static class PageTurns
{
    // A reader is asked about this many lines, and only such as are this many times as long as high, best about FairLength times:
    // of a word or two upside down it may be as sure as of a word, and a long line says no more than a fair one and takes longer.
    private const int Asked = 5;
    private const double LeastLength = 3, FairLength = 8;

    // A page is turned over only on the word of this many lines.
    private const int Fewest = 3;

    // A block is text when two lines and RowShare of the length of all (DoubtShare where its ink leaves a doubt) are rows at least
    // this many times as long as high; what is lower than ScrapHeight of its rows is a scrap.
    private const double RowLength = 5, RowShare = 0.3, DoubtShare = 0.5, ScrapHeight = 0.45;

    // Lines a reader is surer of than this on average stand as they should; it is not asked about them upside down.
    private const double Sure = 0.95;

    // By so much a reader is surer of a page or a block turned than as it stands, and so sure of it at least: what it cannot read
    // either way (a picture, a pattern) stays.
    private const double Surer = 0.1, Least = 0.8;

    // A page lies on its side itself when the lines outside its one block are less than this share of the block's, and not to be read.
    private const double LeastRest = 0.15;

    // The EXIF orientation (ImageOrientation) that turns a picture clockwise by 0 to 3 quarter turns.
    private static readonly int[] Orientation = [1, 6, 3, 8];

    /// <summary>The page's lines; find gives the lines of a picture as it stands, and what of it lies on its side when it is asked.</summary>
    public static PageLines Look(Sheet page, LineSegmentationOptions options, Func<Sheet, LineSegmentationOptions, SideLook?, PageLines> find)
    {
        var sureness = options.Sureness;
        var look = new SideLook();
        var found = find(page, options, look);
        if (look.Whole)
        {
            var side = Turned(page, 1, options, find);
            if (sureness is null)
            {
                return side;
            }

            double up = SureOf(side.Lines, 0), down = up > Sure ? 0 : SureOf(side.Lines, 2);
            if (down > up)
            {
                (side, up) = (Turned(page, 3, options, find), down);
            }

            if (look.Sure && up >= Least)
            {
                return side;
            }

            // The ink leaves a doubt, or the reader reads neither well: is it better as it stands?
            found = find(page, options, null);
            if (up >= SureOf(found.Lines, 0) + Surer)
            {
                return side;
            }
        }

        if (sureness is null)
        {
            return found;
        }

        // Upside down: told by lines of the page itself, not by the scraps of a block on its side.
        var lines = found.Lines.ToList();
        double slope = Math.Tan(found.Skew * Math.PI / 180);
        var own = lines.Where(l => !l.Turned && !look.Blocks.Exists(b => IsInside(l, b))).ToList();
        if (Fair(own).Count >= Fewest && SureOf(own, 0) is var level && level <= Sure && SureOf(own, 2) is var over && over >= Least && over > level + Surer)
        {
            return Turned(page, 2, options, find);
        }

        lines = Standing(lines, sureness);

        // Blocks on their side: each cut out, laid level and searched by itself.
        var blocks = new List<(InkPart Box, int Turns, IReadOnlyList<PageLine> Lines)>();
        foreach (var b in look.Blocks)
        {
            int room = Math.Max(4, (int)(0.01 * Math.Min(page.Width, page.Height))), x = Math.Max(0, b.Left - room), y = Math.Max(0, b.Top - room);
            var place = page.Apply(i => LinePlaces.Cut(i, x, y, Math.Min(page.Width, b.End + room) - x, Math.Min(page.Height, b.Bottom + room) - y));
            var here = lines.Where(l => IsInside(l, b)).ToList();
            var side = Turned(place, 1, options with { Regions = [] }, find);
            double up = SureOf(side.Lines, 0), down = up > Sure ? 0 : SureOf(side.Lines, 2);
            if (down > up)
            {
                (side, up) = (Turned(place, 3, options with { Regions = [] }, find), down);
            }

            if (up < Least || !IsText(side.Lines, b.Strong > 0 ? RowShare : DoubtShare) || up < SureOf([.. here.Where(l => !l.Turned)], 0) + Surer)
            {
                continue;
            }

            lines.RemoveAll(here.Contains);
            double tilt = Math.Tan(side.Skew * Math.PI / 180);
            blocks.Add((new InkPart(x, y, x + place.Width, y + place.Height, 0, 0), side.QuarterTurns, [.. side.Lines.Where(l => !IsScrap(l, side.Lines)).Select(l =>
            {
                double middle = l.X + l.Width / 2.0;
                return l with { X = l.X + x, Y = (int)Math.Round(l.Y + y + tilt * (middle - place.Width / 2.0) - slope * (middle + x - page.Width / 2.0)) };
            })]));
        }

        // Hardly anything but one block: the page itself lies on its side.
        if (blocks.Count == 1 && lines.Sum(l => l.Image.Width) < LeastRest * blocks[0].Lines.Sum(l => l.Image.Width) && SureOf(lines, 0) < Least)
        {
            return Turned(page, blocks[0].Turns, options, find);
        }

        if (blocks.Count > 0)
        {
            // A block's lines stay together, where the block stands among the page's.
            var items = lines.Select(l => (Box: (l.X, l.Y, l.X + l.Width, l.Y + l.Height), Lines: (IReadOnlyList<PageLine>)[l]))
                .Concat(blocks.Select(b => (Box: (b.Box.Left, b.Box.Top, b.Box.End, b.Box.Bottom), b.Lines)));
            lines = [.. LinkedLineSegmenter.InOrder(items, i => i.Box, options.RightToLeft).SelectMany(i => i.Lines)];
        }

        return found with { Lines = [.. lines.Select((l, i) => l.Index == i + 1 ? l : l with { Index = i + 1 })] };

        // Whether a line found on the page stands in a box of it.
        bool IsInside(PageLine l, InkPart box)
        {
            double middle = l.X + l.Width / 2.0, row = l.Y + l.Height / 2.0 + slope * (middle - page.Width / 2.0);
            return middle >= box.Left && middle < box.End && row >= box.Top && row < box.Bottom;
        }

        // How sure the reader is of a few of some lines, as they are or turned over once more: of the better half of them, for scraps and
        // drawings among them say nothing either way.
        double SureOf(IReadOnlyList<PageLine> all, int turns)
        {
            var ask = Fair(all).Select(l => turns == 0 ? l.Image : ImageOrientation.Apply(l.Image, Orientation[turns])).ToList();
            return ask.Count == 0 ? 0 : sureness!(ask).OrderDescending().Take(Math.Max(2, (ask.Count + 1) / 2)).Average();
        }
    }

    private static double Length(PageLine l) => l.Image.Width / (double)l.Image.Height;

    // The lines a reader is asked about.
    private static List<PageLine> Fair(IEnumerable<PageLine> lines) => [.. lines.Where(l => Length(l) >= LeastLength).OrderBy(l => Math.Abs(Length(l) - FairLength)).Take(Asked)];

    private static List<PageLine> Rows(IReadOnlyList<PageLine> lines) => [.. lines.Where(l => Length(l) >= RowLength)];

    // Whether a block's lines are those of words: rows of some length among them, where a picture or a code gives scraps.
    private static bool IsText(IReadOnlyList<PageLine> lines, double share)
    {
        var rows = Rows(lines);
        return rows.Count >= 2 && rows.Sum(l => l.Image.Width) >= share * lines.Sum(l => (double)l.Image.Width);
    }

    // Whether a line of a block is a scrap beside its rows: a point, or a mark left alone in the cut-out place.
    private static bool IsScrap(PageLine line, IReadOnlyList<PageLine> lines)
    {
        int[] heights = [.. Rows(lines).Select(l => l.Image.Height).Order()];
        return heights.Length > 0 && line.Image.Height < ScrapHeight * heights[heights.Length / 2];
    }

    // The lines, those up the side the right way up: words that run down the page stand on their heads when they are laid level
    // clockwise as all such lines are.
    private static List<PageLine> Standing(IReadOnlyList<PageLine> lines, Func<IReadOnlyList<ImageData>, IReadOnlyList<double>> sureness)
    {
        var standing = lines.ToList();
        int[] aside = [.. Enumerable.Range(0, lines.Count).Where(i => lines[i].Turned)];
        if (aside.Length > 0)
        {
            ImageData[] over = [.. aside.Select(i => ImageOrientation.Apply(lines[i].Image, Orientation[2]))];
            var (up, down) = (sureness([.. aside.Select(i => lines[i].Image)]), sureness(over));
            for (int k = 0; k < aside.Length; k++)
            {
                if (down[k] > up[k])
                {
                    standing[aside[k]] = lines[aside[k]] with { Image = over[k], QuarterTurns = 3 };
                }
            }
        }

        return standing;
    }

    // The lines of a picture turned clockwise by some quarter turns, their boxes back on the picture as it was.
    private static PageLines Turned(Sheet page, int turns, LineSegmentationOptions options, Func<Sheet, LineSegmentationOptions, SideLook?, PageLines> find)
    {
        int width = page.Width, height = page.Height;
        var level = page.Apply(i => ImageOrientation.Apply(i, Orientation[turns]));
        var found = find(level, options.Regions.Count == 0 ? options : options with { Regions = [.. options.Regions.Select(There)] }, null);
        double slope = Math.Tan(found.Skew * Math.PI / 180);
        var lines = options.Sureness is { } sureness ? Standing(found.Lines, sureness) : found.Lines;
        return found with { QuarterTurns = turns, Lines = [.. lines.Select(Back)] };

        PageLine Back(PageLine l)
        {
            double middle = l.X + l.Width / 2.0, top = l.Y + slope * (middle - level.Width / 2.0);
            var (x, y, w, h) = turns switch
            {
                1 => (top, height - l.X - l.Width, l.Height, l.Width),
                2 => (width - l.X - l.Width, height - top - l.Height, l.Width, l.Height),
                _ => (width - top - l.Height, (double)l.X, l.Height, l.Width),
            };
            // What of it lies on the page: a tilted line's box can stand over its edge.
            double left = Math.Clamp(x, 0, width - 1), high = Math.Clamp(y, 0, height - 1);
            (w, h) = (Math.Max(1, (int)Math.Round(Math.Min(width, x + w) - left)), Math.Max(1, (int)Math.Round(Math.Min(height, y + h) - high)));
            int own = (turns + l.QuarterTurns) % 4;
            return l with { X = (int)Math.Round(left), Y = (int)Math.Round(high - slope * (left + w / 2.0 - width / 2.0)), Width = w, Height = h, QuarterTurns = own, Turned = own % 2 == 1 };
        }

        LineRegion There(LineRegion r) => turns switch
        {
            1 => r with { X = height - r.Y - r.Height, Y = r.X, Width = r.Height, Height = r.Width },
            2 => r with { X = width - r.X - r.Width, Y = height - r.Y - r.Height },
            _ => r with { X = r.Y, Y = width - r.X - r.Width, Width = r.Height, Height = r.Width },
        };
    }
}
