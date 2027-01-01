// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// The second look of the line segmenter "linked" at places its caller names (<see cref="LineSegmentationOptions.Regions"/>): each
/// is cut out and searched by itself, and what it gives is joined to the page's lines. Nothing outside the places changes.
/// </summary>
internal static class LineRegions
{
    // The share of the contrast of ink down to which strokes are followed there.
    private const double StrokeShare = 0.8;

    // What the first look gave on a row are pieces of it when together they are less than this share of its length; else they are
    // whole (the cells of a table, a name and its number) and stay apart.
    private const double PiecesShare = 0.75;

    // A line the first look gave is two rows when two of the rows found on it are at least this share of its length.
    private const double RowShare = 0.45;

    /// <summary>The page's lines with those of its places; find gives the lines of a cut-out place.</summary>
    public static PageLines Look(int width, int height, float[] grey, PageLines page, LineSegmentationOptions options, Func<ImageData, LineSegmentationOptions, PageLines> find)
    {
        double slope = Math.Tan(page.Skew * Math.PI / 180);
        var lines = page.Lines.ToList();
        foreach (var region in options.Regions)
        {
            int x = Math.Clamp(region.X, 0, width), y = Math.Clamp(region.Y, 0, height), w = Math.Min(width, region.X + region.Width) - x, h = Math.Min(height, region.Y + region.Height) - y;
            if (w < 8 || h < 8)
            {
                continue;
            }

            var cut = new float[w * h];
            for (int row = 0; row < h; row++)
            {
                Array.Copy(grey, (y + row) * width + x, cut, row * w, w);
            }

            double ink = Math.Min(region.InkContrast, options.InkContrast);
            var seen = find(new ImageData(cut, 1, h, w), options with { Regions = [], InkContrast = ink, StrokeContrast = Math.Min(options.StrokeContrast, StrokeShare * ink) });
            double own = Math.Tan(seen.Skew * Math.PI / 180);
            var fresh = new List<PageLine>();
            foreach (var l in seen.Lines)
            {
                if (!l.Turned && Length(l, options) >= region.LeastLength)
                {
                    double middle = l.X + l.Width / 2.0;
                    fresh.Add(l with { X = l.X + x, Y = (int)Math.Round(Lower(y + l.Y + own * (middle - w / 2.0), middle + x)) });
                }
            }

            Join(lines, fresh, options);
            lines.RemoveAll(l => !l.Turned && Length(l, options) < region.ShortestKept && IsInside(l));

            // A row's height on the page given, as it stands once the page's tilt is undone.
            double Lower(double row, double column) => row - slope * (column - width / 2.0);

            bool IsInside(PageLine l)
            {
                double middle = l.X + l.Width / 2.0, top = y - slope * (middle - width / 2.0);
                return Overlap(l.X, l.Y, l.X + l.Width, l.Y + l.Height, x, top, x + w, top + h) >= 0.5 * l.Width * l.Height;
            }
        }

        return page with { Lines = [.. LinkedLineSegmenter.InOrder(lines, l => (l.X, l.Y, l.X + l.Width, l.Y + l.Height), options.RightToLeft).Select((l, i) => l with { Index = i + 1 })] };
    }

    // Joins what the second look found to the lines: rows one line held together part, a row in pieces becomes one line, and what
    // no line covers is added. Everywhere else the first look stands.
    private static void Join(List<PageLine> lines, List<PageLine> fresh, LineSegmentationOptions options)
    {
        foreach (var line in lines.ToArray())
        {
            var (left, top, right, bottom) = Core(line, options);
            var rows = fresh.Where(f => Within(f, line) >= 0.7).OrderBy(f => f.Y).ToList();
            var levels = new List<double>();                                              // how wide each row is, from the top
            double tallest = 0, last = double.MinValue;
            foreach (var r in rows)
            {
                var b = Core(r, options);
                tallest = Math.Max(tallest, b.Bottom - b.Top);
                if (b.Top >= last)
                {
                    levels.Add(0);
                    last = b.Top + 0.7 * (b.Bottom - b.Top);
                }

                levels[^1] += b.Right - b.Left;
            }

            // Rows of words are both long; the pieces of a drawn word are not.
            if (!line.Turned && bottom - top > 1.6 * tallest && levels.Count(w => w > RowShare * (right - left)) >= 2)
            {
                lines.Remove(line);
                lines.AddRange(rows.Where(r => !lines.Contains(r)));
            }
        }

        foreach (var f in fresh)
        {
            if (lines.Contains(f))
            {
                continue;
            }

            var box = Core(f, options);
            var there = lines.Where(l => Math.Max(Within(l, f), Within(f, l)) >= 0.5).ToList();
            if (there.Count == 0)
            {
                lines.Add(f);
            }
            else if (there.TrueForAll(l => Within(l, f) >= 0.6)
                && box.Bottom - box.Top <= 1.5 * there.Max(l => Core(l, options) is var b ? b.Bottom - b.Top : 0)
                && there.Sum(l => Core(l, options) is var b ? b.Right - b.Left : 0) < PiecesShare * (box.Right - box.Left))
            {
                lines.RemoveAll(there.Contains);
                lines.Add(f);
            }
        }

        // The share of a's ink box that lies on b's.
        double Within(PageLine a, PageLine b)
        {
            var (p, q) = (Core(a, options), Core(b, options));
            return Overlap(p.Left, p.Top, p.Right, p.Bottom, q.Left, q.Top, q.Right, q.Bottom) / Math.Max(1, (p.Right - p.Left) * (p.Bottom - p.Top));
        }
    }

    // A line's box without its padding.
    private static (double Left, double Top, double Right, double Bottom) Core(PageLine l, LineSegmentationOptions options)
    {
        double pad = options.Padding * (l.Turned ? l.Width : l.Height) / (1 + 2 * options.Padding);
        return (l.X + pad, l.Y + pad, l.X + Math.Max(pad + 1, l.Width - pad), l.Y + Math.Max(pad + 1, l.Height - pad));
    }

    private static double Length(PageLine l, LineSegmentationOptions options)
    {
        var (left, top, right, bottom) = Core(l, options);
        return (right - left) / (bottom - top);
    }

    private static double Overlap(double left, double top, double right, double bottom, double left2, double top2, double right2, double bottom2) =>
        Math.Max(0, Math.Min(right, right2) - Math.Max(left, left2)) * Math.Max(0, Math.Min(bottom, bottom2) - Math.Max(top, top2));
}
