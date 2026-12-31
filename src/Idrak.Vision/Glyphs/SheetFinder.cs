// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;

namespace Idrak.Vision;

/// <summary>
/// Finds a glyph sheet on a page of ink, however it lies: the corner marks (concentric squares, told by their shape at any
/// angle), the page mark between two of them (read in each of the four ways up until its code agrees), then the small dots
/// at the cells' corners, from the marks outwards, which say where every part of the page is even where the paper curls or
/// the lens bends it. Three corner marks are enough: the fourth is placed from them.
/// </summary>
internal static class SheetFinder
{
    // A corner mark found: its middle, in pixels (the middle of pixel 0 is 0.5), and the pixels of one sheet unit there.
    private readonly record struct CornerMark(double X, double Y, double Unit);

    /// <summary>
    /// The sheet on <paramref name="page"/>, or null with why not. <paramref name="known"/> is a page mark to use when the
    /// page's own cannot be read (then the page is taken as it stands), or null.
    /// </summary>
    public static SheetMap? Locate(InkPage page, GlyphSheetMark? known, out string? why)
    {
        List<CornerMark> marks = [];
        foreach (byte level in (ReadOnlySpan<byte>)[128, 90, 170])
        {
            var found = CornerMarks(page, level);
            marks = found.Count > marks.Count ? found : marks;
            if (marks.Count >= 4)
            {
                break;
            }
        }

        if (marks.Count < 3)
        {
            why = marks.Count == 0 ? "no corner mark of a glyph sheet was found (the squares in the page's corners)"
                : $"only {marks.Count} of a glyph sheet's four corner marks {(marks.Count == 1 ? "was" : "were")} found; three are needed";
            return null;
        }

        // The marks taken four at a time (the most alike in size first), then three at a time.
        foreach (var four in Choices(marks, 4).Take(16))
        {
            if (Around(four) is { } corners && Read(page, corners, missing: -1, known: null) is { } sheet)
            {
                why = null;
                return sheet;
            }
        }

        foreach (var three in Choices(marks, 3).Take(6))
        {
            // The missing corner stands opposite the mark between the other two (the one across the longest side).
            var (a, b, c) = (three[0], three[1], three[2]);
            double ab = Distance(a, b), bc = Distance(b, c), ca = Distance(c, a);
            var (p, middle, q) = ab >= bc && ab >= ca ? (a, c, b) : bc >= ca ? (b, a, c) : (c, b, a);
            var fourth = new CornerMark(p.X + q.X - middle.X, p.Y + q.Y - middle.Y, middle.Unit);
            if (Around([p, middle, q, fourth]) is { } corners && Read(page, corners, corners.IndexOf(fourth), known: null) is { } sheet)
            {
                why = null;
                return sheet;
            }
        }

        if (known is not null && marks.Count >= 4)
        {
            foreach (var four in Choices(marks, 4).Take(16))
            {
                if (Around(four) is { } corners && Read(page, corners, missing: -1, known) is { } sheet)
                {
                    why = null;
                    return sheet;
                }
            }
        }

        why = $"{marks.Count} corner marks were found, but the page mark between the top two could not be read (the strip of small squares at the page's top)";
        return null;
    }

    private static double Distance(CornerMark a, CornerMark b) => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));

    // The corner marks at a level: a piece about square inside a ring of the same middle, both of a mark's proportions.
    private static List<CornerMark> CornerMarks(InkPage page, byte level)
    {
        var pieces = InkPieces.Find(page.Ink, page.Width, new PixelBox(0, 0, page.Width, page.Height), level);
        int most = Math.Min(page.Width, page.Height) / 4;
        var candidates = new List<int>();
        for (int i = 0; i < pieces.Count; i++)
        {
            var box = pieces.Boxes[i];
            if (box.Width >= 4 && box.Height >= 4 && box.Width <= most && box.Height <= most && box.Width <= 1.7 * box.Height && box.Height <= 1.7 * box.Width)
            {
                candidates.Add(i);
            }
        }

        // By their middle column, so a piece's possible rings are beside it in the list.
        double Middle(int i) => pieces.Boxes[i].X + pieces.Boxes[i].Width / 2.0;
        candidates.Sort((a, b) => Middle(a).CompareTo(Middle(b)) is not 0 and var c ? c : a.CompareTo(b));
        var marks = new List<CornerMark>();
        for (int k = 0; k < candidates.Count; k++)
        {
            int centre = candidates[k];
            var inner = pieces.Boxes[centre];
            double fill = pieces.Areas[centre] / ((double)inner.Width * inner.Height), reach = 0.2 * Math.Max(inner.Width, inner.Height) + 1;
            if (fill < 0.4)
            {
                continue;                                                      // a square fills half its box even at 45 degrees
            }

            for (int direction = -1; direction <= 1; direction += 2)
            {
                for (int j = k + direction; j >= 0 && j < candidates.Count && Math.Abs(Middle(candidates[j]) - Middle(centre)) <= reach; j += direction)
                {
                    int ring = candidates[j];
                    var outer = pieces.Boxes[ring];
                    double wide = outer.Width / (double)inner.Width, high = outer.Height / (double)inner.Height, area = pieces.Areas[ring] / (double)pieces.Areas[centre];
                    if (wide is < 1.75 or > 3.2 || high is < 1.75 or > 3.2 || area is < 1.5 or > 4.5
                        || Math.Abs(outer.Y + outer.Height / 2.0 - inner.Y - inner.Height / 2.0) > reach)
                    {
                        continue;
                    }

                    marks.Add(Measure(page, pieces, centre));
                }
            }
        }

        return marks;
    }

    // The middle of a mark's inner square, weighed by its ink, and the unit from its area (three units a side).
    private static CornerMark Measure(InkPage page, InkPieces pieces, int centre)
    {
        double sum = 0, x = 0, y = 0;
        foreach (var run in pieces.Runs(centre))
        {
            var row = page.Row(run.Y);
            for (int i = run.X0; i < run.X1; i++)
            {
                sum += row[i];
                x += row[i] * (i + 0.5);
                y += row[i] * (run.Y + 0.5);
            }
        }

        return new CornerMark(x / sum, y / sum, Math.Sqrt(pieces.Areas[centre]) / 3);
    }

    // Every choice of `size` of the marks, those nearest one size first (of the eight most alike at most).
    private static IEnumerable<CornerMark[]> Choices(List<CornerMark> marks, int size)
    {
        if (marks.Count < size)
        {
            return [];
        }

        double median = marks.Select(m => m.Unit).Order().ElementAt(marks.Count / 2);
        var likely = marks.OrderBy(m => Math.Abs(Math.Log(m.Unit / median))).Take(8).ToList();
        var choices = new List<CornerMark[]>();
        for (int bits = 0; bits < 1 << likely.Count; bits++)
        {
            if (System.Numerics.BitOperations.PopCount((uint)bits) == size)
            {
                choices.Add([.. likely.Where((_, i) => (bits >> i & 1) != 0)]);
            }
        }

        return choices.OrderBy(c => c.Max(m => m.Unit) / c.Min(m => m.Unit));
    }

    // Four marks in order around their middle (clockwise as seen), or null when they are not the corners of a page.
    private static List<CornerMark>? Around(IReadOnlyList<CornerMark> marks)
    {
        double cx = marks.Average(m => m.X), cy = marks.Average(m => m.Y);

        // By the half they lie in, then by the turn between them: no angle is needed.
        static int Half(double x, double y) => y < 0 || y == 0 && x < 0 ? 0 : 1;
        var sorted = marks.ToList();
        sorted.Sort((a, b) =>
        {
            double ax = a.X - cx, ay = a.Y - cy, bx = b.X - cx, by = b.Y - cy;
            int half = Half(ax, ay).CompareTo(Half(bx, by));
            return half != 0 ? half : (bx * ay - by * ax).CompareTo(0);
        });

        double shortest = double.MaxValue, longest = 0;
        for (int i = 0; i < 4; i++)
        {
            var (a, b, c) = (sorted[i], sorted[(i + 1) % 4], sorted[(i + 2) % 4]);
            double side = Distance(a, b), next = Distance(b, c), turn = ((b.X - a.X) * (c.Y - b.Y) - (b.Y - a.Y) * (c.X - b.X)) / Math.Max(1e-9, side * next);
            if (turn < 0.4)
            {
                return null;                                                   // not a four-sided shape with open corners
            }

            (shortest, longest) = (Math.Min(shortest, side), Math.Max(longest, side));
        }

        return longest > 6 * shortest || shortest < 20 * marks.Max(m => m.Unit) ? null : sorted;
    }

    // The sheet between four corners in order, its page mark tried from each side as the top; `missing`: which corner was
    // placed from the others (-1: none).
    private static SheetMap? Read(InkPage page, List<CornerMark> corners, int missing, GlyphSheetMark? known)
    {
        var modules = new bool[GlyphSheetMark.Columns * GlyphSheetMark.Rows];
        Span<double> bows = [0, 0.8, -0.8, 1.6, -1.6, 2.6, -2.6, 3.8, -3.8], heights = [1, 0.93, 1.07, 0.86, 1.15, 0.78, 1.25];
        for (int effort = 0; effort < 3; effort++)
        {
            for (int top = 0; top < 4; top++)
            {
                var placed = new[] { corners[top], corners[(top + 1) % 4], corners[(top + 2) % 4], corners[(top + 3) % 4] };
                int absent = missing < 0 ? -1 : (missing - top + 4) % 4;
                double height = Math.Clamp((Distance(placed[0], placed[3]) + Distance(placed[1], placed[2])) / Math.Max(1, Distance(placed[0], placed[1]) + Distance(placed[3], placed[2])), 0.1, 10)
                                * (GlyphSheetLayout.FrameWidth - GlyphSheetLayout.MarkSize) + GlyphSheetLayout.MarkSize;
                if (known is not null)
                {
                    // Told what the page is: the way up its proportions agree with, the page as it stands before upside down.
                    if (Math.Abs(height - known.Layout.FrameHeight) < 0.12 * known.Layout.FrameHeight && placed[0].Y < placed[3].Y)
                    {
                        return OnDots(page, placed, absent, known);
                    }

                    continue;
                }

                // First as the corners say; then with the strip bowed (curled paper) and the page seen at an angle; then with
                // a corner placed from the others moved about.
                foreach (double factor in effort == 0 ? heights[..1] : heights)
                {
                    foreach (double bow in effort == 0 ? bows[..1] : bows)
                    {
                        if (effort < 2)
                        {
                            if (Mark(page, placed, height * factor, bow, modules) is { } mark)
                            {
                                return OnDots(page, placed, absent, mark);
                            }
                        }
                        else if (absent >= 0 && bow == 0)
                        {
                            for (int step = 1; step < 81; step++)
                            {
                                var moved = placed.ToArray();
                                double dx = ((step + 40) % 81 % 9 - 4) * 2 * placed[0].Unit, dy = ((step + 40) % 81 / 9 - 4) * 2 * placed[0].Unit;
                                moved[absent] = moved[absent] with { X = moved[absent].X + dx, Y = moved[absent].Y + dy };
                                if (Mark(page, moved, height * factor, 0, modules) is { } mark)
                                {
                                    return OnDots(page, moved, absent, mark);
                                }
                            }
                        }
                    }
                }
            }
        }

        return null;
    }

    // The homography from sheet units to pixels that puts the four corner marks (top left first, clockwise) where they are.
    private static double[] Corners(CornerMark[] marks, double frameHeight)
    {
        const double Near = GlyphSheetLayout.MarkSize / 2, Far = GlyphSheetLayout.FrameWidth - Near;
        return PerspectiveWarp.Homography([Near, Near, Far, Near, Far, frameHeight - Near, Near, frameHeight - Near],
            [marks[0].X, marks[0].Y, marks[1].X, marks[1].Y, marks[2].X, marks[2].Y, marks[3].X, marks[3].Y]);
    }

    // The page mark read where the corners place it, its middle `bow` units lower than its ends; null when it holds none.
    private static GlyphSheetMark? Mark(InkPage page, CornerMark[] marks, double frameHeight, double bow, bool[] modules)
    {
        var map = Corners(marks, frameHeight);
        if (!double.IsFinite(map[0] + map[4] + map[6] + map[7]))
        {
            return null;
        }

        Span<float> levels = stackalloc float[modules.Length];
        for (int i = 0; i < levels.Length; i++)
        {
            var (x, y) = GlyphSheetMark.ModuleCentre(i / GlyphSheetMark.Rows, i % GlyphSheetMark.Rows);
            double along = x / GlyphSheetLayout.FrameWidth, lower = 4 * bow * along * (1 - along);
            float sum = 0;
            const double Aside = 0.3 * GlyphSheetMark.ModuleSize;
            for (int k = 0; k < 5; k++)
            {
                var (px, py) = PerspectiveWarp.Apply(map, x + (k == 1 ? Aside : k == 2 ? -Aside : 0), y + lower + (k == 3 ? Aside : k == 4 ? -Aside : 0));
                sum += Sample(page, px, py);
            }

            levels[i] = sum / (5 * 255f);
        }

        float threshold = ImageThresholds.Otsu([.. levels]);
        for (int i = 0; i < levels.Length; i++)
        {
            modules[i] = levels[i] >= threshold;
        }

        return GlyphSheetMark.Decode(modules);
    }

    /// <summary>The ink at (<paramref name="x"/>, <paramref name="y"/>) in pixels, the middle of pixel 0 at 0.5 (bilinear; none off the page), 0 to 255.</summary>
    internal static float Sample(InkPage page, double x, double y)
    {
        x -= 0.5;
        y -= 0.5;
        if (!(x > -1 && y > -1 && x < page.Width && y < page.Height))
        {
            return 0;
        }

        int x0 = (int)Math.Floor(x), y0 = (int)Math.Floor(y);
        float fx = (float)(x - x0), fy = (float)(y - y0);
        float At(int i, int j) => (uint)i < (uint)page.Width && (uint)j < (uint)page.Height ? page.Ink[j * page.Width + i] : 0;
        float top = At(x0, y0) + (At(x0 + 1, y0) - At(x0, y0)) * fx, bottom = At(x0, y0 + 1) + (At(x0 + 1, y0 + 1) - At(x0, y0 + 1)) * fx;
        return top + (bottom - top) * fy;
    }

    // The mesh: every cell corner's dot found on the page, from the corner marks outwards, each looked for where the
    // homography and the dots found beside it say it is.
    private static SheetMap OnDots(InkPage page, CornerMark[] marks, int absent, GlyphSheetMark mark)
    {
        var layout = mark.Layout;
        var map = Corners(marks, layout.FrameHeight);
        int across = layout.Columns + 1, down = layout.Rows + 1;
        var found = new (double X, double Y)?[across * down];

        // From the marks there are outwards.
        var order = new (double Far, int Node)[found.Length];
        for (int node = 0; node < order.Length; node++)
        {
            var (x, y) = layout.CellCorner(node % across, node / across);
            double far = double.MaxValue;
            for (int corner = 0; corner < 4; corner++)
            {
                if (corner != absent)
                {
                    var (mx, my) = layout.MarkCentre(corner);
                    far = Math.Min(far, (x - mx) * (x - mx) + (y - my) * (y - my));
                }
            }

            order[node] = (far, node);
        }

        Array.Sort(order);

        // Twice: the second time from the homography that fits the dots of the first.
        for (int round = 0; round < 2; round++)
        {
            var next = new (double X, double Y)?[found.Length];
            foreach (var (_, node) in order)
            {
                var (sx, sy) = layout.CellCorner(node % across, node / across);
                var (px, py) = PerspectiveWarp.Apply(map, sx, sy);
                var (dx, dy) = Beside(next, map, layout, across, down, node);
                var (ux, uy) = PerspectiveWarp.Apply(map, sx + 1, sy);
                var (vx, vy) = PerspectiveWarp.Apply(map, sx, sy + 1);
                double unit = Math.Sqrt(Math.Abs((ux - px) * (vy - py) - (uy - py) * (vx - px)));
                next[node] = Dot(page, px + dx, py + dy, unit, round == 0 ? 2.0 : 1.4);
            }

            Outliers(next, map, layout, across, down, marks);
            found = next;
            var from = new List<double>();
            var to = new List<double>();
            for (int node = 0; node < found.Length; node++)
            {
                if (found[node] is { } at)
                {
                    var (x, y) = layout.CellCorner(node % across, node / across);
                    from.AddRange([x, y]);
                    to.AddRange([at.X, at.Y]);
                }
            }

            for (int corner = 0; corner < 4; corner++)
            {
                if (corner != absent)
                {
                    var (x, y) = layout.MarkCentre(corner);
                    from.AddRange([x, y]);
                    to.AddRange([marks[corner].X, marks[corner].Y]);
                }
            }

            if (from.Count >= 12)
            {
                map = PerspectiveWarp.Fit([.. from], [.. to], map);
            }
        }

        return new SheetMap(mark, map, found, absent >= 0);
    }

    // How far the dots found beside a node lie from where the homography puts them: carried on along each side that has
    // two in a row, else the mean of those around.
    private static (double X, double Y) Beside((double X, double Y)?[] found, double[] map, GlyphSheetLayout layout, int across, int down, int node)
    {
        int column = node % across, row = node / across;
        (double X, double Y)? Off(int c, int r)
        {
            if (c < 0 || r < 0 || c >= across || r >= down || found[r * across + c] is not { } at)
            {
                return null;
            }

            var (x, y) = layout.CellCorner(c, r);
            var (px, py) = PerspectiveWarp.Apply(map, x, y);
            return (at.X - px, at.Y - py);
        }

        double sx = 0, sy = 0;
        int count = 0;
        foreach (var (dc, dr) in (ReadOnlySpan<(int, int)>)[(1, 0), (-1, 0), (0, 1), (0, -1)])
        {
            if (Off(column + dc, row + dr) is { } one && Off(column + 2 * dc, row + 2 * dr) is { } two)
            {
                sx += 2 * one.X - two.X;
                sy += 2 * one.Y - two.Y;
                count++;
            }
        }

        if (count > 0)
        {
            return (sx / count, sy / count);
        }

        double weights = 0;
        for (int dr = -2; dr <= 2; dr++)
        {
            for (int dc = -2; dc <= 2; dc++)
            {
                if ((dc != 0 || dr != 0) && Off(column + dc, row + dr) is { } off)
                {
                    double w = 1.0 / (dc * dc + dr * dr);
                    sx += w * off.X;
                    sy += w * off.Y;
                    weights += w;
                }
            }
        }

        return weights > 0 ? (sx / weights, sy / weights) : (0, 0);
    }

    // The dot nearest (x, y): the place within `reach` units where a disc of its size is darkest against the ring around
    // it, then the middle of the ink there; null when nothing there looks like one.
    private static (double X, double Y)? Dot(InkPage page, double x, double y, double unit, double reach)
    {
        const double Radius = GlyphSheetLayout.DotSize / 2;
        double step = Math.Max(0.5, 0.2 * unit), best = 0, bx = 0, by = 0;
        int steps = (int)Math.Ceiling(reach * unit / step);
        for (int j = -steps; j <= steps; j++)
        {
            for (int i = -steps; i <= steps; i++)
            {
                double score = Score(page, x + i * step, y + j * step, unit) - 4 * Math.Sqrt(i * i + j * j) / steps;
                if (score > best)
                {
                    (best, bx, by) = (score, x + i * step, y + j * step);
                }
            }
        }

        if (best < 60)
        {
            return null;
        }

        for (int pass = 0; pass < 3; pass++)
        {
            // The ink's middle inside a circle a little wider than the dot, over the least ink on the circle.
            double window = (Radius + 0.3) * unit + 0.5, sum = 0, sx = 0, sy = 0;
            int x0 = (int)Math.Floor(bx - window), x1 = (int)Math.Ceiling(bx + window), y0 = (int)Math.Floor(by - window), y1 = (int)Math.Ceiling(by + window);
            for (int j = y0; j <= y1; j++)
            {
                for (int i = x0; i <= x1; i++)
                {
                    double dx = i + 0.5 - bx, dy = j + 0.5 - by, inside = Math.Clamp(window + 0.5 - Math.Sqrt(dx * dx + dy * dy), 0, 1);
                    if (inside > 0 && (uint)i < (uint)page.Width && (uint)j < (uint)page.Height)
                    {
                        double w = inside * Math.Max(0, page.Ink[j * page.Width + i] - 70);
                        sum += w;
                        sx += w * (i + 0.5);
                        sy += w * (j + 0.5);
                    }
                }
            }

            if (sum <= 0)
            {
                return null;
            }

            (bx, by) = (sx / sum, sy / sum);
        }

        return (bx, by);
    }

    // How much darker a disc of the dot's size at (x, y) is than the ring around it, 0 to 255.
    private static double Score(InkPage page, double x, double y, double unit)
    {
        const double Inner = 0.28, Outer = 0.95, Diagonal = 0.70710678118654752;
        double disc = Sample(page, x, y), ring = 0;
        for (int k = 0; k < 8; k++)
        {
            double cx = k switch { 0 => 1, 1 => Diagonal, 2 => 0, 3 => -Diagonal, 4 => -1, 5 => -Diagonal, 6 => 0, _ => Diagonal };
            double cy = k switch { 0 => 0, 1 => Diagonal, 2 => 1, 3 => Diagonal, 4 => 0, 5 => -Diagonal, 6 => -1, _ => -Diagonal };
            disc += Sample(page, x + cx * Inner * unit, y + cy * Inner * unit);
            ring += Sample(page, x + cx * Outer * unit, y + cy * Outer * unit);
        }

        return disc / 9 - ring / 8;
    }

    // Dots that lie elsewhere than their neighbours say are taken out: ink that only looked like one.
    private static void Outliers((double X, double Y)?[] found, double[] map, GlyphSheetLayout layout, int across, int down, CornerMark[] marks)
    {
        double limit = 0.5 * marks.Average(m => m.Unit);
        var wrong = new List<int>();
        for (int node = 0; node < found.Length; node++)
        {
            if (found[node] is not { } at)
            {
                continue;
            }

            var (x, y) = layout.CellCorner(node % across, node / across);
            var (px, py) = PerspectiveWarp.Apply(map, x, y);
            var xs = new List<double>();
            var ys = new List<double>();
            for (int dr = -1; dr <= 1; dr++)
            {
                for (int dc = -1; dc <= 1; dc++)
                {
                    int c = node % across + dc, r = node / across + dr;
                    if ((dc != 0 || dr != 0) && c >= 0 && r >= 0 && c < across && r < down && found[r * across + c] is { } other)
                    {
                        var (ox, oy) = layout.CellCorner(c, r);
                        var (qx, qy) = PerspectiveWarp.Apply(map, ox, oy);
                        xs.Add(other.X - qx);
                        ys.Add(other.Y - qy);
                    }
                }
            }

            if (xs.Count >= 3)
            {
                xs.Sort();
                ys.Sort();
                double ex = at.X - px - xs[xs.Count / 2], ey = at.Y - py - ys[ys.Count / 2];

                // The paper's own bend moves a dot against its neighbours' median a little: more where they bend more.
                double spread = Math.Max(xs[^1] - xs[0], ys[^1] - ys[0]);
                if (Math.Sqrt(ex * ex + ey * ey) > limit + 0.7 * spread)
                {
                    wrong.Add(node);
                }
            }
        }

        foreach (int node in wrong)
        {
            found[node] = null;
        }
    }
}

/// <summary>
/// Where a glyph sheet lies on a page: its page mark, and the map from sheet units to the page's pixels, a homography with
/// the dots' own places over it (a mesh through the cells' corners, those not found placed between their neighbours).
/// </summary>
internal sealed class SheetMap
{
    private readonly double[] _map;
    private readonly (double X, double Y)[] _off;
    private readonly int _across, _down;

    public SheetMap(GlyphSheetMark mark, double[] map, (double X, double Y)?[] found, bool cornerMissing)
    {
        Mark = mark;
        CornerMissing = cornerMissing;
        _map = map;
        _across = mark.Layout.Columns + 1;
        _down = mark.Layout.Rows + 1;
        Dots = found.Count(f => f is not null);
        _off = new (double, double)[found.Length];

        // Each found dot's distance from the homography; the others take the mean of their neighbours', over and over.
        var layout = mark.Layout;
        for (int node = 0; node < found.Length; node++)
        {
            if (found[node] is { } at)
            {
                var (x, y) = layout.CellCorner(node % _across, node / _across);
                var (px, py) = PerspectiveWarp.Apply(map, x, y);
                _off[node] = (at.X - px, at.Y - py);
            }
        }

        if (Dots > 0 && Dots < found.Length)
        {
            for (int pass = 0; pass < 64; pass++)
            {
                for (int node = 0; node < found.Length; node++)
                {
                    if (found[node] is null)
                    {
                        double sx = 0, sy = 0;
                        int count = 0, column = node % _across, row = node / _across;
                        foreach (var (dc, dr) in (ReadOnlySpan<(int, int)>)[(1, 0), (-1, 0), (0, 1), (0, -1)])
                        {
                            if (column + dc >= 0 && column + dc < _across && row + dr >= 0 && row + dr < _down)
                            {
                                var (ox, oy) = _off[(row + dr) * _across + column + dc];
                                (sx, sy, count) = (sx + ox, sy + oy, count + 1);
                            }
                        }

                        _off[node] = (sx / count, sy / count);
                    }
                }
            }
        }

        // The page's scale, at the middle of the grid.
        var (mx, my) = (GlyphSheetLayout.FrameWidth / 2, layout.FrameHeight / 2);
        var (ax, ay) = PerspectiveWarp.Apply(map, mx, my);
        var (bx, by) = PerspectiveWarp.Apply(map, mx + 1, my);
        var (cx, cy) = PerspectiveWarp.Apply(map, mx, my + 1);
        Unit = Math.Sqrt(Math.Abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)));
    }

    public GlyphSheetMark Mark { get; }

    /// <summary>Whether one corner mark was not found and placed from the other three.</summary>
    public bool CornerMissing { get; }

    /// <summary>How many of the cells' corner dots were found.</summary>
    public int Dots { get; }

    /// <summary>The page's pixels of one sheet unit, at its middle.</summary>
    public double Unit { get; }

    /// <summary>Where the sheet's point (<paramref name="x"/>, <paramref name="y"/>) lies on the page, in pixels (the middle of pixel 0 at 0.5).</summary>
    public (double X, double Y) At(double x, double y)
    {
        var (px, py) = PerspectiveWarp.Apply(_map, x, y);
        var (ox, oy) = Off(x, y);
        return (px + ox, py + oy);
    }

    /// <summary>Where each sheet point (x0 + i step, y) lies on the page, less half a pixel (as the warp counts), into <paramref name="xs"/> and <paramref name="ys"/>.</summary>
    public void Row(double x0, double step, double y, Span<double> xs, Span<double> ys)
    {
        var layout = Mark.Layout;
        double left = layout.GridLeft, width = layout.CellWidth;
        double dx = _map[6] * x0 + _map[7] * y + _map[8], nx = _map[0] * x0 + _map[1] * y + _map[2], ny = _map[3] * x0 + _map[4] * y + _map[5];
        int column = int.MinValue;
        double ox = 0, oy = 0, gx = 0, gy = 0, at = 0;
        for (int i = 0; i < xs.Length; i++)
        {
            double x = x0 + i * step;
            int cell = Math.Clamp((int)Math.Floor((x - left) / width), 0, layout.Columns - 1);
            if (cell != column)
            {
                // The mesh is straight across a cell: its ends give the whole of it.
                column = cell;
                at = left + cell * width;
                (ox, oy) = Off(at, y);
                var (ex, ey) = Off(at + width, y, cell);
                (gx, gy) = ((ex - ox) / width, (ey - oy) / width);
            }

            double d = dx + _map[6] * i * step;
            xs[i] = (nx + _map[0] * i * step) / d + ox + gx * (x - at) - 0.5;
            ys[i] = (ny + _map[3] * i * step) / d + oy + gy * (x - at) - 0.5;
        }
    }

    // The mesh's shift at a point: between the four corners of its cell (carried on past the grid's edge).
    private (double X, double Y) Off(double x, double y, int cell = -1)
    {
        var layout = Mark.Layout;
        double u = (x - layout.GridLeft) / layout.CellWidth, v = (y - layout.GridTop) / layout.CellHeight;
        int c = cell >= 0 ? cell : Math.Clamp((int)Math.Floor(u), 0, _across - 2), r = Math.Clamp((int)Math.Floor(v), 0, _down - 2);
        double fx = Math.Clamp(u - c, -0.2, 1.2), fy = Math.Clamp(v - r, -0.2, 1.2);
        var (a, b, d, e) = (_off[r * _across + c], _off[r * _across + c + 1], _off[(r + 1) * _across + c], _off[(r + 1) * _across + c + 1]);
        double tx = a.X + (b.X - a.X) * fx, ty = a.Y + (b.Y - a.Y) * fx, sx = d.X + (e.X - d.X) * fx, sy = d.Y + (e.Y - d.Y) * fx;
        return (tx + (sx - tx) * fy, ty + (sy - ty) * fy);
    }
}
