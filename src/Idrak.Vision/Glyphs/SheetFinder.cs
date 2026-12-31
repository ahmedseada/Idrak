// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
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
    // A corner mark found: its middle, in pixels (the middle of pixel 0 is 0.5), the pixels of one sheet unit there, and how
    // dark its black came out, 0 to 255 (a photo of a page printed with little toner: under a half).
    private readonly record struct CornerMark(double X, double Y, double Unit, double Tone);

    /// <summary>
    /// The sheet on <paramref name="page"/>, or null with why not. <paramref name="known"/> is a page mark to use when the
    /// page's own cannot be read (then the page is taken as it stands), or null.
    /// </summary>
    public static SheetMap? Locate(InkPage page, GlyphSheetMark? known, out string? why)
    {
        // Print as dark as ink first, then the greys it comes out as in a dim photo or from a tired printer: at each level
        // the marks taken four at a time (the most alike in size first), as other shapes may look like one.
        List<CornerMark> marks = [];
        foreach (byte level in (ReadOnlySpan<byte>)[128, 90, 170, 60, 40])
        {
            var found = CornerMarks(page, level);
            foreach (var four in Choices(found, 4).Take(16))
            {
                if (Around(four) is { } corners && Read(page, corners, missing: -1, known: null) is { } sheet)
                {
                    why = null;
                    return sheet;
                }
            }

            marks = found.Count > marks.Count ? found : marks;
        }

        if (marks.Count < 3)
        {
            why = marks.Count == 0 ? "no corner mark of a glyph sheet was found (the squares in the page's corners)"
                : $"only {marks.Count} of a glyph sheet's four corner marks {(marks.Count == 1 ? "was" : "were")} found; three are needed";
            return null;
        }

        foreach (var three in Choices(marks, 3).Take(6))
        {
            // The missing corner stands opposite the mark between the other two (the one across the longest side).
            var (a, b, c) = (three[0], three[1], three[2]);
            double ab = Distance(a, b), bc = Distance(b, c), ca = Distance(c, a);
            var (p, middle, q) = ab >= bc && ab >= ca ? (a, c, b) : bc >= ca ? (b, a, c) : (c, b, a);
            var fourth = new CornerMark(p.X + q.X - middle.X, p.Y + q.Y - middle.Y, middle.Unit, middle.Tone);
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
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        foreach (var run in pieces.Runs(centre))
        {
            var row = page.Row(run.Y);
            for (int i = run.X0; i < run.X1; i++)
            {
                histogram[row[i]]++;
                sum += row[i];
                x += row[i] * (i + 0.5);
                y += row[i] * (run.Y + 0.5);
            }
        }

        int tone = 0;
        for (int below = pieces.Areas[centre] / 2; tone < 255 && (below -= histogram[tone]) >= 0; tone++)
        {
        }

        return new CornerMark(x / sum, y / sum, Math.Sqrt(pieces.Areas[centre]) / 3, tone);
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

    // The page mark read where the corners place it, its middle `bow` units lower than its ends, and then once more with its
    // columns followed sideways, as paper that curls is narrower in places; null when it holds none.
    private static GlyphSheetMark? Mark(InkPage page, CornerMark[] marks, double frameHeight, double bow, bool[] modules)
    {
        var map = Corners(marks, frameHeight);
        if (!double.IsFinite(map[0] + map[4] + map[6] + map[7]))
        {
            return null;
        }

        Span<double> aside = stackalloc double[GlyphSheetMark.Columns];
        aside.Clear();
        return Modules(page, map, bow, aside, modules) ?? (Sideways(page, map, bow, aside) ? Modules(page, map, bow, aside, modules) : null);
    }

    // How far to the side each column of the page mark lies from where the map puts it, into `aside`: the columns' edges are
    // where the ink changes along the strip, so the shifts, a piece of the strip at a time and little different from piece
    // to piece, are the ones that put the edges on the most change. False when they are none.
    private static bool Sideways(InkPage page, double[] map, double bow, Span<double> aside)
    {
        const double Step = 0.1, Most = 2.4;
        const int Reach = (int)(Most / Step), Shifts = 2 * Reach + 1, Piece = 5, Pieces = GlyphSheetMark.Columns / Piece, PerModule = 14;
        double left = GlyphSheetMark.ModuleCentre(0, 0).X - GlyphSheetMark.ModuleSize / 2;
        int places = GlyphSheetMark.Columns * PerModule + 2 * Reach + 1;
        float[] change = ArrayPool<float>.Shared.Rent(places);
        try
        {
            // How much the ink changes along the strip, summed over its rows of modules.
            Array.Clear(change, 0, places);
            for (int row = 0; row < GlyphSheetMark.Rows; row++)
            {
                double y = GlyphSheetMark.ModuleCentre(0, row).Y;
                float Ink(int place)
                {
                    double x = left + (place - Reach) * Step, along = x / GlyphSheetLayout.FrameWidth;
                    var (px, py) = PerspectiveWarp.Apply(map, x, y + 4 * bow * along * (1 - along));
                    return Sample(page, px, py);
                }

                float two = Ink(-2), one = Ink(-1), here = Ink(0), next = Ink(1);
                for (int k = 0; k < places; k++)
                {
                    float after = Ink(k + 2);
                    change[k] += Math.Abs(next + after - two - one);
                    (two, one, here, next) = (one, here, next, after);
                }
            }

            // The best way through the pieces: each piece's shift scored by the change at its columns' edges.
            var best = new float[Pieces, Shifts];
            var from = new int[Pieces, Shifts];
            for (int p = 0; p < Pieces; p++)
            {
                for (int s = 0; s < Shifts; s++)
                {
                    float score = 0;
                    for (int c = p * Piece; c < (p + 1) * Piece; c++)
                    {
                        score += change[c * PerModule + s];
                    }

                    // The strip's ends stand beside the corner marks the map was made from.
                    int way = -1;
                    float before = p == 0 ? -Math.Abs(s - Reach) * 6f : float.MinValue;
                    for (int d = -3; p > 0 && d <= 3; d++)
                    {
                        if ((uint)(s + d) < (uint)Shifts && best[p - 1, s + d] - 12f * Math.Abs(d) is var value && value > before)
                        {
                            (before, way) = (value, s + d);
                        }
                    }

                    best[p, s] = before + score - (p == Pieces - 1 ? Math.Abs(s - Reach) * 6f : 0);
                    from[p, s] = way;
                }
            }

            int at = 0;
            for (int s = 1; s < Shifts; s++)
            {
                at = best[Pieces - 1, s] > best[Pieces - 1, at] ? s : at;
            }

            Span<double> shifts = stackalloc double[Pieces];
            bool any = false;
            for (int p = Pieces - 1; p >= 0; p--)
            {
                shifts[p] = (at - Reach) * Step;
                any |= at != Reach;
                at = from[p, at];
            }

            for (int c = 0; c < aside.Length; c++)
            {
                double place = (c + 0.5) / Piece - 0.5;
                int p = Math.Clamp((int)Math.Floor(place), 0, Pieces - 2);
                aside[c] = shifts[p] + (shifts[p + 1] - shifts[p]) * Math.Clamp(place - p, 0, 1);
            }

            return any;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(change);
        }
    }

    private static GlyphSheetMark? Modules(InkPage page, double[] map, double bow, ReadOnlySpan<double> aside, bool[] modules)
    {
        Span<float> levels = stackalloc float[modules.Length];
        for (int i = 0; i < levels.Length; i++)
        {
            var (x, y) = GlyphSheetMark.ModuleCentre(i / GlyphSheetMark.Rows, i % GlyphSheetMark.Rows);
            x += (float)aside[i / GlyphSheetMark.Rows];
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

        // How dark the page's black is, as a share of a clean scan's: what a dot is told by follows it.
        double black = Math.Clamp(marks.Where((_, i) => i != absent).Min(m => m.Tone) / 230, 0.15, 1);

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
                bool[] arms = [node % across < across - 1, node % across > 0, node / across < down - 1, node / across > 0];
                next[node] = Dot(page, px + dx, py + dy, (ux - px, uy - py), (vx - px, vy - py), arms, round == 0 ? 2.0 : 1.4, black);
            }

            Outliers(next, map, layout, across, down, marks);
            Bent(page, next, map, layout, across, down, marks, black);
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

    // The dots checked against the page's one smooth bend: how far they lie from the homography, as a polynomial of the third
    // degree of where they are, fitted so that dots far from it count little. A dot well off it is looked for again where
    // the bend says it is, or taken out: a few neighbours that agree on a wrong place do not stand against the whole page.
    private static void Bent(InkPage page, (double X, double Y)?[] found, double[] map, GlyphSheetLayout layout, int across, int down, CornerMark[] marks, double black)
    {
        const int Terms = 10, Passes = 12;
        double unit = marks.Average(m => m.Unit);
        Span<double> terms = stackalloc double[Terms];
        double[] bendX = new double[Terms], bendY = new double[Terms];
        for (int round = 0; round < 3; round++)
        {
            var nodes = Enumerable.Range(0, found.Length).Where(n => found[n] is not null).ToArray();
            if (nodes.Length < 3 * Terms)
            {
                return;
            }

            // Weighed by how near the last fit a dot lies, from "all alike" on: the fit settles on what most dots say.
            var off = new (double X, double Y)[nodes.Length];
            var weight = new double[nodes.Length];
            Array.Fill(weight, 1);
            for (int i = 0; i < nodes.Length; i++)
            {
                var (x, y) = layout.CellCorner(nodes[i] % across, nodes[i] / across);
                var (px, py) = PerspectiveWarp.Apply(map, x, y);
                off[i] = (found[nodes[i]]!.Value.X - px, found[nodes[i]]!.Value.Y - py);
            }

            for (int pass = 0; pass < Passes; pass++)
            {
                var matrix = new double[Terms, Terms + 2];
                for (int i = 0; i < nodes.Length; i++)
                {
                    Powers(nodes[i], across, down, terms);
                    for (int a = 0; a < Terms; a++)
                    {
                        for (int b = 0; b < Terms; b++)
                        {
                            matrix[a, b] += weight[i] * terms[a] * terms[b];
                        }

                        matrix[a, Terms] += weight[i] * terms[a] * off[i].X;
                        matrix[a, Terms + 1] += weight[i] * terms[a] * off[i].Y;
                    }
                }

                Solve(matrix, bendX, bendY);

                // From half a cell's worth of doubt down to a fifth of a unit.
                double scale = Math.Max(0.2, 2 * PortableMath.Pow(0.75, pass)) * unit;
                for (int i = 0; i < nodes.Length; i++)
                {
                    var (bx, by) = At(nodes[i], across, down, bendX, bendY);
                    double ex = off[i].X - bx, ey = off[i].Y - by, r = (ex * ex + ey * ey) / (scale * scale);
                    weight[i] = 1 / ((1 + r) * (1 + r));
                }
            }

            // Looked for again where the bend puts them.
            int moved = 0;
            for (int node = 0; node < found.Length; node++)
            {
                var (sx, sy) = layout.CellCorner(node % across, node / across);
                var (px, py) = PerspectiveWarp.Apply(map, sx, sy);
                var (bx, by) = At(node, across, down, bendX, bendY);
                double x = px + bx, y = py + by;
                if (found[node] is { } at && (at.X - x) * (at.X - x) + (at.Y - y) * (at.Y - y) <= 0.5 * unit * unit)
                {
                    continue;
                }

                var (ux, uy) = PerspectiveWarp.Apply(map, sx + 1, sy);
                var (vx, vy) = PerspectiveWarp.Apply(map, sx, sy + 1);
                bool[] arms = [node % across < across - 1, node % across > 0, node / across < down - 1, node / across > 0];
                var again = Dot(page, x, y, (ux - px, uy - py), (vx - px, vy - py), arms, 0.8, black);
                moved += again is not null || found[node] is not null ? 1 : 0;
                found[node] = again;
            }

            if (moved == 0)
            {
                return;
            }
        }
    }

    // The powers a bend is made of at a node, its column and row from -1 to 1.
    private static void Powers(int node, int across, int down, Span<double> terms)
    {
        double u = 2.0 * (node % across) / Math.Max(1, across - 1) - 1, v = 2.0 * (node / across) / Math.Max(1, down - 1) - 1;
        (terms[0], terms[1], terms[2], terms[3], terms[4]) = (1, u, v, u * u, u * v);
        (terms[5], terms[6], terms[7], terms[8], terms[9]) = (v * v, u * u * u, u * u * v, u * v * v, v * v * v);
    }

    private static (double X, double Y) At(int node, int across, int down, double[] bendX, double[] bendY)
    {
        Span<double> terms = stackalloc double[bendX.Length];
        Powers(node, across, down, terms);
        double x = 0, y = 0;
        for (int i = 0; i < terms.Length; i++)
        {
            (x, y) = (x + terms[i] * bendX[i], y + terms[i] * bendY[i]);
        }

        return (x, y);
    }

    // The two solutions of the normal equations whose right sides are the last two columns; a term the dots say nothing of
    // (one row of cells has no bend down the page) is 0.
    private static void Solve(double[,] matrix, double[] x, double[] y)
    {
        int n = x.Length;
        double most = 0;
        for (int i = 0; i < n; i++)
        {
            most = Math.Max(most, matrix[i, i]);
            matrix[i, i] *= 1 + 1e-9;
        }

        for (int column = 0; column < n; column++)
        {
            int pivot = column;
            for (int row = column + 1; row < n; row++)
            {
                pivot = Math.Abs(matrix[row, column]) > Math.Abs(matrix[pivot, column]) ? row : pivot;
            }

            if (Math.Abs(matrix[pivot, column]) < 1e-7 * most)
            {
                for (int k = 0; k < n + 2; k++)
                {
                    matrix[column, k] = k == column ? 1 : 0;
                }

                continue;
            }

            for (int k = 0; k < n + 2; k++)
            {
                (matrix[column, k], matrix[pivot, k]) = (matrix[pivot, k], matrix[column, k]);
            }

            for (int row = 0; row < n; row++)
            {
                if (row != column && matrix[row, column] != 0)
                {
                    double factor = matrix[row, column] / matrix[column, column];
                    for (int k = column; k < n + 2; k++)
                    {
                        matrix[row, k] -= factor * matrix[column, k];
                    }
                }
            }
        }

        for (int i = 0; i < n; i++)
        {
            (x[i], y[i]) = (matrix[i, n] / matrix[i, i], matrix[i, n + 1] / matrix[i, i]);
        }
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
                // Carried on, but by no more than half a unit: a wrong dot must not throw the next one further off.
                double limit = 0.5 * Math.Sqrt(Math.Abs(map[0] * map[4] - map[1] * map[3])) / Math.Max(1e-9, map[8] * map[8]);
                sx += one.X + Math.Clamp(one.X - two.X, -limit, limit);
                sy += one.Y + Math.Clamp(one.Y - two.Y, -limit, limit);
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

    // The dot nearest (x, y): of the places within `reach` units where a disc of its size is darkest against the ring around
    // it, the one the cells' borders run through (a label's letter or round zero beside the corner looks like a dot too, and
    // no line meets there), then the middle of the ink there; null when nothing there looks like one. `right` and `down` are
    // the sheet's unit steps on the page, `arms` which borders the grid has there (right, left, down, up), `black` how dark
    // black came out, 0 to 1.
    private static (double X, double Y)? Dot(InkPage page, double x, double y, (double X, double Y) right, (double X, double Y) down, ReadOnlySpan<bool> arms, double reach, double black)
    {
        const int Most = 6;
        double unit = Math.Sqrt(Math.Abs(right.X * down.Y - right.Y * down.X)), step = Math.Max(0.5, 0.2 * unit);
        int steps = (int)Math.Ceiling(reach * unit / step), side = 2 * steps + 3;
        double[] scores = ArrayPool<double>.Shared.Rent(side * side);
        try
        {
            Array.Clear(scores, 0, side * side);
            for (int j = -steps; j <= steps; j++)
            {
                for (int i = -steps; i <= steps; i++)
                {
                    scores[(j + steps + 1) * side + i + steps + 1] = Score(page, x + i * step, y + j * step, unit);
                }
            }

            // The highest places, each higher than those around it.
            Span<(double Score, int At)> high = stackalloc (double, int)[Most];
            int count = 0;
            for (int j = 1; j < side - 1; j++)
            {
                for (int i = 1; i < side - 1; i++)
                {
                    int at = j * side + i;
                    double v = scores[at];
                    if (v < 40 * black || v < scores[at - 1] || v < scores[at - side] || v <= scores[at + 1] || v <= scores[at + side]
                        || v < scores[at - side - 1] || v < scores[at - side + 1] || v <= scores[at + side - 1] || v <= scores[at + side + 1])
                    {
                        continue;
                    }

                    int place = count;
                    while (place > 0 && high[place - 1].Score < v)
                    {
                        place--;
                    }

                    if (place < Most)
                    {
                        count = Math.Min(Most, count + 1);
                        high[place..(count - 1)].CopyTo(high[(place + 1)..count]);
                        high[place] = (v, at);
                    }
                }
            }

            (double X, double Y)? found = null;
            double best = 60 * black;
            foreach (var (score, at) in high[..count])
            {
                double px = x + (at % side - steps - 1) * step, py = y + (at / side - steps - 1) * step;
                if (Settled(page, px, py, unit, black) is not { } middle)
                {
                    continue;
                }

                double far = ((middle.X - x) * (middle.X - x) + (middle.Y - y) * (middle.Y - y)) / (reach * reach * unit * unit);
                double value = score + 4 * Math.Clamp(Arms(page, middle.X, middle.Y, right, down, arms), 0, 30 * black) - 12 * black * far;
                if (value > best)
                {
                    (best, found) = (value, middle);
                }
            }

            return found;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    // How much darker the lines from (x, y) along the sheet's sides are than the paper beside them, 0 to 255: each side's
    // middle value, over a third of a cell so that a letter's stroke is no line, and the mean of the sides that have one, the
    // palest left out (a page's last row of cells may end there).
    private static double Arms(InkPage page, double x, double y, (double X, double Y) right, (double X, double Y) down, ReadOnlySpan<bool> arms)
    {
        const int Steps = 17;
        const double From = 1.2, To = 7, Aside = 0.6;
        Span<double> line = stackalloc double[Steps];
        double sum = 0, least = double.MaxValue;
        int count = 0;
        for (int side = 0; side < 4; side++)
        {
            if (!arms[side])
            {
                continue;
            }

            var (along, across) = side < 2 ? (right, down) : (down, right);
            int sign = side % 2 == 0 ? 1 : -1;
            for (int k = 0; k < Steps; k++)
            {
                double t = sign * (From + (To - From) * k / (Steps - 1)), px = x + t * along.X, py = y + t * along.Y;

                // The darkest of the places near it across, as paper bends away from straight.
                double on = 0;
                for (int j = -2; j <= 2; j++)
                {
                    on = Math.Max(on, Sample(page, px + 0.12 * j * across.X, py + 0.12 * j * across.Y));
                }

                line[k] = on - Math.Max(Sample(page, px + Aside * across.X, py + Aside * across.Y), Sample(page, px - Aside * across.X, py - Aside * across.Y));
            }

            line.Sort();
            sum += line[Steps / 2];
            least = Math.Min(least, line[Steps / 2]);
            count++;
        }

        return count > 2 ? (sum - least) / (count - 1) : count > 0 ? sum / count : 0;
    }

    // The middle of the ink around a place that looks like a dot, or null where there is none.
    private static (double X, double Y)? Settled(InkPage page, double bx, double by, double unit, double black)
    {
        const double Radius = GlyphSheetLayout.DotSize / 2;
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
                        double w = inside * Math.Max(0, page.Ink[j * page.Width + i] - 70 * black);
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
