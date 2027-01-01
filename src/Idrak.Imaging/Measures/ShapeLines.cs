// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>A piece of a straight line: its ends, how wide it is, its colour and how it is drawn ("solid", "dashed", "dotted").</summary>
internal readonly record struct LinePiece(float X0, float Y0, float X1, float Y1, float Width, ShapeColour Ink, string Line);

/// <summary>An area of one colour.</summary>
internal readonly record struct FilledArea(float X, float Y, float Right, float Bottom, ShapeColour Colour)
{
    /// <summary>Its corners' radius: 0 for square ones.</summary>
    public float Radius { get; init; }

    public float Width => Right - X;

    public float Height => Bottom - Y;

    public float Size => Width * Height;
}

/// <summary>Words that stand on one line: where they start and end, the line they stand on and how large they are.</summary>
internal readonly record struct WordSpan(float X0, float X1, float Baseline, float Size);

/// <summary>
/// Pieces of straight lines put together into shapes: pieces on one line are one line (dashes too), lines that touch are a
/// box or a grid (its edges are where its lines run, whichever of them are drawn), level lines of one length one under the
/// other are ruled lines (a grid of one column), a line under words is an underline, and the rest are lines and rules. Areas
/// that fill a box or a grid's cells belong to it, and areas laid edge to edge are a grid without lines. The same for
/// what a document draws and for what is seen on an image, so that a page and a scan of it give the same shapes.
/// </summary>
internal sealed class ShapeLines(float width, float height, ShapeSettings settings, ShapeCertainty certainty)
{
    // A line of the page's own directions: a level one at the height At from From to To, or an upright one at the place At.
    private struct Bar
    {
        public float At, From, To, Width;
        public ShapeColour Ink;
        public string Line;

        public readonly float Length => To - From;
    }

    // A line leans at most this much (the tangent) and is still level or upright.
    private const float Lean = 0.03f;

    // Dashes: at least this many pieces, each as long as the others and as far apart, to within this share.
    private const int FewestDashes = 4;
    private const float DashSpread = 0.4f;

    // The space between dashes is at least this share of a dash: a smaller one is where another line crosses.
    private const float DashGap = 0.2f, WidestDashGap = 2.5f;

    // A dot is no longer than this many of its widths.
    private const float Dot = 1.7f;

    // Bars side by side: at least this many, no taller than this share of the page's height, no further apart than this
    // share of its width.
    private const int FewestBars = 12;
    private const float TallestBar = 0.1f, WidestBarGap = 0.012f;

    // A bar too broad for a line is no broader than this share of the page's width, and this dark.
    private const float WidestBar = 0.02f, DarkBar = 0.5f;

    // Ruled lines: at least this many, the widest space between two no more than this many of the narrowest, nor this share
    // of the page's height.
    private const int FewestRuled = 3;
    private const float RuledSpread = 3f, RuledGap = 0.12f;

    // The share of a grid's edge that is drawn from which on the edge counts as drawn.
    private const float Drawn = 0.5f;

    private readonly float _align = settings.Align * width, _join = settings.Join * width;

    private readonly List<Bar> _level = [], _upright = [];
    private readonly List<LinePiece> _slanting = [];

    /// <summary>Adds a piece of a line.</summary>
    public void Add(in LinePiece piece)
    {
        float dx = Math.Abs(piece.X1 - piece.X0), dy = Math.Abs(piece.Y1 - piece.Y0);
        if (dy <= Lean * dx + 0.5f * piece.Width && dx >= dy)
        {
            _level.Add(new Bar { At = (piece.Y0 + piece.Y1) / 2, From = Math.Min(piece.X0, piece.X1), To = Math.Max(piece.X0, piece.X1), Width = piece.Width, Ink = piece.Ink, Line = piece.Line });
        }
        else if (dx <= Lean * dy + 0.5f * piece.Width)
        {
            _upright.Add(new Bar { At = (piece.X0 + piece.X1) / 2, From = Math.Min(piece.Y0, piece.Y1), To = Math.Max(piece.Y0, piece.Y1), Width = piece.Width, Ink = piece.Ink, Line = piece.Line });
        }
        else
        {
            _slanting.Add(piece);
        }
    }

    /// <summary>The shapes the pieces and <paramref name="fills"/> make, added to <paramref name="shapes"/>.</summary>
    /// <param name="fills">Areas of one colour; those that belong to no box or grid come out as fills.</param>
    /// <param name="words">The page's words, to tell a line under words.</param>
    /// <param name="shapes">Where they are added.</param>
    public void Build(List<FilledArea> fills, IReadOnlyList<WordSpan> words, List<FoundShape> shapes)
    {
        var level = Join(_level);
        var upright = Join(_upright);
        Bars(upright, fills, shapes);
        int first = shapes.Count;
        var alone = Touching(level, upright, shapes);
        OneFrame(shapes, first);
        Framed(alone, shapes);
        Fill(fills, shapes, first);
        Tiles(fills, shapes);
        Ruled(alone, words, shapes);
        foreach (var bar in alone)
        {
            Alone(bar, words, shapes);
        }

        foreach (var piece in _slanting)
        {
            float dx = piece.X1 - piece.X0, dy = piece.Y1 - piece.Y0, length = MathF.Sqrt(dx * dx + dy * dy);
            if (length >= settings.LineLeast * width)
            {
                float turn = MathF.Atan2(-dy, dx) * 180 / MathF.PI;
                shapes.Add(new FoundShape(ShapeKinds.Line, certainty, Math.Min(piece.X0, piece.X1), Math.Min(piece.Y0, piece.Y1), Math.Abs(dx), Math.Abs(dy))
                {
                    Stroke = piece.Width, Line = piece.Line, Ink = piece.Ink, Turn = turn > 90 ? turn - 180 : turn <= -90 ? turn + 180 : turn,
                });
            }
        }

        foreach (var fill in fills)
        {
            if (Math.Max(fill.Width, fill.Height) >= settings.Least * width)
            {
                // One with round corners is a box that is filled, as a drawing says it.
                bool round = fill.Radius > 0;
                shapes.Add(new FoundShape(round ? ShapeKinds.Box : ShapeKinds.Fill, certainty, fill.X, fill.Y, fill.Width, fill.Height)
                {
                    Filled = "yes", Fill = fill.Colour, Corner = fill.Radius / Math.Min(fill.Width, fill.Height), Sides = round ? "none" : null,
                });
            }
        }
    }

    // Pieces on one line, one after another or over one another, as one; pieces of one length at even gaps as a dashed line.
    private List<Bar> Join(List<Bar> pieces)
    {
        var joined = new List<Bar>(pieces.Count);
        if (pieces.Count == 0)
        {
            return joined;
        }

        pieces.Sort((a, b) => a.At != b.At ? a.At.CompareTo(b.At) : a.From.CompareTo(b.From));
        var all = CollectionsMarshal.AsSpan(pieces);
        float near = Math.Max((certainty == ShapeCertainty.Drawn ? 0.15f : 0.5f) * _align, 1e-3f);   // a drawing says exactly where
        for (int start = 0, end; start < all.Length; start = end)
        {
            // The pieces at one height: each no further from the one before it than a part of their width.
            end = start + 1;
            while (end < all.Length && all[end].At - all[end - 1].At <= Math.Max(near, 0.6f * Math.Min(all[end].Width, all[end - 1].Width)) && all[end].At - all[start].At <= _align)
            {
                end++;
            }

            var row = all[start..end];
            row.Sort((a, b) => a.From != b.From ? a.From.CompareTo(b.From) : a.To.CompareTo(b.To));
            int before = joined.Count;
            var line = row[0];
            float weight = Math.Max(line.Length, 1e-3f), at = line.At * weight, wide = line.Width * weight;
            for (int k = 1; k < row.Length; k++)
            {
                ref readonly var next = ref row[k];
                if (next.From <= line.To + Math.Max(_join, (certainty == ShapeCertainty.Drawn ? 0.75f : 2) * Math.Max(line.Width, next.Width)) && next.Ink.Apart(line.Ink) < 0.25f && !IsDash(row, k))
                {
                    float more = Math.Max(next.Length, 1e-3f);
                    (weight, at, wide) = (weight + more, at + next.At * more, wide + next.Width * more);
                    line.To = Math.Max(line.To, next.To);
                    line.Line = next.Length > line.Length ? next.Line : line.Line;
                    continue;
                }

                (line.At, line.Width) = (at / weight, wide / weight);
                joined.Add(line);
                line = next;
                weight = Math.Max(line.Length, 1e-3f);
                (at, wide) = (line.At * weight, line.Width * weight);
            }

            (line.At, line.Width) = (at / weight, wide / weight);
            joined.Add(line);
            Dashes(joined, before);
        }

        return joined;
    }

    // Whether the gap before piece k is one of the even gaps of a dashed line drawn dash by dash (small enough to be joined):
    // the pieces on both sides are as long as each other and stand as far apart as the next two.
    private static bool IsDash(ReadOnlySpan<Bar> row, int k)
    {
        float gap = row[k].From - row[k - 1].To;
        if (gap <= 0.4f * row[k].Width || gap < DashGap * row[k].Length || row.Length < FewestDashes)
        {
            return false;
        }

        int even = 0;
        for (int i = Math.Max(1, k - 3); i < Math.Min(row.Length, k + 4); i++)
        {
            even += Near(row[i].From - row[i - 1].To, gap) && Near(row[i].Length, row[k].Length) ? 1 : 0;
        }

        return even >= FewestDashes - 1;
    }

    private static bool Near(float a, float b) => Math.Abs(a - b) <= DashSpread * Math.Max(a, b);

    // The pieces from `first` on, all at one height, whose lengths and gaps are even, as one dashed or dotted line.
    private static void Dashes(List<Bar> pieces, int first)
    {
        for (int k = first; k + FewestDashes <= pieces.Count; k++)
        {
            float gap = pieces[k + 1].From - pieces[k].To, length = pieces[k + 1].Length;
            int end = k + 1;
            while (end < pieces.Count && Near(pieces[end].From - pieces[end - 1].To, gap) && (Near(pieces[end].Length, length) || end == pieces.Count - 1 && pieces[end].Length < length))
            {
                end++;
            }

            if (end - k < FewestDashes || !(gap > 0) || gap < DashGap * length || gap > (length <= Dot * pieces[k].Width ? 6 * Math.Max(length, pieces[k].Width) : WidestDashGap * length))
            {
                continue;
            }

            float width = pieces[k].Width;
            pieces[k] = pieces[k] with { To = pieces[end - 1].To, Line = length <= Dot * width ? "dotted" : "dashed" };
            pieces.RemoveRange(k + 1, end - k - 1);
        }
    }

    // Rows of upright bars (a machine-read code): taken out of the upright lines, and out of the dark areas its broad bars are.
    private void Bars(List<Bar> upright, List<FilledArea> fills, List<FoundShape> shapes)
    {
        int lines = upright.Count;
        var broad = new List<int>();
        for (int i = 0; i < fills.Count; i++)
        {
            var fill = fills[i];
            float wide = fill.Right - fill.X, high = fill.Bottom - fill.Y;
            if (wide <= WidestBar * width && high >= wide && high <= TallestBar * height && fill.Colour.Darkness >= DarkBar)
            {
                broad.Add(i);
                upright.Add(new Bar { At = (fill.X + fill.Right) / 2, From = fill.Y, To = fill.Bottom, Width = wide, Ink = fill.Colour, Line = "solid" });
            }
        }

        if (lines == 0 || upright.Count < FewestBars)
        {
            upright.RemoveRange(lines, broad.Count);                             // without one thin bar they are areas side by side
            return;
        }

        float tallest = TallestBar * height, gap = WidestBarGap * width;
        var used = new bool[upright.Count];
        var order = Enumerable.Range(0, upright.Count).Where(i => upright[i].Length <= tallest).ToArray();
        Array.Sort(order, (a, b) => upright[a].At != upright[b].At ? upright[a].At.CompareTo(upright[b].At) : a.CompareTo(b));
        for (int s = 0; s < order.Length; s++)
        {
            if (used[order[s]])
            {
                continue;
            }

            // Bars that follow one another closely, their tops and feet at one height as the first's.
            var first = upright[order[s]];
            var row = new List<int> { order[s] };
            float last = first.At + first.Width / 2, slack = 0.25f * first.Length;
            for (int k = s + 1; k < order.Length && upright[order[k]].At - upright[order[k]].Width / 2 - last <= gap; k++)
            {
                var next = upright[order[k]];
                if (!used[order[k]] && Math.Abs(next.From - first.From) <= slack && Math.Abs(next.To - first.To) <= slack)
                {
                    row.Add(order[k]);
                    last = Math.Max(last, next.At + next.Width / 2);
                }
            }

            if (row.Count < FewestBars)
            {
                continue;
            }

            float top = float.MaxValue, bottom = float.MinValue, wide = 0;
            foreach (int i in row)
            {
                used[i] = true;
                (top, bottom, wide) = (Math.Min(top, upright[i].From), Math.Max(bottom, upright[i].To), wide + upright[i].Width);
            }

            shapes.Add(new FoundShape(ShapeKinds.Bars, certainty, first.At - first.Width / 2, top, last - first.At + first.Width / 2, bottom - top)
            {
                Stroke = wide / row.Count, Line = "solid", Ink = first.Ink,
            });
        }

        for (int k = broad.Count - 1; k >= 0; k--)
        {
            if (used[lines + k])
            {
                fills.RemoveAt(broad[k]);                                        // the others stay the areas they are
            }
        }

        upright.RemoveRange(lines, broad.Count);
        int kept = 0;
        for (int i = 0; i < upright.Count; i++)
        {
            if (!used[i])
            {
                upright[kept++] = upright[i];
            }
        }

        upright.RemoveRange(kept, upright.Count - kept);
    }

    // Lines that touch, as boxes and grids; gives back the level and upright lines that touch no other.
    private List<(Bar Bar, bool Level)> Touching(List<Bar> level, List<Bar> upright, List<FoundShape> shapes)
    {
        int n = level.Count, m = upright.Count;
        var set = new int[n + m];
        for (int i = 0; i < set.Length; i++)
        {
            set[i] = i;
        }

        upright.Sort((a, b) => a.At != b.At ? a.At.CompareTo(b.At) : a.From.CompareTo(b.From));
        var places = upright.ConvertAll(b => b.At);
        for (int i = 0; i < n; i++)
        {
            var h = level[i];
            float reach = _align + h.Width / 2;
            int k = places.BinarySearch(h.From - reach);
            for (k = k < 0 ? ~k : k; k > 0 && places[k - 1] >= h.From - reach; k--)
            {
            }

            for (; k < m && places[k] <= h.To + reach; k++)
            {
                var v = upright[k];
                if (h.At >= v.From - _align - v.Width / 2 && h.At <= v.To + _align + v.Width / 2)
                {
                    int a = Root(set, i), b = Root(set, n + k);
                    set[Math.Max(a, b)] = Math.Min(a, b);
                }
            }
        }

        var groups = new Dictionary<int, (List<Bar> Level, List<Bar> Upright)>();
        for (int i = 0; i < n + m; i++)
        {
            int root = Root(set, i);
            if (!groups.TryGetValue(root, out var group))
            {
                groups[root] = group = ([], []);
            }

            (i < n ? group.Level : group.Upright).Add(i < n ? level[i] : upright[i - n]);
        }

        var alone = new List<(Bar, bool)>();
        foreach (var (rows, columns) in groups.Values)                            // in the order of their first line: the same every time
        {
            if (rows.Count > 0 && columns.Count > 0 && Lattice(rows, columns) is { } shape)
            {
                shapes.Add(shape);
                continue;
            }

            // Lines alone, or with a tick on them.
            alone.AddRange(rows.Select(r => (r, true)));
            alone.AddRange(columns.Select(c => (c, false)));
        }

        return alone;
    }

    // Two level and two upright lines that stand as a rectangle's sides do, each ending as far from the corner as the others:
    // a frame whose corners are round (the corners themselves are no lines).
    private void Framed(List<(Bar Bar, bool Level)> alone, List<FoundShape> shapes)
    {
        for (int a = 0; a < alone.Count; a++)
        {
            for (int b = 0; b < alone.Count; b++)
            {
                if (!alone[a].Level || !alone[b].Level || !(alone[b].Bar.At > alone[a].Bar.At + 4 * _align) || !Alike(alone[a].Bar, alone[b].Bar))
                {
                    continue;
                }

                var (top, bottom) = (alone[a].Bar, alone[b].Bar);
                int left = -1, right = -1;
                for (int c = 0; c < alone.Count; c++)
                {
                    var side = alone[c].Bar;
                    float inset = side.From - top.At, foot = bottom.At - side.To, most = 0.25f * Math.Min(bottom.At - top.At, top.Length) + 2 * _align;
                    if (alone[c].Level || inset < -_align || foot < -_align || Math.Abs(inset - foot) > 3 * _align || inset > most)
                    {
                        continue;
                    }

                    left = Math.Abs(top.From - side.At - inset) <= 3 * _align ? c : left;
                    right = Math.Abs(side.At - top.To - inset) <= 3 * _align ? c : right;
                }

                if (left < 0 || right < 0 || left == right || Math.Max(top.Length, bottom.At - top.At) < settings.Least * width)
                {
                    continue;
                }

                var (l, r) = (alone[left].Bar, alone[right].Bar);
                float w = r.At - l.At, h = bottom.At - top.At, radius = Math.Max(0, (l.From - top.At + bottom.At - l.To + top.From - l.At + r.At - top.To) / 4);
                var (stroke, ink, line) = Look([top, bottom, l, r]);
                shapes.Add(new FoundShape(ShapeKinds.Box, certainty, l.At, top.At, w, h) { Stroke = stroke, Line = line, Ink = ink, Sides = "all", Corner = radius / Math.Min(w, h) });
                foreach (int k in new[] { a, b, left, right }.OrderDescending())
                {
                    alone.RemoveAt(k);
                }

                (a, b) = (-1, alone.Count);                                      // from the start: the places have moved
            }
        }

        bool Alike(in Bar one, in Bar other) => Math.Abs(one.From - other.From) <= 3 * _align && Math.Abs(one.To - other.To) <= 3 * _align;
    }

    // Lines that touch, as the grid whose edges they run on (one row and one column: a box); null for one too small to count.
    private FoundShape? Lattice(List<Bar> rows, List<Bar> columns)
    {
        // The edges: where the lines run, and where the lines across them end (an open side has no line of its own).
        float left = rows.Min(r => r.From), right = rows.Max(r => r.To), top = columns.Min(c => c.From), bottom = columns.Max(c => c.To);
        var (stroke, ink, line) = Look(rows, columns);
        var xs = Single(Edges(columns, left, right), DoubleLine * stroke);
        var ys = Single(Edges(rows, top, bottom), DoubleLine * stroke);
        float x0 = xs[0].At, x1 = xs[^1].At, y0 = ys[0].At, y1 = ys[^1].At, w = x1 - x0, h = y1 - y0;
        if (Math.Max(w, h) < settings.Least * width || Math.Min(w, h) < 0.25f * settings.Least * width)
        {
            return null;
        }

        var on = new bool[] { ys[0].Length >= Drawn * w, xs[^1].Length >= Drawn * h, ys[^1].Length >= Drawn * w, xs[0].Length >= Drawn * h };
        string[] names = ["top", "right", "bottom", "left"];
        string sides = on.All(s => s) ? "all" : on.Any(s => s) ? string.Join(':', names.Where((_, i) => on[i])) : "none";
        bool grid = xs.Count > 2 || ys.Count > 2;
        int innerRows = ys.Skip(1).SkipLast(1).Count(e => e.Length >= Drawn * w), innerColumns = xs.Skip(1).SkipLast(1).Count(e => e.Length >= Drawn * h);
        // A line that crosses only a part of the grid (cells joined) still parts it; the inner lines are drawn when any is.
        bool drawnRows = innerRows > 0 || ys.Count > 2, drawnColumns = innerColumns > 0 || xs.Count > 2;
        return new FoundShape(grid ? ShapeKinds.Grid : ShapeKinds.Box, certainty, x0, y0, w, h)
        {
            Stroke = stroke, Line = line, Ink = ink, Sides = sides,
            Columns = grid ? [.. xs.Select(e => (e.At - x0) / w)] : null, Rows = grid ? [.. ys.Select(e => (e.At - y0) / h)] : null,
            Inner = !grid ? null : drawnRows && drawnColumns ? "on" : drawnRows ? "rows" : drawnColumns ? "cols" : "off",
        };
    }

    // Lines whose middles are this many strokes apart, or less, are one line drawn double: no row or column has room between them.
    private const float DoubleLine = 2.5f;

    // The edges with those of a double line as one: at a side of the grid the outer line, else the middle of both; and an end of
    // the lines across that stands a little past the last line is that line.
    private static List<(float At, float Length)> Single(List<(float At, float Length)> edges, float within)
    {
        for (int k = 0; k + 1 < edges.Count && edges.Count > 2;)
        {
            var (one, other) = (edges[k], edges[k + 1]);
            if (other.At - one.At > within)
            {
                k++;
                continue;
            }

            float at = one.Length <= 0 ? other.At : other.Length <= 0 || k == 0 ? one.At : k + 2 == edges.Count ? other.At : (one.At + other.At) / 2;
            edges[k] = (at, Math.Max(one.Length, other.Length));
            edges.RemoveAt(k + 1);
        }

        return edges;
    }

    // Boxes at one place whose drawn sides are not the same ones are the sides of one: a frame drawn double, or broken at its
    // corners, falls into such parts.
    private void OneFrame(List<FoundShape> shapes, int first)
    {
        for (int a = first; a < shapes.Count; a++)
        {
            for (int b = shapes.Count - 1; b > a; b--)
            {
                var (one, other) = (shapes[a], shapes[b]);
                float near = 2 * _align + DoubleLine * Math.Max(one.Stroke, other.Stroke);
                if (one is not { Kind: ShapeKinds.Box, Sides: { } sides } || other is not { Kind: ShapeKinds.Box, Sides: { } more } || sides is "all" or "none" || more is "all" or "none"
                    || sides.Split(':').Intersect(more.Split(':')).Any()
                    || Math.Abs(one.X - other.X) > near || Math.Abs(one.Y - other.Y) > near || Math.Abs(one.Right - other.Right) > near || Math.Abs(one.Bottom - other.Bottom) > near)
                {
                    continue;
                }

                string[] all = [.. ((string[])["top", "right", "bottom", "left"]).Where(s => sides.Split(':').Contains(s) || more.Split(':').Contains(s))];
                float x = Math.Min(one.X, other.X), y = Math.Min(one.Y, other.Y);
                shapes[a] = one with { X = x, Y = y, Width = Math.Max(one.Right, other.Right) - x, Height = Math.Max(one.Bottom, other.Bottom) - y, Sides = all.Length == 4 ? "all" : string.Join(':', all) };
                shapes.RemoveAt(b);
            }
        }
    }

    // The places lines run at (those closer than two edges can be are one), each with how much line there is, with the two
    // ends of the lines across among them.
    private List<(float At, float Length)> Edges(List<Bar> lines, float first, float last)
    {
        var edges = new List<(float At, float Length)>(lines.Count + 2) { (first, 0), (last, 0) };
        edges.AddRange(lines.Select(l => (l.At, l.Length)));
        edges.Sort();
        var joined = new List<(float At, float Length)>(edges.Count);
        for (int start = 0, end; start < edges.Count; start = end)
        {
            float length = 0, at = 0, most = 0;
            for (end = start; end < edges.Count && edges[end].At - edges[start].At <= 2 * _align && (end == start || edges[end].At - edges[end - 1].At <= _align); end++)
            {
                length += edges[end].Length;
                at += edges[end].At * edges[end].Length;
                most = Math.Max(most, edges[end].Length);
            }

            joined.Add((length > 0 ? at / length : (edges[start].At + edges[end - 1].At) / 2, length));
        }

        return joined.Count > 1 ? joined : [(first, 0), (last, 0)];
    }

    // The stroke, colour and kind of line most of the length is drawn in.
    private static (float Stroke, ShapeColour Ink, string Line) Look(params ReadOnlySpan<List<Bar>> lines)
    {
        var all = new List<Bar>();
        foreach (var some in lines)
        {
            all.AddRange(some);
        }

        all.Sort((a, b) => a.Width.CompareTo(b.Width));
        float total = all.Sum(b => b.Length), seen = 0;
        var middle = all[^1];
        foreach (var bar in all)
        {
            seen += bar.Length;
            if (2 * seen >= total)
            {
                middle = bar;
                break;
            }
        }

        string line = all.GroupBy(b => b.Line, StringComparer.Ordinal).OrderByDescending(g => g.Sum(b => b.Length)).ThenBy(g => g.Key, StringComparer.Ordinal).First().Key;
        return (middle.Width, middle.Ink, line);
    }

    // The fills that lie in the boxes and grids from `first` on: all of it, or whole cells.
    private void Fill(List<FilledArea> fills, List<FoundShape> shapes, int first)
    {
        for (int s = first; s < shapes.Count && fills.Count > 0; s++)
        {
            var shape = shapes[s];
            float size = shape.Width * shape.Height, near = 3 * _align;
            var own = new List<FilledArea>();
            foreach (var fill in fills)
            {
                bool inside = fill.X >= shape.X - near && fill.Right <= shape.Right + near && fill.Y >= shape.Y - near && fill.Bottom <= shape.Bottom + near;
                if (inside && (fill.Size >= 0.6f * size
                               || shape is { Kind: ShapeKinds.Grid, Columns: { } columns, Rows: { } rows } && On(columns, shape.X, shape.Width, fill.X, fill.Right, near) && On(rows, shape.Y, shape.Height, fill.Y, fill.Bottom, near)))
                {
                    own.Add(fill);
                }
            }

            if (own.Count == 0)
            {
                continue;
            }

            fills.RemoveAll(own.Contains);
            float covered = Math.Min(size, own.Sum(f => f.Size));
            bool all = covered >= 0.9f * size;
            shapes[s] = shape with { Filled = all ? "yes" : "part", Fill = Mean(own), Cells = all ? null : Cells(shape, own) };
        }
    }

    // The cells of a grid that fills lie on: whole rows, then whole columns, then those left one by one; null for no grid.
    private static string? Cells(FoundShape shape, List<FilledArea> fills)
    {
        if (shape is not { Kind: ShapeKinds.Grid, Columns: { Length: > 1 } columns, Rows: { Length: > 1 } rows })
        {
            return null;
        }

        int down = rows.Length - 1, across = columns.Length - 1;
        var filled = new bool[down * across];
        for (int k = 0; k < filled.Length; k++)
        {
            float x = shape.X + (columns[k % across] + columns[k % across + 1]) / 2 * shape.Width, y = shape.Y + (rows[k / across] + rows[k / across + 1]) / 2 * shape.Height;
            filled[k] = fills.Exists(f => x > f.X && x < f.Right && y > f.Y && y < f.Bottom);
        }

        var said = new List<string>();
        for (int r = 0; r < down; r++)
        {
            if (!filled.AsSpan(r * across, across).Contains(false))
            {
                said.Add(string.Create(CultureInfo.InvariantCulture, $"R{r + 1}"));
                continue;
            }

            for (int c = 0; c < across; c++)
            {
                // A cell of a column that is filled from the top to the bottom is told with the column.
                if (filled[r * across + c] && !Whole(c))
                {
                    said.Add(string.Create(CultureInfo.InvariantCulture, $"{r + 1}.{c + 1}"));
                }
            }
        }

        for (int c = 0; c < across && said.Count(s => s[0] == 'R') < down; c++)
        {
            if (Whole(c))
            {
                said.Add(string.Create(CultureInfo.InvariantCulture, $"C{c + 1}"));
            }
        }

        return said.Count == 0 ? null : string.Join(':', said);

        bool Whole(int c) => Enumerable.Range(0, down).All(r => filled[r * across + c]);
    }

    // Whether both ends lie on edges of a grid.
    private static bool On(float[] edges, float from, float length, float start, float end, float near)
    {
        bool a = false, b = false;
        foreach (float edge in edges)
        {
            a |= Math.Abs(from + edge * length - start) <= near;
            b |= Math.Abs(from + edge * length - end) <= near;
        }

        return a && b;
    }

    private static ShapeColour Mean(List<FilledArea> fills)
    {
        float red = 0, green = 0, blue = 0, all = 0;
        foreach (var fill in fills)
        {
            float size = Math.Max(1e-3f, fill.Size);
            (red, green, blue, all) = (red + fill.Colour.Red * size, green + fill.Colour.Green * size, blue + fill.Colour.Blue * size, all + size);
        }

        return new ShapeColour(red / all, green / all, blue / all);
    }

    // A grid of fills has two rows and columns, or three cells in a row (its edges multiplied): two areas side by side, a
    // strip along a panel, are two areas.
    private const int FewestTiles = 8;
    private const float NarrowestTile = 0.025f;

    // Fills laid edge to edge: one fill when they are of one colour and make a rectangle, a grid without lines when their
    // edges make rows and columns.
    private void Tiles(List<FilledArea> fills, List<FoundShape> shapes)
    {
        if (fills.Count < 2)
        {
            return;
        }

        fills.Sort((a, b) => a.Y != b.Y ? a.Y.CompareTo(b.Y) : a.X.CompareTo(b.X));
        var set = new int[fills.Count];
        float gap = _align, tallest = fills.Max(f => f.Height) + gap;
        for (int i = 0; i < set.Length; i++)
        {
            set[i] = i;
            for (int k = i - 1; k >= 0 && fills[i].Y - fills[k].Y <= tallest; k--)
            {
                if (fills[k].X <= fills[i].Right + gap && fills[k].Right >= fills[i].X - gap && fills[k].Bottom >= fills[i].Y - gap)
                {
                    int a = Root(set, i), b = Root(set, k);
                    set[Math.Max(a, b)] = Math.Min(a, b);
                }
            }
        }

        var groups = Enumerable.Range(0, set.Length).GroupBy(i => Root(set, i)).Select(g => g.Select(i => fills[i]).ToList()).ToList();
        fills.Clear();
        foreach (var group in groups)
        {
            float x0 = group.Min(f => f.X), y0 = group.Min(f => f.Y), x1 = group.Max(f => f.Right), y1 = group.Max(f => f.Bottom), size = (x1 - x0) * (y1 - y0);
            if (group.Count == 1 || group.Sum(f => f.Size) is var covered && (covered < 0.75f * size || covered > 1.3f * size))
            {
                fills.AddRange(group);
                continue;
            }

            if (group.TrueForAll(f => f.Colour.Apart(group[0].Colour) < 0.03f))
            {
                fills.Add(new FilledArea(x0, y0, x1, y1, group[0].Colour));
                continue;
            }

            var xs = Edges(group.ConvertAll(f => new Bar { At = f.X, From = 0, To = f.Height }), x0, x1);
            var ys = Edges(group.ConvertAll(f => new Bar { At = f.Y, From = 0, To = f.Width }), y0, y1);
            if (xs.Count * ys.Count < FewestTiles || Enumerable.Range(1, xs.Count - 1).Any(i => xs[i].At - xs[i - 1].At < NarrowestTile * width))
            {
                fills.AddRange(group);
                continue;
            }

            shapes.Add(new FoundShape(ShapeKinds.Grid, certainty, x0, y0, x1 - x0, y1 - y0)
            {
                Sides = "none", Inner = "off", Filled = "yes", Fill = Mean(group),
                Columns = [.. xs.Select(e => (e.At - x0) / (x1 - x0))], Rows = [.. ys.Select(e => (e.At - y0) / (y1 - y0))],
            });
        }
    }

    // Level lines of one length one under another, taken out of those that stand alone: a grid of one column.
    private void Ruled(List<(Bar Bar, bool Level)> alone, IReadOnlyList<WordSpan> words, List<FoundShape> shapes)
    {
        var places = Enumerable.Range(0, alone.Count).Where(i => alone[i].Level && alone[i].Bar.Length >= 2 * settings.LineLeast * width && !IsUnderWords(alone[i].Bar, words))
            .OrderBy(i => alone[i].Bar.At).ToArray();
        var level = Array.ConvertAll(places, i => alone[i].Bar);
        var taken = new bool[level.Length];
        for (int s = 0; s + FewestRuled <= level.Length; s++)
        {
            if (taken[s])
            {
                continue;
            }

            var rows = new List<Bar> { level[s] };
            var own = new List<int> { s };
            float least = float.MaxValue, most = 0;
            for (int k = s + 1; k < level.Length; k++)
            {
                float gap = level[k].At - rows[^1].At;
                if (gap > RuledGap * height)
                {
                    break;
                }

                if (Math.Abs(level[k].From - level[s].From) > 2 * _align || Math.Abs(level[k].To - level[s].To) > 2 * _align || taken[k])
                {
                    continue;
                }

                if (gap < 2 * _align)
                {
                    rows[^1] = rows[^1] with { Width = rows[^1].Width + level[k].Width };   // a double line
                    own.Add(k);
                    continue;
                }

                if (Math.Max(most, gap) > RuledSpread * Math.Min(least, gap))
                {
                    break;
                }

                (least, most) = (Math.Min(least, gap), Math.Max(most, gap));
                rows.Add(level[k]);
                own.Add(k);
            }

            if (rows.Count < FewestRuled)
            {
                continue;
            }

            foreach (int k in own)
            {
                taken[k] = true;
            }

            var (stroke, ink, line) = Look(rows);
            float x0 = rows.Min(r => r.From), x1 = rows.Max(r => r.To), y0 = rows[0].At, y1 = rows[^1].At;
            shapes.Add(new FoundShape(ShapeKinds.Grid, certainty, x0, y0, x1 - x0, y1 - y0)
            {
                Stroke = stroke, Line = line, Ink = ink, Sides = "top:bottom", Inner = "rows", Columns = [0, 1], Rows = [.. rows.Select(r => (r.At - y0) / (y1 - y0))],
            });
        }

        var left = new List<(Bar, bool)>(alone.Count);
        for (int i = 0; i < alone.Count; i++)
        {
            int at = Array.IndexOf(places, i);
            if (at < 0 || !taken[at])
            {
                left.Add(alone[i]);
            }
        }

        alone.Clear();
        alone.AddRange(left);
    }

    private void Alone((Bar Bar, bool Level) line, IReadOnlyList<WordSpan> words, List<FoundShape> shapes)
    {
        var (bar, level) = line;
        bool under = level && IsUnderWords(bar, words), through = level && !under && IsUnderWords(bar, words, through: true);
        if (bar.Length < (under || through ? settings.Least : settings.LineLeast) * width)
        {
            return;
        }

        string kind = under ? ShapeKinds.Underline : through ? ShapeKinds.Strike : level && bar.Length >= settings.Rule * width ? ShapeKinds.Rule : ShapeKinds.Line;
        shapes.Add((level ? new FoundShape(kind, certainty, bar.From, bar.At - bar.Width / 2, bar.Length, bar.Width) : new FoundShape(kind, certainty, bar.At - bar.Width / 2, bar.From, bar.Width, bar.Length)) with
        {
            Stroke = bar.Width, Line = bar.Line, Ink = bar.Ink, Turn = level ? 0 : 90,
        });
    }

    // Whether a level line runs right under words, or through the middle of them, no longer than they are.
    private bool IsUnderWords(in Bar bar, IReadOnlyList<WordSpan> words, bool through = false)
    {
        float covered = 0, first = float.MaxValue, last = float.MinValue, size = 0, start = float.MaxValue, end = float.MaxValue;
        foreach (var word in words)
        {
            // A line across the page stands clear of the words over it, unless it is right under them.
            float down = bar.At - word.Baseline, most = bar.Length >= settings.Rule * width ? 0.22f : 0.4f;
            if (down < (through ? -0.42f : -0.08f) * word.Size || down > (through ? -0.16f : most) * word.Size || word.X1 <= bar.From || word.X0 >= bar.To)
            {
                continue;
            }

            covered += Math.Min(word.X1, bar.To) - Math.Max(word.X0, bar.From);
            (first, last, size) = (Math.Min(first, word.X0), Math.Max(last, word.X1), Math.Max(size, word.Size));
            (start, end) = (Math.Min(start, Math.Abs(word.X0 - bar.From)), Math.Min(end, Math.Abs(word.X1 - bar.To)));
        }

        // On an image, a letter's own long stroke lies under a part of its word: a line under words starts and ends with one.
        if (certainty != ShapeCertainty.Drawn && (start > 0.6f * size || end > 0.6f * size || bar.Length < 2 * size))
        {
            return false;
        }

        return covered >= 0.6f * bar.Length && bar.From >= first - 0.7f * size && bar.To <= last + 0.7f * size;
    }

    private static int Root(int[] set, int k)
    {
        while (set[k] != k)
        {
            set[k] = set[set[k]];
            k = set[k];
        }

        return k;
    }
}
