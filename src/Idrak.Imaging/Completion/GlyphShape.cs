// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging.Completion;

/// <summary>A point, or a step, in font units (y up).</summary>
internal readonly record struct Vec(double X, double Y)
{
    public static Vec operator +(Vec a, Vec b) => new(a.X + b.X, a.Y + b.Y);

    public static Vec operator -(Vec a, Vec b) => new(a.X - b.X, a.Y - b.Y);

    public static Vec operator *(Vec a, double k) => new(a.X * k, a.Y * k);

    public double Length => Math.Sqrt(X * X + Y * Y);

    public double Dot(Vec b) => X * b.X + Y * b.Y;

    public double Cross(Vec b) => X * b.Y - Y * b.X;

    /// <summary>The step turned a quarter to the left.</summary>
    public Vec Left => new(-Y, X);

    /// <summary>The step's direction (one unit long; none for no step).</summary>
    public Vec Unit()
    {
        double length = Length;
        return length > 1e-9 ? new Vec(X / length, Y / length) : default;
    }
}

/// <summary>An upright box in font units.</summary>
internal readonly record struct Extent(double MinX, double MinY, double MaxX, double MaxY)
{
    public static readonly Extent Empty = new(double.PositiveInfinity, double.PositiveInfinity, double.NegativeInfinity, double.NegativeInfinity);

    public bool IsEmpty => !(MaxX >= MinX && MaxY >= MinY);

    public double Width => IsEmpty ? 0 : MaxX - MinX;

    public double Height => IsEmpty ? 0 : MaxY - MinY;

    public double CenterX => (MinX + MaxX) / 2;

    public double CenterY => (MinY + MaxY) / 2;

    public Extent With(double x, double y) => new(Math.Min(MinX, x), Math.Min(MinY, y), Math.Max(MaxX, x), Math.Max(MaxY, y));

    public Extent With(Extent b) => new(Math.Min(MinX, b.MinX), Math.Min(MinY, b.MinY), Math.Max(MaxX, b.MaxX), Math.Max(MaxY, b.MaxY));

    public Extent Moved(double dx, double dy) => new(MinX + dx, MinY + dy, MaxX + dx, MaxY + dy);

    public Extent Grown(double by) => new(MinX - by, MinY - by, MaxX + by, MaxY + by);

    /// <summary>Whether the two boxes share more than an edge.</summary>
    public bool Overlaps(Extent b) => MinX < b.MaxX && b.MinX < MaxX && MinY < b.MaxY && b.MinY < MaxY;
}

/// <summary>A step of a contour: a straight line, or a cubic curve with its two controls (a quadratic is held as the cubic it equals).</summary>
internal readonly record struct Edge(bool Curve, Vec C1, Vec C2, Vec To)
{
    public static Edge Line(Vec to) => new(false, default, default, to);

    public static Edge Cubic(Vec c1, Vec c2, Vec to) => new(true, c1, c2, to);
}

/// <summary>One closed contour: where it starts and its steps, the last ending where it started.</summary>
internal sealed class Contour(Vec start, List<Edge> edges)
{
    public Vec Start { get; } = start;

    public List<Edge> Edges { get; } = edges;

    /// <summary>The contour run the other way.</summary>
    public Contour Reversed()
    {
        var back = new List<Edge>(Edges.Count);
        for (int i = Edges.Count - 1; i >= 0; i--)
        {
            var from = i == 0 ? Start : Edges[i - 1].To;
            back.Add(Edges[i].Curve ? Edge.Cubic(Edges[i].C2, Edges[i].C1, from) : Edge.Line(from));
        }

        return new Contour(Edges.Count == 0 ? Start : Edges[^1].To, back);
    }
}

/// <summary>
/// A glyph's outline as it is worked on: closed contours in font units, the ink inside them where they wind around a
/// point at all (the nonzero rule), every shape wound the same way (its ink on the right of its contours), so shapes laid
/// over each other always add up. Every operation gives a new shape.
/// </summary>
internal sealed class GlyphShape
{
    /// <summary>No ink.</summary>
    public static readonly GlyphShape Empty = new([]);

    private readonly List<Contour> _contours;
    private Vec[][]? _polygons;
    private Extent? _bounds;

    public GlyphShape(List<Contour> contours) => _contours = contours;

    public IReadOnlyList<Contour> Contours => _contours;

    public bool IsEmpty => _contours.Count == 0;

    /// <summary>The shape of a font's outline, wound as every shape here is whatever way the font winds.</summary>
    public static GlyphShape Of(GlyphOutline outline)
    {
        if (outline.IsEmpty)
        {
            return Empty;
        }

        var verbs = outline.Verbs.Span;
        var p = outline.Points.Span;
        var contours = new List<Contour>();
        List<Edge>? edges = null;
        Vec start = default, at = default;
        int k = 0;
        void Finish()
        {
            if (edges is { Count: > 0 })
            {
                if ((at - start).Length > 1e-6)
                {
                    edges.Add(Edge.Line(start));
                }

                contours.Add(new Contour(start, edges));
            }

            edges = null;
        }

        foreach (var verb in verbs)
        {
            switch (verb)
            {
                case OutlineVerb.Move:
                    Finish();
                    start = at = new Vec(p[k], p[k + 1]);
                    edges = [];
                    k += 2;
                    break;
                case OutlineVerb.Line:
                {
                    var to = new Vec(p[k], p[k + 1]);
                    k += 2;
                    if ((to - at).Length > 1e-6)
                    {
                        (edges ??= []).Add(Edge.Line(to));
                    }

                    at = to;
                    break;
                }

                case OutlineVerb.Quadratic:
                {
                    Vec c = new(p[k], p[k + 1]), to = new(p[k + 2], p[k + 3]);
                    k += 4;
                    (edges ??= []).Add(Edge.Cubic(at + (c - at) * (2.0 / 3), to + (c - to) * (2.0 / 3), to));
                    at = to;
                    break;
                }

                case OutlineVerb.Cubic:
                {
                    Vec c1 = new(p[k], p[k + 1]), c2 = new(p[k + 2], p[k + 3]), to = new(p[k + 4], p[k + 5]);
                    k += 6;
                    (edges ??= []).Add(Edge.Cubic(c1, c2, to));
                    at = to;
                    break;
                }

                default:
                    Finish();
                    break;
            }
        }

        Finish();
        return new GlyphShape(contours).Wound();
    }

    /// <summary>The outline a face gives, its points as they are (<see cref="GlyphEncoder.Whole"/> rounds them).</summary>
    public GlyphOutline ToOutline()
    {
        if (_contours.Count == 0)
        {
            return GlyphOutline.Empty;
        }

        int steps = _contours.Sum(c => c.Edges.Count);
        var verbs = new List<OutlineVerb>(steps + 2 * _contours.Count);
        var points = new List<float>(6 * steps + 2 * _contours.Count);
        void Add(Vec v)
        {
            points.Add((float)v.X);
            points.Add((float)v.Y);
        }

        foreach (var contour in _contours)
        {
            verbs.Add(OutlineVerb.Move);
            Add(contour.Start);
            for (int i = 0; i < contour.Edges.Count; i++)
            {
                var edge = contour.Edges[i];
                if (edge.Curve)
                {
                    verbs.Add(OutlineVerb.Cubic);
                    Add(edge.C1);
                    Add(edge.C2);
                    Add(edge.To);
                }
                else if (i < contour.Edges.Count - 1)
                {
                    verbs.Add(OutlineVerb.Line);                                      // the last line is the contour's own closing
                    Add(edge.To);
                }
            }

            verbs.Add(OutlineVerb.Close);
        }

        return new GlyphOutline([.. verbs], [.. points]);
    }

    /// <summary>The area inside (negative for this class's own winding).</summary>
    public double Area
    {
        get
        {
            double sum = 0;
            foreach (var polygon in Polygons)
            {
                sum += AreaOf(polygon);
            }

            return sum;
        }
    }

    /// <summary>The contours as closed polygons (each curve in as many chords as it bends), made once.</summary>
    public Vec[][] Polygons => _polygons ??= [.. _contours.Select(Flat)];

    /// <summary>The ink's box.</summary>
    public Extent Bounds
    {
        get
        {
            if (_bounds is { } known)
            {
                return known;
            }

            var box = Extent.Empty;
            foreach (var polygon in Polygons)
            {
                foreach (var v in polygon)
                {
                    box = box.With(v.X, v.Y);
                }
            }

            _bounds = box;
            return box;
        }
    }

    // Wound with the ink on the right: turned around when the whole winds the other way, and each piece that stands apart
    // likewise (old fonts wind a dot one way and its letter the other, which shows only where another shape crosses it).
    private GlyphShape Wound()
    {
        var shape = Area > 0 ? new GlyphShape([.. _contours.Select(c => c.Reversed())]) : this;
        if (shape._contours.Count < 2 || Array.TrueForAll(shape.Polygons, p => AreaOf(p) <= 0))
        {
            return shape;
        }

        return Of([.. shape.Pieces().Select(p => p.Area > 0 ? new GlyphShape([.. p._contours.Select(c => c.Reversed())]) : p)]);
    }

    private static double AreaOf(Vec[] polygon)
    {
        double sum = 0;
        for (int i = 0; i < polygon.Length; i++)
        {
            sum += polygon[i].Cross(polygon[i + 1 == polygon.Length ? 0 : i + 1]);
        }

        return sum / 2;
    }

    private static Vec[] Flat(Contour contour)
    {
        var points = new List<Vec>(contour.Edges.Count * 4);
        var at = contour.Start;
        points.Add(at);
        foreach (var edge in contour.Edges)
        {
            if (edge.Curve)
            {
                // The chords a curve needs grow with how far its controls stand off it.
                double off = ((edge.C1 * 2 - at - edge.C2).Length + (edge.C2 * 2 - edge.C1 - edge.To).Length) * 0.75;
                int n = Math.Clamp((int)Math.Ceiling(Math.Sqrt(off / 2)), 2, 24);
                for (int i = 1; i <= n; i++)
                {
                    points.Add(At(at, edge, (double)i / n));
                }
            }
            else
            {
                points.Add(edge.To);
            }

            at = edge.To;
        }

        if (points.Count > 1 && (points[^1] - points[0]).Length < 1e-6)
        {
            points.RemoveAt(points.Count - 1);
        }

        return [.. points];
    }

    internal static Vec At(Vec from, Edge edge, double t)
    {
        double u = 1 - t;
        return from * (u * u * u) + edge.C1 * (3 * u * u * t) + edge.C2 * (3 * u * t * t) + edge.To * (t * t * t);
    }

    /// <summary>Every point (x, y) taken to (<paramref name="a"/> x + <paramref name="c"/> y + <paramref name="e"/>, <paramref name="b"/> x + <paramref name="d"/> y + <paramref name="f"/>); a mirroring keeps the winding.</summary>
    public GlyphShape Transformed(double a, double b, double c, double d, double e, double f)
    {
        Vec To(Vec v) => new(a * v.X + c * v.Y + e, b * v.X + d * v.Y + f);
        return Mapped(To, a * d - b * c < 0);
    }

    public GlyphShape Moved(double dx, double dy) => dx == 0 && dy == 0 ? this : Transformed(1, 0, 0, 1, dx, dy);

    public GlyphShape Scaled(double sx, double sy) => Transformed(sx, 0, 0, sy, 0, 0);

    /// <summary>Leaned to the right by <paramref name="slope"/> units a unit of height, about the baseline.</summary>
    public GlyphShape Leaned(double slope) => slope == 0 ? this : Transformed(1, 0, slope, 1, 0, 0);

    /// <summary>Every point through <paramref name="to"/> (<paramref name="mirrored"/>: it turns the winding around).</summary>
    public GlyphShape Mapped(Func<Vec, Vec> to, bool mirrored = false)
    {
        var contours = new List<Contour>(_contours.Count);
        foreach (var contour in _contours)
        {
            var edges = new List<Edge>(contour.Edges.Count);
            foreach (var edge in contour.Edges)
            {
                edges.Add(edge.Curve ? Edge.Cubic(to(edge.C1), to(edge.C2), to(edge.To)) : Edge.Line(to(edge.To)));
            }

            var mapped = new Contour(to(contour.Start), edges);
            contours.Add(mirrored ? mapped.Reversed() : mapped);
        }

        return new GlyphShape(contours);
    }

    /// <summary>The shapes laid over each other.</summary>
    public static GlyphShape Of(params ReadOnlySpan<GlyphShape> shapes)
    {
        var contours = new List<Contour>();
        foreach (var shape in shapes)
        {
            contours.AddRange(shape._contours);
        }

        return contours.Count == 0 ? Empty : new GlyphShape(contours);
    }

    /// <summary>
    /// The outline moved out (or in, for a negative amount) by <paramref name="dx"/> across and <paramref name="dy"/> up:
    /// every stroke gains twice that, holes are kept, corners stay corners (each point moves along the middle of its
    /// corner, no farther than its neighbours leave room for, as font emboldening does).
    /// </summary>
    public GlyphShape Offset(double dx, double dy)
    {
        if (Math.Abs(dx) < 1e-6 && Math.Abs(dy) < 1e-6)
        {
            return this;
        }

        var contours = new List<Contour>(_contours.Count);
        foreach (var contour in _contours)
        {
            contours.Add(Offset(contour, dx, dy));
        }

        return new GlyphShape(contours);
    }

    private static Contour Offset(Contour contour, double dx, double dy)
    {
        // Every point and control in order, then each moved by its two neighbours' directions.
        var points = new List<Vec>(3 * contour.Edges.Count);
        foreach (var edge in contour.Edges)
        {
            if (edge.Curve)
            {
                points.Add(edge.C1);
                points.Add(edge.C2);
            }

            points.Add(edge.To);
        }

        int n = points.Count;
        var moved = new Vec[n];
        for (int i = 0; i < n; i++)
        {
            var at = points[i];
            int before = i, after = i;
            Vec into = default, away = default;
            for (int k = 1; k < n && into == default; k++)
            {
                before = (i - k + n) % n;
                into = (at - points[before]).Unit();
            }

            for (int k = 1; k < n && away == default; k++)
            {
                after = (i + k) % n;
                away = (points[after] - at).Unit();
            }

            double d = into.Dot(away) + 1;
            if (d <= 0.0625)
            {
                moved[i] = at;                                                       // a needle's tip: it stays
                continue;
            }

            // The ink lies on the right of the contour, so out is to the left.
            Vec shift = into.Left + away.Left;
            double turn = into.Cross(away), room = Math.Min((at - points[before]).Length, (points[after] - at).Length);
            double Along(double part, double strength)
            {
                double q = turn * strength;                                          // above 0: the corner closes in on itself this way
                return q <= room * d ? part * strength / d : part * room / turn;
            }

            moved[i] = new Vec(at.X + Along(shift.X, dx), at.Y + Along(shift.Y, dy));
        }

        var edges = new List<Edge>(contour.Edges.Count);
        int p = 0;
        foreach (var edge in contour.Edges)
        {
            if (edge.Curve)
            {
                edges.Add(Edge.Cubic(moved[p], moved[p + 1], moved[p + 2]));
                p += 3;
            }
            else
            {
                edges.Add(Edge.Line(moved[p++]));
            }
        }

        return new Contour(moved[n - 1], edges);
    }

    /// <summary>
    /// The shape's separate pieces, each an outer contour and the holes inside it, in the contours' order (a letter's body
    /// and its dots).
    /// </summary>
    public List<GlyphShape> Pieces()
    {
        int n = _contours.Count;
        if (n <= 1)
        {
            return n == 0 ? [] : [this];
        }

        // Contours that touch are one piece, and one standing in ink is of the piece whose ink it is: a hole in the contour
        // around it, a part laid over another. One standing in a hole (a dot in a closed bowl) is its own.
        var parent = new int[n];
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
        }

        int Root(int i)
        {
            while (parent[i] != i)
            {
                i = parent[i];
            }

            return i;
        }

        var boxes = new Extent[n];
        for (int i = 0; i < n; i++)
        {
            boxes[i] = BoxOf(Polygons[i]);
        }

        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                if (Root(i) != Root(j) && boxes[i].Grown(Joint).Overlaps(boxes[j]) && (Cross(Polygons[i], Polygons[j]) || Along(Polygons[i], Polygons[j]) || Along(Polygons[j], Polygons[i])))
                {
                    int a = Root(i), b = Root(j);
                    parent[Math.Max(a, b)] = Math.Min(a, b);
                }
            }
        }

        var areas = Array.ConvertAll(Polygons, AreaOf);
        for (int i = 0; i < n; i++)
        {
            var at = Polygons[i][0];
            var around = Enumerable.Range(0, n).Where(j => j != i && boxes[j].Grown(1).Overlaps(boxes[i]) && Inside(Polygons[j], at)).ToList();
            int winding = around.Sum(j => Math.Sign(areas[j]));
            if (winding != 0)
            {
                int a = Root(i), b = Root(around.Where(j => Math.Sign(areas[j]) == Math.Sign(winding)).MinBy(j => Math.Abs(areas[j])));
                parent[Math.Max(a, b)] = Math.Min(a, b);
            }
        }

        var pieces = new List<GlyphShape>();
        var place = new Dictionary<int, int>();
        for (int i = 0; i < n; i++)
        {
            int root = Root(i);
            if (!place.TryGetValue(root, out int at))
            {
                place[root] = at = pieces.Count;
                pieces.Add(new GlyphShape([]));
            }

            pieces[at]._contours.Add(_contours[i]);
        }

        return pieces;
    }

    // How near (in font units) two contours are to be drawn as one: some fonts lay a stroke's end against the next one's side.
    private const double Joint = 0.75;

    // Whether a corner of `a` is on the outline of `b`, or nearer it than `space`.
    private static bool Along(Vec[] a, Vec[] b, double space = Joint)
    {
        foreach (var at in a)
        {
            for (int j = 0; j < b.Length; j++)
            {
                Vec from = b[j], side = b[j + 1 == b.Length ? 0 : j + 1] - from, to = at - from;
                double length = side.X * side.X + side.Y * side.Y, share = length > 0 ? Math.Clamp((to.X * side.X + to.Y * side.Y) / length, 0, 1) : 0;
                if ((to - side * share).Length <= space)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static Extent BoxOf(Vec[] polygon)
    {
        var box = Extent.Empty;
        foreach (var v in polygon)
        {
            box = box.With(v.X, v.Y);
        }

        return box;
    }

    /// <summary>Whether the shape's ink is at least <paramref name="space"/> from the ink of <paramref name="other"/> everywhere.</summary>
    public bool Clears(GlyphShape other, double space)
    {
        if (IsEmpty || other.IsEmpty || !Bounds.Grown(space).Overlaps(other.Bounds))
        {
            return true;
        }

        foreach (var a in Polygons)
        {
            var box = BoxOf(a).Grown(space);
            if (other.Holds(a[0]))
            {
                return false;
            }

            foreach (var b in other.Polygons)
            {
                if (box.Overlaps(BoxOf(b)) && (Holds(b[0]) || Cross(a, b) || Along(a, b, space) || Along(b, a, space)))
                {
                    return false;
                }
            }
        }

        return true;
    }

    // Whether a point is in the ink (the nonzero rule).
    private bool Holds(Vec at)
    {
        int winding = 0;
        foreach (var polygon in Polygons)
        {
            for (int i = 0, j = polygon.Length - 1; i < polygon.Length; j = i++)
            {
                if (polygon[i].Y > at.Y != polygon[j].Y > at.Y
                    && at.X < (polygon[j].X - polygon[i].X) * (at.Y - polygon[i].Y) / (polygon[j].Y - polygon[i].Y) + polygon[i].X)
                {
                    winding += polygon[i].Y > polygon[j].Y ? 1 : -1;
                }
            }
        }

        return winding != 0;
    }

    private static bool Cross(Vec[] a, Vec[] b)
    {
        for (int i = 0; i < a.Length; i++)
        {
            Vec p = a[i], r = a[i + 1 == a.Length ? 0 : i + 1] - p;
            for (int j = 0; j < b.Length; j++)
            {
                Vec q = b[j], s = b[j + 1 == b.Length ? 0 : j + 1] - q;
                double cross = r.Cross(s);
                if (Math.Abs(cross) < 1e-12)
                {
                    continue;
                }

                double t = (q - p).Cross(s) / cross, u = (q - p).Cross(r) / cross;
                if (t is >= 0 and <= 1 && u is >= 0 and <= 1)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool Inside(Vec[] polygon, Vec at)
    {
        bool inside = false;
        for (int i = 0, j = polygon.Length - 1; i < polygon.Length; j = i++)
        {
            if (polygon[i].Y > at.Y != polygon[j].Y > at.Y
                && at.X < (polygon[j].X - polygon[i].X) * (at.Y - polygon[i].Y) / (polygon[j].Y - polygon[i].Y) + polygon[i].X)
            {
                inside = !inside;
            }
        }

        return inside;
    }

    /// <summary>
    /// Where the shape stands nearest <paramref name="x"/>: a point of its lowest ink (within a sixteenth of its height),
    /// looked for in steps of <paramref name="step"/> to both sides; well inside the foot it was found on.
    /// </summary>
    public Vec Foot(double x, double step)
    {
        var box = Bounds;
        double limit = box.MinY + box.Height / 16;
        double? Low(double at) => Reach(at - step / 2, at + step / 2) is { } reach && reach.Low <= limit ? reach.Low : null;
        if (Low(x) is { } here)
        {
            return new Vec(x, here);
        }

        for (int i = 1; i * step <= box.Width + step; i++)
        {
            foreach (int side in (ReadOnlySpan<int>)[1, -1])
            {
                double at = x + side * i * step;
                if (Low(at) is not { } low)
                {
                    continue;
                }

                // On to the middle of a narrow foot, a little way into a wide one.
                double end = at;
                while (Low(end + side * step) is { } next)
                {
                    end += side * step;
                    low = Math.Min(low, next);
                }

                at += side * Math.Min(Math.Abs(end - at) / 2, 6 * step);
                return new Vec(at, Low(at) ?? low);
            }
        }

        return new Vec(x, box.MinY);
    }

    /// <summary>The runs of ink along the line y = <paramref name="at"/> (or, <paramref name="down"/>, along x = <paramref name="at"/>), from low to high.</summary>
    public List<(double From, double To)> Runs(double at, bool down = false)
    {
        var crossings = new List<(double At, int Turn)>();
        foreach (var polygon in Polygons)
        {
            for (int i = 0; i < polygon.Length; i++)
            {
                Vec a = polygon[i], b = polygon[i + 1 == polygon.Length ? 0 : i + 1];
                double a0 = down ? a.X : a.Y, b0 = down ? b.X : b.Y;
                if (a0 <= at == b0 <= at)
                {
                    continue;
                }

                double a1 = down ? a.Y : a.X, b1 = down ? b.Y : b.X;
                crossings.Add((a1 + (b1 - a1) * (at - a0) / (b0 - a0), a0 <= at ? 1 : -1));
            }
        }

        CollectionsMarshal.AsSpan(crossings).Sort(static (x, y) => x.At.CompareTo(y.At));
        var runs = new List<(double From, double To)>();
        int winding = 0;
        double start = 0;
        foreach (var (x, turn) in crossings)
        {
            if (winding == 0)
            {
                start = x;
            }

            winding += turn;
            if (winding == 0 && x > start)
            {
                if (runs.Count > 0 && start - runs[^1].To < 1e-6)
                {
                    runs[^1] = (runs[^1].From, x);
                }
                else
                {
                    runs.Add((start, x));
                }
            }
        }

        return runs;
    }

    /// <summary>The lowest and highest ink between x = <paramref name="from"/> and x = <paramref name="to"/>, or null where there is none.</summary>
    public (double Low, double High)? Reach(double from, double to)
    {
        double low = double.PositiveInfinity, high = double.NegativeInfinity;
        void Add(double y)
        {
            (low, high) = (Math.Min(low, y), Math.Max(high, y));
        }

        foreach (var polygon in Polygons)
        {
            for (int i = 0; i < polygon.Length; i++)
            {
                Vec a = polygon[i], b = polygon[i + 1 == polygon.Length ? 0 : i + 1];
                if (a.X > b.X)
                {
                    (a, b) = (b, a);
                }

                if (b.X < from || a.X > to)
                {
                    continue;
                }

                double slope = b.X - a.X > 1e-9 ? (b.Y - a.Y) / (b.X - a.X) : 0;
                Add(a.X >= from ? a.Y : a.Y + slope * (from - a.X));
                Add(b.X <= to ? b.Y : a.Y + slope * (to - a.X));
            }
        }

        return high >= low ? (low, high) : null;
    }

    /// <summary>The part of the shape's ink on the kept side of a level line, by its polygons (a serif's foot cut away): y at or above <paramref name="level"/>, or at or below it.</summary>
    public GlyphShape Cut(double level, bool above)
    {
        var contours = new List<Contour>();
        foreach (var polygon in Polygons)
        {
            var kept = new List<Vec>();
            for (int i = 0; i < polygon.Length; i++)
            {
                Vec a = polygon[i], b = polygon[i + 1 == polygon.Length ? 0 : i + 1];
                bool ka = above ? a.Y >= level : a.Y <= level, kb = above ? b.Y >= level : b.Y <= level;
                if (ka)
                {
                    kept.Add(a);
                }

                if (ka != kb)
                {
                    kept.Add(new Vec(a.X + (b.X - a.X) * (level - a.Y) / (b.Y - a.Y), level));
                }
            }

            if (kept.Count > 2)
            {
                var edges = new List<Edge>(kept.Count);
                for (int i = 1; i < kept.Count; i++)
                {
                    edges.Add(Edge.Line(kept[i]));
                }

                edges.Add(Edge.Line(kept[0]));
                contours.Add(new Contour(kept[0], edges));
            }
        }

        return new GlyphShape(contours);
    }

    /// <summary>An ellipse around <paramref name="centre"/>.</summary>
    public static GlyphShape Ellipse(Vec centre, double rx, double ry)
    {
        const double K = 0.5522847498307936;
        Vec P(double x, double y) => new(centre.X + x * rx, centre.Y + y * ry);
        return new GlyphShape(
        [
            new Contour(P(-1, 0),
            [
                Edge.Cubic(P(-1, K), P(-K, 1), P(0, 1)), Edge.Cubic(P(K, 1), P(1, K), P(1, 0)),
                Edge.Cubic(P(1, -K), P(K, -1), P(0, -1)), Edge.Cubic(P(-K, -1), P(-1, -K), P(-1, 0)),
            ]),
        ]);
    }

    /// <summary>A closed polygon through <paramref name="points"/>, wound as every shape here.</summary>
    public static GlyphShape Polygon(params ReadOnlySpan<Vec> points)
    {
        var edges = new List<Edge>(points.Length);
        for (int i = 1; i < points.Length; i++)
        {
            edges.Add(Edge.Line(points[i]));
        }

        edges.Add(Edge.Line(points[0]));
        return new GlyphShape([new Contour(points[0], edges)]).Wound();
    }

    /// <summary>The area inside the closed <paramref name="path"/>, wound as every shape here.</summary>
    public static GlyphShape Filled(PenPath path)
    {
        var edges = new List<Edge>(path.Edges);
        var at = edges.Count == 0 ? path.Start : edges[^1].To;
        if ((at - path.Start).Length > 1e-6)
        {
            edges.Add(Edge.Line(path.Start));
        }

        return edges.Count == 0 ? Empty : new GlyphShape([new Contour(path.Start, edges)]).Wound();
    }
}

/// <summary>A pen's path: where it starts, its steps, and whether it closes on its start.</summary>
internal sealed record PenPath(Vec Start, List<Edge> Edges, bool Closed)
{
    public Vec End => Edges.Count == 0 ? Start : Edges[^1].To;

    public PenPath Mapped(Func<Vec, Vec> to)
    {
        var edges = new List<Edge>(Edges.Count);
        foreach (var edge in Edges)
        {
            edges.Add(edge.Curve ? Edge.Cubic(to(edge.C1), to(edge.C2), to(edge.To)) : Edge.Line(to(edge.To)));
        }

        return new PenPath(to(Start), edges, Closed);
    }

    public PenPath Reversed()
    {
        var back = new Contour(Start, Edges).Reversed();
        return new PenPath(back.Start, back.Edges, Closed);
    }
}

/// <summary>How a stroke's end is shaped.</summary>
internal enum StrokeEnd
{
    /// <summary>Half a pen past the end, cut level (a rising stroke) or upright (a level one); a curve's end cut square to it, at the end.</summary>
    Flat,

    /// <summary>A half circle.</summary>
    Round,

    /// <summary>Cut square to the stroke at its end.</summary>
    Butt,

    /// <summary>Cut upright at its end (where the next glyph's stroke goes on).</summary>
    Upright,
}

/// <summary>
/// Draws a path with a pen as one outline: both sides of the path offset by half the pen, corners joined (round, or
/// pointed and cut level where the point would pass the path's own reach), and its ends shaped. A pen whose upright and
/// level strokes differ in width is an ellipse: the path is drawn in a space where the pen is round.
/// </summary>
internal static class PenStroke
{
    // How sharp a point a flat pen draws, in half pens from the corner: the tops of A and W, not a needle where two strokes part.
    private const double MiterLimit = 4;

    /// <summary>The ink of <paramref name="path"/> drawn with a pen <paramref name="stem"/> wide across and <paramref name="bar"/> up.</summary>
    public static GlyphShape Draw(PenPath path, double stem, double bar, StrokeEnd start, StrokeEnd end, bool roundJoins)
    {
        if (!(stem > 0) || !(bar > 0))
        {
            return GlyphShape.Empty;
        }

        double squeeze = stem / bar, r = stem / 2;
        path = Clean(squeeze == 1 ? path : path.Mapped(v => new Vec(v.X, v.Y * squeeze)));
        if (path.Edges.Count == 0)
        {
            // A path of no length: the pen's own print.
            return start == StrokeEnd.Round ? GlyphShape.Ellipse(new Vec(path.Start.X, path.Start.Y / squeeze), r, bar / 2)
                : Square(new Vec(path.Start.X, path.Start.Y / squeeze), stem, bar);
        }

        var reach = Reach(path, r);
        List<Contour> contours;
        if (path.Closed)
        {
            var back = path.Reversed();
            contours = [Side(path, r, roundJoins, reach, closed: true), Side(back, r, roundJoins, reach, closed: true)];

            // The side that holds the other is the outer one; both run so that the ink is on their right.
            double a = Math.Abs(new GlyphShape([contours[0]]).Area), b = Math.Abs(new GlyphShape([contours[1]]).Area);
            int outer = a >= b ? 0 : 1;
            for (int i = 0; i < 2; i++)
            {
                double area = new GlyphShape([contours[i]]).Area;
                contours[i] = i == outer == area < 0 ? contours[i] : contours[i].Reversed();
            }
        }
        else
        {
            var edges = new List<Edge>();
            var forward = Sided(path, r, roundJoins, reach);
            var backward = Sided(path.Reversed(), r, roundJoins, reach);
            var from = forward.Start;
            edges.AddRange(forward.Edges);
            Cap(edges, path.End, LastDirection(path), r, end, path.Edges[^1].Curve, backward.Start);
            edges.AddRange(backward.Edges);
            var firstEdge = path.Edges[0];
            Cap(edges, path.Start, FirstDirection(path) * -1, r, start, firstEdge.Curve, from);
            contours = [new Contour(from, edges)];
            if (new GlyphShape(contours).Area > 0)
            {
                contours[0] = contours[0].Reversed();
            }
        }

        var shape = new GlyphShape(contours);
        return squeeze == 1 ? shape : shape.Mapped(v => new Vec(v.X, v.Y / squeeze));
    }

    private static GlyphShape Square(Vec centre, double width, double height) => GlyphShape.Polygon(
        new Vec(centre.X - width / 2, centre.Y - height / 2), new Vec(centre.X - width / 2, centre.Y + height / 2),
        new Vec(centre.X + width / 2, centre.Y + height / 2), new Vec(centre.X + width / 2, centre.Y - height / 2));

    // The path without steps of no length, and closed by a line where it says it closes.
    private static PenPath Clean(PenPath path)
    {
        var edges = new List<Edge>(path.Edges.Count + 1);
        var at = path.Start;
        foreach (var edge in path.Edges)
        {
            if ((edge.To - at).Length > 1e-6 || (edge.Curve && ((edge.C1 - at).Length > 1e-6 || (edge.C2 - at).Length > 1e-6)))
            {
                edges.Add(edge);
                at = edge.To;
            }
        }

        if (path.Closed && (at - path.Start).Length > 1e-6)
        {
            edges.Add(Edge.Line(path.Start));
        }

        return path with { Edges = edges };
    }

    // How far the drawn path's ink should reach: its points' box and half a pen.
    private static Extent Reach(PenPath path, double r)
    {
        var box = Extent.Empty.With(path.Start.X, path.Start.Y);
        var at = path.Start;
        foreach (var edge in path.Edges)
        {
            if (edge.Curve)
            {
                for (int i = 1; i < 8; i++)
                {
                    var v = GlyphShape.At(at, edge, i / 8.0);
                    box = box.With(v.X, v.Y);
                }
            }

            box = box.With(edge.To.X, edge.To.Y);
            at = edge.To;
        }

        return box.Grown(r);
    }

    private static Vec StartDirection(Vec from, Edge edge)
    {
        if (!edge.Curve)
        {
            return (edge.To - from).Unit();
        }

        var d = (edge.C1 - from).Unit();
        d = d == default ? (edge.C2 - from).Unit() : d;
        return d == default ? (edge.To - from).Unit() : d;
    }

    private static Vec EndDirection(Vec from, Edge edge)
    {
        if (!edge.Curve)
        {
            return (edge.To - from).Unit();
        }

        var d = (edge.To - edge.C2).Unit();
        d = d == default ? (edge.To - edge.C1).Unit() : d;
        return d == default ? (edge.To - from).Unit() : d;
    }

    private static Vec FirstDirection(PenPath path) => StartDirection(path.Start, path.Edges[0]);

    private static Vec LastDirection(PenPath path) => EndDirection(path.Edges.Count == 1 ? path.Start : path.Edges[^2].To, path.Edges[^1]);

    private static Contour Side(PenPath path, double r, bool round, Extent reach, bool closed)
    {
        var (start, edges) = Sided(path, r, round, reach);
        if (closed)
        {
            var into = LastDirection(path);
            var away = FirstDirection(path);
            Join(edges, start, path.Start, into, away, r, round, reach, start, Room(path.Start, path.Edges[0]));
            start = edges[^1].To;                                                    // where the sides cross, inside a corner: the first step's own line
        }

        return new Contour(start, edges);
    }

    // The left side of an open path: each step moved out by r, joined at the corners.
    private static (Vec Start, List<Edge> Edges) Sided(PenPath path, double r, bool round, Extent reach)
    {
        var edges = new List<Edge>(2 * path.Edges.Count);
        var at = path.Start;
        var start = at + FirstDirection(path).Left * r;
        Vec into = default;
        for (int i = 0; i < path.Edges.Count; i++)
        {
            var edge = path.Edges[i];
            var away = StartDirection(at, edge);
            if (i > 0)
            {
                Join(edges, start, at, into, away, r, round, reach, at + away.Left * r, Room(at, edge));
            }

            if (edge.Curve)
            {
                Curve(edges, at, edge, r, 0);
            }
            else
            {
                edges.Add(Edge.Line(edge.To + away.Left * r));
            }

            into = EndDirection(at, edge);
            at = edge.To;
        }

        return (start, edges);
    }

    // A curve moved out by r: cut until each part turns little, each part the curve whose controls stand off its ends as
    // much longer or shorter as the ends' distance grew.
    private static void Curve(List<Edge> into, Vec from, Edge edge, double r, int depth)
    {
        Vec d0 = StartDirection(from, edge), d1 = EndDirection(from, edge);
        var middle = GlyphShape.At(from, edge, 0.5);
        var chord = (edge.To - from).Unit();
        double turn = Math.Max(Angle(d0, d1), Math.Max(Angle(d0, chord), Angle(chord, d1)));
        if (turn > 0.45 && depth < 5)
        {
            Vec a = (from + edge.C1) * 0.5, b = (edge.C1 + edge.C2) * 0.5, c = (edge.C2 + edge.To) * 0.5;
            Vec ab = (a + b) * 0.5, bc = (b + c) * 0.5;
            Curve(into, from, Edge.Cubic(a, ab, middle), r, depth + 1);
            Curve(into, middle, Edge.Cubic(bc, c, edge.To), r, depth + 1);
            return;
        }

        Vec p0 = from + d0.Left * r, p1 = edge.To + d1.Left * r;
        double length = (edge.To - from).Length, moved = (p1 - p0).Dot(chord);
        double scale = length > 1e-9 ? Math.Max(0, moved / length) : 0;
        into.Add(Edge.Cubic(p0 + (edge.C1 - from) * scale, p1 + (edge.C2 - edge.To) * scale, p1));
    }

    private static double Angle(Vec a, Vec b) => Math.Abs(PortableMath.Atan2(a.Cross(b), a.Dot(b)));

    // How far a corner may reach along a step: a line's length, none along a curve.
    private static double Room(Vec from, Edge edge) => edge.Curve ? 0 : (edge.To - from).Length;

    // The left side's corner at `at`, from the end of the step before to `to`, the start of the next (which a corner inside
    // may pass, `room` along it).
    private static void Join(List<Edge> edges, Vec start, Vec at, Vec into, Vec away, double r, bool round, Extent reach, Vec to, double room)
    {
        double turn = into.Cross(away), straight = into.Dot(away);
        if (Math.Abs(turn) < 0.05 && straight > 0)
        {
            edges.Add(Edge.Line(to));                                                // hardly a corner
            return;
        }

        Vec from = at + into.Left * r;
        if (turn > 0)
        {
            // The inside of the corner: where the two sides cross, when both steps are long enough to reach there.
            double back = r * turn / (1 + straight);
            if (!edges[^1].Curve && straight > -0.95 && back < 0.98 * Math.Min(room, (from - (edges.Count > 1 ? edges[^2].To : start)).Dot(into)))
            {
                edges[^1] = Edge.Line(from - into * back);
                return;
            }

            edges.Add(Edge.Line(at));
            edges.Add(Edge.Line(to));
            return;
        }

        if (round || straight < -0.999)
        {
            Arc(edges, at, into.Left, away.Left, r, clockwise: true);
            return;
        }

        double limit = Math.Sqrt(2 / (1 + straight));                               // how far the point stands off, in half pens
        double along = r * -turn / (1 + straight);
        var tip = from + into * along;
        if (limit > MiterLimit && reach.With(tip.X, tip.Y) == reach)
        {
            edges.Add(Edge.Line(to));                                                // too sharp a point: cut across
            return;
        }

        // The point, cut level (or upright) where it would pass how far the path's own ink reaches.
        double cutY = tip.Y > reach.MaxY + 1e-6 ? reach.MaxY : tip.Y < reach.MinY - 1e-6 ? reach.MinY : double.NaN;
        double cutX = tip.X > reach.MaxX + 1e-6 ? reach.MaxX : tip.X < reach.MinX - 1e-6 ? reach.MinX : double.NaN;
        if (!double.IsNaN(cutY) && Math.Abs(into.Y) > 1e-6 && Math.Abs(away.Y) > 1e-6)
        {
            edges.Add(Edge.Line(from + into * ((cutY - from.Y) / into.Y)));
            edges.Add(Edge.Line(to + away * ((cutY - to.Y) / away.Y)));
        }
        else if (!double.IsNaN(cutX) && Math.Abs(into.X) > 1e-6 && Math.Abs(away.X) > 1e-6)
        {
            edges.Add(Edge.Line(from + into * ((cutX - from.X) / into.X)));
            edges.Add(Edge.Line(to + away * ((cutX - to.X) / away.X)));
        }
        else
        {
            edges.Add(Edge.Line(tip));
        }

        edges.Add(Edge.Line(to));
    }

    // An arc of radius r around `at` from direction a to direction b, in parts of at most a quarter.
    private static void Arc(List<Edge> edges, Vec at, Vec a, Vec b, double r, bool clockwise)
    {
        double from = PortableMath.Atan2(a.Y, a.X), sweep = PortableMath.Atan2(a.Cross(b), a.Dot(b));
        if (clockwise && sweep > 0)
        {
            sweep -= 2 * Math.PI;
        }

        int parts = Math.Max(1, (int)Math.Ceiling(Math.Abs(sweep) / (Math.PI / 2) - 1e-9));
        double step = sweep / parts, handle = 4.0 / 3 * PortableMath.Tan(step / 4) * r;
        var p = a;
        for (int i = 1; i <= parts; i++)
        {
            double angle = from + step * i;
            var q = i == parts ? b : new Vec(PortableMath.Cos(angle), PortableMath.Sin(angle));
            edges.Add(Edge.Cubic(at + p * r + p.Left * handle, at + q * r - q.Left * handle, at + q * r));
            p = q;
        }
    }

    // The end of a stroke going `d` at `at`: from its left side to its right (`to`).
    private static void Cap(List<Edge> edges, Vec at, Vec d, double r, StrokeEnd kind, bool curved, Vec to)
    {
        Vec left = at + d.Left * r, right = at - d.Left * r;
        switch (kind)
        {
            case StrokeEnd.Round:
                Arc(edges, at, d.Left, d.Left * -1, r, clockwise: true);
                break;
            case StrokeEnd.Upright when Math.Abs(d.X) > 0.2:
            {
                // Both sides carried on (or cut back) to the upright line through the end.
                edges.Add(Edge.Line(left + d * ((at.X - left.X) / d.X)));
                edges.Add(Edge.Line(right + d * ((at.X - right.X) / d.X)));
                break;
            }

            case StrokeEnd.Flat when !curved:
                if (Math.Abs(d.Y) >= 0.35 * Math.Abs(d.X))
                {
                    double y = at.Y + Math.Sign(d.Y) * r;
                    edges.Add(Edge.Line(left + d * ((y - left.Y) / d.Y)));
                    edges.Add(Edge.Line(right + d * ((y - right.Y) / d.Y)));
                }
                else
                {
                    double x = at.X + Math.Sign(d.X) * r;
                    edges.Add(Edge.Line(left + d * ((x - left.X) / d.X)));
                    edges.Add(Edge.Line(right + d * ((x - right.X) / d.X)));
                }

                break;
            default:
                break;
        }

        edges.Add(Edge.Line(to));
    }
}
