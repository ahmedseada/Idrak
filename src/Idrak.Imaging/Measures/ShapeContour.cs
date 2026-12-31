// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>What an outline is, by its points alone.</summary>
internal enum ContourForm : byte
{
    /// <summary>None of the others.</summary>
    Other,

    /// <summary>A straight line, or a rectangle so thin that it is one.</summary>
    Straight,

    /// <summary>A rectangle whose sides run level and upright, with square or round corners.</summary>
    Box,

    /// <summary>An ellipse whose axes run level and upright (a circle when they are equal).</summary>
    Ellipse,

    /// <summary>Straight sides, closed, that are no such rectangle.</summary>
    Polygon,
}

/// <summary>
/// An outline of a drawing as points (its curves cut into short sides), with its form told from the points: a straight line,
/// a rectangle with square or round corners, an ellipse, a polygon, or none of them. A drawing says a circle as four curves
/// or as many short sides, and a rectangle as four sides or eight: the points are the same.
/// </summary>
internal sealed class ShapeContour
{
    // The sides a curve is cut into.
    private const int CurveSides = 8;

    // How far a point may lie from the form's edge: a share of the form's smaller radius or side.
    private const float Stray = 0.035f;

    // The most corners a polygon has: an outline of more is a drawing.
    private const int MostCorners = 24;

    private ShapeContour(float[] points, bool closed, bool curved)
    {
        (Points, Closed) = (points, closed);
        (Left, Top, Right, Bottom) = (points[0], points[1], points[0], points[1]);
        for (int i = 2; i < points.Length; i += 2)
        {
            (Left, Right, Top, Bottom) = (Math.Min(Left, points[i]), Math.Max(Right, points[i]), Math.Min(Top, points[i + 1]), Math.Max(Bottom, points[i + 1]));
        }

        Tell(curved);
    }

    /// <summary>The points, x then y.</summary>
    public float[] Points { get; }

    /// <summary>Whether its end is its start.</summary>
    public bool Closed { get; }

    public float Left { get; }

    public float Top { get; }

    public float Right { get; }

    public float Bottom { get; }

    public float Width => Right - Left;

    public float Height => Bottom - Top;

    public ContourForm Form { get; private set; }

    /// <summary>A box's corners' radius.</summary>
    public float Radius { get; private set; }

    /// <summary>The corners of an outline of straight sides.</summary>
    public int Corners { get; private set; }

    /// <summary>For a straight one: its ends and how wide it is (0 for a line of no width of its own).</summary>
    public (float X0, float Y0, float X1, float Y1, float Width) Straight { get; private set; }

    /// <summary>The area inside it.</summary>
    public float Area
    {
        get
        {
            double sum = 0;
            var p = Points;
            for (int i = 0, j = p.Length - 2; i < p.Length; j = i, i += 2)
            {
                sum += (double)p[j] * p[i + 1] - (double)p[i] * p[j + 1];
            }

            return (float)Math.Abs(sum / 2);
        }
    }

    /// <summary>The length of the way along it.</summary>
    public float Length
    {
        get
        {
            double sum = 0;
            var p = Points;
            for (int i = 2; i < p.Length; i += 2)
            {
                sum += Math.Sqrt(Square(p[i] - p[i - 2]) + Square(p[i + 1] - p[i - 1]));
            }

            return (float)(Closed && p.Length > 2 ? sum + Math.Sqrt(Square(p[0] - p[^2]) + Square(p[1] - p[^1])) : sum);
        }
    }

    /// <summary>The outlines of <paramref name="path"/>; every one of a filled path counts as closed.</summary>
    public static List<ShapeContour> Of(DocumentPath path, bool filled)
    {
        var contours = new List<ShapeContour>(1);
        var points = new List<float>(16);
        bool curved = false;
        var p = path.Points.Span;
        int at = 0;

        void End(bool closed)
        {
            // The last point is the first one again: the outline is closed there.
            if (points.Count >= 6 && points[^2] == points[0] && points[^1] == points[1])
            {
                points.RemoveRange(points.Count - 2, 2);
                closed = true;
            }

            if (points.Count >= 4)
            {
                contours.Add(new ShapeContour([.. points], closed || filled, curved));
            }

            points.Clear();
            curved = false;
        }

        float startX = 0, startY = 0;
        foreach (var verb in path.Verbs.Span)
        {
            switch (verb)
            {
                case OutlineVerb.Move:
                    End(false);
                    (startX, startY) = (p[at], p[at + 1]);
                    Point(startX, startY);
                    at += 2;
                    break;
                case OutlineVerb.Line:
                    Open();
                    Point(p[at], p[at + 1]);
                    at += 2;
                    break;
                case OutlineVerb.Quadratic:
                    Open();
                    Curve(points[^2], points[^1], p[at], p[at + 1], p[at], p[at + 1], p[at + 2], p[at + 3], quadratic: true);
                    at += 4;
                    break;
                case OutlineVerb.Cubic:
                    Open();
                    Curve(points[^2], points[^1], p[at], p[at + 1], p[at + 2], p[at + 3], p[at + 4], p[at + 5], quadratic: false);
                    at += 6;
                    break;
                default:
                    End(true);
                    break;
            }
        }

        End(false);
        return contours;

        // After a closed outline, the next goes on from where it started.
        void Open()
        {
            if (points.Count == 0)
            {
                Point(startX, startY);
            }
        }

        void Point(float x, float y)
        {
            if (points.Count < 2 || points[^2] != x || points[^1] != y)
            {
                points.Add(x);
                points.Add(y);
            }
        }

        void Curve(float x0, float y0, float x1, float y1, float x2, float y2, float x3, float y3, bool quadratic)
        {
            curved = true;
            for (int s = 1; s <= CurveSides; s++)
            {
                float t = (float)s / CurveSides, u = 1 - t;
                if (quadratic)
                {
                    Point(u * u * x0 + 2 * u * t * x1 + t * t * x3, u * u * y0 + 2 * u * t * y1 + t * t * y3);
                }
                else
                {
                    Point(u * u * u * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t * t * t * x3, u * u * u * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y3);
                }
            }
        }
    }

    private void Tell(bool curved)
    {
        var p = Points;
        int n = p.Length / 2;
        if (n == 2)
        {
            Form = ContourForm.Straight;
            Straight = (p[0], p[1], p[2], p[3], 0);
            return;
        }

        var corners = CornersOf(p, Closed);
        Corners = corners.Count / 2;
        if (!curved && corners.Count == 4)
        {
            Form = ContourForm.Straight;
            Straight = (corners[0], corners[1], corners[2], corners[3], 0);
            return;
        }

        float w = Width, h = Height, small = Math.Min(w, h);
        if (Closed && corners.Count == 8)
        {
            // Four corners: a rectangle, turned or not, by its sides' lengths and right angles.
            float ax = corners[2] - corners[0], ay = corners[3] - corners[1], bx = corners[4] - corners[2], by = corners[5] - corners[3];
            float cx = corners[6] - corners[4], cy = corners[7] - corners[5];
            float a = MathF.Sqrt(ax * ax + ay * ay), b = MathF.Sqrt(bx * bx + by * by), near = 0.05f * Math.Min(a, b) + 1e-3f * Math.Max(a, b) + 0.02f;
            if (Math.Abs(ax + cx) <= near && Math.Abs(ay + cy) <= near && Math.Abs(ax * bx + ay * by) <= 0.05f * a * b)
            {
                bool level = Math.Min(Math.Abs(ax), Math.Abs(ay)) <= near && Math.Min(Math.Abs(bx), Math.Abs(by)) <= near;
                Straight = a >= b
                    ? (corners[0] + bx / 2, corners[1] + by / 2, corners[2] + bx / 2, corners[3] + by / 2, b)
                    : (corners[2] - ax / 2, corners[3] - ay / 2, corners[4] - ax / 2, corners[5] - ay / 2, a);
                Form = level ? ContourForm.Box : ContourForm.Polygon;
                return;
            }
        }

        if (!(small > 0))
        {
            Form = ContourForm.Straight;
            Straight = (Left, Top, Right, Bottom, 0);
            return;
        }

        if (Closed && n >= 8 && IsEllipse())
        {
            Form = ContourForm.Ellipse;
        }
        else if (Closed && n >= 8 && IsRounded())
        {
            Form = ContourForm.Box;
        }
        else if (Closed && !curved && Corners is >= 3 and <= MostCorners)
        {
            Form = ContourForm.Polygon;
        }
    }

    private bool IsEllipse()
    {
        float cx = (Left + Right) / 2, cy = (Top + Bottom) / 2, rx = Width / 2, ry = Height / 2;
        for (int i = 0; i < Points.Length; i += 2)
        {
            float x = (Points[i] - cx) / rx, y = (Points[i + 1] - cy) / ry;
            if (Math.Abs(MathF.Sqrt(x * x + y * y) - 1) > Stray)
            {
                return false;
            }
        }

        // The points go all round: none of the four quarters is without one.
        return Quarters(cx, cy) == 15;
    }

    private int Quarters(float cx, float cy)
    {
        int seen = 0;
        for (int i = 0; i < Points.Length; i += 2)
        {
            seen |= 1 << ((Points[i] > cx ? 1 : 0) + (Points[i + 1] > cy ? 2 : 0));
        }

        return seen;
    }

    // A rectangle with round corners: every point on a side, or on the quarter circle at a corner.
    private bool IsRounded()
    {
        float near = Stray * Math.Min(Width, Height), radius = 0;
        foreach (bool across in (ReadOnlySpan<bool>)[true, false])
        {
            float first = float.MaxValue;
            for (int i = 0; i < Points.Length; i += 2)
            {
                if (across ? Points[i + 1] <= Top + 0.2f * near : Points[i] <= Left + 0.2f * near)
                {
                    first = Math.Min(first, across ? Points[i] - Left : Points[i + 1] - Top);
                }
            }

            radius = Math.Max(radius, first == float.MaxValue ? 0 : first);
        }

        if (radius > 0.51f * Math.Min(Width, Height))
        {
            return false;
        }

        for (int i = 0; i < Points.Length; i += 2)
        {
            float x = Math.Min(Points[i] - Left, Right - Points[i]), y = Math.Min(Points[i + 1] - Top, Bottom - Points[i + 1]);
            float off = x < radius && y < radius ? Math.Abs(MathF.Sqrt(Square(radius - x) + Square(radius - y)) - radius) : Math.Min(x, y);
            if (off > near)
            {
                return false;
            }
        }

        Radius = radius;
        return true;
    }

    // The points where the outline turns, those on a straight side left out.
    private static List<float> CornersOf(float[] p, bool closed)
    {
        int n = p.Length / 2;
        var corners = new List<float>(8);
        for (int i = 0; i < n; i++)
        {
            if (!closed && (i == 0 || i == n - 1))
            {
                corners.Add(p[2 * i]);
                corners.Add(p[2 * i + 1]);
                continue;
            }

            int a = (i + n - 1) % n, b = (i + 1) % n;
            float ax = p[2 * i] - p[2 * a], ay = p[2 * i + 1] - p[2 * a + 1], bx = p[2 * b] - p[2 * i], by = p[2 * b + 1] - p[2 * i + 1];
            float across = ax * by - ay * bx, along = ax * bx + ay * by;
            if (along <= 0 || Math.Abs(across) > 0.02f * along)
            {
                corners.Add(p[2 * i]);
                corners.Add(p[2 * i + 1]);
            }
        }

        return corners;
    }

    private static float Square(float x) => x * x;
}
