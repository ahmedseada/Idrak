// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;

namespace Idrak.Imaging.Measures;

/// <summary>A page being looked at: its pixels, the settings, and how it lies (its lines' lean), so that places are told on the page laid straight.</summary>
internal sealed class ShapeView(ShapeGround ground, ShapeSettings settings)
{
    public ShapeGround Ground { get; } = ground;

    public ShapeSettings Settings { get; } = settings;

    public int Width { get; } = ground.Width;

    public int Height { get; } = ground.Height;

    /// <summary>How far the page is turned: the tangent, clockwise.</summary>
    public float Lean { get; set; }

    /// <summary>Where a place of the page is once the page lies straight: turned back about its middle.</summary>
    public (float X, float Y) Upright(float x, float y)
    {
        if (Lean == 0)
        {
            return (x, y);
        }

        float cos = 1 / MathF.Sqrt(1 + Lean * Lean), sin = Lean * cos, dx = x - Width / 2f, dy = y - Height / 2f;
        return (Width / 2f + dx * cos + dy * sin, Height / 2f - dx * sin + dy * cos);
    }
}

/// <summary>
/// The ink of a page, or of one kind of it (its coloured ink, its black ink), as connected parts, with which of them have
/// been told already, and the rings and round-cornered frames among them, found by the outer edge of their ink.
/// </summary>
internal sealed class ShapeInk
{
    // Ink: darker than this on the whitened page.
    private const int Dark = 178;

    // Coloured ink: darker than this, its channels this far apart. Black ink between coloured pixels no further apart than
    // this counts to the coloured too: a stamp's line goes on under a letter.
    private const int Shaded = 214, Coloured = 40, Under = 7;

    // A ring's or a frame's outer edge follows its form to within this share of its smaller radius (or these pixels), at
    // this share of its points.
    private const float EdgeStray = 0.035f, EdgePixels = 1.8f, EdgeShare = 0.92f;

    private readonly ShapeView _view;
    private readonly ShapeGround _ground;
    private readonly ShapeSettings _settings;
    private readonly int _width, _height;
    private readonly InkParts _parts;
    private readonly int[] _firstOfRow;

    private ShapeInk(ShapeView view, ReadOnlySpan<byte> grey)
    {
        (_view, _ground, _settings, _width, _height) = (view, view.Ground, view.Settings, view.Width, view.Height);
        _parts = InkParts.Find(grey, _width, _height, Dark);
        Boxes = _parts.Parts.ToArray();
        Used = new bool[Boxes.Length];
        _firstOfRow = new int[_height + 1];
        var runs = _parts.Runs;
        for (int i = 0, row = 0; row <= _height; row++)
        {
            while (i < runs.Length && runs[i].Row < row)
            {
                i++;
            }

            _firstOfRow[row] = i;
        }
    }

    /// <summary>The parts, with the letters' height and the words.</summary>
    public InkParts Parts => _parts;

    /// <summary>The parts' boxes.</summary>
    public InkParts.Part[] Boxes { get; }

    /// <summary>The parts told already.</summary>
    public bool[] Used { get; }

    /// <summary>Whether a part is one of a row of letters: others about as tall stand beside it, on its left and its right or two on one side.</summary>
    public bool InRow(int index)
    {
        ref readonly var part = ref Boxes[index];
        int beside = 0;
        for (int i = 0; i < Boxes.Length && beside < 2; i++)
        {
            ref readonly var other = ref Boxes[i];
            int gap = Math.Max(other.Left - part.End, part.Left - other.End), shared = Math.Min(part.Bottom, other.Bottom) - Math.Max(part.Top, other.Top);
            beside += i != index && 2 * other.Height >= part.Height && other.Height <= 2 * part.Height && gap >= -part.Width / 4 && gap <= 0.9f * part.Height && 2 * shared >= Math.Min(part.Height, other.Height) ? 1 : 0;
        }

        return beside >= 2;
    }

    /// <summary>All the ink of a page.</summary>
    public static ShapeInk All(ShapeView view) => new(view, view.Ground.Grey);

    /// <summary>This ink without the parts told already.</summary>
    public ShapeInk Rest() => Changed(_view, _ground.Grey, grey =>
    {
        foreach (ref readonly var run in _parts.Runs)
        {
            if (Used[run.Part])
            {
                grey.AsSpan(run.Row * _width + run.First, run.End - run.First).Fill(255);
            }
        }
    });

    // The ink of a changed copy of a page's tones.
    private static ShapeInk Changed(ShapeView view, ReadOnlySpan<byte> grey, Action<byte[]> change)
    {
        var copy = ArrayPool<byte>.Shared.Rent(grey.Length);
        try
        {
            grey.CopyTo(copy);
            change(copy);
            return new ShapeInk(view, copy.AsSpan(0, grey.Length));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(copy);
        }
    }

    /// <summary>The coloured ink of a page and its black ink, each alone (all of it on a grey page), without the ink of its <paramref name="lines"/>.</summary>
    public static ShapeInk[] ByColour(ShapeView view, List<ShapeRidges.Ridge> lines)
    {
        var ground = view.Ground;
        if (!ground.HasColour)
        {
            return [Changed(view, ground.Grey, grey => Without(view, lines, grey))];
        }

        var kinds = ArrayPool<byte>.Shared.Rent(ground.Size);                    // 0 paper, 1 black ink, 2 coloured, 3 black between coloured
        try
        {
            if (Kinds(ground, kinds) < 32)
            {
                return [Changed(view, ground.Grey, grey => Without(view, lines, grey))];
            }

            Bridge(kinds, view.Width, view.Height);
            return
            [
                Changed(view, ground.Grey, grey =>
                {
                    // Pale coloured ink counts whole: it is ink by its colour, not by its tone.
                    for (int i = 0; i < view.Ground.Size; i++)
                    {
                        grey[i] = kinds[i] >= 2 ? Math.Min(grey[i], (byte)(Dark - 1)) : (byte)255;
                    }

                    Without(view, lines, grey);
                }),
                Changed(view, ground.Grey, grey =>
                {
                    for (int i = 0; i < view.Ground.Size; i++)
                    {
                        grey[i] = kinds[i] is 1 or 3 ? grey[i] : (byte)255;
                    }

                    Without(view, lines, grey);
                }),
            ];
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(kinds);
        }
    }

    // What ink each pixel is of; gives how many are coloured.
    private static long Kinds(ShapeGround ground, byte[] kinds)
    {
        ReadOnlySpan<byte> grey = ground.Grey, red = ground.Plane(0), green = ground.Plane(1), blue = ground.Plane(2);
        long coloured = 0;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            Vector<byte> shaded = new(Shaded), far = new(Coloured - 1), dark = new(Dark), one = new(1), two = new(2);
            for (; i <= grey.Length - Vector<byte>.Count; i += Vector<byte>.Count)
            {
                Vector<byte> g = new(grey[i..]), r = new(red[i..]), n = new(green[i..]), b = new(blue[i..]);
                var tint = Vector.LessThan(g, shaded) & Vector.GreaterThan(Vector.Max(r, Vector.Max(n, b)) - Vector.Min(r, Vector.Min(n, b)), far);
                Vector.ConditionalSelect(tint, two, Vector.LessThan(g, dark) & one).CopyTo(kinds, i);
                coloured += Vector.Sum(tint & one);                              // no more than there are bytes in it
            }
        }

        for (; i < grey.Length; i++)
        {
            int most = Math.Max(red[i], Math.Max(green[i], blue[i])), least = Math.Min(red[i], Math.Min(green[i], blue[i]));
            bool tint = grey[i] < Shaded && most - least >= Coloured;
            kinds[i] = tint ? (byte)2 : grey[i] < Dark ? (byte)1 : (byte)0;
            coloured += tint ? 1 : 0;
        }

        return coloured;
    }

    // Marks black ink with coloured ink close by on both sides, along the rows and down the columns (row by row, each column
    // keeping where its last coloured pixel was).
    private static void Bridge(byte[] kinds, int width, int height)
    {
        var last = new int[width];
        Array.Fill(last, -1);
        for (int y = 0; y < height; y++)
        {
            var row = kinds.AsSpan(y * width, width);
            int before = -1;
            for (int x = 0; x < row.Length; x++)
            {
                switch (row[x])
                {
                    case 0:
                        (before, last[x]) = (-1, -1);
                        break;
                    case 2:
                        for (int k = before + 1; before >= 0 && x - before is > 1 and <= Under && k < x; k++)
                        {
                            row[k] = 3;
                        }

                        for (int k = last[x] + 1; last[x] >= 0 && y - last[x] is > 1 and <= Under && k < y; k++)
                        {
                            kinds[k * width + x] = 3;
                        }

                        (before, last[x]) = (x, y);
                        break;
                }
            }
        }
    }

    // Paints the lines over: a band along each as wide as it is, and a pixel on both sides.
    private static void Without(ShapeView view, List<ShapeRidges.Ridge> lines, byte[] ink)
    {
        foreach (var line in lines)
        {
            int half = (int)MathF.Ceiling(line.Width / 2 + 1), from = (int)(line.Level ? line.X0 : line.Y0), to = (int)(line.Level ? line.X1 : line.Y1);
            for (int k = Math.Max(0, from); k < Math.Min(line.Level ? view.Width : view.Height, to + 1); k++)
            {
                float at = to <= from ? 0 : (k - from) / (float)(to - from), middle = line.Level ? line.Y0 + (line.Y1 - line.Y0) * at : line.X0 + (line.X1 - line.X0) * at;
                for (int d = -half; d <= half; d++)
                {
                    int x = line.Level ? k : (int)middle + d, y = line.Level ? (int)middle + d : k;
                    if (x >= 0 && x < view.Width && y >= 0 && y < view.Height)
                    {
                        ink[y * view.Width + x] = 255;
                    }
                }
            }
        }
    }

    /// <summary>The part a pixel is of, or -1.</summary>
    public int PartAt(int x, int y)
    {
        if (y < 0 || y >= _height)
        {
            return -1;
        }

        var row = _parts.Runs[_firstOfRow[y].._firstOfRow[y + 1]];
        foreach (ref readonly var run in row)
        {
            if (x < run.First)
            {
                return -1;
            }

            if (x < run.End)
            {
                return run.Part;
            }
        }

        return -1;
    }

    /// <summary>The mean colour of parts' ink, its darker pixels most: where a stroke's pixels lie whole on it.</summary>
    public ShapeColour ColourOf(IReadOnlyCollection<int> own) => MixOf(own).Colour;

    /// <summary>The colours of parts' ink together, its darker pixels most.</summary>
    public ShapeInkMix MixOf(IReadOnlyCollection<int> own)
    {
        var set = own as HashSet<int> ?? [.. own];
        var mix = new ShapeInkMix();
        foreach (ref readonly var run in _parts.Runs)
        {
            if (!set.Contains(run.Part))
            {
                continue;
            }

            for (int x = run.First; x < run.End; x += 2)
            {
                var colour = _ground[x, run.Row];
                mix.Add(colour, colour.Darkness * (double)colour.Darkness);
            }
        }

        return mix;
    }

    /// <summary>The parts whose outer edge is an ellipse or a rectangle with round corners, by their part.</summary>
    public Dictionary<int, FoundShape> Rings()
    {
        var rings = new Dictionary<int, FoundShape>();
        float least = Math.Max(10, _settings.Least * _width);
        for (int i = 0; i < Boxes.Length; i++)
        {
            var part = Boxes[i];
            if (Math.Min(part.Width, part.Height) < Math.Max(least, 1.8f * _parts.LetterHeight) || part.Width > 0.985f * _width && part.Height > 0.985f * _height || part.Ink > 0.9f * part.Width * part.Height)
            {
                continue;
            }

            if (Ring(i, part) is { } ring)
            {
                rings[i] = ring;
            }
        }

        return rings;
    }

    private FoundShape? Ring(int index, InkParts.Part part)
    {
        // The outermost ink of the part in each row and each column.
        var rows = new (int First, int End)[part.Height];
        var columns = new (int First, int End)[part.Width];
        Array.Fill(rows, (int.MaxValue, 0));
        Array.Fill(columns, (int.MaxValue, 0));
        var strokes = new List<int>();
        var upright = new List<int>();
        for (int y = part.Top; y < part.Bottom; y++)
        {
            bool first = true;
            foreach (ref readonly var run in _parts.Runs[_firstOfRow[y].._firstOfRow[y + 1]])
            {
                if (run.Part != index)
                {
                    continue;
                }

                ref var row = ref rows[y - part.Top];
                row = (Math.Min(row.First, run.First), run.End);
                if (first && Math.Abs(y - part.Top - part.Height / 2) <= 0.15f * part.Height + 1)
                {
                    strokes.Add(run.End - run.First);
                }

                first = false;
                for (int x = run.First; x < run.End; x++)
                {
                    ref var column = ref columns[x - part.Left];
                    column = (Math.Min(column.First, y), y + 1);
                }
            }
        }

        if (strokes.Count == 0)
        {
            return null;
        }

        // How thick its line is: across it at its sides, and down it at its top, whichever says less (a flat ring's sides are
        // cut at a slant).
        for (int k = -4; k <= 4; k++)
        {
            int x = part.Width / 2 + k * part.Width / 40, y = columns[x].First, down = 0;
            while (columns[x].End > 0 && PartAt(part.Left + x, y + down) == index)
            {
                down++;
            }

            upright.Add(down);
        }

        strokes.Sort();
        upright.Sort();
        float stroke = upright[4] > 0 ? Math.Min(strokes[strokes.Count / 2], upright[4]) : strokes[strokes.Count / 2];
        var edge = new List<(float X, float Y)>(2 * (rows.Length + columns.Length));
        for (int y = 0; y < rows.Length; y++)
        {
            if (rows[y].End > 0)
            {
                edge.Add(_view.Upright(rows[y].First, part.Top + y + 0.5f));
                edge.Add(_view.Upright(rows[y].End, part.Top + y + 0.5f));
            }
        }

        for (int x = 0; x < columns.Length; x++)
        {
            if (columns[x].End > 0)
            {
                edge.Add(_view.Upright(part.Left + x + 0.5f, columns[x].First));
                edge.Add(_view.Upright(part.Left + x + 0.5f, columns[x].End));
            }
        }

        // The box of the edge, a stray pixel on each side left out.
        float left = Outer(edge, p => p.X, false), right = Outer(edge, p => p.X, true), top = Outer(edge, p => p.Y, false), bottom = Outer(edge, p => p.Y, true);
        float w = right - left, h = bottom - top, small = Math.Min(w, h), near = Math.Max(EdgePixels, EdgeStray * small / 2);
        if (!(small > 6))
        {
            return null;
        }

        bool solid = stroke > 0.75f * w;
        float cx = (left + right) / 2, cy = (top + bottom) / 2, half = solid ? 0 : stroke / 2;
        bool ellipse = Share(edge, p =>
        {
            float x = (p.X - cx) / (w / 2), y = (p.Y - cy) / (h / 2);
            return Math.Abs(MathF.Sqrt(x * x + y * y) - 1) * small / 2 <= near;
        }) >= EdgeShare;
        if (!solid && stroke > 0.25f * small)
        {
            return null;
        }

        if (ellipse)
        {
            return Whole(Math.Abs(w - h) <= 0.05f * Math.Max(w, h) + 1 ? ShapeKinds.Circle : ShapeKinds.Ellipse, 0);
        }

        // Round corners: how far the edge stays from each corner along the diagonal says their radius (0.586 of it, over
        // both directions).
        var corners = new float[4];
        Array.Fill(corners, float.MaxValue);
        foreach (var (x, y) in edge)
        {
            corners[0] = Math.Min(corners[0], x - left + y - top);
            corners[1] = Math.Min(corners[1], right - x + y - top);
            corners[2] = Math.Min(corners[2], right - x + bottom - y);
            corners[3] = Math.Min(corners[3], x - left + bottom - y);
        }

        Array.Sort(corners);
        float radius = (corners[1] + corners[2]) / 2 / 0.586f;
        if (radius < Math.Max(3.5f, 0.02f * small) + 0.8f * stroke || radius > 0.52f * small || corners[3] > 2 * corners[0] + 3)
        {
            return null;                                                         // square corners are found by their lines
        }

        near = Math.Max(EdgePixels, 0.006f * Math.Max(w, h));
        bool box = Share(edge, p =>
        {
            float x = Math.Min(p.X - left, right - p.X), y = Math.Min(p.Y - top, bottom - p.Y);
            return (x < radius && y < radius ? Math.Abs(MathF.Sqrt((radius - x) * (radius - x) + (radius - y) * (radius - y)) - radius) : Math.Min(x, y)) <= near;
        }) >= EdgeShare;
        return box ? Whole(ShapeKinds.Box, radius) : null;

        FoundShape Whole(string kind, float corner)
        {
            var colour = ColourOf([index]);
            return new FoundShape(kind, ShapeCertainty.Seen, left + half, top + half, w - 2 * half, h - 2 * half)
            {
                Stroke = solid ? 0 : stroke, Line = solid ? "none" : "solid", Ink = solid ? null : colour, Filled = solid ? "yes" : "no", Fill = solid ? colour : null,
                Corner = corner / small, Sides = kind == ShapeKinds.Box ? solid ? "none" : "all" : null,
            };
        }
    }

    // The outermost value of a list of places but for its last few in a hundred that lie alone.
    private static float Outer(List<(float X, float Y)> edge, Func<(float X, float Y), float> value, bool most)
    {
        var values = edge.ConvertAll(p => value(p));
        values.Sort();
        int skip = Math.Min(2, values.Count / 50);
        return most ? values[^(1 + skip)] : values[skip];
    }

    private static float Share(List<(float X, float Y)> edge, Func<(float X, float Y), bool> holds) => edge.Count(holds) / (float)Math.Max(1, edge.Count);
}
