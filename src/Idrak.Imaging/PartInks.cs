// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>Where the ink of laid-out text stands on its page: the outline of each glyph as it is drawn, line by line.</summary>
internal static class TextInk
{
    /// <summary>
    /// The ink of each line of <paramref name="block"/> with its top-left at (<paramref name="x"/>, <paramref name="y"/>), its
    /// glyphs posed by <paramref name="painter"/> as it will draw them next (its line numbers go on from
    /// <see cref="GlyphPainter.Line"/>); null for a line that draws nothing.
    /// </summary>
    public static PartInk?[] Lines(TextBlock block, float x, float y, GlyphPainter painter)
    {
        var lines = new PartInk?[block.Lines.Count];
        var points = new List<float>(256);
        Span<(float X, float Y)> posed = stackalloc (float X, float Y)[Ways.Length], outer = stackalloc (float X, float Y)[Ways.Length];
        Span<float> reach = stackalloc float[Ways.Length];
        using var glyphs = painter.Posed(block, painter.Line).GetEnumerator();
        for (int k = 0; k < lines.Length; k++)
        {
            points.Clear();
            reach.Fill(float.MinValue);
            for (int i = 0; i < block.Lines[k].Glyphs.Count && glyphs.MoveNext(); i++)
            {
                var (g, pose) = glyphs.Current;
                var outline = g.Font.Outline(g.Glyph);
                if (outline.IsEmpty || !(pose.Ink > 0))
                {
                    continue;
                }

                // As it stands in its font, worked out once a page, or as it is posed.
                float scale = 1, px = x + g.X, py = y + g.Y;
                ReadOnlySpan<(float X, float Y)> own = posed;
                if (painter.IsIdentity)
                {
                    own = painter.Reaches.Of(g.Font, g.Glyph, outline);
                    scale = g.Scale;
                }
                else
                {
                    Outermost(painter.Transform(outline, g.Scale, pose, (float)PortableMath.Cos(pose.Rotation), (float)PortableMath.Sin(pose.Rotation)), posed);
                }

                for (int w = 0; w < own.Length; w++)
                {
                    var (ox, oy) = (px + own[w].X * scale, py - own[w].Y * scale);
                    float far = ox * Ways[w].X - oy * Ways[w].Y;
                    if (far > reach[w])
                    {
                        (reach[w], outer[w]) = (far, (ox, oy));
                    }

                    if (w < Straight)
                    {
                        points.Add(ox);
                        points.Add(oy);
                    }
                }
            }

            if (points.Count == 0)
            {
                continue;
            }

            // Every letter's own outermost points, which a look may move by itself, and those of the line that a turn may bring outermost.
            foreach (var (ox, oy) in outer)
            {
                points.Add(ox);
                points.Add(oy);
            }

            lines[k] = new PartInk([.. points]);
        }

        return lines;
    }

    // The ways a letter is looked at for how far it reaches: straight to each side first, then a little to either side of those, as
    // a page is turned, and further round.
    private const int Straight = 4;
    private static readonly (float X, float Y)[] Ways = [.. ((ReadOnlySpan<int>)[0, 4, 8, 15, 25, 35, 45, 55, 65, 75, 82, 86]).ToArray().SelectMany(a => new[] { 0, 90, 180, 270 }.Select(q => a + q))
        .Select(a => ((float)PortableMath.Cos(a * Math.PI / 180), (float)PortableMath.Sin(a * Math.PI / 180)))];

    /// <summary>How far the glyphs of a page reach, each worked out when it is first met: a page has few that are different.</summary>
    internal sealed class Reaches
    {
        // (A glyph whose place another holds takes it: worked out again when the other comes back.)
        private readonly (IFontFace? Font, int Glyph, (float X, float Y)[] Outer)[] _held = new (IFontFace?, int, (float X, float Y)[])[512];

        /// <summary>The outermost points of a glyph's outline, in its font's units.</summary>
        public ReadOnlySpan<(float X, float Y)> Of(IFontFace font, int glyph, GlyphOutline outline)
        {
            ref var held = ref _held[(uint)HashCode.Combine(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(font), glyph) % (uint)_held.Length];
            if (!ReferenceEquals(held.Font, font) || held.Glyph != glyph)
            {
                var outer = held.Outer ?? new (float X, float Y)[Ways.Length];
                Outermost(outline, outer);
                held = (font, glyph, outer);
            }

            return held.Outer;
        }
    }

    // The point of an outline that reaches furthest each of the Ways, as it is filled: a curve reaches as far as it bends.
    private static void Outermost(GlyphOutline outline, Span<(float X, float Y)> outer)
    {
        Span<float> reach = stackalloc float[Ways.Length];
        reach.Fill(float.MinValue);
        var p = MemoryMarshal.Cast<float, (float X, float Y)>(outline.Points.Span);
        (float X, float Y) from = default;
        int next = 0;
        foreach (var verb in outline.Verbs.Span)
        {
            switch (verb)
            {
                case OutlineVerb.Move or OutlineVerb.Line:
                    from = p[next++];
                    On(from, outer, reach);
                    break;
                case OutlineVerb.Quadratic:
                    var (c, to) = (p[next], p[next + 1]);
                    next += 2;
                    On(to, outer, reach);
                    for (int w = 0; w < Ways.Length; w++)
                    {
                        // Only where its control point lies further out than anything yet can the curve reach further.
                        var (dx, dy) = Ways[w];
                        if (c.X * dx + c.Y * dy > reach[w])
                        {
                            float t = Turn(from.X * dx + from.Y * dy, c.X * dx + c.Y * dy, to.X * dx + to.Y * dy), s = 1 - t;
                            On((s * s * from.X + 2 * s * t * c.X + t * t * to.X, s * s * from.Y + 2 * s * t * c.Y + t * t * to.Y), outer, reach);
                        }
                    }

                    from = to;
                    break;
                case OutlineVerb.Cubic:
                    var (a, b, end) = (p[next], p[next + 1], p[next + 2]);
                    next += 3;
                    On(end, outer, reach);
                    for (int w = 0; w < Ways.Length; w++)
                    {
                        var (dx, dy) = Ways[w];
                        if (Math.Max(a.X * dx + a.Y * dy, b.X * dx + b.Y * dy) > reach[w])
                        {
                            var (one, two) = Turns(from.X * dx + from.Y * dy, a.X * dx + a.Y * dy, b.X * dx + b.Y * dy, end.X * dx + end.Y * dy);
                            On(At(from, a, b, end, one), outer, reach);
                            On(At(from, a, b, end, two), outer, reach);
                        }
                    }

                    from = end;
                    break;
            }
        }

        static void On((float X, float Y) at, Span<(float X, float Y)> outer, Span<float> reach)
        {
            for (int w = 0; w < reach.Length; w++)
            {
                float far = at.X * Ways[w].X + at.Y * Ways[w].Y;
                if (far > reach[w])
                {
                    (reach[w], outer[w]) = (far, at);
                }
            }
        }

        static (float X, float Y) At((float X, float Y) from, (float X, float Y) a, (float X, float Y) b, (float X, float Y) end, float t)
        {
            float s = 1 - t, u = s * s * s, v = 3 * s * s * t, w = 3 * s * t * t, z = t * t * t;
            return (u * from.X + v * a.X + w * b.X + z * end.X, u * from.Y + v * a.Y + w * b.Y + z * end.Y);
        }
    }

    /// <summary>
    /// The paragraphs of <paramref name="block"/> as parts of a page, each called as <paramref name="kind"/> says of its text,
    /// with the ink of its lines (<see cref="Lines"/>); none for a paragraph that draws nothing.
    /// </summary>
    public static List<PagePart> Parts(TextBlock block, PartInk?[] lines, Func<string, string> kind, string? name = null)
    {
        var parts = new List<PagePart>();
        string text = block.Text;
        for (int k = 0; k < lines.Length;)
        {
            // The paragraph the line is in: between two line feeds of the block's text.
            int start = block.Lines[k].Start, end = start <= text.Length ? text.IndexOf('\n', start) : -1;
            end = end < 0 ? int.MaxValue : end;
            string paragraph = start <= text.Length ? text[start..Math.Min(end, text.Length)] : block.Lines[k].Text;
            var ink = new List<PartInk>();
            for (; k < lines.Length && block.Lines[k].Start < end && block.Lines[k].Start >= start; k++)
            {
                if (lines[k] is { } one)
                {
                    ink.Add(one);
                }
            }

            if (ink.Count > 0)
            {
                parts.Add(new PagePart(kind(paragraph), ink) { IsText = true, Name = name });
            }
        }

        return parts;
    }

    /// <summary>A block of a page's text: as large as its ink, its parts named, and the place it was set in; as large as that when nothing of it is drawn.</summary>
    public static PageBlock Block(string kind, string text, IReadOnlyList<PagePart> parts, DocumentBox place, string? name = null) =>
        (parts.Count == 0 ? new PageBlock(kind, text, place.X, place.Y, place.Width, place.Height) : PageBlock.Of(kind, text, parts)) with { Place = place, Name = name };

    // Where along a quadratic curve how far it reaches one way turns, from 0 to 1, by that of its ends and its control point.
    private static float Turn(float a, float c, float b)
    {
        float under = a - 2 * c + b;
        return under == 0 ? 0 : Math.Clamp((a - c) / under, 0, 1);
    }

    // The two places along a cubic curve where how far it reaches one way turns, from 0 to 1.
    private static (float, float) Turns(float a, float b, float c, float d)
    {
        double q = -a + 3.0 * b - 3.0 * c + d, l = 2 * (a - 2.0 * b + c), k = b - (double)a;
        if (Math.Abs(q) < 1e-9)
        {
            float only = Math.Abs(l) < 1e-9 ? 0 : (float)Math.Clamp(-k / l, 0, 1);
            return (only, only);
        }

        double root = l * l - 4 * q * k;
        if (root < 0)
        {
            return (0, 0);
        }

        root = Math.Sqrt(root);
        return ((float)Math.Clamp((-l + root) / (2 * q), 0, 1), (float)Math.Clamp((-l - root) / (2 * q), 0, 1));
    }
}

/// <summary>Gathers what a drawing covers, as the points round it: the corners of the smallest shape without a hollow that holds all of it.</summary>
internal sealed class InkHull
{
    // Between two points of a hull no more than this many pixels: a look that bends the page bends its sides.
    private const float Side = 48;

    private readonly List<(float X, float Y)> _points = [];

    public bool IsEmpty => _points.Count == 0;

    /// <summary>x, y pairs, moved by (<paramref name="dx"/>, <paramref name="dy"/>).</summary>
    public void Add(ReadOnlySpan<float> points, float dx = 0, float dy = 0)
    {
        for (int i = 0; i + 1 < points.Length; i += 2)
        {
            _points.Add((points[i] + dx, points[i + 1] + dy));
        }

        Thin();
    }

    /// <summary>A filled outline, whose y runs up: its corners, and places along its curves.</summary>
    public void Add(GlyphOutline outline)
    {
        var p = MemoryMarshal.Cast<float, (float X, float Y)>(outline.Points.Span);
        (float X, float Y) from = default;
        int next = 0;
        foreach (var verb in outline.Verbs.Span)
        {
            int count = verb switch { OutlineVerb.Move or OutlineVerb.Line => 1, OutlineVerb.Quadratic => 2, OutlineVerb.Cubic => 3, _ => 0 };
            if (count == 0)
            {
                continue;
            }

            var to = p[next + count - 1];
            for (int k = 1; count > 1 && k < 4; k++)
            {
                float t = k / 4f, s = 1 - t;
                var (a, b) = (p[next], p[next + count - 2]);
                _points.Add(count == 2 ? (s * s * from.X + 2 * s * t * a.X + t * t * to.X, -(s * s * from.Y + 2 * s * t * a.Y + t * t * to.Y))
                    : (s * s * s * from.X + 3 * s * s * t * a.X + 3 * s * t * t * b.X + t * t * t * to.X, -(s * s * s * from.Y + 3 * s * s * t * a.Y + 3 * s * t * t * b.Y + t * t * t * to.Y)));
            }

            _points.Add((to.X, -to.Y));
            (from, next) = (to, next + count);
        }

        Thin();
    }

    /// <summary>
    /// What is seen of a picture on <paramref name="ground"/>, before it is laid there (null: on white paper): in each of its rows,
    /// from the first pixel it changes to the last. A pixel counts by how much it changes what is there next to the most any does,
    /// so a mark that is pale all over is seen whole, and a line in the paper's own colour not at all.
    /// </summary>
    public void Add(PlacedPicture picture, PageGround? ground)
    {
        const double Part = 0.15;
        int size = picture.Width * picture.Height;
        byte[] changes = ArrayPool<byte>.Shared.Rent(size);
        try
        {
            byte most = 0;
            for (int y = 0; y < picture.Height; y++)
            {
                int at = y * picture.Width, below = (picture.Y + y) * (ground?.Width ?? 0) + picture.X;
                for (int x = 0; x < picture.Width; x++)
                {
                    int i = at + x, shown = picture.Mask[i];
                    bool on = shown > 0 && (ground is null || (picture.X + x >= 0 && picture.X + x < ground.Width && picture.Y + y >= 0 && picture.Y + y < ground.Height));
                    if (!on)
                    {
                        changes[i] = 0;
                        continue;
                    }

                    var (red, green, blue) = (picture.Red[i] / 255f, picture.Green[i] / 255f, picture.Blue[i] / 255f);
                    float apart = ground is null ? 1 - Math.Min(red, Math.Min(green, blue))
                        : ground.IsColour ? Math.Max(Math.Abs(red - ground.Plane(0)[below + x]), Math.Max(Math.Abs(green - ground.Plane(1)[below + x]), Math.Abs(blue - ground.Plane(2)[below + x])))
                        : Math.Abs(PageDrawing.Luma((red, green, blue)) - ground.Plane(0)[below + x]);
                    most = Math.Max(most, changes[i] = (byte)Math.Clamp((int)(shown * apart + 0.5f), 0, 255));
                }
            }

            if (most == 0)
            {
                return;
            }

            byte seen = (byte)Math.Max(1, Math.Round(Part * most));
            for (int y = 0; y < picture.Height; y++)
            {
                var row = changes.AsSpan(y * picture.Width, picture.Width);
                int first = 0, last = row.Length;
                while (first < row.Length && row[first] < seen)
                {
                    first++;
                }

                if (first < row.Length)
                {
                    while (row[last - 1] < seen)
                    {
                        last--;
                    }

                    Add([picture.X + first, picture.Y + y, picture.X + last, picture.Y + y, picture.X + first, picture.Y + y + 1, picture.X + last, picture.Y + y + 1]);
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(changes);
        }
    }

    /// <summary>All that another holds, moved.</summary>
    public void Add(InkHull other, float dx = 0, float dy = 0)
    {
        foreach (var (x, y) in other._points)
        {
            _points.Add((x + dx, y + dy));
        }

        Thin();
    }

    /// <summary>What it holds, inside a page of a size; null when nothing of it is on the page.</summary>
    public PartInk? Ink(int width, int height)
    {
        var hull = PartInk.Corners(CollectionsMarshal.AsSpan(_points));
        if (hull.Count == 0 || hull.Max(p => p.X) <= 0 || hull.Max(p => p.Y) <= 0 || hull.Min(p => p.X) >= width || hull.Min(p => p.Y) >= height)
        {
            return null;
        }

        var points = new List<float>(2 * hull.Count);
        for (int k = 0; k < hull.Count; k++)
        {
            var (from, to) = (hull[k], hull[(k + 1) % hull.Count]);
            float length = MathF.Sqrt((to.X - from.X) * (to.X - from.X) + (to.Y - from.Y) * (to.Y - from.Y));
            int parts = Math.Max(1, (int)MathF.Ceiling(length / Side));
            for (int i = 0; i < parts; i++)
            {
                points.Add(Math.Clamp(from.X + (to.X - from.X) * i / parts, 0, width));
                points.Add(Math.Clamp(from.Y + (to.Y - from.Y) * i / parts, 0, height));
            }
        }

        return new PartInk([.. points]);
    }

    // Many points are few corners: held as those before they grow too many.
    private void Thin()
    {
        const int Most = 4096;
        if (_points.Count > Most)
        {
            var hull = PartInk.Corners(CollectionsMarshal.AsSpan(_points));
            _points.Clear();
            _points.AddRange(hull);
        }
    }
}
