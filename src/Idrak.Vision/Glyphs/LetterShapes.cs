// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Imaging;

namespace Idrak.Vision;

/// <summary>The line writing sits on: its row in pixels (y down) at a column.</summary>
internal readonly record struct WritingLine(double At, double Slope)
{
    public double Row(double x) => At + Slope * x;
}

/// <summary>
/// Written shapes on a grid that keeps where they stand on their line: rows of a fixed share of the em from above the
/// tallest letters to below the deepest tails, columns across the shape's own width, each place the share of it that is
/// ink. Two shapes are alike by the ink both have over the ink either has, each spread a little first, so strokes a
/// little apart still count.
/// </summary>
internal static class LetterGrid
{
    public const int Rows = 32, Columns = 16, WideColumns = 48;

    /// <summary>The top row's upper edge above the line, and a row's height, in ems.</summary>
    public const double Top = 1.05, RowHeight = 0.055;

    /// <summary>Adds a run of ink to a grid of <paramref name="columns"/> across <paramref name="left"/> to <paramref name="right"/> pixels.</summary>
    public static void Add(float[] grid, int columns, InkRun run, double left, double right, WritingLine line, double size) =>
        Add(grid, columns, run.Y, run.X0 - left, run.X1 - left, right - left, line.Row((run.X0 + run.X1) / 2.0), size);

    /// <summary>Adds the ink of row <paramref name="y"/> from <paramref name="x0"/> to <paramref name="x1"/> pixels of a shape <paramref name="width"/> wide, its line at row <paramref name="foot"/> there.</summary>
    public static void Add(float[] grid, int columns, int y, double x0, double x1, double width, double foot, double size)
    {
        double from = x0 / width * columns, to = x1 / width * columns;
        double above = (Top - (foot - y) / size) / RowHeight, below = above + 1 / (size * RowHeight);
        int c0 = Math.Max(0, (int)Math.Floor(from)), c1 = Math.Min(columns - 1, (int)Math.Ceiling(to) - 1);
        int r0 = Math.Max(0, (int)Math.Floor(above)), r1 = Math.Min(Rows - 1, (int)Math.Ceiling(below) - 1);
        for (int r = r0; r <= r1; r++)
        {
            float share = (float)(Math.Min(below, r + 1) - Math.Max(above, r));
            for (int c = c0; c <= c1; c++)
            {
                grid[r * columns + c] += share * (float)(Math.Min(to, c + 1) - Math.Max(from, c));
            }
        }
    }

    /// <summary>A grid spread to the places around each: a place takes the most of its neighbours', less the further they are.</summary>
    public static float[] Spread(float[] grid, int columns)
    {
        int across = columns == Columns ? 1 : 2;
        var wide = new float[grid.Length];
        for (int r = 0; r < Rows; r++)
        {
            var from = grid.AsSpan(r * columns, columns);
            var to = wide.AsSpan(r * columns, columns);
            for (int c = 0; c < columns; c++)
            {
                float most = Math.Min(1f, from[c]);
                for (int k = 1; k <= across; k++)
                {
                    float share = 1f - 0.35f * k;
                    most = Math.Max(most, share * Math.Max(c >= k ? from[c - k] : 0, c + k < columns ? from[c + k] : 0));
                }

                to[c] = Math.Min(1f, most);
            }
        }

        var spread = new float[grid.Length];
        for (int r = 0; r < Rows; r++)
        {
            var to = spread.AsSpan(r * columns, columns);
            wide.AsSpan(r * columns, columns).CopyTo(to);
            for (int k = 1; k <= 2; k++)
            {
                float share = 1f - 0.35f * k;
                for (int side = -k; side <= k; side += 2 * k)
                {
                    if (r + side is >= 0 and < Rows and var other)
                    {
                        var from = wide.AsSpan(other * columns, columns);
                        for (int c = 0; c < columns; c++)
                        {
                            to[c] = Math.Max(to[c], share * from[c]);
                        }
                    }
                }
            }
        }

        return spread;
    }

    /// <summary>How alike two spread grids are, 0 to 1.</summary>
    public static double Likeness(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a);
        var vb = MemoryMarshal.Cast<float, Vector<float>>(b);
        Vector<float> both = Vector<float>.Zero, either = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++)
        {
            both += Vector.Min(va[i], vb[i]);
            either += Vector.Max(va[i], vb[i]);
        }

        double least = Vector.Sum(both), most = Vector.Sum(either);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++)
        {
            least += Math.Min(a[i], b[i]);
            most += Math.Max(a[i], b[i]);
        }

        return most > 0 ? least / most : 0;
    }
}

/// <summary>A dot or mark that stands apart from its letter's body, in ems from the letter's left edge and the line (y up).</summary>
/// <param name="Text">The mark it is, or null for a part of the letter itself.</param>
/// <param name="X">Its middle, from the body's left edge.</param>
/// <param name="Y">Its middle above the line.</param>
/// <param name="Width">Its width.</param>
/// <param name="Height">Its height.</param>
/// <param name="Pieces">How many pieces of ink it is.</param>
/// <param name="Shape">Its shape (<see cref="InkShapes.Shape(GlyphCoverage)"/>).</param>
internal sealed record LetterPart(string? Text, double X, double Y, double Width, double Height, int Pieces, float[] Shape);

/// <summary>What a letter looks like: its body's box in ems (x from the letter's pen place, y above the line), its grid, and the parts apart from it.</summary>
internal sealed class LetterShape
{
    private float[]? _spread;

    public required double Left { get; init; }

    public required double Right { get; init; }

    public required double Top { get; init; }

    public required double Bottom { get; init; }

    /// <summary>The body on <see cref="LetterGrid"/>, not spread.</summary>
    public required float[] Grid { get; init; }

    /// <summary>The dots and strokes apart from the body.</summary>
    public IReadOnlyList<LetterPart> Parts { get; init; } = [];

    /// <summary>How many pieces its body is: more than one where a stroke larger than a dot stands apart in it, or a sign is several.</summary>
    public int Bodies { get; init; } = 1;

    /// <summary>How high the stroke is where it leaves the body at its left and right edges.</summary>
    public double LeftEdge { get; init; }

    /// <inheritdoc cref="LeftEdge"/>
    public double RightEdge { get; init; }

    /// <summary>The body's ink, in square ems.</summary>
    public double Area { get; init; }

    public double Width => Right - Left;

    public float[] Spread => _spread ??= LetterGrid.Spread(Grid, LetterGrid.Columns);

    /// <summary>
    /// Whether a piece of ink is a dot or mark, by its size and where it stands: its width, and its top and bottom above
    /// the line, in ems. One wholly above where letters' bodies sit, or wholly under the line, may be larger.
    /// </summary>
    public static bool IsSmall(double width, double top, double bottom) =>
        width < 0.4 && top - bottom < 0.3 || width < 0.45 && top - bottom < 0.45 && (bottom > 0.45 || top < 0);

    /// <summary>The shape of drawn ink: <paramref name="ink"/> at <paramref name="size"/> pixels an em, its pen place at <paramref name="penX"/> and its line at row <paramref name="line"/>.</summary>
    /// <remarks><paramref name="joins"/>: it is a letter of a script that joins, one body with its dots however small it is.</remarks>
    public static LetterShape? Of(byte[] ink, int width, int height, double size, double penX, double line, bool joins)
    {
        var pieces = InkPieces.Find(ink.AsSpan(0, width * height), width, new PixelBox(0, 0, width, height), 144);
        if (pieces.Count == 0)
        {
            return null;
        }

        // The body is every piece larger than a dot; with none, the one on the line where letters join, else the largest and
        // those about as large (a colon's two dots).
        var all = Enumerable.Range(0, pieces.Count).Where(p => pieces.Areas[p] > 4 || pieces.Count == 1).ToList();
        var body = all.Where(p => !IsSmall(pieces.Boxes[p].Width / size, (line - pieces.Boxes[p].Y) / size, (line - pieces.Boxes[p].Bottom) / size)).ToList();
        if (body.Count == 0)
        {
            int most = all.Max(p => pieces.Areas[p]);
            body = joins ? [all.MinBy(p => (Math.Max(0, Math.Max(pieces.Boxes[p].Y - line, line - 0.1 * size - pieces.Boxes[p].Bottom)), -pieces.Areas[p]))] : [.. all.Where(p => pieces.Areas[p] >= 0.5 * most)];
        }

        var box = body.Select(p => pieces.Boxes[p]).Aggregate((a, b) => a.Union(b));
        var foot = new WritingLine(line, 0);
        var grid = new float[LetterGrid.Rows * LetterGrid.Columns];
        foreach (int p in body)
        {
            foreach (var run in pieces.Runs(p))
            {
                LetterGrid.Add(grid, LetterGrid.Columns, run, box.X, box.Right, foot, size);
            }
        }

        double Edge(bool left)
        {
            double sum = 0, count = 0;
            int reach = Math.Max(1, (int)(0.04 * size));
            foreach (int p in body)
            {
                foreach (var run in pieces.Runs(p))
                {
                    int part = left ? Math.Min(run.X1, box.X + reach) - run.X0 : run.X1 - Math.Max(run.X0, box.Right - reach);
                    if (part > 0)
                    {
                        (sum, count) = (sum + part * (run.Y + 0.5), count + part);
                    }
                }
            }

            return count > 0 ? (line - sum / count) / size : 0;
        }

        return new LetterShape
        {
            Left = (box.X - penX) / size, Right = (box.Right - penX) / size, Top = (line - box.Y) / size, Bottom = (line - box.Bottom) / size, Grid = grid,
            LeftEdge = Edge(true), RightEdge = Edge(false), Area = body.Sum(p => (double)pieces.Areas[p]) / (size * size),
            Bodies = body.Count, Parts = Gathered([.. all.Except(body).Select(p => (pieces.Boxes[p], Cut(ink, width, pieces, [p])))], box, line, size),
        };
    }

    // Dots close to each other are one part: two or three dots are written as one stroke as often as apart.
    private static List<LetterPart> Gathered(List<(PixelBox Box, GlyphCoverage Ink)> dots, PixelBox body, double line, double size)
    {
        var parts = new List<LetterPart>();
        var left = new List<(PixelBox Box, GlyphCoverage Ink)>(dots);
        while (left.Count > 0)
        {
            var group = new List<(PixelBox Box, GlyphCoverage Ink)> { left[0] };
            left.RemoveAt(0);
            for (int i = 0; i < left.Count; i++)
            {
                if (group.Any(g => Apart(g.Box, left[i].Box) < 0.14 * size))
                {
                    group.Add(left[i]);
                    left.RemoveAt(i);
                    i = -1;
                }
            }

            var box = group.Select(g => g.Box).Aggregate((a, b) => a.Union(b));
            parts.Add(new LetterPart(null, (box.X + box.Width / 2.0 - body.X) / size, (line - box.Y - box.Height / 2.0) / size, box.Width / size, box.Height / size, group.Count, InkShapes.Shape(Together(group, box))));
        }

        return parts;
    }

    private static double Apart(PixelBox a, PixelBox b)
    {
        double dx = Math.Max(0, Math.Max(a.X, b.X) - Math.Min(a.Right, b.Right)), dy = Math.Max(0, Math.Max(a.Y, b.Y) - Math.Min(a.Bottom, b.Bottom));
        return Math.Sqrt(dx * dx + dy * dy);
    }

    private static GlyphCoverage Together(List<(PixelBox Box, GlyphCoverage Ink)> group, PixelBox box)
    {
        var ink = new float[box.Width * box.Height];
        foreach (var (own, cover) in group)
        {
            for (int y = 0; y < own.Height; y++)
            {
                var from = cover.Row(y);
                var to = ink.AsSpan((own.Y - box.Y + y) * box.Width + own.X - box.X, own.Width);
                for (int x = 0; x < from.Length; x++)
                {
                    to[x] = Math.Max(to[x], from[x]);
                }
            }
        }

        return new GlyphCoverage(ink, box.Width, box.Height);
    }

    /// <summary>The ink of <paramref name="which"/> pieces, cut out.</summary>
    public static GlyphCoverage Cut(byte[] ink, int width, InkPieces pieces, IReadOnlyList<int> which, float most = 255f)
    {
        var box = which.Select(p => pieces.Boxes[p]).Aggregate((a, b) => a.Union(b));
        var cover = new float[box.Width * box.Height];
        foreach (int p in which)
        {
            foreach (var run in pieces.Runs(p))
            {
                for (int x = run.X0; x < run.X1; x++)
                {
                    cover[(run.Y - box.Y) * box.Width + x - box.X] = Math.Min(1f, ink[run.Y * width + x] / most);
                }
            }
        }

        return new GlyphCoverage(cover, box.Width, box.Height);
    }
}

/// <summary>A row of the known text as a font sets it: each letter's shape and its place along the row.</summary>
/// <param name="Shapes">Each letter's shape (null: the font has none).</param>
/// <param name="At">Each letter's pen place along the row, in ems.</param>
/// <param name="Marks">Each letter's marks, placed as the font places them (one for each of the letter's marks; null where the font has not that mark).</param>
internal sealed record ReferenceRow(LetterShape?[] Shapes, double[] At, IReadOnlyList<LetterPart?>[] Marks);

/// <summary>
/// A font of the script a page is written in, as what its letters should look like: how wide each letter is in its form,
/// where its dots and marks stand, where its stroke leaves it. Not the writer's own shapes, but near enough to tell which
/// piece of ink is which letter.
/// </summary>
internal sealed class ReferenceFont
{
    // Letters are drawn at this many pixels an em: enough for dots that nearly touch to stand apart.
    private const float Size = 128f;

    private readonly TextStyle _style, _whole, _joined;
    private readonly IReadOnlyList<IFontFace> _faces;
    private readonly ConcurrentDictionary<string, LetterShape?> _shapes = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<(string Letter, string? Form), IReadOnlyList<LetterPart?>> _marks = new();

    private ReferenceFont(IReadOnlyList<IFontFace> faces)
    {
        _faces = faces;

        // Letters a hand writes apart are not taken together because this font has one glyph for them; those that always
        // make one shape are set by themselves, with it.
        _whole = new TextStyle(faces[0], Size) { Fallbacks = [.. faces.Skip(1)], Features = ["-liga", "-clig", "-dlig"], FontCompletion = FontCompletionOptions.Off };   // what the fonts are like, nothing made
        _style = _whole with { Features = ["-liga", "-clig", "-dlig", "-rlig"] };

        // Letters set as one piece look like the font's own glyph for them, where it has one.
        _joined = _whole with { Features = [] };
    }

    /// <summary>The fonts at <paramref name="paths"/> (files between '|'), the first with a character drawing it.</summary>
    public static ReferenceFont Read(string what, string paths)
    {
        var faces = new List<IFontFace>();
        foreach (string path in paths.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            try
            {
                faces.Add(FontFormats.Read(path)[0]);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException)
            {
                throw new ArgumentException($"{what} is a font file: {path}: {e.Message}", e);
            }
        }

        return faces.Count > 0 ? new ReferenceFont(faces) : throw new ArgumentException($"{what} is a font file, or several between '|'; '{paths}' names none.");
    }

    /// <summary>Whether a font has the characters of <paramref name="text"/>.</summary>
    public bool Has(string text) => text.EnumerateRunes().All(r => _faces.Any(f => f.Glyph(r.Value) != 0));

    /// <summary>A letter in its beginning form with a stroke drawn out of it, as one that stands by itself is often written; null where the font cannot.</summary>
    public LetterShape? DrawnOut(WrittenLetter letter) => Placed(letter.Text + "\u0640", 0);

    /// <summary>A letter within a word, after a letter that does not join it; null where the font cannot.</summary>
    public LetterShape? After(string before, string letter) => Placed(before + letter, before.Length);

    // The shape a font gives a text's characters from one on.
    private LetterShape? Placed(string text, int from)
    {
        if (!Has(text))
        {
            return null;
        }

        var set = TextLayout.Layout(text, _whole).Lines[0];
        List<PlacedGlyph> drawn = [.. set.Glyphs.Where(g => g.Cluster >= from && !g.Font.Outline(g.Glyph).IsEmpty)];
        return drawn.Count > 0 ? Shape(drawn, drawn.Min(g => g.X), set.Baseline, joins: false) : null;
    }

    /// <summary><paramref name="row"/> set in the font; letters the font draws as one glyph become one letter of the row.</summary>
    public ReferenceRow Set(WrittenRow row)
    {
        var line = TextLayout.Layout(row.Base, _style, rightToLeft: row.RightToLeft).Lines.FirstOrDefault();
        var glyphs = line?.Glyphs ?? [];
        // A letter of several characters is drawn by the glyphs of each.
        var byStart = row.Letters.SelectMany((l, i) => l.Text.Select((_, k) => (At: l.Start + k, i))).ToDictionary(l => l.At, l => l.i);
        var own = new List<PlacedGlyph>[row.Letters.Length];
        foreach (var glyph in glyphs)
        {
            if (byStart.TryGetValue(glyph.Cluster, out int i) && !glyph.Font.Outline(glyph.Glyph).IsEmpty)
            {
                (own[i] ??= []).Add(glyph);
            }
        }

        // A letter with no glyph of its own is drawn in the glyph of the letter before it.
        var merged = new bool[row.Letters.Length];
        for (int i = 0; i < merged.Length; i++)
        {
            merged[i] = own[i] is null && row.Letters[i].Form is ("medi" or "fina") && Has(row.Letters[i].Text);
        }

        var starts = row.Letters.Select(l => l.Start).ToArray();
        if (merged.Contains(true))
        {
            row.Join(merged);
        }

        var shapes = new LetterShape?[row.Letters.Length];
        var at = new double[shapes.Length];
        var marks = new IReadOnlyList<LetterPart?>[shapes.Length];
        for (int i = 0; i < shapes.Length; i++)
        {
            var letter = row.Letters[i];
            var drawn = own[Array.IndexOf(starts, letter.Start)];
            marks[i] = [];
            if (drawn is null || !Has(letter.Text))
            {
                at[i] = i > 0 ? at[i - 1] + 0.5 : 0;
                continue;
            }

            float x = drawn.Min(g => g.X), y = line!.Baseline;
            at[i] = x / Size;
            if (letter.Text.EnumerateRunes().Skip(1).Any())
            {
                var set = TextLayout.Layout(Between(letter, letter.Text), _joined).Lines[0];
                (drawn, y) = ([.. set.Glyphs.Where(g => !g.Font.Outline(g.Glyph).IsEmpty)], set.Baseline);
                x = drawn.Count > 0 ? drawn.Min(g => g.X) : 0;
            }

            shapes[i] = Shape(drawn, x, y, letter.Form is not null);
            if (letter.Marks.Count > 0 && shapes[i] is { } shape)
            {
                marks[i] = _marks.GetOrAdd((letter.With([.. Enumerable.Range(0, letter.Marks.Count)]), letter.Form), _ => Marked(letter, shape));
            }
        }

        return new ReferenceRow(shapes, at, marks);
    }

    // The shape of glyphs drawn together, from their pen place at x and the line at y; kept by which glyphs they are and how they stand.
    private LetterShape? Shape(List<PlacedGlyph> glyphs, float x, float y, bool joins)
    {
        var key = new StringBuilder(joins ? "j" : "");
        foreach (var g in glyphs)
        {
            key.Append(CultureInfo.InvariantCulture, $"{System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(g.Font)}:{g.Glyph}:{MathF.Round(g.X - x)}:{MathF.Round(g.Y - y)};");
        }

        return _shapes.GetOrAdd(key.ToString(), _ =>
        {
            var (ink, width, height, penX, line) = Draw(glyphs, x, y);
            return width == 0 ? null : LetterShape.Of(ink, width, height, Size, penX, line, joins);
        });
    }

    // Glyphs drawn as ink, with where the pen place (x) and the line (y) fall in it.
    private static (byte[] Ink, int Width, int Height, double PenX, double Line) Draw(IReadOnlyList<PlacedGlyph> glyphs, float x, float y)
    {
        float left = float.MaxValue, top = float.MaxValue, right = float.MinValue, bottom = float.MinValue;
        foreach (var g in glyphs)
        {
            var b = g.Font.Outline(g.Glyph).Bounds();
            (left, right) = (Math.Min(left, g.X + b.MinX * g.Scale), Math.Max(right, g.X + b.MaxX * g.Scale));
            (top, bottom) = (Math.Min(top, g.Y - b.MaxY * g.Scale), Math.Max(bottom, g.Y - b.MinY * g.Scale));
        }

        if (!(right > left && bottom > top) || right - left > 4096 || bottom - top > 4096)
        {
            return ([], 0, 0, 0, 0);
        }

        float x0 = MathF.Floor(left) - 1, y0 = MathF.Floor(top) - 1;
        int width = (int)(MathF.Ceiling(right) - x0) + 1, height = (int)(MathF.Ceiling(bottom) - y0) + 1;
        var cover = new float[width * height];
        foreach (var g in glyphs)
        {
            OutlineRasterizers.Get().Fill(g.Font.Outline(g.Glyph), g.Scale, g.X - x0, g.Y - y0, cover, width, height);
        }

        var ink = new byte[cover.Length];
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = (byte)(Math.Clamp(cover[i], 0f, 1f) * 255f + 0.5f);
        }

        return (ink, width, height, x - x0, y - y0);
    }

    // A letter's text between joiners as its form joins.
    private static string Between(WrittenLetter letter, string text)
    {
        const string Joiner = "\u200D";
        return (letter.Form is "medi" or "fina" ? Joiner : "") + text + (letter.Form is "init" or "medi" ? Joiner : "");
    }

    // Where a letter's marks stand: the glyphs the marks add to the letter's own, set between joiners as its form joins.
    private IReadOnlyList<LetterPart?> Marked(WrittenLetter letter, LetterShape shape)
    {
        List<PlacedGlyph> Glyphs(ReadOnlySpan<int> marks, out float line)
        {
            var set = TextLayout.Layout(Between(letter, letter.With(marks)), _whole).Lines[0];
            line = set.Baseline;
            return [.. set.Glyphs.Where(g => !g.Font.Outline(g.Glyph).IsEmpty)];
        }

        var plain = Glyphs([], out _);
        List<PlacedGlyph> Added(ReadOnlySpan<int> marks, out float line, out float origin)
        {
            var with = Glyphs(marks, out line);
            var body = new List<PlacedGlyph>();
            foreach (var own in plain)
            {
                int k = with.FindIndex(g => g.Glyph == own.Glyph && ReferenceEquals(g.Font, own.Font));
                if (k >= 0)
                {
                    body.Add(with[k]);
                    with.RemoveAt(k);
                }
            }

            origin = body.Count > 0 ? body.Min(g => g.X) : 0;
            return with;
        }

        LetterPart? Part(string text, List<PlacedGlyph> glyphs, float line, float origin)
        {
            var (ink, width, height, penX, at) = Draw(glyphs, origin, line);
            if (width == 0)
            {
                return null;
            }

            var pieces = InkPieces.Find(ink, width, new PixelBox(0, 0, width, height), 128);
            if (pieces.Count == 0)
            {
                return null;
            }

            var cut = LetterShape.Cut(ink, width, pieces, [.. Enumerable.Range(0, pieces.Count)]);
            var box = pieces.Boxes.Aggregate((a, b) => a.Union(b));
            return new LetterPart(text, (box.X + box.Width / 2.0 - penX) / Size - shape.Left, (at - box.Y - box.Height / 2.0) / Size, box.Width / Size, box.Height / Size, pieces.Count, InkShapes.Shape(cut));
        }

        // Each mark by itself for what it looks like; all of them together for where they stand when they are stacked.
        var parts = new LetterPart?[letter.Marks.Count];
        var glyphsOf = new List<PlacedGlyph>[parts.Length];
        for (int m = 0; m < parts.Length; m++)
        {
            float line = 0, origin = 0;
            glyphsOf[m] = Has(letter.Marks[m]) ? Added([m], out line, out origin) : [];
            parts[m] = glyphsOf[m].Count > 0 ? Part(letter.Marks[m], glyphsOf[m], line, origin) : null;
        }

        if (parts.Length > 1 && parts.All(p => p is not null))
        {
            var stacked = Added([.. Enumerable.Range(0, parts.Length)], out float line, out float origin);
            if (stacked.Count == glyphsOf.Sum(g => g.Count))
            {
                for (int m = 0; m < parts.Length; m++)
                {
                    var mine = new List<PlacedGlyph>();
                    foreach (var g in glyphsOf[m])
                    {
                        int k = stacked.FindIndex(s => s.Glyph == g.Glyph);
                        if (k >= 0)
                        {
                            mine.Add(stacked[k]);
                            stacked.RemoveAt(k);
                        }
                    }

                    parts[m] = mine.Count > 0 && Part(letter.Marks[m], mine, line, origin) is { } placed ? placed : parts[m];
                }
            }
            else
            {
                // The font draws them as one: the later one a little further from the letter.
                for (int m = 1; m < parts.Length; m++)
                {
                    parts[m] = parts[m]! with { Y = parts[m]!.Y + (parts[m]!.Y > 0.2 ? 0.2 : -0.2) * m };
                }
            }
        }

        return parts;
    }
}
