// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Text;
using Idrak.Imaging.Completion;

namespace Idrak.Imaging;

/// <summary>How a proof sheet of a completed or a made font is drawn (<see cref="FontProof"/>).</summary>
public sealed record FontProofOptions
{
    /// <summary>The size of the glyphs in the grid: pixels an em (8 to 1,000; 72 unless set).</summary>
    public float GlyphSize { get; init; } = 72;

    /// <summary>The cells in a row (1 to 200; 16 unless set); a made font's pairs fill a row as wide.</summary>
    public int Columns { get; init; } = 16;

    /// <summary>The most glyphs shown in the grid, the first of them (0, the default: every one).</summary>
    public int Most { get; init; }

    /// <summary>Whether the characters the font already had are shown beside the new ones (true unless set).</summary>
    public bool Own { get; init; } = true;

    /// <summary>
    /// The lines of text set under the grid; null: the library's sample lines for the letters and marks a font was completed
    /// with, or the characters a font was made of; empty: none.
    /// </summary>
    public IReadOnlyList<string>? Text { get; init; }

    /// <summary>The sizes the lines are set in: pixels an em each (64 and 24 unless set).</summary>
    public IReadOnlyList<float> TextSizes { get; init; } = [64, 24];

    /// <summary>The threads cells are drawn on (0: <see cref="ComputeResources.MaxCpuThreads"/>); the sheet is the same on any number.</summary>
    public int Threads { get; init; }

    internal void Check()
    {
        if (!(GlyphSize is >= 8 and <= 1000))
        {
            throw new ArgumentOutOfRangeException(nameof(GlyphSize), GlyphSize, "A proof's glyphs are 8 to 1,000 pixels an em.");
        }

        if (Columns is < 1 or > 200)
        {
            throw new ArgumentOutOfRangeException(nameof(Columns), Columns, "A proof has 1 to 200 cells a row.");
        }

        ArgumentOutOfRangeException.ThrowIfNegative(Most);
        ArgumentNullException.ThrowIfNull(TextSizes);
        foreach (float size in TextSizes)
        {
            if (!(size is >= 6 and <= 1000))
            {
                throw new ArgumentOutOfRangeException(nameof(TextSizes), size, "A proof's text is 6 to 1,000 pixels an em.");
            }
        }

        ArgumentOutOfRangeException.ThrowIfNegative(Threads);
    }
}

/// <summary>
/// A picture to judge a font by. A completed font's: every wanted character in a grid, in code point order, each joining form in a
/// cell of its own, what the font had on white and what it was given on a tint that says how (found grey, composed green,
/// taken blue, drawn orange), a mark on the dotted circle, then the ligatures; under it lines of text in the completed
/// font, large and small, its new glyphs in blue among the font's own in black. A font made of written glyphs: each glyph's
/// ink as it was written, in blue, and beside it the font's own glyph at the same size on the same line, in black (what
/// differs between the two was lost or changed in the making), then the text. Numbers that agree do not make a letter
/// readable: a font is looked at.
/// </summary>
public static class FontProof
{
    private const int DottedCircle = 0x25CC;

    private static readonly float[] ByteLevels = MakeLevels();

    private static float[] MakeLevels()
    {
        var levels = new float[256];
        for (int i = 0; i < levels.Length; i++)
        {
            levels[i] = i / 255f;
        }

        return levels;
    }

    // What a cell shows: a glyph, or a text (a mark on the dotted circle), and how it came to be there.
    private readonly record struct Cell(int Glyph, string? Text, FontCompletionWay Way);

    /// <summary>The sheet of <paramref name="completion"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size or a number of cells no sheet can have.</exception>
    public static ImageData Draw(FontCompletion completion, FontProofOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(completion);
        options ??= new FontProofOptions();
        options.Check();
        var face = completion.Face;
        var cells = Cells(completion, options);
        var (cellWidth, cellHeight, _, margin) = Measures(options);
        int columns = Math.Min(options.Columns, Math.Max(1, cells.Count)), rows = (cells.Count + columns - 1) / columns;
        return Sheet(face, options, options.Text ?? Samples(completion), rows * cellHeight, (planes, width, parallel) =>
            Parallel.For(0, cells.Count, parallel, i => DrawCell(face, cells[i], options.GlyphSize, planes, width, margin + i % columns * cellWidth, margin + i / columns * cellHeight, cellWidth, cellHeight)));
    }

    /// <summary>The sheet of <paramref name="font"/>, made of <paramref name="glyphs"/> (the ones its maker was given, in that order).</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size or a number of cells no sheet can have.</exception>
    public static ImageData Draw(MadeFont font, IReadOnlyList<LabelledGlyph> glyphs, FontProofOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(font);
        ArgumentNullException.ThrowIfNull(glyphs);
        options ??= new FontProofOptions();
        options.Check();
        var (_, _, room, margin) = Measures(options);
        float gap = options.GlyphSize * 0.14f;
        var rows = PairRows(font, glyphs, options, room, gap);
        return Sheet(font.Face, options, options.Text ?? [Characters(font)], rows.Count == 0 ? 0 : rows[^1].Top + rows[^1].Height, (planes, width, parallel) =>
            Parallel.For(0, rows.Count, parallel, i => DrawPairs(font.Face, rows[i], options.GlyphSize, gap, planes, width, margin, margin, room)));
    }

    // A cell's size, how wide the grid and the text are, and the space around them.
    private static (int CellWidth, int CellHeight, int Room, int Margin) Measures(FontProofOptions options)
    {
        int width = (int)MathF.Ceiling(options.GlyphSize * 1.45f);
        return (width, (int)MathF.Ceiling(options.GlyphSize * 1.8f), Math.Max(options.Columns * width, 640), Math.Max(4, width / 8));
    }

    // A sheet: a grid of a height drawn by `grid` (into the planes, a margin in from their left and top), and the lines of
    // text under it in every size.
    private static ImageData Sheet(IFontFace face, FontProofOptions options, IReadOnlyList<string> lines, int gridHeight, Action<byte[][], int, ParallelOptions> grid)
    {
        var (_, _, room, margin) = Measures(options);
        var blocks = new List<TextBlock>();
        foreach (string line in lines)
        {
            foreach (float size in options.TextSizes)
            {
                blocks.Add(TextLayout.Layout(line, new TextStyle(face, size) { LineSpacing = 1.25f, FontCompletion = FontCompletionOptions.Off }, room));
            }
        }

        // A line's marks may stand higher (or hang lower) than the font says its lines are: each block has the room its ink takes.
        var ink = blocks.Select(InkOf).ToArray();
        int textHeight = ink.Sum(b => b.Above + b.Below + margin), width = room + 2 * margin, height = gridHeight + textHeight + 3 * margin;
        var planes = new byte[3][];
        for (int c = 0; c < 3; c++)
        {
            planes[c] = new byte[checked(width * height)];
            planes[c].AsSpan().Fill(255);
        }

        var parallel = new ParallelOptions { MaxDegreeOfParallelism = options.Threads > 0 ? options.Threads : ComputeResources.MaxCpuThreads };
        grid(planes, width, parallel);

        int added = (face as CompletedFontFace)?.Inner.GlyphCount ?? face.GlyphCount, top = gridHeight + 2 * margin;
        var tops = new int[blocks.Count];
        for (int b = 0; b < blocks.Count; b++)
        {
            tops[b] = top;
            top += ink[b].Above + ink[b].Below + margin;
        }

        Parallel.For(0, blocks.Count, parallel, b => DrawBlock(blocks[b], added, planes, width, height, margin, tops[b], b + 1 < blocks.Count ? tops[b + 1] : height, ink[b].Above));
        return new ImageData(planes, height, width, ByteLevels);
    }

    // A row of a made font's pairs: where it starts, how tall it is and how far down its baseline lies; each pair's ink, the
    // font's glyph and where the pair starts across.
    private sealed record PairRow(int Top, int Height, float Baseline, List<(LabelledGlyph Ink, int Glyph, float X)> Pairs);

    // The pairs in rows, as many in each as fit, each row as tall as its glyphs need.
    private static List<PairRow> PairRows(MadeFont font, IReadOnlyList<LabelledGlyph> glyphs, FontProofOptions options, int room, float gap)
    {
        var rows = new List<PairRow>();
        var row = new List<(LabelledGlyph Ink, int Glyph, float X)>();
        float size = options.GlyphSize, unit = size / font.Metrics.UnitsPerEm, x = 0;
        int top = 0;
        void EndRow()
        {
            float above = 0, below = 0;
            foreach (var (ink, glyph, _) in row)
            {
                float scale = size / ink.Size;
                var (_, y0, _, y1) = BoundsOf(font.Face, glyph);
                above = Math.Max(above, Math.Max((ink.Baseline - ink.Box.Y) * scale, y1 * unit));
                below = Math.Max(below, Math.Max((ink.Box.Bottom - ink.Baseline) * scale, -y0 * unit));
            }

            int height = (int)MathF.Ceiling(above + below + 2 * gap);
            rows.Add(new PairRow(top, height, above + gap / 2, row));
            (top, x, row) = (top + height, 0, []);
        }

        var pairs = Pairs(font, glyphs);
        foreach (var (ink, glyph) in options.Most > 0 ? pairs.Take(options.Most) : pairs)
        {
            var (x0, _, x1, _) = BoundsOf(font.Face, glyph);
            float width = ink.Box.Width * size / ink.Size + (x1 - x0) * unit + gap;
            if (row.Count > 0 && x + width > room)
            {
                EndRow();
            }

            row.Add((ink, glyph, x));
            x += width + 3 * gap;
        }

        if (row.Count > 0)
        {
            EndRow();
        }

        return rows;
    }

    private static (float X0, float Y0, float X1, float Y1) BoundsOf(IFontFace face, int glyph)
    {
        var outline = face.Outline(glyph);
        return outline.IsEmpty ? (0, 0, 0, 0) : outline.Bounds();
    }

    // Each made glyph with the glyph found on the page it was made from: the one its maker says, else both lists run in the
    // order they were found.
    private static IEnumerable<(LabelledGlyph Ink, int Glyph)> Pairs(MadeFont font, IReadOnlyList<LabelledGlyph> glyphs)
    {
        int next = 0;
        foreach (var made in font.Glyphs)
        {
            if (made.Source is { } source && (uint)source < (uint)glyphs.Count)
            {
                yield return (glyphs[source], made.Glyph);
                continue;
            }

            while (next < glyphs.Count && (glyphs[next].Text != made.Text || glyphs[next].Form != made.Form))
            {
                next++;
            }

            if (next == glyphs.Count)
            {
                yield break;
            }

            yield return (glyphs[next++], made.Glyph);
        }
    }

    // The characters a font was made of, in order (marks aside), in lines a sheet holds.
    private static string Characters(MadeFont font)
    {
        var text = new StringBuilder();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var glyph in font.Glyphs)
        {
            if (!UnicodeText.IsMark(glyph.Text.EnumerateRunes().First().Value) && seen.Add(glyph.Text))
            {
                text.Append(glyph.Text).Append(' ');
            }
        }

        return text.ToString();
    }

    private static void DrawPairs(IFontFace face, PairRow row, float size, float gap, byte[][] planes, int stride, int left, int down, int width)
    {
        var written = ArrayPool<float>.Shared.Rent(width * row.Height);
        var made = ArrayPool<float>.Shared.Rent(width * row.Height);
        try
        {
            var blue = written.AsSpan(0, width * row.Height);
            var black = made.AsSpan(0, width * row.Height);
            blue.Clear();
            black.Clear();
            var rasterizer = OutlineRasterizers.Get();
            float unit = size / face.Metrics.UnitsPerEm;
            foreach (var (ink, glyph, x) in row.Pairs)
            {
                Ink(blue, width, row.Height, ink, size, x, row.Baseline);
                rasterizer.Fill(face.Outline(glyph), unit, x + ink.Box.Width * size / ink.Size + gap - BoundsOf(face, glyph).X0 * unit, row.Baseline, black, width, row.Height);
            }

            Lay(blue, black, planes, stride, left, down + row.Top, width, row.Height);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(written);
            ArrayPool<float>.Shared.Return(made);
        }
    }

    // A glyph's ink at the sheet's size, its left edge at `left`: each pixel the mean of the ink it covers.
    private static void Ink(Span<float> to, int width, int height, LabelledGlyph glyph, float size, float left, float baseline)
    {
        double scale = glyph.Size / size, top = baseline - (glyph.Baseline - glyph.Box.Y) / scale;
        int x0 = (int)Math.Floor(left), x1 = (int)Math.Ceiling(left + glyph.Box.Width / scale), y0 = (int)Math.Floor(top), y1 = (int)Math.Ceiling(top + glyph.Box.Height / scale);
        for (int y = Math.Max(0, y0); y < Math.Min(height, y1); y++)
        {
            for (int x = Math.Max(0, x0); x < Math.Min(width, x1); x++)
            {
                double sum = 0, area = 0;
                double sx0 = (x - left) * scale, sx1 = sx0 + scale, sy0 = (y - top) * scale, sy1 = sy0 + scale;
                for (int sy = (int)Math.Floor(sy0); sy < sy1; sy++)
                {
                    double h = Math.Min(sy + 1, sy1) - Math.Max(sy, sy0);
                    for (int sx = (int)Math.Floor(sx0); sx < sx1; sx++)
                    {
                        double part = h * (Math.Min(sx + 1, sx1) - Math.Max(sx, sx0));
                        area += part;
                        sum += (uint)sx < (uint)glyph.Ink.Width && (uint)sy < (uint)glyph.Ink.Height ? part * glyph.Ink.Row(sy)[sx] : 0;
                    }
                }

                ref float at = ref to[y * width + x];
                at = Math.Max(at, (float)(sum / area));
            }
        }
    }

    // How far a block's ink stands over its top, and how far below it it ends (its own height at least).
    private static (int Above, int Below) InkOf(TextBlock block)
    {
        float above = 0, below = block.Height;
        foreach (var line in block.Lines)
        {
            foreach (var g in line.Glyphs)
            {
                var outline = g.Font.Outline(g.Glyph);
                if (!outline.IsEmpty)
                {
                    var (_, minY, _, maxY) = outline.Bounds();
                    (above, below) = (Math.Max(above, maxY * g.Scale - g.Y), Math.Max(below, g.Y - minY * g.Scale));
                }
            }
        }

        return ((int)MathF.Ceiling(above) + 1, (int)MathF.Ceiling(below) + 1);
    }

    private static List<Cell> Cells(FontCompletion completion, FontProofOptions options)
    {
        var cells = new List<Cell>();
        bool circle = completion.Face.Glyph(DottedCircle) > 0;
        foreach (var character in completion.Characters)
        {
            foreach (var glyph in character.Glyphs)
            {
                if (glyph.Way is FontCompletionWay.LeftOut or FontCompletionWay.Blank || (glyph.Way == FontCompletionWay.Present && !options.Own) || completion.Face.Outline(glyph.Glyph).IsEmpty)
                {
                    continue;
                }

                bool mark = circle && UnicodeText.IsMark(character.CodePoint);
                cells.Add(new Cell(glyph.Glyph, mark ? char.ConvertFromUtf32(DottedCircle) + character.Text : null, glyph.Way));
            }
        }

        foreach (var ligature in completion.Ligatures)
        {
            foreach (var glyph in ligature.Glyphs)
            {
                if (glyph.Glyph > 0 && (glyph.Way != FontCompletionWay.Present || options.Own))
                {
                    cells.Add(new Cell(glyph.Glyph, null, glyph.Way));
                }
            }
        }

        return options.Most > 0 && cells.Count > options.Most ? cells[..options.Most] : cells;
    }

    // The sample lines of the groups whose letters or marks were wanted.
    private static List<string> Samples(FontCompletion completion)
    {
        var lines = new List<string>();
        foreach (var group in CompletionData.Library.Layouts)
        {
            if (completion.Characters.Any(c => c.CodePoint != DottedCircle && (group.Letters.Contains(c.CodePoint) || group.Marks.Contains(c.CodePoint))))
            {
                lines.AddRange(group.Samples);
            }
        }

        return lines;
    }

    private static (byte R, byte G, byte B) Tint(FontCompletionWay way) => way switch
    {
        FontCompletionWay.Present => (255, 255, 255),
        FontCompletionWay.Found => (232, 232, 236),
        FontCompletionWay.Composed => (221, 243, 221),
        FontCompletionWay.Taken => (219, 233, 250),
        _ => (253, 233, 210),
    };

    private static void DrawCell(IFontFace face, Cell cell, float size, byte[][] planes, int stride, int left, int top, int width, int height)
    {
        int inner = width - 2, tall = height - 2;
        var rent = ArrayPool<float>.Shared.Rent(inner * tall);
        try
        {
            var coverage = rent.AsSpan(0, inner * tall);
            coverage.Clear();
            var rasterizer = OutlineRasterizers.Get();
            float scale = size / face.Metrics.UnitsPerEm, baseline = tall * 0.62f;
            if (cell.Text is { } text)
            {
                var line = TextLayout.Layout(text, new TextStyle(face, size) { FontCompletion = FontCompletionOptions.Off }, float.PositiveInfinity, TextAlignment.Left).Lines[0];
                float high = 1, low = 1;
                foreach (var g in line.Glyphs)
                {
                    var outline = face.Outline(g.Glyph);
                    if (!outline.IsEmpty)
                    {
                        var (_, minY, _, maxY) = outline.Bounds();
                        (high, low) = (Math.Max(high, maxY * g.Scale + line.Baseline - g.Y), Math.Max(low, g.Y - line.Baseline - minY * g.Scale));
                    }
                }

                // One that reaches past the cell is shown smaller.
                float share = Math.Min(1, Math.Min((baseline - 2) / high, (tall - baseline - 2) / low)), x = inner / 2f - (line.Left + line.Width / 2) * share;
                foreach (var g in line.Glyphs)
                {
                    rasterizer.Fill(face.Outline(g.Glyph), g.Scale * share, x + g.X * share, baseline + (g.Y - line.Baseline) * share, coverage, inner, tall);
                }
            }
            else
            {
                // Centred on its ink; one wider or taller than the cell is shown smaller.
                var outline = face.Outline(cell.Glyph);
                var (minX, minY, maxX, maxY) = outline.Bounds();
                scale = Math.Min(scale, Math.Min((inner - 4) / Math.Max(1f, maxX - minX), Math.Min((baseline - 2) / Math.Max(1f, maxY), (tall - baseline - 2) / Math.Max(1f, -minY))));
                rasterizer.Fill(outline, scale, inner / 2f - (minX + maxX) / 2 * scale, baseline, coverage, inner, tall);
            }

            var (r, g2, b) = Tint(cell.Way);
            Blend(coverage, inner, tall, planes, stride, left, top, (r, g2, b), (0, 0, 0), (int)baseline);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rent);
        }
    }

    // Ink over paper, a hairline under the baseline.
    private static void Blend(ReadOnlySpan<float> coverage, int width, int height, byte[][] planes, int stride, int left, int top, (byte R, byte G, byte B) paper, (byte R, byte G, byte B) ink,
        int guide)
    {
        ReadOnlySpan<byte> under = [paper.R, paper.G, paper.B], over = [ink.R, ink.G, ink.B];
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < height; y++)
            {
                var from = coverage.Slice(y * width, width);
                var to = planes[c].AsSpan((top + y) * stride + left, width);
                float back = y == guide ? under[c] * 0.88f : under[c];
                for (int x = 0; x < to.Length; x++)
                {
                    to[x] = (byte)(back + (over[c] - back) * Math.Min(1f, from[x]) + 0.5f);
                }
            }
        }
    }

    private static void DrawBlock(TextBlock block, int firstAdded, byte[][] planes, int width, int height, int left, int top, int bottom, int above)
    {
        int tall = Math.Min(bottom, height) - top;
        var own = ArrayPool<float>.Shared.Rent(width * tall);
        var given = ArrayPool<float>.Shared.Rent(width * tall);
        try
        {
            var black = own.AsSpan(0, width * tall);
            var blue = given.AsSpan(0, width * tall);
            black.Clear();
            blue.Clear();
            var rasterizer = OutlineRasterizers.Get();
            foreach (var line in block.Lines)
            {
                foreach (var g in line.Glyphs)
                {
                    rasterizer.Fill(g.Font.Outline(g.Glyph), g.Scale, left + g.X, above + g.Y, g.Glyph >= firstAdded ? blue : black, width, tall);
                }
            }

            Lay(blue, black, planes, width, 0, top, width, tall);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(own);
            ArrayPool<float>.Shared.Return(given);
        }
    }

    // Two inks over the paper, one blue and one black over it, into a part of the planes.
    private static void Lay(ReadOnlySpan<float> blue, ReadOnlySpan<float> black, byte[][] planes, int stride, int left, int top, int width, int height)
    {
        ReadOnlySpan<float> tint = [20, 60, 190];
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < height; y++)
            {
                var to = planes[c].AsSpan((top + y) * stride + left, width);
                var under = blue.Slice(y * width, width);
                var over = black.Slice(y * width, width);
                for (int x = 0; x < to.Length; x++)
                {
                    float value = to[x] + (tint[c] - to[x]) * Math.Min(1f, under[x]);
                    to[x] = (byte)(value * (1 - Math.Min(1f, over[x])) + 0.5f);
                }
            }
        }
    }
}
