// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// The proof image of a made font: each glyph's ink as it was written, and beside it the font's own glyph at the same size
/// on the same line, in a grid; under them a text set in the font at three sizes. What differs between the two halves of a
/// pair was lost or changed in the making.
/// </summary>
internal static class FontProof
{
    // The size both halves of a pair are drawn at, in pixels per em; the space around, and the text's sizes.
    private const int Em = 72, Gap = 10, Width = 1600;
    private static readonly int[] Sizes = [28, 48, 84];

    // The most pairs shown: the first of them.
    private const int MostPairs = 600;

    /// <summary>The proof of <paramref name="font"/> made of <paramref name="glyphs"/> (in the maker's order), setting <paramref name="text"/> (null: its own characters).</summary>
    public static ImageData Draw(MadeFont font, IReadOnlyList<LabelledGlyph> glyphs, string? text)
    {
        var pairs = Pairs(font, glyphs).Take(MostPairs).ToList();

        // Rows of pairs, as many as fit, each row as tall as its glyphs need.
        var places = new List<(LabelledGlyph Ink, int Glyph, float X, float Baseline)>();
        float unit = Em / (float)font.Metrics.UnitsPerEm, x = Gap, y = Gap;
        var row = new List<(LabelledGlyph Ink, int Glyph, float X)>();
        void EndRow()
        {
            float above = 0, below = 0;
            foreach (var (ink, glyph, _) in row)
            {
                float scale = Em / ink.Size;
                var (_, y0, _, y1) = Bounds(font.Face, glyph);
                above = Math.Max(above, Math.Max((ink.Baseline - ink.Box.Y) * scale, y1 * unit));
                below = Math.Max(below, Math.Max((ink.Box.Bottom - ink.Baseline) * scale, -y0 * unit));
            }

            places.AddRange(row.Select(r => (r.Ink, r.Glyph, r.X, y + above)));
            y += above + below + 2 * Gap;
            x = Gap;
            row.Clear();
        }

        foreach (var (ink, glyph) in pairs)
        {
            var (x0, _, x1, _) = Bounds(font.Face, glyph);
            float width = ink.Box.Width * Em / ink.Size + (x1 - x0) * unit + Gap;
            if (row.Count > 0 && x + width > Width - Gap)
            {
                EndRow();
            }

            row.Add((ink, glyph, x));
            x += width + 3 * Gap;
        }

        if (row.Count > 0)
        {
            EndRow();
        }

        // The text under them.
        text = string.IsNullOrWhiteSpace(text) ? Characters(font) : text.Replace("\\n", "\n", StringComparison.Ordinal);
        var blocks = new List<(TextBlock Block, float Y)>();
        y += Gap;
        foreach (int size in Sizes)
        {
            var block = TextLayout.Layout(text, new TextStyle(font.Face, size), Width - 4 * Gap);
            blocks.Add((block, y));
            y += block.Height + 3 * Gap;
        }

        int height = (int)Math.Ceiling(y);
        float[] written = new float[Width * height], made = new float[Width * height];
        foreach (var (ink, glyph, left, baseline) in places)
        {
            Ink(written, height, ink, left, baseline);
            var (x0, _, _, _) = Bounds(font.Face, glyph);
            float at = left + ink.Box.Width * Em / ink.Size + Gap - x0 * unit;
            OutlineRasterizers.Get(OutlineRasterizers.Coverage).Fill(font.Face.Outline(glyph), unit, at, baseline, made, Width, height);
        }

        foreach (var (block, top) in blocks)
        {
            TextRenderer.Draw(block, 2 * Gap, top, made, Width, height);
        }

        // The page's ink in blue, the font's in black.
        var pixels = new float[3 * Width * height];
        for (int i = 0; i < made.Length; i++)
        {
            float blue = Math.Clamp(written[i], 0, 1), black = 1 - Math.Clamp(made[i], 0, 1);
            pixels[i] = (1 - 0.9f * blue) * black;
            pixels[made.Length + i] = (1 - 0.7f * blue) * black;
            pixels[2 * made.Length + i] = (1 - 0.25f * blue) * black;
        }

        return new ImageData(pixels, 3, height, Width);
    }

    private static (float X0, float Y0, float X1, float Y1) Bounds(IFontFace face, int glyph)
    {
        var outline = face.Outline(glyph);
        return outline.IsEmpty ? (0, 0, 0, 0) : outline.Bounds();
    }

    // Each made glyph with the glyph found on the page it was made from: both lists run in the order they were found.
    private static IEnumerable<(LabelledGlyph Ink, int Glyph)> Pairs(MadeFont font, IReadOnlyList<LabelledGlyph> glyphs)
    {
        int next = 0;
        foreach (var made in font.Glyphs)
        {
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

    // The characters the font was made of, in order, in lines a page holds.
    private static string Characters(MadeFont font)
    {
        var text = new StringBuilder();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var glyph in font.Glyphs)
        {
            bool mark = Rune.GetUnicodeCategory(glyph.Text.EnumerateRunes().First()) is System.Globalization.UnicodeCategory.NonSpacingMark or System.Globalization.UnicodeCategory.EnclosingMark;
            if (!mark && seen.Add(glyph.Text))
            {
                text.Append(glyph.Text).Append(' ');
            }
        }

        return text.ToString();
    }

    // A glyph's ink at the proof's size, its left edge at `left`: each pixel the mean of the ink it covers.
    private static void Ink(float[] to, int height, LabelledGlyph glyph, float left, float baseline)
    {
        double scale = glyph.Size / Em, top = baseline - (glyph.Baseline - glyph.Box.Y) / scale;
        int x0 = (int)Math.Floor(left), x1 = (int)Math.Ceiling(left + glyph.Box.Width / scale), y0 = (int)Math.Floor(top), y1 = (int)Math.Ceiling(top + glyph.Box.Height / scale);
        for (int y = Math.Max(0, y0); y < Math.Min(height, y1); y++)
        {
            for (int x = Math.Max(0, x0); x < Math.Min(Width, x1); x++)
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

                to[y * Width + x] = Math.Max(to[y * Width + x], (float)(sum / area));
            }
        }
    }
}
