// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// "linked" (<see cref="TextLineSegmenters.Linked"/>): page → lines by linking the parts of its ink that stand beside each
/// other. Where "projection" cuts the whole width of a page at its empty rows, this one finds every line by itself, so what
/// stands side by side stays apart: the cells of a table, the columns of a page, the parts of a page's head and foot.
/// <list type="bullet">
/// <item>Ink is what is darker than the ground around it (<see cref="LineSegmentationOptions.InkContrast"/>), so print on a
/// tint or in a pale colour is found and a pale picture behind the text is not; on tinted and dark ground light words are
/// found too, and given as dark on light (<see cref="LineSegmentationOptions.LightAsDark"/>).</item>
/// <item>The page's tilt is measured by the feet of its letters and undone.</item>
/// <item>Long thin lines (rules, frames, the lines of a table) are taken out, and no line of text goes through an upright one.</item>
/// <item>Parts of one size beside each other on a row make a line; the gap between two pieces of a row is a wide space when
/// words of the next row run across it, and a column's when it goes on there.</item>
/// <item>Smaller print makes lines of its own; what stands alone is a mark of its line (dots, vowel marks, points).</item>
/// <item>Words up the side of the page are found with rows and columns changed over (<see cref="PageLine.Turned"/>).</item>
/// </list>
/// Lines come row by row from the top, those of one row from the left, or from the right
/// (<see cref="LineSegmentationOptions.RightToLeft"/>). No script, language or kind of page is assumed. Words along a curve (the
/// ring of a stamp) make no line.
/// </summary>
public sealed class LinkedLineSegmenter : ITextLineSegmenter
{
    // Parts of fewer pixels are noise.
    private const int SmallestPart = 4;

    // A tilt under this many pixels across the page moves no row.
    private const double LeastTilt = 1.5;

    /// <inheritdoc />
    public string Name => TextLineSegmenters.Linked;

    /// <inheritdoc />
    public PageLines Find(ImageData page, LineSegmentationOptions options)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(options);
        Validate(options);
        int width = page.Width, height = page.Height, pixels = width * height;
        var grey = Foreground.Grey(page);                                                 // grey once: the lines are cut from it
        byte[] levels = ArrayPool<byte>.Shared.Rent(pixels), dark = ArrayPool<byte>.Shared.Rent(pixels), light = ArrayPool<byte>.Shared.Rent(pixels);
        try
        {
            Levels(grey, levels);
            bool tinted = LineInk.Fill(levels.AsSpan(0, pixels), width, height, options, dark.AsSpan(0, pixels), light.AsSpan(0, pixels), out float paper);
            double slope = options.MaxSkew > 0 ? Slope(tinted ? [.. Parts(dark), .. Parts(light)] : Parts(dark)) : 0, skew = 0;
            if (Math.Abs(slope) * width > LeastTilt)
            {
                skew = Math.Atan(slope) * 180 / Math.PI;
                grey = ProjectionLineSegmenter.Shear(grey, width, height, skew, paper);
                Levels(grey, levels);
                tinted = LineInk.Fill(levels.AsSpan(0, pixels), width, height, options, dark.AsSpan(0, pixels), light.AsSpan(0, pixels), out _);
            }

            var found = new List<(LinePiece Line, bool Light)>();
            foreach (var l in Lines(dark))
            {
                found.Add((l, false));
            }

            if (tinted)
            {
                foreach (var l in Lines(light))
                {
                    found.Add((l, true));
                }
            }

            return new PageLines(Cut(grey, width, height, InOrder(found, options.RightToLeft), options), skew);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(levels);
            ArrayPool<byte>.Shared.Return(dark);
            ArrayPool<byte>.Shared.Return(light);
        }

        List<InkPart> Parts(byte[] mask) => LineInk.Parts(mask.AsSpan(0, pixels), width, height, SmallestPart);

        double Slope(List<InkPart> parts) => LineLinker.Slope(CollectionsMarshal.AsSpan(parts), width, height, Math.Tan(options.MaxSkew * Math.PI / 180),
            Math.Tan(options.SkewStep * Math.PI / 180) / 2, options.MinSkewGain);

        List<LinePiece> Lines(byte[] mask)
        {
            var parts = Parts(mask);
            if (parts.Count == 0)
            {
                return [];
            }

            float letter = LineLinker.TypicalHeight(CollectionsMarshal.AsSpan(parts), height);
            var walls = LineInk.TakeRules(mask.AsSpan(0, pixels), width, height, Math.Max(12, (int)(options.RuleHeight * letter)), Math.Max(24, (int)(options.RuleWidth * letter)), letter);
            var lines = new LineLinker(Parts(mask), walls, width, height, letter, options).Lines();
            lines.RemoveAll(l => IsGround(mask, width, height, l));
            return lines;
        }
    }

    // Whether what stands around a line is mostly its own ink: then it is the ground between light strokes (or the inside of
    // a picture), not words.
    private static bool IsGround(byte[] mask, int width, int height, LinePiece l)
    {
        int left = Math.Max(0, l.Left - 2), right = Math.Min(width - 1, l.End + 1), top = Math.Max(0, l.Top - 2), bottom = Math.Min(height - 1, l.Bottom + 1);
        int across = right - left + 1, down = bottom - top + 1;
        int ink = 2 * across - mask.AsSpan(top * width + left, across).Count((byte)0) - mask.AsSpan(bottom * width + left, across).Count((byte)0);
        for (int y = top; y <= bottom; y++)
        {
            ink += (mask[y * width + left] != 0 ? 1 : 0) + (mask[y * width + right] != 0 ? 1 : 0);
        }

        return ink > across + down;                                                       // over half of the 2 x (across + down) pixels around it
    }

    /// <inheritdoc />
    public override string ToString() => "parts of ink linked beside each other into lines: cells, columns and the parts of a head apart, light words on dark ground, smaller print, text up the side";

    private static void Levels(float[] grey, byte[] levels)
    {
        for (int i = 0; i < grey.Length; i++)
        {
            levels[i] = (byte)(Math.Clamp(grey[i], 0f, 1f) * 255f + 0.5f);
        }
    }

    // Rows from the top, the lines of one row in the direction the page is read.
    private static List<(LinePiece Line, bool Light)> InOrder(List<(LinePiece Line, bool Light)> lines, bool rightToLeft)
    {
        lines.Sort((a, b) => a.Line.Middle != b.Line.Middle ? a.Line.Middle.CompareTo(b.Line.Middle) : a.Line.Left.CompareTo(b.Line.Left));
        var ordered = new List<(LinePiece Line, bool Light)>(lines.Count);
        for (int i = 0; i < lines.Count;)
        {
            var first = lines[i].Line;
            int end = i + 1;
            while (end < lines.Count && lines[end].Line.Middle - first.Middle < 0.6 * Math.Min(first.Height, lines[end].Line.Height) && lines[end].Line.Middle < first.Bottom)
            {
                end++;
            }

            var row = lines.GetRange(i, end - i);
            row.Sort((a, b) => rightToLeft ? b.Line.End != a.Line.End ? b.Line.End.CompareTo(a.Line.End) : a.Line.Top.CompareTo(b.Line.Top)
                : a.Line.Left != b.Line.Left ? a.Line.Left.CompareTo(b.Line.Left) : a.Line.Top.CompareTo(b.Line.Top));
            ordered.AddRange(row);
            i = end;
        }

        return ordered;
    }

    // Each line cut out with its padding; light words turned into dark ones, words up the side laid level.
    private static List<PageLine> Cut(float[] grey, int width, int height, List<(LinePiece Line, bool Light)> found, LineSegmentationOptions options)
    {
        var lines = new List<PageLine>(found.Count);
        foreach (var (l, light) in found)
        {
            int pad = Math.Max(options.MinPadding, (int)Math.Round(options.Padding * (l.Turned ? l.Width : l.Height)));
            int x0 = Math.Max(0, l.Left - pad), x1 = Math.Min(width, l.End + pad), y0 = Math.Max(0, l.Top - pad), y1 = Math.Min(height, l.Bottom + pad), w = x1 - x0, h = y1 - y0;
            var crop = new float[w * h];
            for (int y = y0; y < y1; y++)
            {
                Array.Copy(grey, y * width + x0, crop, (y - y0) * w, w);
            }

            if (light && options.LightAsDark)
            {
                for (int i = 0; i < crop.Length; i++)
                {
                    crop[i] = 1f - crop[i];
                }
            }

            ImageData image;
            if (l.Turned)
            {
                var level = new float[crop.Length];                                        // a quarter turn clockwise: words that run up the page read across
                for (int y = 0; y < w; y++)
                {
                    for (int x = 0; x < h; x++)
                    {
                        level[y * h + x] = crop[(h - 1 - x) * w + y];
                    }
                }

                image = new ImageData(level, 1, w, h);
            }
            else
            {
                image = new ImageData(crop, 1, h, w);
            }

            lines.Add(new PageLine(lines.Count + 1, x0, y0, w, h, image) { Light = light, Turned = l.Turned });
        }

        return lines;
    }

    private static void Validate(LineSegmentationOptions options)
    {
        string? problem = !(options.MaxSkew >= 0 && options.MaxSkew < 45) ? $"MaxSkew {options.MaxSkew} (0 to under 45 degrees)"
            : !(options.SkewStep > 0) ? $"SkewStep {options.SkewStep} (above 0)"
            : !(options.MinSkewGain >= 1) ? $"MinSkewGain {options.MinSkewGain} (at least 1)"
            : !(options.Padding >= 0) ? $"Padding {options.Padding} (at least 0)"
            : options.MinPadding < 0 ? $"MinPadding {options.MinPadding} (at least 0)"
            : !(options.InkContrast is > 0 and < 1) ? $"InkContrast {options.InkContrast} (between 0 and 1)"
            : !(options.StrokeContrast is > 0 and < 1) ? $"StrokeContrast {options.StrokeContrast} (between 0 and 1)"
            : !(options.LightContrast is > 0 and < 1) ? $"LightContrast {options.LightContrast} (between 0 and 1)"
            : !(options.TintedGround is >= 0 and < 1) ? $"TintedGround {options.TintedGround} (0 to under 1)"
            : !(options.WordGap > 0) ? $"WordGap {options.WordGap} (above 0)"
            : !(options.SpaceGap >= 0) ? $"SpaceGap {options.SpaceGap} (at least 0)"
            : !(options.ColumnGap >= 0) ? $"ColumnGap {options.ColumnGap} (at least 0)"
            : !(options.RuleHeight > 1) ? $"RuleHeight {options.RuleHeight} (above 1)"
            : !(options.RuleWidth > 1) ? $"RuleWidth {options.RuleWidth} (above 1)"
            : options.SmallPrintPasses < 0 ? $"SmallPrintPasses {options.SmallPrintPasses} (at least 0)"
            : null;
        if (problem is not null)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"Line segmentation: {problem}.");
        }
    }
}
