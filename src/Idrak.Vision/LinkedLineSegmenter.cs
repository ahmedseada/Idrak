// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Imaging;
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
/// <item>A page of small letters (<see cref="LineSegmentationOptions.SmallLetters"/>) is enlarged first, and its lines are cut
/// from the enlarged one; their boxes stay in the page's own pixels.</item>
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

    // A page is enlarged by no more than this, to no more pixels than that; by less than LeastEnlarged it is not worth it.
    private const double MostEnlarged = 4, MostPixels = 1 << 26, LeastEnlarged = 1.1;

    // The letters' height is told from at least this many parts of this many pixels' height.
    private const int FewestParts = 8, LowestLetter = 3, LargestPoint = 5;

    /// <inheritdoc />
    public string Name => TextLineSegmenters.Linked;

    /// <inheritdoc />
    public PageLines Find(ImageData page, LineSegmentationOptions options)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(options);
        Validate(options);
        options = options.Regions.Count == 0 ? options : options with { Regions = LineRegions.Near(options.Regions, page.Width, page.Height) };
        var sheet = Sheet.Of(page, options.Regions.Count > 0 && options.Sureness is not null);   // grey once: the lines are cut from it
        return options.Turns ? PageTurns.Look(sheet, options, Standing) : Standing(sheet, options, null);
    }

    // The lines of a page as it stands, those of the places the caller names with them; side: what of it lies on its side (then no
    // lines, when all of it does).
    private static PageLines Standing(Sheet sheet, LineSegmentationOptions options, SideLook? side)
    {
        var grey = sheet.Grey;
        var found = FindAll(grey, grey.Pixels, options, side);
        return options.Regions.Count == 0 || side is { Whole: true } ? found
            : options.Sureness is not null ? LinePlaces.Look(sheet, found, options, (place, own) => FindAll(place, place.Pixels, own, null))
            : LineRegions.Look(grey.Width, grey.Height, grey.Pixels, found, options, (place, own) => FindAll(place, place.Pixels, own, null));
    }

    private static PageLines FindAll(ImageData page, float[] grey, LineSegmentationOptions options, SideLook? side)
    {
        var lines = Find(grey, page.Width, page.Height, options, options.SmallLetters, 1, side, out double letter);
        if (lines is not null)
        {
            return lines;
        }

        double scale = Math.Min(Math.Min(MostEnlarged, options.EnlargedLetters / letter), Math.Sqrt(MostPixels / ((double)page.Width * page.Height)));
        if (scale < LeastEnlarged)
        {
            return Find(grey, page.Width, page.Height, options, 0, 1, null, out _)! with { LetterHeight = letter };
        }

        var larger = PillowImageOps.Resize(new ImageData(grey, 1, page.Height, page.Width), (int)Math.Round(page.Width * scale), (int)Math.Round(page.Height * scale));
        lines = Find(larger.Pixels, larger.Width, larger.Height, options, 0, scale, null, out _)!;
        double across = larger.Width / (double)page.Width, down = larger.Height / (double)page.Height;
        return new PageLines([.. lines.Lines.Select(Back)], lines.Skew) { Enlarged = scale, LetterHeight = letter };

        // The line's box in the page's own pixels.
        PageLine Back(PageLine l)
        {
            int x = (int)(l.X / across), y = (int)(l.Y / down);
            return l with
            {
                X = x, Y = y, Width = Math.Min(page.Width, (int)Math.Ceiling((l.X + l.Width) / across)) - x, Height = Math.Min(page.Height, (int)Math.Ceiling((l.Y + l.Height) / down)) - y,
            };
        }
    }

    // The lines of a grey page (enlarged: how many times larger than the page this picture of it is); null when its letters are
    // lower than small pixels (their height is letter).
    private static PageLines? Find(float[] grey, int width, int height, LineSegmentationOptions options, double small, double enlarged, SideLook? side, out double letter)
    {
        int pixels = width * height;
        byte[] levels = ArrayPool<byte>.Shared.Rent(pixels), dark = ArrayPool<byte>.Shared.Rent(pixels), light = ArrayPool<byte>.Shared.Rent(pixels);
        try
        {
            Levels(grey, levels);
            bool tinted = LineInk.Fill(levels.AsSpan(0, pixels), width, height, options, dark.AsSpan(0, pixels), light.AsSpan(0, pixels), out float paper, enlarged);
            List<InkPart> ink = tinted ? [.. Parts(dark), .. Parts(light)] : Parts(dark);
            var letters = ink.FindAll(p => p.Height >= LowestLetter && !IsPoint(p));
            letter = letters.Count < FewestParts ? 0 : LineLinker.TypicalHeight(CollectionsMarshal.AsSpan(letters), height, LowestLetter);
            if (side is not null)
            {
                var look = SideBlocks.Find(ink, width, height, options.Sureness is not null);
                (side.Whole, side.Sure, side.Blocks) = (look.Whole, look.Sure, look.Blocks);
                if (side.Whole)
                {
                    return new PageLines([], 0);
                }
            }

            if (letter > 0 && letter < small)
            {
                return null;
            }

            double slope = options.MaxSkew > 0 ? Slope(ink) : 0, skew = 0;
            if (Math.Abs(slope) * width > LeastTilt)
            {
                skew = Math.Atan(slope) * 180 / Math.PI;
                grey = ProjectionLineSegmenter.Shear(grey, width, height, skew, paper);
                Levels(grey, levels);
                tinted = LineInk.Fill(levels.AsSpan(0, pixels), width, height, options, dark.AsSpan(0, pixels), light.AsSpan(0, pixels), out _, enlarged);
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

                found = [.. found.Where(f => !IsBetween(f, found))];
            }

            return new PageLines(Cut(grey, width, height, InOrder(found, f => (f.Line.Left, f.Line.Top, f.Line.End, f.Line.Bottom), options.RightToLeft), options), skew) { LetterHeight = letter };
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

    // A point of a few pixels, as wide as high and solid: rows of them (contents, fields to fill in) say nothing of the letters' height.
    private static bool IsPoint(InkPart p) => p.Height <= LargestPoint && p.Width >= 0.6 * p.Height && p.Width <= 1.6 * p.Height && p.Ink > 0.6 * p.Width * p.Height;

    // Whether a line is what shows between the strokes of words of the other kind (the ground of a dark bar between light letters,
    // sharper still once the page is enlarged): it lies on them and takes up less room than they do, or as much with more ink.
    private static bool IsBetween((LinePiece Line, bool Light) one, List<(LinePiece Line, bool Light)> found)
    {
        var l = one.Line;
        foreach (var (o, light) in found)
        {
            long room = (long)o.Width * o.Height - (long)l.Width * l.Height;
            if (light != one.Light && (room > 0 || (room == 0 && o.Ink < l.Ink)) && Math.Max(0L, Math.Min(l.End, o.End) - Math.Max(l.Left, o.Left)) * Math.Max(0, Math.Min(l.Bottom, o.Bottom) - Math.Max(l.Top, o.Top)) > 0.7 * l.Width * l.Height)
            {
                return true;
            }
        }

        return false;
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

    /// <summary>Lines in reading order: rows from the top, the lines of one row in the direction the page is read.</summary>
    internal static List<T> InOrder<T>(IEnumerable<T> lines, Func<T, (int Left, int Top, int End, int Bottom)> box, bool rightToLeft)
    {
        var all = lines.Select(l => (Line: l, Box: box(l))).ToList();
        all.Sort((a, b) => Middle(a.Box) != Middle(b.Box) ? Middle(a.Box).CompareTo(Middle(b.Box)) : a.Box.Left.CompareTo(b.Box.Left));
        var ordered = new List<T>(all.Count);
        for (int i = 0; i < all.Count;)
        {
            var first = all[i].Box;
            int end = i + 1;
            while (end < all.Count && Middle(all[end].Box) - Middle(first) < 0.6 * Math.Min(first.Bottom - first.Top, all[end].Box.Bottom - all[end].Box.Top) && Middle(all[end].Box) < first.Bottom)
            {
                end++;
            }

            var row = all.GetRange(i, end - i);
            row.Sort((a, b) => rightToLeft ? b.Box.End != a.Box.End ? b.Box.End.CompareTo(a.Box.End) : a.Box.Top.CompareTo(b.Box.Top)
                : a.Box.Left != b.Box.Left ? a.Box.Left.CompareTo(b.Box.Left) : a.Box.Top.CompareTo(b.Box.Top));
            ordered.AddRange(row.Select(l => l.Line));
            i = end;
        }

        return ordered;

        static float Middle((int Left, int Top, int End, int Bottom) b) => (b.Top + b.Bottom) / 2f;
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

            lines.Add(new PageLine(lines.Count + 1, x0, y0, w, h, image) { Light = light, Turned = l.Turned, QuarterTurns = l.Turned ? 1 : 0 });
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
            : !(options.SmallLetters >= 0) ? $"SmallLetters {options.SmallLetters} (at least 0)"
            : !(options.EnlargedLetters > 0) ? $"EnlargedLetters {options.EnlargedLetters} (above 0)"
            : options.Regions.FirstOrDefault(r => !(r.InkContrast is > 0 and < 1 && r.LeastLength >= 0 && r.ShortestKept >= 0)) is { } wrong ? $"Regions: {wrong} (InkContrast between 0 and 1, LeastLength and ShortestKept at least 0)"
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
