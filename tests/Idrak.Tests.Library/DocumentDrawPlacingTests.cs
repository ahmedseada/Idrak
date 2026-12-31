// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Imaging;

// How the page drawer puts images, rules and blended parts on the page's pixels: an image's pixels weighed by how much of
// each lies under a pixel (checked against the sum itself), its mask, its turns and its magnification; upright edges on
// whole pixels, as viewers draw them, or exact; and the page as a group of its own when its parts blend.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentDrawPlacingGroup =
    [
        ("documents drawers: an image shrunk, at its own size, flipped or at a quarter turn is the mean of its pixels under each pixel (the sums themselves), its mask weighing its colours, the same whatever the bands; a turned one within a few levels of them", DocumentImageMeans),
        ("documents drawers: an image magnified a little is read between its pixels, much magnified drawn as blocks, as the options say", DocumentImageMagnified),
        ("documents drawers: upright rectangles, strokes, clips and images on whole pixels: a thin rule is one dark line, a scan's strips and cells that share an edge leave no pale line, a frame keeps its hole; off, each covers exactly its part", DocumentWholePixels),
        ("documents drawers: a page whose parts blend is a group of its own laid over the paper: a screened, lightened or excluded colour over nothing is that colour, over a part it blends with it", DocumentPageGroup),
        ("documents drawers: an image whose mask cannot be read is not drawn and says why", DocumentImageMaskLost),
    ];

    private static byte Ramp(int x, int y, int c) => (byte)((x * 37 + y * 91 + c * 53 + x * y * 7) % 256);

    private static ImageData RampImage(int width, int height, int channels)
    {
        var planes = new byte[channels][];
        for (int c = 0; c < channels; c++)
        {
            planes[c] = new byte[width * height];
            for (int i = 0; i < planes[c].Length; i++)
            {
                planes[c][i] = Ramp(i % width, i / width, c);
            }
        }

        return new ImageData(planes, height, width, [.. Enumerable.Range(0, 256).Select(k => k / 255f)]);
    }

    private static DocumentImage PlacedImage(ImageData pixels, DocumentMatrix placed, ImageData? mask = null) =>
        new(DocumentImage.Raw, pixels.Width, pixels.Height, () => default, () => pixels, () => mask) { Matrix = placed, Box = new DocumentBox(0, 0, 1, 1) };

    private static byte[] PlacedDrawn(DocumentPage page, DocumentDrawOptions options, out IReadOnlyList<DocumentIssue> issues)
    {
        var drawing = DocumentPageDrawers.Draw(page, options);
        issues = drawing.Issues;
        return PdfInterleaved(drawing.Image);
    }

    private static readonly DocumentDrawOptions PlacedOptions = new() { PixelsPerPoint = 1f, WholePixels = true, MaxSmoothMagnification = 2.8f };

    private static void DocumentImageMeans(Device device)
    {
        CpuOnly(device);
        const int W = 24, H = 18;
        var failures = new List<string>();
        foreach (var (what, width, height, channels, masked) in new[] { ("shrunk", 101, 67, 3, false), ("its own size", W, H, 3, false), ("a grey one shrunk a little", 31, 29, 1, false), ("shrunk under a mask", 90, 70, 3, true) })
        {
            var pixels = RampImage(width, height, channels);
            // Half of the image is hidden, and as dark as can be there: none of it may show.
            var mask = masked ? new ImageData([[.. Enumerable.Range(0, width * height).Select(i => (byte)(i % width < 41 ? 0 : 255))]], height, width, [.. Enumerable.Range(0, 256).Select(k => k / 255f)]) : null;
            foreach (var (turn, m) in new (string, DocumentMatrix)[]
                     {
                         ("", new(W, 0, 0, H, 0, 0)), ("flipped ", new(-W, 0, 0, -H, W, H)), ("a quarter turned ", new(0, H, -W, 0, W, 0)), ("a quarter turned back and flipped ", new(0, H, W, 0, 0, 0)),
                     })
            {
                if (m.A == 0 && (width < H || height < W))
                {
                    continue;                                                  // turned, one side is magnified: read between its pixels
                }

                var page = new DocumentPage(0, W, H) { Images = [PlacedImage(pixels, m, mask)] };
                byte[] drawn = PlacedDrawn(page, PlacedOptions, out var issues), cut = PlacedDrawn(page, PlacedOptions with { BandPixels = 1, MinBandRows = 1 }, out _);
                int worst = 0;
                bool quarter = m.A == 0;
                for (int y = 0; y < H; y++)
                {
                    for (int x = 0; x < W; x++)
                    {
                        // The image's box under the pixel, by the matrix turned back.
                        double u0 = quarter ? (m.B > 0 ? y : H - y - 1) / (double)H : (m.A > 0 ? x : W - x - 1) / (double)W, v0 = quarter ? (m.C > 0 ? x : W - x - 1) / (double)W : (m.D > 0 ? y : H - y - 1) / (double)H;
                        double du = 1.0 / (quarter ? H : W), dv = 1.0 / (quarter ? W : H);
                        for (int c = 0; c < 3; c++)
                        {
                            double sum = 0, area = 0, shown = 0;
                            for (int iy = (int)(v0 * height); iy < Math.Min(height, (v0 + dv) * height); iy++)
                            {
                                for (int ix = (int)(u0 * width); ix < Math.Min(width, (u0 + du) * width); ix++)
                                {
                                    double part = Math.Max(0, Math.Min(ix + 1, (u0 + du) * width) - Math.Max(ix, u0 * width)) * Math.Max(0, Math.Min(iy + 1, (v0 + dv) * height) - Math.Max(iy, v0 * height));
                                    double see = mask is null || ix >= 41 ? 1 : 0;
                                    area += part;
                                    shown += part * see;
                                    sum += part * see * Ramp(ix, iy, channels == 1 ? 0 : c);
                                }
                            }

                            double expected = (shown > 0 ? sum / shown : 0) * (shown / area) + 255 * (1 - shown / area);
                            worst = Math.Max(worst, (int)Math.Round(Math.Abs(expected - drawn[3 * (y * W + x) + c])));
                        }
                    }
                }

                if (worst > 1 || issues.Count > 0)
                {
                    failures.Add($"{what}, {turn}{width} x {height}: {worst} levels from the mean; {FontIssues(issues)}");
                }

                if (!drawn.SequenceEqual(cut))
                {
                    failures.Add($"{what}, {turn}: other pixels a row at a time");
                }
            }
        }

        // Turned by a degree about the middle: near the upright one but for the pixels it moves.
        var smooth = new ImageData([[.. Enumerable.Range(0, 120 * 90).Select(i => (byte)(i % 120 + i / 120))]], 90, 120, [.. Enumerable.Range(0, 256).Select(k => k / 255f)]);
        double a = Math.PI / 180, cos = Math.Cos(a), sin = Math.Sin(a);
        DocumentMatrix Placed(double co, double si) => new((float)(W * co), (float)(W * si), (float)(-H * si), (float)(H * co), (float)(W / 2.0 - W / 2.0 * co + H / 2.0 * si), (float)(H / 2.0 - W / 2.0 * si - H / 2.0 * co));
        byte[] straight = PlacedDrawn(new DocumentPage(0, W, H) { Images = [PlacedImage(smooth, Placed(1, 0))] }, PlacedOptions, out _), turned = PlacedDrawn(new DocumentPage(0, W, H) { Images = [PlacedImage(smooth, Placed(cos, sin))] }, PlacedOptions, out _);
        int most = 0;
        for (int y = 2; y < H - 2; y++)
        {
            for (int x = 2; x < W - 2; x++)
            {
                most = Math.Max(most, Math.Abs(straight[3 * (y * W + x)] - turned[3 * (y * W + x)]));
            }
        }

        if (most is 0 or > 4)
        {
            failures.Add($"turned by a degree: {most} levels at most from the upright one, 1 to 4 for a slope of 5 levels a pixel");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void DocumentImageMagnified(Device device)
    {
        CpuOnly(device);
        var two = new ImageData([[0, 255]], 1, 2, [.. Enumerable.Range(0, 256).Select(k => k / 255f)]);
        byte[] Row(float width, float most) => [.. PlacedDrawn(new DocumentPage(0, width, 1f) { Images = [PlacedImage(two, new DocumentMatrix(width, 0, 0, 1, 0, 0))] },
            PlacedOptions with { MaxSmoothMagnification = most, Colour = DocumentDrawColour.Grey }, out _)];

        // Two pixels over eight: blocks past the option, and, within it, read between their middles (at 2 and 6).
        byte[] blocks = Row(8f, 1f), between = Row(8f, 8f), alone = Row(9f, 1f);
        Check(blocks.SequenceEqual(new byte[] { 0, 0, 0, 0, 255, 255, 255, 255 }), $"blocks: {string.Join(' ', blocks)}");
        Check(between.SequenceEqual(new byte[] { 0, 0, 32, 96, 159, 223, 255, 255 }), $"read between: {string.Join(' ', between)}");
        Check(alone.SequenceEqual(new byte[] { 0, 0, 0, 0, 128, 255, 255, 255, 255 }), $"blocks whose edge falls within a pixel: {string.Join(' ', alone)}");
    }

    private static void DocumentWholePixels(Device device)
    {
        CpuOnly(device);
        var failures = new List<string>();
        byte[] Drawn(DocumentPage page, bool whole) => PlacedDrawn(page, PlacedOptions with { WholePixels = whole, Colour = DocumentDrawColour.Grey }, out _);
        string Column(byte[] pixels, int width, int x, int rows) => string.Join(' ', Enumerable.Range(0, rows).Select(y => pixels[y * width + x].ToString(CultureInfo.InvariantCulture)));
        void Is(string what, string got, string expected)
        {
            if (got != expected)
            {
                failures.Add($"{what}: {got}, not {expected}");
            }
        }

        DocumentPath Filled(float x, float y, float w, float h, float level = 0f) => new([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [x, y, x + w, y, x + w, y + h, x, y + h])
        {
            Fill = DocumentFill.NonZero, FillColour = DocumentColour.Grey(level),
        };

        // A rule four tenths of a pixel high, astride two rows; two cells that meet within a pixel; a rule of no height.
        var rule = new DocumentPage(0, 6f, 6f) { Paths = [Filled(1f, 2.8f, 4f, 0.4f)] };
        Is("a thin rule on whole pixels", Column(Drawn(rule, true), 6, 3, 6), "255 255 255 0 255 255");
        Is("a thin rule as it is", Column(Drawn(rule, false), 6, 3, 6), "255 255 204 204 255 255");
        var cells = new DocumentPage(0, 6f, 12f) { Paths = [Filled(0f, 0f, 6f, 5.5f, 0.2f), Filled(0f, 5.5f, 6f, 6.5f, 0.2f)] };
        Is("cells that share an edge", Column(Drawn(cells, true), 6, 3, 12), "51 51 51 51 51 51 51 51 51 51 51 51");
        Check(Drawn(cells, false)[5 * 6 + 3] > 80, "the cells as they are leave a pale line, which this test is about");
        var flat = new DocumentPage(0, 6f, 6f) { Paths = [Filled(1f, 3.2f, 4f, 0f)] };
        Is("a rule of no height", Column(Drawn(flat, true), 6, 3, 6), "255 255 255 0 255 255");

        // Several in one path that turn alike; a frame (its inside turning back) keeps its hole and its own edges.
        var frame = new DocumentPath([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close, OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close],
            [1f, 1f, 9f, 1f, 9f, 9f, 1f, 9f, 2f, 2f, 2f, 8f, 8f, 8f, 8f, 2f]) { Fill = DocumentFill.NonZero, FillColour = DocumentColour.Black };
        Is("a frame", Column(Drawn(new DocumentPage(0, 10f, 10f) { Paths = [frame] }, true), 10, 5, 10), "255 0 255 255 255 255 255 255 0 255");
        var both = new DocumentPath([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close, OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close],
            [1f, 1.4f, 9f, 1.4f, 9f, 1.8f, 1f, 1.8f, 1f, 6.4f, 9f, 6.4f, 9f, 6.8f, 1f, 6.8f]) { Fill = DocumentFill.NonZero, FillColour = DocumentColour.Black };
        Is("two rules in one path", Column(Drawn(new DocumentPage(0, 10f, 10f) { Paths = [both] }, true), 10, 5, 10), "255 0 255 255 255 255 0 255 255 255");

        // A stroke a quarter of a pixel wide on a row's middle.
        var stroke = new DocumentPath([OutlineVerb.Move, OutlineVerb.Line], [0f, 2.5f, 6f, 2.5f]) { Stroke = 0.25f, StrokeColour = DocumentColour.Black };
        Is("a thin stroke", Column(Drawn(new DocumentPage(0, 6f, 6f) { Paths = [stroke] }, true), 6, 3, 6), "255 255 0 255 255 255");
        Is("a thin stroke as it is", Column(Drawn(new DocumentPage(0, 6f, 6f) { Paths = [stroke] }, false), 6, 3, 6), "255 255 191 255 255 255");

        // A dark scan in two strips that meet within a pixel, each under a clip of its own box.
        var dark = new ImageData([new byte[16]], 4, 4, [.. Enumerable.Range(0, 256).Select(k => k / 255f)]);
        DocumentImage Strip(float y, float h, int clip) => new(DocumentImage.Raw, 4, 4, () => default, () => dark) { Box = new DocumentBox(0f, y, 6f, h), Clip = clip };
        var strips = new DocumentPage(0, 6f, 8f) { Clips = [Filled(0f, 0f, 6f, 3.5f), Filled(0f, 3.5f, 6f, 4.5f)], Images = [Strip(0f, 3.5f, 0), Strip(3.5f, 4.5f, 1)] };
        Is("a scan's strips", Column(Drawn(strips, true), 6, 3, 8), "0 0 0 0 0 0 0 0");
        Check(Drawn(strips, false)[3 * 6 + 3] > 40, "the strips as they are leave a pale line, which this test is about");
        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void DocumentPageGroup(Device device)
    {
        CpuOnly(device);
        var failures = new List<string>();
        DocumentPath Box(float x, DocumentColour colour, DocumentBlend blend, int order) => new([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [x, 0f, x + 4f, 0f, x + 4f, 4f, x, 4f])
        {
            Fill = DocumentFill.NonZero, FillColour = colour, Blend = blend, Order = order,
        };
        var paint = DocumentColour.Rgb(0.2f, 0.4f, 0.6f);
        foreach (var blend in (DocumentBlend[])[DocumentBlend.Multiply, DocumentBlend.Screen, DocumentBlend.Lighten, DocumentBlend.Exclusion, DocumentBlend.Difference, DocumentBlend.ColorDodge])
        {
            // Over nothing at x 0 to 4, over grey 0.5 at 4 to 8.
            var page = new DocumentPage(0, 8f, 4f) { Paths = [Box(4f, DocumentColour.Grey(0.5f), DocumentBlend.Normal, 0), Box(0f, paint, blend, 1), Box(4f, paint, blend, 2)] };
            byte[] pixels = PlacedDrawn(page, PlacedOptions, out _);
            var (r, g, b) = BlendModes.Mix(blend, 0.5f, 0.5f, 0.5f, 0.2f, 0.4f, 0.6f);
            byte[] over = [pixels[3 * 10], pixels[3 * 10 + 1], pixels[3 * 10 + 2]], onto = [pixels[3 * 14], pixels[3 * 14 + 1], pixels[3 * 14 + 2]];
            byte[] mixed = [(byte)MathF.Round(r * 255), (byte)MathF.Round(g * 255), (byte)MathF.Round(b * 255)];
            if (!over.SequenceEqual(new byte[] { 51, 102, 153 }) || onto.Zip(mixed).Any(p => Math.Abs(p.First - p.Second) > 1))
            {
                failures.Add($"{blend}: over nothing {string.Join(' ', over)}, not 51 102 153; over grey {string.Join(' ', onto)}, not {string.Join(' ', mixed)}");
            }
        }

        // What no part covers is the paper's, and a part half opaque shows it through.
        var half = new DocumentPage(0, 8f, 4f) { Paths = [Box(0f, DocumentColour.Rgb(0f, 0f, 0f).WithAlpha(0.5f), DocumentBlend.Multiply, 0)] };
        byte[] seen = PlacedDrawn(half, PlacedOptions with { Background = DocumentColour.Rgb(1f, 0.8f, 0.6f) }, out _);
        if (!seen[..3].SequenceEqual(new byte[] { 128, 102, 77 }) || !seen[15..18].SequenceEqual(new byte[] { 255, 204, 153 }))
        {
            failures.Add($"over the paper's colour: {string.Join(' ', seen[..3])} and {string.Join(' ', seen[15..18])}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void DocumentImageMaskLost(Device device)
    {
        CpuOnly(device);
        var pixels = RampImage(8, 8, 3);
        var image = new DocumentImage(DocumentImage.Raw, 8, 8, () => default, () => pixels, () => throw new InvalidDataException("the image's mask is not in the file")) { Box = new DocumentBox(0f, 0f, 8f, 8f) };
        byte[] drawn = PlacedDrawn(new DocumentPage(0, 8f, 8f) { Images = [image] }, PlacedOptions, out var issues);
        Check(drawn.All(v => v == 255) && issues is [{ Kind: DocumentIssue.NotDrawn, Count: 1 } issue] && issue.Detail.Contains("the image's mask is not in the file", StringComparison.Ordinal), FontIssues(issues));
    }
}
