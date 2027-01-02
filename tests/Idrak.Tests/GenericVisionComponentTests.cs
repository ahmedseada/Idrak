// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Testing;
using Idrak.Vision.Plugins.Gemma;
using Idrak.Vision.Plugins.IdrakVision;
using Idrak.Imaging;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Text.Abstractions;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

// The generic components of the vision samples moved into the library (G8-G14), each proven against
// what it replaced: the image-block attention rule (IdrakVision's and Gemma 3's copies), pixel noise (the Arabic OCR
// app's), line segmentation, text matching and the reading order (the Arabic OCR app's), and the line-recognition task of
// the image model families (its predictor, its suite, idrak predict and idrak train).
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GenericVisionComponentGroup =
    [
        ("generic components: image blocks: the library's image-blocks rule beside causal sees each image whole and keeps the window (KeySpans.ImageBlocks); IdrakVision and Gemma 3 use it and register no rule of their own; an app's rule over it falls back under FallBack", GenericImageBlocks),
        ("generic components: noise: Augmentations' noise (std, p) gives the Arabic OCR app's pixels for the same seed, clamped to [0, 1], keeps the objects, does nothing at p=0, refuses unknown options and passes the augmentation suite", GenericNoise),
        ("generic components: line segmentation: TextLineSegmenters' projection passes the line segmenter suite; its options (no deskew, padding) apply and are checked; an app's segmenter falls back on it; an unknown name is refused naming the registry", GenericLineSegmentation),
        ("generic components: line segmentation: TextLineSegmenters' linked passes the line segmenter suite and finds each line by itself: two columns, the cells of a table, a head of unequal parts, light words on a bar (given dark on light) and on a page of a middle tone, small print under a title, a tilted page and a list that only seems one, words up the side; rows a pale picture or a pen's tick touches stay apart; marks over marks; a number keeps its round zeros; a page of small letters is enlarged, its boxes its own; pale words in a place the caller names, and places that are none or are named again and again; a page of specks is given back in good time; a bar code is no line; order and options apply and are checked", GenericLinkedLines),
        ("generic components: line segmentation: a page on its side or upside down is laid upright when a reader is surer of it so, its boxes on the page as given; a block on its side on an upright page is read in its own direction, up or down; without a reader, and with Turns off, as documented", GenericTurnedPages),
        ("generic components: line segmentation: places the caller names, with a reader to ask: the words along an oval stamp's frame come straight, those under it the right way up, each with how sure the reader is; red words under black strokes; drawn words in pieces as one line; a place with hardly any ink, where the search for a frame ends; with nobody to ask, as before", GenericNamedPlaces),
        ("generic components: text matching: TextMatchers' semi-global passes the text matcher suite (with and without word boundaries); Align snaps the Arabic OCR app's drafts as it did, MaxError applies; an app's matcher falls back on it; an unknown name is refused", GenericTextMatching),
        ("generic components: reading order: ReadingOrders' runs and bidi (UAX #9) pass the reading order suite; both give the Arabic OCR app's columns for its line; bidi maps a number before or after a Latin word to the same columns and orders Arabic-Indic digits after Latin apart, so the app keeps runs; runs gives the Unicode order's columns with brackets mirrored on random lines of both directions, and reads back a text of the same columns with the word before its number and bracket; a line neither reorders comes back as the same string", GenericReadingOrder),
        ("generic components: line recognition task: a line-recognition family loads with its line settings and labels, reads lines through ModelLineReader (prepared as the OCR app did, alone as in a batch, text and labels round trip with a reading order), passes the image model family suite, and a description without line settings, labels or a blank in range is refused", GenericLineRecognitionTask),
        ("generic components: line recognition cli: idrak train --task line-recognition trains a builder network on line images with .txt beside them (CTC, cer and wer) and fine-tunes a family; idrak predict reads lines with a package or a family and --weights; wrong options and a network of the wrong width are refused", GenericLineRecognitionCli),
    ];

    // ------------------------------------------------------------------ G8: the image-block rule

    private sealed class FailingBlocksRule : IImageAttentionRule
    {
        public string Name => ImageAttentionRules.ImageBlocks;

        public bool Causal => false;

        public KeySpans Spans(int rows, IReadOnlyList<(int Start, int Length)> blocks, int window) => throw new InvalidOperationException("broken on purpose");
    }

    private static void GenericImageBlocks(Device device)
    {
        _ = device;
        var rule = ImageAttentionRules.Get(ImageAttentionRules.ImageBlocks);
        Check(ImageAttentionRules.Origin(ImageAttentionRules.ImageBlocks) == Overrides.Library && rule.Name == "image-blocks" && !rule.Causal
              && ImageAttentionRules.Names.Take(2).SequenceEqual([ImageAttentionRules.Causal, ImageAttentionRules.ImageBlocks]), "the library registers image-blocks beside causal");
        (int Start, int Length)[] blocks = [(2, 3), (7, 2)];
        foreach (int window in new[] { 0, 3, 12 })
        {
            var spans = rule.Spans(12, blocks, window);
            var expected = KeySpans.ImageBlocks(12, blocks, window);
            Check(spans.Starts.SequenceEqual(expected.Starts) && spans.Ends.SequenceEqual(expected.Ends), $"window {window}: the spans of KeySpans.ImageBlocks");
        }

        var windowed = rule.Spans(12, blocks, 3);
        Check(windowed.Ends[2] == 5 && windowed.Ends[7] == 9 && windowed.Starts[4] == 2 && windowed.Ends[10] == 11, "a row of a block sees its whole block; the window bounds the start");

        // The plug-ins name the library's rule and register none of their own.
        Check(Gemma3VisionPlugin.ImageBlocks == ImageAttentionRules.ImageBlocks && IdrakVisionPlugin.ImageBlocks == ImageAttentionRules.ImageBlocks, "the plug-ins' rule names");
        string[] before = [.. ImageAttentionRules.Names];
        Gemma3VisionPlugin.Register();
        IdrakVisionPlugin.Register();
        try
        {
            Check(ImageAttentionRules.Names.SequenceEqual(before) && ImageAttentionRules.Origin(ImageAttentionRules.ImageBlocks) == Overrides.Library,
                $"registering the plug-ins adds no rule: {string.Join(", ", ImageAttentionRules.Names)}");
        }
        finally
        {
            IdrakVisionPlugin.Unregister();
        }

        // An app's rule over the library's: under FallBack a failing call is answered by the library's.
        ImageAttentionRules.Register(new FailingBlocksRule());
        ImageAttentionRules.SetPolicy(ImageAttentionRules.ImageBlocks, SlotPolicy.FallBack);
        try
        {
            Check(ImageAttentionRules.Origin(ImageAttentionRules.ImageBlocks) != Overrides.Library, "the app's rule takes the name");
            var spans = ImageAttentionRules.Get(ImageAttentionRules.ImageBlocks).Spans(12, blocks, 0);
            Check(spans.Ends.SequenceEqual(KeySpans.ImageBlocks(12, blocks).Ends), "a failing app rule falls back on the library's");
        }
        finally
        {
            ImageAttentionRules.Unregister(ImageAttentionRules.ImageBlocks);
            ImageAttentionRules.SetPolicy(ImageAttentionRules.ImageBlocks, SlotPolicy.Throw);
        }

        Check(ImageAttentionRules.Origin(ImageAttentionRules.ImageBlocks) == Overrides.Library, "unregistered: the library's again");
    }

    // ------------------------------------------------------------------ G9: pixel noise

    // The Arabic OCR app's LineNoise, as it was (the reference the library's noise must match pixel for pixel).
    private static float[] AppLineNoise(ImageData image, double standardDeviation, double probability, Random random)
    {
        if (random.NextDouble() >= probability)
        {
            return image.Pixels;
        }

        var pixels = (float[])image.Pixels.Clone();
        for (int i = 0; i < pixels.Length; i++)
        {
            double u = 1 - random.NextDouble(), v = random.NextDouble();
            double normal = Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v);
            pixels[i] = Math.Clamp(pixels[i] + (float)(normal * standardDeviation), 0f, 1f);
        }

        return pixels;
    }

    private static void GenericNoise(Device device)
    {
        _ = device;
        var sample = AugmentationSuite.Synthetic(new Random(1), 24, 18, 3, 2, masks: false, pixelClasses: false);
        var noise = Augmentations.Parse("noise(std=0.03)").Single();
        Check(noise is PixelNoise { StandardDeviation: 0.03, Probability: 1 } && noise.Name == "noise", $"noise(std=0.03): {noise}");
        Check(Augmentations.Parse("noise").Single() is PixelNoise { StandardDeviation: 0.05 }, "the default std is the app's (0.05)");
        foreach (int seed in new[] { 1, 7, 42 })
        {
            var expected = AppLineNoise(sample.Image, 0.03, 1, new Random(seed));
            var noisy = noise.Apply(sample, new AugmentationContext(new Random(seed)));
            Check(noisy.Image.Pixels.AsSpan().SequenceEqual(expected), $"seed {seed}: the app's pixels");
            Check(noisy.Boxes.SequenceEqual(sample.Boxes) && noisy.Labels.SequenceEqual(sample.Labels), "the objects kept");
        }

        var line = new ImageData([.. Enumerable.Range(0, 64).Select(i => (i % 2) * 0.9f)], 1, 4, 16);
        var app = AppLineNoise(line, 0.05, 1, new Random(3));
        Check(new PixelNoise().Apply(new AnnotatedImage(line), new AugmentationContext(new Random(3))).Image.Pixels.AsSpan().SequenceEqual(app), "a grey line as the app noised it");
        var loud = new PixelNoise(2).Apply(sample, new AugmentationContext(new Random(5)));
        Check(loud.Image.Pixels.All(v => v is >= 0f and <= 1f), "clamped to [0, 1]");
        Check(ReferenceEquals(new PixelNoise(0.1, 0).Apply(sample, new AugmentationContext(new Random(5))), sample), "p=0: the sample as it is");
        ThrowsNaming<ArgumentException>(() => Augmentations.Parse("noise(sigma=1)"), "an unknown option", ["sigma"]);
        Conformance.Check(noise, new AugmentationSuite { ColorsKept = false }, new ContractCheckOptions { RandomCases = 8 }).ThrowIfFailed();
    }

    // ------------------------------------------------------------------ G11: line segmentation

    private sealed class FailingSegmenter : ITextLineSegmenter
    {
        public string Name => TextLineSegmenters.Projection;

        public PageLines Find(ImageData page, LineSegmentationOptions options) => throw new InvalidOperationException("broken on purpose");
    }

    // Three lines of dark strokes on a light page, a dot above the second.
    private static ImageData StrokePage()
    {
        int width = 160, height = 110;
        var pixels = new float[width * height];
        Array.Fill(pixels, 0.95f);
        foreach (int top in new[] { 15, 48, 80 })
        {
            for (int x = 12; x < 148; x += 7)
            {
                for (int y = top; y < top + 12; y++)
                {
                    pixels[y * width + x] = pixels[y * width + x + 1] = pixels[y * width + x + 2] = 0.1f;
                }
            }
        }

        pixels[44 * width + 40] = pixels[44 * width + 41] = pixels[45 * width + 40] = pixels[45 * width + 41] = 0.1f;
        return new ImageData(pixels, 1, height, width);
    }

    private static SegmentedPage Segmented(PageLines lines) =>
        new([.. lines.Lines.Select(l => new SegmentedLine(l.X, l.Y, l.Width, l.Height, l.Image))], lines.Skew) { Enlarged = lines.Enlarged };

    private static void GenericLineSegmentation(Device device)
    {
        _ = device;
        Check(TextLineSegmenters.Names.Contains(TextLineSegmenters.Projection) && TextLineSegmenters.Origin(TextLineSegmenters.Projection) == Overrides.Library
              && TextLineSegmenters.Default(TextLineSegmenters.Projection) is ProjectionLineSegmenter, "the library registers projection");
        var projection = TextLineSegmenters.Get(TextLineSegmenters.Projection);
        var library = TextLineSegmenters.Default(TextLineSegmenters.Projection)!;
        Conformance.CheckTextLineSegmenter(page => Segmented(projection.Find(page, new LineSegmentationOptions())),
            page => Segmented(library.Find(page, new LineSegmentationOptions()))).ThrowIfFailed();

        var page = StrokePage();
        var lines = TextLineSegmenters.Segment(page);
        Check(lines.Lines.Count == 3 && lines.Skew == 0 && lines.Lines.Select(l => l.Index).SequenceEqual([1, 2, 3]), $"three lines: {lines.Lines.Count}, skew {lines.Skew}");
        Check(lines.Lines[1].Y <= 44 && lines.Lines[1].Y + lines.Lines[1].Height >= 60, $"the dot joined to the second line: {lines.Lines[1].Y}..{lines.Lines[1].Y + lines.Lines[1].Height}");
        var tight = TextLineSegmenters.Segment(page, new LineSegmentationOptions { Padding = 0, MinPadding = 0, MaxSkew = 0 });
        Check(tight.Lines[0].Y == 15 && tight.Lines[0].Height == 12 && tight.Lines[0].X == 12 && tight.Lines[0].Width < lines.Lines[0].Width,
            $"no padding: the ink's box ({tight.Lines[0].X}, {tight.Lines[0].Y}) {tight.Lines[0].Width} x {tight.Lines[0].Height}");
        ThrowsNaming<ArgumentOutOfRangeException>(() => TextLineSegmenters.Segment(page, new LineSegmentationOptions { SkewStep = 0 }), "a zero skew step", ["SkewStep"]);
        ThrowsNaming<NotSupportedException>(() => TextLineSegmenters.Get("nobody"), "an unknown segmenter", ["'nobody' is not registered (registered: projection", "TextLineSegmenters.Register"]);

        TextLineSegmenters.Register(new FailingSegmenter());
        TextLineSegmenters.SetPolicy(TextLineSegmenters.Projection, SlotPolicy.FallBack);
        try
        {
            Check(TextLineSegmenters.Origin(TextLineSegmenters.Projection) != Overrides.Library && TextLineSegmenters.Segment(page).Lines.Count == 3,
                "a failing app segmenter falls back on the library's");
        }
        finally
        {
            TextLineSegmenters.Unregister(TextLineSegmenters.Projection);
            TextLineSegmenters.SetPolicy(TextLineSegmenters.Projection, SlotPolicy.Throw);
        }
    }

    // A page to draw on, its words strokes of mixed heights standing on one row, as letters do.
    private sealed class DrawnPage
    {
        public const float Paper = 0.95f, Ink = 0.1f;

        private readonly float[] _pixels;
        private readonly int _width, _height;
        private readonly Random _random = new(7);

        public DrawnPage(int width, int height)
        {
            (_width, _height) = (width, height);
            _pixels = new float[width * height];
            Array.Fill(_pixels, Paper);
        }

        public ImageData Image => new([.. _pixels], 1, _height, _width);

        public void Fill(int x, int y, int width, int height, float value)
        {
            for (int row = Math.Max(0, y); row < Math.Min(_height, y + height); row++)
            {
                _pixels.AsSpan(row * _width + x, width).Fill(value);
            }
        }

        // A stroke of a pen, from one place to another.
        public void Stroke(int x0, int y0, int x1, int y1, int thick)
        {
            int steps = Math.Max(Math.Abs(x1 - x0), Math.Abs(y1 - y0));
            for (int k = 0; k <= steps; k++)
            {
                Fill(x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps, thick, thick, Ink);
            }
        }

        // Words from x to end, their letters up to `tall` high, standing on top + tall; a slope lowers the row to the right.
        public void Words(int x, int end, int top, int tall, float ink = Ink, double slope = 0)
        {
            while (x < end - tall)
            {
                for (int letter = _random.Next(3, 6); letter > 0 && x < end - tall / 3; letter--)
                {
                    int wide = Math.Max(2, tall / 4), high = _random.Next(3) == 0 ? tall : tall * 2 / 3;
                    Fill(x, top + tall - high + (int)Math.Round(slope * (x - _width / 2.0)), wide, high, ink);
                    x += wide + Math.Max(2, tall / 6);
                }

                x += tall / 2;
            }
        }

        // An oval frame.
        public void Oval(double x, double y, double a, double b, int thick)
        {
            for (int k = 0; k < 4000; k++)
            {
                Fill((int)(x + a * Math.Cos(k * Math.PI / 2000)), (int)(y + b * Math.Sin(k * Math.PI / 2000)), thick, thick, Ink);
            }
        }

        // Words along an oval from one angle to another, clockwise with their heads outward or the other way with their feet outward.
        public void Around(double x, double y, double a, double b, double from, double to, int tall, bool outward)
        {
            const int Fine = 4000;
            double length = 0;
            var at = new List<(double Cos, double Sin)>();
            for (int k = 0; k < Fine; k++)
            {
                double angle = from + (to - from) * k / Fine, cos = Math.Cos(angle), sin = Math.Sin(angle);
                length += Math.Sqrt(a * a * sin * sin + b * b * cos * cos) * Math.Abs(to - from) / Fine;
                while (at.Count < 2 * length)
                {
                    at.Add((cos, sin));
                }
            }

            var row = new DrawnPage(at.Count / 2 + 2, tall + 2);
            row.Words(0, at.Count / 2, 1, tall);
            for (int k = 0; k < at.Count; k++)
            {
                for (int r = 0; r < 2 * tall; r++)
                {
                    if (row._pixels[(1 + r / 2) * row._width + k / 2] < 0.5f)
                    {
                        double inside = outward ? r / 2.0 : tall - r / 2.0;
                        _pixels[(int)(y + (b - inside) * at[k].Sin + 0.5) * _width + (int)(x + (a - inside) * at[k].Cos + 0.5)] = Ink;
                    }
                }
            }
        }

        public void Paste(ImageData other, int x, int y)
        {
            for (int row = 0; row < other.Height; row++)
            {
                other.Pixels.AsSpan(row * other.Width, other.Width).CopyTo(_pixels.AsSpan((y + row) * _width + x));
            }
        }

        // The same words up the side of the page: each column of the row a row of the side.
        public void WordsUp(int left, int bottom, int length, int tall)
        {
            var row = new DrawnPage(length, tall + 2);
            row.Words(0, length, 1, tall);
            for (int y = 0; y < length; y++)
            {
                for (int x = 0; x < tall + 2; x++)
                {
                    _pixels[(bottom - 1 - y) * _width + left + x] = row._pixels[x * length + y];
                }
            }
        }
    }

    private static void GenericLinkedLines(Device device)
    {
        _ = device;
        Check(TextLineSegmenters.Names.Contains(TextLineSegmenters.Linked) && TextLineSegmenters.Origin(TextLineSegmenters.Linked) == Overrides.Library
              && TextLineSegmenters.Default(TextLineSegmenters.Linked) is LinkedLineSegmenter, "the library registers linked");
        var linked = TextLineSegmenters.Get(TextLineSegmenters.Linked);
        Conformance.CheckTextLineSegmenter(p => Segmented(linked.Find(p, new LineSegmentationOptions()))).ThrowIfFailed();
        static IReadOnlyList<PageLine> Find(DrawnPage page, LineSegmentationOptions? options = null) => TextLineSegmenters.Segment(page.Image, options, TextLineSegmenters.Linked).Lines;
        static string Boxes(IReadOnlyList<PageLine> lines) => string.Join("; ", lines.Select(l => $"({l.X}, {l.Y}) {l.Width} x {l.Height}{(l.Light ? " light" : "")}{(l.Turned ? " turned" : "")}"));

        // Two columns whose rows do not stand level: ten lines, not five bands; read from either side.
        var page = new DrawnPage(900, 400);
        for (int row = 0; row < 5; row++)
        {
            page.Words(40, 410, 40 + row * 50, 16);
            page.Words(490, 860, 40 + row * 50, 16);
        }

        var lines = Find(page);
        Check(lines.Count == 10 && lines.All(l => l.X + l.Width < 430 || l.X > 470) && lines[0].X < 100 && lines[1].X > 470, $"two columns of five rows, the left one first: {lines.Count}: {Boxes(lines)}");
        lines = Find(page, new LineSegmentationOptions { RightToLeft = true });
        Check(lines.Count == 10 && lines[0].X > 470 && lines[1].X < 100 && lines.Select(l => l.Index).SequenceEqual(Enumerable.Range(1, 10)), $"from the right: {Boxes(lines)}");
        Check(TextLineSegmenters.Segment(page.Image).Lines.Count == 5, "projection takes both columns as five lines");

        // A table: a cell's words stay in their cell, however near the next one's words stand to the rule between them.
        page = new DrawnPage(900, 400);
        for (int k = 0; k <= 3; k++)
        {
            page.Fill(40 + k * 270, 60, 2, 242, DrawnPage.Ink);
            page.Fill(40, 60 + k * 80, 812, 2, DrawnPage.Ink);
        }

        for (int row = 0; row < 3; row++)
        {
            for (int column = 0; column < 3; column++)
            {
                page.Words(48 + column * 270, 304 + column * 270, 84 + row * 80 + column * 6, 16);
            }
        }

        lines = Find(page);
        Check(lines.Count == 9 && lines.All(l => l.Width < 280), $"nine cells of a table: {lines.Count}: {Boxes(lines)}");

        // A head: three rows on one side, two larger ones on the other, a mark between them.
        page = new DrawnPage(900, 400);
        for (int row = 0; row < 3; row++)
        {
            page.Words(640, 860, 30 + row * 28, 14);
        }

        page.Words(40, 300, 34, 20);
        page.Words(40, 300, 76, 20);
        page.Fill(420, 30, 70, 70, 0.3f);
        page.Words(100, 800, 220, 16);
        lines = Find(page);
        Check(lines.Count(l => l.Y < 130 && l.X > 600) == 3 && lines.Count(l => l.Y < 130 && l.X + l.Width < 330) == 2 && lines.Count(l => l.Y > 180) == 1, $"the parts of a head: {Boxes(lines)}");

        // Light words on a dark bar, dark words under it.
        page = new DrawnPage(900, 300);
        page.Fill(0, 40, 900, 60, 0.25f);
        page.Words(300, 620, 60, 18, 0.95f);
        page.Words(100, 800, 180, 16);
        lines = Find(page);
        Check(lines.Count == 2 && lines[0].Light && !lines[1].Light && lines[0].Image.Pixels.Average() > 0.5, $"light words found and given dark on light: {Boxes(lines)}");
        Check(Find(page, new LineSegmentationOptions { LightAsDark = false })[0].Image.Pixels.Average() < 0.6, "LightAsDark off: as on the page");

        // A page of a middle tone all over, no lighter paper to tell it by: light words and dark words on it.
        foreach (float ground in new[] { 0.45f, 0.55f, 0.65f })
        {
            page = new DrawnPage(900, 400);
            page.Fill(0, 0, 900, 400, ground);
            page.Words(60, 700, 80, 18, ground + 0.34f);
            page.Words(60, 700, 180, 18, 0.05f);
            page.Words(60, 500, 280, 18, ground + 0.34f);
            lines = Find(page);
            Check(lines.Count == 3 && lines.Select(l => l.Light).SequenceEqual([true, false, true]), $"light and dark words on a page of {ground}: {Boxes(lines)}");
        }

        // The same page with dark words only: nothing between them passes for light words.
        page = new DrawnPage(900, 400);
        page.Fill(0, 0, 900, 400, 0.55f);
        for (int row = 0; row < 5; row++)
        {
            page.Words(60, 800, 40 + row * 50, 18, 0.05f);
        }

        lines = Find(page);
        Check(lines.Count == 5 && lines.All(l => !l.Light), $"dark words on a middle tone: {Boxes(lines)}");

        // Small print under a large title.
        page = new DrawnPage(900, 300);
        page.Words(100, 800, 40, 60);
        page.Words(200, 700, 122, 14);
        page.Words(200, 700, 150, 14);
        lines = Find(page);
        Check(lines.Count == 3 && lines[0].Height > 55 && lines[1].Height < 35 && lines[2].Height < 35, $"a title and two rows of small print: {Boxes(lines)}");

        // A tilt of two pixels in a hundred, undone.
        page = new DrawnPage(900, 500);
        for (int row = 0; row < 8; row++)
        {
            page.Words(40, 860, 50 + row * 50, 16, slope: 0.02);
        }

        var tilted = TextLineSegmenters.Segment(page.Image, null, TextLineSegmenters.Linked);
        Check(tilted.Lines.Count == 8 && Math.Abs(tilted.Skew - 1.146) < 0.2 && tilted.Lines.All(l => l.Height < 32), $"tilt {tilted.Skew:0.000}: {Boxes(tilted.Lines)}");
        Check(TextLineSegmenters.Segment(page.Image, new LineSegmentationOptions { MaxSkew = 0 }, TextLineSegmenters.Linked) is { Skew: 0, Lines.Count: 8 }, "the rows of a tilted page are followed without undoing it too");

        // A list: short names at one side whose last letter hangs under the line, their numbers at the other, a little lower.
        // Turned by three degrees each number would stand on the next name's row; the list stands straight, and is found so.
        // With a dotted line from name to number and really turned, its tilt is found.
        static DrawnPage List(double slope, bool dotted)
        {
            var list = new DrawnPage(900, 708);
            for (int row = 0; row < 16; row++)
            {
                int y = 40 + row * 38;
                int At(int x) => y + (int)Math.Round(slope * (x - 450));
                for (int k = 0; k < 9; k++)
                {
                    int x = 859 - k * 9, low = k % 3 == 0 ? 4 : 0;
                    list.Fill(x, At(x) + low, 3, 12 - low, DrawnPage.Ink);
                }

                list.Fill(776, At(776) + 4, 6, 12, DrawnPage.Ink);
                list.Fill(38, At(38) + 5, 5, 10, DrawnPage.Ink);
                list.Fill(47, At(47) + 5, 5, 10, DrawnPage.Ink);
                for (int x = 80; dotted && x < 750; x += 8)
                {
                    list.Fill(x, At(x) + 10, 2, 2, DrawnPage.Ink);
                }
            }

            return list;
        }

        tilted = TextLineSegmenters.Segment(List(0, dotted: false).Image, null, TextLineSegmenters.Linked);
        Check(Math.Abs(tilted.Skew) < 0.2 && tilted.Lines.Count == 32, $"a list that stands straight, tilt {tilted.Skew:0.000}: {tilted.Lines.Count} lines");
        tilted = TextLineSegmenters.Segment(List(0.02, dotted: true).Image, null, TextLineSegmenters.Linked);
        Check(Math.Abs(tilted.Skew - 1.146) < 0.2, $"a dotted list turned by 1.146 degrees: {tilted.Skew:0.000}");

        // Words up the side.
        page = new DrawnPage(900, 700);
        for (int row = 0; row < 6; row++)
        {
            page.Words(120, 860, 60 + row * 60, 16);
        }

        page.WordsUp(30, 640, 360, 14);
        lines = Find(page);
        var side = lines.Where(l => l.Turned).ToList();
        Check(lines.Count == 7 && side.Count == 1 && side[0].X < 60 && side[0].Height > 300 && side[0].Image.Width > side[0].Image.Height * 10, $"words up the side: {Boxes(lines)}");
        Check(Find(page, new LineSegmentationOptions { SideText = false }).All(l => !l.Turned), "SideText off");

        // A pale picture through three rows joins them for projection, not here; a bar code is no line.
        page = new DrawnPage(900, 400);
        page.Fill(300, 30, 40, 200, 0.74f);
        for (int row = 0; row < 3; row++)
        {
            page.Words(100, 800, 50 + row * 50, 16);
        }

        for (int bar = 0, x = 100; bar < 40; bar++)
        {
            int wide = 1 + bar * 7 % 3;
            page.Fill(x, 300, wide, 50, DrawnPage.Ink);
            x += wide + 2 + bar * 5 % 3;
        }

        lines = Find(page);
        Check(lines.Count == 3 && lines.All(l => l.Height < 32), $"three rows over a pale picture, no bar code: {Boxes(lines)}");

        // Small letters: the page is enlarged, the lines are cut from the larger picture, their boxes stay the page's; the point of
        // two pixels at the end of each row is found with its row. Not at 0, and not where the letters are high enough.
        page = new DrawnPage(300, 200);
        for (int row = 0; row < 6; row++)
        {
            page.Words(40, 270, 30 + row * 24, 9);
            page.Fill(35, 38 + row * 24, 2, 1, DrawnPage.Ink);
        }

        var enlarged = TextLineSegmenters.Segment(page.Image, null, TextLineSegmenters.Linked);
        var plain = TextLineSegmenters.Segment(page.Image, new LineSegmentationOptions { SmallLetters = 0 }, TextLineSegmenters.Linked);
        Check(enlarged.Enlarged > 1.5 && enlarged.LetterHeight is > 4 and < 10 && enlarged.Lines.Count == 6 && plain.Enlarged == 1 && plain.Lines.Count == 6,
            $"small letters of {enlarged.LetterHeight}: enlarged {enlarged.Enlarged:0.00} times, {enlarged.Lines.Count} lines; as it is {plain.Enlarged}, {plain.Lines.Count}");
        Check(enlarged.Lines.All(l => l.X <= 35 && l.X > 25 && l.X + l.Width is > 250 and < 280 && l.Height < 18 && Math.Abs(l.Image.Width - l.Width * enlarged.Enlarged) < 2 * enlarged.Enlarged + 1
            && Math.Abs(l.Image.Height - l.Height * enlarged.Enlarged) < 2 * enlarged.Enlarged + 1) && enlarged.Lines.Select((l, k) => Math.Abs(l.Y + l.Height / 2.0 - (34.5 + k * 24))).Max() < 2,
            $"boxes in the page's own pixels, the last points with them: {Boxes(enlarged.Lines)}; pictures {string.Join(", ", enlarged.Lines.Select(l => $"{l.Image.Width} x {l.Image.Height}"))}");
        Check(plain.Lines.All(l => l.X > 35 && l.Image.Width == l.Width), $"as it is, the points are lost: {Boxes(plain.Lines)}");
        page = new DrawnPage(900, 300);
        page.Words(40, 860, 40, 21);
        page.Words(40, 860, 100, 21);
        Check(TextLineSegmenters.Segment(page.Image, null, TextLineSegmenters.Linked) is { Enlarged: 1, LetterHeight: > 12 }, "letters that are high enough: the page as it is");
        for (int row = 0; row < 5; row++)
        {
            for (int x = 40; x < 860; x += 6)
            {
                page.Fill(x, 160 + row * 25, 3, 3, DrawnPage.Ink);
            }
        }

        Check(TextLineSegmenters.Segment(page.Image, null, TextLineSegmenters.Linked) is { Enlarged: 1, LetterHeight: > 12 }, "rows of points do not make the letters low");

        // A tick through two rows that touches a letter of each: two rows still, each as long as its words.
        page = new DrawnPage(900, 260);
        for (int row = 0; row < 4; row++)
        {
            page.Words(40, 790, 40 + row * 40, 16);
            for (int k = 0; k < 8; k++)
            {
                page.Fill(780 + k * 10, 40 + k % 2 * 5 + row * 40, 4, 16 - k % 2 * 5, DrawnPage.Ink);
            }
        }

        page.Stroke(866, 82, 848, 132, 3);
        page.Stroke(848, 132, 840, 122, 3);
        lines = Find(page);
        Check(lines.Count == 4 && lines.All(l => l.Height < 34 && l.X < 45 && l.X + l.Width > 850), $"a tick through the second and third row: {Boxes(lines)}");

        // Marks over marks: a row that takes one reaches no further up for the next.
        page = new DrawnPage(900, 200);
        page.Words(40, 860, 120, 18);
        for (int k = 0; k < 4; k++)
        {
            page.Fill(300, 113 - k * 8, 5, 4, DrawnPage.Ink);
        }

        lines = Find(page);
        Check(lines.Count == 1 && lines[0].Height < 42, $"a column of points over a row: {Boxes(lines)}");

        // Numbers whose round zeros stand wide apart: a stroke and one zero; a stroke, four zeros and words after them; the same beside
        // a rule, whose other side keeps its own.
        page = new DrawnPage(900, 400);
        static void Number(DrawnPage page, int x, int top, int zeros)
        {
            page.Fill(x, top, 4, 16, DrawnPage.Ink);
            for (int k = 0; k < zeros; k++)
            {
                page.Fill(x + 17 + k * 17, top + 6, 4, 4, DrawnPage.Ink);
            }
        }

        for (int row = 0; row < 4; row++)
        {
            page.Words(40, 860, 40 + row * 40, 16);
        }

        Number(page, 100, 240, 1);
        Number(page, 300, 240, 4);
        page.Words(386, 560, 240, 16);
        Number(page, 700, 240, 2);
        page.Fill(747, 230, 2, 40, DrawnPage.Ink);
        page.Words(752, 860, 240, 16);
        lines = [.. Find(page).Where(l => l.Y > 220)];
        Check(lines.Count == 4 && lines[0].X <= 100 && lines[0].X + lines[0].Width >= 121 && lines[1].X <= 300 && lines[1].X + lines[1].Width > 530
              && lines[2].X + lines[2].Width is >= 738 and < 752 && lines[3].X > 740, $"numbers keep their round zeros: {Boxes(lines)}");

        // A place the caller names: two pale rows beside a drawing are found there, the drawing's pieces are left out when asked,
        // and the page's other lines, one of them running through the place, stay as they were.
        page = new DrawnPage(900, 420);
        for (int row = 0; row < 3; row++)
        {
            page.Words(40, 860, 40 + row * 50, 24);
        }

        page.Words(520, 800, 240, 24, 0.72f);
        page.Words(520, 800, 290, 24, 0.72f);
        page.Fill(420, 236, 26, 26, DrawnPage.Ink);
        page.Fill(440, 276, 26, 26, DrawnPage.Ink);
        page.Words(40, 860, 350, 24);
        var place = new LineRegion(400, 225, 420, 150);
        lines = Find(page);
        var named = Find(page, new LineSegmentationOptions { Regions = [place] });
        var bare = Find(page, new LineSegmentationOptions { Regions = [place with { ShortestKept = 1.6 }] });
        static bool IsPale(PageLine l) => l.X is > 500 and < 520 && l.Width is > 250 and < 300 && l.Y is > 220 and < 300 && l.Height < 40;
        static bool IsLong(PageLine l) => l.Width > 780;
        Check(!lines.Any(IsPale) && lines.Count(IsLong) == 4 && named.Count(IsPale) == 2 && named.Count == lines.Count + 2 && named.Select(l => l.Index).SequenceEqual(Enumerable.Range(1, named.Count)),
            $"two pale rows in a named place: {Boxes(lines)}; named: {Boxes(named)}");
        Check(bare.Count == 6 && bare.Count(IsPale) == 2 && lines.Where(IsLong).Select(l => (l.X, l.Y, l.Width, l.Height)).SequenceEqual(bare.Where(IsLong).Select(l => (l.X, l.Y, l.Width, l.Height))),
            $"without the drawing's pieces, the other lines as they were: {Boxes(bare)}");
        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { Regions = [place with { InkContrast = 0 }] }), "a place of no contrast", ["Regions"]);

        // A page of nothing but specks, tens of thousands of them: what stands beside each is looked for on its own rows, and the page is given back.
        var specks = new DrawnPage(1700, 1700);
        var chance = new Random(11);
        for (int k = 0; k < 90_000; k++)
        {
            specks.Fill(chance.Next(1698), chance.Next(1698), chance.Next(1, 3), chance.Next(1, 3), DrawnPage.Ink);
        }

        var given = Task.Run(() => Find(specks));
        Check(given.Wait(TimeSpan.FromSeconds(60)), "a page of specks is not given back within a minute");

        // Boxes as a model may give them: empty, outside the page, over its edge, as large as numbers go; and the same place again and again,
        // which is looked at until the page is covered twice.
        LineRegion[] odd = [place with { Width = 0 }, place with { Height = -5 }, place with { X = 5000 }, place with { Y = -900 }, new(int.MinValue, 7, int.MaxValue, int.MaxValue), new(int.MaxValue, int.MaxValue, int.MaxValue, 9), new(5, 5, 1, 1)];
        foreach (var sureness in new Func<IReadOnlyList<ImageData>, IReadOnlyList<double>>?[] { null, l => [.. l.Select(_ => 0.9)] })
        {
            Check(Boxes(Find(page, new LineSegmentationOptions { Regions = odd, Sureness = sureness })) == Boxes(Find(page, new LineSegmentationOptions { Sureness = sureness })), "places that are none");
            long asked = 0;
            var often = Find(page, new LineSegmentationOptions { Regions = [.. Enumerable.Repeat(new LineRegion(-50, -50, int.MaxValue, int.MaxValue), 300)], Sureness = sureness is null ? null : l => { asked += l.Count; return sureness(l); } });
            Check(often.Count >= lines.Count && asked < 20 * lines.Count, $"the whole page named 300 times: {often.Count} lines, {asked} asked about");
        }

        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { SmallLetters = -1 }), "letters under no height", ["SmallLetters"]);
        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { EnlargedLetters = 0 }), "letters of no height", ["EnlargedLetters"]);
        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { InkContrast = 0 }), "no contrast", ["InkContrast"]);
        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { WordGap = 0 }), "no word gap", ["WordGap"]);
        ThrowsNaming<ArgumentOutOfRangeException>(() => Find(page, new LineSegmentationOptions { SmallPrintPasses = -1 }), "fewer than no passes", ["SmallPrintPasses"]);
    }

    // Pages on their side and upside down, and a block on its side on an upright page. The words of a DrawnPage stand on a level
    // line and rise to two heights, so their feet tell up from down: the reader here counts them.
    private static void GenericTurnedPages(Device device)
    {
        _ = device;
        int[] orientation = [1, 6, 3, 8];
        var page = new DrawnPage(900, 620);
        page.Words(60, 700, 40, 24);
        for (int row = 0; row < 8; row++)
        {
            page.Words(60, 840 - row % 3 * 90, 110 + row * 44, 16);
        }

        int asked = 0;
        IReadOnlyList<double> Feet(IReadOnlyList<ImageData> lines)
        {
            asked += lines.Count;
            return [.. lines.Select(l =>
            {
                // The lowest rows of the ink hold all letters, the highest only the tall ones.
                var rows = Enumerable.Range(0, l.Height).Select(y => l.Pixels.AsSpan(y * l.Width, l.Width).ToArray().Count(v => v < 0.5f)).ToArray();
                int first = Array.FindIndex(rows, r => r > 0), last = Array.FindLastIndex(rows, r => r > 0);
                return first < 0 ? 0 : rows[last - 1] > rows[first + 1] ? 0.9 : 0.3;
            })];
        }

        var options = new LineSegmentationOptions { Sureness = Feet };
        var upright = TextLineSegmenters.Segment(page.Image, options, TextLineSegmenters.Linked);
        var plain = TextLineSegmenters.Segment(page.Image, options with { Turns = false }, TextLineSegmenters.Linked);
        static string Box(PageLine l) => $"({l.X}, {l.Y}) {l.Width} x {l.Height} turned {l.QuarterTurns}";
        static string Boxes(PageLines p) => $"page {p.QuarterTurns}: " + string.Join("; ", p.Lines.Select(Box));
        Check(upright.QuarterTurns == 0 && upright.Lines.Count == 9 && upright.Lines.Select(Box).SequenceEqual(plain.Lines.Select(Box)), $"an upright page stays as it is: {Boxes(upright)}");
        for (int turn = 1; turn < 4; turn++)
        {
            // Turned clockwise by `turn`, it is laid upright by the turns that are left; its lines are the same pictures, and their boxes
            // are those of the upright page, turned with it.
            var there = ImageOrientation.Apply(page.Image, orientation[turn]);
            var found = TextLineSegmenters.Segment(there, options, TextLineSegmenters.Linked);
            Check(found.QuarterTurns == 4 - turn && found.Lines.Count == upright.Lines.Count && found.Lines.All(l => l.QuarterTurns == 4 - turn && l.Turned == (turn != 2)), $"turned by {turn}: {Boxes(found)}");
            for (int i = 0; i < found.Lines.Count; i++)
            {
                var (u, l) = (upright.Lines[i], found.Lines[i]);
                var box = ImageOrientation.Apply(new BoundingBox(u.X, u.Y, u.Width, u.Height), 900, 620, orientation[turn]);
                Check(Math.Abs(box.X - l.X) <= 1 && Math.Abs(box.Y - l.Y) <= 1 && l.Width == box.Width && l.Height == box.Height && l.Image.Width == u.Image.Width && l.Image.Pixels.SequenceEqual(u.Image.Pixels),
                    $"turned by {turn}, line {i + 1}: {Box(l)}, upright {Box(u)}");
            }
        }

        // Nobody to ask: a page on its side is turned clockwise, whichever way it lies; one upside down stays; asked for nothing, all stay.
        asked = 0;
        var alone = new LineSegmentationOptions();
        Check(Find(1).QuarterTurns == 1 && Find(3).QuarterTurns == 1 && Find(3).Lines.Count == 9 && Find(2).QuarterTurns == 0 && asked == 0, $"without a reader: {Boxes(Find(1))}");
        Check(TextLineSegmenters.Segment(ImageOrientation.Apply(page.Image, 6), options with { Turns = false }, TextLineSegmenters.Linked).QuarterTurns == 0 && asked == 0, "Turns off: as the page lies");
        PageLines Find(int turn) => TextLineSegmenters.Segment(ImageOrientation.Apply(page.Image, orientation[turn]), alone, TextLineSegmenters.Linked);

        // A table's worth of words on their side between level rows, running up the page, then down it.
        foreach (bool up in new[] { true, false })
        {
            var inner = new DrawnPage(420, 300);
            for (int row = 0; row < 6; row++)
            {
                inner.Words(10, 410, 20 + row * 44, 16);
            }

            var aside = ImageOrientation.Apply(inner.Image, up ? 8 : 6);                       // 300 wide, 420 high
            var mixed = new DrawnPage(900, 700);
            for (int row = 0; row < 3; row++)
            {
                mixed.Words(60, 840, 30 + row * 40, 16);
                mixed.Words(60, 840, 590 + row * 36, 16);
            }

            mixed.Paste(aside, 300, 156);
            var found = TextLineSegmenters.Segment(mixed.Image, options, TextLineSegmenters.Linked);
            var side = found.Lines.Where(l => l.Turned).ToList();
            Check(found.QuarterTurns == 0 && found.Lines.Count == 12 && side.Count == 6 && side.All(l => l.QuarterTurns == (up ? 1 : 3) && l.X >= 296 && l.X + l.Width <= 604 && l.Y >= 150 && l.Y + l.Height <= 582 && l.Image.Width > 300)
                  && found.Lines.Skip(3).Take(6).SequenceEqual(side) && (up ? side[0].X < side[5].X : side[0].X > side[5].X), $"a block on its side, {(up ? "up" : "down")}: {Boxes(found)}");
        }
    }

    // How sure a made-up reader is of a line: words of a DrawnPage have all their letters in the lowest rows and only the tall ones in
    // the highest, so it knows words that stand on their feet; what is no row of letters it is not sure of.
    private static double Feet(ImageData line)
    {
        int ink = 0, starts = 0;
        var rows = new int[line.Height];
        float middle = (line.Pixels.Min() + line.Pixels.Max()) / 2;
        for (int y = 0; y < line.Height; y++)
        {
            for (int x = 0; x < line.Width; x++)
            {
                bool dark = line.Pixels[y * line.Width + x] < middle;
                rows[y] += dark ? 1 : 0;
                ink += dark ? 1 : 0;
                starts += dark && (x == 0 || line.Pixels[y * line.Width + x - 1] >= middle) ? 1 : 0;
            }
        }

        int first = Array.FindIndex(rows, r => r > 0), last = Array.FindLastIndex(rows, r => r > 0), high = last - first + 1;
        if (first < 0 || high < 6)
        {
            return 0;
        }

        // Strokes side by side, as many on each row as a line of letters this long has.
        double strokes = starts / (double)high * high / line.Width, fill = ink / (double)(line.Width * high);
        int top = rows.Skip(first + high / 8).Take(Math.Max(1, high / 5)).Sum(), feet = rows.Skip(last + 1 - high / 8 - Math.Max(1, high / 5)).Take(Math.Max(1, high / 5)).Sum();
        return strokes is < 0.5 or > 3 || fill is < 0.15 or > 0.6 ? 0.4 : feet > 1.15 * top ? 0.97 : 0.5;
    }

    // Places the caller names, with a reader to ask: words along a stamp's frame, colour under black, drawn words in pieces.
    private static void GenericNamedPlaces(Device device)
    {
        _ = device;
        static IReadOnlyList<double> Sure(IReadOnlyList<ImageData> lines) => [.. lines.Select(Feet)];
        static string Boxes(PageLines p) => string.Join("; ", p.Lines.Select(l => $"({l.X}, {l.Y}) {l.Width} x {l.Height} in {l.Region} sure {l.Sureness:0.00}{(l.Curved ? " curved" : "")}"));
        var options = new LineSegmentationOptions { Sureness = Sure };

        // An oval stamp: a double frame, words over the top with their heads outward and under it with their feet outward, a row in it.
        var page = new DrawnPage(900, 700);
        page.Words(60, 840, 30, 16);
        page.Words(380, 540, 352, 16);
        page.Oval(460, 360, 200, 130, 2);
        page.Oval(460, 360, 192, 122, 2);
        page.Around(460, 360, 180, 110, -2.5, -0.64, 18, outward: true);
        page.Around(460, 360, 180, 110, 2.35, 0.79, 18, outward: false);
        var place = new LineRegion(250, 220, 420, 280) { Kind = LineRegionKind.Stamp };
        var found = TextLineSegmenters.Segment(page.Image, options with { Regions = [place] }, TextLineSegmenters.Linked);
        var ring = found.Lines.Where(l => l.Curved && l.Sureness > 0.9).ToList();
        Check(ring.Count == 2 && ring.All(l => l.Region == 0 && l.Image.Width > 8 * l.Image.Height) && ring.Exists(l => l.Y + l.Height < 380) && ring.Exists(l => l.Y > 340)
              && found.Lines.Any(l => !l.Curved && l.Sureness > 0.9 && l.X is > 370 and < 385 && l.Y is > 340 and < 352) && found.Lines.Any(l => l is { Region: null, Sureness: null, Y: < 40 }),
            $"words along a stamp's frame: {Boxes(found)}");
        var plain = TextLineSegmenters.Segment(page.Image, new LineSegmentationOptions { Regions = [place] }, TextLineSegmenters.Linked);
        Check(!plain.Lines.Any(l => l.Curved || l.Sureness is not null), $"nobody to ask: the place is looked at as before: {Boxes(plain)}");

        // Red words under black strokes that cross them: the colour by itself shows them.
        DrawnPage black = new(900, 300), red = new(900, 300);
        black.Words(60, 840, 30, 16);
        red.Words(300, 620, 150, 20);
        for (int k = 0; k < 14; k++)
        {
            black.Stroke(290 + k * 26, 120, 330 + k * 26, 200, 3);
        }

        float[] dark = black.Image.Pixels, tone = red.Image.Pixels, colours = new float[3 * dark.Length];
        for (int i = 0; i < dark.Length; i++)
        {
            colours[i] = Math.Min(dark[i], Math.Max(tone[i], 0.85f));
            colours[dark.Length + i] = colours[2 * dark.Length + i] = Math.Min(dark[i], tone[i]);
        }

        var stamped = new ImageData(colours, 3, 300, 900);
        found = TextLineSegmenters.Segment(stamped, options with { Regions = [new LineRegion(280, 110, 380, 100) { Kind = LineRegionKind.Stamp }] }, TextLineSegmenters.Linked);
        Check(found.Lines.Count(l => l.Region == 0 && l.Sureness > 0.9 && l.X is > 290 and < 302 && l.Width > 280) == 1, $"red words under black strokes: {Boxes(found)}");

        // One line of drawn words whose parts stand too far apart for a line: as a whole it is read.
        page = new DrawnPage(900, 300);
        page.Words(60, 840, 30, 16);
        page.Words(200, 330, 140, 24);
        page.Words(430, 560, 140, 24);
        found = TextLineSegmenters.Segment(page.Image, options with { Regions = [new LineRegion(190, 130, 380, 44) { Kind = LineRegionKind.Drawn }] }, TextLineSegmenters.Linked);
        Check(found.Lines.Count == 2 && found.Lines[1] is { Region: 0, Sureness: > 0.9, Width: > 320 }, $"drawn words as one line: {Boxes(found)}");

        // A stamp's place with hardly any ink, one small word in its middle: no oval has ink on it, and the search for the largest one ends.
        page = new DrawnPage(900, 700);
        page.Words(60, 840, 30, 16);
        page.Words(440, 480, 352, 16);
        var open = Task.Run(() => TextLineSegmenters.Segment(page.Image, options with { Regions = [place] }, TextLineSegmenters.Linked));
        Check(open.Wait(TimeSpan.FromSeconds(30)) && !open.Result.Lines.Any(l => l.Curved), "a stamp's place without a frame: the search does not end, or found a curve");
    }

    // ------------------------------------------------------------------ G12: text matching

    private sealed class FailingMatcher : ITextMatcher
    {
        public string Name => TextMatchers.SemiGlobal;

        public TextMatch? Best(string draft, string text, int from, TextMatchOptions options) => throw new InvalidOperationException("broken on purpose");
    }

    private static TextMatchSearch Search(ITextMatcher matcher, TextMatchOptions? options = null) =>
        (draft, text, from) => matcher.Best(draft, text, from, options ?? new TextMatchOptions()) is { } span ? (span.Start, span.Length, span.Distance) : null;

    private static void GenericTextMatching(Device device)
    {
        _ = device;
        Check(TextMatchers.Origin(TextMatchers.SemiGlobal) == Overrides.Library && TextMatchers.Default(TextMatchers.SemiGlobal) is Idrak.Text.SemiGlobalMatcher, "the library registers semi-global");
        var library = TextMatchers.Default(TextMatchers.SemiGlobal)!;
        Conformance.CheckTextMatcher(Search(TextMatchers.Get(TextMatchers.SemiGlobal)), Search(library)).ThrowIfFailed();
        var free = new TextMatchOptions { WordBoundaries = false };
        Conformance.CheckTextMatcher(Search(library, free), wordBoundaries: false).ThrowIfFailed();

        // The OCR app's drafts snapped to its page's text, as its alignment did.
        string page = "the first line here then a second line and the third one";
        var aligned = TextMatchers.Align(["the frst line hre", "zzzzzzzzzzzzzzzzzzzz", "a secnd line", "the thrd one"], page);
        Check(aligned[0]?.Text.Trim() == "the first line here" && aligned[1] is null && aligned[2]?.Text.Trim() == "a second line" && aligned[3]?.Text.Trim() == "the third one",
            $"aligned: {string.Join(" | ", aligned.Select(a => a?.Text ?? "(none)"))}");
        Check(aligned[0]!.Match is > 0.8 and < 1 && aligned[0]!.Span.Distance == 2 && aligned[2]!.Span.Start >= aligned[0]!.Span.Start + aligned[0]!.Span.Length,
            $"match {aligned[0]!.Match}, distance {aligned[0]!.Span.Distance}; in order");
        var exact = TextMatchers.Align(["the first line here", "a secnd line"], page, new TextMatchOptions { MaxError = 0 });
        Check(exact[0] is { Match: 1 } && exact[1] is null, "MaxError 0: only exact drafts align");
        var span = TextMatchers.Best("secnd", page, 0, free)!.Value;
        Check(page.Substring(span.Start, span.Length) == "second" && span.Distance == 1, $"without word boundaries: '{page.Substring(span.Start, span.Length)}'");
        Check(TextMatchers.Best("", page) is null && TextMatchers.Best("line", page, page.Length) is null, "nothing to match");
        ThrowsNaming<NotSupportedException>(() => TextMatchers.Get("nobody"), "an unknown matcher", ["'nobody' is not registered (registered: semi-global", "TextMatchers.Register"]);

        TextMatchers.Register(new FailingMatcher());
        TextMatchers.SetPolicy(TextMatchers.SemiGlobal, SlotPolicy.FallBack);
        try
        {
            Check(TextMatchers.Origin(TextMatchers.SemiGlobal) != Overrides.Library && TextMatchers.Best("a secnd line", page)?.Distance == 1, "a failing app matcher falls back on the library's");
        }
        finally
        {
            TextMatchers.Unregister(TextMatchers.SemiGlobal);
            TextMatchers.SetPolicy(TextMatchers.SemiGlobal, SlotPolicy.Throw);
        }
    }

    // ------------------------------------------------------------------ G13: reading order

    private static void GenericReadingOrder(Device device)
    {
        _ = device;
        Check(ReadingOrders.Names.Contains(ReadingOrders.Bidi) && ReadingOrders.Names.Contains(ReadingOrders.Runs)
              && ReadingOrders.Origin(ReadingOrders.Bidi) == Overrides.Library && ReadingOrders.Origin(ReadingOrders.Runs) == Overrides.Library, "the library registers bidi and runs");
        Conformance.CheckReadingOrder(ReadingOrders.Runs).ThrowIfFailed();
        Conformance.CheckReadingOrder(ReadingOrders.Bidi).ThrowIfFailed();
        Conformance.CheckReadingOrder(ReadingOrders.Bidi, ReadingOrders.Get(ReadingOrders.Bidi)).ThrowIfFailed();
        var runs = ReadingOrders.Get(ReadingOrders.Runs);
        var bidi = ReadingOrders.Get(ReadingOrders.Bidi);

        // The OCR app's test line: both give its columns; runs undoes itself.
        string logical = "با 123 س abc de م ١٢", columns = "با 321 س ed cba م ٢١";
        Check(runs.ToColumns(logical, true) == columns && bidi.ToColumns(logical, true) == columns, $"runs '{runs.ToColumns(logical, true)}', bidi '{bidi.ToColumns(logical, true)}'");
        Check(runs.FromColumns(columns, true) == logical && bidi.FromColumns(columns, true) == logical, "both read the line back");
        Check(runs.ToColumns("the river", false) == "the river" && bidi.ToColumns("the river", false) == "the river", "a left-to-right line of Latin as it is");
        Check(runs.ToColumns("the باب سم end", false) == "the مس باب end", "runs: Arabic reversed in a left-to-right line");

        // The columns are what the picture shows, brackets in the shape it shows; read back, the word comes before its number
        // and its bracket. Signs between letters, a bracket that follows them and the numbers in a run are the run's; numbers
        // keep their own order in it; a line of the other direction's letters alone is a paragraph of that direction.
        foreach (var (text, met, rightToLeft) in new[]
        {
            ("name@place.org", "gro.ecalp@eman", true), ("this & that | 12", "21 | taht & siht", true), ("one (two) three.", ".eerht (owt) eno", true), ("(6) ab [c]", "[c] ba (6)", true),
            ("باب ab (cd) ef سم", "باب fe (dc) ba سم", true), ("باب (ab) سم", "باب (ba) سم", true), ("باب (سم) ab & cd", "باب (سم) dc & ba", true), ("(12)", "(21)", true),
            ("باب river name (RN) سم", "باب (NR) eman revir سم", true), ("باب river (RN).", "باب (NR) revir.", true), ("باب river 12% سم", "باب %21 revir سم", true), ("باب 12-3-4 سم", "باب 21-3-4 سم", true),
            ("باب (سم).", ".(مس) باب", false), ("the باب & سم end", "the مس & باب end", false), ("the باب (سم) end", "the (مس) باب end", false), 
            ("the باب 16/1/1443 سم end", "the مس 16/1/1443 باب end", false), ("the باب 16-1 سم end", "the مس 1-16 باب end", false), ("river-491 باب", "river-491 باب", false), ("the باب12 end", "the 12باب end", false),
        })
        {
            Check(runs.ToColumns(text, rightToLeft) == met, $"runs: '{text}' is met as '{runs.ToColumns(text, rightToLeft)}', not '{met}'");
            Check(runs.FromColumns(met, rightToLeft) == text, $"runs: '{met}' is read back as '{runs.FromColumns(met, rightToLeft)}', not '{text}'");
        }

        // On lines of words of both directions, numbers, short forms in brackets and signs: the Unicode order's columns
        // (brackets' shapes aside), and read back, a text with the same columns.
        var random = new Random(7);
        string[] words = ["باب", "سم", "النهر", "river", "name", "AB-2", "12", "3.14", "١٢", "12-3", "50%"];
        string[] joints = [" ", " ", " ", " - ", ", ", " & ", "/"];
        static string Plain(string text) => text.Replace(')', '(');
        int lost = 0;                                                     // left-to-right lines whose run begins with a number behind a bracket
        for (int i = 0; i < 2000; i++)
        {
            string text = "";
            for (int w = random.Next(1, 9); w > 0; w--)
            {
                string word = words[random.Next(words.Length)];
                text += (text.Length == 0 ? "" : joints[random.Next(joints.Length)]) + (random.Next(5) == 0 ? $"({word})" : word);
            }

            foreach (bool rightToLeft in new[] { true, false })
            {
                string shown = runs.ToColumns(text, rightToLeft), back = runs.FromColumns(shown, rightToLeft);
                bool both = text.Any(char.IsAsciiLetter) && text.Any(x => x is >= 'ء' and <= 'ي');
                Check(!both || Plain(shown) == Plain(bidi.ToColumns(text, rightToLeft)), $"runs: '{text}' is met as '{shown}', by the Unicode order as '{bidi.ToColumns(text, rightToLeft)}'");
                bool same = runs.ToColumns(back, rightToLeft) == shown;
                lost += same ? 0 : 1;
                Check(same || !rightToLeft, $"runs: '{text}' is read back as '{back}', which has other columns");
            }
        }

        Check(lost <= 40, $"runs: {lost} of 2,000 left-to-right lines are read back as a text with other columns");

        // A line neither order reorders (Latin and European digits left to right, Arabic words alone right to left) comes back
        // as the same string, nothing allocated.
        string latin = "the river 12%", arabic = "باب سم";
        foreach (var order in new[] { runs, bidi })
        {
            Check(ReferenceEquals(order.ToColumns(latin, false), latin) && ReferenceEquals(order.FromColumns(latin, false), latin)
                  && ReferenceEquals(order.ToColumns(arabic, true), arabic) && ReferenceEquals(order.FromColumns(arabic, true), arabic), $"{order.Name}: an unchanged line is not given back as it is");
        }

        // Where the two differ: bidi reads a number after a Latin word back before it (both texts give the same columns), and
        // takes a line of Latin letters in a right-to-left line for a right-to-left paragraph.
        string latinNumber = "س abc 123", latinColumns = "س 321 cba";
        Check(runs.ToColumns(latinNumber, true) == latinColumns && bidi.ToColumns(latinNumber, true) == latinColumns, "a Latin word and a number: the same columns");
        Check(runs.FromColumns(latinColumns, true) == latinNumber && bidi.FromColumns(latinColumns, true) == "س 123 abc"
              && bidi.ToColumns("س 123 abc", true) == latinColumns, $"bidi reads them back as '{bidi.FromColumns(latinColumns, true)}'");
        Check(runs.ToColumns("abc ١٢", true) == "٢١ cba" && bidi.ToColumns("abc ١٢", true) == "cba ٢١",
            $"Arabic-Indic digits after Latin: runs '{runs.ToColumns("abc ١٢", true)}', bidi '{bidi.ToColumns("abc ١٢", true)}'");
        ThrowsNaming<NotSupportedException>(() => ReadingOrders.Get("nobody"), "an unknown order", ["'nobody' is not registered (registered: ", "bidi", "ReadingOrders.Register"]);
    }

    // ------------------------------------------------------------------ G14: the line-recognition task

    private const string LineFamily = "IdrakTestLines";

    // The test's line recognizer: conv 3x3 → ReLU → average over the height → columns as a sequence → a score per class.
    private sealed class TestLineFamily(string name = LineFamily, Func<ImageModel, ImageModel>? change = null) : IImageModelFamily
    {
        public string Name => name;

        public ImageModel Read(ImageCheckpoint checkpoint)
        {
            var tensors = checkpoint.RequireTensors();
            int height = (int?)checkpoint.Config["line_height"] ?? 8;
            var network = new Sequential(
                StoredWeights.Conv2d(tensors, "conv", padding: (1, 1), device: checkpoint.Device), new ReLU(), new AvgPool2d((height, 1)),
                new Lambda(x => x.Permute(0, 3, 1, 2).Reshape(x.Shape[0], x.Shape[3], x.Shape[1] * x.Shape[2]), "ColumnsToSequence"),
                StoredWeights.Linear(tensors, "fc", checkpoint.Options.Weights, checkpoint.Device));
            var model = new ImageModel
            {
                Architecture = checkpoint.Architecture,
                Task = ImageTask.LineRecognition,
                Network = network,
                Preprocessor = new ImagePreprocessor { Height = height, Width = height, Normalize = false },
                Channels = 1,
                Labels = checkpoint.Labels(),
                Lines = new LineRecognitionSettings
                {
                    Height = height, RightToLeft = (string?)checkpoint.Config["direction"] == "rtl", ReadingOrder = (string?)checkpoint.Config["reading_order"],
                },
            };
            return change is null ? model : change(model);
        }
    }

    // A line recognizer checkpoint of the test family: blank, a, b, c.
    private static string LineCheckpoint(string folder, string architecture = LineFamily)
    {
        Directory.CreateDirectory(folder);
        var random = new Random(21);
        SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"),
        [
            ("conv.weight", [4, 1, 3, 3], RandomArray(random, 36)), ("conv.bias", [4], RandomArray(random, 4)),
            ("fc.weight", [4, 4], RandomArray(random, 16)), ("fc.bias", [4], RandomArray(random, 4)),
        ], SafeTensorType.F32);
        File.WriteAllText(Path.Combine(folder, "config.json"),
            $$$"""{"architectures": ["{{{architecture}}}"], "line_height": 8, "id2label": {"0": "", "1": "a", "2": "b", "3": "c"}}""");
        return folder;
    }

    private static ImageModelUnderTest LineModelUnderTest(string path, Device device)
    {
        var model = ImageModels.Load(path, new ImageModelOptions { Device = device });
        var reader = model.LineReader();
        return new ImageModelUnderTest("line-recognition", model.Labels, images => [.. reader.Read(images).Select(l => l.Labels.Select(v => (float)v).ToArray())], model);
    }

    private static void GenericLineRecognitionTask(Device device)
    {
        string folder = TempFolder("lines-family");
        ImageModelFamilies.Register(new TestLineFamily());
        ImageModelFamilies.Register(new TestLineFamily("IdrakTestLinesNoSettings", m => m with { Lines = null }));
        ImageModelFamilies.Register(new TestLineFamily("IdrakTestLinesBlank", m => m with { Lines = m.Lines! with { Blank = 9 } }));
        ImageModelFamilies.Register(new TestLineFamily("IdrakTestLinesNoLabels", m => m with { Labels = null }));
        try
        {
            string path = LineCheckpoint(Path.Combine(folder, "lines"));
            using (var model = ImageModels.Load(path, new ImageModelOptions { Device = device }))
            {
                Check(model.Task == ImageTask.LineRecognition && model.Lines is { Height: 8, Stride: 1, Blank: 0, RightToLeft: false } && model.InputShape is null
                      && model.Labels!.SequenceEqual(["", "a", "b", "c"]), "the description");
                var reader = model.LineReader();
                ImageData[] lines = [LineImage("abc"), LineImage("cab a"), LineImage("b", 16)];
                var read = reader.Read(lines);
                Check(read.Count == 3 && read.All(r => r.Text.All(c => c is 'a' or 'b' or 'c') && r.Confidence is >= 0 and <= 1 && r.Labels.All(l => l is >= 1 and <= 3)),
                    $"readings: {string.Join(" | ", read.Select(r => $"{r.Text} {r.Confidence}"))}");
                for (int i = 0; i < lines.Length; i++)
                {
                    var alone = reader.Read([lines[i]])[0];
                    Check(alone.Text == read[i].Text && alone.Labels.SequenceEqual(read[i].Labels) && Math.Abs(alone.LogProbability - read[i].LogProbability) < 1e-4,
                        $"line {i + 1} alone as in the batch");
                }

                // Tens of thousands of lines of one width, as a page of specks gives them: asked about in portions, each as sure as alone.
                var sure = reader.Sureness([.. Enumerable.Range(0, 40_000).Select(i => lines[i % 1000 == 999 ? 1 : 0])]);
                double[] own = [reader.Sureness([lines[0]])[0], reader.Sureness([lines[1]])[0]];
                Check(sure.Count == 40_000 && sure.Select((v, i) => Math.Abs(v - own[i % 1000 == 999 ? 1 : 0])).Max() < 1e-5, $"how sure of many lines: {sure[0]} and {sure[999]}, alone {own[0]} and {own[1]}");

                ExpectRefusal<InvalidOperationException>(() => model.Classifier(), "is a line-recognition model, not a classification one", "the wrong predictor");
                ExpectRefusal<NotSupportedException>(() => model.LineReader("nobody"), "No CTC decoder 'nobody'", "an unknown decoder");

                // Prepared as the OCR app prepared its lines: ink high on 0, stretched, scaled to the height, flipped for rtl.
                var image = LineImage("ab");
                var prepared = ModelLineReader.Prepare(image, new LineRecognitionSettings { Height = 8, Stride = 4 });
                Check(prepared.Height == 8 && prepared.Width == Math.Max(4, (int)Math.Round(image.Width * 8.0 / image.Height)) && prepared.Pixels.Max() > 0.9f && prepared.Pixels.Min() == 0f,
                    $"prepared {prepared.Width} wide, values {prepared.Pixels.Min()}..{prepared.Pixels.Max()}");
                var flipped = ModelLineReader.Prepare(image, new LineRecognitionSettings { Height = 8, Stride = 4, RightToLeft = true });
                Check(Enumerable.Range(0, prepared.Width).All(x => flipped.Pixels[3 * prepared.Width + x] == prepared.Pixels[3 * prepared.Width + prepared.Width - 1 - x]), "right to left: flipped");

                // A reading order: the labels in column order, the text logical.
                var rtl = new ModelLineReader(model.Network, model.Labels!, model.Lines! with { RightToLeft = true, ReadingOrder = ReadingOrders.Runs }, device: device);
                var (ids, unknown) = rtl.Encode("ab cz");
                Check(ids.SequenceEqual([3, 2, 1]) && unknown.SequenceEqual(["z", " "]), $"encoded {string.Join(",", ids)}, unknown {string.Join(",", unknown)}");
                Check(rtl.Text([1, 2, 3]) == "cba" && rtl.Text([0, 3, 2, 1, 9]) == "abc", "decoded to logical order; the blank and ids out of range add nothing");
            }

            var samples = new[]
            {
                new ImageFamilySample(path, [LineImage("abc"), LineImage("ca"), LineImage("bbb", 10)], Tolerance: 0f),
                new ImageFamilySample(LineCheckpoint(Path.Combine(folder, "nobody"), "NobodysLines"), Error: "Image model family 'NobodysLines' is not registered"),
            };
            Conformance.CheckImageModelFamily(p => LineModelUnderTest(p, device), samples, new ContractCheckOptions { RandomCases = 4 }).ThrowIfFailed();

            var options = new ImageModelOptions { Device = device };
            ExpectRefusal<InvalidOperationException>(() => ImageModels.Load(path, options with { Architecture = "IdrakTestLinesNoSettings" }), "a line recognizer without line settings", "no settings");
            ExpectRefusal<InvalidOperationException>(() => ImageModels.Load(path, options with { Architecture = "IdrakTestLinesBlank" }), "blank 9 outside the 4 classes", "the blank");
            ExpectRefusal<InvalidOperationException>(() => ImageModels.Load(path, options with { Architecture = "IdrakTestLinesNoLabels" }), "a line recognizer without its labels", "no labels");
        }
        finally
        {
            foreach (string name in new[] { LineFamily, "IdrakTestLinesNoSettings", "IdrakTestLinesBlank", "IdrakTestLinesNoLabels" })
            {
                ImageModelFamilies.Unregister(name);
            }

            Directory.Delete(folder, recursive: true);
        }
    }

    private static void GenericLineRecognitionCli(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                         // the commands' wiring, not the device
        }

        string d = device.ToString(), folder = TempFolder("lines-cli"), cache = Path.Combine(folder, "cache"), data = Path.Combine(folder, "lines");
        ImageModelFamilies.Register(new TestLineFamily());
        try
        {
            var random = new Random(4);
            Directory.CreateDirectory(data);
            for (int i = 0; i < 12; i++)
            {
                string text = new([.. Enumerable.Range(0, random.Next(2, 6)).Select(_ => "abc"[random.Next(3)])]);
                ImageEncoders.Save(Path.Combine(data, $"line-{i:D2}.png"), LineImage(text));
                File.WriteAllText(Path.Combine(data, $"line-{i:D2}.txt"), text + "\n");
            }

            File.WriteAllText(Path.Combine(data, "empty.txt"), "");
            ImageEncoders.Save(Path.Combine(data, "empty.png"), LineImage("ab"));          // not transcribed: left out

            // A builder network ending in [steps, classes]: the data's three characters and the blank.
            string spec = Path.Combine(folder, "lines.json"), package = Path.Combine(folder, "lines.ikm");
            File.WriteAllText(spec, Network.Image(1, 8, 16).Conv2d(4, 3, padding: 1).ReLU().AvgPool2d((8, 1)).ColumnsToSequence().Linear(4).Named("lines").ToJson().ToJsonString());
            var trained = TrainCliJson("train", spec, "--task", "line-recognition", "--data", data, "--direction", "rtl", "--epochs", "2", "--batch", "4", "--validation", "0.25",
                "--augment", "noise(std=0.02)", "-o", package, "--cache", cache, "-d", d);
            Check((string?)trained["task"] == "line-recognition" && trained["classes"]!.AsArray().Select(c => (string?)c).SequenceEqual(["", "a", "b", "c"])
                  && (int)trained["trainingLines"]! == 9 && (int)trained["evaluationLines"]! == 3 && trained["metrics"]!["cer"] is not null && trained["metrics"]!["wer"] is not null
                  && File.Exists(package), $"train: {trained}");
            var predicted = TrainCliJson("predict", package, data, "-d", d);
            var rows = predicted["predictions"]!.AsArray();
            Check((string?)predicted["task"] == "line-recognition" && rows.Count == 13 && rows.All(r => ((string)r!["text"]!).All(c => c is 'a' or 'b' or 'c'))
                  && rows.All(r => (double)r!["confidence"]! is >= 0 and <= 1), $"predict with the package: {predicted}");
            var beam = TrainCliJson("predict", package, Path.Combine(data, "line-00.png"), "--decoder", "beam", "-d", d);
            Check((string?)beam["decoder"] == "beam" && beam["predictions"]!.AsArray().Count == 1, $"--decoder beam: {beam}");
            var badDecoder = TrainCli("predict", package, data, "--decoder", "nobody", "-d", d);
            Check(badDecoder.Code == 2 && badDecoder.Err.Contains("greedy", StringComparison.Ordinal), $"an unknown decoder: {badDecoder.Err}");

            // A family fine-tuned (its weights written), then read with --weights.
            string checkpoint = LineCheckpoint(Path.Combine(folder, "family")), tuned = Path.Combine(folder, "tuned.ikw");
            var fine = TrainCliJson("train", checkpoint, "--data", data, "--epochs", "1", "--batch", "4", "--validation", "0", "-o", tuned, "--cache", cache, "-d", d);
            Check((string?)fine["task"] == "line-recognition" && File.Exists(tuned) && (int)fine["evaluationLines"]! == 0, $"fine-tune: {fine}");
            var read = TrainCliJson("predict", checkpoint, data, "--weights", tuned, "-d", d);
            Check(read["predictions"]!.AsArray().Count == 13, $"predict with the family and --weights: {read}");

            // Resumed at a rate that ruins it, the run keeps its best epoch's weights and scores.
            string run = (string)trained["run"]!, bestWeights = Path.Combine(run, "best.ikw"), settingsFile = Path.Combine(run, "run.json");
            byte[] kept = File.ReadAllBytes(bestWeights);
            var settings = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(settingsFile))!;
            settings["learning_rate"] = 1e30;
            File.WriteAllText(settingsFile, settings.ToJsonString());
            var ruined = TrainCliJson("resume", run, "--epochs", "1", "-d", d);
            Check((int?)ruined["bestEpoch"] == (int?)trained["bestEpoch"] && File.ReadAllBytes(bestWeights).AsSpan().SequenceEqual(kept)
                  && ruined["metrics"]!.ToJsonString() == trained["metrics"]!.ToJsonString(), $"a worse epoch replaced the best one: {ruined}, before: {trained}");

            // Refusals: options that are not a line recognizer's, a network of the wrong width, --direction with a family.
            var badLoss = TrainCli("train", spec, "--task", "line-recognition", "--data", data, "--loss", "dice", "--cache", cache, "-d", d);
            Check(badLoss.Code == 2 && badLoss.Err.Contains("CTC", StringComparison.Ordinal), $"--loss on lines: {badLoss.Err}");
            string wide = Path.Combine(folder, "wide.json");
            File.WriteAllText(wide, Network.Image(1, 8, 16).Conv2d(4, 3, padding: 1).AvgPool2d((8, 1)).ColumnsToSequence().Linear(6).ToJson().ToJsonString());
            var badWidth = TrainCli("train", wide, "--task", "line-recognition", "--data", data, "--epochs", "1", "--cache", cache, "-d", d);
            Check(badWidth.Code == 1 && badWidth.Err.Contains("make its last layer 4 wide", StringComparison.Ordinal), $"6 classes for 3 characters: {badWidth.Code} {badWidth.Err}");
            var badDirection = TrainCli("train", checkpoint, "--data", data, "--direction", "rtl", "--cache", cache, "-d", d);
            Check(badDirection.Code == 2 && badDirection.Err.Contains("--direction", StringComparison.Ordinal), $"--direction with a family: {badDirection.Err}");
        }
        finally
        {
            ImageModelFamilies.Unregister(LineFamily);
            Directory.Delete(folder, recursive: true);
        }
    }
}
