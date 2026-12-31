// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;

// What real pages are like: the measures (PageMeasures), the statistics they are gathered in (PageStatistics) and the run
// over files (PageMeasurer), on documents written here, whose fonts, sizes and colours are known.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PageMeasureGroup =
    [
        ("page measures: page and fonts are the library's; a name nobody registered is refused, and so are a measure with no column, a bad name, a setting a measure does not take and settings of a measure that is not run", PageMeasureRegistry),
        ("page measures: a document's fonts, weights, slants, sizes, turns and colours are those it was written with, by characters; hidden text and text under a scan do not count; what is not said is unknown", PageMeasureFonts),
        ("page measures: a font's name: without its tags and a printer's numbers; a resource's name, a number or one a program made up is none, and the embedded program's own is taken; else unknown, with why", PageMeasureNames),
        ("page measures: what a page is (a scan as stored, drawn, an image with text over it, blank, an image file), its size, way, resolution and pixels; the pixels are the scan's own", PageMeasurePages),
        ("page measures: a picture over a page's text: pale (its own opacity, its group's, a mask, a soft mask, a stencil) or multiplied it leaves the page drawn and its fonts counted; a scan stays one with hidden text under or over it, in strips, in layers, behind a mask", PageMeasurePictures),
        ("page measures: a page knows its document while it is measured (its other pages read from several threads), and holds it no longer", PageMeasureDocument),
        ("page measures: the suite passes on page and fonts, and fails a measure that gives the page's text away or measures a page otherwise the second time", PageMeasureSuiteChecks),
        ("page statistics: distributions, means, quantiles, shares, what is unknown and rows a page; steps joined two by two when there are too many; written and read back to the same bytes; other files are refused", PageStatisticsFile),
        ("page statistics: pages kept whole: as many as asked, every kind of page among them, a rare one too, the weights together the pages measured; the same pages whatever came first; picked by weight", PageStatisticsSamples),
        ("page measurer: folders in folders, documents and images: the same file with 1, 3 and 16 workers; damaged and locked files left out, counted and named to the person alone; no name and no text in the file unless asked", PageMeasurerRuns),
        ("page measurer: a number of pages is chosen by the seed over all files, the same ones every time; memory held to a small limit still measures every page; stopping stops", PageMeasurerSampling),
    ];

    private static void PageMeasureRegistry(Device device)
    {
        CpuOnly(device);
        Check(PageMeasures.Names.Contains("page") && PageMeasures.Names.Contains("fonts") && PageMeasures.Origin("fonts") == Overrides.Library && PageMeasures.Describe().Contains("fonts: ", StringComparison.Ordinal),
            $"the library's measures: {PageMeasures.Describe()}");
        ThrowsNaming<NotRegisteredException>(() => PageMeasures.Get("no-such-measure"), "an unknown measure", "no-such-measure", "PageMeasures.Register");
        ThrowsNaming<ArgumentException>(() => PageMeasures.Register(new ToyMeasure("Bad Name")), "a bad name", "Bad Name");
        ThrowsNaming<ArgumentException>(() => PageMeasures.Register(new ToyMeasure("toy", columns: [])), "no column", "toy");
        ThrowsNaming<ArgumentException>(() => PageMeasures.Register(new ToyMeasure("toy", columns: [MeasuredColumn.Word("a", "a"), MeasuredColumn.Word("a", "a")])), "two columns of one name", "two columns named a");
        var fonts = PageMeasures.Get("fonts");
        ThrowsNaming<ArgumentException>(() => fonts.Read(new Dictionary<string, string> { ["colour"] = "1" }), "a setting it does not take", "colour", "grey");
        ThrowsNaming<ArgumentException>(() => fonts.Read(new Dictionary<string, string> { ["grey"] = "2" }), "a setting out of its range", "grey");
        var settings = PageMeasures.ParseSettings("fonts.grey=0.2, page.x=1,fonts.GREY=0.3");
        Check(settings.Count == 2 && settings["fonts"]["grey"] == "0.3" && settings["page"]["x"] == "1", "settings by measure, the last of a key given twice");
        ThrowsNaming<ArgumentException>(() => PageMeasures.ParseSettings("grey=1"), "a setting of no measure", "MEASURE.KEY=VALUE");
        string file = FontData("LICENSE-DejaVu.txt");
        ThrowsNaming<ArgumentException>(() => PageMeasurer.Measure([file], new PageMeasurerOptions { Measures = ["page"], Settings = PageMeasures.ParseSettings("fonts.grey=0.2") }), "settings of a measure that is not run", "fonts", "not run");
        ThrowsNaming<FileNotFoundException>(() => PageMeasurer.Measure(["no-such-folder"]), "an input that is not there", "no-such-folder");

        // A shape's place as the shapes layout reads it: from the side the text starts at.
        var sample = new PageSample(1, []);
        string Placed(bool rtl) => new PageLikeness(sample, new Random(1), 2f) { RightToLeft = rtl }.Place(0.1, 0.2, 0.3, 0.9);
        Check(Placed(false) == "at=0.1:0.2,size=0.3:0.8" && Placed(true) == "at=0.6:0.2,size=0.3:0.8", $"a shape's place: {Placed(false)}; right to left: {Placed(true)}");
        foreach (bool rtl in new[] { false, true })
        {
            var step = ShapeProfiles.Resolve("box," + Placed(rtl)).Sample(1).Steps[0];
            var box = new ShapeContext { X = 0, Y = 0, Width = 1000, Height = 1000, RightToLeft = rtl, TextSize = 10, LineHeight = 12, StrokeWidth = 1 }.Place(step);
            Check(MathF.Abs(box.X - 100) < 0.5f && MathF.Abs(box.Y - 200) < 0.5f && MathF.Abs(box.Width - 300) < 0.5f && MathF.Abs(box.Height - 800) < 0.5f, $"the box lies where it was, right to left {rtl}: {box.X}, {box.Y}, {box.Width} x {box.Height}");
        }

        // Rows are of the columns: a number for a number's, one value each, a weight above 0.
        var rows = new MeasuredRows([MeasuredColumn.Number("size", "pt", 1, "size"), MeasuredColumn.Word("kind", "kind")]);
        ThrowsNaming<ArgumentException>(() => rows.Add(1, "large", "a"), "a word for a number", "size");
        ThrowsNaming<ArgumentException>(() => rows.Add(1, 3.0), "too few values", "size, kind");
        ThrowsNaming<ArgumentException>(() => rows.Add(0, 3.0, "a"), "no weight", "more than 0");
        ThrowsNaming<ArgumentException>(() => rows.Add(1, double.NaN, "a"), "no number", "finite");
    }

    // ---- a document whose looks are known ---------------------------------------------------------------------------------

    private const string MeasuredBody = "The quarterly report is ready for review", MeasuredTitle = "Quarterly report", MeasuredNote = "Draft copy";

    private static readonly DocumentColour MeasuredBlue = DocumentColour.Rgb(0.1f, 0.2f, 0.7f), MeasuredRed = DocumentColour.Rgb(0.8f, 0.1f, 0.1f);

    private static IFontFace MeasuredBodyFont() => FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();

    // Six pages: text in two fonts, three sizes and colours, a line turned a quarter; a landscape page; a scan with a text
    // layer; a scan with a line over it; a blank page; a page with a picture and a line.
    private static byte[] MeasuredDocument() => PdfWrite(builder =>
    {
        var (body, title) = (MeasuredBodyFont(), SubsetFace());
        void Line(IDocumentPageBuilder page, IFontFace face, string text, float x, float y, float size, DocumentColour colour, DocumentTextMode mode = DocumentTextMode.Fill) =>
            page.Glyphs(face, size, PdfShaped(face, text, "Latn", false, x, y, size), text, mode, colour);

        {
            var page = builder.AddPage(595, 842);
            Line(page, title, MeasuredTitle, 60, 80, 22, MeasuredBlue);
            for (int i = 0; i < 10; i++)
            {
                Line(page, body, MeasuredBody, 60, 130 + 16 * i, 11, DocumentColour.Black);
            }

            var turned = new DocumentMatrix(0, -8, -8, 0, 0, 0);                  // a quarter counterclockwise: along the page upwards
            var glyphs = PdfShaped(body, MeasuredNote, "Latn", false, 0, 0, 8).Select(g => new DocumentGlyph(g.Glyph, 30, 500 - g.X, g.Advance)).ToArray();
            page.Glyphs(body, glyphs, [turned], MeasuredNote, DocumentTextMode.Fill, MeasuredRed);
        }

        {
            var page = builder.AddPage(842, 595);
            Line(page, body, MeasuredBody, 60, 80, 11, DocumentColour.Grey(0.4f));
        }

        {
            var page = builder.AddPage(612, 792);
            page.Image(PdfNoise(5, 1, 850, 1100), new DocumentBox(0, 0, 612, 792), DocumentImageEncoding.Flate);
            Line(page, body, MeasuredBody, 60, 80, 11, DocumentColour.Black, DocumentTextMode.Hidden);
        }

        {
            var page = builder.AddPage(612, 792);
            Line(page, body, MeasuredTitle, 60, 80, 30, DocumentColour.Black);          // under the scan: it does not show
            page.Image(WrittenPicture(850, 1100, 20), new DocumentBox(0, 0, 612, 792), DocumentImageEncoding.Flate);
            Line(page, body, MeasuredNote, 60, 80, 14, MeasuredRed);
        }

        builder.AddPage(595, 842);

        {
            var page = builder.AddPage(595, 842);
            page.Image(PdfNoise(7, 3, 60, 60), new DocumentBox(60, 60, 200, 200), DocumentImageEncoding.Flate);
            Line(page, body, MeasuredBody, 60, 400, 9, DocumentColour.Black);
        }
    });

    // A picture of a page of writing: `lines` lines of text drawn on white, from the top.
    private static ImageData WrittenPicture(int width, int height, int lines, float from = 0.1f)
    {
        var ink = new float[width * height];
        float size = width / 54f;                                              // 11 points on a page of 612
        var block = TextLayout.Layout(string.Join("\n", Enumerable.Repeat(MeasuredBody + " by the team", lines)), new TextStyle(MeasuredBodyFont(), size) { LineSpacing = 1.2f });
        TextRenderer.Draw(block, 0.1f * width, from * height, ink, width, height);
        return new ImageData([.. ink.Select(v => 1 - Math.Clamp(v, 0, 1))], 1, height, width);
    }

    private static int Shown(string text) => text.Count(c => !char.IsWhiteSpace(c));

    private static void PageMeasureFonts(Device device)
    {
        CpuOnly(device);
        using var document = DocumentFormats.Open(MeasuredDocument(), "measured");
        MeasuredRows Fonts(int page) => PageMeasurer.Measure(PageMeasurer.Page(document, page), "fonts");
        var first = Fonts(0);
        var rows = Enumerable.Range(0, first.Count).OrderByDescending(first.Weight).ToArray();
        Check(first.Count == 3 && first.Weight(rows[0]) == 10 * Shown(MeasuredBody) && first.Weight(rows[1]) == Shown(MeasuredTitle) && first.Weight(rows[2]) == Shown(MeasuredNote),
            $"the first page's rows:\n{first}");
        string bodyFamily = first.Value(rows[0], "family").Word, titleFamily = first.Value(rows[1], "family").Word;
        Check(bodyFamily.StartsWith("SourceSans", StringComparison.Ordinal) && titleFamily.StartsWith("DejaVuSans", StringComparison.Ordinal) && first.Value(rows[2], "family").Word == bodyFamily,
            $"the families: {bodyFamily}, {titleFamily}");
        foreach (var (row, size, scale, turn, colour, ink) in new[] { (rows[0], 11.0, 1.0, 0.0, "none", 1.0), (rows[1], 22, 2, 0, "blue", 1 - MeasuredBlue.Luma), (rows[2], 8, 8 / 11.0, 90, "red", 1 - MeasuredRed.Luma) })
        {
            Check(Math.Abs(first.Value(row, "size").Number - size) <= 0.01 && Math.Abs(first.Value(row, "scale").Number - scale) <= 0.01 && first.Value(row, "turn").Number == turn
                  && first.Value(row, "colour").Word == colour && Math.Abs(first.Value(row, "ink").Number - ink) <= 0.011 && first.Value(row, "slant").Word == "upright" && first.Value(row, "embedded").Word == "embedded",
                $"a row of size {size}:\n{first}");
        }

        Check(Fonts(1) is { Count: 1 } second && second.Value(0, "ink").Number is >= 0.59 and <= 0.61 && second.Value(0, "colour").Word == "none", $"grey text: {Fonts(1)}");
        Check(Fonts(2) is { Count: 0, Why: { } scan } && scan.Contains("scan", StringComparison.Ordinal), $"a scan with a text layer: {Fonts(2)}");
        Check(Fonts(3) is { Count: 1 } over && over.Weight(0) == Shown(MeasuredNote) && Math.Abs(over.Value(0, "size").Number - 14) <= 0.01, $"a line over a scan, not the one under it: {Fonts(3)}");
        Check(Fonts(4) is { Count: 0, Why: null }, "a blank page has no fonts, and that is known");
        Check(PageMeasurer.Measure(PageMeasurer.Page(PdfNoise(1, 1, 20, 30)), "fonts").Why is not null, "an image names no fonts");

        // The colour's settings: weaker colours count as none.
        var strict = PageMeasurer.Measure(PageMeasurer.Page(document, 0), "fonts", new Dictionary<string, string> { ["grey"] = "0.65" });
        Check(Enumerable.Range(0, strict.Count).Count(r => strict.Value(r, "colour").Word == "none") == 2, $"colours under the setting are none:\n{strict}");

        // Names as documents write them, and what they say of weight and slant.
        foreach (var (name, info, family, weight, slant) in new (string?, Func<DocumentFont, DocumentFont>?, string?, double?, string)[]
        {
            ("ABCDEF+TimesNewRomanPS-BoldItalicMT", null, "TimesNewRoman", 700, "slanted"), ("Times New Roman,Bold", null, "TimesNewRoman", 700, "upright"), ("TimesNewRomanPSMT", null, "TimesNewRoman", null, "upright"),
            ("HelveticaNeue-Light", null, "HelveticaNeue", 300, "upright"), ("Open Sans SemiBold Italic", null, null, 600, "slanted"), ("Inter-ExtraLight", null, null, 200, "upright"), ("Arial-Black", null, null, 900, "upright"),
            ("Plain", _ => new DocumentFont("Plain") { Weight = 650, Italic = true }, "Plain", 650, "slanted"), (null, null, null, null, "upright"),

            // Behind tags, starred and numbered by a printer; no name of its own, so the embedded program's, or none.
            ("ABCDEF+GHIJKL+Serif-Bold", null, "Serif", 700, "upright"), ("*Plain Sans-Bold-10855", null, "PlainSans", 700, "upright"), ("ABCDEF+", _ => EmbeddedAs("ABCDEF+"), "SourceSans3", 400, "upright"),
            ("CIDFont+F2", _ => EmbeddedAs("CIDFont+F2"), "SourceSans3", 400, "upright"), ("ABCDEF+___WRD_EMBED_SUB_12,Bold", _ => EmbeddedAs("ABCDEF+___WRD_EMBED_SUB_12,Bold"), "SourceSans3", 700, "upright"),
        })
        {
            var font = info?.Invoke(null!) ?? new DocumentFont(name);
            var page = new DocumentPage(0, 595, 842) { Runs = [new DocumentTextRun("Words", new DocumentBox(10, 10, 50, 12), 12) { Font = name, FontInfo = font }] };
            var said = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, page), "fonts");
            var found = said.Value(0, "family");
            Check((family is null || found == family || (family == "SourceSans3" && found.Or("").StartsWith("SourceSans", StringComparison.Ordinal))) && (name is not null || found.IsUnknown) && (weight is { } w ? said.Value(0, "weight") == w : said.Value(0, "weight").IsUnknown) && said.Value(0, "slant") == slant,
                $"{name ?? "a font with no name"}: {said}");
        }
    }

    private static DocumentFont EmbeddedAs(string name) => new(name, () => (MeasuredBodyFont(), null)) { Embedded = true };

    private static void PageMeasureNames(Device device)
    {
        CpuOnly(device);
        MeasuredValue Family(string? name) => PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 595, 842)
        {
            Runs = [new DocumentTextRun("Words", new DocumentBox(10, 10, 50, 12), 12) { Font = name, FontInfo = new DocumentFont(name) { Kind = name is null ? "Type 3" : "" } }],
        }), "fonts").Value(0, "family");
        foreach (string? none in new[] { null, "", "ABCDEF+", "ABCDEF+GHIJKL+" })
        {
            Check(Family(none).Why?.Contains("no name", StringComparison.Ordinal) == true, $"'{none}' is no name: {Family(none)}");
        }

        // A Type 3 font has no name but the one the document gives it.
        var drawings = new DocumentFont(null, () => (MeasuredBodyFont(), null)) { Embedded = true, Kind = "Type 3" };
        var named = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 595, 842) { Runs = [new DocumentTextRun("Words", new DocumentBox(10, 10, 50, 12), 12) { FontInfo = drawings }] }), "fonts");
        Check(named is { Count: 1, TotalWeight: 5 } && named.Value(0, "family").Why?.Contains("no name", StringComparison.Ordinal) == true, $"a Type 3 font without a name is counted, and unknown: {named}");
        foreach (string made in new[] { "F2", "TT5", "T1_0", "C2_1", "12", "12,Bold", "ABCDEF+7-Bold", "ABCDEF+143", "CIDFont+F2", "___WRD_EMBED_SUB_647", "TTE1A2B3C4t00", "X1AB23C45", "font00000000a1b2c3d4", "Z@R12AB.tmp", "f1ab2c3-4de5-f6a-7b8c9d", "\u2022\u2022\u2022\u2022", "Sa\uFFFD\uFFFDs", "MSTT31c5a6" })
        {
            Check(Family(made).Why?.Contains("made up", StringComparison.Ordinal) == true, $"'{made}' is a made-up name: {Family(made)}");
        }

        foreach (var (name, family) in new[] { ("DINNextLTW23-Regular", "DINNextLTW23"), ("Univers45Light", "Univers45"), ("Letter+Two-Bold", "LetterTwo"), ("Letters-SemiBold", "Letters"), ("Letters-ExtraBoldItalic", "Letters"), ("Letters-DemiLight", "Letters"), ("Times-Roman", "Times"), ("Times New Roman,Bold", "TimesNewRoman"), ("Letters-55Roman", "Letters"), ("Letters-Plain", "Letters"), ("Two#20Words", "TwoWords"), ("A-Letters", "ALetters"), ("TAHOMA", "TAHOMA"), ("\u0627\u0644\u0646\u0642\u0627\u0621", "\u0627\u0644\u0646\u0642\u0627\u0621"), ("Comic Sans MS", "ComicSansMS") })
        {
            Check(Family(name) == family, $"'{name}' is a name: {Family(name)}");
        }
    }

    private static void PageMeasurePages(Device device)
    {
        CpuOnly(device);
        using var document = DocumentFormats.Open(MeasuredDocument(), "measured");
        var pages = Enumerable.Range(0, document.PageCount).Select(i => PageMeasurer.Page(document, i)).ToArray();
        var expected = new[]
        {
            (Source: MeasuredPageSource.Drawn, Way: "portrait", Width: 595.0, Height: 842.0, Wide: 0, Dpi: 0.0), (MeasuredPageSource.Drawn, "landscape", 842, 595, 0, 0), (MeasuredPageSource.Scan, "portrait", 612, 792, 850, 100),
            (MeasuredPageSource.Mixed, "portrait", 612, 792, 850, 100), (MeasuredPageSource.Blank, "portrait", 595, 842, 0, 0), (MeasuredPageSource.Drawn, "portrait", 595, 842, 0, 0),
        };
        for (int i = 0; i < pages.Length; i++)
        {
            var rows = PageMeasurer.Measure(pages[i], "page");
            var (source, way, width, height, wide, dpi) = expected[i];
            Check(pages[i].Source == source && rows.Count == 1 && rows.Value(0, "source") == source.ToString().ToLowerInvariant() && rows.Value(0, "way") == way && rows.Value(0, "turn") == "0"
                  && Math.Abs(rows.Value(0, "width").Number - width) <= 0.01 && Math.Abs(rows.Value(0, "height").Number - height) <= 0.01 && Math.Abs(rows.Value(0, "aspect").Number - width / height) <= 1e-4
                  && (wide == 0 ? rows.Value(0, "pixels-wide").IsNone && rows.Value(0, "dpi").IsNone : rows.Value(0, "pixels-wide") == wide && Math.Abs(rows.Value(0, "dpi").Number - dpi) <= 0.2),
                $"page {i}: {pages[i].Source}, {rows}");
        }

        // A scan's pixels are the image as stored; its grey is that image's; another page's are drawn.
        var scan = PdfNoise(5, 1, 850, 1100);
        Check(pages[2].Stored is { Width: 850, Height: 1100 } && PdfSamePixels(pages[2].Pixels.Pixels, scan.Pixels) && pages[2].Grey.Span.SequenceEqual(scan.Pixels.Select(v => (byte)(v * 255 + 0.5f)).ToArray()), "a scan's pixels as stored");
        var drawn = pages[0].Pixels;
        Check(pages[0].Stored is null && drawn.Width == (int)MathF.Round(595 * pages[0].PixelsPerPoint) && pages[0].Grey.Span.Contains((byte)0), $"a drawn page is drawn: {drawn.Width} x {drawn.Height}");
        var colours = PageMeasurer.Page(PdfNoise(3, 3, 40, 30));
        var grey = colours.Grey.ToArray();
        for (int i = 0; i < grey.Length; i++)
        {
            float luma = 255 * (0.299f * colours.Pixels.Pixels[i] + 0.587f * colours.Pixels.Pixels[i + 1200] + 0.114f * colours.Pixels.Pixels[i + 2400]);
            Check(MathF.Abs(grey[i] - luma) <= 1, $"grey pixel {i}: {grey[i]} of {luma}");
        }

        // The page's ink, found once for every measure: the letters of a drawn page, as tall as they were set.
        var ink = PageInk.Of(pages[0]);
        float points = ink.Parts.LetterHeight / pages[0].PixelsPerPoint;
        Check(ReferenceEquals(ink, PageInk.Of(pages[0])) && ink.Paper == 255 && ink.Parts.Parts.Length > 250 && points is > 4 and < 9, $"the ink of a page at 11 points: {ink.Parts.Parts.Length} parts, letters {points:F1} points tall");

        int made = 0;
        object Counted(MeasuredPage _)
        {
            made++;
            return new StringBuilder("once");
        }

        Check(ReferenceEquals(colours.Shared<StringBuilder>(p => (StringBuilder)Counted(p)), colours.Shared<StringBuilder>(p => (StringBuilder)Counted(p))) && made == 1, "what measures share is worked out once a page");

        // A page whose only mark is an annotation that shows is not blank; one with a link, or with a hidden mark, is.
        var place = new DocumentBox(100, 100, 120, 40);
        var square = new DocumentAnnotation(DocumentAnnotationKinds.Square, 0, place) { Colour = MeasuredRed, BorderWidth = 2 };
        using var marked = DocumentFormats.Open(PdfWrite(builder =>
        {
            builder.AddPage(300, 200).AddAnnotation(square);
            builder.AddPage(300, 200).AddLink(new DocumentLink(place, Uri: "https://www.example.com/report"));
            builder.AddPage(300, 200).AddAnnotation(square with { Page = 2, Flags = DocumentAnnotationFlags.Hidden });
        }), "marked");
        var marks = Enumerable.Range(0, 3).Select(i => PageMeasurer.Page(marked, i).Source).ToArray();
        Check(marks.SequenceEqual([MeasuredPageSource.Drawn, MeasuredPageSource.Blank, MeasuredPageSource.Blank]), $"a page with a square drawn on it, a link, a hidden square: {string.Join(", ", marks)}");

        // A page turned by its document says so; an image says its pixels and its shape, not its paper.
        var turned = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 842, 595) { Rotation = 90 }), "page");
        Check(turned.Value(0, "turn") == "90" && turned.Value(0, "way") == "landscape", $"a turned page: {turned}");
        var image = PageMeasurer.Measure(PageMeasurer.Page(PdfNoise(1, 1, 200, 199)), "page");
        Check(image.Value(0, "source") == "image" && image.Value(0, "way") == "square" && image.Value(0, "width").IsUnknown && image.Value(0, "pixels-high") == 199 && image.Value(0, "dpi").IsUnknown, $"an image: {image}");
    }

    private static void PageMeasurePictures(Device device)
    {
        CpuOnly(device);
        const float Wide = 595, High = 842;
        var whole = new DocumentBox(0, 0, Wide, High);
        DocumentTextRun Text(int order, bool hidden = false) => new("Words of the page", new DocumentBox(60, 100, 200, 12), 12)
        {
            Order = order, Font = "Plain", FontInfo = new DocumentFont("Plain"), Mode = hidden ? DocumentTextMode.Hidden : DocumentTextMode.Fill,
        };
        ImageData Level(float level) => new([.. Enumerable.Repeat(level, 48)], 1, 8, 6);
        DocumentImage Picture(int order, DocumentBox box, Func<ImageData?>? mask = null) => new(DocumentImage.Raw, 6, 8, () => default, () => Level(0.5f), mask) { Box = box, Order = order };
        DocumentPage Page(IReadOnlyList<DocumentTextRun> runs, params DocumentImage[] images) => new(0, Wide, High) { Runs = runs, Images = images };
        var white = new DocumentPath([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, 0, Wide, 0, Wide, High, 0, High]) { FillColour = DocumentColour.White, Order = 0 };
        DocumentPage Softened(float level) => new(0, Wide, High)
        {
            Paths = [new DocumentPath([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, 0, Wide, 0, Wide, High, 0, High]) { FillColour = DocumentColour.Grey(level) }],
        };

        // The page's text stands under a picture over the whole page: the page is drawn while the text shows through.
        var strips = Enumerable.Range(0, 4).Select(i => Picture(5 + i, new DocumentBox(0, i * High / 4, Wide, High / 4))).ToArray();
        foreach (var (what, page, source, counted) in new (string, DocumentPage, MeasuredPageSource, bool)[]
        {
            ("in a group of 0.1", new DocumentPage(0, Wide, High) { Runs = [Text(1)], Images = [Picture(5, whole).In(1)], Groups = [new DocumentGroup(), new DocumentGroup { Parent = 0, Alpha = 0.1f }] }, MeasuredPageSource.Drawn, true),
            ("in a group within one of 0.1", new DocumentPage(0, Wide, High) { Runs = [Text(1)], Images = [Picture(5, whole).In(1)], Groups = [new DocumentGroup { Alpha = 0.1f }, new DocumentGroup { Parent = 0 }] }, MeasuredPageSource.Drawn, true),
            ("of an opacity of 0.1", Page([Text(1)], Picture(5, whole).With(alpha: 0.1f)), MeasuredPageSource.Drawn, true),
            ("behind a mask of 0.1", Page([Text(1)], Picture(5, whole, () => Level(0.1f))), MeasuredPageSource.Drawn, true),
            ("behind a soft mask of 0.1", new DocumentPage(0, Wide, High) { Runs = [Text(1)], Images = [Picture(5, whole).With(soft: 0)], SoftMasks = [new DocumentSoftMask(Softened(0.1f), luminosity: true)] }, MeasuredPageSource.Drawn, true),
            ("multiplied", Page([Text(1)], Picture(5, whole).With(blend: DocumentBlend.Multiply)), MeasuredPageSource.Drawn, true),
            ("a stencil of a tenth", Page([Text(1)], Picture(5, whole, () => Level(0.1f)).With(stencil: DocumentColour.Grey(0.8f))), MeasuredPageSource.Drawn, true),
            ("whose mask is damaged", Page([Text(1)], Picture(5, whole, () => throw new InvalidDataException("a damaged mask"))), MeasuredPageSource.Drawn, true),
            ("pale and under the text", Page([Text(5)], Picture(1, whole).With(alpha: 0.1f)), MeasuredPageSource.Drawn, true),
            ("opaque, the text over it, a pale one over both", Page([Text(5)], Picture(1, whole), Picture(9, whole).With(alpha: 0.1f)), MeasuredPageSource.Drawn, true),
            ("opaque", Page([Text(1)], Picture(5, whole)), MeasuredPageSource.Scan, false),
            ("opaque behind a soft mask of 0.9", new DocumentPage(0, Wide, High) { Runs = [Text(1)], Images = [Picture(5, whole).With(soft: 0)], SoftMasks = [new DocumentSoftMask(Softened(0.9f), luminosity: true)] }, MeasuredPageSource.Scan, false),
            ("opaque, the text over it", Page([Text(5)], Picture(1, whole)), MeasuredPageSource.Drawn, true),
            ("photographs over most of the page, painted after the text beside them", Page([Text(1)], Picture(5, new DocumentBox(0, 150, Wide, 300)), Picture(6, new DocumentBox(0, 460, Wide, 370))), MeasuredPageSource.Drawn, true),
            ("a strip over the text, others before it", Page([Text(4)], Picture(1, new DocumentBox(0, 150, Wide, High - 150)), Picture(9, new DocumentBox(0, 0, Wide, 150))), MeasuredPageSource.Scan, false),

            // Scans, however they are stored: nothing of the page is painted.
            ("a scan over hidden text", Page([Text(1, hidden: true)], Picture(5, whole)), MeasuredPageSource.Scan, false),
            ("a scan under hidden text", Page([Text(5, hidden: true)], Picture(1, whole)), MeasuredPageSource.Scan, false),
            ("a scan in strips", Page([Text(1, hidden: true)], strips), MeasuredPageSource.Scan, false),
            ("a scan behind a mask", Page([Text(9, hidden: true)], Picture(5, whole, () => Level(0.1f))), MeasuredPageSource.Scan, false),
            ("a scan as a stencil", Page([], Picture(5, whole, () => Level(0.05f)).With(stencil: DocumentColour.Black)), MeasuredPageSource.Scan, false),
            ("a scan multiplied on white paper", new DocumentPage(0, Wide, High) { Paths = [white], Images = [Picture(5, whole).With(blend: DocumentBlend.Multiply)] }, MeasuredPageSource.Scan, false),
            ("a scan in two layers, the ink behind a mask", Page([Text(9, hidden: true)], Picture(1, whole), Picture(2, whole, () => Level(0.05f))), MeasuredPageSource.Scan, false),
        })
        {
            var seen = PageMeasurer.Page(new OnePage(page), 0);
            var fonts = PageMeasurer.Measure(seen, "fonts");
            Check(seen.Source == source && (counted ? fonts.Count == 1 && fonts.Weight(0) == 14 : fonts.Why is not null), $"a picture {what}: {seen.Source}, {fonts}");
        }

        // A page whose text is painted over a picture: a scan where the page's writing is in the picture (a stamp's text over it,
        // a layer of its own text over all of it), drawn where it is painted on a ground (a letterhead, a photograph).
        DocumentImage Written(int lines, float at = 0.1f) => new(DocumentImage.Raw, 850, 1202, () => default, () => WrittenPicture(850, 1202, lines, at)) { Box = whole, Order = 1 };
        List<DocumentTextRun> Painted(int lines) => [.. Enumerable.Range(0, lines).Select(i => new DocumentTextRun(MeasuredBody + " by the team", new DocumentBox(60, 84.2f + 13.6f * i, 262, 14), 11)
        {
            Order = 5 + i, Font = "Plain", FontInfo = new DocumentFont("Plain"),
        })];
        foreach (var (what, page, source) in new (string, DocumentPage, MeasuredPageSource)[]
        {
            ("a scan with a stamp's text over it", Page([Text(5)], Written(30)), MeasuredPageSource.Mixed), ("a scan under a visible layer of its own text", Page(Painted(30), Written(30)), MeasuredPageSource.Mixed),
            ("a page set on a letterhead", Page(Painted(30), Written(2, 0.85f)), MeasuredPageSource.Drawn), ("a page set on a photograph", Page(Painted(12), new DocumentImage(DocumentImage.Raw, 400, 560, () => default, () => new ImageData(PdfNoise(4, 3, 10, 14).Resize(3, 560, 400), 3, 560, 400)) { Box = whole, Order = 1 }), MeasuredPageSource.Drawn),
        })
        {
            var seen = PageMeasurer.Page(new OnePage(page), 0);
            Check(seen.Source == source && PageMeasurer.Measure(seen, "fonts").TotalWeight == page.Runs.Sum(r => Shown(r.Text)), $"{what}: {seen.Source}, {PageMeasurer.Measure(seen, "fonts")}");
        }

        var little = new OnePage(Page(Painted(30), Written(2, 0.85f)));
        Check(PageMeasurer.Page(little, 0, new PageMeasurerOptions { ImageWriting = 0.01 }).Source == MeasuredPageSource.Mixed, "how much writing makes a picture the page is a setting");

        // How much of a picture hides what is under it is a setting.
        var pale = new OnePage(Page([Text(1)], Picture(5, whole).With(alpha: 0.3f)));
        Check(PageMeasurer.Page(pale, 0).Source == MeasuredPageSource.Drawn && PageMeasurer.Page(pale, 0, new PageMeasurerOptions { ImageCover = 0.2 }).Source == MeasuredPageSource.Scan, "a picture of 0.3 hides from 0.2 on, not from 0.5 on");
        Throws<ArgumentOutOfRangeException>(() => new PageMeasurerOptions { ImageCover = 0 }, "a picture of nothing that hides");
    }

    private static void PageMeasureDocument(Device device)
    {
        CpuOnly(device);
        using (var document = DocumentFormats.Open(MeasuredDocument(), "measured"))
        {
            Check(ReferenceEquals(PageMeasurer.Page(document, 1).Document, document) && PageMeasurer.Page(PdfNoise(1, 1, 20, 30)).Document is null, "a page says its document, an image none");
        }

        // In a run every page's document is there, its other pages read while they are measured too; after it nothing holds it.
        string folder = MeasuredFolder(out _);
        var held = new System.Collections.Concurrent.ConcurrentBag<WeakReference>();
        try
        {
            PageMeasures.Register(new ToyMeasure("toy", (page, _, rows) =>
            {
                held.Add(new WeakReference(page.Document));
                int runs = page.Document is { } document ? Enumerable.Range(0, document.PageCount).Sum(i => document.ReadPage(i, DocumentParts.Text).Runs.Count) : 0;
                rows.Add(1, page.Document is null ? "image" : runs > 12 ? "whole" : "part");
            }));
            Run();

            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
            void Run()
            {
                var word = PageMeasurer.Measure([folder], new PageMeasurerOptions { Measures = ["toy"], Workers = 8 }).Statistics.Measure("toy")!.Column("word")!;
                Check(word.Words.Count == 2 && word.Share("image") == 1.0 / 13 && word.Share("whole") == 12.0 / 13, $"every page read its whole document: {string.Join(", ", word.Words)}");
            }
        }
        finally
        {
            PageMeasures.Unregister("toy");
            Directory.Delete(folder, recursive: true);
        }

        for (int i = 0; i < 3; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        Check(held.Count == 13 && held.Count(h => h.IsAlive) == 0, $"{held.Count(h => h.IsAlive)} documents are held after the run");
    }

    private static void PageMeasureSuiteChecks(Device device)
    {
        CpuOnly(device);
        byte[] file = MeasuredDocument();
        MeasuredPage Page(int index) => PageMeasurer.Page(DocumentFormats.Open(file, "measured"), index);
        var pages = Enumerable.Range(0, 6).Select(i => ($"page {i}", (Func<MeasuredPage>)(() => Page(i)))).ToArray();
        foreach (string name in new[] { "page", "fonts" })
        {
            Conformance.CheckPageMeasure(PageMeasures.Get(name), pages).ThrowIfFailed();
        }

        var leaking = Conformance.CheckPageMeasure(new ToyMeasure("toy", (page, _, rows) => rows.Add(1, page.Content?.Runs.FirstOrDefault()?.Text.Split(' ')[0] ?? "none")), pages);
        Check(!leaking.Passed && leaking.ToString()!.Contains("text", StringComparison.Ordinal), $"a measure that gives the page's text away passed: {leaking}");
        int calls = 0;
        var changing = Conformance.CheckPageMeasure(new ToyMeasure("toy", (_, _, rows) => rows.Add(Interlocked.Increment(ref calls), "none")), pages);
        Check(!changing.Passed, "a measure that says otherwise the second time passed");
    }

    // A measure of one word column (or none), made of a function.
    private sealed class ToyMeasure(string name, Action<MeasuredPage, PageMeasureSettings, MeasuredRows>? measure = null, IReadOnlyList<MeasuredColumn>? columns = null, string of = "pages") : IPageMeasure
    {
        public string Name => name;

        public string Summary => "a toy";

        public string Of => of;

        public PageMeasureReads Reads => PageMeasureReads.Content;

        public IReadOnlySet<string> Keys { get; } = new OptionKeys();

        public IReadOnlyList<MeasuredColumn> Columns { get; } = columns ?? [MeasuredColumn.Word("word", "a word", splits: true)];

        public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options) =>
            options.Count == 0 ? new PageMeasureSettings() : throw new ArgumentException($"The toy takes no setting, not '{options.Keys.First()}'.");

        public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows) => measure?.Invoke(page, settings, rows);
    }

    // ---- statistics --------------------------------------------------------------------------------------------------------

    private static readonly ToyMeasure Counting = new("sizes", columns: [MeasuredColumn.Number("size", "pt", 0.5, "a size"), MeasuredColumn.Word("kind", "a kind", splits: true)]);

    private static MeasuredRows Sized(params (double Weight, MeasuredValue Size, MeasuredValue Kind)[] values)
    {
        var rows = new MeasuredRows(Counting.Columns);
        foreach (var (weight, size, kind) in values)
        {
            rows.Add(weight, size, kind);
        }

        return rows;
    }

    private static byte[] Bytes(PageStatistics statistics)
    {
        using var stream = new MemoryStream();
        statistics.Write(stream);
        return stream.ToArray();
    }

    private static void PageStatisticsFile(Device device)
    {
        CpuOnly(device);
        var builder = new PageStatisticsBuilder([Counting], new PageStatisticsOptions { Seed = 3 });
        builder.Add(0, [Sized((3, 10.0, "a"), (1, 20.0, "b"))]);
        builder.Add(1, [Sized((4, 12.0, "a"), (2, MeasuredValue.Unknown("not said"), MeasuredValue.None))]);
        builder.Add(2, [Sized()]);
        var unknown = new MeasuredRows(Counting.Columns);
        unknown.Unknown("cannot be read");
        builder.Add(3, [unknown]);
        builder.Skip("a damaged file", 2);
        var statistics = builder.Build(files: 5, found: 9);
        var measure = statistics.Measure("sizes")!;
        var (size, kind) = (measure.Column("size")!, measure.Column("kind")!);
        Check(statistics.Pages == 4 && statistics.Found == 9 && statistics.Files == 5 && statistics.Skipped is [{ Word: "a damaged file", Weight: 2 }] && measure.Pages == 3 && measure.Weight == 10
              && measure.Unknown is [{ Word: "cannot be read", Weight: 1 }], $"pages {statistics.Pages}, weight {measure.Weight}");
        Check(size.Weight == 8 && size.Unknown is [{ Word: "not said", Weight: 2 }] && size.Bins.SequenceEqual([new MeasuredBin(10, 3), new MeasuredBin(12, 4), new MeasuredBin(20, 1)]) && size is { Least: 10, Most: 20 }
              && Math.Abs(size.Mean - (30 + 48 + 20) / 8.0) < 1e-9 && size.Quantile(0) == 10 && size.Quantile(0.375) == 10 && size.Quantile(0.5) == 12 && size.Quantile(1) == 20, "the sizes' distribution");
        double mean = 98 / 8.0;
        Check(Math.Abs(size.Deviation - Math.Sqrt((3 * Math.Pow(10 - mean, 2) + 4 * Math.Pow(12 - mean, 2) + Math.Pow(20 - mean, 2)) / 8)) < 1e-9, $"the deviation {size.Deviation}");
        Check(kind.Weight == 8 && kind.Without == 2 && Math.Abs(kind.Share("a") - 7 / 8.0) < 1e-12 && kind.Share("c") == 0 && kind.Total == 10, "the kinds' shares");
        Check(measure.Rows.Bins.SequenceEqual([new MeasuredBin(0, 1), new MeasuredBin(2, 2)]), "rows a page, the page with none among them");

        byte[] file = Bytes(statistics);
        var back = PageStatistics.Read(file, "file");
        Check(Bytes(back).AsSpan().SequenceEqual(file) && back.Measure("sizes")!.Column("size")!.Column is { Unit: "pt", Step: 0.5, Tolerance: 0.5 } && back.Measure("sizes")!.Column("kind")!.Column.Splits
              && back.Samples.Count == 4 && back.Samples.Sum(s => s.Weight) == 4, "read back and written again, the same bytes, where the measure is not registered");
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-page-statistics-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string path = Path.Combine(folder, "stats.json");
            statistics.Write(path);
            Check(PageStatistics.Read(path).Pages == 4 && Directory.GetFiles(folder).Length == 1, "a file, whole, and nothing beside it");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        foreach (var (text, why) in new[] { ("{}", "no page statistics"), ("[1]", "no page statistics"), ("{\"kind\":\"idrak page statistics\",\"version\":99}", "version 99"), ("{\"kind\":\"idrak page statistics\",\"version\":1}", "cannot be read"), ("nonsense", "cannot be read") })
        {
            ThrowsNaming<InvalidDataException>(() => PageStatistics.Read(Encoding.UTF8.GetBytes(text), "other.json"), text, "other.json", why);
        }

        // Many different numbers: the steps are joined until they are few enough, each weight kept and each value near its own.
        var many = new PageStatisticsBuilder([Counting], new PageStatisticsOptions { Bins = 64, Words = 3, Samples = 0 });
        var random = new Random(5);
        double sum = 0;
        for (int i = 0; i < 5000; i++)
        {
            double value = random.NextDouble() * 1000 - 200;
            sum += value;
            many.Add(i, [Sized((1, value, $"k{i % 7}"))]);
        }

        var wide = many.Build().Measure("sizes")!;
        var sizes = wide.Column("size")!;
        Check(sizes.Bins.Count is > 16 and <= 64 && sizes.Bins.Sum(b => b.Weight) == 5000 && Math.Abs(sizes.Mean - sum / 5000) < 1e-6 && Math.Abs(sizes.Quantile(0.5) - 300) < 45 && sizes.Bins[0].Value >= -216 && sizes.Bins[^1].Value <= 816,
            $"{sizes.Bins.Count} steps from {sizes.Bins[0].Value} to {sizes.Bins[^1].Value}, the middle {sizes.Quantile(0.5)}");
        Check(wide.Column("kind")! is { Words.Count: 3 } kinds && kinds.Others > 0 && kinds.Words.Sum(w => w.Weight) + kinds.Others == 5000 && many.Build().Samples.Count == 0, "words past the most are counted as others; no page kept when none is asked");
    }

    private static void PageStatisticsSamples(Device device)
    {
        CpuOnly(device);
        const int Pages = 20_000, Kept = 100;
        PageStatisticsBuilder Gather(IEnumerable<int> order, int kept = Kept)
        {
            var builder = new PageStatisticsBuilder([Counting], new PageStatisticsOptions { Samples = kept, Seed = 9 });
            foreach (int i in order)
            {
                // Nine pages in ten of one kind, one in ten of another, two pages of a third among twenty thousand.
                string kind = i is 777 or 15_001 ? "rare" : i % 10 == 0 ? "some" : "most";
                builder.Add(i, [Sized((1, (double)(i % 50), kind))]);
            }

            return builder;
        }

        var statistics = Gather(Enumerable.Range(0, Pages)).Build();
        var groups = statistics.Samples.GroupBy(s => s.Of("sizes")!.Value(0, "kind").Word).ToDictionary(g => g.Key, g => (Count: g.Count(), Weight: g.Sum(s => s.Weight)));
        Check(statistics.Groups == 3 && statistics.Samples.Count is > Kept / 2 and <= Kept && groups["rare"] == (2, 2) && Math.Abs(groups["some"].Weight - 2000) < 1e-6 && Math.Abs(groups["most"].Weight - 17_998) < 1e-6
              && Math.Abs(statistics.Samples.Sum(s => s.Weight) - Pages) < 1e-6, $"the kinds kept: {string.Join(", ", groups.Select(g => $"{g.Key} {g.Value.Count} for {g.Value.Weight}"))}");

        // The same pages are kept in whatever order they came.
        string Told(PageStatistics s) => string.Join("\n", s.Samples.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Weight:F6} {p.Of("sizes")}")));
        var backwards = Gather(Enumerable.Range(0, Pages).Reverse()).Build();
        Check(Told(backwards) == Told(statistics), "the pages kept depend on the seed, not on the order they came in");

        // Within a kind the pages kept are a fair choice: each size of the fifty is met.
        var fair = Gather(Enumerable.Range(0, Pages), 2000).Build().Samples.Where(s => s.Of("sizes")!.Value(0, "kind") == "most").Select(s => s.Of("sizes")!.Value(0, "size").Number).ToList();
        Check(fair.Distinct().Count() == 45 && Math.Abs(fair.Average() - 25) < 2, $"a fair choice: {fair.Distinct().Count()} sizes, {fair.Average():F1} on the mean");

        // Picked by weight: a rare kind as rarely as it was.
        var random = new Random(4);
        int picked = Enumerable.Range(0, 20_000).Count(_ => statistics.Pick(random).Of("sizes")!.Value(0, "kind") == "some");
        Check(picked is > 1800 and < 2200, $"{picked} of 20,000 picked are of the kind one page in ten is");
        Throws<InvalidOperationException>(() => new PageStatisticsBuilder([Counting]).Build().Pick(random), "no page to pick");

        // More kinds than places: the places stay as many, every page still counted.
        var crowded = new PageStatisticsBuilder([Counting], new PageStatisticsOptions { Samples = 10 });
        for (int i = 0; i < 500; i++)
        {
            crowded.Add(i, [Sized((1, 1.0, i % 5 < 3 ? "common" : $"k{i}"))]);
        }

        var full = crowded.Build();
        Check(full.Samples.Count <= 10 && Math.Abs(full.Samples.Sum(s => s.Weight) - 500) < 1e-6 && full.Samples.Any(s => s.Of("sizes")!.Value(0, "kind") == "common"), $"{full.Samples.Count} kept for {full.Samples.Sum(s => s.Weight)} pages");

        // A page of many rows keeps its heaviest; all count in the distribution.
        var heavy = new PageStatisticsBuilder([Counting], new PageStatisticsOptions { SampleRows = 2 });
        heavy.Add(0, [Sized((1, 1.0, "a"), (5, 2.0, "a"), (3, 3.0, "a"))]);
        var one = heavy.Build();
        Check(one.Samples[0].Of("sizes") is { Count: 2 } rows && rows.Weight(0) == 5 && rows.Weight(1) == 3 && one.Measure("sizes")!.Weight == 9, "the heaviest rows of a page kept whole");
    }

    // ---- files -------------------------------------------------------------------------------------------------------------

    private static string MeasuredFolder(out int pages)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-page-measurer-{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Combine(folder, "second", "third"));
        byte[] document = MeasuredDocument();
        File.WriteAllBytes(Path.Combine(folder, "Zebra letter.pdf"), document);
        File.WriteAllBytes(Path.Combine(folder, "second", "another.pdf"), document);
        File.WriteAllBytes(Path.Combine(folder, "second", "third", "photo.png"), new PngEncoder().Encode(PdfNoise(8, 3, 90, 120)));
        File.WriteAllBytes(Path.Combine(folder, "second", "broken.png"), "\u0089PNG\r\n\u001a\n nothing more"u8.ToArray());
        File.WriteAllBytes(Path.Combine(folder, "broken.pdf"), "%PDF-1.7\nno objects at all"u8.ToArray());
        File.WriteAllBytes(Path.Combine(folder, "second", "locked.pdf"), PdfWrite(builder =>
        {
            builder.Encrypt(new DocumentEncryption { UserPassword = "secret-2026", OwnerPassword = "owner-2026" });
            builder.AddPage(200, 100);
            builder.AddPage(200, 100);
        }));
        File.WriteAllText(Path.Combine(folder, "notes.txt"), "not a page");
        pages = 13;
        return folder;
    }

    private static void PageMeasurerRuns(Device device)
    {
        CpuOnly(device);
        string folder = MeasuredFolder(out int pages);
        try
        {
            byte[]? before = null;
            foreach (int workers in new[] { 1, 3, 16 })
            {
                var seen = new List<PageMeasurerProgress>();
                var progress = new SynchronousProgress<PageMeasurerProgress>(p =>
                {
                    lock (seen)
                    {
                        seen.Add(p);
                    }
                });
                var result = PageMeasurer.Measure([folder], new PageMeasurerOptions { Workers = workers, Measures = ["page", "fonts"] }, progress);
                byte[] file = Bytes(result.Statistics);
                Check(before is null || file.AsSpan().SequenceEqual(before), $"{workers} workers give another file");
                before = file;
                var statistics = result.Statistics;
                Check(statistics.Pages == pages && statistics.Files == 6 && result.Skips.Count == 3 && statistics.Skipped.Sum(s => s.Weight) == 3 && statistics.Skipped.Any(s => s.Word.Contains("password", StringComparison.Ordinal))
                      && statistics.Skipped.Any(s => s.Word == "a damaged file") && result.Skips.Any(s => s.Contains("locked.pdf", StringComparison.Ordinal)) && result.Skips.Any(s => s.Contains("broken.png", StringComparison.Ordinal)),
                    $"{statistics.Pages} pages, {statistics.Files} files, left out: {string.Join("; ", statistics.Skipped)}; {string.Join("; ", result.Skips)}");
                var measured = seen.Where(p => !p.Counting).ToList();
                Check(seen.Any(p => p.Counting && p.Done == 6) && measured.Count > 0 && measured[^1] is var last && last.Done == last.Total && last.Total == pages + 1 && measured.Zip(measured.Skip(1)).All(p => p.First.Done <= p.Second.Done),
                    $"the progress: {measured.Count} reports, the last {measured[^1]}");
                var source = statistics.Measure("page")!.Column("source")!;
                Check(source.Words.Sum(w => w.Weight) == pages && source.Share("scan") == 2.0 / pages && source.Share("image") == 1.0 / pages && source.Share("drawn") == 6.0 / pages, "what the pages are");
                Check(Math.Abs(statistics.Measure("fonts")!.Weight - 2 * (13 * Shown(MeasuredBody) - Shown(MeasuredBody) + Shown(MeasuredTitle) + 2 * Shown(MeasuredNote))) < 1e-9 && statistics.Measure("fonts")!.Unknown.Sum(u => u.Weight) == 3,
                    $"the characters: {statistics.Measure("fonts")!.Weight}");
            }

            // Nothing of the files or their text is in the statistics, but for the fonts' names; the files' names when asked.
            string text = Encoding.UTF8.GetString(before!);
            foreach (string leaked in new[] { "Zebra", "another", "photo", "broken", "third", "quarterly", "review", "Draft", Path.GetFileName(folder) })
            {
                Check(!text.Contains(leaked, StringComparison.OrdinalIgnoreCase), $"the statistics file holds \"{leaked}\"");
            }

            var named = PageMeasurer.Measure([Path.Combine(folder, "Zebra letter.pdf"), Path.Combine(folder, "second"), Path.Combine(folder, "second", "another.pdf")], new PageMeasurerOptions { NameFiles = true, Password = "secret-2026", Measures = ["page"] });
            Check(named.Statistics.Sources.Count == 5 && named.Statistics.Sources[0].EndsWith("Zebra letter.pdf", StringComparison.Ordinal) && named.Statistics.Pages == 15 && PageStatistics.Read(Bytes(named.Statistics), "named").Sources.Count == 5,
                $"names when asked, a file given twice once, a locked document with its password: {string.Join(", ", named.Statistics.Sources)}, {named.Statistics.Pages} pages");
            ThrowsNaming<InvalidDataException>(() => PageMeasurer.Measure([Path.Combine(folder, "broken.pdf")]), "nothing that can be read", "broken.pdf");
            Directory.CreateDirectory(Path.Combine(folder, "empty"));
            ThrowsNaming<InvalidDataException>(() => PageMeasurer.Measure([Path.Combine(folder, "empty")]), "an empty folder", "No image and no document");

            // A measure of one's own, registered: every run measures it, on scans and images, its pixels made for it.
            PageMeasures.Register(new ToyMeasure("toy", (page, _, rows) => rows.Add(1, page.HasPixels && page.Pixels.Width > 0 && page.Grey.Length == page.Pixels.Width * page.Pixels.Height ? "seen" : "none")));
            try
            {
                var own = PageMeasurer.Measure([folder]).Statistics;
                Check(own.Measures.Select(m => m.Name).SequenceEqual(PageMeasures.Names.Where(n => PageMeasures.Get(n) is var kind && kind.Runs(kind.Read(PageOptions.None)))) && own.Measure("toy")!.Column("word")!.Share("seen") == 1, "a registered measure that has what it needs is run on every page");
            }
            finally
            {
                PageMeasures.Unregister("toy");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void PageMeasurerSampling(Device device)
    {
        CpuOnly(device);
        string folder = MeasuredFolder(out int pages);
        try
        {
            PageStatistics Some(int seed, int workers = 4) =>
                PageMeasurer.Measure([folder], new PageMeasurerOptions { Pages = 6, Workers = workers, Measures = ["page"], Statistics = new PageStatisticsOptions { Seed = seed } }).Statistics;
            var once = Some(1);
            Check(once.Pages is >= 5 and <= 6 && once.Found == pages + 1 && Bytes(once).AsSpan().SequenceEqual(Bytes(Some(1, 1))), $"{once.Pages} of {once.Found} pages, the same ones again");
            Check(Enumerable.Range(2, 8).Any(s => !Bytes(Some(s)).AsSpan().SequenceEqual(Bytes(once))), "another seed chooses other pages");

            // Room for one page's pixels at a time: every page is still measured, and says the same.
            PageMeasures.Register(new ToyMeasure("toy", (page, _, rows) => rows.Add(1, page.Grey.Length > 0 ? "seen" : "none")));
            try
            {
                var narrow = PageMeasurer.Measure([folder], new PageMeasurerOptions { MemoryBytes = 1, Workers = 8, Measures = ["toy"] }).Statistics;
                Check(narrow.Pages == pages && narrow.Measure("toy")!.Column("word")!.Share("seen") == 1, "every page measured in the room of one");
            }
            finally
            {
                PageMeasures.Unregister("toy");
            }

            using var stop = new CancellationTokenSource();
            var progress = new SynchronousProgress<PageMeasurerProgress>(p =>
            {
                if (!p.Counting && p.Done >= 3)
                {
                    stop.Cancel();
                }
            });
            Throws<OperationCanceledException>(() => PageMeasurer.Measure([folder], new PageMeasurerOptions { Workers = 2 }, progress, stop.Token), "a run that is stopped");
            Throws<ArgumentOutOfRangeException>(() => new PageMeasurerOptions { ImageShare = 0 }, "an image share of nothing");
            Throws<ArgumentOutOfRangeException>(() => new PageMeasurerOptions { Pages = -1 }, "fewer pages than none");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}

// A document of one page given in memory.
internal sealed class OnePage(DocumentPage page) : IDocument
{
    public string Format => "memory";

    public DocumentInfo Info => DocumentInfo.Empty;

    public int PageCount => 1;

    public IReadOnlyList<DocumentAttachment> Attachments => [];

    public IReadOnlyList<DocumentField> Fields => [];

    public IReadOnlyList<DocumentOutline> Outline => [];

    public IReadOnlyList<DocumentSignature> Signatures => [];

    public DocumentPage ReadPage(int index, DocumentParts parts) => page;

    public DocumentDrawing DrawPage(int index, DocumentDrawOptions options) => DocumentPageDrawers.Draw(page, options);

    public string? PageLabel(int index) => null;

    public void Dispose()
    {
    }
}

// An image placed otherwise: in a group, paler, in another blend, behind a soft mask, as a stencil.
internal static class PlacedImages
{
    public static DocumentImage In(this DocumentImage image, int group) => Placed(image, image.Alpha, group, image.Blend, image.SoftMask, image.Stencil);

    public static DocumentImage With(this DocumentImage image, float alpha = 1, DocumentBlend blend = DocumentBlend.Normal, int soft = -1, DocumentColour? stencil = null) =>
        Placed(image, alpha, image.Group, blend, soft, stencil);

    private static DocumentImage Placed(DocumentImage image, float alpha, int group, DocumentBlend blend, int soft, DocumentColour? stencil) =>
        new(image.Encoding, image.PixelWidth, image.PixelHeight, image.Bytes, image.Decode, image.Mask) { Box = image.Box, Order = image.Order, Alpha = alpha, Group = group, Blend = blend, SoftMask = soft, Stencil = stencil };
}
