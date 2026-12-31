// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;
using Idrak.Text;

// How a page's text lies and what its letters look like, measured on pages whose settings are known; pages drawn like
// measured ones, and the two held against each other.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PageLikenessGroup =
    [
        ("page measures: a document's lines: margins, columns, pitch, paragraphs, alignment and direction as they were set", PageLayoutOfRuns),
        ("page measures: a page image's lines: margins, pitch and alignment are those it was drawn with, straight and turned; the turn is found", PageLayoutOfInk),
        ("page measures: writing a document draws as shapes is measured from the page as it looks: its lines, its letters; the specks along a scan's edge are no column", PageLayoutOfShapes),
        ("page measures: the characters of a document's text by script and kind: which digits, how many marks a letter carries, what has no character", PageCharacters),
        ("page measures: an image's letters: their height by the size they were drawn at, a bold font's strokes thicker, a leaning one's leaning; a drawn page only when asked", PageLetters),
        ("page measures: the font a page image's letters look most like is the one it was drawn in, clean and scanned, with how sure it is", PageLettersFont),
        ("page measures: layout, characters and letters pass the page measure suite", PageLikenessSuite),
        ("page comparison: the share with no counterpart: numbers within their tolerance, words, how many a page, kinds of pages; what one side does not know is not compared", PageComparisonNumbers),
        ("page likeness: a font by its name, else the one most like it by weight, slant, look and width", PageLikenessFonts),
        ("page likeness: pages drawn like measured ones measure like them, and what belongs together stays together; settings given by hand win; what the file lacks is named", PageLikenessRoundTrip),
        ("page likeness: shapes and the page's text together: the text where it stood and at its size, a table's rows in the table, none of it lost, in both directions", PageLikenessShapes),
    ];

    // The library's own measures: another group may leave one of its own registered.
    private static readonly string[] LikeMeasures = [PageMeasures.Page, PageMeasures.Fonts, PageMeasures.Characters, PageMeasures.Letters, PageMeasures.Layout];

    // A page of runs, one a line: from x and y, `count` lines of `width` points `pitch` apart at `size`.
    private static List<DocumentTextRun> SetLines(float x, float y, float width, int count, float pitch, float size, Func<int, float>? ragged = null, string text = "Words of the line") =>
        [.. Enumerable.Range(0, count).Select(i => new DocumentTextRun(text, new DocumentBox(x, y + i * pitch - 0.8f * size, width - (ragged?.Invoke(i) ?? 0), size), size) { Baseline = y + i * pitch, Order = i })];

    private static MeasuredRows LayoutOf(IReadOnlyList<DocumentTextRun> runs, bool rightToLeft = false) => PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 600, 800)
    {
        Runs = runs, Lines = [.. runs.Select((r, i) => new DocumentLine(r.Text, r.Box, rightToLeft, [i]))],
    }), "layout");

    private static void PageLayoutOfRuns(Device device)
    {
        CpuOnly(device);
        bool Near(MeasuredRows rows, string column, double value, double within) => rows.Value(0, column) is { IsNumber: true } n && Math.Abs(n.Number - value) <= within;

        // Two paragraphs, justified but for their last lines.
        var page = LayoutOf([.. SetLines(60, 100, 480, 12, 16.5f, 11, i => i == 11 ? 200 : 0), .. SetLines(60, 100 + 12 * 16.5f + 9, 480, 8, 16.5f, 11, i => i == 7 ? 300 : 0)]);
        Check(Near(page, "left", 0.1, 0.001) && Near(page, "right", 0.1, 0.001) && Near(page, "pitch", 16.5, 0.01) && Near(page, "pitch-share", 16.5 / 800, 1e-4) && Near(page, "paragraph", 25.5 / 16.5, 0.01)
              && Near(page, "lines", 20, 0) && Near(page, "columns", 1, 0) && page.Value(0, "align") == "justified" && page.Value(0, "runs") == "left-to-right" && Near(page, "top", (100 - 7.7) / 800, 0.001),
            $"a justified page: {page}");
        Check(LayoutOf(SetLines(60, 100, 480, 12, 16, 11, i => i * 37 % 90)).Value(0, "align") == "left" && LayoutOf([.. Enumerable.Range(0, 12).SelectMany(i => SetLines(60 + i * 37 % 90, 100 + 16 * i, 480 - i * 37 % 90, 1, 16, 11))], rightToLeft: true) is var right
              && right.Value(0, "align") == "right" && right.Value(0, "runs") == "right-to-left", "a page ragged at its right, one ragged at its left");
        Check(LayoutOf([.. Enumerable.Range(0, 10).SelectMany(i => SetLines(200 - i * 53 % 120, 100 + 16 * i, 200 + 2 * (i * 53 % 120), 1, 16, 11))]).Value(0, "align") == "centred", "a centred page");
        Check(LayoutOf(SetLines(60, 100, 480, 2, 16, 11)) is { Count: 1 } two && two.Value(0, "align").IsUnknown && two.Value(0, "pitch").IsUnknown, "two lines say nothing of the spacing");

        // Two columns side by side, their words apart; a line made of several runs is one.
        var columns = LayoutOf([.. SetLines(60, 100, 220, 20, 14, 10), .. SetLines(320, 100, 220, 20, 14, 10)]);
        Check(Near(columns, "columns", 2, 0) && Near(columns, "lines", 40, 0) && Near(columns, "pitch", 14, 0.01), $"two columns: {columns}");
        var words = LayoutOf([.. Enumerable.Range(0, 5).SelectMany(w => SetLines(60 + 100 * w, 100, 90, 10, 15, 11))]);
        Check(Near(words, "columns", 1, 0) && Near(words, "lines", 10, 0), $"words of one line: {words}");
        var cells = LayoutOf([.. SetLines(60, 100, 200, 10, 18, 9), .. SetLines(300, 106, 200, 10, 18, 9)]);
        Check(cells.Value(0, "pitch") is { IsNumber: true } apart && apart.Number > 0.8 * 9, $"cells set a little apart are no lines of a paragraph: {cells}");
        var list = LayoutOf([.. SetLines(80, 100, 440, 20, 15, 11), .. SetLines(60, 100, 10, 5, 60, 11, text: "1)")]);
        Check(Near(list, "columns", 1, 0) && Near(list, "lines", 20, 0), $"a list's numbers are no column: {list}");
        Check(LayoutOf([]) is { Count: 0, Why: null }, "a page with no text has no layout, and that is known");
    }

    // A page image of generic text in one font at known settings, drawn by the plain layout.
    private static ImageData LikePage(IFontFace face, float size, float spacing, float margin, float justify, string text, int width = 1240, int height = 1754) =>
        PageLayouts.Get("plain").Render(new PageContent { Body = [.. text.Split('\n')] },
            new PageStyle { Fonts = [face], Width = width, Height = height, BodySize = (size, size), LineSpacing = (spacing, spacing), Margin = (margin, margin), Justify = justify, Color = false, Ink = (1, 1) }, 3).Image;

    private const string LikeText = "The quarterly report is ready for review and the team will meet on Monday to plan the next steps of the project together with the partners.\n"
        + "New figures came in from every office during the week, so the tables were drawn again and the summary was written twice before it was sent out.\n"
        + "Please read the second chapter first because it holds the changes everybody asked for, then send your notes to the editors by the end of the month.\n"
        + "The next letter will tell where the workshop is held and which tools are needed for it, along with the names of those who will speak there.";

    private static void PageLayoutOfInk(Device device)
    {
        CpuOnly(device);
        var face = MeasuredBodyFont();
        const float Size = 30, Spacing = 1.3f, Margin = 0.12f;
        double pitch = Size * Spacing * face.Metrics.LineHeight / face.Metrics.UnitsPerEm;
        var straight = LikePage(face, Size, Spacing, Margin, 1, LikeText);
        foreach (float turn in new[] { 0f, 1.5f, -2.5f })
        {
            var image = turn == 0 ? straight : ImageTransforms.Get("rotate").Apply(straight, new ImageTransformStep("rotate", turn.ToString(CultureInfo.InvariantCulture), []));
            var page = PageMeasurer.Page(image);
            var rows = PageMeasurer.Measure(page, "layout");
            var lines = PageLines.Of(page);
            Check(rows.Count == 1 && Math.Abs(rows.Value(0, "pitch-share").Number * image.Height - pitch) <= 0.02 * pitch && Math.Abs(rows.Value(0, "left").Number - Margin) <= 0.01 && Math.Abs(rows.Value(0, "right").Number - Margin) <= 0.012
                  && rows.Value(0, "align") == "justified" && rows.Value(0, "columns") == 1 && rows.Value(0, "runs").IsUnknown && rows.Value(0, "pitch").IsUnknown && Math.Abs(Math.Atan(lines.Slope) * 180 / Math.PI + turn) <= 0.15,
                $"a page turned {turn}: pitch {pitch:F1} of {rows.Value(0, "pitch-share").Number * image.Height:F1}, turned {Math.Atan(lines.Slope) * 180 / Math.PI:F2}, {rows}");
        }

        Check(PageMeasurer.Measure(PageMeasurer.Page(LikePage(face, Size, Spacing, Margin, 0, LikeText)), "layout").Value(0, "align") == "left", "a page image ragged at its right");
    }

    private static void PageLayoutOfShapes(Device device)
    {
        CpuOnly(device);
        var face = MeasuredBodyFont();
        const float Size = 12, Down = 18, From = 70;
        float scale = Size / face.Metrics.UnitsPerEm;
        DocumentPage Page(bool shapes)
        {
            var paths = new List<DocumentPath>();
            var runs = new List<DocumentTextRun> { new("7", new DocumentBox(300, 800, 6, 12), 12) { Font = "Plain" } };
            foreach (var (line, i) in Enumerable.Range(0, 24).Select(i => (LikeText.Split('\n')[i % 4][..70], i)))
            {
                float x = From, y = 100 + i * Down;
                foreach (char c in line)
                {
                    int glyph = face.Glyph(c);
                    var outline = face.Outline(glyph);
                    if (shapes && !outline.IsEmpty)
                    {
                        float[] points = outline.Points.ToArray();
                        for (int p = 0; p < points.Length; p += 2)
                        {
                            (points[p], points[p + 1]) = (x + points[p] * scale, y - points[p + 1] * scale);
                        }

                        paths.Add(new DocumentPath(outline.Verbs.ToArray(), points));
                    }

                    x += face.Advance(glyph) * scale;
                }

                if (!shapes)
                {
                    runs.Add(new DocumentTextRun(line, new DocumentBox(From, y - 9, x - From, 12), Size) { Baseline = y, Font = "Plain" });
                }
            }

            return new DocumentPage(0, 595, 842) { Paths = paths, Runs = runs };
        }

        var (drawn, text) = (PageMeasurer.Page(new OnePage(Page(true)), 0), PageMeasurer.Page(new OnePage(Page(false)), 0));
        var (seen, told) = (PageMeasurer.Measure(drawn, "layout"), PageMeasurer.Measure(text, "layout"));
        Check(drawn.Source == MeasuredPageSource.Drawn && Math.Abs(seen.Value(0, "pitch").Number - Down) < 0.2 && Math.Abs(told.Value(0, "pitch").Number - Down) < 0.01 && Math.Abs(seen.Value(0, "left").Number - From / 595) < 0.005
              && Math.Abs(seen.Value(0, "lines").Number - told.Value(0, "lines").Number) <= 1 && seen.Value(0, "runs").Why?.Contains("shapes", StringComparison.Ordinal) == true, $"writing as shapes: {seen}\nas text: {told}");
        Check(PageMeasurer.Measure(drawn, "letters") is { Count: 1 } letters && letters.Value(0, "height").Number is > 5 and < 10 && PageMeasurer.Measure(text, "letters").Why is not null, "the letters of writing drawn as shapes are looked at");

        // A scan's dark edge, broken into specks.
        var clean = LikePage(face, 30, 1.3f, 0.12f, 1, LikeText);
        float[] pixels = [.. clean.Pixels];
        for (int c = 0; c < clean.Channels; c++)
        {
            for (int y = 100; y < clean.Height - 100; y++)
            {
                for (int x = clean.Width - 9; x < clean.Width - 4 && y % 60 < 34; x++)
                {
                    pixels[(c * clean.Height + y) * clean.Width + x] = 0;
                }
            }
        }

        var rows = PageMeasurer.Measure(PageMeasurer.Page(new ImageData(pixels, clean.Channels, clean.Height, clean.Width)), "layout");
        Check(rows.Value(0, "columns") == 1 && Math.Abs(rows.Value(0, "right").Number - 0.12) < 0.015, $"specks along the edge: {rows}");
    }

    private static void PageCharacters(Device device)
    {
        CpuOnly(device);
        MeasuredRows Of(string text) => PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 600, 800) { Runs = [new DocumentTextRun(text, new DocumentBox(50, 50, 300, 12), 12)] }), "characters");
        var rows = Of("\u0643\u064E\u062A\u064E\u0628\u064E 12 \u0663\u0664\u0665, abc!");
        string Row(int r) => $"{rows.Weight(r)} {rows.Value(r, "script")} {rows.Value(r, "kind")} {rows.Value(r, "digits")} {rows.Value(r, "marked")}";
        var told = Enumerable.Range(0, rows.Count).Select(Row).Order(StringComparer.Ordinal).ToList();
        Check(told.SequenceEqual(((string[])["2 Zyyy digit 0-9 -", "2 Zyyy punctuation - -", "3 Arab letter - 1", "3 Arab mark - -", "3 Latn letter - 0", "3 Zyyy digit \u0660-\u0669 -"]).Order(StringComparer.Ordinal)), $"the characters: {string.Join("; ", told)}");
        var unread = Of("ab\uFFFD\uFFFD\uE001");
        Check(Enumerable.Range(0, unread.Count).Any(r => unread.Weight(r) == 3 && unread.Value(r, "script").IsUnknown), $"glyphs of no character: {unread}");
        Check(PageMeasurer.Measure(PageMeasurer.Page(PdfNoise(1, 1, 30, 40)), "characters").Why is not null, "an image's text is not read");
    }

    private static void PageLetters(Device device)
    {
        CpuOnly(device);
        var face = MeasuredBodyFont();
        MeasuredRows Letters(ImageData image) => PageMeasurer.Measure(PageMeasurer.Page(image), "letters");
        double[] heights = [.. new[] { 24f, 36f, 48f }.Select(s => Letters(LikePage(face, s, 1.3f, 0.1f, 0, LikeText)).Value(0, "height-share").Number * 1754 / s)];
        Check(heights.All(h => Math.Abs(h - heights[1]) <= 0.05 * heights[1]) && heights[1] is > 0.35 and < 0.8, $"the letters' height over the size: {string.Join(", ", heights.Select(h => h.ToString("F3", CultureInfo.InvariantCulture)))}");

        // The same letters heavier and leaning.
        var plain = Letters(LikePage(face, 40, 1.3f, 0.1f, 0, LikeText));
        var heavy = Letters(LikePage(new Changed(face, heavier: 26), 40, 1.3f, 0.1f, 0, LikeText));
        var leaning = Letters(LikePage(new Changed(face, lean: 0.2), 40, 1.3f, 0.1f, 0, LikeText));
        Check(heavy.Value(0, "stroke").Number > 1.2 * plain.Value(0, "stroke").Number && Math.Abs(plain.Value(0, "slant").Number) < 1.5 && Math.Abs(leaning.Value(0, "slant").Number - Math.Atan(0.2) * 180 / Math.PI) < 2.5,
            $"plain: {plain}\nheavier: {heavy}\nleaning: {leaning}");

        // A page drawn by software is looked at only when asked: its fonts say it.
        using var document = DocumentFormats.Open(MeasuredDocument(), "measured");
        Check(PageMeasurer.Measure(PageMeasurer.Page(document, 0), "letters").Why?.Contains("letters.drawn=on", StringComparison.Ordinal) == true
              && PageMeasurer.Measure(PageMeasurer.Page(document, 0), "letters", new Dictionary<string, string> { ["drawn"] = "on" }) is { Count: 1 } drawn && drawn.Value(0, "height") is { IsNumber: true } points && points.Number is > 3.5 and < 9, "a drawn page's letters, when asked");
        Check(Letters(PdfLineArt(1, 200, 200)).Why is not null, "an image with no letters");
        ThrowsNaming<ArgumentException>(() => PageMeasures.Get("letters").Read(new Dictionary<string, string> { ["fonts"] = "no-such-folder" }), "a folder of fonts that is not there", "no-such-folder");
    }

    // A font with its outlines leant, and thickened by its own outline drawn again a little to the right.
    private sealed class Changed(IFontFace face, double lean = 0, double heavier = 0) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => face.Glyph(codePoint);

        public int Advance(int glyph) => face.Advance(glyph) + (int)heavier;

        public GlyphOutline Outline(int glyph)
        {
            var outline = face.Outline(glyph);
            if (outline.IsEmpty)
            {
                return outline;
            }

            // Heavier: the outline and the same moved right (nonzero winding fills both), so uprights grow by that much.
            float[] points = outline.Points.ToArray(), moved = [.. points];
            for (int i = 0; i < points.Length; i += 2)
            {
                points[i] += (float)(lean * points[i + 1]);
                moved[i] = points[i] + (float)heavier;
            }

            return heavier == 0 ? new GlyphOutline(outline.Verbs.ToArray(), points) : new GlyphOutline([.. outline.Verbs.ToArray(), .. outline.Verbs.ToArray()], [.. points, .. moved]);
        }

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    private static void PageLettersFont(Device device)
    {
        CpuOnly(device);
        (string Name, IFontFace Face, string Text)[] fonts =
        [
            ("sans", MeasuredBodyFont(), LikeText), ("dejavu", SubsetFace(), LikeText), ("amiri", FontFormats.Read(FontData("arabic/amiri.ttf")).Single(), LikeArabic), ("cairo", FontFormats.Read(FontData("arabic/cairo.ttf")).Single(), LikeArabic),
            ("reem-kufi", FontFormats.Read(FontData("arabic/reem-kufi.ttf")).Single(), LikeArabic),
        ];
        var shapes = FontShapes.Of([.. fonts.Select(f => f.Face)]);
        foreach (var (name, face, text) in fonts)
        {
            var clean = LikePage(face, 34, 1.4f, 0.1f, 0, text);
            foreach (var (look, image) in new[] { ("clean", clean), ("scanned", ScanProfiles.Resolve("blur=0.7,noise=6,jpeg=60").Sample(3).Apply(clean)) })
            {
                var nearest = shapes.Nearest(PageInk.Of(PageMeasurer.Page(image)).Parts);
                string family = FontsMeasure.FamilyOf(face.Family).Word;
                Check(nearest is { } found && found.Family == family && found.Sure > (look == "clean" ? 0.5 : 0.33) && found.Like > 0.85, $"{name}, {look}: {nearest?.Family}, sure {nearest?.Sure:F2}, like {nearest?.Like:F2} (it is {family})");
            }
        }

        Check(shapes.Nearest(PageInk.Of(PageMeasurer.Page(PdfLineArt(1, 300, 300))).Parts) is null, "no letters, no font");
    }

    private const string LikeArabic = "\u0627\u0644\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0631\u0628\u0639\u064A \u062C\u0627\u0647\u0632 \u0644\u0644\u0645\u0631\u0627\u062C\u0639\u0629 \u0648\u0633\u0648\u0641 \u064A\u062C\u062A\u0645\u0639 \u0627\u0644\u0641\u0631\u064A\u0642 \u064A\u0648\u0645 \u0627\u0644\u0627\u062B\u0646\u064A\u0646 \u0644\u0648\u0636\u0639 \u062E\u0637\u0629 \u0627\u0644\u0639\u0645\u0644\n"
        + "\u0648\u0635\u0644\u062A \u0623\u0631\u0642\u0627\u0645 \u062C\u062F\u064A\u062F\u0629 \u0645\u0646 \u0643\u0644 \u0627\u0644\u0645\u0643\u0627\u062A\u0628 \u062E\u0644\u0627\u0644 \u0627\u0644\u0623\u0633\u0628\u0648\u0639 \u0641\u0623\u0639\u062F\u0646\u0627 \u0631\u0633\u0645 \u0627\u0644\u062C\u062F\u0627\u0648\u0644 \u0648\u0643\u062A\u0628\u0646\u0627 \u0627\u0644\u0645\u0644\u062E\u0635 \u0645\u0631\u062A\u064A\u0646\n"
        + "\u0627\u0642\u0631\u0623 \u0627\u0644\u0641\u0635\u0644 \u0627\u0644\u062B\u0627\u0646\u064A \u0623\u0648\u0644\u0627 \u0644\u0623\u0646 \u0641\u064A\u0647 \u0627\u0644\u062A\u063A\u064A\u064A\u0631\u0627\u062A \u0627\u0644\u062A\u064A \u0637\u0644\u0628\u0647\u0627 \u0627\u0644\u062C\u0645\u064A\u0639 \u062B\u0645 \u0623\u0631\u0633\u0644 \u0645\u0644\u0627\u062D\u0638\u0627\u062A\u0643 \u0625\u0644\u0649 \u0627\u0644\u0645\u062D\u0631\u0631\u064A\u0646 \u0642\u0628\u0644 \u0646\u0647\u0627\u064A\u0629 \u0627\u0644\u0634\u0647\u0631";

    private static void PageLikenessSuite(Device device)
    {
        CpuOnly(device);
        byte[] file = MeasuredDocument();
        var pages = Enumerable.Range(0, 6).Select(i => ($"page {i}", (Func<MeasuredPage>)(() => PageMeasurer.Page(DocumentFormats.Open(file, "measured"), i)))).Append(("an image of text", () => PageMeasurer.Page(LikePage(MeasuredBodyFont(), 30, 1.3f, 0.1f, 1, LikeText)))).ToArray();
        foreach (string name in new[] { "layout", "characters", "letters" })
        {
            Conformance.CheckPageMeasure(PageMeasures.Get(name), pages).ThrowIfFailed();
        }
    }

    private static void PageComparisonNumbers(Device device)
    {
        CpuOnly(device);
        PageStatistics Gather(params (double Weight, MeasuredValue Size, MeasuredValue Kind)[][] pages)
        {
            var builder = new PageStatisticsBuilder([Counting]);
            for (int i = 0; i < pages.Length; i++)
            {
                builder.Add(i, [Sized(pages[i])]);
            }

            return builder.Build();
        }

        ColumnComparison Column(PageStatisticsComparison comparison, string name) => comparison.Measures[0].Columns.Single(c => c.This.Column.Name == name);
        var one = Gather([(1, 10.0, "a")], [(1, 20.0, "a")], [(2, 30.0, "b")]);
        var same = PageStatisticsComparison.Of(one, one);
        Check(same.Overall == 0 && same.Kinds == 0 && same.Measures is [{ Name: "sizes", Difference: 0 }] && same.Worst.All(c => c.Difference == 0), $"the same pages differ by {same.Overall}");

        // A quarter of the weight at 10 has no counterpart, the half at 30 has one a tolerance away (0.5, and half a step).
        var other = Gather([(1, 20.0, "a")], [(1, 20.0, "c")], [(2, 30.5, "b")]);
        var held = PageStatisticsComparison.Of(one, other);
        Check(Math.Abs(Column(held, "size").Difference!.Value - 0.25) < 1e-9 && Math.Abs(Column(held, "kind").Difference!.Value - 0.25) < 1e-9
              && Math.Abs(held.Kinds!.Value - 1.0 / 3) < 1e-9 && Math.Abs(held.Overall!.Value - (0.25 + 1.0 / 3) / 2) < 1e-9, $"sizes {Column(held, "size").Difference}, kinds {Column(held, "kind").Difference}, pages {held.Kinds}, over all {held.Overall}");
        Check(Math.Abs(PageStatisticsComparison.Of(other, one).Overall!.Value - held.Overall!.Value) < 1e-9, "the same from either side");
        Check(Math.Abs(Column(PageStatisticsComparison.Of(one, other, tolerance: 0), "size").Difference!.Value - 0.75) < 1e-9 && Column(PageStatisticsComparison.Of(one, other, tolerance: 20), "size").Difference == 0, "the tolerance taken times");

        // How many a page has of what a measure counts, where it counts something else than pages.
        var marks = new ToyMeasure("marks", columns: [MeasuredColumn.Word("word", "a word")], of: "marks");
        PageStatistics Marked(params int[] pages)
        {
            var builder = new PageStatisticsBuilder([marks]);
            for (int i = 0; i < pages.Length; i++)
            {
                var some = new MeasuredRows(marks.Columns);
                for (int k = 0; k < pages[i]; k++)
                {
                    some.Add(1, "x");
                }

                builder.Add(i, [some]);
            }

            return builder.Build();
        }

        var many = PageStatisticsComparison.Of(Marked(2, 2, 2, 2), Marked(2, 2, 2, 9));
        Check(many.Measures is [{ Columns: [{ This.Column.Name: "rows", Difference: 0.25 }, { This.Column.Name: "word", Difference: 0 }], Difference: 0.125 }], $"how many a page: {string.Join(", ", many.Worst.Select(c => $"{c.This.Column.Name} {c.Difference}"))}");

        // A pairing in order finds the most there is: 1 to 2 and 2 to 3 within one, though 2 stands nearest to 2.
        var near = PageStatisticsComparison.Of(Gather([(1, 1.0, "a")], [(1, 2.0, "a")]), Gather([(1, 2.0, "a")], [(1, 2.5, "a")]), tolerance: 1);
        Check(Column(near, "size").Difference is >= 0 and <= 0.5, $"pairs in order: {Column(near, "size").Difference}");

        // What one side does not know is named, not counted; a measure only one has too.
        var unknown = PageStatisticsComparison.Of(one, Gather([(1, MeasuredValue.Unknown("not said"), "a")], [(3, MeasuredValue.Unknown("not said"), "b")]));
        Check(Column(unknown, "size").Difference is null && unknown.Worst.All(c => c.This.Column.Name != "size") && unknown.Overall is not null, "sizes one side does not know");
        var toy = new PageStatisticsBuilder([new ToyMeasure("toy", (_, _, rows) => rows.Add(1, "x"))]);
        var rows = new MeasuredRows([MeasuredColumn.Word("word", "a word", splits: true)]);
        rows.Add(1, "x");
        toy.Add(0, [rows]);
        var apart = PageStatisticsComparison.Of(one, toy.Build());
        Check(apart is { Measures.Count: 0, OnlyThis: ["sizes"], OnlyOther: ["toy"] }, "measures one side alone has");
    }

    private static void PageLikenessFonts(Device device)
    {
        CpuOnly(device);
        var (sans, dejavu, amiri) = (MeasuredBodyFont(), SubsetFace(), FontFormats.Read(FontData("arabic/amiri.ttf")).Single());
        IFontFace[] faces = [amiri, dejavu, sans];
        PageLikenessFont Wanted(string? family, int? weight = null, bool? slanted = null, string? look = null, double? wide = null) => new(family, weight, slanted, 1) { Look = look, Wide = wide };
        Check(FontLikeness.Choose(Wanted("SourceSans3"), faces) is { Named: true } own && ReferenceEquals(own.Face, sans) && FontLikeness.Choose(Wanted("DEJAVUSANS"), faces) is { Named: true } other && ReferenceEquals(other.Face, dejavu),
            "a font by its name, in any case");
        double Width(IFontFace face) => TextLayout.Measure(LikeText.Split('\n')[0], new TextStyle(face, 1)) / LikeText.Split('\n')[0].Length;
        foreach (var face in new[] { dejavu, sans })
        {
            Check(FontLikeness.Choose(Wanted("Unknown Letters", 400, false, null, Width(face)), [dejavu, sans], LikeText.Split('\n')[0]) is { Named: false } like && ReferenceEquals(like.Face, face), $"the font as wide as {face.Family}: {Width(face):F3}");
        }

        Check(FontLikeness.Choose(Wanted(null), faces) is null && FontLikeness.Choose(Wanted("x"), []) is null, "nothing known, or no font");
    }

    private static void PageLikenessRoundTrip(Device device)
    {
        CpuOnly(device);
        var (sans, dejavu) = (MeasuredBodyFont(), SubsetFace());
        string answer = LikeText;

        // Pages of two kinds: small text in one font with narrow margins, large text in another with wide ones.
        SyntheticPageOptions Options(IFontFace face, float size, float margin, float spacing, int width) => new()
        {
            Style = new PageStyle { Fonts = [face], Width = width, Height = width * 7 / 5, BodySize = (size, size + 1), Margin = (margin, margin), LineSpacing = (spacing, spacing), Justify = 1, Ink = (0.9f, 0.9f), Color = false },
            Layouts = ["plain"], Scans = ["none"], Output = SyntheticPageOutput.VectorDocuments, Variants = 1, Grey = 0,
        };
        var small = Options(sans, 22, 0.08f, 1.2f, 1240);
        var large = Options(dejavu, 36, 0.2f, 1.5f, 1000);
        MeasuredPage Drawn(SyntheticPageOptions options, int record)
        {
            var page = SyntheticPages.Make(answer, options, record);
            return PageMeasurer.Page(DocumentFormats.Open(SyntheticDocuments.One(page, options), "drawn"), 0);
        }

        var measures = LikeMeasures.Select(n => PageMeasures.Get(n)).ToList();
        PageStatistics Statistics(IEnumerable<MeasuredPage> pages, IReadOnlyList<IPageMeasure>? some = null)
        {
            var builder = new PageStatisticsBuilder(some ?? measures);
            int at = 0;
            foreach (var page in pages)
            {
                builder.Add(at++, [.. (some ?? measures).Select(m =>
                {
                    var rows = new MeasuredRows(m.Columns);
                    m.Measure(page, m.Read(PageOptions.None), rows);
                    return rows;
                })]);
            }

            return PageStatistics.Read(Bytes(builder.Build()), "statistics");
        }

        // Three small pages to one large.
        var real = Statistics(Enumerable.Range(0, 24).Select(i => Drawn(i % 4 == 0 ? large : small, i)));
        var like = small with { Style = small.Style with { Fonts = [dejavu, sans], BodySize = (10, 60), Margin = (0, 0.4f), LineSpacing = (0.8f, 3), Justify = 0.5f }, Like = new SyntheticLikeness(real), Seed = 5 };
        var made = Statistics(Enumerable.Range(0, 60).Select(i => Drawn(like, i)));
        var comparison = PageStatisticsComparison.Of(made, real);
        Check(comparison.Overall < 0.12 && comparison.Measures.All(m => m.Difference is null or < 0.2), $"over all {comparison.Overall:F3}; the worst: {string.Join("; ", comparison.Worst.Take(5).Select(c => $"{c.Measure} {c.This.Column.Name} {c.Difference:F2}"))}");
        foreach (var sample in made.Samples)
        {
            var fonts = sample.Of("fonts")!;
            bool wide = fonts.Value(0, "family").Word.StartsWith("DejaVu", StringComparison.Ordinal);
            double size = fonts.Value(0, "size").Number * 150 / 72, margin = sample.Of("layout")!.Value(0, "left").Number;
            Check(wide ? size > 35 && margin > 0.17 : size < 24 && margin < 0.11, $"what belongs together: {fonts.Value(0, "family")} at {size:F1} with a margin of {margin:F2}");
        }

        // The same statistics, the same pages; another seed, others.
        string Told(int seed, int record) => SyntheticPages.Make(answer, like with { Seed = seed }, record).Description;
        Check(Told(5, 3) == Told(5, 3) && Enumerable.Range(0, 12).Any(r => Told(5, r) != Told(6, r)), "the seed picks the pages");

        // A blank page is no page to be like: only those with text are.
        var some = Statistics(Enumerable.Range(0, 12).Select(i => i % 3 == 0 ? Drawn(large, i) : PageMeasurer.Page(new OnePage(new DocumentPage(0, 300, 300)), 0)));
        var texts = Statistics(Enumerable.Range(0, 12).Select(i => Drawn(like with { Like = new SyntheticLikeness(some) }, i)));
        Check(texts.Measure("page")!.Column("width")!.Bins is [{ Value: 480 }] && texts.Measure("fonts")!.Column("size")!.Least > 17, $"pages like those with text: {string.Join(", ", texts.Measure("page")!.Column("width")!.Bins)}");

        // What is given by hand wins; a font the pages name is not taken when any font is asked for.
        var given = Statistics(Enumerable.Range(0, 8).Select(i => Drawn(like with { Style = like.Style with { BodySize = (30, 30) }, Like = like.Like! with { Given = new HashSet<string> { "size" } } }, i)));
        Check(given.Measure("fonts")!.Column("size")!.Bins is [{ Value: var set }] && Math.Abs(set - 30 * 72 / 150.0) < 0.2 && given.Measure("layout")!.Column("left")!.Bins.Count >= 1, "a size given by hand");

        // A file made before a measure existed: what it lacks is named, and drawn as without it.
        var old = Statistics(Enumerable.Range(0, 4).Select(i => Drawn(small, i)), [PageMeasures.Get("page"), PageMeasures.Get("fonts")]);
        var lacking = new SyntheticLikeness(old);
        Check(lacking.Missing.Contains("layout") && !lacking.Missing.Contains("fonts") && lacking.Unregistered.Count == 0 && like.Like!.Missing.All(m => !LikeMeasures.Contains(m)), $"what the pages will not have: {string.Join(", ", lacking.Missing)}");
        var bare = like with { Like = new SyntheticLikeness(old), Style = like.Style with { Margin = (0.3f, 0.3f) } };
        Check(Math.Abs(PageMeasurer.Measure(Drawn(bare, 1), "layout").Value(0, "left").Number - 0.3) < 0.02, "a margin the file does not say is the run's");
        ThrowsNaming<ArgumentException>(() => new SyntheticLikeness(new PageStatisticsBuilder(measures, new PageStatisticsOptions { Samples = 0 }).Build()), "statistics that keep no page", "keep none");
    }

    // A measure that draws a frame round the page and a table of three rows across its middle, as a page's shapes would be.
    private sealed class FrameAndTable : IPageMeasure
    {
        public string Name => "toy-shapes";

        public string Summary => "a frame and a table";

        public string Of => "pages";

        public PageMeasureReads Reads => PageMeasureReads.Content;

        public IReadOnlySet<string> Keys { get; } = new OptionKeys();

        public IReadOnlyList<string> Sets { get; } = ["--shapes"];

        public IReadOnlyList<MeasuredColumn> Columns { get; } = [MeasuredColumn.Word("kind", "a kind")];

        public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options) => new(options);

        public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows) => rows.Add(1, "frame");

        public void Set(MeasuredRows rows, PageLikeness page)
        {
            page.Layout = "shapes";
            page.Shape("box," + page.Place(0.05, 0.05, 0.9, 0.9));
            page.Shape("grid=3x2," + page.Place(0.1, 0.4, 0.8, 0.12) + ",lines=3");
        }
    }

    private static void PageLikenessShapes(Device device)
    {
        CpuOnly(device);
        PageMeasures.Register(new FrameAndTable());
        try
        {
            foreach (var (name, face, text) in new[]
            {
                ("left to right", MeasuredBodyFont(), LikeText + "\nNorth 120\nSouth 340\nEast 75\n" + LikeText + "\n" + LikeText), ("right to left", FontFormats.Read(FontData("arabic/amiri.ttf")).Single(), string.Join("\n", Enumerable.Repeat(LikeArabic.Replace('\n', ' '), 5))),
            })
            {
                // The measured page: its text from an eighth of the width, 11 points at 150 dots an inch.
                var measures = LikeMeasures.Append("toy-shapes").Select(n => PageMeasures.Get(n)).ToList();
                var page = new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 595, 842) { Runs = SetLines(595 / 8f, 90, 595 * 0.75f, 40, 17, 11) });
                var builder = new PageStatisticsBuilder(measures);
                builder.Add(0, [.. measures.Select(m =>
                {
                    var rows = new MeasuredRows(m.Columns);
                    m.Measure(page, m.Read(PageOptions.None), rows);
                    return rows;
                })]);
                var options = new SyntheticPageOptions { Style = new PageStyle { Fonts = [face], Color = false }, Layouts = ["plain"], Scans = ["none"], Output = SyntheticPageOutput.VectorDocuments, Like = new SyntheticLikeness(builder.Build()) };
                var made = SyntheticPages.Make(text, options);
                Check(made.Layout == "shapes" && made.Text.Split('\n').Length >= text.Split('\n').Length - 3 && text.Split('\n').All(p => made.Text.Replace("\n", " ", StringComparison.Ordinal).Contains(p, StringComparison.Ordinal)), $"{name}: none of the text is lost: {made.Text}");
                using var document = DocumentFormats.Open(SyntheticDocuments.One(made, options), "made");
                var seen = PageMeasurer.Page(document, 0);
                var (fonts, layout) = (PageMeasurer.Measure(seen, "fonts"), PageMeasurer.Measure(seen, "layout"));
                int body = Enumerable.Range(0, fonts.Count).MaxBy(fonts.Weight);
                Check(Math.Abs(fonts.Value(body, "size").Number - 11) < 0.3 && layout.Value(0, "left").Number is > 0.09 and < 0.14 && layout.Value(0, "right").Number is > 0.09 and < 0.14, $"{name}: the text at its size and place: {fonts.Value(body, "size")}, {layout}");
                var boxes = seen.Content!.Paths.Select(p => p.Bounds()).Where(b => b.Width > 0.5 * seen.Content.Width).ToList();
                Check(boxes.Count >= 2 && boxes.All(b => b.X >= 0 && b.Right <= seen.Content.Width + 1), $"{name}: the frame and the table: {string.Join(", ", boxes)}");
            }
        }
        finally
        {
            PageMeasures.Unregister("toy-shapes");
        }
    }
}
