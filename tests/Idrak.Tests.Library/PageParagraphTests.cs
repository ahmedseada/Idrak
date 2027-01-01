// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;
using Idrak.Text;

// Where a page's paragraphs stand (the measure "paragraphs"), and pages drawn like measured ones with their text in the same
// places: as many lines, as wide, as large, beside the page's marks and not over them.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PageParagraphGroup =
    [
        ("page paragraphs: each where it stands, its lines, how far the last runs, how it lies, its size, weight and colour, off a document; the same places off its image", ParagraphsMeasured),
        ("page paragraphs: the places in the order they are read, in both directions: parts side by side, a table row by row, a line parted at an emblem and a box; none on a stamp, a scan's specks and strokes left out; beside a code and under it, line by line, and no line on another's", ParagraphPlaces),
        ("page paragraphs: text that runs on stands in those places: every page's paragraphs where the measured one's are, as many lines, none over another or over a mark, every word once and in order", ParagraphsDrawn),
        ("page paragraphs: a page's letters are as tall as measured in every font, whatever short lines its text begins with; where nothing says how tall, as large as on a page of its width", ParagraphLetters),
        ("page paragraphs: no word and no date is parted between two places, however narrow, a hyphenated one neither; no line stands on another where the measured ones are too near; a scan's bold lines are told by their strokes, and its coloured ones by their ink", ParagraphsSound),
        ("page paragraphs: the measure passes the suite; the head line of a page that flows stands beside its emblem, and no cell has text much smaller than the page's", ParagraphFlow),
    ];

    private static readonly string[] ParagraphMeasures = [.. LikeMeasures, PageMeasures.Paragraphs, PageMeasures.Shapes];

    private static PageStatistics StatisticsWith(IReadOnlyList<string> names, params MeasuredPage[] pages)
    {
        var measures = names.Select(n => PageMeasures.Get(n)).ToList();
        var builder = new PageStatisticsBuilder(measures);
        for (int k = 0; k < pages.Length; k++)
        {
            builder.Add(k, [.. measures.Select(m =>
            {
                var rows = new MeasuredRows(m.Columns);
                m.Measure(pages[k], m.Read(PageOptions.None), rows);
                return rows;
            })]);
        }

        return builder.Build();
    }

    // A letter: two blocks beside each other at its head, a title, two paragraphs, a coloured heading, and a name at its foot.
    private static DocumentPage LetterPage() => new(0, 600, 800)
    {
        Runs =
        [
            .. SetLines(60, 60, 110, 3, 15, 10), .. SetLines(420, 60, 120, 3, 15, 10),
            Kind(SetLines(200, 150, 200, 1, 15, 16)[0], "Body-Bold", 16, DocumentColour.Black, 700),
            .. SetLines(60, 200, 480, 5, 15, 10, i => i == 4 ? 240 : 0),
            .. SetLines(60, 290, 480, 4, 15, 10, i => i == 3 ? 360 : 0),
            Kind(SetLines(60, 380, 130, 1, 15, 10)[0], "Body-Bold", 10, DocumentColour.Rgb(0.1f, 0.2f, 0.8f), 700),
            .. SetLines(60, 400, 480, 3, 15, 10),
            .. SetLines(400, 700, 90, 1, 15, 10),
        ],
    };

    private static void ParagraphsMeasured(Device device)
    {
        CpuOnly(device);
        var rows = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, LetterPage()), "paragraphs");
        string Told(int r) => string.Create(CultureInfo.InvariantCulture,
            $"{rows.Value(r, "x").Number * 600:0}+{rows.Value(r, "width").Number * 600:0} {rows.Value(r, "base").Number * 800:0}-{rows.Value(r, "end").Number * 800:0} {rows.Value(r, "lines")}/{rows.Value(r, "last")} {rows.Value(r, "lies").Or("?")} {rows.Value(r, "scale")} {rows.Value(r, "colour").Or("?")} {rows.Value(r, "part").Or("-")}");
        string[] expected =
        [
            "60+110 60-90 3/1 justified 1 none al", "420+120 60-90 3/1 justified 1 none ar", "200+200 150-150 1/1 centred 1.6 none u", "60+480 200-260 5/0.5 justified 1 none u",
            "60+480 290-335 4/0.25 justified 1 none u", "60+130 380-380 1/1 left 1 blue u", "60+480 400-430 3/1 justified 1 none u", "400+90 700-700 1/1 right 1 none u",
        ];
        string[] told = [.. Enumerable.Range(0, rows.Count).Select(Told)];
        // (Where the cuts are is the page's own matter; that the two blocks lie left and right of one is not.)
        Check(told.Length == expected.Length && told.Zip(expected).All(p => p.First[..p.First.LastIndexOf(' ')] == p.Second[..p.Second.LastIndexOf(' ')]) && told[0].Contains('l') && told[1].EndsWith('r'), string.Join("\n  ", told));
        Check(rows.Value(2, "weight") == 700 && rows.Value(5, "weight") == 700 && Math.Abs(rows.Value(5, "saturation").Number - 0.7) < 0.02, rows.ToString());

        // A page of the maker's, read as a document and as its image: the same places.
        foreach (bool arabic in new[] { false, true })
        {
            var page = ColourPage("text,at=0.1:0.05,size=0.3:0.05,lines=1,valign=top,text,at=0.1:0.2,size=0.8:0.2,lines=1,valign=top,text,at=0.1:0.45,size=0.8:0.2,lines=1,valign=top", arabic, 3);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var (drawn, seen) = (PageMeasurer.Measure(PageMeasurer.Page(document, 0), "paragraphs"), PageMeasurer.Measure(PageMeasurer.Page(page.Image), "paragraphs"));
            Check(drawn.Count is 3 or 4 && seen.Count == drawn.Count && Enumerable.Range(0, drawn.Count).All(r => new[] { ("x", 0.01), ("base", 0.008), ("width", 0.015), ("end", 0.008), ("lines", 0) }.All(c => Math.Abs(drawn.Value(r, c.Item1).Number - seen.Value(r, c.Item1).Number) <= c.Item2)),
                $"{(arabic ? "right to left" : "left to right")}: {drawn}\n{seen}");
            Check(seen.Value(0, "colour").IsNone && !drawn.Value(0, "weight").IsNone && Enumerable.Range(0, seen.Count).All(r => seen.Value(r, "weight") == 400), $"an image says nothing of a font but how thick its strokes are, and these are all alike: {seen}");
        }

        Check(PageMeasurer.Measure(PageMeasurer.Page(new ImageData([.. Enumerable.Repeat(1f, 620 * 877)], 1, 877, 620)), "paragraphs").Count == 0, "a blank page has none");
    }

    // Rows of a measure written by hand: each a list of its columns' values by name.
    private static MeasuredRows RowsBy(string measure, params (string Column, MeasuredValue Value)[][] rows)
    {
        var columns = PageMeasures.Get(measure).Columns;
        var made = new MeasuredRows(columns);
        foreach (var row in rows)
        {
            made.Add(1, [.. columns.Select(c => row.FirstOrDefault(v => v.Column == c.Name) is { Column: not null } said ? said.Value : MeasuredValue.None)]);
        }

        return made;
    }

    private static (string, MeasuredValue)[] ParagraphRow(double x, double at, double width, int lines = 1, double end = 0, double scale = 1, string? part = null) =>
        [("x", x), ("base", at), ("width", width), ("end", end > 0 ? end : at), ("lines", lines), ("last", 1), ("lies", "justified"), ("scale", scale), ("part", part is null ? MeasuredValue.None : part)];

    private static (string, MeasuredValue)[] ShapeRow(string kind, double x, double y, double width, double height, params (string, MeasuredValue)[] more) => [("kind", kind), ("x", x), ("y", y), ("width", width), ("height", height), ("line", "solid"), .. more];

    private static string PlacesOf(MeasuredRows paragraphs, MeasuredRows shapes, bool rightToLeft, string source = "drawn")
    {
        var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("page", RowsBy("page", [("source", source)])), KeyValuePair.Create("paragraphs", paragraphs), KeyValuePair.Create("shapes", shapes)]), new Random(1), 1) { RightToLeft = rightToLeft };
        PageMeasures.Get("paragraphs").Set(paragraphs, like);
        return string.Join(" ", like.Paragraphs.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.X:0.##}+{p.Width:0.##}@{p.Base:0.##}{(p.Lines > 1 ? $"x{p.Lines}" : "")}{(p.Scale != 1 ? $"*{p.Scale}" : "")}")));
    }

    private static void ParagraphPlaces(Device device)
    {
        CpuOnly(device);
        var none = RowsBy("shapes");

        // Two parts side by side between a head and a foot.
        var parts = RowsBy("paragraphs", ParagraphRow(0.1, 0.9, 0.8, part: "u"), ParagraphRow(0.1, 0.3, 0.3, 2, 0.32, part: "l"), ParagraphRow(0.1, 0.4, 0.3, part: "l"), ParagraphRow(0.6, 0.3, 0.3, part: "r"), ParagraphRow(0.1, 0.1, 0.8, part: "a"));
        Check(PlacesOf(parts, none, false) == "0.1+0.8@0.1 0.1+0.3@0.3x2 0.1+0.3@0.4 0.6+0.3@0.3 0.1+0.8@0.9" && PlacesOf(parts, none, true) == "0.1+0.8@0.1 0.6+0.3@0.3 0.1+0.3@0.3x2 0.1+0.3@0.4 0.1+0.8@0.9",
            $"{PlacesOf(parts, none, false)} | {PlacesOf(parts, none, true)}");

        // A table of three rows and two columns, found as two columns of lines and one line through both.
        var table = RowsBy("shapes", ShapeRow("grid", 0.1, 0.2, 0.8, 0.3, ("heights", "even"), ("widths", "25:75"), ("rows", 3), ("columns", 2)));
        var cells = RowsBy("paragraphs", ParagraphRow(0.1, 0.1, 0.8), ParagraphRow(0.12, 0.28, 0.1, 3, 0.48), ParagraphRow(0.35, 0.28, 0.5), ParagraphRow(0.35, 0.36, 0.5, 2, 0.39), ParagraphRow(0.12, 0.45, 0.7), ParagraphRow(0.1, 0.6, 0.8));
        string left = PlacesOf(cells, table, false), right = PlacesOf(cells, table, true);
        Check(left == "0.1+0.8@0.1 0.12+0.1@0.28 0.35+0.5@0.28 0.12+0.1@0.38 0.35+0.5@0.36x2 0.12+0.18@0.45 0.12+0.1@0.48 0.3+0.52@0.45 0.1+0.8@0.6" || left.StartsWith("0.1+0.8@0.1 0.12+0.1@0.28 0.35+0.5@0.28 0.12+0.1@0.38 0.35+0.5@0.36x2", StringComparison.Ordinal) && left.EndsWith("0.1+0.8@0.6", StringComparison.Ordinal),
            $"row by row: {left}");
        Check(right.StartsWith("0.1+0.8@0.1 0.35+0.5@0.28 0.12+0.1@0.28 0.35+0.5@0.36x2 0.12+0.1@0.38", StringComparison.Ordinal), $"from the right: {right}");

        // A line that was found through an emblem, and over the side of a box, stands beside them; none stands on an emblem or a stamp.
        var marks = RowsBy("shapes", ShapeRow("emblem", 0.45, 0.05, 0.1, 0.08), ShapeRow("box", 0.7, 0.2, 0.25, 0.1), ShapeRow("stamp", 0.1, 0.8, 0.2, 0.1));
        var lines = RowsBy("paragraphs", ParagraphRow(0.1, 0.1, 0.8), ParagraphRow(0.47, 0.09, 0.05), ParagraphRow(0.2, 0.25, 0.7), ParagraphRow(0.72, 0.28, 0.2), ParagraphRow(0.12, 0.85, 0.15), ParagraphRow(0.1, 0.5, 0.8, 10, 0.7));
        Check(PlacesOf(lines, marks, false) == "0.1+0.35@0.1 0.55+0.35@0.1 0.2+0.5@0.25 0.7+0.2@0.25 0.72+0.2@0.28 0.1+0.8@0.5x10", PlacesOf(lines, marks, false));

        // On a scan: a speck, a frame's rule, a hand's broad strokes and a picture's ink are no text, a line a little taller than the others is as large.
        var ink = RowsBy("paragraphs", ParagraphRow(0.01, 0.1, 0.005), ParagraphRow(0.05, 0.05, 0.9, scale: 1.9), ParagraphRow(0.2, 0.9, 0.3, scale: 4.1), ParagraphRow(0.1, 0.3, 0.8, 4, 0.36, 1.3), ParagraphRow(0.1, 0.2, 0.5, scale: 1.8), ParagraphRow(0.6, 0.6, 0.2));
        Check(PlacesOf(ink, RowsBy("shapes", ShapeRow("picture", 0.55, 0.5, 0.3, 0.2)), false, "scan") == "0.1+0.5@0.2*1.8 0.1+0.8@0.3x4", PlacesOf(ink, RowsBy("shapes", ShapeRow("picture", 0.55, 0.5, 0.3, 0.2)), false, "scan"));
        Check(PlacesOf(ink, none, false).Contains("0.1+0.8@0.3x4*1.3", StringComparison.Ordinal), "a document says its sizes itself");

        // Two found over each other are one: the larger.
        Check(PlacesOf(RowsBy("paragraphs", ParagraphRow(0.1, 0.3, 0.8), ParagraphRow(0.2, 0.302, 0.4), ParagraphRow(0.1, 0.33, 0.8)), none, false) == "0.1+0.8@0.3 0.1+0.8@0.33", "one place, one text");

        // One line of a paragraph on another's: the rest of it stays.
        string shared = PlacesOf(RowsBy("paragraphs", ParagraphRow(0.1, 0.3, 0.8, 3, 0.36), ParagraphRow(0.1, 0.356, 0.7, 3, 0.416)), none, false);
        Check(shared == "0.1+0.8@0.3x3 0.1+0.7@0.39x2", $"a line shared: {shared}");

        // On a scan the lines at a code stand beside it, those over and under it stay, and what was read as tall as the bars and the
        // digits under them is as large as the room under them.
        var code = RowsBy("shapes", ShapeRow("bars", 0.1, 0.2, 0.3, 0.05));
        string beside = PlacesOf(RowsBy("paragraphs", ParagraphRow(0.05, 0.19, 0.55, 4, 0.28)), code, false, "scan"), fromRight = PlacesOf(RowsBy("paragraphs", ParagraphRow(0.05, 0.19, 0.55, 4, 0.28)), code, true, "scan");
        Check(beside == "0.05+0.55@0.19 0.05+0.05@0.22 0.4+0.2@0.22 0.05+0.05@0.25 0.4+0.2@0.25 0.05+0.55@0.28" && fromRight.StartsWith("0.05+0.55@0.19 0.4+0.2@0.22 0.05+0.05@0.22", StringComparison.Ordinal), $"at a code: {beside} | {fromRight}");
        string under = PlacesOf(RowsBy("paragraphs", ParagraphRow(0.1, 0.268, 0.3, scale: 2.4)), code, false, "scan"), on = PlacesOf(RowsBy("paragraphs", ParagraphRow(0.12, 0.24, 0.25, scale: 2.4)), code, false, "scan");
        Check(under.StartsWith("0.1+0.3@0.27*1.5", StringComparison.Ordinal) && on.Length == 0, $"under a code: {under}; on it: {on}");

        // A pattern printed in even steps down a scan is no text; a document says itself what is.
        var steps = RowsBy("paragraphs", [.. Enumerable.Range(0, 12).Select(k => ParagraphRow(0.8 - 0.05 * k, 0.4 + 0.03 * k, 0.1))]);
        Check(PlacesOf(steps, none, false, "scan").Length == 0 && PlacesOf(steps, none, false).Split(' ').Length == 12, PlacesOf(steps, none, false, "scan"));
    }

    private static void ParagraphsDrawn(Device device)
    {
        CpuOnly(device);
        var letter = new MeasuredPage(MeasuredPageSource.Drawn, LetterPage());
        var measured = PageMeasurer.Measure(letter, "paragraphs");
        foreach (var (face, text) in new[]
        {
            (MeasuredBodyFont(), string.Join("\n", Enumerable.Range(1, 60).Select(i => $"Line {i} tells what the team did in week {i % 9 + 1} of the year and how long it took them"))),
            (ShapeArabicFace.Value, string.Join("\n", Enumerable.Range(1, 60).SelectMany(_ => ShapeArabic))),
        })
        {
            var (result, texts, pages) = Written(text, StatisticsWith(ParagraphMeasures, letter), [face, SubsetFace()]);
            Check(WordsOf(texts).SequenceEqual(WordsOf([text])) && pages.Count > 3, $"every word once, in order: {WordsOf(texts).Length} of {WordsOf([text]).Length} on {pages.Count} pages");
            foreach (var page in pages.SkipLast(1))
            {
                var rows = PageMeasurer.Measure(page, "paragraphs");
                var lost = Enumerable.Range(0, measured.Count).Where(m => !Enumerable.Range(0, rows.Count).Any(r => rows.Value(r, "lines").Number == measured.Value(m, "lines").Number && Math.Abs(rows.Value(r, "base").Number - measured.Value(m, "base").Number) < 0.006
                    && Math.Abs(rows.Value(r, "end").Number - measured.Value(m, "end").Number) < 0.01 && Math.Abs(rows.Value(r, "x").Number + rows.Value(r, "width").Number / 2 - measured.Value(m, "x").Number - measured.Value(m, "width").Number / 2) < 0.06
                    && Math.Abs(rows.Value(r, "scale").Number - measured.Value(m, "scale").Number) < 0.05)).ToList();
                Check(lost.Count <= 1 && Math.Abs(rows.Count - measured.Count) <= 1, $"{face.Family}: {lost.Count} of the {measured.Count} paragraphs are not where they were ({string.Join(' ', lost)}): {rows}");
                Check(Enumerable.Range(0, rows.Count).Any(r => rows.Value(r, "colour") == "blue"), "the coloured heading is coloured");
            }
        }

        // One worker or many, the same pages.
        string some = string.Join("\n", Enumerable.Range(1, 80).Select(i => $"Line {i} tells what the team did in week {i % 9 + 1}"));
        Check(Written(some, StatisticsWith(ParagraphMeasures, letter), [MeasuredBodyFont()], workers: 1, variants: 3).Texts.SequenceEqual(Written(some, StatisticsWith(ParagraphMeasures, letter), [MeasuredBodyFont()], variants: 3).Texts), "the same with one worker");
    }

    private static void ParagraphLetters(Device device)
    {
        CpuOnly(device);

        // A scan at twice the pixels, whose letters are measured, and one that says nothing of them.
        var page = ColourPage("text,at=0.1:0.1,size=0.8:0.8,lines=rest,valign=top", false, 5);
        var letters = PageMeasures.Get("letters");
        var rows = new MeasuredRows(letters.Columns);
        letters.Measure(PageMeasurer.Page(page.Image), letters.Read(PageOptions.None), rows);
        double share = rows.Value(0, "height-share").Number;
        foreach (var face in new[] { SubsetFace(), MeasuredBodyFont(), ShapeArabicFace.Value })
        {
            foreach (string text in new[] { "one\ntwo\nthree of them", "تقرير\nالربع الأول\nعن المكتب", ShapeLatin[0] })
            {
                var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("letters", rows)]), new Random(1), 300 / 72f) { Text = text, Faces = _ => face };
                like.Page("height", 3508);
                letters.Set(rows, like);
                if (Idrak.Imaging.Measures.LetterShapes.Drawn(face, string.Join(' ', Enumerable.Repeat(text.Replace('\n', ' '), 12)), 60, 2) is not { } drawn)
                {
                    continue;                                                  // a font without these letters
                }

                Check(like.Setting("size") is { } size && Math.Abs(size * drawn.Height / 60 / 3508 - share) < 0.12 * share, $"{face.Family}, '{text}': {like.Setting("size")} for letters of {share:0.0000} of the page");
            }
        }

        // Nothing says how tall: as on a page of the width the style's sizes are meant for.
        var paper = new PageStatisticsBuilder([PageMeasures.Get("page")]);
        paper.Add(0, [RowsBy("page", [("source", "scan"), ("way", "portrait"), ("width", 595.2), ("height", 841.92), ("aspect", 0.707), ("dpi", 300)])]);
        var bare = paper.Build();
        string said = SyntheticPages.Make("Some words of a page", new SyntheticPageOptions { Style = new PageStyle { Fonts = [SubsetFace()], BodySize = (30, 30) }, Scans = ["none"], Like = new SyntheticLikeness(bare) }).Description;
        Check(said.Contains(" 60.0px", StringComparison.Ordinal), said);
        string given = SyntheticPages.Make("Some words of a page", new SyntheticPageOptions { Style = new PageStyle { Fonts = [SubsetFace()], BodySize = (30, 30) }, Scans = ["none"], Like = new SyntheticLikeness(bare) { Given = new HashSet<string> { "size" } } }).Description;
        Check(given.Contains(" 30.0px", StringComparison.Ordinal), $"a size given by hand: {given}");
    }

    private static void ParagraphsSound(Device device)
    {
        CpuOnly(device);

        // Places too narrow for most words, three on one row at the foot and one as good as on them, and a wide one.
        var page = RowsBy("page", [("source", "drawn"), ("way", "portrait"), ("width", 595), ("height", 842), ("aspect", 0.7067)]);
        var layout = RowsBy("layout", [("left", 0.1), ("right", 0.1), ("top", 0.05), ("bottom", 0.05), ("columns", 1), ("in-columns", 0), ("lines", 12), ("pitch-share", 0.02), ("paragraph-lines", 2), ("align", "left"), ("centred", 0), ("runs", "left-to-right")]);
        var places = RowsBy("paragraphs", ParagraphRow(0.1, 0.1, 0.03), ParagraphRow(0.3, 0.1, 0.06, scale: 1.8), ParagraphRow(0.1, 0.2, 0.25, 3, 0.24), ParagraphRow(0.1, 0.4, 0.8, 4, 0.47), ParagraphRow(0.5, 0.2, 0.1, 2, 0.22),
            ParagraphRow(0, 0.6, 0.14), ParagraphRow(0.93, 0.6, 0.07), ParagraphRow(0.1, 0.94, 0.25), ParagraphRow(0.4, 0.94, 0.2, 2, 0.943), ParagraphRow(0.65, 0.941, 0.25), ParagraphRow(0.1, 0.946, 0.8));
        var builder = new PageStatisticsBuilder([.. new[] { "page", "layout", "paragraphs" }.Select(n => PageMeasures.Get(n))]);
        builder.Add(0, [page, layout, places]);
        string text = string.Join("\n", Enumerable.Range(1, 60).Select(i => $"Incomprehensibilities of week {i} came on {i % 28 + 1} /{i % 12 + 1} /2026 to the long-standing MDS-F-V{i} administration"));
        var (_, texts, pages) = Written(text, builder.Build(), [MeasuredBodyFont()]);
        Check(WordsOf(texts).SequenceEqual(WordsOf([text])), $"every word whole, once, in order: {string.Join(' ', WordsOf(texts).Except(WordsOf([text])).Take(5))}");
        foreach (string said in texts.SelectMany(t => t.Split('\n')))
        {
            Check(said.Trim() is not (['/', ..] or [.., '/']) && !(char.IsDigit(said.Trim()[^1]) && said.Contains(" came on ", StringComparison.Ordinal) && !said.Contains('/')), $"a date parted: '{said}'");
        }

        foreach (var drawn in pages)
        {
            var runs = drawn.Content!.Runs.Where(r => r.Text.Trim().Length > 0).ToList();
            for (int i = 0; i < runs.Count; i++)
            {
                for (int k = 0; k < i; k++)
                {
                    var (a, b) = (runs[i], runs[k]);
                    double down = Math.Abs((a.Baseline ?? a.Box.Bottom) - (b.Baseline ?? b.Box.Bottom));
                    Check(down < 0.5 || down >= 0.7 * Math.Min(a.FontSize, b.FontSize) || a.Box.X >= b.Box.Right || b.Box.X >= a.Box.Right, $"'{a.Text}' on '{b.Text}'");
                }
            }
        }

        // A scan whose second paragraph has thicker strokes.
        var image = ColourPage("text,at=0.1:0.05,size=0.3:0.05,lines=1,valign=top,text,at=0.1:0.2,size=0.8:0.2,lines=1,valign=top,text,at=0.1:0.45,size=0.8:0.2,lines=1,valign=top", false, 3).Image;
        float[] light = [.. image.Pixels], bold = [.. light];
        int width = image.Width, height = image.Height, plane = width * height;
        for (int c = 0; c < image.Channels; c++)
        {
            for (int y = (int)(0.44 * height); y < (int)(0.66 * height); y++)
            {
                for (int x = 1; x < width - 1; x++)
                {
                    int at = c * plane + y * width + x;
                    bold[at] = Math.Min(light[at], Math.Min(light[at - 1], light[at + 1]));
                }
            }
        }

        var rows = PageMeasurer.Measure(PageMeasurer.Page(new ImageData(bold, image.Channels, height, width)), "paragraphs");
        Check(rows.Count >= 3 && Enumerable.Range(0, rows.Count).All(r => rows.Value(r, "weight").Number == (rows.Value(r, "base").Number > 0.44 ? 700 : 400)), $"the bold paragraph: {rows}");

        // The same page with its second paragraph printed in green: its ink where the page is dark, paper where it is light.
        float[] green = new float[3 * plane];
        for (int at = 0; at < plane; at++)
        {
            bool printed = at / width > 0.44 * height && at / width < 0.66 * height;
            (green[at], green[plane + at], green[2 * plane + at]) = (light[at], printed ? 0.5f + 0.5f * light[at] : light[at], printed ? 0.2f + 0.8f * light[at] : light[at]);
        }

        rows = PageMeasurer.Measure(PageMeasurer.Page(new ImageData(green, 3, height, width)), "paragraphs");
        Check(rows.Count >= 3 && Enumerable.Range(0, rows.Count).All(r => rows.Value(r, "base").Number > 0.44 ? rows.Value(r, "colour") == "green" && rows.Value(r, "ink").Number is > 0.5 and < 0.8 : rows.Value(r, "colour").IsNone), $"the green paragraph: {rows}");
        Check(FontLikeness.WeightOf(MeasuredBodyFont()) < 600, "the body font is not bold");

        // Light words on a dark bar, and a page that is dark all over: the same paragraphs, and the page says its ground.
        float[] barred = [.. light], turned = [.. light.Select(v => 0.2f + 0.8f * (1 - v))];
        for (int at = 0; at < barred.Length; at++)
        {
            int y = at % plane / width, x = at % width;
            barred[at] = y > 0.44 * height && y < 0.66 * height && x > 0.06 * width && x < 0.94 * width ? turned[at] : light[at];
        }

        string Places(float[] pixels) => PageMeasurer.Measure(PageMeasurer.Page(new ImageData(pixels, image.Channels, height, width)), "paragraphs") is var found
            ? string.Join(" ", Enumerable.Range(0, found.Count).Select(r => $"{found.Value(r, "x").Number:0.00}:{found.Value(r, "base").Number:0.00}:{found.Value(r, "lines").Number}")) : "";
        Check(Places(barred) == Places(light) && Places(turned) == Places(light), $"light words: on a bar {Places(barred)}, on a dark page {Places(turned)}, dark ones {Places(light)}");
        var size = PageMeasurer.Measure(PageMeasurer.Page(new ImageData(turned, image.Channels, height, width)), "page");
        Check(Math.Abs(size.Value(0, "ground-red").Number - 51) <= 2 && PageMeasurer.Measure(PageMeasurer.Page(new ImageData(light, image.Channels, height, width)), "page").Value(0, "ground-red").IsNone, $"the dark page's ground: {size}");
    }

    private static void ParagraphFlow(Device device)
    {
        CpuOnly(device);
        Conformance.CheckPageMeasure(PageMeasures.Get("paragraphs"), [("a letter", () => new MeasuredPage(MeasuredPageSource.Drawn, LetterPage())), ("its image", () => PageMeasurer.Page(ShapePage(3).Page.Image)), ("a blank page", () => new MeasuredPage(MeasuredPageSource.Drawn, new DocumentPage(0, 600, 800)))]).ThrowIfFailed();

        // A record whole on its page flows down it: its head line in the wider part beside an emblem, its cells' text not small.
        var page = RowsBy("page", [("source", "drawn"), ("way", "portrait"), ("width", 595), ("height", 842), ("aspect", 0.7067)]);
        var layout = RowsBy("layout", [("left", 0.1), ("right", 0.1), ("top", 0.05), ("bottom", 0.05), ("columns", 1), ("in-columns", 0), ("lines", 30), ("pitch-share", 0.02), ("paragraph-lines", 2), ("align", "left"), ("centred", 0), ("head", 0.1), ("full", 0.5)]);
        var shapes = RowsBy("shapes", ShapeRow("emblem", 0.1, 0.03, 0.3, 0.06, ("ink", 0.9)), ShapeRow("grid", 0.1, 0.3, 0.8, 0.02, ("heights", "even"), ("widths", "even"), ("rows", 4), ("columns", 2), ("text-lines", 4), ("stroke", 1), ("ink", 1)));
        var builder = new PageStatisticsBuilder([.. new[] { "page", "layout", "shapes" }.Select(n => PageMeasures.Get(n))]);
        builder.Add(0, [page, layout, shapes]);
        string text = string.Join("\n", Enumerable.Range(1, 40).Select(i => $"Line {i} tells what the team did in week {i % 9 + 1}"));
        var (_, _, pages) = Written(text, builder.Build(), [MeasuredBodyFont()], SyntheticFlow.Lines);
        var runs = pages[0].Content!.Runs;
        float body = runs.GroupBy(r => MathF.Round(r.FontSize, 1)).MaxBy(g => g.Sum(r => r.Text.Length))!.Key;
        Check(runs.All(r => r.FontSize > 0.69f * body), $"sizes from {runs.Min(r => r.FontSize):0.0} of {body:0.0}");
        var head = runs.Where(r => (r.Box.Y + r.Box.Height / 2) / 842 < 0.09).ToList();
        Check(head.Count > 0 && head.All(r => r.Box.X > 0.4f * 595 || r.Box.Right < 0.1f * 595), $"the head line beside the emblem: {string.Join(' ', head.Select(r => $"{r.Box.X:0}-{r.Box.Right:0}"))}");
    }
}
