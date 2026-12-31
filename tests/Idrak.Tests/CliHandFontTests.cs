// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Imaging;

// Idrak data font-sheet and idrak data font-from: the blank sheet written, filled by drawing a repository font into its
// cells, scanned, photographed or written on in a PDF, and made into a font other commands read. What the runs write is
// kept in test-output/fonts/hand for looking at and for tools/documents/check_font.py.
internal abstract partial class DesktopTests
{
    internal static readonly (string Name, Action<Device> Run)[] CliHandFontGroup =
    [
        ("cli: hand font: data font-sheet writes the blank sheet as page images and as one PDF, lists the character sets, and says which characters no font labels", CliFontSheet),
        ("cli: hand font: data font-from reads a filled sheet's pages given in the wrong order (one a photo on its side) and writes the font, the report and the proof; data fonts and data synth read the font like any other", CliFontFrom),
        ("cli: hand font: data font-from reads PDFs: scanned pages as stored, pages drawn as vectors on a tablet, and pen strokes kept as ink annotations", CliFontFromPdf),
        ("cli: hand font: a missing page, a page given twice whose copies are kept as alternates, characters left out by name and by confidence, WOFF out", CliFontFromChoices),
        ("cli: hand font: a page given again with a few boxes filled in: only those are replaced, the later file wins, what was replaced is said and in the report; the empty boxes change nothing", CliFontFromAgain),
        ("cli: hand font: usage errors: no output, no name, no fonts, a character set and a source nobody registered, settings they do not take, what is no page, a page that is no sheet", CliHandFontUsage),
        ("cli: hand font: data font-from without a sheet: figures written apart (--source cells) on two pages, their text between lines of ---, and joined words with vowel marks (--source words) read with --reference; another page's text writes no font", CliFontFromWriting),
    ];

    private static string HandFontFolder() => Directory.CreateDirectory(RepositoryPath("test-output", "fonts", "hand")).FullName;

    private static string HandFontLabels() => Path.GetDirectoryName(FontData("arabic/amiri.ttf"))!;

    private static void CliFontSheet(Device device)
    {
        CpuOnly(device);
        string folder = HandFontFolder(), pdf = Path.Combine(folder, "sheet.pdf"), png = Path.Combine(folder, "sheet.png");
        var (code, output, error) = RedactCli("data", "font-sheet", "-o", pdf, "--chars", "latin-digits*3,latin-letters,arabic-letters,arabic-marks", "--fonts", FontData("arabic/amiri.ttf"), "--fonts", FontData("dejavu-sans-subset.ttf"));
        Check(code == 0 && output.Contains("cells (latin-digits*3,latin-letters,arabic-letters,arabic-marks) on 3 pages of 10 x 11", StringComparison.Ordinal), $"the PDF: exit {code}: {error}{output}");
        using (var document = DocumentFormats.Open(pdf))
        {
            var page = document.ReadPage(0, DocumentParts.All);
            Check(document.PageCount == 3 && Math.Abs(page.Width - 595.3f) < 0.2f && Math.Abs(page.Height - 841.9f) < 0.2f && page.Images.Count == 0 && page.Paths.Count > 50 && page.Text.Contains("zero", StringComparison.Ordinal),
                $"an A4 page of vectors with its labels as text: {page.Width} x {page.Height}, {page.Paths.Count} paths, {page.Images.Count} images");
        }

        (code, output, error) = RedactCli("data", "font-sheet", "-o", png, "-c", "latin-letters", "--times", "3", "--fonts", FontData("dejavu-sans-subset.ttf"), "--dpi", "100", "--sheet", "page=letter,guides=0.2", "--title", "My sheet", "--json");
        var report = JsonNode.Parse(output)!;
        Check(code == 0 && report["pages"]!.GetValue<int>() == 2 && report["cells"]!.GetValue<int>() == 156 && report["named"]!.GetValue<bool>()
              && File.Exists(Path.Combine(folder, "sheet-1.png")) && File.Exists(Path.Combine(folder, "sheet-2.png")), $"the images: exit {code}: {error}{output}");
        var first = ImageCodecs.Decode(Path.Combine(folder, "sheet-1.png"));
        Check(first is { Width: 850, Height: 1100 }, $"a Letter page of {first.Width} x {first.Height} at 100 dots an inch");

        // Letters the font lacks are made to look like it, and said; one no way makes is labelled by its code.
        File.WriteAllText(Path.Combine(folder, "own.txt"), "\u0628 \u4E00\n");
        (code, output, _) = RedactCli("data", "font-sheet", "-o", Path.Combine(folder, "coded.png"), "-c", "arabic-letters", "--chars-file", Path.Combine(folder, "own.txt"), "--fonts", FontData("extension/source-sans-3.ttf"), "--dpi", "150");
        Check(code == 0 && output.Contains("were made to look like the fonts: U+0621", StringComparison.Ordinal) && output.Contains("1 characters are labelled with their code points: none of the fonts has U+4E00", StringComparison.Ordinal), $"characters without a label: {output}");
        (code, output, _) = RedactCli("data", "font-sheet", "--list");
        Check(code == 0 && output.Contains("arabic-marks", StringComparison.Ordinal) && output.Contains("the digits 0 to 9", StringComparison.Ordinal), $"--list: {output}");
    }

    private static void CliFontFrom(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateDirectory(Path.Combine(HandFontFolder(), "scans")).FullName;
        var sheet = SheetOf("latin-letters*2,latin-digits*2,punctuation*2,arabic-letters,arabic-marks,arabic-indic-digits");
        IFontFace[] labels = [HandFace("arabic/amiri.ttf"), SubsetFace()];
        Check(sheet.PageCount == 4, $"{sheet.PageCount} pages");
        var files = new List<string>();
        int written = 0;
        for (int page = 0; page < sheet.PageCount; page++)
        {
            // Written in Amiri, and in DejaVu what Amiri lacks.
            var (one, cells, _) = FillPage(sheet, page, labels, HandFace("arabic/amiri.ttf"), page == 1 ? 250 : 200, second: SubsetFace());
            written += cells.Count;
            var scan = page switch
            {
                1 => ImageTransformPipeline.Parse("perspective=0.03,seed=4,light=0.3,seed=2,noise=4,seed=2").Apply(OnTable(one, 90, 50)),
                2 => ImageTransformPipeline.Parse("noise=4,seed=5").Apply(OnTable(one, 180, 0)),
                _ => ImageTransformPipeline.Parse("rotate=0.8,noise=4,seed=5").Apply(one),
            };
            files.Add(Path.Combine(folder, $"scan-{page}.jpg"));
            ImageEncoders.Save(files[^1], scan);
        }

        string font = Path.Combine(HandFontFolder(), "my-hand.ttf"), reportFile = Path.Combine(HandFontFolder(), "report.json"), proof = Path.Combine(HandFontFolder(), "proof.png");
        var (code, output, error) = RedactCli("data", "font-from", files[2], files[0], files[3], files[1], "--name", "My Hand", "-o", font, "--report", reportFile, "--proof", proof,
            "--pages", Path.Combine(HandFontFolder(), "pages"), "--proof-text", "Thank you for your letter of 12 May.\\n\u0634\u0643\u0631\u0627 \u0639\u0644\u0649 \u0631\u0633\u0627\u0644\u062A\u0643\u0645");
        Check(code == 0, $"data font-from: exit {code}: {error}{output}");
        var report = JsonNode.Parse(File.ReadAllText(reportFile))!;
        Check(report["pages"]!.AsArray().Select(p => p!["page"]!.GetValue<int>()).SequenceEqual([1, 2, 3, 4]) && report["pages"]![1]!["file"]!.GetValue<string>() == "scan-1.jpg" && report["missing"]!.AsArray().Count == 0,
            $"the pages in their own order: {output}");
        Check(report["pages"]!.AsArray().Sum(p => p!["glyphs"]!.AsArray().Count) == written, $"{written} written: {output}");
        var face = FontFormats.Read(font).Single();
        Check(face.Family == "My Hand" && face.Glyph('a') != 0 && face.Glyph(0x628) != 0 && face.Glyph(0x64E) != 0 && face.GlyphCount >= written - 10, $"the font: {face.Family}, {face.GlyphCount} glyphs of {written} written");
        var alternate = TextShapers.Shape(face, "aa", new TextRun(0, 2, "Latn", false), ["+salt"]);
        Check(alternate.Length == 2 && alternate[0].Glyph != face.Glyph('a'), "the second copy of a letter is its alternate");
        Check(output.Contains("scan-1.jpg (page 2 of 4)", StringComparison.Ordinal) && output.Contains("My Hand:", StringComparison.Ordinal) && output.Contains(font, StringComparison.Ordinal), $"what is said: {output}");
        var drawn = ImageCodecs.Decode(proof);
        Check(drawn is { Width: > 1200, Channels: >= 3 } && drawn.Height > 1000 && Tinted(drawn) > 1000 && Directory.GetFiles(Path.Combine(HandFontFolder(), "pages"), "page-*.png").Length == 4, $"the proof, {drawn.Width} x {drawn.Height}, and the pages");

        // Read like any font.
        string text = Path.Combine(folder, "lines.txt"), fonts = Directory.CreateDirectory(Path.Combine(folder, "fonts")).FullName;
        File.Copy(font, Path.Combine(fonts, "my-hand.ttf"), overwrite: true);
        File.WriteAllText(text, "\u0634\u0643\u0631\u0627 \u0639\u0644\u0649 \u0631\u0633\u0627\u0644\u062A\u0643\u0645\n");
        (code, output, error) = RedactCli("data", "fonts", fonts, "--lines", text);
        Check(code == 0 && output.Contains("My Hand", StringComparison.Ordinal), $"data fonts: exit {code}: {error}{output}");
        File.WriteAllText(text, "Thank you for your letter of 12 May.\nThe report is attached.\n");
        (code, output, error) = RedactCli("data", "synth", text, "--fonts", fonts, "-o", Path.Combine(folder, "synth.jsonl"), "--limit", "1");
        Check(code == 0 && File.Exists(Path.Combine(folder, "synth.jsonl")), $"data synth: exit {code}: {error}{output}");
    }

    // How many pixels are clearly blue: the ink as it was written, beside the font's in black.
    private static int Tinted(ImageData image)
    {
        int count = 0, plane = image.Width * image.Height;
        for (int i = 0; i < plane; i++)
        {
            count += image.Pixels[2 * plane + i] - image.Pixels[i] > 0.4f ? 1 : 0;
        }

        return count;
    }

    // A seven-segment figure as pen strokes, each a list of places in shares of its box (x right, y down).
    private static IEnumerable<float[]> Strokes(int digit)
    {
        float[][] segments = [[0, 0, 1, 0], [1, 0, 1, 0.5f], [1, 0.5f, 1, 1], [0, 1, 1, 1], [0, 0.5f, 0, 1], [0, 0, 0, 0.5f], [0, 0.5f, 1, 0.5f]];
        int[] lit = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F];
        return segments.Where((_, i) => (lit[digit] >> i & 1) != 0);
    }

    private static void CliFontFromPdf(Device device)
    {
        CpuOnly(device);
        string folder = HandFontFolder();
        var sheet = SheetOf("latin-letters,latin-digits,punctuation");
        var labels = new[] { SubsetFace() };
        var (filled, cells, _) = FillPage(sheet, 0, labels, SubsetFace(), 200);
        var (width, height) = sheet.PageSize;

        int Made(string pdf, string name, params string[] more)
        {
            string report = Path.Combine(folder, name + ".json");
            var (code, output, error) = RedactCli(["data", "font-from", pdf, "--name", name, "-o", Path.Combine(folder, name + ".ttf"), "--report", report, "--pages", Path.Combine(folder, name), .. more]);
            Check(code == 0, $"{name}: exit {code}: {error}{output}");
            var glyphs = JsonNode.Parse(File.ReadAllText(report))!["pages"]![0]!["glyphs"]!.AsArray();
            return glyphs.Count;
        }

        // A scan in a PDF: a page of one image.
        string scanned = Path.Combine(folder, "scanned.pdf");
        using (var pdf = DocumentWriters.Create(scanned))
        {
            pdf.AddPage(width, height).Image(ImageTransformPipeline.Parse("rotate=-1.1,noise=4,seed=2").Apply(filled), new DocumentBox(0, 0, width, height), DocumentImageEncoding.Auto);
            pdf.Finish();
        }

        int found = Made(scanned, "from-scanned-pdf");
        Check(found == cells.Count, $"a scan in a PDF: {found} of {cells.Count}");

        // Written on a tablet over the sheet's own vector page: the glyphs as filled outlines.
        string vectors = Path.Combine(folder, "vectors.pdf");
        using (var pdf = DocumentWriters.Create(vectors))
        {
            var page = pdf.AddPage(width, height);
            sheet.Write(page, 0, labels);
            float points = 72f / 200;
            foreach (var cell in cells)
            {
                foreach (var (outline, scale, x, y) in cell.Parts)
                {
                    float[] at = outline.Points.ToArray();
                    for (int i = 0; i < at.Length; i += 2)
                    {
                        (at[i], at[i + 1]) = ((x + at[i] * scale) * points, (y - at[i + 1] * scale) * points);
                    }

                    page.Path(new DocumentPath(outline.Verbs.ToArray(), at) { FillColour = DocumentColour.Rgb(0.1f, 0.2f, 0.6f) });
                }
            }

            pdf.Finish();
        }

        found = Made(vectors, "from-vector-pdf");
        Check(found == cells.Count, $"a tablet's vector page: {found} of {cells.Count}");

        // Pen strokes kept as ink annotations over the page: digits as strokes.
        var digits = SheetOf("latin-digits");
        string inked = Path.Combine(folder, "inked.pdf");
        using (var pdf = DocumentWriters.Create(inked))
        {
            var page = pdf.AddPage(width, height);
            digits.Write(page, 0, labels);
            var layout = digits.Layout;
            for (int i = 0; i < 10; i++)
            {
                var (_, column, row) = digits.Place(i);
                var (cx, cy) = layout.CellCorner(column, row);
                var strokes = Strokes(i).Select(s =>
                {
                    var (x0, y0) = digits.ToPixels(cx + layout.CellWidth * (0.35f + 0.3f * s[0]), cy + layout.Baseline - layout.Ascender * layout.Size * (1 - s[1]), 72);
                    var (x1, y1) = digits.ToPixels(cx + layout.CellWidth * (0.35f + 0.3f * s[2]), cy + layout.Baseline - layout.Ascender * layout.Size * (1 - s[3]), 72);
                    return new DocumentPath([OutlineVerb.Move, OutlineVerb.Line], [x0, y0, x1, y1]);
                }).ToList();
                var (left, top) = digits.ToPixels(cx, cy, 72);
                page.AddAnnotation(new DocumentAnnotation("ink", 0, new DocumentBox(left, top, 60, 60)) { Ink = strokes, Colour = DocumentColour.Rgb(0, 0, 0.5f), BorderWidth = 1.6f });
            }

            pdf.Finish();
        }

        found = Made(inked, "from-ink-annotations", "--dpi", "250");
        Check(found == 10, $"ink annotations: {found} of 10");
    }

    private static void CliFontFromChoices(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateDirectory(Path.Combine(HandFontFolder(), "choices")).FullName;
        var sheet = SheetOf("latin-letters*3");
        var labels = new[] { SubsetFace() };
        var (one, _, _) = FillPage(sheet, 0, labels, SubsetFace(), 150, skip: i => i == 34, also: Crossed(34, 150));
        string page = Path.Combine(folder, "one.png"), again = Path.Combine(folder, "again.png"), font = Path.Combine(folder, "part.woff"), report = Path.Combine(folder, "part.json");
        ImageEncoders.Save(page, one);
        ImageEncoders.Save(again, ImageTransformPipeline.Parse("noise=3,seed=4").Apply(one));
        var (code, output, error) = RedactCli("data", "font-from", page, again, "--again", "alternates", "--name", "Part", "-o", font, "--leave-out", "ab", "--report", report);
        Check(code == 0 && output.Contains("page 2 of 2 not among the pages given", StringComparison.Ordinal) && output.Contains("page 1 was read 2 times", StringComparison.Ordinal), $"a page missing and one twice: exit {code}: {error}{output}");
        var face = FontFormats.Read(font).Single();
        Check(face.Glyph('a') == 0 && face.Glyph('b') == 0 && face.Glyph('c') != 0, "the characters left out by name");
        Check(output.Contains("--leave-out names it", StringComparison.Ordinal), $"said: {output}");
        (code, output, error) = RedactCli("data", "font-from", page, "--name", "Part", "-o", font, "--confidence", "0.9");
        Check(code == 0 && output.Contains("under --confidence 0.9", StringComparison.Ordinal), $"--confidence: exit {code}: {error}{output}");
    }

    private static void CliFontFromAgain(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateDirectory(Path.Combine(HandFontFolder(), "again")).FullName;
        string File(string name) => Path.Combine(folder, name);

        // Two pages; then the first again with three boxes written in (two letters, and one of the two boxes of a digit) in
        // another hand, a photo this time; then once more with one of the letters.
        var sheet = SheetOf("latin-digits*2,latin-letters,arabic-letters");
        IFontFace[] labels = [HandFace("arabic/amiri.ttf"), SubsetFace()];
        var second = FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();
        int Entry(string text, int copy) => sheet.Characters.Entries.Select((e, i) => (e, i)).First(e => e.e.Item.Text == text && e.e.Copy == copy).i;
        int[] three = [Entry("A", 0), Entry("g", 0), Entry("5", 1)];
        for (int page = 0; page < 2; page++)
        {
            ImageEncoders.Save(File($"page-{page + 1}.png"), FillPage(sheet, page, labels, SubsetFace(), 180, second: HandFace("arabic/amiri.ttf")).Page);
        }

        ImageEncoders.Save(File("some.png"), ImageTransformPipeline.Parse("perspective=0.02,seed=3,light=0.2,seed=2,noise=3,seed=5").Apply(OnTable(FillPage(sheet, 0, labels, second, 180, skip: i => !three.Contains(i)).Page, 3, 40)));
        ImageEncoders.Save(File("one.png"), FillPage(sheet, 0, labels, second, 180, skip: i => i != three[0], also: Crossed(three[0], 180)).Page);
        (JsonNode Report, IFontFace Face, string Output) Run(string name, params string[] pages)
        {
            string font = File(name + ".ttf"), report = File(name + ".json");
            var (code, output, error) = RedactCli([ "data", "font-from", .. pages.Select(File), "--name", "Again", "-o", font, "--report", report, "--proof", File(name + "-proof.png")]);
            Check(code == 0, $"{name}: exit {code}: {error}{output}");
            return (JsonNode.Parse(System.IO.File.ReadAllText(report))!, FontFormats.Read(font).Single(), output);
        }

        // How wide a letter is, a share of the em: the two fonts' differ.
        static double Wide(IFontFace face, char c)
        {
            var b = face.Outline(face.Glyph(c)).Bounds();
            return (b.MaxX - b.MinX) / face.Metrics.UnitsPerEm;
        }

        var (_, first, _) = Run("first", "page-1.png", "page-2.png");
        var (report, face, said) = Run("some", "page-1.png", "page-2.png", "some.png");
        var replaced = report["replaced"]!.AsArray().Select(r => (Text: r!["text"]!.GetValue<string>(), Of: Path.GetFileName(r["of"]!.GetValue<string>()), By: Path.GetFileName(r["by"]!.GetValue<string>()))).ToList();
        Check(replaced.OrderBy(r => r.Text, StringComparer.Ordinal).SequenceEqual([("5", "page-1.png", "some.png"), ("A", "page-1.png", "some.png"), ("g", "page-1.png", "some.png")]), $"replaced: {string.Join(", ", replaced)}");
        Check(said.Contains("replaced, written again in", StringComparison.Ordinal) && !said.Contains("alternates", StringComparison.Ordinal) && !said.Contains("no ink in its cell", StringComparison.Ordinal), $"said: {said}");
        Check(report["pages"]!.AsArray().Sum(p => p!["glyphs"]!.AsArray().Count) == sheet.Characters.Count && report["pages"]!.AsArray().All(p => p!["leftOut"]!.AsArray().Count == 0), "each box read once, none missing for being empty in the later file");
        Check(Math.Abs(Wide(face, 'A') - Wide(first, 'A')) > 0.03 && Math.Abs(Wide(face, 'g') - Wide(first, 'g')) > 0.02 && Math.Abs(Wide(face, 'B') - Wide(first, 'B')) < 0.01 && Math.Abs(Wide(face, 'h') - Wide(first, 'h')) < 0.01,
            string.Create(CultureInfo.InvariantCulture, $"A {Wide(first, 'A'):0.000} to {Wide(face, 'A'):0.000}, g {Wide(first, 'g'):0.000} to {Wide(face, 'g'):0.000}; B {Wide(first, 'B'):0.000} to {Wide(face, 'B'):0.000}, h {Wide(first, 'h'):0.000} to {Wide(face, 'h'):0.000}"));

        // The last file wins; given first, the full page replaces what was written before it.
        var (third, crossed, _) = Run("one", "page-1.png", "page-2.png", "some.png", "one.png");
        Check(third["replaced"]!.AsArray().Count == 4 && Math.Abs(Wide(crossed, 'A') - Wide(face, 'A')) > 0.03 && Math.Abs(Wide(crossed, 'g') - Wide(face, 'g')) < 0.005, $"the last file: {third["replaced"]!.ToJsonString()}, A {Wide(crossed, 'A'):0.000}");
        var (back, full, _) = Run("back", "some.png", "page-1.png", "page-2.png");
        Check(back["replaced"]!.AsArray().Count == 3 && Math.Abs(Wide(full, 'A') - Wide(first, 'A')) < 0.005, $"the full page last: {back["replaced"]!.ToJsonString()}");

        var (wrong, _, why) = RedactCli("data", "font-from", File("page-1.png"), "--again", "sometimes", "--name", "Again", "-o", File("no.ttf"));
        Check(wrong != 0 && why.Contains("replace", StringComparison.Ordinal), $"--again sometimes: exit {wrong}: {why}");
    }

    private static void CliFontFromWriting(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateDirectory(Path.Combine(HandFontFolder(), "writing")).FullName;
        string File(string name) => Path.Combine(folder, name);

        // Two pages of figures, and one file with the text of both.
        const string Scan = "rotate=0.7,noise=4,seed=3,jpeg=80";
        ImageEncoders.Save(File("figures-1.png"), ImageTransformPipeline.Parse(Scan).Apply(WritePage(SubsetFace(), ApartFigures[..3], 90, vary: 0.04f).Image));
        ImageEncoders.Save(File("figures-2.png"), ImageTransformPipeline.Parse(Scan).Apply(WritePage(SubsetFace(), ApartFigures[3..], 90, vary: 0.04f, seed: 2).Image));
        System.IO.File.WriteAllText(File("figures.txt"), string.Join('\n', ApartFigures[..3]) + "\n---\n" + string.Join('\n', ApartFigures[3..]) + "\n");
        var (code, output, error) = RedactCli("data", "font-from", File("figures-1.png"), File("figures-2.png"), "--source", "cells", "--text", File("figures.txt"), "--reference", FontData("extension/source-sans-3.ttf"), "--name", "Figures", "-o", File("figures.ttf"), "--report", File("figures.json"), "--proof", File("figures-proof.png"), "--proof-text", "14 256 807 93");
        Check(code == 0, $"figures: exit {code}: {error}{output}");
        var figures = FontFormats.Read(File("figures.ttf")).Single();
        Check("0123456789".All(c => figures.Glyph(c) != 0) && output.Contains("the writing agrees with the text", StringComparison.Ordinal), $"the figures' font: {output}");
        Check(JsonNode.Parse(System.IO.File.ReadAllText(File("figures.json")))!["pages"]!.AsArray().Count == 2, "a report of two pages");

        // A letter with its vowel marks, and the letters once by themselves.
        string[] lines = [.. GenericLetter, .. MarkedLines, .. ApartArabic[..3]];
        ImageEncoders.Save(File("letter.png"), ImageTransformPipeline.Parse(Scan).Apply(WritePage(HandFace("arabic/FS_Hand_Style.ttf"), lines, 110).Image));
        System.IO.File.WriteAllLines(File("letter.txt"), lines);
        System.IO.File.WriteAllLines(File("other.txt"), OtherWords);
        string amiri = FontData("arabic/amiri.ttf");

        // "The mail's timetable", with its vowel marks: of letters the page has by themselves.
        const string Timetable = "\u062C\u064E\u062F\u0652\u0648\u064E\u0644\u064F \u0627\u0644\u0652\u0628\u064E\u0631\u0650\u064A\u062F\u0650";
        (code, output, error) = RedactCli("data", "font-from", File("letter.png"), "--source", "words", "--text", File("letter.txt"), "--reference", amiri, "--name", "Letter Hand", "-o", File("letter.ttf"), "--report", File("letter.json"), "--proof", File("letter-proof.png"), "--proof-text", GenericLetter[0] + "\n" + Timetable);
        Check(code == 0, $"words: exit {code}: {error}{output}");
        System.IO.File.WriteAllText(File("letter-said.txt"), output);
        var hand = FontFormats.Read(File("letter.ttf")).Single();

        // Every one but the letter whose ink is doubted each time it is written, though two more are not seen whole by
        // themselves (one is written without its inner stroke, one is in doubt): a joined form of each stands in, and the
        // command says so.
        int letters = GenericLetter[0].Where(c => c != ' ').Distinct().Count(c => hand.Glyph(c) != 0);
        Check(letters >= GenericLetter[0].Where(c => c != ' ').Distinct().Count() - 1 && hand.Glyph(0x64E) != 0 && hand.Glyph(0x650) != 0, $"the words' font has {letters} letters of its first line: {output}");
        Check(MarksPlaced("the words' font", hand, Timetable) >= 7, "the marks of a line");
        var made = JsonNode.Parse(System.IO.File.ReadAllText(File("letter.json")))!["font"]!;
        Check(output.Contains("shown by another form of the letter", StringComparison.Ordinal) && made["standIns"]!.AsArray().Count > 0, $"what stands in is said: {output}");
        string[] gone = ["has no plain glyph", "no plain glyph its forms are substituted from", "has no fina form"];
        Check(!gone.Any(g => output.Contains(g, StringComparison.Ordinal)), $"nothing is left out for want of a plain or a joined form: {output}");

        // Another page's text: nothing agrees, no font is written, and the command says why.
        (code, output, error) = RedactCli("data", "font-from", File("letter.png"), "--source", "words", "--text", File("other.txt"), "--reference", amiri, "--name", "Other", "-o", File("other.ttf"));
        Check(code != 0 && (error + output).Contains("is it this page's text?", StringComparison.Ordinal) && !System.IO.File.Exists(File("other.ttf")), $"another page's text: exit {code}: {error}{output}");
        void Refused(string[] args, params string[] says)
        {
            var (exit, told, wrong) = RedactCli(["data", "font-from", .. args, "--name", "X", "-o", File("x.ttf")]);
            Check(exit == 2 && says.All(s => wrong.Contains(s, StringComparison.Ordinal)), $"{string.Join(' ', args)}: exit {exit}: {wrong}{told}");
        }

        Refused([File("letter.png"), "--source", "words", "--text", File("letter.txt")], "reference");
        Refused([File("letter.png"), "--source", "words", "--reference", amiri], "--text");
        Refused([File("letter.png"), "--reference", amiri], "compares the ink with a font", "sheet");
        Refused([File("letter.png"), "--source", "cells", "--text", File("letter.txt"), "--reference", File("none.ttf")], "none.ttf");
        Refused([File("figures-1.png"), File("figures-2.png"), "--source", "cells", "--text", File("letter.txt")], "text");
    }

    private static void CliHandFontUsage(Device device)
    {
        CpuOnly(device);
        string folder = Directory.CreateDirectory(Path.Combine(HandFontFolder(), "usage")).FullName, png = Path.Combine(folder, "x.png"), blank = Path.Combine(folder, "blank.png");
        ImageEncoders.Save(blank, new ImageData(Enumerable.Repeat(1f, 200 * 300).ToArray(), 1, 300, 200));
        string fonts = FontData("dejavu-sans-subset.ttf");
        void Refused(string[] args, params string[] says)
        {
            var (code, output, error) = RedactCli(args);
            Check(code == 2 && says.All(s => error.Contains(s, StringComparison.Ordinal)), $"{string.Join(' ', args)}: exit {code}: {error}{output}");
        }

        Refused(["data", "font-sheet", "-c", "latin-digits", "--fonts", fonts], "--out");
        Refused(["data", "font-sheet", "-o", png, "--fonts", fonts], "Name the characters", "latin-digits");
        Refused(["data", "font-sheet", "-o", png, "-c", "latin-digits"], "--fonts", ".ttf");
        Refused(["data", "font-sheet", "-o", png, "-c", "latin-digit", "--fonts", fonts], "'latin-digit' is not registered", "latin-digits");
        Refused(["data", "font-sheet", "-o", png, "-c", "latin-digits", "--fonts", fonts, "--sheet", "colour=red"], "'colour'", "guides");
        Refused(["data", "font-sheet", "-o", Path.Combine(folder, "x.docx"), "-c", "latin-digits", "--fonts", fonts], ".pdf", ".png");
        Refused(["data", "font-from", blank, "-o", "x.ttf"], "--name");
        Refused(["data", "font-from", blank, "--name", "X"], "--out");
        Refused(["data", "font-from", "--name", "X", "-o", "x.ttf"], "written pages");
        Refused(["data", "font-from", blank, "--name", "X", "-o", Path.Combine(folder, "x.pfb")], ".pfb", ".ttf");
        Refused(["data", "font-from", blank, "--name", "X", "-o", "x.ttf", "--source", "dream"], "'dream' is not registered", "sheet");
        Refused(["data", "font-from", blank, "--name", "X", "-o", "x.ttf", "--source-options", "colour=red"], "'colour'", "speck");
        Refused(["data", "font-from", blank, "--name", "X", "-o", "x.ttf", "--maker-options", "colour=red"], "colour");
        Refused(["data", "font-from", fonts, "--name", "X", "-o", "x.ttf"], "neither an image nor a document");
        Refused(["data", "font-from", Path.Combine(folder, "none.png"), "--name", "X", "-o", "x.ttf"], "is not there");
        Refused(["data", "font-from", blank, "--name", "X", "-o", Path.Combine(folder, "x.ttf")], "No glyph was found", "no corner mark");
        Check(!File.Exists(Path.Combine(folder, "x.ttf")), "no font is written of a page that is no sheet");
    }
}
