// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using Idrak.Imaging;

// Where a face for text whose font is not there is looked for, and in what order: the document's own other fonts, only for
// the characters that are certain, then the folder given, then the machine's; each turned off, reordered or replaced by the
// options, and nothing looked for when every font is embedded. Every PDF is made here, from the repository's fonts.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentFontSourcesGroup =
    [
        ("documents font sources: text whose font is not embedded is drawn with the same font embedded on other pages, from as many subsets as hold its letters, pixel for pixel as if it were embedded; a letter in none of them comes from the folder, or is left out and counted; the issue says where each face is from", FontSourcesDocument),
        ("documents font sources: a character of the document's own font is taken only when it is certain: as wide as the document says, not another glyph by the program's own map, drawing something; never a digit no map names, a letter that joins, a mark, or a character of two widths; nor from a font of another style or name", FontSourcesCertain),
        ("documents font sources: a page whose fonts are all embedded never looks at the document's other fonts, one that misses a font looks once a document, and a page drawn after its document is closed is drawn with what is left, saying so", FontSourcesCost),
        ("documents font sources: the order is the options': reversed, shortened, turned off, with an app's own place in it or in the library's place; a name that is not registered is passed over and said once", FontSourcesOrder),
    ];

    // A PDF of the sample font, as wide everywhere as its program says: page 1 shows `show` in it with no program, and page
    // k + 2 shows subset k's letters in a subset of it with no character map, its characters in /ToUnicode.
    private static byte[] FontElsewherePdf(string show, params string[] subsets)
    {
        var face = SubsetFace();
        byte[] whole = File.ReadAllBytes(FontData("dejavu-sans-subset.ttf"));
        int upem = face.Metrics.UnitsPerEm;
        string Width(int glyph) => MathF.Round(face.Advance(glyph) * 1000f / upem).ToString(CultureInfo.InvariantCulture);
        string kids = string.Join(' ', Enumerable.Range(0, subsets.Length + 1).Select(k => $"{Page(k)} 0 R"));
        static int Page(int k) => k == 0 ? 3 : 7 + 7 * (k - 1);
        var objects = new List<string>
        {
            "<< /Type /Catalog /Pages 2 0 R >>",
            $"<< /Type /Pages /Kids [{kids}] /Count {subsets.Length + 1} /MediaBox [0 0 240 50] >>",
            "<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            PdfHandMadeStream("", Encoding.ASCII.GetBytes($"BT /F1 24 Tf 10 15 Td ({show}) Tj ET")),
            $"<< /Type /Font /Subtype /TrueType /BaseFont /Sample-Regular /FirstChar 32 /LastChar 126 /Widths [{string.Join(' ', Enumerable.Range(32, 95).Select(c => face.Glyph(c) is > 0 and var g ? Width(g) : "600"))}] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>",
            "<< /Type /FontDescriptor /FontName /Sample-Regular /Flags 32 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 >>",
        };
        for (int k = 0; k < subsets.Length; k++)
        {
            int at = Page(k + 1);
            var letters = subsets[k].Distinct().ToList();
            var kept = letters.Select(c => face.Glyph(c)).ToHashSet();
            byte[] program = FontWithGlyphs(whole, face, kept);
            string map = $"/CIDInit /ProcSet findresource begin 12 dict begin begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange {letters.Count} beginbfchar "
                         + string.Join(' ', letters.Select(c => $"<{face.Glyph(c):X4}> <{(int)c:X4}>")) + " endbfchar endcmap end end";
            string name = $"{new string((char)('A' + k), 6)}+Sample-Regular";
            objects.AddRange([
                $"<< /Type /Page /Parent 2 0 R /Contents {at + 1} 0 R /Resources << /Font << /F1 {at + 2} 0 R >> >> >>",
                PdfHandMadeStream("", Encoding.ASCII.GetBytes($"BT /F1 24 Tf 10 15 Td {FontGlyphIds(face, subsets[k])} ET")),
                $"<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H /DescendantFonts [{at + 3} 0 R] /ToUnicode {at + 6} 0 R >>",
                $"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 "
                + $"/W [{string.Join(' ', kept.Order().Select(g => $"{g} [{Width(g)}]"))}] /FontDescriptor {at + 4} 0 R >>",
                $"<< /Type /FontDescriptor /FontName /{name} /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 /FontFile2 {at + 5} 0 R >>",
                FontStream(program),
                PdfHandMadeStream("", Encoding.ASCII.GetBytes(map)),
            ]);
        }

        return PdfHandMadeFile(objects);
    }

    // The sample font with no character map or names and only `kept`'s outlines, as a subset is: every other glyph is empty.
    private static byte[] FontWithGlyphs(byte[] whole, IFontFace face, HashSet<int> kept)
    {
        bool two = BinaryPrimitives.ReadInt16BigEndian(face.Table("head").Span[50..]) == 0;
        var loca = face.Table("loca").Span;
        var glyf = face.Table("glyf").Span;
        var places = new byte[4 * (face.GlyphCount + 1)];
        var outlines = new List<byte>();
        for (int g = 0; g <= face.GlyphCount; g++)
        {
            BinaryPrimitives.WriteInt32BigEndian(places.AsSpan(4 * g), outlines.Count);
            if (g < face.GlyphCount && kept.Contains(g))
            {
                int from = At(loca, g, two), to = At(loca, g + 1, two);
                outlines.AddRange(glyf[from..to]);
                outlines.AddRange(new byte[(4 - (to - from) % 4) % 4]);
            }
        }

        return FontRebuilt(whole, (tag, bytes) =>
        {
            if (tag == "head")
            {
                BinaryPrimitives.WriteInt16BigEndian(bytes.AsSpan(50), 1);
            }

            return tag switch { "loca" => places, "glyf" => outlines.ToArray(), "cmap" or "name" or "post" or "GSUB" or "GPOS" or "GDEF" or "kern" => null, _ => bytes };
        });

        static int At(ReadOnlySpan<byte> loca, int glyph, bool two) => two ? 2 * BinaryPrimitives.ReadUInt16BigEndian(loca[(2 * glyph)..])
            : BinaryPrimitives.ReadInt32BigEndian(loca[(4 * glyph)..]);
    }

    private static DocumentDrawOptions SourceOptions => new() { PixelsPerPoint = 2f, Colour = DocumentDrawColour.Grey, Fonts = null, MachineFonts = false, FontSources = DocumentFontSources.Order };

    private static void FontSourcesDocument(Device device)
    {
        CpuOnly(device);
        const string Text = "Report Notes";
        var failures = new List<string>();

        // Drawn as the same text with its font embedded: one subset with every letter, or two that share them.
        using (var whole = DocumentFormats.Open(FontElsewherePdf(Text, Text).AsMemory(), "one-subset.pdf"))
        using (var parts = DocumentFormats.Open(FontElsewherePdf(Text, "Repot", "Notes r").AsMemory(), "two-subsets.pdf"))
        {
            var expected = whole.DrawPage(1, SourceOptions);
            byte[] ink = PdfInterleaved(expected.Image);
            if (expected.Issues.Count != 0 || ink.Count(v => v < 128) < 300)
            {
                failures.Add($"the embedded page is not what the case is about: {ink.Count(v => v < 128)} dark pixels; {FontIssues(expected.Issues)}");
            }

            foreach (var (what, document) in new[] { ("one subset", whole), ("two subsets", parts) })
            {
                var drawn = document.DrawPage(0, SourceOptions);
                byte[] pixels = PdfInterleaved(drawn.Image);
                int off = pixels.Zip(ink).Count(p => p.First != p.Second);
                if (off != 0 || drawn.Issues.Count != 1 || drawn.Issues[0].Kind != DocumentIssue.SubstitutedFont || !drawn.Issues[0].Detail.Contains("the document's other fonts", StringComparison.Ordinal))
                {
                    failures.Add($"{what}: {off} pixels differ from the embedded font's; {FontIssues(drawn.Issues)}");
                }
            }
        }

        // A letter no subset has: left out and counted, or from the folder, the others still the document's.
        using (var some = DocumentFormats.Open(FontElsewherePdf(Text, "Reports").AsMemory(), "some-letters.pdf"))
        {
            var alone = some.DrawPage(0, SourceOptions).Issues;
            if (alone.Count != 2 || alone.SingleOrDefault(i => i.Kind == DocumentIssue.MissingFont) is not { Count: 1 } left || !left.Detail.Contains("U+004E", StringComparison.Ordinal) || left.Detail.Contains("U+0052", StringComparison.Ordinal))
            {
                failures.Add($"a letter in no subset, nowhere else to look: {FontIssues(alone)}");
            }

            string folder = FontFolder();
            var both = some.DrawPage(0, SourceOptions with { Fonts = folder }).Issues;
            if (both.Count != 1 || both[0].Kind != DocumentIssue.SubstitutedFont || !both[0].Detail.Contains("(from the document's other fonts)", StringComparison.Ordinal) || !both[0].Detail.Contains($"(from {folder})", StringComparison.Ordinal))
            {
                failures.Add($"and with a folder: {FontIssues(both)}");
            }
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void FontSourcesCertain(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        var source = DocumentFontSources.Get(DocumentFontSources.Document);
        float Ems(IFontFace face, int glyph) => face.Advance(glyph) / (float)face.Metrics.UnitsPerEm;
        DocumentFontGlyph Known(char c, int glyph, float width) => new(glyph, c.ToString(), width);
        DocumentFont Missing(string name, params DocumentFontGlyph[] glyphs) => new(name, null, () => glyphs);
        DocumentFont Embedded(string name, IFontFace face, params DocumentFontGlyph[] glyphs) => new(name, () => (face, null), () => glyphs) { Embedded = true };
        string Given(DocumentFont font, string text, params DocumentFont[] all)
        {
            var found = source.Find(new DocumentFontRequest(font, text, SourceOptions) { DocumentFonts = () => [font, .. all] });
            return found is null ? "" : string.Concat(text.Where(c => found.Face.Glyph(c) > 0));
        }

        DocumentFontGlyph[] Own(IFontFace face, string text) => [.. text.Select(c => Known(c, face.Glyph(c), Ems(face, face.Glyph(c))))];
        const string Letters = "Report26";
        var glyphs = Own(sample, Letters);
        var unmapped = new FaceWithNoMap(sample);
        int e = sample.Glyph('e'), r = sample.Glyph('R');
        var failures = new List<string>();
        void Expect(string what, string found, string expected)
        {
            if (found != expected)
            {
                failures.Add($"{what}: \"{found}\", expected \"{expected}\"");
            }
        }

        Expect("the same font, its program's map naming every character", Given(Missing("Sample", glyphs), Letters, Embedded("ABCDEF+Sample", sample, glyphs)), Letters);
        Expect("a program with no map: the letters, whose widths all agree, not the digits", Given(Missing("Sample", glyphs), Letters, Embedded("ABCDEF+Sample", unmapped, glyphs)), "Report");
        Expect("a program with no map and other widths", Given(Missing("Sample", [.. glyphs.Select((g, i) => i % 2 == 0 ? g with { Advance = g.Advance + 0.05f } : g)]), Letters, Embedded("ABCDEF+Sample", unmapped, glyphs)), "");
        Expect("one letter of another width", Given(Missing("Sample", [glyphs[0] with { Advance = glyphs[0].Advance + 0.05f }, .. glyphs[1..]]), Letters, Embedded("ABCDEF+Sample", sample, glyphs)), Letters[1..]);
        Expect("a character the document names as another's glyph", Given(Missing("Sample", Known('R', 1, Ems(sample, e))), "R", Embedded("ABCDEF+Sample", sample, Known('R', e, Ems(sample, e)))), "");
        Expect("a character of two widths", Given(Missing("Sample", Known('R', 1, Ems(sample, r)), Known('R', 2, Ems(sample, r) + 0.1f)), "R", Embedded("ABCDEF+Sample", sample, glyphs)), "");
        Expect("a character the document gives no width", Given(Missing("Sample"), Letters, Embedded("ABCDEF+Sample", sample, glyphs)), "");
        Expect("a glyph that draws nothing", Given(Missing("Sample", [.. glyphs, Known('x', 99, Ems(sample, sample.Glyph(' ')))]), "x", Embedded("ABCDEF+Sample", unmapped, [.. glyphs, Known('x', sample.Glyph(' '), Ems(sample, sample.Glyph(' ')))])), "");
        Expect("another style", Given(Missing("Sample-Bold", glyphs), Letters, Embedded("ABCDEF+Sample-Regular", sample, glyphs)), "");
        Expect("another font", Given(Missing("Sample", glyphs), Letters, Embedded("ABCDEF+Specimen", sample, glyphs)), "");
        Expect("the same family and style, named otherwise", Given(Missing("Sample-Regular", glyphs), Letters, Embedded("ABCDEF+SampleMT", sample, glyphs)), Letters);
        Expect("asked with no characters", Given(Missing("Sample", glyphs), "", Embedded("ABCDEF+Sample", sample, glyphs)), "");

        // Letters that join and marks take their shape from their place; a joined form stored as its own character does not.
        var amiri = FontFormats.Read(FontData("arabic/amiri.ttf")).Single();
        const string Joins = "\u0628\u0646\u064E\u060C";                        // beh, noon, a vowel mark, the comma
        Expect("letters that join, a mark and a comma", Given(Missing("Amiri", Own(amiri, Joins)), Joins, Embedded("ABCDEF+Amiri", amiri, Own(amiri, Joins))), "\u060C");
        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    // A face whose program says nothing of its characters, as a subset's often does.
    private sealed class FaceWithNoMap(IFontFace face) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => 0;

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    private static void FontSourcesCost(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        int asked = 0;
        DocumentFontGlyph[] glyphs = [.. "Report".Select((c, i) => new DocumentFontGlyph(i + 1, c.ToString(), 0.6f))];
        var missing = new DocumentFont("Sample", null, () => glyphs);
        Func<IReadOnlyList<DocumentFont>> fonts = () =>
        {
            Interlocked.Increment(ref asked);
            return [missing];
        };
        var there = FontRun("Report", missing, 10f, 30f, 20f, 0.6f);
        var embedded = new DocumentTextRun("Report", there.Box, 20f)
        {
            Font = "ABCDEF+Sample", FontInfo = new DocumentFont("ABCDEF+Sample", () => (sample, null)) { Embedded = true }, Face = sample, Baseline = 30f,
            Glyphs = "Report".Select((c, i) => new DocumentGlyph(sample.Glyph(c), 10f + 12f * i, 30f, 12f)).ToArray(),
        };
        var whole = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [embedded, embedded], DocumentFonts = fonts }, SourceOptions);
        Check(asked == 0 && whole.Issues.Count == 0, $"every font embedded: the document's fonts asked for {asked} times; {FontIssues(whole.Issues)}");
        for (int i = 0; i < 3; i++)
        {
            _ = DocumentPageDrawers.Draw(new DocumentPage(i, 200f, 40f) { Runs = [there, there], DocumentFonts = fonts }, SourceOptions);
        }

        Check(asked == 1, $"a font missing on three pages: the document's fonts asked for {asked} times, once expected");
        _ = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [FontRun("Report", new DocumentFont("Other"), 10f, 30f, 20f, 0.6f)], DocumentFonts = fonts }, SourceOptions with { FontSources = "folders" });
        Check(asked == 1, "the step left out of the order still looks at the document's fonts");

        // Read, closed, then drawn: the letters are left out and the reason is given.
        DocumentPage page;
        using (var document = DocumentFormats.Open(FontElsewherePdf("Report", "Report").AsMemory(), "closed.pdf"))
        {
            page = document.ReadPage(0, DocumentPageDrawers.PartsFor(SourceOptions));
        }

        var closed = DocumentPageDrawers.Draw(page, SourceOptions).Issues;
        Check(closed.Count(i => i.Kind == DocumentIssue.NotSupported && i.Detail.Contains("the document's other fonts", StringComparison.Ordinal)) == 1 && closed.Any(i => i.Kind == DocumentIssue.MissingFont),
            $"a page of a closed document: {FontIssues(closed)}");
    }

    // A place of an app's: one face for every font, with only `letters`.
    private sealed class OnePlace(string name, IFontFace face, string letters) : IDocumentFontSource
    {
        public int Asked;

        public string Name => name;

        public string Summary => "one face, some letters";

        public string? Place(DocumentDrawOptions options) => $"the place {name}";

        public DocumentStandIn? Find(DocumentFontRequest request)
        {
            Interlocked.Increment(ref Asked);
            return request.Text.Any(letters.Contains) ? new DocumentStandIn(new SomeLetters(face, letters), false) : null;
        }
    }

    private sealed class SomeLetters(IFontFace face, string letters) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => codePoint < 0x10000 && letters.Contains((char)codePoint) ? face.Glyph(codePoint) : 0;

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    private static void FontSourcesOrder(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        using var document = DocumentFormats.Open(FontElsewherePdf("Report", "Report").AsMemory(), "order.pdf");
        var failures = new List<string>();
        string Drawn(string sources, string? fonts = null) => FontIssues(document.DrawPage(0, SourceOptions with { FontSources = sources, Fonts = fonts }).Issues);
        void Expect(string what, string issues, string[] has, params string[] lacks)
        {
            if (!has.All(t => issues.Contains(t, StringComparison.Ordinal)) || lacks.Any(t => issues.Contains(t, StringComparison.Ordinal)))
            {
                failures.Add($"{what}: {issues}");
            }
        }

        const string Own = "(from the document's other fonts)";
        string given = $"(from {folder})";
        Expect("the order as it is", Drawn(DocumentFontSources.Order, folder), [Own], given);
        Expect("the folder first", Drawn("folders, document", folder), [given], Own);
        Expect("without the document", Drawn("Folders", folder), [given], Own);
        Expect("nowhere", Drawn("none", folder), [DocumentIssue.MissingFont, "nowhere", DocumentDrawOptions.FontSourcesVariable], given, Own);
        Expect("the machine's asked for, but not allowed", Drawn("machine"), [DocumentIssue.MissingFont, DocumentDrawOptions.MachineFontsVariable], DocumentIssue.SubstitutedFont);
        string unknown = Drawn("elsewhere, document");
        Expect("a place that is not registered", unknown, [Own, "\"elsewhere\"", "folders"]);
        Check(unknown.Split("\"elsewhere\"").Length == 2, $"said once: {unknown}");

        var place = new OnePlace("app-letters", mono, "Rep");
        DocumentFontSources.Register(place);
        try
        {
            Expect("an app's place first, its letters alone, the rest the next one's", Drawn("app-letters, document"), ["the place app-letters", Own], DocumentIssue.MissingFont);
            Expect("an app's place after one with every letter", Drawn("document, app-letters"), [Own], "app-letters");
            Check(place.Asked > 0 && DocumentFontSources.Origin("app-letters") is { } origin && origin != Overrides.Library && DocumentFontSources.Names.Contains("app-letters"), $"registered by the app, asked {place.Asked} times");
            DocumentFontSources.Register(new OnePlace(DocumentFontSources.Document, mono, "Report"));
            Expect("an app's in the library's place", Drawn(DocumentFontSources.Order), ["JetBrains Mono", "the place document"], Own);
        }
        finally
        {
            DocumentFontSources.Unregister("app-letters");
            DocumentFontSources.Unregister(DocumentFontSources.Document);
        }

        Expect("the library's again", Drawn(DocumentFontSources.Order), [Own]);
        Check(DocumentFontSources.Listed(" Document ,folders,, document").SequenceEqual(["Document", "folders"]) && DocumentFontSources.Listed("none").Count == 0 && DocumentFontSources.Listed("").Count == 0, "the names an order lists");
        Check(failures.Count == 0, string.Join("\n      ", failures));
    }
}
