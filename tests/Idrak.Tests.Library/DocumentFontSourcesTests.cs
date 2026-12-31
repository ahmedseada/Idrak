// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using Idrak.Imaging;
using Idrak.Imaging.Completion;

// Where a face for text whose font is not there is looked for, and in what order: the document's own other fonts, only for
// the characters that are certain, then that font completed, then the folder given, then the machine's; each turned off,
// reordered or replaced by the options, and nothing looked for when every font is embedded. Every PDF is made here, from
// the repository's fonts.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentFontSourcesGroup =
    [
        ("documents font sources: text whose font is not embedded is drawn with the same font embedded on other pages, from as many subsets as hold its letters, pixel for pixel as if it were embedded; a letter in none of them comes from the folder, or is left out and counted; the issue says where each face is from", FontSourcesDocument),
        ("documents font sources: a character of the document's own font is taken only when it is certain: as wide as the document says, not another glyph by the program's own map, drawing something; never a digit no map names, a letter that joins, a mark, or a character of two widths; nor from a font of another style or name", FontSourcesCertain),
        ("documents font sources: a letter the document's own font lacks is made to look like it, in memory, and counted as made, by name; the page is drawn the same whichever was drawn before it; a completer or a way of making turned off, or not registered, leaves the letter to the next place, said once", FontSourcesCompleted),
        ("documents font sources: a font is completed only with what is certain: a glyph the font may not mean is made anew, never given; no letter that joins; the pen is the font's own, read from its other letters too; a font whose licence forbids changes is used as it is, and the reason and the folder's letters follow", FontSourcesLook),
        ("documents font sources: a letter made for a font is as wide as the document says it is, its strokes as thick as the font's: one that is all stroke stands in the middle of its place, a wider one is stretched as far as the options allow; a sign keeps its shape", FontSourcesFitted),
        ("documents font sources: the font itself is looked for in every place first, then one like it: its family in the document, the folder's, any other of the document's, each saying why it was chosen; the order without them leaves the text out", FontSourcesLike),
        ("documents font sources: whichever font stands in is completed with the characters the page needs and it lacks, so a word is of one font without a gap: one of its family, any other, though it has none of them, a folder's; a real letter of the next font comes first where the order says so; off leaves the letter to the next place; text that lacks nothing asks no completer", FontSourcesOneFace),
        ("documents font sources: letters that join, which no font has, are made and joined as a last resort; a font that has them comes first", FontSourcesJoining),
        ("documents font sources: a character no place has a font for is drawn last of all in plain letters of Idrak's own, counted and each named as made without a font to match: as heavy as the font's name or the document says, leaning where it does, each in its own place; never where another font has it; not when completion or the place is off; a font that may not be changed keeps its letters and says why; a glyph without a character is left out", FontSourcesPlain),
        ("documents font sources: plain letters that join are joined over places wider than they are, stored as letters or as their joined forms, in one font or two, a mark over its letter", FontSourcesPlainJoined),
        ("documents font sources: a stand-in's letters that join are joined over places wider than they are by the font's own stroke, shaped or stored as joined forms; in places as wide as the letters, or for letters that do not join, nothing is added or moved", FontSourcesJoinedPlaces),
        ("documents font sources: a font whose codes are not the letters they say, by its program and its document alike, stands in for no letter and is not completed; the font itself, with the same codes, still does", FontSourcesOtherCodes),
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

    // The order without letters of Idrak's own, and what an issue says of those.
    private const string WithoutPlain = "document, completed, folders, machine, completed-like, document-family, folders-like, document-like, machine-like",
        FromPlain = "(from Idrak's own plain letters: drawn from strokes, with no font to match)";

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
            const string Found = "document, folders, folders-like";
            var alone = some.DrawPage(0, SourceOptions with { FontSources = Found }).Issues;
            if (alone.Count != 2 || alone.SingleOrDefault(i => i.Kind == DocumentIssue.MissingFont) is not { Count: 1 } left || !left.Detail.Contains("U+004E", StringComparison.Ordinal) || left.Detail.Contains("U+0052", StringComparison.Ordinal))
            {
                failures.Add($"a letter in no subset, nowhere else to look: {FontIssues(alone)}");
            }

            string folder = FontFolder();
            var both = some.DrawPage(0, SourceOptions with { FontSources = Found, Fonts = folder }).Issues;
            if (both.Count != 1 || both[0].Kind != DocumentIssue.SubstitutedFont || !both[0].Detail.Contains(FromDocument, StringComparison.Ordinal) || !both[0].Detail.Contains($"(from {folder}: the most like it)", StringComparison.Ordinal))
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

    private const string FromDocument = "(from the document's other fonts: the same font)", FromCompleted = "(from the document's other fonts: the same font, completed)";

    private static void FontSourcesCompleted(Device device)
    {
        CpuOnly(device);
        const string Text = "Report Notes";
        byte[] file = FontElsewherePdf(Text, "Reports");                       // every letter but N
        var failures = new List<string>();
        using var document = DocumentFormats.Open(file.AsMemory(), "completed.pdf");
        using var embedded = DocumentFormats.Open(FontElsewherePdf(Text, Text).AsMemory(), "embedded.pdf");
        string folder = FontFolder();

        // The whole text is drawn, the letter made beside the font's own, with nothing left to the folder.
        var drawn = document.DrawPage(0, SourceOptions with { Fonts = folder });
        string detail = FontIssues(drawn.Issues);
        if (drawn.Issues.Count != 1 || drawn.Issues[0].Kind != DocumentIssue.SubstitutedFont || !detail.Contains(FromDocument, StringComparison.Ordinal) || !detail.Contains(FromCompleted, StringComparison.Ordinal)
            || !detail.Contains("1 of its characters was made to look like it, not found: U+004E", StringComparison.Ordinal) || detail.Contains(folder, StringComparison.Ordinal))
        {
            failures.Add($"a letter made: {detail}");
        }

        // The rest of the page is the embedded font's, and the made letter stands where the font's own would.
        byte[] pixels = PdfInterleaved(drawn.Image), expected = PdfInterleaved(embedded.DrawPage(1, SourceOptions).Image);
        int width = drawn.Image.Width, height = drawn.Image.Height, mine = 0, theirs = 0, elsewhere = 0;
        var sample = SubsetFace();
        float from = 10f + "Report ".Sum(c => MathF.Round(sample.Advance(sample.Glyph(c)) * 1000f / sample.Metrics.UnitsPerEm)) * 24f / 1000f;
        float to = from + MathF.Round(sample.Advance(sample.Glyph('N')) * 1000f / sample.Metrics.UnitsPerEm) * 24f / 1000f;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int at = y * width + x;
                if (x >= (int)(2 * from) && x <= (int)MathF.Ceiling(2 * to))
                {
                    mine += pixels[at] < 128 ? 1 : 0;
                    theirs += expected[at] < 128 ? 1 : 0;
                }
                else
                {
                    elsewhere += pixels[at] != expected[at] ? 1 : 0;
                }
            }
        }

        if (elsewhere != 0 || theirs < 40 || mine < theirs * 0.7 || mine > theirs * 1.4)
        {
            failures.Add($"the made N has {mine} dark pixels, the font's own {theirs}; {elsewhere} pixels differ elsewhere");
        }

        // The same whichever page came before, in another opening of the document, and on one thread.
        using (var again = DocumentFormats.Open(file.AsMemory(), "again.pdf"))
        {
            _ = again.DrawPage(1, SourceOptions);
            _ = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [FontRun("5?@", again.ReadPage(0, DocumentPageDrawers.PartsFor(SourceOptions)).Runs[0].FontInfo!, 10f, 30f, 20f, 0.6f)], DocumentFonts = () => again.ReadFonts() }, SourceOptions);
            Check(PdfInterleaved(again.DrawPage(0, SourceOptions with { FontCompletion = "threads=1" }).Image).AsSpan().SequenceEqual(pixels), "drawn otherwise on one thread");
            Check(PdfInterleaved(again.DrawPage(0, SourceOptions).Image).AsSpan().SequenceEqual(pixels), "drawn otherwise after other characters were asked for");
        }

        void Expect(string what, DocumentDrawOptions options, int count, string[] has, params string[] lacks)
        {
            var issues = document.DrawPage(0, options).Issues;
            string said = FontIssues(issues);
            if (issues.Count != count || !has.All(t => said.Contains(t, StringComparison.Ordinal)) || lacks.Any(t => said.Contains(t, StringComparison.Ordinal)))
            {
                failures.Add($"{what}: {said}");
            }
        }

        string given = $"(from {folder}: the most like it)";
        Expect("the ways of making turned off, nowhere else to look", SourceOptions with { FontCompletion = "found=off,composed=off,drawn=off" }, 2, [DocumentIssue.MissingFont, "U+004E"], FromCompleted, "made to look");
        Expect("the ways of making turned off, with a folder", SourceOptions with { FontCompletion = "found=off,composed=off,drawn=off", Fonts = folder }, 1, [FromDocument, given], FromCompleted);
        Expect("the folder before it", SourceOptions with { FontSources = "document, folders-like, completed", Fonts = folder }, 1, [FromDocument, given], FromCompleted, "made to look");
        Expect("a completer that is not registered", SourceOptions with { FontCompleter = "none-such", Fonts = folder }, 2, [DocumentIssue.NotSupported, "none-such", FontCompleters.Matched, given], FromCompleted);
        ThrowsNaming<ArgumentException>(() => document.DrawPage(0, SourceOptions with { FontCompletion = "no-such-key=1" }), "a key the completer does not take", "no-such-key");
        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void FontSourcesLook(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        var amiri = FontFormats.Read(FontData("arabic/amiri.ttf")).Single();
        var source = DocumentFontSources.Get(DocumentFontSources.Completed);
        float Ems(IFontFace face, int glyph) => face.Advance(glyph) / (float)face.Metrics.UnitsPerEm;
        DocumentFontGlyph[] Own(IFontFace face, string text) => [.. text.Select(c => new DocumentFontGlyph(face.Glyph(c), c.ToString(), Ems(face, face.Glyph(c))))];
        DocumentFont Embedded(string name, IFontFace face, DocumentFontGlyph[] glyphs) => new(name, () => (face, null), () => glyphs) { Embedded = true };
        DocumentStandIn? Made(DocumentFont font, string text, params DocumentFont[] all) => source.Find(new DocumentFontRequest(font, text, SourceOptions) { DocumentFonts = () => [font, .. all], PageText = text });
        var failures = new List<string>();

        // The document says R of a glyph the font's own program says is another letter: an R is made. A letter both name is
        // the font's own, whatever its width. A glyph the document gives no character is passed over.
        DocumentFontGlyph[] glyphs = [.. Own(sample, "eports"), new DocumentFontGlyph(sample.Glyph('d'), "R", 0.4f), new DocumentFontGlyph(1, "", 0.5f)];
        DocumentFont Missing() => new("Sample", null, () => [.. Own(sample, "eport"), new DocumentFontGlyph(91, "s", 0.9f), new DocumentFontGlyph(90, "R", 0.4f)]);
        var made = Made(Missing(), "Reps", Embedded("ABCDEF+Sample", sample, glyphs));
        if (made is not { SameFont: true, Made: { Count: 1 } one } || !one.Contains('R') || made.Face.Glyph('R') < sample.GlyphCount || made.Face.Glyph('e') != sample.Glyph('e') || made.Face.Glyph('s') != sample.Glyph('s') || made.Face.Glyph('Q') != 0)
        {
            failures.Add($"an uncertain R: made {string.Join(",", made?.Made ?? new HashSet<int>())}, glyph {made?.Face.Glyph('R')} of {sample.GlyphCount}, e {made?.Face.Glyph('e')}");
        }

        // A subset with letters that join and nothing the page shows: they say how thick its strokes are, and are not given.
        const string Joins = "\u0627\u0628\u0644\u0646";
        double Bar(double heavier)
        {
            var other = new Faced(amiri) { Heavier = heavier };
            var stand = Made(new DocumentFont("Amiri", null, () => [new DocumentFontGlyph(1, "=", 0.6f), new DocumentFontGlyph(2, "\u0628", 0.8f)]), "=\u0628", Embedded("ABCDEF+Amiri", other, Own(amiri, Joins)));
            if (stand is not { Made.Count: 1 } || stand.Face.Glyph(0x628) != 0 || stand.Face.Glyph('=') <= 0)
            {
                failures.Add($"letters that join, {heavier} heavier: made {string.Join(",", stand?.Made ?? new HashSet<int>())}, beh {stand?.Face.Glyph(0x628)}");
                return 0;
            }

            var pieces = GlyphShape.Of(stand.Face.Outline(stand.Face.Glyph('='))).Pieces();
            return pieces.Min(p => p.Bounds.Height);
        }

        double regular = Bar(0), bold = Bar(amiri.Metrics.UnitsPerEm * 0.02);
        if (!(regular > 0 && bold > regular * 1.2))
        {
            failures.Add($"the strokes of a sign made for a regular font are {regular:F0} units thick, for a heavier one {bold:F0}");
        }

        Check(Made(Missing(), "\u0628", Embedded("ABCDEF+Sample", sample, glyphs)) is null, "a letter that joins was made");
        Check(Made(Missing(), "Rep", Embedded("ABCDEF+Specimen", sample, glyphs)) is null, "another font was completed");
        Check(Made(new DocumentFont("Sample", null, () => [new DocumentFontGlyph(1, "-", 0.36f)]), "-", Embedded("ABCDEF+Sample", new FaceWithNoMap(sample), [new DocumentFontGlyph(7, "7", 0.6f)])) is null, "completed from a font nothing is known of");

        // A licence that forbids changes: its letters are used as they are, the reason is told once, and the folder is asked.
        glyphs = Own(sample, "Reports");
        var restricted = Embedded("ABCDEF+Sample", Restricted(new Faced(sample) { Hidden = new HashSet<int> { 'N' } }), glyphs);
        var shown = new DocumentFont("Sample", null, () => [.. "Report".Distinct().Select((c, i) => new DocumentFontGlyph(i + 1, c.ToString(), Ems(sample, sample.Glyph(c)))), new DocumentFontGlyph(20, "N", Ems(sample, sample.Glyph('N')))]);
        var run = FontRun("ReN", shown, 10f, 30f, 20f, 0.7f);
        string folder = FontFolder();
        var issues = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 80f) { Runs = [run, FontRun("NeR", shown, 10f, 60f, 20f, 0.7f)], DocumentFonts = () => [shown, restricted] }, SourceOptions with { Fonts = folder }).Issues;
        string said = FontIssues(issues);
        if (issues.Count(i => i.Kind == DocumentIssue.NotSupported) != 1 || !said.Contains("fsType", StringComparison.Ordinal) || !said.Contains(FromDocument, StringComparison.Ordinal) || !said.Contains($"(from {folder}: the most like it)", StringComparison.Ordinal)
            || said.Contains(FromCompleted, StringComparison.Ordinal))
        {
            failures.Add($"a licence that forbids changes: {said}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    // A completer of an app's: the library's, counting the fonts it completes.
    private sealed class CountedCompleter : IFontCompleter
    {
        private readonly IFontCompleter _library = FontCompleters.Default(FontCompleters.Matched)!;

        public int Times;

        public string Name => "counted";

        public string Summary => "the library's, counted";

        public IReadOnlySet<string> Keys => _library.Keys;

        public FontCompleterSettings Read(IReadOnlyDictionary<string, string> options) => _library.Read(options);

        public FontCompletion Complete(FontCompletionRequest request)
        {
            Interlocked.Increment(ref Times);
            return _library.Complete(request);
        }
    }

    // One line of `text` in the font `name`, with no program, each character 0.6 em wide: a page of a document that embeds `others`.
    private static DocumentDrawing FontLine(string text, string name, DocumentDrawOptions options, params DocumentFont[] others) => FontLine(text, name, 0.6f, options, others);

    private static DocumentDrawing FontLine(string text, string name, float advance, DocumentDrawOptions options, params DocumentFont[] others)
    {
        var font = new DocumentFont(name, null, () => [.. text.Distinct().Select((c, i) => new DocumentFontGlyph(i + 1, c.ToString(), advance))]);
        return DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [FontRun(text, font, 10f, 30f, 20f, advance)], DocumentFonts = () => [font, .. others] }, options);
    }

    // A font a document embeds with only `letters`, each a glyph of `face` its program and the document name.
    private static DocumentFont FontWith(string name, IFontFace face, string letters)
    {
        var few = new Faced(face) { Hidden = face.Characters!.Where(c => c > 0xFFFF || !letters.Contains((char)c)).ToHashSet() };
        return new DocumentFont("ABCDEF+" + name, () => (few, null), () => [.. letters.Select(c => new DocumentFontGlyph(face.Glyph(c), c.ToString(), face.Advance(face.Glyph(c)) / (float)face.Metrics.UnitsPerEm))]) { Embedded = true };
    }

    private static void FontSourcesOneFace(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var sample = SubsetFace();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        var failures = new List<string>();
        void Expect(string what, DocumentDrawing drawn, int count, string[] has, params string[] lacks)
        {
            string said = FontIssues(drawn.Issues);
            if (drawn.Issues.Count != count || !has.All(t => said.Contains(t, StringComparison.Ordinal)) || lacks.Any(t => said.Contains(t, StringComparison.Ordinal)))
            {
                failures.Add($"{what}: {said}");
            }
        }

        const string Text = "levied", Family = "its family in another style", Place = "the document's other fonts";
        DocumentFont family = FontWith("DejaVuSans", sample, "leid"), other = FontWith("Specimen", mono, "levied"), few = FontWith("Specimen", mono, "xyz");
        string made = $"(from {Place}: {Family}, completed); 1 of its characters was made to look like it, not found: U+0076";
        Expect("its family, without one letter, before another font with them all", FontLine(Text, "DejaVuSans-Bold", SourceOptions, family, other), 1, [made], "Specimen");
        Expect("the same, a real letter of the next font first", FontLine(Text, "DejaVuSans-Bold", SourceOptions with { FontSources = "document, completed, document-family, document-like, completed-like" }, family, other), 1, [Family + ")", "Specimen"], "made to look");
        Expect("a font with none of the letters", FontLine(Text, "DejaVuSans-Bold", SourceOptions, few), 1, ["Specimen", "the most like it, completed", "5 of its characters were made"]);
        Expect("another with half of them before the one most like it, with none", FontLine(Text, "Courier", SourceOptions, few, FontWith("Sample", sample, "levi")), 1, ["Sample Book", "the most like it, completed", "U+0064"], "Specimen");
        Expect("a folder's font without one character", FontLine("a\u2192", "DejaVuSans", SourceOptions with { Fonts = folder }), 1, [$"(from {folder}: the same font, completed)", "U+2192"]);
        Expect("completion off: the next font's letter", FontLine(Text, "DejaVuSans-Bold", SourceOptions with { FontCompletion = " Off " }, family, other), 1, [Family + ")", "Specimen"], "made to look");
        Expect("completion off, nowhere else to look", FontLine(Text, "DejaVuSans-Bold", SourceOptions with { FontCompletion = FontCompletionOptions.Off }, family), 2, [DocumentIssue.MissingFont, "U+0076"], "made to look");

        // The word has ink where each letter is, and the made letter is the font's weight: as the font itself draws it, or near.
        byte[] whole = PdfInterleaved(FontLine(Text, "DejaVuSans-Bold", SourceOptions, FontWith("DejaVuSans", sample, "levied")).Image), completed = PdfInterleaved(FontLine(Text, "DejaVuSans-Bold", SourceOptions, family).Image);
        int width = whole.Length / 80, column = (int)(2 * (10 + 2 * 12)), mine = 0, theirs = 0, elsewhere = 0;
        for (int i = 0; i < whole.Length; i++)
        {
            bool there = i % width >= column && i % width < column + 24;
            mine += there && completed[i] < 128 ? 1 : 0;
            theirs += there && whole[i] < 128 ? 1 : 0;
            elsewhere += !there && completed[i] != whole[i] ? 1 : 0;
        }

        Check(elsewhere == 0 && theirs > 30 && mine > theirs * 0.7 && mine < theirs * 1.4, $"the v made has {mine} dark pixels, the font's own {theirs}; {elsewhere} differ elsewhere");

        var counted = new CountedCompleter();
        FontCompleters.Register(counted);
        try
        {
            var options = SourceOptions with { FontCompleter = counted.Name, Fonts = folder };
            _ = FontLine(Text, "DejaVuSans-Bold", options, FontWith("DejaVuSans", sample, "levied"));
            _ = FontLine(Text, "DejaVuSans", options);
            Check(counted.Times == 0, $"a font that lacks nothing was completed {counted.Times} times");
            _ = FontLine(Text, "DejaVuSans-Bold", options, family);
            Check(counted.Times == 1, $"one that lacks a letter was completed {counted.Times} times");
        }
        finally
        {
            FontCompleters.Unregister(counted.Name);
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void FontSourcesJoining(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        const string Word = "\u0628\u064A\u062A";                            // beh, yeh, teh, as wide as such letters are inside a word
        var latin = FontWith("Specimen", mono, "abcde");
        var made = FontLine(Word, "Amiri", SourceOptions, latin);
        string said = FontIssues(made.Issues);
        Check(made.Issues.Count == 1 && said.Contains("Specimen", StringComparison.Ordinal) && said.Contains("3 of its characters were made", StringComparison.Ordinal), $"letters no font has: {said}");

        // Joined, the word is one piece of ink along its line but for its dots; its letters alone are three.
        static int Along(DocumentDrawing drawn)
        {
            byte[] pixels = PdfInterleaved(drawn.Image);
            int width = drawn.Image.Width, most = 0;
            for (int y = 0; y < drawn.Image.Height; y++)
            {
                for (int x = 0, run = 0; x < width; x++)
                {
                    run = pixels[(y * width) + x] < 128 ? run + 1 : 0;
                    most = Math.Max(most, run);
                }
            }

            return most;
        }

        int joined = Along(FontLine(Word, "Amiri", 0.35f, SourceOptions, latin)), apart = Along(FontLine("\u0628 \u064A \u062A", "Amiri", 0.35f, SourceOptions, latin));
        Check(joined > apart * 1.3, $"the longest stroke of the word is {joined} pixels, of its letters apart {apart}");
        string real = FontIssues(FontLine(Word, "Amiri", SourceOptions with { Fonts = folder }, latin).Issues);
        Check(real.Contains($"Amiri Regular (from {folder}: the same font)", StringComparison.Ordinal) && !real.Contains("made to look", StringComparison.Ordinal), $"a font that has them: {real}");
        string off = FontIssues(FontLine(Word, "Amiri", SourceOptions with { FontCompletion = FontCompletionOptions.Off }, latin).Issues);
        Check(off.Contains(DocumentIssue.MissingFont, StringComparison.Ordinal) && !off.Contains("made to look", StringComparison.Ordinal), $"completion off: {off}");
    }

    // The columns and rows a drawing has ink in.
    private static (int Left, int Top, int Right, int Bottom, int Dark) Inked(DocumentDrawing drawn, int from = 0, int to = int.MaxValue)
    {
        byte[] pixels = PdfInterleaved(drawn.Image);
        int width = drawn.Image.Width;
        var box = (Left: int.MaxValue, Top: int.MaxValue, Right: -1, Bottom: -1, Dark: 0);
        for (int i = 0; i < pixels.Length; i++)
        {
            int x = i % width, y = i / width;
            if (pixels[i] < 128 && x >= from && x < to)
            {
                box = (Math.Min(box.Left, x), Math.Min(box.Top, y), Math.Max(box.Right, x), Math.Max(box.Bottom, y), box.Dark + 1);
            }
        }

        return box;
    }

    private static void FontSourcesPlain(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        Check(DocumentFontSources.Listed(DocumentFontSources.Order)[^1] == DocumentFontSources.Plain && WithoutPlain + ", plain" == DocumentFontSources.Order, $"last in the order: {DocumentFontSources.Order}");

        // Each letter in its own place (12 points, 24 pixels), and every one named.
        const string Text = "Report 7";
        var drawn = FontLine(Text, "Helvetica", SourceOptions);
        string said = FontIssues(drawn.Issues);
        Check(drawn.Issues.Count == 1 && drawn.Issues[0].Kind == DocumentIssue.SubstitutedFont && said.Contains($"Idrak Plain Regular {FromPlain}", StringComparison.Ordinal)
              && said.Contains("7 of its characters were made without a font to match: U+0037, U+0052, U+0065, U+006F, U+0070, U+0072, U+0074 (", StringComparison.Ordinal) && said.Contains(DocumentDrawOptions.FontsVariable, StringComparison.Ordinal), $"plain letters: {said}");
        for (int i = 0; i < Text.Length; i++)
        {
            var place = Inked(drawn, 20 + (24 * i), 44 + (24 * i));
            Check((place.Dark > 20) == (Text[i] != ' '), $"'{Text[i]}' has {place.Dark} dark pixels in its place");
        }

        Check(Inked(drawn).Right < 20 + (24 * Text.Length), "the line is as long as the document's");

        // As heavy as the name says, and leaning where it says so.
        int[] dark = [.. new[] { "Sample-Light", "Sample", "Sample-SemiBold", "Sample-BoldMT", "Sample-Black" }.Select(name => Inked(FontLine(Text, name, SourceOptions)).Dark)];
        Check(dark.Zip(dark.Skip(1)).All(p => p.Second > p.First * 1.04), $"heavier by the name: {string.Join(", ", dark)}");
        static double Lean(DocumentDrawing line)
        {
            byte[] pixels = PdfInterleaved(line.Image);
            var box = Inked(line);
            double Middle(int y) => Enumerable.Range(0, line.Image.Width).Where(x => pixels[(y * line.Image.Width) + x] < 128).DefaultIfEmpty().Average();
            return Middle(box.Top + 2) - Middle(box.Bottom - 2);
        }

        Check(Math.Abs(Lean(FontLine("l", "Sample", SourceOptions))) < 1 && Lean(FontLine("l", "Sample-Italic", SourceOptions)) > 2, "an italic leans");
        foreach (var (name, stated, weight) in new[]
        {
            ("Helvetica", 0, 400), ("ABCDEF+Sample-Light", 0, 300), ("Sample-LightItalic", 0, 300), ("Sample-ExtraLight", 0, 200), ("Sample,BoldItalic", 0, 700), ("SamplePS-BoldItalicMT", 0, 700), ("Sample-SemiBold", 0, 600),
            ("Sample-Heavy", 0, 800), ("Sample-Black", 0, 900), ("Sample-BoldCondensed", 0, 700), ("Sample", 500, 500), ("Sample-Bold", 400, 700), ("Sample-Light", 350, 350), ("Black", 0, 400), ("", 0, 400), (null!, 0, 400),
        })
        {
            Check(PlainFace.WeightOf(name, stated) == weight, $"{name} ({stated}) weighs {PlainFace.WeightOf(name, stated)}, not {weight}");
        }

        // Never where another font has the letter, nor where it is turned off.
        foreach (var (what, options, others) in new (string, DocumentDrawOptions, DocumentFont[])[]
        {
            ("another font of the document", SourceOptions, [FontWith("Specimen", mono, "Report 7")]), ("one with a few of them, completed", SourceOptions, [FontWith("Specimen", mono, "Rep")]),
            ("the folder's", SourceOptions with { Fonts = folder }, []), ("the place first in the order", SourceOptions with { FontSources = "plain, document-like" }, [FontWith("Specimen", mono, "Report 7")]),
        })
        {
            string issues = FontIssues(FontLine(Text, "Helvetica", options, others).Issues);
            Check(!issues.Contains("Idrak Plain", StringComparison.Ordinal) && !issues.Contains(DocumentIssue.MissingFont, StringComparison.Ordinal), $"{what}: {issues}");
        }

        foreach (var (what, options) in new[]
        {
            ("the place left out", SourceOptions with { FontSources = WithoutPlain }), ("completion off", SourceOptions with { FontCompletion = FontCompletionOptions.Off }),
            ("no way of making", SourceOptions with { FontCompletion = "found=off,composed=off,drawn=off" }),
        })
        {
            var left = FontLine(Text, "Helvetica", options);
            Check(Inked(left).Dark == 0 && left.Issues.Count == 1 && left.Issues[0].Kind == DocumentIssue.MissingFont, $"{what}: {FontIssues(left.Issues)}");
        }

        // A font that may not be changed is used as it is, and the rest is plain; the reason is said.
        var few = new Faced(mono) { Hidden = mono.Characters!.Where(c => c > 0xFFFF || !"Rep".Contains((char)c)).ToHashSet(), Tables = Restricted(mono).Tables };
        var restricted = new DocumentFont("ABCDEF+Specimen", () => (few, null), () => [.. "Rep".Select(c => new DocumentFontGlyph(few.Glyph(c), c.ToString(), 0.6f))]) { Embedded = true };
        string closed = FontIssues(FontLine("Report", "Helvetica", SourceOptions, restricted).Issues);
        Check(closed.Contains("may not be changed", StringComparison.Ordinal) && closed.Contains("Specimen", StringComparison.Ordinal) && closed.Contains("3 of its characters were made without a font to match: U+006F, U+0072, U+0074", StringComparison.Ordinal), $"a restricted font: {closed}");

        // A glyph the document gives no character is not guessed; one no way makes is not drawn.
        var says = new DocumentFont("Helvetica", null, () => [new DocumentFontGlyph(1, "A", 0.6f), new DocumentFontGlyph(2, "", 0.6f), new DocumentFontGlyph(3, "B", 0.6f), new DocumentFontGlyph(4, "\u4E00", 0.6f)]);
        var unknown = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f)
        {
            Runs = [FontRun("A\uFFFDB\u4E00", says, 10f, 30f, 20f, 0.6f) with { GlyphTexts = ["A", "", "B", "\u4E00"] }], DocumentFonts = () => [says],
        }, SourceOptions);
        string counted = FontIssues(unknown.Issues);
        Check(Inked(unknown, 44, 68).Dark == 0 && Inked(unknown, 92, 116).Dark == 0 && counted.Contains("2 of its characters were made without", StringComparison.Ordinal) && counted.Contains("gives no characters for some of its glyphs", StringComparison.Ordinal)
              && counted.Contains("U+4E00", StringComparison.Ordinal), $"glyphs that say nothing: {counted}");
    }

    private static void FontSourcesJoinedPlaces(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var options = SourceOptions with { Fonts = folder };
        const string Letters = "\u062A\u064A\u0628", Forms = "\uFE96\uFEF4\uFE91", Apart = "\u062F\u0631\u0648";
        foreach (var (name, file, text) in new[] { ("Amiri", "amiri.ttf", Letters), ("Cairo", "cairo.ttf", Letters), ("DejaVu Sans", "dejavu-sans-subset.ttf", Letters), ("DejaVu Sans", "dejavu-sans-subset.ttf", Forms) })
        {
            // The glyphs a run draws, its places as wide as `ems` says of each.
            var face = FontFormats.Read(Path.Combine(folder, file)).Single();
            StandInRun Of(string said, float[] ems)
            {
                string[] texts = [.. said.EnumerateRunes().Select(r => r.ToString())];
                var font = new DocumentFont(name, null, () => [.. texts.Select((t, i) => new DocumentFontGlyph(i + 1, t, ems[i]))]);
                float x = 10f;
                var glyphs = ems.Select((w, i) => { var g = new DocumentGlyph(i + 1, x, 30f, w * 20f); x += w * 20f; return g; }).ToArray();
                var run = new DocumentTextRun(said, new DocumentBox(10f, 10f, x - 10f, 20f), 20f) { Font = name, FontInfo = font, Glyphs = glyphs, GlyphTexts = texts, Baseline = 30f, Colour = DocumentColour.Black };
                var page = new DocumentPage(0, 400f, 40f) { Runs = [run], DocumentFonts = () => [font] };
                return new DocumentStandIns(page, new DrawContext(options)).Of(run);
            }

            // Each letter's own width, in the form it takes in the word, from the right: the word shaped by itself.
            var shaped = TextShapers.Shape(face, text == Forms ? "\u0628\u064A\u062A" : string.Concat(text.Reverse()), new TextRun(0, 3, "Arab", RightToLeft: true));
            float[] own = [.. shaped.Select(g => g.XAdvance / (float)face.Metrics.UnitsPerEm)];
            int stroke = face.Glyph(0x640);
            Check(shaped.Length == 3 && stroke > 0, $"{name}: what the case is about: {shaped.Length} glyphs");
            var tight = Of(text, own);
            var wide = Of(text, [.. own.Select(w => w * 2f)]);
            Check(tight.Glyphs.Count == 3 && tight.Glyphs.All(g => g.Glyph != stroke && ReferenceEquals(g.Face, tight.Primary)), $"{name}, {(text == Forms ? "stored forms" : "letters")} in their own places: {string.Join(", ", tight.Glyphs.Select(g => g.Glyph))}");
            Check(wide.Glyphs.Count(g => g.Glyph == stroke) == 2 && wide.Glyphs.Count == 5, $"{name}, {(text == Forms ? "stored forms" : "letters")} in places twice as wide: {string.Join(", ", wide.Glyphs.Select(g => g.Glyph))}");

            // Both ends of each stroke are in a letter's ink, at the height it joins at.
            double height = GlyphShape.Of(face.Outline(stroke)).Bounds.CenterY;
            (double From, double To)[] Ink(StandInGlyph g) => [.. GlyphShape.Of(g.Face.Outline(g.Glyph)).Runs(height).Select(r => (g.X + (r.From * g.Stretch * 20 / face.Metrics.UnitsPerEm), g.X + (r.To * g.Stretch * 20 / face.Metrics.UnitsPerEm)))];
            var letters = wide.Glyphs.Where(g => g.Glyph != stroke).SelectMany(Ink).ToList();
            foreach (var (from, to) in wide.Glyphs.Where(g => g.Glyph == stroke).Select(g => Ink(g).Single()))
            {
                Check(letters.Exists(l => l.From <= from && l.To > from) && letters.Exists(l => l.From < to && l.To >= to), $"{name}, {(text == Forms ? "stored forms" : "letters")}: a stroke from {from:F2} to {to:F2} among {string.Join(", ", letters.Select(l => $"{l.From:F2}-{l.To:F2}"))}");
            }

            var apart = Of(Apart, [1.2f, 1.2f, 1.2f]);
            Check(apart.Glyphs.Count == 3 && apart.Glyphs.All(g => g.Glyph != stroke), $"{name}: letters that do not join: {string.Join(", ", apart.Glyphs.Select(g => g.Glyph))}");
        }
    }

    private static void FontSourcesPlainJoined(Device device)
    {
        CpuOnly(device);

        // Three letters read from the right, each in a place wider than it is drawn (24 points: 48 pixels).
        static int Longest(DocumentDrawing drawn)
        {
            byte[] pixels = PdfInterleaved(drawn.Image);
            int width = drawn.Image.Width, most = 0;
            for (int i = 0, run = 0; i < pixels.Length; i++)
            {
                run = i % width == 0 ? 0 : run;
                run = pixels[i] < 128 ? run + 1 : 0;
                most = Math.Max(most, run);
            }

            return most;
        }

        const string Letters = "\u062A\u064A\u0628", Forms = "\uFE96\uFEF4\uFE91";
        foreach (string name in (string[])["Sample", "Sample-Bold"])
        {
            var word = FontLine(Letters, name, 1.2f, SourceOptions);
            var forms = FontLine(Forms, name, 1.2f, SourceOptions);
            Check(Longest(word) > 100 && Longest(forms) > 100, $"{name}: the word's stroke runs {Longest(word)} pixels, that of its stored forms {Longest(forms)}; {FontIssues(word.Issues)} {FontIssues(forms.Issues)}");
            Check(word.Issues.Count == 1 && word.Issues[0].Detail.Contains("3 of its characters were made without a font to match: U+0628, U+062A, U+064A", StringComparison.Ordinal), $"{name}: {FontIssues(word.Issues)}");
            Check(Longest(FontLine("\u062F\u062F\u062F", name, 1.2f, SourceOptions)) < 60, $"{name}: letters that do not join stay apart");
        }

        // One word whose letters are in two fonts of the document.
        DocumentFont Part(string name, string text) => new(name, null, () => [.. text.Select((c, i) => new DocumentFontGlyph(i + 1, c.ToString(), 1.2f))]);
        DocumentFont one = Part("Sample", Letters[..2]), two = Part("Sample", Letters[2..]);
        var split = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f)
        {
            Runs = [FontRun(Letters[..2], one, 10f, 30f, 20f, 1.2f), FontRun(Letters[2..], two, 58f, 30f, 20f, 1.2f)], DocumentFonts = () => [one, two],
        }, SourceOptions);
        Check(Longest(split) > 100, $"a word of two fonts: its stroke runs {Longest(split)} pixels");

        // A letter that joins nothing after one that would (a hamza) stands in the middle of its place, as alone.
        var before = Inked(FontLine("\u0621\u0628", "Sample", 1.2f, SourceOptions), 0, 68);
        var single = Inked(FontLine("\u0621", "Sample", 1.2f, SourceOptions));
        Check(before.Left == single.Left && before.Right == single.Right, $"a hamza after a letter: {before} against {single}");

        // A mark stands over its letter.
        var bare = Inked(FontLine("\u0628", "Sample", 0.9f, SourceOptions));
        var marked = Inked(FontLine("\u0628\u064E", "Sample", 0.9f, SourceOptions));
        Check(marked.Top < bare.Top - 2 && marked.Right <= bare.Right + 2 && marked.Bottom == bare.Bottom, $"the mark over its letter: {marked} against {bare}");
    }

    private static void FontSourcesOtherCodes(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        const string Letters = "abcdefghijklmnopqrstuvwxyz";

        // Each letter's code gives the letter seven on: the program says so, and the document with it.
        var codes = Letters.Select((c, i) => (Code: (int)c, Glyph: sample.Glyph(Letters[(i + 7) % 26]))).ToDictionary(c => c.Code, c => c.Glyph);
        var coded = new Recoded(new Faced(sample) { Hidden = sample.Characters!.Where(c => c is >= 'a' and <= 'z').ToHashSet() }, codes);
        DocumentFontGlyph[] glyphs = [.. Letters.Select(c => new DocumentFontGlyph(codes[c], c.ToString(), sample.Advance(codes[c]) / (float)sample.Metrics.UnitsPerEm))];
        DocumentFont Coded(string name) => new("ABCDEF+" + name, () => (coded, null), () => glyphs) { Embedded = true };
        string alone = FontIssues(FontLine("word", "Verdana", SourceOptions with { FontSources = WithoutPlain }, Coded("Specimen")).Issues);
        Check(alone.Contains(DocumentIssue.MissingFont, StringComparison.Ordinal) && !alone.Contains(DocumentIssue.SubstitutedFont, StringComparison.Ordinal), $"a font of other codes alone: {alone}");
        string plain = FontIssues(FontLine("word", "Verdana", SourceOptions, Coded("Specimen")).Issues);
        Check(plain.Contains(FromPlain, StringComparison.Ordinal) && !plain.Contains("Specimen", StringComparison.Ordinal), $"plain letters rather than its own: {plain}");
        string beside = FontIssues(FontLine("word", "Verdana", SourceOptions, Coded("Specimen"), FontWith("Sample", sample, "word")).Issues);
        Check(beside.Contains("Sample Book", StringComparison.Ordinal) && !beside.Contains("Specimen", StringComparison.Ordinal) && !beside.Contains(DocumentIssue.MissingFont, StringComparison.Ordinal), $"beside another: {beside}");

        // The font itself, elsewhere in the document: its codes are the missing font's.
        DocumentStandIn? Found(string source)
        {
            var missing = new DocumentFont("Specimen", null, () => [.. glyphs.Select((g, i) => g with { Glyph = i + 1 }), new DocumentFontGlyph(90, "W", 0.9f)]);
            return DocumentFontSources.Get(source).Find(new DocumentFontRequest(missing, "wordW", SourceOptions) { DocumentFonts = () => [missing, Coded("Specimen")], PageText = "wordW" });
        }

        Check(Found(DocumentFontSources.Document) is { SameFont: true } same && same.Face.Glyph('w') == codes['w'] && Found(DocumentFontSources.Completed) is null, "the font itself gives its own glyphs, and no letter is made beside them");
        foreach (var face in new[] { sample, new Faced(sample) { Lean = 0.2 }, new Faced(sample) { Heavier = 45 }, FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single() })
        {
            Check(LetterShapes.Of(face, face.Glyph).All && LetterShapes.Of(face, c => "Mdr".Contains((char)c) ? face.Glyph(c) : 0).All, $"{face.Family} {face.Style} is a font of letters, with all of them or three");
        }

        var other = LetterShapes.Of(coded, coded.Glyph);
        Check(!other.All && !other.Is('a') && !other.Is('\u00E9') && !other.Is('+') && other.Is('A') && other.Is('7') && !LetterShapes.Of(coded, c => "abc".Contains((char)c) ? coded.Glyph(c) : 0).All && LetterShapes.Of(sample, _ => 0).All,
            "one whose small letters are others keeps its capitals and digits alone; so with three of them; one with no letter may be of letters");
    }

    private static void FontSourcesFitted(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        var few = new Faced(sample) { Hidden = sample.Characters!.Where(c => !"Report".Contains((char)c)).ToHashSet() };
        float em = sample.Metrics.UnitsPerEm;
        DocumentFontGlyph[] own = [.. "Report".Distinct().Select(c => new DocumentFontGlyph(sample.Glyph(c), c.ToString(), sample.Advance(sample.Glyph(c)) / em))];
        const string Shown = "IHl.";
        (char C, float Width)[] widths = [('I', 0.6f), ('H', 0.95f), ('l', 0.2f), ('.', 0.5f)];
        DocumentStandIn Made(DocumentDrawOptions options)
        {
            var missing = new DocumentFont("Sample", null, () => [.. own.Select((g, i) => g with { Glyph = i + 1 }), .. widths.Select((w, i) => new DocumentFontGlyph(50 + i, w.C.ToString(), w.Width))]);
            var embedded = new DocumentFont("ABCDEF+Sample", () => (few, null), () => own) { Embedded = true };
            return DocumentFontSources.Get(DocumentFontSources.Completed).Find(new DocumentFontRequest(missing, Shown, options) { DocumentFonts = () => [missing, embedded], PageText = Shown })!;
        }

        static double Stroke(GlyphShape shape) => FontStyle.Thickness(shape, down: false)!.Value;
        var failures = new List<string>();
        var plain = FontCompleters.Complete(few, new FontCompletionOptions(string.Join(',', Shown.Select(c => $"U+{(int)c:X4}")))).Face;
        foreach (float most in new[] { 4f / 3f, 1f })
        {
            var made = Made(SourceOptions with { MaxSubstituteStretch = most });
            foreach (var (c, width) in widths)
            {
                GlyphShape before = GlyphShape.Of(plain.Outline(plain.Glyph(c))), after = GlyphShape.Of(made.Face.Outline(made.Face.Glyph(c)));
                double advance = made.Face.Advance(made.Face.Glyph(c)), stretch = Math.Clamp(width * em / plain.Advance(plain.Glyph(c)), 0.75, most), left = after.Bounds.MinX, right = advance - after.Bounds.MaxX;
                bool same = c == '.' ? advance == plain.Advance(plain.Glyph(c)) && after.Bounds == before.Bounds
                    : Math.Abs(advance - width * em) <= 1 && Math.Abs(Stroke(after) - Stroke(before)) < 0.06 * Stroke(before) && Math.Abs(left - right) < 0.02 * em && after.Bounds.Height == before.Bounds.Height
                      && Math.Abs(after.Bounds.Width - ((before.Bounds.Width * stretch) - ((stretch - 1) * Stroke(before)))) < 0.01 * em;
                if (!same || made.Made is not { Count: 4 })
                {
                    failures.Add(string.Create(CultureInfo.InvariantCulture, $"{c}, stretched {most:F2} at most: {advance:F0} units wide, {width * em:F0} wanted; strokes {Stroke(after):F0}, {Stroke(before):F0} as made; {left:F0} free at its left, {right:F0} at its right; ink {after.Bounds.Width:F0} wide of {before.Bounds.Width:F0}"));
                }
            }
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void FontSourcesLike(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var sample = SubsetFace();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        float Ems(IFontFace face, int glyph) => face.Advance(glyph) / (float)face.Metrics.UnitsPerEm;
        DocumentFont Embedded(string name, IFontFace face, IFontFace? map = null) => new(name, () => (face, null), () => [.. "Report".Distinct().Select(c => new DocumentFontGlyph((map ?? face).Glyph(c), c.ToString(), Ems(face, (map ?? face).Glyph(c))))]) { Embedded = true };
        var failures = new List<string>();
        void Expect(string what, string missing, string? fonts, string sources, DocumentFont[] others, string face, string from)
        {
            var font = new DocumentFont(missing, null, () => [.. "Report".Distinct().Select((c, i) => new DocumentFontGlyph(i + 1, c.ToString(), 0.6f))]);
            var issues = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [FontRun("Report", font, 10f, 30f, 20f, 0.6f)], DocumentFonts = () => [font, .. others] },
                SourceOptions with { FontSources = sources, Fonts = fonts }).Issues;
            string said = FontIssues(issues);
            if (issues.Count != 1 || !said.Contains(from, StringComparison.Ordinal) || !said.Contains(face, StringComparison.Ordinal) || !said.Contains(missing, StringComparison.Ordinal))
            {
                failures.Add($"{what}: {said}");
            }
        }

        // The folder's sans, "DejaVu Sans", is the font itself for one name and only its family for another.
        const string Order = DocumentFontSources.Order, Plain = "DejaVuSans", Bold = "DejaVuSans-Bold";
        DocumentFont other = Embedded("ABCDEF+Specimen", mono), family = Embedded("ABCDEF+" + Plain, sample);
        Expect("its family in the document, before the first listed", Bold, null, Order, [other, family], "DejaVuSans Book", "(from the document's other fonts: its family in another style)");
        Expect("its family in the document, before the folder's", Bold, folder, Order, [other, family], "DejaVuSans Book", "(from the document's other fonts: its family in another style)");
        Expect("the font itself in the folder, before its family in the document", Plain, folder, Order, [Embedded("ABCDEF+" + Bold, mono)], "DejaVu Sans Book", $"(from {folder}: the same font)");
        Expect("one like it in the folder, before any other of the document's", Bold, folder, Order, [other], "DejaVu Sans Book", $"(from {folder}: its family in another style)");
        Expect("any other of the document's", Bold, null, Order, [other], "Specimen", "(from the document's other fonts: the most like it)");
        Expect("the order without fonts like it", Bold, folder, "document, completed, folders, machine", [other, family], DocumentIssue.MissingFont, "no font in the places looked in");
        Expect("a font whose program names no character", Bold, null, Order, [Embedded("ABCDEF+Specimen", new FaceWithNoMap(mono), mono)], "Idrak Plain Bold", FromPlain);
        Expect("the same, without letters of Idrak's own", Bold, null, WithoutPlain, [Embedded("ABCDEF+Specimen", new FaceWithNoMap(mono), mono)], DocumentIssue.MissingFont, "no font in the places looked in");
        Expect("the font itself, of other widths: its program names its letters", Plain, null, Order, [family], "DejaVuSans Book", FromDocument);
        Expect("the same, looked for among its family alone", Plain, null, DocumentFontSources.DocumentFamily, [family], "DejaVuSans Book", "(from the document's other fonts: its family)");

        // The matcher, asked for the font itself alone.
        var matcher = DocumentFontMatchers.Get(DocumentFontMatchers.Likeness);
        DocumentStandIn? Match(string name, bool only) => matcher.Match(new DocumentStandInRequest(new DocumentFont(name), "Rep", [folder]) { SameFontOnly = only });
        Check(Match(Plain, true) is { SameFont: true, Why: "" } && Match(Bold, true) is null && Match(Bold, false) is { SameFont: false, Why: "its family in another style" }
              && Match("Verdana", false) is { SameFont: false, Why: "made to its widths" }
              && Match("Specimen", false) is { SameFont: false, Why: "the most like it" }, "the matcher asked for the font itself, and for one like it");
        Check(failures.Count == 0, string.Join("\n      ", failures));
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

        // Read, closed, then drawn: the reason is given, and the letters are plain ones, or left out without those.
        DocumentPage page;
        using (var document = DocumentFormats.Open(FontElsewherePdf("Report", "Report").AsMemory(), "closed.pdf"))
        {
            page = document.ReadPage(0, DocumentPageDrawers.PartsFor(SourceOptions));
        }

        string plain = FontIssues(DocumentPageDrawers.Draw(page, SourceOptions).Issues);
        Check(plain.Contains("in the document's other fonts:", StringComparison.Ordinal) && plain.Contains(FromPlain, StringComparison.Ordinal) && !plain.Contains(DocumentIssue.MissingFont, StringComparison.Ordinal), $"a page of a closed document, in plain letters: {plain}");
        var closed = DocumentPageDrawers.Draw(page, SourceOptions with { FontSources = WithoutPlain }).Issues;
        Check(closed.Count(i => i.Kind == DocumentIssue.NotSupported && i.Detail.Contains("in the document's other fonts:", StringComparison.Ordinal)) == 1 && closed.Any(i => i.Kind == DocumentIssue.MissingFont),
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

        const string Own = FromDocument;
        string given = $"(from {folder}: the most like it)";
        Expect("the order as it is", Drawn(DocumentFontSources.Order, folder), [Own], given);
        Expect("the folder first", Drawn("folders-like, document", folder), [given], Own);
        Expect("without the document", Drawn("Folders-Like", folder), [given], Own);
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
