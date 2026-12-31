// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using Idrak.Data.Pdf;
using Idrak.Imaging;
using Idrak.Imaging.Shaping;

// The fonts of a PDF drawn with the right letters: embedded programs read however little of a font file they hold (no
// character map, one the codes alone reach, tables missing, short, cut off or damaged), a refused program and a font that
// is not embedded reported with what stands in, stand-ins matched by name, widths and look, Arabic stored a letter at a time
// joined again, signs never stretched, Type 3 fonts of an identity matrix, predefined CMaps, the document's fonts listed
// and written, and annotations drawn by their flags. Every PDF is made here, from the repository's fonts.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentPdfFontsGroup =
    [
        ("documents fonts: an embedded TrueType subset draws the same letters as the whole font whatever its tables lack: no character map, names or OS/2; a Macintosh (1,0) or a symbol (3,0) map alone; advances for fewer glyphs than it has; places past its glyphs; a directory or a last table cut off; a loca of the other width than head says; through a CIDToGIDMap; the same file as a font FILE still says it needs a character map", PdfFontsSubsets),
        ("documents fonts: a simple TrueType font's codes reach their glyphs by the name's character, the symbol map, the Macintosh map, the program's own names, or, with a program that maps nothing, by their order: the same letters drawn each way", PdfFontsSimple),
        ("documents fonts: a damaged glyph is left out alone and counted once a font, the other letters drawn as they were; an embedded program that cannot be read is stood in for and says so (its name, the reason, the face, the runs), or, with no fonts, is left out and says what to do", PdfFontsDamaged),
        ("documents fonts: a Type 3 font whose /FontMatrix is the identity draws its glyphs at one unit an em, and its text under a redaction leaves the file and is covered in the drawing", PdfFontsType3Identity),
        ("documents fonts: stand-ins: the font of the name, else its family, else one made to its widths or like it, that has the characters; a font of signs of its own is not drawn with letters; a character one face lacks comes from another; what no face has is counted, never drawn as a box", PdfFontsStandIns),
        ("documents fonts: a stand-in's signs keep their shape: dots, dashes and bullets are never widened, each in the middle of the document's width; letters are stretched within the options' bounds", PdfFontsSigns),
        ("documents fonts: Arabic stored a letter a run, or a glyph a letter, draws joined with a stand-in: the glyphs shaping the word gives, each where the document's letter stands", PdfFontsArabic),
        ("documents fonts: predefined CMaps of a character encoding (Shift-JIS, GBK, UTF-16) split the bytes and give the characters; a font of signs used as letters gives its signs", PdfFontsCMaps),
        ("documents fonts: the fonts a PDF uses are listed once each with their characters, and an embedded subset with no character map is written as a font file that reads back with the document's characters, the same outlines and widths", PdfFontsListed),
        ("documents drawers: annotations are drawn as a viewer shows them: not a hidden one, a popup or, on screen, one not for view; printed, those that print alone; none when the parts leave them out or IDRAK_DOCUMENT_ANNOTATIONS is off", PdfDrawAnnotationFlags),
        ("documents fonts: the font matcher registry: an app's matcher takes the library's place and gives it back, and the drawing uses the one the options name", PdfFontsMatcher),
    ];

    // ---- fonts and files made here -----------------------------------------------------------------------------------------

    private const string FontLetters = "Report 2026";

    // An OpenType file made again from another's tables: each changed, or dropped (null), and others added.
    private static byte[] FontRebuilt(byte[] font, Func<string, byte[], byte[]?>? change = null, params (string Tag, byte[] Bytes)[] added)
    {
        int count = BinaryPrimitives.ReadUInt16BigEndian(font.AsSpan(4));
        var tables = new List<(string Tag, byte[] Bytes)>();
        for (int i = 0; i < count; i++)
        {
            var record = font.AsSpan(12 + 16 * i, 16);
            string tag = Encoding.ASCII.GetString(record[..4]);
            byte[] bytes = font.AsSpan((int)BinaryPrimitives.ReadUInt32BigEndian(record[8..]), (int)BinaryPrimitives.ReadUInt32BigEndian(record[12..])).ToArray();
            if ((change is null ? bytes : change(tag, bytes)) is { } kept)
            {
                tables.Add((tag, kept));
            }
        }

        tables.AddRange(added);
        var file = new List<byte>(font[..4]);
        void U16(int v) => file.AddRange([(byte)(v >> 8), (byte)v]);
        void U32(int v) => file.AddRange([(byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v]);
        U16(tables.Count);
        U16(0);
        U16(0);
        U16(0);
        int at = 12 + 16 * tables.Count;
        foreach (var (tag, bytes) in tables)
        {
            file.AddRange(Encoding.ASCII.GetBytes(tag));
            U32(0);
            U32(at);
            U32(bytes.Length);
            at += (bytes.Length + 3) & ~3;
        }

        foreach (var (_, bytes) in tables)
        {
            file.AddRange(bytes);
            file.AddRange(new byte[((bytes.Length + 3) & ~3) - bytes.Length]);
        }

        return [.. file];
    }

    // A character map of one subtable: `glyphs` from code `first` on, trimmed (format 6) or in segments (format 4).
    private static byte[] FontCmap(int platform, int encoding, int format, int first, int[] glyphs)
    {
        var t = new List<byte>();
        void U16(int v) => t.AddRange([(byte)(v >> 8), (byte)v]);
        U16(0);
        U16(1);
        U16(platform);
        U16(encoding);
        U16(0);
        U16(12);
        if (format == 6)
        {
            U16(6);
            U16(10 + 2 * glyphs.Length);
            U16(0);
            U16(first);
            U16(glyphs.Length);
        }
        else
        {
            U16(4);
            U16(16 + 16 + 2 * glyphs.Length);
            U16(0);
            U16(4);                                                            // two segments: the codes, and FFFF
            U16(4);
            U16(1);
            U16(0);
            U16(first + glyphs.Length - 1);
            U16(0xFFFF);
            U16(0);
            U16(first);
            U16(0xFFFF);
            U16(0);
            U16(1);
            U16(4);                                                            // the glyphs follow the two range offsets
            U16(0);
        }

        foreach (int g in glyphs)
        {
            U16(g);
        }

        return [.. t];
    }

    private static string FontStream(byte[] program, string entries = "") => PdfHandMadeStream(entries, program);

    // A page of 240 x 50 points showing `show` in /F1 at 24 points from (10, 15); objects 5 on are the font's.
    private static byte[] FontPage(string show, params string[] font) => PdfHandMadeFile([
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 50] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        PdfHandMadeStream("", Encoding.Latin1.GetBytes($"BT /F1 24 Tf 10 15 Td {show} ET")),
        .. font,
    ]);

    // The sample's letters as glyph ids of the repository's font, two bytes each.
    private static string FontGlyphIds(IFontFace face, string text, Func<int, int>? map = null) =>
        $"<{string.Concat(text.Select(c => (map is null ? face.Glyph(c) : map(face.Glyph(c))).ToString("X4", CultureInfo.InvariantCulture)))}> Tj";

    // A composite font of glyph ids over `program`, every glyph 600 wide.
    private static string[] FontOfGlyphs(byte[] program, string more = "", string name = "ABCDEF+Sample") =>
    [
        $"<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H /DescendantFonts [6 0 R] >>",
        $"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 /FontDescriptor 7 0 R {more} >>",
        $"<< /Type /FontDescriptor /FontName /{name} /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 /FontFile2 8 0 R >>",
        FontStream(program),
    ];

    // The page drawn, and what drawing it reported (glyphs with no code point are the text's to miss, not the drawing's).
    private static (byte[] Pixels, IReadOnlyList<DocumentIssue> Issues) FontDrawn(byte[] pdf, string? fonts = null)
    {
        using var document = DocumentFormats.Open(pdf.AsMemory(), "fonts.pdf");
        var drawing = document.DrawPage(0, new DocumentDrawOptions { PixelsPerPoint = 2f, Colour = DocumentDrawColour.Grey, Fonts = fonts, MachineFonts = false });
        return (PdfInterleaved(drawing.Image), [.. drawing.Issues.Where(i => i.Kind != DocumentIssue.UnmappedGlyphs)]);
    }

    private static string FontIssues(IReadOnlyList<DocumentIssue> issues) => string.Join("; ", issues.Select(i => $"{i.Kind} x{i.Count}: {i.Detail}"));

    // A folder of the repository's fonts a stand-in is looked for in: sans, serif Arabic, sans Arabic, fixed pitch.
    private static string FontFolder()
    {
        string folder = Directory.CreateDirectory(RepositoryPath("test-output", "documents", "stand-in-fonts")).FullName;
        foreach (string source in (string[])[FontData("dejavu-sans-subset.ttf"), FontData("arabic/amiri.ttf"), FontData("arabic/cairo.ttf"), RepositoryPath("apps", "Idrak.Mobile", "Resources", "Fonts", "JetBrainsMono-Regular.ttf")])
        {
            string target = Path.Combine(folder, Path.GetFileName(source));
            if (!File.Exists(target))
            {
                File.Copy(source, target);
            }
        }

        return folder;
    }

    // ---- embedded programs ---------------------------------------------------------------------------------------------------

    private static void PdfFontsSubsets(Device device)
    {
        CpuOnly(device);
        byte[] whole = File.ReadAllBytes(FontData("dejavu-sans-subset.ttf"));
        var face = SubsetFace();
        string show = FontGlyphIds(face, FontLetters);
        var (expected, wholeIssues) = FontDrawn(FontPage(show, FontOfGlyphs(whole)));
        Check(wholeIssues.Count == 0 && expected.Count(v => v < 128) > 400, $"the whole font: {expected.Count(v => v < 128)} dark pixels; {FontIssues(wholeIssues)}");

        int most = FontLetters.Max(c => face.Glyph(c));
        int[] ascii = [.. Enumerable.Range(32, 95).Select(c => face.Glyph(c))];
        byte[]? Bare(string tag, byte[] bytes) => tag is "cmap" or "name" or "post" or "OS/2" or "GSUB" or "GPOS" or "GDEF" or "kern" ? null : bytes;
        byte[] bare = FontRebuilt(whole, Bare);
        byte[] Changed(string tag, Func<byte[], byte[]> how) => FontRebuilt(whole, (t, b) => Bare(t, b) is { } kept ? t == tag ? how(kept) : kept : null);

        // A loca in four-byte places while head says two-byte ones.
        byte[] Wide(string tag, byte[] bytes)
        {
            if (tag != "loca")
            {
                return bytes;
            }

            bool two = BinaryPrimitives.ReadInt16BigEndian(face.Table("head").Span[50..]) == 0;
            var wide = new byte[two ? 2 * bytes.Length : bytes.Length / 2];
            for (int g = 0; g < bytes.Length / (two ? 2 : 4); g++)
            {
                if (two)
                {
                    BinaryPrimitives.WriteUInt32BigEndian(wide.AsSpan(4 * g), 2u * BinaryPrimitives.ReadUInt16BigEndian(bytes.AsSpan(2 * g)));
                }
                else
                {
                    BinaryPrimitives.WriteUInt16BigEndian(wide.AsSpan(2 * g), (ushort)(BinaryPrimitives.ReadUInt32BigEndian(bytes.AsSpan(4 * g)) / 2));
                }
            }

            return wide;
        }

        // The last table cut off by the file's end, its directory entry left as it was: the glyphs shown must lie before it.
        int width = BinaryPrimitives.ReadInt16BigEndian(face.Table("head").Span[50..]) == 0 ? 2 : 4;
        var cases = new (string What, byte[] Program)[]
        {
            ("no character map, names, OS/2 or layout tables", bare),
            ("a Macintosh (1,0) map alone", FontRebuilt(whole, Bare, ("cmap", FontCmap(1, 0, 6, 32, ascii)))),
            ("a symbol (3,0) map alone", FontRebuilt(whole, Bare, ("cmap", FontCmap(3, 0, 4, 0xF020, ascii)))),
            ("a character map whose bytes are not one", FontRebuilt(whole, Bare, ("cmap", [0, 0, 0, 9, 0, 3, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF]))),
            ("advances for one glyph alone", Changed("hmtx", b => b[..4])),
            ("no advances", FontRebuilt(whole, (t, b) => t is "hmtx" or "hhea" ? null : Bare(t, b))),
            ("places for the glyphs up to the last shown", Changed("loca", b => b[..(width * (most + 2))])),
            ("no maxp", FontRebuilt(whole, (t, b) => t is "maxp" ? null : Bare(t, b))),
            ("places of the other width than head says", FontRebuilt(whole, (t, b) => Bare(t, b) is { } kept ? Wide(t, kept) : null)),
            ("a last table cut off", FontRebuilt(whole, Bare, ("zzzz", new byte[64]))[..^40]),
        };
        var failures = new List<string>();
        foreach (var (what, program) in cases)
        {
            var (pixels, issues) = FontDrawn(FontPage(show, FontOfGlyphs(program)));
            int off = pixels.Zip(expected).Count(p => p.First != p.Second);
            if (off > 0 || issues.Count > 0)
            {
                failures.Add($"{what}: {off} pixels differ from the whole font's; {FontIssues(issues)}");
            }
        }

        // Codes that reach glyphs through a CIDToGIDMap: the glyph ids counted from the end.
        int count = face.GlyphCount;
        var map = new byte[2 * count];
        for (int cid = 0; cid < count; cid++)
        {
            BinaryPrimitives.WriteUInt16BigEndian(map.AsSpan(2 * cid), (ushort)(count - 1 - cid));
        }

        var (mapped, mappedIssues) = FontDrawn(FontPage(FontGlyphIds(face, FontLetters, g => count - 1 - g), [.. FontOfGlyphs(bare, "/CIDToGIDMap 9 0 R"), PdfHandMadeStream("", map)]));
        if (!mapped.AsSpan().SequenceEqual(expected) || mappedIssues.Count > 0)
        {
            failures.Add($"through a CIDToGIDMap: {mapped.Zip(expected).Count(p => p.First != p.Second)} pixels differ; {FontIssues(mappedIssues)}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));

        // As a font file, the same bytes still say what they lack.
        string message = "";
        try
        {
            FontFormats.Read(bare, "bare.ttf");
        }
        catch (InvalidDataException e)
        {
            message = e.Message;
        }

        Check(message.Contains("cmap", StringComparison.Ordinal), $"a font file with no character map is refused naming it: \"{message}\"");
        Check(FontFormats.ReadEmbedded(bare, "bare", "opentype").Single() is { } embedded && embedded.GlyphCount == count && embedded.Glyph('R') == 0 && !embedded.Outline(face.Glyph('R')).IsEmpty,
            "the same bytes as a document's program: every glyph, no characters");
    }

    private static void PdfFontsSimple(Device device)
    {
        CpuOnly(device);
        byte[] whole = File.ReadAllBytes(FontData("dejavu-sans-subset.ttf"));
        var face = SubsetFace();
        int[] ascii = [.. Enumerable.Range(32, 95).Select(c => face.Glyph(c))];
        string widths = string.Join(' ', Enumerable.Repeat("600", 95));
        byte[]? Without(string tag, byte[] bytes) => tag is "cmap" or "name" or "OS/2" or "GSUB" or "GPOS" or "GDEF" or "kern" ? null : bytes;
        byte[]? WithoutNames(string tag, byte[] bytes) => tag == "post" ? null : Without(tag, bytes);
        string[] Font(byte[] program, int flags, string encoding, int first = 32) =>
        [
            $"<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Sample /FirstChar {first} /LastChar {first + 94} /Widths [{widths}] {encoding} /FontDescriptor 6 0 R >>",
            $"<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags {flags} /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 /FontFile2 7 0 R >>",
            FontStream(program),
        ];

        var (expected, _) = FontDrawn(FontPage(FontGlyphIds(face, FontLetters), FontOfGlyphs(whole)));
        const string WinAnsi = "/Encoding /WinAnsiEncoding";

        // A program whose glyphs are the codes' in their order after the three every font begins with, and nothing says so.
        byte[] ordered = FontOrdered(whole, face, ascii);
        var cases = new (string What, string[] Font, string Show)[]
        {
            ("by the name's character", Font(whole, 32, WinAnsi), $"({FontLetters}) Tj"),
            ("by the Macintosh map", Font(FontRebuilt(whole, WithoutNames, ("cmap", FontCmap(1, 0, 6, 32, ascii))), 32, WinAnsi), $"({FontLetters}) Tj"),
            ("by the symbol map, a font that is not symbolic", Font(FontRebuilt(whole, WithoutNames, ("cmap", FontCmap(3, 0, 4, 0xF020, ascii))), 32, WinAnsi), $"({FontLetters}) Tj"),
            ("by the symbol map, a symbolic font with no encoding", Font(FontRebuilt(whole, WithoutNames, ("cmap", FontCmap(3, 0, 4, 0xF020, ascii))), 4, ""), $"({FontLetters}) Tj"),
            ("by the Macintosh map, a symbolic font", Font(FontRebuilt(whole, WithoutNames, ("cmap", FontCmap(1, 0, 6, 32, ascii))), 4, ""), $"({FontLetters}) Tj"),
            ("by the order of the glyphs", Font(ordered, 32, WinAnsi), $"({FontLetters}) Tj"),
        };
        var failures = new List<string>();
        foreach (var (what, font, show) in cases)
        {
            var (pixels, issues) = FontDrawn(FontPage(show, font));
            int off = pixels.Zip(expected).Count(p => p.First != p.Second);
            if (off > 0 || issues.Count > 0)
            {
                failures.Add($"{what}: {off} pixels differ from the glyphs themselves; {FontIssues(issues)}");
            }
        }

        // By the program's own names (its post table), where the font has them.
        if (face.Table("post").Length > 34)
        {
            var (pixels, issues) = FontDrawn(FontPage($"({FontLetters}) Tj", Font(FontRebuilt(whole, Without), 32, WinAnsi)));
            int off = pixels.Zip(expected).Count(p => p.First != p.Second);
            if (off > 0 || issues.Count > 0)
            {
                failures.Add($"by the program's own names: {off} pixels differ; {FontIssues(issues)}");
            }
        }

        // A map that sends every code to no glyph says so: the font's own sign for that is drawn, and counted.
        var (none, _) = FontDrawn(FontPage(FontGlyphIds(face, FontLetters, _ => 0), FontOfGlyphs(whole)));
        var (unmapped, said) = FontDrawn(FontPage($"({FontLetters}) Tj", Font(FontRebuilt(whole, WithoutNames, ("cmap", FontCmap(1, 0, 6, 32, new int[95]))), 32, WinAnsi)));
        int differ = none.Zip(unmapped).Count(p => p.First != p.Second);
        if (differ > 0 || said.Where(i => i.Kind == DocumentIssue.NotDrawn).Sum(i => i.Count) == 0)
        {
            failures.Add($"a map of no glyphs: {differ} pixels differ from the font's sign for a glyph it lacks; {FontIssues(said)}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    // The font's glyphs `ids` after three empty ones, with no map and no names: a loca of four-byte places over its glyf table.
    private static byte[] FontOrdered(byte[] whole, IFontFace face, int[] ids)
    {
        var head = face.Table("head").ToArray();
        var loca = face.Table("loca").ToArray();
        var glyf = face.Table("glyf").ToArray();
        bool two = BinaryPrimitives.ReadInt16BigEndian(head.AsSpan(50)) == 0;
        int At(int g) => two ? 2 * BinaryPrimitives.ReadUInt16BigEndian(loca.AsSpan(2 * g)) : (int)BinaryPrimitives.ReadUInt32BigEndian(loca.AsSpan(4 * g));
        var records = new List<byte>();
        var places = new List<int> { 0, 0, 0, 0 };
        foreach (int id in ids)
        {
            byte[] record = glyf[At(id)..At(id + 1)];
            Check(record.Length == 0 || BinaryPrimitives.ReadInt16BigEndian(record) >= 0, $"glyph {id} of the sample font is made of others: choose another letter");
            records.AddRange(record);
            records.AddRange(new byte[((record.Length + 3) & ~3) - record.Length]);
            places.Add(records.Count);
        }

        BinaryPrimitives.WriteInt16BigEndian(head.AsSpan(50), 1);
        var wide = new byte[4 * places.Count];
        for (int g = 0; g < places.Count; g++)
        {
            BinaryPrimitives.WriteInt32BigEndian(wide.AsSpan(4 * g), places[g]);
        }

        byte[] maxp = face.Table("maxp").ToArray();
        BinaryPrimitives.WriteUInt16BigEndian(maxp.AsSpan(4), (ushort)(places.Count - 1));
        return FontRebuilt(whole, (tag, bytes) => tag switch { "head" => head, "loca" => wide, "glyf" => [.. records], "maxp" => maxp, "hhea" => bytes, "hmtx" => bytes, _ => null });
    }

    private static void PdfFontsDamaged(Device device)
    {
        CpuOnly(device);
        byte[] whole = File.ReadAllBytes(FontData("dejavu-sans-subset.ttf"));
        var face = SubsetFace();
        string show = FontGlyphIds(face, FontLetters);
        var (expected, _) = FontDrawn(FontPage(show, FontOfGlyphs(whole)));

        // The record of 'p' says it has more points than its bytes hold: 'p' alone is lost (the third letter of the line).
        bool two = BinaryPrimitives.ReadInt16BigEndian(face.Table("head").Span[50..]) == 0;
        var loca = face.Table("loca").ToArray();
        int p = face.Glyph('p'), at = two ? 2 * BinaryPrimitives.ReadUInt16BigEndian(loca.AsSpan(2 * p)) : (int)BinaryPrimitives.ReadUInt32BigEndian(loca.AsSpan(4 * p));
        byte[] damaged = FontRebuilt(whole, (tag, bytes) =>
        {
            if (tag == "glyf")
            {
                BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(at + 10), 0x7000);
            }

            return bytes;
        });
        var (pixels, issues) = FontDrawn(FontPage(show, FontOfGlyphs(damaged)));
        int stride = 480, from = (int)((10 + 2 * 14.4) * 2), to = (int)((10 + 3 * 14.4) * 2), off = 0, ink = 0;
        for (int i = 0; i < pixels.Length; i++)
        {
            bool inside = i % stride >= from - 1 && i % stride <= to + 1;
            off += !inside && pixels[i] != expected[i] ? 1 : 0;
            ink += inside && i % stride > from + 1 && i % stride < to - 1 && pixels[i] < 128 ? 1 : 0;
        }

        Check(off == 0 && ink == 0 && issues.Count == 1 && issues[0] is { Kind: DocumentIssue.NotDrawn, Count: 1 } && issues[0].Detail.Contains("could not be read", StringComparison.Ordinal),
            $"a damaged 'p': {off} pixels of the other letters differ, {ink} dark pixels where it was; {FontIssues(issues)}");

        // A program that is no font: stood in for from the folder, or by plain letters as bold as its name says; left out without them.
        byte[] pdf = FontPage("(Report) Tj 0 -10 Td (2026) Tj",
            "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Sample-Bold /FirstChar 32 /LastChar 126 /Widths [" + string.Join(' ', Enumerable.Repeat("600", 95)) + "] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>",
            "<< /Type /FontDescriptor /FontName /ABCDEF+Sample-Bold /Flags 32 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 /FontFile2 7 0 R >>",
            FontStream([.. Enumerable.Repeat((byte)0x2A, 300)]));
        var (standIn, said) = FontDrawn(pdf, FontFolder());
        Check(standIn.Count(v => v < 128) > 200 && said.Count == 1 && said[0] is { Kind: DocumentIssue.SubstitutedFont, Count: 2 } && said[0].Detail.Contains("Sample-Bold", StringComparison.Ordinal)
              && said[0].Detail.Contains("embedded, but its program cannot be read", StringComparison.Ordinal) && said[0].Detail.Contains("DejaVu Sans", StringComparison.Ordinal),
            $"a program that is no font, with a folder of fonts: {FontIssues(said)}");
        var (plain, made) = FontDrawn(pdf);
        Check(plain.Count(v => v < 128) > 200 && made.Count == 1 && made[0] is { Kind: DocumentIssue.SubstitutedFont, Count: 2 } && made[0].Detail.Contains("Idrak Plain Bold", StringComparison.Ordinal), $"with none, plain letters: {FontIssues(made)}");
        IReadOnlyList<DocumentIssue> left;
        byte[] blank;
        using (var document = DocumentFormats.Open(pdf.AsMemory(), "no-font.pdf"))
        {
            var drawing = document.DrawPage(0, new DocumentDrawOptions { Dpi = 144, FontSources = WithoutPlain });
            (blank, left) = (PdfInterleaved(drawing.Image), drawing.Issues);
        }

        Check(blank.All(v => v == 255) && left.Count == 1 && left[0] is { Kind: DocumentIssue.MissingFont, Count: 2 } && left[0].Detail.Contains(DocumentDrawOptions.FontsVariable, StringComparison.Ordinal)
              && left[0].Detail.Contains(DocumentDrawOptions.MachineFontsVariable, StringComparison.Ordinal), $"and with those off: {FontIssues(left)}");
    }

    private static void PdfFontsType3Identity(Device device)
    {
        CpuOnly(device);
        static string Square(double x) => string.Create(CultureInfo.InvariantCulture, $"1 0 0 0 1 1 d1 {x} 0 0.5 0.8 re f");
        byte[] pdf = PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 40] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            PdfHandMadeStream("", Encoding.ASCII.GetBytes("BT /F1 20 Tf 10 10 Td (abc) Tj ET")),
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] /CharProcs << /a 6 0 R /b 7 0 R /c 8 0 R >> /Encoding << /Type /Encoding /Differences [97 /a /b /c] >> "
            + "/FirstChar 97 /LastChar 99 /Widths [1 1 1] /Resources << >> >>",
            PdfHandMadeStream("", Encoding.ASCII.GetBytes(Square(0.1))),
            PdfHandMadeStream("", Encoding.ASCII.GetBytes(Square(0.2))),
            PdfHandMadeStream("", Encoding.ASCII.GetBytes(Square(0.3))),
        ]);
        using var document = DocumentFormats.Open(pdf.AsMemory(), "type3-identity.pdf");
        var options = new DocumentDrawOptions { PixelsPerPoint = 2f, Colour = DocumentDrawColour.Grey };
        var before = document.DrawPage(0, options);

        // Each glyph 20 points wide from x 10: a is dark from 12 to 22, b from 34 to 44, c from 56 to 66, from 10 to 26 up.
        int At(DocumentDrawing drawing, float x, float up) => PdfPixel(drawing.Image, 0, (int)(x * 2), (int)((40 - up) * 2));
        Check(At(before, 17, 18) == 0 && At(before, 39, 18) == 0 && At(before, 61, 18) == 0 && At(before, 28, 18) == 255 && At(before, 17, 30) == 255 && before.Issues.Count == 0,
            $"the squares at 20 points: {At(before, 17, 18)} {At(before, 39, 18)} {At(before, 61, 18)}, between them {At(before, 28, 18)}, over them {At(before, 17, 30)}; {FontIssues(before.Issues)}");

        // The middle letter redacted: gone from the file's text, covered (blue) in the drawing, its neighbours as they were.
        using var output = new MemoryStream();
        DocumentRedactionResult result;
        using (var editor = DocumentWriters.Get("pdf").Edit(document, output, new DocumentWriteOptions()))
        {
            result = editor.Redact(0, [new DocumentRedaction(new DocumentBox(32, 10, 14, 24)) { Fill = DocumentColour.Rgb(0f, 0f, 1f) }]);
            editor.Save(DocumentSaveMode.Rewrite);
        }

        using var redacted = DocumentFormats.Open(output.ToArray().AsMemory(), "type3-redacted.pdf");
        string text = redacted.ReadPage(0, DocumentParts.Text).Text;
        var after = redacted.DrawPage(0, new DocumentDrawOptions { PixelsPerPoint = 2f });
        int Red(float x, float up) => PdfPixel(after.Image, 0, (int)(x * 2), (int)((40 - up) * 2));
        int Blue(float x, float up) => PdfPixel(after.Image, 2, (int)(x * 2), (int)((40 - up) * 2));
        Check(result.Glyphs == 1 && !text.Contains('b') && text.Contains('a') && text.Contains('c'), $"the redacted file's text \"{text}\", {result.Glyphs} glyphs removed");
        Check(Red(39, 18) == 0 && Blue(39, 18) == 255 && Red(17, 18) == 0 && Blue(17, 18) == 0 && Blue(61, 18) == 0,
            $"the drawing: the letter's place {Red(39, 18)}, {Blue(39, 18)} (blue expected), its neighbours {Blue(17, 18)} and {Blue(61, 18)} (black expected)");
    }

    // ---- stand-ins -----------------------------------------------------------------------------------------------------------

    private static void PdfFontsStandIns(Device device)
    {
        CpuOnly(device);
        string[] folders = [FontFolder()];
        var matcher = DocumentFontMatchers.Get(DocumentFontMatchers.Likeness);
        string Found(DocumentFont font, string text) => matcher.Match(new DocumentStandInRequest(font, text, folders)) is { } found ? $"{found.Face.Family}{(found.SameFont ? ", the same font" : "")}" : "none";
        var failures = new List<string>();
        void Expect(string what, string found, string expected)
        {
            if (!found.StartsWith(expected, StringComparison.Ordinal))
            {
                failures.Add($"{what}: {found}, expected {expected}");
            }
        }

        Expect("Cairo-Regular, a subset", Found(new DocumentFont("ABCDEF+Cairo-Regular"), "\u0645\u0631\u062D\u0628\u0627"), "Cairo, the same font");
        Expect("Amiri-Bold: its family, in another style", Found(new DocumentFont("Amiri-Bold") { Weight = 700 }, "\u0645\u0631\u062D\u0628\u0627"), "Amiri");
        Expect("CourierNew: of fixed pitch", Found(new DocumentFont("CourierNew"), "Report"), "JetBrains Mono");
        Expect("Verdana: the font made to its widths", Found(new DocumentFont("Verdana"), "Report"), "DejaVu Sans");
        Expect("an unknown sans", Found(new DocumentFont("Quarterly") { Serif = false, FixedPitch = false, Script = false }, "Report"), "DejaVu Sans");
        Expect("a character no font has", Found(new DocumentFont("Verdana"), "\U0001F9EA"), "none");
        Expect("asked with no characters, a font that is not there", Found(new DocumentFont("Verdana"), ""), "none");

        // The font names: the family without its style's words, bold and italic told.
        foreach (var (name, family, bold, italic) in ((string, string, bool, bool)[])[("ABCDEF+TimesNewRomanPS-BoldItalicMT", "timesnewroman", true, true), ("Times New Roman,Bold", "timesnewroman", true, false),
                     ("ArialMT", "arial", false, false), ("Arial-Black", "arialblack", true, false), ("Helvetica-Oblique", "helvetica", false, true)])
        {
            var parts = FontNameParts.Of(name);
            if ((parts.Family, parts.Bold, parts.Italic) != (family, bold, italic))
            {
                failures.Add($"{name}: family {parts.Family}, bold {parts.Bold}, italic {parts.Italic}");
            }
        }

        // Text with a character the font's own stand-in lacks (JetBrains Mono has no Arabic): from another face; one that
        // none has: counted, not drawn.
        byte[] program = File.ReadAllBytes(RepositoryPath("apps", "Idrak.Mobile", "Resources", "Fonts", "JetBrainsMono-Regular.ttf"));
        Check(FontFormats.Read(program, "JetBrainsMono-Regular.ttf").Single().Glyph(0x0645) == 0, "JetBrains Mono has no Arabic letter (what the case is about)");
        var page = new DocumentPage(0, 200f, 40f) { Runs = [FontRun("A\u0645B\U0001F9EA", new DocumentFont("CourierNew"), 10f, 30f, 20f, 0.6f)] };
        var context = new DrawContext(new DocumentDrawOptions { Fonts = folders[0], MachineFonts = false });
        var run = new DocumentStandIns(page, context).Of(page.Runs[0]);
        var faces = run.Glyphs.Select(g => g.Face.Family).ToList();
        if (run.Glyphs.Count != 3 || faces[0] != "JetBrains Mono" || faces[2] != "JetBrains Mono" || faces[1] == "JetBrains Mono" || !run.Lost.SequenceEqual([0x1F9EA]) || run.Glyphs.Any(g => g.Glyph == 0))
        {
            failures.Add($"a run of two scripts and a character no font has: {string.Join(", ", run.Glyphs.Select(g => $"{g.Face.Family} {g.Glyph}"))}; lost {string.Join(" ", run.Lost.Select(c => $"U+{c:X4}"))}");
        }

        var drawing = DocumentPageDrawers.Draw(page, new DocumentDrawOptions { Fonts = folders[0], MachineFonts = false });
        if (drawing.Issues.Count(i => i.Kind == DocumentIssue.SubstitutedFont) != 1 || !drawing.Issues.Any(i => i.Kind == DocumentIssue.MissingFont && i.Detail.Contains("U+1F9EA", StringComparison.Ordinal)))
        {
            failures.Add($"its issues: {FontIssues(drawing.Issues)}");
        }

        // A font of signs of its own, with nothing to say what they are: not drawn with another font's letters.
        byte[] signs = FontPage("(ABC) Tj", "<< /Type /Font /Subtype /TrueType /BaseFont /OrnamentsOfOurs /FirstChar 65 /LastChar 67 /Widths [900 900 900] /FontDescriptor 6 0 R >>",
            "<< /Type /FontDescriptor /FontName /OrnamentsOfOurs /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 >>");
        var (pixels, issues) = FontDrawn(signs, folders[0]);
        if (!pixels.All(v => v == 255) || issues.Count != 1 || issues[0].Kind != DocumentIssue.MissingFont || !issues[0].Detail.Contains("signs", StringComparison.Ordinal))
        {
            failures.Add($"a font of signs of its own: {pixels.Count(v => v < 255)} pixels drawn; {FontIssues(issues)}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    // A run of `text` in a font with no face, one glyph a character, each `advance` ems wide.
    private static DocumentTextRun FontRun(string text, DocumentFont font, float x, float baseline, float size, float advance)
    {
        string[] texts = [.. text.EnumerateRunes().Select(r => r.ToString())];
        var glyphs = texts.Select((_, i) => new DocumentGlyph(i + 1, x + i * advance * size, baseline, advance * size)).ToArray();
        return new DocumentTextRun(text, new DocumentBox(x, baseline - size, texts.Length * advance * size, size), size)
        {
            Font = font.Name, FontInfo = font, Glyphs = glyphs, GlyphTexts = texts, Baseline = baseline, Colour = DocumentColour.Black,
        };
    }

    private static void PdfFontsSigns(Device device)
    {
        CpuOnly(device);
        var options = new DocumentDrawOptions { Fonts = FontFolder(), MachineFonts = false, PixelsPerPoint = 4f, Colour = DocumentDrawColour.Grey };
        var font = new DocumentFont("Verdana");
        var page = new DocumentPage(0, 200f, 40f) { Runs = [FontRun("..-\u2022il", font, 10f, 30f, 20f, 0.8f)] };
        var glyphs = new DocumentStandIns(page, new DrawContext(options)).Of(page.Runs[0]).Glyphs;
        Check(glyphs.Count == 6, $"{glyphs.Count} glyphs of 6");
        for (int i = 0; i < 4; i++)
        {
            float own = glyphs[i].Face.Advance(glyphs[i].Glyph) / (float)glyphs[i].Face.Metrics.UnitsPerEm, left = (glyphs[i].X - (10f + i * 16f)) / 20f;
            Check(glyphs[i].Stretch <= 1f && MathF.Abs(left - (0.8f - own * glyphs[i].Stretch) / 2f) < 1e-4f, $"sign {i} (own width {own}): stretched {glyphs[i].Stretch}, {left} ems from its place's left (in the middle expected)");
        }

        for (int i = 4; i < 6; i++)
        {
            Check(glyphs[i].Stretch == options.MaxSubstituteStretch, $"letter {i}, narrower than its place: stretched {glyphs[i].Stretch}, at most {options.MaxSubstituteStretch}");
        }

        // The dot as drawn is as wide as it is high (the face's dot is a square), not a tall diamond.
        var image = DocumentPageDrawers.Draw(new DocumentPage(0, 200f, 40f) { Runs = [FontRun(".", font, 10f, 30f, 40f, 0.25f)] }, options).Image;
        int width = 0, height = 0;
        for (int x = 0; x < image.Width; x++)
        {
            width += Enumerable.Range(0, image.Height).Any(y => PdfPixel(image, 0, x, y) < 128) ? 1 : 0;
        }

        for (int y = 0; y < image.Height; y++)
        {
            height += Enumerable.Range(0, image.Width).Any(x => PdfPixel(image, 0, x, y) < 128) ? 1 : 0;
        }

        Check(width >= 8 && height >= 8 && (float)width / height is > 0.7f and < 1.4f, $"a dot {width} pixels wide and {height} high");
    }

    private static void PdfFontsArabic(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var options = new DocumentDrawOptions { Fonts = folder, MachineFonts = false };
        const string Word = "\u0645\u0631\u062D\u0628\u0627";                    // "welcome"
        var amiri = FontFormats.Read(Path.Combine(folder, "amiri.ttf")).Single();
        var shaped = TextShapers.Shape(amiri, Word, new TextRun(0, Word.Length, "Arab", RightToLeft: true) { Clusters = TextClusters.Characters });
        Check(shaped.Length == Word.Length && shaped.Select(g => g.Cluster).Distinct().Count() == Word.Length && shaped.Any(g => g.Glyph != amiri.Glyph(Word[g.Cluster])),
            $"the word in Amiri: {shaped.Length} glyphs, one a letter, joined (what the case is about)");

        // The document's letters from left to right (the word's last first), each at the shaped glyph's place and width; a
        // letter a run, then all in one run.
        const float Size = 20f;
        float unit = Size / amiri.Metrics.UnitsPerEm, x = 30f;
        var places = new List<(string Text, float X, float Advance, int Glyph)>();
        foreach (var g in shaped)
        {
            places.Add((Word[g.Cluster].ToString(), x, g.XAdvance * unit, g.Glyph));
            x += g.XAdvance * unit;
        }

        DocumentFont Font() => new("Amiri-Regular");
        DocumentTextRun Run(DocumentFont font, IEnumerable<(string Text, float X, float Advance, int Glyph)> letters)
        {
            var list = letters.ToList();
            return new DocumentTextRun(string.Concat(list.Select(l => l.Text)), new DocumentBox(list[0].X, 10f, list[^1].X + list[^1].Advance - list[0].X, Size), Size)
            {
                Font = font.Name, FontInfo = font, Baseline = 30f, Glyphs = list.Select((l, i) => new DocumentGlyph(i + 1, l.X, 30f, l.Advance)).ToArray(), GlyphTexts = [.. list.Select(l => l.Text)],
            };
        }

        var one = Font();
        foreach (var (what, page) in new (string, DocumentPage)[]
                 {
                     ("a letter a run", new DocumentPage(0, 200f, 50f) { Runs = [.. places.Select(p => Run(one, [p]))] }),
                     ("a letter a run, stored in the order it is read", new DocumentPage(0, 200f, 50f) { Runs = [.. places.AsEnumerable().Reverse().Select(p => Run(one, [p]))] }),
                     ("one run", new DocumentPage(0, 200f, 50f) { Runs = [Run(one, places)] }),
                 })
        {
            var standIns = new DocumentStandIns(page, new DrawContext(options));
            var drawn = page.Runs.SelectMany(r => standIns.Of(r).Glyphs).OrderBy(g => g.X).ToList();
            var expected = places.Select((p, i) => (p.Glyph, X: p.X + shaped[i].XOffset * unit)).OrderBy(p => p.X).ToList();
            Check(drawn.Count == expected.Count && drawn.Zip(expected).All(p => p.First.Glyph == p.Second.Glyph && MathF.Abs(p.First.X - p.Second.X) < 0.05f && p.First.Face.Family.StartsWith("Amiri", StringComparison.Ordinal)),
                $"{what}: glyphs {string.Join(", ", drawn.Select(g => string.Create(CultureInfo.InvariantCulture, $"{g.Glyph} at {g.X:F2}")))}, shaping gives {string.Join(", ", expected.Select(g => string.Create(CultureInfo.InvariantCulture, $"{g.Glyph} at {g.X:F2}")))}");
        }

        // Two words with a gap between them do not join across it.
        var apart = places.Select((p, i) => i < 2 ? p : p with { X = p.X + 0.3f * Size }).ToList();
        var gap = new DocumentPage(0, 200f, 50f) { Runs = [.. apart.Select(p => Run(one, [p]))] };
        var parted = new DocumentStandIns(gap, new DrawContext(options));
        Check(!gap.Runs.SelectMany(r => parted.Of(r).Glyphs).OrderBy(g => g.X).Select(g => g.Glyph).SequenceEqual(places.Select(p => p.Glyph)), "letters with a gap between them are not joined across it");
    }

    private static void PdfFontsCMaps(Device device)
    {
        CpuOnly(device);
        var failures = new List<string>();
        foreach (var (name, codes, expected) in new (string, string, string)[]
                 {
                     ("90ms-RKSJ-H", "<82A0414282A2>", "\u3042AB\u3044"), ("GBK-EUC-H", "<C4E341BAC3>", "\u4F60A\u597D"), ("UniGB-UCS2-H", "<4F600041597D>", "\u4F60A\u597D"),
                     ("UniJIS-UTF16-H", "<D842DFB70041>", "\U00020BB7A"), ("ETen-B5-H", "<A7DA41>", "\u6211A"),
                 })
        {
            byte[] pdf = FontPage($"{codes} Tj", $"<< /Type /Font /Subtype /Type0 /BaseFont /Unavailable /Encoding /{name} /DescendantFonts [6 0 R] >>",
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Unavailable /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> /DW 1000 /FontDescriptor 7 0 R >>",
                "<< /Type /FontDescriptor /FontName /Unavailable /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 >>");
            using var document = DocumentFormats.Open(pdf.AsMemory(), "cmap.pdf");
            var page = document.ReadPage(0, DocumentParts.Text | DocumentParts.Glyphs);
            string text = string.Concat(page.Runs.Select(r => r.Text));
            if (text != expected || page.Issues.Any(i => i.Kind is DocumentIssue.NotSupported or DocumentIssue.UnmappedGlyphs))
            {
                failures.Add($"{name}: \"{text}\", expected \"{expected}\"; {FontIssues(page.Issues)}");
            }
        }

        // Wingdings with no encoding: its codes are its signs (a check mark, a small square), not the letters.
        byte[] wingdings = FontPage("<FCA7> Tj", "<< /Type /Font /Subtype /TrueType /BaseFont /Wingdings-Regular /FirstChar 167 /LastChar 252 /Widths [] /FontDescriptor 6 0 R >>",
            "<< /Type /FontDescriptor /FontName /Wingdings-Regular /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 >>");
        using (var document = DocumentFormats.Open(wingdings.AsMemory(), "wingdings.pdf"))
        {
            string text = string.Concat(document.ReadPage(0, DocumentParts.Text).Runs.Select(r => r.Text));
            if (text != "\u2713\u25AA")
            {
                failures.Add($"Wingdings FC and A7: \"{text}\", expected a check mark and a small square");
            }
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    // ---- the document's fonts ------------------------------------------------------------------------------------------------

    // A PDF of two pages sharing an embedded subset with no character map (its characters in /ToUnicode) and naming a
    // standard font that is not embedded; the subset's licence bits are `rights`.
    internal static byte[] FontListedPdf(int rights)
    {
        byte[] whole = File.ReadAllBytes(FontData("dejavu-sans-subset.ttf"));
        var face = SubsetFace();
        byte[] program = FontRebuilt(whole, (tag, bytes) =>
        {
            if (tag == "OS/2")
            {
                BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(8), (ushort)rights);
            }

            return tag is "cmap" or "name" or "post" or "GSUB" or "GPOS" or "GDEF" or "kern" ? null : bytes;
        });
        var letters = FontLetters.Where(c => c != ' ').Distinct().ToList();
        string map = $"/CIDInit /ProcSet findresource begin 12 dict begin begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange {letters.Count} beginbfchar "
                     + string.Join(' ', letters.Select(c => $"<{face.Glyph(c):X4}> <{(int)c:X4}>")) + " endbfchar endcmap end end";
        string content = $"BT /F1 24 Tf 10 15 Td {FontGlyphIds(face, FontLetters)} ET BT /F2 10 Tf 10 5 Td (page) Tj ET";
        return PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /MediaBox [0 0 240 50] /Resources << /Font << /F1 6 0 R /F2 11 0 R >> >> >>",
            "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>",
            "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>",
            PdfHandMadeStream("", Encoding.ASCII.GetBytes(content)),
            "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Sample-Regular /Encoding /Identity-H /DescendantFonts [7 0 R] /ToUnicode 10 0 R >>",
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample-Regular /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 /FontDescriptor 8 0 R >>",
            "<< /Type /FontDescriptor /FontName /ABCDEF+Sample-Regular /Flags 4 /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 /StemV 80 /FontFile2 9 0 R >>",
            FontStream(program),
            PdfHandMadeStream("", Encoding.ASCII.GetBytes(map)),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        ]);
    }

    private static void PdfFontsListed(Device device)
    {
        CpuOnly(device);
        using var document = DocumentFormats.Open(FontListedPdf(rights: 4).AsMemory(), "listed.pdf");
        var pages = new List<int>();
        var fonts = document.ReadFonts(new InlineProgress(pages));
        Check(fonts.Count == 2 && pages.SequenceEqual([1, 2]), $"{fonts.Count} fonts of 2 ({string.Join(", ", fonts)}), progress {string.Join(" ", pages)}");
        var sample = fonts[0];
        var letters = FontLetters.Where(c => c != ' ').Distinct().Order().ToArray();
        Check(sample is { BareName: "Sample-Regular", Embedded: true, Problem: null, EmbeddingRights: 4 } && sample.Kind.Contains("CIDFontType2", StringComparison.Ordinal)
              && sample.Glyphs.Where(g => g.Text.Length > 0).Select(g => g.Text[0]).Order().SequenceEqual(letters), $"the subset: {sample}, rights {sample.EmbeddingRights}, characters {string.Concat(sample.Glyphs.Select(g => g.Text))}");
        Check(fonts[1] is { Embedded: false, Face: null, Problem: null, Weight: 700, FixedPitch: false } && fonts[1].MappedFace() is null, $"the standard font: {fonts[1]}");

        // Written as a font file, read back by the characters.
        var source = SubsetFace();
        var mapped = sample.MappedFace()!;
        string path = Path.Combine(PdfDrawnFolder(), "sample-regular.ttf");
        FontWriters.Save(mapped, path);
        var back = FontFormats.Read(path).Single();
        var failures = new List<string>();
        foreach (char c in letters)
        {
            var expected = source.Outline(source.Glyph(c));
            int glyph = back.Glyph(c);
            var got = back.Outline(glyph);
            if (glyph == 0 || !got.Verbs.Span.SequenceEqual(expected.Verbs.Span) || !got.Points.Span.SequenceEqual(expected.Points.Span) || back.Advance(glyph) != source.Advance(source.Glyph(c)))
            {
                failures.Add($"'{c}': glyph {glyph}, {got.Verbs.Length} verbs of {expected.Verbs.Length}, advance {back.Advance(glyph)} of {source.Advance(source.Glyph(c))}");
            }
        }

        Check(failures.Count == 0 && back.Family.StartsWith("Sample", StringComparison.Ordinal) && back.Glyph('z') == 0, $"{back.Family}: {string.Join("; ", failures)}");
    }

    private sealed class InlineProgress(List<int> pages) : IProgress<(int Pages, int Of)>
    {
        public void Report((int Pages, int Of) value) => pages.Add(value.Pages);
    }

    // ---- annotations ---------------------------------------------------------------------------------------------------------

    private static void PdfDrawAnnotationFlags(Device device)
    {
        CpuOnly(device);
        DocumentAnnotation Square(int place, DocumentAnnotationFlags flags, string kind = DocumentAnnotationKinds.Square) => new(kind, 0, new DocumentBox(10 + 20 * place, 10, 10, 10))
        {
            Flags = flags, InteriorColour = DocumentColour.Rgb(1f, 0f, 0f), Colour = DocumentColour.Rgb(1f, 0f, 0f),
        };

        var page = new DocumentPage(0, 140f, 30f)
        {
            Annotations =
            [
                Square(0, DocumentAnnotationFlags.None), Square(1, DocumentAnnotationFlags.Print), Square(2, DocumentAnnotationFlags.Hidden | DocumentAnnotationFlags.Print),
                Square(3, DocumentAnnotationFlags.NoView | DocumentAnnotationFlags.Print), Square(4, DocumentAnnotationFlags.NoView),
                Square(5, DocumentAnnotationFlags.None, DocumentAnnotationKinds.Stamp),
            ],
        };
        string Drawn(DocumentDrawOptions options)
        {
            var image = DocumentPageDrawers.Draw(page, options with { PixelsPerPoint = 1f }).Image;
            return string.Concat(Enumerable.Range(0, 6).Select(i => PdfPixel(image, 0, 15 + 20 * i, 15) > 200 && PdfPixel(image, 1, 15 + 20 * i, 15) < 60 ? '#' : '.'));
        }

        string? before = Environment.GetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable);
        try
        {
            Environment.SetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable, null);
            string screen = Drawn(new DocumentDrawOptions()), printed = Drawn(new DocumentDrawOptions { Printed = true }), none = Drawn(new DocumentDrawOptions { Parts = DocumentParts.Text | DocumentParts.Images | DocumentParts.Paths });
            Check(screen == "##...#" && printed == ".#.#.." && none == "......", $"plain, print, hidden, print only, not for view, a stamp: on screen {screen}, printed {printed}, left out {none}");
            Environment.SetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable, "off");
            string off = Drawn(new DocumentDrawOptions());
            Environment.SetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable, "print");
            string print = Drawn(new DocumentDrawOptions());
            Check(off == "......" && print == ".#.#..", $"{DocumentDrawOptions.AnnotationsVariable}: off {off}, print {print}");
            Environment.SetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable, "sometimes");
            string message = "";
            try
            {
                _ = new DocumentDrawOptions();
            }
            catch (ArgumentException e)
            {
                message = e.Message;
            }

            Check(message.Contains(DocumentDrawOptions.AnnotationsVariable, StringComparison.Ordinal), $"a value it does not take: \"{message}\"");
        }
        finally
        {
            Environment.SetEnvironmentVariable(DocumentDrawOptions.AnnotationsVariable, before);
        }
    }

    private sealed class OneFaceMatcher(string name, IFontFace face) : IDocumentFontMatcher
    {
        public string Name => name;

        public string Summary => "one face, whatever is asked";

        public DocumentStandIn? Match(DocumentStandInRequest request) => request.Text.Length == 0 ? null : new DocumentStandIn(face, false);
    }

    private static void PdfFontsMatcher(Device device)
    {
        CpuOnly(device);
        string folder = FontFolder();
        var mono = FontFormats.Read(Path.Combine(folder, "JetBrainsMono-Regular.ttf")).Single();
        var page = new DocumentPage(0, 200f, 40f) { Runs = [FontRun("Report", new DocumentFont("Verdana"), 10f, 30f, 20f, 0.6f)] };
        string Faces(DocumentDrawOptions options) => DocumentPageDrawers.Draw(page, options).Issues.Single(i => i.Kind == DocumentIssue.SubstitutedFont).Detail;
        var options = new DocumentDrawOptions { Fonts = folder, MachineFonts = false };
        Check(Faces(options).Contains("DejaVu Sans", StringComparison.Ordinal), $"the library's matcher: {Faces(options)}");
        DocumentFontMatchers.Register(new OneFaceMatcher("one-face", mono));
        try
        {
            Check(Faces(options with { FontMatcher = "one-face" }).Contains("JetBrains Mono", StringComparison.Ordinal), $"a matcher named by the options: {Faces(options with { FontMatcher = "one-face" })}");
            DocumentFontMatchers.Register(new OneFaceMatcher(DocumentFontMatchers.Likeness, mono));
            Check(Faces(options).Contains("JetBrains Mono", StringComparison.Ordinal) && DocumentFontMatchers.Origin(DocumentFontMatchers.Likeness) != Overrides.Library, "an app's matcher in the library's place");
        }
        finally
        {
            DocumentFontMatchers.Unregister("one-face");
            DocumentFontMatchers.Unregister(DocumentFontMatchers.Likeness);
        }

        Check(Faces(options).Contains("DejaVu Sans", StringComparison.Ordinal) && DocumentFontMatchers.Origin(DocumentFontMatchers.Likeness) == Overrides.Library, "and the library's again");
        try
        {
            _ = Faces(options with { FontMatcher = "none-such" });
            Check(false, "a matcher that is not registered was used");
        }
        catch (NotRegisteredException e)
        {
            Check(e.Message.Contains("likeness", StringComparison.Ordinal), e.Message);
        }
    }
}
