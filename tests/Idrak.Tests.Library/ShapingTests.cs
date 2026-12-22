// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;
using Idrak.Imaging;
using Idrak.Imaging.Shaping;

// Plan 18, phase 2: text shaping, checked glyph for glyph against HarfBuzz 14 (uharfbuzz) on fixed strings in Arabic,
// Persian, Hebrew, Latin, Greek and Cyrillic (tools/fonts/make_font_references.py, tests/Idrak.Tests/data/fonts/shaping.json).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ShapingGroup =
    [
        ("shaping: every fixed string (Arabic joining, lam-alef, diacritics and shadda, tatweel, mirrored brackets, Persian with ZWNJ, Arabic digits, Hebrew points, Latin kerning, Greek, Cyrillic, a font without GSUB) gives HarfBuzz's glyphs, clusters, advances and offsets", ShapingMatchesHarfBuzz),
        ("shaping: real Arabic fonts with large layout tables (Amiri, Cairo and Reem Kufi, variable ones included) give HarfBuzz's glyphs, clusters, advances and offsets on 100 lines with and without harakat: marks on ligature components and on the first glyph of a multiple substitution, marks in their letter's cluster, substitution features' GPOS lookups", d => ShapingAgainst("arabic/shaping.json", TextClusters.Graphemes, new ArabicShaper())),
        ("shaping: fonts whose GPOS is extension lookups of more than one subtable (Source Sans 3's kerning, 17 pair subtables in one; Harmattan's positioning, extension lookups only) give HarfBuzz's glyphs, clusters, advances and offsets on Latin and Arabic lines: each subtable of an extension read as the one it holds, of its own type", d => ShapingAgainst("extension/shaping.json", TextClusters.Graphemes, null)),
        ("shaping: a line takes its runs' glyphs from its paragraph's shaped runs where no cluster, run or applied lookup crosses its ends, and they are the glyphs and positions of the line shaped alone: every test font, generic Latin, Arabic and mixed paragraphs (kerning pairs, harakat, hyphens and slashes, a word too long for a line), six widths", ShapingReusedLines),
        ("shaping: the bidirectional algorithm gives python-bidi's visual order for mixed paragraphs (Arabic with Latin, European and Arabic digits, separators, brackets, a URL, Hebrew, trailing spaces, RLM), each direction given and found", BidiMatchesReference),
        ("shaping: a paragraph is cut into runs of one script and one direction, spaces and punctuation taking their neighbours' script", ItemizerRuns),
        ("shaping: the shapers by script: arabic for the joining scripts, general for the others and for scripts with none of their own", ShapingByScript),
        ("shaping: an alternate substitution (GSUB type 3) takes the alternate the feature's value names, as HarfBuzz does: salt and salt=1 the first, salt=2 the second, salt=3 the third, past the last none, salt=0 off, without the feature none; a bad value is refused naming it", ShapingAlternates),
    ];

    // Every reference of the file (tools/fonts), made at HarfBuzz's character level, shaped by the library's shaper of its script.
    internal static void ShapingMatchesHarfBuzz(Device device) => ShapingAgainst("shaping.json", TextClusters.Characters, null);

    // Every reference of the file (tools/fonts) shaped by `shaper` (null: the library's of the reference's script,
    // TextLayout.Shaper) as HarfBuzz shapes it.
    internal static void ShapingAgainst(string referenceFile, TextClusters clusters, ITextShaper? shaper)
    {
        var references = JsonNode.Parse(File.ReadAllText(FontData(referenceFile)))!.AsArray();
        var faces = new Dictionary<string, IFontFace>();
        int glyphs = 0;
        foreach (var reference in references)
        {
            string file = (string)reference!["font"]!, text = (string)reference["text"]!;
            if (!faces.TryGetValue(file, out var face))
            {
                faces[file] = face = new OpenTypeFormat().Read(File.ReadAllBytes(FontData(file)), Path.GetFileNameWithoutExtension(file)).Single();
            }

            var features = reference["features"] is JsonArray f ? f.Select(x => (string)x!).ToArray() : null;
            var run = new TextRun(0, text.Length, (string)reference["script"]!, (string)reference["direction"]! == "rtl", (string?)reference["language"]) { Clusters = clusters };
            var shaped = (shaper ?? TextLayout.Shaper(run.Script)).Shape(face, text, run, features);
            var expected = reference["glyphs"]!.AsArray().Select(g => new ShapedGlyph((int)g![0]!, (int)g[1]!, (int)g[2]!, (int)g[3]!, (int)g[4]!, (int)g[5]!)).ToArray();
            string Show(IEnumerable<ShapedGlyph> list) => string.Join(" ", list.Select(g => $"{g.Glyph}@{g.Cluster}+{g.XAdvance}({g.XOffset},{g.YOffset})"));
            Check(shaped.SequenceEqual(expected), $"{text} ({run.Script}, {(run.RightToLeft ? "rtl" : "ltr")}, {file}):\n      ours      {Show(shaped)}\n      HarfBuzz  {Show(expected)}");
            glyphs += expected.Length;
        }

        Console.WriteLine($"    {references.Count} strings, {glyphs} glyphs as HarfBuzz shapes them");
    }

    // Every layout set twice, its lines' runs taken from the paragraph's shaped runs (TextLayout.ReuseShaping, the default)
    // and every line's runs shaped alone: the same lines, glyphs, clusters and positions; most line runs taken.
    internal static void ShapingReusedLines(Device device)
    {
        _ = device;
        string[] texts =
        [
            "مرحبا بكم في النشرة الأسبوعية لفريق التصميم، وفيها أخبار الأسبوع ومواعيد الاجتماعات القادمة. This week the team ships version 2.4 of the design guide (see page 12) and the new colour palette. نشكر جميع الزملاء على ملاحظاتهم حول التقرير الفني، وسنعرض النتائج في اجتماع يوم الخميس الساعة 10:30.",
            "Kerning pairs: AV AW AY Ta Te To Tr Tu Tw Ty Va Ve Vo Wa We Wo Ya Ye Yo LT LV LW LY P. F, r. y. The well-known input/output guide, an e-mail list and a state-of-the-art workshop; Typography, Wavy, AWAY, TAVERN, LATTE, FAVOUR. Pneumonoultramicroscopicsilicovolcanoconiosis is a word too long for a line.",
            "كَتَبَ الفَرِيقُ تَقْرِيرًا جَدِيدًا عَنِ المَشْرُوعِ، وسَيُرْسَلُ الدَّلِيلُ الجَدِيدُ إِلَى جَمِيعِ الأَعْضَاءِ قبل نهاية الشهر 12/2026. لا إلى الأمام، لله، اللغة، لأن، للتقنية. والاستراتيجياتالتسويقيةالجديدةللفريق كلمة أطول من سطر.",
            "Report v2.4: pages 12-14 (see example.com/news), the budget 1,250 units; الميزانية ١٢٥٠ وحدة، والاجتماع القادم في 3/4.",
        ];
        float[] widths = [60, 120, 200, 333, 517, 800];
        var files = Directory.GetFiles(FontData(""), "*.*", SearchOption.AllDirectories)
            .Where(f => f.EndsWith(".ttf", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".otf", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".ttc", StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.Ordinal).ToArray();
        long reused = 0, alone = 0;
        int faces = 0, lines = 0, glyphs = 0;
        try
        {
            foreach (string file in files)
            {
                foreach (var face in FontFiles.Read(file))
                {
                    faces++;
                    var style = new TextStyle(face, 24);
                    foreach (string text in texts)
                    {
                        foreach (float width in widths)
                        {
                            TextLayout.ReuseShaping = false;
                            var expected = TextLayout.Layout(text, style, width);
                            TextLayout.ReuseShaping = true;
                            var before = TextLayout.LineRuns;
                            var actual = TextLayout.Layout(text, style, width);
                            var after = TextLayout.LineRuns;
                            reused += after.Reused - before.Reused;
                            alone += after.Shaped - before.Shaped;
                            Check(actual.Lines.Count == expected.Lines.Count, $"{Path.GetFileName(file)} at {width} px: {actual.Lines.Count} lines reused, {expected.Lines.Count} shaped alone");
                            for (int l = 0; l < expected.Lines.Count; l++)
                            {
                                TextLine a = actual.Lines[l], e = expected.Lines[l];
                                Check(a.Text == e.Text && a.Start == e.Start && a.Width == e.Width && a.Glyphs.SequenceEqual(e.Glyphs),
                                    $"{Path.GetFileName(file)} at {width} px, line {l} \"{e.Text}\": {a.Glyphs.Count} glyphs (width {a.Width}) from the paragraph's runs, {e.Glyphs.Count} (width {e.Width}) shaped alone; first difference at {a.Glyphs.Zip(e.Glyphs).TakeWhile(z => z.First == z.Second).Count()}");
                                lines++;
                                glyphs += e.Glyphs.Count;
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            TextLayout.ReuseShaping = true;
        }

        Check(reused > alone, $"{reused} line runs taken from their paragraph's, {alone} shaped alone: most taken");
        Console.WriteLine($"    {faces} faces, {texts.Length} paragraphs, {widths.Length} widths: {lines} lines, {glyphs} glyphs the same; {reused} line runs taken from their paragraph's runs, {alone} shaped alone");
    }

    internal static void BidiMatchesReference(Device device)
    {
        var references = JsonNode.Parse(File.ReadAllText(FontData("bidi.json")))!.AsArray();
        foreach (var reference in references)
        {
            string text = (string)reference!["text"]!, expected = (string)reference["visual"]!;
            string? base_ = (string?)reference["base"];
            bool? rightToLeft = base_ switch { "L" => false, "R" => true, _ => null };
            var (levels, classes, rtl) = Idrak.Imaging.Shaping.Bidi.Resolve(text, rightToLeft);
            var (order, _) = Idrak.Imaging.Shaping.Bidi.Reorder(levels, classes, 0, text.Length, rtl);
            string visual = new([.. order.Select(i => text[i])]);
            Check(visual == expected, $"\"{text}\" ({base_ ?? "found"}): ours \"{visual}\", python-bidi \"{expected}\" (levels {string.Join("", levels)})");
        }

        Console.WriteLine($"    {references.Count} paragraphs in python-bidi's order");
    }

    internal static void ItemizerRuns(Device device)
    {
        string text = "المادة 12 من Code (2026) نظام";
        var (levels, _, rtl) = Idrak.Imaging.Shaping.Bidi.Resolve(text);
        var runs = Idrak.Imaging.Shaping.Itemizer.Runs(text, levels, 0, text.Length, "ar");
        string Show((TextRun Run, byte Level) r) => $"{text.Substring(r.Run.Start, r.Run.Length)}|{r.Run.Script}|{(r.Run.RightToLeft ? "rtl" : "ltr")}";
        var shown = runs.Select(Show).ToArray();
        Check(rtl && shown.SequenceEqual(["المادة |Arab|rtl", "12|Arab|ltr", " من |Arab|rtl", "Code (2026)|Latn|ltr", " نظام|Arab|rtl"]),
            $"runs: {string.Join(" / ", shown)}");
        Check(runs.Sum(r => r.Run.Length) == text.Length && runs.All(r => r.Run.Language == "ar"), "the runs cover the text, with its language");
    }

    internal static void ShapingByScript(Device device)
    {
        _ = device;
        Check(TextLayout.Shaper("Arab").Name == "arabic" && TextLayout.Shaper("syrc").Name == "arabic" && TextLayout.Shaper("Nkoo").Name == "arabic",
            "the joining scripts are shaped by arabic");
        Check(TextLayout.Shaper("Latn").Name == "general" && TextLayout.Shaper("Hebr").Name == "general" && TextLayout.Shaper("Xyzw").Name == "general",
            "other scripts, and scripts with no shaper of their own, by general");
    }

    internal static void ShapingAlternates(Device device)
    {
        _ = device;
        var font = SubsetFace();
        int a = font.Glyph('a'), upperA = font.Glyph('A'), upperB = font.Glyph('B'), upperC = font.Glyph('C');
        Check(a > 0 && upperA > 0 && upperB > 0 && upperC > 0, "the subset has a, A, B and C");
        var face = new WithLayout(font, AlternatesGsub(a, [upperA, upperB, upperC]));
        int Shaped(params string[]? features) => new OpenTypeShaper().Shape(face, "a", new TextRun(0, 1, "Latn", false), features).Single().Glyph;
        Check(Shaped(null) == a && Shaped("salt") == upperA && Shaped("+salt=1") == upperA && Shaped("salt=2") == upperB && Shaped("salt=3") == upperC
              && Shaped("salt=4") == a && Shaped("salt=0") == a,
            $"none, salt, salt=1, 2, 3, 4, 0: {Shaped(null)} {Shaped("salt")} {Shaped("+salt=1")} {Shaped("salt=2")} {Shaped("salt=3")} {Shaped("salt=4")} {Shaped("salt=0")} (a {a}, A {upperA}, B {upperB}, C {upperC})");
        ThrowsNaming<ArgumentException>(() => Shaped("salt=two"), "a feature value that is not a whole number", "'salt=two'");
    }

    // A GSUB of one feature, salt, for DFLT and latn: one alternate substitution (format 1) of `glyph` by `alternates`.
    private static byte[] AlternatesGsub(int glyph, int[] alternates)
    {
        ushort[] words =
        [
            1, 0, 10, 36, 50,                                                    // version 1.0; ScriptList, FeatureList, LookupList
            2, 0x4446, 0x4C54, 14, 0x6C61, 0x746E, 14,                           // ScriptList: DFLT and latn, one Script table
            4, 0, 0, 0xFFFF, 1, 0,                                               // Script: its default LangSys (salt, feature 0)
            1, 0x7361, 0x6C74, 8, 0, 1, 0,                                       // FeatureList: salt, lookup 0
            1, 4, 3, 0, 1, 8,                                                    // LookupList: one lookup, type 3, one subtable
            1, 8, 1, 14, 1, 1, (ushort)glyph,                                    // AlternateSubst 1, its coverage (the glyph)
            (ushort)alternates.Length, .. alternates.Select(g => (ushort)g),     // the AlternateSet
        ];
        var bytes = new byte[words.Length * 2];
        for (int i = 0; i < words.Length; i++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(2 * i), words[i]);
        }

        return bytes;
    }

    // A face with a GSUB of the test's own (no GDEF or GPOS), every other table and glyph the wrapped face's.
    private sealed class WithLayout(IFontFace inner, byte[] gsub) : IFontFace
    {
        public string Family => inner.Family;

        public string Style => inner.Style;

        public string Format => inner.Format;

        public FontMetrics Metrics => inner.Metrics;

        public int GlyphCount => inner.GlyphCount;

        public int Glyph(int codePoint) => inner.Glyph(codePoint);

        public int Advance(int glyph) => inner.Advance(glyph);

        public GlyphOutline Outline(int glyph) => inner.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => tag switch { "GSUB" => gsub, "GPOS" or "GDEF" => ReadOnlyMemory<byte>.Empty, _ => inner.Table(tag) };
    }
}
