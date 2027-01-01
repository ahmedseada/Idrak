// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;

// The styles a font has no file of, made from its own letters (FontVariants), and the lines drawn with a text
// (TextStyle.Decoration): on an image, in a PDF, and found again by the page measures.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] FontVariantGroup =
    [
        ("font variants: a bold has thicker strokes, an italic leans and its marks with it; the same characters, widths and joining; the font itself where it is that already; written as a file and read back the same", FontVariantsMade),
        ("font variants: a line under a text and one through it: where the font says, on the image and in the PDF, and told apart by the page measure; none where none is asked", TextDecorated),
        ("fonts: a word's own sign is used where it shows every group of the word's joined letters; one drawn without the word's first letter stands for the rest, that letter set before it; one that shows neither is not used", WordSigns),
    ];

    // A font of blocks for letters, with a sign for a word of two groups of joined letters, drawn whole, without the first, or as something else.
    private static void WordSigns(Device device)
    {
        CpuOnly(device);
        static GlyphOutline Blocks(params (float X, float Y, float Width, float Height)[] blocks) => new(
            [.. blocks.SelectMany(_ => new[] { OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close })],
            [.. blocks.SelectMany(b => new[] { b.X, b.Y, b.X, b.Y + b.Height, b.X + b.Width, b.Y + b.Height, b.X + b.Width, b.Y })]);
        const string Map = """
            {"name": "blocks", "scripts": ["arab"],
             "letters": {"U+0627": {"isol": "#1", "fina": "#1"}, "U+0644": {"isol": "#2", "init": "#3", "medi": "#4", "fina": "#2"}, "U+0647": {"isol": "#5", "fina": "#6"}},
             "ligatures": [{"feature": "liga", "components": ["U+0627", "U+0644.init", "U+0644.medi", "U+0647.fina"], "glyph": "#7"}]}
            """;
        foreach (var (sign, expected) in new (GlyphOutline, int[])[]
        {
            (Blocks((0, 0, 200, 150), (200, 0, 90, 650), (320, 0, 90, 650), (560, 0, 90, 700), (200, 750, 120, 90)), [7]), (Blocks((0, 0, 200, 150), (200, 0, 90, 650), (320, 0, 90, 650), (200, 750, 120, 90)), [7, 1]),
            (Blocks((0, 0, 500, 150)), [6, 4, 3, 1]),
        })
        {
            var font = new MadeFontFaceBuilder("Blocks", new FontMetrics(1000, 900, -300, 0));
            font.Missing(Blocks((50, 0, 400, 700)), 500);
            for (int k = 0; k < 6; k++)
            {
                font.Add(Blocks((0, 0, 200 + 20 * k, 700 - 60 * k)), 260 + 20 * k);
            }

            // (The mark over the sign is no letter.)
            font.Add(sign, 700);
            var face = FontMappers.Get("opentype").Map(font.Build(), FontMap.Parse(System.Text.Encoding.UTF8.GetBytes(Map), "blocks.map.json"), false, new FontMapDrawing { Digits = false, Marks = false, Letters = false })!;
            int[] glyphs = [.. TextLayout.Layout("\u0627\u0644\u0644\u0647", new TextStyle(face, 50), 2000).Lines[0].Glyphs.Select(g => g.Glyph)];
            Check(glyphs.SequenceEqual(expected), $"glyphs {string.Join(' ', glyphs)}, not {string.Join(' ', expected)}");
        }
    }

    private static void FontVariantsMade(Device device)
    {
        CpuOnly(device);
        foreach (var face in new[] { MeasuredBodyFont(), ShapeArabicFace.Value })
        {
            var (bold, italic, both) = (FontVariants.Make(face, FontVariant.Bold), FontVariants.Make(face, FontVariant.Italic), FontVariants.Make(face, FontVariant.Bold | FontVariant.Italic));
            Check(FontVariants.Of(face) == FontVariant.Regular && FontVariants.Of(bold) == FontVariant.Bold && FontVariants.Of(italic) == FontVariant.Italic && FontVariants.Of(both) == (FontVariant.Bold | FontVariant.Italic),
                $"{face.Family}: {FontVariants.Of(face)}, {FontVariants.Of(bold)}, {FontVariants.Of(italic)}, {FontVariants.Of(both)}");
            double own = FontVariants.StrokeOf(face), thick = FontVariants.StrokeOf(bold) / own, leaning = FontVariants.StrokeOf(italic) / own;
            Check(own is > 0.02 and < 0.15 && thick is > 1.3 and < 1.6 && leaning is > 0.9 and < 1.1, $"{face.Family}: strokes of {own:0.000}, the bold's x{thick:0.00}, the italic's x{leaning:0.00}");
            Check(ReferenceEquals(FontVariants.Make(face, FontVariant.Regular), face) && ReferenceEquals(FontVariants.Make(bold, FontVariant.Bold), bold) && ReferenceEquals(FontVariants.Make(face, FontVariant.Bold), bold), "made once, and not where it is so already");
            Check(FontVariants.Make(bold, FontVariant.Bold | FontVariant.Italic) is { Style: "Bold Italic" } && bold is { Style: "Bold" } && bold.Family == face.Family && bold.GlyphCount == face.GlyphCount, "its names and its glyphs");

            // The same text takes the same room, and each glyph stands where it did; on the italic, the higher the further right.
            string text = ReferenceEquals(face, ShapeArabicFace.Value) ? "\u0642\u064E\u0631\u0651\u064E\u0631\u064E \u0627\u0644\u0645\u062C\u0644\u0633" : "Handing over the e\u0301lan";
            var (set, strong, leant) = (TextLayout.Layout(text, new TextStyle(face, 40), 2000).Lines[0], TextLayout.Layout(text, new TextStyle(bold, 40), 2000).Lines[0], TextLayout.Layout(text, new TextStyle(italic, 40), 2000).Lines[0]);
            Check(strong.Width == set.Width && leant.Width == set.Width && strong.Glyphs.Select(g => (g.Glyph, g.X, g.Y)).SequenceEqual(set.Glyphs.Select(g => (g.Glyph, g.X, g.Y))) && leant.Glyphs.Select(g => g.Glyph).SequenceEqual(set.Glyphs.Select(g => g.Glyph)),
                $"{face.Family}: set the same");
            foreach (var (was, now) in set.Glyphs.Zip(leant.Glyphs))
            {
                Check(Math.Abs(now.Y - was.Y) < 0.05f && Math.Abs(now.X - was.X - 0.21f * (set.Baseline - was.Y)) < 0.12f, $"{face.Family}: a mark at {was.X:0.00},{was.Y - set.Baseline:0.00} leans to {now.X:0.00}");
            }

            // Written and read back: the same style, the same outlines to the unit.
            var file = new MemoryStream();
            FontWriters.Get("truetype").Write(both, file, new FontWriteOptions());
            var read = FontFormats.Read(file.ToArray(), "made.ttf").Single();
            Check(read.Family == face.Family && read.Style == "Bold Italic" && FontVariants.Of(read) == FontVariants.Of(both) && read.GlyphCount == face.GlyphCount && Math.Abs(FontVariants.StrokeOf(read) / FontVariants.StrokeOf(both) - 1) < 0.02,
                $"read back: {read.Family} {read.Style}, {FontVariants.Of(read)}, strokes {FontVariants.StrokeOf(read):0.0000} of {FontVariants.StrokeOf(both):0.0000}");
        }

        Throws<ArgumentOutOfRangeException>(() => new FontVariantSettings { Bolder = 0.5 }, "thinner than itself");
        Throws<ArgumentOutOfRangeException>(() => new FontVariantSettings { Slant = 2 }, "leaning past a half turn");
        Throws<ArgumentOutOfRangeException>(() => FontVariants.Make(MeasuredBodyFont(), (FontVariant)8), "no such style");
    }

    private static void TextDecorated(Device device)
    {
        CpuOnly(device);
        var face = MeasuredBodyFont();
        const int Width = 700, Height = 120;
        float[] Drawn(TextDecoration decoration)
        {
            float[] ink = new float[Width * Height];
            TextRenderer.Draw(TextLayout.Layout("Lines of some words", new TextStyle(face, 50) { Decoration = decoration }, 690), 5, 20, ink, Width, Height);
            return ink;
        }

        // The rows of an image nearly all ink across the text.
        float[] plain = Drawn(TextDecoration.None);
        var line = TextLayout.Layout("Lines of some words", new TextStyle(face, 50), 690).Lines[0];
        List<int> Full(float[] ink) => [.. Enumerable.Range(0, Height).Where(y => Enumerable.Range(6, (int)line.Width - 3).Count(x => ink[y * Width + x] > 0.5f) > 0.97 * (line.Width - 3))];
        float baseline = 20 + line.Baseline;
        var (under, through, both) = (Full(Drawn(TextDecoration.Underline)), Full(Drawn(TextDecoration.LineThrough)), Full(Drawn(TextDecoration.Underline | TextDecoration.LineThrough)));
        Check(Full(plain).Count == 0 && under.Count is >= 1 and <= 6 && under.All(y => y > baseline && y < baseline + 20) && through.Count is >= 1 and <= 6 && through.All(y => y < baseline - 8 && y > baseline - 25) && both.Count == under.Count + through.Count,
            $"baseline {baseline:0.0}: under {string.Join(' ', under)}, through {string.Join(' ', through)}");

        // A paragraph of a page says it; the others have none.
        var column = TextColumn.Set(["one line", "another"], [new PageParagraph { Decoration = TextDecoration.LineThrough }, new PageParagraph()], new TextStyle(face, 20), 400);
        Check(column.Blocks[0].Block.Style.Decoration == TextDecoration.LineThrough && column.Blocks[1].Block.Style.Decoration == TextDecoration.None, "of its paragraph alone");

        // On a document's page, a line through words is told from one under them, and from one that stands clear.
        DocumentPath Level(float x, float y, float to) => new([OutlineVerb.Move, OutlineVerb.Line], [x, y, to, y]) { Fill = DocumentFill.None, Stroke = 0.7f, StrokeColour = DocumentColour.Black };
        var page = new DocumentPage(0, 595, 842) { Runs = [.. SetLines(70, 100, 300, 1, 17, 12), .. SetLines(70, 200, 300, 1, 17, 12), .. SetLines(70, 300, 300, 1, 17, 12)], Paths = [Level(70, 96.5f, 370), Level(70, 202, 370), Level(70, 340, 370)] };
        var rows = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Drawn, page), "shapes");
        string[] kinds = [.. Enumerable.Range(0, rows.Count).OrderBy(r => rows.Value(r, "y").Number).Select(r => rows.Value(r, "kind").Or(""))];
        Check(kinds is ["strike", "underline", "rule"], $"{string.Join(", ", kinds)}: {rows}");
    }
}
