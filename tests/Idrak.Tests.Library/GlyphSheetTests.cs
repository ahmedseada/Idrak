// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;

// The glyph sheet: the characters it asks for as data, its page mark, the blank page, and the filled page read back by the
// glyph source "sheet". Pages are filled without a person: a repository font's glyphs (hand styles among them) drawn into
// the cells as ink, with glyph poses for second fills, then turned, tilted, photographed, faxed; every glyph found is
// compared with what was drawn, by label, place and outline.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GlyphSheetGroup =
    [
        ("glyph sheet: character sets are data: the built-in ones by name and code, a set of the test's own from JSON and from plain text, wrong files refused naming the key and what is valid; a list names sets with their times and tells itself from another by its number", CharacterSetData),
        ("glyph sheet: the page mark keeps a layout, page number and sets and gives them back; up to 12 wrong bytes are mended, more are refused rather than misread", GlyphSheetMarks),
        ("glyph sheet: the shared perspective helper: a page turned, seen at an angle and curled has the same bytes as the method written out as loops; a homography fitted to many points finds the one they came from", SharedWarp),
        ("glyph sheet: its settings are read in any case and refused naming the key or the range; cells fill each set's own direction and pages follow; a page draws its labels in the fonts given and names those none has; the same page as vectors in a PDF searches", GlyphSheetPages),
        ("glyph sheet: sheet is the library's source (registered by default, its keys); its options are refused naming the key or the range; what is no sheet, a sheet of characters not given and the wrong characters are said in words", SheetSourceRegistry),
        ("glyph sheet: filled with DejaVu, Amiri and two hand fonts and read back as drawn: every glyph found under its label, in place to a pixel, its outline and baseline within a hundredth of the size; empty cells named; the first and a warm page's time measured", SheetReadBack),
        ("glyph sheet: read through scan looks (an office scan, upside down, sideways, tilted on a desk, uneven light and shadow, a curled page, low resolution, a hard black and white copy): every glyph found under its label, its outline within the stated distance", SheetScanLooks),
        ("glyph sheet: pages put through a scanning app's filter (local contrast raised, sharpened with a halo, the faint lines dark, uneven and broken, bent a little, JPEG) at three strengths: every cell read, each glyph the shape that was written, no printed line left on it", SheetFilteredScans),
        ("glyph sheet: pages photographed at an angle, dim and unevenly lit, bent, their black printed grey: the four corner marks and every cell's corner found, every cell read as written; and pages of one sheet read alike when one is a photo and one came out of a filter", SheetPhotos),
        ("glyph sheet: pages with only a few cells written in, and with none: just those are read and nothing else, from filtered pages and photos", SheetFewCells),
        ("glyph sheet: the sheets printed before (digits, letters and marks; every set) are still their lists: the same sets under the same numbers, the same page marks to the bit, and each page filled in and read back untold", SheetPrintedBefore),
        ("glyph sheet: a mark the label fonts lack is drawn in the pen of the font that has its place, or shown on a letter that carries it where that font may not be changed; only then its code; the cells and the page mark are the same either way", SheetMarkLabels),
        ("glyph sheet: pens across the guides: strokes over every line keep their width and stay whole; a coloured pen told from black print; a pencil's grey", SheetPens),
        ("glyph sheet: a missing corner (each in turn), a page mark that cannot be read, cells empty, filled over and run into their neighbour: read or left out by name, with the reason", SheetTroubles),
        ("glyph sheet: the suite passes on sheet (letters, joined forms and marks; its defaults and other settings)", SheetSuite),
        ("glyph sheet: a font made of a filled sheet of joined letters and marks sets a generic line with every vowel mark over or under its own letter, clear of its ink", SheetFontMarks),
    ];

    // What was written in a cell: its label, the outlines drawn (font units, y up), each at a scale and place on the page,
    // and the place of its line and its size, in the page's pixels.
    internal sealed record WrittenCell(string Text, string? Form, IReadOnlyList<(GlyphOutline Outline, float Scale, float X, float Y)> Parts, float Baseline, float Size)
    {
        public PixelBox Box()
        {
            float x0 = float.MaxValue, y0 = float.MaxValue, x1 = float.MinValue, y1 = float.MinValue;
            foreach (var (outline, scale, x, y) in Parts)
            {
                var b = outline.Bounds();
                (x0, x1) = (Math.Min(x0, x + b.MinX * scale), Math.Max(x1, x + b.MaxX * scale));
                (y0, y1) = (Math.Min(y0, y - b.MaxY * scale), Math.Max(y1, y - b.MinY * scale));
            }

            int left = (int)MathF.Floor(x0), top = (int)MathF.Floor(y0);
            return new PixelBox(left, top, (int)MathF.Ceiling(x1) - left, (int)MathF.Ceiling(y1) - top);
        }
    }

    internal static string SheetFolder() => Directory.CreateDirectory(Path.Combine(TestPaths.Root ?? Path.GetTempPath(), "test-output", "fonts", "sheet")).FullName;

    internal static IFontFace HandFace(string name) => FontFormats.Read(FontData(name)).Single();

    // An item written with a font: its glyphs placed around the middle of the baseline, in shares of the em (x right, y
    // down); null when the font lacks it. A joined form is shaped between joiners, a mark on a joining stroke whose middle
    // is the cell's.
    internal static List<(GlyphOutline Outline, float X, float Y)>? Written(IFontFace font, CharacterSetItem item)
    {
        if (item.Text.EnumerateRunes().Any(r => font.Glyph(r.Value) == 0))
        {
            return null;
        }

        const string Tatweel = "\u0640";
        bool mark = item.Carrier.Count > 0, joined = item.Form is not null || mark;
        string text = mark ? Tatweel + item.Text : (item.Form is "medi" or "fina" ? Zwj.ToString() : "") + item.Text + (item.Form is "init" or "medi" ? Zwj.ToString() : "");
        if (mark && font.Glyph(0x640) == 0)
        {
            return null;
        }

        bool rtl = joined || item.Text.EnumerateRunes().First().Value is >= 0x600 and < 0x700;
        var shaped = TextShapers.Shape(font, text, new TextRun(0, text.Length, rtl ? "Arab" : "Latn", rtl) { Clusters = TextClusters.Characters });
        float upem = font.Metrics.UnitsPerEm, pen = 0, least = float.MaxValue, most = float.MinValue;
        var parts = new List<(GlyphOutline, float, float)>();
        float stroke = 0;
        foreach (var g in shaped)
        {
            var outline = font.Outline(g.Glyph);
            bool carrier = mark && g.Cluster == 0;                             // the stroke, whichever glyph the font draws it with
            if (carrier)
            {
                stroke = pen + g.XAdvance / 2f;
            }
            else if (!outline.IsEmpty)
            {
                var (x0, _, x1, _) = outline.Bounds();
                (least, most) = (Math.Min(least, pen + g.XOffset + x0), Math.Max(most, pen + g.XOffset + x1));
                parts.Add((outline, pen + g.XOffset, -g.YOffset));
            }

            pen += g.XAdvance;
        }

        float middle = mark ? stroke : (least + most) / 2;
        return parts.Count == 0 ? null : [.. parts.Select(p => (p.Item1, (p.Item2 - middle) / upem, p.Item3 / upem))];
    }

    // A page of a sheet filled with a font: a copy past the first in another pose (leaned and a little larger or smaller),
    // everything made smaller where it would leave its cell, as a person writes. What the font lacks is written with the
    // second font; cells neither has a glyph for, or that `skip` names, stay empty.
    internal static (ImageData Page, List<WrittenCell> Cells, List<CharacterSetItem> Empty) FillPage(GlyphSheet sheet, int page, IReadOnlyList<IFontFace> labels, IFontFace hand, float dpi = 300,
        (float R, float G, float B)? pen = null, Func<int, bool>? skip = null, Action<float[], int, int, GlyphSheet>? also = null, IFontFace? second = null, Func<ImageData, ImageData>? print = null)
    {
        // `print`: what the printer made of the blank page before anything was written on it.
        var blank = sheet.Draw(page, labels, dpi);
        blank = print?.Invoke(blank) ?? blank;
        var layout = sheet.Layout;
        float unit = sheet.PixelsPerUnit(dpi), em = layout.Size * unit;
        var cells = new List<WrittenCell>();
        var empty = new List<CharacterSetItem>();
        var ink = new float[blank.Width * blank.Height];
        var fill = OutlineRasterizers.Get();
        for (int i = 0; i < sheet.Characters.Count; i++)
        {
            var (at, column, row) = sheet.Place(i);
            if (at != page)
            {
                continue;
            }

            var (item, _, copy) = sheet.Characters.Entries[i];
            var font = second is not null && Written(hand, item) is null ? second : hand;
            float upem = font.Metrics.UnitsPerEm;
            if (skip?.Invoke(i) == true || Written(font, item) is not { } parts)
            {
                empty.Add(item);
                continue;
            }

            // The room a writer keeps to: the cell less its label and edges.
            var (cx, cy) = layout.CellCorner(column, row);
            float slant = copy == 0 ? 0 : 0.12f * (copy % 2 == 1 ? 1 : -1), size = copy == 0 ? 1f : 1f + 0.05f * (copy % 3 - 1);
            var outlines = parts.Select(p => (Outline: Slanted(p.Outline, slant), p.X, p.Y)).ToList();
            float left = 0, right = 0, top = 0, bottom = 0;
            foreach (var (outline, px, py) in outlines)
            {
                var b = outline.Bounds();
                (left, right) = (Math.Min(left, px + b.MinX / upem), Math.Max(right, px + b.MaxX / upem));
                (top, bottom) = (Math.Max(top, b.MaxY / upem - py), Math.Max(bottom, py - b.MinY / upem));
            }

            float side = (layout.CellWidth / 2 - 0.8f) / layout.Size, above = (layout.Baseline - 0.55f * layout.LabelHeight) / layout.Size, below = (layout.CellHeight - layout.Baseline - 0.8f) / layout.Size;
            float fit = Math.Min(size, Math.Min(side / Math.Max(right, -left), Math.Min(above / Math.Max(1e-3f, top), below / Math.Max(1e-3f, bottom))));
            var (x, y) = sheet.ToPixels(cx + layout.CellWidth / 2, cy + layout.Baseline, dpi);
            var placed = outlines.Select(o => (o.Outline, em * fit / upem, x + o.X * em * fit, y + o.Y * em * fit)).ToList();
            foreach (var (outline, scale, ox, oy) in placed)
            {
                fill.Fill(outline, scale, ox, oy, ink, blank.Width, blank.Height);
            }

            cells.Add(new WrittenCell(item.Text, item.Form, placed, y, em));
        }

        also?.Invoke(ink, blank.Width, blank.Height, sheet);
        return (Inked(blank, ink, pen ?? (0.1f, 0.1f, 0.12f)), cells, empty);
    }

    // Ink laid over a page, in the pen's colour (grey for a grey pen), at a scan's 8-bit levels.
    internal static ImageData Inked(ImageData page, float[] ink, (float R, float G, float B) pen)
    {
        int size = page.Width * page.Height;
        bool grey = Math.Abs(pen.R - pen.G) < 0.05f && Math.Abs(pen.G - pen.B) < 0.05f;
        float[] colours = grey ? [pen.G] : [pen.R, pen.G, pen.B];
        var pixels = new float[colours.Length * size];
        var paper = page.Pixels;
        for (int c = 0; c < colours.Length; c++)
        {
            for (int i = 0; i < size; i++)
            {
                float cover = Math.Clamp(ink[i], 0, 1);
                pixels[c * size + i] = MathF.Round(255f * paper[i] * (1 - cover * (1 - colours[c]))) / 255f;
            }
        }

        return new ImageData(pixels, colours.Length, page.Height, page.Width);
    }

    // The middle of a glyph's ink across the page, each pixel weighed by its ink.
    private static float InkMiddle(LabelledGlyph glyph) => glyph.Box.X + Middle(glyph.Ink.Values.Span, glyph.Ink.Width);

    private static float DrawnMiddle(WrittenCell cell)
    {
        var box = cell.Box();
        int width = box.Width + 4, height = box.Height + 4;
        var ink = new float[width * height];
        foreach (var (outline, scale, x, y) in cell.Parts)
        {
            OutlineRasterizers.Get().Fill(outline, scale, x - box.X + 2, y - box.Y + 2, ink, width, height);
        }

        return box.X - 2 + Middle(ink, width);
    }

    private static float Middle(ReadOnlySpan<float> ink, int width)
    {
        double sum = 0, all = 0;
        for (int i = 0; i < ink.Length; i++)
        {
            double v = Math.Clamp(ink[i], 0f, 1f);
            (sum, all) = (sum + v * (i % width + 0.5), all + v);
        }

        return all > 0 ? (float)(sum / all) : width / 2f;
    }

    // How far a glyph's ink is from what was drawn, in shares of its size: every place of one's edge to the nearest of the
    // other's, the 95th percentile and the most; and how far their middles are apart in the page's pixels when both are in
    // the same page. Laid over each other by the middles of
    // their ink across and by their own baselines up and down.
    internal static (double Typical, double Most) EdgeDistance(LabelledGlyph found, WrittenCell drawn, bool asDrawn = false)
    {
        const int Pad = 12;

        // As drawn: at the size and on the line it was drawn at, not those found for it.
        var (size, baseline) = asDrawn ? (drawn.Size, drawn.Baseline) : (found.Size, found.Baseline);
        float k = size / drawn.Size;
        var box = drawn.Box();
        float shift = InkMiddle(found) - DrawnMiddle(drawn) * k;
        int top = (int)MathF.Floor(Math.Min(found.Box.Y, baseline + (box.Y - drawn.Baseline) * k)) - Pad, left = found.Box.X - Pad;
        int bottom = (int)MathF.Ceiling(Math.Max(found.Box.Bottom, baseline + (box.Bottom - drawn.Baseline) * k)) + Pad, width = found.Box.Width + 2 * Pad, height = bottom - top;
        float[] a = new float[width * height], b = new float[width * height];
        foreach (var (outline, scale, x, y) in drawn.Parts)
        {
            OutlineRasterizers.Get().Fill(outline, scale * k, x * k + shift - left, baseline + (y - drawn.Baseline) * k - top, a, width, height);
        }

        for (int y = 0; y < found.Box.Height; y++)
        {
            found.Ink.Row(y).CopyTo(b.AsSpan((found.Box.Y - top + y) * width + Pad, found.Box.Width));
        }

        var (ea, eb) = (Edge(a, width, height), Edge(b, width, height));
        if (ea.Count == 0 || eb.Count == 0)
        {
            return (1, 1);
        }

        var distances = Nearest(ea, eb).Concat(Nearest(eb, ea)).Order().ToList();
        return (distances[(int)(0.95 * (distances.Count - 1))] / size, distances[^1] / size);

        // Where coverage passes a half between neighbours, by interpolation.
        static List<(float X, float Y)> Edge(float[] v, int w, int h)
        {
            var edge = new List<(float, float)>();
            for (int y = 0; y < h - 1; y++)
            {
                for (int x = 0; x < w - 1; x++)
                {
                    float here = v[y * w + x], across = v[y * w + x + 1], down = v[(y + 1) * w + x];
                    if (here >= 0.5f != across >= 0.5f)
                    {
                        edge.Add((x + (0.5f - here) / (across - here), y));
                    }

                    if (here >= 0.5f != down >= 0.5f)
                    {
                        edge.Add((x, y + (0.5f - here) / (down - here)));
                    }
                }
            }

            return edge;
        }

        static IEnumerable<double> Nearest(List<(float X, float Y)> from, List<(float X, float Y)> to) => from.Select(p =>
        {
            float least = float.MaxValue;
            foreach (var (x, y) in to)
            {
                least = Math.Min(least, (x - p.X) * (x - p.X) + (y - p.Y) * (y - p.Y));
            }

            return Math.Sqrt(least);
        });
    }

    // A page's glyphs against what was written: the same labels in the same order (copies side by side), nothing else.
    internal static (double Typical, double Most, string Worst) Compared(string what, FoundGlyphs found, List<WrittenCell> cells, List<CharacterSetItem> empty)
    {
        var missing = cells.GroupBy(c => (c.Text, c.Form)).Where(g => found.Glyphs.Count(f => (f.Text, f.Form) == g.Key) != g.Count()).Select(g => $"{g.Key.Text} {g.Key.Form}").ToList();
        Check(found.Glyphs.Select(g => (g.Text, g.Form)).SequenceEqual(cells.Select(c => (c.Text, c.Form))),
            $"{what}: {found.Glyphs.Count} glyphs found of {cells.Count} written; not as written: {string.Join(", ", missing)}; notes: {string.Join("; ", found.Notes)}; left out: {string.Join("; ", found.LeftOut.Take(12))}");
        Check(found.LeftOut.Count == empty.Count && found.LeftOut.Zip(empty).All(p => p.First.Text == p.Second.Text && p.First.Form == p.Second.Form && p.First.Reason.StartsWith("no ink in its cell", StringComparison.Ordinal)),
            $"{what}: {found.LeftOut.Count} left out, {empty.Count} cells empty: {string.Join("; ", found.LeftOut.Take(12))}");
        double typical = 0, most = 0;
        string worst = "";
        var each = new (double Typical, double Most)[cells.Count];
        Parallel.For(0, cells.Count, i => each[i] = EdgeDistance(found.Glyphs[i], cells[i]));
        for (int i = 0; i < cells.Count; i++)
        {
            if (each[i].Most > most)
            {
                worst = $"{cells[i].Text} {cells[i].Form}";
            }

            (typical, most) = (Math.Max(typical, each[i].Typical), Math.Max(most, each[i].Most));
        }

        return (typical, most, worst);
    }

    internal static GlyphSheet SheetOf(string characters, params (string Key, string Value)[] settings) => new(CharacterList.Parse(characters), GlyphSheetOptions.Read(PageOptionsOf(settings)));

    internal static FoundGlyphs ReadSheet(ImageData page, params (string Key, string Value)[] options)
    {
        var source = GlyphSources.Get(GlyphSources.Sheet);
        return source.Find(new GlyphSourceRequest(page, null, source.Read(PageOptionsOf(options))));
    }

    internal static void CharacterSetData(Device device)
    {
        CpuOnly(device);
        string[] built = ["latin-digits", "arabic-indic-digits", "extended-arabic-indic-digits", "latin-letters", "arabic-letters", "arabic-marks", "punctuation", "arabic-punctuation"];
        Check(built.All(CharacterSets.Names.Contains) && built.All(n => CharacterSets.Origin(n) == Overrides.Library), $"the built-in sets: {CharacterSets.Describe()}");
        Check(built.Select(n => CharacterSets.Get(n).Code).Distinct().Count() == built.Length && built.All(n => ReferenceEquals(CharacterSets.WithCode(CharacterSets.Get(n).Code), CharacterSets.Get(n))),
            "each built-in set has a code of its own");
        var letters = CharacterSets.Get("ARABIC-LETTERS");
        Check(letters.RightToLeft && letters.Items.Count(i => i.Text == "\u0628") == 4 && letters.Items.Count(i => i.Text == "\u0631") == 2 && letters.Items.Count(i => i.Text == LamAlef) == 2
              && letters.Items.Single(i => i is { Text: "\u0628", Form: "medi" }).Joins.SequenceEqual(["left", "right"]), "letters in their joining forms");
        var marks = CharacterSets.Get("arabic-marks");
        Check(marks.Items.All(i => i.Carrier.Count > 0) && marks.Items.Count(i => i.Text.Length == 2) == 7 && marks.Items.Count(i => i.Text.Length == 1) == 12, "every mark on its faint letter, seven with the shadda");
        Check(CharacterSets.Get("latin-digits").Items.Count == 10 && CharacterSets.Get("latin-letters").Items.Count == 52, "digits and letters");

        const string Mine = """
            // A set of the test's own.
            { "name": "test-shapes", "code": 0, "forms": { "end": { "label": "-{0}", "joins": ["right"] } }, "carriers": { "bar": { "width": 0.1, "strokes": [[[-0.2, 0], [0.2, 0]]] } },
              "notes": { "U+0041": "first" }, "groups": [{ "characters": ["U+0041..U+0043", "x y", "U+0066 U+0069"], "forms": ["end"], "carrier": "bar" }] }
            """;
        var mine = CharacterSet.Parse(Encoding.UTF8.GetBytes(Mine), "mine.json");
        Check(mine.Items.Select(i => i.Text).SequenceEqual(["A", "B", "C", "x y", "fi"]) && mine.Items[0] is { Label: "-A", Note: "first", Form: "end" } && mine.Items[4].Codes == "U+0066+U+0069 end"
              && mine.Items[1].Carrier.Single().Width == 0.1f, $"a set from JSON: {string.Join(", ", mine.Items)}");
        var text = CharacterSet.FromText("words", "Thank you\nThank", "words.txt");
        Check(string.Concat(text.Items.Select(i => i.Text)) == "Thankyou", $"a set from text: {string.Concat(text.Items.Select(i => i.Text))}");

        void Refused(string json, params string[] says) => ThrowsNaming<InvalidDataException>(() => CharacterSet.Parse(Encoding.UTF8.GetBytes(json), "bad.json"), json, ["bad.json", .. says]);
        Refused("{ \"name\": \"a\" }", "'groups' is missing");
        Refused("{ \"name\": \"a\", \"colour\": 1, \"groups\": [] }", "'colour'", "valid: name, summary, code");
        Refused("{ \"name\": \"a b\", \"groups\": [] }", "'name'", "no space");
        Refused("{ \"name\": \"a\", \"groups\": [{ \"characters\": [\"a\"], \"forms\": [\"init\"] }] }", "groups[0].forms", "'init'");
        Refused("{ \"name\": \"a\", \"groups\": [{ \"characters\": [\"a\"], \"carrier\": \"bar\" }] }", "groups[0].carrier", "'bar'");
        Refused("{ \"name\": \"a\", \"groups\": [{ \"characters\": [\"a\", \"a\"] }] }", "twice");
        Refused("{ \"name\": \"a\", \"groups\": [{ \"characters\": [\"U+0041..U+0030\"] }] }", "the range");
        Refused("{ \"name\": \"a\", \"code\": 900, \"groups\": [] }", "'code'", "1 to 255");
        Refused("not json", "not valid JSON");

        var list = CharacterList.Parse("latin-digits*3:punctuation", 2);
        Check(list.Count == 30 + 2 * CharacterSets.Get("punctuation").Items.Count && list.Entries[2].Copy == 2 && list.ToString() == "latin-digits*3,punctuation*2"
              && CharacterList.Parse(list.ToString()).Hash == list.Hash && CharacterList.Parse("latin-digits*2,punctuation*2").Hash != list.Hash, $"a list: {list}, {list.Count} places");
        ThrowsNaming<NotRegisteredException>(() => CharacterList.Parse("no-such-set"), "a set nobody registered", "Character set 'no-such-set' is not registered", "latin-digits");
        ThrowsNaming<ArgumentException>(() => CharacterList.Parse(""), "no characters", "Name the characters", "latin-digits");
        ThrowsNaming<ArgumentException>(() => CharacterList.Parse("latin-digits*0"), "no times", "latin-digits", "1");
    }

    // Two sheets printed on 2026-12-31 to be written on by hand, the second of every set there was. What they ask for, in which
    // order, under which numbers, and what their pages' marks say, all taken from those files, may never change: a sheet on
    // paper is read back by them.
    internal static void SheetPrintedBefore(Device device)
    {
        CpuOnly(device);
        (string Name, int Code)[] numbers =
        [
            ("latin-digits", 1), ("arabic-indic-digits", 2), ("extended-arabic-indic-digits", 3), ("latin-letters", 4), ("arabic-letters", 5), ("arabic-marks", 6), ("punctuation", 7), ("arabic-punctuation", 8),
        ];
        Check(numbers.All(n => CharacterSets.Get(n.Name).Code == n.Code && CharacterSets.WithCode(n.Code)?.Name == n.Name) && CharacterSets.Names.Take(8).Order().SequenceEqual(numbers.Select(n => n.Name).Order()),
            $"the numbers a page mark names the sets by: {string.Join(", ", CharacterSets.Names.Select(n => $"{n} {CharacterSets.Get(n).Code}"))}");

        (string List, int Cells, uint Hash, string[] Printed)[] sheets =
        [
            ("latin-digits*2,arabic-letters,arabic-marks", 164, 0x3FF3364C,
            [
                "E0AF0E41471EFDF3786353451BB385B0CE413DB5507FDCFDF74CA35CD496E403C8570629F90A7B7A1E8D8E22E6E3665B5484114DB59D5DC08AC8B91B0F346F53D422B7EDA190F44CB98CD0",
                "E0AC0E41471EFDF3786353451BB385B0CE413DB5507FDCFDF74CA35CD496E403C8570629F90A7B7A1E8D8E22E6E3665B54AB134439AC5D6A6FF73D5FB437E5FC75760017A7CDD295D331AC",
            ]),
            ("arabic-indic-digits*2,latin-digits*2,arabic-letters,arabic-marks,arabic-punctuation,latin-letters,punctuation,extended-arabic-indic-digits", 300, 0x5CB30710,
            [
                "E0AF0F41471EFDF3786353451BB385B0CE413DB5333FEDA1F747A05CD095E703CE560E28FD0B7C7B1D8C8E22E6E3665B54E3D8D29B7F7ACB4188FA4E208551A21A010C83F17DB6EA01B165",
                "E0AC0F41471EFDF3786353451BB385B0CE413DB5333FEDA1F747A05CD095E703CE560E28FD0B7C7B1D8C8E22E6E3665B54CCDADB174E7A61A4B77E0A9B86DB0DBB55BB79F72090336B0C19",
                "E0AD0F41471EFDF3786353451BB385B0CE413DB5333FEDA1F747A05CD095E703CE560E28FD0B7C7B1D8C8E22E6E3665B54263BB85FBD165518F13C4F52B63C5362E0DD378748F92F00C1A1",
            ]),
        ];
        var amiri = HandFace("arabic/amiri.ttf");
        foreach (var (list, cellCount, hash, printed) in sheets)
        {
            var sheet = SheetOf(list);
            Check(sheet.Characters.Count == cellCount && sheet.Characters.Hash == hash && sheet.PageCount == printed.Length, $"{list}: {sheet.Characters.Count} cells, 0x{sheet.Characters.Hash:X8}, {sheet.PageCount} pages");
            for (int page = 0; page < sheet.PageCount; page++)
            {
                bool[] modules = sheet.Mark(page).Encode();
                var bytes = new byte[modules.Length / 8];
                for (int i = 0; i < modules.Length; i++)
                {
                    bytes[i / 8] |= (byte)(modules[i] ? 0x80 >> (i % 8) : 0);
                }

                Check(Convert.ToHexString(bytes) == printed[page], $"{list}: page {page + 1}'s mark is {Convert.ToHexString(bytes)}, printed as {printed[page]}");

                // Filled in, scanned, and read without being told what it is.
                var (filled, cells, empty) = FillPage(sheet, page, [amiri, SubsetFace()], amiri, second: SubsetFace());
                var found = ReadSheet(ImageTransformPipeline.Parse("rotate=0.7,noise=4,seed=5,jpeg=80").Apply(filled));
                Check(found.Pages == sheet.PageCount && found.Page == page + 1 && found.Glyphs.Select(g => (g.Text, g.Form)).Order().SequenceEqual(cells.Select(c => (c.Text, c.Form)).Order()),
                    $"{list}: page {page + 1}: {found.Glyphs.Count} of {cells.Count} written ({empty.Count} no font has): {string.Join("; ", found.Notes)} {string.Join("; ", found.LeftOut.Where(l => !l.Reason.Contains("empty", StringComparison.Ordinal)).Take(6))}");
            }
        }
    }

    internal static void SheetMarkLabels(Device device)
    {
        CpuOnly(device);
        const string Madda = "\u0653", Above = "\u0654", Below = "\u0655";
        string[] marks = [Madda, Above, Below];
        var amiri = HandFace("arabic/amiri.ttf");
        Check(marks.All(m => amiri.Glyph(m[0]) == 0) && new[] { 0x622, 0x623, 0x625, 0x640 }.All(c => amiri.Glyph(c) != 0), "what the label font has");
        var sheet = SheetOf("arabic-marks");
        string[] Coded(IFontFace font) => [.. sheet.Unlabelled([font]).Select(i => i.Text).Where(marks.Contains)];

        // What each page's text says, cell by cell, as a reader finds it.
        string Said(string name, IFontFace font)
        {
            string pdf = Path.Combine(SheetFolder(), name + ".pdf");
            using (var builder = DocumentWriters.Create(pdf))
            {
                sheet.Write(builder.AddPage(sheet.PageSize.Width, sheet.PageSize.Height), 0, [font]);
                builder.Finish();
            }

            ImageEncoders.Save(Path.Combine(SheetFolder(), name + ".png"), sheet.Draw(0, [font], 200));
            using var document = DocumentFormats.Open(pdf);
            return document.ReadPage(0, DocumentParts.Text).Text;
        }

        // Drawn into the font: the mark on its stroke.
        string drawn = Said("labels-drawn", amiri);
        Check(Coded(amiri).Length == 0 && !drawn.Contains("U+065", StringComparison.Ordinal) && marks.All(m => drawn.Contains(m, StringComparison.Ordinal)), $"drawn into the font: {drawn}");

        // A font that may not be changed: the letters that carry the marks.
        byte[] os2 = amiri.Table("OS/2").ToArray();
        (os2[8], os2[9]) = (0, 2);                                             // fsType: restricted
        var fixedFont = new Faced(amiri) { Tables = new Dictionary<string, byte[]> { ["OS/2"] = os2 } };
        string carried = Said("labels-carried", fixedFont);
        Check(Coded(fixedFont).Length == 0 && !carried.Contains("U+065", StringComparison.Ordinal) && Regex.Count(carried, @"(?<!\w)[\u0622\u0623\u0625](?!\w)") == 3, $"on letters: {carried}");

        // Neither the stroke nor a letter with the mark: both made, or, when nothing is, the code points, and the sheet says so.
        var bare = new Faced(SubsetFace()) { Hidden = new HashSet<int> { 0x640, 0x622, 0x623, 0x624, 0x625, 0x626, 0x6C0, 0x6C2, 0x6D3, 0x653, 0x654, 0x655 } };
        Check(Coded(bare).Length == 0 && marks.All(m => Said("labels-made-marks", bare).Contains(m, StringComparison.Ordinal)), $"made: {string.Join(", ", Coded(bare).Select(m => $"U+{(int)m[0]:X4}"))} by code");
        sheet = new GlyphSheet(sheet.Characters, sheet.Options with { FontCompletion = FontCompletionOptions.Off });
        Check(Coded(bare).SequenceEqual(marks) && Said("labels-coded", bare).Contains("U+0653", StringComparison.Ordinal), $"by code: {string.Join(", ", Coded(bare).Select(m => $"U+{(int)m[0]:X4}"))}");

        // The labels are only labels: a page filled in reads back the same whatever they are.
        var hand = SubsetFace();
        foreach (var font in new[] { amiri, fixedFont, bare })
        {
            var (filled, cells, _) = FillPage(sheet, 0, [font], hand);
            var found = ReadSheet(filled);
            Check(cells.Count > 8 && found.Glyphs.Select(g => g.Text).Order(StringComparer.Ordinal).SequenceEqual(cells.Select(c => c.Text).Order(StringComparer.Ordinal)), $"{found.Glyphs.Count} of {cells.Count}: {string.Join("; ", found.LeftOut)}");
        }
    }

    internal static void GlyphSheetMarks(Device device)
    {
        CpuOnly(device);
        var random = new Random(3);
        foreach (string characters in (string[])["latin-digits", "arabic-letters*2,arabic-marks", "latin-letters*5,latin-digits*3,punctuation,arabic-punctuation*2"])
        {
            foreach (string cell in (string[])["18.6x21.1", "30x32", "12x14"])
            {
                var sheet = SheetOf(characters, ("cell", cell));
                var mark = sheet.Mark(sheet.PageCount - 1);
                bool[] modules = mark.Encode();
                Check(modules.Length == GlyphSheetMark.Columns * GlyphSheetMark.Rows, "a module for every place");
                for (int damaged = 0; damaged <= 12; damaged += 4)
                {
                    var hurt = (bool[])modules.Clone();
                    foreach (int b in Enumerable.Range(0, modules.Length / 8).OrderBy(_ => random.Next()).Take(damaged))
                    {
                        for (int bit = 0; bit < 8; bit++)
                        {
                            hurt[b * 8 + bit] ^= random.Next(2) == 0 || bit == 0;
                        }
                    }

                    var back = GlyphSheetMark.Decode(hurt);
                    Check(back is not null && back.Layout == mark.Layout && back.Page == mark.Page && back.Pages == mark.Pages && back.Hash == mark.Hash && back.Sets!.SequenceEqual(mark.Sets!),
                        $"{characters} in cells {cell}, {damaged} bytes wrong: {back?.Layout} for {mark.Layout}");
                }
            }
        }

        // Noise and marks damaged past mending are refused, never misread.
        int misread = 0;
        bool[] good = SheetOf("latin-digits").Mark(0).Encode();
        for (int trial = 0; trial < 4000; trial++)
        {
            var noise = Enumerable.Range(0, good.Length).Select(i => trial % 2 == 0 ? random.Next(2) == 0 : good[i] ^ random.Next(5) == 0).ToArray();
            misread += GlyphSheetMark.Decode(noise) is null ? 0 : 1;
        }

        Check(misread == 0, $"{misread} of 4,000 marks of noise were read as a sheet's");
    }

    internal static void SharedWarp(Device device)
    {
        CpuOnly(device);
        var random = new Random(9);
        foreach (var (channels, width, height) in new[] { (1, 301, 217), (3, 128, 200), (1, 1, 5), (3, 2, 2) })
        {
            var planes = Enumerable.Range(0, channels).Select(_ =>
            {
                var plane = new byte[width * height];
                random.NextBytes(plane);
                return plane;
            }).ToArray();
            var image = PillowImageOps.FromBytes(planes, height, width);
            for (int trial = 0; trial < 6; trial++)
            {
                double J() => (random.NextDouble() - 0.5) * 0.2;
                double[] from = [0, 0, width, 0, width, height, 0, height];
                double[] to = [J() * width, J() * height, (1 + J()) * width, J() * height, (1 + J()) * width, (1 + J()) * height, J() * width, (1 + J()) * height];
                var h = PerspectiveWarp.Homography(from, to);
                byte[] fills = [.. Enumerable.Range(0, channels).Select(c => (byte)(40 * c + trial))];
                var warped = PillowImageOps.Bytes(PerspectiveWarp.WarpRows(image, (y, xs, ys) =>
                {
                    for (int x = 0; x < xs.Length; x++)
                    {
                        double d = h[6] * x + h[7] * y + h[8], bend = trial > 2 ? 3 * Math.Sin(x * 0.05 + y * 0.02) : 0;
                        (xs[x], ys[x]) = ((h[0] * x + h[1] * y + h[2]) / d + bend, (h[3] * x + h[4] * y + h[5]) / d - bend);
                    }
                }, trial == 0 ? null : 200));
                var fill = trial == 0 ? ScanImageOps.Fills(planes, width * height, null) : [.. Enumerable.Repeat((byte)200, channels)];
                for (int c = 0; c < channels; c++)
                {
                    for (int y = 0; y < height; y++)
                    {
                        for (int x = 0; x < width; x++)
                        {
                            double d = h[6] * x + h[7] * y + h[8], bend = trial > 2 ? 3 * Math.Sin(x * 0.05 + y * 0.02) : 0;
                            double sx = (h[0] * x + h[1] * y + h[2]) / d + bend, sy = (h[3] * x + h[4] * y + h[5]) / d - bend;
                            int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                            float At(int px, int py) => px >= 0 && py >= 0 && px < width && py < height ? planes[c][py * width + px] : fill[c];
                            float fx = (float)(sx - x0), fy = (float)(sy - y0);
                            float top = At(x0, y0) + (At(x0 + 1, y0) - At(x0, y0)) * fx, bottom = At(x0, y0 + 1) + (At(x0 + 1, y0 + 1) - At(x0, y0 + 1)) * fx;
                            byte expected = (byte)(top + (bottom - top) * fy + 0.5f);
                            if (warped[c][y * width + x] != expected)
                            {
                                Check(false, $"{width} x {height}, trial {trial}: pixel ({x}, {y}) of channel {c} is {warped[c][y * width + x]}, the loops give {expected}");
                            }
                        }
                    }
                }
            }
        }

        // A homography found again from forty points with a little error in each.
        double[] truth = [1.1, 0.08, 12, -0.05, 0.93, 30, 1e-4, -7e-5, 1];
        double[] places = new double[80], seen = new double[80];
        for (int i = 0; i < 40; i++)
        {
            (places[2 * i], places[2 * i + 1]) = (random.NextDouble() * 1000, random.NextDouble() * 1400);
            var (u, v) = PerspectiveWarp.Apply(truth, places[2 * i], places[2 * i + 1]);
            (seen[2 * i], seen[2 * i + 1]) = (u + (random.NextDouble() - 0.5) * 0.2, v + (random.NextDouble() - 0.5) * 0.2);
        }

        var fitted = PerspectiveWarp.Fit(places, seen, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        double off = Enumerable.Range(0, 40).Max(i =>
        {
            var (u, v) = PerspectiveWarp.Apply(fitted, places[2 * i], places[2 * i + 1]);
            var (tu, tv) = PerspectiveWarp.Apply(truth, places[2 * i], places[2 * i + 1]);
            return Math.Max(Math.Abs(u - tu), Math.Abs(v - tv));
        });
        Check(off < 0.1, $"the fitted homography is {off:F3} pixels off");
    }

    internal static void GlyphSheetPages(Device device)
    {
        CpuOnly(device);
        ThrowsNaming<ArgumentException>(() => SheetOf("latin-digits", ("colour", "red")), "a setting it does not take", "'colour'", "margin", "x-height");
        ThrowsNaming<ArgumentException>(() => SheetOf("latin-digits", ("CELL", "9000x20")), "a cell too wide", "cell", "200");
        ThrowsNaming<ArgumentException>(() => SheetOf("latin-digits", ("page", "folio")), "a page nobody knows", "a4, letter, a5");
        ThrowsNaming<ArgumentException>(() => SheetOf("latin-digits", ("size", "60")), "writing larger than its cell", "do not fit");

        // Cells run in their set's direction, a set of the other direction on a new row, on as many pages as it takes.
        var sheet = SheetOf("latin-digits*2,arabic-letters,arabic-marks");
        var layout = sheet.Layout;
        Check(sheet.Place(0) == (0, 0, 0) && sheet.Place(1) == (0, 1, 0) && sheet.Place(20) == (0, layout.Columns - 1, 2) && sheet.Place(21) == (0, layout.Columns - 2, 2),
            $"places {sheet.Place(0)}, {sheet.Place(1)}, {sheet.Place(20)}, {sheet.Place(21)} of {layout.Columns} columns");
        Check(sheet.PageCount == 2 && Enumerable.Range(0, sheet.Characters.Count).Select(sheet.Place).Distinct().Count() == sheet.Characters.Count, $"{sheet.PageCount} pages");
        Check(layout is { Columns: 10, Rows: 11 }, $"a page of the defaults holds {layout.Columns} x {layout.Rows} cells");

        // A4's frame prints on Letter at its own size: both leave 12 mm at every side.
        var (left, top) = sheet.ToPixels(0, 0, 25.4f);
        var (right, bottom) = sheet.ToPixels(GlyphSheetLayout.FrameWidth, layout.FrameHeight, 25.4f);
        Check(left >= 11.9f && top >= 11.9f && right <= 198.1f && bottom <= 285.1f && right - left <= 215.9f - 24 && bottom - top <= 279.4f - 24, $"the frame ({left}, {top}) to ({right}, {bottom}) mm");

        var latin = SubsetFace();
        var amiri = HandFace("arabic/amiri.ttf");
        var coded = new GlyphSheet(sheet.Characters, sheet.Options with { FontCompletion = FontCompletionOptions.Off });
        Check(coded.Unlabelled([latin, amiri]).All(i => coded.Unlabelled([latin]).Contains(i) && i.Label.EnumerateRunes().Any(r => amiri.Glyph(r.Value) == 0)) && coded.Unlabelled([HandFace("extension/source-sans-3.ttf")]).Count > 100,
            $"labelled by code: {string.Join(", ", coded.Unlabelled([latin, amiri]).Select(i => i.Codes))}");

        // Made to look like the font: every label is said, and the characters are named.
        var sans = HandFace("extension/source-sans-3.ttf");
        var labels = sheet.MadeLabels([sans]);
        Check(sheet.Unlabelled([sans]).Count == 0 && labels.Made.Count > 20 && labels.Made.All(c => sans.Glyph(c) == 0) && labels.Left.Count == 0, $"labels made: {string.Join(", ", labels.Made.Select(Code))}; left {string.Join(", ", labels.Left.Select(Code))}");
        Check(sheet.MadeLabels([latin]).Made.All(c => latin.Glyph(c) == 0) && coded.MadeLabels([sans]).Made.Count == 0, "only what the font lacks is made, and nothing when off");
        ImageEncoders.Save(Path.Combine(SheetFolder(), "labels-made.png"), sheet.Draw(0, [sans], 150));
        var closed = Restricted(sans);
        Check(sheet.Unlabelled([closed]).Count == 0 && sheet.MadeLabels([closed]) is { Unmatched: true, Left.Count: 0 } alone && alone.Made.SequenceEqual(labels.Made) && alone.Refused.Single().Contains("may not be changed", StringComparison.Ordinal) && !labels.Unmatched, "labels a font may not be given are plain letters");
        ImageEncoders.Save(Path.Combine(SheetFolder(), "labels-plain.png"), sheet.Draw(0, [closed], 150));
        ThrowsNaming<ArgumentException>(() => sheet.Draw(0, []), "no font", "give at least one");
        ThrowsNaming<ArgumentException>(() => sheet.Draw(0, [latin], 20), "a resolution too low", "50 to 2400");
        ThrowsNaming<ArgumentOutOfRangeException>(() => sheet.Draw(2, [latin]), "a page past the last", "page");
        string folder = SheetFolder();
        for (int page = 0; page < sheet.PageCount; page++)
        {
            var image = sheet.Draw(page, [amiri, latin], 150);
            Check(image is { Width: 1240, Height: 1754, Channels: 1 }, $"a page of {image.Width} x {image.Height}");
            Check(image.Pixels.SequenceEqual(sheet.Draw(page, [amiri, latin], 150).Pixels), "drawn the same again");
            ImageEncoders.Save(Path.Combine(folder, $"blank-{page + 1}.png"), image);
        }

        // As vectors: the labels are text a reader finds, and the page drawn again reads as a blank sheet.
        string pdf = Path.Combine(folder, "blank.pdf");
        using (var builder = DocumentWriters.Create(pdf))
        {
            for (int page = 0; page < sheet.PageCount; page++)
            {
                sheet.Write(builder.AddPage(sheet.PageSize.Width, sheet.PageSize.Height), page, [amiri, latin]);
            }

            builder.Finish();
        }

        using var document = DocumentFormats.Open(pdf);
        string words = document.ReadPage(0, DocumentParts.Text).Text;
        Check(document.PageCount == 2 && words.Contains("Write each character", StringComparison.Ordinal) && words.Contains("Glyph sheet", StringComparison.Ordinal) && words.Contains('7'),
            $"the PDF's text: {words}");
        for (int page = 0; page < 2; page++)
        {
            var found = ReadSheet(document.DrawPage(page, new DocumentDrawOptions { Dpi = 200 }).Image);
            Check(found.Page == page + 1 && found.Pages == 2 && found.Glyphs.Count == 0 && found.LeftOut.All(l => l.Reason.StartsWith("no ink", StringComparison.Ordinal)) && found.Notes.Count == 0,
                $"a blank vector page {page + 1}: page {found.Page} of {found.Pages}, {found.Glyphs.Count} glyphs ({string.Join(", ", found.Glyphs.Take(5))}), {string.Join("; ", found.Notes)}");
        }
    }

    internal static void SheetSourceRegistry(Device device)
    {
        CpuOnly(device);
        var source = GlyphSources.Get(GlyphSources.Sheet);
        Check(GlyphSources.Origin(GlyphSources.Sheet) == Overrides.Library && ReferenceEquals(GlyphSources.Default("SHEET"), source) && source.Keys.Contains("chars") && source.Keys.Contains("overlap"),
            $"the library's source: {GlyphSources.Describe()}");
        ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("colour", "red"))), "an option it does not take", "'colour'", "chars", "speck");
        ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("overlap", "2"))), "an overlap past the range", "overlap");
        ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("ink", "green"))), "an ink nobody knows", "any, coloured");
        ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("page", "1"))), "a page of no list", "chars");
        ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("chars", "latin-digits"), ("page", "9"))), "a page past the sheet's", "1 pages, not 9");
        ThrowsNaming<NotRegisteredException>(() => source.Read(PageOptionsOf(("chars", "no-such-set"))), "a set nobody registered", "no-such-set");

        // What is not a sheet.
        var text = new ImageData(Enumerable.Repeat(1f, 900 * 1200).ToArray(), 1, 1200, 900);
        Check(ReadSheet(text) is { Glyphs.Count: 0, LeftOut.Count: 0, Page: null } blank && blank.Notes.Single().Contains("no corner mark", StringComparison.Ordinal), "a blank page");
        var letter = PageLayouts.Get("letter").Render(new PageContent { Title = "Report", Body = LatinLines }, TestPageStyle(), 1).Image;
        Check(ReadSheet(letter) is { Glyphs.Count: 0 } page && page.Notes.Count == 1, "a letter that is no sheet");

        // A sheet of a file's characters does not say what they are; the wrong ones are told by their number.
        string folder = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), $"idrak-sheet-{Environment.ProcessId}")).FullName;
        try
        {
            string file = Path.Combine(folder, "needed.txt"), other = Path.Combine(folder, "other.txt");
            File.WriteAllText(file, "report");
            File.WriteAllText(other, "letter");
            var sheet = new GlyphSheet(CharacterList.Parse(null, 1, file));
            var (filled, cells, empty) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), 150);
            Check(ReadSheet(filled) is { Glyphs.Count: 0, Page: 1 } unnamed && unnamed.Notes.Single().Contains("characters of its own", StringComparison.Ordinal), "a sheet of characters it does not name");
            Check(ReadSheet(filled, ("chars-file", other)) is { Glyphs.Count: 0 } wrong && wrong.Notes.Single().Contains("made from other characters", StringComparison.Ordinal), "read with other characters");
            Compared("a sheet of a file's characters", ReadSheet(filled, ("chars-file", file)), cells, empty);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void SheetReadBack(Device device)
    {
        CpuOnly(device);
        double cold = 0;
        foreach (var (name, font, characters) in new[]
                 {
                     ("dejavu", SubsetFace(), "latin-digits*2,latin-letters,punctuation"),
                     ("amiri", HandFace("arabic/amiri.ttf"), "arabic-letters,arabic-marks,arabic-indic-digits,arabic-punctuation"),
                     ("hand", HandFace("arabic/FS_Hand_Style.ttf"), "arabic-letters,arabic-marks,arabic-indic-digits"),
                     ("second-hand", HandFace("arabic/MCS-HAND.ttf"), "arabic-letters*2,arabic-marks"),
                 })
        {
            var sheet = SheetOf(characters);
            IFontFace[] labels = [HandFace("arabic/amiri.ttf"), SubsetFace()];
            for (int page = 0; page < sheet.PageCount; page++)
            {
                var (filled, cells, empty) = FillPage(sheet, page, labels, font);
                ImageEncoders.Save(Path.Combine(SheetFolder(), $"filled-{name}-{page + 1}.png"), filled);
                long start = Stopwatch.GetTimestamp();
                var found = ReadSheet(filled);
                double first = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                cold = cold == 0 ? first : cold;
                var (typical, most, worst) = Compared($"{name}, page {page + 1}", found, cells, empty);
                double place = found.Glyphs.Zip(cells).Select(p => Math.Max(Math.Abs(InkMiddle(p.First) - DrawnMiddle(p.Second)), Math.Abs(p.First.Baseline - p.Second.Baseline))).DefaultIfEmpty(0).Max();
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {name}, page {page + 1}: {found.Glyphs.Count} glyphs of {cells.Count}, {empty.Count} cells empty; outlines within {typical:F4} of the size (95 % of each), {most:F4} at most ({worst}); {place:F2} pixels out of place; {first:F0} ms"));
                Check(typical <= 0.012 && most <= 0.05 && place <= 1.5 && found.Page == page + 1 && found.Pages == sheet.PageCount && found.Notes.Count == 0,
                    $"{name}, page {page + 1}: outlines {typical:F4} and {most:F4} ({worst}) off, {place:F2} pixels out of place, page {found.Page} of {found.Pages}, {string.Join("; ", found.Notes)}");
                Check(found.Glyphs.All(g => g.Doubt is null), $"{name}, page {page + 1}: doubted: {string.Join("; ", found.Glyphs.Where(g => g.Doubt is not null).Select(g => $"{g} {g.Doubt}"))}");
            }
        }

        // A full page's time: 110 cells at 300 dots per inch.
        var full = SheetOf("latin-letters,latin-digits*4,latin-digits,punctuation");
        var (sheetPage, _, _) = FillPage(full, 0, [SubsetFace()], SubsetFace());
        for (int i = 0; i < 3; i++)
        {
            ReadSheet(sheetPage);
        }

        long begin = Stopwatch.GetTimestamp(), bytes = GC.GetTotalAllocatedBytes();
        const int Rounds = 5;
        FoundGlyphs last = ReadSheet(sheetPage);
        for (int i = 1; i < Rounds; i++)
        {
            last = ReadSheet(sheetPage);
        }

        double warm = Stopwatch.GetElapsedTime(begin).TotalMilliseconds / Rounds;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"    a full page ({last.Glyphs.Count} glyphs, {sheetPage.Width} x {sheetPage.Height}): the first page read {cold:F0} ms, warm {warm:F0} ms, {(GC.GetTotalAllocatedBytes() - bytes) / Rounds / 1e6:F1} MB allocated a page"));
    }

    // A page put on a larger grey table and turned about its middle, in degrees counterclockwise.
    internal static ImageData OnTable(ImageData page, double degrees, int margin, byte table = 90)
    {
        var planes = PillowImageOps.Bytes(page);
        double angle = degrees * Math.PI / 180, cos = Math.Cos(angle), sin = Math.Sin(angle);
        int width = (int)Math.Ceiling(Math.Abs(page.Width * cos) + Math.Abs(page.Height * sin)) + 2 * margin, height = (int)Math.Ceiling(Math.Abs(page.Width * sin) + Math.Abs(page.Height * cos)) + 2 * margin;
        var output = planes.Select(_ => new byte[width * height]).ToArray();
        PerspectiveWarp.WarpPlanes(planes, page.Width, page.Height, output, width, height, (y, xs, ys) =>
        {
            for (int x = 0; x < xs.Length; x++)
            {
                double dx = x - (width - 1) / 2.0, dy = y - (height - 1) / 2.0;
                (xs[x], ys[x]) = (cos * dx - sin * dy + (page.Width - 1) / 2.0, sin * dx + cos * dy + (page.Height - 1) / 2.0);
            }
        }, [.. planes.Select(_ => table)]);
        return PillowImageOps.FromBytes(output, height, width);
    }

    internal static void SheetScanLooks(Device device)
    {
        CpuOnly(device);
        var sheet = SheetOf("arabic-letters,arabic-marks,arabic-indic-digits,latin-digits");
        IFontFace[] labels = [HandFace("arabic/amiri.ttf"), SubsetFace()];
        var hand = HandFace("arabic/amiri.ttf");
        ImageData Look(ImageData page, string look) => ImageTransformPipeline.Parse(look).Apply(page);

        // Each look: the resolution the page is scanned at, what happens to it, and how far an outline's edge may be from
        // what was drawn (95 % of its places, then all), in shares of the size written at (130 pixels at 300 dots an inch).
        (string Name, float Dpi, Func<ImageData, ImageData> Look, double Typical, double Most)[] looks =
        [
            ("an office scan", 300, p => Look(p, "rotate=1.3,perspective=0.008,seed=4,blur=0.6,noise=5,seed=5,jpeg=70"), 0.02, 0.07),
            ("upside down", 300, p => Look(OnTable(p, 180, 0), "rotate=-1.7,noise=4,seed=6,jpeg=60"), 0.02, 0.07),
            ("sideways on a dark table", 250, p => Look(OnTable(p, 90, 60, 40), "perspective=0.03,seed=3,blur=0.5,noise=5,seed=7,jpeg=65"), 0.02, 0.08),
            ("tilted on a desk", 250, p => Look(OnTable(p, 23, 80, 110), "perspective=0.04,seed=8,noise=5,seed=8,jpeg=60"), 0.02, 0.08),
            ("uneven light and a shadow", 250, p => Look(OnTable(p, -4, 40, 60), "light=0.45,seed=3,shadow=0.15,seed=3,noise=5,seed=9,jpeg=60"), 0.02, 0.08),
            ("a curled page", 300, p => Look(p, "curl=0.4,seed=2,noise=4,seed=3,jpeg=70"), 0.03, 0.1),
            ("a low resolution", 110, p => Look(p, "rotate=0.8,noise=3,seed=3,jpeg=75"), 0.035, 0.1),
            ("a hard black and white copy", 300, p => Look(p, "rotate=0.6,binarize=150"), 0.01, 0.05),
            ("a black and white copy that keeps the guides", 300, p => Look(p, "rotate=0.6,binarize=205"), 0.02, 0.08),
        ];
        var pages = new Dictionary<(float, int), (ImageData, List<WrittenCell>, List<CharacterSetItem>)>();
        var over = new List<string>();
        foreach (var (name, dpi, look, typicalMost, mostMost) in looks)
        {
            for (int page = 0; page < sheet.PageCount; page++)
            {
                if (!pages.TryGetValue((dpi, page), out var filled))
                {
                    pages[(dpi, page)] = filled = FillPage(sheet, page, labels, hand, dpi);
                }

                var (image, cells, empty) = filled;
                var scan = look(image);
                string file = $"look-{name.Replace(' ', '-')}-{page + 1}";
                ImageEncoders.Save(Path.Combine(SheetFolder(), file + ".png"), scan);
                long start = Stopwatch.GetTimestamp();
                var found = ReadSheet(scan, ("straightened", "on"));
                double time = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                if (found.Straightened is { } straight)
                {
                    ImageEncoders.Save(Path.Combine(SheetFolder(), file + "-straight.png"), Outlined(straight, found));
                }

                var (typical, most, worst) = Compared($"{name}, page {page + 1}", found, cells, empty);
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {name}, page {page + 1}: {found.Glyphs.Count} glyphs of {cells.Count}; outlines within {typical:F4} of the size (95 % of each), {most:F4} at most ({worst}); {time:F0} ms{(found.Notes.Count > 0 ? "; " + string.Join("; ", found.Notes) : "")}"));
                if (!(typical <= typicalMost && most <= mostMost && found.Page == page + 1))
                {
                    over.Add($"{name}, page {page + 1}: outlines {typical:F4} and {most:F4} ({worst}) off, more than {typicalMost} and {mostMost}");
                }
            }
        }

        Check(over.Count == 0, string.Join("; ", over));
    }

    // The sheet of every set the library has for writing by hand, and the two fonts that fill it: a hand's, and one that has
    // what the hand lacks.
    private static (GlyphSheet Sheet, IFontFace[] Labels, IFontFace Hand, IFontFace Second) FullSheet() =>
        (SheetOf("arabic-indic-digits*2,latin-digits*2,arabic-letters,arabic-marks,arabic-punctuation,latin-letters,punctuation,extended-arabic-indic-digits"),
            [HandFace("arabic/amiri.ttf"), SubsetFace()], HandFace("arabic/FS_Hand_Style.ttf"), SubsetFace());

    // Noise as smooth as `wave` pixels, from -1 to 1: random values on a grid, read between them.
    private static float[] Smooth(int width, int height, double wave, int seed)
    {
        int across = (int)(width / wave) + 3, down = (int)(height / wave) + 3;
        var random = new Random(seed);
        var grid = new float[across * down];
        for (int i = 0; i < grid.Length; i++)
        {
            grid[i] = 2 * random.NextSingle() - 1;
        }

        var noise = new float[width * height];
        Parallel.For(0, height, y =>
        {
            double v = y / wave;
            int j = (int)v;
            float fy = (float)(v - j);
            for (int x = 0; x < width; x++)
            {
                double u = x / wave;
                int i = (int)u, at = j * across + i;
                float fx = (float)(u - i), top = grid[at] + (grid[at + 1] - grid[at]) * fx, bottom = grid[at + across] + (grid[at + across + 1] - grid[at + across]) * fx;
                noise[y * width + x] = top + (bottom - top) * fy;
            }
        });
        return noise;
    }

    // An image's mean over a square of `side` pixels to each side.
    private static float[] Mean(float[] image, int width, int height, int side)
    {
        var rows = new float[image.Length];
        var mean = new float[image.Length];
        Parallel.For(0, height, y =>
        {
            for (int x = 0; x < width; x++)
            {
                float sum = 0;
                for (int k = -side; k <= side; k++)
                {
                    sum += image[y * width + Math.Clamp(x + k, 0, width - 1)];
                }

                rows[y * width + x] = sum / (2 * side + 1);
            }
        });
        Parallel.For(0, height, y =>
        {
            for (int k = -side; k <= side; k++)
            {
                int from = Math.Clamp(y + k, 0, height - 1) * width;
                for (int x = 0; x < width; x++)
                {
                    mean[y * width + x] += rows[from + x] / (2 * side + 1);
                }
            }
        });
        return mean;
    }

    // Faint print as printers lay it: grey made of dots, darker here and paler there.
    private static ImageData Printed(ImageData blank, float uneven, float black, int seed)
    {
        float[] broad = Smooth(blank.Width, blank.Height, 60, seed), fine = Smooth(blank.Width, blank.Height, 3.1, seed + 1);
        var pixels = (float[])blank.Pixels.Clone();
        for (int i = 0; i < pixels.Length; i++)
        {
            float dark = 1 - pixels[i];
            pixels[i] = 1 - black * (dark < 0.5f ? dark * Math.Max(0, 1 + uneven * (0.6f * broad[i % broad.Length] + fine[i % fine.Length])) : dark);
        }

        return new ImageData(pixels, blank.Channels, blank.Height, blank.Width);
    }

    // What a scanning app makes of a page: its paper white, its contrast raised around each place, its edges sharpened until
    // a white halo stands beside every stroke, so faint lines come out dark, broken, and stop short of the ink.
    private static ImageData Enhanced(ImageData page, float gain, float sharpen, int seed)
    {
        int width = page.Width, height = page.Height, size = width * height;
        var grey = new float[size];
        var paper = Smooth(width, height, 2.3, seed);
        for (int i = 0; i < size; i++)
        {
            grey[i] = page.Pixels[page.Channels == 3 ? size + i : i] + 0.012f * paper[i];
        }

        grey = Mean(grey, width, height, 1);
        float[] near = Mean(grey, width, height, 3), wide = Mean(grey, width, height, 14);
        var pixels = new float[size];
        for (int i = 0; i < size; i++)
        {
            // The paper around a place is lighter than its mean by what is dark there.
            float white = Math.Max(wide[i], 0.93f), sharp = grey[i] + sharpen * (grey[i] - near[i]);
            pixels[i] = Math.Clamp(1 - gain * (white - 0.015f - sharp), 0f, 1f);
        }

        return ImageTransformPipeline.Parse("jpeg=72").Apply(new ImageData(pixels, 1, height, width));
    }

    // The page bent a little everywhere, by up to `most` pixels in waves of a few cells.
    private static ImageData Waved(ImageData page, double most, double wave)
    {
        var planes = PillowImageOps.Bytes(page);
        var output = planes.Select(_ => new byte[page.Width * page.Height]).ToArray();
        PerspectiveWarp.WarpPlanes(planes, page.Width, page.Height, output, page.Width, page.Height, (y, xs, ys) =>
        {
            for (int x = 0; x < xs.Length; x++)
            {
                (xs[x], ys[x]) = (x + most * Math.Sin(y / wave + 1) * Math.Cos(0.6 * x / wave), y + most * Math.Sin(x / wave) * Math.Cos(0.7 * y / wave + 0.5));
            }
        }, [.. planes.Select(_ => (byte)255)]);
        return PillowImageOps.FromBytes(output, page.Height, page.Width);
    }

    // The pages of the full sheet through a look, read and held against what was written: what is wrong, or nothing. The
    // limits, in shares of the size (78 pixels at 180 dots an inch): 0.04 is three pixels, half a pen's width, which the
    // smallest marks written over the printed shape need; a leftover piece of a line or a lost end of a stroke is over 0.08.
    // `few`: only one cell in so many is written in (0: all; the largest number: none).
    private static List<FoundGlyphs> ReadLooks(string name, float dpi, float uneven, float black, Func<ImageData, int, ImageData> look, double typicalMost, double mostMost, List<string> wrong, int few = 0, string? speck = null)
    {
        var (sheet, labels, hand, second) = FullSheet();
        var pages = new List<FoundGlyphs>();
        for (int page = 0; page < sheet.PageCount; page++)
        {
            var (image, cells, empty) = FillPage(sheet, page, labels, hand, dpi, second: second, skip: i => few == int.MaxValue || few > 0 && i % few != 7, print: blank => Printed(blank, uneven, black, 10 * page + 3));
            var scan = look(image, page);
            string file = $"{name.Replace(' ', '-')}-{page + 1}";
            ImageEncoders.Save(Path.Combine(SheetFolder(), file + ".png"), scan);
            var found = speck is null ? ReadSheet(scan, ("straightened", "on")) : ReadSheet(scan, ("straightened", "on"), ("speck", speck));
            pages.Add(found);
            if (found.Straightened is { } straight)
            {
                ImageEncoders.Save(Path.Combine(SheetFolder(), file + "-straight.png"), Outlined(straight, found));
            }

            // Every cell, then every glyph's shape.
            var said = found.Glyphs.Select(g => (g.Text, g.Form)).ToList();
            int read = cells.Count(c => said.Contains((c.Text, c.Form)));
            if (read < cells.Count || found.Glyphs.Count != cells.Count || found.LeftOut.Count != empty.Count || found.Notes.Count > 0)
            {
                wrong.Add($"{name}, page {page + 1}: {read} of {cells.Count} cells read, {found.Glyphs.Count} glyphs; {string.Join("; ", found.Notes.Concat(found.LeftOut.Take(4).Select(l => l.ToString())))}");
                continue;
            }

            if (cells.Count == 0)
            {
                Console.WriteLine($"    {name}, page {page + 1}: a blank page, nothing read");
                continue;
            }

            var each = new (double Typical, double Most)[cells.Count];
            Parallel.For(0, cells.Count, i => each[i] = EdgeDistance(found.Glyphs[i], cells[i]));
            var off = Enumerable.Range(0, cells.Count).Where(i => each[i].Typical > typicalMost || each[i].Most > mostMost).ToList();
            int doubted = found.Glyphs.Count(g => g.Doubt is not null);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    {name}, page {page + 1}: {found.Glyphs.Count} of {cells.Count} cells; outlines within {each.Max(e => e.Typical):F4} of the size (95 % of each), {each.Max(e => e.Most):F4} at most; {off.Count} off, {doubted} doubted{(doubted > 0 ? ": " + string.Join(", ", found.Glyphs.Where(g => g.Doubt is not null).Take(6).Select(g => $"{g} {g.Doubt}")) : "")}"));
            if (off.Count > 0)
            {
                wrong.Add($"{name}, page {page + 1}: {off.Count} of {cells.Count} glyphs are not the shape written: {string.Join(", ", off.OrderByDescending(i => each[i].Most).Take(8).Select(i => string.Create(CultureInfo.InvariantCulture, $"{cells[i].Text} {cells[i].Form} {each[i].Typical:F3}/{each[i].Most:F3}")))}");
            }

            // Print left on a glyph is said: none that is far off its shape is sure of itself.
            wrong.AddRange(off.Where(i => found.Glyphs[i].Confidence >= 1 && each[i].Most > 2 * mostMost).Select(i => $"{name}, page {page + 1}: {cells[i].Text} {cells[i].Form} is {each[i].Most:F3} off and sure of itself"));
        }

        return pages;
    }

    internal static void SheetFilteredScans(Device device)
    {
        CpuOnly(device);
        var wrong = new List<string>();
        foreach (var (name, gain, sharpen, uneven, typical, most) in new[]
                 {
                     ("a light filter", 1.8f, 0.8f, 0.4f, 0.04, 0.08), ("a filter", 3.5f, 1.4f, 0.7f, 0.04, 0.08), ("a strong filter", 6f, 2.2f, 0.9f, 0.045, 0.09),
                 })
        {
            ReadLooks(name, 180, uneven, 1f, (page, i) => Enhanced(Waved(page, 2.5, 75), gain, sharpen, 40 + i), typical, most, wrong);
        }

        Check(wrong.Count == 0, string.Join("; ", wrong));
    }

    private static ImageData Look(ImageData page, string look) => ImageTransformPipeline.Parse(look).Apply(page);

    internal static void SheetFewCells(Device device)
    {
        CpuOnly(device);
        var wrong = new List<string>();

        // A few cells written in, to write some letters again; then none at all.
        foreach (var (some, few) in new[] { ("a few cells", 37), ("no cell", int.MaxValue) })
        {
            ReadLooks($"{some} on filtered pages", 180, 0.7f, 1f, (page, i) => Enhanced(Waved(page, 2.5, 75), 3.5f, 1.4f, 70 + i), 0.04, 0.08, wrong, few);
            ReadLooks($"{some} on strongly filtered pages", 180, 0.9f, 1f, (page, i) => Enhanced(Waved(page, 2.5, 75), 6f, 2.2f, 80 + i), 0.045, 0.09, wrong, few);
            ReadLooks($"{some} on photos", 185, 0.2f, 0.5f, (page, i) => Look(OnTable(page, 1.5, 50, 120), $"perspective=0.03,seed={i + 2},curl=0.3,seed={i + 3},light=0.3,seed={i + 1},noise=3,seed={i + 4},jpeg=80"), 0.04, 0.08, wrong, few);
        }

        Check(wrong.Count == 0, string.Join("; ", wrong));
    }

    internal static void SheetPhotos(Device device)
    {
        CpuOnly(device);
        var wrong = new List<string>();

        // A font's letter made smaller to fit its cell has dots smaller than the pen it seems written with, which no pen makes:
        // here, dim and blurred, they are three pale pixels, so specks are told a little lower.
        ReadLooks("a dim photo", 185, 0.2f, 0.5f, (page, i) => Look(OnTable(page, i == 1 ? -2.5 : 1.5, 50, 120), $"perspective=0.04,seed={i + 2},curl=0.35,seed={i + 3},light=0.35,seed={i + 1},blur=0.5,noise=3,seed={i + 4},jpeg=80"), 0.04, 0.08, wrong, speck: "0.2");

        // One page a photo, the next out of a filter: nothing is asked, each is read as it is.
        ReadLooks("a photo and a filtered page", 180, 0.6f, 0.8f, (page, i) => i % 2 == 0 ? Look(OnTable(page, 2, 40, 110), "perspective=0.03,seed=5,curl=0.3,seed=4,light=0.3,seed=2,noise=3,seed=6,jpeg=80") : Enhanced(Waved(page, 2, 80), 3.5f, 1.4f, 60), 0.04, 0.08, wrong);
        Check(wrong.Count == 0, string.Join("; ", wrong));
    }

    // A page with each found glyph's box, line and ink drawn over it, for looking at.
    internal static ImageData Outlined(ImageData page, FoundGlyphs found)
    {
        int size = page.Width * page.Height;
        var pixels = new float[3 * size];
        for (int c = 0; c < 3; c++)
        {
            page.Pixels.AsSpan(page.Channels == 3 ? c * size : 0, size).CopyTo(pixels.AsSpan(c * size));
        }

        void Dot(int x, int y, float r, float g, float b)
        {
            if ((uint)x < (uint)page.Width && (uint)y < (uint)page.Height)
            {
                (pixels[y * page.Width + x], pixels[size + y * page.Width + x], pixels[2 * size + y * page.Width + x]) = (r, g, b);
            }
        }

        foreach (var glyph in found.Glyphs)
        {
            for (int x = glyph.Box.X; x < glyph.Box.Right; x++)
            {
                Dot(x, glyph.Box.Y, 0.9f, 0.1f, 0.1f);
                Dot(x, glyph.Box.Bottom - 1, 0.9f, 0.1f, 0.1f);
                Dot(x, (int)glyph.Baseline, 0.1f, 0.6f, 0.1f);
            }

            for (int y = glyph.Box.Y; y < glyph.Box.Bottom; y++)
            {
                Dot(glyph.Box.X, y, 0.9f, 0.1f, 0.1f);
                Dot(glyph.Box.Right - 1, y, 0.9f, 0.1f, 0.1f);
                var row = glyph.Ink.Row(y - glyph.Box.Y);
                for (int x = 0; x < row.Length; x++)
                {
                    if (row[x] >= 0.5f)
                    {
                        Dot(glyph.Box.X + x, y, 0.1f, 0.2f, 0.8f);
                    }
                }
            }
        }

        return new ImageData(pixels, 3, page.Height, page.Width);
    }

    // A straight stroke drawn into ink: coverage by distance from the segment.
    internal static void Stroke(float[] ink, int width, int height, float x0, float y0, float x1, float y1, float thickness, float tone = 1f)
    {
        float reach = thickness / 2 + 1, dx = x1 - x0, dy = y1 - y0, length = Math.Max(1e-6f, dx * dx + dy * dy);
        for (int y = Math.Max(0, (int)(Math.Min(y0, y1) - reach)); y < Math.Min(height, Math.Max(y0, y1) + reach); y++)
        {
            for (int x = Math.Max(0, (int)(Math.Min(x0, x1) - reach)); x < Math.Min(width, Math.Max(x0, x1) + reach); x++)
            {
                float t = Math.Clamp(((x + 0.5f - x0) * dx + (y + 0.5f - y0) * dy) / length, 0, 1), ex = x + 0.5f - x0 - t * dx, ey = y + 0.5f - y0 - t * dy;
                ink[y * width + x] = Math.Max(ink[y * width + x], tone * Math.Clamp(thickness / 2 - MathF.Sqrt(ex * ex + ey * ey) + 0.5f, 0, 1));
            }
        }
    }

    internal static void SheetPens(Device device)
    {
        CpuOnly(device);
        var sheet = SheetOf("latin-digits");
        var layout = sheet.Layout;
        const float Dpi = 300, Pen = 7;
        float unit = sheet.PixelsPerUnit(Dpi);

        // Each cell a steep stroke, a level one just over a guide, a cross or a ring of strokes, over every guide.
        (float X, float Y) At(int cell, float x, float y)
        {
            var (_, column, row) = sheet.Place(cell);
            var (cx, cy) = layout.CellCorner(column, row);
            return sheet.ToPixels(cx + x * layout.CellWidth, cy + layout.LabelHeight + 0.6f + y * (layout.CellHeight - layout.LabelHeight - 1.6f), Dpi);
        }

        var drawn = new float[1][];
        var (blank, _, _) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, skip: _ => true, also: (ink, w, h, _) =>
        {
            for (int cell = 0; cell < 10; cell++)
            {
                void Line(float x0, float y0, float x1, float y1)
                {
                    var (a, b) = At(cell, x0, y0);
                    var (c, d) = At(cell, x1, y1);
                    Stroke(ink, w, h, a, b, c, d, Pen);
                }

                Line(0.2f + 0.06f * cell, 0.02f, 0.8f - 0.06f * cell, 0.98f);          // from steep one way to steep the other
                if (cell % 2 == 1)
                {
                    float line = (layout.Baseline - layout.LabelHeight - 0.6f) / (layout.CellHeight - layout.LabelHeight - 1.6f);
                    Line(0.15f, line, 0.85f, line + 0.01f * cell);                      // along the baseline
                }
            }

            drawn[0] = (float[])ink.Clone();
        });
        foreach (var (name, look) in new (string, Func<ImageData, ImageData>)[] { ("as drawn", p => p), ("scanned", p => ImageTransformPipeline.Parse("rotate=0.7,blur=0.6,noise=4,seed=2,jpeg=75").Apply(p)) })
        {
            var found = ReadSheet(look(blank));
            Check(found.Glyphs.Count == 10, $"{name}: {found.Glyphs.Count} of 10 cells: {string.Join("; ", found.LeftOut)}");
            for (int cell = 0; cell < 10; cell++)
            {
                var glyph = found.Glyphs[cell];
                int pieces = Pieces(glyph.Ink);
                double ink = 0, expected = 0;
                foreach (float v in glyph.Ink.Values.Span)
                {
                    ink += v;
                }

                var (_, column, row) = sheet.Place(cell);
                var (cx, cy) = sheet.ToPixels(layout.CellCorner(column, row).X, layout.CellCorner(column, row).Y, Dpi);
                for (int y = (int)cy; y < cy + layout.CellHeight * unit; y++)
                {
                    for (int x = (int)cx; x < cx + layout.CellWidth * unit; x++)
                    {
                        expected += drawn[0][y * 2480 + x];
                    }
                }

                Check(pieces == 1 && Math.Abs(ink / expected - 1) < 0.08, $"{name}, cell {cell}: {pieces} pieces, {ink / expected:P1} of the ink drawn");
            }
        }

        // A blue pen over the sheet's black print, read as coloured ink: nothing of the page's, all of the pen's.
        var letters = SheetOf("latin-letters");
        var (blue, cells, empty) = FillPage(letters, 0, [SubsetFace()], SubsetFace(), 200, (0.15f, 0.25f, 0.75f));
        var (typical, most, worst) = Compared("a blue pen", ReadSheet(blue, ("ink", "coloured")), cells, empty);
        Check(typical < 0.02 && most < 0.07, $"a blue pen: {typical:F4} and {most:F4} ({worst}) off");
        Compared("a blue pen read as any ink", ReadSheet(blue), cells, empty);
        Check(ReadSheet(blue, ("ink", "dark")).Glyphs.Count == 0, "a blue pen is not dark ink");

        // A pencil: a grey not much darker than the labels.
        var (pencil, pencilled, none) = FillPage(letters, 0, [SubsetFace()], SubsetFace(), 300, (0.36f, 0.36f, 0.37f));
        (typical, most, worst) = Compared("a pencil", ReadSheet(ImageTransformPipeline.Parse("noise=4,seed=2,jpeg=80").Apply(pencil)), pencilled, none);
        Check(typical < 0.03 && most < 0.1, $"a pencil: {typical:F4} and {most:F4} ({worst}) off");
    }

    // How many separate pieces a glyph's ink has (at half coverage, corners joined).
    internal static int Pieces(GlyphCoverage ink)
    {
        var seen = new bool[ink.Width * ink.Height];
        var next = new Stack<int>();
        int pieces = 0;
        for (int i = 0; i < seen.Length; i++)
        {
            if (seen[i] || ink.Values.Span[i] < 0.4f)
            {
                continue;
            }

            int size = 0;
            seen[i] = true;
            next.Push(i);
            while (next.TryPop(out int at))
            {
                size++;
                for (int d = 0; d < 9; d++)
                {
                    int x = at % ink.Width + d % 3 - 1, y = at / ink.Width + d / 3 - 1;
                    if ((uint)x < (uint)ink.Width && (uint)y < (uint)ink.Height && !seen[y * ink.Width + x] && ink.Values.Span[y * ink.Width + x] >= 0.4f)
                    {
                        seen[y * ink.Width + x] = true;
                        next.Push(y * ink.Width + x);
                    }
                }
            }

            pieces += size >= 4 ? 1 : 0;
        }

        return pieces;
    }

    // A box of an image painted over.
    internal static ImageData Painted(ImageData image, PixelBox box, float value)
    {
        var pixels = (float[])image.Pixels.Clone();
        for (int c = 0; c < image.Channels; c++)
        {
            for (int y = Math.Max(0, box.Y); y < Math.Min(image.Height, box.Bottom); y++)
            {
                pixels.AsSpan(c * image.Width * image.Height + y * image.Width + Math.Max(0, box.X), Math.Min(image.Width, box.Right) - Math.Max(0, box.X)).Fill(value);
            }
        }

        return new ImageData(pixels, image.Channels, image.Height, image.Width);
    }

    internal static void SheetTroubles(Device device)
    {
        CpuOnly(device);
        const float Dpi = 200;
        var sheet = SheetOf("latin-letters,latin-digits*3");
        var layout = sheet.Layout;
        float unit = sheet.PixelsPerUnit(Dpi);
        var (filled, cells, empty) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, skip: i => i % 9 == 4);
        Check(empty.Count > 5, "cells left empty");
        Compared("cells left empty", ReadSheet(filled), cells, empty);

        // Each corner mark gone in turn, on a page turned a little and on one upside down.
        for (int corner = 0; corner < 4; corner++)
        {
            var (mx, my) = layout.MarkCentre(corner);
            var (px, py) = sheet.ToPixels(mx, my, Dpi);
            var torn = Painted(filled, new PixelBox((int)(px - 5 * unit), (int)(py - 4.4f * unit), (int)(9 * unit), (int)(8.8f * unit)), 1);
            foreach (double turn in (double[])[0, 183])
            {
                var found = ReadSheet(OnTable(torn, turn, 30));
                var (typical, most, worst) = Compared($"corner {corner} missing, turned {turn}", found, cells, empty);
                Check(found.Notes.Count(n => n.Contains("corner", StringComparison.Ordinal)) == 1 && typical <= 0.025 && most <= 0.09,
                    $"corner {corner} missing, turned {turn}: outlines {typical:F4} and {most:F4} ({worst}) off; {string.Join("; ", found.Notes)}");
            }
        }

        // Two corners gone: said, not guessed.
        var two = filled;
        for (int corner = 0; corner < 2; corner++)
        {
            var (px, py) = sheet.ToPixels(layout.MarkCentre(corner).X, layout.MarkCentre(corner).Y, Dpi);
            two = Painted(two, new PixelBox((int)(px - 5 * unit), (int)(py - 5 * unit), (int)(10 * unit), (int)(10 * unit)), 1);
        }

        Check(ReadSheet(two) is { Glyphs.Count: 0, Notes.Count: 1 } gone && gone.Notes[0].Contains("three are needed", StringComparison.Ordinal), "two corners missing");

        // The page mark painted over: not read, unless the page is told.
        var (_, markTop) = GlyphSheetMark.ModuleCentre(0, 0);
        var (left, top) = sheet.ToPixels(GlyphSheetLayout.MarkSize + 1.5f, markTop - 2, Dpi);
        var unmarked = Painted(filled, new PixelBox((int)left, (int)top, (int)((GlyphSheetLayout.FrameWidth - 2 * GlyphSheetLayout.MarkSize - 3) * unit), (int)(11 * unit)), 1);
        var unread = ReadSheet(unmarked);
        Check(unread.Glyphs.Count == 0 && unread.Notes.Count == 1, $"a page mark painted over: {unread.Glyphs.Count} glyphs, {string.Join("; ", unread.Notes)}");
        Compared("a page mark painted over, the page told", ReadSheet(unmarked, ("chars", "latin-letters:latin-digits*3"), ("page", "1")), cells, empty);

        // One cell filled over, one stroke run from a cell into the next.
        var (spoiled, _, _) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, also: (ink, w, h, _) =>
        {
            var (_, column, row) = sheet.Place(3);
            var (x0, y0) = sheet.ToPixels(layout.CellCorner(column, row).X + 1.5f, layout.CellCorner(column, row).Y + layout.LabelHeight + 1, Dpi);
            for (int y = (int)y0; y < y0 + (layout.CellHeight - layout.LabelHeight - 3) * unit; y++)
            {
                ink.AsSpan(y * w + (int)x0, (int)((layout.CellWidth - 3) * unit)).Fill(1);
            }

            var (_, c2, r2) = sheet.Place(16);
            var (x1, y1) = sheet.ToPixels(layout.CellCorner(c2, r2).X + 0.5f * layout.CellWidth, layout.CellCorner(c2, r2).Y + 0.6f * layout.CellHeight, Dpi);
            Stroke(ink, w, h, x1, y1, x1 + layout.CellWidth * unit, y1 + 5, 4);
        });
        var result = ReadSheet(spoiled);
        var texts = sheet.Characters.Entries.Select(e => e.Item.Text).ToList();
        Check(result.LeftOut.Count == 1 && result.LeftOut[0].Text == texts[3] && result.LeftOut[0].Reason.Contains("filled over", StringComparison.Ordinal) && result.LeftOut[0].Reason.Contains("page 1, row 1, column 4", StringComparison.Ordinal),
            $"spoiled cells: {string.Join("; ", result.LeftOut)}");
        Check(result.Glyphs.Count == sheet.Characters.Count - 1, $"{result.Glyphs.Count} glyphs beside the spoiled cell");

        // The two joined by a stroke are cut apart where they meet, each with its own ink, and both say so.
        var pair = (Left: result.Glyphs[15], Right: result.Glyphs[16]);
        float border = sheet.ToPixels(layout.CellCorner(sheet.Place(17).Column, sheet.Place(17).Row).X, 0, Dpi).X;
        Check(pair.Left.Text == texts[16] && pair.Left.Doubt?.Contains($"'{texts[17]}'", StringComparison.Ordinal) == true && pair.Left.Confidence < 1 && Math.Abs(pair.Left.Box.Right - border) <= 2 * unit
              && pair.Right.Text == texts[17] && pair.Right.Doubt?.Contains($"'{texts[16]}'", StringComparison.Ordinal) == true && pair.Right.Confidence < 1 && Math.Abs(pair.Right.Box.X - border) <= 2 * unit,
            $"two cells joined by a stroke: {pair.Left} {pair.Left.Box} {pair.Left.Doubt}; {pair.Right} {pair.Right.Box} {pair.Right.Doubt}; the border at {border:F0}");

        // A long tail that ends in the next cell, beside its own letter without touching it, stays with the letter it is of.
        var (tailed, _, _) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, skip: i => i == 17, also: (ink, w, h, _) =>
        {
            var (_, c, r) = sheet.Place(17);
            var (x, y) = sheet.ToPixels(layout.CellCorner(c, r).X, layout.CellCorner(c, r).Y, Dpi);
            Stroke(ink, w, h, x + 0.7f * layout.CellWidth * unit, y + 0.35f * layout.CellHeight * unit, x + 0.7f * layout.CellWidth * unit, y + 0.75f * layout.CellHeight * unit, 6);
            var (_, c0, r0) = sheet.Place(16);
            var (x1, y1) = sheet.ToPixels(layout.CellCorner(c0, r0).X + 0.5f * layout.CellWidth, layout.CellCorner(c0, r0).Y + 0.6f * layout.CellHeight, Dpi);
            Stroke(ink, w, h, x1, y1, x1 + 0.72f * layout.CellWidth * unit, y1 + 3, 5);
        });
        var tail = ReadSheet(tailed);
        Check(tail.Glyphs.Count == sheet.Characters.Count && tail.Glyphs[16].Box.Right > border + 2 * unit && tail.Glyphs[16].Doubt is not null && tail.Glyphs[17].Box.X > border + 4 * unit && tail.Glyphs[17].Doubt is null,
            $"a tail into the next cell: {tail.Glyphs[16].Box} {tail.Glyphs[16].Doubt}; {tail.Glyphs[17].Box} {tail.Glyphs[17].Doubt}; the border at {border:F0}");

        // Beside a letter of upright strokes in a finer pen than the page's, a speck of the paper is left out and that pen's
        // own dot kept.
        PixelBox Beside(float dot, float tone)
        {
            var (_, column, row) = sheet.Place(20);
            var (x, y) = sheet.ToPixels(layout.CellCorner(column, row).X, layout.CellCorner(column, row).Y, Dpi);
            float w0 = layout.CellWidth * unit, h0 = layout.CellHeight * unit;
            var (marked, _, _) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, skip: i => i == 20, also: (ink, w, h, _) =>
            {
                Stroke(ink, w, h, x + 0.5f * w0, y + 0.4f * h0, x + 0.6f * w0, y + 0.75f * h0, 5f);
                Stroke(ink, w, h, x + 0.6f * w0, y + 0.75f * h0, x + 0.75f * w0, y + 0.45f * h0, 5f);
                Stroke(ink, w, h, x + 0.3f * w0, y + 0.7f * h0, x + 0.3f * w0 + 0.1f, y + 0.7f * h0, dot, tone);
            });
            return ReadSheet(marked).Glyphs[20].Box;
        }

        var (speck, dotted) = (Beside(2.8f, 0.9f), Beside(5f, 1f));
        Check(speck.Width < 0.33f * layout.CellWidth * unit && dotted.Width > 0.42f * layout.CellWidth * unit, $"a speck beside a letter: {speck}; a dot: {dotted}");

        // A copy unlike its fellows is doubted: a 5 written as an x.
        var (odd, _, _) = FillPage(sheet, 0, [SubsetFace()], SubsetFace(), Dpi, skip: i => i == 52 + 16, also: Crossed(52 + 16, Dpi));
        var doubted = ReadSheet(odd).Glyphs.Where(g => g.Doubt is not null).ToList();
        Check(doubted.Count == 1 && doubted[0].Text == "5" && doubted[0].Confidence < 1 && doubted[0].Doubt!.Contains("other copies", StringComparison.Ordinal), $"doubted: {string.Join("; ", doubted.Select(d => $"{d.Text}: {d.Doubt}"))}");
    }

    // A cell written as a large x, whatever it asks for.
    internal static Action<float[], int, int, GlyphSheet> Crossed(int cell, float dpi) => (ink, w, h, sheet) =>
    {
        var layout = sheet.Layout;
        var (_, column, row) = sheet.Place(cell);
        var (x, y) = sheet.ToPixels(layout.CellCorner(column, row).X + 0.3f * layout.CellWidth, layout.CellCorner(column, row).Y + layout.Baseline, dpi);
        float reach = 0.4f * layout.CellWidth * sheet.PixelsPerUnit(dpi);
        Stroke(ink, w, h, x, y, x + reach, y - reach, 5);
        Stroke(ink, w, h, x, y - reach, x + reach, y, 5);
    };

    internal static void SheetSuite(Device device)
    {
        CpuOnly(device);
        var samples = new List<GlyphSourceSample>();
        foreach (var (name, characters, font, options) in new[]
                 {
                     ("letters", "latin-letters", SubsetFace(), (IReadOnlyDictionary<string, string>?)null),
                     ("joined forms and marks", "arabic-marks,arabic-letters", HandFace("arabic/amiri.ttf"), PageOptionsOf(("speck", "0.4"), ("overlap", "0.1"), ("ink", "any"))),
                 })
        {
            var sheet = SheetOf(characters);
            var (page, cells, _) = FillPage(sheet, 0, [HandFace("arabic/amiri.ttf"), SubsetFace()], font, 120);
            samples.Add(new GlyphSourceSample(page) { Name = name, Options = options, Glyphs = [.. cells.Select(c => new ExpectedGlyph(c.Text, c.Form, c.Box()))] });
        }

        Conformance.CheckGlyphSource(GlyphSources.Get(GlyphSources.Sheet), samples, new ContractCheckOptions { RandomCases = 6 }).ThrowIfFailed();
    }

    // Where a line's marks sit against the letter each follows, in a face: every mark over or under its own letter, its
    // ink clear of the letter's within a hundredth of the em. Returns how many marks were checked.
    internal static int MarksPlaced(string what, IFontFace face, string line)
    {
        var shaped = TextShapers.Shape(face, line, new TextRun(0, line.Length, "Arab", true) { Clusters = TextClusters.Characters });
        float pen = 0, em = face.Metrics.UnitsPerEm;
        var placed = new List<(int Cluster, float X, float Y, GlyphOutline Outline)>();
        foreach (var g in shaped)
        {
            placed.Add((g.Cluster, pen + g.XOffset, g.YOffset, face.Outline(g.Glyph)));
            pen += g.XAdvance;
        }

        int marks = 0;
        foreach (var (cluster, x, y, outline) in placed)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(line[cluster]) != UnicodeCategory.NonSpacingMark)
            {
                continue;
            }

            int own = cluster - 1;
            while (CharUnicodeInfo.GetUnicodeCategory(line[own]) == UnicodeCategory.NonSpacingMark)
            {
                own--;
            }

            var letter = placed.Last(p => p.Cluster <= own && CharUnicodeInfo.GetUnicodeCategory(line[p.Cluster]) != UnicodeCategory.NonSpacingMark && p.Cluster == placed.Where(q => q.Cluster <= own).Max(q => q.Cluster));
            Check(!outline.IsEmpty && !letter.Outline.IsEmpty, $"{what}: the mark U+{(int)line[cluster]:X4} on '{line[own]}' has ink");
            var (mx0, my0, mx1, my1) = outline.Bounds();
            var (lx0, _, lx1, _) = letter.Outline.Bounds();
            float middle = x + (mx0 + mx1) / 2;
            Check(middle >= letter.X + lx0 - 0.08f * em && middle <= letter.X + lx1 + 0.08f * em,
                $"{what}: the mark U+{(int)line[cluster]:X4} of '{line[own]}' at {cluster} stands at {middle:F0}, its letter from {letter.X + lx0:F0} to {letter.X + lx1:F0}");
            bool below = line[cluster] is '\u0650' or '\u064D';
            var (low, high) = Reach(letter.Outline, x + mx0 - letter.X, x + mx1 - letter.X);
            Check(below ? y + my1 <= low + letter.Y + 0.01f * em : y + my0 >= high + letter.Y - 0.01f * em,
                $"{what}: the mark U+{(int)line[cluster]:X4} of '{line[own]}' at {cluster} from {y + my0:F0} to {y + my1:F0}, its letter there from {low + letter.Y:F0} to {high + letter.Y:F0}");
            marks++;
        }

        return marks;

        // How low and high an outline's points reach between two places across (its bounds when none is there).
        static (float Low, float High) Reach(GlyphOutline outline, float from, float to)
        {
            float low = float.MaxValue, high = float.MinValue;
            var points = outline.Points.Span;
            for (int i = 0; i < points.Length; i += 2)
            {
                if (points[i] >= from && points[i] <= to)
                {
                    (low, high) = (Math.Min(low, points[i + 1]), Math.Max(high, points[i + 1]));
                }
            }

            var (_, y0, _, y1) = outline.Bounds();
            return low > high ? (y0, y1) : (low, high);
        }
    }

    internal static void SheetFontMarks(Device device)
    {
        CpuOnly(device);
        var sheet = SheetOf("arabic-letters,arabic-marks,arabic-indic-digits,arabic-punctuation");
        var hand = HandFace("arabic/amiri.ttf");
        var glyphs = new List<LabelledGlyph>();
        var left = new List<GlyphLeftOut>();
        for (int page = sheet.PageCount - 1; page >= 0; page--)
        {
            var (filled, _, _) = FillPage(sheet, page, [hand, SubsetFace()], hand);
            var found = ReadSheet(ImageTransformPipeline.Parse("rotate=0.9,noise=4,seed=3,jpeg=80").Apply(filled));
            glyphs.AddRange(found.Glyphs);
            left.AddRange(found.LeftOut);
        }

        var maker = FontMakers.Get(FontMakers.Traced);
        var made = maker.Make(new FontMakerRequest(new FoundGlyphs(glyphs, left), "A Sheet Hand", maker.Read(PageOptions.None)));

        // Generic text with its vowel marks: "a team meeting on Sunday", "the monthly report".
        string[] lines = ["\u0627\u0650\u062C\u0652\u062A\u0650\u0645\u064E\u0627\u0639\u064F \u0627\u0644\u0652\u0641\u064E\u0631\u0650\u064A\u0642\u0650", "\u0627\u0644\u062A\u064E\u0642\u0652\u0631\u0650\u064A\u0631\u064F \u0627\u0644\u0634\u064E\u0647\u0652\u0631\u0650\u064A\u064F"];
        int marks = lines.Sum(line => MarksPlaced("the made font", made.Face, line));
        Check(marks >= 15, $"{marks} marks checked");
        FontWriters.Save(made.Face, Path.Combine(SheetFolder(), "sheet-hand.ttf"));
        var block = TextLayout.Layout(string.Join("\n", lines), new TextStyle(made.Face, 110));
        int width = (int)block.Width + 80, height = (int)block.Height + 80;
        var ink = new float[width * height];
        TextRenderer.Draw(block, 40, 40, ink, width, height);
        ImageEncoders.Save(Path.Combine(SheetFolder(), "sheet-hand-marks.png"), new ImageData([.. ink.Select(v => 1 - Math.Clamp(v, 0, 1))], 1, height, width));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {made.Glyphs.Count} glyphs made, {made.LeftOut.Count} left out ({string.Join("; ", made.LeftOut.GroupBy(l => l.Reason).Select(g => $"{g.Count()} {g.Key}").Take(6))}); {marks} marks placed"));
    }
}
