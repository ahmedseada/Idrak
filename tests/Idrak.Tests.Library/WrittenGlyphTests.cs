// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Shaping;

// Glyphs found on ordinary written pages with their text: the sources "cells" (characters written apart) and "words"
// (joined writing cut into its letters). Pages are written without a person: lines set in a repository font (hand styles
// among them), so where each letter and mark was drawn is known, and read with another font as the reference; every glyph
// found is compared with the ink of the letter it is labelled as.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] WrittenGlyphGroup =
    [
        ("written glyphs: the joining form of each letter of a text, from the text alone, is the one the shaper sets (marks passed over, joiners and non-joiners, lengthening strokes, letters that do not join)", JoiningFormsOfText),
        ("written glyphs: cells and words are the library's sources; options refused naming the key or the range; no text, no reference font and characters it lacks are said in words", WrittenSourceRegistry),
        ("written glyphs: characters written apart, in both directions and mixed, with a reference font and without: each found under its label with its own ink, dots and marks", CellsReadBack),
        ("written glyphs: ruled lines and a table's borders are taken out; characters whose ink touches and joined letters are left out by name", CellsRuledAndTouching),
        ("written glyphs: a page's text that is not its text gives no glyphs, a wrong line only its own; more or fewer lines than the text has are paired by what agrees", WrittenWrongText),
        ("written glyphs: joined words cut into their letters, the vowel marks apart from them, written in five hands and read with another font: labels, ink and cuts against what was drawn", WordsReadBack),
        ("written glyphs: characters apart and joined words through scan looks (an office scan, a page turned 2 degrees, uneven light, low resolution, black and white)", WrittenScanLooks),
        ("written glyphs: the suite passes on cells and words", WrittenSuites),
        ("written glyphs: a font of joined words beside a font of a filled sheet, both against the hand they were written in: how near each letter comes", WordsAgainstSheet),
    ];

    // A generic letter, its lines as they are written.
    internal static readonly string[] GenericLetter =
    [
        "\u0634\u0643\u0631\u0627 \u0639\u0644\u0649 \u0631\u0633\u0627\u0644\u062A\u0643\u0645 \u0627\u0644\u0623\u062E\u064A\u0631\u0629",
        "\u0648\u0635\u0644 \u0627\u0644\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0641\u0646\u064A \u0648\u0645\u0639\u0647 \u062C\u062F\u0648\u0644 \u0627\u0644\u0642\u064A\u0627\u0633",
        "\u0646\u062D\u0628 \u0623\u0646 \u0646\u0634\u0627\u0647\u062F \u0627\u0644\u0646\u0645\u0648\u0630\u062C \u0642\u0628\u0644 \u0627\u0644\u0639\u0637\u0644\u0629",
        "\u0633\u0646\u0639\u0645\u0644 \u0645\u0639\u0643\u0645 \u0641\u064A \u0647\u0630\u0627 \u0627\u0644\u0645\u0634\u0631\u0648\u0639 \u0628\u0643\u0644 \u062B\u0642\u0629",
        "\u0648\u0646\u0631\u062C\u0648 \u0623\u0646 \u062A\u0635\u0644\u0646\u0627 \u0645\u0644\u0627\u062D\u0638\u0627\u062A\u0643\u0645 \u063A\u062F\u0627",
    ];

    // The same kind of lines with their vowel marks.
    internal static readonly string[] MarkedLines =
    [
        "\u0643\u064E\u062A\u064E\u0628\u064E \u0627\u0644\u0645\u064F\u0647\u064E\u0646\u0652\u062F\u0650\u0633\u064F \u062A\u064E\u0642\u0652\u0631\u0650\u064A\u0631\u064B\u0627",
        "\u0634\u064F\u0643\u0652\u0631\u064B\u0627 \u0639\u064E\u0644\u064E\u0649 \u0631\u0650\u0633\u064E\u0627\u0644\u064E\u062A\u0650\u0643\u064F\u0645\u0652",
        "\u0646\u064E\u0639\u0652\u0645\u064E\u0644\u064F \u0645\u064E\u0639\u064E\u0643\u064F\u0645\u0652 \u0628\u0650\u062B\u0650\u0642\u064E\u0629\u064D",
    ];

    internal static string WrittenFolder() => Directory.CreateDirectory(Path.Combine(TestPaths.Root ?? Path.GetTempPath(), "test-output", "fonts", "written")).FullName;

    // What a page of lines holds: each letter and mark drawn, in the lines' order.
    internal sealed record PageOfWriting(ImageData Image, List<WrittenCell> Letters, List<WrittenCell> Marks)
    {
        public string Text { get; init; } = "";
    }

    // Lines written with a font, one under the other, each letter's and mark's outlines kept with its label. What the font
    // lacks is written with the second one; `vary` slants each letter by up to that much and moves it off its line by a
    // quarter of it, for characters written apart.
    internal static PageOfWriting WritePage(IFontFace font, IReadOnlyList<string> lines, float size = 72, IFontFace? second = null, float vary = 0, float spacing = 1.9f, int margin = 60, bool ligatures = true, int seed = 1)
    {
        var style = new TextStyle(font, size) { Fallbacks = second is null ? [] : [second], Features = ligatures ? [] : ["-liga", "-dlig", "-clig"] };
        var letters = new List<WrittenCell>();
        var marks = new List<WrittenCell>();
        var random = new Random(seed);
        float widest = lines.Max(l => TextLayout.Layout(l, style).Lines[0].Width);
        int width = (int)widest + 2 * margin, height = (int)(lines.Count * spacing * size) + 2 * margin;
        for (int n = 0; n < lines.Count; n++)
        {
            string line = lines[n].Normalize(NormalizationForm.FormC), plain = string.Concat(line.Where(c => !IsMark(c)));
            var forms = JoiningForms.Of(line);
            var set = TextLayout.Layout(line, style).Lines[0];
            var bare = TextLayout.Layout(plain, style).Lines[0];
            float baseline = margin + (n * spacing + 1.1f) * size, start = set.RightToLeft ? width - margin - set.Width : margin;
            int at = 0;
            int through = 0;                                                   // the letters already drawn with the one before them
            for (int i = 0; i < line.Length; i++)
            {
                if (IsMark(line[i]))
                {
                    continue;
                }

                int own = at++;
                if (i < through)
                {
                    continue;
                }

                var glyphs = set.Glyphs.Where(g => g.Cluster == i && !g.Font.Outline(g.Glyph).IsEmpty).ToList();
                if (glyphs.Count == 0)
                {
                    continue;
                }

                int last = i + 1;
                while (last < line.Length && IsMark(line[last]))
                {
                    last++;
                }

                // Letters after it that the font has drawn in the same glyph.
                string text = line[i].ToString();
                int next = last;
                while (next < line.Length && forms[next] is "medi" or "fina" && font.Glyph(line[next]) != 0
                       && (set.Glyphs.All(g => g.Cluster != next) || ArabicPresentationForms.Shape([line[i], line[next]], out _).Length == 1))
                {
                    // A lam and its alef are one letter, in however many glyphs the font draws them.
                    glyphs.AddRange(set.Glyphs.Where(g => g.Cluster == next && !g.Font.Outline(g.Glyph).IsEmpty));
                    text += line[next];
                    next++;
                }

                through = next;
                string? form = forms[i];
                if (text.Length > 1)
                {
                    form = forms[i] is "medi" ? forms[next - 1] is "medi" ? "medi" : "fina" : forms[next - 1] is "medi" ? "init" : "isol";
                }

                // The glyphs the letter has without its marks are its own; the rest are the marks', the last first in a
                // line that reads right to left.
                var body = new List<PlacedGlyph>();
                foreach (var b in bare.Glyphs.Where(g => g.Cluster >= own && g.Cluster < own + text.Length))
                {
                    int k = glyphs.FindIndex(g => g.Glyph == b.Glyph);
                    if (k >= 0)
                    {
                        body.Add(glyphs[k]);
                        glyphs.RemoveAt(k);
                    }
                }

                float slant = vary * (2 * random.NextSingle() - 1), lift = vary * size / 4 * (2 * random.NextSingle() - 1);
                WrittenCell Cell(string label, string? how, IEnumerable<PlacedGlyph> of) =>
                    new(label, how, [.. of.Select(g => (Slanted(g.Font.Outline(g.Glyph), slant), g.Scale, start + g.X, baseline + lift + g.Y - set.Baseline))], baseline, size);
                letters.Add(Cell(text, form, body));
                string written = line[(i + 1)..last];
                if (glyphs.Count == written.Length)
                {
                    bool backwards = glyphs.Count > 1 && glyphs[0].Glyph != glyphs[0].Font.Glyph(written[0]) && glyphs[^1].Glyph == glyphs[^1].Font.Glyph(written[0]);
                    for (int m = 0; m < written.Length; m++)
                    {
                        marks.Add(Cell(written[m].ToString(), null, [glyphs[backwards ? written.Length - 1 - m : m]]));
                    }
                }
                else if (glyphs.Count > 0)
                {
                    marks.Add(Cell(written, null, glyphs));                     // the font draws them as one
                }
            }
        }

        var ink = new float[width * height];
        foreach (var (outline, scale, x, y) in letters.Concat(marks).SelectMany(l => l.Parts))
        {
            OutlineRasterizers.Get().Fill(outline, scale, x, y, ink, width, height);
        }

        var paper = new float[width * height];
        Array.Fill(paper, 0.97f);
        return new PageOfWriting(Inked(new ImageData(paper, 1, height, width), ink, (0.12f, 0.12f, 0.12f)), letters, marks) { Text = string.Join('\n', lines) };

        static bool IsMark(char c) => CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.NonSpacingMark;
    }

    /// <summary>What was found against what was drawn: how many letters, how many were found, under the right label with their own ink (at least 0.7 alike), right but rough, and wrong.</summary>
    internal sealed record Tally(int Drawn, int Found, int Right, int Rough, int Wrong, double Likeness, string Wrongs)
    {
        public override string ToString() =>
            string.Create(CultureInfo.InvariantCulture, $"{Found} of {Drawn} found: {Right} right, {Rough} rough, {Wrong} wrong; ink {Likeness:0.000} alike{(Wrongs.Length > 0 ? $" ({Wrongs})" : "")}");
    }

    // The glyphs found against the cells drawn. `aligned`: the page was turned or scaled since, so each is laid over its
    // cell by their middles, the cell found by its share of the page.
    internal static Tally Counted(IEnumerable<LabelledGlyph> glyphs, IReadOnlyList<WrittenCell> drawn, (double X, double Y)? scale = null)
    {
        var found = glyphs.ToList();
        var boxes = drawn.Select(d => d.Box()).ToList();
        int right = 0, rough = 0;
        double sum = 0;
        var wrongs = new List<string>();
        foreach (var glyph in found)
        {
            // The cell most of the glyph's ink lies on.
            double best = 0;
            int at = -1;
            for (int i = 0; i < drawn.Count; i++)
            {
                double alike;
                if (scale is { } s)
                {
                    double x = (glyph.Box.X + glyph.Box.Width / 2.0) * s.X, y = (glyph.Box.Y + glyph.Box.Height / 2.0) * s.Y, reach = 0.35 * drawn[i].Size;
                    var b = boxes[i];
                    if (Math.Abs(x - b.X - b.Width / 2.0) > reach || Math.Abs(y - b.Y - b.Height / 2.0) > reach)
                    {
                        continue;
                    }

                    alike = InkAlike(glyph, drawn[i], boxes[i], 1 / s.X) - 1e-3 * Math.Abs(x - b.X - b.Width / 2.0);
                }
                else
                {
                    var b = boxes[i];
                    if (b.X >= glyph.Box.Right || b.Right <= glyph.Box.X || b.Y >= glyph.Box.Bottom || b.Bottom <= glyph.Box.Y)
                    {
                        continue;
                    }

                    alike = InkAlike(glyph, drawn[i], boxes[i], null);
                }

                if (alike > best)
                {
                    (best, at) = (alike, i);
                }
            }

            // Letters the hand's font runs together in a shape of its own were cut out of it: rough at best.
            if (at >= 0 && drawn[at].Text != glyph.Text && drawn[at].Text.Contains(glyph.Text, StringComparison.Ordinal) && best >= 0.3)
            {
                rough++;
                sum += best;
                continue;
            }

            bool label = at >= 0 && drawn[at].Text == glyph.Text && drawn[at].Form == glyph.Form;
            sum += label ? best : 0;
            if (label && best >= 0.7)
            {
                right++;
            }
            else if (label && best >= 0.4)
            {
                rough++;
            }
            else
            {
                wrongs.Add(string.Create(CultureInfo.InvariantCulture, $"{glyph.Text} {glyph.Form}{(at >= 0 ? $" on {drawn[at].Text} {drawn[at].Form} {best:0.00}" : " on nothing")} sure to {glyph.Confidence:0.00}"));
            }
        }

        return new Tally(drawn.Count, found.Count, right, rough, wrongs.Count, found.Count > 0 ? sum / found.Count : 0, string.Join(", ", wrongs.Take(12)));
    }

    // How alike a glyph's ink and a drawn letter's are: twice the ink both have over all of both. A page that was scanned
    // has its letters at a scale of its own and a little out of place: the two are laid where they agree best, at most a
    // tenth of the size from middle on middle.
    private static double InkAlike(LabelledGlyph glyph, WrittenCell cell, PixelBox box, double? drawnAt)
    {
        double k = drawnAt ?? 1, dx = 0, dy = 0;
        int reach = 0;
        if (drawnAt is not null)
        {
            dx = glyph.Box.X + glyph.Box.Width / 2.0 - (box.X + box.Width / 2.0) * k;
            dy = glyph.Box.Y + glyph.Box.Height / 2.0 - (box.Y + box.Height / 2.0) * k;
            reach = (int)Math.Ceiling(0.1 * cell.Size * k);
        }

        int left = (int)Math.Floor(Math.Min(glyph.Box.X, box.X * k + dx)) - reach - 2, top = (int)Math.Floor(Math.Min(glyph.Box.Y, box.Y * k + dy)) - reach - 2;
        int width = (int)Math.Ceiling(Math.Max(glyph.Box.Right, box.Right * k + dx)) + reach + 2 - left, height = (int)Math.Ceiling(Math.Max(glyph.Box.Bottom, box.Bottom * k + dy)) + reach + 2 - top;
        var ink = new float[width * height];
        foreach (var (outline, scale, x, y) in cell.Parts)
        {
            OutlineRasterizers.Get().Fill(outline, (float)(scale * k), (float)(x * k + dx - left), (float)(y * k + dy - top), ink, width, height);
        }

        double sum = 0, most = 0;
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = Math.Clamp(ink[i], 0f, 1f);
            sum += ink[i];
        }

        for (int y = 0; y < glyph.Box.Height; y++)
        {
            foreach (float v in glyph.Ink.Row(y))
            {
                sum += v;
            }
        }

        for (int sy = -reach; sy <= reach; sy++)
        {
            for (int sx = -reach; sx <= reach; sx++)
            {
                double both = 0;
                for (int y = 0; y < glyph.Box.Height; y++)
                {
                    var row = glyph.Ink.Row(y);
                    var drawn = ink.AsSpan((glyph.Box.Y + y - top + sy) * width + glyph.Box.X - left + sx, row.Length);
                    for (int x = 0; x < row.Length; x++)
                    {
                        both += Math.Min(row[x], drawn[x]);
                    }
                }

                most = Math.Max(most, both);
            }
        }

        return sum > 0 ? 2 * most / sum : 0;
    }

    internal static FoundGlyphs ReadWriting(string source, ImageData page, string text, params (string Key, string Value)[] options)
    {
        var own = GlyphSources.Get(source);
        return own.Find(new GlyphSourceRequest(page, text, own.Read(PageOptionsOf(options))));
    }

    private static bool IsMarkGlyph(LabelledGlyph g) => g.Text.EnumerateRunes().All(r => Rune.GetUnicodeCategory(r) == UnicodeCategory.NonSpacingMark);

    private static (Tally Letters, Tally Marks) Counted(FoundGlyphs found, PageOfWriting page, (double X, double Y)? scale = null) =>
        (Counted(found.Glyphs.Where(g => !IsMarkGlyph(g)), page.Letters, scale), Counted(found.Glyphs.Where(IsMarkGlyph), page.Marks, scale));

    // The tallies, kept in a file too: a console may not show every script.
    private static void Say(string line)
    {
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {line}"));
        File.AppendAllText(Path.Combine(WrittenFolder(), "tallies.txt"), line + "\n", Encoding.UTF8);
    }

    // The page with what was found on it in frames (the letters', the marks'), to look at.
    private static void KeepWriting(string name, ImageData page, FoundGlyphs found)
    {
        ImageEncoders.Save(Path.Combine(WrittenFolder(), name + ".png"), Outlined(page, found));
    }

    private static string LeftOutSaid(FoundGlyphs found) => string.Join("; ", found.LeftOut.GroupBy(l => l.Reason.LastIndexOf(" (line", StringComparison.Ordinal) is > 0 and var at ? l.Reason[..at] : l.Reason)
        .Select(g => $"{g.Key}: {string.Join(" ", g.Select(l => l.Text + (l.Form is null ? "" : "." + l.Form)).Take(14))}{(g.Count() > 14 ? $" and {g.Count() - 14} more" : "")}"));

    internal static void JoiningFormsOfText(Device device)
    {
        CpuOnly(device);
        // Against the presentation forms the shaper's own fallback writes: each form's character is one of the four a letter has.
        var font = HandFace("arabic/amiri.ttf");
        foreach (string line in GenericLetter.Concat(MarkedLines))
        {
            var forms = JoiningForms.Of(line);
            for (int i = 0; i < line.Length; i++)
            {
                if (forms[i] is not { } form)
                {
                    continue;
                }

                // The letter set in its place and the letter set between joiners as its form says give the same glyph.
                string around = (form is "medi" or "fina" ? "\u200D" : "") + line[i] + (form is "init" or "medi" ? "\u200D" : "");
                string word = string.Concat(line.Where(c => CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark));
                int at = line[..i].Count(c => CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark);
                string[] plain = ["-liga", "-dlig", "-clig", "-calt", "-rlig"];
                var set = TextShapers.Shape(font, word, new TextRun(0, word.Length, "Arab", true) { Clusters = TextClusters.Characters }, plain).Where(g => g.Cluster == at).Select(g => g.Glyph).ToList();
                var alone = TextShapers.Shape(font, around, new TextRun(0, around.Length, "Arab", true) { Clusters = TextClusters.Characters }, plain).Where(g => g.Cluster == (around[0] == '\u200D' ? 1 : 0)).Select(g => g.Glyph).ToList();
                Check(set.SequenceEqual(alone), $"'{line}' at {i}, U+{(int)line[i]:X4} {form}: glyphs {string.Join(",", set)} in the line, {string.Join(",", alone)} in the form");
            }
        }

        Check(JoiningForms.Of("ab 12").All(f => f is null), "letters that do not join have no form");
        Check(JoiningForms.Of("\u0628\u200C\u0628") is ["isol", null, "isol"], "a non-joiner between two letters");
        Check(JoiningForms.Of("\u0628\u200D") is ["init", null] && JoiningForms.Of("\u200D\u0628") is [null, "fina"], "a joiner beside a letter");
        Check(JoiningForms.Of("\u0628\u0640\u0628") is ["init", null, "fina"], "a lengthening stroke");
        Check(JoiningForms.Of("\u0628\u064E\u0628\u0650\u0628") is ["init", null, "medi", null, "fina"], "marks passed over");
        Check(JoiningForms.Of("\u062F\u0628\u0621") is ["isol", "isol", null] && JoiningForms.Of("").Length == 0, "letters that join on one side, and on none");
    }

    internal static void WrittenSourceRegistry(Device device)
    {
        CpuOnly(device);
        string reference = FontData("arabic/amiri.ttf");
        foreach (string name in new[] { GlyphSources.Cells, GlyphSources.Words })
        {
            var source = GlyphSources.Get(name);
            Check(GlyphSources.Origin(name) == Overrides.Library && source.Keys.Contains("reference") && source.Keys.Contains("agreement"), $"{name}: the library's source: {GlyphSources.Describe()}");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("colour", "red"))), $"{name}: an option it does not take", "'colour'", "reference");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("confidence", "2"))), $"{name}: a confidence past the range", "confidence");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("passes", "0"))), $"{name}: no passes", "passes");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("lines", "no-such-segmenter"))), $"{name}: a segmenter nobody registered", "projection");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("reference", "no-such-font.ttf"))), $"{name}: a reference that is no file", "no-such-font.ttf");
            ThrowsNaming<ArgumentException>(() => source.Read(PageOptionsOf(("reference", FontData("shaping.json")))), $"{name}: a reference that is no font", "shaping.json");
            var page = WritePage(SubsetFace(), ["12 34"], 60);
            Check(ReadWriting(name, page.Image, "", ("reference", reference)) is { Glyphs.Count: 0, LeftOut.Count: 0 } none && none.Notes.Single().Contains("give the text", StringComparison.Ordinal), $"{name}: no text");
            var blank = new ImageData(Enumerable.Repeat(1f, 300 * 200).ToArray(), 1, 200, 300);
            Check(ReadWriting(name, blank, "12", ("reference", reference)) is { Glyphs.Count: 0, LeftOut.Count: 2 } empty && empty.Notes.Any(n => n.Contains("no writing", StringComparison.Ordinal)), $"{name}: a blank page");
        }

        var letter = WritePage(HandFace("arabic/FS_Hand_Style.ttf"), GenericLetter[..1]);
        var without = ReadWriting(GlyphSources.Words, letter.Image, letter.Text);
        Check(without.Glyphs.Count == 0 && without.LeftOut.Count == GenericLetter[0].Count(c => c != ' ') - 1 && without.Notes.Single().Contains("reference=FONT.ttf", StringComparison.Ordinal), $"words without a reference: {string.Join("; ", without.Notes)}");

        // A reference without the script's letters: they are left out, saying so.
        var lacking = ReadWriting(GlyphSources.Words, letter.Image, letter.Text, ("reference", FontData("extension/source-sans-3.ttf")));
        Check(lacking.Glyphs.Count < 6 && lacking.LeftOut.Count > 10, $"a reference that lacks the letters: {lacking.Glyphs.Count} glyphs; {LeftOutSaid(lacking)}");
    }

    private static readonly string[] ApartLatin = ["The quick brown fox jumps over a lazy dog", "Pack my box with five dozen jugs", "Report 2045: 1,367 items at 89% (up 2)"];
    internal static readonly string[] ApartFigures = ["0 1 2 3 4 5 6 7 8 9", "14 256 807 93", "3051 7748 6629", "9 8 7 6 5 4 3 2 1 0", "4501 8236 79 184"];
    internal static readonly string[] ApartArabic =
    [
        "\u0627 \u0628 \u062A \u062B \u062C \u062D \u062E \u062F \u0630 \u0631 \u0632 \u0633 \u0634 \u0635",
        "\u0636 \u0637 \u0638 \u0639 \u063A \u0641 \u0642 \u0643 \u0644 \u0645 \u0646 \u0647 \u0648 \u064A",
        "\u0628\u064E \u062A\u0650 \u062C\u064F \u062F\u0652 \u0633\u064B \u0639\u064D \u0642\u064E \u0644\u0650 \u0646\u064F",
        "\u0660 \u0661 \u0662 \u0663 \u0664 \u0665 \u0666 \u0667 \u0668 \u0669",
    ];

    internal static void CellsReadBack(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf"), sans = FontData("extension/source-sans-3.ttf"), dejavu = FontData("dejavu-sans-subset.ttf");
        IFontFace hand = HandFace("arabic/FS_Hand_Style.ttf"), second = HandFace("arabic/MCS-HAND.ttf");
        string[] joining = [.. ApartArabic[..3]];

        // The share of the letters that must be found, each under its own label with its own ink; none may be wrong.
        foreach (var (name, font, lines, reference, vary, share, markShare) in new (string, IFontFace, string[], string?, float, double, double)[]
                 {
                     ("figures", SubsetFace(), ApartFigures, sans, 0.08f, 1, 0),
                     ("figures, no font", SubsetFace(), ApartFigures, null, 0.08f, 1, 0),
                     ("figures that each lean their own way, some touching", SubsetFace(), ApartFigures, sans, 0.7f, 0.65, 0),
                     ("letters", SubsetFace(), ApartLatin, sans, 0.05f, 0.97, 0),
                     ("letters, no font", SubsetFace(), ApartLatin, null, 0f, 0.9, 0),
                     ("letters by their own font", HandFace("extension/source-sans-3.ttf"), ApartLatin, dejavu, 0.05f, 0.97, 0),
                     ("a hand's letters and marks", hand, joining, amiri, 0.05f, 0.85, 0.7),
                     ("a leaning hand's letters and marks", second, joining, amiri, 0.05f, 0.45, 0.1),
                     ("both directions", HandFace("arabic/amiri.ttf"), [.. ApartArabic, ApartFigures[1], "\u0628 \u062A 14 \u062C 256 \u062F"], FontData("arabic/cairo.ttf") + "|" + dejavu, 0.05f, 0.85, 0.6),
                 })
        {
            var page = WritePage(font, lines, 72, SubsetFace(), vary);
            long start = Stopwatch.GetTimestamp();
            var found = reference is null ? ReadWriting(GlyphSources.Cells, page.Image, page.Text) : ReadWriting(GlyphSources.Cells, page.Image, page.Text, ("reference", reference));
            double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
            KeepWriting("cells-" + name.Replace(", ", "-", StringComparison.Ordinal).Replace(' ', '-').Replace("'", "", StringComparison.Ordinal), page.Image, found);
            var (letters, marks) = Counted(found, page);
            Say($"{name}: letters {letters}; marks {marks}; {seconds * 1000:0} ms");
            Say($"  left out: {LeftOutSaid(found)}; notes: {string.Join("; ", found.Notes)}");
            Check(letters.Right >= share * letters.Drawn && letters.Wrong == 0 && marks.Right >= markShare * marks.Drawn, $"{name}: letters {letters}, at least {share:P0} right asked for; marks {marks}, at least {markShare:P0}; left out: {LeftOutSaid(found)}");
        }
    }

    internal static void CellsRuledAndTouching(Device device)
    {
        CpuOnly(device);
        string sans = FontData("extension/source-sans-3.ttf");
        var plain = WritePage(SubsetFace(), ApartFigures, 72, vary: 0.05f);
        int width = plain.Image.Width, height = plain.Image.Height;

        // Ruled lines under each line of writing, in grey; then the borders of a table around the rows, in black.
        var lines = new float[width * height];
        foreach (float baseline in plain.Letters.Select(l => l.Baseline).Distinct())
        {
            Stroke(lines, width, height, 10, baseline + 4, width - 10, baseline + 5, 3, 0.55f);
        }

        var table = new float[width * height];
        for (int n = 0; n <= ApartFigures.Length; n++)
        {
            float y = 60 + (n * 1.9f + 0.05f) * 72;
            Stroke(table, width, height, 14, y, width - 14, y, 3);
        }

        foreach (float x in (ReadOnlySpan<float>)[14, width - 14])
        {
            Stroke(table, width, height, x, 62, x, 60 + (ApartFigures.Length * 1.9f + 0.05f) * 72, 3);
        }

        foreach (var (name, ink, share) in new[] { ("ruled", lines, 0.9), ("a table", table, 1.0) })
        {
            var page = plain with { Image = Inked(plain.Image, ink, (0.12f, 0.12f, 0.12f)) };
            var found = ReadWriting(GlyphSources.Cells, page.Image, page.Text, ("reference", sans));
            KeepWriting("cells-" + name.Replace(' ', '-'), page.Image, found);
            var (letters, _) = Counted(found, page);
            Say($"{name}: letters {letters}; marks 0 of 0 found: 0 right, 0 rough, 0 wrong; ink 0.000 alike; ");
            Check(letters.Right >= share * letters.Drawn && letters.Wrong == 0, $"{name}: letters {letters}; {LeftOutSaid(found)}; {string.Join("; ", found.Notes)}");
        }

        // A stroke along the line from the third figure of the second line into the fourth: both are left out, named with the reason; the rest are found.
        var touched = new float[width * height];
        var row = plain.Letters.Skip(10).ToList();
        var (left, right) = (row[2].Box(), row[3].Box());
        Stroke(touched, width, height, left.Right - 8, row[2].Baseline - 3, right.X + right.Width / 2f, row[3].Baseline - 3, 6);
        var joined = ReadWriting(GlyphSources.Cells, Inked(plain.Image, touched, (0.12f, 0.12f, 0.12f)), plain.Text, ("reference", sans));
        Check(joined.LeftOut.Count == 2 && joined.LeftOut.Select(l => l.Text).SequenceEqual([row[2].Text, row[3].Text]) && joined.LeftOut.All(l => l.Reason == "its ink touches its neighbour's (line 2)") && joined.Glyphs.Count == plain.Letters.Count - 2,
            $"touching figures: {LeftOutSaid(joined)}; {joined.Glyphs.Count} glyphs");

        // Joined writing: the letters that stand alone are found, the joined ones left for the source that cuts them.
        var letter = WritePage(HandFace("arabic/FS_Hand_Style.ttf"), GenericLetter);
        var alone = ReadWriting(GlyphSources.Cells, letter.Image, letter.Text, ("reference", FontData("arabic/amiri.ttf")));
        var (apart, _) = Counted(alone, letter);
        Check(apart.Right >= 15 && apart.Wrong == 0 && alone.Glyphs.All(g => g.Form == "isol") && alone.LeftOut.Count(l => l.Reason.Contains("the source words cuts", StringComparison.Ordinal)) >= 70,
            $"joined writing read as characters apart: {apart}; {LeftOutSaid(alone)}");
    }

    internal static void WrittenWrongText(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf"), sans = FontData("extension/source-sans-3.ttf");
        var figures = WritePage(SubsetFace(), ApartFigures, 72, vary: 0.05f);
        var letters = WritePage(SubsetFace(), ApartLatin, 72, vary: 0.05f);
        var words = WritePage(HandFace("arabic/FS_Hand_Style.ttf"), GenericLetter);
        const string OtherFigures = "7 4 9 1 8 2 0 3 6 5\n60 819 233 48\n8274 1093 5510\n2 5 1 7 0 9 3 8 4 6\n7689 1540 32 961";
        foreach (var (name, source, page, text, reference) in new[]
                 {
                     ("figures with other figures", GlyphSources.Cells, figures, OtherFigures, sans),
                     ("figures with other figures, no font", GlyphSources.Cells, figures, OtherFigures, null),
                     ("letters with other letters", GlyphSources.Cells, letters, "We received your order on Monday morning\nPlease send it back to us today\nInvoice sent: see page 14 of the list", sans),
                     ("words with other words", GlyphSources.Words, words, string.Join('\n', OtherWords), amiri),
                 })
        {
            var found = reference is null ? ReadWriting(source, page.Image, text) : ReadWriting(source, page.Image, text, ("reference", reference));
            Say($"{name}: {found.Glyphs.Count} glyphs, {found.LeftOut.Count} left out; {string.Join("; ", found.Notes)}");
            Check(found.Glyphs.Count == 0 && found.LeftOut.Count == text.Count(c => !char.IsWhiteSpace(c)) - (source == GlyphSources.Words ? LamAlefs(text) : 0) && found.Notes.Any(n => n.Contains("is it this page's text?", StringComparison.Ordinal)),
                $"{name}: {found.Glyphs.Count} glyphs, {found.LeftOut.Count} left out; {string.Join("; ", found.Notes)}; {LeftOutSaid(found)}");
        }

        // One line of another text: its glyphs are left out, the other lines' are not.
        string[] one = [.. GenericLetter];
        one[2] = OtherWords[1];
        var wrong = ReadWriting(GlyphSources.Words, words.Image, string.Join('\n', one), ("reference", amiri));
        var (right, _) = Counted(wrong, words);
        Say($"one line of five of another text: letters {right}; marks 0 of 0 found: 0 right, 0 rough, 0 wrong; ink 0.000 alike; ");
        Check(wrong.LeftOut.Count(l => l.Reason == "its line's writing does not agree with the text (line 3)") == OtherWords[1].Count(c => c != ' ') - LamAlefs(OtherWords[1]) && right.Right >= 80 && right.Wrong <= 1, $"one wrong line: {right}; {LeftOutSaid(wrong)}");

        // A line of the text that is not on the page, and a line on the page the text leaves out: the rest are paired.
        string[] more = [GenericLetter[0], OtherWords[0], .. GenericLetter[1..]];
        var missing = ReadWriting(GlyphSources.Words, words.Image, string.Join('\n', more), ("reference", amiri));
        var (paired, _) = Counted(missing, words);
        Check(paired.Right >= 100 && paired.Wrong <= 1 && missing.LeftOut.Count(l => l.Reason.EndsWith("(line 2)", StringComparison.Ordinal)) == OtherWords[0].Count(c => c != ' ') - LamAlefs(OtherWords[0]) && missing.Notes.Any(n => n.Contains("6 lines and 5 lines of writing", StringComparison.Ordinal)),
            $"a line more than the page: {paired}; {LeftOutSaid(missing)}; {string.Join("; ", missing.Notes)}");
        var fewer = ReadWriting(GlyphSources.Words, words.Image, string.Join('\n', GenericLetter.Where((_, i) => i != 1)), ("reference", amiri));
        var (kept, _) = Counted(fewer, words);
        Check(kept.Right >= 75 && kept.Wrong <= 1 && fewer.Notes.Any(n => n.Contains("4 lines and 5 lines of writing", StringComparison.Ordinal)), $"a line fewer than the page: {kept}; {LeftOutSaid(fewer)}; {string.Join("; ", fewer.Notes)}");
        static int LamAlefs(string text) => text.Zip(text.Skip(1)).Count(p => p is ('\u0644', '\u0627' or '\u0623'));
    }

    // Lines of another generic text: a meeting, a talk, a program's speed.
    internal static readonly string[] OtherWords =
    [
        "\u0627\u062C\u062A\u0645\u0639 \u0627\u0644\u0641\u0631\u064A\u0642 \u0635\u0628\u0627\u062D \u0627\u0644\u064A\u0648\u0645", "\u0642\u062F\u0645 \u0627\u0644\u0632\u0645\u0644\u0627\u0621 \u0639\u0631\u0636\u0627 \u0642\u0635\u064A\u0631\u0627",
        "\u062A\u062D\u0633\u0646\u062A \u0633\u0631\u0639\u0629 \u0627\u0644\u0628\u0631\u0646\u0627\u0645\u062C \u0643\u062B\u064A\u0631\u0627", "\u064A\u0628\u062F\u0623 \u0627\u0644\u062A\u062F\u0631\u064A\u0628 \u064A\u0648\u0645 \u0627\u0644\u0623\u062D\u062F",
        "\u0634\u0643\u0631\u0627 \u0644\u0644\u062C\u0645\u064A\u0639",
    ];

    internal static void WordsReadBack(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf"), harmattan = FontData("extension/harmattan.ttf"), cairo = FontData("arabic/cairo.ttf");

        var over = new List<string>();

        // What must be found right, and the most that may be wrong, of the letters and of the marks: hands that keep to
        // one line are cut nearly whole; calligraphic ones, whose letters stand over each other, less.
        foreach (var (name, reference, share, most, markShare) in new[]
                 {
                     ("arabic/FS_Hand_Style.ttf", amiri, 0.8, 0.02, 0.75), ("arabic/MCS-HAND.ttf", amiri, 0.65, 0.04, 0.5), ("arabic/mohareb-hand.ttf", amiri, 0.55, 0.02, 0.45),
                     ("arabic/arbfonts-diwany-thuluth.ttf", amiri, 0.6, 0.06, 0.45), ("arabic/mcs-diwany-jaly-s-u.ttf", amiri, 0.5, 0.1, 0.25), ("extension/harmattan.ttf", amiri, 0.9, 0.01, 0.85),
                     ("arabic/amiri.ttf", harmattan, 0.65, 0.12, 0.6), ("arabic/cairo.ttf", amiri, 0.75, 0.02, 0.7), ("arabic/reem-kufi.ttf", cairo, 0.75, 0.02, 0.7),
                 })
        {
            foreach (var (kind, lines) in new[] { ("plain", GenericLetter), ("marked", MarkedLines) })
            {
                var page = WritePage(HandFace(name), lines);
                long start = Stopwatch.GetTimestamp();
                var found = ReadWriting(GlyphSources.Words, page.Image, page.Text, ("reference", reference));
                double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
                KeepWriting($"words-{Path.GetFileNameWithoutExtension(name)}-{kind}", page.Image, found);
                var (letters, marks) = Counted(found, page);
                string what = $"{Path.GetFileNameWithoutExtension(name)} by {Path.GetFileNameWithoutExtension(reference)}, {kind}";
                Say($"{what}: letters {letters}; marks {marks}; {seconds * 1000:0} ms");
                Say($"  left out: {LeftOutSaid(found)}; notes: {string.Join("; ", found.Notes)}");
                if (letters.Right < share * letters.Drawn || letters.Wrong > Math.Max(1, most * letters.Drawn) || marks.Right < markShare * marks.Drawn || marks.Wrong > Math.Max(1, 0.06 * marks.Drawn))
                {
                    over.Add($"{what}: letters {letters}, at least {share:P0} right and at most {most:P0} wrong asked for; marks {marks}, at least {markShare:P0}; {LeftOutSaid(found)}");
                }
            }
        }

        Check(over.Count == 0, string.Join("\n", over));
    }

    internal static void WrittenScanLooks(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf"), sans = FontData("extension/source-sans-3.ttf");
        var over = new List<string>();
        foreach (var (name, source, page, reference) in new[]
                 {
                     ("figures", GlyphSources.Cells, WritePage(SubsetFace(), ApartFigures, 72, vary: 0.05f), sans),
                     ("letters", GlyphSources.Cells, WritePage(SubsetFace(), ApartLatin, 72, vary: 0.05f), sans),
                     ("words", GlyphSources.Words, WritePage(HandFace("arabic/FS_Hand_Style.ttf"), GenericLetter), amiri),
                     ("marked words", GlyphSources.Words, WritePage(HandFace("extension/harmattan.ttf"), MarkedLines), amiri),
                     ("a hand's marked words", GlyphSources.Words, WritePage(HandFace("arabic/FS_Hand_Style.ttf"), MarkedLines, 110), amiri),
                 })
        {
            foreach (var (look, transform, share) in new[]
                     {
                         ("an office scan", "blur=0.6,noise=5,seed=5,jpeg=70", 0.75), ("turned", "rotate=2,noise=4,seed=6,jpeg=70", 0.7), ("uneven light", "light=0.45,seed=3,noise=5,seed=9,jpeg=60", 0.7),
                         ("black and white", "rotate=0.6,binarize=150", 0.7), ("a low resolution", "lowres=0.5,noise=3,seed=3", 0.6),
                     })
            {
                var scan = ImageTransformPipeline.Parse(transform).Apply(page.Image);
                var found = ReadWriting(source, scan, page.Text, ("reference", reference), ("straightened", "on"));
                KeepWriting($"look-{name}-{look}".Replace("'", "", StringComparison.Ordinal).Replace(' ', '-'), found.Straightened ?? scan, found);
                double kx = (double)page.Image.Width / scan.Width, ky = (double)page.Image.Height / scan.Height;
                var (letters, marks) = Counted(found, page, (kx, ky));
                Say($"{name}, {look}: letters {letters}; marks {marks}; ");
                Say($"  left out: {LeftOutSaid(found)}; notes: {string.Join("; ", found.Notes)}");
                if (letters.Right + letters.Rough < share * letters.Drawn || letters.Wrong > 0.05 * letters.Drawn || marks.Right < (share - 0.1) * marks.Drawn || marks.Wrong > 0.06 * marks.Drawn)
                {
                    over.Add($"{name}, {look}: letters {letters}, at least {share:P0} asked for; marks {marks}; {LeftOutSaid(found)}; {string.Join("; ", found.Notes)}");
                }
            }
        }

        Check(over.Count == 0, string.Join("\n", over));
    }

    internal static void WrittenSuites(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf"), sans = FontData("extension/source-sans-3.ttf");
        GlyphSourceSample Sample(string name, PageOfWriting page, params (string Key, string Value)[] options) =>
            new(page.Image, page.Text) { Name = name, Options = PageOptionsOf(options), Paper = 0.97f };
        ExpectedGlyph[] Expected(PageOfWriting page) => [.. page.Letters.Select(l => new ExpectedGlyph(l.Text, l.Form, l.Box()))];
        var figures = WritePage(SubsetFace(), ApartFigures[..3], 48);
        Conformance.CheckGlyphSource(GlyphSources.Get(GlyphSources.Cells),
            [
                Sample("figures", figures, ("reference", sans)) with { Glyphs = Expected(figures) },
                Sample("figures without a font", figures, ("speck", "0.4"), ("rulings", "off")) with { Glyphs = Expected(figures) },
                Sample("letters and marks", WritePage(HandFace("arabic/FS_Hand_Style.ttf"), ApartArabic[1..3], 48), ("reference", amiri), ("confidence", "0.3")),
            ], new ContractCheckOptions { RandomCases = 6 }).ThrowIfFailed();
        Conformance.CheckGlyphSource(GlyphSources.Get(GlyphSources.Words),
            [
                Sample("words", WritePage(HandFace("arabic/FS_Hand_Style.ttf"), GenericLetter[..2], 48), ("reference", amiri)),
                Sample("words with marks, of a leaning hand", WritePage(HandFace("arabic/MCS-HAND.ttf"), MarkedLines, 48), ("reference", amiri), ("passes", "1"), ("confidence", "0.4")),
            ], new ContractCheckOptions { RandomCases = 6 }).ThrowIfFailed();
    }

    internal static void WordsAgainstSheet(Device device)
    {
        CpuOnly(device);
        string amiri = FontData("arabic/amiri.ttf");
        foreach (string name in new[] { "arabic/FS_Hand_Style.ttf", "extension/harmattan.ttf" })
        {
            var hand = HandFace(name);
            string plain = Path.GetFileNameWithoutExtension(name);

            // The hand on a sheet, and the same hand in joined lines, both scanned alike.
            const string Scan = "blur=0.5,noise=4,seed=3,jpeg=80";
            var sheet = SheetOf("arabic-letters");
            var fromSheet = new List<LabelledGlyph>();
            var sheetOff = new List<double>();
            for (int page = 0; page < sheet.PageCount; page++)
            {
                var (filled, cells, _) = FillPage(sheet, page, [HandFace("arabic/amiri.ttf")], hand);
                var read = ReadSheet(ImageTransformPipeline.Parse(Scan).Apply(filled));
                fromSheet.AddRange(read.Glyphs);
                sheetOff.AddRange(read.Glyphs.Zip(cells).Select(p => EdgeDistance(p.First, p.Second).Typical));
            }

            // The letters once by themselves too: a font keeps a letter's joined forms only with the letter as it stands alone.
            var lines = WritePage(hand, [.. GenericLetter, .. OtherWords, .. ApartArabic[..3]], 130);
            var words = ReadWriting(GlyphSources.Words, ImageTransformPipeline.Parse(Scan).Apply(lines.Image), lines.Text, ("reference", amiri));
            KeepWriting($"fonts-{plain}-page", lines.Image, words);
            Say($"{plain}, joined lines and the letters by themselves: {words.Glyphs.Count} glyphs; left out: {LeftOutSaid(words)}; {string.Join("; ", words.Notes)}");
            Check(words.Glyphs.Count >= 200, $"{plain}: {words.Glyphs.Count} glyphs of joined lines; {LeftOutSaid(words)}; {string.Join("; ", words.Notes)}");
            var boxes = lines.Letters.Select(l => (Letter: l, Box: l.Box())).ToList();
            var wordsOff = new List<double>();
            var lineOff = new List<double>();
            foreach (var glyph in words.Glyphs.Where(g => !IsMarkGlyph(g)))
            {
                var own = boxes.Where(b => b.Letter.Text == glyph.Text && b.Letter.Form == glyph.Form).MinBy(b => Math.Abs(b.Box.X + b.Box.Width / 2.0 - glyph.Box.X - glyph.Box.Width / 2.0) + Math.Abs(b.Box.Y + b.Box.Height / 2.0 - glyph.Box.Y - glyph.Box.Height / 2.0));
                

                // The size and the line a page of words gives are the reference font's idea of them; the ink is compared at the hand's own.
                wordsOff.Add(own.Letter is null ? 1 : EdgeDistance(glyph, own.Letter, asDrawn: true).Typical);
                if (own.Letter is not null)
                {
                    lineOff.Add((glyph.Baseline - own.Letter.Baseline) / own.Letter.Size);
                }

            }

            sheetOff.Sort();
            wordsOff.Sort();
            static double At(List<double> sorted, double share) => sorted[(int)(share * (sorted.Count - 1))];
            var kinds = words.Glyphs.Select(g => (g.Text, g.Form)).Distinct().Count();
            Say(string.Create(CultureInfo.InvariantCulture,
                $"{plain}: a glyph's outline from the hand's, in shares of the size (95 % of each): the sheet's {At(sheetOff, 0.5):F4} in the middle, {At(sheetOff, 0.9):F4} for nine in ten, {At(sheetOff, 1):F4} at most ({fromSheet.Count} letters and forms); the words' {At(wordsOff, 0.5):F4}, {At(wordsOff, 0.9):F4}, {At(wordsOff, 1):F4} ({words.Glyphs.Count} glyphs of {kinds} letters and forms, {words.LeftOut.Count} left out); the line they stand on, against the hand's: {lineOff.Order().First():F3} to {lineOff.Max():F3}, {At([.. lineOff.Order()], 0.5):F3} in the middle"));
            Check(At(sheetOff, 1) < 0.02 && At(wordsOff, 0.5) < 0.03 && At(wordsOff, 0.9) < 0.12, $"{plain}: the sheet's outlines {At(sheetOff, 1):F4} off at most, the words' {At(wordsOff, 0.5):F4} in the middle and {At(wordsOff, 0.9):F4} for nine in ten");

            // The two fonts' own look at a line neither was made from.
            const string Line = "\u0633\u0646\u0631\u0633\u0644 \u0627\u0644\u0646\u0645\u0648\u0630\u062C \u0645\u0639 \u0627\u0644\u062A\u0642\u0631\u064A\u0631";
            var maker = FontMakers.Get(FontMakers.Traced);
            var rlig = maker.Read(PageOptionsOf(("ligature-feature", "rlig")));
            var drawn = new List<ImageData>();
            foreach (var face in new[] { hand, maker.Make(new FontMakerRequest(new FoundGlyphs(fromSheet, []), "Of a sheet", rlig)).Face, maker.Make(new FontMakerRequest(words, "Of words", rlig)).Face })
            {
                var block = TextLayout.Layout(Line, new TextStyle(face, 110));
                int width = (int)block.Width + 60, height = 230;
                var ink = new float[width * height];
                TextRenderer.Draw(block, 30, 30, ink, width, height);
                drawn.Add(new ImageData([.. ink.Select(v => 1 - Math.Clamp(v, 0, 1))], 1, height, width));
            }

            int wide = drawn.Max(d => d.Width), tall = drawn.Sum(d => d.Height);
            var all = new float[wide * tall];
            Array.Fill(all, 1f);
            int top = 0;
            foreach (var image in drawn)
            {
                for (int y = 0; y < image.Height; y++)
                {
                    image.Pixels.AsSpan(y * image.Width, image.Width).CopyTo(all.AsSpan((top + y) * wide + wide - image.Width));
                }

                top += image.Height;
            }

            ImageEncoders.Save(Path.Combine(WrittenFolder(), $"fonts-{plain}.png"), new ImageData(all, 1, tall, wide));
        }
    }
}
