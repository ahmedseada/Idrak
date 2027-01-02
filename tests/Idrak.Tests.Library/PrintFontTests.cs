// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Imaging;
using Idrak.Imaging.Shaping;

// Fonts made of print. Pages are made up: words of letters in any order, set in a repository font at a page's size, blurred
// and grained as a scan does; the font made of them is checked letter by letter against the one they were set in, by what
// tells a letter from its neighbours (its pieces and holes) and by how thick its strokes are. What print needs is checked
// by itself too: the scan undone, copies with their dots run together or holes filled, letters typed without their mark,
// signs turned round, words drawn out, layout tables larger than one subtable.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PrintFontGroup =
    [
        ("fonts of print: pages set in a font, blurred and grained as scans are, give that font back: the letters with the pieces and holes they have and strokes as thick, not as thick as the scan shows them", PrintedPages),
        ("fonts of print: what a scan did to letters is told from them (how far it spread their edges, how dark its black is) and undone: as much black as there was before", ScanUndone),
        ("fonts of print: a letter is made of the copies that show its dot apart and its hole open, few as they are, and the others are left out saying so; copies of another shape are not mixed in", WholeCopies),
        ("fonts of print: a letter that is written without its mark on every page is left out and made of its letter and the mark another has; a form no page shows is made of the font's parts", MarksGiven),
        ("fonts of print: signs that right-to-left text shows turned round are labelled as the signs they look like on the page, and set again look as they did", SignsTurned),
        ("fonts of print: words drawn out by long strokes between their letters are read as the same words, the strokes no letter's", WordsDrawnOut),
        ("fonts of print: a letter that is a word by itself and is written in its beginning form with a stroke drawn out of it is told from the letter alone, which the text writes the same", LoneLetters),
        ("fonts of print: letters the page sets as one piece, named by the caller, are found as one and are one glyph of the font", SetAsOne),
        ("fonts of print: a stroke the scan broke is closed along its own ink, never through the dot beside it; what a cut left of the next letter is taken off, a dot that stands over the cut is not; a tall piece is no dot", CutsAndBreaks),
        ("font maps: layout tables of more bytes than 16-bit offsets reach are made in several subtables reached by extension lookups: every alternate and mark is found", LargeLayoutTables),
        ("made fonts: alternates are on or off in every way a switch is written, 1 among them, and most-alternates says how many", AlternatesCounted),
    ];

    private const string PrintedLetters = "\u0627\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A";

    // Lines of made-up words, every letter about as often as every other.
    private static string[] MadeUpLines(int count, int seed)
    {
        var random = new Random(seed);
        var bag = new List<char>();
        char Next()
        {
            if (bag.Count == 0)
            {
                bag.AddRange(PrintedLetters);
            }

            int at = random.Next(bag.Count);
            char c = bag[at];
            bag.RemoveAt(at);
            return c;
        }

        string Word()
        {
            var word = new char[random.Next(2, 6)];
            for (int i = 0; i < word.Length; i++)
            {
                do
                {
                    word[i] = Next();
                }
                while (i > 0 && word[i] == '\u0627' && word[i - 1] == '\u0644');  // a lam and its alef are one letter
            }

            return new string(word);
        }

        return [.. Enumerable.Range(0, count).Select(_ => string.Join(' ', Enumerable.Range(0, 7).Select(_ => Word())))];
    }

    // A glyph of a face drawn black at so many pixels an em, with room around it.
    private static (float[] Ink, int Width, int Height, double Line, double Left) Blackened(IFontFace face, int glyph, double size, int room = 20)
    {
        var outline = face.Outline(glyph);
        var (x0, y0, x1, y1) = outline.Bounds();
        double scale = size / face.Metrics.UnitsPerEm;
        int width = (int)Math.Ceiling((x1 - x0) * scale) + 2 * room, height = (int)Math.Ceiling((y1 - y0) * scale) + 2 * room;
        var ink = new float[width * height];
        OutlineRasterizers.Get().Fill(outline, (float)scale, (float)(room - x0 * scale), (float)(room + y1 * scale), ink, width, height);
        for (int i = 0; i < ink.Length; i++)
        {
            ink[i] = Math.Clamp(ink[i], 0f, 1f);
        }

        return (ink, width, height, room + y1 * scale, room);
    }

    // Ink spread by a normal spread of so many pixels, as dark as `black`.
    private static float[] Spread(float[] ink, int width, double spread, float black = 1)
    {
        int reach = (int)Math.Ceiling(4 * spread), height = ink.Length / width;
        double[] weights = [.. Enumerable.Range(-reach, 2 * reach + 1).Select(k => Math.Exp(-0.5 * k * k / (spread * spread)))];
        double all = weights.Sum();
        float[] Along(float[] from, int step, int along, int lines)
        {
            var to = new float[from.Length];
            for (int i = 0; i < from.Length; i++)
            {
                int at = step == 1 ? i % width : i / width;
                double sum = 0;
                for (int k = Math.Max(-reach, -at); k <= Math.Min(reach, along - 1 - at); k++)
                {
                    sum += weights[k + reach] * from[i + k * step];
                }

                to[i] = (float)(sum / all);
            }

            return to;
        }

        var spreaded = Along(Along(ink, 1, width, height), width, height, width);
        return [.. spreaded.Select(v => Math.Clamp(black * v, 0f, 1f))];
    }

    private static LabelledGlyph Scanned(string text, string? form, (float[] Ink, int Width, int Height, double Line, double Left) drawn, float[] ink, double size) =>
        new(text, form, new GlyphCoverage(ink, drawn.Width, drawn.Height), new PixelBox(0, 0, drawn.Width, drawn.Height), new PixelBox(0, 0, drawn.Width, drawn.Height), (float)drawn.Line, (float)size);

    // The glyph a face shows for a letter in a joining form.
    private static int Shown(IFontFace face, string letter, string? form)
    {
        string text = (form is "medi" or "fina" ? "\u200D" : "") + letter + (form is "init" or "medi" ? "\u200D" : "");
        return ShapeJoined(face, text).First(g => g.Glyph != 0 && !face.Outline(g.Glyph).IsEmpty).Glyph;
    }

    internal static void PrintedPages(Device device)
    {
        CpuOnly(device);
        var print = HandFace("arabic/cairo.ttf");
        string amiri = FontData("arabic/amiri.ttf");
        var found = new List<LabelledGlyph>();
        var left = new List<GlyphLeftOut>();
        for (int page = 0; page < 3; page++)
        {
            var written = WritePage(print, MadeUpLines(12, 11 + page), 58, ligatures: false);
            var scan = ImageTransformPipeline.Parse(string.Create(CultureInfo.InvariantCulture, $"blur=1.5,noise=4,seed={page + 3},jpeg=85")).Apply(written.Image);
            var read = ReadWriting(GlyphSources.Words, scan, written.Text, ("reference", amiri));
            found.AddRange(read.Glyphs);
            left.AddRange(read.LeftOut);
        }

        var maker = FontMakers.Get(FontMakers.Traced);
        var made = maker.Make(new FontMakerRequest(new FoundGlyphs(found, left), "Printed", maker.Read(PageOptionsOf((TracedFontMaker.AlternatesKey, "off")))));
        Say($"{found.Count} glyphs found, {left.Count} left out; {made.Metrics}; {made.Metrics.Measured}");
        Check(made.Metrics.Measured.Contains("the scan had spread its edges", StringComparison.Ordinal), $"the scan is told: {made.Metrics.Measured}");

        // The stroke that draws a join out is the print's own: as thick as its strokes are, about where they meet.
        int stroke = made.Face.Glyph(0x640);
        var (_, under, _, over) = made.Face.Outline(stroke).Bounds();
        Check(stroke != 0 && (over - under) / made.Metrics.Pen is > 0.5f and < 1.5f && under < made.Metrics.XHeight / 2f, $"the stroke that draws a join out: {under:0} to {over:0}, a pen of {made.Metrics.Pen}");

        // Letter by letter at one size: the made font's em is the reference's idea of the page's.
        const double Size = 200;
        var letters = found.GroupBy(g => (g.Text, g.Form)).Where(g => g.Count() >= 4 && g.Key.Text.Length == 1).Select(g => g.Key).ToList();
        double Tall(IFontFace face, double size) => InkMeasure.Median([.. letters.Select(l => Blackened(face, Shown(face, l.Text, l.Form), size)).Select(d => (double)d.Height - 40)]);
        double scale = Tall(print, Size) / Tall(made.Face, Size);
        var wrong = new List<string>();
        var thick = new List<double>();
        foreach (var (text, form) in letters)
        {
            var (own, width, _, _, _) = Blackened(print, Shown(print, text, form), Size);
            var (ours, wide, _, _, _) = Blackened(made.Face, Shown(made.Face, text, form), Size * scale);
            double pen = made.Metrics.Pen * Size * scale / made.Metrics.UnitsPerEm, least = 0.1 * pen * pen;
            var (pieces, holes) = InkForm.Of(own, width, least);
            var (piecesMade, holesMade) = InkForm.Of(ours, wide, least);

            // Dots that nearly touch may come out as one: a letter with some has some.
            if (pieces > 1 != piecesMade > 1 || piecesMade > pieces || holes != holesMade)
            {
                wrong.Add($"{text} {form}: {piecesMade} pieces, {holesMade} holes for {pieces}, {holes}");
            }

            thick.Add(2 * ours.Sum(v => (double)v) / InkForm.Outline(ours, wide) / (2 * own.Sum(v => (double)v) / InkForm.Outline(own, width)));
        }

        double usual = InkMeasure.Median(thick);
        Say(string.Create(CultureInfo.InvariantCulture, $"{letters.Count} letters and forms: strokes {usual:0.000} of what they were set in; {wrong.Count} with other pieces or holes: {string.Join("; ", wrong)}"));
        Check(letters.Count >= 60 && wrong.Count <= letters.Count / 12, $"letters with what they have: {wrong.Count} of {letters.Count} without: {string.Join("; ", wrong)}");
        Check(usual is > 0.9 and < 1.12, string.Create(CultureInfo.InvariantCulture, $"strokes as thick as those the pages were set in: {usual:0.000}"));
    }

    internal static void ScanUndone(Device device)
    {
        CpuOnly(device);
        var face = HandFace("arabic/cairo.ttf");
        const double Size = 96;
        foreach (var (spread, black) in new[] { (1.5, 1f), (2.4, 0.85f), (3.4, 1f) })
        {
            var letters = PrintedLetters.Select(c => (Text: c.ToString(), Drawn: Blackened(face, face.Glyph(c), Size))).ToList();
            var scanned = letters.Select(l => (Scanned(l.Text, null, l.Drawn, Spread(l.Drawn.Ink, l.Drawn.Width, spread, black), Size), default(JoinEnds))).ToList();
            var blur = ScanBlur.Of(scanned, one: false, threads: 4);
            var ratios = letters.Zip(scanned).Select(p => (double)blur.Undone(p.Second.Item1, 1, 0, out _).Ink.Values.Span.ToArray().Count(v => v >= 0.5f) / p.First.Drawn.Ink.Count(v => v >= 0.5f)).ToList();
            Say(string.Create(CultureInfo.InvariantCulture, $"spread {spread} px, black {black}: told {blur.Spread * Size:0.00}, {blur.Black:0.00}; black {InkMeasure.Median(ratios):0.000} of what it was ({ratios.Min():0.00} to {ratios.Max():0.00})"));
            Check(Math.Abs(blur.Spread * Size / spread - 1) < 0.15 && Math.Abs(blur.Black / black - 1) < 0.1, string.Create(CultureInfo.InvariantCulture, $"spread {spread}, black {black}: told {blur.Spread * Size:0.00}, {blur.Black:0.00}"));
            Check(InkMeasure.Median(ratios) is > 0.92 and < 1.08, string.Create(CultureInfo.InvariantCulture, $"spread {spread}: {InkMeasure.Median(ratios):0.000} of the black there was"));
        }

        Check(ScanBlur.Of([], one: false, threads: 1) == ScanBlur.None, "no letters, no scan");
    }

    // Copies of a letter, the ink between its body and its dot or in its hole filled in all but a few.
    private static IEnumerable<LabelledGlyph> Copies(IFontFace face, string text, string? form, int whole, int run, Action<float[], int> filled, int loose)
    {
        const double Size = 96;
        var drawn = Blackened(face, Shown(face, text, form), Size);
        for (int i = 0; i < whole + run; i++)
        {
            float[] ink = (float[])drawn.Ink.Clone();
            if (i >= whole)
            {
                filled(ink, drawn.Width);
            }

            yield return Scanned(text, form, drawn, Spread(ink, drawn.Width, 1.4 + 0.05 * (i % 3)), Size) with { Parts = loose, Loose = i < whole ? loose : 0, Confidence = 0.9f };
        }
    }

    internal static void WholeCopies(Device device)
    {
        CpuOnly(device);
        const string Beh = "\u0628", Heh = "\u0647", Waw = "\u0648";
        var face = HandFace("arabic/cairo.ttf");

        // A dot run together with its letter: every column with both is ink from the one to the other.
        static void Dot(float[] ink, int width)
        {
            for (int x = 0; x < width; x++)
            {
                var rows = Enumerable.Range(0, ink.Length / width).Where(y => ink[y * width + x] >= 0.5f).ToList();
                for (int y = rows.Count > 0 ? rows[0] : 0; rows.Count > 0 && y <= rows[^1]; y++)
                {
                    ink[y * width + x] = 1;
                }
            }
        }

        // The other letters a print is known by.
        LabelledGlyph[] others = [.. PrintedLetters.Where(c => c is not ('\u0628' or '\u0647' or '\u0648')).SelectMany(c => Copies(face, c.ToString(), null, 4, 0, (_, _) => { }, 0))];
        MadeFont Made(IEnumerable<LabelledGlyph> copies)
        {
            var maker = FontMakers.Get(FontMakers.Traced);
            return maker.Make(new FontMakerRequest(new FoundGlyphs([.. others, .. copies], []), "Copies", maker.Read(PageOptionsOf((TracedFontMaker.MostAlternatesKey, "2")))));
        }

        (int Pieces, int Holes) Of(MadeFont made, string letter)
        {
            var (ink, width, _, _, _) = Blackened(made.Face, made.Face.Glyph(letter[0]), 200);
            return InkForm.Of(ink, width, 30);
        }

        var dotted = Made(Copies(face, Beh, null, 4, 26, Dot, 1));
        Check(Of(dotted, Beh).Pieces == 2, $"a beh of 4 copies with its dot apart and 26 without: {Of(dotted, Beh)}");
        Check(dotted.LeftOut.Count(l => l.Text == Beh && l.Reason.Contains("runs together with it", StringComparison.Ordinal)) == 26, $"the others left out: {string.Join("; ", dotted.LeftOut.Where(l => l.Text == Beh).Select(l => l.Reason).Distinct())}");

        // A hole filled.
        var (black, wide, _, _, _) = Blackened(face, face.Glyph(Waw[0]), 96);
        int has = InkForm.Of(black, wide, 4).Holes;
        Check(has == 1, $"the font's waw has a hole: {has}");
        static void Full(float[] ink, int width)
        {
            InkForm.Cleared(ink, width, 0, 1e6);
            for (int i = 0; i < ink.Length; i++)
            {
                ink[i] = ink[i] >= 0.5f ? 1 : ink[i];
            }
        }

        var open = Made(Copies(face, Waw, null, 6, 24, Full, 0));
        Check(Of(open, Waw).Holes == 1, $"a waw of 6 copies with its hole open and 24 full of ink: {Of(open, Waw)}");
        Check(open.LeftOut.Count(l => l.Text == Waw && l.Reason.Contains("full of ink", StringComparison.Ordinal)) >= 20, $"the others left out: {string.Join("; ", open.LeftOut.Where(l => l.Text == Waw).Select(l => l.Reason).Distinct())}");

        // Two shapes under one label: the more common one alone, as it is.
        var mixed = Made([.. Copies(face, Heh, null, 9, 0, (_, _) => { }, 0), .. Copies(face, "\u0637", null, 6, 0, (_, _) => { }, 0).Select(g => new LabelledGlyph(Heh, null, g.Ink, g.Box, g.Region, g.Baseline, g.Size) { Confidence = 0.9f, Parts = 0, Loose = 0 })]);
        var (ours, oursWide, _, _, _) = Blackened(mixed.Face, mixed.Face.Glyph(Heh[0]), 96);
        var (own, ownWide, _, _, _) = Blackened(face, face.Glyph(Heh[0]), 96);
        double more = ours.Sum() / own.Sum();
        Check(InkForm.Of(ours, oursWide, 8) == InkForm.Of(own, ownWide, 8) && more is > 0.85 and < 1.15, string.Create(CultureInfo.InvariantCulture, $"a heh among copies of another shape: {InkForm.Of(ours, oursWide, 8)}, {more:0.00} of its ink"));
    }

    internal static void MarksGiven(Device device)
    {
        CpuOnly(device);
        const string Alef = "\u0627", Over = "\u0623", Under = "\u0625", Tah = "\u0637", Zah = "\u0638";
        var face = HandFace("arabic/cairo.ttf");
        IEnumerable<LabelledGlyph> Plain(string text, string? form, int loose) => Copies(face, text, form, 4, 0, (_, _) => { }, loose);

        // An alef with its hamza below that is an alef wherever it is written, and one with its hamza over it that is whole.
        LabelledGlyph[] bare = [.. Plain(Alef, null, 0).Select(g => new LabelledGlyph(Under, null, g.Ink, g.Box, g.Region, g.Baseline, g.Size) { Confidence = 0.9f, Parts = 1, Loose = 0, Bare = true })];
        LabelledGlyph[] all = [.. PrintedLetters.Where(c => c != Zah[0]).SelectMany(c => Plain(c.ToString(), null, 0)), .. Plain(Over, null, 1), .. bare,
            .. new[] { "init", "medi", "fina" }.SelectMany(f => Plain(Tah, f, 0)), .. Plain(Zah, "medi", 1),
            .. Plain(Tah, "fina", 0).Take(2).Select(g => new LabelledGlyph(Zah, "fina", g.Ink, g.Box, g.Region, g.Baseline, g.Size) { Confidence = 0.9f, Parts = 1, Loose = 0 })];
        var maker = FontMakers.Get(FontMakers.Traced);
        var made = maker.Make(new FontMakerRequest(new FoundGlyphs(all, []), "Marks", maker.Read(PageOptionsOf((TracedFontMaker.AlternatesKey, "off")))));
        Check(made.LeftOut.Count(l => l.Text == Under && l.Reason.Contains("without its mark everywhere", StringComparison.Ordinal)) == bare.Length, $"the bare ones are left out: {string.Join("; ", made.LeftOut.Where(l => l.Text == Under))}");

        int under = made.Face.Glyph(Under[0]), alef = made.Face.Glyph(Alef[0]);
        Check(under != 0 && made.Completion is { } completion && completion.Characters.Any(c => c.Text == Under), $"it is made: {made.Completion}");
        var (_, low, _, high) = made.Face.Outline(under).Bounds();
        var (_, foot, _, top) = made.Face.Outline(alef).Bounds();
        Check(low < foot - 30 && Math.Abs(high - top) < 30, $"an alef with its mark under it: {low:0} to {high:0}, the alef {foot:0} to {top:0}");

        // A zah shown in the middle of words, and twice at an end without its dot: its other forms are the tah's with its dot.
        foreach (string? form in new[] { null, "init", "fina" })
        {
            var (ink, width, _, _, _) = Blackened(made.Face, Shown(made.Face, Zah, form), 200);
            var (body, bodyWide, _, _, _) = Blackened(made.Face, Shown(made.Face, Tah, form), 200);
            Check(InkForm.Of(ink, width, 30).Pieces == InkForm.Of(body, bodyWide, 30).Pieces + 1 && !made.StandIns.Any(s => s.Text == Zah && s.Form == (form ?? "isol")), $"zah {form ?? "isol"}: {InkForm.Of(ink, width, 30)} for the tah's {InkForm.Of(body, bodyWide, 30)}; {string.Join("; ", made.StandIns)}");
        }
    }

    internal static void SignsTurned(Device device)
    {
        CpuOnly(device);

        // A bracket that opens in right-to-left text looks as one that closes does on its own, as every sign with a mirror.
        // A page without writing leaves every letter of its text out, by the name it would have on it.
        var blank = new ImageData([.. Enumerable.Repeat(0.97f, 200 * 400)], 1, 200, 400);
        string Shown(string text) => string.Concat(ReadWriting(GlyphSources.Cells, blank, text, ("reference", FontData("arabic/amiri.ttf"))).LeftOut.Select(l => l.Text).Where(t => !char.IsLetter(t[0])));
        string turned = Shown("(\u0628\u0631) [\u062F\u0631] <\u0631> \u00AB\u062F\u00BB");
        Check(turned == ")(][><\u00BB\u00AB", $"signs of right-to-left text as they stand on the page: {turned}");
        Check(Shown("(ab) [c] <d>") == "()[]<>", $"and of left-to-right text: {Shown("(ab) [c] <d>")}");
    }

    internal static void WordsDrawnOut(Device device)
    {
        CpuOnly(device);
        var hand = HandFace("arabic/FS_Hand_Style.ttf");
        string amiri = FontData("arabic/amiri.ttf"), Long = new('\u0640', 7);
        string[] words = ["\u0634\u0643\u0631\u0627 \u0639\u0644\u0649 \u0631\u0633\u0627\u0644\u062A\u0643\u0645 \u0627\u0644\u0623\u062E\u064A\u0631\u0629", "\u0648\u0635\u0644 \u0627\u0644\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0641\u0646\u064A", "\u0633\u0646\u0639\u0645\u0644 \u0645\u0639\u0643\u0645 \u0641\u064A \u0647\u0630\u0627 \u0627\u0644\u0645\u0634\u0631\u0648\u0639"];

        // One join of every word drawn out.
        string Drawn(string word)
        {
            var forms = JoiningForms.Of(word);
            int at = Enumerable.Range(0, word.Length).LastOrDefault(i => forms[i] is "init" or "medi" && !(word[i] == '\u0644' && i + 1 < word.Length && word[i + 1] is '\u0627' or '\u0623'), -1);
            return at < 0 ? word : word.Insert(at + 1, Long);
        }

        string[] stretched = [.. words.Select(l => string.Join(' ', l.Split(' ').Select(Drawn)))];
        var page = WritePage(hand, stretched, 72);
        var found = ReadWriting(GlyphSources.Words, page.Image, string.Join('\n', words), ("reference", amiri));
        int letters = words.Sum(l => l.Count(c => c != ' '));

        // A found letter is no wider than it is in the hand itself: none took the long stroke.
        double widest = found.Glyphs.Max(g => g.Box.Width / (double)g.Size);
        Say(string.Create(CultureInfo.InvariantCulture, $"{found.Glyphs.Count} of {letters} letters found, the widest {widest:0.00} em; left out: {LeftOutSaid(found)}; {string.Join("; ", found.Notes)}"));
        Check(found.Glyphs.Count >= 0.8 * letters && widest < 1.3, string.Create(CultureInfo.InvariantCulture, $"{found.Glyphs.Count} of {letters} letters of words drawn out, the widest {widest:0.00} em; {LeftOutSaid(found)}"));
    }

    internal static void LoneLetters(Device device)
    {
        CpuOnly(device);
        const string Heh = "\u0647";
        string[] drawn = ["\u0647\u0630\u0647 \u0633\u0646\u0629 12 \u0647\u0640 \u0643\u062A\u0628\u062A", "(\u0628) \u0641\u064A 34 \u0647\u0640 \u0628\u0639\u062F \u0647\u0630\u0647", "\u0648\u0647\u0630\u0647 (\u0628) \u0645\u0646 56 \u0647\u0640 \u0642\u062F", "\u0647\u0630\u0647 78 \u0647\u0640 (\u0628) \u062F\u0631\u0633"];
        var page = WritePage(HandFace("arabic/cairo.ttf"), drawn, 58, ligatures: false);
        var found = ReadWriting(GlyphSources.Words, page.Image, string.Join('\n', drawn).Replace("\u0640", "", StringComparison.Ordinal), ("reference", FontData("arabic/amiri.ttf")));
        int apart = found.LeftOut.Count(l => l.Text == Heh && l.Reason.Contains("beginning form", StringComparison.Ordinal));
        int round = found.Glyphs.Count(g => g.Text == Heh && g.Form == "isol"), alone = found.Glyphs.Count(g => g.Text == "\u0628" && g.Form == "isol");
        Say($"{apart} drawn out, {round} hehs and {alone} behs alone; left out: {LeftOutSaid(found)}");
        Check(apart >= 3 && round is >= 3 and <= 4, $"{apart} of 4 hehs are drawn out, {round} of 4 are the letter alone; left out: {LeftOutSaid(found)}");
        Check(alone >= 2 && !found.LeftOut.Any(l => l.Text == "\u0628" && l.Reason.Contains("beginning form", StringComparison.Ordinal)), $"a beh alone in brackets is a beh: {alone} of 3; left out: {LeftOutSaid(found)}");
    }

    internal static void SetAsOne(Device device)
    {
        CpuOnly(device);
        const string One = "\u0644\u0645";
        string[] lines = ["\u0639\u0644\u0645 \u0633\u0644\u0645 \u0643\u0644\u0645\u0629 \u0642\u0644\u0645", "\u0645\u0639 \u0643\u0644 \u0639\u0644\u0645 \u0645\u0646 \u0633\u0644\u0645", "\u0642\u0644\u0645 \u0648\u0639\u0644\u0645 \u0645\u062F \u0643\u0644\u0645\u0629"];
        var page = WritePage(HandFace("arabic/cairo.ttf"), lines, 58, ligatures: false);
        string text = string.Join('\n', lines);
        int there = Enumerable.Range(0, text.Length - 1).Count(i => text.AsSpan(i, 2).SequenceEqual(One));
        var found = ReadWriting(GlyphSources.Words, page.Image, text, ("reference", FontData("arabic/amiri.ttf")), ("together", One));
        var ones = found.Glyphs.Where(g => g.Text == One).ToList();
        Check(ones.Count >= 0.75 * there && found.Glyphs.All(g => g.Text != "\u0644" || g.Form != "medi"), $"{ones.Count} of {there} found as one; left out: {LeftOutSaid(found)}");

        var maker = FontMakers.Get(FontMakers.Traced);
        var made = maker.Make(new FontMakerRequest(found, "One", maker.Read(PageOptionsOf((TracedFontMaker.AlternatesKey, "off")))));
        int glyphs = ShapeJoined(made.Face, "\u0639\u0644\u0645").Count(g => !made.Face.Outline(g.Glyph).IsEmpty);
        Check(glyphs == 2, $"a word of an ain and the two set as one is two glyphs: {glyphs}");
    }

    internal static void CutsAndBreaks(Device device)
    {
        CpuOnly(device);

        // A stroke broken where the scan had little ink, a dot nearer to one of its halves than they are to each other.
        const int Width = 60, Height = 60;
        static void Box(float[] ink, int width, int x0, int x1, int y0, int y1, float value)
        {
            for (int y = y0; y < y1; y++)
            {
                ink.AsSpan(y * width + x0, x1 - x0).Fill(value);
            }
        }

        var scanned = new float[Width * Height];
        Box(scanned, Width, 8, 52, 30, 45, 0.1f);
        Box(scanned, Width, 5, 55, 40, 46, 1);
        Box(scanned, Width, 27, 33, 40, 46, 0.4f);
        Box(scanned, Width, 20, 27, 31, 38, 1);
        float[] ink = [.. scanned.Select(v => v >= 0.5f ? v : 0)];
        InkForm.Closed(ink, scanned, Width, pieces: 2, least: 5, pen: 1.5);
        Check(InkForm.Of(ink, Width, 5).Pieces == 2 && Enumerable.Range(40, 6).Any(y => ink[y * Width + 30] >= 0.5f) && Enumerable.Range(20, 7).All(x => ink[38 * Width + x] < 0.5f), $"the stroke is closed and the dot stands apart: {InkForm.Of(ink, Width, 5)}");

        // A letter cut from the next at its right: a sliver of a stem over its stroke goes, a dot that stands there stays.
        const int Wide = 40, Tall = 40;
        const double Size = 60;
        LabelledGlyph Cut(int x0, int y0, int y1)
        {
            var own = new float[Wide * Tall];
            Box(own, Wide, 0, Wide, 28, 34, 1);
            Box(own, Wide, x0, Wide, y0, y1, 1);
            return new LabelledGlyph("\u0646", "init", new GlyphCoverage(own, Wide, Tall), new PixelBox(0, 0, Wide, Tall), new PixelBox(0, 0, Wide, Tall), 34, (float)Size);
        }

        static float Over(LabelledGlyph glyph) => glyph.Ink.Values.Span[..(20 * glyph.Ink.Width)].ToArray().Sum();
        var joint = new JoinEnds.Joint(0.05, 0.1);
        var stem = JoinEnds.Drawn(Cut(Wide - 3, 2, 20), Size, (false, true), joint, out _);
        var dot = JoinEnds.Drawn(Cut(Wide - 7, 8, 15), Size, (false, true), joint, out _);
        Check(Over(stem) == 0 && Over(dot) == 49, $"ink over the stroke: {Over(stem)} of a stem's edge, {Over(dot)} of a dot of 49");

        // What stands apart from a body: a dot, and a stem that broke off it.
        Check(GlyphParts.Dots(Cut(Wide - 7, 8, 15)) == 1 && GlyphParts.Dots(Cut(Wide - 5, 1, 24)) == 0, $"a dot is one and a tall piece none: {GlyphParts.Dots(Cut(Wide - 7, 8, 15))}, {GlyphParts.Dots(Cut(Wide - 5, 1, 24))}");
    }

    internal static void LargeLayoutTables(Device device)
    {
        CpuOnly(device);

        // 260 characters with 150 alternates each: 78,000 bytes of glyph ids; and 5,200 letters with two marks' anchors each.
        const int Letters = 260, Each = 150;
        var box = new GlyphOutline([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, 0, 0, 500, 400, 500, 400, 0]);
        var builder = new MadeFontFaceBuilder("Large", new FontMetrics(1000, 800, -200, 0));
        int[] first = [.. Enumerable.Range(0, Letters).Select(i => builder.Add(0x4E00 + i, box, 500))];
        var alternates = first.Select(f => (From: f, To: Enumerable.Range(0, Each).Select(_ => builder.Add(box, 500)).ToList())).ToList();
        string map = $$"""
            { "name": "large", "scripts": ["DFLT"], "letters": { {{string.Join(", ", first.Select((f, i) => $"\"U+{0x4E00 + i:X4}\": {{ \"isol\": \"#{f}\" }}"))}} },
              "alternates": { {{string.Join(", ", alternates.Select(a => $"\"#{a.From}\": [{string.Join(", ", a.To.Select(t => $"\"#{t}\""))}]"))}} } }
            """;
        var face = FontMaps.Apply(builder.Build(), FontMap.Parse(System.Text.Encoding.UTF8.GetBytes(map), "large"));
        int bytes = face.Table("GSUB").Length;
        Check(bytes > 65_535, $"a table past what one subtable reaches: {bytes:N0} bytes");
        foreach (int i in (int[])[0, 1, Letters / 2, Letters - 1])
        {
            foreach (int k in (int[])[1, Each / 2, Each])
            {
                int got = TextShapers.Shape(face, char.ConvertFromUtf32(0x4E00 + i), new TextRun(0, 1, "Hani", false), [$"ALTS={k}"]).Single().Glyph;
                Check(got == alternates[i].To[k - 1], $"alternate {k} of character {i}: glyph {got}, not {alternates[i].To[k - 1]}");
            }
        }

        // Marks over many letters.
        var many = new MadeFontFaceBuilder("Marked", new FontMetrics(1000, 800, -200, 0));
        int[] bases = [.. Enumerable.Range(0, 5200).Select(i => many.Add(0x4E00 + i, box, 500))];
        int over = many.Add(0x300, box, 0), under = many.Add(0x316, box, 0);
        string marked = $$"""
            { "name": "marked", "scripts": ["DFLT"], "letters": { {{string.Join(", ", bases.Select((f, i) => $"\"U+{0x4E00 + i:X4}\": {{ \"isol\": \"#{f}\" }}"))}} },
              "marks": { "U+0300": { "glyph": "#{{over}}", "place": "above" }, "U+0316": { "glyph": "#{{under}}", "place": "below" } } }
            """;
        var placed = FontMaps.Apply(many.Build(), FontMap.Parse(System.Text.Encoding.UTF8.GetBytes(marked), "marked"));
        Check(placed.Table("GPOS").Length > 65_535, $"positions past what one subtable reaches: {placed.Table("GPOS").Length:N0} bytes");
        foreach (int i in (int[])[0, 2600, 5199])
        {
            string text = char.ConvertFromUtf32(0x4E00 + i);
            int Lift(string mark) => TextShapers.Shape(placed, text + mark, new TextRun(0, 2, "Hani", false)).Last().YOffset;
            Check(Lift("\u0300") > 400 && Lift("\u0316") < -400, $"marks on letter {i}: {Lift("\u0300")} up, {Lift("\u0316")} down");
        }
    }

    internal static void AlternatesCounted(Device device)
    {
        CpuOnly(device);
        var (_, _, found, _) = LatinMade.Value;
        var maker = FontMakers.Get(FontMakers.Traced);
        int Kept(params (string Key, string Value)[] options) => maker.Make(new FontMakerRequest(found, "Kept", maker.Read(PageOptionsOf(options)))).Map.Alternates.Sum(a => a.Alternates.Count);
        int all = Kept();
        Check(all == 2 && Kept((TracedFontMaker.AlternatesKey, "1")) == all && Kept((TracedFontMaker.AlternatesKey, "on")) == all && Kept((TracedFontMaker.AlternatesKey, "true")) == all, $"on, as 1 and true are: {all}");
        Check(Kept((TracedFontMaker.AlternatesKey, "0")) == 0 && Kept((TracedFontMaker.AlternatesKey, "off"), (TracedFontMaker.MostAlternatesKey, "5")) == 0, "off, as 0 is, whatever the most");
        Check(Kept((TracedFontMaker.MostAlternatesKey, "1")) == all && Kept((TracedFontMaker.MostAlternatesKey, "auto")) == all, "one each at most");
        ThrowsNaming<ArgumentException>(() => maker.Read(PageOptionsOf((TracedFontMaker.MostAlternatesKey, "0"))), "most-alternates=0", "most-alternates", "from 1 to 1000");
        ThrowsNaming<ArgumentException>(() => maker.Read(PageOptionsOf((TracedFontMaker.CopiesKey, "best"))), "copies=best", "copies");
    }
}
