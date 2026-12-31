// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

// The face. A "filled sheet" is simulated without a human: glyphs of a repository font drawn into cells
// at a sheet's size (96 px per em), labelled with their text and form (generic characters; the joined font's forms come
// from the test's own data), traced with "contour" and made into a font by the library's maker ("traced"); the made face
// is checked against the font it was drawn from (shaping by role, metrics), for its alternates, drawn glyphs and export.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] FontMakerGroup =
    [
        ("made fonts: making a face from a sheet's worth of glyphs, measured: the first make apart from warm ones, time per glyph on every core and on one thread (the same face both ways), and managed allocation", MadeFontMeasured),
        ("font makers: a maker of the test's own registers under its name, is found by name in any case and by span, lists its keys and summary, unregisters; traced is the library's (registered by default, its keys); a name nobody registered is refused naming the registry, the registered ones and what to do", FontMakerRegistry),
        ("font makers: traced's options are read in any case and refused naming the key or the range (a key it does not take, units per em, a side bearing, an ink share, a script or feature tag, a character to measure, threads); a request needs glyphs and a family; no glyphs is refused", FontMakerOptions),
        ("font makers: the suite passes on traced (DejaVu's sheet with its defaults and with other settings, Cairo's joined sheet) and fails a maker that drops a character, one that leaves y down, one whose advances are narrower than the ink, one that answers differently each time, one that drops a fill unreported and one that takes any option", FontMakerSuiteCatches),
        ("made fonts: a sheet filled with DejaVu's glyphs (letters, punctuation, the fi, fl and ffi ligatures, second fills of a and e), traced with contour, makes a face whose generic lines shape like DejaVu's glyph for glyph by role; its ascender, descender and x-height within 0.02 em of the same measures on DejaVu's own outlines, its x-height within 0.03 em of DejaVu's x; every advance its ink and a side bearing of half the pen either side", MadeFontFromLatinSheet),
        ("made fonts: a sheet filled with Cairo's letters in the forms the test's data gives, lam-alef in two forms and two marks makes a face whose generic lines shape like Cairo's glyph for glyph by role (forms and ligatures); its joined forms take no side bearing; its marks sit their gap above or below their bases' ink; the digits and marks the sheet lacks are drawn, the written marks are not", MadeFontFromJoinedSheet),
        ("made fonts: marks written together (a shadda with a fatha over it) are a mark placed in place of its marks, in whichever order the text has them, when the single marks were written and when they are drawn in; marks on both sides of the letter are placed each by itself, and said", MadeFontMarksTogether),
        ("made fonts: a letter written only joined shows its other forms by the ones it has, so a word has no gap, and the maker says which; a letter written by itself needs none", MadeFontStandIns),
        ("made fonts: joined strokes run over each other: no light line where two letters meet, at small and large sizes, with cut and round stroke ends; the overlap is a setting, measured from none to a wide one", MadeFontJoins),
        ("made fonts: joined forms written one by one, their strokes long, slanted and at different heights, meet as one stroke in every pair of letters, no body, tooth or dot cut; a length asked for is kept to, strokes left as written on request, and forms whose strokes meet already are not touched", MadeFontWrittenApart),
        ("made fonts: a ligature whose second letter was written only by itself (lam and an alef with hamza) is made with that glyph, alone and after a letter; two ligatures of the same glyphs are told and the first kept", MadeFontPlainPart),
        ("made fonts: second fills are alternates: the GSUB lists them under aalt, salt and ALTS; +salt takes the second fill; ALTS=random picks per glyph from the run's seed (the same seed the same picks, other seeds others, both fills seen), none without it; a page drawn in the made font picks them from its seed and says so (the same seed, the same page; off when the chance is 0); a font with no alternates asks for none", MadeFontAlternates),
        ("made fonts: the made faces written as TrueType through FontWriters read back through FontFormats with the same outlines (every point), advances, characters, GSUB, GDEF and GPOS, and shape the sample lines the same (with alternates picked too); a fonts folder holding one reads it as any font; written to test-output/fonts/made for check_font.py", MadeFontExport),
    ];

    private const char Zwj = '\u200D';

    // Generic lines: an ordinary letter and a report (Latin), a sales report and a team meeting (Arabic).
    private static readonly string[] LatinLines = ["Thank you for your letter of 12 May.", "The report is attached: 12 pages.", "The office files are filed in March."];

    private static readonly string[] JoinedLines = ["\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0645\u0628\u064A\u0639\u0627\u062A \u0627\u0644\u0634\u0647\u0631\u064A",
        "\u0627\u062C\u062A\u0645\u0627\u0639 \u0627\u0644\u0641\u0631\u064A\u0642 \u064A\u0648\u0645 \u0627\u0644\u062B\u0644\u0627\u062B\u0627\u0621", "\u0633\u0644\u0627\u0645"];

    // The Latin sheet: letters and punctuation, three ligatures.
    private const string SheetCharacters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,:;!?'-()";

    private static readonly string[] SheetLigatures = ["fi", "fl", "ffi"];

    // The joined sheet's data: each letter and the forms a sheet asks it in (as a sheet's character list gives them).
    private static readonly (string Letter, string Forms)[] JoinedLetters =
    [
        ("\u0627", "isol fina"), ("\u0628", "isol init medi fina"), ("\u062A", "isol init medi fina"), ("\u062B", "isol init medi fina"), ("\u062C", "isol init medi fina"),
        ("\u0631", "isol fina"), ("\u0633", "isol init medi fina"), ("\u0634", "isol init medi fina"), ("\u0639", "isol init medi fina"), ("\u0641", "isol init medi fina"),
        ("\u0642", "isol init medi fina"), ("\u0644", "isol init medi fina"), ("\u0645", "isol init medi fina"), ("\u0647", "isol init medi fina"), ("\u0648", "isol fina"),
        ("\u064A", "isol init medi fina"), ("\u0621", "isol"),
    ];

    private const string LamAlef = "\u0644\u0627", Fatha = "\u064E", Kasra = "\u0650";

    private static readonly Lazy<(IFontFace Source, List<SheetCell> Cells, FoundGlyphs Found, MadeFont Made)> LatinMade = new(() => MakeFrom(SubsetFace(), LatinSheet));

    private static readonly Lazy<(IFontFace Source, List<SheetCell> Cells, FoundGlyphs Found, MadeFont Made)> JoinedMade = new(() =>
        MakeFrom(FontFormats.Read(FontData("arabic/cairo.ttf")).Single(), JoinedSheet));

    // What a sheet's cell holds: its text and form, the source font's glyph written there, and a slant (a second fill).
    private readonly record struct SheetCell(string Text, string? Form, int Glyph, float Slant = 0f);

    internal static void MadeFontMeasured(Device device)
    {
        CpuOnly(device);
        var maker = FontMakers.Get(FontMakers.Traced);
        var dejaVu = SubsetFace();
        var cairo = FontFormats.Read(FontData("arabic/cairo.ttf")).Single();
        var sheets = new List<FoundGlyphs> { FillSheet(dejaVu, LatinSheet(dejaVu)), FillSheet(cairo, JoinedSheet(cairo)) };
        int glyphs = sheets.Sum(s => s.Glyphs.Count);
        var every = maker.Read(PageOptions.None);
        var one = maker.Read(PageOptionsOf((TracedFontMaker.ThreadsKey, "1")));

        // The first make of the process's maker (cold: its methods compiled as they are first called; rule 76).
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        long start = Stopwatch.GetTimestamp();
        var first = maker.Make(new FontMakerRequest(sheets[0], "A Measured Hand", every));
        double cold = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        long coldBytes = GC.GetTotalAllocatedBytes(precise: true) - allocated;

        // Warm: the make (traced, measured, placed, mapped) and the face's completion (the layout tables, anchors and drawn
        // glyphs the map's face makes on first use) timed apart, both sheets a round; managed allocation of both.
        (double Make, double Complete, double Bytes, string[] Faces) Timed(FontMakerSettings settings, int rounds)
        {
            var made = new MadeFont[sheets.Count];
            double make = 0, complete = 0, bytes = 0;
            for (int round = 0; round < rounds; round++)
            {
                for (int s = 0; s < sheets.Count; s++)
                {
                    long before = GC.GetTotalAllocatedBytes(precise: true);
                    long at = Stopwatch.GetTimestamp();
                    made[s] = maker.Make(new FontMakerRequest(sheets[s], "A Measured Hand", settings));
                    long half = Stopwatch.GetTimestamp();
                    Completed(made[s].Face);
                    long end = Stopwatch.GetTimestamp();
                    bytes += GC.GetTotalAllocatedBytes(precise: true) - before;
                    make += Stopwatch.GetElapsedTime(at, half).TotalMilliseconds;
                    complete += Stopwatch.GetElapsedTime(half, end).TotalMilliseconds;
                }
            }

            return (make / rounds, complete / rounds, bytes / rounds, [.. made.Select(FaceText)]);
        }

        Completed(first.Face);
        double coldComplete = Stopwatch.GetElapsedTime(start).TotalMilliseconds - cold;
        Timed(every, 3);                                                     // warm-up: the tiered JIT settles
        Timed(one, 3);
        var parallel = Timed(every, 5);
        var single = Timed(one, 5);
        Check(parallel.Faces.SequenceEqual(single.Faces), "the faces made on every core and on one thread are the same (rule 71)");
        Check(FaceText(first) == parallel.Faces[0], "the first make made the face the warm ones make");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"    traced, {glyphs} glyphs at 96 px per em (DejaVu's sheet, {sheets[0].Glyphs.Count}; Cairo's, {sheets[1].Glyphs.Count}): the first make (DejaVu's) {cold:F0} ms and its completion {coldComplete:F0} ms, {coldBytes / 1e6:F1} MB; warm, both sheets: made on {ComputeResources.MaxCpuThreads} threads {parallel.Make:F0} ms ({parallel.Make * 1000 / glyphs:F0} µs a glyph), on one {single.Make:F0} ms ({single.Make * 1000 / glyphs:F0} µs a glyph, {single.Make / parallel.Make:F2}x); completed (tables, anchors, drawn glyphs) {parallel.Complete:F0} ms; {parallel.Bytes / glyphs / 1024:F0} KB allocated a glyph"));
    }

    // A face's parts made on first use: its layout tables (and the anchors measured for them) and its drawn glyphs.
    private static void Completed(IFontFace face)
    {
        _ = face.Table("GSUB");
        _ = face.Table("GDEF");
        _ = face.Table("GPOS");
        _ = face.Outline(face.GlyphCount - 1);
    }

    internal static void FontMakerRegistry(Device device)
    {
        CpuOnly(device);
        var library = FontMakers.Get(FontMakers.Traced);
        Check(FontMakers.Names.Contains(FontMakers.Traced) && FontMakers.Origin(FontMakers.Traced) == Overrides.Library && library is TracedFontMaker
              && ReferenceEquals(FontMakers.Default("TRACED"), library) && library.Keys.Contains(TracedFontMaker.UnitsKey) && library.Keys.Count == 16
              && FontMakers.Describe().Contains("traced: each glyph traced", StringComparison.Ordinal), $"the library's maker: {FontMakers.Describe()}");

        var mine = new BrokenMaker(library, "none", "test-hand");
        FontMakers.Register(mine);
        try
        {
            const string Line = "--maker=test-hand";
            Check(ReferenceEquals(FontMakers.Get("TEST-HAND"), mine) && ReferenceEquals(FontMakers.Find(Line.AsSpan(8)), mine) && FontMakers.Names.Contains("test-hand")
                  && FontMakers.Origin("test-hand") == typeof(Tests).Assembly.GetName().Name && FontMakers.Default("test-hand") is null
                  && FontMakers.Describe().Contains("test-hand: the library's maker, broken: none", StringComparison.Ordinal) && FontMakers.AllKeys().Contains(TracedFontMaker.ScriptsKey),
                $"registered: {FontMakers.Describe()}");
        }
        finally
        {
            Check(FontMakers.Unregister("test-hand") && !FontMakers.Unregister("test-hand") && FontMakers.Find("test-hand") is null, "unregistered once");
        }

        try
        {
            FontMakers.Get("a-maker-nobody-registered");
            Check(false, "a name nobody registered was found");
        }
        catch (NotRegisteredException e)
        {
            Check(e.Registry == nameof(FontMakers) && e.Name == "a-maker-nobody-registered" && e.Registered.SequenceEqual(FontMakers.Names)
                  && e.Message.StartsWith($"Font maker 'a-maker-nobody-registered' is not registered (registered: {string.Join(", ", FontMakers.Names)})", StringComparison.Ordinal)
                  && e.Message.Contains("FontMakers.Register", StringComparison.Ordinal) && e.Message.Contains("Idrak.Imaging registers traced", StringComparison.Ordinal), e.Message);
        }
    }

    internal static void FontMakerOptions(Device device)
    {
        CpuOnly(device);
        var maker = FontMakers.Get(FontMakers.Traced);
        void Refused(string key, string value, params string[] naming) =>
            ThrowsNaming<ArgumentException>(() => maker.Read(PageOptionsOf((key, value))), $"{key}={value}", naming);

        Refused("glyph-size", "3", "does not take 'glyph-size'", TracedFontMaker.UnitsKey, TracedFontMaker.ThreadsKey);
        Refused(TracedFontMaker.UnitsKey, "8", "units-per-em", "from 16 to 16384");
        Refused(TracedFontMaker.SideBearingKey, "0.7", "side-bearing", "from 0 to 0.5");
        Refused(TracedFontMaker.JoinOverlapKey, "0.5", "join-overlap", "from 0 to 0.2");
        Refused(TracedFontMaker.JoinLengthKey, "0.7", "join-length", "from 0.01 to 0.5");
        Refused(TracedFontMaker.InkShareKey, "0.2", "ink-share", "from 0.5 to 1");
        Refused(TracedFontMaker.ScriptsKey, "latin", "scripts", "'latin'", "four printable characters");
        Refused(TracedFontMaker.LigatureFeatureKey, "lig", "ligature-feature", "'lig'");
        Refused(TracedFontMaker.MeasureKey, "12", "measure", "'12'", "U+XXXX or one character");
        Refused(TracedFontMaker.ThreadsKey, "0", "threads", "from 1 to 1024");
        Refused(TracedFontMaker.AlternatesKey, "maybe", "alternates", "on or off");

        var read = maker.Read(PageOptionsOf(("UNITS-PER-EM", "2048"), (TracedFontMaker.SideBearingKey, "auto"), (TracedFontMaker.ScriptsKey, "latn:DFLT"),
            (TracedFontMaker.MeasureKey, "U+0031:x"), (TracedFontMaker.JoinedFormsKey, "none"), (TracedFontMaker.ThreadsKey, "auto")));
        Check(read.Options.Count == 6 && ReferenceEquals(maker.Read(PageOptions.None), maker.Read(PageOptions.None)), "options read in any case; no options are the defaults, read once");

        var found = LatinMade.Value.Found;
        ThrowsNaming<ArgumentException>(() => _ = new FontMakerRequest(found, " ", FontMakerSettings.None), "a request with no family", "family name");
        ThrowsNaming<ArgumentNullException>(() => _ = new FontMakerRequest(null!, "A Hand", FontMakerSettings.None), "a request with no glyphs", "Glyphs");
        ThrowsNaming<ArgumentException>(() => maker.Make(new FontMakerRequest(FoundGlyphs.None, "A Hand", FontMakerSettings.None)), "no glyphs", "has none");
        var request = new FontMakerRequest(found, "A Hand", FontMakerSettings.None);
        Check(request.Tracer == OutlineTracers.Contour && request.TracerOptions is null && request.Style is null, "a request traces with contour's defaults unless told");
    }

    internal static void FontMakerSuiteCatches(Device device)
    {
        CpuOnly(device);
        var maker = FontMakers.Get(FontMakers.Traced);
        var latin = new FontMakerSample(LatinMade.Value.Found) { Name = "DejaVu's sheet" };
        var joined = new FontMakerSample(JoinedMade.Value.Found) { Name = "Cairo's joined sheet" };
        var other = latin with
        {
            Name = "DejaVu's sheet, other settings",
            Options = PageOptionsOf((TracedFontMaker.UnitsKey, "2048"), (TracedFontMaker.SideBearingKey, "0.05"), (TracedFontMaker.AlternatesKey, "off")),
            TracerOptions = PageOptionsOf((ContourTracer.ThresholdKey, "0.5")),
        };
        Conformance.CheckFontMaker(maker, [latin, joined, other], new ContractCheckOptions { RandomCases = 2 }).ThrowIfFailed();

        void Fails(string how, string property)
        {
            var report = Conformance.CheckFontMaker(new BrokenMaker(maker, how), [latin], new ContractCheckOptions { RandomCases = 0 });
            Check(!report.Passed && report.Failures.Any(f => f.Check == property), $"{property} is not caught:\n{report}");
        }

        Fails("drops", "every character given answers with its first fill, with ink");
        Fails("y down", "each made glyph sits where its ink sat");
        Fails("narrow", "each glyph not a mark has an advance that holds its ink");
        Fails("unstable", "the same face again and from several threads");
        Fails("silent", "every glyph given made or reported");
        Fails("greedy", "an option it does not take is refused");
    }

    internal static void MadeFontFromLatinSheet(Device device)
    {
        CpuOnly(device);
        var (source, cells, found, made) = LatinMade.Value;
        var face = made.Face;
        Check(made.LeftOut.Count == 0 && made.Glyphs.Count == cells.Count && face.Family == "A Latin Hand" && face.Metrics.UnitsPerEm == 1000,
            $"every cell made: {made.Glyphs.Count} of {cells.Count}, left out {string.Join("; ", made.LeftOut)}");
        ShapesByRole(source, face, made, cells, LatinLines, "Latn", false);

        // The metrics: the same measures on DejaVu's own outlines (the cells' glyphs, drawn and slanted as on the sheet), in ems.
        int upem = source.Metrics.UnitsPerEm;
        var inks = cells.Select(c => InkMeasure.Of(Slanted(source.Outline(c.Glyph), c.Slant), upem, 0.13 * upem)).OfType<InkStats>().ToList();
        var own = TracedFontMaker.Heights(inks, 0.95);
        var m = made.Metrics;
        double xTop = source.Outline(source.Glyph('x')).Bounds().MaxY / upem;
        string metrics = string.Create(CultureInfo.InvariantCulture,
            $"made {m}; DejaVu's outlines: ascender {own.Ascender / upem:0.###} em, descender {own.Descender / upem:0.###}, x-height {own.XHeight / upem:0.###}; DejaVu's x {xTop:0.###}");
        Check(Math.Abs(m.Ascender / 1000.0 - own.Ascender / upem) <= 0.02 && Math.Abs(m.Descender / 1000.0 - own.Descender / upem) <= 0.02
              && Math.Abs(m.XHeight / 1000.0 - own.XHeight / upem) <= 0.02 && Math.Abs(m.XHeight / 1000.0 - xTop) <= 0.03, metrics);
        Console.WriteLine($"    {metrics}");
        CheckAdvances(made, joined: []);
        Check(m.SideBearing == (int)Math.Round(m.Pen / 2.0) && m.Space > 0 && face.Glyph(' ') != 0 && face.Advance(face.Glyph(' ')) == m.Space && face.Glyph(0xA0) == face.Glyph(' '),
            $"the side bearing half the pen, the space measured: {m}");
        Check(face.Table("OS/2").Length >= 96 && System.Buffers.Binary.BinaryPrimitives.ReadInt16BigEndian(face.Table("OS/2").Span[86..]) == m.XHeight,
            "the made face's OS/2 holds the x-height measured");
    }

    internal static void MadeFontFromJoinedSheet(Device device)
    {
        CpuOnly(device);
        var (source, cells, _, made) = JoinedMade.Value;
        var face = made.Face;
        Check(made.LeftOut.Count == 0 && made.Glyphs.Count == cells.Count, $"every cell made: {made.Glyphs.Count} of {cells.Count}, left out {string.Join("; ", made.LeftOut)}");
        ShapesByRole(source, face, made, cells, JoinedLines, "Arab", true);
        CheckAdvances(made, joined: ["init", "medi", "fina"]);

        // Marks: a fatha above and a kasra below a beh, their ink the map's gap from the base's ink (around its middle).
        int upem = face.Metrics.UnitsPerEm, gap = made.Map.AnchorGap;
        foreach (var (mark, above) in new[] { (Fatha, true), (Kasra, false) })
        {
            string text = "\u0628" + mark;
            var shaped = TextShapers.Shape(face, text, new TextRun(0, text.Length, "Arab", true));
            int markGlyph = face.Glyph(mark[0]), baseGlyph = face.Glyph('\u0628');
            var m = shaped.Single(s => s.Glyph == markGlyph);
            var b = shaped.Single(s => s.Glyph == baseGlyph);
            var markInk = InkMeasure.Of(face.Outline(markGlyph), upem, made.Map.AnchorWindow)!.Value;
            var baseInk = InkMeasure.Of(face.Outline(baseGlyph), upem, made.Map.AnchorWindow)!.Value;
            double apart = above ? markInk.MinY + m.YOffset - baseInk.Top : baseInk.Bottom - (markInk.MaxY + m.YOffset);
            Check(Math.Abs(apart - gap) <= 6 && m.XAdvance == 0 && b.XAdvance > 0, string.Create(CultureInfo.InvariantCulture,
                $"U+{(int)mark[0]:X4} {(above ? "above" : "below")} its base: {apart:0.#} units from its ink (the gap {gap}); {m}, {b}"));
        }

        // Drawn: the digits (the sheet has none) and the marks it lacks; the written marks are its own.
        var mapped = (MappedFontFace)face;
        var drawn = mapped.DrawnCharacters.ToHashSet();
        foreach (int code in new[] { '1', '7', 0x0661, 0x0667, 0x0651, 0x064B })
        {
            int glyph = face.Glyph(code);
            Check(glyph != 0 && drawn.Contains(code) && !face.Outline(glyph).IsEmpty, string.Create(CultureInfo.InvariantCulture, $"U+{code:X4} drawn into the made face: glyph {glyph}"));
        }

        Check(!drawn.Contains(Fatha[0]) && !drawn.Contains(Kasra[0]) && face.Glyph(Fatha[0]) == made.Glyphs.Single(g => g.Text == Fatha).Glyph,
            "the written marks are the sheet's, not drawn");
        var digit = InkMeasure.Of(face.Outline(face.Glyph('7')), upem, made.Map.AnchorWindow)!.Value;
        Check(digit.Height > 0.3 * made.Metrics.XHeight && digit.Height < 3 * made.Metrics.XHeight && digit.Thickness < 3 * made.Metrics.Pen,
            string.Create(CultureInfo.InvariantCulture, $"a drawn digit sized from the written glyphs: {digit.Height:0} high, pen {digit.Thickness:0}; {made.Metrics}"));
    }

    // A face with further glyphs: several of its own laid over each other, each moved.
    private sealed class LaidFace(IFontFace face, params (int Glyph, float X, float Y)[][] laid) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount + laid.Length;

        public int Glyph(int codePoint) => face.Glyph(codePoint);

        public int Advance(int glyph) => glyph < face.GlyphCount ? face.Advance(glyph) : laid[glyph - face.GlyphCount].Max(g => face.Advance(g.Glyph));

        public GlyphOutline Outline(int glyph)
        {
            if (glyph < face.GlyphCount)
            {
                return face.Outline(glyph);
            }

            var verbs = new List<OutlineVerb>();
            var points = new List<float>();
            foreach (var (part, x, y) in laid[glyph - face.GlyphCount])
            {
                var outline = face.Outline(part);
                verbs.AddRange(outline.Verbs.ToArray());
                points.AddRange(outline.Points.ToArray().Select((v, i) => v + (i % 2 == 0 ? x : y)));
            }

            return new GlyphOutline(verbs.ToArray(), points.ToArray());
        }

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    private static readonly Lazy<IFontFace> Cairo = new(() => FontFormats.Read(FontData("arabic/cairo.ttf")).Single());

    // The font's glyph of a letter in a form, by shaping it between joiners.
    private static SheetCell Joined(string letter, string form)
    {
        string text = form switch { "init" => letter + Zwj, "medi" => Zwj + letter + Zwj, "fina" => Zwj + letter, _ => letter };
        var run = new TextRun(0, text.Length, "Arab", true) { Clusters = TextClusters.Characters };
        return new SheetCell(letter, form, TextShapers.Shape(Cairo.Value, text, run).Single(s => s.Cluster == text.IndexOf(letter, StringComparison.Ordinal)).Glyph);
    }

    private static IEnumerable<SheetCell> Letter(string letter, string forms) => forms.Split(' ').Select(f => Joined(letter, f));

    private static MadeFont MakeHand(IFontFace source, IEnumerable<SheetCell> cells, params (string Key, string Value)[] settings)
    {
        var maker = FontMakers.Get(FontMakers.Traced);
        return maker.Make(new FontMakerRequest(FillSheet(source, [.. cells]), "A Joined Hand", maker.Read(PageOptionsOf(settings))));
    }

    private static ShapedGlyph[] ShapeJoined(IFontFace face, string text) => TextShapers.Shape(face, text, new TextRun(0, text.Length, "Arab", true));

    private static IFontFace WrittenAndRead(IFontFace face)
    {
        using var file = new MemoryStream();
        FontWriters.Write(face, file, "truetype");
        return FontFormats.Read(file.ToArray(), "made.ttf").Single();
    }

    internal static void MadeFontMarksTogether(Device device)
    {
        CpuOnly(device);
        const string Beh = "\u0628", Shadda = "\u0651", Over = Shadda + Fatha, Around = Shadda + Kasra;
        var cairo = Cairo.Value;
        int shadda = cairo.Glyph(Shadda[0]), fatha = cairo.Glyph(Fatha[0]), kasra = cairo.Glyph(Kasra[0]);
        var (sx0, _, sx1, sy1) = cairo.Outline(shadda).Bounds();
        var (fx0, fy0, fx1, _) = cairo.Outline(fatha).Bounds();
        var (kx0, _, kx1, _) = cairo.Outline(kasra).Bounds();
        float upem = cairo.Metrics.UnitsPerEm, middle = (sx0 + sx1) / 2;
        var source = new LaidFace(cairo,
            [(shadda, 0, 0), (fatha, middle - (fx0 + fx1) / 2, sy1 + 0.04f * upem - fy0)],
            [(shadda, 0, 0), (kasra, middle - (kx0 + kx1) / 2, 0)]);
        SheetCell[] letters = [.. Letter(Beh, "isol init medi fina"), .. Letter("\u0627", "isol fina")];
        SheetCell[] singles = [new(Shadda, null, shadda), new(Fatha, null, fatha), new(Kasra, null, kasra)];
        SheetCell[] stacks = [new(Over, null, cairo.GlyphCount), new(Around, null, cairo.GlyphCount + 1)];

        foreach (bool written in new[] { true, false })
        {
            var made = MakeHand(source, [.. letters, .. written ? singles : [], .. stacks]);
            string which = written ? "the single marks written" : "the single marks drawn in";
            Check(made.LeftOut.Count == 1 && made.LeftOut[0].Text == Around && made.LeftOut[0].Reason.Contains("over and under", StringComparison.Ordinal), $"{which}: left out: {string.Join("; ", made.LeftOut)}");
            int stack = made.Glyphs.Single(g => g.Text == Over).Glyph;
            foreach (var face in new[] { made.Face, WrittenAndRead(made.Face) })
            {
                foreach (string text in new[] { Beh + Over, Beh + Fatha + Shadda, Beh + Beh + Over + Beh })
                {
                    var shaped = ShapeJoined(face, text);
                    var mark = shaped.Single(s => s.Glyph == stack);
                    int at = Array.IndexOf(shaped, mark);
                    var on = shaped[Array.FindIndex(shaped, at + 1, s => s.XAdvance > 0)];                 // from the right: a mark comes before its letter
                    double top = InkMeasure.Of(face.Outline(on.Glyph), face.Metrics.UnitsPerEm, made.Map.AnchorWindow)!.Value.Top, apart = face.Outline(stack).Bounds().MinY + mark.YOffset - top;
                    Check(shaped.Length == text.Length - 1 && mark.XAdvance == 0 && Math.Abs(apart - made.Map.AnchorGap) <= 6,
                        string.Create(CultureInfo.InvariantCulture, $"{which}: '{text}': {string.Join(" ", shaped)}; the stack is {stack}, {apart:0.#} over its letter's ink (the gap {made.Map.AnchorGap})"));
                }

                // On both sides: the shadda over the letter and the kasra under it.
                var sides = ShapeJoined(face, Beh + Around);
                Check(sides.Length == 3 && sides.Count(s => s.XAdvance == 0) == 2 && sides.Any(s => s.Glyph == face.Glyph(Shadda[0])) && sides.Any(s => s.Glyph == face.Glyph(Kasra[0])), $"{which}: marks on both sides: {string.Join(" ", sides)}");
            }
        }

        // Neither written nor drawn: said by name.
        var before = FontMaps.Drawing;
        try
        {
            FontMaps.Drawing = before with { Marks = false };
            var none = MakeHand(source, [.. letters, stacks[0]]);
            Check(none.LeftOut.Single().Reason.Contains("its mark U+064E was not written by itself, and is not drawn", StringComparison.Ordinal), $"no single marks: {string.Join("; ", none.LeftOut)}");
        }
        finally
        {
            FontMaps.Drawing = before;
        }
    }

    internal static void MadeFontStandIns(Device device)
    {
        CpuOnly(device);
        const string Beh = "\u0628", Teh = "\u062A", Reh = "\u0631", Meem = "\u0645", Alef = "\u0627";
        var made = MakeHand(Cairo.Value, [.. Letter(Beh, "init medi fina"), .. Letter(Teh, "medi"), .. Letter(Reh, "fina"), .. Letter(Meem, "isol init"), .. Letter(Alef, "isol fina")]);
        Check(made.LeftOut.Count == 0, $"left out: {string.Join("; ", made.LeftOut)}");
        string said = string.Join("; ", made.StandIns.Select(s => $"{(int)s.Text[0]:X4} {s.Form} by {s.By}").Order(StringComparer.Ordinal));
        Check(said == "0628 isol by fina; 062A fina by medi; 062A init by medi; 062A isol by medi; 0631 isol by fina", $"the stand-ins: {said}");
        int Glyph(string letter, string form) => made.Glyphs.Single(g => g.Text == letter && g.Form == form).Glyph;
        foreach (var face in new[] { made.Face, WrittenAndRead(made.Face) })
        {
            Check(face.Glyph(Beh[0]) == Glyph(Beh, "fina") && face.Glyph(Teh[0]) == Glyph(Teh, "medi") && face.Glyph(Reh[0]) == Glyph(Reh, "fina"), "a letter by itself is shown by a joined form of it");
            void Shows(string word, params int[] glyphs)
            {
                var shaped = ShapeJoined(face, word);
                Check(shaped.Select(s => s.Glyph).Reverse().SequenceEqual(glyphs) && shaped.All(s => s.XAdvance > 0), $"'{word}': {string.Join(" ", shaped)}, expected from the right {string.Join(" ", glyphs)}");
            }

            Shows(Beh + Teh + Beh, Glyph(Beh, "init"), Glyph(Teh, "medi"), Glyph(Beh, "fina"));
            Shows(Teh + Beh + Teh, Glyph(Teh, "medi"), Glyph(Beh, "medi"), Glyph(Teh, "medi"));
            Shows(Reh + Beh, Glyph(Reh, "fina"), Glyph(Beh, "fina"));

            // A letter written by itself: its plain glyph, as before.
            Shows(Meem + Meem, Glyph(Meem, "init"), Glyph(Meem, "isol"));
        }

        Check(JoinedMade.Value.Made.StandIns.Count == 0 && LatinMade.Value.Made.StandIns.Count == 0, "whole sheets need none");
    }

    // The darkest ink in each pixel column where two letters of a word meet, at its lightest: 1 where the strokes run into
    // each other, less where light shows between them.
    private static (double Least, double Mean) Joins(IFontFace face, string word, float size)
    {
        var block = TextLayout.Layout(word, new TextStyle(face, size));
        int width = (int)block.Width + 41, height = (int)block.Height + 40;
        double least = 1, sum = 0;
        int count = 0;
        for (int phase = 0; phase < 4; phase++)
        {
            var ink = new float[width * height];
            TextRenderer.Draw(block, 20 + phase / 4f, 20, ink, width, height);
            foreach (var g in block.Lines.SelectMany(l => l.Glyphs).Skip(1))
            {
                int at = (int)(20 + phase / 4f + g.X);
                double lightest = 1;
                for (int x = at - 1; x <= at + 1; x++)
                {
                    double darkest = 0;
                    for (int y = 0; y < height; y++)
                    {
                        darkest = Math.Max(darkest, ink[y * width + x]);
                    }

                    lightest = Math.Min(lightest, darkest);
                }

                least = Math.Min(least, lightest);
                sum += lightest;
                count++;
            }
        }

        return (least, sum / count);
    }

    // A letter's joined form with round stroke ends: a bar along the baseline and a stroke up.
    private sealed class RoundFace : IFontFace
    {
        private const float Pen = 90, Half = Pen / 2;

        public string Family => "Round Ends";

        public string Style => "Regular";

        public string Format => "test";

        public FontMetrics Metrics => new(1000, 900, -300, 0);

        public int GlyphCount => 2;

        public int Glyph(int codePoint) => 0;

        public int Advance(int glyph) => 420;

        public GlyphOutline Outline(int glyph)
        {
            var verbs = new List<OutlineVerb>();
            var points = new List<float>();
            void Round(float x0, float y0, float x1, float y1)
            {
                const int Sides = 24;
                double turn = Math.Atan2(y1 - y0, x1 - x0);
                for (int i = 0; i < 2 * Sides; i++)
                {
                    double a = turn - Math.PI / 2 + Math.PI * (i < Sides ? i / (Sides - 1.0) : 1 + (i - Sides) / (Sides - 1.0));
                    verbs.Add(i == 0 ? OutlineVerb.Move : OutlineVerb.Line);
                    points.AddRange([(i < Sides ? x1 : x0) + Half * (float)Math.Cos(a), (i < Sides ? y1 : y0) + Half * (float)Math.Sin(a)]);
                }

                verbs.Add(OutlineVerb.Close);
            }

            Round(Half, Half, 400, Half);
            Round(220, Half, 220, 400);
            return new GlyphOutline(verbs.ToArray(), points.ToArray());
        }

        public ReadOnlyMemory<byte> Table(string tag) => default;
    }

    internal static void MadeFontJoins(Device device)
    {
        CpuOnly(device);
        const string Word = "\u0628\u064A\u062A\u0628";                       // four letters, each joined to the next
        float[] sizes = [20, 28, 40, 64, 96];
        var round = new RoundFace();
        SheetCell[] corners = [.. JoinedSheet(Cairo.Value)];
        SheetCell[] bars = [.. new[] { "\u0628", "\u064A", "\u062A" }.SelectMany(l => new[] { "isol", "init", "medi", "fina" }.Select(f => new SheetCell(l, f, 1)))];
        foreach (var (name, source, cells) in new[] { ("Cairo's ends", Cairo.Value, corners), ("round ends", (IFontFace)round, bars) })
        {
            var found = new Dictionary<string, double[]>();
            foreach (string overlap in new[] { "0", "0.01", "0.02", "0.03", "0.04", "0.06", "auto" })
            {
                var made = MakeHand(source, cells, (TracedFontMaker.JoinOverlapKey, overlap));
                var seen = sizes.Select(s => Joins(made.Face, Word, s)).ToList();
                found[overlap] = [.. seen.Select(s => s.Least)];
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {name}, overlap {overlap}: the lightest join at {string.Join(", ", sizes.Zip(seen, (size, s) => $"{size:0} px {s.Least:F2}"))}; on the mean {seen.Average(s => s.Mean):F3}"));
            }

            // Strokes that only touch leave a line a quarter lighter or more at every size. At the smallest size a stroke is
            // under two pixels and no darker itself: as dark as with a wide overlap.
            Check(found["auto"].Zip(found["0.06"]).All(p => p.First >= Math.Min(0.97, p.Second - 0.02)) && found["auto"][1..].All(l => l >= 0.97) && found["0"].All(l => l < 0.75),
                string.Create(CultureInfo.InvariantCulture, $"{name}: the lightest joins with the overlap found {string.Join(", ", found["auto"].Select(l => l.ToString("F2", CultureInfo.InvariantCulture)))}, with none {string.Join(", ", found["0"].Select(l => l.ToString("F2", CultureInfo.InvariantCulture)))}"));
        }

        // The word's glyph widths stay: only what runs over is ink.
        var plain = MakeHand(Cairo.Value, corners, (TracedFontMaker.JoinOverlapKey, "0"));
        foreach (var glyph in plain.Glyphs.Where(g => g.Form is "init" or "medi" or "fina"))
        {
            var stroke = GlyphShape.Of(plain.Face.Outline(glyph.Glyph)).Pieces().MaxBy(p => p.Bounds.Width * p.Bounds.Height)!.Bounds;
            int advance = plain.Face.Advance(glyph.Glyph);
            Check((glyph.Form == "fina" ? stroke.MinX >= -1 : Math.Abs(stroke.MinX) <= 1) && (glyph.Form == "init" ? stroke.MaxX <= advance + 1 : Math.Abs(stroke.MaxX - advance) <= 1),
                string.Create(CultureInfo.InvariantCulture, $"an overlap of 0 is strokes that touch: '{glyph.Text}' {glyph.Form}: {stroke.MinX:0.#} to {stroke.MaxX:0.#}, advance {advance}"));
        }
    }

    // A joining font's forms as a hand writes them one by one, each in a box of its own: where a form joins, its stroke runs
    // on by up to a third of the em, rising or falling, and the whole stands a little over or under the line. With each, the
    // form as the font has it, at the same place.
    private static List<(LabelledGlyph Written, float[] Font)> WrittenApart(IFontFace font, string letters, float em, bool uneven, out int width, out int height, out float line, out (float Row, float Thick) join)
    {
        (width, height, line) = ((int)(4.5f * em), (int)(3 * em), 1.7f * em);
        var random = new Random(11);
        var all = new List<(LabelledGlyph, float[])>();
        var style = new TextStyle(font, em);

        float[] Drawn(string text, int w, int h, float baseline)
        {
            var ink = new float[w * h];
            var set = TextLayout.Layout(text, style).Lines[0];
            foreach (var g in set.Glyphs.Where(g => !g.Font.Outline(g.Glyph).IsEmpty))
            {
                OutlineRasterizers.Get().Fill(g.Font.Outline(g.Glyph), g.Scale, 1.7f * em + g.X, baseline + g.Y - set.Baseline, ink, w, h);
            }

            return [.. ink.Select(v => Math.Clamp(v, 0f, 1f))];
        }

        // The run of ink nearest the line in a column.
        (int Top, int Bottom)? Run(float[] ink, int w, int h, int x, float row)
        {
            (int, int)? best = null;
            float least = float.MaxValue;
            for (int y = 0; y < h; y++)
            {
                if (ink[y * w + x] >= 0.5f)
                {
                    int top = y;
                    while (y < h && ink[y * w + x] >= 0.5f)
                    {
                        y++;
                    }

                    float off = Math.Abs((top + y) / 2f - row);
                    (best, least) = off < least ? ((top, y), off) : (best, least);
                }
            }

            return best;
        }

        // Where the font's strokes meet: the end of a first form's.
        var stroke = Drawn("\u0633" + Zwj, width, height, line);
        int wide = width, left = Enumerable.Range(0, stroke.Length).Where(i => stroke[i] >= 0.5f).Min(i => i % wide);
        var (t, b) = Run(stroke, width, height, left + 3, line)!.Value;
        join = ((t + b) / 2f, b - t);
        foreach (char letter in letters)
        {
            foreach (string form in new[] { "init", "medi", "fina" })
            {
                if (form != "fina" && UnicodeText.Joining(letter) != JoiningType.D)
                {
                    continue;                                                  // it joins no letter after it
                }

                string text = (form == "init" ? "" : Zwj) + letter.ToString() + (form == "fina" ? "" : Zwj);
                var own = Drawn(text, width, height, line);
                var ink = (float[])own.Clone();
                foreach (bool right in new[] { false, true })
                {
                    if (right ? form == "init" : form == "fina")
                    {
                        continue;
                    }

                    // Its end: the last column with ink where strokes meet.
                    int end = -1;
                    for (int x = 0; x < width; x++)
                    {
                        end = own[(int)join.Row * width + x] >= 0.5f && (right || end < 0) ? x : end;
                    }

                    if (end >= 0)
                    {
                        float way = right ? 1 : -1, length = (0.18f + 0.15f * random.NextSingle()) * em, slope = uneven ? 0.3f * random.NextSingle() - 0.05f : 0;
                        Stroke(ink, width, height, end - way * 3, join.Row, end + way * length, join.Row - way * slope * length, join.Thick);
                    }
                }

                float lift = uneven ? 0.14f * (random.NextSingle() - 0.5f) * em : 0;
                var box = new PixelBox(0, 0, width, height);
                all.Add((new LabelledGlyph(letter.ToString(), form, new GlyphCoverage(ink, width, height), box, box, line + lift, em), own));
            }
        }

        return all;
    }

    internal static void MadeFontWrittenApart(Device device)
    {
        CpuOnly(device);
        const string Letters = "\u0628\u062A\u062C\u062D\u0633\u0634\u0635\u0637\u0639\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u064A", After = Letters + "\u062F\u0631\u0648";
        const float Em = 100;
        foreach (string name in new[] { "arabic/FS_Hand_Style.ttf", "arabic/mohareb-hand.ttf", "extension/harmattan.ttf" })
        {
            var font = HandFace(name);
            var written = WrittenApart(font, After, Em, true, out int width, out int height, out float line, out var join);
            var found = new FoundGlyphs([.. written.Select(w => w.Written)], []);
            MadeFont Make(string length) =>
                FontMakers.Get(FontMakers.Traced).Make(new FontMakerRequest(found, "Apart", FontMakers.Get(FontMakers.Traced).Read(PageOptionsOf([(TracedFontMaker.JoinLengthKey, length)]))));
            var made = Make("auto");
            var asWritten = Make("written");
            int Glyph(MadeFont of, string text, string form) => of.Glyphs.Single(g => g.Text == text && g.Form == form).Glyph;

            // Every letter before every other, in the forms each can take: the ink where the two meet is one level stroke.
            double least = double.MaxValue, most = 0, step = 0;
            int pairs = 0;
            var bad = new List<string>();
            foreach (char a in Letters)
            {
                foreach (char b in After)
                {
                    foreach (string first in new[] { "init", "medi" })
                    {
                        string text = (first == "medi" ? Zwj.ToString() : "") + a + b;
                        int at = first == "medi" ? 1 : 0;
                        var set = TextLayout.Layout(text, new TextStyle(made.Face, 2 * Em)).Lines[0];
                        const int W = 900, H = 600;
                        var ink = new float[W * H];
                        foreach (var g in set.Glyphs.Where(g => !g.Font.Outline(g.Glyph).IsEmpty))
                        {
                            OutlineRasterizers.Get().Fill(g.Font.Outline(g.Glyph), g.Scale, 150 + g.X, 350 + g.Y - set.Baseline, ink, W, H);
                        }

                        // From where the first letter's glyph begins (the line runs to the left), a little to both sides.
                        float meet = 150 + set.Glyphs.Single(g => g.Cluster == at).X;
                        double? before = null;
                        double thin = double.MaxValue, thick = 0, jump = 0;
                        for (int x = (int)(meet - 0.03f * 2 * Em); x <= meet + 0.03f * 2 * Em; x++)
                        {
                            double nearest = double.MaxValue, middle = 0, wide = 0, row = 350 - (line - join.Row) * 2;
                            for (int y = 0; y < H; y++)
                            {
                                if (ink[y * W + x] >= 0.5f)
                                {
                                    int top = y;
                                    while (y < H && ink[y * W + x] >= 0.5f)
                                    {
                                        y++;
                                    }

                                    if (Math.Abs((top + y) / 2.0 - row) < nearest)
                                    {
                                        (nearest, middle, wide) = (Math.Abs((top + y) / 2.0 - row), (top + y) / 2.0, y - top);
                                    }
                                }
                            }

                            (thin, thick) = (Math.Min(thin, wide), Math.Max(thick, wide));
                            jump = before is { } last ? Math.Max(jump, Math.Abs(middle - last)) : jump;
                            before = middle;
                        }

                        pairs++;
                        (thin, thick, jump) = (thin / (2 * join.Thick), thick / (2 * join.Thick), jump / (2 * Em));
                        (least, most, step) = (Math.Min(least, thin), Math.Max(most, thick), Math.Max(step, jump));
                        if (thin < 0.6 || jump > 0.03)
                        {
                            bad.Add(string.Create(CultureInfo.InvariantCulture, $"{a}{b} ({first}): {thin:0.00} of the stroke thick, a step of {jump:0.000}"));
                        }
                    }
                }
            }

            // Nothing of a letter but its joining strokes is lost: every other pixel the font has has ink of the made glyph
            // beside it, the two laid over each other where they agree best (a letter moves up or down with its joins).
            double lost = 0;
            string worst = "";
            foreach (var (glyph, own) in written)
            {
                var outline = made.Face.Outline(Glyph(made, glyph.Text, glyph.Form!));
                var ink = new float[width * height];
                OutlineRasterizers.Get().Fill(outline, Em / made.Face.Metrics.UnitsPerEm, 1.7f * Em, line, ink, width, height);
                var body = Enumerable.Range(0, own.Length).Where(i => own[i] >= 0.6f && Math.Abs(i / width + 0.5f - join.Row) > 0.9f * join.Thick).Select(i => (X: i % width, Y: i / width)).ToList();
                double best = double.MaxValue;
                for (int dy = -12; dy <= 12; dy++)
                {
                    for (int dx = -(int)Em; dx <= (int)Em; dx++)
                    {
                        // The farthest pixel left uncovered, looked for only where the others already agree.
                        int missing = 0;
                        foreach (var (x, y) in body)
                        {
                            missing += (uint)(x + dx) < (uint)width && (uint)(y + dy) < (uint)height && ink[(y + dy) * width + x + dx] >= 0.4f ? 0 : 1;
                            if (missing >= best)
                            {
                                break;
                            }
                        }

                        best = Math.Min(best, missing);
                    }
                }

                double share = best / Math.Max(1, body.Count);
                if (share > lost)
                {
                    // As the font has it, as it was written, as it was made.
                    (lost, worst) = (share, $"{glyph.Text} {glyph.Form}");
                    var seen = new float[3 * width * height];
                    for (int y = 0; y < height; y++)
                    {
                        own.AsSpan(y * width, width).CopyTo(seen.AsSpan(3 * y * width));
                        glyph.Ink.Row(y).CopyTo(seen.AsSpan((3 * y + 1) * width));
                        ink.AsSpan(y * width, width).CopyTo(seen.AsSpan((3 * y + 2) * width));
                    }

                    ImageEncoders.Save(Path.Combine(Directory.CreateDirectory(Path.Combine(TestPaths.Root ?? Path.GetTempPath(), "test-output", "fonts", "made")).FullName, $"joins-{Path.GetFileNameWithoutExtension(name)}.png"),
                        new ImageData([.. seen.Select(v => 1 - Math.Clamp(v, 0f, 1f))], 1, height, 3 * width));
                }
            }

            double Wide(MadeFont of) => of.Glyphs.Where(g => g.Form is "medi").Average(g => of.Face.Advance(g.Glyph)) / (double)of.Face.Metrics.UnitsPerEm;
            var longer = Make("0.15");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    {name}: {pairs} pairs meet with {least:0.00} to {most:0.00} of the stroke's thickness, no step over {step:0.000} of the em; at most {lost:P1} of a letter's body off ({worst}); a middle form is {Wide(asWritten):0.00} of the em wide as written, {Wide(made):0.00} made to meet, {Wide(longer):0.00} with strokes of 0.15"));
            Check(bad.Count == 0, $"{name}: {bad.Count} of {pairs} pairs do not meet: {string.Join("; ", bad.Take(8))}");
            Check(lost < 0.12, $"{name}: {lost:P1} of the body of {worst} is not in the made glyph");
            Check(Wide(asWritten) > Wide(made) + 0.25 && Wide(longer) > Wide(made) + 0.05, $"{name}: middle forms {Wide(asWritten):0.00} wide as written, {Wide(made):0.00} made to meet, {Wide(longer):0.00} with longer strokes");

            // The font's own forms meet already: made as they are.
            var ready = new FoundGlyphs([.. written.Select(w => new LabelledGlyph(w.Written.Text, w.Written.Form, new GlyphCoverage(w.Font, w.Written.Box.Width, w.Written.Box.Height), w.Written.Box, w.Written.Box, 1.7f * Em, Em))], []);
            var maker = FontMakers.Get(FontMakers.Traced);
            var (own1, own2) = (maker.Make(new FontMakerRequest(ready, "Ready", maker.Read(PageOptions.None))), maker.Make(new FontMakerRequest(ready, "Ready", maker.Read(PageOptionsOf([(TracedFontMaker.JoinLengthKey, "written")])))));
            Check(own1.Glyphs.Zip(own2.Glyphs).All(p => own1.Face.Advance(p.First.Glyph) == own2.Face.Advance(p.Second.Glyph) && own1.Face.Outline(p.First.Glyph).Points.ToArray().SequenceEqual(own2.Face.Outline(p.Second.Glyph).Points.ToArray())), $"{name}: forms that meet were changed");
        }
    }

    internal static void MadeFontPlainPart(Device device)
    {
        CpuOnly(device);
        const string Lam = "\u0644", Hamza = "\u0623", Together = Lam + Hamza, Beh = "\u0628";
        SheetCell Ligature(string form)
        {
            string text = form == "fina" ? Zwj + Together : Together;
            var shaped = TextShapers.Shape(Cairo.Value, text, new TextRun(0, text.Length, "Arab", true) { Clusters = TextClusters.Characters });
            return new SheetCell(Together, form, shaped.Single(s => s.Cluster == text.IndexOf(Lam, StringComparison.Ordinal)).Glyph);
        }

        SheetCell[] letters = [.. Letter(Lam, "isol init medi fina"), .. Letter(Beh, "isol init medi fina"), .. Letter(Hamza, "isol")];
        var made = MakeHand(Cairo.Value, [.. letters, Ligature("isol"), Ligature("fina")], (TracedFontMaker.LigatureFeatureKey, "rlig"));
        Check(made.LeftOut.Count == 0, $"left out: {string.Join("; ", made.LeftOut)}");
        int Glyph(string form) => made.Glyphs.Single(g => g.Text == Together && g.Form == form).Glyph;
        foreach (var face in new[] { made.Face, WrittenAndRead(made.Face) })
        {
            Check(ShapeJoined(face, Together).Single().Glyph == Glyph("isol") && ShapeJoined(face, Beh + Together) is { Length: 2 } after && after[0].Glyph == Glyph("fina"),
                $"by itself {string.Join(" ", ShapeJoined(face, Together))}, after a letter {string.Join(" ", ShapeJoined(face, Beh + Together))}");
        }

        // A lam written only by itself: both ligatures would replace the same two glyphs.
        var one = MakeHand(Cairo.Value, [.. Letter(Lam, "isol"), .. Letter(Hamza, "isol"), Ligature("isol"), Ligature("fina")]);
        Check(one.LeftOut.Single() is { Form: "fina" } left && left.Reason.Contains("tell it from", StringComparison.Ordinal) && ShapeJoined(one.Face, Together).Length == 1, $"left out: {string.Join("; ", one.LeftOut)}");

        // A letter not written at all: the ligature has nothing to be made of.
        var none = MakeHand(Cairo.Value, [.. Letter(Lam, "isol init medi fina"), Ligature("isol")]);
        Check(none.LeftOut.Single().Reason.Contains("U+0623 was not written", StringComparison.Ordinal), $"left out: {string.Join("; ", none.LeftOut)}");
    }

    internal static void MadeFontAlternates(Device device)
    {
        CpuOnly(device);
        var (_, _, _, latin) = LatinMade.Value;
        var (_, _, _, joined) = JoinedMade.Value;
        var face = latin.Face;
        var substitutions = FontLayout.For(face).Substitutions;
        Check(substitutions.HasFeature("aalt") && substitutions.HasFeature("salt") && substitutions.HasFeature(FontMap.AlternatesFeature),
            "the made face's GSUB lists aalt, salt and ALTS");
        Check(latin.Map.Alternates.Count == 2 && joined.Map.Alternates.Count == 2, $"two characters with second fills in each map: {latin.Map.Alternates.Count}, {joined.Map.Alternates.Count}");

        int a0 = FillOf(latin, "a", null, 0), a1 = FillOf(latin, "a", null, 1), e0 = FillOf(latin, "e", null, 0), e1 = FillOf(latin, "e", null, 1);
        const string Text = "a cake and a pear are made available each age";
        var run = new TextRun(0, Text.Length, "Latn", false);
        int[] Glyphs(string[]? features, int seed) => [.. TextShapers.Shape(face, Text, run with { Seed = seed }, features).Select(s => s.Glyph)];
        int[] plain = Glyphs(null, 0), salt = Glyphs(["+salt"], 0);
        Check(plain.Contains(a0) && !plain.Contains(a1) && !plain.Contains(e1) && salt.Contains(a1) && salt.Contains(e1) && !salt.Contains(a0) && !salt.Contains(e0),
            "shaped plainly: the first fills; with +salt: the second");

        var picks = Enumerable.Range(1, 12).Select(seed => Glyphs(["ALTS=random"], seed)).ToList();
        Check(picks.All(p => p.Length == plain.Length) && picks.SelectMany(p => p).Contains(a1) && picks.SelectMany(p => p).Contains(a0) && picks.SelectMany(p => p).Contains(e1),
            "ALTS=random picks both fills");
        Check(Glyphs(["ALTS=random"], 5).SequenceEqual(picks[4]) && picks.Select(p => string.Join(",", p)).Distinct().Count() > 6, "the same seed, the same picks; other seeds, others");
        Check(picks.All(p => p.Select((g, i) => (g, i)).All(x => x.g == plain[x.i] || (plain[x.i] == a0 && x.g == a1) || (plain[x.i] == e0 && x.g == e1))),
            "a pick changes only the glyphs with alternates, each to one of its fills");

        // The joined face: a beh written alone and a meem between letters each have a second fill.
        const string Joined = "\u0628 \u0628 \u0628 \u0628 \u0644\u0645\u0627 \u0644\u0645\u0627 \u0644\u0645\u0627";
        var joinedRun = new TextRun(0, Joined.Length, "Arab", true);
        var seen = Enumerable.Range(1, 8).SelectMany(seed => TextShapers.Shape(joined.Face, Joined, joinedRun with { Seed = seed }, ["ALTS=random"])).Select(s => s.Glyph).ToHashSet();
        Check(seen.Contains(FillOf(joined, "\u0628", "isol", 1)) && seen.Contains(FillOf(joined, "\u0628", "isol", 0)) && seen.Contains(FillOf(joined, "\u0645", "medi", 1)),
            "the joined face's forms pick their fills after forms are set");

        // A page drawn in the made font: the alternates asked for and picked from its seed; the same seed, the same page.
        var content = new PageContent { Body = [LatinLines[0], "A cake and a pear are made available each age."], Language = "en" };
        var style = new PageStyle { Fonts = [face], Color = false };
        var plainPage = PageLayouts.Get("plain");
        var page = plainPage.Render(content, style, 5);
        var again = plainPage.Render(content, style, 5);
        Check(page.Description.Contains(", alternates", StringComparison.Ordinal) && page.Image.Pixels.AsSpan().SequenceEqual(again.Image.Pixels), $"the page: {page.Description}");
        var dejaVu = plainPage.Render(content, TestPageStyle(color: false), 5);
        Check(!dejaVu.Description.Contains(", alternates", StringComparison.Ordinal) && PageDrawing.Asked(SubsetFace(), [FontMap.AlternatesFeature]) is null
              && PageDrawing.Asked(face, [FontMap.AlternatesFeature]) is ["ALTS=random"], $"a font with no alternates asks for none: {dejaVu.Description}");
        var drawing = FontMaps.Drawing;
        try
        {
            FontMaps.Drawing = drawing with { Alternates = 0 };
            Check(!plainPage.Render(content, style, 5).Description.Contains(", alternates", StringComparison.Ordinal), "a chance of 0 asks for none");
        }
        finally
        {
            FontMaps.Drawing = drawing;
        }
    }

    internal static void MadeFontExport(Device device)
    {
        CpuOnly(device);
        foreach (var (name, made, lines, script, rtl) in new[] { ("latin-hand", LatinMade.Value.Made, LatinLines, "Latn", false), ("joined-hand", JoinedMade.Value.Made, JoinedLines, "Arab", true) })
        {
            var face = made.Face;
            using var stream = new MemoryStream();
            FontWriters.Write(face, stream, "truetype");
            byte[] bytes = stream.ToArray();
            var back = FontFormats.Read(bytes, name).Single();
            Check(back.GlyphCount == face.GlyphCount && back.Family == face.Family && back.Metrics == face.Metrics && back.Format == "opentype",
                $"{name}: {back.GlyphCount} glyphs read back of {face.GlyphCount}, {back.Family} {back.Metrics}");
            for (int g = 0; g < face.GlyphCount; g++)
            {
                var (a, b) = (face.Outline(g), back.Outline(g));
                Check(a.Verbs.Span.SequenceEqual(b.Verbs.Span) && a.Points.Span.SequenceEqual(b.Points.Span) && face.Advance(g) == back.Advance(g),
                    $"{name}: glyph {g} read back with {b.Points.Length / 2} points and advance {back.Advance(g)}, written {a.Points.Length / 2} and {face.Advance(g)}");
            }

            for (int code = 0; code <= 0xFFFF; code++)
            {
                if (face.Glyph(code) != back.Glyph(code))
                {
                    Check(false, string.Create(CultureInfo.InvariantCulture, $"{name}: U+{code:X4} reads back as glyph {back.Glyph(code)}, written {face.Glyph(code)}"));
                }
            }

            foreach (string tag in (string[])["GSUB", "GDEF", "GPOS"])
            {
                Check(!face.Table(tag).IsEmpty && face.Table(tag).Span.SequenceEqual(back.Table(tag).Span), $"{name}: its {tag} read back as written");
            }

            foreach (string line in lines)
            {
                var run = new TextRun(0, line.Length, script, rtl);
                foreach (var (features, seed) in new (string[]?, int)[] { (null, 0), (["ALTS=random"], 3), (["+salt"], 0) })
                {
                    Check(TextShapers.Shape(face, line, run with { Seed = seed }, features).SequenceEqual(TextShapers.Shape(back, line, run with { Seed = seed }, features)),
                        $"{name}: '{line}' shapes the same read back ({(features is null ? "defaults" : features[0])})");
                }
            }

            // A fonts folder holding the made font reads it as any font; and a copy kept for check_font.py.
            string folder = Path.Combine(Path.GetTempPath(), $"idrak-made-{Environment.ProcessId}-{name}");
            Directory.CreateDirectory(folder);
            try
            {
                File.WriteAllBytes(Path.Combine(folder, name + ".ttf"), bytes);
                var read = FontFormats.ReadFolder(folder);
                Check(read.Count == 1 && read[0].Family == face.Family && read[0].GlyphCount == face.GlyphCount, $"{name}: the fonts folder read {read.Count} faces");
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }

            if (TestPaths.Root is { } root)
            {
                string kept = Path.Combine(root, "test-output", "fonts", "made");
                Directory.CreateDirectory(kept);
                File.WriteAllBytes(Path.Combine(kept, name + ".ttf"), bytes);
            }
        }
    }

    // The glyph of a text, form and fill in a made font.
    private static int FillOf(MadeFont made, string text, string? form, int fill) =>
        made.Glyphs.Single(g => g.Text == text && g.Form == form && g.Fill == fill).Glyph;

    // A sheet's cells drawn from `source`, labelled, made into a font by the library's maker with its defaults.
    private static (IFontFace Source, List<SheetCell> Cells, FoundGlyphs Found, MadeFont Made) MakeFrom(IFontFace source, Func<IFontFace, List<SheetCell>> sheet)
    {
        var cells = sheet(source);
        var found = FillSheet(source, cells);
        string family = cells.Any(c => c.Form is not null) ? "A Joined Hand" : "A Latin Hand";
        var maker = FontMakers.Get(FontMakers.Traced);
        return (source, cells, found, maker.Make(new FontMakerRequest(found, family, maker.Read(PageOptions.None)) { Style = "Regular" }));
    }

    // The Latin sheet: its characters, the ligatures as the font shapes them, second fills of a and e (slanted either way).
    private static List<SheetCell> LatinSheet(IFontFace font)
    {
        var cells = new List<SheetCell>();
        foreach (char c in SheetCharacters)
        {
            int glyph = font.Glyph(c);
            Check(glyph != 0, $"DejaVu has '{c}'");
            cells.Add(new SheetCell(c.ToString(), null, glyph));
        }

        foreach (string ligature in SheetLigatures)
        {
            var shaped = TextShapers.Shape(font, ligature, new TextRun(0, ligature.Length, "Latn", false));
            Check(shaped.Length == 1, $"DejaVu joins '{ligature}' into one glyph");
            cells.Add(new SheetCell(ligature, null, shaped[0].Glyph));
        }

        cells.Add(new SheetCell("a", null, font.Glyph('a'), 0.18f));
        cells.Add(new SheetCell("e", null, font.Glyph('e'), -0.14f));
        return cells;
    }

    // The joined sheet: each letter in the forms the data gives (the font's glyph for each, shaped in a joining context),
    // lam-alef alone and after a letter, a fatha and a kasra, second fills of beh alone and meem between letters.
    private static List<SheetCell> JoinedSheet(IFontFace font)
    {
        int Shaped(string text, int at)
        {
            var run = new TextRun(0, text.Length, "Arab", true) { Clusters = TextClusters.Characters };
            return TextShapers.Shape(font, text, run).Single(s => s.Cluster == at).Glyph;
        }

        var cells = new List<SheetCell>();
        foreach (var (letter, forms) in JoinedLetters)
        {
            foreach (string form in forms.Split(' '))
            {
                var (text, at) = form switch
                {
                    "init" => (letter + Zwj, 0),
                    "medi" => (Zwj + letter + Zwj, 1),
                    "fina" => (Zwj + letter, 1),
                    _ => (letter, 0),
                };
                cells.Add(new SheetCell(letter, form, Shaped(text, at)));
            }
        }

        cells.Add(new SheetCell(LamAlef, "isol", Shaped(LamAlef, 0)));
        cells.Add(new SheetCell(LamAlef, "fina", Shaped(Zwj + LamAlef, 1)));
        cells.Add(new SheetCell(Fatha, null, font.Glyph(Fatha[0])));
        cells.Add(new SheetCell(Kasra, null, font.Glyph(Kasra[0])));
        cells.Add(new SheetCell("\u0628", "isol", Shaped("\u0628", 0), 0.16f));
        cells.Add(new SheetCell("\u0645", "medi", Shaped(Zwj + "\u0645" + Zwj, 1), -0.12f));
        return cells;
    }

    // The cells written as a glyph source gives them: each glyph drawn into a cell of the page at 96 px per em on a baseline
    // a margin below the font's ascender, kept at a scan's 8-bit levels, its ink cut out, labelled with the cell's text and
    // form; cells in rows.
    private static FoundGlyphs FillSheet(IFontFace source, List<SheetCell> cells, float size = 96f)
    {
        const int Margin = 8, RowWidth = 1600;
        var metrics = source.Metrics;
        float scale = size / metrics.UnitsPerEm;
        int height = (int)MathF.Ceiling((metrics.Ascender - metrics.Descender) * scale) + 2 * Margin;
        float baseline = Margin + metrics.Ascender * scale;
        var glyphs = new List<LabelledGlyph>(cells.Count);
        int x = 0, y = 0;
        foreach (var cell in cells)
        {
            var outline = Slanted(source.Outline(cell.Glyph), cell.Slant);
            var (minX, _, maxX, _) = outline.Bounds();
            float left = MathF.Min(0, minX);
            int width = (int)MathF.Ceiling((MathF.Max(maxX, source.Advance(cell.Glyph)) - left) * scale) + 2 * Margin;
            if (x + width > RowWidth)
            {
                (x, y) = (0, y + height);
            }

            var values = new float[width * height];
            OutlineRasterizers.Get().Fill(outline, scale, Margin - left * scale, baseline, values, width, height);
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = MathF.Round(Math.Clamp(values[i], 0f, 1f) * 255f) / 255f;
            }

            var coverage = new GlyphCoverage(values, width, height);
            var ink = coverage.InkBox;
            glyphs.Add(new LabelledGlyph(cell.Text, cell.Form, coverage.Crop(ink), new PixelBox(x + ink.X, y + ink.Y, ink.Width, ink.Height), new PixelBox(x, y, width, height),
                y + baseline, size));
            x += width;
        }

        return new FoundGlyphs(glyphs, []);
    }

    // An outline slanted: x moves by `slant` times y (a second fill written a little differently).
    private static GlyphOutline Slanted(GlyphOutline outline, float slant)
    {
        if (slant == 0f || outline.IsEmpty)
        {
            return outline;
        }

        float[] points = outline.Points.ToArray();
        for (int i = 0; i < points.Length; i += 2)
        {
            points[i] += slant * points[i + 1];
        }

        return new GlyphOutline(outline.Verbs.ToArray(), points);
    }

    // A glyph's role: its text, and its form unless plain (a single character's isol is its plain glyph).
    private static string RoleOf(string text, string? form) =>
        form is null || form == "isol" && text.EnumerateRunes().Count() == 1 ? text : $"{text}.{form}";

    // The lines shaped with the made face and the source font give glyphs of the same roles, one for one: the sheet's
    // cells name the source's glyphs, the made font's glyphs name theirs, and a glyph of neither (a space, a drawn digit)
    // is named by the line's character it answers.
    private static void ShapesByRole(IFontFace source, IFontFace face, MadeFont made, List<SheetCell> cells, string[] lines, string script, bool rtl)
    {
        var sourceRoles = new Dictionary<int, HashSet<string>>();
        foreach (var cell in cells.Where(c => c.Slant == 0f))
        {
            (sourceRoles.TryGetValue(cell.Glyph, out var roles) ? roles : sourceRoles[cell.Glyph] = []).Add(RoleOf(cell.Text, cell.Form));
        }

        var madeRoles = made.Glyphs.Where(g => g.Fill == 0).ToDictionary(g => g.Glyph, g => RoleOf(g.Text, g.Form));
        foreach (string line in lines)
        {
            var run = new TextRun(0, line.Length, script, rtl);
            var expected = TextShapers.Shape(source, line, run);
            var shaped = TextShapers.Shape(face, line, run);
            string Named(IFontFace font, int glyph) =>
                line.EnumerateRunes().Select(r => r.Value).Where(c => font.Glyph(c) == glyph).Select(char.ConvertFromUtf32).FirstOrDefault() ?? $"#{glyph}";
            var want = expected.Select(s => sourceRoles.TryGetValue(s.Glyph, out var roles) ? roles : [Named(source, s.Glyph)]).ToList();
            var got = shaped.Select(s => madeRoles.TryGetValue(s.Glyph, out string? role) ? role : Named(face, s.Glyph)).ToList();
            Check(got.Count == want.Count && got.Zip(want).All(p => p.Second.Contains(p.First)),
                $"'{line}': the made face's glyphs [{string.Join(" ", got)}], the source's [{string.Join(" ", want.Select(w => string.Join("|", w)))}]");
        }
    }

    // Each made glyph that is not a mark: its ink a side bearing in from its origin and from its advance, to the rounding of
    // whole units; a joined form (of a script that runs from the right) none, its stroke running over the letter after it
    // on the left and the one before it on the right, and no further on a side that joins nothing.
    private static void CheckAdvances(MadeFont made, string[] joined)
    {
        var face = made.Face;
        foreach (var glyph in made.Glyphs.Where(g => !(g.Text.Length == 1 && CharUnicodeInfo.GetUnicodeCategory(g.Text[0]) == UnicodeCategory.NonSpacingMark)))
        {
            string? join = glyph.Form is { } form && joined.Contains(form) ? form : null;
            int bearing = join is not null ? 0 : made.Metrics.SideBearing;
            var ink = GlyphShape.Of(face.Outline(glyph.Glyph)).Bounds;
            var (minX, _, maxX, _) = join is null ? face.Outline(glyph.Glyph).Bounds() : ((float)ink.MinX, 0f, (float)ink.MaxX, 0f);
            int advance = face.Advance(glyph.Glyph);
            float least = 0.01f * face.Metrics.UnitsPerEm - 1, most = 0.2f * face.Metrics.UnitsPerEm + 1;
            Check((join is "init" or "medi" ? -minX >= least && -minX <= most : MathF.Abs(minX - bearing) <= (join is null ? 0.5f : 1f))
                  && (join is "medi" or "fina" ? maxX - advance >= least && maxX - advance <= most : MathF.Abs(advance - maxX - bearing) <= (join is null ? 0.5f : 1.5f)),
                string.Create(CultureInfo.InvariantCulture, $"'{glyph.Text}'{(glyph.Form is null ? "" : $" ({glyph.Form})")} fill {glyph.Fill}: ink from {minX} to {maxX}, advance {advance}, bearing {bearing}"));
        }
    }

    // A made font as text: its metrics and every glyph's steps, points and advance, and its layout tables.
    private static string FaceText(MadeFont made)
    {
        var face = made.Face;
        var text = new System.Text.StringBuilder().Append(made.Metrics).Append('|');
        for (int g = 0; g < face.GlyphCount; g++)
        {
            text.Append(face.Advance(g)).Append(':');
            foreach (float p in face.Outline(g).Points.Span)
            {
                text.Append(BitConverter.SingleToInt32Bits(p)).Append(',');
            }

            text.Append(';');
        }

        foreach (string tag in (string[])["GSUB", "GDEF", "GPOS"])
        {
            text.Append(Convert.ToBase64String(face.Table(tag).Span));
        }

        return text.ToString();
    }

    // The library's maker broken one way (or not at all, "none"), to prove the suite catches it.
    private sealed class BrokenMaker(IFontMaker maker, string how, string? name = null) : IFontMaker
    {
        private int _calls;

        public string Name => name ?? $"broken ({how})";

        public string Summary => $"the library's maker, broken: {how}";

        public IReadOnlySet<string> Keys => maker.Keys;

        public FontMakerSettings Read(IReadOnlyDictionary<string, string> options) => how == "greedy" ? maker.Read(PageOptions.None) : maker.Read(options);

        public MadeFont Make(FontMakerRequest request)
        {
            var made = maker.Make(request);
            int first = made.Glyphs.Where(g => g.Fill == 0 && g.Form is null && g.Text.Length == 1).Select(g => (int)g.Text[0]).FirstOrDefault();
            return how switch
            {
                "drops" => made with { Face = new ChangedFace(made.Face) { Drop = first } },
                "y down" => made with { Face = new ChangedFace(made.Face) { Flip = true } },
                "narrow" => made with { Face = new ChangedFace(made.Face) { Halve = true } },
                "unstable" => Interlocked.Increment(ref _calls) % 2 == 0 ? made with { Face = new ChangedFace(made.Face) { Widen = 1 } } : made,
                "silent" => made with { Glyphs = [.. made.Glyphs.Where(g => g.Fill == 0)] },
                _ => made,
            };
        }
    }

    // A face changed one way: a character dropped, outlines upside down, advances halved or one glyph widened.
    private sealed class ChangedFace(IFontFace face) : IFontFace
    {
        public int Drop { get; init; } = -1;

        public bool Flip { get; init; }

        public bool Halve { get; init; }

        public int Widen { get; init; }

        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => codePoint == Drop ? 0 : face.Glyph(codePoint);

        public int Advance(int glyph) => Halve ? face.Advance(glyph) / 2 : face.Advance(glyph) + (glyph == 1 ? Widen : 0);

        public GlyphOutline Outline(int glyph)
        {
            var outline = face.Outline(glyph);
            if (!Flip || outline.IsEmpty)
            {
                return outline;
            }

            float[] points = outline.Points.ToArray();
            for (int i = 1; i < points.Length; i += 2)
            {
                points[i] = -points[i];
            }

            return new GlyphOutline(outline.Verbs.ToArray(), points);
        }

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }
}
