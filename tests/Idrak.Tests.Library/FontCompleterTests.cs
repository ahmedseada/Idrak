// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

// Completing a font (FontCompleters, the library's "matched"): every character set in every test font (modern with its own
// layout, a font without it, CFF outlines, hands mapped from an old encoding, a face with a handful of glyphs and no table),
// what the font has unchanged, the new glyphs measured against the glyphs a font really has, every mark on every letter
// in every form, donors, fonts that hide their characters, and what is refused. The completed fonts and their proof
// sheets are kept in test-output/fonts/completed for check_font.py, HarfBuzz and the eye.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] FontCompleterGroup =
    [
        ("font completer: completing a font measured: the first completion apart from warm ones, on every core and on one thread (the same font both ways), and managed allocation", FontCompletionMeasured),
        ("character sets: the library's, every one held by the set of all and no two the same, letters in the forms they take; lists of sets, characters, ranges and counts with some taken away, read back from their text; sets made of sets; bad ones refused naming what is wrong; what a sheet asks for has something to write", CharacterSetsRead),
        ("character sets: a glyph sheet of a list no number stands for, filled and read back with the same list", CharacterListSheet),
        ("font completer: matched is the library's (its keys, its summary); a name nobody registered is refused; its settings are read in any case and refused naming the key or the range; no characters is refused; settings from the variable's form", FontCompleterRegistry),
        ("font completer: the suite passes on matched (a modern font, CFF outlines, an old hand, a face of a few glyphs) and fails a completer that changes a glyph, one that leaves a character unsaid, one whose marks take room, one that answers differently each time, one that takes any option and one that changes a restricted font", FontCompleterSuiteCatches),
        ("font completer: every character of every set in every test font: there, or made with ink (or none where the character has none), none left out; drawn glyphs wind one way everywhere, so nothing is cut out of a stroke; kept in test-output/fonts/completed", FontCompletionCovers),
        ("font completer: what a font has stays: its lines shape to the same glyphs in the same places in the completed font, every table but those that grow is byte for byte its own, and a font that lacks nothing is given back as it is", FontCompletionKeeps),
        ("font completer: the written font: cmap formats 4 and 12, the Unicode ranges of what was added, glyph names, no advance on marks, one glyph for characters that look the same; read back it completes to itself", FontCompletionWritten),
        ("font completer: glyphs a font really has, hidden and made again, come out near them: heights, pen and advances of digits, capitals and small letters in an upright, a heavy and a leaning font", FontCompletionMatches),
        ("font completer: a font with a few letters, whichever they are (small ones, one alone, capitals, round ones, digits, another script's, brackets, a dash), is completed in its own weight: a bold one bold, a regular one no heavier than it is", FontCompletionWeighs),
        ("fonts: a face lists every character it has a glyph for, ascending: read from a file, embedded in a document, mapped, completed, made or standing in; writing and completing one asks it for no others, and give the same font as for a face that lists none, which is asked for every code there is", FacesListCharacters),
        ("font completer: a font with no letter of a joining script gets them all: each form its own glyph through the font's rules, neighbours meeting, lam-alef one glyph, digits equally wide", FontCompletionJoins),
        ("font completer: marks: every mark on every letter in every joining form and on lam-alef, and every pair of a doubling mark and a vowel: on its side, clear of the ink and dots, in order, with no advance; the places a font has are its own", FontCompletionMarks),
        ("font completer: donors: a glyph comes from the first donor that has it, brought to the font's heights and pen; a donor's licence is checked too; each way of making a glyph is switched off by its setting, and what is left out says why", FontCompletionDonors),
        ("font completer: fonts that hide their characters: a glyph found by its name, a symbol font's codes, a form's own character, a glyph the caller knows; a face with no table at all is completed and written", FontCompletionFinds),
        ("font completer: an old font: glyphs named or coded after another font's letters are not taken for them; what a font map drew in is made again when asked for, and stays otherwise", FontCompletionOldCodes),
        ("font completer: a font a document embeds (few characters, no tables, no names) is completed in memory with the few a page lacks, its glyphs kept", FontCompletionEmbedded),
        ("font completer: a font a document embeds whose glyph for a joining letter is one of its joined forms: no other letter is made on it as if it stood alone", FontCompletionEmbeddedForms),
        ("font completer: a restricted font is refused with the reason and completed when the caller has the right; glyph data of the caller's own is read over the library's, and refused naming what is wrong", FontCompletionRefuses),
        ("font completer: a text's fonts: the fonts themselves and no completer asked when the text lacks nothing; a letter any of them has before a made one; what none has made in one face behind them, named, the same face for the same text; a mark with its letter; off, a restricted font and an unknown completer leave the fonts as they are with the reason", FontsForText),
        ("font completer: text laid out: with nothing lacking glyph for glyph the layout completion off gives; a run cut where another font has the letter, a made letter in a font like the run's, no box; what was made said", TextLaidOutWhole),
        ("font completer: a PDF written with a character its font lacks reads back whole and shows it; form fields filled, added and rich take one too, named in the issues; with no font to match, or one that may not be changed, they take plain letters in the weight and lean asked, said so; text that lacks nothing gives the same bytes with completion off; off refuses", TextWrittenWhole),
        ("font completer: a made hand is completed where the maker is asked to (its digits and marks are the completer's), and not otherwise", MadeFontCompleted),
        ("font completer: the proof sheet: a cell a glyph, tinted by how it was made, marks on the dotted circle, lines of text; the same sheet on any number of threads; sizes no sheet has are refused", FontProofDrawn),
    ];

    private static readonly (string Name, string File)[] CompletedFonts =
    [
        ("dejavu", "dejavu-sans-subset.ttf"), ("dejavu-cff", "dejavu-sans-cff.otf"), ("dejavu-nogsub", "dejavu-sans-nogsub.ttf"), ("source-sans", "extension/source-sans-3.ttf"),
        ("harmattan", "extension/harmattan.ttf"), ("amiri", "arabic/amiri.ttf"), ("cairo", "arabic/cairo.ttf"), ("reem-kufi", "arabic/reem-kufi.ttf"), ("fs-hand", "arabic/FS_Hand_Style.ttf"),
        ("mcs-hand", "arabic/MCS-HAND.ttf"), ("mohareb-hand", "arabic/mohareb-hand.ttf"), ("diwany-thuluth", "arabic/arbfonts-diwany-thuluth.ttf"), ("diwany-jaly", "arabic/mcs-diwany-jaly-s-u.ttf"),
    ];

    private static readonly Lazy<Dictionary<string, (IFontFace Face, FontCompletion Made)>> AllCompleted = new(() => CompletedFonts.ToDictionary(f => f.Name, f =>
    {
        var face = FontFormats.Read(FontData(f.File)).First();
        // One of them says its licence forbids changing it: refused unless told otherwise, as FontCompletionRefuses proves.
        return (face, FontCompleters.Complete(face, new FontCompletionOptions("all") { Settings = f.Name == "diwany-jaly" ? PageOptionsOf((MatchedFontCompleter.RightsKey, "on")) : PageOptions.None }));
    }));

    private static string CompletedFolder() => Directory.CreateDirectory(RepositoryPath("test-output", "fonts", "completed")).FullName;

    private static string Code(int character) => string.Create(CultureInfo.InvariantCulture, $"U+{character:X4}");

    private static byte[] Written(IFontFace face)
    {
        using var stream = new MemoryStream();
        FontWriters.Write(face, stream, "truetype");
        return stream.ToArray();
    }

    internal static void FontCompletionMeasured(Device device)
    {
        CpuOnly(device);
        var face = FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();
        var hand = FontFormats.Read(FontData("arabic/FS_Hand_Style.ttf")).Single();
        FontCompletion Complete(IFontFace font, string threads) =>
            FontCompleters.Complete(font, new FontCompletionOptions("all") { Settings = PageOptionsOf((MatchedFontCompleter.ThreadsKey, threads)) });
        (double Milliseconds, double Megabytes, FontCompletion Made) Timed(IFontFace font, string threads)
        {
            long before = GC.GetTotalAllocatedBytes(precise: true), start = Stopwatch.GetTimestamp();
            var made = Complete(font, threads);
            return (Stopwatch.GetElapsedTime(start).TotalMilliseconds, (GC.GetTotalAllocatedBytes(precise: true) - before) / 1e6, made);
        }

        foreach (var (name, font) in new[] { ("source-sans", face), ("fs-hand", hand) })
        {
            var cold = Timed(font, "auto");
            for (int i = 0; i < 2; i++)
            {
                Timed(font, "auto");
                Timed(font, "1");
            }

            var warm = Timed(font, "auto");
            var one = Timed(font, "1");
            Check(Written(warm.Made.Face).AsSpan().SequenceEqual(Written(one.Made.Face)) && Written(cold.Made.Face).AsSpan().SequenceEqual(Written(one.Made.Face)),
                $"{name}: completed on every core and on one thread it is the same font");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    {name}: {warm.Made.Characters.Count} characters wanted, {warm.Made.Face.GlyphCount - font.GlyphCount} glyphs added: first {cold.Milliseconds:F0} ms, {cold.Megabytes:F0} MB; warm {warm.Milliseconds:F0} ms on {ComputeResources.MaxCpuThreads} threads, {one.Milliseconds:F0} ms on one, {warm.Megabytes:F0} MB"));
        }
    }

    internal static void CharacterSetsRead(Device device)
    {
        CpuOnly(device);
        static int Count(string name) => CharacterSets.Get(name).CodePoints.Count;
        var all = CharacterSets.Default("ALL")!;
        var whole = all.CodePoints.ToHashSet();
        Check(Count("latin-digits") == 10 && Count("arabic-indic-digits") == 10 && Count("ascii") == 95 && Count("fractions") > 15 && Count("specials") == 1 && Count("arabic-letters") == 36
              && whole.Count > 1300 && CharacterSets.Origin("all") == Overrides.Library && CharacterSets.Names.All(n => CharacterSets.Get(n).CodePoints.All(whole.Contains)), $"the library's sets: {CharacterSets.Describe()}");
        var same = CharacterSets.Names.GroupBy(n => string.Join(' ', CharacterSets.Get(n).CodePoints)).Where(g => g.Count() > 1).ToList();
        Check(same.Count == 0, $"sets of the same characters under two names: {string.Join("; ", same.Select(g => string.Join(", ", g)))}");

        // The forms a set asks a letter in are ones it takes.
        foreach (var set in CharacterSets.Names.Select(n => CharacterSets.Get(n)))
        {
            foreach (var letter in set.Items.Where(i => i.Form is not null && i.Text.Length == 1).GroupBy(i => i.Text))
            {
                string[] takes = UnicodeText.Joining(letter.Key[0]) switch { JoiningType.D => ["isol", "init", "medi", "fina"], JoiningType.R => ["isol", "fina"], _ => ["isol"] };
                Check(letter.All(i => takes.Contains(i.Form)), $"{set.Name}: U+{(int)letter.Key[0]:X4} asked in {string.Join(", ", letter.Select(i => i.Form))}, taken in {string.Join(", ", takes)}");
            }
        }

        // A list: sets, characters and ranges, each as often as asked, less what is taken away.
        Check(CharacterList.Parse("Latin-Digits,U+0041..U+0043,-U+0030..U+0037,-U+0042").CodePoints.SequenceEqual([0x38, 0x39, 0x41, 0x43]), "sets and characters combined");
        var less = CharacterList.Parse("latin-1:-currency:U+2022*3");
        Check(less.CodePoints.SequenceEqual(CharacterSets.Get("latin-1").CodePoints.Except(CharacterSets.Get("currency").CodePoints).Append(0x2022).Order()) && less.Entries[^1] is { Copy: 2, Item.Text: "\u2022" }
              && CharacterList.Parse(less.ToString()) is var again && again.Hash == less.Hash && again.Count == less.Count, $"a list and back: {less}");
        Check(CharacterSet.CodePointsOf("b\u00E9a \n\u0628b").SequenceEqual([0x20, 0x61, 0x62, 0xE9, 0x628]), "a text's characters, its spaces among them");
        ThrowsNaming<NotRegisteredException>(() => CharacterList.Parse("latin-digits,no-such-set"), "a set nobody registered", "no-such-set", "latin-digits", "CharacterSets.Register");
        ThrowsNaming<NotRegisteredException>(() => CharacterList.Parse("latin-digits,-no-such-set"), "a set nobody registered, taken away", "no-such-set");
        ThrowsNaming<ArgumentException>(() => CharacterList.Parse("latin-digits,-latin-digits"), "nothing left", "leaves no character");
        ThrowsNaming<ArgumentException>(() => CharacterList.Parse("U+12"), "a bad code point", "U+12", "U+XXXX");
        ThrowsNaming<ArgumentException>(() => CharacterList.Parse("U+0041..U+0030"), "a range turned round", "the range");

        // Sets made of sets, each thing once.
        static CharacterSet Set(string json) => CharacterSet.Parse(Encoding.UTF8.GetBytes(json), "my.json");
        var both = Set("""{ "name": "both", "sets": ["latin-digits", "arabic-marks"], "groups": [{ "characters": ["é", "U+0041..U+0042", "U+0030"] }] }""");
        Check(both.CodePoints.Count == 10 + 12 + 3 && both.Items.Count == 10 + CharacterSets.Get("arabic-marks").Items.Count + 3 && both.Items[^3].Text == "é" && Set("""{ "name": "ten", "sets": ["latin-digits"] }""").Items.Count == 10,
            $"a set of sets: {both}");
        void Refused(string json, params string[] says) => ThrowsNaming<InvalidDataException>(() => Set(json), json, ["my.json", .. says]);
        Refused("""{ "name": "a", "sets": ["no-such-set"] }""", "'sets'", "no-such-set", "latin-digits");
        Refused("""{ "name": "a", "sets": "latin-digits" }""", "'sets'", "a list");
        Refused("""{ "name": "-a", "sets": ["latin-digits"] }""", "'name'", "neither '-' nor U+");

        // What a sheet asks a hand to write leaves out what shows nothing; the sets a printed sheet names stay as they are.
        foreach (string name in CharacterSets.Names.Where(n => CharacterSets.Get(n).Code > 0))
        {
            var list = CharacterList.Parse(name);
            Check(ReferenceEquals(GlyphSheet.ToWrite(list), list), $"{name} is asked for whole");
        }

        Check(GlyphSheet.ToWrite(CharacterList.Parse("spaces,format,latin-digits,U+00A0,U+0301")).CodePoints.SequenceEqual([.. Enumerable.Range('0', 10), 0x301]) && !GlyphSheet.IsWritten(CharacterSets.Get("spaces").Items[0]), "spaces and joiners have no cell");
        ThrowsNaming<ArgumentException>(() => GlyphSheet.ToWrite(CharacterList.Parse("spaces")), "nothing to write", "spaces");
    }

    // A sheet of characters no number stands for is read back when it is given the same list, whatever in it has no cell.
    internal static void CharacterListSheet(Device device)
    {
        CpuOnly(device);
        const string List = "latin-1:-currency:-U+00C0..U+00FF:latin-digits";
        var sheet = SheetOf(List);
        Check(sheet.Mark(0).Sets is null && !sheet.Characters.CodePoints.Contains(0xA0) && sheet.Characters.CodePoints.Contains(0xA9), $"{sheet.Characters.Count} cells: {sheet.Characters}");
        var (filled, cells, empty) = FillPage(sheet, 0, [SubsetFace()], HandFace("extension/source-sans-3.ttf"));
        var found = ReadSheet(filled, ("chars", List));
        Check(cells.Count > 25 && found.Glyphs.Select(g => g.Text).Order(StringComparer.Ordinal).SequenceEqual(cells.Select(c => c.Text).Order(StringComparer.Ordinal)), $"{found.Glyphs.Count} of {cells.Count} written ({empty.Count} the hand lacks): {string.Join("; ", found.Notes)}");
        Check(ReadSheet(filled) is { Glyphs.Count: 0 } unnamed && unnamed.Notes.Any(n => n.Contains("characters of its own", StringComparison.Ordinal)), "not without the list");
    }

    internal static void FontCompleterRegistry(Device device)
    {
        CpuOnly(device);
        var library = FontCompleters.Get("Matched");
        Check(library is MatchedFontCompleter && FontCompleters.Origin(FontCompleters.Matched) == Overrides.Library && ReferenceEquals(FontCompleters.Default("MATCHED"), library)
              && library.Keys.Count == 15 && FontCompleters.AllKeys().Contains(MatchedFontCompleter.PenKey) && FontCompleters.Describe().Contains("matched: each lacking character", StringComparison.Ordinal),
            $"the library's completer: {FontCompleters.Describe()}");
        ThrowsNaming<NotRegisteredException>(() => FontCompleters.Get("a-completer-nobody-registered"), "a name nobody registered", "Font completer 'a-completer-nobody-registered' is not registered",
            "FontCompleters.Register", "Idrak.Imaging registers matched");
        void Refused(string key, string value, params string[] naming) => ThrowsNaming<ArgumentException>(() => library.Read(PageOptionsOf((key, value))), $"{key}={value}", naming);
        Refused("weight", "3", "does not take 'weight'", MatchedFontCompleter.FoundKey, MatchedFontCompleter.ThreadsKey);
        Refused(MatchedFontCompleter.DrawnKey, "maybe", "drawn", "on or off");
        Refused(MatchedFontCompleter.PenKey, "9", "pen", "0.2");
        Refused(MatchedFontCompleter.SlantKey, "60", "slant", "40");
        Refused(MatchedFontCompleter.EndsKey, "square", "ends", "round");
        Refused(MatchedFontCompleter.MissingKey, "hide", "notdef", "keep");
        Refused(MatchedFontCompleter.ThreadsKey, "0", "threads", "1024");
        Refused(MatchedFontCompleter.DataKey, "no-such-file.json", "data", "no-such-file.json");
        Check(ReferenceEquals(library.Read(PageOptions.None), library.Read(PageOptions.None)) && library.Read(FontCompletionOptions.Parse("PEN=1.2, ends=round,slant=auto,threads=2")).Options.Count == 4,
            "settings read in any case; none are the defaults, read once");
        var face = SubsetFace();
        ThrowsNaming<ArgumentException>(() => _ = new FontCompletionRequest(face, [], FontCompleterSettings.None), "no characters", "none was given");
        ThrowsNaming<ArgumentException>(() => _ = new FontCompletionOptions(" "), "no characters named", "names the characters");
        ThrowsNaming<ArgumentNullException>(() => _ = new FontCompletionRequest(null!, [65], FontCompleterSettings.None), "no face", "Face");

        // Told how far it is, once for every character, from any thread.
        var told = new List<int>();
        library.Complete(new FontCompletionRequest(face, CharacterList.Parse("arrows").CodePoints, library.Read(PageOptions.None)) { Progress = new Telling(told) });
        Check(told.Order().SequenceEqual(Enumerable.Range(1, CharacterSets.Get("arrows").CodePoints.Count)), $"told {told.Count} steps");
    }

    private sealed class Telling(List<int> told) : IProgress<int>
    {
        public void Report(int value)
        {
            lock (told)
            {
                told.Add(value);
            }
        }
    }

    internal static void FontCompleterSuiteCatches(Device device)
    {
        CpuOnly(device);
        var matched = FontCompleters.Get(FontCompleters.Matched);
        var some = CharacterList.Parse("latin-digits,arabic-marks,arabic-indic-digits,U+0020,U+00A0,U+00E9,U+0151,U+0628..U+062C,U+0644,U+0627,U+200D,U+20AC,U+2192,U+2603").CodePoints;
        var samples = new List<FontCompleterSample>
        {
            new(FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single(), some) { Name = "a modern font" },
            new(FontFormats.Read(FontData("dejavu-sans-cff.otf")).Single(), some) { Name = "cubic outlines", Options = PageOptionsOf((MatchedFontCompleter.PenKey, "1.2")) },
            new(FontFormats.Read(FontData("arabic/FS_Hand_Style.ttf")).Single(), some) { Name = "an old hand" },
            new(new FewGlyphs(), some) { Name = "a face of a few glyphs", Donors = [SubsetFace()] },
        };
        Conformance.CheckFontCompleter(matched, samples).ThrowIfFailed();
        var one = new[] { samples[0] };
        foreach (string how in new[] { "changes", "unsaid", "wide marks", "unstable", "greedy", "reckless" })
        {
            var report = Conformance.CheckFontCompleter(new BrokenCompleter(matched, how), one, new ContractCheckOptions { RandomCases = 0 });
            Check(!report.Passed, $"the suite passes a completer broken: {how}");
        }
    }

    // The library's completer broken one way, to prove the suite catches it.
    private sealed class BrokenCompleter(IFontCompleter completer, string how) : IFontCompleter
    {
        private int _calls;

        public string Name => $"broken ({how})";

        public string Summary => $"the library's completer, broken: {how}";

        public IReadOnlySet<string> Keys => completer.Keys;

        public FontCompleterSettings Read(IReadOnlyDictionary<string, string> options) => how switch
        {
            "greedy" => completer.Read(PageOptions.None),
            "reckless" => completer.Read(options.Count == 0 ? PageOptionsOf((MatchedFontCompleter.RightsKey, "on")) : options),
            _ => completer.Read(options),
        };

        public FontCompletion Complete(FontCompletionRequest request)
        {
            var made = completer.Complete(request);
            int first = request.Face.GlyphCount;
            return how switch
            {
                "changes" => made with { Face = new Faced(made.Face) { Widened = request.Face.Glyph('n') } },
                "unsaid" => made with { Characters = [.. made.Characters.Skip(1)] },
                "wide marks" => made with { Face = new Faced(made.Face) { Widened = made.Characters.First(c => c.Glyph >= first && UnicodeText.IsMark(c.CodePoint)).Glyph } },
                "unstable" when Interlocked.Increment(ref _calls) % 2 == 0 => made with { Face = new Faced(made.Face) { Widened = made.Face.GlyphCount - 1 } },
                _ => made,
            };
        }
    }

    // A face with something about it changed: characters hidden, a glyph widened, outlines leaned or grown heavier, tables given or taken away.
    private sealed class Faced(IFontFace face) : IFontFace
    {
        public int Widened { get; init; } = -1;

        public IReadOnlySet<int> Hidden { get; init; } = new HashSet<int>();

        public double Lean { get; init; }

        public double Heavier { get; init; }

        public IReadOnlyDictionary<string, byte[]> Tables { get; init; } = new Dictionary<string, byte[]>();

        public bool Bare { get; init; }

        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => Hidden.Contains(codePoint) ? 0 : face.Glyph(codePoint);

        public int Advance(int glyph) => face.Advance(glyph) + (glyph == Widened ? 40 : 0);

        public GlyphOutline Outline(int glyph)
        {
            var outline = face.Outline(glyph);
            return Lean == 0 && Heavier == 0 || outline.IsEmpty ? outline : GlyphShape.Of(outline).Offset(Heavier, Heavier).Leaned(Lean).ToOutline();
        }

        public ReadOnlyMemory<byte> Table(string tag) => Tables.TryGetValue(tag, out byte[]? given) ? given : Bare || (Hidden.Count > 0 && tag is "cmap" or "post") ? default : face.Table(tag);
    }

    // A face as a document may embed one: a handful of glyphs, no table, no character it says.
    private sealed class FewGlyphs(string characters = "Reportd ") : IFontFace
    {
        private readonly IFontFace _face = SubsetFace();

        public string Family => "A Few";

        public string Style => "Regular";

        public string Format => "embedded";

        public FontMetrics Metrics => _face.Metrics;

        public int GlyphCount => characters.Length + 1;

        public bool Silent { get; init; }

        public int Glyph(int codePoint) => Silent ? 0 : codePoint > 0xFFFF ? 0 : characters.IndexOf((char)codePoint) + 1;

        public int Advance(int glyph) => _face.Advance(glyph == 0 ? 0 : _face.Glyph(characters[glyph - 1]));

        public GlyphOutline Outline(int glyph) => glyph == 0 ? GlyphOutline.Empty : _face.Outline(_face.Glyph(characters[glyph - 1]));

        public ReadOnlyMemory<byte> Table(string tag) => default;
    }

    internal static void FontCompletionCovers(Device device)
    {
        CpuOnly(device);
        string folder = CompletedFolder();
        var problems = new List<string>();
        foreach (var (name, (face, made)) in AllCompleted.Value)
        {
            var left = made.Characters.Concat(made.Ligatures).Where(c => c.Way == FontCompletionWay.LeftOut).ToList();
            if (left.Count > 0)
            {
                problems.Add($"{name}: {left.Count} left out: {string.Join("; ", left.Take(6))}");
            }

            // Characters that must not be taken for each other: quotes and commas, the two kinds of digits, letters that differ by a dot.
            foreach (string pair in (string[])["\u2018\u2019", "\u2019'", "\u201C\u201D", "\u201D\"", ",'", ".,", ":;", "\u060C\u061B", "\u0664\u06F4", "\u0665\u06F5", "\u0666\u06F6", "\u06CC\u064A", "0O", "1l", "\u00B7\u2022", "\u2212\u2014"])
            {
                if (SameInk(made.Face.Outline(made.Face.Glyph(pair[0])), made.Face.Outline(made.Face.Glyph(pair[1]))) && !(face.Glyph(pair[0]) > 0 && face.Glyph(pair[1]) > 0))
                {
                    problems.Add($"{name}: {Code(pair[0])} and {Code(pair[1])} look alike");
                }
            }

            foreach (var c in made.Characters)
            {
                if (made.Face.Glyph(c.CodePoint) <= 0 || made.Face.Glyph(c.CodePoint) != c.Glyph)
                {
                    problems.Add($"{name}: {c} answers with glyph {made.Face.Glyph(c.CodePoint)}, its report says {c.Glyph}");
                    continue;
                }

                bool empty = made.Face.Outline(made.Face.Glyph(c.CodePoint)).IsEmpty, blank = CharacterSets.Get("spaces").CodePoints.Contains(c.CodePoint) || CharacterSets.Get("format").CodePoints.Contains(c.CodePoint);
                if (empty != blank && !(blank && c.Way == FontCompletionWay.Present))
                {
                    problems.Add($"{name}: {c} has {(empty ? "no ink" : "ink")}");
                }
            }

            // A glyph drawn here winds one way at every point: no loop of a stroke cuts a hole.
            foreach (var g in made.Characters.Concat(made.Ligatures).SelectMany(c => c.Glyphs.Where(g => g.Way == FontCompletionWay.Drawn).Select(g => (c.Text, g.Form, g.Glyph))).DistinctBy(g => g.Glyph))
            {
                if (WindsBack(made.Face.Outline(g.Glyph)) is { } at)
                {
                    problems.Add($"{name}: {string.Join(' ', g.Text.EnumerateRunes().Select(r => Code(r.Value)))} {g.Form} winds back at {at}");
                }
            }

            File.WriteAllBytes(Path.Combine(folder, name + ".ttf"), Written(made.Face));
            ImageEncoders.Save(Path.Combine(folder, name + ".png"), FontProof.Draw(made));
            Console.WriteLine($"    {name}: {made}");
        }

        Check(problems.Count == 0, $"{problems.Count} problems:\n      {string.Join("\n      ", problems.Take(40))}");
    }

    private static bool SameInk(GlyphOutline a, GlyphOutline b) => a.Verbs.Span.SequenceEqual(b.Verbs.Span) && a.Points.Span.SequenceEqual(b.Points.Span);

    // Where an outline's winding turns the wrong way round (against its own direction), or null.
    private static string? WindsBack(GlyphOutline outline)
    {
        var polygons = GlyphShape.Of(outline).Polygons;
        double low = polygons.Min(p => p.Min(v => v.Y)), high = polygons.Max(p => p.Max(v => v.Y));
        for (int i = 0; i < 60; i++)
        {
            double y = low + (high - low) * (i + 0.503) / 60;
            var crossings = new List<(double X, int Turn)>();
            foreach (var polygon in polygons)
            {
                for (int k = 0; k < polygon.Length; k++)
                {
                    Vec a = polygon[k], b = polygon[(k + 1) % polygon.Length];
                    if (a.Y <= y != b.Y <= y)
                    {
                        crossings.Add((a.X + (b.X - a.X) * (y - a.Y) / (b.Y - a.Y), a.Y <= y ? 1 : -1));
                    }
                }
            }

            crossings.Sort((p, q) => p.X.CompareTo(q.X));
            int winding = 0;
            for (int k = 0; k + 1 < crossings.Count; k++)
            {
                winding += crossings[k].Turn;
                if (winding < 0 && crossings[k + 1].X - crossings[k].X > 2)
                {
                    return string.Create(CultureInfo.InvariantCulture, $"x {crossings[k].X:F0} to {crossings[k + 1].X:F0}, y {y:F0}");
                }
            }
        }

        return null;
    }

    internal static void FontCompletionKeeps(Device device)
    {
        CpuOnly(device);
        var lines = new[] { "arabic/shaping.json", "extension/shaping.json" }.SelectMany(f => System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(FontData(f)))!.AsArray())
            .Select(r => (Text: (string)r!["text"]!, Script: (string)r["script"]!, Rtl: (string)r["direction"]! == "rtl")).Concat(LatinLines.Select(l => (Text: l, Script: "Latn", Rtl: false))).Concat(JoinedLines.Select(l => (Text: l, Script: "Arab", Rtl: true)))
            .Distinct().ToList();
        int compared = 0;
        foreach (var (name, (face, made)) in AllCompleted.Value)
        {
            // The tables that grow are the character map, the names, the glyphs and their measures, and the layout.
            foreach (string tag in (string[])["name", "cvt ", "fpgm", "prep", "gasp", "meta"])
            {
                Check(face.Table(tag).Span.SequenceEqual(made.Face.Table(tag).Span), $"{name}: the {tag} table is another");
            }

            // Every glyph it had, and every character that showed one.
            int changed = Enumerable.Range(0, face.GlyphCount).FirstOrDefault(g => !(g == 0 && face.Outline(0).IsEmpty) && (face.Advance(g) != made.Face.Advance(g)
                || !face.Outline(g).Verbs.Span.SequenceEqual(made.Face.Outline(g).Verbs.Span) || !face.Outline(g).Points.Span.SequenceEqual(made.Face.Outline(g).Points.Span)), -1);
            Check(changed < 0, $"{name}: glyph {changed} has another outline or advance");
            // (What a font map had drawn in is not the font's: it is made again to the font's own look.)
            int own = FontMaps.OwnGlyphs(face) ?? face.GlyphCount;
            var moved = Enumerable.Range(0, 0x20000).Where(c => face.Glyph(c) > 0 && face.Glyph(c) < own && made.Face.Glyph(c) != face.Glyph(c) && !face.Outline(face.Glyph(c)).IsEmpty).ToList();
            Check(moved.Count == 0, $"{name}: characters it had answer another glyph: {string.Join(", ", moved.Take(12).Select(c => $"{Code(c)} {face.Glyph(c)} now {made.Face.Glyph(c)}"))}");
            var ways = made.Characters.ToDictionary(c => c.CodePoint, c => c.Way);
            foreach (var (line, script, rtl) in lines.Where(l => l.Text.EnumerateRunes().All(r => ways.GetValueOrDefault(r.Value, face.Glyph(r.Value) > 0 ? FontCompletionWay.Present : FontCompletionWay.LeftOut) == FontCompletionWay.Present)))
            {
                var run = new TextRun(0, line.Length, script, rtl);
                if (name == "dejavu-nogsub" && System.Text.RegularExpressions.Regex.IsMatch(line, "\u0644[\u064B-\u0652\u0670]+[\u0622\u0623\u0625\u0627]"))
                {
                    continue;                                                        // (HarfBuzz joins these two over a mark also with no rules in the font, the library's shaper only by rules, which the completion adds)
                }

                var before = TextShapers.Shape(face, line, run);
                var after = TextShapers.Shape(made.Face, line, run);

                // The same glyphs in the same places, but for a mark the font had no place for: it had none on its letter, or
                // none on the mark before it and wrote the one through the other.
                bool Freed(int i)
                {
                    Extent was = Laid(face, before, i).Mark.Bounds, now = Laid(made.Face, after, i).Mark.Bounds;
                    return before[i].Glyph == after[i].Glyph && before[i].XAdvance == 0 && after[i].XAdvance == 0
                        && ((int[])[i - 1, i + 1]).Any(j => j >= 0 && j < before.Length && before[j].XAdvance == 0 && was.Overlaps(Laid(face, before, j).Mark.Bounds) && !now.Overlaps(Laid(made.Face, after, j).Mark.Bounds));
                }

                // Two marks in one glyph, one for over the letter and one for under it: held apart by it, where they were set over it as one.
                bool Parted(int i)
                {
                    if (before[i].Glyph != after[i].Glyph || before[i].XAdvance != 0 || after[i].XAdvance != 0)
                    {
                        return false;
                    }

                    var (mark, letter) = Laid(made.Face, after, i);
                    double middle = letter.Bounds.CenterY;
                    var pieces = mark.Pieces();
                    return pieces.Exists(p => p.Bounds.MinY > middle) && pieces.Exists(p => p.Bounds.MaxY < middle) && Laid(face, before, i).Mark.Bounds.MinY > mark.Bounds.MinY;
                }

                // (Which character a mark between two joined ones is counted to is the shaper's: a font without rules has none to say.)
                int at = before.Length == after.Length ? Enumerable.Range(0, before.Length).FirstOrDefault(i => before[i] with { Cluster = 0 } != after[i] with { Cluster = 0 }
                    && !(before[i] is { XOffset: 0, YOffset: 0 } && before[i] with { Cluster = 0 } == after[i] with { XOffset = 0, YOffset = 0, Cluster = 0 }) && !Freed(i) && !Parted(i), -1)
                    : Enumerable.Range(0, Math.Min(before.Length, after.Length)).FirstOrDefault(i => before[i].Glyph != after[i].Glyph, Math.Min(before.Length, after.Length) - 1);
                Check(at < 0, $"{name}: \"{Spelled(line)}\" shapes otherwise in the completed font, {before.Length} glyphs and {after.Length}, from glyph {at}: {string.Join(" ", before.Skip(at).Take(3))}, now {string.Join(" ", after.Skip(at).Take(3))}");
                compared++;
            }
        }

        Console.WriteLine($"    {compared} lines the fonts could already write shape the same in the completed fonts");
        var dejaVu = AllCompleted.Value["dejavu"].Face;
        var whole = FontCompleters.Complete(dejaVu, new FontCompletionOptions("latin-digits,U+0041..U+005A") { Settings = PageOptionsOf((MatchedFontCompleter.AnchorsKey, "off")) });
        Check(ReferenceEquals(whole.Face, dejaVu) && whole.Count(FontCompletionWay.Present) == 36 && whole.Layout.IsEmpty, $"a font that lacks nothing is given back: {whole}");
    }

    internal static void FontCompletionWritten(Device device)
    {
        CpuOnly(device);
        var (face, made) = AllCompleted.Value["source-sans"];
        byte[] bytes = Written(made.Face);
        var back = FontFormats.Read(bytes, "source-sans").Single();
        var cmap = back.Table("cmap").Span;
        var formats = new List<int>();
        for (int i = 0; i < BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]); i++)
        {
            formats.Add(BinaryPrimitives.ReadUInt16BigEndian(cmap[BinaryPrimitives.ReadInt32BigEndian(cmap[(4 + 8 * i + 4)..])..]));
        }

        uint ranges = BinaryPrimitives.ReadUInt32BigEndian(back.Table("OS/2").Span[42..]), first = BinaryPrimitives.ReadUInt32BigEndian(face.Table("OS/2").Span[42..]);
        Check(formats.Contains(4) && formats.All(f => f is 4 or 12) && (first >> 13 & 1) == 0 && (ranges >> 13 & 1) == 1 && (ranges & first) == first,
            $"cmap formats {string.Join(", ", formats)}; Unicode ranges {first:X8} before, {ranges:X8} after");
        var names = PostNames.Each(back.Table("post").Span, back.GlyphCount)!;
        int beh = made.Characters.Single(c => c.CodePoint == 0x628).Glyph;
        Check(names[beh] == "uni0628" && names[face.Glyph('A')] == PostNames.Each(face.Table("post").Span, face.GlyphCount)![face.Glyph('A')] && names.Where(n => n is { Length: > 0 }).Distinct().Count() == names.Length,
            $"glyph names: beh is '{names[beh]}', {names.Distinct().Count()} names of {names.Length} glyphs");
        Check(made.Characters.Where(c => UnicodeText.IsMark(c.CodePoint) && c.Glyph >= face.GlyphCount).All(c => back.Advance(c.Glyph) == 0), "a mark takes no room");
        Check(back.Glyph(0xA0) == back.Glyph(' ') && back.Advance(back.Glyph(0x2003)) == 2 * back.Advance(back.Glyph(0x2002)), "spaces as wide as they are named");
        foreach (int c in (int[])[0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x202A, 0x2066, 0x00AD, 0xFEFF])
        {
            Check(face.Glyph(c) > 0 ? back.Glyph(c) == face.Glyph(c) : back.Glyph(c) > 0 && back.Outline(back.Glyph(c)).IsEmpty && back.Advance(back.Glyph(c)) == 0, $"{Code(c)} shows and takes nothing");
        }

        // Completed again it is whole: every character is there, and nothing is added.
        var again = FontCompleters.Complete(back, new FontCompletionOptions("all"));
        Check(again.Count(FontCompletionWay.Present) == again.Characters.Count && again.Face.GlyphCount == back.GlyphCount && again.Layout.IsEmpty, $"completed again: {again}, {again.Layout}");
    }

    internal static void FontCompletionMatches(Device device)
    {
        CpuOnly(device);
        var plain = SubsetFace();
        var problems = new List<string>();
        foreach (var (name, face) in new[] { ("upright", (IFontFace)plain), ("heavy", new Faced(plain) { Heavier = 45 }), ("leaning", new Faced(plain) { Lean = 0.2 }) })
        {
            foreach (string hidden in (string[])["0123456789", "ABCDEFGHKLMNOPQRSTUVWXYZ", "abcdefgkmopqrstuvwxyz", ".,:;!?()[]/", "+<>"])
            {
                int[] lost = [.. hidden.Select(c => (int)c).Where(c => plain.Glyph(c) > 0)];
                var made = FontCompleters.Complete(new Faced(face) { Hidden = lost.ToHashSet() }, new FontCompletionOptions(string.Join(',', lost.Select(Code))) { Settings = PageOptionsOf((MatchedFontCompleter.ComposedKey, "off")) });
                double heights = 0, pens = 0, widths = 0;
                foreach (int c in lost)
                {
                    GlyphShape real = GlyphShape.Of(face.Outline(face.Glyph(c))), drawn = GlyphShape.Of(made.Face.Outline(made.Face.Glyph(c)));
                    double em = face.Metrics.UnitsPerEm, top = Math.Abs(real.Bounds.MaxY - drawn.Bounds.MaxY) / em, bottom = Math.Abs(real.Bounds.MinY - drawn.Bounds.MinY) / em;
                    double width = (face.Advance(face.Glyph(c)) - made.Face.Advance(made.Face.Glyph(c))) / em, pen = Middle(drawn, down: hidden[0] == '+') / Middle(real, down: hidden[0] == '+');
                    (heights, pens, widths) = (heights + top + bottom, pens + Math.Log(pen), widths + width);
                    if (top > 0.07 || bottom > 0.07 || pen is < 0.72 or > 1.4 || Math.Abs(width) > 0.16)
                    {
                        problems.Add(string.Create(CultureInfo.InvariantCulture, $"{name} {(char)c}: top {top:F3} and bottom {bottom:F3} em off, pen {pen:F2} of the real one, advance {width:F3} em off"));
                    }
                }

                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {name} {hidden}: heights {heights / lost.Length / 2:F3} em off, pen {Math.Exp(pens / lost.Length):F2} of the real one, advances {widths / lost.Length:F3} em off (means)"));
                Check(Math.Abs(pens / lost.Length) < 0.12 && Math.Abs(widths / lost.Length) < 0.06, string.Create(CultureInfo.InvariantCulture,
                    $"{name} {hidden}: the glyphs as a whole are off: heights {heights / lost.Length / 2:F3} em, pen {Math.Exp(pens / lost.Length):F2} of the real one, advances {widths / lost.Length:F3} em; {string.Join("; ", problems)}"));
            }
        }

        Check(problems.Count == 0, $"{problems.Count} glyphs are far from the real ones:\n      {string.Join("\n      ", problems)}");
    }

    internal static void FontCompletionWeighs(Device device)
    {
        CpuOnly(device);
        var pair = FontFormats.Read(FontData("dejavu-sans-pair.ttc"));
        IFontFace regular = pair[0], bold = pair[1];
        (string What, string Kept)[] subsets =
        [
            ("M, d and r", "Mdr"), ("one small letter", "r"), ("capitals", "BCDFGJKLMNOPQRSUVW"), ("one round capital", "O"), ("round letters", "aceos"), ("digits", "0123456789"), ("3, 6 and 9", "369"), ("2 alone", "2"),
            ("Arabic", "\u0627\u0628\u062A\u062D\u062F\u0633\u0644\u0645\u0646"), ("Arabic without alef or lam", "\u062D\u062F\u0633\u0645\u0648"), ("Cyrillic", "\u0431\u0432\u0434\u0436\u043F"), ("brackets", "()"), ("a dash", "-"), ("a full stop", "."), ("a vowel mark, and what the font says its weight is", "\u064F"),
        ];
        const string Wanted = "lnHTEhu4";
        var problems = new List<string>();
        foreach (var (what, kept) in subsets)
        {
            // How thick the strokes of the letters made are against those the font really has: the mean over them.
            double Made(IFontFace face, IFontFace against)
            {
                var few = new Faced(face) { Hidden = face.Characters!.Where(c => c > 0xFFFF || !kept.Contains((char)c)).ToHashSet() };
                int[] made = [.. Wanted.Where(c => !kept.Contains(c)).Select(c => (int)c)];
                var done = FontCompleters.Complete(few, new FontCompletionOptions(string.Join(',', made.Select(Code))));
                return Math.Exp(made.Average(c => Math.Log(Middle(GlyphShape.Of(done.Face.Outline(done.Face.Glyph(c)))) / Middle(GlyphShape.Of(against.Outline(against.Glyph(c)))))));
            }

            double plain = Made(regular, regular), heavy = Made(bold, bold), over = Made(regular, bold), under = Made(bold, regular);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {what}: regular {plain:F2} of the font's own strokes, bold {heavy:F2}"));
            // This bold font's level strokes are thinner than its upright ones, which only its alef and lam show: without them a
            // letter is made as thick as what there is to see, still a third over the regular's. It is heavier than most bold
            // fonts, whose strokes a weight that is only stated gives.
            var (least, darker) = what == "Arabic without alef or lam" ? (0.6, 1.33) : what.StartsWith("a vowel mark", StringComparison.Ordinal) ? (0.75, 1.5) : (0.82, 1.5);
            if (plain is < 0.85 or > 1.18 || heavy < least || heavy > 1.18 || over > 0.7 || under < darker)
            {
                problems.Add(string.Create(CultureInfo.InvariantCulture, $"{what}: a regular font's letters are made {plain:F2} as thick as its own ({over:F2} of the bold's), a bold one's {heavy:F2} ({under:F2} of the regular's)"));
            }
        }

        Check(problems.Count == 0, string.Join("\n      ", problems));

        // Bad data over the library's is refused, naming the pen.
        string file = Path.Combine(Path.GetTempPath(), $"idrak-pens-{Guid.NewGuid():N}.json");
        try
        {
            foreach (var (data, named) in new[]
                     {
                         ("""{ "pens": { "latin": { "stem-else": [[["d"]]] } } }""", "[characters, factor]"), ("""{ "pens": { "latin": { "bar-else": [[["d"], 1, 1.5]] } } }""", "share"),
                         ("""{ "pens": { "latin": { "broad": [["nobody", 1]] } } }""", "nobody"),
                         ("""{ "weights": [[400]] }""", "[weight, times]"),
                     })
            {
                File.WriteAllText(file, data);
                ThrowsNaming<Exception>(() => FontCompleters.Complete(regular, new FontCompletionOptions("arrows") { Settings = PageOptionsOf((MatchedFontCompleter.DataKey, file)) }), data, data.Contains("latin", StringComparison.Ordinal) ? "latin" : "weights", named);
            }
        }
        finally
        {
            File.Delete(file);
        }
    }

    // A face that counts what it is asked for, and lists its characters or does not.
    private sealed class Asked(IFontFace face, bool lists) : IFontFace
    {
        public int Times;

        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public IReadOnlyList<int>? Characters => lists ? face.Characters : null;

        public int Glyph(int codePoint)
        {
            Interlocked.Increment(ref Times);
            return face.Glyph(codePoint);
        }

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    internal static void FacesListCharacters(Device device)
    {
        CpuOnly(device);
        var sample = SubsetFace();
        var faces = new List<(string Name, IFontFace Face)>();
        foreach (string file in Directory.EnumerateFiles(Path.GetDirectoryName(FontData("dejavu-sans-subset.ttf"))!, "*.*", SearchOption.AllDirectories).Where(f => Path.GetExtension(f) is ".ttf" or ".otf" or ".ttc").Order(StringComparer.Ordinal))
        {
            faces.AddRange(FontFormats.Read(file).Select((f, i) => ($"{Path.GetFileName(file)} {i}", f)));
        }

        int files = faces.Count;
        foreach (var (name, (face, made)) in AllCompleted.Value)
        {
            faces.AddRange([($"{name} as completed", face), ($"{name}, completed", made.Face)]);
        }

        // A document's font: its characters are the program's and the document's, one of them over the program's own.
        var embedded = new DocumentFont("Sample", () => (sample, null), () => [new DocumentFontGlyph(sample.Glyph('a'), "\uE000", 0.6f), new DocumentFontGlyph(sample.Glyph('b'), "c", 0.6f)]) { Embedded = true };
        var missing = new DocumentFont("Sample", null, () => [new DocumentFontGlyph(1, "a", sample.Advance(sample.Glyph('a')) / (float)sample.Metrics.UnitsPerEm), new DocumentFontGlyph(2, "\u2192", 0.8f)]);
        var standIn = DocumentFontSources.Get(DocumentFontSources.Completed).Find(new DocumentFontRequest(missing, "a\u2192", new DocumentDrawOptions()) { DocumentFonts = () => [missing, embedded] })!.Face;
        faces.AddRange([("a document's", embedded.MappedFace()!), ("one standing in", standIn), ("a made hand", LatinMade.Value.Made.Face)]);
        var problems = new List<string>();
        foreach (var (name, face) in faces)
        {
            if (face.Characters is not { } listed)
            {
                problems.Add($"{name} ({face.GetType().Name}) lists none");
                continue;
            }

            var scanned = Enumerable.Range(0, 0x110000).Where(c => c is < 0xD800 or > 0xDFFF && face.Glyph(c) > 0).ToList();
            var has = listed.Where(c => face.Glyph(c) > 0).ToList();
            if (!has.SequenceEqual(scanned) || listed.Zip(listed.Skip(1)).Any(p => p.First >= p.Second))
            {
                problems.Add($"{name} ({face.GetType().Name}) lists {has.Count} of the {scanned.Count} characters it has: {string.Join(" ", scanned.Except(has).Take(5).Select(Code))}");
            }
        }

        Check(files > 10 && problems.Count == 0, $"{files} files; {string.Join("\n      ", problems)}");
        Check(new Faced(sample) is IFontFace { Characters: null }, "a face written before it could list its characters lists none");

        // The marks, joining letters and digits a completer looks for are all in the planes it looks in.
        var (part, whole) = (SourceFont.Listed(SourceFont.Assigned), SourceFont.Listed([(0x80, 0x10FFFF)]));
        Check(part.Marks.Length > 2_000 && part.Marks.SequenceEqual(whole.Marks) && part.Joiners.SequenceEqual(whole.Joiners) && part.Digits.SequenceEqual(whole.Digits),
            $"{part.Marks.Length} of {whole.Marks.Length} marks, {part.Joiners.Length} of {whole.Joiners.Length} joining letters, {part.Digits.Length} of {whole.Digits.Length} digits");

        // Written and completed the same, asked for its own characters alone, or for every code.
        Asked lists = new(sample, true), silent = new(sample, false);
        Check(Written(lists).AsSpan().SequenceEqual(Written(silent)) && lists.Times < 5_000 && silent.Times > 1_000_000, $"written: asked {lists.Times:N0} times, and {silent.Times:N0}; the same bytes");
        (lists.Times, silent.Times) = (0, 0);
        const string New = "U+20AC,U+2192,U+06A9,U+0670,U+08F0";
        Check(Written(FontCompleters.Complete(lists, new FontCompletionOptions(New)).Face).AsSpan().SequenceEqual(Written(FontCompleters.Complete(silent, new FontCompletionOptions(New)).Face)) && lists.Times < silent.Times - 1_000_000,
            $"completed: asked {lists.Times:N0} times, and {silent.Times:N0}; the same font");
    }

    // A glyph's usual stroke: the middle one of its runs of ink across, or (`down`, for signs drawn with level strokes) down it.
    private static double Middle(GlyphShape shape, bool down = false)
    {
        var box = shape.Bounds;
        var (from, size) = down ? (box.MinX, box.Width) : (box.MinY, box.Height);
        var runs = Enumerable.Range(0, 31).SelectMany(i => shape.Runs(from + size * (0.05 + 0.9 * i / 30), down)).Select(r => r.To - r.From).Order().ToList();
        return runs[runs.Count / 2];
    }

    private const char Joiner = '\u200D';

    // A letter (or a ligature's letters) shaped in a form, with what is written on it.
    private static ShapedGlyph[] InForm(IFontFace face, string text, string form)
    {
        string before = form is "medi" or "fina" ? Joiner.ToString() : "", after = form is "init" or "medi" ? Joiner.ToString() : "";
        return TextShapers.Shape(face, before + text + after, new TextRun(before.Length, text.Length, UnicodeText.Script(char.ConvertToUtf32(text, 0)),
            UnicodeText.Bidi(char.ConvertToUtf32(text, 0)) is BidiClass.R or BidiClass.AL) { Clusters = TextClusters.Characters });
    }

    internal static void FontCompletionJoins(Device device)
    {
        CpuOnly(device);
        var data = CompletionData.Library;
        var problems = new List<string>();
        foreach (var (name, (_, made)) in AllCompleted.Value)
        {
            var face = made.Face;
            var reported = made.Characters.ToDictionary(c => c.CodePoint);
            foreach (var letter in data.Letters.Values)
            {
                // A made letter is its body and what is written on it, apart: no dot in a stroke, no piece astray. (A font
                // may draw a body in fewer or more pieces than the data's: its own letters like it say how many.)
                foreach (var piece in reported[letter.Character].Glyphs)
                {
                    if (piece.Way is FontCompletionWay.Composed or FontCompletionWay.Drawn && piece.Form is { } shown && letter.Skeleton.Forms.ContainsKey(shown))
                    {
                        var on = Attachment.On(letter.Attachments, shown);
                        int body = letter.Skeleton.Pieces.GetValueOrDefault(shown, 1), pieces = GlyphShape.Of(face.Outline(piece.Glyph)).Pieces().Count;
                        int[] bodies = [.. data.Letters.Values.Where(l => l.Skeleton.Forms.TryGetValue(shown, out var like) && ReferenceEquals(like, letter.Skeleton.Forms[shown]))
                            .SelectMany(l => reported[l.Character].Glyphs.Where(g => g.Form == shown && g.Way is FontCompletionWay.Present or FontCompletionWay.Found && g.Glyph > 0)
                                .Select(g => Math.Max(1, GlyphShape.Of(face.Outline(g.Glyph)).Pieces().Count - Attachment.On(l.Attachments, shown).Sum(a => Math.Max(1, a.Rows.Sum())))))];
                        int least = Math.Min(body, bodies.DefaultIfEmpty(body).Min()) + on.Length;
                        if (piece.Way == FontCompletionWay.Composed && data.Letters.Values.Any(l => l.Skeleton.Forms.GetValueOrDefault(shown) == letter.Skeleton.Forms[shown]
                            && Attachment.On(l.Attachments, shown).SequenceEqual(on) && reported[l.Character].Glyphs.Any(g => g.Form == shown && g.Way == FontCompletionWay.Present)))
                        {
                            continue;       // the font's own letter is written so
                        }

                        int most = Math.Max(body, bodies.DefaultIfEmpty(body).Max()) + on.Sum(a => a.Rows.Length > 0 ? a.Rows.Sum() : 2);
                        if (pieces < least || pieces > most)
                        {
                            problems.Add($"{name}: {Code(letter.Character)} {shown} ({piece.Way}) is in {pieces} pieces, not {least} to {most}: {string.Join(", ", on.Select(a => a.Name))}");
                        }
                    }
                }

                var seen = new Dictionary<int, string>();
                foreach (string form in CompletionData.Forms.Where(letter.Skeleton.Forms.ContainsKey))
                {
                    var glyphs = InForm(face, char.ConvertFromUtf32(letter.Character), form);
                    var made1 = reported[letter.Character].Glyphs.FirstOrDefault(g => g.Form == form);
                    if (made1.Way != FontCompletionWay.Present && made1.Glyph > 0 && (glyphs.Length != 1 || glyphs[0].Glyph != made1.Glyph))
                    {
                        problems.Add($"{name}: {Code(letter.Character)} {form} is shaped as {string.Join(' ', glyphs.Select(g => g.Glyph))}, not as the glyph made for it, {made1.Glyph} ({made1.Way})");
                        continue;
                    }

                    if (glyphs.Length == 0 || glyphs.All(g => g.Glyph <= 0 || face.Outline(g.Glyph).IsEmpty) || (name == "source-sans" && !seen.TryAdd(glyphs[0].Glyph, form)))
                    {
                        problems.Add($"{name}: {Code(letter.Character)} {form}: {glyphs.Length} glyphs, {(glyphs.Length == 1 ? $"glyph {glyphs[0].Glyph}, that of {seen.GetValueOrDefault(glyphs[0].Glyph, "none")}" : "")}");
                        continue;
                    }

                    if (name == "source-sans")
                    {
                        // Drawn: a side that joins reaches its edge at the height the font's strokes join.
                        var shape = GlyphShape.Of(face.Outline(glyphs[0].Glyph));
                        Check((form is not ("init" or "medi") || shape.Bounds.MinX <= 0.5) && (form is not ("medi" or "fina") || shape.Bounds.MaxX >= glyphs[0].XAdvance - 0.5),
                            $"{name}: {Code(letter.Character)} {form} stops short of its neighbour: x {shape.Bounds.MinX:F0} to {shape.Bounds.MaxX:F0}, advance {glyphs[0].XAdvance}");
                    }
                }
            }

            foreach (var ligature in data.Ligatures)
            {
                foreach (string form in CompletionData.Forms.Where(ligature.Skeleton.Forms.ContainsKey))
                {
                    var glyphs = InForm(face, string.Concat(ligature.Components.Select(char.ConvertFromUtf32)), form);
                    var way = made.Ligatures.FirstOrDefault(l => l.Text == string.Concat(ligature.Components.Select(char.ConvertFromUtf32)))?.Way ?? FontCompletionWay.Present;
                    if (glyphs.Length != 1 && way != FontCompletionWay.Present)
                    {
                        problems.Add($"{name}: {string.Join(' ', ligature.Components.Select(Code))} {form} is {glyphs.Length} glyphs");
                    }
                }
            }

            var widths = CharacterList.Parse("U+0660..U+0669").CodePoints.Select(c => face.Advance(face.Glyph(c))).Distinct().ToList();
            Check(name != "source-sans" || widths.Count == 1, $"{name}: the digits are {string.Join(", ", widths)} wide");
        }

        Check(problems.Count == 0, $"{problems.Count} letters join otherwise than they were made:\n      {string.Join("\n      ", problems.Take(40))}");
    }

    internal static void FontCompletionMarks(Device device)
    {
        CpuOnly(device);
        var data = CompletionData.Library;
        var problems = new List<string>();
        var alone = data.Letters.Keys.Where(c => !data.Layouts.Exists(l => l.Letters.Contains(c))).ToList();
        Check(alone.Count == 0, $"letters with no place for marks in the data: {string.Join(' ', alone.Select(Code))}");
        foreach (var (name, (given, made)) in AllCompleted.Value)
        {
            var face = made.Face;
            var kinds = FontLayout.For(face).Definitions;
            double em = face.Metrics.UnitsPerEm;
            int pairs = 0, own = 0, off = 0;
            void Wrong(string what)
            {
                off++;
                if (problems.Count(p => p.StartsWith(name + ":", StringComparison.Ordinal)) < 12)
                {
                    problems.Add($"{name}: {what}");
                }
            }

            foreach (var group in data.Layouts)
            {
                // The letters in each of their forms, and the ligatures: tall, low, descending, dotted, joined on any side.
                var seats = new List<(string Text, string Form)>();
                foreach (int c in group.Letters.Where(c => face.Glyph(c) > 0 && !face.Outline(face.Glyph(c)).IsEmpty && !UnicodeText.IsMark(c)))
                {
                    seats.AddRange(data.Letters.TryGetValue(c, out var letter) ? CompletionData.Forms.Where(letter.Skeleton.Forms.ContainsKey).Select(f => (char.ConvertFromUtf32(c), f)) : [(char.ConvertFromUtf32(c), "isol")]);
                }

                if (group.RightToLeft)
                {
                    seats.AddRange(data.Ligatures.SelectMany(l => CompletionData.Forms.Where(l.Skeleton.Forms.ContainsKey).Select(f => (string.Concat(l.Components.Select(char.ConvertFromUtf32)), f))));
                }

                foreach (var (text, form) in seats)
                {
                    var bare = InForm(face, text, form);
                    if (bare.Length == 0 || bare.Sum(g => g.XAdvance) == 0)
                    {
                        continue;                                                    // an old font that keeps a mark's drawing under a letter's code
                    }

                    // A letter that has its cedilla has no room for a second one.
                    int[] parts = new int[Idrak.Abstraction.Text.UnicodeNormalization.MaxDecompositionLength(false)];
                    parts = parts[..Idrak.Abstraction.Text.UnicodeNormalization.Decompose(char.ConvertToUtf32(text, 0), parts, compatibility: false)];
                    bool footed = Array.Exists(parts, p => p is 0x327 or 0x328);
                    foreach (int mark in group.Marks.Where(m => face.Glyph(m) > 0 && !(footed && data.MarksTouching.Contains(m))))
                    {
                        string written = text + char.ConvertFromUtf32(mark);
                        var glyphs = InForm(face, written, form);
                        int at = MarkAt(face, glyphs, mark, (form is "medi" or "fina" ? 1 : 0) + text.Length);
                        if (at < 0)
                        {
                            continue;                                                // the font writes the two as one glyph
                        }

                        pairs++;
                        if (glyphs[at].XAdvance != 0)
                        {
                            Wrong($"{Spelled(written)} {form}: the mark takes room");
                            continue;
                        }

                        if (OwnPlace(given, written, form, mark))
                        {
                            own++;                                                   // where the font itself puts it
                            continue;
                        }

                        var (ink, over) = Laid(face, glyphs, at);
                        if (Misplaced(ink, over, data.MarksBelow.Contains(mark), data.MarksTouching.Contains(mark), em) is { } why)
                        {
                            Wrong($"{Spelled(written)} {form}: {why}");
                        }
                    }
                }

                // A doubling mark with each vowel over a letter: the vowel over it (one that goes under stays under), in either order.
                if (group.RightToLeft)
                {
                    foreach (string letter in (string[])["\u0628", "\u0644", "\u062F", "\u062C", "\u0633"])
                    {
                        foreach (int vowel in (int[])[0x64B, 0x64C, 0x64D, 0x64E, 0x64F, 0x650, 0x670])
                        {
                            foreach (string written in (string[])[letter + "\u0651" + (char)vowel, letter + (char)vowel + "\u0651"])
                            {
                                var glyphs = InForm(face, written, "init");
                                int shadda = Array.FindIndex(glyphs, g => g.Glyph == face.Glyph(0x651)), second = Array.FindIndex(glyphs, g => g.Glyph == face.Glyph(vowel));
                                if (shadda < 0 || second < 0 || OwnPlace(given, written, "init", vowel))
                                {
                                    continue;
                                }

                                Extent a = Laid(face, glyphs, shadda).Mark.Bounds, b = Laid(face, glyphs, second).Mark.Bounds;
                                if (vowel is 0x64D or 0x650 ? b.MaxY > a.MinY : b.MinY < a.MaxY - 0.01 * em)
                                {
                                    Wrong(string.Create(CultureInfo.InvariantCulture, $"{Spelled(written)}: the vowel is at y {b.MinY:F0} to {b.MaxY:F0}, the doubling mark at {a.MinY:F0} to {a.MaxY:F0}"));
                                }
                            }
                        }
                    }
                }
            }

            // In words, where a font writes letters and marks otherwise by what is around them: every letter with a vowel.
            var (words, odd) = (0, off);
            var random = new Random(7);
            int[] letters = [.. data.Letters.Keys.Where(c => UnicodeText.Joining(c) is JoiningType.D or JoiningType.R && face.Glyph(c) > 0).Order()];
            int[] vowels = [0x64B, 0x64C, 0x64D, 0x64E, 0x64F, 0x650, 0x651, 0x652, 0x670];
            for (int w = 0; w < 400; w++)
            {
                string word = string.Concat(Enumerable.Range(0, random.Next(2, 7)).Select(_ => char.ConvertFromUtf32(letters[random.Next(letters.Length)]) + (char)vowels[random.Next(vowels.Length)]));
                var run = new TextRun(0, word.Length, UnicodeText.Script(word[0]), true) { Clusters = TextClusters.Characters };
                var glyphs = TextShapers.Shape(face, word, run);
                for (int i = 0; i < glyphs.Length; i++)
                {
                    int at = glyphs[i].Cluster;
                    if (!UnicodeText.IsMark(word[at]) || (kinds.Kind(glyphs[i].Glyph) != GlyphKind.Mark && glyphs[i].Glyph != face.Glyph(word[at])))
                    {
                        continue;                                                    // a letter (one counted to the mark beside it where a rule joined over it)
                    }

                    words++;
                    int seat = Array.FindIndex(glyphs, i, g => kinds.Kind(g.Glyph) != GlyphKind.Mark && g.XAdvance != 0);
                    if (seat >= 0 && OwnPair(given, word, at, glyphs[i], glyphs[seat].Glyph))
                    {
                        continue;                                                    // where the font itself puts the mark on the letter
                    }

                    var on = Laid(face, [glyphs[i] with { XAdvance = 0 }, .. seat < 0 ? [] : glyphs[(i + 1)..(seat + 1)].Where(g => g.XAdvance != 0)], 0);
                    string? wrong = glyphs[i].XAdvance != 0 ? "the mark takes room" : seat < 0 ? "the mark has no letter" : Misplaced(on.Mark, on.Letter, data.MarksBelow.Contains(word[at]), false, em);
                    if (wrong is not null)
                    {
                        Wrong($"{Code(word[at])} (glyph {glyphs[i].Glyph}) on glyph {(seat < 0 ? 0 : glyphs[seat].Glyph)} in the word {Spelled(word)}: {wrong}");
                    }
                }
            }

            Console.WriteLine($"    {name}: {words} marks in 400 words, {off - odd} misplaced");
            Console.WriteLine($"    {name}: {pairs} marks on letters, {own} where the font puts them, {off} misplaced; {made.Layout}");
        }

        Check(problems.Count == 0, $"marks out of place:\n      {string.Join("\n      ", problems)}");
    }

    private static string Spelled(string text) => string.Join(' ', text.EnumerateRunes().Select(r => Code(r.Value)));

    // The mark's ink and the rest's, where a shaped text puts them.
    private static (GlyphShape Mark, GlyphShape Letter) Laid(IFontFace face, ShapedGlyph[] glyphs, int mark)
    {
        var rest = new List<GlyphShape>();
        var ink = GlyphShape.Empty;
        double pen = 0;
        for (int i = 0; i < glyphs.Length; i++)
        {
            var shape = GlyphShape.Of(face.Outline(glyphs[i].Glyph)).Moved(pen + glyphs[i].XOffset, glyphs[i].YOffset);
            pen += glyphs[i].XAdvance;
            if (i == mark)
            {
                ink = shape;
            }
            else
            {
                rest.Add(shape);
            }
        }

        return (ink, GlyphShape.Of([.. rest]));
    }

    // Whether the font as given sets the mark at `at` of a word on a glyph as it is set, in some form of the letter before it.
    private static bool OwnPair(IFontFace given, string word, int at, ShapedGlyph mark, int seat)
    {
        string pair = word[(at - 1)..(at + 1)];
        return pair.All(c => given.Glyph(c) > 0) && CompletionData.Forms.Any(form => InForm(given, pair, form) is var own
            && Array.Exists(own, g => g.Glyph == seat) && Array.Exists(own, g => g.Glyph == mark.Glyph && (g.XOffset, g.YOffset) == (mark.XOffset, mark.YOffset) && (g.XOffset, g.YOffset) != (0, 0)));
    }

    // Which glyph is the mark at `index` of the text: its own, or what the font's rules write for it.
    private static int MarkAt(IFontFace face, ShapedGlyph[] glyphs, int mark, int index)
    {
        int at = Array.FindIndex(glyphs, g => g.Glyph == face.Glyph(mark));
        return at >= 0 ? at : Array.FindIndex(glyphs, g => g.Cluster == index);
    }

    // Whether the font as given puts the mark on the text by its own rules (its own glyphs, the mark moved from where it stands alone).
    private static bool OwnPlace(IFontFace given, string text, string form, int mark)
    {
        if (text.EnumerateRunes().Any(r => given.Glyph(r.Value) <= 0) || given.Outline(given.Glyph(mark)).IsEmpty)
        {
            return false;
        }

        var glyphs = InForm(given, text, form);
        int at = MarkAt(given, glyphs, mark, (form is "medi" or "fina" ? 1 : 0) + text.LastIndexOf(char.ConvertFromUtf32(mark), StringComparison.Ordinal));
        return at < 0 || glyphs[at].XOffset != 0 || glyphs[at].YOffset != 0;
    }

    // What is wrong with where a mark sits on a letter, or null: on the wrong side, in its ink, or beside it.
    private static string? Misplaced(GlyphShape mark, GlyphShape letter, bool below, bool touching, double em)
    {
        Extent m = mark.Bounds, l = letter.Bounds;
        double least = 0.004 * em;
        if (m.CenterX < l.MinX - 0.12 * em || m.CenterX > l.MaxX + 0.12 * em)
        {
            return string.Create(CultureInfo.InvariantCulture, $"the mark is beside the letter: x {m.MinX:F0} to {m.MaxX:F0}, the letter {l.MinX:F0} to {l.MaxX:F0}");
        }

        if (letter.Reach(m.MinX, m.MaxX) is not { } reach)
        {
            return null;
        }

        return touching ? m.MinY >= l.MinY || m.MaxY < l.MinY - least ? "the mark does not hang from the letter's foot" : null
            : below ? m.MaxY > reach.Low - least ? string.Create(CultureInfo.InvariantCulture, $"the mark's top {m.MaxY:F0} is in the letter, whose foot is at {reach.Low:F0}") : null
            : m.MinY < reach.High + least ? string.Create(CultureInfo.InvariantCulture, $"the mark's foot {m.MinY:F0} is in the letter, whose top is at {reach.High:F0}") : null;
    }

    internal static void FontCompletionDonors(Device device)
    {
        CpuOnly(device);
        var plain = SubsetFace();
        var source = FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();
        var heavy = new Faced(source) { Heavier = 35 };
        string[] hidden = ["U+0032", "U+0035", "U+0052", "U+0067", "U+0061"];
        var font = new Faced(plain) { Hidden = CharacterList.Parse(string.Join(',', hidden)).CodePoints.ToHashSet() };
        var made = FontCompleters.Complete(font, new FontCompletionOptions(string.Join(',', hidden)) { Donors = [new FewGlyphs("a"), heavy] });
        Check(made.Count(FontCompletionWay.Taken) == 5 && made.Characters.Single(c => c.CodePoint == 'a').How.Contains("A Few", StringComparison.Ordinal)
              && made.Characters.Single(c => c.CodePoint == '2').How.Contains(source.Family, StringComparison.Ordinal), $"taken from the first donor that has it: {string.Join("; ", made.Characters)}");
        foreach (int c in CharacterList.Parse(string.Join(',', hidden)).CodePoints)
        {
            GlyphShape real = GlyphShape.Of(plain.Outline(plain.Glyph(c))), taken = GlyphShape.Of(made.Face.Outline(made.Face.Glyph(c)));
            double em = plain.Metrics.UnitsPerEm, pen = Middle(taken) / Middle(real);
            Check(Math.Abs(real.Bounds.MaxY - taken.Bounds.MaxY) < 0.035 * em && Math.Abs(real.Bounds.MinY - taken.Bounds.MinY) < 0.05 * em && pen is > 0.75 and < 1.3,
                string.Create(CultureInfo.InvariantCulture, $"{(char)c} taken: y {taken.Bounds.MinY:F0} to {taken.Bounds.MaxY:F0} for {real.Bounds.MinY:F0} to {real.Bounds.MaxY:F0}; pen {pen:F2} of the font's"));
            Check(WindsBack(made.Face.Outline(made.Face.Glyph(c))) is null, $"{(char)c} taken winds back");
        }

        // Each way off: what it would have made comes another way, or is left out with the reason.
        FontCompletionWay Way(string characters, string settings) => FontCompleters.Complete(font, new FontCompletionOptions(characters) { Settings = FontCompletionOptions.Parse(settings), Donors = [heavy] }).Characters[0].Way;
        Check(Way("U+0032", "taken=off") == FontCompletionWay.Drawn && Way("U+0032", "taken=off,drawn=off") == FontCompletionWay.LeftOut && Way("U+0032", "drawn=off") == FontCompletionWay.Taken, "2 taken, drawn and left out");
        Check(Way("U+01CE", "taken=off") is FontCompletionWay.Drawn or FontCompletionWay.Composed && Way("U+0151", "composed=off") is FontCompletionWay.Taken or FontCompletionWay.Drawn, "a composed letter with composing off");
        var left = FontCompleters.Complete(font, new FontCompletionOptions("U+0032,U+4E00") { Settings = FontCompletionOptions.Parse("drawn=off,taken=off") });
        Check(left.Characters.All(c => c.Way == FontCompletionWay.LeftOut && c.Glyph == 0) && left.Characters[0].How.Contains("switched off", StringComparison.Ordinal)
              && left.Characters[1].How.Contains("no way to make it", StringComparison.Ordinal) && ReferenceEquals(left.Face, font), $"left out: {string.Join("; ", left.Characters)}");
        ThrowsNaming<NotSupportedException>(() => FontCompleters.Complete(font, new FontCompletionOptions("U+0032") { Donors = [Restricted(source)] }), "a restricted donor", "The donor font", source.Family);
    }

    private static Faced Restricted(IFontFace face)
    {
        byte[] os2 = face.Table("OS/2").ToArray();
        BinaryPrimitives.WriteUInt16BigEndian(os2.AsSpan(8), 2);
        return new Faced(face) { Tables = new Dictionary<string, byte[]> { ["OS/2"] = os2 } };
    }

    internal static void FontCompletionFinds(Device device)
    {
        CpuOnly(device);
        var plain = SubsetFace();

        // By name: the character map lost, the names kept.
        var spelled = FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();
        var nameless = new Faced(spelled) { Hidden = new HashSet<int> { 0xE9, 'A', '7' }, Tables = new Dictionary<string, byte[]> { ["post"] = spelled.Table("post").ToArray() } };
        var named = FontCompleters.Complete(nameless, new FontCompletionOptions("U+0041,U+00E9,U+0037"));
        Check(named.Characters.All(c => c.Way == FontCompletionWay.Found && c.Glyph == spelled.Glyph(c.CodePoint) && c.How.Contains("named", StringComparison.Ordinal)) && named.Face.GlyphCount == spelled.GlyphCount,
            $"found by name: {string.Join("; ", named.Characters)}");
        var unnamed = FontCompleters.Complete(nameless, new FontCompletionOptions("U+0037") { Settings = FontCompletionOptions.Parse("found=off") });
        Check(unnamed.Characters[0].Way == FontCompletionWay.Drawn, $"finding off: {unnamed.Characters[0]}");

        // A symbol font: its codes at U+F000 and on answer for the characters below U+0100.
        var symbol = new Faced(plain) { Hidden = Enumerable.Range(0x20, 0xE0).ToHashSet(), Tables = new Dictionary<string, byte[]> { ["cmap"] = SymbolMap(plain, 'A', 'Z') } };
        var read = FontCompleters.Complete(symbol, new FontCompletionOptions("U+0041..U+005A,U+0061"));
        Check(read.Characters.Take(26).All(c => c.Way == FontCompletionWay.Found && c.Glyph == plain.Glyph(c.CodePoint)) && read.Characters[26].Way == FontCompletionWay.Drawn,
            $"a symbol font: {string.Join("; ", read.Characters)}");
        Check(FontCompleters.Complete(symbol, new FontCompletionOptions("U+0041") { Settings = FontCompletionOptions.Parse("symbol=off") }).Characters[0].Way == FontCompletionWay.Drawn, "symbol codes off");

        // A face that says nothing and has no table: its glyphs known to the caller, everything else made; written and read back.
        var silent = new FewGlyphs("Hxoil") { Silent = true };
        var completer = FontCompleters.Get(FontCompleters.Matched);
        var made = completer.Complete(new FontCompletionRequest(silent, CharacterList.Parse("ascii,arabic-letters,arabic-marks").CodePoints, completer.Read(PageOptions.None))
        {
            Known = new Dictionary<int, int> { ['H'] = 1, ['x'] = 2, ['o'] = 3, ['i'] = 4, ['l'] = 5 },
        });
        Check(made.Count(FontCompletionWay.Found) == 5 && made.Count(FontCompletionWay.LeftOut) == 0 && made.Face.Glyph('H') == 1, $"a face with no table: {made}");
        var back = FontFormats.Read(Written(made.Face), "a few").Single();
        Check(back.GlyphCount == made.Face.GlyphCount && InForm(back, "\u0628\u064E", "init").Length == 2 && InForm(back, "\u0644\u0627", "isol").Length == 1, "written, its letters join");
        var alone = FontCompleters.Complete(silent, new FontCompletionOptions("latin-digits"));
        Check(alone.Count(FontCompletionWay.Drawn) == 10, $"a face nobody knows a character of: {alone}");
    }

    internal static void FontCompletionEmbedded(Device device)
    {
        CpuOnly(device);
        using var document = DocumentFormats.Open(FontListedPdf(rights: 4).AsMemory(), "listed.pdf");
        var face = document.ReadFonts()[0].MappedFace()!;
        Check(face.Table("cmap").IsEmpty && face.Table("GSUB").IsEmpty && face.Table("post").IsEmpty && face.Glyph('z') == 0, "the subset has no map, names or layout of its own");

        // What it has stays what it was; what it lacks is made; what nobody can make is left out and named.
        var made = FontCompleters.Complete(face, new FontCompletionOptions("U+007A,U+00E9,U+20AC,U+2022,U+0416,U+4E2D"));
        Check(Enumerable.Range(0, face.GlyphCount).All(g => made.Face.Advance(g) == face.Advance(g) && made.Face.Outline(g).Points.Span.SequenceEqual(face.Outline(g).Points.Span)), "its glyphs keep their numbers, outlines and advances");
        Check(Enumerable.Range(0x20, 0x60).Where(c => face.Glyph(c) > 0).All(c => made.Face.Glyph(c) == face.Glyph(c)), "its characters keep their glyphs");
        foreach (var c in made.Characters)
        {
            bool known = c.CodePoint is not (0x416 or 0x4E2D);
            Check(known ? c.Way is not FontCompletionWay.LeftOut && c.Glyph >= face.GlyphCount && !made.Face.Outline(c.Glyph).IsEmpty && made.Face.Advance(c.Glyph) > 0
                : c is { Way: FontCompletionWay.LeftOut, Glyph: 0, How.Length: > 0 } && made.Face.Glyph(c.CodePoint) == 0, $"{c}");
        }

        // How long the few characters a page lacks take: the first time a face is seen, and again.
        foreach (int count in (int[])[1, 10, 100])
        {
            string characters = string.Join(',', "zqxkvj\u00E9\u00E8\u20AC\u2022".Select(c => Code(c)).Concat(Enumerable.Range(0xC0, 0x180 - 0xC0).Where(c => c is not (0xE8 or 0xE9)).Select(Code)).Take(count));
            var options = new FontCompletionOptions(characters);
            double[] first = new double[9], again = new double[9];
            long bytes = 0;
            for (int i = 0; i < first.Length; i++)
            {
                using var another = DocumentFormats.Open(FontListedPdf(rights: 4).AsMemory(), "listed.pdf");
                var fresh = another.ReadFonts()[0].MappedFace()!;
                long at = Stopwatch.GetTimestamp(), held = GC.GetTotalAllocatedBytes();
                Check(FontCompleters.Complete(fresh, options).Count(FontCompletionWay.LeftOut) == 0, $"{count} characters made");
                (first[i], bytes) = (Stopwatch.GetElapsedTime(at).TotalMilliseconds, GC.GetTotalAllocatedBytes() - held);
                at = Stopwatch.GetTimestamp();
                _ = FontCompleters.Complete(fresh, options);
                again[i] = Stopwatch.GetElapsedTime(at).TotalMilliseconds;
            }

            Array.Sort(first);
            Array.Sort(again);
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    a subset of {face.GlyphCount} glyphs completed with {count} characters: {first[4]:F1} ms (median of 9 faces), {again[4]:F1} ms for a face seen before, {bytes / 1e6:F1} MB"));
        }
    }

    internal static void FontCompletionEmbeddedForms(Device device)
    {
        CpuOnly(device);
        var whole = FontFormats.Read(FontData("extension/harmattan.ttf")).Single();
        int Form(int letter, string form) => InForm(whole, char.ConvertFromUtf32(letter), form)[0].Glyph;

        // As a document's own map gives them: for each letter the glyph of whichever form the page shows first, and no rules.
        var embedded = new Recoded(new Faced(whole) { Bare = true, Hidden = Enumerable.Range(0x600, 0x100).Concat(Enumerable.Range(0xFB50, 0x4B0)).ToHashSet() },
            new Dictionary<int, int> { [0x628] = Form(0x628, "init"), [0x62D] = Form(0x62D, "medi"), [0x633] = Form(0x633, "fina"), [0x627] = Form(0x627, "isol") });
        var made = FontCompleters.Complete(embedded, new FontCompletionOptions("U+062A,U+067E,U+062C,U+0634"));
        Check(made.Count(FontCompletionWay.LeftOut) == 0, $"{made}");
        foreach (var c in made.Characters)
        {
            foreach (var g in c.Glyphs)
            {
                // A form joins the letters beside it by ink at that edge, and one that stands free has none there.
                var shape = GlyphShape.Of(made.Face.Outline(g.Glyph));
                double advance = made.Face.Advance(g.Glyph), em = made.Face.Metrics.UnitsPerEm;
                bool left = Reaches(shape, 0.004 * em, em), right = Reaches(shape, advance - 0.004 * em, em);
                Check(left == (g.Form is "init" or "medi") && right == (g.Form is "medi" or "fina"), $"{c.Text} {g.Form} ({c.How}): ink at its left edge {left}, at its right {right}");
            }
        }

        Check(made.Characters.Single(c => c.CodePoint == 0x67E).How.Contains("U+0628", StringComparison.Ordinal), $"the form the subset has is used: {made.Characters.Single(c => c.CodePoint == 0x67E)}");

        // The letter itself, asked for: its glyph is the form it is, and the others are made.
        var beh = FontCompleters.Complete(embedded, new FontCompletionOptions("U+0628"));
        var own = beh.Characters.Single();
        Check(own.Glyphs.Single(g => g.Form == "init") is { Way: FontCompletionWay.Present } init && init.Glyph == embedded.Glyph(0x628) && own.Glyphs.Count(g => g.Glyph >= embedded.GlyphCount) == 3 && beh.Face.Glyph(0x628) == own.Glyphs.Single(g => g.Form == "isol").Glyph
            && InForm(beh.Face, "\u0628", "init")[0].Glyph == embedded.Glyph(0x628), $"{own}: {string.Join(", ", own.Glyphs)}");

        // Whether there is ink at x about the line letters join on.
        static bool Reaches(GlyphShape shape, double x, double em) => shape.Runs(x, down: true).Any(r => r.To > -0.04 * em && r.From < 0.2 * em);
    }

    internal static void FontCompletionOldCodes(Device device)
    {
        CpuOnly(device);
        var hand = FontFormats.Read(FontData("arabic/MCS-HAND.ttf")).First();
        var map = FontMaps.MappedBy(hand)!;
        int own = FontMaps.OwnGlyphs(hand)!.Value;
        int[] drawnIn = [.. Enumerable.Range(0, 0x10000).Where(c => hand.Glyph(c) >= own)];

        // Its glyphs are named after a Latin font's: no letter of that script is found by such a name.
        var made = FontCompleters.Complete(hand, new FontCompletionOptions("U+0041..U+005A,U+0061..U+007A,latin-digits,arabic-letters"));
        Check(made.Characters.Where(c => c.CodePoint < 0x80).All(c => c.Way == FontCompletionWay.Drawn && c.Glyph >= hand.GlyphCount), $"an old hand's Latin letters and digits: {string.Join("; ", made.Characters.Where(c => c.CodePoint < 0x80 && c.Way != FontCompletionWay.Drawn).Take(8))}");

        // Names left over from another font, on glyphs the font writes its signs with: no letter, digit or other sign is found
        // by them, one alone or many. A name is right where the sign is drawn after the letter.
        var latin = FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single();
        IFontFace Renamed(params (char Sign, string Name, int Character)[] names) => new Faced(latin)
        {
            Hidden = names.Select(n => n.Character).ToHashSet(),
            Tables = new Dictionary<string, byte[]> { ["post"] = NamesTable(latin.GlyphCount, names.ToDictionary(n => latin.Glyph(n.Sign), n => n.Name)) },
        };
        (char Sign, string Name, int Character)[] stale = [('!', "greater", '>'), ('\u00AB', "at", '@'), ('\u00BB', "A", 'A'), ('\u00D7', "C", 'C'), ('(', "E", 'E'), ('+', "H", 'H'), ('=', "Z", 'Z'), ('[', "x", 'x'), (')', "seven", '7')];
        foreach (var some in new[] { stale, stale[4..5], stale[8..] })
        {
            var misnamed = FontCompleters.Complete(Renamed(some), new FontCompletionOptions(string.Join(',', some.Select(s => $"U+{s.Character:X4}"))));
            Check(misnamed.Characters.Count == some.Length && misnamed.Characters.All(c => c.Way is FontCompletionWay.Drawn or FontCompletionWay.Composed), $"names left over from another font: {string.Join("; ", misnamed.Characters)}");
        }

        var tall = FontCompleters.Complete(Renamed(stale), new FontCompletionOptions("U+0048"));
        Extent capital = GlyphShape.Of(tall.Face.Outline(tall.Face.Glyph('H'))).Bounds, real = GlyphShape.Of(latin.Outline(latin.Glyph('H'))).Bounds;
        Check(Math.Abs(capital.MaxY - real.MaxY) <= 0.03 * latin.Metrics.UnitsPerEm, $"a capital stands as high as the font's others, not as its signs: {capital.MaxY} of {real.MaxY}");
        var delta = FontCompleters.Complete(Renamed(('\u2206', "uni0394", 0x394)), new FontCompletionOptions("U+0394"));
        Check(delta.Characters[0] is { Way: FontCompletionWay.Found } && delta.Characters[0].Glyph == latin.Glyph(0x2206), $"an operator drawn after a letter: {delta.Characters[0]}");

        // What the font map drew in is made again when it is asked for, said so, and stays otherwise and where every way is off.
        Check(made.Characters.Single(c => c.CodePoint == '5').How.Contains("the font map drew in", StringComparison.Ordinal), $"a digit the map drew: {made.Characters.Single(c => c.CodePoint == '5')}");
        var other = FontCompleters.Complete(hand, new FontCompletionOptions("arrows"));
        Check(drawnIn.Length > 10 && Array.TrueForAll(drawnIn, c => other.Face.Glyph(c) == hand.Glyph(c)), "what the map drew in stays when it is not asked for");
        var off = FontCompleters.Complete(hand, new FontCompletionOptions("latin-digits") { Settings = FontCompletionOptions.Parse("composed=off,taken=off,drawn=off") });
        Check(off.Characters.All(c => c.Way == FontCompletionWay.Found && c.Glyph == hand.Glyph(c.CodePoint)), $"every way off: {string.Join("; ", off.Characters)}");

        // The same font with its glyphs at the codes of Latin letters as well: those codes show other letters, and say so.
        var coded = new Recoded(FontFormats.ReadFaces(File.ReadAllBytes(FontData("arabic/MCS-HAND.ttf")), "MCS-HAND")[0], Enumerable.Range('a', 26).ToDictionary(c => c, c => hand.Glyph(0x628 + (c - 'a') % 20)));
        var old = FontMaps.Apply(coded, map);
        var read = FontCompleters.Complete(old, new FontCompletionOptions("U+0061..U+006D"));
        Check(old.Glyph('a') == hand.Glyph(0x628) && read.Characters.All(c => c.Way == FontCompletionWay.Drawn && c.How.Contains("own code", StringComparison.Ordinal) && read.Face.Glyph(c.CodePoint) == c.Glyph && c.Glyph >= old.GlyphCount)
            && Enumerable.Range('n', 13).All(c => read.Face.Glyph(c) == old.Glyph(c)), $"codes that hold other letters: {string.Join("; ", read.Characters.Take(4))}");
        Check(FontCompleters.Complete(old, new FontCompletionOptions("U+0061") { Settings = FontCompletionOptions.Parse("composed=off,taken=off,drawn=off") }).Characters[0] is { Way: FontCompletionWay.LeftOut, How: var why }
            && why.Contains("U+0628", StringComparison.Ordinal), "left out, it says what its code shows");
    }

    // A names table (format 2.0) that names these glyphs and no others.
    private static byte[] NamesTable(int glyphs, Dictionary<int, string> names)
    {
        var bytes = new byte[34 + 2 * glyphs + names.Values.Sum(n => 1 + n.Length)];
        BinaryPrimitives.WriteInt32BigEndian(bytes, 0x00020000);
        BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(32), (ushort)glyphs);
        int at = 34 + 2 * glyphs, index = 258;
        foreach (var (glyph, name) in names)
        {
            BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(34 + 2 * glyph), (ushort)index++);
            bytes[at] = (byte)name.Length;
            at += 1 + Encoding.ASCII.GetBytes(name, bytes.AsSpan(at + 1));
        }

        return bytes;
    }

    // A face with more characters than its own.
    private sealed class Recoded(IFontFace face, Dictionary<int, int> codes) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => codes.TryGetValue(codePoint, out int glyph) ? glyph : face.Glyph(codePoint);

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
    }

    // A symbol font's character map (platform 3, encoding 0, format 4): the characters from first to last at U+F000 and on.
    private static byte[] SymbolMap(IFontFace face, char first, char last)
    {
        int count = last - first + 1, length = 16 + 8 * 2 + 2 * count;
        var bytes = new byte[12 + length];
        void Word(int at, int value) => BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(at), (ushort)value);
        Word(2, 1);
        Word(4, 3);
        Word(6, 0);
        BinaryPrimitives.WriteInt32BigEndian(bytes.AsSpan(8), 12);
        int[] head = [4, length, 0, 4, 4, 1, 0, 0xF000 + last, 0xFFFF, 0, 0xF000 + first, 0xFFFF, 0, 1, 4, 0];
        for (int i = 0; i < head.Length; i++)
        {
            Word(12 + 2 * i, head[i]);
        }

        for (int i = 0; i < count; i++)
        {
            Word(12 + 32 + 2 * i, face.Glyph(first + i));
        }

        return bytes;
    }

    internal static void FontCompletionRefuses(Device device)
    {
        CpuOnly(device);
        var restricted = Restricted(SubsetFace());
        ThrowsNaming<NotSupportedException>(() => FontCompleters.Complete(restricted, new FontCompletionOptions("arrows")), "a restricted font", "may not be changed", "fsType", "rights=on");
        Check(FontCompleters.Complete(restricted, new FontCompletionOptions("arrows") { Settings = FontCompletionOptions.Parse("rights=on") }).Count(FontCompletionWay.LeftOut) == 0, "with the right it is completed");

        string file = Path.Combine(Path.GetTempPath(), $"idrak-glyphs-{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(file, """{ "glyphs": { "U+E123": { "g": "caps", "w": 400, "d": ["M 0 0 L 400 700"] } } }""");
            var own = FontCompleters.Complete(SubsetFace(), new FontCompletionOptions("U+E123,U+2192") { Settings = PageOptionsOf((MatchedFontCompleter.DataKey, file)) });
            Check(own.Characters.All(c => c.Way == FontCompletionWay.Drawn), $"glyph data of one's own over the library's: {string.Join("; ", own.Characters)}");
            foreach (string bad in (string[])["{", """{ "glyphs": { "U+E123": { "g": "no-such-grid", "d": ["M 0 0 L 1 1"] } } }""", """{ "letters": 3 }""", """{ "glyphs": { "U+E123": { "g": "caps", "d": ["Q 1 2"] } } }"""])
            {
                File.WriteAllText(file, bad);
                ThrowsNaming<ArgumentException>(() => FontCompleters.Get(FontCompleters.Matched).Read(PageOptionsOf((MatchedFontCompleter.DataKey, file))), $"bad data: {bad}", "data", Path.GetFileName(file));
            }
        }
        finally
        {
            File.Delete(file);
        }
    }

    internal static void MadeFontCompleted(Device device)
    {
        CpuOnly(device);
        var found = LatinMade.Value.Found;
        var maker = FontMakers.Get(FontMakers.Traced);
        var made = maker.Make(new FontMakerRequest(found, "A Completed Hand", maker.Read(PageOptionsOf((TracedFontMaker.CompleteKey, "latin-digits:U+00E9:latin-marks")))));
        Check(LatinMade.Value.Made.Completion is null && made.Completion is { } completion && completion.Count(FontCompletionWay.LeftOut) == 0 && ReferenceEquals(completion.Face, made.Face)
              && completion.Characters.Count == 10 + 1 + CharacterSets.Get("latin-marks").CodePoints.Count && completion.Characters.Single(c => c.CodePoint == 0xE9).Way is FontCompletionWay.Composed or FontCompletionWay.Drawn,
            $"a made hand completed: {made.Completion}");
        for (int g = 0; g < LatinMade.Value.Made.Glyphs.Count; g++)
        {
            Check(made.Glyphs[g].Glyph == LatinMade.Value.Made.Glyphs[g].Glyph, "the written glyphs keep their places");
        }

        ThrowsNaming<Exception>(() => maker.Make(new FontMakerRequest(found, "A Hand", maker.Read(PageOptionsOf((TracedFontMaker.CompleteKey, "no-such-set"))))), "a set nobody registered", "no-such-set");
    }

    internal static void FontProofDrawn(Device device)
    {
        CpuOnly(device);
        var made = FontCompleters.Complete(SubsetFace(), new FontCompletionOptions("U+0041,U+0151,U+0307,U+2708..U+270B,arrows"));
        var one = FontProof.Draw(made, new FontProofOptions { GlyphSize = 40, Columns = 10, Text = ["A \u2192 B"], TextSizes = [30], Threads = 1 });
        var many = FontProof.Draw(made, new FontProofOptions { GlyphSize = 40, Columns = 10, Text = ["A \u2192 B"], TextSizes = [30] });
        Check(one.Width == many.Width && one.Height == many.Height && one.Pixels.AsSpan().SequenceEqual(many.Pixels), "the sheet is the same on any number of threads");
        var bare = FontProof.Draw(made, new FontProofOptions { GlyphSize = 40, Columns = 10, Text = [], Own = false });
        Check(bare.Height < one.Height && one.Channels == 3, $"without the text and the font's own characters it is smaller: {bare.Height} and {one.Height}");
        ThrowsNaming<ArgumentOutOfRangeException>(() => FontProof.Draw(made, new FontProofOptions { GlyphSize = 2 }), "a size no sheet has", "GlyphSize");
        ThrowsNaming<ArgumentOutOfRangeException>(() => FontProof.Draw(made, new FontProofOptions { Columns = 0 }), "no columns", "Columns");
    }
}
