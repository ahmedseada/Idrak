// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "look": how a page looks as a scan, one row a page: how it is turned, how sharp, grainy and dark it is, the colour and light
/// of its paper, and the marks on it. Each column is an effect the scan steps draw (<see cref="ScanProfiles"/>), named as its
/// image transform and in the unit of its setting, so that what was measured is what draws it (<see cref="Set"/>). Told from
/// the pixels alone. A page drawn by software, or whose writing is painted over a picture, was never scanned: it has no row.
/// <para>0 says that the effect was looked for and is not there; what the page is too bare, too dark or too small to tell is
/// unknown, and why; the effects no pixel tells for sure are unknown on every page, together in one column
/// (<see cref="Others"/>).</para>
/// </summary>
internal sealed class ScanLookMeasure : IPageMeasure
{
    /// <summary>The columns' names: an effect's is its transform's.</summary>
    public const string Colours = "colours", Rotate = "rotate", Perspective = "perspective", Blur = "blur", Noise = "noise", Jpeg = "jpeg", Fade = "fade", Uneven = "uneven", GlyphInk = "glyph-ink", Dropout = "dropout",
        Stroke = "stroke", PaperRed = "paper-red", PaperGreen = "paper-green", PaperBlue = "paper-blue", Light = "light", Vignette = "vignette", Shadow = "shadow", Streak = "streak", Speckle = "speckle",
        SpeckSize = "speck-size", Fold = "fold", Wrinkle = "wrinkle", Bleed = "bleed", Highlight = "highlight", Holes = "holes", Cutoff = "cutoff", Tear = "tear", Fill = "fill", Misregister = "misregister", Others = "others";

    /// <summary>The words of <see cref="Colours"/>.</summary>
    public const string BlackAndWhite = "black-white", Grey = "grey", Colour = "colour";

    private const string Blurred = "its letters are too blurred for their strokes to tell", FewStrokes = "too few plain strokes to tell", ThinStrokes = "the strokes are too thin to tell", LittleBlank = "too little blank paper to tell", PalePrint = "something pale is printed on its paper", FewLines = "too little text to tell";

    // What a scan step draws and no pixel tells for sure. A lower resolution and motion are measured as the blur they are, a
    // curled edge as a shadow and a cut edge. Untold too: water, foxing, blots, fingerprints, heavier or lighter strokes, letters
    // off their line, staples, clips, a dog-ear, pieces and holes torn out of the page, a desk, copies of copies, carbon, low
    // toner, banding, a ghost, moire, patterned paper.
    private const string NotTold = "not told from pixels: tape, pen marks, stains, smudges, scratches, burns, glare, lost dots and letters and the like";

    // The settings: what each is unless given, and its range.
    private enum Key
    {
        Turn,
        Paper,
        Painted,
        Strokes,
        Blank,
        Colour,
        Coloured,
        Speck,
        Line,
        Crease,
        Faint,
        Print,
        Tinted,
    }

    private static readonly (string Name, double Default, double Least, double Most)[] Known =
    [
        ("turn", 10, 0.5, 44), ("paper", 0.25, 0, 1), ("painted", 0.5, 0, 1000), ("strokes", 20, 1, 100000), ("blank", 0.03, 0, 1), ("colour", 40, 1, 255), ("coloured", 0.0005, 0, 1),
        ("speck", 14, 1, 255), ("line", 0.012, 0.001, 1), ("crease", 0.04, 0.001, 1), ("faint", 0.02, 0.001, 1), ("print", 0.006, 0, 1), ("tinted", 75, 0, 255),
    ];

    // The least each effect is said to be there at: weaker, it is 0.
    private static readonly (string Column, double Least)[] Floors =
    [
        (Rotate, 0.05), (Perspective, 0.025), (Blur, 0.3), (Noise, 0.5), (Fade, 0.04), (Uneven, 0.2), (GlyphInk, 0.25), (Dropout, 0.03), (Light, 0.03), (Vignette, 0.05), (Shadow, 0.01), (Speckle, 3), (Wrinkle, 0.3),
        (Bleed, 0.05), (Cutoff, 0.004), (Tear, 0.004), (Misregister, 0.5),
    ];

    public string Name => PageMeasures.Look;

    public string Summary => "how a scanned page looks: its turn, blur, grain, ink, paper, light, dust, streaks, folds and other marks, each as the scan step that draws it";

    public string Of => "pages";

    public PageMeasureReads Reads => PageMeasureReads.Images;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys([.. Known.Select(k => k.Name), .. Floors.Select(f => "least-" + f.Column)]);

    public IReadOnlyList<string> Sets { get; } =
    [
        "a grey page", .. new[] { "tint", Fade, Dropout, GlyphInk, Bleed, Highlight, Wrinkle, Fold, Holes, Tear, Cutoff, Shadow, Light, Vignette, Streak, Speckle, Perspective, Rotate, Misregister, Blur, Noise, "binarize", Jpeg }.Select(s => "--scan " + s),
    ];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Colours, "what its pixels are: colour, grey, or black-white alone (which has no grain, blur, light or shade)", splits: true),
        MeasuredColumn.Number(Rotate, "degrees", 0.1, "how its lines are turned, counterclockwise") with { Tolerance = 0.2 },
        MeasuredColumn.Number(Perspective, "share", 0.005, "how far its corners are moved, a share of its size, told from lines that are not turned alike") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Blur, "pixels", 0.1, "how blurred its letters' edges are (a normal blur's sigma)") with { Tolerance = 0.3 },
        MeasuredColumn.Number(Noise, "levels", 0.5, "the grain on its paper, before the JPEG (a normal noise's sigma in grey levels)") with { Tolerance = 1.5 },
        MeasuredColumn.Number(Jpeg, "quality", 1, "the quality of the JPEG its pixels come from; nothing where they hold no trace of one") with { Tolerance = 5 },
        MeasuredColumn.Number(Fade, "", 0.02, "how far its ink is from black toward the paper") with { Tolerance = 0.06 },
        MeasuredColumn.Number(Uneven, "", 0.05, "how unevenly it is faded over the page; nothing where it is not faded") with { Tolerance = 0.25 },
        MeasuredColumn.Number(GlyphInk, "", 0.05, "how unlike in darkness letters beside each other are") with { Tolerance = 0.15 },
        MeasuredColumn.Number(Dropout, "share", 0.01, "worn ink: the share of it broken or lightened in patches") with { Tolerance = 0.06 },
        MeasuredColumn.Number(Stroke, "letters", 0.01, "how wide its letters' upright strokes are, in letters' heights: the weight of the face and of the print together") with { Tolerance = 0.03 },
        MeasuredColumn.Number(PaperRed, "levels", 1, "the paper's red, 0 to 255, where the light is full") with { Tolerance = 6 },
        MeasuredColumn.Number(PaperGreen, "levels", 1, "its green") with { Tolerance = 6 },
        MeasuredColumn.Number(PaperBlue, "levels", 1, "its blue") with { Tolerance = 6 },
        MeasuredColumn.Number(Light, "", 0.02, "how uneven the light on it is") with { Tolerance = 0.06 },
        MeasuredColumn.Number(Vignette, "", 0.02, "how much darker its corners are than its middle") with { Tolerance = 0.06 },
        MeasuredColumn.Number(Shadow, "share", 0.01, "how far a shadow along an edge reaches in, a share of the page") with { Tolerance = 0.03 },
        MeasuredColumn.Number(Streak, "lines", 1, "streaks down the page") with { Tolerance = 1 },
        MeasuredColumn.Number(Speckle, "a megapixel", 5, "specks of dust on its paper") with { Tolerance = 20 },
        MeasuredColumn.Number(SpeckSize, "pixels", 0.1, "how large the largest specks are across half; nothing without specks") with { Tolerance = 0.5 },
        MeasuredColumn.Number(Fold, "creases", 1, "folds from edge to edge") with { Tolerance = 0.5 },
        MeasuredColumn.Number(Wrinkle, "", 0.05, "how crumpled the paper is") with { Tolerance = 0.2 },
        MeasuredColumn.Number(Bleed, "", 0.02, "how strongly ink shows through from the back") with { Tolerance = 0.06 },
        MeasuredColumn.Number(Highlight, "bands", 1, "bands of a see-through marker") with { Tolerance = 1 },
        MeasuredColumn.Number(Holes, "holes", 1, "punch holes in a side margin") with { Tolerance = 0.5 },
        MeasuredColumn.Number(Cutoff, "share", 0.002, "how deep a straight band past the paper's edge is, a share of the shorter side") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Tear, "share", 0.002, "how deep a ragged edge is, a share of the shorter side") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Fill, "levels", 5, "the grey level of what lies past a cut or ragged edge; nothing where there is none") with { Tolerance = 30 },
        MeasuredColumn.Number(Misregister, "pixels", 0.25, "how far its red and blue are shifted") with { Tolerance = 0.5 },
        MeasuredColumn.Word(Others, "the effects that no pixel tells for sure"),
    ];

    private sealed class Settings(IReadOnlyDictionary<string, string> options) : PageMeasureSettings(options)
    {
        public double[] Values { get; } = [.. Known.Select(k => k.Default)];

        public double[] Least { get; } = [.. Floors.Select(f => f.Least)];

        public double this[Key key] => Values[(int)key];

        // A value as it is said: 0 under the least of its column.
        public double Said(string column, double value)
        {
            int at = Array.FindIndex(Floors, f => f.Column == column);
            return Math.Abs(value) < Least[at] ? 0 : value;
        }
    }

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var settings = new Settings(options);
        foreach (var (key, value) in options)
        {
            string what = $"The page measure {Name}'s {key}";
            int known = Array.FindIndex(Known, k => k.Name.Equals(key, StringComparison.OrdinalIgnoreCase));
            int floor = key.StartsWith("least-", StringComparison.OrdinalIgnoreCase) ? Array.FindIndex(Floors, f => f.Column.Equals(key[6..], StringComparison.OrdinalIgnoreCase)) : -1;
            if (known >= 0)
            {
                settings.Values[known] = PageOptions.Number(what, value, (float)Known[known].Least, (float)Known[known].Most);
            }
            else if (floor >= 0)
            {
                settings.Least[floor] = PageOptions.Number(what, value, 0, 1e6f);
            }
            else
            {
                throw new ArgumentException($"The page measure {Name} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
            }
        }

        return settings;
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        if (page.Source is MeasuredPageSource.Drawn or MeasuredPageSource.Blank || !page.HasPixels)
        {
            return;
        }

        var said = settings as Settings ?? (Settings)Read(settings.Options);
        if (page.Pixels.Width < 64 || page.Pixels.Height < 64)
        {
            rows.Unknown("the image is too small to tell its look");
            return;
        }

        var ink = LookInk.Of(page);
        if (IsPainted(page, ink, said[Key.Painted]))
        {
            return;
        }

        var paper = LookPaper.Find(page.Grey.Span, ink);

        if (paper.Missing > 0.05)
        {
            rows.Unknown("a part of its image is missing");
            return;
        }

        byte[][] planes = LookColour.Planes(page.Pixels);
        var (red, green, blue) = LookColour.Paper(planes, ink.Width, paper);
        double most = Math.Max(red, Math.Max(green, blue)), apart = most - Math.Min(red, Math.Min(green, blue));
        if (paper.Share < said[Key.Paper] || paper.Middle < 96 || apart > said[Key.Tinted])
        {
            rows.Unknown("too little light paper shows: a picture, a cover, a dark or a coloured page");
            return;
        }

        var look = new Look(page, planes, (red, green, blue), ink, paper, said);
        var values = new MeasuredValue[Columns.Count];
        for (int c = 0; c < values.Length; c++)
        {
            values[c] = look.Value(Columns[c].Name);
        }

        rows.Add(1, values);
    }

    // Whether the page's writing is painted over its picture and not in it: at least this share as many painted characters
    // that show as the page has letters and marks in all.
    private static bool IsPainted(MeasuredPage page, LookInk ink, double share)
    {
        if (page.Source != MeasuredPageSource.Mixed || page.Content is not { } content)
        {
            return false;
        }

        long painted = 0;
        foreach (var run in content.Runs)
        {
            if (run.Order < page.PaintedFrom || !DocumentPagePixels.IsPainted(run, content) || !page.Shows(run.Box, run.Order))
            {
                continue;
            }

            foreach (char c in run.Text)
            {
                painted += char.IsWhiteSpace(c) || char.IsControl(c) ? 0 : 1;
            }
        }

        if (painted == 0)
        {
            return false;
        }

        long letters = 0;
        for (int i = 0; i < ink.Parts.Parts.Length; i++)
        {
            letters += ink.Parts.IsText(i) && 4 * ink.Parts.Parts[i].Height >= ink.Parts.LetterHeight ? 1 : 0;
        }

        return painted >= share * letters;
    }

    // Everything told of one page.
    private sealed class Look
    {
        private readonly Dictionary<string, MeasuredValue> _values = new(StringComparer.Ordinal);

        public Look(MeasuredPage page, byte[][] planes, (double Red, double Green, double Blue) colour, LookInk ink, LookPaper paper, Settings said)
        {
            var grey = page.Grey.Span;
            int width = ink.Width, height = ink.Height;
            double megapixels = (double)width * height / 1e6;
            var kind = LookColour.Of(planes, grey, width, height, (int)said[Key.Colour], said[Key.Coloured]);
            bool tones = kind != LookColour.Kind.BlackAndWhite;
            _values[Colours] = tones ? kind == LookColour.Kind.Colour ? Colour : Grey : BlackAndWhite;
            _values[Others] = MeasuredValue.Unknown(NotTold);

            // How the lines are turned, and whether alike from top to bottom.
            var turn = LookTurn.Find(ink, said[Key.Turn]);
            bool turned = turn.Sharp >= 4 && Math.Abs(turn.Degrees) < said[Key.Turn] - 0.1;
            double degrees = turned ? Math.Round(said.Said(Rotate, turn.Degrees), 2) : 0;
            _values[Rotate] = turned ? degrees : MeasuredValue.Unknown(FewLines);
            double apart = Math.Abs(turn.Apart) * Math.PI / 180 * width / height;
            _values[Perspective] = turned && !double.IsNaN(apart) ? Math.Round(said.Said(Perspective, Math.Min(0.25, apart / Expected)), 3) : MeasuredValue.Unknown(FewLines);

            // The letters' strokes.
            var strokes = LookStrokes.Find(grey, ink, paper);
            var (sideways, along) = kind == LookColour.Kind.Colour ? LookColour.Apart(planes, width, height, strokes, (int)said[Key.Strokes] / 2) : (0, 0);
            double shifted = double.IsNaN(sideways) && double.IsNaN(along) ? double.NaN : Math.Sqrt((double.IsNaN(sideways) ? 0 : sideways * sideways) + (double.IsNaN(along) ? 0 : along * along));

            // What else spreads the strokes' edges: a turned page's pixels, taken from between two, and colours that lie apart.
            double spread = (degrees != 0 ? 1 / 6.0 : 0) + (double.IsNaN(sideways) ? 0 : 0.095 * sideways * sideways);
            Strokes(strokes, planes, ink, turned, spread, tones, said);

            // The JPEG and the grain.
            var table = new float[64];
            int quality = tones && Stored(page) is { Length: > 0 } file ? LookGrain.Stored(file.Span, table) : 0;
            bool own = quality > 0 && page.Stored is not null;                    // its blocks are the page's own, not scaled
            if (tones && quality == 0 && (quality = LookGrain.Quality(grey, planes, width, height, paper)) > 0)
            {
                LookGrain.Table(quality, table);
                own = true;
            }

            _values[Jpeg] = quality > 0 ? quality : MeasuredValue.None;
            double noise = tones ? LookGrain.Noise(grey, width, paper, own ? table : []) : 0;
            _values[Noise] = !tones ? MeasuredValue.None : double.IsNaN(noise) ? MeasuredValue.Unknown(LittleBlank) : Math.Round(said.Said(Noise, Math.Min(100, noise)), 2);

            // The paper, the light on it and what lies past its edges.
            var light = LookLight.Find(grey, ink, paper);
            bool lit = !double.IsNaN(light.Uneven);
            MeasuredValue Level(double level) => tones ? Math.Round(Math.Min(255, level * (lit ? light.Full : 1))) : MeasuredValue.None;
            (_values[PaperRed], _values[PaperGreen], _values[PaperBlue]) = (Level(colour.Red), Level(colour.Green), Level(colour.Blue));
            MeasuredValue Lit(string column, double value, int digits) => !tones ? MeasuredValue.None : lit ? Math.Round(said.Said(column, value), digits) : MeasuredValue.Unknown(LittleBlank);
            _values[Light] = Lit(Light, light.Uneven, 3);
            _values[Vignette] = Lit(Vignette, light.Vignette, 3);
            _values[Shadow] = tones ? Math.Round(said.Said(Shadow, light.Shadow.Wide), 3) : MeasuredValue.None;
            Edges(light, ink, said);

            // The marks: lines across the paper first, then dust and what shows through beside them.
            bool blank = paper.Blanks * (double)paper.Side * paper.Side / 1e6 >= said[Key.Blank] * megapixels;
            var streaks = tones ? LookMarks.Lines(grey, width, height, paper, down: true, sloped: false, said[Key.Line]) : [];
            var across = tones ? Folds(LookMarks.Lines(grey, width, height, paper, down: false, sloped: true, said[Key.Crease]), height) : [];
            var down = tones ? Folds(LookMarks.Lines(grey, width, height, paper, down: true, sloped: true, said[Key.Crease]), width).FindAll(l => Math.Abs(l.Slope) > 0.0015 || l.Dark > 0.11) : [];
            streaks.RemoveAll(s => down.Exists(d => Math.Abs(d.At - s.At) < 4 + Math.Abs(d.Slope) * height / 2) || s.At < 0.004 * width || s.At > 0.996 * width);

            // Some of the streaks that are drawn are lighter than the paper: on a white one they are not seen.
            double drawn = paper.Middle >= 250 ? streaks.Count / 0.75 : streaks.Count;
            _values[Streak] = !tones ? MeasuredValue.None : blank ? Math.Round(Math.Min(20, drawn)) : MeasuredValue.Unknown(LittleBlank);
            _values[Fold] = !tones ? MeasuredValue.None : blank ? Math.Min(6, across.Count + down.Count) : MeasuredValue.Unknown(LittleBlank);
            double shade = light.Shadow.Wide, aside = 0.04 * height;             // a fold's shade reaches so far
            bool InShade(int x, int y) => shade > 0 && (x < shade * width || x > (1 - shade) * width || y < shade * height || y > (1 - shade) * height);
            bool Crossed(int x, int y, double near) => across.Exists(l => Math.Abs(l.At + l.Slope * (x - width / 2.0) - y) < near) || down.Exists(l => Math.Abs(l.At + l.Slope * (y - height / 2.0) - x) < near);
            bool Folded(int x, int y) => Crossed(x, y, 3 * paper.Side) || InShade(x, y);
            double ripple = lit ? light.Ripple(Folded, firm: false) : double.NaN, bare = lit ? light.Ripple(Folded, firm: true) : double.NaN;
            _values[Wrinkle] = !tones ? MeasuredValue.None : double.IsNaN(ripple) ? MeasuredValue.Unknown(LittleBlank) : Math.Round(said.Said(Wrinkle, Crumpled(ripple, light, paper, own ? table[0] : 0)), 2);
            bool AtEdge(int x, int y) => Math.Min(Math.Min(x, width - x), Math.Min(y, height - y)) < 0.03 * Math.Min(width, height);
            bool Marked(int x, int y) => InShade(x, y) || AtEdge(x, y) || streaks.Exists(l => Math.Abs(l.At - x - 2) < 7) || Crossed(x, y, aside);

            bool print = paper.HasPalePrint(said[Key.Print], (x, y) => streaks.Exists(l => Math.Abs(l.At - x) < 1.5 * paper.Side) || Crossed(x, y, 1.5 * paper.Side));
            using var dust = LookDust.Find(grey, ink, paper, (float)said[Key.Speck], LookPaper.SpeckSide(ink) + 3, (x, y) => streaks.Exists(l => Math.Abs(l.At - x) < 5) || Crossed(x, y, 5), print);
            Dust(dust, megapixels, said);
            int holes = LookMarks.Holes(ink);                                     // one alone is as likely a full stop or a ring
            _values[Holes] = holes > 1 ? Math.Min(4, holes) : dust.Rings < 2 ? 0 : print ? MeasuredValue.Unknown(PalePrint) : Math.Min(4, dust.Rings);
            Through(grey, planes, ink, paper, dust, Marked, blank && tones, print, bare < Bared * ripple, said);

            // The colours apart, and the marker's bands.
            _values[Misregister] = double.IsNaN(shifted) ? MeasuredValue.Unknown(FewStrokes) : Math.Round(said.Said(Misregister, Math.Min(4, shifted / 2 / 0.75)), 2);
            _values[Highlight] = shifted > 1.5 ? MeasuredValue.Unknown("the colours of its ink lie too far apart to tell") : (double)Math.Min(20, LookColour.Highlights(planes, width, height, ink, colour));
        }

        // How far apart the head's and the foot's lines are turned, in shares of the shift, on the mean: each corner is drawn
        // anywhere up to it.
        private const double Expected = 0.75;

        public MeasuredValue Value(string column) => _values[column];

        // The page's image as a JPEG file, where it is stored as one: the page's own, or the largest of those it is made of.
        private static ReadOnlyMemory<byte> Stored(MeasuredPage page)
        {
            if (page.Stored is { } stored)
            {
                return stored.Encoding == DocumentImage.Jpeg ? stored.Bytes() : default;
            }

            var largest = page.Content?.Images.Where(i => i.Encoding == DocumentImage.Jpeg).MaxBy(i => (double)i.Box.Width * i.Box.Height);
            try
            {
                return largest is null ? default : largest.Bytes();
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException)
            {
                return default;
            }
        }

        private static double Middle(List<double> values)
        {
            values.Sort();
            return values.Count == 0 ? double.NaN : values[values.Count / 2];
        }

        // Blur, fading, wear and the strokes' width, from the cuts across them.
        private void Strokes(LookStrokes strokes, byte[][] planes, LookInk ink, bool lined, double other, bool tones, Settings said)
        {
            int least = (int)said[Key.Strokes], letter = ink.Parts.LetterHeight;
            var upright = strokes.Cuts.FindAll(c => c.Upright);
            var read = upright.Count >= least ? upright : strokes.Cuts;
            double wide = Middle([.. read.Select(c => (double)c.Width)]);
            bool enough = read.Count >= least && letter > 0, thin = wide < 1.75;
            _values[Stroke] = enough ? Math.Round(wide / letter, 3) : MeasuredValue.Unknown(FewStrokes);

            double blur = Middle([.. read.Select(c => (double)c.Blur)]) - other;
            blur = Math.Sqrt(Math.Max(0, blur));
            blur *= wide < 3 * blur ? 1 + 0.055 * blur : 1;                      // letters blurred into one another look less blurred
            _values[Blur] = !tones ? MeasuredValue.None : enough ? Math.Round(said.Said(Blur, blur), 2) : MeasuredValue.Unknown(FewStrokes);

            // The ink's darkness from strokes wider than their blur: a narrower one is never as dark as its ink. Very thin ones
            // (a pixel or so) are as dark as their ink only where they fall on a whole pixel: there the darkest fifth says it.
            double spread = Math.Sqrt(Math.Max(0, Middle([.. read.Select(c => (double)c.Blur)])) + 1 / 12.0);
            double times = spread > Soft ? FullSoft : Full;
            var full = strokes.Cuts.FindAll(c => c.Width >= times * Math.Sqrt(Math.Max(0, c.Blur) + 1 / 12.0) && !IsColoured(planes, ink.Width, c));
            bool black = full.Count >= 0.5 * strokes.Cuts.Count(c => c.Width >= times * Math.Sqrt(Math.Max(0, c.Blur) + 1 / 12.0)), solid = black && full.Count >= least && full.Count >= 0.25 * strokes.Cuts.Count && wide >= times * spread;
            var beside = Beside(full, letter);
            string why = !enough ? FewStrokes : thin ? ThinStrokes : black ? Blurred : "its ink is coloured";
            double unlike = beside.Count >= least && !thin && solid && lined ? said.Said(GlyphInk, Math.Min(1, 2.8 * Middle(beside))) : double.NaN;
            _values[GlyphInk] = !tones ? MeasuredValue.None : double.IsNaN(unlike) ? MeasuredValue.Unknown(beside.Count < least ? FewStrokes : lined ? why : FewLines) : Math.Round(unlike, 2);

            var (fade, uneven) = !solid ? (double.NaN, double.NaN) : unlike > 0 || thin ? (1 - Share(full, thin ? 0.8 : 0.92), double.NaN) : Faded(full, ink);
            fade = said.Said(Fade, fade);
            _values[Fade] = !tones ? MeasuredValue.None : double.IsNaN(fade) ? MeasuredValue.Unknown(why) : Math.Round(Math.Clamp(fade, 0, 0.95), 3);
            _values[Uneven] = !tones || fade < 0.1 ? MeasuredValue.None : double.IsPositiveInfinity(uneven) ? MeasuredValue.Unknown("inks of unlike darkness stand side by side") : double.IsNaN(uneven) ? MeasuredValue.Unknown(unlike > 0 ? "its letters are unlike in darkness one by one" : solid && !thin ? FewStrokes : why) : Math.Round(said.Said(Uneven, uneven), 2);

            // Patches over a share D of the ink leave about this much of the strokes light (measured on drawn pages).
            // A blur fills such a patch from its sides.
            double worn = strokes.Worn, filled = 1 + 1.5 * _values[Blur].Or(0);
            _values[Dropout] = strokes.Strokes < 2 * least ? MeasuredValue.Unknown(FewStrokes) : !lined ? MeasuredValue.Unknown(FewLines) : thin || (tones && wide < FullSoft * spread) ? MeasuredValue.Unknown(thin ? ThinStrokes : Blurred)
                : Math.Round(said.Said(Dropout, worn < 0.012 ? 0 : Math.Min(0.6, filled * (2.2 * worn + 30 * worn * worn))), 3);
        }

        // A coloured ink is not black that faded.
        private static bool IsColoured(byte[][] planes, int width, in LookStrokes.Cut cut)
        {
            const int Neutral = 36;
            if (planes.Length < 3)
            {
                return false;
            }

            int at = cut.Upright ? (cut.Y + 2) * width + cut.X : cut.Y * width + cut.X + 2;
            return LookColour.Apart(planes[0][at], planes[1][at], planes[2][at]) > Neutral;
        }

        // A stroke this many times as wide as its blur shows its ink's own darkness; from this blur on (pixels) the letters' own
        // strokes run together, and it must be wider.
        private const double Full = 2.6, FullSoft = 3.6, Soft = 1.15;

        private static double Share(List<LookStrokes.Cut> cuts, double share)
        {
            var darks = cuts.Select(c => (double)c.Dark).Order().ToList();
            return darks[Math.Min(darks.Count - 1, (int)(share * darks.Count))];
        }

        // How unlike in darkness letters beside each other are: upright strokes of two parts, one after another on a line.
        private static List<double> Beside(List<LookStrokes.Cut> cuts, int letter)
        {
            var steps = new List<double>();
            var upright = cuts.FindAll(c => c.Upright);
            for (int i = 1; i < upright.Count; i++)
            {
                if (upright[i].Part != upright[i - 1].Part && Math.Abs(upright[i].Y - upright[i - 1].Y) <= letter)
                {
                    steps.Add(Math.Abs(upright[i].Dark - upright[i - 1].Dark) / Math.Max(upright[i].Dark, upright[i - 1].Dark));
                }
            }

            return steps;
        }

        // How faded the ink is, and how unevenly: the darkness of the strokes in the page's parts. A field of strength U takes
        // from 0.3 U to 0.7 U of the fading away in the parts a fifth of all are less and more faded than (what is printed pale in a
        // corner does not count).
        private static (double Fade, double Uneven) Faded(List<LookStrokes.Cut> cuts, LookInk ink)
        {
            const int Parts = 5, Fewest = 8;
            var parts = new List<double>[Parts * Parts];
            foreach (var cut in cuts)
            {
                (parts[Math.Min(Parts - 1, cut.Y * Parts / ink.Height) * Parts + Math.Min(Parts - 1, cut.X * Parts / ink.Width)] ??= []).Add(1 - cut.Dark);
            }

            double whole = Middle([.. cuts.Select(c => 1.0 - c.Dark)]);
            var filled = parts.Where(p => p is { Count: >= Fewest }).Select(p => (Middle: Middle(p), Values: p)).OrderBy(p => p.Middle).ToList();
            if (filled.Count < 4)
            {
                return (whole, double.NaN);
            }

            // Each part counts as its strokes: a logo or a line in a corner says little of how the text is faded.
            double At(double share)
            {
                double left = share * filled.Sum(p => p.Values.Count);
                foreach (var (middle, values) in filled)
                {
                    if ((left -= values.Count) <= 0)
                    {
                        return middle;
                    }
                }

                return filled[^1].Middle;
            }

            // Where half of the strokes are as dark as one another, the page is evenly inked, whatever else is printed paler on it.
            const double Alike = 0.03;
            double all = filled.Sum(p => p.Values.Count);
            foreach (var (from, _) in filled)
            {
                var alike = filled.FindAll(p => p.Middle >= from && p.Middle <= from + Alike);
                if (alike.Sum(p => p.Values.Count) >= 0.5 * all)
                {
                    return (alike[alike.Count / 2].Middle, 0);
                }
            }

            double dark = At(0.2), pale = At(0.8);

            // Fading changes slowly over a page: where dark and pale ink stand side by side, they were printed so.
            double within = Middle([.. filled.Select(p => p.Values[p.Values.Count * 85 / 100] - p.Values[p.Values.Count * 15 / 100])]);
            if (within > 0.08 && within > 0.7 * (pale - dark))
            {
                return (whole, double.PositiveInfinity);
            }

            double ratio = pale > 0 ? Math.Max(0, dark / pale) : 1, uneven = Math.Clamp((1 - ratio) / (0.7 - 0.3 * ratio), 0, 1);
            return (uneven >= 0.2 && whole > 0.1 ? Math.Min(0.95, pale / (1 - 0.3 * uneven)) : whole, uneven);
        }

        // How crumpled the paper is, from how its level ripples, less what a grain and an uneven light do to that.
        private static double Crumpled(double ripple, LookLight light, LookPaper paper, double rounding)
        {
            // A JPEG rounds a block's mean to an eighth of its table's first number.
            ripple *= 100;
            double middle = Math.Max(1, paper.Middle), grain = 100 * 1.5 * paper.Spread / (paper.Side * middle), blocks = 100 * rounding / 8 / 3.46 / middle / ((double)paper.Side / LookPaper.Block);
            double other = 0.01 + 0.36 * light.Uneven * light.Uneven + grain * grain + 2 * blocks * blocks;
            return Math.Min(1, PortableMath.Pow(Math.Sqrt(Math.Max(0, ripple * ripple - other)) / 0.955, 0.74));
        }

        // The deepest band past an edge that is straight, and the deepest that is ragged.
        private void Edges(LookLight light, LookInk ink, Settings said)
        {
            double cut = 0, torn = 0, level = 0, side = Math.Min(ink.Width, ink.Height);
            foreach (var edge in light.Edges)
            {
                double before = Math.Max(cut, torn);
                if (edge.Share > 0.9 && edge.Ragged < Math.Max(1.2, 0.0012 * side) && edge.Jagged < 0.2)
                {
                    cut = Math.Max(cut, edge.Most / side / 0.77);                  // its ends are drawn at three to ten tenths of its depth
                }
                else if (edge.Share > 0.6 && edge.Jagged >= 0.25)
                {
                    torn = Math.Max(torn, edge.Most / side);
                }

                level = Math.Max(cut, torn) > before ? edge.Level : level;
            }

            _values[Cutoff] = Math.Round(said.Said(Cutoff, Math.Min(0.05, cut)), 4);
            _values[Tear] = Math.Round(said.Said(Tear, Math.Min(0.05, torn)), 4);
            _values[Fill] = _values[Cutoff].Or(0) + _values[Tear].Or(0) > 0 ? Math.Round(level) : MeasuredValue.None;
        }

        // A fold is a shade, not a printed line, and no edge of a sheet copied on a larger one.
        private static List<LookMarks.Line> Folds(List<LookMarks.Line> lines, int length) => lines.FindAll(l => l.Dark is > 0 and < 0.35 && l.At > 0.07 * length && l.At < 0.93 * length);

        private void Dust(LookDust dust, double megapixels, Settings said)
        {
            if (dust.Megapixels < Math.Max(0.02, said[Key.Blank] * megapixels))
            {
                _values[Speckle] = _values[SpeckSize] = MeasuredValue.Unknown(LittleBlank);
                return;
            }

            // A fifth of the specks that are drawn are light: on paper they are not seen.
            double specks = Math.Round(said.Said(Speckle, dust.Specks / dust.Megapixels / 0.8), 1);
            _values[Speckle] = Math.Min(100000, specks);
            _values[SpeckSize] = specks > 0 ? Math.Round(SpeckRadius(dust.Pixels), 2) : MeasuredValue.None;
        }

        // The largest speck's radius from the pixels a speck covers on the mean, for radii from 0.3 up to it (measured on drawn pages).
        private static double SpeckRadius(double pixels)
        {
            ReadOnlySpan<(double Pixels, double Radius)> known = [(1, 0.3), (2.8, 0.8), (5.9, 1.5), (8.5, 2), (13.2, 3), (30, 5), (100, 10), (400, 20)];
            for (int k = 1; k < known.Length; k++)
            {
                if (pixels < known[k].Pixels)
                {
                    var (before, after) = (known[k - 1], known[k]);
                    return Math.Max(0.3, before.Radius + (after.Radius - before.Radius) * (pixels - before.Pixels) / (after.Pixels - before.Pixels));
                }
            }

            return 20;
        }

        // How far a paper spreads the ink on its back, in pixels (the scan step's own, and a pixel's).
        private const double PaperSpread = 2.1;

        // Paper that ripples this much less once what is faint on it is left out is not crumpled.
        private const double Bared = 0.7;

        // What shows through: faint ink about as wide as the page's own strokes and their blur, on enough of its clear paper.
        private void Through(ReadOnlySpan<byte> grey, byte[][] planes, LookInk ink, LookPaper paper, LookDust dust, Func<int, int, bool> marked, bool blank, bool print, bool written, Settings said)
        {
            if (!blank)
            {
                _values[Bleed] = _values[Colours] == BlackAndWhite ? MeasuredValue.None : MeasuredValue.Unknown(LittleBlank);
                return;
            }

            var faint = LookMarks.Through(grey, planes, ink.Width, paper, dust, marked, Math.Max(said[Key.Faint], 1.5 * paper.Spread / Math.Max(1, paper.Middle)), _values[Blur].Or(0));
            if (faint.Share >= 0.0013 && print)
            {
                _values[Bleed] = MeasuredValue.Unknown(PalePrint);
                return;
            }

            bool ofInk = faint.Share >= 0.0013 && faint.Wide >= 5.6 && faint.Wide <= 5 * (ink.Parts.Stroke + 2);
            // The back's strokes, as wide as the page's own, are spread by the paper: a thin one keeps less of its darkness.
            double wide = _values[Stroke] is { IsNumber: true } share ? share.Number * ink.Parts.LetterHeight : Math.Max(1, ink.Parts.Stroke), kept = 0.92 * (1 - 2 * LookGrain.Tail(wide / (2 * PaperSpread)));
            double through = said.Said(Bleed, ofInk ? Math.Min(1, faint.Dark / Math.Max(0.2, kept)) : 0);
            if (through > 0 && written && _values[Wrinkle].Or(0) > 0)
            {
                _values[Wrinkle] = 0;                                            // the paper is even but for what is written on its back
            }

            _values[Bleed] = through > 0 && _values[Wrinkle].Or(0) > 0 ? MeasuredValue.Unknown("the shades of a crumpled paper look like ink showing through") : Math.Round(through, 3);
        }
    }

    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count == 0)
        {
            return;
        }

        double Of(string column) => rows.Value(0, column).Or(0.0);
        string Text(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);
        void Step(string name, double value, string options = "")
        {
            if (value != 0)
            {
                page.Scan($"{name}={Text(value)}{options}");
            }
        }

        string colours = rows.Value(0, Colours).Or("");
        page.Grey = colours is Grey or BlackAndWhite ? true : page.Grey;

        // Lengths in pixels are of the page measured: the page drawn has its own.
        double scale = Scale(page);
        if (rows.Value(0, PaperRed) is { IsNumber: true } red && Math.Min(red.Number, Math.Min(Of(PaperGreen), Of(PaperBlue))) < 252)
        {
            page.Scan(string.Create(CultureInfo.InvariantCulture, $"tint=1,color={(int)red.Number:x2}{(int)Of(PaperGreen):x2}{(int)Of(PaperBlue):x2}"));
        }

        Step(Fade, Of(Fade), Of(Uneven) > 0 ? $",uneven={Text(Of(Uneven))}" : "");
        Step(GlyphInk, Of(GlyphInk));
        Step(Dropout, Of(Dropout));
        Step(Bleed, Of(Bleed));
        Step(Highlight, Of(Highlight));
        Step(Wrinkle, Of(Wrinkle));
        Step(Fold, Of(Fold));
        Step(Holes, Of(Holes));
        string fill = rows.Value(0, Fill) is { IsNumber: true } bed ? $",fill={Text(bed.Number)}" : "";
        Step(Tear, Of(Tear), fill);
        Step(Cutoff, Of(Cutoff), fill);
        Step(Shadow, Of(Shadow));
        Step(Light, Of(Light));
        Step(Vignette, Of(Vignette));
        Step(Streak, Of(Streak));
        Step(Speckle, Math.Min(100000, Of(Speckle) / (scale * scale)), $",size={Text(Math.Clamp(rows.Value(0, SpeckSize).Or(1.5) * scale, 0.3, 20))}");
        Step(Perspective, Of(Perspective));
        Step(Rotate, Of(Rotate));
        Step(Misregister, colours == Colour ? Math.Min(4, Of(Misregister) * scale) : 0);
        Step(Blur, Math.Round(Of(Blur) * scale, 2));
        Step(Noise, Of(Noise));
        if (colours == BlackAndWhite)
        {
            page.Scan("binarize");
        }

        Step(Jpeg, Of(Jpeg));
    }

    // Pixels of the drawn page for one of the measured page: by the scan's resolution, else by the pages' widths; 1 when
    // neither is known.
    private static double Scale(PageLikeness page)
    {
        if (page.Sample.Of(PageMeasures.Page) is not { Count: > 0 } size)
        {
            return 1;
        }

        if (size.Value(0, PageSizeMeasure.Dpi) is { IsNumber: true, Number: > 0 } dpi)
        {
            return Math.Clamp(page.PixelsPerPoint * 72 / dpi.Number, 0.05, 20);
        }

        string? wide = page.PageSettings.FirstOrDefault(s => s.Key.Equals("width", StringComparison.OrdinalIgnoreCase)).Value;
        return size.Value(0, PageSizeMeasure.PixelsWide) is { IsNumber: true, Number: > 0 } pixels && double.TryParse(wide, NumberStyles.Float, CultureInfo.InvariantCulture, out double drawn) && drawn > 0
            ? Math.Clamp(drawn / pixels.Number, 0.05, 20) : 1;
    }
}
