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

    // Why a page has no look, and why a value is not told.
    private const string Picture = "a picture, not paper", Sideways = "its writing runs up or down the page",
        Blurred = "its letters are too blurred for their strokes to tell", FewStrokes = "too few plain strokes to tell", ThinStrokes = "the strokes are too thin to tell", FewLines = "too little text to tell",
        Bent = "its lines are not turned alike, nor evenly from its head to its foot", TwoInks = "inks of unlike darkness stand side by side", Mottled = "each of its letters is unlike in darkness from place to place", TooFaint = "too faint to be sure of",
        LittleBlank = "too little blank paper to tell", PalePrint = "something pale is printed on its paper", Tinted = "its paper is not of one tone: fields or a pattern are printed on it",
        Patchy = "its grain is in some places only: a JPEG's or a copier's marks", Glaring = "the light on it is too uneven to tell", Dotted = "more dots are printed on it than specks lie there", FewSpecks = "only a speck or two", OnePlace = "its specks lie together: a stamp's or a stain's pieces, or dust",
        FewPlaces = "faint marks, printed or shown through", OnEdge = "a line near its side may be the sheet's own edge", Pasted = "an edge lies across it, a fold or the end of something laid on it", OneRing = "a round mark, a hole or a printed one", Table = "what lies past its edge is neither a straight strip nor a tear";

    // A page with less ink than this, a share of it, is bare: it needs no writing to be paper.
    private const double Bare = 0.004;

    // What a scan step draws and no pixel tells for sure. A lower resolution and motion are measured as the blur they are, a
    // curled edge as a shadow and a cut edge. Untold too: water, foxing, blots, fingerprints, heavier or lighter strokes, letters
    // off their line, staples, clips, a dog-ear, pieces and holes torn out of the page, a desk, copies of copies, carbon, low
    // toner, banding, a ghost, moire, patterned paper.
    private const string NotTold = "not told from pixels: tape, pen marks, stains, smudges, scratches, burns, glare, lost dots and letters and the like";

    // The settings: what each is unless given, and its range. The evidence asked for among them: the share of the page that is
    // even ground and its letters, for it to be paper; how far a cell's colour may be from the paper's own proportion of the
    // channels, and how much of the paper may be of another; what the calmer places have of the mean grain; the share of the
    // specks that may lie in a quarter of the page; how weak a marker's weakest channel is beside its strongest.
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
        Ground,
        Letters,
        Hue,
        Unlike,
        Alike,
        Together,
        Marker,
    }

    private static readonly (string Name, double Default, double Least, double Most)[] Known =
    [
        ("turn", 10, 0.5, 44), ("paper", 0.25, 0, 1), ("painted", 0.5, 0, 1000), ("strokes", 20, 1, 100000), ("blank", 0.03, 0, 1), ("colour", 40, 1, 255), ("coloured", 0.0005, 0, 1),
        ("speck", 14, 1, 255), ("line", 0.012, 0.001, 1), ("crease", 0.04, 0.001, 1), ("faint", 0.02, 0.001, 1), ("print", 0.006, 0, 1), ("tinted", 75, 0, 255), ("ground", 0.75, 0, 1), ("letters", 40, 0, 1000000),
        ("hue", 0.03, 0, 1), ("unlike", 0.04, 0, 1), ("alike", 0.35, 0, 1), ("together", 0.8, 0, 1), ("marker", 0.8, 0, 1),
    ];

    // The least each effect is said to be there at: weaker, it is 0.
    private static readonly (string Column, double Least)[] Floors =
    [
        (Rotate, 0.05), (Perspective, 0.01), (Blur, 0.3), (Noise, 0.5), (Fade, 0.04), (Uneven, 0.2), (GlyphInk, 0.25), (Dropout, 0.18), (Light, 0.03), (Vignette, 0.05), (Shadow, 0.02), (Speckle, 3), (Wrinkle, 0.3),
        (Bleed, 0.05), (Cutoff, 0.004), (Tear, 0.004), (Misregister, 0.5),
    ];

    public string Name => PageMeasures.Look;

    public string Summary => "how a scanned page looks: its turn, blur, grain, ink, paper, light, dust, streaks, folds and other marks, each as the scan step that draws it; it reads the pixels of every scan, which takes most of the time: --sample takes fewer pages, --measures those measures named alone";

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

        // The value of an effect that a page's own unevenness is taken for where it is weak: under its least it is not told, and
        // absent only where next to nothing is seen.
        public MeasuredValue Sure(string column, double value, int digits)
        {
            double least = Least[Array.FindIndex(Floors, f => f.Column == column)];
            return value >= least ? Math.Round(value, digits) : value <= Nothing * least ? 0 : MeasuredValue.Unknown(TooFaint);
        }

        private const double Nothing = 0.2;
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

        // A picture's ground is no smooth surface, and what stands on it is no writing. What a sheet lies on is not the sheet's.
        var ground = LookGround.Find(Array.ConvertAll(paper.Level, l => (double)l), paper.Across, paper.Down);
        var text = LookText.Find(ink);
        double least = said[Key.Ground] * (paper.Level.Length - paper.Round());
        if (ground is null || ground.Count < least || (text.Count < said[Key.Letters] && ink.Share > Bare))
        {
            rows.Unknown(ground?.Count >= least && LookText.Find(ink, sideways: true).Count >= said[Key.Letters] ? Sideways : Picture);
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

        double other = ground.Keep(LookColour.Alike(planes, ink.Width, paper, (red, green, blue), said[Key.Hue]));
        var look = new Look(page, planes, (red, green, blue), ink, text, paper, ground, other, said);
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

        public Look(MeasuredPage page, byte[][] planes, (double Red, double Green, double Blue) colour, LookInk ink, LookText text, LookPaper paper, LookGround ground, double other, Settings said)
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
            bool turned = text.Count >= said[Key.Letters] && turn.Sharp >= 4 && Math.Abs(turn.Degrees) < said[Key.Turn] - 0.1;
            double degrees = turned ? Math.Round(said.Said(Rotate, turn.Degrees), 2) : 0;
            _values[Rotate] = turned ? degrees : MeasuredValue.Unknown(FewLines);
            double apart = Math.Abs(turn.Apart) * Math.PI / 180 * width / height;
            _values[Perspective] = turned && double.IsNaN(apart) ? MeasuredValue.Unknown(Bent) : turned ? Math.Round(said.Said(Perspective, Math.Min(0.25, apart / Expected)), 3) : MeasuredValue.Unknown(FewLines);

            // The letters' strokes.
            var strokes = LookStrokes.Find(grey, ink, text, paper);
            var (sideways, along) = kind == LookColour.Kind.Colour ? LookColour.Apart(planes, width, height, strokes, (int)said[Key.Strokes] / 2) : (0, 0);
            double shifted = double.IsNaN(sideways) && double.IsNaN(along) ? double.NaN : Math.Sqrt((double.IsNaN(sideways) ? 0 : sideways * sideways) + (double.IsNaN(along) ? 0 : along * along));

            // What else spreads the strokes' edges: a turned page's pixels, taken from between two, and colours that lie apart.
            double spread = (degrees != 0 ? 1 / 6.0 : 0) + (double.IsNaN(sideways) ? 0 : 0.095 * sideways * sideways);
            Strokes(strokes, planes, ink, text.LetterHeight, turned, spread, tones, said);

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
            double alike = 1;
            double noise = tones ? said.Said(Noise, Math.Min(100, LookGrain.Noise(grey, width, paper, own ? table : [], out alike))) : 0;
            _values[Noise] = !tones ? MeasuredValue.None : double.IsNaN(noise) ? MeasuredValue.Unknown(LittleBlank) : noise > 0 && alike < said[Key.Alike] ? MeasuredValue.Unknown(Patchy) : Math.Round(noise, 2);

            // The paper, the light on it and what lies past its edges.
            var light = LookLight.Find(grey, ink, paper, ground);
            bool fields = light.Stepped && (said.Said(Light, light.Uneven) > 0 || light.Vignette > 0), lit = !double.IsNaN(light.Uneven) && !fields && other < said[Key.Unlike];
            MeasuredValue Level(double level) => tones ? Math.Round(Math.Min(255, level * (lit ? light.Full : 1))) : MeasuredValue.None;
            (_values[PaperRed], _values[PaperGreen], _values[PaperBlue]) = (Level(colour.Red), Level(colour.Green), Level(colour.Blue));
            MeasuredValue Lit(string column, double value, int digits) => !tones ? MeasuredValue.None : lit ? Math.Round(said.Said(column, value), digits) : MeasuredValue.Unknown(fields || other >= said[Key.Unlike] ? Tinted : LittleBlank);
            _values[Light] = Lit(Light, light.Uneven, 3);
            _values[Vignette] = Lit(Vignette, light.Vignette, 3);
            _values[Shadow] = tones ? Math.Round(said.Said(Shadow, light.Shadow.Wide), 3) : MeasuredValue.None;
            foreach (string dark in (ReadOnlySpan<string>)[Vignette, Shadow])
            {
                // Under a light this uneven a shadow or dark corners would not be seen.
                _values[dark] = _values[Light].Or(0) >= Dim && _values[dark] is { IsNumber: true, Number: 0 } ? MeasuredValue.Unknown(Glaring) : _values[dark];
            }

            Edges(light, ink, said);

            // The marks: lines across the paper first, then dust and what shows through beside them.
            bool blank = paper.Blanks * (double)paper.Side * paper.Side / 1e6 >= said[Key.Blank] * megapixels;
            var streaks = tones ? LookMarks.Lines(grey, width, height, paper, down: true, sloped: false, said[Key.Line]) : [];
            bool edged = false;
            var across = tones ? Folds(LookMarks.Lines(grey, width, height, paper, down: false, sloped: true, said[Key.Crease]), height, ref edged) : [];
            var down = tones ? Folds(LookMarks.Lines(grey, width, height, paper, down: true, sloped: true, said[Key.Crease]), width, ref edged).FindAll(l => Math.Abs(l.Slope) > 0.0015 || l.Dark > 0.11) : [];
            streaks.RemoveAll(s => down.Exists(d => Math.Abs(d.At - s.At) < 4 + Math.Abs(d.Slope) * height / 2));

            // Lines near a side are more often the sheet's own edge than the scanner's glass.
            int beside = streaks.RemoveAll(s => s.At < Border * width || s.At > (1 - Border) * width);

            // Some of the streaks that are drawn are lighter than the paper: on a white one they are not seen.
            double drawn = paper.Middle >= 250 ? streaks.Count / 0.75 : streaks.Count;
            _values[Streak] = !tones ? MeasuredValue.None : streaks.Count == 0 && beside > 0 ? MeasuredValue.Unknown(OnEdge) : blank ? Math.Round(Math.Min(20, drawn)) : MeasuredValue.Unknown(LittleBlank);
            _values[Fold] = !tones ? MeasuredValue.None : edged && across.Count + down.Count == 0 ? MeasuredValue.Unknown(Pasted) : blank ? Math.Min(6, across.Count + down.Count) : MeasuredValue.Unknown(LittleBlank);
            double shade = light.Shadow.Wide, aside = 0.04 * height;             // a fold's shade reaches so far
            bool InShade(int x, int y) => shade > 0 && (x < shade * width || x > (1 - shade) * width || y < shade * height || y > (1 - shade) * height);
            bool Crossed(int x, int y, double near) => across.Exists(l => Math.Abs(l.At + l.Slope * (x - width / 2.0) - y) < near) || down.Exists(l => Math.Abs(l.At + l.Slope * (y - height / 2.0) - x) < near);
            bool Folded(int x, int y) => Crossed(x, y, 3 * paper.Side) || InShade(x, y);
            double ripple = light.Ripple(Folded, firm: false), bare = light.Ripple(Folded, firm: true);
            bool AtEdge(int x, int y) => Math.Min(Math.Min(x, width - x), Math.Min(y, height - y)) < 0.03 * Math.Min(width, height);
            bool Marked(int x, int y) => InShade(x, y) || AtEdge(x, y) || streaks.Exists(l => Math.Abs(l.At - x - 2) < 7) || Crossed(x, y, aside);

            bool print = paper.HasPalePrint(said[Key.Print], (x, y) => streaks.Exists(l => Math.Abs(l.At - x) < 1.5 * paper.Side) || Crossed(x, y, 1.5 * paper.Side), out double sharp);
            _values[Wrinkle] = !tones ? MeasuredValue.None : print ? MeasuredValue.Unknown(PalePrint) : !lit || double.IsNaN(ripple) ? MeasuredValue.Unknown(fields || other >= said[Key.Unlike] ? Tinted : LittleBlank)
                : said.Sure(Wrinkle, Crumpled(ripple, light, paper, own ? table[0] : 0), 2);
            using var dust = LookDust.Find(grey, ink, paper, (float)said[Key.Speck], LookPaper.SpeckSide(ink) + 3, text.LetterHeight, (x, y) => streaks.Exists(l => Math.Abs(l.At - x) < 5) || Crossed(x, y, 5), print);
            Dust(dust, megapixels, said);
            int holes = LookMarks.Holes(ink);                                     // one alone is as likely a full stop or a ring
            _values[Holes] = holes > 1 ? Math.Min(4, holes) : holes == 1 && dust.Rings < 2 ? MeasuredValue.Unknown(OneRing) : dust.Rings < 2 ? 0 : print ? MeasuredValue.Unknown(PalePrint) : Math.Min(4, dust.Rings);
            Through(grey, planes, ink, paper, dust, Marked, text.LetterHeight, blank && tones, print, sharp, ripple > Rippled, bare < Bared * ripple, said);

            // The colours apart, and the marker's bands.
            _values[Misregister] = double.IsNaN(shifted) ? MeasuredValue.Unknown(FewStrokes) : Math.Round(said.Said(Misregister, Math.Min(4, shifted / 2 / 0.75)), 2);
            _values[Highlight] = shifted > 1.5 ? MeasuredValue.Unknown("the colours of its ink lie too far apart to tell") : (double)Math.Min(20, LookColour.Highlights(planes, width, height, ink, text, colour, said[Key.Marker]));
        }

        // From this unevenness of the light on, an edge's shadow and dark corners are lost in it.
        private const double Dim = 0.15;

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
        private void Strokes(LookStrokes strokes, byte[][] planes, LookInk ink, int letter, bool lined, double other, bool tones, Settings said)
        {
            int least = (int)said[Key.Strokes];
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
            bool black = full.Count >= 0.5 * strokes.Cuts.Count(c => c.Width >= times * Math.Sqrt(Math.Max(0, c.Blur) + 1 / 12.0)), solid = black && full.Count >= least && full.Count >= 0.5 * strokes.Cuts.Count && wide >= times * spread;
            var beside = Beside(full, letter);
            string why = !enough ? FewStrokes : thin ? ThinStrokes : black ? Blurred : "its ink is coloured";
            double unlike = beside.Count >= least && !thin && solid && lined ? said.Said(GlyphInk, Math.Min(1, 2.8 * Middle(beside))) : double.NaN;
            bool mottled = unlike > 0 && Within(full) > Even * Middle(beside);
            _values[GlyphInk] = !tones ? MeasuredValue.None : mottled ? MeasuredValue.Unknown(Mottled) : double.IsNaN(unlike) ? MeasuredValue.Unknown(beside.Count < least ? FewStrokes : lined ? why : FewLines) : Math.Round(unlike, 2);
            unlike = mottled ? 0 : unlike;

            var (fade, uneven) = !solid ? (double.NaN, double.NaN) : unlike > 0 || thin ? (1 - Share(full, thin ? 0.8 : 0.92), double.NaN) : Faded(full, ink, least);
            fade = said.Said(Fade, fade);
            _values[Fade] = !tones ? MeasuredValue.None : double.IsNaN(fade) ? MeasuredValue.Unknown(double.IsPositiveInfinity(uneven) ? TwoInks : why) : Math.Round(Math.Clamp(fade, 0, 0.95), 3);
            _values[Uneven] = !tones || fade < 0.1 ? MeasuredValue.None : double.IsPositiveInfinity(uneven) ? MeasuredValue.Unknown(TwoInks) : double.IsNaN(uneven) ? MeasuredValue.Unknown(unlike > 0 ? "its letters are unlike in darkness one by one" : solid && !thin ? FewStrokes : why) : Math.Round(said.Said(Uneven, uneven), 2);

            // Patches over a share D of the ink leave about this much of the strokes light (measured on drawn pages).
            // A blur fills such a patch from its sides.
            double worn = strokes.Worn, filled = 1 + 1.5 * _values[Blur].Or(0);
            _values[Dropout] = !enough || strokes.Strokes < 2 * least ? MeasuredValue.Unknown(FewStrokes) : !lined ? MeasuredValue.Unknown(FewLines) : thin || (tones && wide < FullSoft * spread) ? MeasuredValue.Unknown(thin ? ThinStrokes : Blurred)
                : said.Sure(Dropout, Math.Min(0.6, filled * (2.2 * worn + 30 * worn * worn)), 3);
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

        // A letter printed at its own strength is as dark all over: its strokes differ by less than this share of what letters do.
        private const double Even = 0.3;

        // How unlike in darkness the upright strokes of one letter are, the middle one of all.
        private static double Within(List<LookStrokes.Cut> cuts)
        {
            var steps = new List<double>();
            var upright = cuts.FindAll(c => c.Upright).OrderBy(c => c.Part).ThenBy(c => c.Y).ThenBy(c => c.X).ToList();
            for (int i = 1; i < upright.Count; i++)
            {
                if (upright[i].Part == upright[i - 1].Part)
                {
                    steps.Add(Math.Abs(upright[i].Dark - upright[i - 1].Dark) / Math.Max(upright[i].Dark, upright[i - 1].Dark));
                }
            }

            return steps.Count < 10 ? double.PositiveInfinity : Middle(steps);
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
        // from 0.3 U to 0.7 U of the fading away in the parts a fifth of all are less and more faded than. The fading is that of
        // the darkest ink a good many strokes are written in: a letterhead printed pale is no faded one.
        private static (double Fade, double Uneven) Faded(List<LookStrokes.Cut> cuts, LookInk ink, int least)
        {
            const int Parts = 5, Fewest = 8, LeastParts = 8;
            var parts = new List<double>[Parts * Parts];
            foreach (var cut in cuts)
            {
                (parts[Math.Min(Parts - 1, cut.Y * Parts / ink.Height) * Parts + Math.Min(Parts - 1, cut.X * Parts / ink.Width)] ??= []).Add(1 - cut.Dark);
            }

            double main = Darkest([.. cuts.Select(c => 1.0 - c.Dark)], least / 2);
            var filled = parts.Where(p => p is { Count: >= Fewest }).Select(p => (Middle: Middle(p), Values: p)).OrderBy(p => p.Middle).ToList();
            if (filled.Count < 4)
            {
                return (main, double.NaN);
            }

            // Where half of the strokes are as dark as one another, that is its ink, whatever else is printed paler on it; and the
            // page is evenly inked where most are.
            const double Alike = 0.03, Half = 0.5, Most = 0.75;
            double all = filled.Sum(p => p.Values.Count);
            foreach (var (from, _) in filled)
            {
                var alike = filled.FindAll(p => p.Middle >= from && p.Middle <= from + Alike);
                double share = alike.Sum(p => p.Values.Count) / all;
                if (share >= Half)
                {
                    return (Math.Min(main, alike[alike.Count / 2].Middle), share >= Most ? 0 : double.PositiveInfinity);
                }
            }

            // Each part counts as its strokes: a logo or a line in a corner says little of how the text is faded.
            double At(double share)
            {
                double left = share * all;
                foreach (var (middle, values) in filled)
                {
                    if ((left -= values.Count) <= 0)
                    {
                        return middle;
                    }
                }

                return filled[^1].Middle;
            }

            // Fading changes slowly over a page: every shade between the darkest part and the palest is there, a part is much like
            // those beside it and its strokes are alike. Inks of two darknesses leave a gap, or stand side by side.
            double dark = At(0.2), pale = At(0.8), gap = 0;
            for (int k = 1; k < filled.Count; k++)
            {
                gap = Math.Max(gap, Math.Min(pale, filled[k].Middle) - Math.Max(dark, filled[k - 1].Middle));
            }

            var beside = new List<double>();
            for (int p = 0; p < parts.Length; p++)
            {
                foreach (int next in (ReadOnlySpan<int>)[p % Parts < Parts - 1 ? p + 1 : -1, p + Parts < parts.Length ? p + Parts : -1])
                {
                    if (next >= 0 && parts[p] is { Count: >= Fewest } one && parts[next] is { Count: >= Fewest } other)
                    {
                        beside.Add(Math.Abs(Middle(one) - Middle(other)));
                    }
                }
            }

            var spreads = filled.Select(p => p.Values[p.Values.Count * 85 / 100] - p.Values[p.Values.Count * 15 / 100]).Order().ToList();
            double within = spreads[spreads.Count * 3 / 4];
            if (filled.Count < LeastParts || gap > 0.5 * (pale - dark) || beside.Count < LeastParts || Middle(beside) > Rough * (pale - dark) || (within > 0.08 && within > 0.55 * (pale - dark)))
            {
                return (main < Black ? main : double.NaN, double.PositiveInfinity);
            }

            double whole = Middle([.. cuts.Select(c => 1.0 - c.Dark)]);
            double ratio = pale > 0 ? Math.Max(0, dark / pale) : 1, uneven = Math.Clamp((1 - ratio) / (0.7 - 0.3 * ratio), 0, 1);
            return (uneven >= 0.2 && whole > 0.1 ? Math.Min(0.95, pale / (1 - 0.3 * uneven)) : whole, uneven);
        }

        // The fading of the darkest ink that a good many of the strokes are written in: the middle of the first band of fadings,
        // from the darkest on, that holds so many.
        private static double Darkest(List<double> fadings, int least)
        {
            const double Band = 0.12, Much = 0.1;
            fadings.Sort();
            int first = 0, last = 0, enough = Math.Min(fadings.Count, Math.Max(least, (int)(Much * fadings.Count)));
            for (; first < fadings.Count; first++)
            {
                while (last < fadings.Count && fadings[last] <= fadings[first] + Band)
                {
                    last++;
                }

                if (last - first >= enough)
                {
                    break;
                }
            }

            if (first == fadings.Count)
            {
                return double.NaN;
            }

            // The band drawn to where most of its ink is.
            double middle = fadings[(first + last - 1) / 2];
            for (int n = 0; n < 4; n++)
            {
                double about = middle;
                middle = Middle(fadings.FindAll(f => Math.Abs(f - about) <= Band / 2));
            }

            return middle;
        }

        // Ink this little faded is black; parts beside each other differ by at most this share of what the page's do.
        private const double Black = 0.1, Rough = 0.4;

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

            // A strip along a part of an edge, or one that is neither straight nor torn: the paper lies on something, and how it
            // is cut off is not told.
            if (cut < 0.004 && torn < 0.004 && light.Edges.Any(e => e.Share > 0.15 && e.Most > 0.004 * side))
            {
                _values[Cutoff] = _values[Tear] = _values[Fill] = MeasuredValue.Unknown(Table);
                return;
            }

            _values[Cutoff] = Math.Round(said.Said(Cutoff, Math.Min(0.05, cut)), 4);
            _values[Tear] = Math.Round(said.Said(Tear, Math.Min(0.05, torn)), 4);
            _values[Fill] = _values[Cutoff].Or(0) + _values[Tear].Or(0) > 0 ? Math.Round(level) : MeasuredValue.None;
        }

        // How near a side of the page a line down it is taken for the sheet's edge.
        private const double Border = 0.06;

        // The paper to both sides of a fold is as light, within this share.
        private const double Sided = 0.014;

        // A fold is a shade, not a printed line, no edge of a sheet copied on a larger one, and has the same paper to both sides.
        private static List<LookMarks.Line> Folds(List<LookMarks.Line> lines, int length, ref bool edge)
        {
            var folds = lines.FindAll(l => l.Dark is > 0 and < 0.35 && l.At > 0.07 * length && l.At < 0.93 * length);
            edge |= folds.RemoveAll(l => l.Sides >= Sided) > 0;
            return folds;
        }

        private void Dust(LookDust dust, double megapixels, Settings said)
        {
            if (dust.Megapixels < Math.Max(0.02, said[Key.Blank] * megapixels))
            {
                _values[Speckle] = _values[SpeckSize] = MeasuredValue.Unknown(LittleBlank);
                return;
            }

            // A fifth of the specks that are drawn are light: on paper they are not seen.
            double specks = Math.Round(said.Said(Speckle, dust.Specks / dust.Megapixels / 0.8), 1);
            // Specks that lie in a quarter of the page are something's pieces; beside many printed dots some are such dots; and one
            // or two may be anything.
            const int Fewest = 4;
            if (specks > 0 && (dust.Gathered > said[Key.Together] || dust.Rows > 2 * dust.Specks || dust.Specks < Fewest))
            {
                _values[Speckle] = _values[SpeckSize] = MeasuredValue.Unknown(dust.Specks < Fewest ? FewSpecks : dust.Gathered > said[Key.Together] ? OnePlace : Dotted);
                return;
            }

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

        // What shows through a paper is blurred by it: with more than this share of the faint cells sharp, some of it is print;
        // small letters in lines are sharper.
        private const double Blurry = 0.28, Sharpest = 0.4;

        // Paper that ripples by more than this share of its level may be crumpled; that which ripples so much less once what is
        // faint on it is left out is not.
        private const double Rippled = 0.001, Bared = 0.7;

        // What shows through: faint ink about as wide as the page's own strokes and their blur, on enough of its clear paper.
        private void Through(ReadOnlySpan<byte> grey, byte[][] planes, LookInk ink, LookPaper paper, LookDust dust, Func<int, int, bool> marked, int letter, bool blank, bool print, double sharp, bool rippled, bool written, Settings said)
        {
            if (!blank)
            {
                _values[Bleed] = _values[Colours] == BlackAndWhite ? MeasuredValue.None : MeasuredValue.Unknown(LittleBlank);
                return;
            }

            var faint = LookMarks.Through(grey, planes, ink.Width, paper, dust, marked, Math.Max(said[Key.Faint], 1.5 * paper.Spread / Math.Max(1, paper.Middle)), _values[Blur].Or(0), letter);
            if (faint.Share >= 0.0013 && (print || sharp > (faint.Lined ? Sharpest : Blurry)))
            {
                _values[Bleed] = MeasuredValue.Unknown(PalePrint);
                return;
            }

            if (faint.Share >= 0.0013 && !faint.Lined)
            {
                _values[Bleed] = MeasuredValue.Unknown(FewPlaces);
                return;
            }

            bool ofInk = faint.Share >= 0.0013 && faint.Wide >= 5.6 && faint.Wide <= 5 * (ink.Parts.Stroke + 2);
            if (faint.Share >= 0.0013 && !ofInk)
            {
                _values[Bleed] = MeasuredValue.Unknown(FewPlaces);
                return;
            }

            // The back's strokes, as wide as the page's own, are spread by the paper: a thin one keeps less of its darkness.
            double wide = _values[Stroke] is { IsNumber: true } share ? share.Number * ink.Parts.LetterHeight : Math.Max(1, ink.Parts.Stroke), kept = 0.92 * (1 - 2 * LookGrain.Tail(wide / (2 * PaperSpread)));
            double through = said.Said(Bleed, ofInk ? Math.Min(1, faint.Dark / Math.Max(0.2, kept)) : 0);
            rippled = _values[Wrinkle].Or(0) > 0 || (_values[Wrinkle].IsUnknown && rippled);
            if (through > 0 && written && rippled)
            {
                rippled = false;
                _values[Wrinkle] = 0;                                            // the paper is even but for what is written on its back
            }

            _values[Bleed] = through > 0 && rippled ? MeasuredValue.Unknown("the shades of a crumpled paper look like ink showing through") : Math.Round(through, 3);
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
