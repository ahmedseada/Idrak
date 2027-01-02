// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Shaping;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// Labelled glyphs from ordinary written pages and their known text (no sheet): the page's lines are found and paired with
/// the text's, each line's letters matched in order with its pieces of ink (<see cref="RowReader"/>), and only the lines
/// kept whose ink looks like the letters it is taken for more than like the text's other letters: a page given with another
/// page's text gives nothing. What letters look like comes from a font of the same script (<see cref="ReferenceKey"/>), then
/// from the page's own letters; without a font, from the copies of each letter alone. Nothing names a script: the
/// characters, joining forms and order are the text's, by Unicode's properties.
/// </summary>
internal sealed class WrittenGlyphSource : IGlyphSource
{
    /// <summary>
    /// "cells": characters written apart (digits, printed letters, a table's entries) with the page's text: ink pieces joined
    /// into characters and matched with the text in reading order, whichever way each part of it reads. Characters whose ink
    /// touches a neighbour's are left out.
    /// </summary>
    internal static WrittenGlyphSource Cells { get; } = new(GlyphSources.Cells, cutting: false, 0.5f,
        "characters written apart, with the page's text: each character's ink pieces matched with the text in order; needs --text, better with a reference font");

    /// <summary>
    /// "words": joined writing with the page's text: each written word cut into its letters where the stroke between them is
    /// thinnest, by a reference font of the script (how wide each letter is in its form, where it joins, its dots and marks).
    /// A cut letter ends where its neighbour began: measured against the hand they were written in, its outlines are about five
    /// times as far off as a sheet's, so the sheet stays the better way to a font.
    /// </summary>
    internal static WrittenGlyphSource Words { get; } = new(GlyphSources.Words, cutting: true, 0.6f,
        "joined writing, with the page's text and a reference font: words cut into their letters where the stroke is thinnest; less even glyphs than a sheet's");

    /// <summary>A font of the script written, or several between '|': what the letters, their dots and their marks look like.</summary>
    internal const string ReferenceKey = "reference";

    /// <summary>The line segmenter (<see cref="TextLineSegmenters"/>; projection).</summary>
    internal const string LinesKey = "lines";

    /// <summary>Which ink is read: any, coloured (a coloured pen over black print) or dark.</summary>
    internal const string InkKey = "ink";

    /// <summary>The ink that counts, a share of the pen's darkness (0.35).</summary>
    internal const string LevelKey = "level";

    /// <summary>The least darkness a piece reaches somewhere, a share of the pen's (0.55).</summary>
    internal const string StrongKey = "strong";

    /// <summary>The smallest piece kept, a share of the square of the pen's width (0.3).</summary>
    internal const string SpeckKey = "speck";

    /// <summary>Whether ruled lines and a table's borders are taken out first (on).</summary>
    internal const string RulingsKey = "rulings";

    /// <summary>The size written at, in pixels an em; auto (0) measures it from the ink's height.</summary>
    internal const string SizeKey = "size";

    /// <summary>How far the hand leans, in pixels to the right for each up (-1 to 1); auto measures it.</summary>
    internal const string SlantKey = "slant";

    /// <summary>
    /// How sure it must be that the page holds its text, in standard deviations (0 to 100; 4.5): how much better the ink fits
    /// the text than other letters in its places, and how high each piece of ink ranks its own letter among the text's
    /// others, against chance, the mean of the two. Measured on drawn hands and on pages of real pen characters: 5.2 and more
    /// for pages with their own text, 3.6 at most for pages with another's.
    /// </summary>
    internal const string AgreementKey = "agreement";

    /// <summary>
    /// How much of the agreement its page leads one to expect a line must reach to be kept, 0 to 1 (0.25): measured, lines
    /// with their own text reach 0.29 and more, a line of another text on the page 0.1.
    /// </summary>
    internal const string LineAgreementKey = "line-agreement";

    /// <summary>The least confidence a glyph is given at, 0 to 1; those under it are left out.</summary>
    internal const string ConfidenceKey = "confidence";

    /// <summary>How often the page is read, each time with what its letters looked like the time before (1 to 5; 2).</summary>
    internal const string PassesKey = "passes";

    /// <summary>
    /// The letters the page sets as one piece, a list between ':' (none): type and some hands stand one letter over the next or
    /// run two into a shape of their own, which no cut from top to bottom parts. They are found, and made into a font, as one.
    /// </summary>
    internal const string TogetherKey = "together";

    /// <summary>Whether the upright page is kept with the glyphs (off).</summary>
    internal const string StraightenedKey = "straightened";

    private static readonly OptionKeys Own = new(ReferenceKey, LinesKey, InkKey, LevelKey, StrongKey, SpeckKey, RulingsKey, SizeKey, SlantKey, AgreementKey, LineAgreementKey, ConfidenceKey, PassesKey, TogetherKey, StraightenedKey);

    // What a line without a match costs when a text and a page have different numbers of lines.
    private const double MissingRow = 0.9, ExtraInk = 0.35;

    private readonly bool _cutting;                                            // joined ink is cut into its letters
    private readonly float _confidence;                                        // what a glyph needs unless ConfidenceKey says otherwise

    private WrittenGlyphSource(string name, bool cutting, float confidence, string summary) => (Name, _cutting, _confidence, Summary) = (name, cutting, confidence, summary);

    /// <inheritdoc/>
    public string Name { get; }

    /// <inheritdoc/>
    public string Summary { get; }

    /// <inheritdoc/>
    public IReadOnlySet<string> Keys => Own;

    /// <inheritdoc/>
    public GlyphSourceSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return new Settings(Name, _confidence, options);
    }

    /// <inheritdoc/>
    public FoundGlyphs Find(GlyphSourceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var own = request.Settings as Settings ?? (Settings)Read(request.Settings.Options);
        var rows = request.Text is { } text ? WrittenRow.Of(text) : [];
        if (rows.Count == 0)
        {
            return new FoundGlyphs([], []) { Notes = [$"the source {Name} reads a page with its text: give the text, line by line as it is written"] };
        }

        rows.ForEach(r => r.Join(own.Together));
        if (_cutting && own.Reference is null)
        {
            return new FoundGlyphs([], LeftOut(rows, "no reference font was given")) { Notes = [$"the source {Name} needs a font of the script written ({ReferenceKey}=FONT.ttf): how wide its letters are and where they join"] };
        }

        using var page = WrittenPage.Read(request.Image, own, rows.Count);
        var notes = new List<string>();
        if (page.Skew != 0)
        {
            notes.Add(string.Create(CultureInfo.InvariantCulture, $"the page was turned by {page.Skew:0.##} degrees to lie straight"));
        }

        if (page.Slant != 0)
        {
            notes.Add(string.Create(CultureInfo.InvariantCulture, $"the hand leans by {page.Slant:0.##}: read upright, its glyphs kept as written"));
        }

        if (page.Rows.Count == 0)
        {
            return new FoundGlyphs([], LeftOut(rows, "the page has no writing")) { Notes = [.. notes, "no writing was found on the page"] };
        }

        return new Reading(_cutting, page, rows, own, notes).Read(own.Straightened ? page.Straight(request.Image) : null);
    }

    private static List<GlyphLeftOut> LeftOut(IEnumerable<WrittenRow> rows, string why) =>
        [.. rows.SelectMany(r => r.Letters.OrderBy(l => l.Start).SelectMany(l => (GlyphLeftOut[])[new(l.Text, l.Form, $"{why} (line {r.Number})"), .. l.Marks.Select(m => new GlyphLeftOut(m, null, $"{why} (line {r.Number})"))]).Concat(Skipped(r)))];

    // What a line holds that is no letter to find.
    private static IEnumerable<GlyphLeftOut> Skipped(WrittenRow row) => row.Skipped.Select(s => new GlyphLeftOut(s, null, $"it is no letter of its own: a stroke between letters, or a mark on none (line {row.Number})"));

    /// <summary>The settings of the sources that read written pages.</summary>
    internal sealed class Settings : GlyphSourceSettings
    {
        public Settings(string source, float confidence, IReadOnlyDictionary<string, string> options) : base(options)
        {
            Confidence = confidence;
            foreach (var (raw, value) in options)
            {
                string key = raw.ToLowerInvariant(), what = $"The {source} source's {key}";
                switch (key)
                {
                    case ReferenceKey: Reference = ReferenceFont.Read(what, value); break;
                    case LinesKey:
                        Lines = TextLineSegmenters.Find(value.Trim()) is null ? throw new ArgumentException($"{what} is a registered line segmenter ({string.Join(", ", TextLineSegmenters.Names)}), not '{value}'.", nameof(options)) : value.Trim();
                        break;
                    case InkKey:
                        Ink = PageOptions.Choice(what, value, "any", "coloured", "dark") switch { "coloured" => InkKind.Coloured, "dark" => InkKind.Dark, _ => InkKind.Any };
                        break;
                    case LevelKey: Level = PageOptions.Number(what, value, 0.02f, 0.9f); break;
                    case StrongKey: Strong = PageOptions.Number(what, value, 0.02f, 1f); break;
                    case SpeckKey: Speck = PageOptions.Number(what, value, 0, 20); break;
                    case RulingsKey: Rulings = PageOptions.Switch(what, value); break;
                    case SizeKey: Size = value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase) ? 0 : PageOptions.Number(what, value, 4, 4000); break;
                    case SlantKey: Slant = value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase) ? float.NaN : PageOptions.Number(what, value, -1, 1); break;
                    case AgreementKey: Agreement = PageOptions.Number(what, value, 0, 100); break;
                    case LineAgreementKey: LineAgreement = PageOptions.Number(what, value, 0, 1); break;
                    case ConfidenceKey: Confidence = PageOptions.Number(what, value, 0, 1); break;
                    case PassesKey: Passes = PageOptions.Integer(what, value, 1, 5); break;
                    case TogetherKey:
                        Together = [.. PageOptions.List($"{what} (letters set as one between ':')", value).Select(t => UnicodeNormalization.Normalize(t, NormalizationForm.FormC))];
                        break;
                    case StraightenedKey: Straightened = PageOptions.Switch(what, value); break;
                    default: throw new ArgumentException($"The glyph source {source} has no option '{raw}' (its options: {Own}).", nameof(options));
                }
            }
        }

        public ReferenceFont? Reference { get; }

        public string Lines { get; } = TextLineSegmenters.Projection;

        public InkKind Ink { get; }

        public float Level { get; } = 0.35f;

        public float Strong { get; } = 0.55f;

        public float Speck { get; } = 0.3f;

        public bool Rulings { get; } = true;

        public float Size { get; }

        public float Slant { get; } = float.NaN;

        public float Agreement { get; } = 4.5f;

        public float LineAgreement { get; } = 0.25f;

        public float Confidence { get; }

        public int Passes { get; } = 2;

        public IReadOnlyList<string> Together { get; } = [];

        public bool Straightened { get; }
    }

    // One page with its text.
    private sealed class Reading(bool cutting, WrittenPage page, List<WrittenRow> rows, Settings settings, List<string> notes)
    {
        private readonly ReferenceRow[] _reference = new ReferenceRow[rows.Count];

        public FoundGlyphs Read(ImageData? straight)
        {
            for (int r = 0; r < rows.Count; r++)
            {
                _reference[r] = settings.Reference?.Set(rows[r]) ?? Unknown(rows[r]);
            }

            double size = settings.Size > 0 ? settings.Size : Size();
            var readers = Paired(size);
            bool known = settings.Reference is not null;
            Settle(readers, r => (r.Size, r.Row.Letters.Length), Rough, 0);

            // The first reading by the font (or by order alone), the next ones by what the page's letters looked like.
            All(readers, r => r.Read());
            var lost = new Dictionary<int, string>();                          // rows left out whole, and why
            if (!known)
            {
                Learn(readers, font: 0, least: 0);
                All(readers, r =>
                {
                    r.Again();
                    r.Read();
                });
            }

            Judge(readers, known);
            Agree(readers, known, lost);
            for (int pass = 1; pass < settings.Passes; pass++)
            {
                Learn(readers.Where(r => r is not null && !lost.ContainsKey(r.Row.Number)), known ? 1 : 0, least: 0.5);
                Settle(readers, r => r.OwnSize(), Near, Apart);
                All(readers, r =>
                {
                    r.Again();
                    r.Read();
                });
                Judge(readers, known);
            }

            DrawOut(readers);
            return Given(readers, lost, straight);
        }

        // How far off the page's size a line's may be read where it is written at the page's: a share of it as a reference font
        // tells it, and once the page's own letters do, with what one letter more or less says too.
        private const double Rough = 0.2, Near = 0.05, Apart = 0.15;

        // The lines written at one size are read at one: what a line's few letters say of it differs by which letters they are,
        // and its letters would come out larger or smaller than the same ones in other lines. A line of another size keeps its own.
        private static void Settle(RowReader?[] readers, Func<RowReader, (double Size, int Of)> own, double near, double apart)
        {
            var sizes = readers.Select(r => r is null ? default : own(r)).ToArray();
            var said = sizes.Where(s => s.Of > 0).OrderBy(s => s.Size).ToList();
            if (said.Count == 0)
            {
                return;
            }

            double half = said.Sum(s => s.Of) / 2.0, page = said[^1].Size;
            foreach (var (size, of) in said)
            {
                half -= of;
                if (half <= 0)
                {
                    page = size;
                    break;
                }
            }

            for (int i = 0; i < readers.Length; i++)
            {
                var (size, of) = sizes[i];
                readers[i]?.Hold(of == 0 || Math.Abs(Math.Log(size / page)) < near + apart / Math.Sqrt(of) ? page : size);
            }
        }

        private static void All(RowReader?[] readers, Action<RowReader> read) => HostParallel.For(readers.Length, 1, (first, last) =>
        {
            for (int i = first; i < last; i++)
            {
                if (readers[i] is { } reader)
                {
                    read(reader);
                }
            }
        });

        // A row nothing is known of but its order: its letters evenly apart.
        private static ReferenceRow Unknown(WrittenRow row)
        {
            var at = new double[row.Letters.Length];
            for (int i = 1; i < at.Length; i++)
            {
                at[i] = at[i - 1] + (row.Letters[i].SpaceLeft ? 0.9 : 0.6);
            }

            return new ReferenceRow(new LetterShape?[at.Length], at, [.. at.Select(_ => (IReadOnlyList<LetterPart?>)[])]);
        }

        // The size written at: how tall the ink's pieces are against how tall the text's joined letters should be, half of
        // the ink being in taller ones; without a font, letters are taken to be 0.7 of the em tall.
        private double Size()
        {
            static double Middle(List<(double Height, double Ink)> pieces)
            {
                pieces.Sort();
                double half = pieces.Sum(p => p.Ink) / 2;
                foreach (var (height, ink) in pieces)
                {
                    half -= ink;
                    if (half <= 0)
                    {
                        return height;
                    }
                }

                return 0;
            }

            var written = Middle([.. page.Rows.SelectMany(r => r.Pieces).Select(p => ((double)page.Pieces.Boxes[p].Height, (double)page.Pieces.Areas[p]))]);
            var expected = new List<(double, double)>();
            for (int r = 0; r < rows.Count; r++)
            {
                var (letters, shapes) = (rows[r].Letters, _reference[r].Shapes);
                for (int i = 0; i < letters.Length;)
                {
                    double top = double.MinValue, bottom = double.MaxValue, ink = 0;
                    do
                    {
                        if (shapes[i] is { } shape)
                        {
                            (top, bottom, ink) = (Math.Max(top, shape.Top), Math.Min(bottom, shape.Bottom), ink + shape.Area);
                        }

                        i++;
                    }
                    while (i < letters.Length && letters[i].JoinsLeft);

                    if (ink > 0)
                    {
                        expected.Add((top - bottom, ink));
                    }
                }
            }

            double tall = expected.Count > 0 ? Middle(expected) : 0.7;
            return Math.Max(4, written / Math.Max(0.1, tall));
        }

        // Each text line with its line of ink. As many of one as of the other: in order; else the pairs, in order, that
        // agree most.
        private RowReader?[] Paired(double size)
        {
            RowReader Reader(int r, int k)
            {
                var reader = new RowReader(page, rows[r], page.Rows[k], cutting);
                reader.Expect(_reference[r].Shapes, _reference[r].At, _reference[r].Marks, settings.Reference is not null);
                reader.Fit(size);
                return reader;
            }

            int n = rows.Count, m = page.Rows.Count, apart = Math.Abs(n - m);
            var tried = new RowReader?[n * m];
            var pairs = new List<(int, int)>();
            for (int r = 0; r < n; r++)
            {
                for (int k = 0; k < m; k++)
                {
                    int off = n <= m ? k - r : r - k;
                    if (off >= (apart > 0 ? -1 : 0) && off <= (apart > 0 ? apart + 1 : 0))
                    {
                        pairs.Add((r, k));
                    }
                }
            }

            HostParallel.For(pairs.Count, 1, (first, last) =>
            {
                for (int i = first; i < last; i++)
                {
                    var (r, k) = pairs[i];
                    tried[r * m + k] = Reader(r, k);
                }
            });

            if (apart == 0)
            {
                return [.. Enumerable.Range(0, n).Select(r => tried[r * m + r])];
            }

            notes.Add($"the text has {n} lines and {m} lines of writing were found: each line of the text was given the writing that agrees with it most, in order");
            var cost = new double[(n + 1) * (m + 1)];
            var step = new byte[cost.Length];                                  // 1: a text line left out, 2: a line of ink, 3: paired
            for (int r = 0; r <= n; r++)
            {
                for (int k = 0; k <= m; k++)
                {
                    if (r == 0 && k == 0)
                    {
                        continue;
                    }

                    double best = double.MaxValue;
                    byte how = 0;
                    if (r > 0 && cost[(r - 1) * (m + 1) + k] + MissingRow < best)
                    {
                        (best, how) = (cost[(r - 1) * (m + 1) + k] + MissingRow, 1);
                    }

                    if (k > 0 && cost[r * (m + 1) + k - 1] + ExtraInk < best)
                    {
                        (best, how) = (cost[r * (m + 1) + k - 1] + ExtraInk, 2);
                    }

                    if (r > 0 && k > 0 && tried[(r - 1) * m + k - 1] is { } pair && cost[(r - 1) * (m + 1) + k - 1] + pair.Cost < best)
                    {
                        (best, how) = (cost[(r - 1) * (m + 1) + k - 1] + pair.Cost, 3);
                    }

                    (cost[r * (m + 1) + k], step[r * (m + 1) + k]) = (best, how);
                }
            }

            var readers = new RowReader?[n];
            for (int r = n, k = m; r > 0 || k > 0;)
            {
                byte how = step[r * (m + 1) + k];
                if (how == 3)
                {
                    readers[r - 1] = tried[(r - 1) * m + k - 1];
                }

                (r, k) = (how == 2 ? r : r - 1, how == 1 ? k : k - 1);
            }

            return readers;
        }

        // A letter that is a word by itself (a list's letter, a short form) is written as it is within a word or in its beginning
        // form with a stroke drawn out of it, and the text says the same of both: the one it clearly looks like is the one it is.
        // A font may itself draw the one alone and the other within a word, so the letter is set after one that does not join it.
        private void DrawOut(IEnumerable<RowReader?> readers)
        {
            const double Clearly = 1.3;
            if (!cutting || settings.Reference is not { } font || rows.SelectMany(r => r.Base.EnumerateRunes()).FirstOrDefault(r => ArabicPresentationForms.JoiningTypeOf(r.Value) == JoiningType.R) is not { Value: > 0 } before)
            {
                return;                                                        // letters written one by one are as they are meant
            }

            foreach (var reader in readers.OfType<RowReader>())
            {
                var (letters, shapes) = (reader.Row.Letters, _reference[reader.Row.Number - 1].Shapes);
                foreach (var found in reader.Found.OfType<ReadLetter>().Where(f => letters[f.Index] is { Lone: true, DrawnOut: false }))
                {
                    if (font.After(before.ToString(), letters[found.Index].Text) is { } within && font.DrawnOut(letters[found.Index]) is { } drawn)
                    {
                        // How alike they are, and how near in width: the grid of a letter says nothing of how wide it is.
                        var (own, box) = reader.Shape(found);
                        float[] grid = LetterGrid.Spread(own, LetterGrid.Columns);
                        double Near(LetterShape shape) => LetterGrid.Likeness(grid, shape.Spread) * Math.Exp(-Math.Abs(Math.Log(box.Width / reader.Size / Math.Max(0.05, shape.Width))));
                        if (Near(drawn) > Clearly * Near(within))
                        {
                            (letters[found.Index], shapes[found.Index]) = (letters[found.Index] with { Text = letters[found.Index].Text + "\u0640", DrawnOut = true }, drawn);
                        }
                    }
                }
            }
        }

        // What the page's letters look like, from those read surely, beside what the font says (weighed as `font` copies).
        private void Learn(IEnumerable<RowReader?> readers, int font, double least)
        {
            readers = [.. readers];
            DrawOut(readers);
            var copies = new Dictionary<(string, string?), List<(float[] Grid, double Width, double Top, double Bottom)>>();
            var other = new Dictionary<(string, string?), List<(float[] Grid, double Width, double Top, double Bottom)>>();        // those not sure, between sure letters
            foreach (var reader in readers.OfType<RowReader>())
            {
                foreach (var letter in reader.Found.OfType<ReadLetter>().Where(l => l.Quality >= 0.8))
                {
                    bool sure = Confidence(letter) >= least;
                    if (!sure && letter.Around < 0.6)
                    {
                        continue;
                    }

                    var (grid, box) = reader.Shape(letter);
                    var label = reader.Row.Letters[letter.Index];
                    var to = sure ? copies : other;
                    if (!to.TryGetValue((label.Text, label.Form), out var list))
                    {
                        to[(label.Text, label.Form)] = list = [];
                    }

                    double foot = reader.Line.Row(box.X + box.Width / 2.0);
                    list.Add((grid, box.Width / reader.Size, (foot - box.Y) / reader.Size, (foot - box.Bottom) / reader.Size));
                }
            }

            // A letter or sign that none of its copies looks like the font's, between letters that are sure: where its copies look
            // like each other it is the page's own shape of it (a full stop above the line, another shape of a letter), and the
            // font's says nothing of it.
            var own = new HashSet<(string, string?)>();
            foreach (var (key, list) in other.Where(o => font > 0 && o.Value.Count >= 3 && !copies.ContainsKey(o.Key)))
            {
                var spread = list.Select(c => LetterGrid.Spread(c.Grid, LetterGrid.Columns)).ToList();
                double[] alike = [.. spread.Select((a, i) => InkShapes.Median([.. spread.Where((_, k) => k != i).Select(b => LetterGrid.Likeness(a, b))]))];
                if (InkShapes.Median(alike) >= 0.5)
                {
                    double most = 0.8 * InkShapes.Median(alike);
                    copies[key] = [.. list.Where((_, i) => alike[i] >= most)];
                    own.Add(key);
                }
            }

            _learned.Clear();
            for (int r = 0; r < rows.Count; r++)
            {
                var given = _reference[r];
                var shapes = (LetterShape?[])given.Shapes.Clone();
                for (int i = 0; i < shapes.Length; i++)
                {
                    var key = (rows[r].Letters[i].Text, rows[r].Letters[i].Form);
                    if (!copies.ContainsKey(key) && font > 0 && Plain(key.Text) is { } plain && copies.ContainsKey((plain, key.Form)))
                    {
                        key = (plain, key.Form);                               // a letter with a mark over or under it: the letter's own body
                    }

                    if (copies.TryGetValue(key, out var list) && (font == 0 || shapes[i] is not null && list.Count >= 2))
                    {
                        shapes[i] = _learned.TryGetValue((key, given.Shapes[i]), out var done) ? done : _learned[(key, given.Shapes[i])] = Mean(list, shapes[i], own.Contains(key) ? 0 : font);
                    }
                }

                var at = (double[])given.At.Clone();
                if (font == 0)
                {
                    for (int i = 1; i < at.Length; i++)
                    {
                        at[i] = at[i - 1] + (shapes[i - 1]?.Width ?? 0.5) + (rows[r].Letters[i].SpaceLeft ? 0.4 : 0.1);
                    }
                }

                _expected[r] = given with { Shapes = shapes, At = at };
            }

            foreach (var reader in readers.OfType<RowReader>())
            {
                var expected = _expected[reader.Row.Number - 1];
                reader.Expect(expected.Shapes, expected.At, expected.Marks, settings.Reference is not null);
            }
        }

        // The letter a character with a mark of its own is written with (an alef with its hamza is an alef), by Unicode's
        // decomposition; null for a character that is none.
        private static string? Plain(string text)
        {
            string apart = UnicodeNormalization.Normalize(text, NormalizationForm.FormD);
            return text.Length == 1 && apart.Length > 1 ? apart[..1] : null;
        }

        private readonly Dictionary<((string, string?), LetterShape?), LetterShape> _learned = [];
        private readonly ReferenceRow[] _expected = new ReferenceRow[rows.Count];

        private static LetterShape Mean(List<(float[] Grid, double Width, double Top, double Bottom)> copies, LetterShape? font, int weight)
        {
            weight = font is null ? 0 : weight;
            double all = copies.Count + weight;
            var grid = new float[LetterGrid.Rows * LetterGrid.Columns];
            for (int i = 0; i < grid.Length; i++)
            {
                double sum = weight > 0 ? weight * font!.Grid[i] : 0;
                foreach (var copy in copies)
                {
                    sum += Math.Min(1, copy.Grid[i]);
                }

                grid[i] = (float)(sum / all);
            }

            double Of(Func<(float[] Grid, double Width, double Top, double Bottom), double> copy, double font) => (copies.Sum(copy) + weight * font) / all;
            double left = font?.Left ?? 0;
            return new LetterShape
            {
                Left = left, Right = left + Of(c => c.Width, font?.Width ?? 0), Top = Of(c => c.Top, font?.Top ?? 0), Bottom = Of(c => c.Bottom, font?.Bottom ?? 0), Grid = grid,
                Parts = font?.Parts ?? [], Bodies = font?.Bodies ?? 1, LeftEdge = font?.LeftEdge ?? 0, RightEdge = font?.RightEdge ?? 0, Area = font?.Area ?? 0,
            };
        }

        // Letters found without a dot or stroke that the font has apart from them. Where nearly all of a letter's copies are, the
        // page is written so (a final yeh without its dots, an alef without its hamza); where others have it, something of these is missing.
        private static void Bare(RowReader?[] readers)
        {
            const double Nearly = 0.8;
            const int Few = 3;
            foreach (var copies in readers.OfType<RowReader>().SelectMany(r => r.Found.OfType<ReadLetter>().Select(l => (Label: r.Row.Letters[l.Index], Letter: l))).GroupBy(c => (c.Label.Text, c.Label.Form)))
            {
                int bare = copies.Count(c => c.Letter.Bare), all = copies.Count();
                if (bare < Few || bare < Nearly * all)
                {
                    foreach (var (_, letter) in copies.Where(c => c.Letter.Bare))
                    {
                        RowReader.MindBare(letter);
                    }
                }
            }
        }

        // How much each letter found looks like what it is taken for, and like the page's other letters.
        private void Judge(RowReader?[] readers, bool known)
        {
            var shapes = new Dictionary<(string, string?), LetterShape>();
            for (int r = 0; r < rows.Count; r++)
            {
                var expected = _expected[r] ?? _reference[r];
                for (int i = 0; i < expected.Shapes.Length; i++)
                {
                    if (expected.Shapes[i] is { } shape)
                    {
                        shapes.TryAdd((rows[r].Letters[i].Text, rows[r].Letters[i].Form), shape);
                    }
                }
            }

            var each = shapes.ToArray();
            foreach (var (_, shape) in each)
            {
                _ = shape.Spread;                                              // made once, before several rows read it
            }

            Bare(readers);

            // Without a font a letter is compared with its other copies, never with itself.
            var copies = new Dictionary<(string, string?), List<(ReadLetter Letter, float[] Grid)>>();
            if (!known)
            {
                foreach (var reader in readers.OfType<RowReader>())
                {
                    foreach (var letter in reader.Found.OfType<ReadLetter>())
                    {
                        var label = reader.Row.Letters[letter.Index];
                        if (!copies.TryGetValue((label.Text, label.Form), out var list))
                        {
                            copies[(label.Text, label.Form)] = list = [];
                        }

                        list.Add((letter, LetterGrid.Spread(reader.Shape(letter).Grid, LetterGrid.Columns)));
                    }
                }
            }

            All(readers, reader =>
            {
                foreach (var letter in reader.Found.OfType<ReadLetter>())
                {
                    var label = reader.Row.Letters[letter.Index];
                    var key = (label.Text, label.Form);
                    float[] grid = LetterGrid.Spread(reader.Shape(letter).Grid, LetterGrid.Columns);
                    double alike = double.NaN;
                    if (known)
                    {
                        alike = shapes.TryGetValue(key, out var shape) ? LetterGrid.Likeness(grid, shape.Spread) : double.NaN;
                    }
                    else if (copies[key] is { Count: > 1 } same)
                    {
                        alike = InkShapes.Median([.. same.Where(c => !ReferenceEquals(c.Letter, letter)).Select(c => LetterGrid.Likeness(grid, c.Grid))]);
                    }

                    // The other letters: their characters' own, a character's other forms being neither right nor wrong.
                    double sum = 0;
                    int count = 0, under = 0;
                    if (known)
                    {
                        foreach (var (other, shape) in each)
                        {
                            if (other.Item1 != label.Text)
                            {
                                double like = LetterGrid.Likeness(grid, shape.Spread);
                                (sum, count, under) = (sum + like, count + 1, under + (like < alike ? 1 : 0));
                            }
                        }
                    }
                    else
                    {
                        foreach (var (other, list) in copies)
                        {
                            if (other.Item1 != label.Text)
                            {
                                double like = LetterGrid.Likeness(grid, list[0].Grid);
                                (sum, count, under) = (sum + like, count + 1, under + (like < alike ? 1 : 0));
                            }
                        }
                    }

                    (letter.Likeness, letter.Others, letter.Rank) = (alike, count > 0 ? sum / count : 0, count > 0 ? (double)under / count : 1);
                }

                // The letters beside it in the line, the nearer the more; what was not found counts against them.
                for (int i = 0; i < reader.Found.Length; i++)
                {
                    if (reader.Found[i] is { } letter)
                    {
                        double sum = 0, all = 0;
                        for (int k = Math.Max(0, i - 3); k <= Math.Min(reader.Found.Length - 1, i + 3); k++)
                        {
                            if (k != i && !(reader.Found[k] is { } near && double.IsNaN(near.Likeness)))
                            {
                                double weight = 1.0 / Math.Abs(k - i);
                                (sum, all) = (sum + weight * (reader.Found[k] is { } beside ? Alike(beside) : 0), all + weight);
                            }
                        }

                        letter.Around = all > 0 ? sum / all : double.IsNaN(letter.Likeness) ? 0.5 : Alike(letter);
                    }
                }
            });
        }

        // Rows whose ink fits their own letters no better than others are another text's: each row and the page scored
        // against chance, a page under the setting left out whole, a row far under what its page leads one to expect alone.
        private void Agree(RowReader?[] readers, bool known, Dictionary<int, string> lost)
        {
            var fits = new double[rows.Count];
            var (whole, count) = known ? Decoys(readers, fits) : Copies(readers, fits);
            if (count < 6)
            {
                notes.Add(known ? "the reference font lacks the text's letters: nothing tells whether the writing is the text"
                    : $"too few characters are written more than once to check the text against the writing: give a font of the script ({ReferenceKey}=FONT.ttf)");
                return;
            }

            var all = readers.OfType<RowReader>().ToList();
            double page = (whole + Ranks(all, out _)) / 2;
            bool agrees = page >= settings.Agreement;
            notes.Add(string.Create(CultureInfo.InvariantCulture,
                $"the writing {(agrees ? "agrees" : "does not agree")} with the text ({page:0.0}; {AgreementKey} asks for {settings.Agreement:0.0}){(agrees ? "" : count < 30 ? ": is it this page's text? So few letters say little: give more of them, or a lower agreement" : ": is it this page's text?")}"));
            if (!agrees)
            {
                foreach (var row in rows)
                {
                    lost[row.Number] = "the page's writing does not agree with its text";
                }

                return;
            }

            foreach (var reader in all)
            {
                double own = (fits[reader.Row.Number - 1] + Ranks([reader], out int letters)) / 2;
                if (letters > 0 && own < settings.LineAgreement * page * Math.Sqrt((double)letters / count))
                {
                    lost[reader.Row.Number] = "its line's writing does not agree with the text";
                }
            }
        }

        // How high the ink ranks its own letters among the others, in standard deviations from chance (ranks spread evenly
        // from 0 to 1, whose deviation is 1/sqrt(12)).
        private static double Ranks(List<RowReader> of, out int count)
        {
            double sum = 0;
            count = 0;
            foreach (var letter in of.SelectMany(r => r.Found.OfType<ReadLetter>()).Where(l => !double.IsNaN(l.Likeness)))
            {
                (sum, count) = (sum + letter.Rank, count + 1);
            }

            return count > 0 ? (sum / count - 0.5) * Math.Sqrt(12.0 * count) : 0;
        }

        // With a font: each row's ink matched with its own letters and with rows of other letters of the page's in their
        // places; how far under the others' its cost is, in their standard deviations, for each row and for the page.
        private (double Page, int Letters) Decoys(RowReader?[] readers, double[] fits)
        {
            const int Tries = 24;
            var pools = new Dictionary<string, List<(string Text, LetterShape Shape, IReadOnlyList<LetterPart?> Marks)>>();
            for (int r = 0; r < rows.Count; r++)
            {
                for (int i = 0; i < rows[r].Letters.Length; i++)
                {
                    var letter = rows[r].Letters[i];
                    if (_reference[r].Shapes[i] is { } shape)
                    {
                        if (!pools.TryGetValue(letter.Form ?? "", out var pool))
                        {
                            pools[letter.Form ?? ""] = pool = [];
                        }

                        pool.Add((letter.Text, shape, _reference[r].Marks[i]));
                    }
                }
            }

            var costs = new double[rows.Count * Tries];
            All(readers, reader =>
            {
                int r = reader.Row.Number - 1;
                for (int k = 0; k < Tries; k++)
                {
                    costs[r * Tries + k] = reader.CostOf(Other(rows[r], _reference[r], pools, 31 * r + k));
                }

                fits[r] = Under(costs.AsSpan(r * Tries, Tries), reader.Cost);
            });

            // The page: its rows' costs, each weighed by its letters, summed in the rows' order.
            var page = new double[Tries];
            double own = 0;
            int letters = 0;
            foreach (var reader in readers.OfType<RowReader>())
            {
                int r = reader.Row.Number - 1, held = _reference[r].Shapes.Count(s => s is not null);
                (own, letters) = (own + held * reader.Cost, letters + held);
                for (int k = 0; k < Tries; k++)
                {
                    page[k] += held * costs[r * Tries + k];
                }
            }

            return (Under(page, own), letters);

            static double Under(ReadOnlySpan<double> others, double own)
            {
                double sum = 0, squares = 0;
                foreach (double cost in others)
                {
                    sum += cost;
                }

                double mean = sum / others.Length;
                foreach (double cost in others)
                {
                    squares += (cost - mean) * (cost - mean);
                }

                return (mean - own) / Math.Max(1e-6, Math.Sqrt(squares / others.Length));
            }
        }

        // Without a font: how much more letters look like their own copies than like others, on average, in standard
        // deviations of that average.
        private static (double Page, int Letters) Copies(RowReader?[] readers, double[] fits)
        {
            static List<double> Margins(IEnumerable<RowReader> of) =>
                [.. of.SelectMany(r => r.Found.OfType<ReadLetter>()).Where(l => !double.IsNaN(l.Likeness)).Select(l => l.Likeness - l.Others)];
            var all = Margins(readers.OfType<RowReader>());
            if (all.Count == 0)
            {
                return (0, 0);
            }

            double mean = all.Average(), spread = Math.Max(1e-6, Math.Sqrt(all.Average(m => (m - mean) * (m - mean))));
            foreach (var reader in readers.OfType<RowReader>())
            {
                var own = Margins([reader]);
                fits[reader.Row.Number - 1] = own.Count > 0 ? own.Average() / spread * Math.Sqrt(own.Count) : 0;
            }

            return (mean / spread * Math.Sqrt(all.Count), all.Count);
        }

        // A row with another of the page's letters in each place, of the same joining form, as far apart as its own are.
        private static ReferenceRow Other(WrittenRow row, ReferenceRow given, Dictionary<string, List<(string Text, LetterShape Shape, IReadOnlyList<LetterPart?> Marks)>> pools, int seed)
        {
            var shapes = new LetterShape?[given.Shapes.Length];
            var at = new double[shapes.Length];
            var marks = new IReadOnlyList<LetterPart?>[shapes.Length];
            uint state = (uint)seed * 2654435761u + 1;
            for (int i = 0; i < shapes.Length; i++)
            {
                (shapes[i], marks[i]) = (given.Shapes[i], given.Marks[i]);
                if (shapes[i] is not null)
                {
                    var pool = pools[row.Letters[i].Form ?? ""];
                    for (int tried = 0; tried < 8; tried++)
                    {
                        state = state * 1664525u + 1013904223u;
                        var other = pool[(int)((state >> 8) % (uint)pool.Count)];
                        if (other.Text != row.Letters[i].Text)
                        {
                            (shapes[i], marks[i]) = (other.Shape, other.Marks);
                            break;
                        }
                    }
                }

                if (i > 0)
                {
                    double gap = given.At[i] + (given.Shapes[i]?.Left ?? 0) - given.At[i - 1] - (given.Shapes[i - 1]?.Right ?? 0);
                    at[i] = at[i - 1] + (shapes[i - 1]?.Right ?? 0) + gap - (shapes[i]?.Left ?? 0);
                }
            }

            return new ReferenceRow(shapes, at, marks);
        }

        // How much a letter looks like what it is taken for, and more than like others.
        private static double Alike(ReadLetter letter) => 0.55 * Math.Clamp((letter.Likeness - 0.15) / 0.35, 0, 1) + 0.45 * Math.Clamp((letter.Rank - 0.4) / 0.55, 0, 1);

        // How sure a letter is: by its own looks and by its neighbours', with everything of it found. One written a single
        // time with no font to compare it with has its neighbours alone.
        private static double Confidence(ReadLetter letter) => letter.Quality * (double.IsNaN(letter.Likeness) ? 0.75 * letter.Around : 0.6 * Alike(letter) + 0.4 * letter.Around);

        // The glyphs in the text's order, and what has none.
        private FoundGlyphs Given(RowReader?[] readers, Dictionary<int, string> lost, ImageData? straight)
        {
            var glyphs = new List<LabelledGlyph>();
            var left = new List<GlyphLeftOut>();
            foreach (var row in rows)
            {
                var reader = readers[row.Number - 1];
                string? why = reader is null ? "no line of writing was found for its line" : lost.GetValueOrDefault(row.Number);
                left.AddRange(Skipped(row));
                foreach (var (letter, i) in row.Letters.Select((l, i) => (l, i)).OrderBy(l => l.l.Start))
                {
                    string where = $" (line {row.Number})";
                    var found = why is null ? reader!.Found[i] : null;
                    double sure = found is null ? 0 : Confidence(found);
                    string? own = why ?? (letter.DrawnOut ? "on the page it is its beginning form with a stroke drawn out of it, not the letter alone" : found is null ? reader!.Why[i] : sure < settings.Confidence ? Unsure(found) : null);
                    if (own is not null)
                    {
                        left.Add(new GlyphLeftOut(letter.DrawnOut ? letter.Text[..^1] : letter.Text, letter.Form, own + where));
                        left.AddRange(letter.Marks.Select(m => new GlyphLeftOut(m, null, (found is null ? own : "its letter is not sure") + where)));
                        continue;
                    }

                    glyphs.Add(Beside(Glyph(reader!, letter.Text, letter.Form, found!.Body, found.Dots, found.Region, sure, found.Doubt, found.Cut ? (found.X0 > found.Region.X ? found.X0 : int.MinValue, found.X1 < found.Region.Right ? found.X1 : int.MaxValue) : null), reader!, i));
                    for (int m = 0; m < letter.Marks.Count; m++)
                    {
                        if (found.Marks[m].Count > 0 && sure * found.Sure[m] >= settings.Confidence)
                        {
                            glyphs.Add(Glyph(reader!, letter.Marks[m], null, [], found.Marks[m], found.Region, sure * found.Sure[m], null));
                        }
                        else
                        {
                            left.Add(new GlyphLeftOut(letter.Marks[m], null, (settings.Reference is null ? "marks are told from dots by a reference font" : !settings.Reference.Has(letter.Marks[m]) ? "the reference font lacks it"
                                : found.Marks[m].Count > 0 ? "the mark over or under its letter does not look enough like it" : "no ink of its own was found for it") + where));
                        }
                    }
                }
            }

            return new FoundGlyphs(glyphs, left) { Notes = notes, Straightened = straight };
        }

        // The glyph with its neighbours on its line, those found and not joined to it.
        private LabelledGlyph Beside(LabelledGlyph glyph, RowReader reader, int index)
        {
            var letters = reader.Row.Letters;
            GlyphNeighbour? At(int other, bool joined, bool space)
            {
                if (joined || (uint)other >= (uint)letters.Length || reader.Found[other] is not { } found)
                {
                    return null;
                }

                bool touches = found.Cut && reader.Found[index]!.Cut && found.Region == reader.Found[index]!.Region;
                if (!touches && Confidence(found) < settings.Confidence)
                {
                    return null;
                }

                var (x0, x1) = Sides(found);
                var (own0, own1) = Sides(reader.Found[index]!);
                return new GlyphNeighbour(letters[other].Text, letters[other].Form, other < index ? own0 - x1 : x0 - own1, space) { Touches = touches };
            }

            // Where a letter's ink starts and ends across the page.
            (int X0, int X1) Sides(ReadLetter letter)
            {
                int x0 = int.MaxValue, x1 = int.MinValue;
                foreach (var run in letter.Body.Concat(letter.Dots.SelectMany(p => page.Pieces.Runs(p).ToArray())))
                {
                    int by = page.Shift(run.Y);
                    (x0, x1) = (Math.Min(x0, run.X0 - by), Math.Max(x1, run.X1 - by));
                }

                return (x0, x1);
            }

            var own = letters[index];
            return glyph with { Bare = reader.Found[index]!.Bare, Loose = reader.Found[index]!.Loose, Parts = reader.Found[index]!.Parts, Left = At(index - 1, own.JoinsLeft, own.SpaceLeft), Right = At(index + 1, own.JoinsRight, index + 1 < letters.Length && letters[index + 1].SpaceLeft) };
        }

        // How far a letter's soft edge is followed, a share of the em, and the ink that is the page's grain, 0 to 255.
        private const double SoftEdge = 0.08;
        private const byte Faintest = 6;

        private static readonly (int X, int Y)[] Around = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];

        // Ink cut to the rows and columns that have any.
        private static PixelBox Fitted(ref float[] ink, PixelBox box)
        {
            int x0 = box.Width, x1 = 0, y0 = box.Height, y1 = 0;
            for (int i = 0; i < ink.Length; i++)
            {
                if (ink[i] > 0)
                {
                    (x0, x1, y0, y1) = (Math.Min(x0, i % box.Width), Math.Max(x1, i % box.Width + 1), Math.Min(y0, i / box.Width), Math.Max(y1, i / box.Width + 1));
                }
            }

            var fitted = new PixelBox(box.X + x0, box.Y + y0, x1 - x0, y1 - y0);
            var own = new float[fitted.Width * fitted.Height];
            for (int y = 0; y < fitted.Height; y++)
            {
                ink.AsSpan((y0 + y) * box.Width + x0, fitted.Width).CopyTo(own.AsSpan(y * fitted.Width));
            }

            ink = own;
            return fitted;
        }

        private string Unsure(ReadLetter letter) => letter.Doubt ?? (double.IsNaN(letter.Likeness) ? (settings.Reference is null ? "it is written once: nothing tells whether its ink is it" : "the reference font lacks it") : letter.Likeness - letter.Others < 0.02 ? "its ink looks no more like it than like other letters" : "its ink looks too little like it");

        // How dark each line's ink gets: a faint line's letters are as dark as the others'. A line of few letters goes by the page.
        private readonly Dictionary<int, byte> _tones = [];

        private byte Tone(RowReader reader)
        {
            if (!_tones.TryGetValue(reader.Row.Number, out byte tone))
            {
                _tones[reader.Row.Number] = tone = page.DarkestOf(reader.Found.Count(l => l is not null) < 6 ? page.Rows.SelectMany(r => r.Pieces) : reader.Ink.Pieces);
            }

            return tone;
        }

        // A found letter's or mark's ink as a glyph. `cut`: the columns its body was cut at, where it runs on into its neighbours.
        private LabelledGlyph Glyph(RowReader reader, string text, string? form, List<InkRun> body, List<int> parts, PixelBox region, double sure, string? doubt, (int X0, int X1)? cut = null)
        {
            int x0 = int.MaxValue, y0 = int.MaxValue, x1 = 0, y1 = 0;
            void Reach(InkRun run)
            {
                int by = page.Shift(run.Y);                                    // where it stood before the slant was taken out
                (x0, y0, x1, y1) = (Math.Min(x0, run.X0 - by), Math.Min(y0, run.Y), Math.Max(x1, run.X1 - by), Math.Max(y1, run.Y + 1));
            }

            var runs = new List<(InkRun Run, bool Body)>([.. body.Select(r => (r, true)), .. parts.SelectMany(p => page.Pieces.Runs(p).ToArray()).Select(r => (r, false))]);
            runs.ForEach(r => Reach(r.Run));

            // With room for its soft edge: the ink under the level that counts, falling off around what does. Without it a
            // letter looks sharper and lighter than it was scanned.
            int soft = Math.Max(1, (int)Math.Ceiling(SoftEdge * reader.Size));
            (x0, y0, x1, y1) = (x0 - soft, Math.Max(0, y0 - soft), x1 + soft, Math.Min(page.Height, y1 + soft));
            var box = new PixelBox(x0, y0, x1 - x0, y1 - y0);
            var ink = new float[box.Width * box.Height];
            float scale = 1f / Tone(reader);
            int At(int x, int y) => (y - box.Y) * box.Width + x - page.Shift(y) - box.X;
            var edge = new List<(int X, int Y, bool Body)>();
            foreach (var (run, own) in runs)
            {
                for (int x = run.X0; x < run.X1; x++)
                {
                    ink[At(x, run.Y)] = Math.Min(1f, page.Ink[run.Y * page.Width + x] * scale);
                    edge.Add((x, run.Y, own));
                }
            }

            for (int step = 0; step < soft && edge.Count > 0; step++)
            {
                var next = new List<(int X, int Y, bool Body)>();
                foreach (var (x, y, own) in edge)
                {
                    byte here = page.Ink[y * page.Width + x];
                    for (int k = 0; k < 8; k++)
                    {
                        int u = x + Around[k].X, v = y + Around[k].Y;
                        if ((uint)u >= (uint)page.Width || v < box.Y || v >= box.Bottom || own && cut is { } sides && (u < sides.X0 || u >= sides.X1))
                        {
                            continue;
                        }

                        // Only downhill: where it rises again is a neighbour's edge.
                        byte there = page.Ink[v * page.Width + u];
                        int at = At(u, v);
                        if (there >= page.Level || there > here || there < Faintest || (uint)(u - page.Shift(v) - box.X) >= (uint)box.Width || ink[at] > 0)
                        {
                            continue;
                        }

                        ink[at] = Math.Min(1f, there * scale);
                        next.Add((u, v, own));
                    }
                }

                edge = next;
            }

            // No more room than the ink takes.
            box = Fitted(ref ink, box);

            // Its region leans with the hand: the corners' places.
            int upper = page.Shift(region.Y), lower = page.Shift(region.Bottom);
            int left = Math.Clamp(region.X - Math.Max(upper, lower), 0, page.Width - 1), right = Math.Clamp(region.Right - Math.Min(upper, lower), left + 1, page.Width);
            region = new PixelBox(left, region.Y, right - left, region.Height).Union(box);
            double line = reader.Line.Row(box.X + box.Width / 2.0 + page.Shift((int)reader.Line.At));
            return new LabelledGlyph(text, form, new GlyphCoverage(ink, box.Width, box.Height), box, region, (float)line, (float)reader.Size)
            {
                Confidence = (float)Math.Clamp(sure, 0, 1), Doubt = sure < 0.6 ? doubt ?? "its ink looks only a little like the letter" : doubt,
            };
        }
    }
}
