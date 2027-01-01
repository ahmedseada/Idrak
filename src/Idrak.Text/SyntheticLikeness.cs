// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Imaging;

namespace Idrak.Text;

/// <summary>
/// Synthetic pages drawn like measured ones (<see cref="SyntheticPageOptions.Like"/>): each page takes one of the pages kept
/// whole in the statistics that hold text, as often as the pages it stands for, and every measure of that
/// page writes the settings that draw one like it (<see cref="IPageMeasure.Set"/>). So a page gets its size with its text's
/// size, its spacing with its font, its look with its paper, as they were found together. What is given by hand
/// (<see cref="Given"/>) wins; what the statistics do not say (<see cref="Missing"/>) is drawn as without them.
/// </summary>
/// <param name="Statistics">The statistics of the pages to be like (<c>idrak data measure</c> writes them).</param>
public sealed record SyntheticLikeness(PageStatistics Statistics)
{
    private readonly float _mostDpi = 300;

    /// <summary>The statistics of the pages to be like.</summary>
    /// <exception cref="ArgumentException">They keep no whole page.</exception>
    public PageStatistics Statistics { get; init; } = (Statistics ?? throw new ArgumentNullException(nameof(Statistics))).Samples.Count > 0 ? Statistics
        : throw new ArgumentException("Pages are drawn like the pages kept whole in the statistics, and these keep none (idrak data measure --keep).", nameof(Statistics));

    /// <summary>
    /// The settings given by hand, which the statistics do not change: "layout", "scan", "shapes", "grey", "dpi", "fonts" (any of
    /// the fonts, whatever the pages named) and the page settings by their keys ("size", "margin"; <see cref="SyntheticPages.StyleKeys"/>).
    /// </summary>
    public IReadOnlySet<string> Given { get; init; } = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

    /// <summary>The highest resolution a page is drawn at, however high its own was (300 dots per inch): a page of twice the resolution takes four times the memory.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not from 1 to 9600.</exception>
    public float MostDpi
    {
        get => _mostDpi;
        init => _mostDpi = value is >= 1f and <= 9600f ? value : throw new ArgumentOutOfRangeException(nameof(MostDpi), value, "A resolution is 1 to 9600 dots per inch.");
    }

    /// <summary>The measures that set how pages are drawn and are not in the statistics (a file made before they were): what they set is drawn as without the statistics.</summary>
    public IReadOnlyList<string> Missing => [.. PageMeasures.Names.Where(n => PageMeasures.Get(n).Sets.Count > 0 && Statistics.Measure(n) is null)];

    /// <summary>Whether the statistics say what shapes the pages have. Where they do not, pages composed like them have none: no rule, table, emblem or stamp.</summary>
    public bool KnowsShapes => Statistics.Measures.Any(m => PageMeasures.Find(m.Name) is { } measure && measure.Sets.Any(s => s.StartsWith("--shapes", StringComparison.OrdinalIgnoreCase)));

    /// <summary>The measures in the statistics that are not registered here: they set nothing.</summary>
    public IReadOnlyList<string> Unregistered => [.. Statistics.Measures.Select(m => m.Name).Where(n => PageMeasures.Find(n) is null)];

    // The number a page's draw of a measured page is hashed with (SyntheticPages.PageSeed), apart from its other draws.
    private const int LikeDraw = unchecked((int)0x517C_C1B7);

    // The characters a font's width is compared by, and those of the text ahead that a font has to show, at most.
    private const int Compared = 200, Shown = 2000;

    // The layout a composed page is drawn by: text steps for its text, the measured page's shapes with them.
    private const string ShapesLayout = "shapes";

    // The paper of a page whose ground is not known (a scan's is its look's).
    private const string White = "ffffff";

    /// <summary>Whether pages are composed like the measured ones, and not drawn by a layout, parts or shapes given by hand (their text settings alone are the measured ones').</summary>
    internal bool Composes(SyntheticPageOptions options) => !Given.Contains("layout") && !Given.Contains("shapes") && ReferenceEquals(options.Parts, SyntheticPageParts.Empty);

    // The options one page is drawn with: those of the run, changed as a measured page says, and the page composed from as
    // much of `text` as it holds, `number` where the measured page has its own. `drawn` says what was made of it.
    internal SyntheticPageOptions For(SyntheticPageOptions options, TextFlow text, int seed, int number, out Drawing drawn)
    {
        var random = new Random(SyntheticPages.PageSeed(seed, LikeDraw, 0));
        var sample = Pick(random);
        double? own = sample.Of(PageMeasures.Page) is { Count: > 0 } page && page.Value(0, "dpi") is { IsNumber: true } measured ? measured.Number : null;
        float dpi = Given.Contains("dpi") || own is null ? options.DocumentDpi : (float)Math.Min(own.Value, MostDpi);
        string ahead = text.Ahead(Shown), some = ahead.Length > Compared ? ahead[..Compared] : ahead;
        bool rightToLeft = TextLayout.IsRightToLeft(some);
        some = text.Compared(some, rightToLeft);
        var faces = Showing(options.Style.Fonts, ahead);
        // A page with bold lines among others has the others in a font that is not bold itself.
        var usual = faces;
        if (HasBold(sample) && faces.Where(f => FontLikeness.WeightOf(f) < Bold).ToList() is { Count: > 0 } light)
        {
            usual = light;
        }

        var chance = usual.Count == 0 ? null : usual[random.Next(usual.Count)];
        var choices = new Dictionary<(string?, int?, bool?), FontChoice?>();
        FontChoice? Choice(PageLikenessFont? wanted)
        {
            if (wanted is null || faces.Count == 0)
            {
                return null;
            }

            // The run's own choice of a font has the page's weights in it where it has them.
            var asked = Given.Contains("fonts") || wanted.Family is null ? wanted with { Family = chance!.Family is { Length: > 0 } family ? family : wanted.Family } : wanted;
            var key = (asked.Family, asked.Weight, asked.Slanted);
            if (!choices.TryGetValue(key, out var choice))
            {
                choices[key] = choice = FontLikeness.Choose(asked, faces, some);
            }

            return choice;
        }

        var like = new PageLikeness(sample, random, dpi / 72f) { Text = some, Faces = wanted => Choice(wanted)?.Face ?? chance, RightToLeft = rightToLeft };

        // In the measures' order: one may read what those before it set.
        foreach (string name in PageMeasures.Names)
        {
            if (sample.Of(name) is { Why: null } rows)
            {
                PageMeasures.Get(name).Set(rows, like);
            }
        }

        // What each setting was, given by hand first.
        var style = options.Style;
        double? Setting(string key) => Given.Contains(key) ? null : like.Setting(key);
        string layout = like.Layout is { } said && !Given.Contains("layout") ? said : options.Layouts[random.Next(options.Layouts.Count)], shapes = "none";
        ComposedPage? composed = null;
        List<ComposedKind> kinds = [];
        if (Composes(options) && like.Face is { } main)
        {
            // The kinds of text, the body first: the one of its size that most is set in.
            float Between((float Min, float Max) range) => range.Min + (float)random.NextDouble() * (range.Max - range.Min);
            // A style's sizes are meant for a page of its own width: on one of more pixels, a finer scan's, they are as much larger.
            double finer = !Given.Contains("size") && Setting("width") is { } pixels ? pixels / style.Width : 1;
            double size = Setting("size") ?? Between(style.BodySize) * finer, spacing = Setting("spacing") ?? Between(style.LineSpacing);
            double was = like.Setting("size") ?? size;                         // a size given by hand scales every kind of text
            foreach (var (key, chosen) in new[] { ("size", Math.Clamp(size, 4, 400)), ("spacing", spacing) })
            {
                if (like.Setting(key) is null && !Given.Contains(key))
                {
                    like.Page(key, chosen);                                    // what nothing measured says is drawn as it was worked out here
                }
            }

            float ground = Lightness(Colour(Given.Contains("paper") && style.Options.TryGetValue("paper", out var asked) ? asked : like.PageSettings.FirstOrDefault(p => p.Key == "paper").Value));
            foreach (var kind in like.Fonts)
            {
                if (kind.Colour is { } painted && kinds.Count + like.Fonts.Count > 1 && Math.Abs(Lightness(painted) - ground) < LeastContrast)
                {
                    continue;                                                  // white on a dark fill: nothing on the page's own ground
                }

                var choice = Choice(kind);
                kinds.Add(new ComposedKind(kind, choice?.Face ?? main, choice?.Named == true, new PageParagraph { Font = choice?.Face ?? main, Size = (float)Math.Clamp((kind.Size ?? was) * size / was, 4, 400), Colour = Given.Contains("ink") ? null : kind.Colour }));
            }

            int body = kinds.FindIndex(k => Math.Abs((k.Style.Size ?? size) / size - 1) <= 0.1);
            if (body > 0)
            {
                var most = kinds[body];
                kinds.RemoveAt(body);
                kinds.Insert(0, most);
            }

            if (kinds.Count == 0 || body < 0)
            {
                kinds.Insert(0, new ComposedKind(null, main, false, new PageParagraph { Font = main, Size = (float)size }));
            }

            // An image names no fonts, and tells its bold lines by their strokes: they come in the page's own font, bold.
            if (like.Paragraphs.Any(p => p.Weight >= Bold) && !kinds.Exists(k => k.Measured?.Weight >= Bold))
            {
                var wanted = new PageLikenessFont(kinds[0].Measured?.Family ?? kinds[0].Face.Family, 700, null, 0);
                var heavy = Choice(wanted) is { Named: true } family && FontLikeness.WeightOf(family.Face) >= Bold ? family.Face : null;
                if (heavy is null)
                {
                    // (A font without a bold face: a title is as often set in another one.)
                    var others = faces.Where(f => FontLikeness.WeightOf(f) >= Bold).ToList();
                    heavy = others.Count > 0 ? others[random.Next(others.Count)] : null;
                }

                if (heavy is not null)
                {
                    kinds.Add(new ComposedKind(wanted, heavy, false, kinds[0].Style with { Font = heavy }));
                }
            }

            // On a ground nothing of its text is readable on, the text takes the other end of the scale.
            if (kinds[0].Style.Colour is null && ground < 0.5f)
            {
                kinds[0] = kinds[0] with { Style = kinds[0].Style with { Colour = (1, 1, 1) } };
            }

            var set = new TextStyle(kinds[0].Face, (float)size)
            {
                LineSpacing = (float)spacing, Fallbacks = [.. style.Fallbacks, .. options.Style.Fonts], FontCompleter = style.FontCompleter, FontCompletion = style.FontCompletion, Language = options.Parts.Language,
            };

            // The layout keeps three strokes clear at the page's edges, and a little more.
            if (like.Setting("stroke") is null)
            {
                like.Page("stroke", Math.Clamp(1 / size, 0.005, 1));
            }

            double edge = 3 * Math.Max(1, (like.Setting("stroke") ?? 0) * size) + 2;
            double characters = sample.Of(PageMeasures.Fonts) is { Why: null } counted ? counted.TotalWeight : 0;
            composed = new SyntheticComposer(like, text, set, Setting("width") ?? style.Width, Setting("height") ?? style.Height, kinds, characters)
            {
                Edge = edge, Ground = ground,
                Margin = Given.Contains("margin") || sample.Of(PageMeasures.Layout) is null ? Between(style.Margin) : null,
                Alignment = Given.Contains("justify") ? random.NextDouble() < style.Justify ? PageAlignment.Justify : PageAlignment.Start : null,
                InPlaces = !Given.Overlaps(["size", "spacing", "margin", "justify"]), OwnColours = !Given.Contains("ink"), PageNumber = number,
                LeastSize = style.Options.TryGetValue("least-size", out string? least) ? PageOptions.Number("Page setting least-size", least, 0, 1) : SyntheticComposer.Readable,
            }.Compose();
            (layout, shapes) = (ShapesLayout, composed.Shapes);
            like.Page("margin", 0);
            like.Page("height", Math.Clamp(Math.Round(composed.Height), 64, 20000));
        }

        if (like.Setting("paper") is null && !like.PageSettings.Any(p => p.Key == "paper"))
        {
            like.Page("paper", White);
        }

        foreach (var (key, value) in like.PageSettings)
        {
            if (!Given.Contains(key) || (composed is not null && key is "margin"))
            {
                style = SyntheticPages.Style(style, $"{key}={value}");
            }
        }

        if ((composed?.Kinds[0].Face ?? like.Face) is { } face)
        {
            style = style with { Fonts = [face], Fallbacks = [.. style.Fallbacks, .. options.Style.Fonts] };
        }

        // In which font for which, by the text set in it: all of a page that is not composed.
        bool any = Given.Contains("fonts");
        var used = composed is null ? [(like.Fonts.Count > 0 ? like.Fonts[0].Family : null, Choice(like.Fonts.Count > 0 ? like.Fonts[0] : null), 1L)]
            : composed.Kinds.Where(k => k.Characters > 0).Select(k => (k.Measured?.Family, Choice(k.Measured), k.Characters)).ToList();
        drawn = new Drawing(dpi)
        {
            Page = composed, Fonts = [.. used.Select(u => (any ? "" : u.Item1, any || u.Item1 is null || u.Item2 is not { Named: false } instead ? null : instead.Face.Family, u.Item3))],
        };

        // What the measured page may have and was not told: an effect or a shape is drawn only where it is known.
        var untold = new List<(string Measure, string Column, string Why)>();
        foreach (var (name, rows) in sample.Rows)
        {
            bool Draws(string setting, string given) => !Given.Contains(given) && PageMeasures.Find(name)?.Sets.Any(s => s.StartsWith(setting, StringComparison.OrdinalIgnoreCase)) == true;
            if (!Draws("--shapes", "shapes") && (options.Output == SyntheticPageOutput.VectorDocuments || !Draws("--scan", "scan")))
            {
                continue;
            }

            if (rows.Why is { } all)
            {
                untold.Add((name, "", all));
                continue;
            }

            // A measure with one row a page names an effect in each column; one with a row a shape describes it in them.
            for (int c = 0; c < rows.Columns.Count && Statistics.Measure(name)?.Of == "pages"; c++)
            {
                for (int r = 0; r < rows.Count; r++)
                {
                    if (rows.Value(r, rows.Columns[c].Name).Why is { } why)
                    {
                        untold.Add((name, rows.Columns[c].Name, why));
                        break;
                    }
                }
            }
        }

        drawn = drawn with { Untold = untold, Left = like.Left };

        // A scan look and shapes only where a measure of the file sets them: a page such a measure says nothing of has none; a
        // file without the measure leaves them as the run says.
        bool Says(string setting) => sample.Rows.Any(r => PageMeasures.Find(r.Key) is { } m && m.Sets.Any(s => s.StartsWith(setting, StringComparison.OrdinalIgnoreCase)));
        return options with
        {
            Style = style,
            Layouts = [layout],
            Scans = Given.Contains("scan") || !Says("--scan") ? options.Scans : [like.ScanSteps.Count > 0 ? string.Join(",", like.ScanSteps) : "none"],
            Shapes = composed is null && (Given.Contains("shapes") || !Says("--shapes")) ? options.Shapes : [shapes],

            // A page is as colourful as the measured one: grey where that was.
            Grey = Given.Contains("grey") ? options.Grey : like.Grey == true ? 1 : 0,
        };
    }

    // One of the pages kept whole, as often as the pages it stands for, of those that hold text: a page is drawn to show some,
    // and a blank one says nothing of how.
    private PageSample Pick(Random random)
    {
        double all = 0;
        foreach (var sample in Statistics.Samples)
        {
            all += HasText(sample) ? sample.Weight : 0;
        }

        if (all <= 0)
        {
            return Statistics.Pick(random);
        }

        double at = random.NextDouble() * all;
        PageSample? last = null;
        foreach (var sample in Statistics.Samples)
        {
            if (HasText(sample))
            {
                last = sample;
                at -= sample.Weight;
                if (at < 0)
                {
                    break;
                }
            }
        }

        return last!;
    }

    // A page has none where its lines, or its fonts, are known and there are none.
    private static bool HasText(PageSample sample) => (sample.Of(PageMeasures.Layout) ?? sample.Of(PageMeasures.Fonts)) is not { Why: null, Count: 0 };

    // Whether the measure of an image's paragraphs found bold ones beside others: a document's fonts say their own weights.
    private static bool HasBold(PageSample sample)
    {
        if (sample.Of(PageMeasures.Paragraphs) is not { Why: null } rows || sample.Of(PageMeasures.Fonts) is { Why: null, Count: > 0 })
        {
            return false;
        }

        var weights = Enumerable.Range(0, rows.Count).Select(r => rows.Value(r, "weight").Or(0)).ToList();
        return weights.Exists(w => w >= Bold) && weights.Exists(w => w is > 0 and < Bold);
    }

    // Letters of this weight and more are bold.
    private const int Bold = 600;

    // Text this near its ground in lightness (0 to 1) stands on something else.
    private const float LeastContrast = 0.22f;

    private static float Lightness((float Red, float Green, float Blue) colour) => 0.299f * colour.Red + 0.587f * colour.Green + 0.114f * colour.Blue;

    // A paper's colour from its setting, RRGGBB; white where there is none.
    private static (float, float, float) Colour(string? paper) => int.TryParse(paper, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int colour) ? ((colour >> 16) / 255f, (colour >> 8 & 0xFF) / 255f, (colour & 0xFF) / 255f) : (1, 1, 1);

    // The fonts the text can be set in: those that have all of its letters, or the most of them. Digits, marks and signs one
    // has not are set in another, or made to look like it (FontCompleters.ForText), so none is passed over for them.
    private static List<IFontFace> Showing(IReadOnlyList<IFontFace> fonts, string text)
    {
        var letters = new HashSet<int>(text.EnumerateRunes().Where(Rune.IsLetter).Select(r => r.Value));
        int[] lacking = [.. fonts.Select(f => letters.Count(c => f.Glyph(c) == 0))];
        int fewest = lacking.DefaultIfEmpty(0).Min();
        return [.. fonts.Where((_, i) => lacking[i] == fewest)];
    }

    /// <summary>How one page was drawn like a measured one.</summary>
    /// <param name="Dpi">The resolution it was drawn at.</param>
    internal readonly record struct Drawing(float Dpi)
    {
        /// <summary>The page composed, or null when a layout draws its text.</summary>
        public ComposedPage? Page { get; init; }

        /// <summary>The fonts its kinds of text were drawn in: the family the measured page names (null: it names none), the one drawn in its place (null: it is that one), and how much text.</summary>
        public IReadOnlyList<(string? Family, string? Instead, long Characters)>? Fonts { get; init; }

        /// <summary>What the measured page has and no setting draws.</summary>
        public IReadOnlyCollection<string>? Left { get; init; }

        /// <summary>The effects and shapes the measured page may have and that were not told from it, by measure and column ("" for all of a measure), each with why.</summary>
        public IReadOnlyList<(string Measure, string Column, string Why)>? Untold { get; init; }
    }

    // What the pages of a run have not of the measured ones: the fonts that were not at hand, by their text, and what was not
    // told of them, by pages.
    internal sealed class Count
    {
        private readonly Dictionary<(string Family, string Drawn), long> _instead = [];
        private readonly Dictionary<(string Measure, string Column, string Why), int> _untold = [];
        private readonly Dictionary<string, int> _left = new(StringComparer.Ordinal);
        private long _all, _unnamed;
        private int _pages;

        public double Unnamed => _unnamed / (double)Math.Max(1, _all);

        public IReadOnlyList<SyntheticStandIn> StandIns =>
            [.. _instead.OrderByDescending(s => s.Value).ThenBy(s => s.Key.Family, StringComparer.Ordinal).ThenBy(s => s.Key.Drawn, StringComparer.Ordinal).Select(s => new SyntheticStandIn(s.Key.Family, s.Key.Drawn, s.Value / (double)Math.Max(1, _all)))];

        public IReadOnlyList<SyntheticUntold> Untold =>
            [.. _untold.OrderByDescending(u => u.Value).ThenBy(u => u.Key.Measure, StringComparer.Ordinal).ThenBy(u => u.Key.Column, StringComparer.Ordinal).ThenBy(u => u.Key.Why, StringComparer.Ordinal)
                .Select(u => new SyntheticUntold(u.Key.Measure, u.Key.Column, u.Key.Why, u.Value / (double)Math.Max(1, _pages)))];

        public IReadOnlyList<SyntheticLeftOut> LeftOut => [.. _left.OrderByDescending(l => l.Value).ThenBy(l => l.Key, StringComparer.Ordinal).Select(l => new SyntheticLeftOut(l.Key, l.Value / (double)Math.Max(1, _pages)))];

        public void Add(Drawing drawn, long characters)
        {
            _pages++;
            foreach (string what in drawn.Left ?? [])
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_left, what, out _)++;
            }

            foreach (var one in drawn.Untold ?? [])
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_untold, one, out _)++;
            }

            // The page's characters by its kinds of text: those drawn, shared as they were composed.
            double composed = Math.Max(1, drawn.Fonts?.Sum(f => f.Characters) ?? 0);
            _all += characters;
            foreach (var (family, instead, part) in drawn.Fonts ?? [])
            {
                long some = (long)Math.Round(characters * (part / composed));
                _unnamed += family is null ? some : 0;
                if (family is not null && instead is not null)
                {
                    CollectionsMarshal.GetValueRefOrAddDefault(_instead, (family, instead), out _) += some;
                }
            }
        }
    }
}

/// <summary>A font the measured pages are set in that is not among those at hand, and the one drawn in its place (<see cref="SyntheticPagesResult.StandIns"/>).</summary>
/// <param name="Family">The font's family, as the statistics name it.</param>
/// <param name="Drawn">The family drawn instead: the one most like it by what was measured of it.</param>
/// <param name="Share">The share of the text drawn that this touches (0 to 1).</param>
public sealed record SyntheticStandIn(string Family, string Drawn, double Share);

/// <summary>Something measured pages have that pages drawn like them do not, since no setting draws it (<see cref="SyntheticPagesResult.LeftOut"/>).</summary>
/// <param name="What">What it is, in a few words.</param>
/// <param name="Share">The share of the pages drawn whose measured page has it (0 to 1).</param>
public sealed record SyntheticLeftOut(string What, double Share);

/// <summary>An effect or a shape the measured pages may have and that was not told from them, so that pages drawn like them do not have it (<see cref="SyntheticPagesResult.Untold"/>).</summary>
/// <param name="Measure">The measure that says it does not know.</param>
/// <param name="Column">Its column, the effect's name; "" where it knows nothing of the page.</param>
/// <param name="Why">Why it is not known.</param>
/// <param name="Share">The share of the pages drawn whose measured page this is so of (0 to 1).</param>
public sealed record SyntheticUntold(string Measure, string Column, string Why, double Share);
