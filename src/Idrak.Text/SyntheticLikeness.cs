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

    /// <summary>The measures in the statistics that are not registered here: they set nothing.</summary>
    public IReadOnlyList<string> Unregistered => [.. Statistics.Measures.Select(m => m.Name).Where(n => PageMeasures.Find(n) is null)];

    // The number a page's draw of a measured page is hashed with (SyntheticPages.PageSeed), apart from its other draws.
    private const int LikeDraw = unchecked((int)0x517C_C1B7);

    // The characters a font's width is compared by, at most.
    private const int Compared = 200;

    // The layout shapes are drawn by, and the least of its page a part of the text's place is worth writing in.
    private const string ShapesLayout = "shapes";
    private const double LeastBand = 0.02;

    // The options one page is drawn with: those of the run, changed as a measured page says. `drawn` says at what resolution,
    // and in which font for which.
    internal SyntheticPageOptions For(SyntheticPageOptions options, string text, int seed, out Drawing drawn)
    {
        var random = new Random(SyntheticPages.PageSeed(seed, LikeDraw, 0));
        var sample = Pick(random);
        double? own = sample.Of(PageMeasures.Page) is { Count: > 0 } page && page.Value(0, "dpi") is { IsNumber: true } measured ? measured.Number : null;
        float dpi = Given.Contains("dpi") || own is null ? options.DocumentDpi : (float)Math.Min(own.Value, MostDpi);
        var faces = Showing(options.Style.Fonts, text);
        string some = text.Length > Compared ? text[..Compared] : text;
        var chance = faces.Count == 0 ? null : faces[random.Next(faces.Count)];
        (PageLikenessFont? Wanted, FontChoice? Choice) chosen = default;
        IFontFace? Chosen(PageLikenessFont? wanted)
        {
            // Looked for once for each font asked; one of the fonts by chance where nothing is known of the page's.
            if (!ReferenceEquals(chosen.Wanted, wanted))
            {
                chosen = (wanted, wanted is null || faces.Count == 0 || Given.Contains("fonts") ? null : FontLikeness.Choose(wanted, faces, some));
            }

            return chosen.Choice?.Face ?? chance;
        }

        var like = new PageLikeness(sample, random, dpi / 72f) { Text = text, Faces = Chosen, RightToLeft = TextLayout.IsRightToLeft(some) };
        foreach (var (name, rows) in sample.Rows)
        {
            if (rows.Why is null && PageMeasures.Find(name) is { } measure)
            {
                measure.Set(rows, like);
            }
        }

        // What each setting was, given by hand first.
        var style = options.Style;
        double? Setting(string key) => Given.Contains(key) ? null : like.Setting(key);
        string layout = like.Layout is { } said && !Given.Contains("layout") ? said : options.Layouts[random.Next(options.Layouts.Count)];
        string shapes = "none";
        if (layout.Equals(ShapesLayout, StringComparison.OrdinalIgnoreCase) && like.ShapeSteps.Count > 0 && !Given.Contains("shapes"))
        {
            shapes = WithText(like, text, Setting("size") ?? style.BodySize.Min, Setting("spacing") ?? style.LineSpacing.Min, Setting("width") ?? style.Width, Setting("height") ?? style.Height);
        }

        foreach (var (key, value) in like.PageSettings)
        {
            if (!Given.Contains(key))
            {
                style = SyntheticPages.Style(style, $"{key}={value}");
            }
        }

        if (like.Face is { } face)
        {
            style = style with { Fonts = [face], Fallbacks = [.. style.Fallbacks, .. options.Style.Fonts] };
        }

        var font = like.Fonts.Count > 0 ? like.Fonts[0] : null;
        drawn = Given.Contains("fonts") ? new Drawing(dpi, true, null, null)
            : new Drawing(dpi, font?.Family is not null, font?.Family, chosen.Choice is { Named: false } instead && font?.Family is not null ? instead.Face.Family : null);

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

            for (int c = 0; c < rows.Columns.Count; c++)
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

        drawn = drawn with { Untold = untold };

        // A scan look and shapes only where a measure of the file sets them: a page such a measure says nothing of has none; a
        // file without the measure leaves them as the run says.
        bool Says(string setting) => sample.Rows.Any(r => PageMeasures.Find(r.Key) is { } m && m.Sets.Any(s => s.StartsWith(setting, StringComparison.OrdinalIgnoreCase)));
        return options with
        {
            Style = style,
            Layouts = [layout],
            Scans = Given.Contains("scan") || !Says("--scan") ? options.Scans : [like.ScanSteps.Count > 0 ? string.Join(",", like.ScanSteps) : "none"],
            Shapes = Given.Contains("shapes") || !Says("--shapes") ? options.Shapes : [shapes],
            Grey = like.Grey is { } grey && !Given.Contains("grey") ? grey ? 1 : 0 : options.Grey,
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

    // The page's shapes with its text among them, as one shape profile. The shapes were placed on the whole page, so the page
    // is drawn without margins, and the text where the page's stood: a step for each column, the running text above and below
    // the shapes that hold some of it themselves (lines=N). The other shapes hold none. Where the text needs more room than
    // that, the page is made taller, so that none is set small or left out.
    private static string WithText(PageLikeness like, string text, double size, double spacing, double width, double height)
    {
        var profile = new StringBuilder();
        var holding = new List<(double Top, double Bottom)>();
        int held = 0;
        foreach (string step in like.ShapeSteps)
        {
            var one = ShapeProfiles.Resolve(step).Sample(0).Steps is [var first, ..] ? first : null;
            profile.Append(profile.Length > 0 ? "," : "").Append(step).Append(one is null || one.Has("lines") ? "" : ",lines=0");
            if (one?.Lines() is { } lines && (lines.Count > 0 || lines.Remainder))
            {
                var (at, share) = (one.At(), one.Size());
                holding.Add((at.Y, at.Y + share.Height));
                held += lines.Count;
            }
        }

        // Where the text stood: its margins and columns, or a page's common ones where that is not known.
        var layout = like.Sample.Of(PageMeasures.Layout) is { Count: > 0 } rows ? rows : null;
        double Margin(string column, double otherwise) => layout is null ? otherwise : Math.Clamp(layout.Value(0, column).Or(otherwise), 0, 0.45);
        var (left, right, top, bottom) = (Margin("left", 0.1), Margin("right", 0.1), Margin("top", 0.08), Margin("bottom", 0.08));
        int columns = holding.Count > 0 ? 1 : (int)(layout?.Value(0, "columns").Or(1) ?? 1) is >= 1 and <= 3 and var count ? count : 1;   // more are a table's
        double gutter = columns > 1 ? 0.03 : 0, wide = (1 - left - right - gutter * (columns - 1)) / columns;

        // The bands of the page's height left free by the shapes that hold text.
        var bands = new List<(double Top, double Bottom)>();
        double from = top;
        foreach (var (over, under) in holding.OrderBy(h => h.Top).Append((Top: 1 - bottom, Bottom: 1)))
        {
            if (over - from >= LeastBand)
            {
                bands.Add((from, over));
            }

            from = Math.Max(from, under);
        }

        if (bands.Count == 0)
        {
            bands.Add((top, 1 - bottom));
        }

        // The text's paragraphs through the columns, and through the bands by their height.
        var paragraphs = text.Replace("\r", "", StringComparison.Ordinal).Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0).ToList();
        int free = Math.Max(0, paragraphs.Count - held);
        var places = new List<(double Left, double Top, double Height, int Lines)>();
        double all = bands.Sum(b => b.Bottom - b.Top) * columns, passed = 0;
        int given = 0;
        for (int c = 0; c < columns; c++)
        {
            foreach (var (over, under) in bands)
            {
                passed += under - over;
                int upTo = (int)Math.Round(free * passed / all);
                places.Add((like.RightToLeft ? 1 - right - wide - c * (wide + gutter) : left + c * (wide + gutter), over, under - over, upTo - given));
                given = upTo;
            }
        }

        // How much taller the page has to be for every part of the text to stand at its size.
        double taller = 1;
        if (like.Face is { } face)
        {
            int next = 0;
            var set = new TextStyle(face, (float)size) { LineSpacing = (float)spacing };
            foreach (var (_, _, tall, lines) in places)
            {
                if (lines > 0)
                {
                    var block = TextLayout.Layout(string.Join("\n", paragraphs.Skip(next).Take(lines)), set, (float)Math.Max(size, wide * width - 0.5 * size), TextAlignment.Start, like.RightToLeft);
                    taller = Math.Max(taller, (block.Height + size) / (tall * height));
                    next += lines;
                }
            }
        }

        like.Page("margin", 0);
        like.Page("height", Math.Clamp(Math.Round(height * taller), 64, 20000));
        foreach (var (x, y, tall, lines) in places)
        {
            profile.Append(CultureInfo.InvariantCulture, $",text,{like.Place(x, y, wide, tall)},lines={lines},valign=top");
        }

        return profile.ToString();
    }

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
    /// <param name="Known">Whether the measured page names its font.</param>
    /// <param name="Family">The font it names.</param>
    /// <param name="Instead">The font drawn in its place; null when it is that one.</param>
    internal readonly record struct Drawing(float Dpi, bool Known, string? Family, string? Instead)
    {
        /// <summary>The effects and shapes the measured page may have and that were not told from it, by measure and column ("" for all of a measure), each with why.</summary>
        public IReadOnlyList<(string Measure, string Column, string Why)>? Untold { get; init; }
    }

    // What the pages of a run have not of the measured ones: the fonts that were not at hand, by their text, and what was not
    // told of them, by pages.
    internal sealed class Count
    {
        private readonly Dictionary<(string Family, string Drawn), long> _instead = [];
        private readonly Dictionary<(string Measure, string Column, string Why), int> _untold = [];
        private long _all, _unnamed;
        private int _pages;

        public double Unnamed => _unnamed / (double)Math.Max(1, _all);

        public IReadOnlyList<SyntheticStandIn> StandIns =>
            [.. _instead.OrderByDescending(s => s.Value).ThenBy(s => s.Key.Family, StringComparer.Ordinal).ThenBy(s => s.Key.Drawn, StringComparer.Ordinal).Select(s => new SyntheticStandIn(s.Key.Family, s.Key.Drawn, s.Value / (double)Math.Max(1, _all)))];

        public IReadOnlyList<SyntheticUntold> Untold =>
            [.. _untold.OrderByDescending(u => u.Value).ThenBy(u => u.Key.Measure, StringComparer.Ordinal).ThenBy(u => u.Key.Column, StringComparer.Ordinal).ThenBy(u => u.Key.Why, StringComparer.Ordinal)
                .Select(u => new SyntheticUntold(u.Key.Measure, u.Key.Column, u.Key.Why, u.Value / (double)Math.Max(1, _pages)))];

        public void Add(Drawing drawn, long characters)
        {
            _pages++;
            foreach (var one in drawn.Untold ?? [])
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_untold, one, out _)++;
            }

            _all += characters;
            _unnamed += drawn.Known ? 0 : characters;
            if (drawn is { Family: { } family, Instead: { } instead })
            {
                CollectionsMarshal.GetValueRefOrAddDefault(_instead, (family, instead), out _) += characters;
            }
        }
    }
}

/// <summary>A font the measured pages are set in that is not among those at hand, and the one drawn in its place (<see cref="SyntheticPagesResult.StandIns"/>).</summary>
/// <param name="Family">The font's family, as the statistics name it.</param>
/// <param name="Drawn">The family drawn instead: the one most like it by what was measured of it.</param>
/// <param name="Share">The share of the text drawn that this touches (0 to 1).</param>
public sealed record SyntheticStandIn(string Family, string Drawn, double Share);

/// <summary>An effect or a shape the measured pages may have and that was not told from them, so that pages drawn like them do not have it (<see cref="SyntheticPagesResult.Untold"/>).</summary>
/// <param name="Measure">The measure that says it does not know.</param>
/// <param name="Column">Its column, the effect's name; "" where it knows nothing of the page.</param>
/// <param name="Why">Why it is not known.</param>
/// <param name="Share">The share of the pages drawn whose measured page this is so of (0 to 1).</param>
public sealed record SyntheticUntold(string Measure, string Column, string Why, double Share);
