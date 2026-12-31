// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "fonts": what a document's text is set in, exactly as the document says it: a row for each font, size, turn and colour a
/// page uses, weighted by the characters set in it, the text of its form fields and annotations as shown among them. Text
/// that is not painted (a scan's text layer) and text under an image over the page do not count. What the document does not
/// say of a font is unknown. An image names no fonts.
/// </summary>
internal sealed class FontsMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Family = "family", Weight = "weight", Slant = "slant", Look = "look", Embedded = "embedded", Size = "size", Scale = "scale", Turn = "turn", Ink = "ink",
        Colour = "colour", Saturation = "saturation", Wide = "wide";

    /// <summary>The key of the least saturation a colour has a name from (else it is "none": black, grey or white).</summary>
    public const string GreyKey = "grey";

    // The words of a font's name that say how heavy it is, those that hold another first.
    private static readonly (string Word, int Weight)[] Weights =
    [
        ("extralight", 200), ("ultralight", 200), ("semilight", 350), ("demilight", 350), ("thin", 100), ("hairline", 100), ("semibold", 600), ("demibold", 600), ("extrabold", 800),
        ("ultrabold", 800), ("light", 300), ("medium", 500), ("bold", 700), ("black", 900), ("heavy", 900), ("regular", 400), ("normal", 400),
    ];

    // The hues' names, each up to its end in degrees around the circle.
    private static readonly (string Name, float End)[] Hues = [("red", 15), ("orange", 45), ("yellow", 70), ("green", 165), ("cyan", 200), ("blue", 260), ("violet", 300), ("pink", 345), ("red", 360)];

    // A slope of a page's glyphs from which on they are slanted (degrees): a font leant by the document.
    private const double Leaning = 5;

    private static readonly char[] Separators = [',', '-', ' ', '_'];

    public string Name => PageMeasures.Fonts;

    public string Summary => "the fonts, weights, sizes and colours a document's text is set in, by the characters set in each";

    public string Of => "characters";

    public PageMeasureReads Reads => PageMeasureReads.Content;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys(GreyKey);

    public IReadOnlyList<string> Sets { get; } = ["the fonts of --fonts", "--page size", "--page ink"];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Family, "the font's family, its name's letters and digits without the words of its style"),
        MeasuredColumn.Number(Weight, "", 50, "how heavy it is (400 regular, 700 bold), as the document, the font's name or its file says") with { Tolerance = 100 },
        MeasuredColumn.Word(Slant, "upright or slanted"),
        MeasuredColumn.Word(Look, "serif, sans, fixed or script, as the document says"),
        MeasuredColumn.Word(Embedded, "whether the document holds the font: embedded or named"),
        MeasuredColumn.Number(Size, "pt", 0.25, "the size the text is set at, in points") with { Tolerance = 0.5 },
        MeasuredColumn.Number(Scale, "", 0.05, "that size over the page's body size (the size most characters are set at)") with { Tolerance = 0.1 },
        MeasuredColumn.Number(Turn, "degrees", 1, "how the line is turned, counterclockwise") with { Tolerance = 2 },
        MeasuredColumn.Number(Ink, "", 0.02, "how dark the text is (0 white, 1 black)") with { Tolerance = 0.05 },
        MeasuredColumn.Word(Colour, "the colour's hue by name, none for black, grey and white"),
        MeasuredColumn.Number(Saturation, "", 0.05, "how strong the colour is (0 grey, 1 pure)") with { Tolerance = 0.1 },
        MeasuredColumn.Number(Wide, "", 0.01, "how wide its characters are set on the mean, a share of the size") with { Tolerance = 0.04 },
    ];

    private sealed class Settings(IReadOnlyDictionary<string, string> options) : PageMeasureSettings(options)
    {
        public float Grey { get; init; } = 0.12f;
    }

    // What a font's description says of every run set in it.
    private readonly record struct Described(MeasuredValue Family, MeasuredValue Weight, MeasuredValue Slant, MeasuredValue Look, MeasuredValue Embedded);

    // One row before the page's body size is known.
    private readonly record struct FontRow(Described Font, bool Leant, double Size, double Turn, double Ink, string Colour, double Saturation);

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        float grey = 0.12f;
        foreach (var (key, value) in options)
        {
            grey = key.Equals(GreyKey, StringComparison.OrdinalIgnoreCase) ? PageOptions.Number($"The page measure {Name}'s {GreyKey}", value, 0, 1)
                : throw new ArgumentException($"The page measure {Name} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
        }

        return new Settings(options) { Grey = grey };
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        if (page.Content is null || page.Source is MeasuredPageSource.Image or MeasuredPageSource.Scan)
        {
            rows.Unknown(page.Source == MeasuredPageSource.Scan ? "a scan names no fonts" : "an image names no fonts");
            return;
        }

        float grey = settings is Settings own ? own.Grey : ((Settings)Read(settings.Options)).Grey;
        var fonts = new Dictionary<(DocumentFont? Font, string? Name), Described>();
        var counts = new Dictionary<FontRow, (double Shown, double Advance, double Characters)>();
        var sizes = new Dictionary<double, double>();
        foreach (var run in DocumentPagePixels.Shown(page))
        {
            int characters = Characters(run.Text);
            if (characters == 0)
            {
                continue;
            }

            ref var font = ref CollectionsMarshal.GetValueRefOrAddDefault(fonts, (run.FontInfo, run.Font), out bool known);
            if (!known)
            {
                font = Describe(run.FontInfo, run.Font ?? run.FontInfo?.Name);
            }

            var (size, turn, leant) = Placed(run);
            var colour = run.Mode == DocumentTextMode.Stroke ? run.StrokeColour : run.Colour;
            var (hue, saturation) = ColourOf(colour, grey);
            size = Math.Round(size, 2);
            ref var count = ref CollectionsMarshal.GetValueRefOrAddDefault(counts, new FontRow(font, leant, size, turn, Math.Round(1 - colour.Luma, 2), hue, saturation), out _);
            count.Shown += characters;
            if (!run.Glyphs.IsEmpty && size > 0)
            {
                double advance = 0;
                foreach (var glyph in run.Glyphs.Span)
                {
                    advance += glyph.Advance;
                }

                (count.Advance, count.Characters) = (count.Advance + advance / size, count.Characters + run.Text.EnumerateRunes().Count(r => !UnicodeText.IsMark(r.Value)));
            }

            CollectionsMarshal.GetValueRefOrAddDefault(sizes, size, out _) += characters;
        }

        double body = Body(sizes);
        foreach (var (set, count) in counts)
        {
            var (family, weight, slant, look, embedded) = set.Font;
            rows.Add(count.Shown, family, weight, set.Leant ? "slanted" : slant, look, embedded, set.Size, Math.Round(set.Size / body, 3), set.Turn, set.Ink, set.Colour, set.Saturation,
                count.Characters > 0 && count.Advance > 0 ? Math.Round(count.Advance / count.Characters, 3) : MeasuredValue.Unknown("the document does not say how wide the text is set"));
        }
    }

    /// <inheritdoc/>
    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count == 0 || page.Sample.Of(PageMeasures.Page) is { Count: > 0 } said && said.Value(0, PageSizeMeasure.Source) == "mixed")
        {
            return;                                                            // text over a scan is not the page's own
        }

        // The body: the row most characters are set in, of those near the body's size.
        int body = 0;
        bool OfBody(int row) => Math.Abs(rows.Value(row, Scale).Or(1) - 1) <= 0.1 && Math.Abs(rows.Value(row, Turn).Or(0)) <= 5;
        for (int r = 1; r < rows.Count; r++)
        {
            body = OfBody(r) && (!OfBody(body) || rows.Weight(r) > rows.Weight(body)) ? r : body;
        }

        if (rows.Value(body, Size) is { IsNumber: true } size)
        {
            page.Page("size", Math.Clamp(size.Number * page.PixelsPerPoint, 4, 400));
        }

        if (rows.Value(body, Ink) is { IsNumber: true } ink && ink.Number > 0.2)
        {
            page.Page("ink", Math.Clamp(ink.Number, 0, 1));
        }

        // The kinds of text: a font at a size in a colour, sizes and darkness a reader sees no difference between together.
        double all = rows.TotalWeight;
        foreach (var kind in Enumerable.Range(0, rows.Count).GroupBy(r => (Name: rows.Value(r, Family).Or(""), Bold: rows.Value(r, Weight).Or(400) >= 600, Slanted: rows.Value(r, Slant) == "slanted",
            Size: Math.Round(rows.Value(r, Size).Or(0) * 2), Colour: rows.Value(r, Colour).Or("none"), Strong: Math.Round(rows.Value(r, Saturation).Or(0) * 4), Dark: Math.Round(rows.Value(r, Ink).Or(1) * 5))))
        {
            int most = kind.MaxBy(rows.Weight);
            page.Font(new PageLikenessFont(kind.Key.Name.Length > 0 ? kind.Key.Name : null, rows.Value(most, Weight) is { IsNumber: true } weight ? (int)weight.Number : null,
                rows.Value(most, Slant) is { IsWord: true } slant ? slant.Word == "slanted" : null, kind.Sum(rows.Weight) / all)
            {
                Look = rows.Value(most, Look) is { IsWord: true } look ? look.Word : null, Wide = rows.Value(most, Wide) is { IsNumber: true } wide ? wide.Number : null,
                Size = rows.Value(most, Size) is { IsNumber: true } tall ? tall.Number * page.PixelsPerPoint : null, Colour = Painted(kind.Key.Colour, rows.Value(most, Saturation).Or(0), rows.Value(most, Ink).Or(1)),
            });
        }
    }

    // How strong a colour is where that is not known: a share of the strongest one as dark as it.
    private const double Usual = 0.8;

    // A colour of the hue's name, as strong and as dark as measured; as strong as one so dark is where that is not known (null).
    internal static (float Red, float Green, float Blue) Painted(string hue, double? strong, double ink)
    {
        double light = Math.Clamp(1 - ink, 0, 1);
        int at = Array.FindIndex(Hues, h => h.Name == hue);
        if (at < 0 || strong is <= 0)
        {
            return ((float)light, (float)light, (float)light);
        }

        // The hue's middle, then the pure colour there laid on the grey that gives the whole its lightness.
        double middle = at == 0 ? 0 : (Hues[at - 1].End + Hues[at].End) / 2;
        double Part(double from)
        {
            double k = (from + middle / 60) % 6;
            return Math.Clamp(Math.Abs(k - 3) - 1, 0, 1);
        }

        var (red, green, blue) = (Part(0), Part(4), Part(2));
        double pure = 0.299 * red + 0.587 * green + 0.114 * blue;               // how light the hue is at its strongest: paler, some of it on white; darker, less of it
        double spread = Math.Clamp(strong ?? Usual * Math.Min(1, light > pure ? (1 - light) / (1 - pure) : light / pure), 0, 1);
        double low = Math.Clamp(light - spread * pure, 0, 1 - spread);
        return ((float)(low + spread * red), (float)(low + spread * green), (float)(low + spread * blue));
    }

    // The page's body size: of the sizes within half a point of one another that most characters are set at, the one most are.
    private static double Body(Dictionary<double, double> sizes) => sizes.Count == 0 ? 1
        : sizes.GroupBy(s => Math.Round(s.Key * 2)).OrderByDescending(g => g.Sum(s => s.Value)).ThenBy(g => g.Key).First().OrderByDescending(s => s.Value).ThenBy(s => s.Key).First().Key;

    // The characters a run shows: those that are no space and no control.
    private static int Characters(string text)
    {
        int count = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            count += Rune.IsWhiteSpace(rune) || Rune.IsControl(rune) ? 0 : 1;
        }

        return count;
    }

    // The size a run is set at, how its line is turned and whether its glyphs are leant by the map they are drawn through.
    private static (double Size, double Turn, bool Leant) Placed(DocumentTextRun run)
    {
        if (run.GlyphMatrix is not { } map)
        {
            return (run.FontSize, 0, false);
        }

        double across = Math.Sqrt((double)map.A * map.A + (double)map.B * map.B), size = across > 0 ? Math.Abs((double)map.A * map.D - (double)map.B * map.C) / across : 0;
        if (!(size > 0))
        {
            return (run.FontSize, 0, false);
        }

        // The upright stem's lean from the line's own right angle (y goes down on the page).
        double lean = Math.Atan2(((double)map.A * map.C + (double)map.B * map.D) / across, size) * 180 / Math.PI;
        double turn = Math.Round(Math.Atan2(-map.B, map.A) * 180 / Math.PI);
        return (size, turn <= -180 ? 180 : turn == 0 ? 0 : turn, Math.Abs(lean) >= Leaning);
    }

    /// <summary>How heavy the letters of a run are, as its font says: 400 regular, 700 bold.</summary>
    internal static MeasuredValue WeightOf(DocumentTextRun run) => Describe(run.FontInfo, run.Font ?? run.FontInfo?.Name).Weight;

    private static Described Describe(DocumentFont? font, string? name)
    {
        var (own, why) = FontNames.Of(font, name);
        var parts = FontNameParts.Of(own ?? name);
        const string Silent = "the document says nothing of the font's look";
        return new Described(
            own is null ? MeasuredValue.Unknown(why) : FamilyOf(own), WeightOf(font, own, DocumentFont.Bare(name)),
            font is { Italic: true } || parts.Italic ? "slanted" : font is null ? MeasuredValue.Unknown(Silent) : "upright",
            font is { FixedPitch: true } ? "fixed" : font is { Script: true } ? "script" : font?.Serif is { } serif ? serif ? "serif" : "sans" : MeasuredValue.Unknown(Silent),
            font is null ? MeasuredValue.Unknown("the document does not say whether it holds the font") : font.Embedded ? "embedded" : "named");
    }

    /// <summary>
    /// The family of a font's name, as the name writes it, without the words of its style at the end:
    /// "TimesNewRomanPS-BoldItalicMT", "Times New Roman,Bold" and "TimesNewRomanPSMT" are all TimesNewRoman, "HelveticaNeue-Light"
    /// is HelveticaNeue.
    /// </summary>
    internal static MeasuredValue FamilyOf(string? name)
    {
        string bare = FontNames.Read(name) ?? "", family = FontNameParts.Of(bare).Family;
        if (family.Length == 0)
        {
            return MeasuredValue.Unknown(FontNames.NoName);
        }

        // Where the style begins, among the letters and digits, when a sign says so.
        string key = FontNameParts.KeyOf(bare);
        int sign = bare.LastIndexOfAny(['-', ',']), before = sign > 0 ? FontNameParts.KeyOf(bare[..sign]).Length : 0;
        for (bool cut = true; cut;)
        {
            cut = false;
            foreach (var (word, _) in Weights)
            {
                if (family.Length > word.Length + 2 && family.EndsWith(word, StringComparison.Ordinal))
                {
                    (family, cut) = (FontNameParts.Of(family[..^word.Length]).Family, true);
                    break;
                }
            }

            // What is left of a word ("SemiBold" without its "Bold"), and what only a style's place makes one: "Times-Roman",
            // "Somefont-55Roman", against "Times New Roman".
            foreach (string half in (ReadOnlySpan<string>)["semi", "demi", "extra", "ultra"])
            {
                if (!cut && family.Length > half.Length + 2 && family.EndsWith(half, StringComparison.Ordinal) && (key.AsSpan(family.Length).StartsWith("bold") || key.AsSpan(family.Length).StartsWith("light")))
                {
                    (family, cut) = (family[..^half.Length], true);
                }
            }

            foreach (string plain in (ReadOnlySpan<string>)["roman", "plain"])
            {
                if (!cut && family.Length - plain.Length >= before && before > 0 && family.EndsWith(plain, StringComparison.Ordinal))
                {
                    (family, cut) = (family[..^plain.Length], true);
                }
            }

            if (!cut && before > 0 && family.Length > before && !family.AsSpan(before).ContainsAnyExcept(FontNames.Digits))
            {
                (family, cut) = (family[..before], true);
            }
        }

        var written = new StringBuilder(family.Length);
        foreach (char c in bare)
        {
            if (written.Length < family.Length && char.IsLetterOrDigit(c))
            {
                written.Append(c);
            }
        }

        return written.ToString();
    }

    private static MeasuredValue WeightOf(DocumentFont? font, string? own, string given)
    {
        if (font is { Weight: > 0 })
        {
            return font.Weight;
        }

        // The words of its name, and of the one the document gives it where that is no name ("..._SUB_12,Bold").
        if ((own is null ? null : WeightIn(own)) is { } named)
        {
            return named;
        }

        if (WeightIn(given) is { } written)
        {
            return written;
        }

        // The font's own file, when the document holds it whole enough.
        if (font is { Embedded: true, Face: { } face } && face.Table("OS/2").Span is { Length: >= 6 } os2 && BinaryPrimitives.ReadUInt16BigEndian(os2[4..]) is >= 1 and <= 1000 and var heavy)
        {
            return heavy;
        }

        return MeasuredValue.Unknown("neither the document nor the font's name says how heavy it is");
    }

    // The weight a name's words of style say: those after the family, or at the name's end ("SomethingLight",
    // "SomethingLightItalic"); null when it has none.
    private static int? WeightIn(string name)
    {
        int split = name.IndexOfAny(Separators);
        string style = split > 0 ? FontNameParts.KeyOf(name[split..]) : "", end = FontNameParts.KeyOf(name);
        foreach (string slant in (ReadOnlySpan<string>)["mt", "ps", "italic", "oblique"])
        {
            end = end.EndsWith(slant, StringComparison.Ordinal) ? end[..^slant.Length] : end;
        }

        foreach (var (word, weight) in Weights)
        {
            if (style.Contains(word, StringComparison.Ordinal) || end.EndsWith(word, StringComparison.Ordinal))
            {
                return weight;
            }
        }

        return null;
    }

    // The hue's name and the saturation (the spread of red, green and blue: a dark blue is as blue as it is bright).
    internal static (string Hue, double Saturation) ColourOf(DocumentColour colour, float grey)
    {
        var (red, green, blue) = colour.Light;
        float most = Math.Max(red, Math.Max(green, blue)), spread = most - Math.Min(red, Math.Min(green, blue));
        if (spread < grey || spread <= 0)
        {
            return ("none", Math.Round(spread, 2));
        }

        float hue = 60 * (most == red ? (green - blue) / spread : most == green ? 2 + (blue - red) / spread : 4 + (red - green) / spread);
        hue = hue < 0 ? hue + 360 : hue;
        foreach (var (name, end) in Hues)
        {
            if (hue < end)
            {
                return (name, Math.Round(spread, 2));
            }
        }

        return ("red", Math.Round(spread, 2));
    }
}
