// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "fonts": what a document's text is set in, exactly as the document says it: a row for each font, size, turn and colour a
/// page uses, weighted by the characters set in it. Text that is not painted (a scan's text layer) and text under an image
/// over the page do not count. What the document does not say of a font is unknown. An image names no fonts.
/// </summary>
internal sealed class FontsMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Family = "family", Weight = "weight", Slant = "slant", Look = "look", Embedded = "embedded", Size = "size", Scale = "scale", Turn = "turn", Ink = "ink",
        Colour = "colour", Saturation = "saturation";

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
        if (page.Content is not { } content || page.Source is MeasuredPageSource.Image or MeasuredPageSource.Scan)
        {
            rows.Unknown(page.Source == MeasuredPageSource.Scan ? "a scan names no fonts" : "an image names no fonts");
            return;
        }

        float grey = settings is Settings own ? own.Grey : ((Settings)Read(settings.Options)).Grey;
        var fonts = new Dictionary<(DocumentFont? Font, string? Name), Described>();
        var counts = new Dictionary<FontRow, double>();
        var sizes = new Dictionary<double, double>();
        foreach (var run in content.Runs)
        {
            if (!page.Shows(run.Box, run.Order) || !DocumentPagePixels.IsPainted(run, content))
            {
                continue;
            }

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
            CollectionsMarshal.GetValueRefOrAddDefault(counts, new FontRow(font, leant, size, turn, Math.Round(1 - colour.Luma, 2), hue, saturation), out _) += characters;
            CollectionsMarshal.GetValueRefOrAddDefault(sizes, size, out _) += characters;
        }

        double body = Body(sizes);
        foreach (var (set, characters) in counts)
        {
            var (family, weight, slant, look, embedded) = set.Font;
            rows.Add(characters, family, weight, set.Leant ? "slanted" : slant, look, embedded, set.Size, Math.Round(set.Size / body, 3), set.Turn, set.Ink, set.Colour, set.Saturation);
        }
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

    private static Described Describe(DocumentFont? font, string? name)
    {
        var parts = FontNameParts.Of(name);
        const string Silent = "the document says nothing of the font's look";
        return new Described(
            FamilyOf(font, name), WeightOf(font, DocumentFont.Bare(name), parts),
            font is { Italic: true } || parts.Italic ? "slanted" : font is null ? MeasuredValue.Unknown(Silent) : "upright",
            font is { FixedPitch: true } ? "fixed" : font is { Script: true } ? "script" : font?.Serif is { } serif ? serif ? "serif" : "sans" : MeasuredValue.Unknown(Silent),
            font is null ? MeasuredValue.Unknown("the document does not say whether it holds the font") : font.Embedded ? "embedded" : "named");
    }

    // The family, as the name writes it, without the words of its style at the end: "TimesNewRomanPS-BoldItalicMT",
    // "Times New Roman,Bold" and "TimesNewRomanPSMT" are all TimesNewRoman, "HelveticaNeue-Light" is HelveticaNeue.
    private static MeasuredValue FamilyOf(DocumentFont? font, string? name)
    {
        string bare = DocumentFont.Bare(name), family = FontNameParts.Of(name).Family;
        if (family.Length == 0)
        {
            (bare, family) = (font?.Family ?? "", FontNameParts.Of(font?.Family).Family);
        }

        if (family.Length == 0)
        {
            return MeasuredValue.Unknown("the document gives the font no name");
        }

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

    private static MeasuredValue WeightOf(DocumentFont? font, string name, FontNameParts parts)
    {
        if (font is { Weight: > 0 })
        {
            return font.Weight;
        }

        // The words of the style: after the family, or at the name's end ("SomethingLight", "SomethingLightItalic").
        int split = name.IndexOfAny(Separators);
        string style = split > 0 ? FontNameParts.KeyOf(name[split..]) : "", end = parts.Key;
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

        // The font's own file, when the document holds it whole enough.
        if (font is { Embedded: true, Face: { } face } && face.Table("OS/2").Span is { Length: >= 6 } os2 && BinaryPrimitives.ReadUInt16BigEndian(os2[4..]) is >= 1 and <= 1000 and var own)
        {
            return own;
        }

        return MeasuredValue.Unknown("neither the document nor the font's name says how heavy it is");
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
