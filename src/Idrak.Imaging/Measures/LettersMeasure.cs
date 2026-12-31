// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// "letters": what the letters of an image look like, one row a page: how tall they are, how thick their strokes, thick
/// against thin, how they lean, whether they join and how even they are; and, when a folder of fonts is given to compare
/// with (<see cref="FontsKey"/>), the font they look most like and how sure that is. An image names no font: what is said
/// here is a likeness, never a name read.
/// </summary>
internal sealed class LettersMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Height = "height", HeightShare = "height-share", Stroke = "stroke", Contrast = "contrast", Slant = "slant", Wide = "wide", Spread = "spread", Font = "font", Sure = "sure", Like = "like";

    /// <summary>The key of the folder of fonts letters are compared with (none unless given).</summary>
    public const string FontsKey = "fonts";

    /// <summary>The key that has the letters of pages drawn by software looked at too (off: their fonts say it exactly, and drawing every page takes long).</summary>
    public const string DrawnKey = "drawn";

    // Fewer letters than this say nothing of a page's.
    private const int FewestLetters = 8;

    public string Name => PageMeasures.Letters;

    public string Summary => "what an image's letters look like: height, stroke, contrast, slant, joins, evenness, and the font of a folder most like them";

    public string Of => "pages";

    public PageMeasureReads Reads => PageMeasureReads.Images;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys(FontsKey, DrawnKey);

    public IReadOnlyList<string> Sets { get; } = ["the fonts of --fonts", "--page size"];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Number(Height, "pt", 0.1, "the letters' height (their bodies': most of the text's), in points") with { Tolerance = 0.5 },
        MeasuredColumn.Number(HeightShare, "share", 0.0002, "that height as a share of the page's") with { Tolerance = 0.0008 },
        MeasuredColumn.Number(Stroke, "share", 0.005, "how thick their strokes are, a share of their height") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Contrast, "", 0.02, "the upright strokes' thickness over the level ones' (1: even)") with { Tolerance = 0.1 },
        MeasuredColumn.Number(Slant, "degrees", 0.5, "how their uprights lean to the right") with { Tolerance = 2 },
        MeasuredColumn.Number(Wide, "", 0.05, "how wide the parts that hold together are, over their height (near 1: letters apart; more: joined)") with { Tolerance = 0.2 },
        MeasuredColumn.Number(Spread, "", 0.05, "how much their heights differ (little: even as print)") with { Tolerance = 0.15 },
        MeasuredColumn.Word(Font, "the font of those compared whose letters look most like them"),
        MeasuredColumn.Number(Sure, "share", 0.02, "how sure that is: the share of the letters that look more like it than like any other font compared") with { Tolerance = 0.1 },
        MeasuredColumn.Number(Like, "", 0.01, "how like that font's letters they are on the mean (1: the same)") with { Tolerance = 0.03 },
    ];

    private sealed class Settings(IReadOnlyDictionary<string, string> options) : PageMeasureSettings(options)
    {
        public Lazy<FontShapes>? Fonts { get; init; }

        public bool Drawn { get; init; }
    }

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string? folder = null;
        bool drawn = false;
        foreach (var (key, value) in options)
        {
            if (key.Equals(FontsKey, StringComparison.OrdinalIgnoreCase))
            {
                folder = Directory.Exists(value) ? value : throw new ArgumentException($"The page measure {Name}'s {FontsKey} is a folder of fonts, and '{value}' is not there.", nameof(options));
            }
            else
            {
                drawn = key.Equals(DrawnKey, StringComparison.OrdinalIgnoreCase) ? PageOptions.Switch($"The page measure {Name}'s {DrawnKey}", value)
                    : throw new ArgumentException($"The page measure {Name} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
            }
        }

        return new Settings(options) { Drawn = drawn, Fonts = folder is null ? null : new Lazy<FontShapes>(() => FontShapes.Of(folder), LazyThreadSafetyMode.ExecutionAndPublication) };
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        var own = settings as Settings ?? (Settings)Read(settings.Options);
        if (page.Source == MeasuredPageSource.Blank)
        {
            return;
        }

        if (page.Source == MeasuredPageSource.Drawn && !own.Drawn && !PageLines.Of(page).Outlined)
        {
            rows.Unknown("a page drawn by software is not looked at: its fonts say it (letters.drawn=on does)");
            return;
        }

        var letters = LetterShapes.Of(page);
        if (letters.Letters < FewestLetters || letters.Height < PageLines.LeastLetter)
        {
            rows.Unknown("too few letters to tell");
            return;
        }

        var ink = PageInk.Of(page);
        MeasuredValue font = MeasuredValue.None, sure = MeasuredValue.None, like = MeasuredValue.None;
        if (own.Fonts is { } fonts)
        {
            (font, sure, like) = fonts.Value.Nearest(ink.Parts) is { } nearest ? (nearest.Family, Math.Round(nearest.Sure, 3), Math.Round(nearest.Like, 3))
                : (MeasuredValue.Unknown("too few letters stand apart, or none is like a font's"), MeasuredValue.None, MeasuredValue.None);
        }

        rows.Add(1, page.PixelsPerPoint > 0 ? Math.Round(letters.Height / page.PixelsPerPoint, 2) : MeasuredValue.Unknown("an image does not say how large its paper is"), Math.Round(letters.Height / ink.Height, 5),
            Math.Round(letters.Stroke / letters.Height, 4), Math.Round(letters.Contrast, 3), Math.Round(letters.Slant, 1), Math.Round(letters.Wide, 3), Math.Round(letters.Spread, 3), font, sure, like);
    }

    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count == 0 || page.Setting("size") is not null)
        {
            return;                                                            // a drawn page's fonts have said it
        }

        if (page.Fonts.Count == 0 && rows.Value(0, Font) is { IsWord: true } font)
        {
            page.Font(new PageLikenessFont(font.Word, null, null, 1));
        }

        // The size whose letters are as tall as the page's: letters of the text to be drawn, in the font it is drawn in.
        if (rows.Value(0, HeightShare) is { IsNumber: true } height && page.Setting("height") is { } tall && page.Face is { } face && LetterHeight(face, page.Text) is { } share)
        {
            page.Page("size", Math.Clamp(height.Number * tall / share, 4, 400));
        }
    }

    // How tall the letters of a text stand in a font, a share of its size; null when the font shows none of it.
    private static double? LetterHeight(IFontFace face, string text)
    {
        const int Letters = 240;
        const float Size = 48, Apart = 2;                                      // lines this far apart do not touch, however far their letters hang
        string some = text.Length > Letters ? text[..(text.LastIndexOf(' ', Letters) is > 0 and var word ? word : Letters)] : text;
        if (string.IsNullOrWhiteSpace(some))
        {
            return null;
        }

        // One text, and enough of it: a few short lines close under each other show too few letters apart to tell how tall they are.
        some = string.Join(' ', some.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        while (some.Length < Letters)
        {
            some += " " + some;
        }

        return LetterShapes.Drawn(face, some, Size, Apart) is not { } drawn ? null : drawn.Height / Size;
    }
}
