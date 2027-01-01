// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "page": what a page is made of, how large it is and how it is turned, one row a page. A document says its pages' size; an
/// image says its pixels alone, so its size on paper is unknown and its shape (width over height) is not.
/// </summary>
internal sealed class PageSizeMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Source = "source", Way = "way", Turn = "turn", Width = "width", Height = "height", Aspect = "aspect", PixelsWide = "pixels-wide", PixelsHigh = "pixels-high", Dpi = "dpi",
        GroundRed = "ground-red", GroundGreen = "ground-green", GroundBlue = "ground-blue";

    private const string NoPaper = "an image does not say how large its paper is";

    private static readonly MeasuredValue NoGround = MeasuredValue.Unknown("a picture under the page cannot be read");

    // The longer side of the paper an image is taken for when it does not say, in points: the common sheet's.
    private const double Longest = 842;

    // How far the sides of a page nearly as wide as high may differ: one part in this many.
    private const float Square = 50;

    public string Name => PageMeasures.Page;

    public string Summary => "what a page is made of (an image, a scan, drawn by software), its size, shape and turn";

    public string Of => "pages";

    public PageMeasureReads Reads => PageMeasureReads.Content;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys();

    public IReadOnlyList<string> Sets { get; } = ["--page width", "--page height", "--page paper"];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Source, "what the page's marks are: an image file, a scan in a document, drawn by software, a mixed page (an image with something over it), blank", splits: true),
        MeasuredColumn.Word(Way, "portrait, landscape or square, as it is shown", splits: true),
        MeasuredColumn.Word(Turn, "how the document turns the page when it is shown, in degrees clockwise"),
        MeasuredColumn.Number(Width, "pt", 1, "the page's width as shown, in points (72 an inch)") with { Tolerance = 3 },
        MeasuredColumn.Number(Height, "pt", 1, "its height") with { Tolerance = 3 },
        MeasuredColumn.Number(Aspect, "", 0.005, "its width over its height") with { Tolerance = 0.01 },
        MeasuredColumn.Number(PixelsWide, "pixels", 1, "the width of the image the page is") with { Tolerance = 16 },
        MeasuredColumn.Number(PixelsHigh, "pixels", 1, "the height of the image the page is") with { Tolerance = 16 },
        MeasuredColumn.Number(Dpi, "dpi", 1, "the image's resolution on the page") with { Tolerance = 5 },
        MeasuredColumn.Number(GroundRed, "levels", 1, "the red of the colour most of a drawn page, or of an image dark all over, has under its text, 0 to 255 (white: 255 of each)") with { Tolerance = 6 },
        MeasuredColumn.Number(GroundGreen, "levels", 1, "its green") with { Tolerance = 6 },
        MeasuredColumn.Number(GroundBlue, "levels", 1, "its blue") with { Tolerance = 6 },
    ];

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? new PageMeasureSettings(options) : throw new ArgumentException($"The page measure {Name} takes no setting, not '{options.Keys.First()}'.", nameof(options));
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        string source = page.Source.ToString().ToLowerInvariant();
        if (page.Content is { } content)
        {
            if (!(content.Width > 0) || !(content.Height > 0))
            {
                rows.Unknown("the page has no size");
                return;
            }

            MeasuredValue wide = MeasuredValue.None, high = MeasuredValue.None, dpi = MeasuredValue.None;
            if (page.Source is MeasuredPageSource.Scan or MeasuredPageSource.Mixed)
            {
                (wide, high) = page.Stored is { } stored ? (stored.Width, stored.Height) : (Math.Round(content.Width * page.PixelsPerPoint), Math.Round(content.Height * page.PixelsPerPoint));
                dpi = Math.Round(page.PixelsPerPoint * 72, 1);
            }

            // A scan's paper is measured with its look.
            MeasuredValue red = MeasuredValue.None, green = MeasuredValue.None, blue = MeasuredValue.None;
            if (page.Source is MeasuredPageSource.Drawn or MeasuredPageSource.Blank)
            {
                (red, green, blue) = DocumentPagePixels.Ground(content) is { } ground ? ((MeasuredValue)ground.Red, (MeasuredValue)ground.Green, (MeasuredValue)ground.Blue) : (NoGround, NoGround, NoGround);
            }

            rows.Add(1, source, WayOf(content.Width, content.Height), content.Rotation.ToString(CultureInfo.InvariantCulture), Math.Round(content.Width, 2), Math.Round(content.Height, 2),
                content.Width / content.Height, wide, high, dpi, red, green, blue);
            return;
        }

        var image = page.Stored;
        var (width, height) = image is null ? (page.Pixels.Width, page.Pixels.Height) : (image.Width, image.Height);
        if (width <= 0 || height <= 0)
        {
            rows.Unknown("the image has no size");
            return;
        }

        // An image that is dark all over says its ground; light paper is its look's.
        var (dark, darkGreen, darkBlue) = (MeasuredValue.None, MeasuredValue.None, MeasuredValue.None);
        if (page.HasPixels && PageInk.Of(page).IsDark)
        {
            int[] middle = [.. LookColour.Planes(page.Pixels).Select(Middle)];
            (dark, darkGreen, darkBlue) = middle.Length >= 3 ? (middle[0], middle[1], middle[2]) : (middle[0], middle[0], middle[0]);
        }

        rows.Add(1, source, WayOf(width, height), MeasuredValue.None, MeasuredValue.Unknown(NoPaper), MeasuredValue.Unknown(NoPaper), (double)width / height, width, height, MeasuredValue.Unknown(NoPaper), dark, darkGreen, darkBlue);
    }

    /// <inheritdoc/>
    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count == 0)
        {
            return;
        }

        // A page whose paper is known is as large as that at the resolution it is drawn at; an image is as many pixels, no more
        // than a page of paper takes at that resolution.
        var (wide, high) = (rows.Value(0, Width).Or(0) * page.PixelsPerPoint, rows.Value(0, Height).Or(0) * page.PixelsPerPoint);
        if (!(wide > 0) || !(high > 0))
        {
            (wide, high) = (rows.Value(0, PixelsWide).Or(0), rows.Value(0, PixelsHigh).Or(0));
            double most = Longest * page.PixelsPerPoint, fit = Math.Min(1, most / Math.Max(1, Math.Max(wide, high)));
            (wide, high) = (wide * fit, high * fit);
        }

        if (wide > 0 && high > 0)
        {
            if (rows.Value(0, GroundRed) is { IsNumber: true } red && rows.Value(0, GroundGreen) is { IsNumber: true } green && rows.Value(0, GroundBlue) is { IsNumber: true } blue)
            {
                page.Page("paper", string.Create(CultureInfo.InvariantCulture, $"{(int)red.Number:x2}{(int)green.Number:x2}{(int)blue.Number:x2}"));
            }

            page.Page("width", Math.Clamp(Math.Round(wide), 64, 20000));
            page.Page("height", Math.Clamp(Math.Round(high), 64, 20000));
        }
    }

    // The level half of a plane is under.
    private static int Middle(byte[] plane)
    {
        var counts = new int[256];
        foreach (byte level in plane)
        {
            counts[level]++;
        }

        int at = 0;
        for (int seen = counts[0]; seen < plane.Length / 2 && at < 255; seen += counts[at])
        {
            at++;
        }

        return at;
    }

    private static string WayOf(float width, float height) => MathF.Abs(width - height) <= Math.Max(width, height) / Square ? "square" : width > height ? "landscape" : "portrait";
}
