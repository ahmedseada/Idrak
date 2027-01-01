// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;

namespace Idrak.Imaging.Measures;

/// <summary>The kinds of shapes the measures "shapes" and "shape-counts" tell apart, by name.</summary>
internal static class ShapeKinds
{
    public const string Line = "line", Rule = "rule", Underline = "underline", Strike = "strike", Box = "box", Grid = "grid", Circle = "circle", Ellipse = "ellipse", Polygon = "polygon", Curve = "curve",
        Fill = "fill", Bars = "bars", Picture = "picture", Watermark = "watermark", Emblem = "emblem", Stamp = "stamp", Signature = "signature", Header = "header", Footer = "footer",
        PageNumber = "page-number";

    /// <summary>Every kind, in the order the counts' columns have, with the column's name (its plural) and what it is.</summary>
    public static readonly (string Kind, string Plural, string Summary)[] All =
    [
        (Line, "lines", "straight lines, any way they run"),
        (Rule, "rules", "level lines across a good part of the page that touch no other"),
        (Underline, "underlines", "lines right under words, as long as the words"),
        (Strike, "strikes", "level lines through the middle of words, as long as the words"),
        (Box, "boxes", "rectangles, with square or round corners, all sides drawn or some"),
        (Grid, "grids", "rows and columns: tables, ruled lines"),
        (Circle, "circles", "rings and discs"),
        (Ellipse, "ellipses", "ovals"),
        (Polygon, "polygons", "closed shapes of straight sides that are no rectangle"),
        (Curve, "curves", "open curves and bent lines"),
        (Fill, "fills", "areas of one colour with no line round them"),
        (Bars, "bars", "rows of upright bars side by side"),
        (Picture, "pictures", "pictures and drawings that are none of the other kinds"),
        (Watermark, "watermarks", "pale pictures or words behind or over the page's text"),
        (Emblem, "emblems", "small compact marks at the page's head or alone in its middle, by their size and place"),
        (Stamp, "stamps", "marks with a rim, coloured or turned, by their look and place"),
        (Signature, "signatures", "marks of thin long strokes taller than the text, by their look and place"),
        (Header, "headers", "what stands at the page's top on the document's other pages too"),
        (Footer, "footers", "what stands at the page's bottom on the document's other pages too"),
        (PageNumber, "page-numbers", "numbers at the page's top or bottom that count its document's pages"),
    ];

    /// <summary>The place of <paramref name="kind"/> in <see cref="All"/>.</summary>
    public static int IndexOf(string kind) => Array.FindIndex(All, k => k.Kind == kind);
}

/// <summary>A colour of a shape: red, green and blue from 0 to 1.</summary>
internal readonly record struct ShapeColour(float Red, float Green, float Blue)
{
    public static ShapeColour White => new(1, 1, 1);

    /// <summary>How dark it is: 0 white, 1 black.</summary>
    public float Darkness => 1 - (0.299f * Red + 0.587f * Green + 0.114f * Blue);

    /// <summary>The largest difference of a channel to <paramref name="other"/>'s.</summary>
    public float Apart(ShapeColour other) => Math.Max(Math.Abs(Red - other.Red), Math.Max(Math.Abs(Green - other.Green), Math.Abs(Blue - other.Blue)));

    /// <summary>This colour laid over <paramref name="under"/> at <paramref name="alpha"/>.</summary>
    public ShapeColour Over(ShapeColour under, float alpha) => new(under.Red + (Red - under.Red) * alpha, under.Green + (Green - under.Green) * alpha, under.Blue + (Blue - under.Blue) * alpha);

    /// <summary>This colour, as pale as it is on white, at its full strength: the ink that shows as it when only some of it does.</summary>
    public ShapeColour Full()
    {
        float most = 1 - Math.Min(Red, Math.Min(Green, Blue));
        return most <= 0 ? White : new ShapeColour(1 - (1 - Red) / most, 1 - (1 - Green) / most, 1 - (1 - Blue) / most);
    }

    /// <summary>The hue's name ("none" under a saturation of <paramref name="grey"/>) and the saturation, as the measure "fonts" names colours.</summary>
    public (string Hue, double Saturation) Named(float grey) => FontsMeasure.ColourOf(DocumentColour.Rgb(Math.Clamp(Red, 0, 1), Math.Clamp(Green, 0, 1), Math.Clamp(Blue, 0, 1)), grey);
}

/// <summary>Ink added up: its mean colour, and whether it is of one hue.</summary>
internal struct ShapeInkMix
{
    private double _red, _green, _blue, _all, _strength;

    public void Add(ShapeColour colour, double weight)
    {
        (_red, _green, _blue, _all) = (_red + colour.Red * weight, _green + colour.Green * weight, _blue + colour.Blue * weight, _all + weight);
        _strength += Strength(colour.Red, colour.Green, colour.Blue) * weight;
    }

    /// <summary>The mean colour; black for no ink.</summary>
    public readonly ShapeColour Colour => _all > 0 ? new ShapeColour((float)(_red / _all), (float)(_green / _all), (float)(_blue / _all)) : new ShapeColour(0, 0, 0);

    /// <summary>How far its colours are of one hue: 1 all of them (or ink of no colour), less the more they lie apart.</summary>
    public readonly float OneHue => _strength > 0.08 * _all ? (float)(Strength(_red, _green, _blue) / _strength) : 1;

    // How far a colour is from grey.
    private static double Strength(double red, double green, double blue)
    {
        double grey = (red + green + blue) / 3;
        return Math.Sqrt((red - grey) * (red - grey) + (green - grey) * (green - grey) + (blue - grey) * (blue - grey));
    }
}

/// <summary>How sure a shape's kind is.</summary>
internal enum ShapeCertainty : byte
{
    /// <summary>The document draws it.</summary>
    Drawn,

    /// <summary>It is measured on the page's pixels.</summary>
    Seen,

    /// <summary>It is there, and its kind is told by its look and place alone.</summary>
    Likely,
}

/// <summary>A shape found on a page. Places and sizes are in the page's own units (points or pixels), from its top-left corner.</summary>
internal sealed record FoundShape(string Kind, ShapeCertainty Certainty, float X, float Y, float Width, float Height)
{
    public float Right => X + Width;

    public float Bottom => Y + Height;

    public float MiddleX => X + Width / 2;

    public float MiddleY => Y + Height / 2;

    /// <summary>The line's width; 0 for none.</summary>
    public float Stroke { get; init; }

    /// <summary>"solid", "dashed", "dotted" or "none".</summary>
    public string Line { get; init; } = "none";

    /// <summary>The colour of its line or its ink; null when it has none (a fill, a picture).</summary>
    public ShapeColour? Ink { get; init; }

    /// <summary>"yes", "part" (some cells of a grid) or "no".</summary>
    public string Filled { get; init; } = "no";

    /// <summary>What it is filled with, or null.</summary>
    public ShapeColour? Fill { get; init; }

    /// <summary>Which cells of a grid are filled, where some are: whole rows "R1", whole columns "C1", single cells "2.3", from the top and the left; null when all or none are.</summary>
    public string? Cells { get; init; }

    /// <summary>The two main colours of a picture or an emblem and how much of its box they cover; null where they are not told.</summary>
    public ShapeTones? Tones { get; init; }

    /// <summary>What a watermark shows, "picture" or "words", and "code" for a picture that is a machine-read one; null where it is not told.</summary>
    public string? Shows { get; init; }

    /// <summary>Whether a watermark is of several hues, whose mean is none of them.</summary>
    public bool Several { get; init; }

    /// <summary>Whether a watermark lies over the page's text; null where it is not told.</summary>
    public bool? Over { get; init; }

    /// <summary>How it is turned, counterclockwise in degrees; for a line, the way it runs (0 level, 90 upright).</summary>
    public float Turn { get; init; }

    /// <summary>How round a box's corners are: their radius over its smaller side.</summary>
    public float Corner { get; init; }

    /// <summary>How many corners a polygon has; 0 for any other shape.</summary>
    public int Corners { get; init; }

    /// <summary>The sides drawn: "all", "none" or a list such as "top:bottom" (top, right, bottom, left); null where there are none to draw.</summary>
    public string? Sides { get; init; }

    /// <summary>A grid's columns' edges from the left, as shares of its width, its own sides (0 and 1) among them; null for no grid.</summary>
    public float[]? Columns { get; init; }

    /// <summary>Its rows' edges from the top, as shares of its height.</summary>
    public float[]? Rows { get; init; }

    /// <summary>Which of a grid's inner lines are drawn: "on", "rows", "cols" or "off"; null for no grid.</summary>
    public string? Inner { get; init; }

    /// <summary>How many lines of text stand in it (a box, a grid); null where that says nothing.</summary>
    public int? Lines { get; init; }

    /// <summary>Whether it stands at the same place on the document's other pages: null when that is not known.</summary>
    public bool? Repeats { get; init; }

    /// <summary>The share of the smaller of two shapes' boxes that lies in the other.</summary>
    public float Shared(FoundShape other)
    {
        float w = Math.Min(Right, other.Right) - Math.Max(X, other.X), h = Math.Min(Bottom, other.Bottom) - Math.Max(Y, other.Y);
        float least = Math.Min(Width * Height, other.Width * other.Height);
        return w <= 0 || h <= 0 || least <= 0 ? 0 : w * h / least;
    }
}

/// <summary>What was found on a page: its shapes from the top down, and the kinds that could not be told on it, each with why.</summary>
internal sealed class PageShapes(float width, float height, IReadOnlyList<FoundShape> shapes, IReadOnlyDictionary<string, string> unknown)
{
    /// <summary>The page's width in the shapes' units.</summary>
    public float Width { get; } = width;

    /// <summary>Its height.</summary>
    public float Height { get; } = height;

    public IReadOnlyList<FoundShape> Shapes { get; } = shapes;

    /// <summary>The kinds the page cannot be asked about, by name, with why.</summary>
    public IReadOnlyDictionary<string, string> Unknown { get; } = unknown;

    // The shapes found on a page, kept for the measures of the page that ask with the same settings.
    private sealed class Kept
    {
        public ConcurrentDictionary<string, Lazy<PageShapes?>> By { get; } = new(StringComparer.Ordinal);
    }

    /// <summary>The shapes of <paramref name="page"/>, found once for all measures that ask with the same settings; null when none can be told (<see cref="Why"/>).</summary>
    public static PageShapes? Of(MeasuredPage page, ShapeSettings settings)
    {
        var kept = page.Shared(_ => new Kept());
        return kept.By.GetOrAdd(settings.Key, _ => new Lazy<PageShapes?>(() => Find(page, settings), LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    /// <summary>Why no shape can be told on a page <see cref="Of"/> gives none for.</summary>
    public static string Why(MeasuredPage page) =>
        page.Source is MeasuredPageSource.Blank or MeasuredPageSource.Drawn ? "the page has no size" : "the image is too small to tell shapes from letters";

    private static PageShapes? Find(MeasuredPage page, ShapeSettings settings)
    {
        var unknown = new Dictionary<string, string>(StringComparer.Ordinal);
        List<FoundShape> shapes;
        IReadOnlyList<WordSpan> words;
        float width, height;
        switch (page.Source)
        {
            case MeasuredPageSource.Blank:
            case MeasuredPageSource.Drawn:
                (width, height) = (page.Content!.Width, page.Content.Height);
                if (!(width > 0) || !(height > 0))
                {
                    return null;
                }

                (shapes, words) = ShapeDrawn.Find(page, settings);
                ShapeRepeats.Add(page, shapes, unknown, settings);
                break;
            default:
                var image = page.Pixels;
                (width, height) = (image.Width, image.Height);
                if (Math.Min(image.Width, image.Height) < settings.PixelsLeast)
                {
                    return null;
                }

                (shapes, words) = ShapePixels.Find(page, settings, unknown);
                if (page is { Source: MeasuredPageSource.Mixed, Content: { } content })
                {
                    Lay(shapes, ShapeDrawn.Find(page, settings).Shapes, width / content.Width, width, height, settings.Pale);
                }

                foreach (string kind in (ReadOnlySpan<string>)[ShapeKinds.Header, ShapeKinds.Footer, ShapeKinds.PageNumber])
                {
                    unknown[kind] = "an image does not say what repeats on other pages";
                }

                break;
        }

        if (!settings.Likely)
        {
            foreach (string kind in (ReadOnlySpan<string>)[ShapeKinds.Emblem, ShapeKinds.Stamp, ShapeKinds.Signature])
            {
                unknown[kind] = "the kinds told by their look were not asked for";
            }
        }

        shapes.RemoveAll(s => s.Right < 0 || s.Bottom < 0 || s.X > width || s.Y > height);
        for (int i = 0; i < shapes.Count; i++)
        {
            shapes[i] = Shown(shapes[i], width, height, settings);
            if (shapes[i].Kind is ShapeKinds.Box or ShapeKinds.Grid or ShapeKinds.Circle or ShapeKinds.Ellipse or ShapeKinds.Polygon)
            {
                shapes[i] = shapes[i] with { Lines = LinesIn(shapes[i], words) };
            }
        }

        // From the top down, then from the left: the order the page is looked at, whatever drew the shapes first.
        shapes.Sort((a, b) => (a.Y, a.X, a.Height, a.Width).CompareTo((b.Y, b.X, b.Height, b.Width)) is var c && c != 0 ? c : string.CompareOrdinal(a.Kind, b.Kind));
        return new PageShapes(width, height, shapes, unknown);
    }

    // What shows of a shape: an area or a picture ends where the page does (a shape of lines keeps the size it was drawn
    // with), and a picture or a mark of broad ink has no line.
    private static FoundShape Shown(FoundShape shape, float width, float height, ShapeSettings settings)
    {
        if (shape.Kind is ShapeKinds.Picture or ShapeKinds.Emblem or ShapeKinds.Stamp or ShapeKinds.Signature or ShapeKinds.Watermark && shape.Stroke > settings.LineMost * width)
        {
            shape = shape with { Stroke = 0, Line = "none" };
        }

        if (shape.Kind is ShapeKinds.Picture or ShapeKinds.Fill or ShapeKinds.Watermark or ShapeKinds.Bars or ShapeKinds.Header or ShapeKinds.Footer
            && (shape.X < 0 || shape.Y < 0 || shape.Right > width || shape.Bottom > height))
        {
            float x = Math.Max(0, shape.X), y = Math.Max(0, shape.Y);
            shape = shape with { X = x, Y = y, Width = Math.Min(width, shape.Right) - x, Height = Math.Min(height, shape.Bottom) - y };
        }

        return shape;
    }

    // How many lines of text stand in a shape: the different heights its words stand at.
    private static int LinesIn(FoundShape shape, IReadOnlyList<WordSpan> words)
    {
        var lines = new List<(float Baseline, float Size)>();
        foreach (var word in words)
        {
            float middle = word.Baseline - 0.3f * word.Size;
            if (word.X0 >= shape.X - word.Size && word.X1 <= shape.Right + word.Size && middle > shape.Y && middle < shape.Bottom)
            {
                lines.Add((word.Baseline, word.Size));
            }
        }

        lines.Sort();
        int count = 0;
        float last = float.MinValue;
        foreach (var (baseline, size) in lines)
        {
            if (baseline - last > 0.5f * size)
            {
                count++;
                last = baseline;
            }
        }

        return count;
    }

    // The shapes a document draws over an image: they are exact, and take the place of what the pixels show of them. What
    // else is seen at their place stays (a frame behind a watermark), but in a small picture or a mark, which is one thing.
    private static void Lay(List<FoundShape> seen, List<FoundShape> drawn, float scale, float width, float height, float pale)
    {
        var own = drawn.ConvertAll(s => s with { X = s.X * scale, Y = s.Y * scale, Width = s.Width * scale, Height = s.Height * scale, Stroke = s.Stroke * scale });
        float near = SameWithin * width;
        seen.RemoveAll(s => own.Exists(o =>
        {
            // A watermark is what the page's shapes and text stand on: it is none of them.
            if (o.Kind == ShapeKinds.Watermark && s.Kind is not (ShapeKinds.Watermark or ShapeKinds.Picture or ShapeKinds.Fill))
            {
                return false;
            }

            // Both a little larger, so that lines have an area too.
            FoundShape a = Larger(s, near), b = Larger(o, near);
            float ratio = a.Width * a.Height / (b.Width * b.Height);
            bool whole = o.Kind is ShapeKinds.Picture or ShapeKinds.Emblem or ShapeKinds.Stamp or ShapeKinds.Signature or ShapeKinds.Bars && o.Width * o.Height < LargePicture * width * height;
            return a.Shared(b) > 0.6f && ratio < 3 && (whole || ratio > 1 / 3f || s.Kind == ShapeKinds.Watermark && o.Kind == ShapeKinds.Watermark);
        }));
        ShapeTints.Spots(seen, own.FindAll(o => o.Kind == ShapeKinds.Watermark), pale);     // what the pixels show of a mark the document draws
        seen.AddRange(own);

        static FoundShape Larger(FoundShape shape, float by) => shape with { X = shape.X - by, Y = shape.Y - by, Width = shape.Width + 2 * by, Height = shape.Height + 2 * by };
    }

    // How near two shapes' edges are taken for one (a share of the page's width), and the share of the page from which on a
    // picture is what the page's shapes stand on, and not one of them.
    private const float SameWithin = 0.004f, LargePicture = 0.3f;
}

/// <summary>What the finding of shapes goes by, each a setting of the measures ("shapes.line-least=0.03").</summary>
internal sealed class ShapeSettings : PageMeasureSettings
{
    /// <summary>The settings that are numbers: each key with its default, its least and its most, and what it says.</summary>
    public static readonly (string Name, float Default, float Least, float Most, string Summary)[] Numbers =
    [
        ("least", 0.012f, 0, 1, "the longer side of the smallest shape counted, a share of the page's width"),
        ("line-least", 0.04f, 0, 1, "the shortest line counted, a share of the page's width"),
        ("line-most", 0.008f, 0, 1, "the widest stroke of a line, a share of the page's width: a wider one is a fill"),
        ("join", 0.006f, 0, 1, "the gap a line may have and still be one line, a share of the page's width"),
        ("align", 0.004f, 0, 1, "how far two edges may lie apart and still be the same edge, a share of the page's width"),
        ("rule", 0.4f, 0, 1, "the length from which on a level line that touches no other is a rule, a share of the page's width"),
        ("grey", 0.12f, 0, 1, "the saturation from which on a colour has a name"),
        ("pale", 0.5f, 0, 1, "how much of a large picture or word shows at most for it to be a watermark"),
        ("watermark", 0.05f, 0, 1, "the smallest watermark, a share of the page's area"),
        ("band", 0.2f, 0, 0.5f, "how far down from the top and up from the bottom headers and footers are looked for, a share of the page's height"),
        ("repeat-pages", 8, 1, 1000, "the pages of a document read to see what repeats on them"),
        ("repeat-share", 0.4f, 0, 1, "the share of those pages something stands on for it to repeat"),
        ("mark-least", 0.025f, 0, 1, "the smallest emblem, stamp or signature: its longer side, a share of the page's width"),
        ("mark-most", 0.45f, 0, 1, "the largest one"),
        ("head", 0.3f, 0, 1, "how far down the page an emblem stands at most, a share of its height, unless it stands alone in the middle"),
        ("foot", 0.3f, 0, 1, "how far down the page a stamp or a signature starts at least, a share of its height"),
        ("pixels-least", 400, 8, 100_000, "the smaller side of an image, in pixels, from which on its shapes are told: on a smaller one (a cut-out line of text) letters look like lines"),
    ];

    /// <summary>The key that says whether the kinds that are only likely are told: on or off.</summary>
    public const string LikelyKey = "likely";

    private readonly float[] _values;

    private ShapeSettings(IReadOnlyDictionary<string, string> options, float[] values, bool likely) : base(options)
    {
        (_values, Likely) = (values, likely);
        Key = string.Join(',', values.Select(v => v.ToString("R", CultureInfo.InvariantCulture))) + (likely ? "+" : "-");
    }

    /// <summary>The settings as one text, the same for the same settings.</summary>
    public string Key { get; }

    public bool Likely { get; }

    public float Least => _values[0];

    public float LineLeast => _values[1];

    public float LineMost => _values[2];

    public float Join => _values[3];

    public float Align => _values[4];

    public float Rule => _values[5];

    public float Grey => _values[6];

    public float Pale => _values[7];

    public float Watermark => _values[8];

    public float Band => _values[9];

    public int RepeatPages => (int)_values[10];

    public float RepeatShare => _values[11];

    public float MarkLeast => _values[12];

    public float MarkMost => _values[13];

    public float Head => _values[14];

    public float Foot => _values[15];

    public float PixelsLeast => _values[16];

    /// <summary>The keys the measures take.</summary>
    public static OptionKeys Keys { get; } = new([.. Numbers.Select(n => n.Name), LikelyKey]);

    /// <summary>The settings <paramref name="options"/> of the measure <paramref name="measure"/> give.</summary>
    /// <exception cref="ArgumentException">A key there is none of, or a value out of its range.</exception>
    public static ShapeSettings Read(string measure, IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var values = Array.ConvertAll(Numbers, n => n.Default);
        bool likely = true;
        foreach (var (key, value) in options)
        {
            int at = Array.FindIndex(Numbers, n => n.Name.Equals(key, StringComparison.OrdinalIgnoreCase));
            if (at >= 0)
            {
                values[at] = PageOptions.Number($"The page measure {measure}'s {Numbers[at].Name}", value, Numbers[at].Least, Numbers[at].Most);
            }
            else if (key.Equals(LikelyKey, StringComparison.OrdinalIgnoreCase))
            {
                likely = PageOptions.Switch($"The page measure {measure}'s {LikelyKey}", value);
            }
            else
            {
                throw new ArgumentException($"The page measure {measure} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
            }
        }

        return new ShapeSettings(options, values, likely);
    }
}
