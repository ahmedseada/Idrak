// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Imaging.Measures;

/// <summary>
/// "shapes": the shapes on a page, a row each: what it is, where it stands and how large it is (shares of the page), its
/// line's width and kind, its colours, its turn, whether it is filled, a grid's rows and columns, and whether it repeats on
/// the document's other pages. From a document's drawing exactly; from the pixels of a scan or an image as far as they tell.
/// How sure a row is stands in it: drawn, seen, or likely (its kind told by its look and place alone).
/// </summary>
internal sealed class ShapesMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Kind = "kind", Found = "found", X = "x", Y = "y", Width = "width", Height = "height", Stroke = "stroke", Line = "line", Ink = "ink", Colour = "colour",
        Saturation = "saturation", Filled = "filled", Fill = "fill", FillColour = "fill-colour", FillSaturation = "fill-saturation", Cells = "filled-cells", Shows = "shows", Over = "over", Cover = "cover", Turn = "turn", Corner = "corner", Corners = "corners", Sides = "sides", RowCount = "rows", ColumnCount = "columns",
        Heights = "heights", Widths = "widths", Inner = "inner", TextLines = "text-lines", Repeats = "repeats";

    /// <summary>The colour of a watermark of more hues than one.</summary>
    public const string Several = "several";

    // A pale mark whose channels lie less than this apart has no hue to read.
    private const double LeastHue = 0.01;

    // The most rows or columns whose sizes are written out: more are told by their number.
    private const int MostSizes = 40;

    // Rows (or columns) whose sizes are all within this share of the middle one are even.
    private const float Even = 0.04f;

    public string Name => PageMeasures.Shapes;

    public string Summary => "the shapes on a page: lines, boxes, grids, circles, fills, pictures, watermarks, marks, headers and footers, each with its place, size, line and colours";

    public string Of => "shapes";

    public PageMeasureReads Reads => PageMeasureReads.Content | PageMeasureReads.Images;

    public IReadOnlySet<string> Keys => ShapeSettings.Keys;

    public IReadOnlyList<string> Sets => ShapeLikeness.Sets;

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Word(Kind, $"what it is: {string.Join(", ", ShapeKinds.All.Select(k => k.Kind))}"),
        MeasuredColumn.Word(Found, "how sure that is: drawn (the document draws it), seen (measured on the pixels), likely (its kind told by its look and place alone)"),
        MeasuredColumn.Number(X, "share", 0.005, "its left edge, a share of the page's width") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Y, "share", 0.005, "its top edge, a share of the page's height") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Width, "share", 0.005, "its width, a share of the page's") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Height, "share", 0.005, "its height, a share of the page's") with { Tolerance = 0.01 },
        MeasuredColumn.Number(Stroke, "thousandths", 0.1, "how wide its line is, in thousandths of the page's width") with { Tolerance = 0.5 },
        MeasuredColumn.Word(Line, "its line: solid, dashed, dotted or none"),
        MeasuredColumn.Number(Ink, "", 0.02, "how dark its line or its ink is (0 white, 1 black)") with { Tolerance = 0.1 },
        MeasuredColumn.Word(Colour, "that colour's hue by name, none for black, grey and white, several for a watermark of more than one"),
        MeasuredColumn.Number(Saturation, "", 0.05, "how strong that colour is (0 grey, 1 pure)") with { Tolerance = 0.1 },
        MeasuredColumn.Word(Filled, "whether it is filled: yes, no, or part (some cells of a grid)"),
        MeasuredColumn.Number(Fill, "", 0.02, "how dark what fills it is (0 white, 1 black)") with { Tolerance = 0.05 },
        MeasuredColumn.Word(FillColour, "the filling's hue by name"),
        MeasuredColumn.Number(FillSaturation, "", 0.05, "how strong the filling's colour is (0 grey, 1 pure)") with { Tolerance = 0.1 },
        MeasuredColumn.Word(Cells, $"which of a grid's cells are filled, where some are: whole rows R1, whole columns C1, single cells 2.3 (row.column), from the top and the left (at most {MostSizes})"),
        MeasuredColumn.Word(Shows, "what a watermark shows: a picture or words; of a picture, code for a square machine-read one"),
        MeasuredColumn.Number(Cover, "share", 0.05, "how much of a picture's or an emblem's box is covered; its main colour is told as its ink, the next one as its filling") with { Tolerance = 0.15 },
        MeasuredColumn.Word(Over, "whether a watermark lies over the page's text: yes or no"),
        MeasuredColumn.Number(Turn, "degrees", 1, "how it is turned, counterclockwise; of a line, the way it runs (0 level, 90 upright)") with { Tolerance = 2 },
        MeasuredColumn.Number(Corner, "share", 0.01, "how round a box's corners are: their radius over its smaller side") with { Tolerance = 0.03 },
        MeasuredColumn.Number(Corners, "", 1, "how many corners a polygon has"),
        MeasuredColumn.Word(Sides, "the sides drawn of a box or a grid: all, none, or a list of top, right, bottom and left"),
        MeasuredColumn.Number(RowCount, "", 1, "a grid's rows"),
        MeasuredColumn.Number(ColumnCount, "", 1, "a grid's columns"),
        MeasuredColumn.Word(Heights, $"its rows' heights from the top, in hundredths of its own, or even (at most {MostSizes})"),
        MeasuredColumn.Word(Widths, $"its columns' widths from the left, in hundredths of its own, or even (at most {MostSizes})"),
        MeasuredColumn.Word(Inner, "which of a grid's inner lines are drawn: on, rows, cols or off"),
        MeasuredColumn.Number(TextLines, "", 1, "how many lines of text stand in a box, a grid or a closed shape"),
        MeasuredColumn.Word(Repeats, "whether it stands at the same place on the document's other pages: yes or no"),
    ];

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options) => ShapeSettings.Read(Name, options);

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        var own = settings as ShapeSettings ?? ShapeSettings.Read(Name, settings.Options);
        if (PageShapes.Of(page, own) is not { } found)
        {
            rows.Unknown(PageShapes.Why(page));
            return;
        }

        foreach (var one in found.Shapes)
        {
            // A picture's two main colours stand where a drawing's ink and filling do.
            var shape = one.Tones is { } tones ? one with { Ink = tones.Main, Fill = tones.Other } : one;
            var (hue, saturation) = shape.Ink is { } ink ? ink.Named(own.Grey) : default;
            if (shape is { Kind: ShapeKinds.Watermark, Ink: { } pale })
            {
                // A pale colour is near white whatever its hue: that is read as it is at its full strength, unless next to nothing of it is left.
                hue = shape.Several ? Several : saturation >= LeastHue ? pale.Full().Named(own.Grey).Hue : "none";
            }

            rows.Add(1, shape.Kind, shape.Certainty switch { ShapeCertainty.Drawn => "drawn", ShapeCertainty.Seen => "seen", _ => "likely" },
                Share(shape.X, found.Width), Share(shape.Y, found.Height), Share(shape.Width, found.Width), Share(shape.Height, found.Height),
                shape.Stroke > 0 ? Math.Round(1000 * shape.Stroke / found.Width, 2) : MeasuredValue.None, shape.Line,
                shape.Ink is { } dark ? Math.Round(Math.Clamp(dark.Darkness, 0, 1), 2) : MeasuredValue.None, hue is null ? MeasuredValue.None : hue, hue is null ? MeasuredValue.None : saturation,
                shape.Filled, shape.Fill is { } fill ? Math.Round(Math.Clamp(fill.Darkness, 0, 1), 2) : MeasuredValue.None, shape.Fill is { } tint ? tint.Named(own.Grey).Hue : MeasuredValue.None,
                shape.Fill is { } strong ? strong.Named(own.Grey).Saturation : MeasuredValue.None,
                shape.Cells is { } cells ? cells.Count(c => c == ':') < MostSizes ? cells : MeasuredValue.Unknown("more cells than are written out") : MeasuredValue.None,
                shape.Shows is { } shows ? shows : MeasuredValue.None, shape.Tones is { } covered ? Math.Round(Math.Clamp(covered.Cover, 0, 1), 2) : MeasuredValue.None, shape.Over is { } over ? over ? "yes" : "no" : MeasuredValue.None,
                Math.Round(shape.Turn, 1) + 0.0, shape.Kind == ShapeKinds.Box ? Math.Round(shape.Corner, 3) : MeasuredValue.None, shape.Corners is > 0 and var corners ? corners : MeasuredValue.None, shape.Sides is { } sides ? sides : MeasuredValue.None,
                shape.Rows is { } r ? r.Length - 1 : MeasuredValue.None, shape.Columns is { } c ? c.Length - 1 : MeasuredValue.None, Sizes(shape.Rows), Sizes(shape.Columns),
                shape.Inner is { } inner ? inner : MeasuredValue.None, shape.Lines is { } lines ? lines : MeasuredValue.None,
                shape.Repeats is { } repeats ? repeats ? "yes" : "no" : MeasuredValue.Unknown(page.Content is null || page.Source != MeasuredPageSource.Drawn ? "an image does not say what repeats on other pages" : "a page alone does not say what repeats"));
        }
    }

    public void Set(MeasuredRows rows, PageLikeness page) => ShapeLikeness.Set(rows, page);

    private static double Share(float value, float whole) => Math.Round(value / (double)whole, 4) + 0.0;

    // The sizes between a grid's edges: "even", or each in hundredths ("20:50:30").
    private static MeasuredValue Sizes(float[]? edges)
    {
        if (edges is null || edges.Length < 2)
        {
            return MeasuredValue.None;
        }

        var sizes = new float[edges.Length - 1];
        for (int i = 0; i < sizes.Length; i++)
        {
            sizes[i] = edges[i + 1] - edges[i];
        }

        float middle = sizes.Order().ElementAt(sizes.Length / 2);
        if (Array.TrueForAll(sizes, s => Math.Abs(s - middle) <= Even * middle + 0.004f))
        {
            return "even";
        }

        return sizes.Length > MostSizes ? MeasuredValue.Unknown("more rows or columns than are written out") : string.Join(':', sizes.Select(s => Math.Max(1, Math.Round(100 * s)).ToString("0", CultureInfo.InvariantCulture)));
    }
}

/// <summary>
/// "shape-counts": how many shapes of each kind a page has, a row a page and a column a kind: what the chance of a page to
/// have one is read from. The same shapes "shapes" gives a row each (with the same settings); a kind the page cannot be
/// asked about is unknown, never none.
/// </summary>
internal sealed class ShapeCountsMeasure : IPageMeasure
{
    public string Name => PageMeasures.ShapeCounts;

    public string Summary => "how many shapes of each kind a page has, a column a kind: the share of pages with one is the chance to draw it";

    public string Of => "pages";

    public PageMeasureReads Reads => PageMeasureReads.Content | PageMeasureReads.Images;

    public IReadOnlySet<string> Keys => ShapeSettings.Keys;

    public IReadOnlyList<MeasuredColumn> Columns { get; } = [.. ShapeKinds.All.Select(k => MeasuredColumn.Number(k.Plural, "", 1, k.Summary))];

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options) => ShapeSettings.Read(Name, options);

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        if (PageShapes.Of(page, settings as ShapeSettings ?? ShapeSettings.Read(Name, settings.Options)) is not { } found)
        {
            rows.Unknown(PageShapes.Why(page));
            return;
        }

        var counts = new int[ShapeKinds.All.Length];
        foreach (var shape in found.Shapes)
        {
            counts[ShapeKinds.IndexOf(shape.Kind)]++;
        }

        // A kind that cannot be told on the page is unknown unless one was found all the same.
        rows.Add(1, Array.ConvertAll(ShapeKinds.All, k =>
            counts[ShapeKinds.IndexOf(k.Kind)] is > 0 and var count ? count : found.Unknown.TryGetValue(k.Kind, out string? why) ? MeasuredValue.Unknown(why) : (MeasuredValue)0.0));
    }
}
