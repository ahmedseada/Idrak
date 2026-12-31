// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// "layout": how a page's text lies on it, one row a page with text: the margins, the columns, the lines and what is
/// between them, how they are aligned, how much of the page they fill, and the way they run. From a document's own runs, or
/// from an image's ink, in shares of the page, so that a scan and a drawn page compare.
/// </summary>
internal sealed class LayoutMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string Left = "left", Right = "right", Top = "top", Bottom = "bottom", ColumnCount = "columns", Lines = "lines", Pitch = "pitch", PitchShare = "pitch-share", Paragraph = "paragraph",
        Align = "align", Full = "full", Runs = "runs", InColumns = "in-columns", ParagraphLines = "paragraph-lines", Centred = "centred", Head = "head", Foot = "foot";

    /// <summary>The key of how far a line's end may lie from its column's edge and still be on it, in heights of its letters.</summary>
    public const string EdgeKey = "edge";

    // Fewer lines than this that go on in a next line say nothing about the alignment.
    private const int FewestLines = 3;

    // And fewer lines that are a paragraph of their own nothing about those.
    private const int FewestSingle = 2;

    public string Name => PageMeasures.Layout;

    public string Summary => "how a page's text lies on it: margins, columns, lines, spacing, alignment, how full it is and which way it runs";

    public string Of => "pages";

    public PageMeasureReads Reads => PageMeasureReads.Content | PageMeasureReads.Images;

    public IReadOnlySet<string> Keys { get; } = new OptionKeys(EdgeKey);

    public IReadOnlyList<string> Sets { get; } = ["--page margin", "--page spacing", "--page justify"];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Number(Left, "share", 0.005, "the space left of the text, a share of the page's width") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Right, "share", 0.005, "the space right of it") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Top, "share", 0.005, "the space over the first line, a share of the page's height") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Bottom, "share", 0.005, "the space under the last line") with { Tolerance = 0.02 },
        MeasuredColumn.Number(ColumnCount, "", 1, "the most columns of lines beside each other in any part of the page (a table's too)") with { Tolerance = 0 },
        MeasuredColumn.Number(InColumns, "share", 0.05, "how much of the text stands in columns beside each other") with { Tolerance = 0.15 },
        MeasuredColumn.Number(Lines, "", 1, "the lines of text, each column's by itself") with { Tolerance = 3 },
        MeasuredColumn.Number(Pitch, "pt", 0.25, "the distance from line to line most lines have, in points") with { Tolerance = 1 },
        MeasuredColumn.Number(PitchShare, "share", 0.0005, "that distance as a share of the page's height") with { Tolerance = 0.0015 },
        MeasuredColumn.Number(Paragraph, "", 0.05, "the distance between paragraphs over that between lines") with { Tolerance = 0.15 },
        MeasuredColumn.Number(ParagraphLines, "lines", 0.1, "the lines a paragraph has, on the mean") with { Tolerance = 0.5 },
        MeasuredColumn.Word(Align, "how most of the paragraphs lie, each judged by its own edges: justified, left, right or centred; mixed where no kind has half of the text"),
        MeasuredColumn.Number(Centred, "share", 0.05, "how many of the lines that are a paragraph of their own (headings) stand in the middle") with { Tolerance = 0.15 },
        MeasuredColumn.Number(Head, "share", 0.005, "the space under a line that stands apart at the head of the page; nothing where none does") with { Tolerance = 0.03 },
        MeasuredColumn.Number(Foot, "share", 0.005, "the space over a line that stands apart at its foot") with { Tolerance = 0.03 },
        MeasuredColumn.Number(Full, "share", 0.01, "how much of the page its lines take") with { Tolerance = 0.05 },
        MeasuredColumn.Word(Runs, "which way most of its text runs, as the document says: right-to-left or left-to-right"),
    ];

    private sealed class Settings(IReadOnlyDictionary<string, string> options) : PageMeasureSettings(options)
    {
        public float Edge { get; init; } = 0.8f;
    }

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        float edge = 0.8f;
        foreach (var (key, value) in options)
        {
            edge = key.Equals(EdgeKey, StringComparison.OrdinalIgnoreCase) ? PageOptions.Number($"The page measure {Name}'s {EdgeKey}", value, 0, 10)
                : throw new ArgumentException($"The page measure {Name} takes {string.Join(", ", Keys)}, not '{key}'.", nameof(options));
        }

        return new Settings(options) { Edge = edge };
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        var lines = PageLines.Of(page);
        if (lines.Lines.Count == 0)
        {
            return;                                                            // a page with no line of text
        }

        float edge = settings is Settings own ? own.Edge : ((Settings)Read(settings.Options)).Edge;
        var all = lines.Lines;
        float top = all.Min(l => l.Top), bottom = all.Max(l => l.Base), wide = lines.Width, high = lines.Height, near = edge * lines.LetterHeight;
        double pitch = lines.Pitch, points = lines.Exact ? 1 : page.PixelsPerPoint > 0 ? 1 / page.PixelsPerPoint : 0;
        MeasuredValue few = MeasuredValue.Unknown("too few lines to tell");
        MeasuredValue Told(string? word) => word is null ? few : word;
        MeasuredValue Space(float space) => space > 0 ? Share(space / high) : MeasuredValue.None;
        double taken = all.Sum(l => (double)l.Width * (pitch > 0 ? Math.Min(pitch, 3 * l.Size) : 1.4 * l.Size)) / ((double)wide * high);
        rows.Add(1, Share(lines.Edges.Left / wide), Share((wide - lines.Edges.Right) / wide), Share(top / high), Share((high - bottom) / high), lines.Columns, Math.Round(lines.InColumns, 3), all.Count,
            pitch == 0 ? few : points == 0 ? MeasuredValue.Unknown("an image does not say how large its paper is") : Math.Round(pitch * points, 2),
            pitch == 0 ? few : Math.Round(pitch / high, 5), pitch == 0 ? few : lines.Paragraph == 0 ? MeasuredValue.None : Math.Round(lines.Paragraph, 2),
            pitch == 0 ? few : Math.Round(all.Count / (double)Math.Max(1, lines.Paragraphs.Count), 2), Told(lines.Alignment(near, FewestLines)), lines.Centred(near, FewestSingle) is { } middle ? Math.Round(middle, 2) : few,
            Space(lines.Apart.Head), Space(lines.Apart.Foot), Math.Round(Math.Min(1, taken), 3),
            lines.Outlined ? MeasuredValue.Unknown("its writing is drawn as shapes, which are not read") : Direction(page));
    }

    private static MeasuredValue Share(double share) => Math.Round(Math.Clamp(share, 0, 1), 4);

    private static MeasuredValue Direction(MeasuredPage page)
    {
        if (page.Content is not { } content || page.Source is MeasuredPageSource.Scan or MeasuredPageSource.Mixed)
        {
            return MeasuredValue.Unknown("an image's text is not read");
        }

        long right = 0, all = 0;
        foreach (var line in content.Lines)
        {
            all += line.Text.Length;
            right += line.RightToLeft ? line.Text.Length : 0;
        }

        return all == 0 ? MeasuredValue.Unknown("the document gives no text of its glyphs") : 2 * right > all ? "right-to-left" : "left-to-right";
    }

    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Count == 0)
        {
            return;
        }

        if (rows.Value(0, Left) is { IsNumber: true } left && rows.Value(0, Right) is { IsNumber: true } right)
        {
            page.Page("margin", Math.Clamp((left.Number + right.Number) / 2, 0, 0.4));
        }

        if (rows.Value(0, Align) is { IsWord: true } align)
        {
            page.Page("justify", align.Word == "justified" ? 1 : 0);
        }

        // The spacing is written in the line heights of the font the page is set in, at the size it is set at.
        if (rows.Value(0, PitchShare) is { IsNumber: true } pitch && page.Setting("height") is { } height && page.Setting("size") is { } size && page.Face?.Metrics is { UnitsPerEm: > 0, LineHeight: > 0 } metrics)
        {
            page.Page("spacing", Math.Clamp(pitch.Number * height / (size * metrics.LineHeight / metrics.UnitsPerEm), 0.5, 4));
        }
    }
}
