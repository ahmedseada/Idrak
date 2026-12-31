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
        Align = "align", Full = "full", Runs = "runs";

    /// <summary>The key of how far a line's end may lie from its column's edge and still be on it, in letters.</summary>
    public const string EdgeKey = "edge";

    // Fewer lines than this that go on in a next line say nothing about the alignment.
    private const int FewestLines = 3;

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
        MeasuredColumn.Number(ColumnCount, "", 1, "the columns lines stand in beside each other (a table's too)") with { Tolerance = 0 },
        MeasuredColumn.Number(Lines, "", 1, "the lines of text, each column's by itself") with { Tolerance = 3 },
        MeasuredColumn.Number(Pitch, "pt", 0.25, "the distance from line to line most lines have, in points") with { Tolerance = 1 },
        MeasuredColumn.Number(PitchShare, "share", 0.0005, "that distance as a share of the page's height") with { Tolerance = 0.0015 },
        MeasuredColumn.Number(Paragraph, "", 0.05, "the distance between paragraphs over that between lines") with { Tolerance = 0.15 },
        MeasuredColumn.Word(Align, "justified, left, right, centred or mixed"),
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
        float left = lines.Columns.Min(c => c.Left), right = lines.Columns.Max(c => c.Right), top = all.Min(l => l.Top), bottom = all.Max(l => l.Base), wide = lines.Width, high = lines.Height;
        double pitch = lines.Pitch, points = lines.Exact ? 1 : page.PixelsPerPoint > 0 ? 1 / page.PixelsPerPoint : 0;
        MeasuredValue few = MeasuredValue.Unknown("too few lines to tell");
        double taken = all.Sum(l => (double)l.Width * (pitch > 0 ? Math.Min(pitch, 3 * l.Size) : 1.4 * l.Size)) / ((double)wide * high);
        rows.Add(1, Share(left / wide), Share((wide - right) / wide), Share(top / high), Share((high - bottom) / high), lines.Columns.Count, all.Count,
            pitch == 0 ? few : points == 0 ? MeasuredValue.Unknown("an image does not say how large its paper is") : Math.Round(pitch * points, 2),
            pitch == 0 ? few : Math.Round(pitch / high, 5), pitch == 0 ? few : lines.Paragraph == 0 ? MeasuredValue.None : Math.Round(lines.Paragraph, 2),
            AlignmentOf(lines, edge * lines.Size) is { } align ? align : few, Math.Round(Math.Min(1, taken), 3),
            lines.Outlined ? MeasuredValue.Unknown("its writing is drawn as shapes, which are not read") : Direction(page));
    }

    private static MeasuredValue Share(double share) => Math.Round(Math.Clamp(share, 0, 1), 4);

    // How the lines that go on in a next one lie between their column's edges (a paragraph's last line ends anywhere).
    private static string? AlignmentOf(PageLines lines, float edge)
    {
        int count = 0, both = 0, left = 0, right = 0, centred = 0;
        for (int k = 0; k + 1 < lines.Lines.Count; k++)
        {
            var (line, next) = (lines.Lines[k], lines.Lines[k + 1]);
            if (line.Column != next.Column || lines.Pitch == 0 || next.Base - line.Base > 1.2f * lines.Pitch)
            {
                continue;
            }

            var (from, to) = lines.Columns[Index(lines, line.Column)];
            bool onLeft = line.Left - from <= edge, onRight = to - line.Right <= edge;
            count++;
            both += onLeft && onRight ? 1 : 0;
            left += onLeft ? 1 : 0;
            right += onRight ? 1 : 0;
            centred += Math.Abs(line.Left - from - (to - line.Right)) <= 2 * edge ? 1 : 0;
        }

        return count < FewestLines ? null : both >= 0.6 * count ? "justified" : centred >= 0.7 * count && left < 0.7 * count && right < 0.7 * count ? "centred"
            : left >= 0.7 * count && left >= right ? "left" : right >= 0.7 * count ? "right" : "mixed";
    }

    // The columns are told in order; a column no line was left in has no place among them.
    private static int Index(PageLines lines, int column) => lines.Lines.Select(l => l.Column).Distinct().Order().TakeWhile(c => c != column).Count();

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
