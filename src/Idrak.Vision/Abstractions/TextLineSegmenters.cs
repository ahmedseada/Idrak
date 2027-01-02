// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Vision.Abstractions;

/// <summary>A text line found on a page: its place (in the deskewed page's pixels) and its pixels (grey, as on the page).</summary>
/// <param name="Index">1 for the first line, then on in reading order (down the page; lines side by side in the page's direction).</param>
/// <param name="X">The line's left edge (padding included).</param>
/// <param name="Y">The line's top edge (padding included).</param>
/// <param name="Width">Its width in pixels.</param>
/// <param name="Height">Its height in pixels.</param>
/// <param name="Image">Its pixels: one grey channel, cut from the deskewed page; <see cref="PageLines.Enlarged"/> times as many across and down as its box when the page was enlarged first.</param>
public sealed record PageLine(int Index, int X, int Y, int Width, int Height, ImageData Image)
{
    /// <summary>Whether its words are light on a darker ground (a segmenter that tells them apart says so; its <see cref="Image"/> may be given as dark on light, <see cref="LineSegmentationOptions.LightAsDark"/>).</summary>
    public bool Light { get; init; }

    /// <summary>
    /// Whether its words run up the side of the page. Its box is the one on the page and its <see cref="Image"/> is laid level
    /// by a quarter turn clockwise (so as wide as the box is high); words that run down the page then stand on their heads, which
    /// the ink alone does not tell.
    /// </summary>
    public bool Turned { get; init; }

    /// <summary>
    /// The quarter turns clockwise, 0 to 3, by which its <see cref="Image"/> was laid level: 1 for words that run up the page, 3 for
    /// words that run down it, 2 for words upside down. A segmenter that cannot tell up from down (<see cref="LineSegmentationOptions.Sureness"/>)
    /// gives 1 for both.
    /// </summary>
    public int QuarterTurns { get; init; }

    /// <summary>Which of <see cref="LineSegmentationOptions.Regions"/> the line stands in, counted from 0; null: in none, or none was named.</summary>
    public int? Region { get; init; }

    /// <summary>
    /// How sure the reader is of this line (<see cref="LineSegmentationOptions.Sureness"/>); null where it was not asked. It is asked of
    /// every line in a named place, where much looks like words that is none: a line it is not sure of is better given without text.
    /// </summary>
    public double? Sureness { get; init; }

    /// <summary>Whether its words run along a curve (the frame of a stamp): its box is the one around them, its <see cref="Image"/> shows them straight.</summary>
    public bool Curved { get; init; }
}

/// <summary>The lines of a page, top to bottom, and the skew undone before they were cut.</summary>
/// <param name="Lines">The lines, top to bottom; lines side by side in the page's reading direction.</param>
/// <param name="Skew">The skew undone, in degrees (0 when none was).</param>
public sealed record PageLines(IReadOnlyList<PageLine> Lines, double Skew)
{
    /// <summary>
    /// How many times larger than the page the picture is that the lines were found on and cut from (1: the page itself). Their
    /// boxes are in the page's own pixels all the same.
    /// </summary>
    public double Enlarged { get; init; } = 1;

    /// <summary>The height of the page's letters in its own pixels, as the segmenter measured it (0: it does not say).</summary>
    public double LetterHeight { get; init; }

    /// <summary>
    /// The quarter turns clockwise, 0 to 3, by which the page was laid upright before its lines were found
    /// (<see cref="LineSegmentationOptions.Turns"/>). The lines' boxes are on the page as it was given all the same.
    /// </summary>
    public int QuarterTurns { get; init; }
}

/// <summary>
/// A place on a page where the caller expects words that are hard to find: pale, small, beside or inside a drawing. It is looked
/// at a second time by itself (<see cref="LineSegmentationOptions.Regions"/>); give it a little room around the words. What of it lies
/// outside the page does not count, and a place of under 8 pixels' width or height, or none, is passed over: boxes a model gives can
/// be used as they come.
/// </summary>
/// <param name="X">The place's left edge, in the page's pixels as the page is given.</param>
/// <param name="Y">Its top edge.</param>
/// <param name="Width">Its width.</param>
/// <param name="Height">Its height.</param>
public sealed record LineRegion(int X, int Y, int Width, int Height)
{
    /// <summary>The contrast of ink there (<see cref="LineSegmentationOptions.InkContrast"/>): lower, as the words are known to be there. Default 0.2.</summary>
    public double InkContrast { get; init; } = 0.2;

    /// <summary>
    /// The least length, in its heights, of a line that only the second look finds: parts of a drawing are mostly as wide as
    /// high, words longer. 0: any. Default 2.6.
    /// </summary>
    public double LeastLength { get; init; } = 2.6;

    /// <summary>
    /// The least length of the lines the first look found there; shorter ones are left out, as parts of a drawing. For a place
    /// that is mostly a drawing (1.6 is a fair value there). Default 0: none is left out.
    /// </summary>
    public double ShortestKept { get; init; }

    /// <summary>What stands there. With a reader to ask (<see cref="LineSegmentationOptions.Sureness"/>) the place is looked at in the ways that fit. Default <see cref="LineRegionKind.Rows"/>.</summary>
    public LineRegionKind Kind { get; init; }
}

/// <summary>What the words of a <see cref="LineRegion"/> stand in.</summary>
public enum LineRegionKind
{
    /// <summary>Rows of words: pale or small print, light words on a dark ground.</summary>
    Rows,

    /// <summary>One line of drawn words (an opening, a name in calligraphy), whose letters stand over one another.</summary>
    Drawn,

    /// <summary>A drawing with words in it or beside it (the mark of an office).</summary>
    Mark,

    /// <summary>A stamp: rows, and words along its round or oval frame.</summary>
    Stamp,
}

/// <summary>
/// How lines are found (<see cref="TextLineSegmenters"/>). Every size is relative to the page or the line except
/// <see cref="MinPadding"/>; each segmenter reads those it has (each option names the library's segmenters that read it; none
/// named: both), and one of its own reads <see cref="Parameters"/>.
/// </summary>
public sealed record LineSegmentationOptions
{
    /// <summary>The largest skew corrected, in degrees either way (0: no deskew). Default 3.</summary>
    public double MaxSkew { get; init; } = 3;

    /// <summary>The step between the skews tried, in degrees. Default 0.2.</summary>
    public double SkewStep { get; init; } = 0.2;

    /// <summary>
    /// How much sharper (the sum of squared row counts) a skewed profile must be than the straight one to be taken, as a
    /// factor. Default 1.02.
    /// </summary>
    public double MinSkewGain { get; init; } = 1.02;

    /// <summary>"projection": the most ink pixels the skew is measured on (every n-th ink pixel when the page has more). Default 200,000.</summary>
    public int MaxSkewSamples { get; init; } = 200_000;

    /// <summary>Padding around a line, as a share of its height. Default 0.2.</summary>
    public double Padding { get; init; } = 0.2;

    /// <summary>The least padding around a line, in pixels. Default 2.</summary>
    public int MinPadding { get; init; } = 2;

    /// <summary>"projection": a row has ink when at least this share of the page's width is ink (and at least one pixel). Default 0.001.</summary>
    public double RowInk { get; init; } = 0.001;

    /// <summary>"projection": a band with less ink than this share of a typical line's is a speck and left out. Default 0.05.</summary>
    public double SpeckShare { get; init; } = 0.05;

    /// <summary>
    /// "projection": a band shorter than this share of a typical line's height (dots, marks, a broken stroke) joins its nearer neighbour
    /// when the gap is under a typical line's height. Default 0.5.
    /// </summary>
    public double MarkShare { get; init; } = 0.5;

    /// <summary>
    /// "linked": how much darker than the ground around it ink is, as a share of the ground's brightness. Higher leaves out more
    /// of a pale picture behind the text; lower finds paler print. Default 0.36.
    /// </summary>
    public double InkContrast { get; init; } = 0.36;

    /// <summary>"linked": the contrast down to which the strokes of ink are followed, so that thin and blurred ones stay whole. Default 0.29.</summary>
    public double StrokeContrast { get; init; } = 0.29;

    /// <summary>"linked": a place darker than this share of the page's paper is tinted or dark: light words are looked for there too, and all over a page whose own paper is darker than this. Default 0.72.</summary>
    public double TintedGround { get; init; } = 0.72;

    /// <summary>"linked": how much lighter than a tinted or dark ground light words are (of the whole range from black to white). Default 0.25.</summary>
    public double LightContrast { get; init; } = 0.25;

    /// <summary>"linked": whether the lines of light words are given as dark words on light ground, as readers are mostly trained on. Default true.</summary>
    public bool LightAsDark { get; init; } = true;

    /// <summary>
    /// "linked": a page whose letters are lower than this many pixels is enlarged before its lines are found and cut
    /// (<see cref="EnlargedLetters"/>): points and dots of a pixel or two are told from noise there, and a reader gets lines
    /// drawn smoothly. 0: never. Default 13.
    /// </summary>
    public double SmallLetters { get; init; } = 13;

    /// <summary>"linked": the height in pixels the letters of such a page are brought to, by four times at most. Default 17.</summary>
    public double EnlargedLetters { get; init; } = 17;

    /// <summary>"linked": parts of ink beside each other belong to one line up to this gap, in letters' heights. Default 1.3.</summary>
    public double WordGap { get; init; } = 1.3;

    /// <summary>"linked": two pieces of a row up to this far apart (in line heights) are one line, whatever stands over and under the gap. Default 1.1.</summary>
    public double SpaceGap { get; init; } = 1.1;

    /// <summary>
    /// "linked": pieces of a row up to this far apart (in line heights) are one line when words of the row over or under it run
    /// across the gap (a wide space in a text set to both margins); farther apart they are columns. Default 3.4.
    /// </summary>
    public double ColumnGap { get; init; } = 3.4;

    /// <summary>"linked": a thin upright line of ink at least this many letters' heights long is a rule, and no line of text goes through it. Default 2.6.</summary>
    public double RuleHeight { get; init; } = 2.6;

    /// <summary>"linked": a thin level line of ink at least this many letters' heights long is a rule (an underline, a table's line), not a stroke. Default 5.</summary>
    public double RuleWidth { get; init; } = 5;

    /// <summary>"linked": how many times smaller print is looked for after the page's main size, each time among the smaller parts (0: one size). Default 3.</summary>
    public int SmallPrintPasses { get; init; } = 3;

    /// <summary>"linked": whether words up the side of the page are looked for. Default true.</summary>
    public bool SideText { get; init; } = true;

    /// <summary>
    /// "linked": whether a page that lies on its side is laid upright first, by quarter turns, and the lines of a block that does on
    /// an upright page (a wide table) are found in it. With a reader to ask (<see cref="Sureness"/>) also a page upside down; without
    /// one, blocks stay as they are and a page on its side is turned clockwise. Boxes stay on the page as it is given;
    /// <see cref="PageLines.QuarterTurns"/> and <see cref="PageLine.QuarterTurns"/> say the turn. Default true.
    /// </summary>
    public bool Turns { get; init; } = true;

    /// <summary>
    /// How sure a reader is of each of some pictures of lines, 0 to 1 (<see cref="ModelLineReader.Sureness"/>): asked about a few lines of a page,
    /// upright and turned, where its ink does not tell which way up they stand (<see cref="Turns"/>). Default null: nobody is asked.
    /// </summary>
    public Func<IReadOnlyList<ImageData>, IReadOnlyList<double>>? Sureness { get; init; }

    /// <summary>"linked": whether lines side by side are given from the right (a page read from right to left). Default false.</summary>
    public bool RightToLeft { get; init; }

    /// <summary>
    /// "linked": places to look at a second time, each by itself: its own ink, its own size of letters, its own tilt. Words that
    /// were missed there are added, pieces of a row become one line, and rows taken as one become two; lines that go on outside
    /// the place stay as they are. With a reader to ask (<see cref="Sureness"/>) a place is looked at in several ways (paler, its colour
    /// by itself, drawn words as one line, the words along a stamp's frame: <see cref="LineRegion.Kind"/>), and the lines the reader is
    /// surest of are taken; each says how sure it is (<see cref="PageLine.Sureness"/>). They are looked at in the order given, until
    /// together they have covered the page twice: then the page stays as it is in the rest. Default none.
    /// </summary>
    public IReadOnlyList<LineRegion> Regions { get; init; } = [];

    /// <summary>Settings of a segmenter of one's own, by name (empty for the library's).</summary>
    public IReadOnlyDictionary<string, double> Parameters { get; init; } = new Dictionary<string, double>();
}

/// <summary>
/// Cuts a page image into its text lines: each line's place and pixels, top to bottom, with the page's skew undone. The
/// library's are "projection" (<see cref="ProjectionLineSegmenter"/>) and "linked" (<see cref="LinkedLineSegmenter"/>); register another with
/// <see cref="TextLineSegmenters.Register"/> (a learned layout model, a column-aware one), and readers and apps use it by
/// name.
/// </summary>
public interface ITextLineSegmenter
{
    /// <summary>Its name in <see cref="TextLineSegmenters"/>.</summary>
    string Name { get; }

    /// <summary>The lines of <paramref name="page"/>, top to bottom, and the skew undone (degrees); no lines for a blank page.</summary>
    PageLines Find(ImageData page, LineSegmentationOptions options);
}

/// <summary>
/// The text line segmenters, by name (ignoring case). The library's: <see cref="Projection"/> (the page binarized, its skew
/// measured by the sharpest row profile and undone, rows with ink grouped into bands, marks joined to their line, each band
/// cut out with padding), for pages of one column; and <see cref="Linked"/> (the parts of the ink linked beside each other, so
/// that cells, columns and the parts of a head stay apart). Register another with <see cref="Register"/>; one under the library's name takes its place, which
/// stays behind it (see <see cref="SetPolicy"/>: an app's segmenter may fall back on the library's per page, or run beside
/// it and be compared).
/// </summary>
public static class TextLineSegmenters
{
    /// <summary>"projection": lines by horizontal projection of the binarized, deskewed page.</summary>
    public const string Projection = "projection";

    /// <summary>"linked": lines by linking the parts of the ink beside each other, for pages with tables, columns, heads and feet.</summary>
    public const string Linked = "linked";

    private static readonly SlotTable<string, ITextLineSegmenter> Table = new(nameof(TextLineSegmenters), Guard, StringComparer.OrdinalIgnoreCase);

    static TextLineSegmenters() => Overrides.AsLibraryDefaults(() =>
    {
        Register(new ProjectionLineSegmenter());
        Register(new LinkedLineSegmenter());
    });

    /// <summary>Registers <paramref name="segmenter"/> under its <see cref="ITextLineSegmenter.Name"/>; under the library's name it takes its place.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ITextLineSegmenter segmenter)
    {
        ArgumentNullException.ThrowIfNull(segmenter);
        ArgumentException.ThrowIfNullOrWhiteSpace(segmenter.Name);
        Table.Register(segmenter.Name, segmenter, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's segmenter <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The segmenter <paramref name="name"/> (an app's guarded by its policy), or null.</summary>
    public static ITextLineSegmenter? Find(string name) => Table.TryGet(name, out var segmenter) ? segmenter : null;

    /// <summary>The segmenter <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names the registered ones.</exception>
    public static ITextLineSegmenter Get(string name) => Find(name)
        ?? throw new NotRegisteredException(nameof(TextLineSegmenters), name, Table.Keys,
            $"Text line segmenter '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with TextLineSegmenters.Register.");

    /// <summary>The library's segmenter <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ITextLineSegmenter? Default(string name) => Table.Default(name);

    /// <summary>Who registered the segmenter <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered segmenter as "name: what it does", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Keys.Select(k => $"{k}: {Table.Find(k)}"));

    /// <summary>
    /// What happens when the app's segmenter <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/> cuts the page with the library's), or whether it only runs beside the library's
    /// (<see cref="SlotPolicy.Shadow"/>: the library's lines are used, the two are compared).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>The lines of <paramref name="page"/> by the segmenter <paramref name="name"/> (<see cref="Projection"/> unless given).</summary>
    /// <exception cref="NotSupportedException">No segmenter has that name.</exception>
    public static PageLines Segment(ImageData page, LineSegmentationOptions? options = null, string name = Projection)
    {
        ArgumentNullException.ThrowIfNull(page);
        return Get(name).Find(page, options ?? new LineSegmentationOptions());
    }

    private static ITextLineSegmenter Guard(Slot slot, ITextLineSegmenter app, ITextLineSegmenter library) => new GuardedSegmenter(slot, app, library);

    // An app's segmenter over the library's: each page falls back on its own, or is compared with the library's lines.
    private sealed class GuardedSegmenter(Slot slot, ITextLineSegmenter app, ITextLineSegmenter library) : ITextLineSegmenter
    {
        public string Name => app.Name;

        public PageLines Find(ImageData page, LineSegmentationOptions options) =>
            slot.Call(() => app.Find(page, options), () => library.Find(page, options), Difference);

        public override string ToString() => app.ToString() ?? app.Name;

        private static string? Difference(PageLines a, PageLines b)
        {
            if (a.Lines.Count != b.Lines.Count)
            {
                return $"{a.Lines.Count} lines, the library's {b.Lines.Count}";
            }

            for (int i = 0; i < a.Lines.Count; i++)
            {
                var (x, y) = (a.Lines[i], b.Lines[i]);
                if (x.X != y.X || x.Y != y.Y || x.Width != y.Width || x.Height != y.Height)
                {
                    return $"line {i + 1} at ({x.X}, {x.Y}) {x.Width} x {x.Height}, the library's at ({y.X}, {y.Y}) {y.Width} x {y.Height}";
                }
            }

            return a.Skew == b.Skew ? null : $"skew {a.Skew}, the library's {b.Skew}";
        }
    }
}
