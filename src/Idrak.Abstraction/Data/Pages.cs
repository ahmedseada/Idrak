// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Text;

namespace Idrak.Abstraction.Data;

/// <summary>
/// What a page says, by part: the header's three places, a title, a subject line, the body's paragraphs, a signature
/// block and a footer. "Start" and "end" follow the text's direction (start is the right side of an Arabic page). Empty
/// parts are not drawn.
/// </summary>
public sealed record PageContent
{
    /// <summary>Header lines at the start side (an Arabic letter's state and ministry lines, at its right).</summary>
    public IReadOnlyList<string> HeaderStart { get; init; } = [];

    /// <summary>Header lines in the middle (a basmala, an emblem's caption).</summary>
    public IReadOnlyList<string> HeaderCenter { get; init; } = [];

    /// <summary>Header lines at the end side (number, date, attachments).</summary>
    public IReadOnlyList<string> HeaderEnd { get; init; } = [];

    /// <summary>A title over the body, centred; null for none.</summary>
    public string? Title { get; init; }

    /// <summary>A subject line; null for none.</summary>
    public string? Subject { get; init; }

    /// <summary>The body's paragraphs (an empty one is a section break, which the "shapes" layout reads with its <c>sections=blank</c> setting).</summary>
    public IReadOnlyList<string> Body { get; init; } = [];

    /// <summary>
    /// How each paragraph of <see cref="Body"/> is set, one each in its order, where a page has several kinds of text
    /// (headings, small lines); empty: all as the page's style says. A layout that sets one kind of text reads none of it; the
    /// "shapes" layout sets them in the regions its text steps make, at these sizes, whatever room they take.
    /// </summary>
    public IReadOnlyList<PageParagraph> BodyStyles { get; init; } = [];

    /// <summary>The signature block's lines (a name and a title), at the end side.</summary>
    public IReadOnlyList<string> Signature { get; init; } = [];

    /// <summary>Footer lines, under a rule at the bottom.</summary>
    public IReadOnlyList<string> Footer { get; init; } = [];

    /// <summary>The text's language, a BCP 47 tag ("ar"), or null.</summary>
    public string? Language { get; init; }

    /// <summary>Whether the page reads right to left; null to follow its text.</summary>
    public bool? RightToLeft { get; init; }

    /// <summary>Which page of its text this is, from 1: a later one than the first goes on where the one before it ended (<see cref="IPageLayout.Split"/>).</summary>
    public int Page { get; init; } = 1;

    /// <summary>
    /// The page's text in reading order, one part a line, as a page drawn from it reads (header start, centre, end; title; subject;
    /// body; signature; footer); a title and a subject stand on the first page alone (<see cref="Page"/>).
    /// </summary>
    public string ReadingOrder() => string.Join("\n", HeaderStart.Concat(HeaderCenter).Concat(HeaderEnd)
        .Concat(Title is null || Page > 1 ? [] : [Title]).Concat(Subject is null || Page > 1 ? [] : [Subject]).Concat(Body).Concat(Signature).Concat(Footer).Where(s => s.Length > 0));
}

/// <summary>How a paragraph lies between the edges of its column.</summary>
public enum PageAlignment
{
    /// <summary>At the side its text starts at.</summary>
    Start,

    /// <summary>From edge to edge, its last line at the start.</summary>
    Justify,

    /// <summary>In the middle.</summary>
    Center,

    /// <summary>At the side its text ends at.</summary>
    End,
}

/// <summary>Lines drawn with a text.</summary>
[Flags]
public enum TextDecoration
{
    /// <summary>None.</summary>
    None = 0,

    /// <summary>A line under each of its lines.</summary>
    Underline = 1,

    /// <summary>A line through the middle of each of its lines.</summary>
    LineThrough = 2,
}

/// <summary>How one paragraph of a page's body is set, where that is not as the page's style says (<see cref="PageContent.BodyStyles"/>).</summary>
public sealed record PageParagraph
{
    private readonly float? _size, _spacing;
    private readonly float _before = 1;

    /// <summary>Its font; null: the page's.</summary>
    public IFontFace? Font { get; init; }

    /// <summary>Its size in pixels per em; null: the page's.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not above 0.</exception>
    public float? Size
    {
        get => _size;
        init => _size = value is null || (value > 0f && float.IsFinite(value.Value)) ? value : throw new ArgumentOutOfRangeException(nameof(Size), value, "A text's size is above 0.");
    }

    /// <summary>Its colour, red, green and blue in [0, 1]; null: the page's ink.</summary>
    public (float Red, float Green, float Blue)? Colour { get; init; }

    /// <summary>The lines drawn with it: under it, through it, both or none.</summary>
    public TextDecoration Decoration { get; init; }

    /// <summary>How it lies; null: as the page's body.</summary>
    public PageAlignment? Alignment { get; init; }

    /// <summary>What it is on the page (one of <see cref="PageParts"/>' words), for the page to tell of it (<see cref="PagePart.Kind"/>); null: as its place says.</summary>
    public string? Kind { get; init; }

    /// <summary>How far apart its own lines stand, in the distances the page's lines have; null: as far as those, or as much further as its size is larger.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not above 0.</exception>
    public float? Spacing
    {
        get => _spacing;
        init => _spacing = value is null || (value > 0f && float.IsFinite(value.Value)) ? value : throw new ArgumentOutOfRangeException(nameof(Spacing), value, "A distance between lines is above 0.");
    }

    /// <summary>From the line before it to its first line, in the distances the page's lines have (1: as if it went on).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative or not finite.</exception>
    public float Before
    {
        get => _before;
        init => _before = value >= 0f && float.IsFinite(value) ? value : throw new ArgumentOutOfRangeException(nameof(Before), value, "A distance is 0 or more.");
    }
}

/// <summary>
/// How a page is drawn: its fonts (one is drawn per page, others back up characters it lacks), its size, and the ranges a
/// layout draws its sizes and spacing from (each page its own values, from its seed).
/// </summary>
public sealed record PageStyle
{
    /// <summary>The fonts a page's text is set in (one drawn per page; per part for some layouts).</summary>
    public required IReadOnlyList<IFontFace> Fonts { get; init; }

    /// <summary>Fonts for characters a page's font lacks (Latin, digits), tried in order.</summary>
    public IReadOnlyList<IFontFace> Fallbacks { get; init; } = [];

    /// <summary>What makes a character none of the fonts has: a <see cref="FontCompleters"/> name (null: <see cref="FontCompleters.Matched"/>).</summary>
    public string? FontCompleter { get; init; }

    /// <summary>That completer's settings, or <see cref="FontCompletionOptions.Off"/> for no character made (null: the variable <see cref="FontCompletionOptions.SettingsVariable"/>'s).</summary>
    public string? FontCompletion { get; init; }

    /// <summary>The page's width in pixels (1240: A4 at 150 dots per inch).</summary>
    public int Width { get; init; } = 1240;

    /// <summary>The page's least height in pixels (1754: A4 at 150 dots per inch); a longer text makes a taller page.</summary>
    public int Height { get; init; } = 1754;

    /// <summary>
    /// How high a page may get, in pixels, before a text that runs on goes on to a next page (each then <see cref="Height"/> high);
    /// null, the default: one and a half times <see cref="Height"/>. For who draws a text's pages (<see cref="IPageLayout.Split"/>);
    /// a layout asked for one page draws all it is given.
    /// </summary>
    public int? MostHeight { get; init; }

    /// <summary>The body's text size range, in pixels per em.</summary>
    public (float Min, float Max) BodySize { get; init; } = (26, 36);

    /// <summary>The line spacing range (multiples of the font's line height).</summary>
    public (float Min, float Max) LineSpacing { get; init; } = (1.0f, 1.5f);

    /// <summary>The side margins, as a share of the width.</summary>
    public (float Min, float Max) Margin { get; init; } = (0.05f, 0.10f);

    /// <summary>How often the body is justified (0 to 1); else aligned at its start.</summary>
    public float Justify { get; init; } = 0.5f;

    /// <summary>How often a letter's header is set in another of the fonts than its body (0 to 1).</summary>
    public float OtherHeaderFont { get; init; } = 0.4f;

    /// <summary>How often a letter has a rule under its header (0 to 1).</summary>
    public float Rule { get; init; } = 0.7f;

    /// <summary>
    /// How often a letter with no centre header lines has an emblem there (0 to 1): one of the shape profiles its
    /// <c>emblem-shapes</c> option names (<see cref="Options"/>; the library's emblems by default).
    /// </summary>
    public float Emblem { get; init; } = 0.5f;

    /// <summary>
    /// How often a letter with a signature has a stamp over it (0 to 1): one of the shape profiles its <c>stamp-shapes</c>
    /// option names (<see cref="Options"/>; the library's stamps by default), slightly turned, its ink uneven.
    /// </summary>
    public float Stamp { get; init; } = 0.3f;

    /// <summary>How often a colour letter's signature (the pen-drawn one over the name, or the name itself when none is drawn) is in blue ink (0 to 1).</summary>
    public float BlueSignature { get; init; } = 0.4f;

    /// <summary>The ink's darkness range (0 paper, 1 black).</summary>
    public (float Min, float Max) Ink { get; init; } = (0.8f, 1.0f);

    /// <summary>Colour pages: tinted paper, blue signatures and stamps (else grey).</summary>
    public bool Color { get; init; } = true;

    /// <summary>
    /// How often a page is cut to its drawn parts (0 to 1; 0, the default: the whole page): the box around every part,
    /// narrowed to the ink inside it, with <see cref="CropPadding"/> of paper around it, so the text fills the image (for
    /// a reader learning from scratch, the text and not the paper). The text is unchanged: every drawn part is inside.
    /// </summary>
    public float Crop { get; init; }

    /// <summary>The paper kept around a cut page's parts, in pixels (a range: each page its own).</summary>
    public (float Min, float Max) CropPadding { get; init; } = (8, 24);

    /// <summary>
    /// Settings a layout reads by key (keys ignore case), values as text: the "shapes" layout's <c>shapes</c> (a shape
    /// profile's name or text), <c>pen</c>, <c>bind</c>, <c>blue-pen</c>, <c>cell-align</c>, <c>stroke</c>, <c>least-size</c> and the chosen
    /// pen's and text binding's own keys; the "letter" layout's <c>emblem-shapes</c>, <c>stamp-shapes</c> and
    /// <c>signature-shapes</c> (shape profiles between '|', one drawn per page, <see cref="ShapeProfiles.Choices"/>),
    /// <c>emblem-pen</c>, <c>stamp-pen</c> (ideal) and <c>signature-pen</c> (ballpoint) with the pens' own keys,
    /// <c>stamp-turn</c> (degrees, a range; -12..12), <c>stamp-ink</c> (how uneven a stamp's ink is, 0 to 1, a range;
    /// 0.2..0.65), <c>stamp-black</c> (the chance a colour page's stamp is black; 0.2) and <c>signature</c> (the chance a
    /// signature is drawn over the signature block's name; 1); the "letter" and "plain" layouts' <c>watermark</c> (the chance of a
    /// mark behind or over the text; 0) and <c>watermark-shapes</c> (shape profiles between '|', one drawn per page); every
    /// built-in layout's <c>watermark-words</c> (what a mark of words says, words between ':'), <c>watermark-pictures</c> (the
    /// picture, or the folder of pictures, a mark shows), <c>pictures</c> and <c>emblem-pictures</c> (the same for a page's
    /// pictures and its emblems) and <c>paper</c> (its colour, RRGGBB; a tint
    /// of its own on each colour page unless set), <c>pose</c> (a glyph pose,
    /// <see cref="GlyphPoses"/>; none by default) and that pose's own keys. A layout reads its own keys and leaves the
    /// others; none by default.
    /// </summary>
    public IReadOnlyDictionary<string, string> Options { get; init; } = PageOptions.None;

    /// <summary>
    /// The handwriting habits the page's body is written with (<see cref="TextHabits"/>); null, the default: the text as
    /// given, and every page as it was.
    /// </summary>
    public ITextHabits? Habits { get; init; }

    /// <summary>Every habit's chance (0 to 1), over each habit's own; null, the default: each its own (0 unless its data gives one).</summary>
    public double? HabitChance { get; init; }

    /// <summary>A habit's chance by its name (0 to 1), over <see cref="HabitChance"/>.</summary>
    public IReadOnlyDictionary<string, double> HabitChances { get; init; } = new Dictionary<string, double>();

    /// <summary>What a page's label says when habits change its text: what is drawn (the default) or the source's spelling.</summary>
    public PageLabel Label { get; init; }

    /// <summary>
    /// Whether a layout also keeps the page as what it was drawn from (<see cref="RenderedPage.Vectors"/>: its text and
    /// shapes as vectors, for a document writer: a vector page, or a hidden text layer over the page's image); false, the
    /// default: the image alone, every page drawn as before. A layout that keeps nothing gives none.
    /// </summary>
    public bool Vectors { get; init; }
}

/// <summary>
/// A drawn page kept as what it was drawn from (a layout gives it when <see cref="PageStyle.Vectors"/> asks): its paper,
/// rules, shapes and text, before any scan look, in the page's pixels (from its top-left corner, y down), written through
/// any document writer's page (<see cref="IDocumentPageBuilder"/>): whole, as vector content (text as glyphs in their fonts
/// with the text they stand for, shapes as paths), or its own text alone over an image of the page (a hidden layer that a
/// reader finds and selects where the text shows).
/// </summary>
public interface IPageVectors
{
    /// <summary>The page's width in pixels (its image's, before any cut).</summary>
    int Width { get; }

    /// <summary>The page's height in pixels.</summary>
    int Height { get; }

    /// <summary>
    /// Writes the page as drawn: its paper, then what was drawn in its ink (rules, filled areas, shapes as ideal strokes,
    /// the page's text and its ornaments' texts, each glyph where and as turned as it was drawn), then what was drawn in its
    /// second ink (blue signatures and stamps), with pixel (<paramref name="x"/>, <paramref name="y"/>) at the page
    /// builder's top-left corner and <paramref name="scale"/> points a pixel. A pen's wobble and pressure and a stamp's
    /// uneven ink are written as the ideal stroke and the full ink they vary.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="scale"/> is not finite and above 0.</exception>
    void Write(IDocumentPageBuilder page, float scale, float x, float y);

    /// <summary>
    /// Writes the page's own text alone (the text its label reads, none of its ornaments'), each run on the glyphs it was
    /// drawn with, in reading order, painted as <paramref name="mode"/> says (<see cref="DocumentTextMode.Hidden"/>: a text
    /// layer over an image of the page); placed as <see cref="Write"/> places the page.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="scale"/> is not finite and above 0.</exception>
    void WriteText(IDocumentPageBuilder page, float scale, float x, float y, DocumentTextMode mode);
}

/// <summary>What a drawn page's label says when the text was varied for drawing (handwriting habits).</summary>
public enum PageLabel
{
    /// <summary>Exactly what is drawn: the label matches the image.</summary>
    Drawn,

    /// <summary>The source's spelling, while the image shows the varied text.</summary>
    Source,
}

/// <summary>A drawn part of a page: what it is, its text and its box (pixels).</summary>
/// <param name="Kind">"header", "title", "subject", "body", "signature", "footer", "emblem", "stamp", "scribble" (a pen-drawn signature, not text) or "rule"; "shape" (a drawn shape's box), "mark" (a pale mark behind the text or over it) or "region" (a region a shape made, with its text).</param>
/// <param name="Text">Its text in reading order (empty for a drawing).</param>
/// <param name="X">The left edge of its ink: of its first letter, of a drawing's line.</param>
/// <param name="Y">The top edge of its ink.</param>
/// <param name="Width">Its ink's width.</param>
/// <param name="Height">Its ink's height.</param>
public readonly record struct PageBlock(string Kind, string Text, float X, float Y, float Width, float Height)
{
    private readonly IReadOnlyList<PagePart>? _parts;

    /// <summary>
    /// What a drawing is, where the page says it: the name its steps give (<see cref="ShapeStep.As"/>), else its shape's, on a
    /// page with a colour, a picture or a mark of its own; null on any other. Of text: the name of the place it stands in, or null.
    /// </summary>
    public string? Name { get; init; }

    /// <summary>
    /// What is in it, each with its ink: a text's paragraphs, line by line, each called by what it is (<see cref="PageParts"/>), or
    /// the one drawing it is. Empty when its layout does not say: it is then one part, as large as its box.
    /// </summary>
    public IReadOnlyList<PagePart> Parts { get => _parts ?? []; init => _parts = value; }

    /// <summary>The place a text was set in (a column, a shape's region), wider or higher than its words; null when it is not said.</summary>
    public DocumentBox? Place { get; init; }

    /// <summary>A block of its parts, as large as their ink.</summary>
    /// <exception cref="ArgumentException">No part.</exception>
    public static PageBlock Of(string kind, string text, IReadOnlyList<PagePart> parts)
    {
        ArgumentNullException.ThrowIfNull(parts);
        if (parts.Count == 0)
        {
            throw new ArgumentException($"A block has parts; the {kind} given has none.", nameof(parts));
        }

        var box = PagePart.Around([.. parts.SelectMany(p => p.Ink)]);
        return new PageBlock(kind, text, box.X, box.Y, box.Width, box.Height) { Parts = parts };
    }

    /// <summary>Whether another block is the same in all it says.</summary>
    public bool Equals(PageBlock other) => Kind == other.Kind && Text == other.Text && (X, Y, Width, Height) == (other.X, other.Y, other.Width, other.Height) && Name == other.Name && Place == other.Place && Parts.SequenceEqual(other.Parts);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Kind, Text, X, Y, Width, Height, Name);
}

/// <summary>A page drawn by a layout: its image, its text in reading order (what an OCR of it should read), and its parts.</summary>
/// <param name="Image">The page, red, green and blue (or grey) in [0, 1].</param>
/// <param name="Text">The drawn text in reading order, one part a line (paragraphs whole, not broken as drawn).</param>
/// <param name="Blocks">The drawn parts in reading order.</param>
/// <param name="Description">What was chosen (font, sizes, alignment), for a data set's manifest.</param>
public sealed record RenderedPage(ImageData Image, string Text, IReadOnlyList<PageBlock> Blocks, string Description)
{
    /// <summary>The page as what it was drawn from, when its style asked (<see cref="PageStyle.Vectors"/>) and the layout keeps it; else null.</summary>
    public IPageVectors? Vectors { get; init; }

    /// <summary>The characters none of the style's fonts has, whose shapes were made for the page (<see cref="FontCompleters.ForText"/>), ascending.</summary>
    public IReadOnlyList<int> Made { get; init; } = [];

    /// <summary>Those of <see cref="Made"/> made without a font to match, since none may be changed: plain letters.</summary>
    public IReadOnlyList<int> Unmatched { get; init; } = [];

    /// <summary>Why a font was used as it is where it lacks a character, a sentence each (its licence forbids changing it).</summary>
    public IReadOnlyList<string> Refused { get; init; } = [];
}

/// <summary>Draws a page's content in one arrangement (a letter, a plain page); register one with <see cref="PageLayouts.Register"/>.</summary>
public interface IPageLayout
{
    /// <summary>The layout's name ("letter").</summary>
    string Name { get; }

    /// <summary>One line on what it draws.</summary>
    string Summary { get; }

    /// <summary>Draws <paramref name="content"/> in <paramref name="style"/>, the choices within the style's ranges made from <paramref name="seed"/> (the same seed, the same page).</summary>
    RenderedPage Render(PageContent content, PageStyle style, int seed);

    /// <summary>
    /// What of <paramref name="content"/> its first page holds when the page may be no higher than <paramref name="height"/> pixels,
    /// drawn in <paramref name="style"/> from <paramref name="seed"/>, and what is left for the pages after it: null when all of it
    /// fits, or when the layout does not part a text (the default: the page is as high as its text needs).
    /// </summary>
    (PageContent Page, PageContent? Left) Split(PageContent content, PageStyle style, int seed, int height) => (content, null);
}

/// <summary>
/// The page layouts, by name. Built in (Idrak.Imaging): "letter" (an official letter: a header of three places with an
/// optional emblem, a rule, subject, body, a signature block with a pen-drawn signature, an optional stamp, footer), "plain" (header lines, title, body, footer, no ornament)
/// and "shapes" (shapes drawn by a pen, <see cref="Shapes"/> and <see cref="Pens"/>, the body's lines set in the regions
/// they make, <see cref="TextBindings"/>; it reads <see cref="PageStyle.Options"/>). Register another with
/// <see cref="Register"/>.
/// </summary>
public static class PageLayouts
{
    private static readonly SlotTable<string, IPageLayout> Registry =
        new(nameof(PageLayouts), (slot, app, library) => new GuardedLayout(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static PageLayouts() => LibraryDefaults.Ensure(typeof(PageLayouts));

    /// <summary>Registers <paramref name="layout"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IPageLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentException.ThrowIfNullOrWhiteSpace(layout.Name);
        Registry.Register(layout.Name, layout, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's layout of that name (the library's, if any, answers again).</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The layout of that name.</summary>
    /// <exception cref="NotSupportedException">None is registered under that name.</exception>
    public static IPageLayout Get(string name) => Registry.Find(name)
        ?? throw new NotRegisteredException(nameof(PageLayouts), name, Names,
            $"No page layout '{name}' is registered ({string.Join(", ", Names)}); add it with PageLayouts.Register.");

    /// <summary>The library's layout of that name, or null.</summary>
    public static IPageLayout? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the layout of that name.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>What happens when the app's layout of that name fails.</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    private sealed class GuardedLayout(Slot slot, IPageLayout app, IPageLayout library) : IPageLayout
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        // As its pages are drawn: by the library's where that one answers.
        public (PageContent Page, PageContent? Left) Split(PageContent content, PageStyle style, int seed, int height) => slot.Policy == SlotPolicy.Shadow ? library.Split(content, style, seed, height)
            : slot.Call(() => app.Split(content, style, seed, height), () => library.Split(content, style, seed, height), (a, b) => Comparisons.Exact(a.Page.ReadingOrder(), b.Page.ReadingOrder()));

        public RenderedPage Render(PageContent content, PageStyle style, int seed)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.Render(content, style, seed);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        var other = app.Render(content, style, seed);
                        run.Done(Comparisons.Exact(answer.Text, other.Text));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return app.Render(content, style, seed);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Render(content, style, seed);
            }
        }
    }
}
