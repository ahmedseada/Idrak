// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO.Compression;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Imaging;
using Idrak.Text.Abstractions;

namespace Idrak.Text;

/// <summary>
/// The parts a synthetic page adds around its record's text: header lines at the start, centre and end, a title, a
/// subject, a signature and a footer, each drawn per page from its alternatives at its chance, their slots
/// (<c>{digits:6}</c>, <c>{hijri}</c>, ...; see <see cref="PagePartFillers"/>) filled from the page's seed. Written as
/// JSON (<see cref="Read"/>): <c>{"headerStart": [["line", "line"], ...], "headerCenter", "headerEnd", "titles": ["..."],
/// "subjects", "signatures", "footers", "chances": {"headerStart": 0.9, ...}, "digits": "٠١٢٣٤٥٦٧٨٩", "nativeDigits":
/// 0.3, "language": "ar"}</c>; an alternative may be one line as a string. The library has no parts of its own: a page
/// with none is its record's text alone.
/// </summary>
public sealed record SyntheticPageParts
{
    /// <summary>No parts: the record's text alone.</summary>
    public static SyntheticPageParts Empty { get; } = new();

    /// <summary>Alternatives for the header's start side (each a list of lines).</summary>
    public IReadOnlyList<IReadOnlyList<string>> HeaderStart { get; init; } = [];

    /// <summary>Alternatives for the header's centre.</summary>
    public IReadOnlyList<IReadOnlyList<string>> HeaderCenter { get; init; } = [];

    /// <summary>Alternatives for the header's end side (number, date, attachments).</summary>
    public IReadOnlyList<IReadOnlyList<string>> HeaderEnd { get; init; } = [];

    /// <summary>Alternatives for a title.</summary>
    public IReadOnlyList<string> Titles { get; init; } = [];

    /// <summary>Alternatives for a subject line.</summary>
    public IReadOnlyList<string> Subjects { get; init; } = [];

    /// <summary>Alternatives for the signature block.</summary>
    public IReadOnlyList<IReadOnlyList<string>> Signatures { get; init; } = [];

    /// <summary>Alternatives for the footer.</summary>
    public IReadOnlyList<IReadOnlyList<string>> Footers { get; init; } = [];

    /// <summary>How often each part is drawn (0 to 1), by its key ("headerStart", "headerCenter", "headerEnd", "title", "subject", "signature", "footer"); 1 when not given.</summary>
    public IReadOnlyDictionary<string, double> Chances { get; init; } = new Dictionary<string, double>();

    /// <summary>Ten digits 0 to 9 of the language's own (<c>٠١٢٣٤٥٦٧٨٩</c>), written into the parts instead of 0-9 on <see cref="NativeDigits"/> of the pages; null for none.</summary>
    public string? Digits { get; init; }

    /// <summary>The share of pages whose parts use <see cref="Digits"/> (0 to 1).</summary>
    public double NativeDigits { get; init; }

    /// <summary>The pages' language (BCP 47, "ar"), for the shapers; null for none.</summary>
    public string? Language { get; init; }

    /// <summary>The folder <c>{line:FILE}</c> paths are relative to (the parts file's).</summary>
    public string? Folder { get; init; }

    private static readonly string[] Keys = ["headerStart", "headerCenter", "headerEnd", "titles", "subjects", "signatures", "footers", "chances", "digits", "nativeDigits", "language"];

    internal static readonly string[] PartKeys = ["headerStart", "headerCenter", "headerEnd", "title", "subject", "signature", "footer"];

    /// <summary>The parts in the JSON file at <paramref name="path"/> (see the class).</summary>
    /// <exception cref="InvalidDataException">A key or a slot that is not known, or a value of the wrong kind; the message names it.</exception>
    public static SyntheticPageParts Read(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var json = JsonNode.Parse(File.ReadAllBytes(path), documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true }) as JsonObject
            ?? throw new InvalidDataException($"{path}: page parts are a JSON object.");
        return FromJson(json, Path.GetDirectoryName(Path.GetFullPath(path)), path);
    }

    /// <summary>The parts in <paramref name="json"/> (see the class); <paramref name="folder"/> for <c>{line:FILE}</c>.</summary>
    public static SyntheticPageParts FromJson(JsonObject json, string? folder = null, string where = "page parts")
    {
        ArgumentNullException.ThrowIfNull(json);
        foreach (var (key, _) in json)
        {
            if (!Keys.Contains(key, StringComparer.Ordinal))
            {
                throw new InvalidDataException($"{where}: unknown key '{key}' (known: {string.Join(", ", Keys)}).");
            }
        }

        IReadOnlyList<IReadOnlyList<string>> Blocks(string key) => json[key] switch
        {
            null => [],
            JsonArray a => [.. a.Select(item => item switch
            {
                JsonValue v when v.GetValueKind() == JsonValueKind.String => (IReadOnlyList<string>)[v.GetValue<string>()],
                JsonArray lines => [.. lines.Select(l => l is JsonValue lv && lv.GetValueKind() == JsonValueKind.String ? lv.GetValue<string>()
                    : throw new InvalidDataException($"{where}: {key}'s lines are text, not {l?.ToJsonString()}."))],
                _ => throw new InvalidDataException($"{where}: {key} holds lines (a list of text) or one line (text), not {item?.ToJsonString()}."),
            })],
            var other => throw new InvalidDataException($"{where}: {key} is a list of alternatives, not {other.ToJsonString()}."),
        };

        IReadOnlyList<string> Lines(string key) => [.. Blocks(key).Select(b => b.Count == 1 ? b[0]
            : throw new InvalidDataException($"{where}: each of {key} is one line."))];

        var chances = new Dictionary<string, double>(StringComparer.Ordinal);
        if (json["chances"] is JsonObject c)
        {
            foreach (var (key, value) in c)
            {
                if (!PartKeys.Contains(key, StringComparer.Ordinal))
                {
                    throw new InvalidDataException($"{where}: unknown part '{key}' in chances (parts: {string.Join(", ", PartKeys)}).");
                }

                double chance = value is JsonValue v && v.TryGetValue(out double d) ? d : double.NaN;
                chances[key] = chance is >= 0 and <= 1 ? chance : throw new InvalidDataException($"{where}: the chance of {key} is from 0 to 1, not {value?.ToJsonString()}.");
            }
        }
        else if (json["chances"] is { } bad)
        {
            throw new InvalidDataException($"{where}: chances is an object of part: chance, not {bad.ToJsonString()}.");
        }

        string? digits = (string?)json["digits"];
        if (digits is not null && digits.EnumerateRunes().Count() != 10)
        {
            throw new InvalidDataException($"{where}: digits are the ten digits 0 to 9 of a language, not '{digits}'.");
        }

        double native = json["nativeDigits"] is JsonValue n && n.TryGetValue(out double nd) ? nd : 0;
        if (native is < 0 or > 1 || (native > 0 && digits is null))
        {
            throw new InvalidDataException($"{where}: nativeDigits is a share from 0 to 1, with digits given.");
        }

        var parts = new SyntheticPageParts
        {
            HeaderStart = Blocks("headerStart"), HeaderCenter = Blocks("headerCenter"), HeaderEnd = Blocks("headerEnd"),
            Titles = Lines("titles"), Subjects = Lines("subjects"), Signatures = Blocks("signatures"), Footers = Blocks("footers"),
            Chances = chances, Digits = digits, NativeDigits = native, Language = (string?)json["language"], Folder = folder,
        };

        // Every slot names a registered filler, found now rather than on the thousandth page.
        foreach (string line in parts.AllLines())
        {
            foreach (var (name, _) in PagePartTemplate.Slots(line, where))
            {
                if (PagePartFillers.Find(name) is null)
                {
                    throw new InvalidDataException($"{where}: no slot {{{name}}} is registered, in \"{line}\" (registered: {string.Join(", ", PagePartFillers.Names)}); add it with PagePartFillers.Register.");
                }
            }
        }

        return parts;
    }

    internal IEnumerable<string> AllLines() =>
        HeaderStart.Concat(HeaderCenter).Concat(HeaderEnd).Concat(Signatures).Concat(Footers).SelectMany(b => b).Concat(Titles).Concat(Subjects);

    internal double Chance(string part) => Chances.TryGetValue(part, out double c) ? c : 1;
}

/// <summary>How synthetic pages are made (see <see cref="SyntheticPages"/>).</summary>
public sealed record SyntheticPageOptions
{
    /// <summary>The fonts (those that have a page's characters are drawn from), sizes, spacing and chances of the page layouts.</summary>
    public required PageStyle Style { get; init; }

    /// <summary>The parts around each record's text (header, subject, signature, footer); none unless given.</summary>
    public SyntheticPageParts Parts { get; init; } = SyntheticPageParts.Empty;

    /// <summary>Pages made from each record.</summary>
    public int Variants { get; init; } = 3;

    /// <summary>The data set's seed: the same seed, records and options give the same pages, byte for byte.</summary>
    public int Seed { get; init; }

    /// <summary>The page layouts (<see cref="PageLayouts"/>), one drawn per page; a name given twice is drawn twice as often.</summary>
    public IReadOnlyList<string> Layouts { get; init; } = ["letter", "plain"];

    /// <summary>
    /// The scan profiles (<see cref="ScanProfiles"/>: a name, or a profile written as text; "none" for a page as drawn),
    /// one drawn per page; a name given twice is drawn twice as often. By default every built-in look, "mixed" (every
    /// effect at a small chance of its own) three times, so pages shuffle through all of them.
    /// </summary>
    public IReadOnlyList<string> Scans { get; init; } = ["none", "clean", "office", "old", "pale", "worn", "fax", "handled", "marked", "damaged", "scanner", "aged", "copied", "photo", "wrecked", "mixed", "mixed", "mixed"];

    /// <summary>
    /// The shape profiles (<see cref="ShapeProfiles"/>: a name, or a profile written as text; "none" for no shapes), one
    /// drawn per page from a seed of its own (so adding them moves no other choice), given to the layout as its
    /// <c>shapes</c> option: the "shapes" layout draws them, the others leave them. A name given twice is drawn twice as
    /// often.
    /// </summary>
    public IReadOnlyList<string> Shapes { get; init; } = ["none"];

    /// <summary>The share of pages drawn in grey (else as the style says).</summary>
    public double Grey { get; init; } = 0.3;

    /// <summary>The record format (<see cref="SyntheticRecordFormats"/>); null to find it from the input.</summary>
    public string? Format { get; init; }

    /// <summary>The answer's JSON key holding the page's text; null for the first key starting with "full_text", else the longest text.</summary>
    public string? FullTextKey { get; init; }

    /// <summary>The question written into records made from plain text.</summary>
    public string Prompt { get; init; } = "Extract the text.";

    /// <summary>The JSON key a plain text's answer is written under; null for the text itself.</summary>
    public string? AnswerKey { get; init; }

    /// <summary>The pages' image format: "jpeg" (at <see cref="Quality"/>) or a registered encoder (<see cref="ImageEncoders"/>, "png").</summary>
    public string ImageFormat { get; init; } = "jpeg";

    /// <summary>The JPEG quality (1 to 100).</summary>
    public int Quality { get; init; } = 90;

    /// <summary>Write the images into a .zip beside the records instead of a folder.</summary>
    public bool Zip { get; init; }

    /// <summary>Pages made at once; 0 for one per processor.</summary>
    public int Workers { get; init; }

    /// <summary>The earliest date a page's date slots are drawn from.</summary>
    public DateTime DateFrom { get; init; } = new(2000, 1, 1);

    /// <summary>The latest.</summary>
    public DateTime DateTo { get; init; } = new(2030, 12, 31);

    /// <summary>Records read at most (0 for all), for a trial.</summary>
    public int Limit { get; init; }

    /// <summary>
    /// How the text comes to pages drawn like measured ones (<see cref="Like"/>): on from page to page, each as full as the
    /// measured one (<see cref="SyntheticFlow.Auto"/>, the default: where the records are plain text), or each record whole
    /// on a page of its own. Every one of the <see cref="Variants"/> then goes through the whole text once, on as many pages as it takes.
    /// On the layouts of their own that part a text ("letter", "plain") each record starts a page, and a plain text that needs more
    /// than one (<see cref="PageStyle.MostHeight"/>) goes on to the next; <see cref="SyntheticFlow.Off"/> makes that page as high as it needs.
    /// </summary>
    public SyntheticFlow Flow { get; init; }

    /// <summary>
    /// The characters the style's fonts are completed with before the first page, where they lack them
    /// (<see cref="FontCompleters"/>), so that a font without digits or marks can set every record; null, the default: as
    /// each page needs them, the characters of its text no font has made to look like its font
    /// (<see cref="PageStyle.FontCompletion"/>; "off" leaves such a record out).
    /// </summary>
    public FontCompletionOptions? Completion { get; init; }

    /// <summary>The measured pages these are drawn like: each page's size, text, spacing, font and look those of one of them; null, the default: as the other options say.</summary>
    public SyntheticLikeness? Like { get; init; }

    /// <summary>What the pages are written as: an image each (<see cref="SyntheticPageOutput.Images"/>, the default, as <see cref="ImageFormat"/> says) or documents.</summary>
    public SyntheticPageOutput Output { get; init; }

    /// <summary>The document writer documents are written with (<see cref="DocumentWriters"/>; "pdf").</summary>
    public string Writer { get; init; } = "pdf";

    /// <summary>The pages a document holds, in the records' order (1: a document a page); the last one holds what is left.</summary>
    public int PagesPerDocument { get; init; } = 1;

    /// <summary>
    /// The drawn pages' pixels an inch in a document: a page of W x H pixels is W x H x 72 / Dpi points (1 to 9600; 0, the
    /// default: <see cref="DocumentDrawOptions.DpiVariable"/>'s, else 150: the default page, 1240 pixels wide, is A4's width).
    /// </summary>
    public float Dpi { get; init; }

    /// <summary>The resolution documents are written at: <see cref="Dpi"/>, or the variable's (150 unless it is set).</summary>
    internal float DocumentDpi => Dpi > 0 ? Dpi : new DocumentDrawOptions().Dpi;

    /// <summary>How documents are written: their image pages' encoding and JPEG quality, how their fonts are embedded (the writer's variables' unless given).</summary>
    public DocumentWriteOptions WriteOptions { get; init; } = new();

    internal bool Documents => Output != SyntheticPageOutput.Images;

    // The fonts these options last completed: pages made one by one complete them once.
    private readonly CompletedFonts _completed = new();

    /// <summary>These options with their fonts completed (<see cref="Completion"/>); these themselves when nothing is asked.</summary>
    internal SyntheticPageOptions Completed() => Completion is not { } wanted ? this
        : this with { Style = Style with { Fonts = _completed.Of(Style.Fonts, wanted) }, Completion = null };

    // Fonts completed once for the fonts and the characters asked. What was worked out is no part of what options say: any
    // two of these are equal, so options are compared by their settings alone.
    private sealed class CompletedFonts
    {
        private readonly Lock _gate = new();
        private (IReadOnlyList<IFontFace> From, FontCompletionOptions With, IReadOnlyList<IFontFace> Fonts)? _last;

        public IReadOnlyList<IFontFace> Of(IReadOnlyList<IFontFace> fonts, FontCompletionOptions wanted)
        {
            lock (_gate)
            {
                if (_last is { } last && ReferenceEquals(last.From, fonts) && ReferenceEquals(last.With, wanted))
                {
                    return last.Fonts;
                }

                var completed = FontCompleters.Complete(fonts, wanted);
                _last = (fonts, wanted, completed);
                return completed;
            }
        }

        public override bool Equals(object? obj) => obj is CompletedFonts;

        public override int GetHashCode() => 0;
    }

    internal void Check()
    {
        ArgumentNullException.ThrowIfNull(Style);
        if (Style.Fonts.Count == 0)
        {
            throw new ArgumentException("Synthetic pages need at least one font (SyntheticPageOptions.Style.Fonts).");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(Variants, 1, nameof(Variants));
        ArgumentOutOfRangeException.ThrowIfNegative(Workers, nameof(Workers));
        ArgumentOutOfRangeException.ThrowIfNegative(Limit, nameof(Limit));
        if (Layouts.Count == 0 || Scans.Count == 0)
        {
            throw new ArgumentException("Synthetic pages need at least one layout and one scan profile (\"none\" for pages as drawn).");
        }

        foreach (string layout in Layouts)
        {
            _ = PageLayouts.Get(layout);
        }

        foreach (string scan in Scans)
        {
            _ = SyntheticPages.Profile(scan);
        }

        if (Shapes.Count == 0)
        {
            throw new ArgumentException("Synthetic pages need at least one shape profile (\"none\" for no shapes).");
        }

        foreach (string shapes in Shapes)
        {
            _ = ShapeProfiles.Resolve(shapes);
        }

        SyntheticPages.CheckOptions(Style.Options);

        if (Style.Crop is < 0 or > 1 || !(Style.CropPadding.Min >= 0 && Style.CropPadding.Min <= Style.CropPadding.Max))
        {
            throw new ArgumentOutOfRangeException(nameof(Style), $"Crop is a chance from 0 to 1 ({Style.Crop}) and its padding a range of pixels from 0 ({Style.CropPadding}).");
        }

        if (Grey is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(Grey), Grey, "Grey is a share from 0 to 1.");
        }

        if (Quality is < 1 or > 100)
        {
            throw new ArgumentOutOfRangeException(nameof(Quality), Quality, "The JPEG quality is 1 to 100.");
        }

        if (!Documents && !ImageFormat.Equals("jpeg", StringComparison.OrdinalIgnoreCase))
        {
            _ = ImageEncoders.Get(ImageFormat);
        }

        if (Output is not (SyntheticPageOutput.Images or SyntheticPageOutput.ScannedDocuments or SyntheticPageOutput.VectorDocuments))
        {
            throw new ArgumentOutOfRangeException(nameof(Output), Output, "Pages are written as images, scanned documents or vector documents.");
        }

        if (Documents)
        {
            ArgumentNullException.ThrowIfNull(WriteOptions);
            _ = DocumentWriters.Get(Writer);
            ArgumentOutOfRangeException.ThrowIfLessThan(PagesPerDocument, 1, nameof(PagesPerDocument));
            if (!(Dpi == 0 || Dpi is >= 1f and <= 9600f))
            {
                throw new ArgumentOutOfRangeException(nameof(Dpi), Dpi, "A document page's resolution is 1 to 9600 pixels an inch (0: the variable's, else 150).");
            }
        }

        if (DateFrom > DateTo)
        {
            throw new ArgumentException($"DateFrom ({DateFrom:yyyy-MM-dd}) is after DateTo ({DateTo:yyyy-MM-dd}).");
        }
    }
}

/// <summary>One synthetic page: its image after its scan, its text in reading order, its record's new answer, and how it was made.</summary>
/// <param name="Image">The page as scanned.</param>
/// <param name="Text">The drawn text in reading order.</param>
/// <param name="Answer">The record's answer with its page text replaced by <paramref name="Text"/>.</param>
/// <param name="Seed">The page's seed.</param>
/// <param name="Layout">The layout's name.</param>
/// <param name="Scan">The scan's steps ("" for none).</param>
/// <param name="Profile">The scan profile drawn for it ("none", "clean", ..., or a profile's text).</param>
/// <param name="Description">What the layout chose (font, sizes, ornaments).</param>
public sealed record SyntheticPage(ImageData Image, string Text, string Answer, int Seed, string Layout, string Scan, string Description, string Profile)
{
    /// <summary>The shape profile drawn for it ("none", "grid", ..., or a profile's text), given to its layout as the <c>shapes</c> option.</summary>
    public string Shapes { get; init; } = "none";

    /// <summary>The characters no font has, whose shapes were made for the page (<see cref="RenderedPage.Made"/>), ascending.</summary>
    public IReadOnlyList<int> Made { get; init; } = [];

    /// <summary>Those of <see cref="Made"/> made without a font to match, since none may be changed (<see cref="RenderedPage.Unmatched"/>).</summary>
    public IReadOnlyList<int> Unmatched { get; init; } = [];

    /// <summary>Why a font was used as it is where it lacks a character, a sentence each (its licence forbids changing it).</summary>
    public IReadOnlyList<string> Refused { get; init; } = [];

    /// <summary>
    /// What is on the page: its drawings (shapes, an emblem, a rule, a stamp, a signature, a mark) and the parts of its text
    /// (<see cref="PageParts"/>), each with the box around its ink on <see cref="Image"/>, in pixels: where its look moved it
    /// (<see cref="IImageTransform.Moved"/>). Empty when a step of the look moved them where nobody can say (<see cref="Unfollowed"/>).
    /// </summary>
    public IReadOnlyList<SyntheticDrawing> Drawings { get; init; } = [];

    /// <summary>The steps of the look that moved what is on the page and cannot say where to (<see cref="ImageTransformPipeline.Unfollowed"/>).</summary>
    public IReadOnlyList<string> Unfollowed { get; init; } = [];

    /// <summary>Which page of its record's text this is, from 1.</summary>
    public int TextPage { get; init; } = 1;

    // What of the record's text is left for the next page, and how that is drawn; null on its last.
    internal Sheet? Next { get; init; }

    // How it was drawn like a measured page (SyntheticPageOptions.Like).
    internal SyntheticLikeness.Drawing Likeness { get; init; }

    // The page as drawn, as vectors (documents only), and the box of it the image shows (the cut's, or the whole page).
    internal IPageVectors? Vectors { get; init; }

    internal (int X, int Y, int Width, int Height) Drawn { get; init; }

    // The resolution the page was drawn at, when it is its own (a page drawn like a measured one), or 0: the options'.
    internal float Dpi { get; init; }
}

/// <summary>Something on a synthetic page: a drawing, or a part of its text.</summary>
/// <param name="Kind">What it is: a drawing as its shape step names it, or its shape's name; an emblem, a stamp, a signature or a rule of a letter; of text one of <see cref="PageParts"/>' words.</param>
/// <param name="X">The left edge of its ink's box, in pixels of the page's image.</param>
/// <param name="Y">Its top edge.</param>
/// <param name="Width">Its width.</param>
/// <param name="Height">Its height.</param>
public readonly record struct SyntheticDrawing(string Kind, float X, float Y, float Width, float Height)
{
    private readonly IReadOnlyList<DocumentBox>? _lines;

    /// <summary>Of text, the box of each of its lines' ink, from the top down; none of a drawing.</summary>
    public IReadOnlyList<DocumentBox> Lines { get => _lines ?? []; init => _lines = value; }

    /// <summary>The name given to the shape's place a text stands in (<see cref="ShapeStep.As"/>), or null.</summary>
    public string? Name { get; init; }

    /// <summary>Whether another is the same in all it says.</summary>
    public bool Equals(SyntheticDrawing other) => Kind == other.Kind && (X, Y, Width, Height) == (other.X, other.Y, other.Width, other.Height) && Name == other.Name && Lines.SequenceEqual(other.Lines);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Kind, X, Y, Width, Height, Name);
}

// A page still to be drawn: its content as it stands on the page, in its style and layout, from its seeds, and the look it gets.
internal sealed record Sheet(PageContent Content, string[] Source, PageStyle Style, string Layout, int LayoutSeed, string Shapes, string Scan, int ScanSeed, int Seed, Random Random, SyntheticLikeness.Drawing Likeness);

/// <summary>What synthetic pages are written as (<see cref="SyntheticPageOptions.Output"/>).</summary>
public enum SyntheticPageOutput
{
    /// <summary>An image a page (<see cref="SyntheticPageOptions.ImageFormat"/>), its look and all.</summary>
    Images,

    /// <summary>
    /// Documents of image pages, as a scanner makes them: each page's image, its look and all, with its text as a hidden
    /// layer on the lines as drawn, so a reader finds and selects it where it shows.
    /// </summary>
    ScannedDocuments,

    /// <summary>
    /// Documents of vector pages, as software makes them: each page as drawn before any look, its text as glyphs in its fonts
    /// (embedded) with the text they stand for, its shapes and rules as paths. No look is put on them.
    /// </summary>
    VectorDocuments,
}

/// <summary>How far making synthetic pages has come.</summary>
/// <param name="Pages">Pages made.</param>
/// <param name="Total">Pages to make.</param>
/// <param name="Skipped">Records left out (no text, or no font with their characters).</param>
/// <param name="Elapsed">Time so far.</param>
/// <param name="LastSkip">Why the latest record was left out, if one was.</param>
public sealed record SyntheticPagesProgress(int Pages, int Total, int Skipped, TimeSpan Elapsed, string? LastSkip)
{
    /// <summary>Pages a second so far.</summary>
    public double PagesPerSecond => Elapsed.TotalSeconds > 0 ? Pages / Elapsed.TotalSeconds : 0;

    /// <summary>The time left at the speed so far.</summary>
    public TimeSpan Remaining => PagesPerSecond > 0 ? TimeSpan.FromSeconds((Total - Pages) / PagesPerSecond) : TimeSpan.Zero;
}

/// <summary>What making synthetic pages wrote.</summary>
/// <param name="Records">Records read.</param>
/// <param name="Pages">Pages (records written).</param>
/// <param name="Skips">Records left out, with why (the first 50).</param>
/// <param name="Data">The written records (.jsonl).</param>
/// <param name="Images">The images' folder or zip.</param>
/// <param name="Manifest">How each page was made (.jsonl).</param>
/// <param name="Elapsed">The time it took.</param>
public sealed record SyntheticPagesResult(int Records, int Pages, IReadOnlyList<string> Skips, string Data, string Images, string Manifest, TimeSpan Elapsed)
{
    /// <summary>The characters no font has, whose shapes were made, ascending, each with the pages it was made for.</summary>
    public IReadOnlyDictionary<int, int> Made { get; init; } = new Dictionary<int, int>();

    /// <summary>Those of <see cref="Made"/> made without a font to match, since none may be changed, each with the pages it was so made for.</summary>
    public IReadOnlyDictionary<int, int> Unmatched { get; init; } = new Dictionary<int, int>();

    /// <summary>Why a font was used as it is where it lacks a character, a sentence each (its licence forbids changing it).</summary>
    public IReadOnlyList<string> Refused { get; init; } = [];

    /// <summary>The fonts the pages to be like (<see cref="SyntheticPageOptions.Like"/>) name that were not at hand, the most used first, and what was drawn in their place.</summary>
    public IReadOnlyList<SyntheticStandIn> StandIns { get; init; } = [];

    /// <summary>The share of the text drawn like pages of no known font (scans): in any of the fonts.</summary>
    public double Unnamed { get; init; }

    /// <summary>
    /// The effects and shapes the pages to be like may have and that were not told from them, those of the most pages first:
    /// the pages drawn do not have them, which is not to say that the measured ones have none.
    /// </summary>
    public IReadOnlyList<SyntheticUntold> Untold { get; init; } = [];

    /// <summary>Whether the text ran on from page to page (<see cref="SyntheticPageOptions.Flow"/>), and not a record's whole text on each.</summary>
    public bool Flowed { get; init; }

    /// <summary>What the pages to be like have that no setting draws, that of the most pages first: the pages drawn are without it.</summary>
    public IReadOnlyList<SyntheticLeftOut> LeftOut { get; init; } = [];
}

/// <summary>
/// Tuning data from text: each record's answer text drawn as pages (a layout from <see cref="PageLayouts"/>,
/// header, subject, signature and footer parts around it), made to look scanned (a profile from
/// <see cref="ScanProfiles"/>), the record written again with the page as its image and the drawn text, in reading order,
/// as its answer's text. Every choice comes from the data set's seed, the record and the variant: the same inputs give
/// the same bytes. Pages are made on every processor and written in order.
/// </summary>
public static class SyntheticPages
{
    /// <summary>The scan profile <paramref name="nameOrText"/> names or writes; null for "none".</summary>
    public static IScanProfile? Profile(string nameOrText) =>
        nameOrText.Trim().Equals("none", StringComparison.OrdinalIgnoreCase) ? null : ScanProfiles.Resolve(nameOrText);

    /// <summary>The keys <see cref="Style"/> reads besides those of the registered pens and text bindings (<see cref="KindStyleKeys"/>).</summary>
    public static IReadOnlyList<string> StyleKeys { get; } =
        ["width", "height", "most-height", "size", "spacing", "margin", "ink", "justify", "color", "rule", "emblem", "stamp", "blue-signature", "header-font", "crop", "crop-padding",
         "pen", "bind", "blue-pen", "cell-align", "stroke", "least-size", "pose", "sections",
         "emblem-shapes", "emblem-pen", "stamp-shapes", "stamp-pen", "stamp-turn", "stamp-ink", "stamp-black", "signature", "signature-shapes", "signature-pen",
         "habits", "habit-chance", "habit.NAME", "label", "paper", "watermark", "watermark-shapes", "watermark-words", "watermark-pictures", "pictures", "emblem-pictures"];

    // The keys of StyleKeys that go into the style's options for the layouts that read them.
    private static readonly string[] OptionStyleKeys =
        ["pen", "bind", "blue-pen", "cell-align", "stroke", "least-size", "pose", "sections", "paper",
         "emblem-shapes", "emblem-pen", "stamp-shapes", "stamp-pen", "stamp-turn", "stamp-ink", "stamp-black", "signature", "signature-shapes", "signature-pen",
         "watermark", "watermark-shapes", "watermark-words", "watermark-pictures", "pictures", "emblem-pictures"];

    // The settings that name shape profiles: given again in one settings text, each adds to the list ('|').
    private static readonly string[] ProfileListKeys = ["emblem-shapes", "stamp-shapes", "signature-shapes", "watermark-shapes"];

    // The letter's settings that name a pen.
    private static readonly string[] LetterPenKeys = ["emblem-pen", "stamp-pen", "signature-pen"];

    /// <summary>
    /// The keys of the registered pens (<see cref="Pens"/>), text bindings (<see cref="TextBindings"/>) and glyph poses
    /// (<see cref="GlyphPoses"/>), which <see cref="Style"/> also reads, each once.
    /// </summary>
    public static IReadOnlyList<string> KindStyleKeys() =>
        [.. Pens.AllKeys().Concat(TextBindings.AllKeys()).Concat(GlyphPoses.AllKeys()).Distinct(StringComparer.OrdinalIgnoreCase)];

    /// <summary>
    /// <paramref name="style"/> with the settings of <paramref name="settings"/> over it, written
    /// <c>KEY=VALUE,...</c>: width and height (pixels), size (the body's pixels per em), spacing (line height
    /// multiples), margin (a share of the width), ink (darkness, 0 to 1) and crop-padding (pixels) as ranges
    /// <c>MIN..MAX</c> or one value; justify, rule, emblem, stamp, blue-signature, header-font and crop (a page cut to
    /// its drawn parts, <see cref="PageStyle.Crop"/>) as chances (0 to 1); color as true or false. The "shapes" layout's
    /// settings go into the style's options (<see cref="PageStyle.Options"/>): pen and bind (a registered pen and text
    /// binding), blue-pen (a chance), cell-align (start, center, end or mixed), stroke (the stroke's width, a share of the
    /// text size, a range), least-size (the smallest a region's text is set, a share of the body's size), sections (none, or
    /// blank: the text's empty lines split it into sections, one a step that takes text; off by default); the "letter"
    /// layout's emblem-shapes, stamp-shapes and signature-shapes (shape profiles between '|', one drawn per page; given
    /// again, each adds to its list), emblem-pen, stamp-pen and signature-pen (registered pens), stamp-turn (degrees, a
    /// range), stamp-ink (how uneven a stamp's ink is, 0 to 1, a range), stamp-black and signature (chances); for every layout,
    /// paper (its colour, RRGGBB; a tint of its own on each colour page unless given), watermark (the chance of a pale mark
    /// behind the text or over it; 0), watermark-shapes (shape profiles between '|', one a page), watermark-words (what a mark
    /// of words says, words between ':') watermark-pictures (the picture, or the folder of pictures, a mark shows), pictures and emblem-pictures (what
    /// a picture and an emblem of shapes show: a file, or a folder of which one is drawn) and
    /// pose (a registered glyph pose: each glyph drawn a little differently); and every key a registered pen, text binding
    /// or glyph pose takes (<see cref="KindStyleKeys"/>, each value
    /// checked by the kinds that take it); habits (none, the
    /// default; a <see cref="Idrak.Abstraction.Text.TextHabits"/> name or a rules file), habit-chance (every habit's
    /// chance) and habit.NAME (one habit's), and label (drawn, the default: the label says what is drawn; source: the
    /// input's spelling).
    /// </summary>
    /// <exception cref="ArgumentException">A key not known, or a value out of its range; the message names them.</exception>
    public static PageStyle Style(PageStyle style, string? settings)
    {
        ArgumentNullException.ThrowIfNull(style);
        Dictionary<string, string>? options = null;
        HashSet<string>? listed = null;
        foreach (var (key, value) in PageOptions.Split(settings))
        {
            string what = $"Page setting {key}";
            (float Min, float Max) Range(float least, float most) => PageOptions.Range(what, value, least, most);
            if (OptionStyleKeys.Contains(key, StringComparer.Ordinal) || IsKindKey(key))
            {
                CheckOption(key, value);
                options ??= new Dictionary<string, string>(style.Options, StringComparer.OrdinalIgnoreCase);
                // A profile list given again adds to the list; any other setting given again replaces it.
                bool again = ProfileListKeys.Contains(key, StringComparer.Ordinal) && !(listed ??= []).Add(key);
                options[key] = again ? options[key] + "|" + value : value;
                continue;
            }

            float Chance() => PageOptions.Chance(what, value);
            int Pixels() => (int)Range(64, 20000).Min;
            if (key.StartsWith("habit.", StringComparison.Ordinal) && key.Length > 6)
            {
                string habit = key[6..];                                   // keys come lower case (PageOptions.Split), as habit names are
                style = style with { HabitChances = new Dictionary<string, double>(style.HabitChances, StringComparer.Ordinal) { [habit] = Chance() } };
                continue;
            }

            style = key switch
            {
                "width" => style with { Width = Pixels() },
                "height" => style with { Height = Pixels() },
                "most-height" => style with { MostHeight = Pixels() },
                "size" => style with { BodySize = Range(4, 400) },
                "spacing" => style with { LineSpacing = Range(0.5f, 4) },
                "margin" => style with { Margin = Range(0, 0.4f) },
                "ink" => style with { Ink = Range(0, 1) },
                "justify" => style with { Justify = Chance() },
                "rule" => style with { Rule = Chance() },
                "emblem" => style with { Emblem = Chance() },
                "stamp" => style with { Stamp = Chance() },
                "blue-signature" => style with { BlueSignature = Chance() },
                "header-font" => style with { OtherHeaderFont = Chance() },
                "crop" => style with { Crop = Chance() },
                "crop-padding" => style with { CropPadding = Range(0, 2000) },
                "habits" => style with { Habits = Habits(value) },
                "habit-chance" => style with { HabitChance = Chance() },
                "label" => style with
                {
                    Label = value.ToLowerInvariant() switch
                    {
                        "drawn" => PageLabel.Drawn,
                        "source" => PageLabel.Source,
                        _ => throw new ArgumentException($"Page setting label is drawn or source, not '{value}'."),
                    },
                },
                "color" => style with
                {
                    Color = bool.TryParse(value, out bool color) ? color : throw new ArgumentException($"Page setting color is true or false, not '{value}'."),
                },
                _ => throw new ArgumentException($"Unknown page setting '{key}' (known: {string.Join(", ", StyleKeys.Concat(KindStyleKeys()))})."),
            };
        }

        return options is null ? style : style with { Options = options };
    }

    // Whether a registered pen or text binding takes the key.
    private static bool IsKindKey(string key) => KindStyleKeys().Contains(key, StringComparer.OrdinalIgnoreCase);

    // A "shapes" layout setting checked as the layout reads it; a pen's or binding's key by every kind that takes it.
    private static void CheckOption(string key, string value)
    {
        string what = $"Page setting {key}";
        switch (key)
        {
            case "pen":
                _ = Pens.Find(value) ?? throw new ArgumentException($"{what} is a registered pen ({string.Join(", ", Pens.Names)}), not '{value}'.");
                return;
            case "bind":
                _ = TextBindings.Find(value) ?? throw new ArgumentException($"{what} is a registered text binding ({string.Join(", ", TextBindings.Names)}), not '{value}'.");
                return;
            case "blue-pen":
                _ = PageOptions.Chance(what, value);
                return;
            case "cell-align":
                _ = PageOptions.Choice(what, value, "start", "center", "end", "mixed");
                return;
            case "stroke":
                _ = PageOptions.Range(what, value, 0.005f, 1);
                return;
            case "least-size":
                _ = PageOptions.Number(what, value, 0, 1);
                return;
            case "sections":
                _ = PageOptions.Choice(what, value, "none", "blank");
                return;
            case "paper":
                _ = PageOptions.Colour(what, value);
                return;
            case "watermark-words":
                _ = PageOptions.List(what, value);
                return;
            case "watermark-pictures" or "pictures" or "emblem-pictures":
                PagePictures.Get(PagePictures.Files).Check(new ShapePicture(PagePictures.Files, 0, 0, 1, 1) { Path = value });
                return;
            case "pose":
                _ = GlyphPoses.Find(value) ?? throw new ArgumentException($"{what} is a registered glyph pose ({string.Join(", ", GlyphPoses.Names)}), not '{value}'.");
                return;
            case "emblem-shapes" or "stamp-shapes" or "signature-shapes" or "watermark-shapes":
                try
                {
                    _ = ShapeProfiles.Choices(value);
                }
                catch (NotSupportedException e)
                {
                    throw new ArgumentException($"{what} names shape profiles between '|' (registered: {string.Join(", ", ShapeProfiles.Names)}): {e.Message}", e);
                }

                return;
            case "emblem-pen" or "stamp-pen" or "signature-pen":
                _ = Pens.Find(value) ?? throw new ArgumentException($"{what} is a registered pen ({string.Join(", ", Pens.Names)}), not '{value}'.");
                return;
            case "stamp-turn":
                _ = PageOptions.Range(what, value, -180, 180);
                return;
            case "stamp-ink":
                _ = PageOptions.Range(what, value, 0, 1);
                return;
            case "stamp-black" or "signature" or "watermark":
                _ = PageOptions.Chance(what, value);
                return;
        }

        var one = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { [key] = value };
        foreach (string name in Pens.Names)
        {
            var pen = Pens.Get(name);
            if (pen.Keys.Contains(key))
            {
                _ = pen.Read(one);
            }
        }

        foreach (string name in TextBindings.Names)
        {
            var binding = TextBindings.Get(name);
            if (binding.Keys.Contains(key))
            {
                _ = binding.Read(one);
            }
        }

        foreach (string name in GlyphPoses.Names)
        {
            var pose = GlyphPoses.Get(name);
            if (pose.Keys.Contains(key))
            {
                _ = pose.Read(one);
            }
        }
    }

    // The options a style holds for the layouts, checked before the first page: each known key's value, the pen's and
    // the binding's own keys read by them.
    internal static void CheckOptions(IReadOnlyDictionary<string, string> options)
    {
        foreach (var (key, value) in options)
        {
            if (OptionStyleKeys.Contains(key.ToLowerInvariant(), StringComparer.Ordinal))
            {
                CheckOption(key.ToLowerInvariant(), value);
            }
        }

        var pen = Pens.Get(options.TryGetValue("pen", out var penName) ? penName : Pens.Ideal);
        _ = pen.Read(PageOptions.Only(options, pen.Keys));
        foreach (string key in LetterPenKeys)
        {
            var letterPen = Pens.Get(options.TryGetValue(key, out var letterPenName) ? letterPenName : key == "signature-pen" ? "ballpoint" : Pens.Ideal);
            _ = letterPen.Read(PageOptions.Only(options, letterPen.Keys));
        }
        var binding = TextBindings.Get(options.TryGetValue("bind", out var bindName) ? bindName : TextBindings.Sequence);
        _ = binding.Read(PageOptions.Only(options, binding.Keys));
        var pose = GlyphPoses.Get(options.TryGetValue("pose", out var poseName) ? poseName : GlyphPoses.None);
        _ = pose.Read(PageOptions.Only(options, pose.Keys));
    }

    // The habits a page setting names: none, a registered set, or a rules file.
    private static Idrak.Abstraction.Text.ITextHabits? Habits(string value) =>
        value.Equals("none", StringComparison.OrdinalIgnoreCase) ? null
        : Idrak.Abstraction.Text.TextHabits.Find(value) ?? (File.Exists(value) ? Idrak.Abstraction.Text.RuleTextHabits.Read(value)
            : throw new ArgumentException($"Page setting habits is none, a registered set ({string.Join(", ", Idrak.Abstraction.Text.TextHabits.Names)}) or a rules file, not '{value}'."));

    /// <summary>The fonts in <paramref name="folder"/> (.ttf, .otf, .ttc; every face of a collection).</summary>
    public static IReadOnlyList<IFontFace> Fonts(string folder) => FontFormats.ReadFolder(folder);

    /// <summary>The page a record's answer makes as variant <paramref name="variant"/> of record <paramref name="record"/>.</summary>
    /// <exception cref="InvalidDataException">The answer has no page text, or no font has its characters.</exception>
    public static SyntheticPage Make(string answer, SyntheticPageOptions options, int record = 0, int variant = 0, string where = "the answer")
    {
        ArgumentNullException.ThrowIfNull(answer);
        ArgumentNullException.ThrowIfNull(options);
        options.Check();
        options = options.Completed();
        return Draw(SyntheticAnswer.Parse(answer, options.FullTextKey, where), options, record, variant, where, runsOn: false);
    }

    /// <summary>The records <paramref name="input"/> holds (read once to count them, for progress).</summary>
    public static int Count(string input, SyntheticPageOptions options)
    {
        var format = options.Format is null ? SyntheticRecordFormats.Detect(input) : SyntheticRecordFormats.Get(options.Format);
        int count = format.Read(input, options.Prompt, options.AnswerKey).Count();
        return options.Limit > 0 ? Math.Min(count, options.Limit) : count;
    }

    /// <summary>
    /// Makes <see cref="SyntheticPageOptions.Variants"/> pages from each record of <paramref name="input"/> and writes
    /// them: the records to <paramref name="output"/> (.jsonl, in the input's shape), the images to the folder of its
    /// name beside it (or its .zip, <see cref="SyntheticPageOptions.Zip"/>), as the records name them
    /// (<c>{name}/{record}-{variant}.jpg</c>), and how each page was made to <c>{name}.manifest.jsonl</c>. Documents
    /// (<see cref="SyntheticPageOptions.Output"/>) go to the same place, <see cref="SyntheticPageOptions.PagesPerDocument"/>
    /// pages a file named after its first page (<c>{name}/{record}-{variant}.pdf</c>): a page alone written whole where it
    /// is made (as an image is encoded there), several written in order by one writer while the next pages are made (one
    /// page's buffers in the writer at a time); each record names its document as its image and the page's index in it,
    /// from 0, in <c>"pages"</c>, and its manifest line both (<c>"image"</c>, <c>"page_index"</c>).
    /// </summary>
    /// <exception cref="InvalidDataException">Every record was left out; the message says why the first was.</exception>
    public static SyntheticPagesResult Write(string input, string output, SyntheticPageOptions options, IProgress<SyntheticPagesProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(input);
        ArgumentException.ThrowIfNullOrEmpty(output);
        ArgumentNullException.ThrowIfNull(options);
        options.Check();
        options = options.Completed();
        var format = options.Format is null ? SyntheticRecordFormats.Detect(input) : SyntheticRecordFormats.Get(options.Format);
        bool flows = options.Like is { } model && model.Composes(options) && (options.Flow is SyntheticFlow.Joined or SyntheticFlow.Lines || (options.Flow == SyntheticFlow.Auto && format.Flows));
        bool runsOn = !flows && format.Flows && options.Flow != SyntheticFlow.Off;     // a plain text longer than a page goes on to next pages, on the layouts that part one
        int total = Count(input, options) * options.Variants;
        double through = 0;                                                    // how much of the text the pages made so far take, where it runs on

        string data = Path.GetFullPath(output.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase) ? output : output + ".jsonl");
        string folder = Path.GetDirectoryName(data)!, stem = Path.GetFileNameWithoutExtension(data);
        Directory.CreateDirectory(folder);
        string images = options.Zip ? Path.Combine(folder, stem + ".zip") : Path.Combine(folder, stem);
        string manifest = Path.Combine(folder, stem + ".manifest.jsonl");
        bool documents = options.Documents;
        bool jpeg = !documents && options.ImageFormat.Equals("jpeg", StringComparison.OrdinalIgnoreCase);
        var encoder = jpeg || documents ? null : ImageEncoders.Get(options.ImageFormat);
        string extension = jpeg ? ".jpg" : documents ? SyntheticDocuments.ExtensionOf(DocumentWriters.Get(options.Writer)) : encoder!.Extensions.First();
        int workers = options.Workers > 0 ? options.Workers : ComputeResources.MaxCpuThreads;

        var watch = Stopwatch.StartNew();
        var skips = new List<string>();
        int skipped = 0, pages = 0, records = 0, ordered = 0;
        string? firstSkip = null;
        var madeOn = new SortedDictionary<int, int>();                         // the characters made for want of a font, with their pages
        var aloneOn = new SortedDictionary<int, int>();                        // those made with no font to match
        var refused = new SortedSet<string>(StringComparer.Ordinal);
        var like = new SyntheticLikeness.Count();
        // "\n" between records on every machine, so the same inputs give the same bytes everywhere (rule 70).
        using var dataWriter = new StreamWriter(data, append: false, new UTF8Encoding(false)) { NewLine = "\n" };
        using var manifestWriter = new StreamWriter(manifest, append: false, new UTF8Encoding(false)) { NewLine = "\n" };
        using var zip = options.Zip ? new ZipArchive(new FileStream(images, FileMode.Create, FileAccess.Write), ZipArchiveMode.Create) : null;
        if (!options.Zip)
        {
            Directory.CreateDirectory(images);
        }

        // Documents of several pages are written in order by one writer; a page alone is its own document, written whole
        // where it is made, as an image is encoded there.
        using var documentFiles = documents && options.PagesPerDocument > 1 ? new SyntheticDocuments(options, folder, zip) : null;

        IEnumerable<ISyntheticRecord> Records()
        {
            var source = format.Read(input, options.Prompt, options.AnswerKey);
            return options.Limit > 0 ? source.Take(options.Limit) : source;
        }

        // The pages' jobs in chunks: each record's pages, or the pages the text runs over; each chunk's pages made at once,
        // then written in order (documents: while the next is made).
        var chunks = flows ? Running().Chunk(Math.Max(1, workers * 2)) : Records().Select((r, i) => (Record: r, Index: i)).Chunk(Math.Max(1, workers * 2 / options.Variants + 1)).Select(chunk =>
        {
            records += chunk.Length;
            return chunk.SelectMany(c => Enumerable.Range(0, options.Variants).Select(v => new Job(c.Record, null, options, default, c.Index, v))).ToArray();
        });
        Task? writing = null;
        try
        {
            foreach (var jobs in chunks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (documentFiles is not null && flows)
                {
                    // In a document a page's number is its place in it, from 1.
                    for (int j = 0; j < jobs.Length; j++)
                    {
                        jobs[j] = jobs[j] with { Likeness = jobs[j].Likeness with { Page = jobs[j].Likeness.Page?.Numbered(ordered++ % options.PagesPerDocument + 1) } };
                    }
                }

                var made = new Made?[jobs.Length];
                var failed = new string?[jobs.Length];
                try
                {
                    Parallel.For(0, jobs.Length, new ParallelOptions { MaxDegreeOfParallelism = workers, CancellationToken = cancellationToken }, j =>
                    {
                        var (record, answer, settled, likeness, index, variant) = jobs[j];
                        try
                        {
                            made[j] = Finished(jobs[j], answer is null ? Draw(SyntheticAnswer.Parse(record.Answer, options.FullTextKey, record.Where), options, index, variant, record.Where, runsOn)
                                : Draw(answer, settled, likeness, index, variant, record.Where));
                        }
                        catch (InvalidDataException e)
                        {
                            failed[j] = e.Message;
                        }
                    });
                }
                catch (AggregateException e) when (e.InnerExceptions.Count > 0)
                {
                    // The first page's own error, not the loop's wrapper.
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e.InnerExceptions[0]).Throw();
                }

                if (documentFiles is null)
                {
                    WriteInOrder(jobs, made, failed);
                    continue;
                }

                // A document's pages are written one after another by its writer: this chunk's while the next is made, the
                // chunk before finished first (so at most two chunks' pages are held).
                writing?.GetAwaiter().GetResult();
                writing = Task.Run(() => WriteInOrder(jobs, made, failed), CancellationToken.None);
            }

            writing?.GetAwaiter().GetResult();
            writing = null;
        }
        finally
        {
            // A page that failed to be made leaves the chunk before being written: it ends before the files close.
            if (writing is not null)
            {
                try
                {
                    writing.Wait(CancellationToken.None);
                }
                catch (AggregateException)
                {
                    // The failure being thrown is the one reported.
                }
            }
        }

        if (pages == 0 && skipped > 0)
        {
            throw new InvalidDataException($"No page could be made from {input}: every record was left out ({skipped}); the first: {firstSkip}");
        }

        return new SyntheticPagesResult(records, pages, skips, data, images, manifest, watch.Elapsed) { Made = madeOn, Unmatched = aloneOn, Refused = [.. refused], StandIns = like.StandIns, Unnamed = options.Like is null ? 0 : like.Unnamed, Untold = like.Untold, LeftOut = like.LeftOut, Flowed = flows };

        // The pages the text runs over: in one pass one after another, since each starts where the one before it ended; the next
        // passes are laid out meanwhile, a few pages ahead of those drawn, and come in their order.
        IEnumerable<Job> Running()
        {
            const int Ahead = 64;
            double all = Math.Max(1, Records().Sum(r => (double)r.Answer.Length));
            int atOnce = Math.Clamp(workers / 3, 1, Math.Max(1, options.Variants)), next = 0;     // laying a page out takes about half as long as drawing it
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            var passes = new Queue<(BlockingCollection<(Job Job, long Taken, int Read)> Pages, Task Work)>();
            try
            {
                for (int variant = 0; variant < options.Variants; variant++)
                {
                    while (next < options.Variants && passes.Count < atOnce)
                    {
                        int pass = next++;
                        var made = new BlockingCollection<(Job, long, int)>(Ahead);
                        passes.Enqueue((made, Task.Factory.StartNew(() => Pass(pass, made, stop.Token), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)));
                    }

                    var (pages, work) = passes.Peek();
                    foreach (var (job, taken, read) in pages.GetConsumingEnumerable(stop.Token))
                    {
                        through = (variant + taken / all) / options.Variants;
                        records = Math.Max(records, read);
                        yield return job;
                    }

                    work.GetAwaiter().GetResult();                             // a pass that failed says why
                    passes.Dequeue();
                    pages.Dispose();
                }
            }
            finally
            {
                stop.Cancel();
                foreach (var (pages, work) in passes)
                {
                    try
                    {
                        work.Wait(CancellationToken.None);
                    }
                    catch (AggregateException)
                    {
                        // Stopped, or the failure being thrown is the one reported.
                    }

                    pages.Dispose();
                }
            }
        }

        // One pass through the whole text.
        void Pass(int variant, BlockingCollection<(Job, long, int)> made, CancellationToken stopped)
        {
            const int SilentPages = 200;                                   // so many pages without a word, one after another, are no chance
            try
            {
                int read = 0;
                var text = TextFlow.Running(Records().Select(r =>
                {
                    read++;
                    return new FlowRecord(r, SyntheticAnswer.Parse(r.Answer, options.FullTextKey, r.Where));
                }), options.Flow != SyntheticFlow.Lines);
                for (int page = 0, silent = 0; text.Peek() is { } ahead; page++)
                {
                    var settled = options.Like!.For(options, text, PageSeed(options.Seed, page, variant), page + 1, out var likeness);
                    if (likeness.Page?.From is not { } from)
                    {
                        // No place of this page has room for the next word, and no word is parted: another page is laid out.
                        silent = silent < SilentPages ? silent + 1 : throw new InvalidDataException(
                            $"{SilentPages} pages in a row had no place wide enough for the next word of {ahead.From?.Record.Where ?? input}: \"{(ahead.Text.Split(' ') is [var word, ..] ? word : ahead.Text)}\"");
                        continue;
                    }

                    silent = 0;
                    made.Add((new Job(from.Record, from.Answer, settled, likeness, page, variant), text.Taken, read), stopped);
                }
            }
            finally
            {
                made.CompleteAdding();
            }
        }

        // What a page's file is called: its record and its variant, and, of a text that runs over several, its number after the first's.
        string NameOf(Job job, SyntheticPage page) => $"{stem}/{job.Index:D6}-{job.Variant:D2}{(page.TextPage > 1 ? $"-{page.TextPage}" : "")}{extension}";

        // A page drawn, as it is written: encoded, with its record and its manifest line; counted for what its fonts lacked.
        Made Finished(Job job, SyntheticPage page)
        {
            if (options.Like is not null)
            {
                lock (madeOn)
                {
                    like.Add(page.Likeness, page.Text.Count(c => !char.IsWhiteSpace(c)));
                }
            }

            if (page.Made.Count + page.Refused.Count > 0)
            {
                lock (madeOn)
                {
                    refused.UnionWith(page.Refused);
                    foreach (int c in page.Made)
                    {
                        madeOn[c] = madeOn.GetValueOrDefault(c) + 1;
                    }

                    foreach (int c in page.Unmatched)
                    {
                        aloneOn[c] = aloneOn.GetValueOrDefault(c) + 1;
                    }
                }
            }

            string name = NameOf(job, page);
            if (documentFiles is not null)
            {
                // Written in order below, where its document and its place in it are known; held as 8-bit planes till then.
                return new Made(name, null, page with { Image = EightBit(page.Image) }, "", "", page.Next);
            }

            if (documents)
            {
                // A page alone: its whole document, written here as an image is encoded here.
                var written = job.Record.Write(page.Answer, name);
                written["pages"] = new JsonArray(0);
                return new Made(name, SyntheticDocuments.One(page, options), null, Json(written), Json(About(page, name, 0, job.Index, job.Variant, job.Record.Where)), page.Next);
            }

            byte[] bytes = jpeg ? JpegEncoder.Encode(page.Image, options.Quality, optimize: true) : encoder!.Encode(page.Image);
            return new Made(name, bytes, null, Json(job.Record.Write(page.Answer, name)), Json(About(page, name, null, job.Index, job.Variant, job.Record.Where)), page.Next);
        }

        // One page written: its image (or its page of a document) with its record and manifest line.
        void WriteOne(Job job, Made page)
        {
            if (documentFiles is not null)
            {
                var one = page.Page!;
                var (document, at) = documentFiles.Add(one, page.Name);
                var written = job.Record.Write(one.Answer, document);
                written["pages"] = new JsonArray(at);
                dataWriter.WriteLine(Json(written));
                manifestWriter.WriteLine(Json(About(one, document, at, job.Index, job.Variant, job.Record.Where)));
                pages++;
                return;
            }

            if (zip is not null)
            {
                using var entry = zip.CreateEntry(page.Name, CompressionLevel.NoCompression).Open();
                entry.Write(page.Bytes!);
            }
            else
            {
                File.WriteAllBytes(Path.Combine(folder, page.Name), page.Bytes!);
            }

            dataWriter.WriteLine(page.Record);
            manifestWriter.WriteLine(page.Manifest);
            pages++;
        }

        // The pages a text goes on over after its first: parted one after another, since each starts where the one before it
        // ended, drawn a few at once, and written in their order.
        void WriteOn(Job job, Sheet first)
        {
            var answer = SyntheticAnswer.Parse(job.Record.Answer, options.FullTextKey, job.Record.Where);
            for (Sheet? next = first; next is not null;)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var sheets = new List<Sheet>();
                while (next is not null && sheets.Count < Math.Max(1, workers * 2))
                {
                    var (page, left) = Part(next);
                    sheets.Add(page);
                    next = left;
                }

                var drawn = new Made[sheets.Count];
                try
                {
                    Parallel.For(0, drawn.Length, new ParallelOptions { MaxDegreeOfParallelism = workers, CancellationToken = cancellationToken }, k => drawn[k] = Finished(job, Draw(answer, options, sheets[k], null)));
                }
                catch (AggregateException e) when (e.InnerExceptions.Count > 0)
                {
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e.InnerExceptions[0]).Throw();
                }

                foreach (var page in drawn)
                {
                    WriteOne(job, page);
                }

                total = Math.Max(total, pages);
                progress?.Report(new SyntheticPagesProgress(pages, total, skipped, watch.Elapsed, skips.Count > 0 ? skips[^1] : null));
            }
        }

        // A chunk's pages written in order, each text's pages one after another; a record whose page could not be made left out
        // once, with why.
        void WriteInOrder(Job[] jobs, Made?[] made, string?[] failed)
        {
            for (int j = 0; j < jobs.Length; j++)
            {
                if (made[j] is not { } page)
                {
                    // A record whose page cannot be drawn is left out once, not once a variant.
                    if (jobs[j].Variant == 0 || flows)
                    {
                        skipped++;
                        firstSkip ??= failed[j];
                        if (skips.Count < 50)
                        {
                            skips.Add(failed[j]!);
                        }
                    }

                    continue;
                }

                made[j] = null;                                                // the page goes once it is written
                WriteOne(jobs[j], page);
                if (page.Next is { } next)
                {
                    WriteOn(jobs[j], next);
                }
            }

            dataWriter.Flush();
            manifestWriter.Flush();
            if (flows)
            {
                total = Math.Max(pages, (int)Math.Round(pages / Math.Max(1e-3, Math.Min(1, through))));
            }

            total = Math.Max(total, pages);
            progress?.Report(new SyntheticPagesProgress(pages, total, skipped, watch.Elapsed, skips.Count > 0 ? skips[^1] : null));
        }
    }

    // A page as it is written: its file's name, its bytes (or, for a document of several pages, the page itself), its record's and
    // its manifest's line, and what its text goes on with.
    private sealed record Made(string Name, byte[]? Bytes, SyntheticPage? Page, string Record, string Manifest, Sheet? Next);

    // One page to make: its record, and, where the text runs on over pages, the answer it is written as and its options as they
    // were settled with the text it holds.
    private readonly record struct Job(ISyntheticRecord Record, SyntheticAnswer? Answer, SyntheticPageOptions Settled, SyntheticLikeness.Drawing Likeness, int Index, int Variant);

    private static readonly JsonWriterOptions LineOptions = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    // How a page was made, as its manifest line says: its image (or document, and the page's index in it, from 0), its
    // record, seed, layout, look, shapes, the layout's choices and its size.
    private static JsonObject About(SyntheticPage page, string image, int? index, int record, int variant, string where)
    {
        var about = new JsonObject { ["image"] = image };
        if (index is { } at)
        {
            about["page_index"] = at;
        }

        about["record"] = record;
        about["variant"] = variant;
        about["where"] = where;
        about["seed"] = page.Seed;
        about["layout"] = page.Layout;
        about["profile"] = page.Profile;
        about["shapes"] = page.Shapes;
        about["scan"] = page.Scan;
        about["page"] = page.Description;
        about["width"] = page.Image.Width;
        about["height"] = page.Image.Height;
        about["channels"] = page.Image.Channels;
        if (page.TextPage > 1 || page.Next is not null)
        {
            about["text_page"] = page.TextPage;                                // of a text that runs over several
        }

        if (page.Drawings.Count > 0)
        {
            // What a detector would be asked for: a kind and a box [left, top, width, height], in the image's pixels; of text its lines too.
            about["drawn"] = new JsonArray([.. page.Drawings.Select(d =>
            {
                var one = new JsonObject { ["kind"] = d.Kind };
                if (d.Name is not null)
                {
                    one["name"] = d.Name;
                }

                one["box"] = Box(d.X, d.Y, d.Width, d.Height);
                if (d.Lines.Count > 0)
                {
                    one["lines"] = new JsonArray([.. d.Lines.Select(l => (JsonNode)Box(l.X, l.Y, l.Width, l.Height))]);
                }

                return (JsonNode)one;
            })]);
            static JsonNode Pixel(float at) => Math.Round(at, 1) + 0.0;
            static JsonArray Box(float x, float y, float width, float height) => new(Pixel(x), Pixel(y), Pixel(width), Pixel(height));
        }

        if (page.Unfollowed.Count > 0)
        {
            about["drawn_unknown"] = new JsonArray([.. page.Unfollowed.Select(n => (JsonNode)n)]);     // why there are no boxes: these steps moved things where nobody can say
        }

        if (page.Made.Count > 0)
        {
            about["made"] = new JsonArray([.. page.Made.Select(c => (JsonNode)$"U+{c:X4}")]);
        }

        if (page.Unmatched.Count > 0)
        {
            about["made_unmatched"] = new JsonArray([.. page.Unmatched.Select(c => (JsonNode)$"U+{c:X4}")]);
        }

        return about;
    }

    // An image as 8-bit planes (each value rounded to its level, as the image encoders and document writers round it), so
    // a page waiting to be written holds a byte a value; one that holds planes already is kept as it is.
    internal static ImageData EightBit(ImageData image)
    {
        if (image.TryGetPlanes(out _, out _))
        {
            return image;
        }

        int size = image.Height * image.Width;
        var pixels = image.Pixels;
        var planes = new byte[image.Channels][];
        for (int c = 0; c < planes.Length; c++)
        {
            var plane = planes[c] = new byte[size];
            var values = pixels.AsSpan(c * size, size);
            for (int i = 0; i < size; i++)
            {
                plane[i] = (byte)Math.Clamp((int)MathF.Round(values[i] * 255f), 0, 255);
            }
        }

        var levels = new float[256];
        for (int k = 0; k < 256; k++)
        {
            levels[k] = k / 255f;
        }

        return new ImageData(planes, image.Height, image.Width, levels);
    }

    internal static string Json(JsonNode node, bool indented = false, int indentSize = 2, char indentCharacter = ' ', string newLine = "\n")
    {
        using var buffer = new MemoryStream();
        using (var writer = new Utf8JsonWriter(buffer, LineOptions with { Indented = indented, IndentSize = indentSize, IndentCharacter = indentCharacter, NewLine = newLine }))
        {
            node.WriteTo(writer);
        }

        return Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
    }

    // A page's seed from the data set's, the record's and the variant's (SplitMix64; the same in every process).
    internal static int PageSeed(int seed, int record, int variant)
    {
        ulong z = ((ulong)(uint)seed << 32 | (uint)record) * 31 + (uint)variant + 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return (int)((z ^ (z >> 31)) & int.MaxValue);
    }

    private static SyntheticPage Draw(SyntheticAnswer answer, SyntheticPageOptions options, int record, int variant, string where, bool runsOn)
    {
        SyntheticLikeness.Drawing likeness = default;
        options = options.Like is { } like ? like.For(options, TextFlow.Whole(answer.PageText), PageSeed(options.Seed, record, variant), NumberOf(record * options.Variants + variant, options), out likeness) : options;
        var sheet = Set(answer, options, likeness, record, variant, where);
        var (page, next) = runsOn ? Part(sheet) : (sheet, null);
        return Draw(answer, options, page, next);
    }

    // One page with its options settled: a page composed like a measured one says what that holds, any other the answer's text.
    private static SyntheticPage Draw(SyntheticAnswer answer, SyntheticPageOptions options, SyntheticLikeness.Drawing likeness, int record, int variant, string where) =>
        Draw(answer, options, Set(answer, options, likeness, record, variant, where), null);

    // What a record's page holds and how it is drawn: every choice but its look's, made from its seed.
    private static Sheet Set(SyntheticAnswer answer, SyntheticPageOptions options, SyntheticLikeness.Drawing likeness, int record, int variant, string where)
    {
        int seed = PageSeed(options.Seed, record, variant);
        var random = new Random(seed);
        string layoutName = options.Layouts[random.Next(options.Layouts.Count)];
        string scanName = options.Scans[random.Next(options.Scans.Count)];
        bool grey = random.NextDouble() < options.Grey;
        int layoutSeed = random.Next(), scanSeed = random.Next();

        var parts = options.Parts;
        var context = new PagePartContext
        {
            Random = random, Fields = answer.Fields, Folder = parts.Folder,
            Date = options.DateFrom.AddDays(Math.Floor(random.NextDouble() * ((options.DateTo - options.DateFrom).TotalDays + 1))),
        };
        bool native = parts.Digits is not null && random.NextDouble() < parts.NativeDigits;
        IReadOnlyList<string> Block(IReadOnlyList<IReadOnlyList<string>> alternatives, string part)
        {
            // Every part draws the same numbers whether it is taken or not, so one part's chance does not move another's.
            double take = random.NextDouble();
            int pick = random.Next(Math.Max(1, alternatives.Count));
            return alternatives.Count == 0 || take >= parts.Chance(part) ? [] : Fill(alternatives[pick], context, native ? parts.Digits : null);
        }

        string? Line(IReadOnlyList<string> alternatives, string part) =>
            Block([.. alternatives.Select(a => (IReadOnlyList<string>)[a])], part) is [var line] ? line : null;

        var body = answer.PageText.Replace("\r", "", StringComparison.Ordinal).Split('\n').Select(l => l.Trim()).Where(l => l.Length > 0).ToArray();
        if (likeness.Page is { } composed)
        {
            body = [.. composed.Body];
        }
        else if (body.Length > 0 && options.Style.Options.TryGetValue("sections", out var split) && split.Equals("blank", StringComparison.OrdinalIgnoreCase))
        {
            body = Sections(answer.PageText);                           // empty lines kept, one between sections, only when asked
        }

        if (body.Length == 0)
        {
            throw new InvalidDataException($"{where}: the answer's page text is empty.");
        }

        // Handwriting habits vary the body as drawn, from a generator of their own (the page's other choices stay as they
        // were); with none, nothing is drawn and the page is as before.
        var source = body;
        if (options.Style.Habits is { } habits)
        {
            var habitRandom = new Random(PageSeed(seed, record, -1));
            var habitStyle = options.Style;
            double? Chance(string name) => habitStyle.HabitChances.TryGetValue(name, out double c) ? c : habitStyle.HabitChance;
            body = [.. body.Select(l => habits.Apply(l, habitRandom, Chance))];
        }

        var content = new PageContent
        {
            HeaderStart = Block(parts.HeaderStart, "headerStart"), HeaderCenter = Block(parts.HeaderCenter, "headerCenter"),
            HeaderEnd = Block(parts.HeaderEnd, "headerEnd"), Title = Line(parts.Titles, "title"), Subject = Line(parts.Subjects, "subject"),
            Body = body, BodyStyles = likeness.Page?.Styles ?? [], Signature = Block(parts.Signatures, "signature"), Footer = Block(parts.Footers, "footer"), Language = parts.Language,
        };

        var style = options.Style;
        var fonts = FontsFor(style, content.ReadingOrder(), where);
        // The shapes from a seed of their own, so the page's other draws stay as they were.
        string shapes = options.Shapes[new Random(PageSeed(seed, ShapesDraw, 0)).Next(options.Shapes.Count)];
        var pageOptions = new Dictionary<string, string>(style.Options, StringComparer.OrdinalIgnoreCase) { ["shapes"] = shapes };
        var pageStyle = style with
        {
            Fonts = fonts, Fallbacks = [.. style.Fallbacks, .. style.Fonts], Color = style.Color && !grey, Options = pageOptions, Vectors = style.Vectors || options.Documents,
        };
        return new Sheet(content, source, pageStyle, layoutName, layoutSeed, shapes, scanName, scanSeed, seed, random, likeness);
    }

    // The most of a page's height a text of so few characters needs, whatever it is set in: not worth finding out.
    private const int CertainlyOnePage = 400;

    // The number of a run's page: its place in its document, or in the run where each is a file of its own, from 1.
    private static int NumberOf(int page, SyntheticPageOptions options) => (options.Documents && options.PagesPerDocument > 1 ? page % options.PagesPerDocument : page) + 1;

    // Of a text that runs on, what its next page holds, and the rest; the first is all of it when it needs no more than a page.
    private static (Sheet Page, Sheet? Left) Part(Sheet sheet)
    {
        var (content, style) = (sheet.Content, sheet.Style);
        long characters = 0;
        for (int k = 0; k < content.Body.Count && characters <= CertainlyOnePage; k++)
        {
            characters += content.Body[k].Length;
        }

        if (characters <= CertainlyOnePage)
        {
            return (sheet, null);
        }

        // Which way the text reads is one answer for all of its pages, found once.
        content = content.RightToLeft is null ? content with { RightToLeft = TextLayout.IsRightToLeft(content.ReadingOrder()) } : content;

        // A text a little longer than a page makes that page taller; one that needs more goes on, on pages of the usual height.
        var layout = PageLayouts.Get(sheet.Layout);
        var (page, left) = layout.Split(content, style, sheet.LayoutSeed, content.Page > 1 ? style.Height : Math.Max(style.Height, style.MostHeight ?? style.Height * 3 / 2));
        if (left is not null && content.Page == 1)
        {
            (page, left) = layout.Split(content, style, sheet.LayoutSeed, style.Height);
        }

        if (left is null)
        {
            return (sheet with { Content = page }, null);
        }

        int own = PageSeed(sheet.Seed, left.Page, ScanDraw);
        return (sheet with { Content = page }, sheet with { Content = left, ScanSeed = own, Random = new Random(own) });
    }

    // A page drawn, and what its text goes on with.
    private static SyntheticPage Draw(SyntheticAnswer answer, SyntheticPageOptions options, Sheet sheet, Sheet? next)
    {
        var (content, source, style, layoutName, layoutSeed, shapes, scanName, scanSeed, seed, random, likeness) = sheet;
        var layout = PageLayouts.Get(layoutName);
        var rendered = layout.Render(content, style, layoutSeed);
        if (options.Documents && rendered.Vectors is null)
        {
            throw new NotSupportedException($"The page layout '{layoutName}' keeps no vectors of its pages (RenderedPage.Vectors when PageStyle.Vectors asks): "
                                            + $"documents need a layout that does, as the library's {string.Join(", ", PageLayouts.Names.Where(n => PageLayouts.Origin(n) == Overrides.Library).Order(StringComparer.Ordinal))} do.");
        }

        var drawn = rendered.Image;
        var shown = (X: 0, Y: 0, drawn.Width, drawn.Height);
        string description = rendered.Description;
        // Cut to the drawn parts (PageStyle.Crop), before the scan so its look lands on the cut page. Drawn last and only
        // when asked, so every other choice, and a page that is not cut, stays as it was.
        if (style.Crop > 0f && random.NextDouble() < style.Crop && Bounds(rendered, style.CropPadding, random) is { } box)
        {
            drawn = Cut(drawn, box);
            shown = box;
            description += string.Create(CultureInfo.InvariantCulture, $", cut to {box.Width} x {box.Height}");
        }

        // A vector document's page is the page as drawn: no look is put on it.
        bool look = options.Output != SyntheticPageOutput.VectorDocuments;
        var steps = look ? Profile(scanName)?.Sample(scanSeed) ?? ImageTransformPipeline.Empty : ImageTransformPipeline.Empty;
        var unfollowed = steps.IsEmpty ? [] : steps.Unfollowed;
        var parts = unfollowed.Count > 0 ? [] : PartsOf(rendered);
        var points = Points(parts, shown);
        var image = steps.IsEmpty ? drawn : points.Length == 0 ? steps.Apply(drawn) : steps.Apply(drawn, points);
        string label = options.Style.Label == PageLabel.Source ? Unvaried(rendered.Text, [.. content.Body], source) : rendered.Text;
        return new SyntheticPage(image, label, answer.With(label), seed, layoutName, steps.ToString(), description, look ? scanName : "none")
        {
            Drawings = Boxed(parts, points, image), Unfollowed = unfollowed, TextPage = content.Page, Next = next, Shapes = shapes, Vectors = options.Documents ? rendered.Vectors : null, Drawn = shown, Dpi = likeness.Dpi, Likeness = likeness, Made = rendered.Made, Unmatched = rendered.Unmatched, Refused = rendered.Refused,
        };
    }

    // The page number a page's look is hashed with (PageSeed) where a text runs on, apart from every variant's.
    private const int ScanDraw = unchecked((int)0x7F4A_7C15);

    // What is on a page, in the order its layout tells it; a block whose layout does not say what is in it is one part, its box its ink.
    private static List<PagePart> PartsOf(RenderedPage page)
    {
        var parts = new List<PagePart>();
        foreach (var block in page.Blocks)
        {
            if (block.Parts.Count > 0)
            {
                parts.AddRange(block.Parts);
            }
            else if (block.Width > 0 && block.Height > 0)
            {
                parts.Add(new PagePart(block.Name ?? block.Kind, [new PartInk(new DocumentBox(block.X, block.Y, block.Width, block.Height))]) { IsText = block.Text.Length > 0 });
            }
        }

        return parts;
    }

    // The points round every part's ink, one after another, on the part of the page shown.
    private static (float X, float Y)[] Points(List<PagePart> parts, (int X, int Y, int Width, int Height) shown)
    {
        var points = new (float X, float Y)[parts.Sum(p => p.Ink.Sum(i => i.Points.Length / 2))];
        int next = 0;
        foreach (var ink in parts.SelectMany(p => p.Ink))
        {
            var own = ink.Points.Span;
            for (int i = 0; i < own.Length; i += 2)
            {
                points[next++] = (own[i] - shown.X, own[i + 1] - shown.Y);
            }
        }

        return points;
    }

    // The boxes around the points of each part, a text's line by line, inside the page's image; what is not on it is left out.
    private static List<SyntheticDrawing> Boxed(List<PagePart> parts, (float X, float Y)[] points, ImageData image)
    {
        var boxes = new List<SyntheticDrawing>(parts.Count);
        int next = 0;
        foreach (var part in parts)
        {
            var lines = new List<DocumentBox>(part.Ink.Count);
            foreach (var ink in part.Ink)
            {
                int count = ink.Points.Length / 2;
                if (PartInk.Inside(points.AsSpan(next, count), image.Width, image.Height) is { } box)
                {
                    lines.Add(box);
                }

                next += count;
            }

            if (lines.Count > 0)
            {
                float left = lines.Min(l => l.X), top = lines.Min(l => l.Y);
                boxes.Add(new SyntheticDrawing(part.IsText ? part.Kind : Counted(part.Kind), left, top, lines.Max(l => l.Right) - left, lines.Max(l => l.Bottom) - top) { Lines = part.IsText ? lines : [], Name = part.Name });
            }
        }

        return boxes;

        // "table-2" is a table, the second of the page's.
        static string Counted(string name) => name.LastIndexOf('-') is > 0 and var at && at + 1 < name.Length && name.Skip(at + 1).All(char.IsAsciiDigit) ? name[..at] : name;
    }

    // The drawn text with each body line habits changed back to its source (the drawn text keeps paragraphs whole, in order).
    private static string Unvaried(string drawn, string[] body, string[] source)
    {
        if (ReferenceEquals(body, source))
        {
            return drawn;
        }

        var lines = drawn.Split('\n');
        for (int i = 0, next = 0; i < lines.Length; i++)
        {
            for (int j = next; j < body.Length; j++)
            {
                if (lines[i] == body[j])
                {
                    lines[i] = source[j];
                    next = j + 1;
                    break;
                }
            }
        }

        return string.Join('\n', lines);
    }

    // The record number a page's shape draw is hashed with (PageSeed), apart from every real record's.
    private const int ShapesDraw = unchecked((int)0x9E37_5A9E);

    // The text's lines with one empty line where a run of empty lines split it (none at its ends).
    private static string[] Sections(string text)
    {
        var lines = new List<string>();
        foreach (string raw in text.Replace("\r", "", StringComparison.Ordinal).Split('\n'))
        {
            string line = raw.Trim();
            if (line.Length > 0 || (lines.Count > 0 && lines[^1].Length > 0))
            {
                lines.Add(line);
            }
        }

        while (lines.Count > 0 && lines[^1].Length == 0)
        {
            lines.RemoveAt(lines.Count - 1);
        }

        return [.. lines];
    }

    // The box around a page's drawn parts (a mark behind them is none of them) with padding drawn from its range, within the page; null when nothing was drawn.
    private static (int X, int Y, int Width, int Height)? Bounds(RenderedPage page, (float Min, float Max) padding, Random random)
    {
        float left = float.MaxValue, top = float.MaxValue, right = float.MinValue, bottom = float.MinValue;
        foreach (var block in page.Blocks)
        {
            if (block.Width > 0 && block.Height > 0 && block.Kind != "mark")
            {
                (left, top) = (Math.Min(left, block.X), Math.Min(top, block.Y));
                (right, bottom) = (Math.Max(right, block.X + block.Width), Math.Max(bottom, block.Y + block.Height));
            }

            if (block.Place is { Width: > 0, Height: > 0 } place)
            {
                (left, top) = (Math.Min(left, place.X), Math.Min(top, place.Y));
                (right, bottom) = (Math.Max(right, place.Right), Math.Max(bottom, place.Bottom));
            }
        }

        if (left > right)
        {
            return null;
        }

        // A part's place spans its column (a short line's is as wide as the page's text), so the box is narrowed to the
        // ink inside it: the pixels that differ from the paper in a channel, rows read in order.
        var image = page.Image;
        int bx0 = Math.Clamp((int)MathF.Floor(left), 0, image.Width - 1), by0 = Math.Clamp((int)MathF.Floor(top), 0, image.Height - 1);
        int bx1 = Math.Clamp((int)MathF.Ceiling(right), bx0 + 1, image.Width), by1 = Math.Clamp((int)MathF.Ceiling(bottom), by0 + 1, image.Height);
        var pixels = image.Pixels;
        int plane = image.Height * image.Width, paper = PaperAt(image);
        int inkLeft = int.MaxValue, inkTop = int.MaxValue, inkRight = -1, inkBottom = -1;
        for (int y = by0; y < by1; y++)
        {
            for (int x = bx0; x < bx1; x++)
            {
                bool ink = false;
                for (int c = 0; c < image.Channels && !ink; c++)
                {
                    ink = MathF.Abs(pixels[c * plane + y * image.Width + x] - pixels[c * plane + paper]) > InkContrast;
                }

                if (ink)
                {
                    (inkLeft, inkRight) = (Math.Min(inkLeft, x), Math.Max(inkRight, x));
                    (inkTop, inkBottom) = (Math.Min(inkTop, y), y);
                }
            }
        }

        if (inkRight >= 0)
        {
            (bx0, by0, bx1, by1) = (inkLeft, inkTop, inkRight + 1, inkBottom + 1);
        }

        int pad = (int)MathF.Round(padding.Min + (float)random.NextDouble() * (padding.Max - padding.Min));
        int x0 = Math.Max(0, bx0 - pad), y0 = Math.Max(0, by0 - pad);
        int x1 = Math.Min(image.Width, bx1 + pad), y1 = Math.Min(image.Height, by1 + pad);
        return (x0, y0, x1 - x0, y1 - y0);
    }

    // A pixel of the page's paper: the corner most of the four are like, the first of equal ones; a picture may run out from
    // the others.
    private static int PaperAt(ImageData image)
    {
        int plane = image.Height * image.Width, best = 0, most = -1;
        ReadOnlySpan<int> corners = [0, image.Width - 1, plane - image.Width, plane - 1];
        foreach (int corner in corners)
        {
            int like = 0;
            foreach (int other in corners)
            {
                bool same = true;
                for (int c = 0; c < image.Channels && same; c++)
                {
                    same = MathF.Abs(image.Pixels[c * plane + corner] - image.Pixels[c * plane + other]) <= InkContrast;
                }

                like += same ? 1 : 0;
            }

            if (like > most)
            {
                (best, most) = (corner, like);
            }
        }

        return best;
    }

    // How far a pixel's value is from the paper's for a cut page to count it as ink (values in [0, 1]).
    private const float InkContrast = 0.1f;

    // The pixels of `box`, each channel's rows copied in memory order.
    private static ImageData Cut(ImageData image, (int X, int Y, int Width, int Height) box)
    {
        var source = image.Pixels;
        var pixels = new float[image.Channels * box.Height * box.Width];
        for (int c = 0; c < image.Channels; c++)
        {
            for (int row = 0; row < box.Height; row++)
            {
                Array.Copy(source, ((long)c * image.Height + box.Y + row) * image.Width + box.X, pixels, ((long)c * box.Height + row) * box.Width, box.Width);
            }
        }

        return new ImageData(pixels, image.Channels, box.Height, box.Width);
    }

    private static IReadOnlyList<string> Fill(IReadOnlyList<string> lines, PagePartContext context, string? digits)
    {
        var filled = new List<string>(lines.Count);
        foreach (string line in lines)
        {
            if (PagePartTemplate.Fill(line, context) is { Length: > 0 } text)
            {
                filled.Add(digits is null ? text : NativeDigits(text, digits));
            }
        }

        return filled;
    }

    private static string NativeDigits(string text, string digits)
    {
        var runes = digits.EnumerateRunes().Select(r => r.ToString()).ToArray();
        var sb = new StringBuilder(text.Length);
        foreach (char ch in text)
        {
            sb.Append(ch is >= '0' and <= '9' ? runes[ch - '0'] : ch.ToString());
        }

        return sb.ToString();
    }

    // The fonts that have every character the page draws (but those no font has, made as it is drawn); else those that, with
    // the other fonts behind them, do.
    private static IReadOnlyList<IFontFace> FontsFor(PageStyle style, string text, string where)
    {
        var fonts = style.Fonts;
        var needed = new HashSet<int>();
        foreach (var rune in text.EnumerateRunes())
        {
            var category = Rune.GetUnicodeCategory(rune);
            if (!Rune.IsWhiteSpace(rune) && !Rune.IsControl(rune) && category is not (UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark
                or UnicodeCategory.EnclosingMark or UnicodeCategory.Format))
            {
                needed.Add(rune.Value);
            }
        }

        var whole = fonts.Where(f => needed.All(cp => f.Glyph(cp) != 0)).ToList();
        if (whole.Count > 0)
        {
            return whole;
        }

        int missing = needed.FirstOrDefault(cp => fonts.All(f => f.Glyph(cp) == 0), -1);
        if (missing < 0)
        {
            return fonts;
        }

        var given = FontCompleters.ForText([.. fonts, .. style.Fallbacks], text, style.FontCompleter, style.FontCompletion);
        missing = needed.FirstOrDefault(given.Left.Contains, -1);
        if (missing >= 0)
        {
            throw new InvalidDataException($"{where}: no font has U+{missing:X4} ({char.ConvertFromUtf32(missing)}); add a font that has it.{(given.Refused.Count > 0 ? " " + string.Join(" ", given.Refused) : "")}");
        }

        whole = [.. fonts.Where(f => needed.All(cp => f.Glyph(cp) != 0 || given.Made.Contains(cp)))];
        return whole.Count > 0 ? whole : fonts;
    }
}

// An answer: JSON (in a code fence or not) whose page text is one of its keys, or plain text.
internal sealed class SyntheticAnswer
{
    private string _fenceOpen = "", _fenceClose = "";
    private JsonObject? _json;
    private string? _key;
    private bool _indented;
    private int _indentSize = 2;
    private char _indentCharacter = ' ';
    private string _newLine = "\n";              // the answer's own, never the machine's (rule 70)
    private string _comma = ",", _colon = ":";

    public string PageText { get; private set; } = "";

    public IReadOnlyDictionary<string, string> Fields { get; private set; } = new Dictionary<string, string>();

    public static SyntheticAnswer Parse(string answer, string? fullTextKey, string where)
    {
        var parsed = new SyntheticAnswer();
        string body = answer.Trim();
        if (body.StartsWith("```", StringComparison.Ordinal))
        {
            int newline = body.IndexOf('\n');
            int close = body.LastIndexOf("```", StringComparison.Ordinal);
            if (newline > 0 && close > newline)
            {
                parsed._fenceOpen = body[..(newline + 1)];
                parsed._fenceClose = "\n```";
                body = body[(newline + 1)..close].Trim();
            }
        }

        JsonObject? json = null;
        if (body.StartsWith('{'))
        {
            try
            {
                json = JsonNode.Parse(body) as JsonObject;
            }
            catch (JsonException)
            {
                json = null;
            }
        }

        if (json is null)
        {
            if (fullTextKey is not null)
            {
                throw new InvalidDataException($"{where}: the answer is not JSON, so it has no '{fullTextKey}'.");
            }

            parsed._fenceOpen = parsed._fenceClose = "";
            parsed.PageText = answer;
            return parsed;
        }

        var texts = json.Where(p => p.Value is JsonValue v && v.GetValueKind() == JsonValueKind.String).Select(p => (p.Key, Text: p.Value!.GetValue<string>())).ToList();
        string? key = fullTextKey ?? texts.FirstOrDefault(t => t.Key.StartsWith("full_text", StringComparison.OrdinalIgnoreCase)).Key
            ?? texts.OrderByDescending(t => t.Text.Length).FirstOrDefault().Key;
        if (key is null || json[key] is not JsonValue value || value.GetValueKind() != JsonValueKind.String)
        {
            throw new InvalidDataException($"{where}: the answer has no text under '{key ?? fullTextKey ?? "full_text"}' (its keys: {string.Join(", ", json.Select(p => p.Key))}).");
        }

        parsed._json = json;
        parsed._key = key;
        parsed.Layout(body);
        parsed.PageText = value.GetValue<string>();
        parsed.Fields = json.Where(p => p.Value is JsonValue v && v.GetValueKind() is JsonValueKind.String or JsonValueKind.Number)
            .ToDictionary(p => p.Key, p => p.Value is JsonValue v && v.GetValueKind() == JsonValueKind.String ? v.GetValue<string>() : p.Value!.ToJsonString(), StringComparer.Ordinal);
        return parsed;
    }

    // How the JSON was laid out: indented (its indent's size and character), or on one line with or without a space
    // after its commas and colons (Python's json.dumps writes ", " and ": "), found outside its strings.
    private void Layout(string json)
    {
        int newline = json.IndexOf('\n');
        _indented = newline >= 0;
        if (_indented)
        {
            _newLine = newline > 0 && json[newline - 1] == '\r' ? "\r\n" : "\n";
            int at = newline + 1, size = 0;
            while (at + size < json.Length && json[at + size] is ' ' or '\t')
            {
                size++;
            }

            if (size > 0)
            {
                _indentSize = Math.Min(size, 127);
                _indentCharacter = json[at];
            }

            return;
        }

        bool inString = false, comma = false, colon = false;
        for (int i = 0; i < json.Length - 1 && !(comma && colon); i++)
        {
            char c = json[i];
            if (inString)
            {
                if (c == '\\')
                {
                    i++;
                }
                else if (c == '"')
                {
                    inString = false;
                }

                continue;
            }

            if (c == '"')
            {
                inString = true;
            }
            else if (c == ',' && !comma)
            {
                comma = true;
                _comma = json[i + 1] == ' ' ? ", " : ",";
            }
            else if (c == ':' && !colon)
            {
                colon = true;
                _colon = json[i + 1] == ' ' ? ": " : ":";
            }
        }
    }

    // The answer with its page text replaced, written as it was (fence, layout, key order).
    public string With(string pageText)
    {
        if (_json is null)
        {
            return pageText;
        }

        var copy = (JsonObject)_json.DeepClone();
        copy[_key!] = pageText;
        string json;
        if (_indented)
        {
            json = SyntheticPages.Json(copy, indented: true, _indentSize, _indentCharacter, _newLine);
        }
        else
        {
            var sb = new StringBuilder();
            OneLine(sb, copy);
            json = sb.ToString();
        }

        return _fenceOpen + json + _fenceClose;
    }

    private void OneLine(StringBuilder sb, JsonNode? node)
    {
        switch (node)
        {
            case JsonObject o:
                sb.Append('{');
                bool first = true;
                foreach (var (key, value) in o)
                {
                    sb.Append(first ? "" : _comma).Append(SyntheticPages.Json(JsonValue.Create(key))).Append(_colon);
                    OneLine(sb, value);
                    first = false;
                }

                sb.Append('}');
                break;
            case JsonArray a:
                sb.Append('[');
                for (int i = 0; i < a.Count; i++)
                {
                    sb.Append(i == 0 ? "" : _comma);
                    OneLine(sb, a[i]);
                }

                sb.Append(']');
                break;
            case null:
                sb.Append("null");
                break;
            default:
                sb.Append(SyntheticPages.Json(node));
                break;
        }
    }
}

// A page part's text with {NAME} and {NAME:ARGUMENT} slots ("{{" and "}}" for braces).
internal static class PagePartTemplate
{
    public static IEnumerable<(string Name, string? Argument)> Slots(string text, string where)
    {
        foreach (var (_, name, argument, _) in Pieces(text, where))
        {
            if (name is not null)
            {
                yield return (name, argument);
            }
        }
    }

    // The text with its slots filled; null when a slot has nothing (the line is left out).
    public static string? Fill(string text, PagePartContext context)
    {
        var sb = new StringBuilder(text.Length + 16);
        foreach (var (literal, name, argument, _) in Pieces(text, "a page part"))
        {
            if (name is null)
            {
                sb.Append(literal);
                continue;
            }

            if (PagePartFillers.Get(name).Fill(argument, context) is not { } value)
            {
                return null;
            }

            sb.Append(value);
        }

        return sb.ToString().Trim();
    }

    private static List<(string Literal, string? Name, string? Argument, int At)> Pieces(string text, string where)
    {
        var pieces = new List<(string, string?, string?, int)>();
        var literal = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if ((c == '{' || c == '}') && i + 1 < text.Length && text[i + 1] == c)
            {
                literal.Append(c);
                i++;
                continue;
            }

            if (c == '}')
            {
                throw new InvalidDataException($"{where}: a '}}' with no '{{' in \"{text}\" (write }}}} for a brace).");
            }

            if (c != '{')
            {
                literal.Append(c);
                continue;
            }

            int close = text.IndexOf('}', i + 1);
            if (close < 0)
            {
                throw new InvalidDataException($"{where}: a '{{' with no '}}' in \"{text}\" (write {{{{ for a brace).");
            }

            if (literal.Length > 0)
            {
                pieces.Add((literal.ToString(), null, null, i));
                literal.Clear();
            }

            string slot = text[(i + 1)..close];
            int colon = slot.IndexOf(':');
            pieces.Add(("", (colon < 0 ? slot : slot[..colon]).Trim(), colon < 0 ? null : slot[(colon + 1)..], i));
            i = close;
        }

        if (literal.Length > 0)
        {
            pieces.Add((literal.ToString(), null, null, text.Length));
        }

        return pieces;
    }
}

// The built-in slots of page parts.
internal static class LibraryPagePartFillers
{
    public static IPagePartFiller[] All =>
    [
        new Filler("digits", "{digits:N}: N random digits (6 unless given; the first not 0)", (a, c) =>
        {
            int n = a is null ? 6 : int.TryParse(a, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v is >= 1 and <= 40 ? v
                : throw new ArgumentException($"{{digits:N}} takes N from 1 to 40, not '{a}'.");
            var sb = new StringBuilder(n);
            sb.Append((char)('1' + c.Random.Next(9)));
            for (int i = 1; i < n; i++)
            {
                sb.Append((char)('0' + c.Random.Next(10)));
            }

            return sb.ToString();
        }),
        new Filler("number", "{number:MIN-MAX}: a whole number from MIN to MAX", (a, c) =>
        {
            int dash = a?.IndexOf('-', 1) ?? -1;
            if (dash < 0 || !long.TryParse(a![..dash], NumberStyles.Integer, CultureInfo.InvariantCulture, out long min)
                || !long.TryParse(a[(dash + 1)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out long max) || min > max)
            {
                throw new ArgumentException($"{{number:MIN-MAX}} takes two whole numbers, the first not above the second, not '{a}'.");
            }

            return c.Random.NextInt64(min, max + 1).ToString(CultureInfo.InvariantCulture);
        }),
        new Filler("pick", "{pick:a|b|c}: one of the choices", (a, c) =>
        {
            var choices = (a ?? "").Split('|');
            return a is null or "" ? throw new ArgumentException("{pick:a|b|c} needs choices.") : choices[c.Random.Next(choices.Length)];
        }),
        new Filler("field", "{field:KEY}: the record answer's field KEY (the line is left out when it has none)", (a, c) =>
            a is null or "" ? throw new ArgumentException("{field:KEY} needs a key.") : c.Fields.TryGetValue(a, out var v) && v.Length > 0 ? v : null),
        new Filler("line", "{line:FILE}: a random line of a UTF-8 text file (relative to the parts file)", (a, c) =>
        {
            if (a is null or "")
            {
                throw new ArgumentException("{line:FILE} needs a file.");
            }

            var lines = Lines.GetOrAdd(Path.GetFullPath(Path.Combine(c.Folder ?? ".", a)), path => File.Exists(path)
                ? [.. PackedFiles.ReadLines(path).Select(l => l.Trim()).Where(l => l.Length > 0)]
                : throw new FileNotFoundException($"{{line:{a}}}: {path} is not there.", path));
            return lines.Length == 0 ? null : lines[c.Random.Next(lines.Length)];
        }),
        new Filler("date", "{date:FORMAT}: the page's date, Gregorian (FORMAT of yyyy, yy, MM, M, dd, d and others as written; yyyy/MM/dd unless given)", (a, c) =>
            Format(a, c.Date.Year, c.Date.Month, c.Date.Day)),
        new Filler("hijri", "{hijri:FORMAT}: the page's date in the Umm al-Qura calendar (FORMAT as date's)", (a, c) =>
        {
            var calendar = new UmAlQuraCalendar();
            var date = c.Date < calendar.MinSupportedDateTime ? calendar.MinSupportedDateTime : c.Date > calendar.MaxSupportedDateTime ? calendar.MaxSupportedDateTime : c.Date;
            return Format(a, calendar.GetYear(date), calendar.GetMonth(date), calendar.GetDayOfMonth(date));
        }),
    ];

    private static readonly ConcurrentDictionary<string, string[]> Lines = new(StringComparer.Ordinal);

    // yyyy, yy, MM, M, dd and d replaced; everything else as written.
    private static string Format(string? format, int year, int month, int day)
    {
        format = string.IsNullOrEmpty(format) ? "yyyy/MM/dd" : format;
        var sb = new StringBuilder();
        for (int i = 0; i < format.Length;)
        {
            int run = 1;
            while (i + run < format.Length && format[i + run] == format[i])
            {
                run++;
            }

            string piece = format.Substring(i, run);
            sb.Append(piece switch
            {
                "yyyy" => year.ToString("D4", CultureInfo.InvariantCulture),
                "yy" => (year % 100).ToString("D2", CultureInfo.InvariantCulture),
                "MM" => month.ToString("D2", CultureInfo.InvariantCulture),
                "M" => month.ToString(CultureInfo.InvariantCulture),
                "dd" => day.ToString("D2", CultureInfo.InvariantCulture),
                "d" => day.ToString(CultureInfo.InvariantCulture),
                _ => piece,
            });
            i += run;
        }

        return sb.ToString();
    }

    private sealed class Filler(string name, string summary, Func<string?, PagePartContext, string?> fill) : IPagePartFiller
    {
        public string Name => name;

        public string Summary => summary;

        public string? Fill(string? argument, PagePartContext context) => fill(argument, context);
    }
}

// ShareGPT records: the last "gpt" turn is the answer.
internal sealed class ShareGptSyntheticRecords : ISyntheticRecordFormat
{
    public string Name => "sharegpt";

    public string Summary => "LlamaFactory's {\"conversations\": [{\"from\", \"value\"}], \"images\"} (JSON Lines or an array); the last gpt turn is the answer";

    public bool Recognizes(string path) => SyntheticRecordFiles.First(path) is { } first && first["conversations"] is JsonArray;

    public IEnumerable<ISyntheticRecord> Read(string path, string prompt, string? answerKey)
    {
        foreach (var (record, where) in TuningRecords.Read(path))
        {
            var turns = record["conversations"] as JsonArray ?? throw new InvalidDataException($"{where}: a ShareGPT record needs \"conversations\".");
            int last = SyntheticRecordFiles.LastIndex(turns, t => (string?)t?["from"] is "gpt" or "assistant");
            if (last < 0 || turns[last]!["value"] is not JsonValue v || v.GetValueKind() != JsonValueKind.String)
            {
                throw new InvalidDataException($"{where}: the record has no gpt turn with text to draw.");
            }

            yield return new SyntheticRecord
            {
                Answer = v.GetValue<string>(), Where = where,
                Writer = (answer, image) =>
                {
                    var copy = (JsonObject)record.DeepClone();
                    var copyTurns = (JsonArray)copy["conversations"]!;
                    copyTurns[last]!["value"] = answer;
                    SyntheticRecordFiles.OneImage(copyTurns, "from", "human", "value");
                    copy["images"] = new JsonArray(image);
                    return copy;
                },
            };
        }
    }
}

// Chat messages records: the last assistant message is the answer.
internal sealed class MessagesSyntheticRecords : ISyntheticRecordFormat
{
    public string Name => "messages";

    public string Summary => "{\"messages\": [{\"role\", \"content\"}], \"images\"} (JSON Lines or an array); the last assistant message is the answer";

    public bool Recognizes(string path) => SyntheticRecordFiles.First(path) is { } first && first["messages"] is JsonArray;

    public IEnumerable<ISyntheticRecord> Read(string path, string prompt, string? answerKey)
    {
        foreach (var (record, where) in TuningRecords.Read(path))
        {
            var messages = record["messages"] as JsonArray ?? throw new InvalidDataException($"{where}: a messages record needs \"messages\".");
            int last = SyntheticRecordFiles.LastIndex(messages, m => (string?)m?["role"] == "assistant");
            string? answer = last < 0 ? null : messages[last]!["content"] switch
            {
                JsonValue v when v.GetValueKind() == JsonValueKind.String => v.GetValue<string>(),
                JsonArray parts => string.Concat(parts.Where(p => (string?)p?["type"] == "text").Select(p => (string?)p!["text"])),
                _ => null,
            };
            if (answer is null)
            {
                throw new InvalidDataException($"{where}: the record has no assistant message with text to draw.");
            }

            yield return new SyntheticRecord
            {
                Answer = answer, Where = where,
                Writer = (text, image) =>
                {
                    var copy = (JsonObject)record.DeepClone();
                    var copyMessages = (JsonArray)copy["messages"]!;
                    copyMessages[last]!["content"] = text;

                    // Image parts and <image> markers out, then one bare image part (or marker) in the first user message.
                    foreach (var message in copyMessages)
                    {
                        if (message?["content"] is JsonArray parts)
                        {
                            for (int i = parts.Count - 1; i >= 0; i--)
                            {
                                if ((string?)parts[i]?["type"] is "image" or "image_url")
                                {
                                    parts.RemoveAt(i);
                                }
                            }
                        }
                    }

                    SyntheticRecordFiles.OneImage(copyMessages, "role", "user", "content");
                    copy["images"] = new JsonArray(image);
                    return copy;
                },
            };
        }
    }
}

// Plain text: a .txt of documents between lines of "---", or a folder of .txt files; written as ShareGPT.
internal sealed class TextSyntheticRecords : ISyntheticRecordFormat
{
    public string Name => "text";

    public bool Flows => true;

    public string Summary => "plain text: a .txt file of documents separated by lines of ---, or a folder of .txt files (one document each); written as ShareGPT with the prompt";

    public bool Recognizes(string path) =>
        Directory.Exists(path) ? Directory.EnumerateFiles(path, "*.txt").Any() : File.Exists(path) && Path.GetExtension(path).Equals(".txt", StringComparison.OrdinalIgnoreCase);

    public IEnumerable<ISyntheticRecord> Read(string path, string prompt, string? answerKey)
    {
        IEnumerable<(string Text, string Where)> documents = Directory.Exists(path)
            ? Directory.EnumerateFiles(path, "*.txt").Order(StringComparer.Ordinal).Select(f => (File.ReadAllText(f, Encoding.UTF8), Path.GetFileName(f)))
            : Split(path);
        foreach (var (text, where) in documents)
        {
            string trimmed = text.Trim();
            if (trimmed.Length == 0)
            {
                continue;
            }

            string answer = answerKey is null ? trimmed : SyntheticPages.Json(new JsonObject { [answerKey] = trimmed });
            yield return new SyntheticRecord
            {
                Answer = answer, Where = where,
                Writer = (written, image) => new JsonObject
                {
                    ["conversations"] = new JsonArray(
                        new JsonObject { ["from"] = "human", ["value"] = "<image>" + prompt },
                        new JsonObject { ["from"] = "gpt", ["value"] = written }),
                    ["images"] = new JsonArray(image),
                },
            };
        }
    }

    private static IEnumerable<(string, string)> Split(string path)
    {
        var current = new StringBuilder();
        int document = 1, line = 0, start = 1;
        foreach (string text in PackedFiles.ReadLines(path))
        {
            line++;
            if (text.Trim() == "---")
            {
                yield return (current.ToString(), $"{Path.GetFileName(path)} document {document++} (line {start})");
                current.Clear();
                start = line + 1;
                continue;
            }

            current.Append(text).Append('\n');
        }

        yield return (current.ToString(), $"{Path.GetFileName(path)} document {document} (line {start})");
    }
}

internal static class SyntheticRecordFiles
{
    // The file's first record, or null when it is not a JSON records file.
    public static JsonObject? First(string path)
    {
        if (!File.Exists(path) || Path.GetExtension(path).ToLowerInvariant() is not (".json" or ".jsonl"))
        {
            return null;
        }

        try
        {
            return TuningRecords.Read(path).Select(r => r.Record).FirstOrDefault();
        }
        catch (Exception e) when (e is InvalidDataException or JsonException or IOException)
        {
            return null;
        }
    }

    public static int LastIndex(JsonArray items, Func<JsonNode?, bool> match)
    {
        for (int i = items.Count - 1; i >= 0; i--)
        {
            if (match(items[i]))
            {
                return i;
            }
        }

        return -1;
    }

    // Every "<image>" marker out of the turns' texts, then one at the start of the first turn of `role`.
    public static void OneImage(JsonArray turns, string roleKey, string role, string textKey)
    {
        const string Marker = "<image>";
        int first = -1;
        for (int i = 0; i < turns.Count; i++)
        {
            if (turns[i] is not JsonObject turn)
            {
                continue;
            }

            if (first < 0 && (string?)turn[roleKey] == role)
            {
                first = i;
            }

            if (turn[textKey] is JsonValue v && v.GetValueKind() == JsonValueKind.String)
            {
                turn[textKey] = v.GetValue<string>().Replace(Marker, "", StringComparison.Ordinal);
            }
            else if (turn[textKey] is JsonArray parts)
            {
                foreach (var part in parts)
                {
                    if (part?["text"] is JsonValue t && t.GetValueKind() == JsonValueKind.String)
                    {
                        part["text"] = t.GetValue<string>().Replace(Marker, "", StringComparison.Ordinal);
                    }
                }
            }
        }

        if (first < 0)
        {
            turns.Insert(0, new JsonObject { [roleKey] = role, [textKey] = Marker });
            return;
        }

        var target = (JsonObject)turns[first]!;
        if (target[textKey] is JsonArray content)
        {
            content.Insert(0, new JsonObject { ["type"] = "image" });
        }
        else
        {
            target[textKey] = Marker + ((string?)target[textKey] ?? "");
        }
    }
}
