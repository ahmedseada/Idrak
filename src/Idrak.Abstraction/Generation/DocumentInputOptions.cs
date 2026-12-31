// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Generation;

/// <summary>What happens when a document is larger than a limit of <see cref="DocumentInputOptions"/> allows.</summary>
public enum DocumentOverLimit : byte
{
    /// <summary>The document is refused (<see cref="DocumentInputException"/>), saying how many of its pages fit: no answer is made from a part of it unasked.</summary>
    Refuse,

    /// <summary>The pages within the limits are given and the others left out, each said in the report.</summary>
    LeaveOut,
}

/// <summary>
/// How a document becomes a model's input (<see cref="DocumentInput"/>): which pages, as text, pictures or both, how the
/// pictures are drawn, what bounds it, and when a page's text is trusted. Every value has a variable for its default and a
/// key in <see cref="DocumentInputSettings"/>, the one table the command options, the server's request bodies and the
/// apps' settings read.
/// </summary>
/// <example><code>
/// var options = new DocumentInputOptions { Pages = "1-3,7", Draw = new DocumentDrawOptions { Dpi = 200 } };
/// using var input = DocumentInput.Open("report.pdf", options);
/// foreach (var page in input.Read()) { … }                          // one page at a time, drawn when it is reached
/// </code></example>
public sealed record DocumentInputOptions
{
    /// <summary>The variable of <see cref="Mode"/>: "IDRAK_DOCUMENT_INPUT".</summary>
    public const string ModeVariable = "IDRAK_DOCUMENT_INPUT";

    /// <summary>The variable of <see cref="MaxPages"/>: "IDRAK_DOCUMENT_INPUT_MAX_PAGES".</summary>
    public const string MaxPagesVariable = "IDRAK_DOCUMENT_INPUT_MAX_PAGES";

    /// <summary>The variable of <see cref="MaxCharacters"/>: "IDRAK_DOCUMENT_INPUT_MAX_CHARACTERS".</summary>
    public const string MaxCharactersVariable = "IDRAK_DOCUMENT_INPUT_MAX_CHARACTERS";

    /// <summary>The variable of <see cref="MaxPagePixels"/>: "IDRAK_DOCUMENT_INPUT_MAX_PAGE_PIXELS".</summary>
    public const string MaxPagePixelsVariable = "IDRAK_DOCUMENT_INPUT_MAX_PAGE_PIXELS";

    /// <summary>The variable of <see cref="MaxTotalPixels"/>: "IDRAK_DOCUMENT_INPUT_MAX_TOTAL_PIXELS".</summary>
    public const string MaxTotalPixelsVariable = "IDRAK_DOCUMENT_INPUT_MAX_TOTAL_PIXELS";

    /// <summary>The variable of <see cref="MaxSeconds"/>: "IDRAK_DOCUMENT_INPUT_MAX_SECONDS".</summary>
    public const string MaxSecondsVariable = "IDRAK_DOCUMENT_INPUT_MAX_SECONDS";

    /// <summary>The variable of <see cref="OverLimit"/>: "IDRAK_DOCUMENT_INPUT_OVER_LIMIT".</summary>
    public const string OverLimitVariable = "IDRAK_DOCUMENT_INPUT_OVER_LIMIT";

    /// <summary>The variable of <see cref="LongestSide"/>: "IDRAK_DOCUMENT_INPUT_LONGEST_SIDE".</summary>
    public const string LongestSideVariable = "IDRAK_DOCUMENT_INPUT_LONGEST_SIDE";

    /// <summary>The variable of the pictures' colour (<see cref="Draw"/>): "IDRAK_DOCUMENT_INPUT_COLOUR".</summary>
    public const string ColourVariable = "IDRAK_DOCUMENT_INPUT_COLOUR";

    /// <summary>The variable of <see cref="ImageFormat"/>: "IDRAK_DOCUMENT_INPUT_FORMAT".</summary>
    public const string ImageFormatVariable = "IDRAK_DOCUMENT_INPUT_FORMAT";

    /// <summary>The variable of <see cref="Heading"/>: "IDRAK_DOCUMENT_INPUT_HEADING".</summary>
    public const string HeadingVariable = "IDRAK_DOCUMENT_INPUT_HEADING";

    /// <summary>The variable of <see cref="MinCharacters"/>: "IDRAK_DOCUMENT_INPUT_MIN_CHARACTERS".</summary>
    public const string MinCharactersVariable = "IDRAK_DOCUMENT_INPUT_MIN_CHARACTERS";

    /// <summary>The variable of <see cref="MaxUnmapped"/>: "IDRAK_DOCUMENT_INPUT_MAX_UNMAPPED".</summary>
    public const string MaxUnmappedVariable = "IDRAK_DOCUMENT_INPUT_MAX_UNMAPPED";

    /// <summary>The variable of <see cref="PictureShare"/>: "IDRAK_DOCUMENT_INPUT_PICTURE_SHARE".</summary>
    public const string PictureShareVariable = "IDRAK_DOCUMENT_INPUT_PICTURE_SHARE";

    /// <summary>The variable of <see cref="AnswerTokens"/>: "IDRAK_DOCUMENT_INPUT_ANSWER_TOKENS".</summary>
    public const string AnswerTokensVariable = "IDRAK_DOCUMENT_INPUT_ANSWER_TOKENS";

    /// <summary>The variable of <see cref="MaxContext"/>: "IDRAK_DOCUMENT_INPUT_MAX_CONTEXT".</summary>
    public const string MaxContextVariable = "IDRAK_DOCUMENT_INPUT_MAX_CONTEXT";

    /// <summary>The heading a page takes when <see cref="Heading"/> is null: "[{name}, page {page} of {pages}]".</summary>
    public const string DefaultHeading = "[{name}, page {page} of {pages}]";

    /// <summary>The most pixels one page's picture takes unless set: 2^25 (an A4 page at about 585 dots per inch).</summary>
    public const long DefaultMaxPagePixels = 1L << 25;

    /// <summary>
    /// What is given of each page: a <see cref="DocumentInputModes"/> name (<see cref="DocumentInputModes.Auto"/>: the text
    /// layer where the page has a usable one, else its picture).
    /// </summary>
    public string Mode { get; init; } = DocumentSettings.Text(ModeVariable) ?? DocumentInputModes.Auto;

    /// <summary>The pages, in the order given: "1-3,7", "5-" to the last, "-3" up to the third (<see cref="DocumentPageRanges"/>); null or empty: all.</summary>
    public string? Pages { get; init; }

    /// <summary>The most pages given; 0: no limit.</summary>
    public int MaxPages
    {
        get => _maxPages;
        init => _maxPages = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxPages), value, "A limit is 0 (none) or more.");
    }

    private readonly int _maxPages = DocumentSettings.Int(MaxPagesVariable, 0, int.MaxValue) ?? 0;

    /// <summary>The most characters of text given in all; 0: no limit. The last page that fits whole is the last given.</summary>
    public long MaxCharacters
    {
        get => _maxCharacters;
        init => _maxCharacters = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxCharacters), value, "A limit is 0 (none) or more.");
    }

    private readonly long _maxCharacters = DocumentInputSettings.CountOrNone(MaxCharactersVariable) ?? 0;

    /// <summary>
    /// The most pixels one page's picture is drawn with (<see cref="DefaultMaxPagePixels"/>; 0: no limit): a larger page is
    /// drawn at a lower resolution, which the report says. Known from the page's size before anything is drawn.
    /// </summary>
    public long MaxPagePixels
    {
        get => _maxPagePixels;
        init => _maxPagePixels = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxPagePixels), value, "A limit is 0 (none) or more.");
    }

    private readonly long _maxPagePixels = DocumentInputSettings.CountOrNone(MaxPagePixelsVariable) ?? DefaultMaxPagePixels;

    /// <summary>The most pixels all the pictures take together; 0: no limit. Checked before a page is drawn.</summary>
    public long MaxTotalPixels
    {
        get => _maxTotalPixels;
        init => _maxTotalPixels = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxTotalPixels), value, "A limit is 0 (none) or more.");
    }

    private readonly long _maxTotalPixels = DocumentInputSettings.CountOrNone(MaxTotalPixelsVariable) ?? 0;

    /// <summary>
    /// The most seconds a request's documents may take to open, read and draw together (<see cref="ChatDocuments"/>, which
    /// goes on without a page that takes longer); 0: no limit. Loading the model and measuring the prompt are not counted.
    /// </summary>
    public int MaxSeconds
    {
        get => _maxSeconds;
        init => _maxSeconds = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxSeconds), value, "A limit is 0 (none) or more.");
    }

    private readonly int _maxSeconds = DocumentSettings.Int(MaxSecondsVariable, 0, 86_400) ?? 0;

    /// <summary>What happens when the document passes a limit (<see cref="DocumentOverLimit.Refuse"/>).</summary>
    public DocumentOverLimit OverLimit { get; init; } = DocumentSettings.Text(OverLimitVariable) is { } text ? DocumentInputSettings.OverLimit(OverLimitVariable, text) : DocumentOverLimit.Refuse;

    /// <summary>
    /// The pixels of a picture's longest side (a model's own image size), in place of <see cref="Draw"/>'s resolution; null:
    /// the resolution.
    /// </summary>
    public int? LongestSide
    {
        get => _longestSide;
        init => _longestSide = value is null or > 0 ? value : throw new ArgumentOutOfRangeException(nameof(LongestSide), value, "A side is one pixel or more.");
    }

    private readonly int? _longestSide = DocumentSettings.Int(LongestSideVariable, 1, 1 << 20);

    /// <summary>How the pictures are drawn: the resolution, the colour, the folder of fonts and the drawer's own settings.</summary>
    public DocumentDrawOptions Draw
    {
        get => _draw;
        init => _draw = value ?? throw new ArgumentNullException(nameof(Draw));
    }

    private readonly DocumentDrawOptions _draw = new() { Colour = DocumentSettings.Choice<DocumentDrawColour>(ColourVariable) ?? DocumentDrawColour.Rgb };

    /// <summary>The format the pictures are encoded in: an <see cref="ImageEncoders"/> name ("png": no loss).</summary>
    public string ImageFormat { get; init; } = DocumentSettings.Text(ImageFormatVariable) ?? "png";

    /// <summary>How the document is opened: its password, the text's layout and reading order, the reader's limits.</summary>
    public DocumentOptions Document
    {
        get => _document;
        init => _document = value ?? throw new ArgumentNullException(nameof(Document));
    }

    private readonly DocumentOptions _document = new();

    /// <summary>
    /// The line written before each page, {name}, {page}, {pages} and {label} filled in; "" or "none": none; null:
    /// <see cref="DefaultHeading"/>, and none for a single page given as its picture alone (it is then what giving the
    /// picture itself is).
    /// </summary>
    public string? Heading { get; init; } = DocumentSettings.Text(HeadingVariable);

    /// <summary>The fewest letters a page's text layer needs when pictures or drawings cover <see cref="PictureShare"/> of the page (32): with fewer, the picture is given.</summary>
    public int MinCharacters
    {
        get => _minCharacters;
        init => _minCharacters = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MinCharacters), value, "A count is 0 or more.");
    }

    private readonly int _minCharacters = DocumentSettings.Int(MinCharactersVariable, 0, int.MaxValue) ?? 32;

    /// <summary>The largest share of a page's characters that may stand for nothing (0.1): with more, its text is not trusted and the picture is given.</summary>
    public float MaxUnmapped
    {
        get => _maxUnmapped;
        init => _maxUnmapped = value is >= 0f and <= 1f ? value : throw new ArgumentOutOfRangeException(nameof(MaxUnmapped), value, "A share is from 0 to 1.");
    }

    private readonly float _maxUnmapped = DocumentSettings.Float(MaxUnmappedVariable, 0f, 1f) ?? 0.1f;

    /// <summary>The share of the page pictures and drawings must cover for a short text layer to be passed over (0.5; see <see cref="MinCharacters"/>).</summary>
    public float PictureShare
    {
        get => _pictureShare;
        init => _pictureShare = value is >= 0f and <= 1f ? value : throw new ArgumentOutOfRangeException(nameof(PictureShare), value, "A share is from 0 to 1.");
    }

    private readonly float _pictureShare = DocumentSettings.Float(PictureShareVariable, 0f, 1f) ?? 0.5f;

    /// <summary>Whether the model reads pictures (true): when not, a page is given as text or left out with the reason, never as a picture.</summary>
    public bool ReadsPictures { get; init; } = true;

    /// <summary>
    /// The tokens of the context window kept for the answer when the pages are measured against it
    /// (<see cref="ChatDocuments"/>); null: the request's own answer limit, at most an eighth of the window.
    /// </summary>
    public int? AnswerTokens
    {
        get => _answerTokens;
        init => _answerTokens = value is null or >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(AnswerTokens), value, "A count is 0 or more.");
    }

    private readonly int? _answerTokens = DocumentSettings.Int(AnswerTokensVariable, 0, int.MaxValue);

    /// <summary>
    /// The widest context window <see cref="ChatDocuments.ExpandAsync"/> may give a request with documents, in tokens (at most
    /// the model's own): the request's <see cref="GenerationOptions.NumCtx"/> grows to hold the pages given and the answer, no
    /// further. 0 (the default): the request's own window, whatever the pages take.
    /// </summary>
    public int MaxContext
    {
        get => _maxContext;
        init => _maxContext = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MaxContext), value, "A window is 0 (the request's own) or more.");
    }

    private readonly int _maxContext = DocumentSettings.Int(MaxContextVariable, 0, int.MaxValue) ?? 0;
}

/// <summary>One setting of <see cref="DocumentInputSettings"/>: its key, what it sets, and how a value written as text is read and shown.</summary>
/// <param name="Name">The key ("pages", "max_pages"), in lower case.</param>
/// <param name="Summary">One line for help.</param>
/// <param name="Set">The options with the value read from its text; an <see cref="ArgumentException"/> naming the key when it is not one.</param>
/// <param name="Get">The value as it would be written; "" when it is not set.</param>
/// <param name="FromRequest">Whether a request from outside may set it (a server's client): not what names a place on this machine.</param>
/// <param name="Bound">The value as a limit a request may only lower (0: none), or null when the setting is no limit.</param>
public sealed record DocumentInputSetting(string Name, string Summary, Func<DocumentInputOptions, string, DocumentInputOptions> Set, Func<DocumentInputOptions, string> Get,
    bool FromRequest = true, Func<DocumentInputOptions, long>? Bound = null);

/// <summary>
/// The settings of <see cref="DocumentInputOptions"/> by key, written as text: what a command's <c>--document-option
/// KEY=VALUE</c>, a server request's <c>document_options</c> and an app's settings page read, so they take the same keys
/// and refuse a wrong one alike.
/// </summary>
public static class DocumentInputSettings
{
    /// <summary>The settings, in the order help lists them.</summary>
    public static IReadOnlyList<DocumentInputSetting> All { get; } =
    [
        new("as", $"what is given of each page: {DocumentInputModes.Auto}, {DocumentInputModes.Text}, {DocumentInputModes.Images}, {DocumentInputModes.Both} or a registered one", static (o, v) => o with { Mode = DocumentInputModes.Get(v).Name }, static o => o.Mode),
        new("pages", "the pages: 1-3,7 or 5- (all unless given)", static (o, v) => o with { Pages = DocumentPageRanges.Checked(v) }, static o => o.Pages ?? ""),
        new("dpi", "the pictures' resolution in dots per inch", static (o, v) => o with { LongestSide = null, Draw = o.Draw with { Dpi = PageOptions.Number(What("dpi"), v, 1f, 9600f) } }, static o => o.Draw.Dpi.ToString("0.###", CultureInfo.InvariantCulture)),
        new("longest_side", "the pixels of the pictures' longest side, in place of the resolution (none: the resolution)", static (o, v) => o with { LongestSide = None(v) ? null : PageOptions.Integer(What("longest_side"), v, 1, 1 << 20) }, static o => Text(o.LongestSide)),
        new("colour", "rgb or grey pictures", static (o, v) => o with { Draw = o.Draw with { Colour = PageOptions.Choice(What("colour"), v, "rgb", "grey") == "grey" ? DocumentDrawColour.Grey : DocumentDrawColour.Rgb } }, static o => o.Draw.Colour == DocumentDrawColour.Grey ? "grey" : "rgb"),
        new("format", "the format the pictures are encoded in (png: no loss)", static (o, v) => o with { ImageFormat = ImageEncoders.Get(v.Trim()).Name }, static o => o.ImageFormat),
        new("fonts", "a folder of fonts for text whose font the document does not embed", static (o, v) => o with { Draw = o.Draw with { Fonts = v.Trim().Length == 0 || None(v) ? null : v.Trim() } }, static o => o.Draw.Fonts ?? "", FromRequest: false),
        new("heading", "the line before each page, with {name}, {page}, {pages} and {label} (none: no line)", static (o, v) => o with { Heading = None(v) ? "" : v }, static o => o.Heading ?? ""),
        new("max_pages", "the most pages given (0: no limit)", static (o, v) => o with { MaxPages = PageOptions.Integer(What("max_pages"), v, 0, int.MaxValue) }, static o => Text(o.MaxPages), Bound: static o => o.MaxPages),
        new("max_characters", "the most characters of text given in all (0: no limit)", static (o, v) => o with { MaxCharacters = Count("max_characters", v) }, static o => Text(o.MaxCharacters), Bound: static o => o.MaxCharacters),
        new("max_page_pixels", "the most pixels of one page's picture, larger pages drawn smaller (0: no limit)", static (o, v) => o with { MaxPagePixels = Count("max_page_pixels", v) }, static o => Text(o.MaxPagePixels), Bound: static o => o.MaxPagePixels),
        new("max_total_pixels", "the most pixels of all the pictures together (0: no limit)", static (o, v) => o with { MaxTotalPixels = Count("max_total_pixels", v) }, static o => Text(o.MaxTotalPixels), Bound: static o => o.MaxTotalPixels),
        new("max_seconds", "the most seconds the documents may take to read and draw (0: no limit)", static (o, v) => o with { MaxSeconds = PageOptions.Integer(What("max_seconds"), v, 0, 86_400) }, static o => Text(o.MaxSeconds), Bound: static o => o.MaxSeconds),
        new("over_limit", "a document past a limit is refused (refuse) or given up to it, the rest left out and said (leave-out)", static (o, v) => o with { OverLimit = OverLimit(What("over_limit"), v) }, static o => o.OverLimit == DocumentOverLimit.LeaveOut ? "leave-out" : "refuse"),
        new("min_characters", "auto: the fewest letters of a text layer that a picture covers", static (o, v) => o with { MinCharacters = PageOptions.Integer(What("min_characters"), v, 0, int.MaxValue) }, static o => Text(o.MinCharacters)),
        new("max_unmapped", "auto: the largest share of characters that stand for nothing before the text is not trusted", static (o, v) => o with { MaxUnmapped = PageOptions.Number(What("max_unmapped"), v, 0f, 1f) }, static o => o.MaxUnmapped.ToString("0.###", CultureInfo.InvariantCulture)),
        new("picture_share", "auto: the share of the page a picture covers for a short text to be passed over", static (o, v) => o with { PictureShare = PageOptions.Number(What("picture_share"), v, 0f, 1f) }, static o => o.PictureShare.ToString("0.###", CultureInfo.InvariantCulture)),
        new("answer_tokens", "the tokens of the context window kept for the answer (auto: the answer's limit, at most an eighth of the window)", static (o, v) => o with { AnswerTokens = v.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase) ? null : PageOptions.Integer(What("answer_tokens"), v, 0, int.MaxValue) }, static o => o.AnswerTokens is { } n ? Text(n) : "auto"),
        new("max_context", "the widest context window a server's request with documents may get, grown to what its pages and answer need (0: the request's own)", static (o, v) => o with { MaxContext = PageOptions.Integer(What("max_context"), v, 0, int.MaxValue) }, static o => Text(o.MaxContext), FromRequest: false),
        new("layout", "how the text layer is put together: a registered text layout", static (o, v) => o with { Document = o.Document with { Layout = DocumentTextLayouts.Get(v.Trim()).Name } }, static o => o.Document.Layout),
        new("reading_order", "the reading order of right-to-left lines: a registered reading order", static (o, v) => o with { Document = o.Document with { ReadingOrder = Data.ReadingOrders.Get(v.Trim()).Name } }, static o => o.Document.ReadingOrder),
        new("colour_profile", "what reads the colour profiles a document carries: a registered reader (icc), or none to leave them aside", static (o, v) => o with { Document = o.Document with { ColourProfile = Data.ColourProfiles.Get(v.Trim()).Name } }, static o => o.Document.ColourProfile),
        new("hidden_text", "whether invisible text (a scan's own text layer) is read: on or off", static (o, v) => o with { Document = o.Document with { IncludeHidden = PageOptions.Switch(What("hidden_text"), v) } }, static o => o.Document.IncludeHidden ? "on" : "off"),
        new("password", "the document's password", static (o, v) => o with { Document = o.Document with { Password = v } }, static o => o.Document.Password is null ? "" : "(given)"),
    ];

    /// <summary>The keys, in the order of <see cref="All"/>.</summary>
    public static IReadOnlyList<string> Names { get; } = [.. All.Select(s => s.Name)];

    /// <summary>The setting <paramref name="name"/> (ignoring case, '-' as '_'), or null.</summary>
    public static DocumentInputSetting? Find(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        string key = name.Trim().Replace('-', '_');
        foreach (var setting in All)
        {
            if (setting.Name.Equals(key, StringComparison.OrdinalIgnoreCase))
            {
                return setting;
            }
        }

        return null;
    }

    /// <summary><paramref name="options"/> with the setting <paramref name="name"/> set to <paramref name="value"/>.</summary>
    /// <exception cref="ArgumentException">No such setting (the message lists them), or not a value of it.</exception>
    public static DocumentInputOptions With(DocumentInputOptions options, string name, string value)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(value);
        var setting = Find(name) ?? throw new ArgumentException($"No document setting '{name}'; they are {string.Join(", ", Names)}.");
        return Read(setting, options, value);
    }

    /// <summary>
    /// <paramref name="options"/> with the setting <paramref name="name"/> set as a request from outside asks: a setting that
    /// names a place on this machine is refused, and a limit may only be lowered.
    /// </summary>
    /// <exception cref="ArgumentException">No such setting, one a request may not set, a limit raised, or not a value of it.</exception>
    public static DocumentInputOptions WithRequest(DocumentInputOptions options, string name, string value)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(value);
        var setting = Find(name);
        if (setting is not { FromRequest: true })
        {
            throw new ArgumentException($"A request sets no document setting '{name}'; it may set {string.Join(", ", All.Where(s => s.FromRequest).Select(s => s.Name))}.");
        }

        var set = Read(setting, options, value);
        if (setting.Bound is { } bound && bound(options) is > 0 and var most && (bound(set) == 0 || bound(set) > most))
        {
            throw new ArgumentException($"{What(setting.Name)} is at most {Text(most)} here, not '{value}'.");
        }

        return set;
    }

    /// <summary>Each setting as "name: summary", one per line, for help.</summary>
    public static string Describe() => string.Join("\n", All.Select(s => $"{s.Name}: {s.Summary}"));

    // A setting's value read, its refusal an ArgumentException whatever the reader of its registry throws.
    private static DocumentInputOptions Read(DocumentInputSetting setting, DocumentInputOptions options, string value)
    {
        try
        {
            return setting.Set(options, value);
        }
        catch (NotRegisteredException e)
        {
            throw new ArgumentException($"{What(setting.Name)}: {e.Message}", e);
        }
    }

    internal static DocumentOverLimit OverLimit(string what, string value) =>
        PageOptions.Choice(what, value.Trim().Replace('_', '-'), "refuse", "leave-out") == "refuse" ? DocumentOverLimit.Refuse : DocumentOverLimit.LeaveOut;

    // A count that may be 0 (no limit), from a variable.
    internal static long? CountOrNone(string variable) => DocumentSettings.Text(variable) is { } text ? Whole(variable, text) : null;

    private static long Count(string name, string value) => Whole(What(name), value);

    private static long Whole(string what, string value) =>
        long.TryParse(value.AsSpan().Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long count) && count >= 0
            ? count
            : throw new ArgumentException($"{what} is a whole number, 0 (no limit) or more, not '{value}'.");

    private static bool None(string value) => value.AsSpan().Trim().Equals("none", StringComparison.OrdinalIgnoreCase);

    private static string What(string name) => $"Document setting {name}";

    private static string Text(long? value) => value?.ToString(CultureInfo.InvariantCulture) ?? "";
}
