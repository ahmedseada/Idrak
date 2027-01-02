// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Runtime.ExceptionServices;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Generation;

/// <summary>Page numbers written as ranges: "1-3,7", "5-" (to the last page), "-3" (up to the third), "last"; from 1, in the order given.</summary>
public static class DocumentPageRanges
{
    // The most ranges one text may hold: a page choice is written by a person, not a list of thousands.
    private const int MostRanges = 10_000;

    /// <summary>The ranges <paramref name="text"/> names of a document of <paramref name="pageCount"/> pages, each its first and last page from 1; all pages when it is null or empty.</summary>
    /// <exception cref="ArgumentException">Not page ranges, or a page the document does not have.</exception>
    public static IReadOnlyList<(int First, int Last)> Parse(string? text, int pageCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(pageCount);
        if (string.IsNullOrWhiteSpace(text))
        {
            return pageCount == 0 ? [] : [(1, pageCount)];
        }

        var ranges = new List<(int First, int Last)>();
        var span = text.AsSpan();
        foreach (var part in span.Split(','))
        {
            var item = span[part].Trim();
            if (item.IsEmpty)
            {
                continue;
            }

            if (ranges.Count == MostRanges)
            {
                throw new ArgumentException($"The pages hold more than {MostRanges.ToString("N0", CultureInfo.InvariantCulture)} ranges.");
            }

            int dash = item.IndexOf('-');
            var first = dash < 0 ? item : item[..dash].Trim();
            var last = dash < 0 ? item : item[(dash + 1)..].Trim();
            if (dash >= 0 && first.IsEmpty && last.IsEmpty)
            {
                throw NotPages(text);
            }

            int from = first.IsEmpty ? 1 : Page(first, text, pageCount), to = last.IsEmpty ? pageCount : Page(last, text, pageCount);
            if (from > to || to > pageCount)
            {
                throw new ArgumentException(from > to && to <= pageCount && !last.IsEmpty
                    ? $"The pages '{item}' run backwards: write the first page, then the last (1-3)."
                    : $"The document has {Pages(pageCount)}: there is no page {Math.Max(from, to).ToString(CultureInfo.InvariantCulture)} ('{Short(text)}').");
            }

            ranges.Add((from, to));
        }

        return ranges.Count > 0 ? ranges : throw NotPages(text);
    }

    /// <summary><paramref name="text"/> when it is page ranges whatever the document (null when it is empty), so a wrong one is refused before a document is opened.</summary>
    /// <exception cref="ArgumentException">Not page ranges.</exception>
    public static string? Checked(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        Parse(text, int.MaxValue);
        return text.Trim();
    }

    /// <summary>Page numbers (from 1) as ranges, runs of following pages joined: "1-3, 7".</summary>
    public static string Format(IEnumerable<int> pages)
    {
        ArgumentNullException.ThrowIfNull(pages);
        var text = new StringBuilder();
        int first = 0, last = 0;
        foreach (int page in pages)
        {
            if (first > 0 && page == last + 1)
            {
                last = page;
                continue;
            }

            Append();
            (first, last) = (page, page);
        }

        Append();
        return text.ToString();

        void Append()
        {
            if (first > 0)
            {
                text.Append(text.Length > 0 ? ", " : "").Append(CultureInfo.InvariantCulture, $"{first}");
                if (last > first)
                {
                    text.Append(CultureInfo.InvariantCulture, $"-{last}");
                }
            }
        }
    }

    internal static string Pages(long count) => count == 1 ? "1 page" : count.ToString("N0", CultureInfo.InvariantCulture) + " pages";

    private static int Page(ReadOnlySpan<char> text, string whole, int pageCount) =>
        text.Equals("last", StringComparison.OrdinalIgnoreCase) ? pageCount
        : int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int page) && page > 0 ? page
        : throw NotPages(whole);

    private static ArgumentException NotPages(string text) => new($"'{Short(text)}' does not name pages: write them from 1 as 1-3,7 (5- to the last page, last for the last one).");

    private static string Short(string text) => text.Length <= 48 ? text : text[..48] + "…";
}

/// <summary>
/// A document that cannot be given to the model as asked: too many pages, characters or pixels for the limits, nothing the
/// model can read on the pages chosen, or more than its context window holds. The message says what fits.
/// </summary>
public sealed class DocumentInputException : InvalidOperationException
{
    /// <summary>Past a limit of <see cref="DocumentInputOptions"/>.</summary>
    public const string OverLimit = "over-limit";

    /// <summary>More than the model's context window holds.</summary>
    public const string OverContext = "over-context";

    /// <summary>Nothing of the pages chosen can be given to the model.</summary>
    public const string NothingToRead = "nothing-to-read";

    /// <summary>The refusal <paramref name="reason"/>, with <paramref name="message"/> and how many of the pages chosen would fit.</summary>
    public DocumentInputException(string reason, string message, int fitting = 0)
        : base(message)
    {
        Reason = reason;
        Fitting = fitting;
    }

    /// <summary>Why: <see cref="OverLimit"/>, <see cref="OverContext"/> or <see cref="NothingToRead"/>.</summary>
    public string Reason { get; }

    /// <summary>How many of the pages chosen fit, from the first (0 when none does, or that is not the matter).</summary>
    public int Fitting { get; }
}

/// <summary>
/// One page of a document as it is given to a model: its text, its picture, both, or neither (<see cref="LeftOut"/>), with
/// what there is to say about it (<see cref="Notes"/>). Made by <see cref="DocumentInput.Read"/> when it is reached, so one page's
/// picture is held at a time unless the caller keeps them.
/// </summary>
public sealed class DocumentInputPage
{
    /// <summary>A note's kind: the page, or a part of it, was left out; its detail says why.</summary>
    public const string LeftOutNote = "left-out";

    /// <summary>A note's kind: the page was given smaller than asked for, to keep to a limit.</summary>
    public const string LimitedNote = "limited";

    /// <summary>A note's kind: why the page was given as it was (its picture instead of its text).</summary>
    public const string ChoiceNote = "choice";

    private readonly string _format;
    private ChatImage? _image;

    internal DocumentInputPage(int index, string? label, float width, float height, string? text, ImageData? picture, float dpi, string format, IReadOnlyList<DocumentIssue> notes)
    {
        (Index, Label, Width, Height, Text, Picture, Dpi, _format, Notes) = (index, label, width, height, text, picture, dpi, format, notes);
        Characters = text?.Length ?? 0;
    }

    /// <summary>The page, from 0.</summary>
    public int Index { get; }

    /// <summary>The page, from 1: as it is written and shown.</summary>
    public int Number => Index + 1;

    /// <summary>The label the document gives the page ("iv"), or null.</summary>
    public string? Label { get; }

    /// <summary>The page's width in points (0 when it could not be read).</summary>
    public float Width { get; }

    /// <summary>The page's height in points (0 when it could not be read).</summary>
    public float Height { get; }

    /// <summary>The page's text in reading order, or null when it is not given.</summary>
    public string? Text { get; }

    /// <summary>The characters of <see cref="Text"/>.</summary>
    public int Characters { get; }

    /// <summary>The page's picture as it was drawn, or null when it is not given.</summary>
    public ImageData? Picture { get; }

    /// <summary>The resolution <see cref="Picture"/> was drawn at, in dots per inch (0 without one).</summary>
    public float Dpi { get; }

    /// <summary>The picture encoded for a message (<see cref="DocumentInputOptions.ImageFormat"/>), once, when first asked for; null without one.</summary>
    public ChatImage? Image => Picture is null ? null : _image ??= new ChatImage(ImageEncoders.Get(_format).Encode(Picture), null);

    /// <summary>What there is to say about the page: why it was left out or given as its picture, and the document's own issues with it.</summary>
    public IReadOnlyList<DocumentIssue> Notes { get; }

    /// <summary>Whether nothing of the page is given.</summary>
    public bool LeftOut => Text is null && Picture is null;
}

/// <summary>
/// A document file as a model's input, page by page: each page's text layer in reading order, its picture, or both, as its
/// <see cref="DocumentInputOptions.Mode"/> decides. It opens any format <see cref="DocumentFormats"/> has registered,
/// reads the text of several pages at once over the cores, draws a picture only when its page is reached and keeps none, checks every
/// limit before the work it bounds, and says of every page what was left out and why. A page that cannot be read fails
/// alone. Dispose it when done.
/// </summary>
/// <example><code>
/// using var input = DocumentInput.Open("report.pdf", new DocumentInputOptions { Pages = "1-3" });
/// var content = input.ReadAll();
/// var message = new ChatMessage("user", [.. content.Parts, new ChatText("What does the report say?")]);
/// foreach (string line in content.Report.Lines()) { Console.Error.WriteLine(line); }   // what was left out, and why
/// </code></example>
public sealed class DocumentInput : IDisposable
{
    private readonly bool _owns;
    private readonly IDocumentInputMode _mode;
    private readonly IReadOnlyList<(int First, int Last)> _ranges;

    private DocumentInput(IDocument document, string name, DocumentInputOptions options, bool owns)
    {
        Document = document;
        Name = name;
        Options = options;
        _owns = owns;
        _mode = DocumentInputModes.Get(options.Mode);
        PageCount = document.PageCount;
        try
        {
            _ranges = DocumentPageRanges.Parse(options.Pages, PageCount);
        }
        catch (ArgumentException e)
        {
            throw new ArgumentException($"{name}: {e.Message}", e);
        }

        long selected = 0;
        foreach (var (first, last) in _ranges)
        {
            selected += last - (long)first + 1;
        }

        SelectedCount = selected;
    }

    /// <summary>Opens the document file <paramref name="path"/> with the format its first bytes name.</summary>
    /// <exception cref="FileNotFoundException">No such file.</exception>
    /// <exception cref="InvalidDataException">No registered format reads the file, it is damaged, or it is encrypted and the password does not open it.</exception>
    /// <exception cref="ArgumentException">The options name pages the document does not have.</exception>
    public static DocumentInput Open(string path, DocumentInputOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Document file not found: {path}", path);
        }

        options ??= new DocumentInputOptions();
        return Of(DocumentFormats.Open(path, options.Document), Path.GetFileName(path), options);
    }

    /// <summary>Opens the document <paramref name="file"/> holds (kept, not copied when it is an array's), called <paramref name="name"/> in headings and messages.</summary>
    /// <exception cref="InvalidDataException">No registered format reads the bytes, they are damaged, or they are encrypted and the password does not open them.</exception>
    /// <exception cref="ArgumentException">The options name pages the document does not have.</exception>
    public static DocumentInput Open(ReadOnlyMemory<byte> file, string name, DocumentInputOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        options ??= new DocumentInputOptions();
        return Of(DocumentFormats.Open(file, name, options.Document), name, options);
    }

    /// <summary>A document already open, called <paramref name="name"/> in headings and messages; it stays the caller's to dispose.</summary>
    /// <exception cref="ArgumentException">The options name pages the document does not have.</exception>
    public static DocumentInput From(IDocument document, string name, DocumentInputOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(document);
        ArgumentException.ThrowIfNullOrEmpty(name);
        return new DocumentInput(document, name, options ?? new DocumentInputOptions(), owns: false);
    }

    private static DocumentInput Of(IDocument document, string name, DocumentInputOptions options)
    {
        try
        {
            return new DocumentInput(document, name, options, owns: true);
        }
        catch
        {
            document.Dispose();
            throw;
        }
    }

    /// <summary>Whether <paramref name="header"/> (a file's first bytes, <see cref="DocumentFormats.HeaderBytes"/> of them or all) starts a document of a registered format.</summary>
    public static bool IsDocument(ReadOnlySpan<byte> header) => DocumentFormats.Detect(header) is not null;

    /// <summary>Whether the file <paramref name="path"/> is a document of a registered format, by its first bytes; false when it cannot be read.</summary>
    public static bool IsDocumentFile(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        byte[] head = ArrayPool<byte>.Shared.Rent(DocumentFormats.HeaderBytes);
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 0);
            int length = stream.ReadAtLeast(head.AsSpan(0, DocumentFormats.HeaderBytes), DocumentFormats.HeaderBytes, throwOnEndOfStream: false);
            return IsDocument(head.AsSpan(0, length));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return false;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(head);
        }
    }

    /// <summary>What the document is called in headings and messages (the file's name).</summary>
    public string Name { get; }

    /// <summary>The open document.</summary>
    public IDocument Document { get; }

    /// <summary>How its pages are read.</summary>
    public DocumentInputOptions Options { get; }

    /// <summary>The document's pages.</summary>
    public int PageCount { get; }

    /// <summary>The pages chosen (<see cref="DocumentInputOptions.Pages"/>), before any limit.</summary>
    public long SelectedCount { get; }

    /// <summary>The same document read with other options (its own stay as they are); the document stays this input's to dispose.</summary>
    /// <remarks>What opening it took (<see cref="DocumentInputOptions.Document"/>) is not read again.</remarks>
    public DocumentInput With(DocumentInputOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return new DocumentInput(Document, Name, options, owns: false);
    }

    /// <summary>
    /// The pages chosen, one at a time: a page's picture is drawn when the page is reached and nothing keeps it after. The
    /// text of the pages ahead is read in parallel, a growing number of pages at once up to the cores
    /// (<see cref="ComputeResources.ParallelOptions"/>).
    /// </summary>
    /// <exception cref="DocumentInputException">Past a limit, under <see cref="DocumentOverLimit.Refuse"/>: the pages before it were given.</exception>
    /// <exception cref="NotRegisteredException">The drawer or the image format the options name is not registered.</exception>
    public IEnumerable<DocumentInputPage> Read(CancellationToken cancellationToken = default)
    {
        int most = Options.MaxPages;
        if (most > 0 && SelectedCount > most && Options.OverLimit == DocumentOverLimit.Refuse)
        {
            throw new DocumentInputException(DocumentInputException.OverLimit,
                $"{Name}: {DocumentPageRanges.Pages(SelectedCount)} were asked for and at most {most.ToString("N0", CultureInfo.InvariantCulture)} are given (max_pages): choose fewer, such as {FirstPages(most)}.", most);
        }

        return Pages(most, cancellationToken);
    }

    private IEnumerable<DocumentInputPage> Pages(int most, CancellationToken cancellationToken)
    {
        int widest = Math.Max(1, ComputeResources.ParallelOptions.MaxDegreeOfParallelism is > 0 and var degree ? degree : Environment.ProcessorCount);
        int window = 1, given = 0, taken = 0;
        long characters = 0, pixels = 0;
        string? stopped = null;                                            // why nothing more is given (a limit passed, the rest left out)
        var ahead = new List<int>();
        using var numbers = Selected().GetEnumerator();
        while (true)
        {
            ahead.Clear();
            while (ahead.Count < window && numbers.MoveNext())
            {
                ahead.Add(numbers.Current);
            }

            if (ahead.Count == 0)
            {
                yield break;
            }

            // The pages past the limit on their number are not read at all.
            int reading = stopped is not null ? 0 : most > 0 ? Math.Clamp(most - taken, 0, ahead.Count) : ahead.Count;
            var read = ReadAhead(ahead, reading, cancellationToken);
            for (int i = 0; i < ahead.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int index = ahead[i] - 1;
                if (stopped is null && most > 0 && taken >= most)
                {
                    stopped = $"past the limit of {DocumentPageRanges.Pages(most)} (max_pages)";
                }

                if (stopped is not null)
                {
                    yield return Left(index, null, stopped, []);
                    continue;
                }

                taken++;
                var page = Make(index, read[i], given, ref characters, ref pixels, ref stopped);
                read[i] = default;                                         // the page's runs and paths are not held while the caller works
                given += page.LeftOut ? 0 : 1;
                yield return page;
            }

            window = Math.Min(widest, window * 2);
        }
    }

    /// <summary>
    /// How many pixels the pictures of the pages chosen take together, each drawn as the options say: told from the pages' sizes,
    /// nothing drawn, so a limit on them (<see cref="DocumentInputOptions.MaxTotalPixels"/>) can be checked before any page is read.
    /// </summary>
    public long PicturePixels(CancellationToken cancellationToken = default)
    {
        long pixels = 0;
        foreach (int number in Options.MaxPages > 0 ? Selected().Take(Options.MaxPages) : Selected())
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                var page = Document.ReadPage(number - 1, DocumentParts.None);
                if (page.Width > 0f && page.Height > 0f)
                {
                    var (width, height) = DocumentPageDrawers.PixelSize(page, Sized(page, out _));
                    pixels += (long)width * height;
                }
            }
            catch (Exception e) when (e is InvalidDataException || e is NotSupportedException and not NotRegisteredException)
            {
                // A page that cannot be read has no picture: reading the pages says so.
            }
        }

        return pixels;
    }

    /// <summary>The first <paramref name="count"/> of the pages chosen, as they are written: "pages 1-7", "page 3".</summary>
    public string FirstPages(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        string pages = DocumentPageRanges.Format(Selected().Take(count));
        return pages.AsSpan().ContainsAny('-', ',') ? $"pages {pages}" : $"page {pages}";
    }

    // The chosen page numbers, from 1, in the order given.
    private IEnumerable<int> Selected()
    {
        foreach (var (first, last) in _ranges)
        {
            for (int page = first; page <= last; page++)
            {
                yield return page;
            }
        }
    }

    // A page read for the mode's decision, or why it could not be.
    private readonly record struct PageRead(DocumentPage? Page, string? Error);

    private PageRead[] ReadAhead(List<int> pages, int count, CancellationToken cancellationToken)
    {
        var read = new PageRead[pages.Count];
        if (count < 2)
        {
            if (count == 1)
            {
                cancellationToken.ThrowIfCancellationRequested();
                read[0] = ReadOne(pages[0] - 1);
            }

            return read;
        }

        var parallel = new ParallelOptions { MaxDegreeOfParallelism = ComputeResources.ParallelOptions.MaxDegreeOfParallelism, CancellationToken = cancellationToken };
        try
        {
            Parallel.For(0, count, parallel, i => read[i] = ReadOne(pages[i] - 1));
        }
        catch (AggregateException e) when (e.InnerExceptions.Count > 0)
        {
            ExceptionDispatchInfo.Throw(e.InnerExceptions[0]);
        }

        return read;
    }

    private PageRead ReadOne(int index)
    {
        try
        {
            return new PageRead(Document.ReadPage(index, _mode.Parts), null);
        }
        catch (Exception e) when (e is InvalidDataException || e is NotSupportedException and not NotRegisteredException)
        {
            return new PageRead(null, e.Message);
        }
    }

    // One page: what the mode gives of it, within the limits.
    private DocumentInputPage Make(int index, PageRead read, int given, ref long characters, ref long pixels, ref string? stopped)
    {
        if (read.Page is not { } page)
        {
            return Left(index, null, $"it cannot be read: {Plain(read.Error!)}", []);
        }

        var choice = _mode.Choose(DocumentPageContent.Of(page), Options);
        bool wantsPicture = choice.Picture && Options.ReadsPictures;
        if (choice.LeftOut || !choice.Text && !wantsPicture)
        {
            return Left(index, page, choice.Picture ? (choice.Reason is null ? "" : choice.Reason + ", and ") + "the model reads no pictures" : choice.Reason ?? "nothing of it was chosen", page.Issues);
        }

        string? text = null;
        if (choice.Text)
        {
            text = page.Text.TrimEnd();
            if (Options.MaxCharacters > 0 && characters + text.Length > Options.MaxCharacters)
            {
                return Over(index, page, given, $"the limit of {Options.MaxCharacters.ToString("N0", CultureInfo.InvariantCulture)} characters (max_characters)", ref stopped);
            }
        }

        var notes = new List<DocumentIssue>(page.Issues.Count + 2);
        if (choice.Reason is { } reason)
        {
            notes.Add(new DocumentIssue(DocumentInputPage.ChoiceNote, wantsPicture && !choice.Text ? reason + ": its picture is given" : reason));
        }
        else if (choice.Picture && !wantsPicture)
        {
            notes.Add(new DocumentIssue(DocumentInputPage.LeftOutNote, "its picture: the model reads no pictures"));
        }

        ImageData? picture = null;
        float dpi = 0;
        IReadOnlyList<DocumentIssue> drawn = [];
        if (wantsPicture)
        {
            if (!(page.Width > 0f) || !(page.Height > 0f))
            {
                return Left(index, page, "a page without a size", page.Issues);
            }

            var options = Sized(page, out var limited);
            var (width, height) = DocumentPageDrawers.PixelSize(page, options);
            long area = (long)width * height;
            if (Options.MaxTotalPixels > 0 && pixels + area > Options.MaxTotalPixels)
            {
                return Over(index, page, given, $"the limit of {Options.MaxTotalPixels.ToString("N0", CultureInfo.InvariantCulture)} pixels for all the pictures (max_total_pixels)", ref stopped);
            }

            try
            {
                var drawing = Document.DrawPage(index, options);
                (picture, drawn, dpi) = (drawing.Image, drawing.Issues, options.Dpi);
            }
            catch (Exception e) when (e is InvalidDataException || e is NotSupportedException and not NotRegisteredException)
            {
                if (text is null)
                {
                    return Left(index, page, $"it cannot be drawn: {Plain(e.Message)}", page.Issues);
                }

                notes.Add(new DocumentIssue(DocumentInputPage.LeftOutNote, $"its picture: it cannot be drawn: {Plain(e.Message)}"));
            }

            if (picture is not null)
            {
                pixels += area;
                if (limited is { } note)
                {
                    notes.Add(note);
                }
            }
        }

        characters += text?.Length ?? 0;
        AddIssues(notes, page.Issues);
        AddIssues(notes, drawn);
        return new DocumentInputPage(index, Document.PageLabel(index), page.Width, page.Height, text, picture, dpi, Options.ImageFormat, notes);
    }

    // The drawing options for a page: its longest side's pixels or the resolution, lowered until the picture is within its limit.
    private DocumentDrawOptions Sized(DocumentPage page, out DocumentIssue? limited)
    {
        limited = null;
        var options = Options.Draw;
        if (Options.LongestSide is { } side)
        {
            options = options with { PixelsPerPoint = side / Math.Max(page.Width, page.Height) };
        }

        if (Options.MaxPagePixels is > 0 and var most)
        {
            float asked = options.Dpi;
            var (width, height) = DocumentPageDrawers.PixelSize(page, options);
            for (int tries = 0; (long)width * height > most && tries < 64; tries++)
            {
                double scale = Math.Sqrt((double)most / ((double)width * height)) * (1 - 1e-4 * (1 << Math.Min(tries, 12)));
                options = options with { PixelsPerPoint = (float)Math.Max(options.PixelsPerPoint * Math.Clamp(scale, 0.01, 0.9999), 1e-6) };
                (width, height) = DocumentPageDrawers.PixelSize(page, options);
            }

            if (options.Dpi < asked)
            {
                limited = new DocumentIssue(DocumentInputPage.LimitedNote, string.Create(CultureInfo.InvariantCulture,
                    $"drawn at {options.Dpi:0.#} dots per inch instead of {asked:0.#}, to stay within {most:N0} pixels a page (max_page_pixels)"));
            }
        }

        return options;
    }

    // A page past a limit: the document refused, or this page and the rest left out.
    private DocumentInputPage Over(int index, DocumentPage page, int given, string limit, ref string? stopped)
    {
        if (Options.OverLimit == DocumentOverLimit.Refuse)
        {
            throw new DocumentInputException(DocumentInputException.OverLimit, $"{Name}: page {(index + 1).ToString(CultureInfo.InvariantCulture)} passes {limit}; "
                + (given == 0 ? "nothing before it was given." : $"{given.ToString("N0", CultureInfo.InvariantCulture)} of the pages before it {(given == 1 ? "fits" : "fit")}: choose fewer pages."), given);
        }

        stopped = $"past {limit}";
        return Left(index, page, stopped, page.Issues);
    }

    private DocumentInputPage Left(int index, DocumentPage? page, string why, IReadOnlyList<DocumentIssue> issues)
    {
        var notes = new List<DocumentIssue>(issues.Count + 1) { new(DocumentInputPage.LeftOutNote, why) };
        AddIssues(notes, issues);
        return new DocumentInputPage(index, page is null ? null : Document.PageLabel(index), page?.Width ?? 0, page?.Height ?? 0, null, null, 0, Options.ImageFormat, notes);
    }

    // The document's own issues, each once (reading and drawing a page may both give one), without the page's number in
    // front: the report writes the pages itself.
    private static void AddIssues(List<DocumentIssue> notes, IReadOnlyList<DocumentIssue> issues)
    {
        foreach (var issue in issues)
        {
            var plain = issue with { Detail = Plain(issue.Detail) };
            int same = notes.FindIndex(n => n.Kind == plain.Kind && n.Detail == plain.Detail);
            if (same < 0)
            {
                notes.Add(plain);
            }
            else if (plain.Count > notes[same].Count)
            {
                notes[same] = plain;
            }
        }
    }

    // "page 3: its contents…" as "its contents…".
    private static string Plain(string detail)
    {
        const string Lead = "page ";
        if (!detail.StartsWith(Lead, StringComparison.Ordinal))
        {
            return detail;
        }

        int at = Lead.Length;
        while (at < detail.Length && char.IsAsciiDigit(detail[at]))
        {
            at++;
        }

        return at > Lead.Length && detail.AsSpan(at).StartsWith(": ") ? detail[(at + 2)..] : detail;
    }

    /// <summary>
    /// The heading of <paramref name="page"/> (<see cref="DocumentInputOptions.Heading"/> filled in), or "" for none.
    /// <paramref name="alone"/>: the page is the only one given, so its picture alone takes no automatic heading.
    /// </summary>
    public string HeadingOf(DocumentInputPage page, bool alone)
    {
        ArgumentNullException.ThrowIfNull(page);
        string? heading = Options.Heading;
        if (heading is null)
        {
            if (alone && page.Text is null)
            {
                return "";
            }

            heading = DocumentInputOptions.DefaultHeading;
        }
        else if (heading.Trim().Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            return "";
        }

        return heading.Length == 0 ? "" : heading.Replace("{page}", page.Number.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal)
            .Replace("{pages}", PageCount.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal)
            .Replace("{label}", page.Label ?? page.Number.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal)
            .Replace("{name}", Name, StringComparison.Ordinal);            // last: a file's name is not a template
    }

    /// <summary>
    /// The parts of a message <paramref name="page"/> gives, in order: its heading, its picture, its text (each text ends
    /// with a blank line, so what follows starts apart); none when it is left out.
    /// </summary>
    public IReadOnlyList<ChatPart> PartsOf(DocumentInputPage page, bool alone)
    {
        ArgumentNullException.ThrowIfNull(page);
        if (page.LeftOut)
        {
            return [];
        }

        string heading = HeadingOf(page, alone);
        heading = heading.Length == 0 ? "" : heading + "\n";
        return (page.Image, page.Text) switch
        {
            ({ } image, null) => heading.Length == 0 ? [image] : [new ChatText(heading), image],
            ({ } image, { } text) => heading.Length == 0 ? [image, new ChatText("\n" + text + "\n\n")] : [new ChatText(heading), image, new ChatText("\n" + text + "\n\n")],
            (null, { } text) => [new ChatText(heading + text + "\n\n")],
            _ => [],
        };
    }

    /// <summary>
    /// Every page chosen, as the parts of a message in order (texts that follow each other joined into one part) and the
    /// report of what was given and what was not. The pictures are kept encoded only.
    /// </summary>
    /// <param name="progress">Told after each page how many are done.</param>
    /// <param name="cancellationToken">Stops between pages.</param>
    /// <exception cref="DocumentInputException">Past a limit under <see cref="DocumentOverLimit.Refuse"/>, or nothing of the pages can be given.</exception>
    public DocumentInputContent ReadAll(IProgress<DocumentInputProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        var made = new DocumentInputContentBuilder(this);
        foreach (var page in Read(cancellationToken))
        {
            made.Add(page);
            progress?.Report(new DocumentInputProgress(Name, made.Seen, SelectedCount));
        }

        return made.Finish();
    }

    /// <summary>Closes the document when this input opened it.</summary>
    public void Dispose()
    {
        if (_owns)
        {
            Document.Dispose();
        }
    }
}

/// <summary>How far reading a document has come: <paramref name="Done"/> of the <paramref name="Total"/> pages chosen.</summary>
/// <param name="Name">What the document is called.</param>
/// <param name="Done">The pages done.</param>
/// <param name="Total">The pages chosen.</param>
public readonly record struct DocumentInputProgress(string Name, int Done, long Total);

/// <summary>A document as a message's parts, and the report of what was given.</summary>
/// <param name="Parts">The parts, in page order.</param>
/// <param name="Report">What was given, what was left out and why.</param>
public sealed record DocumentInputContent(IReadOnlyList<ChatPart> Parts, DocumentInputReport Report);

/// <summary>
/// Puts a document's pages together into a message's parts and its report as they are read: what
/// <see cref="DocumentInput.ReadAll"/> does, open to a caller that decides page by page (one that measures each against a
/// context window).
/// </summary>
public sealed class DocumentInputContentBuilder
{
    private readonly DocumentInput _input;
    private readonly List<ChatPart> _parts = [];
    private readonly StringBuilder _text = new();
    private readonly List<int> _textPages = [], _imagePages = [], _leftPages = [];
    private readonly List<(DocumentIssue Note, List<int> Pages)> _notes = [];
    private readonly bool _alone;
    private long _characters, _pixels;

    /// <summary>Starts the parts and the report of <paramref name="input"/>.</summary>
    public DocumentInputContentBuilder(DocumentInput input)
    {
        _input = input ?? throw new ArgumentNullException(nameof(input));
        _alone = input.SelectedCount == 1;
    }

    /// <summary>The pages added, given or left out.</summary>
    public int Seen { get; private set; }

    /// <summary>The pages given.</summary>
    public int Given { get; private set; }

    /// <summary>The tokens the pages take, when the caller counted them (<see cref="Add(DocumentInputPage, long)"/>).</summary>
    public long Tokens { get; private set; }

    /// <summary>The parts <paramref name="page"/> gives here (<see cref="DocumentInput.PartsOf"/>), to measure before adding it.</summary>
    public IReadOnlyList<ChatPart> PartsOf(DocumentInputPage page) => _input.PartsOf(page, _alone);

    /// <summary>Adds <paramref name="page"/>, of <paramref name="tokens"/> tokens when they were counted.</summary>
    public void Add(DocumentInputPage page, long tokens = 0)
    {
        ArgumentNullException.ThrowIfNull(page);
        Seen++;
        foreach (var part in PartsOf(page))
        {
            if (part is ChatText text)
            {
                _text.Append(text.Text);
                continue;
            }

            Flush();
            _parts.Add(part);
        }

        if (page.Text is not null)
        {
            _textPages.Add(page.Number);
            _characters += page.Characters;
        }

        if (page.Picture is { } picture)
        {
            _imagePages.Add(page.Number);
            _pixels += (long)picture.Width * picture.Height;
        }

        if (page.LeftOut)
        {
            _leftPages.Add(page.Number);
        }
        else
        {
            Given++;
            Tokens += tokens;
        }

        foreach (var note in page.Notes)
        {
            Note(note, page.Number);
        }
    }

    /// <summary>Leaves <paramref name="page"/> out, for <paramref name="why"/>.</summary>
    public void LeaveOut(DocumentInputPage page, string why)
    {
        ArgumentNullException.ThrowIfNull(page);
        Seen++;
        _leftPages.Add(page.Number);
        Note(new DocumentIssue(DocumentInputPage.LeftOutNote, why), page.Number);
    }

    // Notes are few kinds over many pages: the same one is said once, with its pages.
    private void Note(DocumentIssue note, int page)
    {
        foreach (var (known, pages) in _notes)
        {
            if (known.Kind == note.Kind && known.Detail == note.Detail)
            {
                pages.Add(page);
                return;
            }
        }

        _notes.Add((note, [page]));
    }

    private void Flush()
    {
        if (_text.Length > 0)
        {
            _parts.Add(new ChatText(_text.ToString()));
            _text.Clear();
        }
    }

    /// <summary>The parts and the report.</summary>
    /// <exception cref="DocumentInputException">Nothing was given: the message says why.</exception>
    public DocumentInputContent Finish()
    {
        Flush();
        var report = new DocumentInputReport(_input.Name, _input.Document.Format, _input.PageCount, _textPages, _imagePages, _leftPages, _characters, _pixels, Tokens,
            [.. _notes.Select(n => new DocumentInputNote(n.Note.Kind, n.Note.Detail, n.Note.Count, n.Pages))]);
        return Given > 0 ? new DocumentInputContent(_parts, report)
            : throw new DocumentInputException(DocumentInputException.NothingToRead, _input.PageCount == 0 ? $"{_input.Name}: the document has no pages."
                : $"{_input.Name}: nothing of {(_leftPages.Count == 1 ? "page" : "pages")} {DocumentPageRanges.Format(_leftPages)} can be given to the model: "
                  + string.Join("; ", report.Notes.Where(n => n.Kind == DocumentInputPage.LeftOutNote).Select(n => n.Detail).Distinct(StringComparer.Ordinal)) + ".");
    }
}

/// <summary>Something said of some pages of a document given to a model: why they were left out or given as pictures, or an issue of the document's own.</summary>
/// <param name="Kind"><see cref="DocumentInputPage.LeftOutNote"/>, <see cref="DocumentInputPage.LimitedNote"/>, <see cref="DocumentInputPage.ChoiceNote"/> or a <see cref="DocumentIssue"/> kind.</param>
/// <param name="Detail">What, for a person.</param>
/// <param name="Count">How many times on a page (the first's).</param>
/// <param name="Pages">The pages, from 1.</param>
public sealed record DocumentInputNote(string Kind, string Detail, int Count, IReadOnlyList<int> Pages)
{
    /// <summary>"pages 3-9, 12: no text layer (a scan or a drawing): its picture is given".</summary>
    public override string ToString() => $"{(Pages.Count == 1 ? "page" : "pages")} {DocumentPageRanges.Format(Pages)}: {(Kind == DocumentInputPage.LeftOutNote ? "left out: " : "")}{Detail}"
        + (Count > 1 ? $" ({Count.ToString("N0", CultureInfo.InvariantCulture)} times)" : "");
}

/// <summary>What of a document was given to a model: the pages given as text and as pictures, those left out, and what there is to say of them.</summary>
/// <param name="Name">What the document is called.</param>
/// <param name="Format">The format that read it ("pdf").</param>
/// <param name="PageCount">Its pages.</param>
/// <param name="TextPages">The pages given as text, from 1.</param>
/// <param name="ImagePages">The pages given as pictures, from 1.</param>
/// <param name="LeftOut">The pages chosen and not given, from 1.</param>
/// <param name="Characters">The characters of text given.</param>
/// <param name="Pixels">The pixels of the pictures given.</param>
/// <param name="Tokens">The tokens the pages take in the prompt, when they were counted; 0 when not.</param>
/// <param name="Notes">What was said of the pages, each once with its pages.</param>
public sealed record DocumentInputReport(string Name, string Format, int PageCount, IReadOnlyList<int> TextPages, IReadOnlyList<int> ImagePages, IReadOnlyList<int> LeftOut,
    long Characters, long Pixels, long Tokens, IReadOnlyList<DocumentInputNote> Notes)
{
    /// <summary>The pages given, as text, a picture or both.</summary>
    public int Given => TextPages.Union(ImagePages).Count();

    /// <summary>One line: "report.pdf (12 pages): pages 1-3 as text (5,210 characters), page 4 as a picture, 1,600 tokens".</summary>
    public string Summary()
    {
        var text = new StringBuilder().Append(Name).Append(" (").Append(DocumentPageRanges.Pages(PageCount)).Append("): ");
        if (TextPages.Count > 0)
        {
            text.Append(CultureInfo.InvariantCulture, $"{Which(TextPages)} as text ({Characters:N0} characters)");
        }

        if (ImagePages.Count > 0)
        {
            text.Append(TextPages.Count > 0 ? ", " : "").Append(CultureInfo.InvariantCulture, $"{Which(ImagePages)} as {(ImagePages.Count == 1 ? "a picture" : "pictures")} ({Pixels / 1e6:0.0} million pixels)");
        }

        if (LeftOut.Count > 0)
        {
            text.Append(", ").Append(Which(LeftOut)).Append(" left out");
        }

        return Tokens > 0 ? text.Append(CultureInfo.InvariantCulture, $", {Tokens:N0} tokens").ToString() : text.ToString();
    }

    /// <summary>The report for a person: <see cref="Summary"/>, then each note with its pages.</summary>
    public IEnumerable<string> Lines() => [Summary(), .. Notes.Select(n => $"{Name}: {n}")];

    /// <summary>
    /// The report as JSON: <c>{"name", "format", "pages", "text_pages": "1-3", "image_pages": "4", "left_out": "9",
    /// "characters", "pixels", "tokens", "notes": [{"pages", "kind", "detail", "count"}]}</c> (what does not apply is left out).
    /// </summary>
    public JsonObject ToJson()
    {
        var json = new JsonObject { ["name"] = Name, ["format"] = Format, ["pages"] = PageCount };
        if (TextPages.Count > 0)
        {
            json["text_pages"] = DocumentPageRanges.Format(TextPages);
            json["characters"] = Characters;
        }

        if (ImagePages.Count > 0)
        {
            json["image_pages"] = DocumentPageRanges.Format(ImagePages);
            json["pixels"] = Pixels;
        }

        if (LeftOut.Count > 0)
        {
            json["left_out"] = DocumentPageRanges.Format(LeftOut);
        }

        if (Tokens > 0)
        {
            json["tokens"] = Tokens;
        }

        if (Notes.Count > 0)
        {
            json["notes"] = new JsonArray([.. Notes.Select(n => (JsonNode)new JsonObject
            {
                ["pages"] = DocumentPageRanges.Format(n.Pages), ["kind"] = n.Kind, ["detail"] = n.Detail, ["count"] = n.Count,
            })]);
        }

        return json;
    }

    private static string Which(IReadOnlyList<int> pages) => $"{(pages.Count == 1 ? "page" : "pages")} {DocumentPageRanges.Format(pages)}";
}
