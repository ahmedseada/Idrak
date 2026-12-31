// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A document in a message, as it was received: its file's bytes (a PDF, or any format <see cref="DocumentFormats"/> has
/// registered; never read here), its name, and the settings asked for with it (<see cref="DocumentInputSettings"/>: which
/// pages, as text or pictures). No model takes one as it is: <see cref="ChatDocuments.ExpandAsync"/> puts its pages' text
/// and pictures in its place before a request is answered.
/// </summary>
public sealed record ChatDocument : ChatPart
{
    private readonly byte[] _data;

    // Takes `data` as the document's own array, not a copy: callers pass an array nothing else holds.
    private ChatDocument(byte[] data, string? name, string? mediaType)
    {
        if (data.Length == 0)
        {
            throw new ArgumentException("A document needs its bytes; these are empty.", nameof(data));
        }

        _data = data;
        MediaType = string.IsNullOrWhiteSpace(mediaType) ? null : mediaType.Trim().ToLowerInvariant();
        Name = string.IsNullOrWhiteSpace(name) ? "document" : name.Trim();
        Hash = Convert.ToHexStringLower(SHA256.HashData(data));
    }

    // The bytes an image part already holds and has hashed.
    private ChatDocument(ChatImage image, string? name)
    {
        _data = image.Bytes;
        MediaType = image.MediaType;
        Name = string.IsNullOrWhiteSpace(name) ? "document" : name.Trim();
        Hash = image.Hash;
    }

    /// <inheritdoc />
    public override string Kind => ChatParts.Document;

    /// <summary>What the document is called in headings and messages (its file's name; "document" when it has none).</summary>
    public string Name { get; }

    /// <summary>The file's bytes, as received.</summary>
    public ReadOnlyMemory<byte> Data => _data;

    /// <summary>The media type as given ("application/pdf"), or null: the format is always decided by the bytes.</summary>
    public string? MediaType { get; }

    /// <summary>The SHA-256 of <see cref="Data"/>, 64 lowercase hex digits.</summary>
    public string Hash { get; }

    /// <summary>
    /// The settings asked for with the document, over the app's: <see cref="DocumentInputSettings"/> keys and values
    /// ("pages": "1-3"). A password among them is never written to JSON.
    /// </summary>
    public IReadOnlyList<KeyValuePair<string, string>> Settings { get; init; } = [];

    /// <summary>The document in the file at <paramref name="path"/>, called by the file's name.</summary>
    public static ChatDocument FromFile(string path, string? mediaType = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Document file not found: {path}", path);
        }

        byte[] data = File.ReadAllBytes(path);
        return data.Length > 0 ? new ChatDocument(data, Path.GetFileName(path), mediaType) : throw new ArgumentException($"The document file {path} is empty.", nameof(path));
    }

    /// <summary>The document <paramref name="data"/> holds (copied), called <paramref name="name"/>.</summary>
    public static ChatDocument FromBytes(ReadOnlySpan<byte> data, string? name = null, string? mediaType = null) => new(data.ToArray(), name, mediaType);

    /// <summary>
    /// The document <paramref name="image"/>'s bytes are, when a client sent one where an image goes
    /// (<see cref="DocumentInput.IsDocument"/> says so of its first bytes): they are shared, not copied.
    /// </summary>
    public static ChatDocument FromImage(ChatImage image, string? name = null)
    {
        ArgumentNullException.ThrowIfNull(image);
        return new ChatDocument(image, name);
    }

    /// <summary>The document in the next <paramref name="length"/> bytes of <paramref name="stream"/> (an upload whose length is known), read straight into its own array.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="length"/> is not positive.</exception>
    /// <exception cref="EndOfStreamException">The stream ends before <paramref name="length"/> bytes.</exception>
    public static ChatDocument FromStream(Stream stream, int length, string? name = null, string? mediaType = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        var data = GC.AllocateUninitializedArray<byte>(length);               // every byte is read over
        stream.ReadExactly(data);
        return new ChatDocument(data, name, mediaType);
    }

    /// <summary>
    /// The document in <paramref name="text"/>: a base64 data URL (<c>data:application/pdf;base64,JVBERi0…</c>, as OpenAI's
    /// file parts carry it), or its base64 alone.
    /// </summary>
    /// <exception cref="FormatException">Not base64, or a data URL that is not.</exception>
    public static ChatDocument FromBase64(string text, string? name = null) => Decode(text, name, null);

    // `mediaType` (a field beside the text) over the data URL's.
    internal static ChatDocument Decode(string text, string? name, string? mediaType)
    {
        ArgumentNullException.ThrowIfNull(text);
        var (named, rest) = Split(text);
        ReadOnlySpan<char> data = rest;
        data = data.Trim();
        int padding = data.EndsWith("==", StringComparison.Ordinal) ? 2 : data.EndsWith('=') ? 1 : 0;
        byte[] bytes = GC.AllocateUninitializedArray<byte>(Math.Max(0, data.Length / 4 * 3 - padding));   // its exact size, but for white space within the text
        if (!Convert.TryFromBase64Chars(data, bytes, out int length))
        {
            throw new FormatException($"The document's base64 does not decode: {Shorten(text)}");
        }

        return length == 0 ? throw new FormatException("The document holds no bytes.") : new ChatDocument(length == bytes.Length ? bytes : bytes[..length], name, mediaType ?? named);
    }

    /// <summary>The most bytes the base64 of <paramref name="text"/> (a data URL's, or the text itself) decodes to, known before decoding it: what a size limit checks.</summary>
    public static long DecodedBytes(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return Split(text).Data.Length / 4L * 3 + 3;
    }

    /// <summary>The media type a data URL names ("application/pdf"), in lower case; null when it names none or <paramref name="text"/> is no data URL.</summary>
    public static string? MediaTypeOf(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return text.AsSpan().TrimStart().StartsWith("data:", StringComparison.OrdinalIgnoreCase) ? Split(text).MediaType : null;
    }

    // A data URL's media type and its base64, or all of a text that is no data URL.
    private static (string? MediaType, TextFrom Data) Split(string text)
    {
        var span = text.AsSpan();
        int start = span.Length - span.TrimStart().Length;
        if (!span[start..].StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            return (null, new TextFrom(text, start));
        }

        int comma = text.IndexOf(',', start);
        if (comma < 0)
        {
            throw new FormatException($"Not a data URL (data:application/pdf;base64,...): {Shorten(text)}");
        }

        string[] header = text[(start + 5)..comma].Split(';', StringSplitOptions.TrimEntries);
        return header.Skip(1).Contains("base64", StringComparer.OrdinalIgnoreCase)
            ? (header[0].Length == 0 ? null : header[0].ToLowerInvariant(), new TextFrom(text, comma + 1))
            : throw new FormatException($"A document's data URL must be base64 (data:application/pdf;base64,...): {Shorten(text)}");
    }

    // The rest of a string from a place on, without copying it (a span cannot be in a tuple).
    private readonly record struct TextFrom(string Whole, int Start)
    {
        public int Length => Whole.Length - Start;

        public static implicit operator ReadOnlySpan<char>(TextFrom text) => text.Whole.AsSpan(text.Start);
    }

    /// <summary>The document as a base64 data URL (<c>data:application/pdf;base64,…</c>; application/octet-stream when the media type is unknown).</summary>
    public string ToDataUrl() => $"data:{MediaType ?? "application/octet-stream"};base64,{Convert.ToBase64String(_data)}";

    /// <summary>The app's <paramref name="options"/> with the document's own <see cref="Settings"/> over them; <paramref name="trusted"/>: false for a request from outside (<see cref="DocumentInputSettings.WithRequest"/>).</summary>
    /// <exception cref="ArgumentException">A setting that is not one, or not allowed.</exception>
    public DocumentInputOptions OptionsOver(DocumentInputOptions options, bool trusted = true)
    {
        ArgumentNullException.ThrowIfNull(options);
        foreach (var (key, value) in Settings)
        {
            options = trusted ? DocumentInputSettings.With(options, key, value) : DocumentInputSettings.WithRequest(options, key, value);
        }

        return options;
    }

    /// <summary>Two documents are equal when their bytes, names and settings are.</summary>
    public bool Equals(ChatDocument? other) => other is not null && string.Equals(Hash, other.Hash, StringComparison.Ordinal)
        && string.Equals(Name, other.Name, StringComparison.Ordinal) && Settings.SequenceEqual(other.Settings);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Hash, Name);

    /// <summary>The name, size and the start of the hash: "report.pdf, 12345 bytes, sha256 3f2a9c1b…".</summary>
    public override string ToString() => $"{Name}, {_data.Length} bytes, sha256 {Hash[..8]}…";

    private static string Shorten(string text) => text.Length <= 48 ? text : text[..48] + "…";
}

// "document": a document's bytes as base64, with its name and settings (never its password).
internal sealed class ChatDocumentKind : IChatPartKind
{
    public string Name => ChatParts.Document;

    public string Summary => "a document's bytes as base64, with its name: {\"type\": \"document\", \"name\": …, \"media_type\": …, \"data\": …}";

    public void Write(ChatPart part, JsonObject json)
    {
        var document = part as ChatDocument ?? throw new ArgumentException($"The '{Name}' kind writes {nameof(ChatDocument)} parts, not {part.GetType().Name}.", nameof(part));
        json["name"] = document.Name;
        if (document.MediaType is { } mediaType)
        {
            json["media_type"] = mediaType;
        }

        json["data"] = Convert.ToBase64String(document.Data.Span);
        JsonObject? settings = null;
        foreach (var (key, value) in document.Settings)
        {
            if (!key.Equals("password", StringComparison.OrdinalIgnoreCase))
            {
                (settings ??= [])[key] = value;
            }
        }

        if (settings is not null)
        {
            json["settings"] = settings;
        }
    }

    public ChatPart Read(JsonObject json)
    {
        if (json["data"] is not JsonValue v || !v.TryGetValue(out string? data) || data.Length == 0)
        {
            throw new FormatException("A document part needs its bytes as base64 in \"data\".");
        }

        return ChatDocument.Decode(data, (string?)json["name"], (string?)json["media_type"]) with { Settings = ChatDocuments.Settings(json["settings"]) };
    }
}

/// <summary>
/// The documents of a chat request turned into what the model reads: each <see cref="ChatDocument"/> replaced by its pages'
/// text and pictures (<see cref="DocumentInput"/>), measured page by page against the model's context window
/// (<see cref="IChatModel.PromptSizeAsync"/>), so a document that does not fit is refused saying how many of its pages do,
/// and no part of it is ever cut from the prompt unsaid.
/// </summary>
/// <example><code>
/// var message = new ChatMessage("user", [ChatDocument.FromFile("report.pdf"), new ChatText("Summarize the report.")]);
/// var (request, reports) = await ChatDocuments.ExpandAsync(chat, new ChatRequest([message]));
/// var reply = await chat.ChatAsync(request);
/// </code></example>
public static class ChatDocuments
{
    // The text every measured message holds beside a page's parts, so no template meets an empty message.
    private const string Probe = ".";

    /// <summary>Whether a message of <paramref name="messages"/> holds a document.</summary>
    public static bool Any(IReadOnlyList<ChatMessage> messages)
    {
        ArgumentNullException.ThrowIfNull(messages);
        foreach (var message in messages)
        {
            foreach (var part in message.Parts)
            {
                if (part is ChatDocument)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>Settings from a JSON object (<c>{"pages": "1-3", "dpi": 200}</c>), each value as text; none for null.</summary>
    /// <exception cref="FormatException">Not an object of plain values.</exception>
    public static IReadOnlyList<KeyValuePair<string, string>> Settings(JsonNode? json)
    {
        if (json is null)
        {
            return [];
        }

        if (json is not JsonObject settings)
        {
            throw new FormatException("Document settings are an object of names and values, such as {\"pages\": \"1-3\"}.");
        }

        var list = new List<KeyValuePair<string, string>>(settings.Count);
        foreach (var (key, value) in settings)
        {
            list.Add(KeyValuePair.Create(key, value switch
            {
                JsonValue v when v.TryGetValue(out string? text) => text,
                JsonValue v when v.TryGetValue(out bool on) => on ? "on" : "off",
                JsonValue v => v.ToJsonString(),                              // a number, as it is written
                _ => throw new FormatException($"The document setting '{key}' is a plain value, not {value?.ToJsonString() ?? "null"}."),
            }));
        }

        return list;
    }

    /// <summary>
    /// <paramref name="request"/> with every document of its messages replaced by its pages, and a report of each document in
    /// order. The limits of <paramref name="options"/> hold for the request's documents together. The request itself is
    /// returned when it has none.
    /// </summary>
    /// <param name="model">The model that will answer: whether it reads pictures, and its context window.</param>
    /// <param name="request">The request.</param>
    /// <param name="options">How documents are read, each document's own <see cref="ChatDocument.Settings"/> over it; null: the defaults.</param>
    /// <param name="trusted">Whether a document's settings come from the app itself; false for a request from outside (<see cref="DocumentInputSettings.WithRequest"/>).</param>
    /// <param name="progress">Told after each page.</param>
    /// <param name="cancellationToken">Stops at once; a page being read then ends on its own, unused.</param>
    /// <exception cref="DocumentInputException">A document past a limit or the context window, or one the model can read nothing of.</exception>
    /// <exception cref="InvalidDataException">A document that cannot be opened: no registered format, damaged, or a password that does not open it.</exception>
    /// <exception cref="ArgumentException">A setting that is not one, or pages the document does not have.</exception>
    public static async Task<(ChatRequest Request, IReadOnlyList<DocumentInputReport> Reports)> ExpandAsync(IChatModel model, ChatRequest request, DocumentInputOptions? options = null,
        bool trusted = true, IProgress<DocumentInputProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(request);
        if (!Any(request.Messages))
        {
            return (request, []);
        }

        options ??= new DocumentInputOptions();
        var reports = new List<DocumentInputReport>();
        var budget = new Budget();
        var messages = new List<ChatMessage>(request.Messages.Count);
        var asked = request.Options ?? new GenerationOptions();
        var rest = Without(request) with { Options = options.MaxContext > asked.NumCtx ? asked with { NumCtx = options.MaxContext } : request.Options };   // measured against the widest window it may get
        foreach (var message in request.Messages)
        {
            if (!message.Parts.Any(static p => p is ChatDocument))
            {
                messages.Add(message);
                continue;
            }

            var parts = new List<ChatPart>(message.Parts.Count + 4);
            foreach (var part in message.Parts)
            {
                if (part is not ChatDocument document)
                {
                    parts.Add(part);
                    continue;
                }

                var own = document.OptionsOver(options, trusted);
                var content = await ReadAsync(token => DocumentInput.Open(document.Data, document.Name, own), document.Name, own, model, rest, budget, progress, cancellationToken).ConfigureAwait(false);
                parts.AddRange(content.Parts);
                reports.Add(content.Report);
            }

            messages.Add(message with { Parts = parts });
        }

        request = request with { Messages = messages };
        if (options.MaxContext > asked.NumCtx && budget.Room is { } room)
        {
            // As wide as its pages and its answer need, not the whole window: the cache is sized by it.
            long needed = room.Around.Tokens + budget.Tokens + (asked.NumPredict > 0 ? asked.NumPredict : asked.NumCtx);
            request = request with { Options = asked with { NumCtx = Math.Max(asked.NumCtx, (int)Math.Min(room.Around.Context, needed)) } };
        }

        return (request, reports);
    }

    /// <summary><paramref name="request"/> without its documents: what they go into.</summary>
    public static ChatRequest Without(ChatRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return Any(request.Messages)
            ? request with { Messages = [.. request.Messages.Select(static m => m.Parts.Any(static p => p is ChatDocument) ? m with { Parts = [.. m.Parts.Where(static p => p is not ChatDocument)] } : m)] }
            : request;
    }

    /// <summary>
    /// The pages of open documents that go into one request, each document as a message's parts, measured against what
    /// <paramref name="around"/> (the request they go into, without them) leaves of the context window of <paramref name="model"/>.
    /// The limits of a document's options count what the documents before it took.
    /// </summary>
    /// <param name="inputs">The documents, each with its options (<see cref="DocumentInputOptions.ReadsPictures"/> is narrowed to what the model takes). They stay the caller's to dispose.</param>
    /// <param name="model">The model that will answer.</param>
    /// <param name="around">The request the parts go into: its messages, tools and options, without the documents.</param>
    /// <param name="progress">Told after each page.</param>
    /// <param name="cancellationToken">Stops between pages.</param>
    /// <returns>The content of each document, in order.</returns>
    /// <exception cref="DocumentInputException">Past a limit or the context window, or a document nothing of which can be given.</exception>
    public static async Task<IReadOnlyList<DocumentInputContent>> ReadAsync(IReadOnlyList<DocumentInput> inputs, IChatModel model, ChatRequest around, IProgress<DocumentInputProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(around);
        var budget = new Budget();
        var contents = new DocumentInputContent[inputs.Count];
        for (int i = 0; i < contents.Length; i++)
        {
            var input = inputs[i];
            contents[i] = await ReadAsync(_ => input.With(input.Options), input.Name, input.Options, model, around, budget, progress, cancellationToken).ConfigureAwait(false);
        }

        return contents;
    }

    // What the documents of one request have used of its limits, together.
    private sealed class Budget
    {
        public bool Measured { get; set; }

        public long Pages { get; set; }

        public long Characters { get; set; }

        public long Pixels { get; set; }

        // What the pages given take of the context window.
        public long Tokens { get; set; }

        public TimeSpan Spent { get; set; }

        // The tokens left for documents and the context window; null when the model does not know.
        public (long Left, ChatPromptSize Around, long Answer)? Room { get; set; }

        public int Base { get; set; }
    }

    private static async Task<DocumentInputContent> ReadAsync(Func<CancellationToken, DocumentInput> open, string name, DocumentInputOptions options, IChatModel model, ChatRequest around, Budget budget,
        IProgress<DocumentInputProgress>? progress, CancellationToken cancellationToken)
    {
        if (!budget.Measured)
        {
            budget.Measured = true;
            if (await model.PromptSizeAsync(around, cancellationToken).ConfigureAwait(false) is { } size)
            {
                long answer = options.AnswerTokens ?? Math.Min(around.Options is { NumPredict: > 0 and var asked } ? asked : int.MaxValue, size.Context / 8);
                budget.Room = (size.Left - Math.Max(1, answer), size, answer);
                budget.Base = (await model.PromptSizeAsync(Alone(around, []), cancellationToken).ConfigureAwait(false))?.Tokens ?? 0;
            }
        }

        options = options with
        {
            ReadsPictures = options.ReadsPictures && model.PartKinds.Contains(ChatParts.Image),
            MaxPages = (int)Remaining(name, options.MaxPages, budget.Pages, "pages", "max_pages"),
            MaxCharacters = Remaining(name, options.MaxCharacters, budget.Characters, "characters", "max_characters"),
            MaxTotalPixels = Remaining(name, options.MaxTotalPixels, budget.Pixels, "pixels", "max_total_pixels"),
        };

        // Under a time limit each step runs on a worker, so a page that takes too long is waited for no longer; the
        // document is then closed when that step ends.
        TimeSpan? limit = options.MaxSeconds > 0 ? TimeSpan.FromSeconds(options.MaxSeconds) : null;
        var reading = new Steps(name, limit, budget, cancellationToken);
        DocumentInput? opened = null, input = null;
        IEnumerator<DocumentInputPage>? pages = null;
        try
        {
            opened = await reading.RunAsync(() => open(cancellationToken), 0).ConfigureAwait(false);
            input = opened.With(options);
            pages = input.Read(cancellationToken).GetEnumerator();
            var made = new DocumentInputContentBuilder(input);
            progress?.Report(new DocumentInputProgress(name, 0, input.SelectedCount));
            string? full = null;
            while (await reading.RunAsync(pages.MoveNext, made.Given).ConfigureAwait(false))
            {
                var page = pages.Current;
                long tokens = 0;
                if (full is not null)
                {
                    made.LeaveOut(page, full);
                }
                else
                {
                    if (!page.LeftOut && budget.Room is { } room)
                    {
                        var parts = await reading.RunAsync(() => made.PartsOf(page), made.Given).ConfigureAwait(false);   // a picture is encoded here
                        tokens = Math.Max(0, ((await model.PromptSizeAsync(Alone(around, parts), cancellationToken).ConfigureAwait(false))?.Tokens ?? budget.Base) - budget.Base);
                        if (tokens > room.Left)
                        {
                            full = Full(input, page, made, tokens, room, options);
                            made.LeaveOut(page, full);
                            progress?.Report(new DocumentInputProgress(name, made.Seen, input.SelectedCount));
                            continue;
                        }

                        budget.Room = (room.Left - tokens, room.Around, room.Answer);
                        budget.Tokens += tokens;
                    }

                    made.Add(page, tokens);
                }

                progress?.Report(new DocumentInputProgress(name, made.Seen, input.SelectedCount));
            }

            var content = made.Finish();
            budget.Pages += content.Report.Given;
            budget.Characters += content.Report.Characters;
            budget.Pixels += content.Report.Pixels;
            return content;
        }
        finally
        {
            reading.Close(pages, input, opened);
        }
    }

    // A user message of a page's parts alone, with the request's settings: its size less that of the message without them
    // is what the page takes.
    private static ChatRequest Alone(ChatRequest around, IReadOnlyList<ChatPart> parts) =>
        around with { Messages = [new ChatMessage("user", [.. parts, new ChatText(Probe)])], Tools = null };

    private static long Remaining(string name, long limit, long used, string what, string setting) =>
        limit == 0 ? 0 : used < limit ? limit - used
        : throw new DocumentInputException(DocumentInputException.OverLimit, $"{name}: the documents before it took all of the {limit.ToString("N0", CultureInfo.InvariantCulture)} {what} given ({setting}).");

    // A page that does not fit the context window: the document refused, saying what fits; or why it is left out.
    private static string Full(DocumentInput input, DocumentInputPage page, DocumentInputContentBuilder made, long tokens, (long Left, ChatPromptSize Around, long Answer) room, DocumentInputOptions options)
    {
        static string N(long value) => value.ToString("N0", CultureInfo.InvariantCulture);

        string window = $"the context window of {N(room.Around.Context)} tokens ({N(room.Around.Tokens)} taken by the rest of the conversation, {N(room.Answer)} kept for the answer)";
        if (options.OverLimit == DocumentOverLimit.LeaveOut)
        {
            return $"past {window}";
        }

        string which = $"page {page.Number.ToString(CultureInfo.InvariantCulture)}";
        if (made.Given == 0)
        {
            throw new DocumentInputException(DocumentInputException.OverContext, $"{input.Name}: {which} alone takes {N(tokens)} tokens and {N(Math.Max(0, room.Left))} are left of {window}: use a larger context window"
                + (page.Picture is null ? "." : ", or a smaller picture (longest_side, dpi)."));
        }

        // The whole of it, by what the pages measured take.
        long whole = (long)Math.Ceiling((made.Tokens + tokens) / (double)(made.Given + 1) * input.SelectedCount);
        throw new DocumentInputException(DocumentInputException.OverContext, $"{input.Name}: of the {N(input.SelectedCount)} pages asked for, {input.FirstPages(made.Seen)} {(made.Given == 1 ? "fits" : "fit")} "
            + $"{window} and {which} does not; all would take about {N(whole)} tokens: choose fewer pages or use a larger context window.", made.Given);
    }

    // The steps of reading one document, each waited for no longer than the time left.
    private sealed class Steps(string name, TimeSpan? limit, Budget budget, CancellationToken cancellationToken)
    {
        private Task? _abandoned;

        public async ValueTask<T> RunAsync<T>(Func<T> step, int given)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (limit is not { } most)
            {
                return step();
            }

            var left = most - budget.Spent;
            if (left <= TimeSpan.Zero)
            {
                throw Slow(most, given);
            }

            long start = Stopwatch.GetTimestamp();
            var work = Task.Run(step, CancellationToken.None);
            try
            {
                return await work.WaitAsync(left, cancellationToken).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                _abandoned = work;
                throw Slow(most, given);
            }
            catch (OperationCanceledException)
            {
                _abandoned = work;
                throw;
            }
            finally
            {
                budget.Spent += Stopwatch.GetElapsedTime(start);
            }
        }

        // Everything read with is closed now, or when a step no one waits for any more ends (its own failure is then nobody's).
        public void Close(params IDisposable?[] held)
        {
            if (_abandoned is not { } step)
            {
                All(held);
                return;
            }

            step.ContinueWith(static (done, state) =>
            {
                _ = done.Exception;
                (done as Task<DocumentInput>)?.ContinueWith(static opened => opened.Result.Dispose(), CancellationToken.None, TaskContinuationOptions.OnlyOnRanToCompletion | TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
                All((IDisposable?[])state!);
            }, held, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        }

        private static void All(IDisposable?[] held)
        {
            foreach (var one in held)
            {
                one?.Dispose();
            }
        }

        private DocumentInputException Slow(TimeSpan most, int given) => new(DocumentInputException.OverLimit,
            $"{name}: reading it took longer than {most.TotalSeconds.ToString("0", CultureInfo.InvariantCulture)} seconds (max_seconds)"
            + (given == 0 ? "." : $": {given.ToString("N0", CultureInfo.InvariantCulture)} of its pages were read; choose fewer pages."), given);
    }
}
