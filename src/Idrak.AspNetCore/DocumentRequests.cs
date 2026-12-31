// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;
using Microsoft.AspNetCore.Http;

namespace Idrak.AspNetCore;

/// <summary>
/// How the chat endpoints take documents (<see cref="CompletionsApiOptions.Documents"/>, <see cref="ChatApiOptions.Documents"/>):
/// how many one request may hold, how large each may be, and how their pages are read (<see cref="Input"/>, whose limits a
/// request may lower and never raise). Any format <see cref="DocumentFormats"/> has registered is one, known by its bytes;
/// an app registers PDF by referencing Idrak.Data.
/// </summary>
public sealed class DocumentRequestOptions
{
    /// <summary>The most pages of one request's documents unless set, here or by <see cref="DocumentInputOptions.MaxPagesVariable"/>.</summary>
    public const int DefaultMaxPages = 100;

    /// <summary>The most characters of one request's documents unless set, here or by <see cref="DocumentInputOptions.MaxCharactersVariable"/>.</summary>
    public const long DefaultMaxCharacters = 2_000_000;

    /// <summary>The most pixels of one request's page pictures unless set, here or by <see cref="DocumentInputOptions.MaxTotalPixelsVariable"/>: 2^28.</summary>
    public const long DefaultMaxTotalPixels = 1L << 28;

    /// <summary>The most seconds one request's documents are read for unless set, here or by <see cref="DocumentInputOptions.MaxSecondsVariable"/>.</summary>
    public const int DefaultMaxSeconds = 60;

    /// <summary>The most documents one request may hold (4 unless set; 0: none are taken); more is a 400.</summary>
    public int MaxDocuments { get; set; } = 4;

    /// <summary>The largest document file in bytes (32 MB unless set); a larger one is a 413, known before its base64 is decoded.</summary>
    public long MaxBytes { get; set; } = 32L * 1024 * 1024;

    /// <summary>
    /// How documents are read: the library's defaults with limits a server needs where none was set (<see cref="DefaultMaxPages"/>
    /// pages, <see cref="DefaultMaxCharacters"/> characters, <see cref="DefaultMaxTotalPixels"/> pixels,
    /// <see cref="DefaultMaxSeconds"/> seconds), and a context window that grows to the model's own for a request that gives
    /// none (<see cref="DocumentInputOptions.MaxContext"/>). A request's <c>document_options</c> go over them; a page picture
    /// is not counted in <see cref="ImageInputOptions.MaxImages"/>, these limits bound it.
    /// </summary>
    public DocumentInputOptions Input { get; set; } = Limited(new DocumentInputOptions());

    // The limits no variable set, at the server's defaults (a variable's 0 is no limit, asked for).
    private static DocumentInputOptions Limited(DocumentInputOptions options)
    {
        static bool Set(string variable) => !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(variable));

        return options with
        {
            MaxPages = Set(DocumentInputOptions.MaxPagesVariable) ? options.MaxPages : DefaultMaxPages,
            MaxCharacters = Set(DocumentInputOptions.MaxCharactersVariable) ? options.MaxCharacters : DefaultMaxCharacters,
            MaxTotalPixels = Set(DocumentInputOptions.MaxTotalPixelsVariable) ? options.MaxTotalPixels : DefaultMaxTotalPixels,
            MaxSeconds = Set(DocumentInputOptions.MaxSecondsVariable) ? options.MaxSeconds : DefaultMaxSeconds,
            MaxContext = Set(DocumentInputOptions.MaxContextVariable) ? options.MaxContext : int.MaxValue,
        };
    }
}

/// <summary>A document a server does not answer: the status, the error code and what to tell the client.</summary>
internal sealed class DocumentRefusedException(int status, string code, string message) : Exception(message)
{
    /// <summary>Larger than the server takes.</summary>
    public const string TooLarge = "document_too_large";

    /// <summary>Past the server's limits on pages, characters, pixels or time.</summary>
    public const string OverLimit = "document_over_limit";

    /// <summary>More than the model's context window holds (the code OpenAI-style clients know).</summary>
    public const string OverContext = "context_length_exceeded";

    /// <summary>Damaged, encrypted with another password, or of no registered format.</summary>
    public const string Invalid = "invalid_document";

    /// <summary>A setting that is not one, or that a request may not set.</summary>
    public const string BadOption = "invalid_document_options";

    /// <summary>Nothing of it can be given to this model.</summary>
    public const string Unsupported = "unsupported_content";

    public int Status { get; } = status;

    public string Code { get; } = code;
}

/// <summary>The checks every chat endpoint applies to a request's documents, and their reading into its messages.</summary>
internal static class DocumentRequests
{
    // The longest document name repeated in headings and messages.
    private const int LongestName = 200;

    /// <summary>
    /// The limits on what a request says it holds, before anything of it is decoded: the documents among its content parts
    /// (OpenAI-style file parts, <c>document</c> parts, data URLs of a registered document's media type) counted, and the
    /// size each one's base64 decodes to.
    /// </summary>
    /// <param name="messages">The request's messages, as they came.</param>
    /// <param name="options">The server's limits.</param>
    /// <exception cref="DocumentRefusedException">Too many, or one too large.</exception>
    public static void CheckEncoded(JsonNode? messages, DocumentRequestOptions options)
    {
        int count = 0;
        foreach (var message in messages as JsonArray ?? [])
        {
            CheckEncoded((message as JsonObject)?["content"], options, ref count);
        }
    }

    /// <summary>As <see cref="CheckEncoded(JsonNode?, DocumentRequestOptions)"/>, for the native chat API's messages.</summary>
    public static void CheckEncoded(IEnumerable<ChatApiMessage>? messages, DocumentRequestOptions options)
    {
        int count = 0;
        foreach (var message in messages ?? [])
        {
            foreach (string image in message.Images ?? [])
            {
                if (IsDocumentUrl(image))
                {
                    CheckEncoded(image, options, ref count);
                }
            }

            CheckEncoded(message.Content, options, ref count);
        }
    }

    private static void CheckEncoded(JsonNode? content, DocumentRequestOptions options, ref int count)
    {
        foreach (var part in content as JsonArray ?? [])
        {
            if (part is JsonObject json && Encoded(json) is { } text)
            {
                CheckEncoded(text, options, ref count);
            }
        }
    }

    private static void CheckEncoded(string text, DocumentRequestOptions options, ref int count)
    {
        long bytes;
        try
        {
            bytes = ChatDocument.DecodedBytes(text) - 3;                        // it holds at least so many: 3 a group of four, two of the last at most missing
        }
        catch (FormatException ex)
        {
            throw new DocumentRefusedException(400, DocumentRefusedException.Invalid, ex.Message);
        }

        CheckOne(++count, bytes, options);
    }

    // The base64 of a part that is a document, or null for any other.
    private static string? Encoded(JsonObject part)
    {
        static string? Text(JsonNode? node) => node is JsonValue v && v.TryGetValue(out string? text) ? text : null;

        switch (Text(part["type"]))
        {
            case "file":
                return Text((part["file"] as JsonObject)?["file_data"]);
            case ChatParts.Document:
                return Text(part["data"]);
            case "image_url":
                return CompletionsTranslation.ImageUrl(part) is { } url && IsDocumentUrl(url) ? url : null;
            default:
                return null;
        }
    }

    /// <summary>Whether <paramref name="text"/> is a data URL whose media type is a registered document format's (<c>data:application/pdf;base64,…</c>).</summary>
    public static bool IsDocumentUrl(string text)
    {
        // The header alone is looked at: a data URL that is not well formed is refused where it is read.
        var span = text.AsSpan().TrimStart();
        int comma;
        if (!span.StartsWith("data:", StringComparison.OrdinalIgnoreCase) || (comma = span[..Math.Min(span.Length, 256)].IndexOf(',')) < 0)
        {
            return false;
        }

        var header = span["data:".Length..comma];
        int semicolon = header.IndexOf(';');
        return IsDocumentType(semicolon < 0 ? header : header[..semicolon]);
    }

    private static bool IsDocumentType(ReadOnlySpan<char> mediaType)
    {
        mediaType = mediaType.Trim();
        foreach (string known in DocumentFormats.MediaTypes)
        {
            if (mediaType.Equals(known, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The limits on a form's files, before they are read into the request: those whose first bytes are a document's counted, and their sizes.</summary>
    /// <exception cref="DocumentRefusedException">Too many, or one too large.</exception>
    public static void Check(IFormCollection form, DocumentRequestOptions options)
    {
        int count = 0;
        foreach (var file in form.Files)
        {
            if (IsDocument(file))
            {
                CheckOne(++count, file.Length, options);
            }
        }
    }

    /// <summary>Whether an uploaded file is a document of a registered format, by its first bytes.</summary>
    public static bool IsDocument(IFormFile file)
    {
        byte[] head = ArrayPool<byte>.Shared.Rent(DocumentFormats.HeaderBytes);
        try
        {
            using var stream = file.OpenReadStream();
            int length = stream.ReadAtLeast(head.AsSpan(0, DocumentFormats.HeaderBytes), DocumentFormats.HeaderBytes, throwOnEndOfStream: false);
            return DocumentInput.IsDocument(head.AsSpan(0, length));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(head);
        }
    }

    /// <summary>
    /// The request with a document sent where an image goes (a base64 image, an uploaded or downloaded file) made a document
    /// part, and every document counted and held to the size the server takes.
    /// </summary>
    /// <exception cref="DocumentRefusedException">Too many, or one too large.</exception>
    public static ChatRequest Take(ChatRequest request, DocumentRequestOptions options)
    {
        int count = 0;
        List<ChatMessage>? messages = null;
        for (int m = 0; m < request.Messages.Count; m++)
        {
            var message = request.Messages[m];
            List<ChatPart>? parts = null;
            for (int p = 0; p < message.Parts.Count; p++)
            {
                var document = message.Parts[p] as ChatDocument;
                if (message.Parts[p] is ChatImage image && DocumentInput.IsDocument(image.Data.Span[..Math.Min(image.Data.Length, DocumentFormats.HeaderBytes)]))
                {
                    document = ChatDocument.FromImage(image);
                    (parts ??= [.. message.Parts])[p] = document;
                }

                if (document is not null)
                {
                    CheckOne(++count, document.Data.Length, options);
                }
            }

            if (parts is not null)
            {
                (messages ??= [.. request.Messages])[m] = message with { Parts = parts };
            }
        }

        return messages is null ? request : request with { Messages = messages };
    }

    private static void CheckOne(int count, long bytes, DocumentRequestOptions options)
    {
        if (count > options.MaxDocuments)
        {
            throw new DocumentRefusedException(400, DocumentRefusedException.OverLimit, options.MaxDocuments == 0 ? "This server takes no documents."
                : string.Create(CultureInfo.InvariantCulture, $"A request may hold {options.MaxDocuments} document{(options.MaxDocuments == 1 ? "" : "s")} at most on this server."));
        }

        if (options.MaxBytes > 0 && bytes > options.MaxBytes)
        {
            throw new DocumentRefusedException(413, DocumentRefusedException.TooLarge,
                string.Create(CultureInfo.InvariantCulture, $"Document {count} holds {bytes:N0} bytes or more; this server takes {options.MaxBytes:N0} at most."));
        }
    }

    /// <summary>A document's name as a client gave it, for headings and messages: its last segment, on one line, cut to a length; null when there is none.</summary>
    public static string? Name(string? given)
    {
        if (string.IsNullOrWhiteSpace(given))
        {
            return null;
        }

        var name = given.AsSpan(given.AsSpan().LastIndexOfAny('/', '\\') + 1).Trim();
        name = name[..Math.Min(name.Length, LongestName)];
        return name.IsEmpty ? null : string.Create(name.Length, name, static (into, from) =>
        {
            for (int i = 0; i < into.Length; i++)
            {
                into[i] = char.IsControl(from[i]) ? ' ' : from[i];
            }
        });
    }

    /// <summary>
    /// How this request's documents are read: the server's options with the request's own over them (<c>"document_options"</c>:
    /// a JSON object such as <c>{"pages": "1-3", "as": "images"}</c>, or its text in a form field; the keys are
    /// <see cref="DocumentInputSettings"/>, a limit only lowered), drawn grey when the request asks for grey images.
    /// </summary>
    /// <exception cref="DocumentRefusedException">Not an object of plain values, a setting that is not one, or a limit raised.</exception>
    public static DocumentInputOptions Reading(DocumentRequestOptions options, JsonNode? settings, bool grayscale)
    {
        var input = grayscale ? options.Input with { Draw = options.Input.Draw with { Colour = DocumentDrawColour.Grey } } : options.Input;
        try
        {
            if (settings is JsonValue text && text.TryGetValue(out string? written))
            {
                settings = string.IsNullOrWhiteSpace(written) ? null : JsonNode.Parse(written);
            }

            foreach (var (key, value) in ChatDocuments.Settings(settings))
            {
                input = DocumentInputSettings.WithRequest(input, key, value);
            }

            return input;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or JsonException)
        {
            throw new DocumentRefusedException(400, DocumentRefusedException.BadOption, $"document_options: {ex.Message}");
        }
    }

    /// <summary>
    /// The request with its documents' pages in their place, and what was given of each as JSON (<see cref="DocumentInputReport.ToJson"/>)
    /// for the answer; the request itself and null when it has none.
    /// </summary>
    /// <param name="request">The request.</param>
    /// <param name="model">The model that answers.</param>
    /// <param name="name">The name it is served by.</param>
    /// <param name="input">How its documents are read (<see cref="Reading"/>).</param>
    /// <param name="ownWindow">Whether the request gave its context window, which then stays as it is.</param>
    /// <param name="token">Ends the reading when the client goes.</param>
    /// <exception cref="DocumentRefusedException">A document past a limit or the context window, one that cannot be opened, or one the model can read nothing of.</exception>
    /// <exception cref="NotSupportedException">Another part the model does not take, before a document is read.</exception>
    public static async Task<(ChatRequest Request, JsonArray? Documents)> ReadAsync(ChatRequest request, IChatModel model, string name, DocumentInputOptions input, bool ownWindow, CancellationToken token)
    {
        if (!ChatDocuments.Any(request.Messages))
        {
            return (request, null);
        }

        ChatParts.ThrowIfUnsupported(model, ChatDocuments.Without(request), name);
        try
        {
            var (expanded, reports) = await ChatDocuments.ExpandAsync(model, request, ownWindow ? input with { MaxContext = 0 } : input, trusted: false, cancellationToken: token);
            return (expanded, new JsonArray([.. reports.Select(r => (JsonNode)r.ToJson())]));
        }
        catch (DocumentInputException ex)
        {
            throw new DocumentRefusedException(400, ex.Reason switch
            {
                DocumentInputException.OverContext => DocumentRefusedException.OverContext,
                DocumentInputException.OverLimit => DocumentRefusedException.OverLimit,
                _ => DocumentRefusedException.Unsupported,
            }, Worded(ex.Message));
        }
        catch (InvalidDataException ex)
        {
            throw new DocumentRefusedException(400, DocumentRefusedException.Invalid, DocumentFormats.Names.Any()
                ? Worded(ex.Message) : $"This server reads no documents: no document format is registered ({ex.Message})");
        }
        catch (ArgumentException ex)
        {
            throw new DocumentRefusedException(400, DocumentRefusedException.BadOption, ex.Message);
        }
    }

    // The library names its option for the password; here it is the request's.
    private static string Worded(string message) => message.Replace("DocumentOptions.Password", "document_options.password", StringComparison.Ordinal);
}
