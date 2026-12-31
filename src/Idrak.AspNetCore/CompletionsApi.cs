// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Idrak.Inference;

namespace Idrak.AspNetCore;

/// <summary>
/// Settings of <see cref="CompletionsApiEndpoints.MapCompletionsApi"/>: chat models served besides the engine's, and
/// embedding models for <c>/embeddings</c>.
/// </summary>
public sealed class CompletionsApiOptions
{
    internal Dictionary<string, IChatModel> ChatModels { get; } = new(StringComparer.Ordinal);
    internal Dictionary<string, IEmbedder> Embedders { get; } = new(StringComparer.Ordinal);
    internal ImageInputOptions ImageSettings { get; } = new();
    internal DocumentRequestOptions DocumentSettings { get; } = new();
    internal Dictionary<string, GenerationOptions> TextDefaultOptions { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// How <c>/chat/completions</c> and <c>/chat/upload</c> take images (<see cref="ImageInputOptions"/>: the most per
    /// request, and whether http(s) image URLs are downloaded; data URLs only unless allowed).
    /// </summary>
    public CompletionsApiOptions Images(Action<ImageInputOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        configure(ImageSettings);
        return this;
    }

    /// <summary>
    /// How <c>/chat/completions</c> and <c>/chat/upload</c> take documents (<see cref="DocumentRequestOptions"/>: the most per
    /// request, the largest, and how their pages are read).
    /// </summary>
    public CompletionsApiOptions Documents(Action<DocumentRequestOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        configure(DocumentSettings);
        return this;
    }

    /// <summary>Serves <paramref name="model"/> as <paramref name="name"/> on <c>/chat/completions</c> (in addition to the engine's chat models).</summary>
    public CompletionsApiOptions ChatModel(string name, IChatModel model)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ChatModels[name] = model ?? throw new ArgumentNullException(nameof(model));
        return this;
    }

    /// <summary>
    /// The generation options a <c>/completions</c> request to the model <paramref name="name"/> starts from, the request's
    /// own fields set over them (by default <see cref="CompletionsTranslation.Options(JsonObject)"/>'s: the library's, with
    /// repeat_penalty 1): for example a server's beam settings for an encoder-decoder, which the wire format has no field
    /// for (a request may still give num_beams, length_penalty and early_stopping).
    /// </summary>
    public CompletionsApiOptions TextDefaults(string name, GenerationOptions defaults)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        TextDefaultOptions[name] = defaults ?? throw new ArgumentNullException(nameof(defaults));
        return this;
    }

    /// <summary>Serves <paramref name="embedder"/> as <paramref name="name"/> on <c>/embeddings</c>.</summary>
    public CompletionsApiOptions Embeddings(string name, IEmbedder embedder)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Embedders[name] = embedder ?? throw new ArgumentNullException(nameof(embedder));
        return this;
    }
}

/// <summary>
/// The OpenAI-style API (named by its wire format): <c>GET /models</c>, <c>POST /chat/completions</c> (streaming as
/// server-sent events, tool calls, images as <c>image_url</c> content parts, documents as <c>file</c> parts), <c>POST /chat/upload</c> (the same answer
/// for a <c>multipart/form-data</c> form with image or document files and a prompt), <c>POST /completions</c> (raw text) and
/// <c>POST /embeddings</c>, over the text and chat models of the <see cref="InferenceEngine"/> registered by
/// <c>AddIdrak()</c> and the models given in <see cref="CompletionsApiOptions"/>. The request's <c>model</c> selects the
/// model by name; when only one chat model is served, any name selects it. Errors are
/// <c>{"error": {"message", "type", "code"}}</c> with 400 (bad input, or a part the model does not take: an image for a
/// text-only model, a document that is damaged or past a limit), 404 (unknown model), 413 (a request larger than the host allows), 415 (an upload that is not a
/// form), 503 (queue full) or 504 (timeout).
/// </summary>
public static class CompletionsApiEndpoints
{
    /// <summary>Maps the endpoints under <paramref name="route"/> (usually "/v1").</summary>
    public static RouteGroupBuilder MapCompletionsApi(this IEndpointRouteBuilder app, string route = "/v1", Action<CompletionsApiOptions>? configure = null)
    {
        var settings = new CompletionsApiOptions();
        configure?.Invoke(settings);
        var group = app.MapGroup(route);
        group.MapGet("/models", (HttpContext http) => Models(http, settings)).WithName("CompletionsModels");
        group.MapPost("/chat/completions", (HttpContext http, CancellationToken token) => ChatCompletions(http, settings, token)).WithName("ChatCompletions");
        group.MapPost("/chat/upload", (HttpContext http, CancellationToken token) => ChatUpload(http, settings, token)).WithName("ChatUpload");
        group.MapPost("/completions", (HttpContext http, CancellationToken token) => Completions(http, settings, token)).WithName("Completions");
        group.MapPost("/embeddings", (HttpContext http, CancellationToken token) => Embeddings(http, settings, token)).WithName("Embeddings");
        return group;
    }

    // ------------------------------------------------------------------ /models

    private static IResult Models(HttpContext http, CompletionsApiOptions settings)
    {
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var names = (Engine(http)?.Names ?? []).Concat(settings.ChatModels.Keys).Concat(settings.Embedders.Keys).Distinct(StringComparer.Ordinal);
        var data = new JsonArray();
        foreach (string name in names)
        {
            data.Add(new JsonObject { ["id"] = name, ["object"] = "model", ["created"] = created, ["owned_by"] = "idrak" });
        }

        return JsonResult(new JsonObject { ["object"] = "list", ["data"] = data });
    }

    // ------------------------------------------------------------------ /chat/completions

    private static async Task<IResult> ChatCompletions(HttpContext http, CompletionsApiOptions settings, CancellationToken token)
    {
        JsonObject body;
        ChatRequest request;
        DocumentInputOptions reading;
        try
        {
            body = await ReadBody(http, token);
            DocumentRequests.CheckEncoded(body["messages"], settings.DocumentSettings);      // before anything is decoded or downloaded
            reading = DocumentRequests.Reading(settings.DocumentSettings, body["document_options"], (bool?)body["grayscale"] == true);
            await ImageRequests.ResolveUrls(body, settings.ImageSettings, token);
            request = DocumentRequests.Take(CompletionsTranslation.Chat(body), settings.DocumentSettings);
            request = ImageRequests.WithVisionOptions(ImageRequests.Check(request, settings.ImageSettings, (bool?)body["grayscale"] == true), body["vision_options"]);
            request = ImageRequests.WithImageTransforms(request, body["image_transforms"]);
        }
        catch (DocumentRefusedException ex)
        {
            return Error(ex.Status, ex.Message, ex.Code);
        }
        catch (Exception ex) when (ex is ArgumentException or JsonException or InvalidOperationException or FormatException)
        {
            return Error(400, ex.Message);
        }
        catch (BadHttpRequestException ex)
        {
            return Error(ex.StatusCode, ex.Message, ex.StatusCode == 413 ? "request_too_large" : null);
        }

        return await Answer(http, settings, (string?)body["model"], request, reading, (bool?)body["stream"] == true,
            (bool?)body["stream_options"]?["include_usage"] == true, token, body);
    }

    // POST /chat/upload: a multipart/form-data form (image and document files, prompt, system, stream, max_tokens, temperature,
    // grayscale, vision_options (a JSON object), image_transforms (a pipeline), document_options (a JSON object), model, and the other options of /chat/completions by the same names) answered as /chat/completions.
    private static async Task<IResult> ChatUpload(HttpContext http, CompletionsApiOptions settings, CancellationToken token)
    {
        if (!http.Request.HasFormContentType)
        {
            return Error(415, "POST a multipart/form-data form: image or file (one or more images or documents), prompt (text), and optionally system, stream, "
                + "max_tokens, temperature, grayscale, vision_options (a JSON object), image_transforms (such as grayscale,max_width=1024,contrast=1.5), "
                + "document_options (a JSON object such as {\"pages\": \"1-3\"}) and model. JSON requests go to /chat/completions.", "unsupported_media_type");
        }

        IFormCollection form;
        ChatRequest request;
        DocumentInputOptions reading;
        bool stream, usage;
        try
        {
            form = await http.Request.ReadFormAsync(token);
            DocumentRequests.Check(form, settings.DocumentSettings);
            reading = DocumentRequests.Reading(settings.DocumentSettings, form["document_options"].FirstOrDefault() is { } documentOptions ? JsonValue.Create(documentOptions) : null, Flag(form, "grayscale"));
            (request, stream, usage) = await CompletionsTranslation.Upload(form, token);
            request = ImageRequests.WithVisionOptions(ImageRequests.Check(request, settings.ImageSettings, Flag(form, "grayscale")), form["vision_options"].FirstOrDefault() is { } visionOptions ? JsonValue.Create(visionOptions) : null);
            request = ImageRequests.WithImageTransforms(request, form["image_transforms"].FirstOrDefault() is { } transforms ? JsonValue.Create(transforms) : null);
        }
        catch (DocumentRefusedException ex)
        {
            return Error(ex.Status, ex.Message, ex.Code);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or FormatException)
        {
            return Error(400, ex.Message);
        }
        catch (BadHttpRequestException ex)
        {
            return Error(ex.StatusCode, ex.Message, ex.StatusCode == 413 ? "request_too_large" : null);
        }
        catch (InvalidDataException ex)
        {
            // The form reader's limits (FormOptions) are this exception too; anything else is a malformed form.
            return ex.Message.Contains("limit", StringComparison.OrdinalIgnoreCase)
                ? Error(413, $"The form is larger than this server takes: {ex.Message}", "request_too_large")
                : Error(400, $"The form is not valid multipart/form-data: {ex.Message}");
        }
        catch (IOException ex)
        {
            return Error(400, $"The form is not valid multipart/form-data: {ex.Message}");
        }

        return await Answer(http, settings, form["model"].FirstOrDefault(), request, reading, stream, usage, token);
    }

    // A form field as true or false (absent or empty: false).
    internal static bool Flag(IFormCollection form, string key) => form[key].FirstOrDefault()?.Trim().ToLowerInvariant() switch
    {
        null or "" or "false" or "0" or "no" or "off" => false,
        "true" or "1" or "yes" or "on" => true,
        var other => throw new ArgumentException($"{key}: true or false, not '{other}'."),
    };

    // A chat request answered by the model named (or the only one): one chat.completion object, or chat.completion.chunk
    // events then [DONE] when streamed. Its documents are read as `reading` says before that; what was given of each is in the
    // answer's "documents" (the first event's when streamed).
    private static async Task<IResult> Answer(HttpContext http, CompletionsApiOptions settings, string? asked, ChatRequest request, DocumentInputOptions reading, bool stream, bool usage,
        CancellationToken token, JsonObject? body = null)
    {
        var engine = Engine(http);
        string? name = Pick(asked, settings.ChatModels.Keys.Concat(ChatNames(engine)));
        if (name is null)
        {
            return asked is not null && engine is not null && engine.TryGetModel<ITextModel>(asked, out _)
                ? Error(400, $"'{asked}' answers prompts, not conversations (a text model without a chat template, such as an encoder-decoder); use /completions.",
                    "unsupported_model")
                : Error(404, $"The model '{asked}' is not served; GET /models lists the models.", "model_not_found");
        }

        IChatModel model = settings.ChatModels.TryGetValue(name, out var extra) ? extra : engine!.Model<IChatModel>(name);
        if (body is not null && model.RecommendedSampling is { } recommended)
        {
            // The values the body does not give: the model's recommended sampling over the API's defaults (the body's own win).
            request = request with { Options = CompletionsTranslation.Options(body, recommended.ApplyTo(new GenerationOptions { RepeatPenalty = 1f })) };
        }

        JsonArray? documents = null;
        var refused = await Guard(async () =>
        {
            (request, documents) = await DocumentRequests.ReadAsync(request, model, name, reading, ownWindow: false, token);
            return null;
        });
        if (refused is not null)
        {
            return refused;
        }

        try
        {
            ChatParts.ThrowIfUnsupported(model, request, name);         // an image for a text-only model: before anything loads
        }
        catch (NotSupportedException ex)
        {
            return Error(400, ex.Message, "unsupported_content");
        }

        string id = "chatcmpl-" + RandomId();
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var chunks = model.StreamAsync(request, token).GetAsyncEnumerator(token);
        var first = await Guard(async () => await chunks.MoveNextAsync() ? null : Error(500, "no output"));
        if (first is not null)
        {
            await chunks.DisposeAsync();
            return first;
        }

        if (!stream)
        {
            var last = chunks.Current;
            while (!last.Done && await chunks.MoveNextAsync())
            {
                last = chunks.Current;
            }

            await chunks.DisposeAsync();
            var message = last.Message ?? new ChatMessage("assistant", last.Delta.Content, last.Delta.Thinking, last.Delta.ToolCalls);
            bool calls = message.ToolCalls is { Count: > 0 };
            return JsonResult(WithDocuments(new JsonObject
            {
                ["id"] = id,
                ["object"] = "chat.completion",
                ["created"] = created,
                ["model"] = name,
                ["choices"] = new JsonArray(new JsonObject
                {
                    ["index"] = 0,
                    ["message"] = CompletionsTranslation.Message(message),
                    ["finish_reason"] = calls ? "tool_calls" : last.DoneReason ?? "stop",
                }),
                ["usage"] = Usage(last.Stats),
            }, ref documents));
        }

        return Results.Stream(async output =>
        {
            await using var _ = chunks;
            var (buffer, writer) = EventWriter();
            using var __ = writer;
            bool sawCalls = false, opening = true;
            int index = 0;
            do
            {
                var chunk = chunks.Current;
                var delta = new JsonObject();
                if (opening)
                {
                    delta["role"] = "assistant";
                    opening = false;
                }

                if (chunk.Delta.Content.Length > 0)
                {
                    delta["content"] = chunk.Delta.Content;
                }

                if (chunk.Delta.Thinking.Length > 0)
                {
                    delta["reasoning_content"] = chunk.Delta.Thinking;
                }

                if (chunk.Delta.ToolCalls.Count > 0)
                {
                    var calls = new JsonArray();
                    foreach (var call in chunk.Delta.ToolCalls)
                    {
                        var json = CompletionsTranslation.Call(call);
                        json["index"] = index++;
                        calls.Add(json);
                    }

                    delta["tool_calls"] = calls;
                    sawCalls = true;
                }

                if (delta.Count > 0 || chunk.Done)
                {
                    string? reason = chunk.Done ? (sawCalls ? "tool_calls" : chunk.DoneReason ?? "stop") : null;
                    if (delta.Count > 0 && chunk.Done)
                    {
                        // The last piece's text first, then the finish reason on its own (as the wire format's clients expect).
                        await Event(output, buffer, writer, WithDocuments(ChatChunkJson(id, created, name, delta, null), ref documents), token);
                        delta = [];
                    }

                    await Event(output, buffer, writer, WithDocuments(ChatChunkJson(id, created, name, delta, reason), ref documents), token);
                }

                if (chunk.Done && usage)
                {
                    var json = ChatChunkJson(id, created, name, null, null);
                    json["usage"] = Usage(chunk.Stats);
                    await Event(output, buffer, writer, json, token);
                }
            }
            while (await chunks.MoveNextAsync());

            await output.WriteAsync(Done, token);
            await output.FlushAsync(token);
        }, "text/event-stream");
    }

    // An answer with what was given of the request's documents, once (a node has one parent).
    private static JsonObject WithDocuments(JsonObject answer, ref JsonArray? documents)
    {
        if (documents is not null)
        {
            answer["documents"] = documents;
            documents = null;
        }

        return answer;
    }

    private static JsonObject ChatChunkJson(string id, long created, string model, JsonObject? delta, string? reason) => new()
    {
        ["id"] = id,
        ["object"] = "chat.completion.chunk",
        ["created"] = created,
        ["model"] = model,
        ["choices"] = delta is null ? new JsonArray() : new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = delta, ["finish_reason"] = reason }),
    };

    // ------------------------------------------------------------------ /completions

    private static async Task<IResult> Completions(HttpContext http, CompletionsApiOptions settings, CancellationToken token)
    {
        JsonObject body;
        string prompt;
        GenerationOptions options;
        try
        {
            body = await ReadBody(http, token);
            prompt = body["prompt"] switch
            {
                JsonValue v when v.TryGetValue(out string? s) => s,
                JsonArray { Count: 1 } a when a[0] is JsonValue v && v.TryGetValue(out string? s) => s,
                JsonArray => throw new ArgumentException("prompt: one prompt per request (a string or an array of one string)."),
                _ => throw new ArgumentException("prompt is required."),
            };
            options = CompletionsTranslation.Options(body);
        }
        catch (Exception ex) when (ex is ArgumentException or JsonException or InvalidOperationException or FormatException)
        {
            return Error(400, ex.Message);
        }

        var engine = Engine(http);
        string? asked = (string?)body["model"];
        string? name = Pick(asked, engine?.Names.Where(n => engine.TryGetModel<ITextModel>(n, out _)) ?? []);
        if (name is null)
        {
            return Error(404, settings.ChatModels.ContainsKey(asked ?? "")
                ? $"'{asked}' answers chat requests only; use /chat/completions."
                : $"The model '{asked}' is not served; GET /models lists the models.", "model_not_found");
        }

        if (settings.TextDefaultOptions.TryGetValue(name, out var defaults))
        {
            options = CompletionsTranslation.Options(body, defaults);       // the request's fields over the model's own settings
        }
        else if (engine!.Model<ITextModel>(name).RecommendedSampling is { } recommended)
        {
            // The request's fields over the model's recommended sampling over the API's defaults.
            options = CompletionsTranslation.Options(body, recommended.ApplyTo(new GenerationOptions { RepeatPenalty = 1f }));
        }

        bool stream = (bool?)body["stream"] == true;
        bool usage = (bool?)body["stream_options"]?["include_usage"] == true;
        string id = "cmpl-" + RandomId();
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var chunks = engine!.Model<ITextModel>(name).StreamAsync(prompt, options, token).GetAsyncEnumerator(token);
        var first = await Guard(async () => await chunks.MoveNextAsync() ? null : Error(500, "no output"));
        if (first is not null)
        {
            await chunks.DisposeAsync();
            return first;
        }

        if (!stream)
        {
            var text = new StringBuilder();
            var last = chunks.Current;
            text.Append(last.Text);
            while (!last.Done && await chunks.MoveNextAsync())
            {
                last = chunks.Current;
                text.Append(last.Text);
            }

            await chunks.DisposeAsync();
            return JsonResult(new JsonObject
            {
                ["id"] = id,
                ["object"] = "text_completion",
                ["created"] = created,
                ["model"] = name,
                ["choices"] = new JsonArray(new JsonObject { ["text"] = text.ToString(), ["index"] = 0, ["logprobs"] = null, ["finish_reason"] = last.DoneReason ?? "stop" }),
                ["usage"] = Usage(last.Stats),
            });
        }

        return Results.Stream(async output =>
        {
            await using var _ = chunks;
            var (buffer, writer) = EventWriter();
            using var __ = writer;
            do
            {
                var chunk = chunks.Current;
                if (chunk.Text.Length > 0 || chunk.Done)
                {
                    await Event(output, buffer, writer, new JsonObject
                    {
                        ["id"] = id,
                        ["object"] = "text_completion",
                        ["created"] = created,
                        ["model"] = name,
                        ["choices"] = new JsonArray(new JsonObject
                        {
                            ["text"] = chunk.Text, ["index"] = 0, ["logprobs"] = null, ["finish_reason"] = chunk.Done ? chunk.DoneReason ?? "stop" : null,
                        }),
                    }, token);
                }

                if (chunk.Done && usage)
                {
                    await Event(output, buffer, writer, new JsonObject
                    {
                        ["id"] = id, ["object"] = "text_completion", ["created"] = created, ["model"] = name, ["choices"] = new JsonArray(), ["usage"] = Usage(chunk.Stats),
                    }, token);
                }
            }
            while (await chunks.MoveNextAsync());

            await output.WriteAsync(Done, token);
            await output.FlushAsync(token);
        }, "text/event-stream");
    }

    // ------------------------------------------------------------------ /embeddings

    private static async Task<IResult> Embeddings(HttpContext http, CompletionsApiOptions settings, CancellationToken token)
    {
        JsonObject body;
        List<string> inputs;
        try
        {
            body = await ReadBody(http, token);
            inputs = body["input"] switch
            {
                JsonValue v when v.TryGetValue(out string? s) => [s],
                JsonArray a when a.All(n => n is JsonValue v && v.TryGetValue(out string? _)) && a.Count > 0 => [.. a.Select(n => (string)n!)],
                _ => throw new ArgumentException("input is required: a string or an array of strings."),
            };
        }
        catch (Exception ex) when (ex is ArgumentException or JsonException or InvalidOperationException or FormatException)
        {
            return Error(400, ex.Message);
        }

        string? asked = (string?)body["model"];
        if (settings.Embedders.Count == 0)
        {
            return Error(404, "No embedding model is served.", "model_not_found");
        }

        string? name = Pick(asked, settings.Embedders.Keys);
        if (name is null)
        {
            return Error(404, $"The embedding model '{asked}' is not served; GET /models lists the models.", "model_not_found");
        }

        float[][] vectors;
        try
        {
            vectors = await settings.Embedders[name].EmbedAsync(inputs, token);
        }
        catch (ArgumentException ex)
        {
            return Error(400, ex.Message);
        }

        int tokens = inputs.Sum(Words);                                      // words: the embedder reports no token counts
        return Results.Text(EmbeddingsJson(vectors, name, tokens), "application/json", Encoding.UTF8);
    }

    // The /embeddings answer, {"object": "list", "data": [{"object": "embedding", "index", "embedding": [...]}], "model",
    // "usage"}, written as UTF-8 at once rather than through a node per number (the same text ToJsonString() gives).
    private static string EmbeddingsJson(float[][] vectors, string model, int tokens)
    {
        var buffer = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("object", "list");
            writer.WriteStartArray("data");
            for (int i = 0; i < vectors.Length; i++)
            {
                writer.WriteStartObject();
                writer.WriteString("object", "embedding");
                writer.WriteNumber("index", i);
                writer.WriteStartArray("embedding");
                foreach (float value in vectors[i])
                {
                    writer.WriteNumberValue(value);
                }

                writer.WriteEndArray();
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            writer.WriteString("model", model);
            writer.WriteStartObject("usage");
            writer.WriteNumber("prompt_tokens", tokens);
            writer.WriteNumber("total_tokens", tokens);
            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.WrittenSpan);
    }

    // The runs of characters that are not white space, as string.Split(null, RemoveEmptyEntries) counts them.
    private static int Words(string text)
    {
        int count = 0;
        bool inWord = false;
        foreach (char c in text)
        {
            bool space = char.IsWhiteSpace(c);
            count += !space && !inWord ? 1 : 0;
            inWord = !space;
        }

        return count;
    }

    // ------------------------------------------------------------------ helpers

    private static InferenceEngine? Engine(HttpContext http) => http.RequestServices.GetService<InferenceEngine>();

    private static IEnumerable<string> ChatNames(InferenceEngine? engine) => engine?.Names.Where(n => engine.TryGetModel<IChatModel>(n, out _)) ?? [];

    // The served name for a request: an exact match, the name without a ":latest" tag, or the only model served.
    private static string? Pick(string? asked, IEnumerable<string> names)
    {
        var all = names.Distinct(StringComparer.Ordinal).ToList();
        if (asked is not null)
        {
            if (all.Contains(asked))
            {
                return asked;
            }

            if (asked.EndsWith(":latest", StringComparison.Ordinal) && all.Contains(asked[..^":latest".Length]))
            {
                return asked[..^":latest".Length];
            }
        }

        return all.Count == 1 ? all[0] : null;
    }

    private static async Task<JsonObject> ReadBody(HttpContext http, CancellationToken token)
    {
        var node = await JsonNode.ParseAsync(http.Request.Body, cancellationToken: token);
        return node as JsonObject ?? throw new ArgumentException("The request body must be a JSON object.");
    }

    private static JsonObject Usage(GenerationStats? stats) => new()
    {
        ["prompt_tokens"] = stats?.PromptTokens ?? 0,
        ["completion_tokens"] = stats?.GeneratedTokens ?? 0,
        ["total_tokens"] = (stats?.PromptTokens ?? 0) + (stats?.GeneratedTokens ?? 0),
    };

    // The end of a stream of events.
    private static readonly ReadOnlyMemory<byte> Done = "data: [DONE]\n\n"u8.ToArray();

    // A buffer reused for each event of a stream, and a JSON writer over it with the options ToJsonString() writes with
    // (the defaults), so an event is the same bytes as "data: " + json.ToJsonString() + "\n\n", built as UTF-8 at once.
    private static (ArrayBufferWriter<byte> Buffer, Utf8JsonWriter Writer) EventWriter()
    {
        var buffer = new ArrayBufferWriter<byte>();
        return (buffer, new Utf8JsonWriter(buffer));
    }

    private static async Task Event(Stream output, ArrayBufferWriter<byte> buffer, Utf8JsonWriter writer, JsonObject json, CancellationToken token)
    {
        buffer.ResetWrittenCount();
        buffer.Write("data: "u8);
        writer.Reset(buffer);
        json.WriteTo(writer);
        writer.Flush();
        buffer.Write("\n\n"u8);
        await output.WriteAsync(buffer.WrittenMemory, token);
        await output.FlushAsync(token);
    }

    private static async Task<IResult?> Guard(Func<Task<IResult?>> action)
    {
        try
        {
            return await action();
        }
        catch (DocumentRefusedException ex)
        {
            return Error(ex.Status, ex.Message, ex.Code);
        }
        catch (InferenceQueueFullException ex)
        {
            return Error(503, ex.Message, "queue_full");
        }
        catch (TimeoutException ex)
        {
            return Error(504, ex.Message, "timeout");
        }
        catch (KeyNotFoundException ex)
        {
            return Error(404, ex.Message, "model_not_found");
        }
        catch (FileNotFoundException ex)
        {
            return Error(404, ex.Message, "model_not_found");
        }
        catch (ArgumentException ex)
        {
            return Error(400, ex.Message);
        }
        catch (NotSupportedException ex)
        {
            return Error(400, ex.Message, "unsupported_content");
        }
        catch (InvalidDataException ex)
        {
            return Error(400, $"An image does not decode: {ex.Message}", "invalid_image");
        }
    }

    private static IResult JsonResult(JsonNode node) => Results.Text(node.ToJsonString(), "application/json", Encoding.UTF8);

    private static IResult Error(int status, string message, string? code = null) => Results.Text(new JsonObject
    {
        ["error"] = new JsonObject
        {
            ["message"] = message,
            ["type"] = status >= 500 ? "server_error" : status == 404 ? "not_found_error" : status == 413 ? "request_too_large" : "invalid_request_error",
            ["code"] = code,
        },
    }.ToJsonString(), "application/json", Encoding.UTF8, status);

    internal static string RandomId() => Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(12));
}

/// <summary>Converts OpenAI-style requests and messages to and from the library's chat types.</summary>
public static class CompletionsTranslation
{
    /// <summary>
    /// The chat request in an OpenAI-style body: messages (content as a string or text parts; assistant tool calls with
    /// arguments as a JSON string; tool results tied to their call by <c>tool_call_id</c>), tools, the reasoning effort
    /// and the generation options (<see cref="Options(JsonObject)"/>). Throws <see cref="ArgumentException"/> on bad input.
    /// </summary>
    public static ChatRequest Chat(JsonObject body)
    {
        if (body["messages"] is not JsonArray messages || messages.Count == 0)
        {
            throw new ArgumentException("messages is required: a non-empty array.");
        }

        var callNames = new Dictionary<string, string>(StringComparer.Ordinal);
        var list = new List<ChatMessage>();
        foreach (var node in messages)
        {
            if (node is not JsonObject m || (string?)m["role"] is not { } role)
            {
                throw new ArgumentException("Each message needs a role.");
            }

            role = role == "developer" ? "system" : role;
            var content = Parts(m["content"]);
            List<ToolCall>? calls = null;
            if (m["tool_calls"] is JsonArray toolCalls && toolCalls.Count > 0)
            {
                calls = [];
                foreach (var c in toolCalls)
                {
                    var function = c?["function"] ?? throw new ArgumentException("A tool call needs a function.");
                    string name = (string?)function["name"] ?? throw new ArgumentException("A tool call needs a function name.");
                    calls.Add(new ToolCall(name, Arguments(function["arguments"])));
                    if ((string?)c!["id"] is { } id)
                    {
                        callNames[id] = name;
                    }
                }
            }

            string? toolName = null;
            if (role == "tool")
            {
                toolName = (string?)m["name"] ?? ((string?)m["tool_call_id"] is { } id && callNames.TryGetValue(id, out var called) ? called : null);
            }

            list.Add(new ChatMessage(role, content, (string?)m["reasoning_content"], calls, toolName));
        }

        // tool_choice: "auto" (the model chooses, the default) or "none" (no tools); forcing a call, or one function, is not
        // something the sampler can honour, so it is refused rather than ignored.
        string? toolChoice = body["tool_choice"] switch
        {
            null => null,
            JsonValue v when v.TryGetValue(out string? choice) && choice is "auto" or "none" => choice,
            var other => throw new ArgumentException($"tool_choice: this server lets the model choose (\"auto\") or gives it no tools (\"none\"); "
                + $"it cannot force a call ({other.ToJsonString()}). Leave tool_choice out, or give \"auto\" or \"none\"."),
        };
        if (body["functions"] is not null || body["function_call"] is not null)
        {
            throw new ArgumentException($"{(body["functions"] is not null ? "functions" : "function_call")}: the legacy function-calling fields are not read; "
                + "give the functions as tools ([{\"type\": \"function\", \"function\": {...}}]).");
        }

        var tools = new List<ToolDefinition>();
        if (toolChoice != "none" && body["tools"] is JsonArray toolList)
        {
            foreach (var t in toolList)
            {
                if ((string?)t?["type"] == "function" && t["function"] is JsonObject f)
                {
                    tools.Add(new ToolDefinition((string?)f["name"] ?? throw new ArgumentException("A tool needs a function name."),
                        (string?)f["description"], f["parameters"]?.DeepClone()));
                }
            }
        }

        bool? think = (string?)body["reasoning_effort"] switch
        {
            null => null,
            "none" => false,
            _ => true,
        };
        return new ChatRequest(list, tools, think, Options(body));
    }

    /// <summary>
    /// The generation options of an OpenAI-style body: temperature, top_p, max_tokens (or max_completion_tokens), seed,
    /// stop (a string or an array), presence_penalty, frequency_penalty, the common extras top_k, min_p and
    /// repeat_penalty, and an encoder-decoder's beam search as transformers names it: num_beams, length_penalty and
    /// early_stopping (a decoder samples and does not read them). A field that asks for what is not implemented is
    /// refused with <see cref="ArgumentException"/> naming it, never ignored: n above 1, response_format other than
    /// text, json_schema, logprobs, top_logprobs above 0, logit_bias, best_of above 1, echo, suffix, and audio output
    /// (audio, or modalities other than text); fields that ask for nothing of the answer (user, metadata, store) are
    /// ignored. The library's defaults apply to what is not given, except repeat_penalty: 1 (off) unless given, since
    /// the wire format has no repetition penalty (so an answer is the one <c>idrak run</c> gives, and an OCR model may
    /// repeat characters a page repeats).
    /// </summary>
    public static GenerationOptions Options(JsonObject body) => Options(body, new GenerationOptions { RepeatPenalty = 1f });

    /// <summary>
    /// The generation options of an OpenAI-style body as <see cref="Options(JsonObject)"/> reads them, set over
    /// <paramref name="defaults"/> (what the body does not give keeps its value there).
    /// </summary>
    public static GenerationOptions Options(JsonObject body, GenerationOptions defaults)
    {
        ArgumentNullException.ThrowIfNull(body);
        ArgumentNullException.ThrowIfNull(defaults);
        var options = defaults;
        if ((int?)body["n"] is > 1)
        {
            throw new ArgumentException("n: one choice per request.");
        }

        ThrowIfUnimplemented(body);

        foreach (var (key, value) in body)
        {
            if (value is null)
            {
                continue;
            }

            try
            {
                options = key switch
                {
                    "temperature" => options with { Temperature = (float)value },
                    "top_p" => options with { TopP = (float)value },
                    "top_k" => options with { TopK = (int)value },
                    "min_p" => options with { MinP = (float)value },
                    "repeat_penalty" => options with { RepeatPenalty = (float)value },
                    "presence_penalty" => options with { PresencePenalty = (float)value },
                    "frequency_penalty" => options with { FrequencyPenalty = (float)value },
                    "seed" => options with { Seed = (int)value },
                    "max_tokens" or "max_completion_tokens" => options with { NumPredict = (int)value },
                    "num_beams" => options with { NumBeams = (int)value },
                    "length_penalty" => options with { LengthPenalty = (float)value },
                    "early_stopping" => options with { EarlyStopping = (bool)value },
                    "stop" => options with { Stop = value is JsonArray a ? [.. a.Select(s => (string)s!)] : [(string)value!] },
                    _ => options,
                };
            }
            catch (Exception ex) when (ex is InvalidOperationException or FormatException or ArgumentOutOfRangeException)
            {
                throw new ArgumentException($"{key}: {ex.Message}");
            }
        }

        return options;
    }

    // The fields the wire format has that this API does not implement, each refused with its name when it asks for
    // something (a request that gives the default, such as logprobs false or response_format text, is answered).
    private static void ThrowIfUnimplemented(JsonObject body)
    {
        static string Text(JsonNode node) => node.ToJsonString();
        static bool Truthy(JsonNode node) => node is not JsonValue v || !(v.TryGetValue(out bool b) && !b) && !(v.TryGetValue(out double d) && d == 0);

        foreach (var (key, value) in body)
        {
            if (value is null)
            {
                continue;
            }

            string? reason = key switch
            {
                "response_format" when !(value is JsonObject format && format["type"] is JsonValue type && type.TryGetValue(out string? kind) && kind == "text") =>
                    $"the output is not constrained to JSON or a schema ({Text(value)}); leave response_format out or give {{\"type\": \"text\"}}",
                "json_schema" or "guided_json" => $"the output is not constrained to a schema; leave {key} out",
                "logprobs" when Truthy(value) => $"token log-probabilities are not returned ({Text(value)}); leave logprobs out or give false",
                "top_logprobs" when Truthy(value) => $"token log-probabilities are not returned ({Text(value)}); leave top_logprobs out or give 0",
                "logit_bias" when value is not JsonObject { Count: 0 } => "token biases are not applied; leave logit_bias out",
                "best_of" when !(value is JsonValue best && best.TryGetValue(out int count) && count <= 1) => "one candidate per request; leave best_of out or give 1",
                "echo" when Truthy(value) => "the prompt is not echoed in the answer; leave echo out or give false",
                "suffix" when !(value is JsonValue suffix && suffix.TryGetValue(out string? inserted) && inserted.Length == 0) => "no text is inserted before a suffix; leave suffix out",
                "audio" => "the answer is text only, not audio; leave audio out",
                "modalities" when value is not JsonArray modalities || modalities.Any(m => !(m is JsonValue mv && mv.TryGetValue(out string? modality) && modality == "text")) =>
                    $"the answer is text only ({Text(value)}); leave modalities out or give [\"text\"]",
                _ => null,
            };
            if (reason is not null)
            {
                throw new ArgumentException($"{key}: not implemented by this server: {reason}.");
            }
        }
    }

    /// <summary>An assistant message as OpenAI-style JSON (content, reasoning_content, tool_calls with arguments as a JSON string).</summary>
    public static JsonObject Message(ChatMessage message)
    {
        var json = new JsonObject { ["role"] = message.Role, ["content"] = message.Content };
        if (!string.IsNullOrEmpty(message.Thinking))
        {
            json["reasoning_content"] = message.Thinking;
        }

        if (message.ToolCalls is { Count: > 0 } calls)
        {
            json["tool_calls"] = new JsonArray([.. calls.Select(c => (JsonNode)Call(c))]);
        }

        return json;
    }

    /// <summary>A tool call as OpenAI-style JSON: <c>{"id", "type": "function", "function": {"name", "arguments": "{...}"}}</c>.</summary>
    public static JsonObject Call(ToolCall call) => new()
    {
        ["id"] = "call_" + CompletionsApiEndpoints.RandomId(),
        ["type"] = "function",
        ["function"] = new JsonObject { ["name"] = call.Name, ["arguments"] = call.Arguments.ToJsonString() },
    };

    // Content as a string, or an array of parts: {"type": "text", "text"}, {"type": "image_url", "image_url": {"url"}}
    // with a data URL (http(s) URLs are downloaded by the endpoint first, when its options allow; one of a document's media
    // type is a document), {"type": "file", "file": {"filename", "file_data"}} for a document, a binary kind's input
    // part ({"type": "input_audio", "input_audio": {"data", "format"}}, its IBinaryPartKind.RecordKeys.InputPart) and a
    // registered kind's own part ({"type": "audio", ...}). Other parts are refused, never dropped.
    private static List<ChatPart> Parts(JsonNode? content)
    {
        switch (content)
        {
            case null:
                return [];
            case JsonValue v when v.TryGetValue(out string? s):
                return s.Length == 0 ? [] : [new ChatText(s)];
            case JsonArray parts:
                var list = new List<ChatPart>(parts.Count);
                foreach (var p in parts)
                {
                    switch ((string?)p?["type"])
                    {
                        case "text":
                            list.Add(new ChatText((string?)p!["text"] ?? throw new ArgumentException("A text part needs \"text\".")));
                            break;
                        case "image_url":
                            list.Add(Image(p!.AsObject()));
                            break;
                        case "file":
                            list.Add(File(p!.AsObject()));
                            break;
                        case { } type when InputKind(type) is { } binary:
                            list.Add(Input(binary, type, p!.AsObject()));
                            break;
                        case { } type when type != "image" && ChatParts.Find(type) is { } kind:
                            list.Add(kind.Read(p!.AsObject()));                 // a registered kind's own JSON ("audio": {"media_type", "data"})
                            break;
                        case var type:
                            throw new ArgumentException($"Content parts of type '{type}' are not supported; send text, image_url, file and input_audio parts.");
                    }
                }

                return list;
            default:
                throw new ArgumentException("A message's content must be a string or an array of parts.");
        }
    }

    // The binary kind whose requests' content parts have the type `type` (its RecordKeys.InputPart: "input_audio" for
    // the audio kind the package that brings audio registers); null for none.
    private static IBinaryPartKind? InputKind(string type)
    {
        foreach (var kind in ChatParts.BinaryKinds)
        {
            if (kind.RecordKeys.InputPart == type)
            {
                return kind;
            }
        }

        return null;
    }

    // An input part of a binary kind, {"input_audio": {"data": "<base64>", "format": "wav"}}: a part of that kind made
    // from the bytes, a 400 when the data is bad.
    private static ChatPart Input(IBinaryPartKind kind, string type, JsonObject part)
    {
        var input = part[type] as JsonObject ?? throw new ArgumentException($"An {type} part needs \"{type}\": {{\"data\": \"<base64>\", \"format\": \"wav\"}}.");
        string data = (string?)input["data"] ?? throw new ArgumentException($"{type}: give the {kind.Name}'s bytes as base64 in \"data\".");
        byte[] bytes;
        try
        {
            bytes = Convert.FromBase64String(data);
        }
        catch (FormatException)
        {
            throw new ArgumentException($"{type}: \"data\" is not base64.");
        }

        string? format = ((string?)input["format"])?.Trim().ToLowerInvariant();
        string? mediaType = format switch
        {
            null or "" => null,                                                  // read from the bytes
            var known when kind.RecordKeys.Formats.TryGetValue(known, out var listed) => listed,
            var other when other.Contains('/') => other,
            var other => kind.Name + "/" + other,
        };
        return bytes.Length == 0 ? throw new ArgumentException($"{type}: the {kind.Name} is empty.") : kind.FromBytes(bytes, mediaType);
    }

    // A file part, {"file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}}: a document, read with
    // the request's document_options and then the part's own ({"document_options": {"pages": "1-3"}} beside "file").
    private static ChatDocument File(JsonObject part)
    {
        const string Shape = "{\"filename\": \"report.pdf\", \"file_data\": \"data:application/pdf;base64,...\"}";
        var file = part["file"] as JsonObject ?? throw new ArgumentException($"A file part needs \"file\": {Shape}.");
        if ((string?)file["file_data"] is not { Length: > 0 } data)
        {
            throw new ArgumentException(file["file_id"] is not null
                ? $"file: this server keeps no uploaded files, so a file_id names nothing here; send the file itself: {Shape}."
                : $"file: give the file as base64 in \"file_data\": {Shape}.");
        }

        return Document(data, (string?)file["filename"], "file", part["document_options"]);
    }

    private static ChatDocument Document(string data, string? name, string field, JsonNode? settings)
    {
        try
        {
            return ChatDocument.FromBase64(data, DocumentRequests.Name(name)) with { Settings = ChatDocuments.Settings(settings) };
        }
        catch (FormatException ex)
        {
            throw new ArgumentException($"{field}: {ex.Message}");
        }
    }

    // An image_url part with a data URL (a 400 for anything else: an address the endpoint did not download, bad base64), or
    // a document's data URL.
    private static ChatPart Image(JsonObject part)
    {
        string url = ImageUrl(part) ?? throw new ArgumentException("An image_url part needs \"image_url\": {\"url\": \"data:image/png;base64,...\"}.");
        if (!url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("image_url: give the image as a data URL (data:image/png;base64,...)"
                + (url.StartsWith("http", StringComparison.OrdinalIgnoreCase) ? "; this server does not download http(s) URLs." : "."));
        }

        if (DocumentRequests.IsDocumentUrl(url))
        {
            return Document(url, null, "image_url", part["document_options"]);
        }

        try
        {
            return ChatImage.FromDataUrl(url);
        }
        catch (FormatException ex)
        {
            throw new ArgumentException($"image_url: {ex.Message}");
        }
    }

    /// <summary>The address of an <c>image_url</c> part: <c>{"image_url": {"url": "..."}}</c>, or leniently <c>{"image_url": "..."}</c>.</summary>
    internal static string? ImageUrl(JsonObject part) => part["image_url"] switch
    {
        JsonObject o => (string?)o["url"],
        JsonValue v when v.TryGetValue(out string? url) => url,
        _ => null,
    };

    /// <summary>
    /// The chat request of a <c>multipart/form-data</c> form (<c>/chat/upload</c>): the files of <c>image</c> (or
    /// <c>images</c>, <c>file</c>, <c>files</c>, <c>document</c>, <c>documents</c>; each an image or a document by its
    /// bytes, whatever its field), then the text of <c>prompt</c>, as one user message after an optional <c>system</c> message; the
    /// generation options by the names of <see cref="Options(JsonObject)"/> (<c>max_tokens</c>, <c>temperature</c>, <c>top_p</c>,
    /// <c>top_k</c>, <c>min_p</c>, <c>seed</c>, <c>stop</c>, ...); <c>stream</c> and <c>include_usage</c> as true or
    /// false. Throws <see cref="ArgumentException"/> on bad input.
    /// </summary>
    public static async Task<(ChatRequest Request, bool Stream, bool Usage)> Upload(IFormCollection form, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(form);
        if (form.Files.FirstOrDefault(f => !IsFileField(f.Name)) is { } other)
        {
            throw new ArgumentException($"The file field '{other.Name}' is not one this endpoint reads; send image files as 'image' and documents as 'file'.");
        }

        var parts = new List<ChatPart>();
        foreach (var file in form.Files)
        {
            if (file.Length == 0)
            {
                throw new ArgumentException($"{file.Name}: the file '{file.FileName}' is empty.");
            }

            if (DocumentRequests.IsDocument(file))
            {
                await using var content = file.OpenReadStream();
                parts.Add(ChatDocument.FromStream(content, checked((int)file.Length), DocumentRequests.Name(file.FileName), file.ContentType));
                continue;
            }

            using var data = new MemoryStream((int)Math.Min(file.Length, int.MaxValue));
            await file.CopyToAsync(data, cancellationToken);
            string? type = file.ContentType is { } t && t.StartsWith("image/", StringComparison.OrdinalIgnoreCase) ? t : null;
            parts.Add(ChatImage.FromBytes(data.ToArray(), type));
        }

        string prompt = form["prompt"].FirstOrDefault() ?? "";
        if (prompt.Length == 0 && parts.Count == 0)
        {
            throw new ArgumentException("prompt is required (and image or file: one or more files).");
        }

        if (prompt.Length > 0)
        {
            parts.Add(new ChatText(prompt));
        }

        var messages = new List<ChatMessage>();
        if (form["system"].FirstOrDefault() is { Length: > 0 } system)
        {
            messages.Add(new ChatMessage("system", system));
        }

        messages.Add(new ChatMessage("user", parts));
        var options = new JsonObject();
        foreach (string key in UploadNumbers)
        {
            if (form[key].FirstOrDefault() is { Length: > 0 } text)
            {
                if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double number))
                {
                    throw new ArgumentException($"{key}: a number, not '{text}'.");
                }

                if (key is "top_k" or "seed" or "max_tokens" or "max_completion_tokens" && number % 1 != 0)
                {
                    throw new ArgumentException($"{key}: a whole number, not '{text}'.");
                }

                options[key] = JsonNode.Parse(number.ToString("R", CultureInfo.InvariantCulture));      // read as JSON numbers are
            }
        }

        if (form["stop"].Where(s => !string.IsNullOrEmpty(s)).ToList() is { Count: > 0 } stops)
        {
            options["stop"] = new JsonArray([.. stops.Select(s => (JsonNode)s!)]);
        }

        bool? think = form["reasoning_effort"].FirstOrDefault() switch
        {
            null or "" => null,
            "none" => false,
            _ => true,
        };
        return (new ChatRequest(messages, [], think, Options(options)),
            CompletionsApiEndpoints.Flag(form, "stream"), CompletionsApiEndpoints.Flag(form, "include_usage"));
    }

    private static bool IsFileField(string name) => name is "image" or "images" or "image[]" or "file" or "files" or "file[]" or "document" or "documents" or "document[]";

    private static readonly string[] UploadNumbers =
        ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed", "max_tokens", "max_completion_tokens"];

    // Arguments as a JSON string (the wire format) or, leniently, as an object.
    private static JsonObject Arguments(JsonNode? arguments) => arguments switch
    {
        null => [],
        JsonObject o => (JsonObject)o.DeepClone(),
        JsonValue v when v.TryGetValue(out string? s) => string.IsNullOrWhiteSpace(s) ? []
            : JsonNode.Parse(s) as JsonObject ?? throw new ArgumentException("A tool call's arguments must be a JSON object."),
        _ => throw new ArgumentException("A tool call's arguments must be a JSON object."),
    };
}
