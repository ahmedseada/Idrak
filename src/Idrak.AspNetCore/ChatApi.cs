// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Idrak.AspNetCore;

// ------------------------------------------------------------------ wire format of the chat API (/api/chat, /api/tags, /api/ps)

/// <summary>
/// An /api/chat request. Unknown fields are ignored; any model name selects the served model. <c>vision_options</c>
/// holds a vision model's family options for this request's images (<see cref="ChatRequest.VisionOptions"/>);
/// <c>image_transforms</c> the image transforms run on them first (<see cref="ChatRequest.ImageTransforms"/>);
/// <c>document_options</c> how its documents are read (<see cref="DocumentOptions"/>).
/// </summary>
public sealed record ChatApiRequest(
    [property: JsonPropertyName("model")] string? Model,
    [property: JsonPropertyName("messages")] List<ChatApiMessage> Messages,
    [property: JsonPropertyName("stream")] bool? Stream = null,
    [property: JsonPropertyName("think")] JsonElement? Think = null,
    [property: JsonPropertyName("keep_alive")] JsonElement? KeepAlive = null,
    [property: JsonPropertyName("options")] Dictionary<string, JsonElement>? Options = null,
    [property: JsonPropertyName("tools")] List<ChatApiTool>? Tools = null,
    [property: JsonPropertyName("grayscale")] bool? Grayscale = null,
    [property: JsonPropertyName("vision_options")] JsonNode? VisionOptions = null,
    [property: JsonPropertyName("image_transforms")] JsonNode? ImageTransforms = null)
{
    /// <summary>How the request's documents are read: an object of <see cref="DocumentInputSettings"/> keys and values, such as <c>{"pages": "1-3"}</c>.</summary>
    [JsonPropertyName("document_options")]
    public JsonNode? DocumentOptions { get; init; }
}

/// <summary>
/// A chat message: role (system, user, assistant, tool), content, and optionally reasoning, tool calls or the tool name.
/// The content is a string, or (in requests) a list of parts as the library's chat JSON writes them
/// (<see cref="ChatParts.ContentFromJson"/>: <c>{"type": "text", "text"}</c>, <c>{"type": "image", "media_type",
/// "data": base64}</c>, <c>{"type": "document", "name", "data": base64}</c>); <c>images</c> adds images as base64 strings
/// (or data URLs) before the content, and a document among them (a PDF) is read as one.
/// </summary>
public sealed record ChatApiMessage(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] JsonNode? Content = null,
    [property: JsonPropertyName("thinking"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Thinking = null,
    [property: JsonPropertyName("tool_calls"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] List<ChatApiToolCall>? ToolCalls = null,
    [property: JsonPropertyName("tool_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? ToolName = null,
    [property: JsonPropertyName("images"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] List<string>? Images = null);

/// <summary>A tool definition: {"type": "function", "function": {name, description, parameters}}.</summary>
public sealed record ChatApiTool(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("function")] ChatApiFunction Function);

/// <summary>A function's name, description and JSON-schema parameters.</summary>
public sealed record ChatApiFunction(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("description")] string? Description = null,
    [property: JsonPropertyName("parameters")] JsonNode? Parameters = null);

/// <summary>A tool call returned by the model.</summary>
public sealed record ChatApiToolCall([property: JsonPropertyName("function")] ChatApiCalledFunction Function);

/// <summary>The called function and its arguments.</summary>
public sealed record ChatApiCalledFunction(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("arguments")] JsonObject Arguments,
    [property: JsonPropertyName("index"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? Index = null);

/// <summary>One streamed line (or the whole non-streamed reply) of /api/chat. Durations are in nanoseconds.</summary>
public sealed record ChatApiResponse(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("created_at")] DateTimeOffset CreatedAt,
    [property: JsonPropertyName("message")] ChatApiMessage Message,
    [property: JsonPropertyName("done")] bool Done,
    [property: JsonPropertyName("done_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? DoneReason = null,
    [property: JsonPropertyName("total_duration"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? TotalDuration = null,
    [property: JsonPropertyName("load_duration"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? LoadDuration = null,
    [property: JsonPropertyName("prompt_eval_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? PromptEvalCount = null,
    [property: JsonPropertyName("prompt_eval_duration"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? PromptEvalDuration = null,
    [property: JsonPropertyName("eval_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? EvalCount = null,
    [property: JsonPropertyName("eval_duration"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] long? EvalDuration = null)
{
    /// <summary>What was given of each of the request's documents (<see cref="DocumentInputReport.ToJson"/>), on the first line; absent when it had none.</summary>
    [JsonPropertyName("documents"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonNode? Documents { get; init; }
}

/// <summary>A model entry for /api/tags.</summary>
public sealed record ChatApiModelTag(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("modified_at")] DateTimeOffset ModifiedAt,
    [property: JsonPropertyName("size")] long Size,
    [property: JsonPropertyName("details")] ChatApiModelDetails Details);

/// <summary>Model details.</summary>
public sealed record ChatApiModelDetails(
    [property: JsonPropertyName("format")] string Format,
    [property: JsonPropertyName("family")] string Family,
    [property: JsonPropertyName("parameter_size")] string ParameterSize,
    [property: JsonPropertyName("context_length")] int ContextLength);

/// <summary>A loaded model for /api/ps.</summary>
public sealed record ChatApiRunningModel(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("size")] long Size,
    [property: JsonPropertyName("expires_at")] DateTimeOffset? ExpiresAt,
    [property: JsonPropertyName("size_vram")] long SizeVram,
    [property: JsonPropertyName("context_length")] int ContextLength);

/// <summary>Converts chat API requests to the library's chat types.</summary>
public static class ChatApiTranslation
{
    /// <summary>
    /// Validates the request and turns it into a <see cref="ChatRequest"/>; throws <see cref="ArgumentException"/> on bad input.
    /// Known options map to <see cref="GenerationOptions"/>; other options are accepted and ignored, as common servers of this API do.
    /// The sampling values the request does not give are the model's <paramref name="recommended"/> ones when given
    /// (<see cref="IChatModel.RecommendedSampling"/>), else the library's defaults.
    /// </summary>
    public static (ChatRequest Request, TimeSpan? KeepAlive, bool KeepAliveGiven) Translate(ChatApiRequest request, SamplingSettings? recommended = null)
    {
        if (request.Messages is null)
        {
            throw new ArgumentException("messages is required.");
        }

        var options = Options(request.Options, recommended);
        bool? think = request.Think?.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.String => request.Think.Value.GetString() is not ("" or "none" or "false"),   // "low" | "medium" | "high"
            _ => null,
        };

        var messages = request.Messages.Select(m => new ChatMessage(m.Role, Parts(m), m.Thinking,
            m.ToolCalls?.Select(c => new ToolCall(c.Function.Name, c.Function.Arguments)).ToList(), m.ToolName)).ToList();
        var tools = (request.Tools ?? []).Where(t => t.Type == "function")
            .Select(t => new ToolDefinition(t.Function.Name, t.Function.Description, t.Function.Parameters)).ToList();
        var (keepAlive, given) = KeepAliveOf(request.KeepAlive);
        return (new ChatRequest(messages, tools, think, options), keepAlive, given);
    }

    // A message's images (base64 or data URLs), then its content (a string, or parts in the library's chat JSON).
    private static List<ChatPart> Parts(ChatApiMessage message)
    {
        var parts = new List<ChatPart>();
        foreach (string image in message.Images ?? [])
        {
            try
            {
                parts.Add(DocumentRequests.IsDocumentUrl(image) ? ChatDocument.FromBase64(image)
                    : image.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ? ChatImage.FromDataUrl(image)
                    : ChatImage.FromBytes(Convert.FromBase64String(image)));
            }
            catch (FormatException ex)
            {
                throw new ArgumentException($"images: {(ex.Message.StartsWith("The input is not a valid Base-64", StringComparison.Ordinal) ? "an image is not valid base64." : ex.Message)}");
            }
        }

        try
        {
            parts.AddRange(ChatParts.ContentFromJson(message.Content));
        }
        catch (FormatException ex)
        {
            throw new ArgumentException($"content: {ex.Message}");
        }
        catch (InvalidOperationException ex)
        {
            throw new ArgumentException($"content: {ex.Message}");
        }

        return parts;
    }

    /// <summary>
    /// Maps the chat API's option names to <see cref="GenerationOptions"/> (unknown names are ignored), over the model's
    /// <paramref name="recommended"/> sampling when given (the request's own values win), else over the library's defaults.
    /// </summary>
    public static GenerationOptions Options(Dictionary<string, JsonElement>? values, SamplingSettings? recommended = null)
    {
        var options = recommended?.ApplyTo(new GenerationOptions()) ?? new GenerationOptions();
        foreach (var (key, value) in values ?? [])
        {
            try
            {
                options = key switch
                {
                    "temperature" => options with { Temperature = value.GetSingle() },
                    "top_k" => options with { TopK = value.GetInt32() },
                    "top_p" => options with { TopP = value.GetSingle() },
                    "min_p" => options with { MinP = value.GetSingle() },
                    "repeat_penalty" => options with { RepeatPenalty = value.GetSingle() },
                    "repeat_last_n" => options with { RepeatLastN = value.GetInt32() },
                    "presence_penalty" => options with { PresencePenalty = value.GetSingle() },
                    "frequency_penalty" => options with { FrequencyPenalty = value.GetSingle() },
                    "seed" => options with { Seed = value.GetInt32() },
                    "num_ctx" => options with { NumCtx = value.GetInt32() },
                    "num_predict" => options with { NumPredict = value.GetInt32() },
                    "stop" => options with { Stop = [.. value.EnumerateArray().Select(s => s.GetString()!)] },
                    _ => options,
                };
            }
            catch (Exception ex) when (ex is InvalidOperationException or FormatException)
            {
                throw new ArgumentException($"options.{key}: {ex.Message}");
            }
        }

        return options;
    }

    /// <summary>Parses keep_alive ("30m", 90, 0, -1); absent or null means "not given".</summary>
    public static (TimeSpan? Value, bool Given) KeepAliveOf(JsonElement? value)
    {
        if (value is null || value.Value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            return (null, false);
        }

        try
        {
            return (KeepAlive.Parse(value, null), true);
        }
        catch (FormatException ex)
        {
            throw new ArgumentException($"keep_alive: {ex.Message}");
        }
    }

    internal static List<ChatApiToolCall>? Calls(IReadOnlyList<ToolCall> calls, ref int index)
    {
        if (calls.Count == 0)
        {
            return null;
        }

        var list = new List<ChatApiToolCall>();
        foreach (var c in calls)
        {
            list.Add(new ChatApiToolCall(new ChatApiCalledFunction(c.Name, c.Arguments, index++)));
        }

        return list;
    }
}
