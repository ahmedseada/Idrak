// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Generation;

namespace Idrak.Text;

/// <summary>
/// A model's own chat template: the Jinja source from its tokenizer_config.json (or chat_template.jinja), rendered the
/// way Hugging Face's <c>apply_chat_template</c> renders it. Messages become dicts with role, content,
/// reasoning_content and tool_calls ([{type: "function", function: {name, arguments}}]); tools become
/// [{type: "function", function: {name, description, parameters}}]; <c>enable_thinking</c> is set when reasoning is
/// requested or suppressed. Because the model's template decides the layout, prompts (and fine-tuning data) match what
/// the model was trained on, whatever the family.
/// </summary>
public sealed class JinjaChatTemplate : ChatTemplate
{
    private readonly JinjaTemplate _template;
    private readonly JinjaTemplate? _toolTemplate;

    /// <summary>A template from its Jinja source.</summary>
    /// <param name="source">The template.</param>
    /// <param name="stopSequences">Text that ends an assistant turn (usually the end-of-turn and end-of-sequence tokens).</param>
    /// <param name="bosToken">The value of <c>bos_token</c>.</param>
    /// <param name="eosToken">The value of <c>eos_token</c>.</param>
    /// <param name="toolSource">A separate template used when tools are given (some models name one "tool_use").</param>
    /// <param name="name">What error messages call it ("chat template" when null; <see cref="Load"/> names the model's folder).</param>
    public JinjaChatTemplate(string source, IReadOnlyList<string> stopSequences, string bosToken = "", string eosToken = "", string? toolSource = null, string? name = null)
    {
        Source = source;
        name = string.IsNullOrWhiteSpace(name) ? "chat template" : name;
        _template = JinjaTemplate.Parse(source, name);
        _toolTemplate = toolSource is null ? null : JinjaTemplate.Parse(toolSource, name + " (tool_use)");
        StopSequences = stopSequences;
        BosToken = bosToken;
        EosToken = eosToken;
    }

    /// <summary>The Jinja source.</summary>
    public string Source { get; }

    /// <summary>
    /// The reader of a model folder's own Jinja template (<see cref="Load"/>: chat_template.jinja, chat_template.json or
    /// tokenizer_config.json's "chat_template"), handed over to loading (Idrak's <c>PretrainedOptions.ChatTemplateReader</c>):
    /// it reads the checkpoint's own file.
    /// </summary>
    public static IChatTemplateReader Reader { get; } = new FolderReader();

    // The folder's own template, as Load reads it.
    private sealed class FolderReader : IChatTemplateReader
    {
        public IChatTemplate? Read(ChatTemplateRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            return Load(request.Folder, request.Tokenizer, request.ToolCallFormats);
        }
    }

    /// <summary>The limits every render of it keeps (<see cref="JinjaOptions"/>: steps and output); null for the defaults (their variables, else built in).</summary>
    public JinjaOptions? Limits { get; init; }

    /// <summary>The value of <c>bos_token</c> in the template.</summary>
    public string BosToken { get; }

    /// <summary>The value of <c>eos_token</c> in the template.</summary>
    public string EosToken { get; }

    /// <summary>Whether the tokenizer adds <see cref="BosToken"/> when it encodes with its special tokens (tokenizer_config.json's <c>add_bos_token</c>).</summary>
    public bool AddBosToken { get; init; }

    /// <inheritdoc />
    public override string AddedPrefix => AddBosToken ? BosToken : "";

    /// <inheritdoc />
    public override IReadOnlyList<string> StopSequences { get; }

    /// <summary>The reasoning tags the model writes (&lt;think&gt;…&lt;/think&gt; unless set).</summary>
    public (string Open, string Close) ReasoningTags { get; init; } = ("<think>", "</think>");

    /// <summary>
    /// The shape of the model's JSON tool calls (for the "json" format); when not set, read off the template itself by
    /// rendering a probe call (see <see cref="DetectToolCallFormat"/>), so any family's JSON format is parsed as its
    /// template writes it.
    /// </summary>
    public ToolCallFormat? CallFormat { get; init; }

    /// <summary>
    /// The tool-call formats beside the library's (json, pythonic) the template's calls may be written in, handed over
    /// (the families' own: Idrak.Text.Plugins' qwen3-coder, mistral, harmony and deepseek); asked first when the format is
    /// detected.
    /// </summary>
    public IReadOnlyList<IToolCallFormat> Formats { get; init; } = [];

    /// <summary>
    /// The name of the tool-call format the model writes calls in (one of <see cref="Formats"/> or the library's); when not
    /// set, detected from the template (<see cref="ToolCallFormats.Detect"/> of <see cref="ProbeToolCalls"/>).
    /// </summary>
    public string? CallFormatName { get; init; }

    private ToolCallFormat? _detectedCalls;
    private IToolCallFormat? _callsFormat;
    private (string Text, int Shared, int SharedTail)? _probe;
    private bool _probed;

    /// <inheritdoc />
    public override (string Open, string Close) ThinkTags => ReasoningTags;

    /// <inheritdoc />
    public override ToolCallFormat ToolCalls => CallFormat ?? (_detectedCalls ??= DetectToolCallFormat());

    /// <inheritdoc />
    /// <remarks>The one <see cref="CallFormatName"/> names; else "json" when <see cref="CallFormat"/> gives a JSON shape; else detected once from the probe call.</remarks>
    public override IToolCallFormat ToolCallsFormat => _callsFormat ??= CallFormatName is { } name ? ToolCallFormats.Of(name, Formats)
        : CallFormat is not null ? ToolCallFormats.Of(ToolCallFormats.Json) : ToolCallFormats.Detect(ProbeToolCalls(), Formats);

    /// <summary>
    /// What tool-call format detectors see of this template: its source, and the assistant turn rendered with one probe
    /// call, cut to where it differs from the same turn with a plain answer (null when the template renders no calls).
    /// </summary>
    public ToolCallProbe ProbeToolCalls() =>
        new(Source, RenderProbe() is var (text, shared, sharedTail) ? text[shared..(text.Length - sharedTail)] : null);

    /// <summary>
    /// The template's JSON tool-call format: a conversation whose answer is one probe call is rendered next to one whose
    /// answer is plain text; the text they share before and after the answer is the turn's layout, and around the call's
    /// JSON remain its opening and closing text (Qwen/Hermes &lt;tool_call&gt;…&lt;/tool_call&gt;, Mistral [TOOL_CALLS] [ … ],
    /// Llama 3 nothing: the answer is the JSON, with "parameters"). <see cref="ToolCallFormat.Tagged"/> when the template
    /// does not render tool calls as JSON.
    /// </summary>
    public ToolCallFormat DetectToolCallFormat()
    {
        const string Name = ToolCallProbe.FunctionName, Argument = ToolCallProbe.ArgumentName;
        if (RenderProbe() is not var (call, shared, sharedTail))
        {
            return ToolCallFormat.Tagged;
        }

        try
        {
            int nameAt = call.IndexOf(Name, shared, StringComparison.Ordinal);
            if (nameAt < 0)
            {
                return ToolCallFormat.Tagged;
            }

            // The call's JSON: the innermost object around the name; a list when an array encloses it.
            for (int start = call.LastIndexOf('{', nameAt); start >= shared; start = start > 0 ? call.LastIndexOf('{', start - 1) : -1)
            {
                int end = JsonEnd(call, start);
                if (end <= nameAt || JsonNode.Parse(call[start..end]) is not JsonObject o || o["name"]?.ToString() != Name)
                {
                    continue;
                }

                string key = o.FirstOrDefault(p => p.Key != "name" && (p.Value?.ToJsonString().Contains(Argument, StringComparison.Ordinal) ?? false)).Key ?? "arguments";
                bool list = false;
                int before = start - 1;
                while (before >= shared && char.IsWhiteSpace(call[before]))
                {
                    before--;
                }

                if (before >= shared && call[before] == '[' && JsonEnd(call, before) is int listEnd && listEnd > end && JsonNode.Parse(call[before..listEnd]) is JsonArray)
                {
                    (start, end, list) = (before, listEnd, true);
                }

                return new ToolCallFormat(call[shared..start].Trim(), call[end..(call.Length - sharedTail)].Trim(), list, key);
            }
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException)
        {
        }

        return ToolCallFormat.Tagged;
    }

    // The conversation whose answer is the probe call, rendered, with the length it shares with the plain answer's
    // rendering before and after the answer; null when the template renders no call (or fails to render).
    private (string Text, int Shared, int SharedTail)? RenderProbe()
    {
        if (_probed)
        {
            return _probe;
        }

        const string Name = ToolCallProbe.FunctionName, Argument = ToolCallProbe.ArgumentName, Answer = "ns-probe-answer";
        try
        {
            var tool = new ToolDefinition(Name, "Probe.", new JsonObject
            {
                ["type"] = "object",
                ["properties"] = new JsonObject { [Argument] = new JsonObject { ["type"] = "string" } },
            });
            var user = new ChatMessage("user", "ns-probe-question");
            string plain = Render([user, new ChatMessage("assistant", Answer)], [tool], null, addGenerationPrompt: false);
            string call = Render([user, new ChatMessage("assistant", "", ToolCalls: [new ToolCall(Name, new JsonObject { [Argument] = ToolCallProbe.ArgumentValue })])],
                [tool], null, addGenerationPrompt: false);
            int answerAt = plain.IndexOf(Answer, StringComparison.Ordinal);
            int shared = 0;
            while (shared < answerAt && shared < call.Length && plain[shared] == call[shared])
            {
                shared++;
            }

            int tail = plain.Length - answerAt - Answer.Length, sharedTail = 0;
            while (sharedTail < tail && sharedTail < call.Length - shared && plain[^(sharedTail + 1)] == call[^(sharedTail + 1)])
            {
                sharedTail++;
            }

            if (answerAt >= 0 && call.IndexOf(Name, shared, StringComparison.Ordinal) >= 0)
            {
                _probe = (call, shared, sharedTail);
            }
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException or KeyNotFoundException)
        {
        }

        _probed = true;
        return _probe;
    }

    // The index just past the JSON value that starts at `start` (an object or array), or -1 when it does not close.
    private static int JsonEnd(string text, int start)
    {
        int depth = 0;
        bool inString = false;
        for (int i = start; i < text.Length; i++)
        {
            char c = text[i];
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
            }
            else if (c == '"')
            {
                inString = true;
            }
            else if (c is '{' or '[')
            {
                depth++;
            }
            else if (c is '}' or ']' && --depth == 0)
            {
                return i + 1;
            }
        }

        return -1;
    }

    /// <summary>Extra template variables (for example a date or a model-specific switch).</summary>
    public IReadOnlyDictionary<string, object?> Variables { get; init; } = new Dictionary<string, object?>();

    /// <inheritdoc />
    public override void Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, StringBuilder prompt) =>
        Render(messages, tools, think, addGenerationPrompt: true, prompt);

    /// <summary>
    /// Renders the conversation. With <paramref name="addGenerationPrompt"/> false the text ends after the last message,
    /// as training data is rendered.
    /// </summary>
    public string Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, bool addGenerationPrompt)
    {
        var text = new StringBuilder();
        Render(messages, tools, think, addGenerationPrompt, text);
        return text.ToString();
    }

    /// <summary>
    /// Appends the conversation to <paramref name="prompt"/> (the caller's buffer). With <paramref name="addGenerationPrompt"/>
    /// false the text ends after the last message, as training data is rendered.
    /// </summary>
    public void Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, bool addGenerationPrompt, StringBuilder prompt)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(prompt);
        ChatParts.ThrowIfUnsupported(messages, PartKinds, "The chat template " + nameof(JinjaChatTemplate));
        RenderValues(ToValues(messages), tools, think, addGenerationPrompt, prompt);
    }

    /// <summary>
    /// The kinds of message parts the template renders: text, and each kind ("image", "audio", an app's) the
    /// template writes something for. A
    /// message with an image is given to the template as Hugging Face gives it, its content a list of parts
    /// (<c>{"type": "image"}</c>, <c>{"type": "text", "text": ...}</c>); a text-only message keeps a string. Found by
    /// rendering a probe: a user turn whose content is one text part must render as the same text given as a string (the
    /// template reads lists of parts), and adding an image part before it must change the turn (Gemma 3's writes
    /// <c>&lt;start_of_image&gt;</c>).
    /// </summary>
    public override IReadOnlySet<string> PartKinds => _partKinds ??= DetectPartKinds();

    private IReadOnlySet<string>? _partKinds;

    private IReadOnlySet<string> DetectPartKinds()
    {
        const string Probe = "ns-probe-text";
        try
        {
            static List<object?> Turn(object? content) => [new Dictionary<string, object?> { ["role"] = "user", ["content"] = content }];
            var text = new Dictionary<string, object?> { ["type"] = "text", ["text"] = Probe };
            string plain = RenderValues(Turn(Probe), [], null, addGenerationPrompt: false);
            string parts = RenderValues(Turn(new List<object?> { text }), [], null, addGenerationPrompt: false);
            if (plain != parts)
            {
                return ChatParts.TextOnly;                                      // the template does not read lists of parts
            }

            // Every kind of the library's but text (image, audio): one the template writes something for.
            var kinds = new List<string> { ChatParts.Text };
            foreach (string kind in (string[])[ChatParts.Image, ChatParts.Audio])
            {
                if (kind == ChatParts.Text)
                {
                    continue;
                }

                string with = RenderValues(Turn(new List<object?> { new Dictionary<string, object?> { ["type"] = kind }, text }), [], null, addGenerationPrompt: false);
                if (with != parts && with.Contains(Probe, StringComparison.Ordinal))
                {
                    kinds.Add(kind);
                }
            }

            if (kinds.Count > 1)
            {
                return System.Collections.Frozen.FrozenSet.Create(StringComparer.Ordinal, [.. kinds]);
            }
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException or KeyNotFoundException or InvalidCastException)
        {
        }

        return ChatParts.TextOnly;
    }

    private string RenderValues(List<object?> messages, IReadOnlyList<ToolDefinition> tools, bool? think, bool addGenerationPrompt)
    {
        var text = new StringBuilder();
        RenderValues(messages, tools, think, addGenerationPrompt, text);
        return text.ToString();
    }

    private void RenderValues(List<object?> messages, IReadOnlyList<ToolDefinition> tools, bool? think, bool addGenerationPrompt, StringBuilder output)
    {
        var variables = new Dictionary<string, object?>(Variables)
        {
            ["messages"] = messages,
            ["tools"] = tools.Count > 0 ? tools.Select(ToValue).ToList<object?>() : null,
            ["add_generation_prompt"] = addGenerationPrompt,
            ["bos_token"] = BosToken,
            ["eos_token"] = EosToken,
        };
        if (think is bool enabled)
        {
            variables["enable_thinking"] = enabled;
        }

        (tools.Count > 0 && _toolTemplate is not null ? _toolTemplate : _template).Render(variables, output, Limits);
    }

    /// <summary>
    /// Loads the chat template of the model in <paramref name="folder"/> (chat_template.jinja, chat_template.json or the
    /// "chat_template" of tokenizer_config.json), or null when it has none. Stop sequences are the end-of-sequence token
    /// and every token listed as eos_token_id in generation_config.json or config.json. <paramref name="formats"/>: the
    /// tool-call formats beside the library's its calls may be written in (<see cref="Formats"/>).
    /// </summary>
    public static JinjaChatTemplate? Load(string folder, ITokenizer? tokenizer = null, IReadOnlyList<IToolCallFormat>? formats = null)
    {
        var config = ReadJson(Path.Combine(folder, "tokenizer_config.json"));
        string? source = null, toolSource = null;
        string jinjaFile = Path.Combine(folder, "chat_template.jinja");
        if (File.Exists(jinjaFile))
        {
            source = File.ReadAllText(jinjaFile);
        }
        else if (ReadJson(Path.Combine(folder, "chat_template.json"))?["chat_template"] is { } separate)
        {
            (source, toolSource) = Choose(separate);
        }
        else if (config?["chat_template"] is { } inline)
        {
            (source, toolSource) = Choose(inline);
        }

        if (source is null)
        {
            return null;
        }

        string bos = TokenText(config?["bos_token"]), eos = TokenText(config?["eos_token"]);
        string name = $"chat template of {Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder)))}";
        var stops = new List<string>();
        if (eos.Length > 0)
        {
            stops.Add(eos);
        }

        foreach (var file in new[] { "generation_config.json", "config.json" })
        {
            if (ReadJson(Path.Combine(folder, file))?["eos_token_id"] is { } ids && tokenizer is not null)
            {
                foreach (var id in ids is JsonArray array ? array.Select(i => (int)i!) : [(int)ids])
                {
                    if (id >= 0 && id < tokenizer.VocabularySize && tokenizer.TokenOf(id) is { Length: > 0 } token && !stops.Contains(token))
                    {
                        stops.Add(token);
                    }
                }
            }
        }

        bool addBos = config?["add_bos_token"] is JsonValue add && add.TryGetValue(out bool adds) && adds;
        if (tokenizer is not null)
        {
            foreach (var marker in TurnMarkers(new JinjaChatTemplate(source, stops, bos, eos, toolSource, name), tokenizer))
            {
                if (!stops.Contains(marker))
                {
                    stops.Add(marker);
                }
            }
        }

        return new JinjaChatTemplate(source, stops, bos, eos, toolSource, name) { AddBosToken = addBos, Formats = formats ?? [] };
    }

    /// <summary>
    /// The special tokens this template writes between one message and the next (rendered from a user, an assistant and a
    /// user message): the end-of-turn token and the next turn's opener. A model that writes the opener instead of its
    /// end-of-turn token has ended its reply all the same, so both stop it (a quantized model wrote the next turn's opener
    /// and repeated its answer turn after turn). Read from the template and the tokenizer, for any family; none when the
    /// template does not render such a conversation.
    /// </summary>
    public static IReadOnlyList<string> TurnMarkers(JinjaChatTemplate template, ITokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(template);
        ArgumentNullException.ThrowIfNull(tokenizer);
        const string First = "\u0001first\u0001", Second = "\u0001second\u0001";
        string text;
        try
        {
            text = template.RenderValues([Message("user", First), Message("assistant", Second), Message("user", First)], [], null, addGenerationPrompt: false);
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException or KeyNotFoundException or InvalidCastException)
        {
            return [];
        }

        int from = text.IndexOf(Second, StringComparison.Ordinal);
        int to = from < 0 ? -1 : text.IndexOf(First, from + Second.Length, StringComparison.Ordinal);
        if (to < 0)
        {
            return [];
        }

        // Which tokens are special is known to a pretrained tokenizer (its added tokens); another gives no markers.
        if (tokenizer is not IPretrainedTokenizer pretrained)
        {
            return [];
        }

        // The special tokens found in the text between the two messages, in the order they stand there (read once per load:
        // no encoding of the text, which a tokenizer without every character in its vocabulary may refuse).
        string between = text[(from + Second.Length)..to];
        var found = new List<(int At, string Token)>(2);
        for (int id = 0; id < tokenizer.VocabularySize; id++)
        {
            if (pretrained.IsSpecial(id) && tokenizer.TokenOf(id) is { Length: > 0 } token && between.IndexOf(token, StringComparison.Ordinal) is var at and >= 0
                && !found.Exists(f => f.Token == token))
            {
                found.Add((at, token));
            }
        }

        found.Sort(static (a, b) => a.At.CompareTo(b.At));
        return found.ConvertAll(static f => f.Token);

        static Dictionary<string, object?> Message(string role, string content) => new() { ["role"] = role, ["content"] = content };
    }

    private static (string? Default, string? Tools) Choose(JsonNode node)
    {
        if (node is JsonArray named)
        {
            // [{"name": "default", "template": …}, {"name": "tool_use", "template": …}]
            string? Named(string name) => (string?)named.FirstOrDefault(n => (string?)n?["name"] == name)?["template"];
            return (Named("default") ?? (string?)named[0]?["template"], Named("tool_use"));
        }

        return ((string?)node, null);
    }

    private static string TokenText(JsonNode? node) => node switch
    {
        JsonObject o => (string?)o["content"] ?? "",
        JsonValue v when v.TryGetValue<string>(out var s) => s,
        _ => "",
    };

    private static JsonObject? ReadJson(string path) =>
        File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) as JsonObject : null;

    // Tool calls get ids ("call00000", nine characters as some templates require), and each tool result the id of the
    // earliest call not yet answered.
    private static List<object?> ToValues(IReadOnlyList<ChatMessage> messages)
    {
        var values = new List<object?>();
        var pending = new Queue<string>();
        int next = 0;
        foreach (var message in messages)
        {
            var value = ToValue(message, () =>
            {
                string id = string.Create(CultureInfo.InvariantCulture, $"call{next++:D5}");
                pending.Enqueue(id);
                return id;
            });
            if (message.Role == "tool" && pending.TryDequeue(out var answered))
            {
                value["tool_call_id"] = answered;
            }

            values.Add(value);
        }

        return values;
    }

    private static Dictionary<string, object?> ToValue(ChatMessage message, Func<string> newId)
    {
        // A message with a part other than text gets its content as a list of parts, as Hugging Face's processors give it.
        object? content = message.Parts.All(p => p is ChatText) ? message.Content : message.Parts.Select(PartValue).ToList();
        var value = new Dictionary<string, object?> { ["role"] = message.Role, ["content"] = content };
        if (message.Thinking is not null)
        {
            value["reasoning_content"] = message.Thinking;
            value["thinking"] = message.Thinking;                   // the name GPT-OSS's template reads
        }

        if (message.ToolCalls is { Count: > 0 } calls)
        {
            value["tool_calls"] = calls.Select(c => (object?)new Dictionary<string, object?>
            {
                ["type"] = "function",
                ["id"] = newId(),
                ["function"] = new Dictionary<string, object?> { ["name"] = c.Name, ["arguments"] = FromJson(c.Arguments) },
            }).ToList();
        }

        if (message.ToolName is not null)
        {
            value["name"] = message.ToolName;
        }

        return value;
    }

    // A content part as templates read it: {"type": "text", "text": ...}, {"type": "image"}, or {"type": kind} for others.
    private static object? PartValue(ChatPart part) => part switch
    {
        ChatText text => new Dictionary<string, object?> { ["type"] = ChatParts.Text, ["text"] = text.Text },
        _ => new Dictionary<string, object?> { ["type"] = part.Kind },
    };

    private static Dictionary<string, object?> ToValue(ToolDefinition tool)
    {
        var function = new Dictionary<string, object?> { ["name"] = tool.Name };
        if (tool.Description is not null)
        {
            function["description"] = tool.Description;
        }

        if (tool.Parameters is not null)
        {
            function["parameters"] = FromJson(tool.Parameters);
        }

        return new Dictionary<string, object?> { ["type"] = "function", ["function"] = function };
    }

    /// <summary>A JSON value as a template value (dicts keep their key order).</summary>
    internal static object? FromJson(JsonNode? node) => node switch
    {
        null => null,
        JsonObject o => o.ToDictionary(p => p.Key, p => FromJson(p.Value)),
        JsonArray a => a.Select(FromJson).ToList(),
        JsonValue v => v.GetValueKind() switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.String => v.GetValue<string>(),
            JsonValueKind.Number => Number(v),
            _ => null,
        },
        _ => node.ToJsonString(),
    };

    // A long when the number's JSON text is an integer that fits, else a double; parsed JSON is read as its raw UTF-8 text.
    private static object Number(JsonValue v)
    {
        if (v.TryGetValue(out JsonElement element))
        {
            var utf8 = System.Runtime.InteropServices.JsonMarshal.GetRawUtf8Value(element);
            return long.TryParse(utf8, NumberStyles.Integer, CultureInfo.InvariantCulture, out long l)
                ? (object)l : double.Parse(utf8, NumberStyles.Float, CultureInfo.InvariantCulture);
        }

        string text = v.ToJsonString();
        return long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out long n)
            ? (object)n : double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
    }
}

