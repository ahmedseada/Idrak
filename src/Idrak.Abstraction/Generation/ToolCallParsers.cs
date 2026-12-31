// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// The shape most formats share, as a base for a format's parser (the library's "json" and "pythonic", and plug-ins'):
/// answer text, then calls between an opening and a closing marker (the closing one may be missing: the calls run to the
/// end of the turn). A format without an opening marker writes a call as the whole answer, decided by how the answer
/// starts (<see cref="Decide"/>) and held to the end of the turn. Text that may still turn out to be a marker is held back
/// until it can be decided; a body that does not parse (<see cref="Parse"/> returns null) stays answer text.
/// </summary>
public abstract class MarkedToolCallParser : IToolCallParser
{
    private enum Mode { Text, Call, Whole }

    private readonly CharBuffer _pending = new(), _call = new();
    private readonly StringBuilder _content = new();
    private int _searched;                                      // leading characters of _call known not to hold the closing marker
    private Mode _mode;
    private bool _decided;                                      // whole-answer calls may only open the answer

    /// <summary>A parser for one reply made for <paramref name="context"/>.</summary>
    protected MarkedToolCallParser(ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        Context = context;
    }

    /// <summary>What the parser was made for: the template and the request's tools.</summary>
    protected ToolCallContext Context { get; }

    /// <summary>The text before calls; empty: calls are only written as the whole answer.</summary>
    protected abstract string Open { get; }

    /// <summary>The text after calls; empty: they run to the end of the turn.</summary>
    protected abstract string Close { get; }

    /// <summary>The calls in the text between the markers (or in the whole answer), or null when it is not calls (it stays text).</summary>
    protected abstract List<ToolCall>? Parse(string body);

    /// <summary>For a format without an opening marker, from the answer's first characters (leading whitespace removed): 1 when it is a call, 0 when not, -1 when more text is needed.</summary>
    protected virtual int Decide(ReadOnlySpan<char> start) => 0;

    /// <inheritdoc/>
    public ChatDelta Feed(ReadOnlySpan<char> text)
    {
        _pending.Append(text);
        return Drain(final: false);
    }

    /// <inheritdoc/>
    public ChatDelta Finish() => Drain(final: true);

    private ChatDelta Drain(bool final)
    {
        var content = _content.Clear();
        List<ToolCall>? calls = null;
        while (true)
        {
            var p = _pending.Span;
            if (!_decided)
            {
                if (Open.Length > 0)
                {
                    _decided = true;
                    continue;
                }

                var trimmed = p.TrimStart();
                if (trimmed.Length == 0 && !final)
                {
                    return Result();
                }

                int decision = trimmed.Length == 0 ? 0 : Decide(trimmed);
                if (decision < 0 && !final)
                {
                    return Result();                                        // still undecided
                }

                _decided = true;
                if (decision > 0)
                {
                    _pending.Remove(p.Length - trimmed.Length);
                    _mode = Mode.Whole;
                }

                continue;
            }

            switch (_mode)
            {
                case Mode.Whole:
                {
                    if (!final)
                    {
                        return Result();
                    }

                    string answer = p.ToString();
                    _pending.Clear();
                    if (Parse(answer) is { } parsed)
                    {
                        (calls ??= []).AddRange(parsed);
                    }
                    else
                    {
                        content.Append(answer);
                    }

                    _mode = Mode.Text;
                    return Result();
                }

                case Mode.Call:
                {
                    // Accumulate first, so a closing marker split across pieces is still found; only the new text (and
                    // the marker's length before it) can hold the first match.
                    string close = Close;
                    _call.Append(p);
                    _pending.Clear();
                    var all = _call.Span;
                    int at = -1;
                    if (close.Length > 0)
                    {
                        int from = Math.Max(0, _searched - close.Length + 1);
                        at = all[from..].IndexOf(close, StringComparison.Ordinal);
                        at = at < 0 ? -1 : at + from;
                    }

                    if (at < 0 && !final)
                    {
                        _searched = all.Length;
                        return Result();
                    }

                    var body = at >= 0 ? all[..at] : all;
                    if (at >= 0)
                    {
                        _pending.Append(all[(at + close.Length)..]);
                    }

                    if (Parse(body.ToString()) is { } parsed)
                    {
                        (calls ??= []).AddRange(parsed);
                    }
                    else
                    {
                        content.Append(Open).Append(body).Append(at >= 0 ? close : "");    // not a valid call: keep as text
                    }

                    _call.Clear();
                    _searched = 0;
                    _mode = Mode.Text;
                    if (_pending.Length == 0)
                    {
                        return Result();
                    }

                    continue;
                }

                default:
                {
                    if (p.Length == 0)
                    {
                        return Result();
                    }

                    string open = Open;
                    if (open.Length == 0)
                    {
                        content.Append(p);
                        _pending.Clear();
                        return Result();
                    }

                    int at = p.IndexOf(open, StringComparison.Ordinal);
                    if (at >= 0)
                    {
                        content.Append(p[..at]);
                        _pending.Remove(at + open.Length);
                        _mode = Mode.Call;
                        continue;
                    }

                    int safe = final ? p.Length : ToolCallText.SafeLength(p, open);
                    content.Append(p[..safe]);
                    _pending.Remove(safe);
                    return Result();
                }
            }
        }

        ChatDelta Result() => new(content.ToString(), "", calls ?? (IReadOnlyList<ToolCall>)[]);
    }
}

/// <summary>JSON calls in the template's <see cref="ToolCallFormat"/>: between tags, as the whole answer, or as a list.</summary>
internal sealed class JsonToolCallParser(ToolCallContext context) : MarkedToolCallParser(context)
{
    private readonly ToolCallFormat _format = context.Template.ToolCalls;

    protected override string Open => _format.Open;

    protected override string Close => _format.Close;

    // A bare answer is a call when it starts with '{' or '[' (or Llama 3.1's <|python_tag|>).
    protected override int Decide(ReadOnlySpan<char> start) =>
        start[0] is '{' or '[' || start.StartsWith(ToolCallText.PythonTag, StringComparison.Ordinal) ? 1
        : ToolCallText.PythonTag.AsSpan().StartsWith(start, StringComparison.Ordinal) ? -1 : 0;

    protected override List<ToolCall>? Parse(string body)
    {
        if (_format.Open.Length > 0)
        {
            return ToolCallText.JsonCalls(body, _format.ArgumentsKey, null);
        }

        // The whole answer: one call or a list; Llama 3.1 may put <|python_tag|> first and separate calls with ';', and
        // calls its built-in tools as name.call(key="value").
        string text = body.Trim();
        bool tagged = text.StartsWith(ToolCallText.PythonTag, StringComparison.Ordinal);
        if (tagged)
        {
            text = text[ToolCallText.PythonTag.Length..].Trim();
        }

        var calls = ToolCallText.JsonCalls(text, _format.ArgumentsKey, Context);
        if (calls is null && text.Length > 0 && text[0] == '{')
        {
            calls = ToolCallText.JsonCallSequence(text, _format.ArgumentsKey, Context);
        }

        if (calls is null && tagged && PythonCalls.Parse(text, builtIn: true) is { } builtIn && builtIn.All(c => Context.Allows(c.Name)))
        {
            calls = builtIn;
        }

        return calls;
    }
}

/// <summary>A Python list of calls as the whole answer: <c>[get_weather(city="Paris", days=3), now()]</c>.</summary>
internal sealed class PythonicToolCallParser(ToolCallContext context) : MarkedToolCallParser(context)
{
    protected override string Open => "";

    protected override string Close => "";

    protected override int Decide(ReadOnlySpan<char> start) =>
        start[0] == '[' || start.StartsWith(ToolCallText.PythonTag, StringComparison.Ordinal) ? 1
        : ToolCallText.PythonTag.AsSpan().StartsWith(start, StringComparison.Ordinal) ? -1 : 0;

    protected override List<ToolCall>? Parse(string body)
    {
        string text = body.Trim();
        if (text.StartsWith(ToolCallText.PythonTag, StringComparison.Ordinal))
        {
            text = text[ToolCallText.PythonTag.Length..].Trim();
        }

        return PythonCalls.Parse(text, builtIn: false) is { } calls && calls.All(c => Context.Allows(c.Name)) ? calls : null;
    }
}

/// <summary>Helpers the tool-call parsers share (the library's and plug-ins').</summary>
public static class ToolCallText
{
    /// <summary>The token Llama 3.1 may write before a call.</summary>
    public const string PythonTag = "<|python_tag|>";

    /// <summary>Length of <paramref name="text"/> that cannot be the start of <paramref name="tag"/>.</summary>
    public static int SafeLength(ReadOnlySpan<char> text, string tag)
    {
        for (int keep = Math.Min(tag.Length - 1, text.Length); keep > 0; keep--)
        {
            if (tag.AsSpan().StartsWith(text[^keep..], StringComparison.Ordinal))
            {
                return text.Length - keep;
            }
        }

        return text.Length;
    }

    /// <summary>
    /// The JSON value in <paramref name="text"/>, or null when it does not parse. A name an object holds twice (a model may
    /// write an argument again) keeps its last value.
    /// </summary>
    public static JsonNode? TryParse(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        try
        {
            return Node(JsonElement.Parse(text));
        }
        catch (JsonException)
        {
            return null;
        }
    }

    // The value as nodes, each name of an object once, with its last value: JsonNode.Parse takes an object with a name
    // twice and throws ArgumentException when it is first read, which may be long after (the next prompt's template).
    private static JsonNode? Node(JsonElement value)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                var o = new JsonObject();
                foreach (var property in value.EnumerateObject())
                {
                    o[property.Name] = Node(property.Value);
                }

                return o;
            case JsonValueKind.Array:
                var array = new JsonArray();
                foreach (var item in value.EnumerateArray())
                {
                    array.Add(Node(item));
                }

                return array;
            case JsonValueKind.Null:
                return null;
            default:
                return JsonValue.Create(value);
        }
    }

    /// <summary>Arguments as an object: an object, or a string holding one; null for anything else.</summary>
    public static JsonObject? Arguments(JsonNode? node) => node switch
    {
        JsonObject o => o,
        JsonValue v when v.TryGetValue<string>(out var s) && TryParse(s) is JsonObject parsed => parsed,
        _ => null,
    };

    /// <summary>
    /// One call ({"name", <paramref name="argumentsKey"/>}) or a list of them; null when the text is not calls, or when
    /// <paramref name="names"/> is given and a call names a tool it does not allow.
    /// </summary>
    public static List<ToolCall>? JsonCalls(string json, string argumentsKey, ToolCallContext? names)
    {
        try
        {
            var node = Node(JsonElement.Parse(json.Trim()));
            return Calls(node is JsonArray array ? [.. array] : [node], argumentsKey, names);
        }
        catch (JsonException)
        {
        }
        catch (InvalidOperationException)
        {
        }

        return null;
    }

    /// <summary>Calls written one after another, separated by ';' or whitespace: {…}; {…}.</summary>
    public static List<ToolCall>? JsonCallSequence(string text, string argumentsKey, ToolCallContext? names)
    {
        var items = new List<JsonNode?>();
        int at = 0;
        while (at < text.Length)
        {
            int end = JsonValueEnd(text, at);
            if (end < 0 || TryParse(text[at..end]) is not JsonObject item)
            {
                return null;
            }

            items.Add(item);
            at = end;
            while (at < text.Length && (char.IsWhiteSpace(text[at]) || text[at] == ';'))
            {
                at++;
            }
        }

        return items.Count > 1 ? Calls(items, argumentsKey, names) : null;
    }

    private const string Fence = "```";

    // Models that write calls as text also write trailing commas and comments in them.
    private static readonly JsonReaderOptions LenientReader = new() { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip };
    private static readonly JsonDocumentOptions LenientDocument = new() { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip };

    /// <summary>
    /// The tool calls a reply wrote as text instead of in its template's format (a small model's habit: markdown code
    /// fences, or JSON in its prose), read after the turn when the template's parser found none. Fenced blocks first, in
    /// order: each one whose body opens as a call does (```json, a bare ``` or another language's fence); when no
    /// fence holds a call, each value in the text that opens as a call does (<c>{"</c> or <c>[{</c>), in order (inside an
    /// object that is not a call too, so a call nested in a wrapper is found; a list that is not calls stays text whole). A value
    /// runs from its opening brace to where it closes (what follows, such as one '}' too many, is ignored), trailing
    /// commas and comments allowed; it is a call (<c>{"name": …, "arguments": {…}}</c>, the template's arguments key or
    /// "parameters" too) or a list of calls, and it is taken only when every name is a tool of
    /// <paramref name="context"/>'s request that it allows (<see cref="ToolCallContext.Allows"/>): an example naming
    /// another tool, or no tool, stays text. Null when the text holds no call. Text with no value naming an offered tool
    /// allocates nothing (its values are checked as UTF-8 in a pooled buffer); only the calls taken are built.
    /// </summary>
    public static List<ToolCall>? CallsInText(ReadOnlySpan<char> text, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        List<ToolCall>? calls = null;
        int at = 0;
        while (NextFence(text, at, out _, out int body))
        {
            int open = body + (text[body..].Length - text[body..].TrimStart().Length);
            int end = open < text.Length && text[open] is '{' or '[' && OpensLikeCall(text, open) ? JsonValueEnd(text, open) : -1;
            if (end > 0)
            {
                TakeCalls(text[open..end], context, ref calls);
            }

            at = FenceEnd(text, Math.Max(body, end));
        }

        if (calls is not null)
        {
            return calls;
        }

        for (at = 0; at < text.Length;)
        {
            int open = text[at..].IndexOfAny('{', '[');
            if (open < 0)
            {
                break;
            }

            open += at;
            int end = OpensLikeCall(text, open) ? JsonValueEnd(text, open) : -1;
            // A list not taken stays text whole (one of its items naming an offered tool is not a call of its own); an
            // object not taken is searched inside (a call nested in a wrapper: {"function": {"name": …}}).
            at = end > 0 && (TakeCalls(text[open..end], context, ref calls) || text[open] == '[') ? end : open + 1;
        }

        return calls;
    }

    /// <summary>
    /// Whether text with no call read from it still looks like calls the model meant to make: a fenced block of JSON
    /// (```json or a bare ```) whose body opens with '{' or '[', or <c>"name"</c> followed by the name of one of
    /// <paramref name="context"/>'s tools it allows (<c>"name": "write_file"</c>). What a coding agent asks the model to
    /// write again in its template's format. Allocates nothing.
    /// </summary>
    public static bool LooksLikeCall(ReadOnlySpan<char> text, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        int at = 0;
        while (NextFence(text, at, out var info, out int body))
        {
            var language = text[info].Trim();
            var rest = text[body..].TrimStart();
            if ((language.IsEmpty || language.Equals("json", StringComparison.OrdinalIgnoreCase)) && rest.Length > 0 && rest[0] is '{' or '[')
            {
                return true;
            }

            at = FenceEnd(text, body);
        }

        var tools = context.Tools;
        for (at = 0; at < text.Length;)
        {
            int key = text[at..].IndexOf("\"name\"", StringComparison.Ordinal);
            if (key < 0)
            {
                return false;
            }

            at += key + 6;
            var rest = text[at..].TrimStart();
            if (rest.Length == 0 || rest[0] != ':')
            {
                continue;
            }

            rest = rest[1..].TrimStart();
            if (rest.Length == 0 || rest[0] != '"')
            {
                continue;
            }

            rest = rest[1..];
            for (int i = 0; i < tools.Count; i++)
            {
                string name = tools[i].Name;
                if (rest.Length > name.Length && rest[name.Length] == '"' && rest.StartsWith(name, StringComparison.Ordinal) && context.Allows(name))
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>
    /// The first call in <paramref name="text"/> that is meant as a call but is not valid JSON, so neither the template's
    /// parser nor <see cref="CallsInText"/> could read it: a body between the template's call markers, the body of a
    /// ```json (or bare ```) fence, or an object whose <c>"name"</c> is one of <paramref name="context"/>'s tools it
    /// allows, each opening as a call does (<c>{"</c> or <c>[{</c>) but failing to parse where it stands (trailing
    /// commas, comments and raw line breaks inside strings are allowed, as <see cref="CallsInText"/> reads them): where
    /// in the call reading stopped, the reader's message and the rule it broke (<see cref="MalformedToolCall"/>). Null
    /// when every such call parses. Nothing is repaired: the model is told what to write again. Each candidate is
    /// checked as UTF-8 in a pooled buffer.
    /// </summary>
    public static MalformedToolCall? MalformedCall(ReadOnlySpan<char> text, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var format = context.Template.ToolCalls;
        if (format.Open.Length > 0)
        {
            for (int at = 0; at < text.Length;)
            {
                int open = text[at..].IndexOf(format.Open, StringComparison.Ordinal);
                if (open < 0)
                {
                    break;
                }

                int body = at + open + format.Open.Length;
                int close = format.Close.Length > 0 ? text[body..].IndexOf(format.Close, StringComparison.Ordinal) : -1;
                int end = close < 0 ? text.Length : body + close;
                if (Unreadable(text[body..end], context) is { } found)
                {
                    return found;
                }

                at = close < 0 ? text.Length : end + format.Close.Length;
            }
        }

        for (int at = 0; NextFence(text, at, out var info, out int body);)
        {
            var language = text[info].Trim();
            int close = body < text.Length ? text[body..].IndexOf(Fence, StringComparison.Ordinal) : -1;
            int end = close < 0 ? text.Length : body + close;
            if ((language.IsEmpty || language.Equals("json", StringComparison.OrdinalIgnoreCase)) && Unreadable(text[body..end], context) is { } found)
            {
                return found;
            }

            at = close < 0 ? text.Length : end + Fence.Length;
        }

        for (int at = 0; at < text.Length;)
        {
            int key = text[at..].IndexOf("\"name\"", StringComparison.Ordinal);
            if (key < 0)
            {
                break;
            }

            key += at;
            at = key + 6;
            int brace = key - (text[..key].Length - text[..key].TrimEnd().Length) - 1;
            if (brace >= 0 && text[brace] == '{' && OfferedName(text[at..], context) is not null && Unreadable(text[brace..], context) is { } found)
            {
                return found;
            }
        }

        return null;
    }

    // The tool named right after a "name" key (`: "write_file"`), when it is one of the request's tools it allows.
    private static string? OfferedName(ReadOnlySpan<char> afterKey, ToolCallContext context)
    {
        var rest = afterKey.TrimStart();
        if (rest.Length == 0 || rest[0] != ':')
        {
            return null;
        }

        rest = rest[1..].TrimStart();
        if (rest.Length == 0 || rest[0] != '"')
        {
            return null;
        }

        rest = rest[1..];
        int quote = rest.IndexOf('"');
        if (quote <= 0)
        {
            return null;
        }

        var tools = context.Tools;
        for (int i = 0; i < tools.Count; i++)
        {
            if (rest[..quote].SequenceEqual(tools[i].Name) && context.Allows(tools[i].Name))
            {
                return tools[i].Name;
            }
        }

        return null;
    }

    // The call opening `region` (after whitespace) when it opens as a call but does not parse, else null.
    private static MalformedToolCall? Unreadable(ReadOnlySpan<char> region, ToolCallContext context)
    {
        var json = region.TrimStart();
        if (json.Length == 0 || json[0] is not ('{' or '[') || !OpensLikeCall(json, 0) || ReadError(json) is not { } read)
        {
            return null;
        }

        var (position, error) = read;

        if (EscapedControls(json) is { } escaped && ReadError(escaped) is null)
        {
            return null;                                                     // raw line breaks in a string: CallsInText reads it
        }

        string? name = null;
        int key = json.IndexOf("\"name\"", StringComparison.Ordinal);
        if (key >= 0)
        {
            name = OfferedName(json[(key + 6)..], context);
        }

        char at = position < json.Length ? json[position] : '\0';
        string hint = at == '\''
            ? "strings are written in double quotes (\"...\"), never in single quotes, and a double quote inside a string is written \\\""
            : position >= json.Length || error.Contains("end of", StringComparison.OrdinalIgnoreCase)
                ? "the call ends before its JSON is closed: every { and [ needs its } and ], and every string its closing \""
                : error.Contains("after a value", StringComparison.Ordinal) || error.Contains("after a property", StringComparison.Ordinal)
                    ? $"the arguments and the values in a list are separated by commas, not '{at}'"
                    : "strings use double quotes, the arguments are separated by commas, and a double quote or backslash inside a string is written \\\" or \\\\";
        return new MalformedToolCall(name, position, error, hint);
    }

    // Where reading the JSON value that opens `json` stops (a character index into it) and the reader's message; null when
    // the value reads to its end.
    private static (int Position, string Error)? ReadError(ReadOnlySpan<char> json)
    {
        byte[] utf8 = ArrayPool<byte>.Shared.Rent(Encoding.UTF8.GetMaxByteCount(json.Length));
        try
        {
            int length = Encoding.UTF8.GetBytes(json, utf8);
            var bytes = utf8.AsSpan(0, length);
            try
            {
                var reader = new Utf8JsonReader(bytes, isFinalBlock: true, new JsonReaderState(LenientReader));
                while (reader.Read())
                {
                    if (reader.CurrentDepth == 0 && reader.TokenType is JsonTokenType.EndObject or JsonTokenType.EndArray)
                    {
                        return null;
                    }
                }

                return (json.Length, "the text ends before the value is closed");
            }
            catch (JsonException ex)
            {
                // The reader's line and byte in that line, as a character index (its lines are split at '\n').
                long line = ex.LineNumber ?? 0;
                int start = 0;
                for (; line > 0 && start < bytes.Length; line--)
                {
                    int next = bytes[start..].IndexOf((byte)'\n');
                    start = next < 0 ? bytes.Length : start + next + 1;
                }

                int offset = (int)Math.Min(bytes.Length, start + (ex.BytePositionInLine ?? 0));
                string message = ex.Message;
                int cut = message.IndexOf(" LineNumber:", StringComparison.Ordinal);
                message = (cut < 0 ? message : message[..cut]).TrimEnd().TrimEnd('.');
                return (Encoding.UTF8.GetCharCount(bytes[..offset]), message);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(utf8);
        }
    }

    // The next fence at or after `at`: its info string (the language) and where its body starts (after the fence's line).
    private static bool NextFence(ReadOnlySpan<char> text, int at, out Range info, out int body)
    {
        (info, body) = (default, -1);
        if (at >= text.Length)
        {
            return false;
        }

        int fence = text[at..].IndexOf(Fence, StringComparison.Ordinal);
        if (fence < 0)
        {
            return false;
        }

        int infoStart = at + fence + Fence.Length;
        int line = text[infoStart..].IndexOf('\n');
        int infoEnd = line < 0 ? text.Length : infoStart + line;
        (info, body) = (infoStart..infoEnd, line < 0 ? text.Length : infoEnd + 1);
        return true;
    }

    // Just past the fence that closes a block, searched from `from`; the end of the text when it is not closed.
    private static int FenceEnd(ReadOnlySpan<char> text, int from)
    {
        if (from >= text.Length)
        {
            return text.Length;
        }

        int close = text[from..].IndexOf(Fence, StringComparison.Ordinal);
        return close < 0 ? text.Length : from + close + Fence.Length;
    }

    // '{' then a key, or '[' then an object: the way a call or a list of calls opens.
    private static bool OpensLikeCall(ReadOnlySpan<char> text, int open)
    {
        var rest = text[(open + 1)..].TrimStart();
        return rest.Length > 0 && rest[0] == (text[open] == '{' ? '"' : '{');
    }

    // The calls in one JSON value when every one names an offered tool: checked on the UTF-8 bytes first, so a value
    // that is not calls builds nothing.
    // A value read as written, else (a model's habit: a file's content written with raw line breaks inside the JSON
    // string) with the control characters inside its strings escaped. A value that parses as written is never changed.
    private static bool TakeCalls(ReadOnlySpan<char> json, ToolCallContext context, ref List<ToolCall>? calls) =>
        TakeCallsAsWritten(json, context, ref calls) || EscapedControls(json) is { } escaped && TakeCallsAsWritten(escaped, context, ref calls);

    // The JSON text with each control character inside a string written as its escape (\n, \r, \t, \u00XX), or null when
    // its strings hold none.
    private static string? EscapedControls(ReadOnlySpan<char> json)
    {
        StringBuilder? escaped = null;
        bool inString = false;
        int copied = 0;
        for (int i = 0; i < json.Length; i++)
        {
            char c = json[i];
            if (!inString)
            {
                inString = c == '"';
                continue;
            }

            if (c == '\\')
            {
                i++;
                continue;
            }

            if (c == '"')
            {
                inString = false;
                continue;
            }

            if (c >= ' ')
            {
                continue;
            }

            escaped ??= new StringBuilder(json.Length + 64);
            escaped.Append(json[copied..i]).Append(c switch
            {
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                _ => "\\u" + ((int)c).ToString("x4", CultureInfo.InvariantCulture),
            });
            copied = i + 1;
        }

        return escaped?.Append(json[copied..]).ToString();
    }

    private static bool TakeCallsAsWritten(ReadOnlySpan<char> json, ToolCallContext context, ref List<ToolCall>? calls)
    {
        byte[] utf8 = ArrayPool<byte>.Shared.Rent(Encoding.UTF8.GetMaxByteCount(json.Length));
        try
        {
            int length = Encoding.UTF8.GetBytes(json, utf8);
            var bytes = utf8.AsSpan(0, length);
            if (!NamesOfferedTools(bytes, context))
            {
                return false;
            }

            var node = Node(JsonElement.Parse(bytes, LenientDocument));
            if (Calls(node is JsonArray array ? [.. array] : [node], context.Template.ToolCalls.ArgumentsKey, context) is not { } taken)
            {
                return false;
            }

            (calls ??= []).AddRange(taken);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(utf8);
        }
    }

    // Whether the value is a call object, or a non-empty list of them, each naming one of the request's tools it allows.
    private static bool NamesOfferedTools(ReadOnlySpan<byte> json, ToolCallContext context)
    {
        var reader = new Utf8JsonReader(json, LenientReader);
        if (!reader.Read())
        {
            return false;
        }

        bool list = reader.TokenType == JsonTokenType.StartArray;
        if (list && !reader.Read())
        {
            return false;
        }

        int items = 0;
        while (true)
        {
            if (list && reader.TokenType == JsonTokenType.EndArray)
            {
                return items > 0;
            }

            if (reader.TokenType != JsonTokenType.StartObject)
            {
                return false;
            }

            bool named = false;
            while (reader.Read() && reader.TokenType == JsonTokenType.PropertyName)
            {
                bool isName = reader.ValueTextEquals("name"u8);
                if (!reader.Read())
                {
                    return false;
                }

                if (isName)
                {
                    if (reader.TokenType != JsonTokenType.String || !Offered(ref reader, context))
                    {
                        return false;
                    }

                    named = true;
                }
                else
                {
                    reader.Skip();
                }
            }

            if (reader.TokenType != JsonTokenType.EndObject || !named)
            {
                return false;
            }

            items++;
            if (!list)
            {
                return true;
            }

            if (!reader.Read())
            {
                return false;
            }
        }
    }

    private static bool Offered(ref Utf8JsonReader reader, ToolCallContext context)
    {
        var tools = context.Tools;
        for (int i = 0; i < tools.Count; i++)
        {
            if (reader.ValueTextEquals(tools[i].Name))
            {
                return context.Allows(tools[i].Name);
            }
        }

        return false;
    }

    private static List<ToolCall>? Calls(List<JsonNode?> items, string argumentsKey, ToolCallContext? names)
    {
        var calls = new List<ToolCall>();
        foreach (var item in items)
        {
            if (item is not JsonObject o || o["name"] is not JsonValue nameValue || !nameValue.TryGetValue<string>(out var name) || name.Length == 0
                || (names is not null && !names.Allows(name)))
            {
                return null;
            }

            var args = (o[argumentsKey] ?? o["arguments"] ?? o["parameters"]) switch
            {
                JsonObject a => (JsonObject)a.DeepClone(),
                JsonValue v when v.TryGetValue<string>(out var s) && Node(JsonElement.Parse(s)) is JsonObject parsed => parsed,
                _ => new JsonObject(),
            };
            calls.Add(new ToolCall(name, args));
        }

        return calls.Count > 0 ? calls : null;
    }

    /// <summary>The index just past the JSON object or array that starts at <paramref name="start"/>, or -1 when it does not close there.</summary>
    public static int JsonValueEnd(string text, int start) => JsonValueEnd(text.AsSpan(), start);

    /// <summary>The index just past the JSON object or array that starts at <paramref name="start"/>, or -1 when it does not close there.</summary>
    public static int JsonValueEnd(ReadOnlySpan<char> text, int start)
    {
        if (start >= text.Length || text[start] is not ('{' or '['))
        {
            return -1;
        }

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
}

/// <summary>
/// A tool call written as text that could not be read (<see cref="ToolCallText.MalformedCall"/>): where reading its
/// JSON stopped and why, for a correction that tells the model what to write again.
/// </summary>
/// <param name="Name">The offered tool the call names, or null when it names none that could be found.</param>
/// <param name="Position">The character of the call (0-based, from its opening brace) where reading stopped.</param>
/// <param name="Error">The JSON reader's message.</param>
/// <param name="Hint">The JSON rule the call broke there, in words.</param>
public sealed record MalformedToolCall(string? Name, int Position, string Error, string Hint)
{
    /// <summary>
    /// The problem as one clause for the model: "your edit_file call is not valid JSON at character 213 of the call
    /// (the reader's message): strings are written in double quotes ...".
    /// </summary>
    public string Describe() =>
        $"your {Name ?? "tool"} call is not valid JSON at character {(Position + 1).ToString(CultureInfo.InvariantCulture)} of the call ({Error}): {Hint}";
}

/// <summary>
/// Python call syntax: <c>[f(a=1, b="x"), g()]</c> or one call, keyword arguments only, values as Python literals
/// (strings, numbers, True/False/None, lists, tuples and dicts; JSON's true/false/null too).
/// </summary>
internal static class PythonCalls
{
    /// <summary>
    /// The calls in <paramref name="text"/>, or null when it is not calls. With <paramref name="builtIn"/> a name ending in
    /// ".call" loses it (Llama 3.1's built-in tools: <c>brave_search.call(query="…")</c>).
    /// </summary>
    public static List<ToolCall>? Parse(string text, bool builtIn)
    {
        int at = 0;
        try
        {
            var calls = new List<ToolCall>();
            Skip(text, ref at);
            bool list = at < text.Length && text[at] == '[';
            if (list)
            {
                at++;
            }

            while (true)
            {
                Skip(text, ref at);
                if (list && at < text.Length && text[at] == ']' && calls.Count > 0)
                {
                    at++;
                    break;
                }

                int nameStart = at;
                while (at < text.Length && (char.IsLetterOrDigit(text[at]) || text[at] is '_' or '.' or '-'))
                {
                    at++;
                }

                string name = text[nameStart..at];
                if (name.Length == 0 || char.IsDigit(name[0]))
                {
                    return null;
                }

                if (builtIn && name.EndsWith(".call", StringComparison.Ordinal))
                {
                    name = name[..^5];
                }

                Skip(text, ref at);
                Expect(text, ref at, '(');
                var arguments = new JsonObject();
                while (true)
                {
                    Skip(text, ref at);
                    if (Peek(text, at) == ')')
                    {
                        at++;
                        break;
                    }

                    int keyStart = at;
                    while (at < text.Length && (char.IsLetterOrDigit(text[at]) || text[at] == '_'))
                    {
                        at++;
                    }

                    string key = text[keyStart..at];
                    Skip(text, ref at);
                    if (key.Length == 0 || Peek(text, at) != '=')
                    {
                        return null;                                         // positional arguments have no name to map to
                    }

                    at++;
                    arguments[key] = Value(text, ref at);
                    Skip(text, ref at);
                    if (Peek(text, at) == ',')
                    {
                        at++;
                    }
                    else if (Peek(text, at) != ')')
                    {
                        return null;
                    }
                }

                calls.Add(new ToolCall(name, arguments));
                Skip(text, ref at);
                if (!list)
                {
                    break;
                }

                if (Peek(text, at) == ',')
                {
                    at++;
                }
                else if (Peek(text, at) != ']')
                {
                    return null;
                }
            }

            Skip(text, ref at);
            return at == text.Length && calls.Count > 0 ? calls : null;
        }
        catch (FormatException)
        {
            return null;
        }
    }

    private static JsonNode? Value(string text, ref int at)
    {
        Skip(text, ref at);
        char c = Peek(text, at);
        switch (c)
        {
            case '"' or '\'':
                return JsonValue.Create(String(text, ref at));
            case '[' or '(':
            {
                char close = c == '[' ? ']' : ')';
                at++;
                var array = new JsonArray();
                while (true)
                {
                    Skip(text, ref at);
                    if (Peek(text, at) == close)
                    {
                        at++;
                        return array;
                    }

                    array.Add(Value(text, ref at));
                    Skip(text, ref at);
                    if (Peek(text, at) == ',')
                    {
                        at++;
                    }
                    else if (Peek(text, at) != close)
                    {
                        throw new FormatException();
                    }
                }
            }

            case '{':
            {
                at++;
                var obj = new JsonObject();
                while (true)
                {
                    Skip(text, ref at);
                    if (Peek(text, at) == '}')
                    {
                        at++;
                        return obj;
                    }

                    var key = Value(text, ref at);
                    Skip(text, ref at);
                    Expect(text, ref at, ':');
                    obj[key?.ToString() ?? "None"] = Value(text, ref at);
                    Skip(text, ref at);
                    if (Peek(text, at) == ',')
                    {
                        at++;
                    }
                    else if (Peek(text, at) != '}')
                    {
                        throw new FormatException();
                    }
                }
            }

            default:
            {
                int start = at;
                while (at < text.Length && (char.IsLetterOrDigit(text[at]) || text[at] is '_' or '.' or '-' or '+'))
                {
                    at++;
                }

                string word = text[start..at];
                return word switch
                {
                    "True" or "true" => JsonValue.Create(true),
                    "False" or "false" => JsonValue.Create(false),
                    "None" or "null" => null,
                    _ when long.TryParse(word, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long l) => JsonValue.Create(l),
                    _ when word.Length > 0 && (char.IsDigit(word[0]) || word[0] is '-' or '+' or '.')
                        && double.TryParse(word, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) => JsonValue.Create(d),
                    _ => throw new FormatException(),
                };
            }
        }
    }

    // A quoted string ('…' or "…", or triple-quoted), with Python's common escapes.
    private static string String(string text, ref int at)
    {
        char quote = text[at];
        bool triple = at + 2 < text.Length && text[at + 1] == quote && text[at + 2] == quote;
        at += triple ? 3 : 1;
        var sb = new StringBuilder();
        while (at < text.Length)
        {
            char c = text[at];
            if (c == quote && (!triple || (at + 2 < text.Length && text[at + 1] == quote && text[at + 2] == quote)))
            {
                at += triple ? 3 : 1;
                return sb.ToString();
            }

            if (c == '\\' && at + 1 < text.Length)
            {
                char e = text[++at];
                switch (e)
                {
                    case 'n': sb.Append('\n'); break;
                    case 't': sb.Append('\t'); break;
                    case 'r': sb.Append('\r'); break;
                    case '0': sb.Append('\0'); break;
                    case 'u' when at + 4 < text.Length && int.TryParse(text.AsSpan(at + 1, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int code):
                        sb.Append((char)code);
                        at += 4;
                        break;
                    default: sb.Append(e); break;
                }

                at++;
                continue;
            }

            sb.Append(c);
            at++;
        }

        throw new FormatException();
    }

    private static char Peek(string text, int at) => at < text.Length ? text[at] : '\0';

    private static void Expect(string text, ref int at, char c)
    {
        if (Peek(text, at) != c)
        {
            throw new FormatException();
        }

        at++;
    }

    private static void Skip(string text, ref int at)
    {
        while (at < text.Length && char.IsWhiteSpace(text[at]))
        {
            at++;
        }
    }
}

/// <summary>
/// Text held back between pieces of a streamed answer (for tool-call parsers): a char array with a moving start, so
/// taking from the front copies nothing.
/// </summary>
public sealed class CharBuffer
{
    private char[] _chars = new char[64];
    private int _start;

    /// <summary>The characters held.</summary>
    public int Length { get; private set; }

    /// <summary>The text held (valid until the next change).</summary>
    public ReadOnlySpan<char> Span => _chars.AsSpan(_start, Length);

    /// <summary>Adds <paramref name="text"/> at the end.</summary>
    public void Append(ReadOnlySpan<char> text)
    {
        if (_start + Length + text.Length > _chars.Length)
        {
            var chars = Length + text.Length > _chars.Length ? new char[Math.Max(_chars.Length * 2, Length + text.Length)] : _chars;
            _chars.AsSpan(_start, Length).CopyTo(chars);
            (_chars, _start) = (chars, 0);
        }

        text.CopyTo(_chars.AsSpan(_start + Length));
        Length += text.Length;
    }

    /// <summary>Takes the first <paramref name="count"/> characters away.</summary>
    public void Remove(int count)
    {
        _start = count == Length ? 0 : _start + count;
        Length -= count;
    }

    /// <summary>Takes every character away.</summary>
    public void Clear() => (_start, Length) = (0, 0);
}
