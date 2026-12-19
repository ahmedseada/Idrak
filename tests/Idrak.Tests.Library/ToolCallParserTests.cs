// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Generation;
using Idrak.Text;
using Idrak.Text.Plugins.DeepSeek;
using Idrak.Text.Plugins.Harmony;
using Idrak.Text.Plugins.Mistral;
using Idrak.Text.Plugins.Qwen;
using Formats = Idrak.Abstraction.Generation.ToolCallFormats;

// Tool-call formats: each built-in format detected from a family's published chat template (cut to the parts that
// render tools, messages and calls), parsed from realistic output streamed in pieces split anywhere, and the parsed
// calls rendered back through the template and parsed again.
internal abstract partial class Tests
{
    internal static readonly ToolDefinition[] ParserTools =
    [
        new("get_weather", "Weather.", JsonNode.Parse("""{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}}}""")),
        new("get_time", "Time.", JsonNode.Parse("""{"type": "object", "properties": {"timezone": {"type": "string"}}}""")),
        new("write_file", "Write.", JsonNode.Parse("""{"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}""")),
        new("brave_search", "Search.", JsonNode.Parse("""{"type": "object", "properties": {"query": {"type": "string"}}}""")),
    ];

    // The families' tool-call formats (Idrak.Text.Plugins'), handed over to the templates as a model's loading hands them over.
    internal static IReadOnlyList<IToolCallFormat> FamilyFormats => Idrak.Text.Plugins.BuiltInFamilies.All.ToolCallFormats;

    internal static void ToolCallFormatsDetectAndParse(Device device)
    {
        _ = device;
        var llama = new JinjaChatTemplate(LlamaStyleTemplate, ["<|eot_id|>"], "<|begin_of_text|>") { Formats = FamilyFormats };
        var pythonic = new JinjaChatTemplate(LlamaPythonicTemplate, ["<|eot_id|>"], "<|begin_of_text|>") { Formats = FamilyFormats };
        var qwenCoder = new JinjaChatTemplate(Qwen3CoderTemplate, ["<|im_end|>"]) { Formats = FamilyFormats };
        var mistralV3 = new JinjaChatTemplate(MistralStyleTemplate, ["</s>"], "<s>", "</s>") { Formats = FamilyFormats };
        var mistral = new JinjaChatTemplate(MistralArgsTemplate, ["</s>"], "<s>", "</s>") { Formats = FamilyFormats };
        var harmony = new JinjaChatTemplate(HarmonyTemplate, ["<|return|>", "<|call|>"]) { Formats = FamilyFormats };
        var deepSeek31 = new JinjaChatTemplate(DeepSeekV31Template, ["<｜end▁of▁sentence｜>"], "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>") { Formats = FamilyFormats };
        var deepSeekR1 = new JinjaChatTemplate(DeepSeekR1Template, ["<｜end▁of▁sentence｜>"], "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>") { Formats = FamilyFormats };
        var qwen = new JinjaChatTemplate(Qwen3Template, ["<|im_end|>"]) { Formats = FamilyFormats };

        foreach (var (name, template, expected) in new[]
        {
            ("qwen", qwen, Formats.Json), ("llama", llama, Formats.Json), ("pythonic", pythonic, Formats.Pythonic),
            ("qwen3-coder", qwenCoder, QwenPlugin.ToolCallFormat), ("mistral v3", mistralV3, MistralPlugin.ToolCallFormat), ("mistral", mistral, MistralPlugin.ToolCallFormat),
            ("harmony", harmony, HarmonyPlugin.ToolCallFormat), ("deepseek v3.1", deepSeek31, DeepSeekPlugin.ToolCallFormat), ("deepseek r1", deepSeekR1, DeepSeekPlugin.ToolCallFormat),
        })
        {
            Check(template.ToolCallsFormat.Name == expected, $"{name}: detected '{template.ToolCallsFormat.Name}', expected '{expected}'");
        }

        var weather = ParsedCall("get_weather", """{"city": "San Francisco", "days": 3}""");
        var time = ParsedCall("get_time", """{"timezone": "Europe/Paris"}""");
        var cases = new (string Name, IChatTemplate Template, string Output, string Content, string Thinking, ToolCall[] Calls)[]
        {
            ("llama, python tag", llama, "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"San Francisco\", \"days\": 3}}", "", "", [weather]),
            ("llama, two calls", llama, "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"San Francisco\", \"days\": 3}}; {\"name\": \"get_time\", \"parameters\": {\"timezone\": \"Europe/Paris\"}}", "", "", [weather, time]),
            ("llama, built-in tool", llama, "<|python_tag|>brave_search.call(query=\"weather in Paris\")", "", "", [ParsedCall("brave_search", """{"query": "weather in Paris"}""")]),
            ("llama, text", llama, "It is sunny {mostly}.", "It is sunny {mostly}.", "", []),
            ("pythonic", pythonic, "[get_weather(city=\"San Francisco\", days=3), get_time(timezone='Europe/Paris')]", "", "", [weather, time]),
            ("pythonic, literals", pythonic, " [get_weather(city=\"Rome\\n\", days=-2, metric=True), write_file(path='a.json', content=None)]", "", "",
                [ParsedCall("get_weather", """{"city": "Rome\n", "days": -2, "metric": true}"""), ParsedCall("write_file", """{"path": "a.json", "content": null}""")]),
            ("pythonic, nested", pythonic, "<|python_tag|>[write_file(path=\"x\", content={'a': [1, 2.5, \"b\"], 'c': False})]", "", "",
                [ParsedCall("write_file", """{"path": "x", "content": {"a": [1, 2.5, "b"], "c": false}}""")]),
            ("pythonic, unknown tool stays text", pythonic, "[delete_all(force=True)]", "[delete_all(force=True)]", "", []),
            ("pythonic, list stays text", pythonic, "[1, 2, 3] are the numbers.", "[1, 2, 3] are the numbers.", "", []),
            ("pythonic, text", pythonic, "The answer is [sunny].", "The answer is [sunny].", "", []),
            ("qwen3-coder", qwenCoder, "I'll check the weather.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=content>\ndef f():\n    return 1 < 2\n\n</parameter>\n</function>\n</tool_call>",
                "I'll check the weather.\n\n\n", "", [weather, ParsedCall("write_file", """{"path": "src/a.py", "content": "def f():\n    return 1 < 2\n"}""")]),
            ("qwen3-coder, typed", qwenCoder, "<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n<parameter=days>\n7\n</parameter>\n<parameter=metric>\nfalse\n</parameter>\n</function>\n</tool_call>", "", "",
                [ParsedCall("get_weather", """{"city": "42", "days": 7, "metric": false}""")]),
            ("mistral", mistral, "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"San Francisco\", \"days\": 3}[TOOL_CALLS]get_time[ARGS]{\"timezone\": \"Europe/Paris\"}", "", "", [weather, time]),
            ("mistral, call id", mistral, "Sure.[TOOL_CALLS]get_time[CALL_ID]a1b2c3d4e[ARGS]{\"timezone\": \"Europe/Paris\"}", "Sure.", "", [time]),
            ("mistral, list", mistral, "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"San Francisco\", \"days\": 3}}, {\"name\": \"get_time\", \"arguments\": {\"timezone\": \"Europe/Paris\"}}]", "", "", [weather, time]),
            ("harmony, call", harmony, "<|channel|>analysis<|message|>The user wants the weather. Call the tool.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"San Francisco\",\"days\":3}",
                "", "The user wants the weather. Call the tool.", [weather]),
            ("harmony, call token", harmony, "<|channel|>analysis<|message|>Time.<|end|><|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>{\"timezone\": \"Europe/Paris\"}<|call|>", "", "Time.", [time]),
            ("harmony, final", harmony, "<|channel|>analysis<|message|>Simple greeting.<|end|><|start|>assistant<|channel|>final<|message|>Hello! How can I help?", "Hello! How can I help?", "Simple greeting.", []),
            ("harmony, plain text", harmony, "Hello <b>there</b>.", "Hello <b>there</b>.", "", []),
            ("deepseek v3.1", deepSeek31, "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"San Francisco\", \"days\": 3}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{\"timezone\": \"Europe/Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                "Let me check.", "", [weather, time]),
            ("deepseek r1", deepSeekR1, "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"San Francisco\", \"days\": 3}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_time\n```json\n{\"timezone\": \"Europe/Paris\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                "", "", [weather, time]),
            ("deepseek, broken call stays text", deepSeek31, "<｜tool▁calls▁begin｜>oops<｜tool▁calls▁end｜>", "<｜tool▁calls▁begin｜>oops<｜tool▁calls▁end｜>", "", []),
        };

        foreach (var (name, template, output, content, thinking, calls) in cases)
        {
            foreach (int size in new[] { 1, 2, 3, 5, 7, 1000 })
            {
                var (gotContent, gotThinking, gotCalls) = ParseStreamed(template, output, size, ParserTools);
                Check(gotContent == content, $"{name}, pieces of {size}: content '{gotContent}', expected '{content}'");
                Check(gotThinking == thinking, $"{name}, pieces of {size}: thinking '{gotThinking}'");
                Check(SameCalls(gotCalls, calls), $"{name}, pieces of {size}: calls {Show(gotCalls)}, expected {Show(calls)}");
            }
        }

        // The parsed calls go back into each template's message shape, and what the template writes parses again.
        var trips = new (string Name, JinjaChatTemplate Template, ToolCall[] Calls)[]
        {
            ("qwen", qwen, [weather, time]), ("llama", llama, [weather]), ("pythonic", pythonic, [ParsedCall("get_weather", """{"days": 3, "metric": true}"""), ParsedCall("get_time", "{}")]),
            ("qwen3-coder", qwenCoder, [weather, ParsedCall("write_file", """{"path": "a.py", "content": "x = 1\ny = [1, 2]"}""")]),
            ("mistral v3", mistralV3, [weather, time]), ("mistral", mistral, [weather, time]), ("harmony", harmony, [weather]),
            ("deepseek v3.1", deepSeek31, [weather, time]), ("deepseek r1", deepSeekR1, [weather, time]),
        };
        foreach (var (name, template, calls) in trips)
        {
            var user = new ChatMessage("user", "What is the weather?");
            string plain = template.Render([user, new ChatMessage("assistant", "rt-answer")], ParserTools, null, addGenerationPrompt: false);
            string written = template.Render([user, new ChatMessage("assistant", "", ToolCalls: calls)], ParserTools, null, addGenerationPrompt: false);
            int shared = 0;
            while (shared < plain.Length && shared < written.Length && plain[shared] == written[shared])
            {
                shared++;
            }

            // As generated: from where the turn differs to the first stop sequence.
            string turn = written[shared..];
            foreach (var stop in template.StopSequences)
            {
                int at = turn.IndexOf(stop, StringComparison.Ordinal);
                turn = at >= 0 ? turn[..at] : turn;
            }

            var (_, _, back) = ParseStreamed(template, turn, 4, ParserTools);
            Check(SameCalls(back, calls), $"{name}: round trip of {Show(calls)} through '{turn}' gave {Show(back)}");
        }

        // A thinking reply's reasoning stays apart from harmony's analysis only by channel; merged when not separated.
        var merged = new ChatOutputParser(harmony, ParserTools, separateThinking: false);
        var m1 = merged.Feed("<|channel|>analysis<|message|>Hmm.<|end|><|start|>assistant<|channel|>final<|message|>Hi.");
        var m2 = merged.Finish();
        Check(m1.Content + m2.Content == "Hmm.Hi." && m1.Thinking + m2.Thinking == "", $"harmony, merged reasoning: '{m1.Content + m2.Content}'");
    }

    internal static void ToolCallFormatsRegistry(Device device)
    {
        _ = device;
        // The library's formats are asked last, "json" last of all; the families' (Idrak.Text.Plugins', handed over) before them.
        string[] families = [DeepSeekPlugin.ToolCallFormat, HarmonyPlugin.ToolCallFormat, MistralPlugin.ToolCallFormat, QwenPlugin.ToolCallFormat];
        Check(Formats.Library.Select(f => f.Name).SequenceEqual([Formats.Pythonic, Formats.Json]) && FamilyFormats.Select(f => f.Name).ToHashSet().SetEquals(families)
              && FamilyFormats.All(f => f.GetType().Assembly.GetName().Name == "Idrak.Text.Plugins"),
            $"the families' formats, then the library's in the order asked: {string.Join(", ", FamilyFormats.Concat(Formats.Library).Select(f => f.Name))}");

        // A format of its own: <<name|{json}>>, detected from the template's rendered probe call.
        const string Template = """
            {%- for m in messages %}{{ m.role }}: {{ m.content }}{%- if m.tool_calls %}{%- for c in m.tool_calls %}<<{{ c.function.name }}|{{ c.function.arguments | tojson }}>>{%- endfor %}{%- endif %}
            {% endfor %}
            """;
        var template = new JinjaChatTemplate(Template, ["\n"]) { Formats = FamilyFormats };
        Check(template.ToolCallsFormat.Name == Formats.Json, $"before handing it over: {template.ToolCallsFormat.Name}");
        {
            IReadOnlyList<IToolCallFormat> angle = [new TestToolCallFormat("angle", probe => probe.Call?.Contains("<<" + ToolCallProbe.FunctionName + "|", StringComparison.Ordinal) ?? false, context => new AngleParser(context))];
            Check(ReferenceEquals(Formats.Of("angle", angle), angle[0]) && ReferenceEquals(Formats.Detect(template.ProbeToolCalls(), angle), angle[0]), "a format handed over is asked first");
            var detected = new JinjaChatTemplate(Template, ["\n"]) { Formats = [.. angle, .. FamilyFormats] };
            Check(detected.ToolCallsFormat.Name == "angle", $"detected: {detected.ToolCallsFormat.Name}");
            Check(detected.ProbeToolCalls().Call?.Contains("<<ns_probe_function|{\"ns_probe_argument\": \"ns-probe-value\"}>>", StringComparison.Ordinal) == true,
                $"probe call: '{detected.ProbeToolCalls().Call}'");
            var (content, _, calls) = ParseStreamed(detected, "Checking <<get_time|{\"timezone\": \"UTC\"}>> now", 2, ParserTools);
            Check(content == "Checking  now" && calls is [{ Name: "get_time" }], $"registered parser: '{content}' {Show(calls)}");

            // Named explicitly, a template skips detection.
            var named = new JinjaChatTemplate(Template, ["\n"]) { CallFormatName = Formats.Pythonic, Formats = angle };
            Check(named.ToolCallsFormat.Name == Formats.Pythonic, "named format");
            var shaped = new JinjaChatTemplate(Template, ["\n"]) { CallFormat = new ToolCallFormat("<<", ">>"), Formats = angle };
            Check(shaped.ToolCallsFormat.Name == Formats.Json, "a JSON shape selects the json format");
        }

        try
        {
            Formats.Of("nope");
            Check(false, "unknown format accepted");
        }
        catch (NotSupportedException ex)
        {
            Check(ex.Message.Contains("'nope'", StringComparison.Ordinal) && ex.Message.Contains("pythonic, json", StringComparison.Ordinal)
                  && ex.Message.Contains("Idrak.Text.Plugins", StringComparison.Ordinal), ex.Message);
        }

        // A template gives a format of its own (one IToolCallFormat: its detector and its parser).
        {
            var own = new OwnParserTemplate();
            var (ownContent, _, ownCalls) = ParseStreamed(own, "<think>ok</think>CALL get_time", 3, ParserTools);
            Check(ownContent == "" && ownCalls is [{ Name: "get_time" }], $"template's own format: '{ownContent}' {Show(ownCalls)}");
        }
    }

    // A tool-call format of the tests: its name, detector and parser.
    internal sealed class TestToolCallFormat(string name, Func<ToolCallProbe, bool> detect, Func<ToolCallContext, IToolCallParser> create) : IToolCallFormat
    {
        public string Name => name;

        public bool Detect(ToolCallProbe probe) => detect(probe);

        public IToolCallParser Create(ToolCallContext context) => create(context);
    }

    // <<name|{json}>> anywhere in the answer; text around kept.
    internal sealed class AngleParser(ToolCallContext context) : IToolCallParser
    {
        private string _text = "";

        public ChatDelta Feed(ReadOnlySpan<char> text)
        {
            _text += text.ToString();
            return new ChatDelta("", "", []);
        }

        public ChatDelta Finish()
        {
            var calls = new List<ToolCall>();
            string content = System.Text.RegularExpressions.Regex.Replace(_text, @"<<(\w+)\|(\{.*?\})>>", m =>
            {
                if (context.Allows(m.Groups[1].Value))
                {
                    calls.Add(new ToolCall(m.Groups[1].Value, (JsonObject)JsonNode.Parse(m.Groups[2].Value)!));
                    return "";
                }

                return m.Value;
            });
            return new ChatDelta(content, "", calls);
        }
    }

    internal sealed class OwnParserTemplate : ChatTemplate
    {
        public const string Format = "test-command";

        public override IReadOnlyList<string> StopSequences => ["\n"];

        public override IToolCallFormat ToolCallsFormat { get; } = new TestToolCallFormat(Format, _ => false, _ => new Command());

        public override void Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, System.Text.StringBuilder prompt)
        {
        }

        public sealed class Command : IToolCallParser
        {
            private string _text = "";

            public ChatDelta Feed(ReadOnlySpan<char> text)
            {
                _text += text.ToString();
                return new ChatDelta("", "", []);
            }

            public ChatDelta Finish() => _text.StartsWith("CALL ", StringComparison.Ordinal)
                ? new ChatDelta("", "", [new ToolCall(_text[5..], [])]) : new ChatDelta(_text, "", []);
        }
    }

    // The coding agent's tools, by name (what the reply below may call).
    internal static readonly ToolDefinition[] CodingToolNames =
    [
        new("list_files"), new("read_file", "Read.", JsonNode.Parse("""{"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}""")),
        new("search"), new("edit_file"),
        new("write_file", "Write.", JsonNode.Parse("""{"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}""")),
        new("run_command"),
    ];

    // A 7B coder model's reply to "Create C# class For House with float 3 props and + float price" (the owner's run,
    // 2026-11-01, the shape kept): it describes the calls in markdown json fences instead of its template's
    // <tool_call> tags, the first with one '}' too many, and ends claiming the work is done.
    internal const string HouseReplyWithFencedCalls = """
        To create a C# class for a `House` with three `float` properties and a `float` price, you can use the `write_file` tool to create a new file named `House.cs`. Here's how you can do it:

        ```json
        {
          "name": "write_file",
          "arguments": {
            "path": "House.cs",
            "content": "public class House\n{\n    public float Width { get; set; }\n    public float Length { get; set; }\n    public float Height { get; set; }\n    public float Price { get; set; }\n}\n"
          }
        }}
        ```

        After creating the file, you can use the `read_file` tool to verify that the class was written correctly:

        ```json
        {
          "name": "read_file",
          "arguments": {
            "path": "House.cs"
          }
        }
        ```

        Finally, you can build the project with the `run_command` tool to make sure everything compiles:

        ```json
        {
          "name": "run_command",
          "arguments": {
            "command": "dotnet build"
          }
        }
        ```

        You created a new House.cs file with the `House` class, which has three float properties (`Width`, `Length`, `Height`) and a float `Price` property. The project builds without errors.
        """;

    internal static void ToolCallsWrittenAsText(Device device)
    {
        if (device != Device.Cpu)
        {
            return;
        }

        var template = new ChatMLTemplate();
        var context = new ToolCallContext(template, CodingToolNames, CodingToolNames.Select(t => t.Name).ToHashSet(StringComparer.Ordinal));

        // The owner's reply: the template's parser finds no call (no <tool_call> tags); read as text, the three fences
        // give the three calls in order, the extra brace after the first ignored.
        var (content, _, parsed) = ParseStreamed(template, HouseReplyWithFencedCalls, 13, CodingToolNames);
        Check(parsed.Count == 0 && content.Contains("You created a new House.cs", StringComparison.Ordinal), $"the template's parser reads no call from fences ({parsed.Count})");
        var calls = ToolCallText.CallsInText(HouseReplyWithFencedCalls, context);
        Check(calls is { Count: 3 } && calls[0].Name == "write_file" && calls[1].Name == "read_file" && calls[2].Name == "run_command",
            $"the owner's reply gives write_file, read_file, run_command: {(calls is null ? "none" : Show(calls))}");
        Check((string?)calls![0].Arguments["path"] == "House.cs" && ((string?)calls[0].Arguments["content"])!.Contains("public float Price { get; set; }\n}", StringComparison.Ordinal)
              && (string?)calls[1].Arguments["path"] == "House.cs" && (string?)calls[2].Arguments["command"] == "dotnet build",
            $"each call keeps its arguments (the file's text with its newlines): {Show(calls)}");
        Check(ToolCallText.LooksLikeCall(HouseReplyWithFencedCalls, context), "the reply looks like calls");

        var cases = new (string Name, string Text, ToolCall[] Calls)[]
        {
            ("an example naming no offered tool stays text", "For example:\n```json\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n```\nThat is how a call looks.", []),
            ("a list in one fence", "```json\n[{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}, {\"name\": \"list_files\", \"arguments\": {}}]\n```",
                [ParsedCall("read_file", """{"path": "a.txt"}"""), ParsedCall("list_files", "{}")]),
            ("a list naming one tool that is not offered stays text", "```\n[{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}, {\"name\": \"delete_all\", \"arguments\": {}}]\n```", []),
            ("a bare fence, a trailing comma and arguments as a string", "```\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"b.txt\\\"}\",}\n```",
                [ParsedCall("read_file", """{"path": "b.txt"}""")]),
            ("a call in the prose", "I will write it now. {\"name\": \"write_file\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"x\"}} Then I am done.",
                [ParsedCall("write_file", """{"path": "a.txt", "content": "x"}""")]),
            ("two calls in the prose, \"parameters\" as the key", "First {\"name\": \"read_file\", \"parameters\": {\"path\": \"a\"}} then {\"name\": \"read_file\", \"parameters\": {\"path\": \"b\"}}.",
                [ParsedCall("read_file", """{"path": "a"}"""), ParsedCall("read_file", """{"path": "b"}""")]),
            ("a call in the template's tags with one '}' too many", "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}}\n</tool_call>",
                [ParsedCall("read_file", """{"path": "a.txt"}""")]),
            ("code in a C# fence stays text", "Here is the class:\n```csharp\n[Serializable]\npublic class House { public float Price { get; set; } }\n```\nDone.", []),
            ("a call that does not close stays text", "```json\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.txt\", \"content\": \"x\"}\n```", []),
            ("plain prose", "The class is done; it has three float properties and a price.", []),
        };
        foreach (var (name, text, expected) in cases)
        {
            var got = ToolCallText.CallsInText(text, context) ?? [];
            Check(SameCalls(got, expected), $"{name}: expected {Show(expected)}, got {Show(got)}");
        }

        var tagged = ParseStreamed(template, cases[6].Text, 5, CodingToolNames);
        Check(tagged.Calls.Count == 0, "the template's parser leaves a tagged call with one '}' too many as text (the text read recovers it)");

        // Call-like text with no call read: what the agent corrects.
        foreach (var (name, text, like) in new (string, string, bool)[]
        {
            ("a json fence of a call that does not close", cases[8].Text, true),
            ("a json fence naming no offered tool", cases[0].Text, true),
            ("\"name\" with an offered tool's name in prose", "I called \"name\": \"write_file\" with the path.", true),
            ("\"name\" with another name", "Use \"name\": \"write_files\" for that.", false),
            ("a C# fence", cases[7].Text, false),
            ("plain prose", cases[9].Text, false),
        })
        {
            Check(ToolCallText.LooksLikeCall(text, context) == like, $"looks like a call: {name} should be {like}");
        }

        // Rule 74: one sync pass over the reply's chars; a value is checked as UTF-8 in a pooled buffer before anything is
        // built, so text with no call, or an example naming no offered tool, allocates nothing once warm.
        foreach (var (name, text) in new[] { ("a C# fence", cases[7].Text), ("an example naming no offered tool", cases[0].Text), ("plain prose", cases[9].Text) })
        {
            for (int i = 0; i < 64; i++)
            {
                _ = ToolCallText.CallsInText(text, context);
                _ = ToolCallText.LooksLikeCall(text, context);
            }

            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 100; i++)
            {
                _ = ToolCallText.CallsInText(text, context);
                _ = ToolCallText.LooksLikeCall(text, context);
            }

            long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
            Check(bytes == 0, $"{name}: reading calls as text allocated {bytes} bytes over 100 warm runs (expected none)");
        }
    }

    internal static ToolCall ParsedCall(string name, string arguments) => new(name, (JsonObject)JsonNode.Parse(arguments)!);

    internal static (string Content, string Thinking, List<ToolCall> Calls) ParseStreamed(IChatTemplate template, string output, int size, IReadOnlyList<ToolDefinition>? tools)
    {
        var parser = new ChatOutputParser(template, tools);
        string content = "", thinking = "";
        var calls = new List<ToolCall>();
        for (int i = 0; i < output.Length; i += size)
        {
            var d = parser.Feed(output.Substring(i, Math.Min(size, output.Length - i)));
            content += d.Content;
            thinking += d.Thinking;
            calls.AddRange(d.ToolCalls);
        }

        var f = parser.Finish();
        return (content + f.Content, thinking + f.Thinking, [.. calls, .. f.ToolCalls]);
    }

    internal static bool SameCalls(IReadOnlyList<ToolCall> a, IReadOnlyList<ToolCall> b) =>
        a.Count == b.Count && a.Zip(b).All(p => p.First.Name == p.Second.Name && JsonNode.DeepEquals(p.First.Arguments, p.Second.Arguments));

    internal static string Show(IEnumerable<ToolCall> calls) => "[" + string.Join(", ", calls.Select(c => c.Name + c.Arguments.ToJsonString())) + "]";

    // Llama 3.2's pythonic tool-call layout (the community template served with pythonic parsers, cut to the parts that
    // render tools, messages and calls): a Python list of calls, values written with Python's str().
    internal const string LlamaPythonicTemplate = """
{{- bos_token }}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "You are a helpful assistant with tool calling capabilities." %}
{%- endif %}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{%- if tools is not none %}
    {{- "Environment: ipython\n" }}
    {{- "You have access to the following functions. To call functions, please respond with a python list of the calls. " }}
    {{- 'Respond in the format [func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)] ' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
{%- endif %}
{{- system_message }}
{{- "<|eot_id|>" }}
{%- for message in messages %}
    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
    {%- elif 'tool_calls' in message %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\n\n[' -}}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- tool_call.name + '(' -}}
            {%- for param in tool_call.arguments %}
                {{- param + '=' -}}
                {{- "%s" | format(tool_call.arguments[param]) -}}
                {% if not loop.last %}, {% endif %}
            {%- endfor %}
            {{- ')' -}}
            {% if not loop.last %}, {% endif %}
        {%- endfor %}
        {{- ']<|eot_id|>' -}}
    {%- elif message.role == "tool" or message.role == "ipython" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\n\n" }}
        {%- if message.content is mapping %}
            {{- message.content | tojson }}
        {%- else %}
            {{- { "output": message.content } | tojson }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}
""";

    // Qwen3-Coder's chat template, as published.
    internal const string Qwen3CoderTemplate = """
{% macro render_extra_keys(json_dict, handled_keys) %}
    {%- if json_dict is mapping %}
        {%- for json_key in json_dict if json_key not in handled_keys %}
            {%- if json_dict[json_key] is mapping or (json_dict[json_key] is sequence and json_dict[json_key] is not string) %}
                {{- '\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | tojson | safe) ~ '</' ~ json_key ~ '>' }}
            {%- else %}
                {{-'\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | string) ~ '</' ~ json_key ~ '>' }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{% endmacro %}

{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}

{%- if not tools is defined %}
    {%- set tools = [] %}
{%- endif %}

{%- if system_message is defined %}
    {{- "<|im_start|>system\n" + system_message }}
{%- else %}
    {%- if tools is iterable and tools | length > 0 %}
        {{- "<|im_start|>system\nYou are Qwen, a helpful AI assistant that can interact with a computer to solve tasks." }}
    {%- endif %}
{%- endif %}
{%- if tools is iterable and tools | length > 0 %}
    {{- "\n\n# Tools\n\nYou have access to the following tools:\n\n" }}
    {{- "<tools>" }}
    {%- for tool in tools %}
        {%- if tool.function is defined %}
            {%- set tool = tool.function %}
        {%- endif %}
        {{- "\n<function>\n<name>" ~ tool.name ~ "</name>" }}
        {%- if tool.description is defined %}
            {{- '\n<description>' ~ (tool.description | trim) ~ '</description>' }}
        {%- endif %}
        {{- '\n<parameters>' }}
        {%- if tool.parameters is defined and tool.parameters is mapping and tool.parameters.properties is defined and tool.parameters.properties is mapping %}
            {%- for param_name, param_fields in tool.parameters.properties|items %}
                {{- '\n<parameter>' }}
                {{- '\n<name>' ~ param_name ~ '</name>' }}
                {%- if param_fields.type is defined %}
                    {{- '\n<type>' ~ (param_fields.type | string) ~ '</type>' }}
                {%- endif %}
                {%- if param_fields.description is defined %}
                    {{- '\n<description>' ~ (param_fields.description | trim) ~ '</description>' }}
                {%- endif %}
                {%- set handled_keys = ['name', 'type', 'description'] %}
                {{- render_extra_keys(param_fields, handled_keys) }}
                {{- '\n</parameter>' }}
            {%- endfor %}
        {%- endif %}
        {% set handled_keys = ['type', 'properties'] %}
        {{- render_extra_keys(tool.parameters, handled_keys) }}
        {{- '\n</parameters>' }}
        {%- set handled_keys = ['type', 'name', 'description', 'parameters'] %}
        {{- render_extra_keys(tool, handled_keys) }}
        {{- '\n</function>' }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a tool ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nvalue_2\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: the tool calling block MUST begin with an opening <tool_call> tag and end with a closing </tool_call> tag.\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
{%- endif %}
{%- if system_message is defined %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if tools is iterable and tools | length > 0 %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in loop_messages %}
    {%- if message.role == "assistant" and message.tool_calls is defined and message.tool_calls is iterable and message.tool_calls | length > 0 %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content is defined and message.content is string and message.content | trim | length > 0 %}
            {{- '\n' + message.content | trim + '\n' }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
            {%- if tool_call.arguments is defined %}
                {%- for args_name, args_value in tool_call.arguments|items %}
                    {{- '<parameter=' + args_name + '>\n' }}
                    {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                    {{- args_value }}
                    {{- '\n</parameter>\n' }}
                {%- endfor %}
            {%- endif %}
            {{- '</function>\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "user" or message.role == "system" or message.role == "assistant" %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user\n' }}
        {%- endif %}
        {{- '<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>\n' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
""";

    // Mistral's newer layout (v7 tokenizers), cut to the parts that render tools, messages and calls (the long default
    // system prompt dropped): [TOOL_CALLS]name[CALL_ID]id[ARGS]{…} per call.
    internal const string MistralArgsTemplate = """
{%- set default_system_message = "You are a helpful assistant." %}
{{- bos_token }}
{%- set system_prompt = default_system_message %}
{%- set loop_messages = messages %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}
{%- if messages|length > 0 and messages[0]['role'] == 'system' %}
    {%- set system_prompt = messages[0]['content'] %}
    {%- set loop_messages = messages[1:] %}
{%- endif %}
{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}
{{- '[SYSTEM_PROMPT]' + system_prompt + '[/SYSTEM_PROMPT]' }}
{%- for message in loop_messages %}
    {%- if message['role'] == 'user' %}
        {%- if tools is not none and (message == user_messages[-1]) %}
            {{- '[AVAILABLE_TOOLS]' + tools|tojson + '[/AVAILABLE_TOOLS]' }}
        {%- endif %}
        {{- '[INST]' + message['content'] + '[/INST]' }}
    {%- elif message['role'] == 'assistant' %}
        {%- if message.get('tool_calls') %}
            {%- for tool_call in message.tool_calls %}
                {{- '[TOOL_CALLS]' + tool_call.function.name }}
                {%- if not tool_call.id is defined or tool_call.id is not string or tool_call.id|length != 9 %}
                    {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
                {%- endif %}
                {{- '[CALL_ID]' + tool_call.id }}
                {{- '[ARGS]' + tool_call['function']['arguments']|tojson }}
            {%- endfor %}
            {{- eos_token }}
        {%- else %}
            {{- message['content'] + eos_token }}
        {%- endif %}
    {%- elif message['role'] == 'tool_results' or message['role'] == 'tool' %}
        {{- '[TOOL_RESULTS]' + message.tool_call_id + '[TOOL_CONTENT]' + message.content|string + '[/TOOL_RESULTS]' }}
    {%- endif %}
{%- endfor %}
""";

    // GPT-OSS's harmony layout, cut to the parts that render messages and calls (the system message and the tool
    // namespace simplified; the message loop as published).
    internal const string HarmonyTemplate = """
{{- "<|start|>system<|message|>Reasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message." }}
{%- if tools -%}
    {{- "\nCalls to these tools must go to the commentary channel: 'functions'." }}
{%- endif -%}
{{- "<|end|>" }}
{%- if messages[0].role == "developer" or messages[0].role == "system" %}
    {%- set developer_message = messages[0].content %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set developer_message = "" %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if developer_message or tools %}
    {{- "<|start|>developer<|message|>" }}
    {%- if developer_message %}
        {{- "# Instructions\n\n" }}
        {{- developer_message }}
        {{- "\n\n" }}
    {%- endif %}
    {%- if tools -%}
        {{- "# Tools\n\n" }}
        {{- tools | tojson }}
    {%- endif -%}
    {{- "<|end|>" }}
{%- endif %}
{%- set last_tool_call = namespace(name=none) %}
{%- for message in loop_messages -%}
    {%- if message.role == 'assistant' -%}
        {%- if "tool_calls" in message %}
            {%- set future_final_message = namespace(found=false) %}
            {%- for future_message in loop_messages[loop.index:] %}
                {%- if future_message.role == 'assistant' and "tool_calls" not in future_message %}
                    {%- set future_final_message.found = true %}
                {%- endif %}
            {%- endfor %}
            {%- set tool_call = message.tool_calls[0] %}
            {%- if tool_call.function %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {%- if message.content and message.thinking %}
                {{- raise_exception("Cannot pass both content and thinking in an assistant message with tool calls! Put the analysis message in one or the other, but not both.") }}
            {%- elif message.content and not future_final_message.found %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.content + "<|end|>" }}
            {%- elif message.thinking and not future_final_message.found %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" }}
            {%- endif %}
            {{- "<|start|>assistant to=" }}
            {{- "functions." + tool_call.name + "<|channel|>commentary " }}
            {{- (tool_call.content_type if tool_call.content_type is defined else "json") + "<|message|>" }}
            {{- tool_call.arguments|tojson }}
            {{- "<|call|>" }}
            {%- set last_tool_call.name = tool_call.name %}
        {%- elif loop.last and not add_generation_prompt %}
            {%- if "thinking" in message %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" }}
            {%- endif %}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>" }}
        {%- else %}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|end|>" }}
            {%- set last_tool_call.name = none %}
        {%- endif %}
    {%- elif message.role == 'tool' -%}
        {%- if last_tool_call.name is none %}
            {{- raise_exception("Message has tool role, but there was no previous assistant message with a tool call!") }}
        {%- endif %}
        {{- "<|start|>functions." + last_tool_call.name }}
        {{- " to=assistant<|channel|>commentary<|message|>" + message.content|tojson + "<|end|>" }}
    {%- elif message.role == 'user' -%}
        {{- "<|start|>user<|message|>" + message.content + "<|end|>" }}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|start|>assistant
{%- endif -%}
""";

    // DeepSeek V3.1's chat template, as published: name<｜tool▁sep｜>{…} per call.
    internal const string DeepSeekV31Template = """
{% if not add_generation_prompt is defined -%}
  {%- set add_generation_prompt = false -%}
{%- endif -%}
{%- if not thinking is defined -%}
  {%- if enable_thinking is defined -%}
    {%- set thinking = enable_thinking -%}
    {%- else -%}
    {%- set thinking = false -%}
  {%- endif -%}
{%- endif -%}
{%- set ns = namespace(is_first=false, is_tool=false, system_prompt='', is_first_sp=true, is_last_user=false) -%}
{%- for message in messages -%}
  {%- if message['role'] == 'system' -%}
    {%- if ns.is_first_sp -%}
      {%- set ns.system_prompt = ns.system_prompt + message['content'] -%}
      {%- set ns.is_first_sp = false -%}
      {%- else -%}
      {%- set ns.system_prompt = ns.system_prompt + '

' + message['content'] -%}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}{{ bos_token }}{{ ns.system_prompt }}
{%- for message in messages -%}
  {%- if message['role'] == 'user' -%}
    {%- set ns.is_tool = false -%}
    {%- set ns.is_first = false -%}
    {%- set ns.is_last_user = true -%}{{'<｜User｜>' + message['content']}}
  {%- endif -%}
  {%- if message['role'] == 'assistant' and message['tool_calls'] -%}
    {%- if ns.is_last_user -%}{{'<｜Assistant｜><think></think>'}}
    {%- endif -%}
    {%- set ns.is_last_user = false -%}
    {%- set ns.is_first = false -%}
    {%- set ns.is_tool = false -%}
    {%- for tool in message['tool_calls'] -%}
      {%- if not ns.is_first -%}
        {%- if not message['content'] -%}{{'<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>'+ tool['function']['name'] + '<｜tool▁sep｜>' + tool['function']['arguments'] | tojson + '<｜tool▁call▁end｜>'}}
          {%- else -%}{{message['content'] + '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['function']['name'] + '<｜tool▁sep｜>' + tool['function']['arguments'] | tojson + '<｜tool▁call▁end｜>'}}
        {%- endif -%}
        {%- set ns.is_first = true -%}
        {%- else -%}{{'<｜tool▁call▁begin｜>'+ tool['function']['name'] + '<｜tool▁sep｜>' + tool['function']['arguments'] | tojson + '<｜tool▁call▁end｜>'}}
      {%- endif -%}
    {%- endfor -%}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}
  {%- endif -%}
  {%- if message['role'] == 'assistant' and not message['tool_calls'] -%}
    {%- if ns.is_last_user -%}{{'<｜Assistant｜>'}}
      {%- if message['prefix'] is defined and message['prefix'] and thinking -%}{{'<think>'}}
        {%- else -%}{{'<think></think>'}}
      {%- endif -%}
    {%- endif -%}
    {%- set ns.is_last_user = false -%}
    {%- if ns.is_tool -%}{{message['content'] + '<｜end▁of▁sentence｜>'}}
      {%- set ns.is_tool = false -%}
      {%- else -%}
      {%- set content = message['content'] -%}
      {%- if '</think>' in content -%}
        {%- set content = content.split('</think>', 1)[1] -%}
      {%- endif -%}{{content + '<｜end▁of▁sentence｜>'}}
    {%- endif -%}
  {%- endif -%}
  {%- if message['role'] == 'tool' -%}
    {%- set ns.is_last_user = false -%}
    {%- set ns.is_tool = true -%}{{'<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and ns.is_last_user and not ns.is_tool -%}{{'<｜Assistant｜>'}}
  {%- if not thinking -%}{{'<think></think>'}}
  {%- else -%}{{'<think>'}}
  {%- endif -%}
{%- endif %}
""";

    // DeepSeek R1's chat template (as its distilled models publish it): function<｜tool▁sep｜>name and a fenced JSON block.
    internal const string DeepSeekR1Template = """
{% if not add_generation_prompt is defined -%}
  {%- set add_generation_prompt = false -%}
{%- endif -%}
{%- set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') -%}
{%- for message in messages -%}
  {%- if message['role'] == 'system' -%}
    {%- set ns.system_prompt = message['content'] -%}
  {%- endif -%}
{%- endfor -%}{{bos_token}}{{ns.system_prompt}}
{%- for message in messages -%}
  {%- if message['role'] == 'user' -%}
    {%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}
  {%- endif -%}
  {%- if message['role'] == 'assistant' and message['tool_calls'] -%}
    {%- set ns.is_tool = false -%}
    {%- for tool in message['tool_calls']-%}
      {%- if not ns.is_first -%}
        {{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] | tojson + '\n' + '```' + '<｜tool▁call▁end｜>'}}
        {%- set ns.is_first = true -%}
      {%- else -%}
        {{'\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] | tojson + '\n' + '```' + '<｜tool▁call▁end｜>'}}
      {%- endif -%}
    {%- endfor -%}
    {{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}
  {%- endif -%}
  {%- if message['role'] == 'assistant' and message['content'] is not none -%}
    {%- if ns.is_tool -%}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}
      {%- set ns.is_tool = false -%}
    {%- else -%}
      {%- set content = message['content'] -%}
      {%- if '</think>' in content -%}
        {%- set content = content.split('</think>')[-1] -%}
      {%- endif -%}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}
    {%- endif -%}
  {%- endif -%}
  {%- if message['role'] == 'tool' -%}
    {%- set ns.is_tool = true -%}
    {%- if ns.is_output_first -%}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}
      {%- set ns.is_output_first = false -%}
      {%- else -%}{{'\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}
{%- if ns.is_tool -%}{{'<｜tool▁outputs▁end｜>'}}
{%- endif -%}
{%- if add_generation_prompt and not ns.is_tool -%}{{'<｜Assistant｜><think>\n'}}{% if not enable_thinking %}{{- '</think>' -}}{% endif %}
{%- endif %}
""";
}
