// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Cli;
using Idrak.Cli.Commands;
using Idrak.Cli.Commands.Run;
using Idrak.Cli.Shared;
using Idrak.Generation;

[assembly: ToolProvider(typeof(CliTestTools))]

// The idrak run commands (chat, run, batch, compare, complete, embed, tokenize, template, agent, tools), run in-process
// through CommandLine.Run with captured output against the tiny model in tests/Idrak.Tests/data (no network).
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] CliRunGroup =
    [
        ("cli run: help of every run command (examples, environment), distinct short forms, no provider names", CliRunHelp),
        ("cli run: generation settings, /set values, tool sample arguments and schema checks", CliRunSettings),
        ("cli run: batch answers JSON Lines and resumes after an interruption", CliRunBatch),
        ("cli run: complete, tokenize (--chat, --count), template, embed (JSON and .npy), compare", CliRunText),
        ("cli run: tokenize --offsets, --pair, --special, --max-length, --truncation give tokenizers' encodings (WordPiece pairs, Unigram Arabic and emoji); plain output unchanged; bad values refused", d => { if (d == Device.Cpu) CliRunTokenizeDetailed(d); }),
        ("cli run: tools list/test on an assembly, run with --tools, agent in a read-only workspace, run --schema", CliRunToolsAndAgent),
        ("cli run: an answer the token limit cuts off while the model is still thinking says so on the error output (run and chat), naming --max-tokens and --no-think; --json keeps it in its fields; a reply with text says nothing of it", CliRunCutOffWhileThinking),
        ("cli run: run, complete, tokenize and compare read piped input only when asked: a prompt or an --input file leaves an open pipe unread; -i - reads it at its place among the files, once; no prompt reads it; -i - with nothing piped is a usage error", CliRunPipedInput),
    ];

    private static string CliModel => TestData("gguf/tiny-llama-hf");

    // Runs idrak with args (and input for chat or piped text); a config file that does not exist keeps the user's out.
    private static (int Code, string Output, string Error) RunIdrakOn(Device device, string? input, params string[] args) =>
        RunIdrakWith(device, new StringReader(input ?? ""), typed: false, args);

    // Runs idrak with `input` as its standard input: piped, or typed at a console when `typed` (nothing piped).
    private static (int Code, string Output, string Error) RunIdrakWith(Device device, TextReader input, bool typed, params string[] args)
    {
        var output = new StringWriter();
        var error = new StringWriter();
        string[] all = [.. args, "-d", device.ToString(), "-C", Path.Combine(Path.GetTempPath(), "idrak-cli-test-no-config.json")];
        int code = StandardInput.With(input, () => CommandLine.Run(all, output, error), typed);
        return (code, output.ToString(), error.ToString());
    }

    // Standard input for the piped-input test, each read counted: `text` to read, or none (null), an open pipe that has
    // sent nothing, which a read would wait on forever; such a read fails instead of hanging the test.
    private sealed class TestPipe(string? text) : TextReader
    {
        private readonly StringReader? _text = text is null ? null : new StringReader(text);

        public int Reads { get; private set; }

        public override int Peek() => Take().Peek();

        public override int Read() => Take().Read();

        public override int Read(char[] buffer, int index, int count) => Take().Read(buffer, index, count);

        public override string? ReadLine() => Take().ReadLine();

        public override string ReadToEnd() => Take().ReadToEnd();

        private StringReader Take()
        {
            Reads++;
            return _text ?? throw new InvalidOperationException("standard input was read: an open pipe that sends nothing would wait here forever");
        }
    }

    // run, complete, tokenize and compare (the tiny model as both of its models, as its other tests run it) with piped
    // input: read only with no prompt and no --input, or where -i - stands (once, at the first -), its text at that place
    // among the files; a prompt or a file leaves an open pipe unread; -i - with nothing piped (a console) is a usage error
    // naming the cause, the console not read.
    private static void CliRunPipedInput(Device device)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-piped-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string first = Path.Combine(folder, "first.txt"), second = Path.Combine(folder, "second.txt");
            File.WriteAllText(first, "first file\n");
            File.WriteAllText(second, "second file\n");

            // A prompt or an --input file, and an open pipe that sends nothing: answered without reading it.
            foreach (string[] args in new string[][]
                     {
                         ["run", CliModel, "Hello", "--max-tokens", "1", "--temperature", "0"],
                         ["complete", CliModel, "Once upon", "--max-tokens", "1"],
                         ["tokenize", CliModel, "hello world", "--count"],
                         ["tokenize", CliModel, "-i", first, "--count"],
                         ["compare", CliModel, CliModel, "Hello", "--max-tokens", "1"],
                     })
            {
                var open = new TestPipe(null);
                var (code, _, error) = RunIdrakWith(device, open, typed: false, args);
                Check(code == 0 && open.Reads == 0, $"{args[0]} {string.Join(' ', args.Skip(2))}: exit {code}, the open pipe read {open.Reads} times ({error.Trim()})");
            }

            // -i - with a prompt: the piped text at its place among the files; a second - adds nothing.
            var pipe = new TestPipe("piped text\n");
            var (tokenized, text, tokenizeError) = RunIdrakWith(device, pipe, typed: false, "tokenize", CliModel, "the prompt", "-i", first, "-i", "-", "--input", second, "-i", "-", "-j");
            Check(tokenized == 0 && (string?)JsonOf(text, "tokenize -i -")["text"] == "the prompt\n\nfirst file\n\npiped text\n\nsecond file" && pipe.Reads == 1,
                $"tokenize with a prompt, a file, -, a file and - again: exit {tokenized}, {pipe.Reads} reads, {text.Trim()} ({tokenizeError.Trim()})");
            var (completed, completion, _) = RunIdrakOn(device, "upon a time\n", "complete", CliModel, "Once", "-i", "-", "--max-tokens", "1", "-j");
            Check(completed == 0 && (string?)JsonOf(completion, "complete -i -")["prompt"] == "Once\n\nupon a time", $"complete with a prompt and -i -: {completion.Trim()}");
            pipe = new TestPipe("Hello there\n");
            var (ran, _, runError) = RunIdrakWith(device, pipe, typed: false, "run", CliModel, "Say", "-i", "-", "--max-tokens", "1", "--temperature", "0");
            Check(ran == 0 && pipe.Reads == 1, $"run with a prompt and -i -: exit {ran}, the pipe read {pipe.Reads} times ({runError.Trim()})");
            pipe = new TestPipe("Hello there\n");
            var (compared, comparison, compareError) = RunIdrakWith(device, pipe, typed: false, "compare", CliModel, CliModel, "Say", "-i", "-", "--max-tokens", "1", "-j");
            Check(compared == 0 && (string?)JsonOf(comparison, "compare -i -")["prompt"] == "Say\n\nHello there" && pipe.Reads == 1,
                $"compare with a prompt and -i -: exit {compared}, the pipe read {pipe.Reads} times, {comparison.Trim()} ({compareError.Trim()})");

            // No prompt and no --input: the pipe is the text.
            (tokenized, text, _) = RunIdrakOn(device, "piped only\n", "tokenize", CliModel, "-j");
            Check(tokenized == 0 && (string?)JsonOf(text, "tokenize piped")["text"] == "piped only", $"tokenize with only a pipe: {text.Trim()}");

            // Nothing piped (a console): -i - is a usage error naming the cause, and no prompt at all names -i -; neither
            // reads the console.
            foreach (string[] args in new string[][]
                     {
                         ["run", CliModel, "Hello", "-i", "-"], ["complete", CliModel, "-i", "-"], ["tokenize", CliModel, "hello", "--input", "-"],
                         ["compare", CliModel, CliModel, "Hello", "-i", "-"],
                     })
            {
                var console = new TestPipe(null);
                var (code, _, error) = RunIdrakWith(device, console, typed: true, args);
                Check(code == 2 && error.Contains("-i - reads piped input, and nothing is piped", StringComparison.Ordinal) && console.Reads == 0,
                    $"{args[0]} -i - with nothing piped: exit {code}, the console read {console.Reads} times, '{error.Trim()}'");
            }

            var keyboard = new TestPipe(null);
            var (missing, _, missingError) = RunIdrakWith(device, keyboard, typed: true, "tokenize", CliModel);
            Check(missing == 2 && missingError.Contains("Missing the text", StringComparison.Ordinal) && missingError.Contains("-i -", StringComparison.Ordinal) && keyboard.Reads == 0,
                $"tokenize with no text and nothing piped: exit {missing}, the console read {keyboard.Reads} times, '{missingError.Trim()}'");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // The tiny model made to think without end: its added token 265 renamed <think> (a plain token, kept in the text),
    // every layer's output projections zero (the residual stream is then the token's embedding), every embedding's first
    // value 1 and token 265's 10, and the final norm keeping only that value. With the embeddings tied, every greedy step
    // favours token 265, so a reply opens the think tags and never closes them.
    private static string ThinkingTinyModel()
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-thinking-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        foreach (string file in (string[])["config.json", "tokenizer_config.json"])
        {
            File.Copy(Path.Combine(CliModel, file), Path.Combine(folder, file));
        }

        var tokenizer = JsonNode.Parse(File.ReadAllText(Path.Combine(CliModel, "tokenizer.json")))!;
        foreach (var added in tokenizer["added_tokens"]!.AsArray())
        {
            if ((int)added!["id"]! == 265)
            {
                added["content"] = "<think>";
                added["special"] = false;
            }
        }

        File.WriteAllText(Path.Combine(folder, "tokenizer.json"), tokenizer.ToJsonString());
        var tensors = new List<(string Name, int[] Shape, float[] Values)>();
        using (var reader = Idrak.Models.SafeTensorsReader.Open(Path.Combine(CliModel, "model.safetensors")))
        {
            foreach (var (name, info) in reader.Tensors)
            {
                float[] values = reader.Read(name);
                if (name.EndsWith("o_proj.weight", StringComparison.Ordinal) || name.EndsWith("down_proj.weight", StringComparison.Ordinal))
                {
                    Array.Clear(values);
                }
                else if (name == "model.norm.weight")
                {
                    Array.Clear(values);
                    values[0] = 1;
                }
                else if (name == "model.embed_tokens.weight")
                {
                    int width = info.Shape[1];
                    for (int token = 0; token < info.Shape[0]; token++)
                    {
                        values[token * width] = token == 265 ? 10 : 1;
                    }
                }

                tensors.Add((name, info.Shape, values));
            }
        }

        Idrak.Models.SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), tensors);
        return folder;
    }

    // A reply that is only thinking, cut off by --max-tokens: run and chat print nothing of an answer, so the error output says
    // why and what raises it; run --json has the empty text, the thinking and done_reason "length" (no note: the fields say it).
    private static void CliRunCutOffWhileThinking(Device device)
    {
        string model = ThinkingTinyModel();
        try
        {
            const string Note = "cut off at 4 tokens while the model was still thinking";
            var (code, output, error) = RunIdrakOn(device, null, "run", model, "Hello", "--max-tokens", "4", "--temperature", "0");
            Check(code == 0 && output.Trim().Length == 0 && error.Contains(Note, StringComparison.Ordinal)
                  && error.Contains("--max-tokens", StringComparison.Ordinal) && error.Contains("--no-think", StringComparison.Ordinal),
                $"run: exit {code}, output '{output.Trim()}', error '{error.Trim()}'");

            var (jsonCode, json, jsonError) = RunIdrakOn(device, null, "run", model, "Hello", "--max-tokens", "4", "--temperature", "0", "-j");
            var answer = JsonOf(json, "run -j");
            Check(jsonCode == 0 && (string?)answer["text"] == "" && ((string?)answer["thinking"])?.Contains("<think>", StringComparison.Ordinal) == true
                  && (string?)answer["done_reason"] == "length" && (int)answer["generated_tokens"]! == 4 && !jsonError.Contains(Note, StringComparison.Ordinal),
                $"run -j: {json.Trim()} ({jsonError.Trim()})");

            var (chatCode, _, chatError) = RunIdrakOn(device, "Hello\n/exit\n", "chat", model, "--max-tokens", "4", "--temperature", "0");
            Check(chatCode == 0 && chatError.Contains(Note, StringComparison.Ordinal), $"chat: exit {chatCode}, error '{chatError.Trim()}'");

            var (plainCode, _, plainError) = RunIdrakOn(device, null, "run", CliModel, "Hello", "--max-tokens", "2", "--temperature", "0");
            Check(plainCode == 0 && !plainError.Contains("while the model was still thinking", StringComparison.Ordinal), $"a reply with text: '{plainError.Trim()}'");
        }
        finally
        {
            Directory.Delete(model, recursive: true);
        }
    }

    private static JsonObject JsonOf(string text, string what)
    {
        try
        {
            return JsonNode.Parse(text) as JsonObject ?? throw new InvalidOperationException("not an object");
        }
        catch (Exception e)
        {
            throw new InvalidOperationException($"{what}: output is not one JSON object ({e.Message}): {text}");
        }
    }

    private static void CliRunHelp(Device device)
    {
        string[] providers = ["ollama", "openai", "anthropic", "llama.cpp", "lm studio"];
        foreach (var command in RunCommands.All)
        {
            var (code, text, _) = RunIdrakOn(device, null, [.. command.Name.Split(' '), "--help"]);
            Check(code == 0 && text.Contains("Examples:") && text.Contains("Environment (idrak help env for all):") && text.Contains($"idrak {command.Name}"), $"{command.Name}: help");
            Check(!providers.Any(p => System.Text.RegularExpressions.Regex.Replace(text, @"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b", "").Contains(p, StringComparison.OrdinalIgnoreCase)), $"{command.Name}: help names no provider");
            var shorts = command.ShortForms.Keys.ToList();
            Check(shorts.Distinct().Count() == shorts.Count && !shorts.Any(CommandContext.CommonShortForms.ContainsKey), $"{command.Name}: short forms");
            Check(command.ShortForms.Values.All(l => command.ValueOptions.Contains(l) || command.Flags.Contains(l)), $"{command.Name}: short forms name its options");
        }

        Check(CommandLine.Find(CommandTable.All, ["c"], out _)?.Name == "chat" && CommandLine.Find(CommandTable.All, ["r"], out _)?.Name == "run", "aliases c and r");
        Check(CommandLine.Find(CommandTable.All, ["tools", "test"], out int used)?.Name == "tools test" && used == 2, "tools test is two words");
    }

    private static void CliRunSettings(Device device)
    {
        _ = device;
        var settings = new GenerationSettings();
        Check(settings.Set("temperature", "0") is null && settings.ToOptions(64) is { TopK: 1, Temperature: 1f, NumCtx: 64 }, "temperature 0 is greedy");
        Check(settings.Set("top-p", "1.5") is { } error && error.Contains("--top-p"), "top-p out of range");
        Check(settings.Set("seed", "7") is null && settings.Seed == 7 && settings.Set("seed", "random") is null && settings.Seed is null, "seed");
        Check(settings.Set("think", "off") is null && settings.Think == false && settings.Set("colour", "1")!.Contains("Unknown setting"), "think and unknown settings");
        Check(settings.Set("max-tokens", "12") is null && settings.ToOptions(64).NumPredict == 12, "max-tokens");

        var schema = (JsonObject)JsonNode.Parse("""
            {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "default": 3},
             "unit": {"enum": ["c", "f"]}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}
            """)!;
        var sample = ToolAssemblies.SampleArguments(schema);
        Check((string?)sample["city"] == "test" && (int?)sample["days"] == 3 && (string?)sample["unit"] == "c" && sample["tags"] is JsonArray, "sample arguments");
        Check(StructuredOutput.Check("```json\n{\"city\": \"Cairo\", \"days\": 2}\n```", schema).Problem is null, "a fenced JSON answer matches");
        Check(StructuredOutput.Check("Sure: {\"days\": 2}", schema).Problem!.Contains("'city'"), "a missing required property");
        Check(StructuredOutput.Check("{\"city\": \"x\", \"days\": 2.5}", schema).Problem!.Contains("$.days"), "a wrong type");
        Check(StructuredOutput.Check("no json here", schema).Problem!.Contains("not JSON"), "not JSON");
        Check(CompareCommand.Wrap("one two three four", 9).SequenceEqual(["one two", "three", "four"]), "wrapping");
    }

    private static void CliRunBatch(Device device)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-batch-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string prompts = Path.Combine(folder, "prompts.jsonl"), answers = Path.Combine(folder, "answers.jsonl");
            File.WriteAllLines(prompts, ["\"first\"", "{\"prompt\": \"second\", \"id\": \"b\"}", "", "plain third",
                "{\"messages\": [{\"role\": \"user\", \"content\": \"fourth\"}]}"]);
            var (code, text, error) = RunIdrakOn(device, null, "batch", CliModel, "-i", prompts, "-o", answers, "--max-tokens", "3", "--batch-size", "3", "--temperature", "0", "-j");
            var json = JsonOf(text, "batch --json");
            Check(code == 0 && (int)json["prompts"]! == 4 && (int)json["answered"]! == 4 && (int)json["skipped"]! == 0, $"batch: {text} {error}");
            var lines = File.ReadAllLines(answers).Select(l => JsonNode.Parse(l)!).ToList();
            Check(lines.Count == 4 && lines.Select(l => (int)l["index"]!).Order().SequenceEqual([0, 1, 2, 3]) && (string?)lines.First(l => (int)l["index"]! == 1)["id"] == "b"
                  && lines.All(l => (int)l["generated_tokens"]! == 3), "batch: one line per prompt");

            // An interruption: two lines kept and a torn one; the rerun answers only the rest.
            File.WriteAllText(answers, File.ReadAllLines(answers)[0] + "\n" + File.ReadAllLines(answers)[1] + "\n{\"index\": 2, \"ans");
            (code, text, _) = RunIdrakOn(device, null, "batch", CliModel, "--input", prompts, "--out", answers, "--max-tokens", "3", "-j");
            json = JsonOf(text, "batch resumed");
            Check(code == 0 && (int)json["skipped"]! == 2 && (int)json["answered"]! == 2 && File.ReadAllLines(answers).Length == 4, $"batch resumed: {text}");
            (code, text, _) = RunIdrakOn(device, null, "batch", CliModel, "-i", prompts, "-o", answers);
            Check(code == 0 && text.Contains("0 to go"), "batch: nothing left");
            (code, _, error) = RunIdrakOn(device, null, "batch", CliModel, "-i", prompts);
            Check(code == 2 && error.Contains("--out"), "batch without --out");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void CliRunText(Device device)
    {
        var (code, text, _) = RunIdrakOn(device, null, "complete", CliModel, "Once upon", "--max-tokens", "4", "--seed", "2", "-j");
        var json = JsonOf(text, "complete --json");
        Check(code == 0 && (int)json["generated_tokens"]! == 4 && (string?)json["prompt"] == "Once upon", $"complete: {text}");

        var tokenizer = Idrak.Models.BpeTokenizer.Load(CliModel);
        (code, text, _) = RunIdrakOn(device, null, "tokenize", CliModel, "hello world", "--count");
        Check(code == 0 && text.Trim() == tokenizer.Encode("hello world").Count.ToString(), $"tokenize --count: {text}");
        (code, text, _) = RunIdrakOn(device, null, "tokenize", CliModel, "hello world", "-j");
        json = JsonOf(text, "tokenize --json");
        Check(json["ids"]!.AsArray().Select(i => (int)i!).SequenceEqual(tokenizer.Encode("hello world")), "tokenize: ids");
        (code, text, _) = RunIdrakOn(device, null, "tokenize", CliModel, "hi", "--chat", "-s", "sys");
        Check(code == 0 && text.Contains("<|im_start|>") && text.Contains(" tokens"), "tokenize --chat renders the template");

        (code, text, _) = RunIdrakOn(device, null, "template", CliModel, "-j");
        json = JsonOf(text, "template --json");
        Check(code == 0 && ((string)json["source"]!).Contains("im_start") && ((string)json["sample"]!).Contains("Cairo"), "template");
        (code, text, _) = RunIdrakOn(device, null, "template", CliModel, "--source");
        Check(code == 0 && text.StartsWith("{%-", StringComparison.Ordinal), "template --source");

        string npy = Path.Combine(Path.GetTempPath(), $"idrak-cli-{Guid.NewGuid():N}.npy");
        try
        {
            (code, text, _) = RunIdrakOn(device, null, "embed", CliModel, "first text", "second", "--max-length", "16");
            json = JsonOf(text, "embed");
            var vectors = json["embeddings"]!.AsArray().Select(e => e!["vector"]!.AsArray().Select(v => (double)v!).ToArray()).ToList();
            Check(code == 0 && (int)json["dimensions"]! == 64 && vectors.Count == 2 && vectors.All(v => Math.Abs(Math.Sqrt(v.Sum(x => x * x)) - 1) < 1e-3), "embed: unit vectors");
            (code, _, _) = RunIdrakOn(device, null, "embed", CliModel, "a", "b", "c", "-o", npy, "-q");
            var bytes = File.ReadAllBytes(npy);
            Check(code == 0 && bytes[0] == 0x93 && System.Text.Encoding.ASCII.GetString(bytes, 10, 70).Contains("'shape': (3, 64)") && bytes.Length == 128 + 3 * 64 * 4, "embed: .npy");
        }
        finally
        {
            File.Delete(npy);
        }

        (code, text, _) = RunIdrakOn(device, null, "compare", CliModel, CliModel, "Hello", "--max-tokens", "3", "--kv-b", "int8", "-j");
        json = JsonOf(text, "compare --json");
        Check(code == 0 && json["results"] is JsonArray { Count: 2 } results && ((string)results[1]!["label"]!).Contains("-k int8"), $"compare: {text}");
        (code, text, _) = RunIdrakOn(device, null, "compare", CliModel, CliModel, "Hello", "--max-tokens", "3", "--width", "60");
        Check(code == 0 && text.Contains(" | ") && text.Contains("tokens/s"), "compare side by side");
    }

    private static void CliRunTokenizeDetailed(Device device)
    {
        // Without the new options: the plain encoding, in the same table and JSON as before them.
        var bpe = Idrak.Models.BpeTokenizer.Load(CliModel);
        var plainIds = bpe.Encode("hello world");
        string[] headers = ["#", "ID", "Token"];
        var rows = plainIds.Select((id, i) => new[] { i.ToString(System.Globalization.CultureInfo.InvariantCulture), id.ToString(System.Globalization.CultureInfo.InvariantCulture), bpe.TokenOf(id) }).ToList();
        var widths = Enumerable.Range(0, 3).Select(c => Math.Max(headers[c].Length, rows.Max(r => r[c].Length))).ToArray();
        string Line(string[] cells) => string.Join("  ", cells.Select((c, i) => i == cells.Length - 1 ? c : c.PadRight(widths[i]))).TrimEnd();
        string expected = string.Join('\n', [Line(headers), string.Join("  ", widths.Select(w => new string('-', w))), .. rows.Select(Line), $"{plainIds.Count} tokens"]) + "\n";
        var (code, text, _) = RunIdrakOn(device, null, "tokenize", CliModel, "hello world");
        Check(code == 0 && text.ReplaceLineEndings("\n") == expected, $"tokenize without the new options changed its output:\n{text}\nexpected:\n{expected}");
        (code, text, _) = RunIdrakOn(device, null, "tokenize", CliModel, "hello world", "-j");
        Check(code == 0 && string.Join(',', JsonOf(text, "tokenize -j").Select(p => p.Key)) == "model,text,count,ids,tokens", $"tokenize -j without the new options: {text}");

        // Every field of the command's JSON against a tokenizers reference entry (only the tokens it keeps, when given).
        void Same(string where, JsonObject actual, JsonNode reference, Func<int, bool>? keep = null)
        {
            int[] kept = [.. Enumerable.Range(0, reference["ids"]!.AsArray().Count).Where(i => keep?.Invoke(i) ?? true)];
            foreach (string field in new[] { "ids", "type_ids", "sequence_ids", "special_tokens_mask" })
            {
                var wanted = kept.Select(i => (int)reference[field]![i]!);
                Check(actual[field]!.AsArray().Select(v => (int)v!).SequenceEqual(wanted), $"{where}: {field} {actual[field]!.ToJsonString()}, tokenizers [{string.Join(", ", wanted)}]");
            }

            var offsets = kept.Select(i => ((int)reference["offsets"]![i]![0]!, (int)reference["offsets"]![i]![1]!));
            Check(actual["offsets"]!.AsArray().Select(o => ((int)o![0]!, (int)o[1]!)).SequenceEqual(offsets), $"{where}: offsets {actual["offsets"]!.ToJsonString()}");
            Check((int)actual["count"]! == kept.Length, $"{where}: count");
        }

        // WordPiece pairs with special tokens, and truncated by each strategy (tokenizers' references).
        string wordPiece = TestData("tokenizers/wordpiece-uncased");
        var hf = JsonNode.Parse(File.ReadAllText(Path.Combine(wordPiece, "expected-hf.json")))!;
        int pairs = 0;
        foreach (var entry in hf["pairs"]!.AsArray().Take(4))
        {
            (code, text, _) = RunIdrakOn(device, null, "tokenize", wordPiece, (string)entry!["text"]!, "--pair", (string)entry["pair"]!, "--special", "-j");
            var json = JsonOf(text, "tokenize --pair --special");
            Check(code == 0 && (string?)json["pair"] == (string)entry["pair"]!, $"tokenize --pair: {text}");
            Same($"wordpiece pair {pairs++}", json, entry);
        }

        int truncations = 0;
        foreach (var entry in JsonNode.Parse(File.ReadAllText(TestData("tokenizers/encodings.json")))!["truncation"]!.AsArray())
        {
            (code, text, _) = RunIdrakOn(device, null, "tokenize", wordPiece, (string)entry!["text"]!, "--pair", (string)entry["pair"]!, "--special",
                "--max-length", ((int)entry["max_length"]!).ToString(System.Globalization.CultureInfo.InvariantCulture), "--truncation", (string)entry["strategy"]!, "-j");
            Check(code == 0, $"tokenize --truncation {entry["strategy"]}: exit {code}");
            Same($"wordpiece truncation {entry["strategy"]} ({truncations++})", JsonOf(text, "tokenize --truncation"), entry);
        }

        Check(pairs == 4 && truncations >= 6, $"{pairs} pairs, {truncations} truncations compared");

        // Unigram on a line of Arabic and emoji: offsets with and without the special tokens.
        string unigram = TestData("tokenizers/unigram");
        var line = JsonNode.Parse(File.ReadAllText(Path.Combine(unigram, "expected-hf.json")))!["lines"]!.AsArray()
            .First(e => ((string)e!["text"]!).Contains("\U0001F600", StringComparison.Ordinal) && ((string)e["text"]!).Contains('\u0645'))!;
        string arabic = (string)line["text"]!;
        (code, text, _) = RunIdrakOn(device, null, "tokenize", unigram, arabic, "--offsets", "--special", "-j");
        Same("unigram --offsets --special", JsonOf(text, "tokenize --offsets --special"), line);
        (code, text, _) = RunIdrakOn(device, null, "tokenize", unigram, arabic, "--offsets", "-j");
        var plain = JsonOf(text, "tokenize --offsets");
        Same("unigram --offsets", plain, line, i => (int)line["sequence_ids"]![i]! >= 0);
        var unigramTokenizer = Idrak.Models.PretrainedTokenizers.Load(unigram);
        Check(plain["ids"]!.AsArray().Select(v => (int)v!).SequenceEqual(unigramTokenizer.Encode(arabic)), "unigram --offsets: the plain encoding's ids");

        // The table: type ids, sequences, offsets and the text each token covers.
        (code, text, _) = RunIdrakOn(device, null, "tokenize", wordPiece, "Hello, World!", "--pair", "Second", "--special", "--offsets", "-j");
        var detailed = JsonOf(text, "tokenize --pair --special --offsets");
        (code, text, _) = RunIdrakOn(device, null, "tokenize", wordPiece, "Hello, World!", "--pair", "Second", "--special", "--offsets");
        string[] lines = text.ReplaceLineEndings("\n").TrimEnd('\n').Split('\n');
        int count = (int)detailed["count"]!;
        Check(code == 0 && lines.Length == count + 3 && lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries).SequenceEqual(["#", "ID", "Token", "Type", "Sequence", "Start", "End", "Text"])
              && lines[^1] == $"{count} tokens", $"tokenize --pair --special --offsets table:\n{text}");
        for (int i = 0; i < count; i++)
        {
            int sequence = (int)detailed["sequence_ids"]![i]!, start = (int)detailed["offsets"]![i]![0]!, end = (int)detailed["offsets"]![i]![1]!;
            string covered = sequence switch { 0 => "Hello, World!"[start..end], 1 => "Second"[start..end], _ => "" };
            string[] cells = lines[i + 2].Split(' ', StringSplitOptions.RemoveEmptyEntries);
            Check(cells[3] == ((int)detailed["type_ids"]![i]!).ToString(System.Globalization.CultureInfo.InvariantCulture) && cells[4] == sequence.ToString(System.Globalization.CultureInfo.InvariantCulture)
                  && (covered.Length == 0 ? cells.Length == 7 : cells[^1] == covered), $"tokenize table row {i}: {lines[i + 2]}");
        }

        Check(detailed["sequence_ids"]!.AsArray().Select(v => (int)v!).Distinct().Order().SequenceEqual([-1, 0, 1]), "the pair's sequences");
        (code, text, _) = RunIdrakOn(device, null, "tokenize", wordPiece, "Hello, World!", "--special", "--count");
        Check(code == 0 && text.Trim() == ((int)JsonOf(RunIdrakOn(device, null, "tokenize", wordPiece, "Hello, World!", "--special", "-j").Output, "--special")["count"]!).ToString(System.Globalization.CultureInfo.InvariantCulture)
              && int.Parse(text.Trim(), System.Globalization.CultureInfo.InvariantCulture) == Idrak.Models.PretrainedTokenizers.Load(wordPiece).Encode("Hello, World!").Count + 2,
            $"tokenize --special --count: {text}");

        // Bad values are refused, naming the option.
        foreach (var (args, option) in new[]
                 {
                     (new[] { "--max-length", "0" }, "--max-length"), (["--max-length", "-3"], "--max-length"), (["--max-length", "many"], "--max-length"),
                     (["--max-length", "8", "--truncation", "middle"], "--truncation"), (["--truncation", "only_first"], "--max-length"),
                 })
        {
            var (badCode, _, error) = RunIdrakOn(device, null, ["tokenize", wordPiece, "Hello", .. args]);
            Check(badCode == 2 && error.Contains(option, StringComparison.Ordinal), $"tokenize {string.Join(' ', args)}: exit {badCode}, {error}");
        }

        // only_first cannot cut a first text shorter than what must go: an error, not a wrong encoding.
        var (failed, _, failure) = RunIdrakOn(device, null, "tokenize", wordPiece, "a", "--pair", "one two three four five six", "--special", "--max-length", "4", "--truncation", "only_first");
        Check(failed != 0 && failure.Contains("only_first", StringComparison.Ordinal), $"only_first that cannot fit: exit {failed}, {failure}");
    }

    private static void CliRunToolsAndAgent(Device device)
    {
        string assembly = typeof(CliTestTools).Assembly.Location;
        var (code, text, _) = RunIdrakOn(device, null, "tools", "list", assembly, "-j");
        var names = JsonOf(text, "tools list")["tools"]!.AsArray().Select(t => (string)t!["function"]!["name"]!).ToList();
        Check(code == 0 && names.Contains("cli_add") && names.Contains("cli_echo") && names.Contains("cli_fail"), $"tools list: {string.Join(", ", names)}");
        (code, text, _) = RunIdrakOn(device, null, "tools", "test", assembly, "--tool", "cli_add", "--tool", "cli_echo");
        Check(code == 0 && text.Contains("ok   cli_add") && text.Contains("2 of 2 tools answered"), $"tools test: {text}");
        (code, text, _) = RunIdrakOn(device, null, "tools", "test", assembly, "--tool", "cli_add", "--args", "{\"a\": 2, \"b\": 40}", "-j");
        Check(code == 0 && (string?)JsonOf(text, "tools test --args")["results"]![0]!["result"] == "42", "tools test --args");
        (code, _, _) = RunIdrakOn(device, null, "tools", "test", assembly);
        Check(code == 1, "tools test: a failing tool exits with 1");
        (code, _, _) = RunIdrakOn(device, null, "tools", "test", assembly, "--tool", "nope");
        Check(code == 2, "tools test: an unknown tool");

        (code, text, _) = RunIdrakOn(device, "/tools\n/exit\n", "chat", CliModel, "--tools", assembly);
        Check(code == 0 && text.Contains("cli_add: Adds two numbers."), "chat --tools lists them");
        (code, text, _) = RunIdrakOn(device, null, "run", CliModel, "add 1 and 2", "--tools", assembly, "--max-tokens", "3", "-j");
        Check(code == 0 && JsonOf(text, "run --tools")["generated_tokens"] is not null, "run --tools");

        string workspace = Path.Combine(Path.GetTempPath(), $"idrak-cli-agent-{Guid.NewGuid():N}");
        Directory.CreateDirectory(workspace);
        try
        {
            File.WriteAllText(Path.Combine(workspace, "a.txt"), "x");
            (code, text, _) = RunIdrakOn(device, null, "agent", CliModel, "list the files", "--workspace", workspace, "--read-only", "--max-tokens", "4", "-j");
            var json = JsonOf(text, "agent --json");
            Check(code == 0 && (int)json["tasks"]! == 1 && ((string)json["messages"]![0]!["content"]!).Length > 100, $"agent: {text}");
            (code, text, _) = RunIdrakOn(device, "first task\n/exit\n", "agent", CliModel, "--workspace", workspace, "--max-tokens", "3");
            Check(code == 0 && text.Contains("tool calls"), "agent reads tasks from the input");
            (code, text, _) = RunIdrakOn(device, null, "agent", CliModel, "list the files", "--workspace", workspace, "--read-only", "--max-tokens", "4", "--nudges", "1", "--strict-calls", "-j");
            json = JsonOf(text, "agent --nudges --strict-calls --json");
            Check(code == 0 && json["nudges"] is not null && json["calls_not_read"] is not null, $"agent --nudges 1 --strict-calls: {text}");
            (code, _, _) = RunIdrakOn(device, null, "agent", CliModel, "x", "--workspace", workspace, "--nudges", "-1");
            Check(code == 2, "agent: --nudges below 0 is refused");
            (code, _, _) = RunIdrakOn(device, null, "agent", CliModel, "x", "--workspace", Path.Combine(workspace, "missing"));
            Check(code == 2, "agent: a missing workspace");
        }
        finally
        {
            Directory.Delete(workspace, recursive: true);
        }

        string schema = Path.Combine(Path.GetTempPath(), $"idrak-cli-schema-{Guid.NewGuid():N}.json");
        File.WriteAllText(schema, "{\"type\": \"object\", \"required\": [\"name\"]}");
        try
        {
            // The tiny model writes no JSON: the check reports it and the exit code says so.
            var (schemaCode, schemaText, schemaError) = RunIdrakOn(device, null, "run", CliModel, "name?", "--schema", schema, "--max-tokens", "3", "-j");
            Check(schemaCode == 1 && JsonOf(schemaText, "run --schema")["schema_valid"]?.GetValue<bool>() == false && schemaError.Contains("does not match"), "run --schema");
        }
        finally
        {
            File.Delete(schema);
        }
    }

}

/// <summary>Tools for the CLI tests (idrak tools list/test, --tools): the [Tool] methods, declared by the assembly's ToolProvider attribute.</summary>
public sealed class CliTestTools : IToolProvider
{
    /// <inheritdoc/>
    public IReadOnlyList<ITool> Tools => ToolProviders.FromMethods(this);

    [Tool("cli_add", "Adds two numbers.")]
    public static int Add(int a, int b) => a + b;

    [Tool("cli_echo", "Returns the text.")]
    public string Echo(string text) => text;

    [Tool("cli_fail", "Always fails.")]
    public static string Fail() => throw new InvalidOperationException("broken on purpose");
}
