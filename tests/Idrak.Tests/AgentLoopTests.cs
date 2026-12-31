// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Text;
using Idrak.Text.Abstractions;
using Idrak.Text.Generation;

// The agent's loop with scripted models: the tools a model is offered, calls inside its reasoning or beside other calls,
// rounds that go in circles, replies cut or empty, and what a run says it did.
internal abstract partial class DesktopTests
{
    private const string HalfFile = "static class Calc\n{\n    public static int Half(int x) => x * 2;\n}\n";

    // Replies with the end and the figures a real model reports; the options of each request are kept.
    private sealed class EndingModel(params (ChatMessage Reply, string Reason, GenerationStats? Stats)[] replies) : IChatModel
    {
        private int _next;

        public List<ChatRequest> Requests { get; } = [];

        public async IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            Requests.Add(request);
            var (reply, reason, stats) = replies[_next++];
            yield return new ChatChunk(new ChatDelta(reply.Content, reply.Thinking ?? "", reply.ToolCalls ?? []), true, reason, reply, stats);
        }
    }

    private static GenerationStats Tokens(int prompt, int generated, int resets = 0) =>
        new(prompt, TimeSpan.FromSeconds(1), generated, TimeSpan.FromSeconds(2), TimeSpan.FromSeconds(3), resets);

    private static ChatMessage AgentCall(string name, params (string Key, string Value)[] arguments)
    {
        var o = new JsonObject();
        foreach (var (key, value) in arguments)
        {
            o[key] = value;
        }

        return FakeChatModel.ToolCall(name, o);
    }

    private static CodingAgentRun RunAgent(string root, IChatModel model, AgentOptions? options = null, CodingToolOptions? tools = null, ICommandSandbox? sandbox = null, string prompt = "Half is wrong: repair it.") =>
        new CodingAgent(model, options).RunAsync(prompt, new CodingTools(root, tools, sandbox)).GetAwaiter().GetResult();

    // The user messages the agent added after the request.
    private static List<string> Told(CodingAgentRun run) => [.. run.Messages.Where(m => m.Role == "user").Skip(1).Select(m => m.Content)];

    private static void CodingToolsOffered(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            static string Names(CodingTools tools) => string.Join(",", tools.All.Select(t => t.Definition.Name));
            WithEnvironment(new Dictionary<string, string?> { [CodingToolOptions.ToolsEnvironmentVariable] = null }, () =>
            {
                Check(new CodingToolOptions().Offered is null && Names(new CodingTools(root)) == string.Join(",", CodingToolOptions.ToolNames)
                      && string.Join(",", CodingToolOptions.ToolNames) == "list_files,read_file,search,edit_file,write_file,run_command", "every tool is offered by default, in order");
                var noCommands = new CodingToolOptions { Offered = [.. CodingToolOptions.ToolNames.Where(n => n != "run_command")] };
                Check(Names(new CodingTools(root, noCommands)) == "list_files,read_file,search,edit_file,write_file", "run_command left out, the editing tools kept");
                Check(Names(new CodingTools(root, noCommands with { ReadOnly = true })) == "list_files,read_file,search", "ReadOnly takes the editing tools out of the offered ones too");
                Check(Names(new CodingTools(root, new CodingToolOptions { Offered = ["Write_File", "read_file"] })) == "read_file,write_file", "the names ignore case, the order is the tools' own");
                Check(new CodingTools(root, new CodingToolOptions { Offered = [] }).All.Count == 0, "an empty list offers none");
                Check(Names(new CodingTools(root, new CodingToolOptions { Commands = [] })) == "list_files,read_file,search,edit_file,write_file", "no program allowed: run_command could only refuse, so it is not offered");
                ThrowsNaming<ArgumentException>(() => _ = new CodingTools(root, new CodingToolOptions { Offered = ["read_file", "coding-test-none"] }), "a name that is no tool",
                    "'coding-test-none'", "list_files", "IDRAK_AGENT_TOOLS");
            });
            WithEnvironment(new Dictionary<string, string?> { [CodingToolOptions.ToolsEnvironmentVariable] = "read_file, search" }, () =>
                Check(Names(new CodingTools(root)) == "read_file,search" && Names(new CodingTools(root, new CodingToolOptions { Offered = ["list_files"] })) == "list_files",
                    "IDRAK_AGENT_TOOLS names them, an option wins over it"));

            // The tools' own words name only offered tools, and an edit asks for no read the model cannot make.
            var editOnly = new CodingTools(root, new CodingToolOptions { Offered = ["edit_file"] });
            var registry = editOnly.Registry();
            ToolResult Edit(string path, string from, string to) => registry.InvokeAsync(new ToolCall("edit_file", new JsonObject { ["path"] = path, ["old_text"] = from, ["new_text"] = to })).GetAwaiter().GetResult();
            Check(Edit("Calc.cs", "x * 2", "x / 2") is { Succeeded: true } && File.ReadAllText(Path.Combine(root, "Calc.cs")).Contains("x / 2", StringComparison.Ordinal), "without read_file an edit needs no read first");
            string missed = Edit("Calc.cs", "no such text", "y").Error! + Edit("Calc.cs", "no such text", "y").Error! + Edit("None.cs", "a", "b").Error! + Edit("Calc.cs", "", "b").Error!;
            Check(!missed.Contains("write_file", StringComparison.Ordinal) && missed.Contains("The whole file is quoted", StringComparison.Ordinal), $"edit_file's errors name no tool left out: {missed}");
            Check(!new CodingTools(root, new CodingToolOptions { Offered = ["write_file"] }).All[0].Definition.Description!.Contains("edit_file", StringComparison.Ordinal), "nor does write_file's description");
        });
    }

    private static void AgentPromptFollowsTheTools(Device device)
    {
        _ = device;
        var languages = CodingLanguages.Registered;
        Check(CodingAgent.SystemPrompt(languages, CodingToolOptions.ToolNames) == CodingAgent.SystemPrompt(languages)
              && CodingAgent.SystemPrompt(languages, [.. CodingToolOptions.ToolNames, "an_app_tool"]) == CodingAgent.SystemPrompt(languages), "every tool offered: the prompt as it was");
        const string NoCommands = "You are a coding agent working in a software project on the user's machine. You have tools to list, read and search the project's files, and edit and write files.\n\n"
                                  + "How to work:\n"
                                  + "- Understand before changing: find the relevant files (list_files, search) and read them before editing.\n"
                                  + "- Read a file with read_file before you edit it; never guess its text (edit_file refuses a file not read).\n"
                                  + "- Make focused changes with edit_file; copy old_text exactly as the file has it (read_file shows line numbers\n"
                                  + "  before a \"| \" separator: they are not part of the file). Create new files with write_file.\n"
                                  + "- Follow the project's conventions: its naming, formatting, file layout, frameworks and library versions.\n"
                                  + "- Write every reply in the language of the user's request.\n"
                                  + "- Check your work: read the code you changed again. Say only what you did check.\n"
                                  + "- Do not weaken or delete tests to make them pass, unless the user asks for it.\n"
                                  + "- Do only what was asked; mention anything else worth doing instead of doing it.\n"
                                  + "- When the task is done, answer without a tool call: say briefly what you changed and how you checked it.";
        string[] editing = ["list_files", "read_file", "search", "edit_file", "write_file"], reading = ["list_files", "read_file", "search"];
        Check(CodingAgent.SystemPrompt(languages, editing) == NoCommands, $"without run_command nothing asks for a build or a test: {CodingAgent.SystemPrompt(languages, editing)}");
        string read = CodingAgent.SystemPrompt(languages, reading);
        Check(!read.Contains("edit", StringComparison.Ordinal) && !read.Contains("write_file", StringComparison.Ordinal) && !read.Contains("command", StringComparison.Ordinal) && !read.Contains("tests", StringComparison.Ordinal)
              && read.Contains("tools to list, read and search the project's files.\n", StringComparison.Ordinal) && read.Contains("what you found", StringComparison.Ordinal), $"reading tools only: {read}");
        string review = CodingAgent.SystemPrompt([], ["read_file", "run_command"]);
        Check(review.Contains("tools to read the project's files, and run commands such as builds and tests.\n", StringComparison.Ordinal)
              && review.Contains("- Check what you say with a build or the tests when they can show it.\n", StringComparison.Ordinal) && !review.Contains("fix them", StringComparison.Ordinal), $"commands without changes: {review}");
        string whole = CodingAgent.SystemPrompt([], ["read_file", "write_file"]);
        Check(whole.Contains("Change a file with write_file: give its complete new content", StringComparison.Ordinal) && !whole.Contains("edit_file", StringComparison.Ordinal), $"write_file without edit_file: {whole}");

        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var fake = FakeChatModel.Script(FakeChatModel.Answer("It is fine."), FakeChatModel.Answer("Half: `x * 2`.\n```csharp\nx * 2\n```"));
            var run = RunAgent(root, fake, new AgentOptions { NoToolNudges = 1 }, new CodingToolOptions { Languages = "none", Offered = ["read_file"] });
            Check(fake.Requests[0].Messages[0].Content == CodingAgent.SystemPrompt([], ["read_file"]) && fake.Requests[0].Tools!.Select(t => t.Name).SequenceEqual(["read_file"]),
                "a run's prompt and tools are the offered ones");
            Check(Told(run) is [{ } note] && note.Contains("something the tools can look up", StringComparison.Ordinal) && !note.Contains("commands", StringComparison.Ordinal) && run.NoChangeNudges == 0,
                $"the reminders ask for nothing the model has no tool for: {string.Join(" | ", Told(run))}");
            var extra = Tool.Create("run_command", "The app's own checks.", new JsonObject { ["type"] = "object" }, (_, _) => Task.FromResult("all passed"));
            var own = RunAgent(root, FakeChatModel.Script(AgentCall("run_command"), FakeChatModel.Answer("The checks pass.")), new AgentOptions { ExtraTools = [extra] },
                new CodingToolOptions { Languages = "none", Offered = ["list_files", "read_file", "search", "edit_file", "write_file"] });
            Check(own is { End: CodingAgentEnd.Answered, ToolErrors: 0 } && own.Messages[0].Content == CodingAgent.SystemPrompt([]) && own.Messages[3].Content == "all passed",
                "an app may offer a tool of its own under a name left out");
        });
    }

    private static void AgentReadsCallsInReasoning(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            const string Call = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"Calc.cs\"}}\n</tool_call>";
            ChatMessage Thought(string thinking, string content = "") => new("assistant", content, thinking);
            var list = AgentCall("list_files");

            var fake = FakeChatModel.Script(list, Thought("I should look at the file.\n" + Call), FakeChatModel.Answer("Half doubles."));
            var run = RunAgent(root, fake);
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 2, ThinkingCalls: 1, SkippedCalls: 0, Nudges: 0 } && run.Messages[4] is { ToolCalls: [{ Name: "read_file" }], Thinking: "I should look at the file." }
                  && run.Messages[5].Content.Contains("Half", StringComparison.Ordinal), $"a call the reasoning ends with is run, and taken out of it ({run.End}, {run.ToolCalls}, '{run.Messages[4].Thinking}')");
            run = RunAgent(root, FakeChatModel.Script(list, Thought("Perhaps " + Call.Replace("Calc.cs", "None.cs", StringComparison.Ordinal) + " or better the file that is there:\n" + Call + "\n"), FakeChatModel.Answer("Half doubles.")));
            Check(run is { ToolCalls: 2, ThinkingCalls: 1, ToolErrors: 0 }, $"of two calls with prose between them only the last is run ({run.ToolCalls} calls, {run.ToolErrors} errors)");
            run = RunAgent(root, FakeChatModel.Script(list, Thought("Now read it:\n```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"Calc.cs\"}}\n```"), FakeChatModel.Answer("Half doubles.")));
            Check(run is { ToolCalls: 2, ThinkingCalls: 1 }, "a last block of JSON counts as well");

            // Not at its end, beside an answer, or turned off: told, not run.
            fake = FakeChatModel.Script(list, Thought(Call + "\nor should I?"), FakeChatModel.Answer("Half doubles."));
            run = RunAgent(root, fake);
            Check(run is { ToolCalls: 1, ThinkingCalls: 0, SkippedCalls: 1, Nudges: 1 } && Told(run) is [{ } told] && told.Contains("inside its reasoning (read_file)", StringComparison.Ordinal), $"a call elsewhere in the reasoning is told ({string.Join(" | ", Told(run))})");
            run = RunAgent(root, FakeChatModel.Script(list, Thought(Call, "Half doubles."), Thought(Call, "Half doubles, as said.")));
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 1, SkippedCalls: 2, Nudges: 1, Rounds: 3 } && run.Messages[^1].Content == "Half doubles, as said.", $"beside an answer it is told once, then the answer stands ({run.End}, {run.Rounds})");
            run = RunAgent(root, FakeChatModel.Script(list, Thought(Call), Thought(Call), Thought(Call)), new AgentOptions { CallsInThinking = false });
            Check(run is { End: CodingAgentEnd.CallsNotRead, ToolCalls: 1, ThinkingCalls: 0, Nudges: 2 }, $"turned off, a reply of nothing else ends as calls not read ({run.End})");
            run = RunAgent(root, FakeChatModel.Script(list, Thought("The tool named read_file reads; {\"name\": \"other\", \"arguments\": {}} is none.", "Half doubles.")));
            Check(run is { End: CodingAgentEnd.Answered, Nudges: 0, SkippedCalls: 0 }, "reasoning that names tools without calling one is left alone");
        });
    }

    private static void AgentStopsGoingRound(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var build = AgentCall("run_command", ("command", "dotnet build"));
            var test = AgentCall("run_command", ("command", "dotnet test"));
            ChatMessage[] cycle = [.. Enumerable.Range(0, 50).Select(i => i % 2 == 0 ? build : test)];
            var sandbox = new TimedSandbox();
            var run = RunAgent(root, FakeChatModel.Script(cycle), sandbox: sandbox);
            Check(run is { End: CodingAgentEnd.Repeating, Rounds: 8, RepeatNudges: 1, Limit: CodingAgentLimit.None } && sandbox.Runs == 8 && Told(run) is [{ } told] && told.StartsWith("Your last 3 replies only made calls", StringComparison.Ordinal)
                  && run.Note.Contains("6 rounds in a row", StringComparison.Ordinal), $"build, test, build, test… is told after 3 rounds without news and ended after 6, though each time differs ({run.End}, {run.Rounds} rounds, '{run.Note}')");
            run = RunAgent(root, FakeChatModel.Script(cycle), new AgentOptions { RepeatNudges = 0, RepeatedRounds = 2 }, sandbox: new TimedSandbox());
            Check(run is { End: CodingAgentEnd.Repeating, Rounds: 4, RepeatNudges: 0 }, $"no reminder and two rounds: {run.End} after {run.Rounds}");
            run = RunAgent(root, FakeChatModel.Script(cycle), new AgentOptions { RepeatedRounds = 0, MaxRounds = 12 }, sandbox: new TimedSandbox());
            Check(run is { End: CodingAgentEnd.OutOfBudget, Rounds: 12, Limit: CodingAgentLimit.Rounds, RepeatNudges: 0 }, $"0 never stops a circle ({run.End}, {run.Rounds})");
            run = RunAgent(root, FakeChatModel.Script([.. Enumerable.Repeat(build, 50)]), sandbox: sandbox = new TimedSandbox());
            Check(run is { End: CodingAgentEnd.Repeating, Rounds: 7, ToolErrors: 6, RepeatedCalls: 6 } && sandbox.Runs == 1, $"the same call every time ends too ({run.End}, {run.Rounds} rounds, {run.RepeatedCalls} repeated)");

            // A real repair: read, edit, build, test, edit, build, test… is never taken for a circle.
            var read = AgentCall("read_file", ("path", "Calc.cs"));
            ChatMessage Edit(string from, string to) => AgentCall("edit_file", ("path", "Calc.cs"), ("old_text", from), ("new_text", to));
            run = RunAgent(root, FakeChatModel.Script(read, Edit("x * 2", "x / 3"), build, test, Edit("x / 3", "x / 4"), build, test, read, Edit("x / 4", "x / 2"), build, test, read, FakeChatModel.Answer("Half halves.")), sandbox: new TimedSandbox());
            Check(run is { End: CodingAgentEnd.Answered, RepeatNudges: 0, Rounds: 13 }, $"checks after each new change are news ({run.End}, {run.RepeatNudges} reminders)");
            // An edit made and undone over and over is a circle.
            ChatMessage[] undone = [read, .. Enumerable.Range(0, 30).Select(i => i % 2 == 0 ? Edit("x / 2", "x / 5") : Edit("x / 5", "x / 2"))];
            run = RunAgent(root, FakeChatModel.Script(undone));
            Check(run is { End: CodingAgentEnd.Repeating, Rounds: 9 } && run.ChangedFiles.Count == (File.ReadAllText(Path.Combine(root, "Calc.cs")).Contains("x / 2", StringComparison.Ordinal) ? 0 : 1),
                $"an edit made and undone again and again ends ({run.End}, {run.Rounds} rounds)");

            // A note from the user starts the count again, and lets the last call run once more.
            CodingAgent? agent = null;
            int results = 0;
            var steered = FakeChatModel.Script([.. Enumerable.Repeat(build, 4), FakeChatModel.Answer("Built twice.")]);
            sandbox = new TimedSandbox();
            agent = new CodingAgent(steered)
            {
                OnToolResult = _ =>
                {
                    if (++results == 3)
                    {
                        agent!.Steer("Build it once more.");
                    }
                },
            };
            run = agent.RunAsync("Build it.", new CodingTools(root, null, sandbox)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, RepeatNudges: 0 } && sandbox.Runs == 2, $"after a note the same call runs again ({sandbox.Runs} runs)");
        });
    }

    // A command that fails the same way each time, in another time.
    private sealed class TimedSandbox : ICommandSandbox
    {
        public int Runs { get; private set; }

        public string Name => "coding-test-timed";

        public string Summary => "Counts the runs.";

        public string? Check(CommandLimits limits) => null;

        public ValueTask<CommandResult> RunAsync(IReadOnlyList<string> command, string directory, CommandLimits limits, CancellationToken cancellationToken = default)
        {
            Runs++;
            return ValueTask.FromResult(new CommandResult(1, false, $"{string.Join(' ', command)}: error in line 7. Time Elapsed 00:00:{Runs + 9}.{Runs * 7 % 100:00}", TimeSpan.FromMilliseconds(900 + Runs * 613), false));
        }
    }

    private static void AgentDropsRepeatsInAReply(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            static ToolCall Of(ChatMessage message) => message.ToolCalls![0];
            var search = Of(AgentCall("search", ("pattern", "Half")));
            var list = Of(AgentCall("list_files"));
            var read = Of(AgentCall("read_file", ("path", "Calc.cs")));
            var build = Of(AgentCall("run_command", ("command", "dotnet build")));
            ChatMessage Reply(params ToolCall[] calls) => new("assistant", "", ToolCalls: calls);
            var done = FakeChatModel.Answer("Done.");

            var fake = FakeChatModel.Script(Reply([.. Enumerable.Range(0, 138).Select(i => i % 2 == 0 ? search : list)]), done);
            var told = new List<ToolResult>();
            var run = new CodingAgent(fake) { OnToolResult = told.Add }.RunAsync("Find Half.", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 2, ToolErrors: 0, RepeatedCalls: 136 } && told.Count == 2 && fake.Requests[1].Messages.Count == 5 && fake.Requests[1].Messages[2].ToolCalls!.Count == 2,
                $"138 calls of two searches run twice, and the conversation holds two ({run.ToolCalls} calls, {run.RepeatedCalls} repeated, {fake.Requests[1].Messages.Count} messages)");

            // A call after one that may have changed something is another call.
            var sandbox = new TimedSandbox();
            run = RunAgent(root, FakeChatModel.Script(Reply(read, build, read, build, read), done), sandbox: sandbox);
            Check(run is { ToolCalls: 3, RepeatedCalls: 2 } && sandbox.Runs == 1, $"a file read again after a command is read, the rest repeats ({run.ToolCalls} calls, {sandbox.Runs} commands)");
            run = RunAgent(root, FakeChatModel.Script(Reply(search, search, search), done), new AgentOptions { SkipRepeatedCalls = false });
            Check(run is { ToolCalls: 3, RepeatedCalls: 0, ToolErrors: 0 }, "turned off, every call runs");

            // A turn stepped by another loop: the repeats are answered with a note.
            var turn = CodingAgent.RunToolCallsAsync(new CodingTools(root).Registry(), Reply(list, list, read), null).GetAwaiter().GetResult();
            Check(turn is { Repeated: 1, Errors: 1 } && turn.Results.Count == 3 && turn.Messages[1].Content.StartsWith("Error: Not run again: this reply made the same call before", StringComparison.Ordinal) && turn.Results[2].Succeeded,
                $"RunToolCallsAsync answers a repeat with a note: {turn.Messages[1].Content}");
        });
    }

    private static void AgentToldCallsLeftOut(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var read = AgentCall("read_file", ("path", "Calc.cs")).ToolCalls;
            const string Edit = "{\"name\": \"edit_file\", \"arguments\": {\"path\": \"Calc.cs\", \"old_text\": \"x * 2\", \"new_text\": \"x / 2\"}}";
            var fake = FakeChatModel.Script(new ChatMessage("assistant", $"Now the edit:\n```json\n{Edit}\n```", ToolCalls: read),
                AgentCall("edit_file", ("path", "Calc.cs"), ("old_text", "x * 2"), ("new_text", "x / 2")), FakeChatModel.Answer("Half halves now."));
            var run = RunAgent(root, fake);
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 2, SkippedCalls: 1, Nudges: 1 } && fake.Requests[1].Messages[^2].Role == "tool" && fake.Requests[1].Messages[^1] is { Role: "user" } told
                  && told.Content.StartsWith("Your last reply also wrote a call of edit_file as text: it was not run", StringComparison.Ordinal) && run.ChangedFiles.SequenceEqual(["Calc.cs"]),
                $"a call as text beside a call is told after the results ({string.Join(" | ", Told(run))})");
            run = RunAgent(root, FakeChatModel.Script(new ChatMessage("assistant", "I read it: {\"name\": \"read_file\", \"arguments\": {\"path\": \"Calc.cs\"}}", ToolCalls: read), FakeChatModel.Answer("Half halves.")));
            Check(run is { SkippedCalls: 0, Nudges: 0 }, "the call that was made, described in the text as well, is not told");
            run = RunAgent(root, FakeChatModel.Script(new ChatMessage("assistant", Edit, ToolCalls: read), FakeChatModel.Answer("Half halves.")), new AgentOptions { Nudges = 0 });
            Check(run is { End: CodingAgentEnd.Answered, SkippedCalls: 1, Nudges: 0 }, "with no correction allowed it is counted all the same");
        });
    }

    private static void AgentTellsWhatChanged(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            string file = Path.Combine(root, "Calc.cs");
            void Reset() => File.WriteAllText(file, HalfFile);
            var read = AgentCall("read_file", ("path", "Calc.cs"));
            ChatMessage Edit(string from, string to) => AgentCall("edit_file", ("path", "./Calc.cs"), ("old_text", from), ("new_text", to));
            var claim = FakeChatModel.Answer("I have repaired Half: it divides by 2 now.");
            Reset();

            var run = RunAgent(root, FakeChatModel.Script(read, claim));
            Check(run is { End: CodingAgentEnd.Answered, ChangedFiles.Count: 0, FailedChanges.Count: 0 }, "a claim without a change: answered, with no changed file");
            run = RunAgent(root, FakeChatModel.Script(read, claim, claim), new AgentOptions { ChangesExpected = true });
            Check(run is { End: CodingAgentEnd.Unchanged, NoChangeNudges: 1, Rounds: 3 } && run.Note.Length > 0 && Told(run) is [{ } told] && told.Contains("the task needs a change", StringComparison.Ordinal)
                  && told.Contains("edit_file or write_file", StringComparison.Ordinal), $"when a change is expected it is reminded, then the run ends as unchanged ({run.End})");
            run = RunAgent(root, FakeChatModel.Script(read, claim, Edit("x * 2", "x / 2"), claim), new AgentOptions { ChangesExpected = true });
            Check(run is { End: CodingAgentEnd.Answered, NoChangeNudges: 1 } && run.ChangedFiles.SequenceEqual(["Calc.cs"]), $"the reminder's change ends as answered ({run.End})");
            Reset();
            ThrowsNaming<ArgumentException>(() => RunAgent(root, FakeChatModel.Script(claim), new AgentOptions { ChangesExpected = true }, new CodingToolOptions { ReadOnly = true }), "a change expected of reading tools", "ChangesExpected", "edit_file");

            // An edit or a write that leaves the file as it is changes nothing, and says so.
            run = RunAgent(root, FakeChatModel.Script(read, Edit("x * 2", "x * 2"), claim, claim));
            Check(run is { ToolErrors: 1, FailureNudges: 1, ChangedFiles.Count: 0 } && run.FailedChanges is [{ Tool: "edit_file", Path: "Calc.cs" } same] && same.Error.Contains("old_text and new_text are the same", StringComparison.Ordinal),
                $"an edit with the same text fails ({run.ToolErrors} errors, {string.Join(";", run.FailedChanges)})");
            run = RunAgent(root, FakeChatModel.Script(read, AgentCall("write_file", ("path", "Calc.cs"), ("content", HalfFile)), claim));
            Check(run is { ToolErrors: 0, ChangedFiles.Count: 0 } && run.Messages[5].Content.Contains("nothing was changed", StringComparison.Ordinal), $"a file written as it is: {run.Messages[5].Content}");

            // Changed and changed back; a failure made good and one left; a new file.
            run = RunAgent(root, FakeChatModel.Script(read, Edit("x * 2", "x / 3"), Edit("x / 3", "x * 2"), AgentCall("write_file", ("path", "Notes.md"), ("content", "Half")), Edit("nothing like it", "y"), claim, claim));
            Check(run.ChangedFiles.SequenceEqual(["Notes.md"]) && run.FailedChanges is [{ Path: "Calc.cs" }] && run.FailureNudges == 1, $"changed: {string.Join(", ", run.ChangedFiles)}; failed: {string.Join(", ", run.FailedChanges)}");
            run = RunAgent(root, FakeChatModel.Script(read, Edit("nothing like it", "y"), Edit("x * 2", "x / 2"), claim));
            Check(run.ChangedFiles.SequenceEqual(["Calc.cs"]) && run.FailedChanges.Count == 0, "a failure made good is not left");
            if (OperatingSystem.IsWindows())
            {
                Reset();
                var other = RunAgent(root, FakeChatModel.Script(read, Edit("x * 2", "x / 2"), AgentCall("write_file", ("path", "CALC.cs"), ("content", HalfFile)), claim));
                Check(other.ChangedFiles.Count == 0, $"one file under two spellings is one file ({string.Join(", ", other.ChangedFiles)})");
            }

            var next = new CodingAgent(FakeChatModel.Script(FakeChatModel.Answer("Nothing more."))).ContinueAsync(run, "Anything else?", new CodingTools(root)).GetAwaiter().GetResult();
            Check(next.ChangedFiles.Count == 0, "a continued run counts its own changes");

            // The app's own changing tool.
            Reset();
            var rename = Tool.Create("rename_symbol", "Renames.", new JsonObject { ["type"] = "object" }, (_, _) => Task.FromResult("renamed"));
            run = RunAgent(root, FakeChatModel.Script(AgentCall("rename_symbol", ("path", "src\\A.cs")), claim), new AgentOptions { ExtraTools = [rename], ChangingTools = ["edit_file", "write_file", "rename_symbol"], ChangesExpected = true });
            Check(run.End == CodingAgentEnd.Answered && run.ChangedFiles.SequenceEqual(["src/A.cs"]), $"an app's changing tool counts ({run.End}, {string.Join(", ", run.ChangedFiles)})");

            var json = RunAgent(root, FakeChatModel.Script(read, Edit("x * 2", "x / 2"), Edit("none", "y"), claim, claim)).ToJson();
            Check((string?)json["end"] == "Answered" && json["limit"] is null && json["changed_files"]!.ToJsonString() == "[\"Calc.cs\"]" && (string?)json["failed_changes"]![0]!["path"] == "Calc.cs" && json["repeated_calls"] is null,
                $"the figures as JSON: {json["end"]}, {json["changed_files"]?.ToJsonString()}, {json["failed_changes"]?.ToJsonString()}");
        });
    }

    private static void AgentCutsEndlessReplies(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var read = AgentCall("read_file", ("path", "Calc.cs"));
            var endless = new ChatMessage("assistant", string.Concat(Enumerable.Repeat("and so on ", 1000)), string.Concat(Enumerable.Repeat("so ", 2000)));
            var done = FakeChatModel.Answer("Half doubles.");
            var model = new EndingModel((read, "stop", Tokens(100, 20)), (endless, "length", Tokens(200, 4096)), (done, "stop", Tokens(300, 10)));
            var run = RunAgent(root, model, new AgentOptions { Sampling = new GenerationOptions { NumCtx = 8192, Temperature = 0.3f } });
            Check(run is { End: CodingAgentEnd.Answered, CutReplies: 1, CutNudges: 1, GeneratedTokens: 4126 } && model.Requests.All(r => r.Options is { NumPredict: 4096, NumCtx: 8192, Temperature: 0.3f }),
                $"a reply may take half the window, one cut there is told and the run goes on ({run.End}; {model.Requests[0].Options?.NumPredict})");
            var kept = run.Messages[4];
            Check(kept.Content.Length < 2020 && kept.Content.EndsWith(" … (cut)", StringComparison.Ordinal) && kept.Thinking!.Length < 2020 && Told(run) is [{ } told] && told.StartsWith("Your last reply was cut after 4096 tokens", StringComparison.Ordinal),
                $"the conversation keeps its start only ({kept.Content.Length} characters)");
            model = new EndingModel((read, "stop", null), (endless, "length", null), (endless, "length", null));
            run = RunAgent(root, model);
            Check(run is { End: CodingAgentEnd.OutOfBudget, Limit: CodingAgentLimit.ReplyLength, CutReplies: 2, CutNudges: 1 } && run.Note.Contains("length limit", StringComparison.Ordinal) && model.Requests[0].Options is null,
                $"a second one in a row ends the run and says which limit; without a window nothing is set ({run.End}, {run.Limit}, '{run.Note}')");
            run = RunAgent(root, new EndingModel((read, "stop", null), (endless, "repetition", null)), new AgentOptions { CutNudges = 0, CutReplyCharacters = 0 });
            Check(run is { End: CodingAgentEnd.OutOfBudget, Limit: CodingAgentLimit.ReplyLength, CutNudges: 0 } && run.Note.Contains("repeating itself", StringComparison.Ordinal) && run.Messages[^1].Content == " … (cut)",
                $"a reply ended for repeating itself is no answer ({run.End}, '{run.Note}')");
            // The length: the app's own, one given to the agent, none.
            int? Asked(AgentOptions options)
            {
                var asked = new EndingModel((read, "stop", null), (done, "stop", null));
                RunAgent(root, asked, options);
                return asked.Requests[0].Options?.NumPredict;
            }

            Check(Asked(new AgentOptions { Sampling = new GenerationOptions { NumCtx = 8192, NumPredict = 700 } }) == 700 && Asked(new AgentOptions { Sampling = new GenerationOptions { NumCtx = 8192, NumPredict = 700 }, ReplyTokens = 900 }) == 900
                  && Asked(new AgentOptions { ReplyTokens = 900 }) == 900 && Asked(new AgentOptions { Sampling = new GenerationOptions { NumCtx = 8192 }, ReplyTokens = -1 }) == -1
                  && Asked(new AgentOptions { Sampling = new GenerationOptions { NumPredict = 700 }, ReplyTokens = -1 }) == -1
                  && Asked(new AgentOptions { Sampling = new GenerationOptions { Temperature = 0.2f } }) == -1, "NumPredict wins over the default, ReplyTokens over both, -1 is no limit, and a window nobody set sets none");
            // A call the cut reply did complete is run.
            run = RunAgent(root, new EndingModel((read with { }, "length", null), (done, "stop", null)));
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 1, CutReplies: 0 }, "a complete call of a cut reply runs");
            // The conversation outgrew the window: said.
            run = RunAgent(root, new EndingModel((read, "stop", Tokens(100, 20)), (read, "stop", Tokens(8191, 20)), (done, "stop", Tokens(200, 20, resets: 1))), new AgentOptions { Sampling = new GenerationOptions { NumCtx = 8192 } });
            Check(run.ContextOverflows == 2 && run.GenerationTime == TimeSpan.FromSeconds(6), $"prompts cut at the window and windows slid are counted ({run.ContextOverflows})");

            // An empty answer.
            var empty = new ChatMessage("assistant", " \n", "Hmm.");
            run = RunAgent(root, FakeChatModel.Script(read, empty, done));
            Check(run is { End: CodingAgentEnd.Answered, EmptyNudges: 1, Rounds: 3 } && Told(run) is [{ } gone] && gone.StartsWith("Your last reply was empty", StringComparison.Ordinal), $"an empty reply is told ({run.End})");
            run = RunAgent(root, FakeChatModel.Script(read, empty, empty));
            Check(run is { End: CodingAgentEnd.NoAnswer, EmptyNudges: 1 } && run.Note.Length > 0, $"a second one ends the run without an answer ({run.End})");
            Check(RunAgent(root, FakeChatModel.Script(read, empty), new AgentOptions { EmptyNudges = 0 }) is { End: CodingAgentEnd.NoAnswer, Rounds: 2 }, "at 0 the first one does");
        });
    }

    private static void AgentReadsArgumentsWrittenTwice(Device device)
    {
        _ = device;
        const string Twice = "{\"path\": \"None.cs\", \"start_line\": 1, \"path\": \"Calc.cs\", \"range\": {\"a\": 1, \"a\": [2, {\"b\": 1, \"b\": null}]}}";
        const string Once = "{\"path\":\"Calc.cs\",\"start_line\":1,\"range\":{\"a\":[2,{\"b\":null}]}}";
        var template = new JinjaChatTemplate(Qwen3Template, ["<|im_end|>"]);
        var context = new ToolCallContext(template, [new ToolDefinition("read_file", "Reads.", new JsonObject { ["type"] = "object" })], ["read_file"]);
        void Same(IReadOnlyList<ToolCall>? calls, string what) =>
            Check(calls is [{ Name: "read_file" } call] && JsonNode.DeepEquals(call.Arguments, JsonNode.Parse(Once)) && call.Arguments.ToJsonString() == Once, $"{what}: {calls?[0].Arguments.ToJsonString()}");
        Same(ToolCallText.JsonCalls($"{{\"name\": \"other\", \"name\": \"read_file\", \"arguments\": {Twice}}}", "arguments", context), "a call as JSON");
        Same(ToolCallText.JsonCalls($"{{\"name\": \"read_file\", \"arguments\": {JsonValue.Create(Twice)!.ToJsonString()}}}", "arguments", context), "arguments as a string");
        Same(ToolCallText.CallsInText($"```json\n{{\"name\": \"read_file\", \"arguments\": {Twice}}}\n```", context), "a call in a fence");
        Same([new ToolCall("read_file", ToolCallText.Arguments(ToolCallText.TryParse(Twice))!)], "the formats that hold only the arguments");
        Check(ToolCallText.TryParse("{\"a\": 1") is null && ToolCallText.TryParse("null") is null && ToolCallText.TryParse("2.50")!.ToJsonString() == "2.50", "other JSON reads as before");

        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var call = new ChatOutputParser(template, context.Tools);
            var delta = call.Feed("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"None.cs\", \"path\": \"Calc.cs\"}}\n</tool_call>");
            var run = RunAgent(root, FakeChatModel.Script(new ChatMessage("assistant", "", ToolCalls: [.. delta.ToolCalls, .. call.Finish().ToolCalls]), FakeChatModel.Answer("Half doubles.")));
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 1, ToolErrors: 0 } && run.ToJson().ToJsonString().Contains("Calc.cs", StringComparison.Ordinal), $"the call is run with the last value ({run.End}, {run.ToolErrors} errors)");
            var prompt = new StringBuilder();
            template.Render(run.Messages, run.Tools, null, prompt);
            Check(prompt.ToString().Contains("Calc.cs", StringComparison.Ordinal) && !prompt.ToString().Contains("None.cs", StringComparison.Ordinal), "and the next prompt is written with it");
        });
    }

    private static void AgentGoesThroughTheAppsRegistry(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Calc.cs"), HalfFile);
            var seen = new List<string>();
            IReadOnlyList<ITool>? given = null;
            var options = new AgentOptions
            {
                ExtraTools = [Tool.Create("ask_owner", "Asks.", new JsonObject { ["type"] = "object" }, (_, _) => Task.FromResult("yes"))],
                Registry = tools =>
                {
                    given = tools;
                    return ToolRegistry.Create().Add(tools.Where(t => t.Definition.Name != "search")).RequireApproval("edit_file", (_, _) => ValueTask.FromResult(false)).Build();
                },
            };
            var read = AgentCall("read_file", ("path", "Calc.cs"));
            var agent = new CodingAgent(FakeChatModel.Script(read, AgentCall("edit_file", ("path", "Calc.cs"), ("old_text", "x * 2"), ("new_text", "x / 2")), FakeChatModel.Answer("Done."), FakeChatModel.Answer("The edit was not allowed.")), options)
            {
                OnReply = m => seen.Add("reply " + (m.ToolCalls?.Count ?? 0)), OnToolCall = c => seen.Add("call " + c.Name), OnToolResult = r => seen.Add("result " + r.Succeeded), OnMessage = m => seen.Add("told " + m.Content[..12]),
            };
            var run = agent.RunAsync("Repair Half.", new CodingTools(root)).GetAwaiter().GetResult();
            Check(given!.Count == 7 && !run.Tools.Any(t => t.Name == "search") && run.Tools.Any(t => t.Name == "ask_owner"), $"the registry gets the tools offered and decides what is shown ({string.Join(", ", run.Tools.Select(t => t.Name))})");
            Check(run.FailedChanges is [{ Tool: "edit_file" } refused] && refused.Error.Contains("not approved", StringComparison.Ordinal) && File.ReadAllText(Path.Combine(root, "Calc.cs")) == HalfFile, "its rules hold");
            Check(string.Join("; ", seen) == "reply 1; call read_file; result True; reply 1; call edit_file; result False; reply 0; told These calls ; reply 0", $"the app is told each step in order: {string.Join("; ", seen)}");
        });
    }
}
