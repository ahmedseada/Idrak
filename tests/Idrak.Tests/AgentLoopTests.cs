// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Text;
using Idrak.Text.Generation;

// From an app's runs of Qwen3-8B as a coding agent: a call written inside the reasoning lost, a tool that could not be
// left out alone, build-test-build-test cycles to the round limit, the same search 138 times in one reply, a call as text
// beside a template call ignored, an answer claiming changes never made, and one reply filling the context.
internal abstract partial class DesktopTests
{
    private static readonly (string Name, Action<Device> Run)[] AgentLoopGroup =
    [
        ("coding agent loop: a complete call written inside the reasoning, with none outside it, is read in the template's own markers and run (counted); off, it is not; a reply with a call outside keeps only that", AgentReadsCallsInReasoning),
        ("coding agent loop: each coding tool can be left out on its own (a name of none refused); the system prompt names only what the tools offered can do, every tool's prompt the one before", AgentLeavesOutTools),
        ("coding agent loop: a period-2 cycle of calls (list, search, list, search) is not run and the model told, then the run ends as repeating; the same calls as just before still are not run; a window of 0 compares none", AgentStopsRepeatingCycles),
        ("coding agent loop: the same call 138 times in one reply runs once, each other one answered as the same call; the reply keeps its first 16 calls, the model told of the rest; a cap of 0 keeps all", AgentRunsSameCallOnce),
        ("coding agent loop: a call written as text beside a template call is run too (once, when it is the same call)", AgentRunsTextCallBesideTemplateCall),
        ("coding agent loop: an answer after calls that changed nothing, changing tools offered, gets the no-change reminder whatever it says, and the run is flagged as changing nothing; a change, or no changing tool offered, flags none", AgentFlagsNoChange),
        ("coding agent loop: a reply's length defaults to a share of the context; one cut at it with no call gets one turn to continue, a second ends the run out of budget", AgentGivesCutReplyATurn),
    ];

    // A model replying with scripted messages, each with its own done reason ("stop", "length").
    private sealed class DoneReasonModel(params (ChatMessage Reply, string Done)[] replies) : IChatModel
    {
        private readonly Queue<(ChatMessage Reply, string Done)> _replies = new(replies);

        public List<ChatRequest> Requests { get; } = [];

        public async IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            Requests.Add(request);
            var (reply, done) = _replies.TryDequeue(out var next) ? next : throw new InvalidOperationException("The scripted model has no reply left.");
            await Task.Yield();
            yield return new ChatChunk(new ChatDelta(reply.Content, reply.Thinking ?? "", reply.ToolCalls ?? []));
            yield return new ChatChunk(new ChatDelta("", "", []), true, done, reply);
        }
    }

    // Options that leave the reminders out, so a test sees only what it is about.
    private static readonly AgentOptions BareAgent = new() { NoToolNudges = 0, NoChangeNudges = 0, FailedCallNudges = 0, LanguageNudges = 0 };

    private static void AgentReadsCallsInReasoning(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "notes.txt"), "a note\n");
            const string reasoning = "I should look at the files first.\n<tool_call>\n{\"name\": \"list_files\", \"arguments\": {}}\n</tool_call>";
            var fake = FakeChatModel.Script(FakeChatModel.Answer("", reasoning), FakeChatModel.Answer("The workspace holds notes.txt."));
            var run = new CodingAgent(fake, BareAgent).RunAsync("What files are there?", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, ReasoningCalls: 1, ToolCalls: 1, Rounds: 2 } && fake.Requests[1].Messages[^1] is { Role: "tool" } listed
                  && listed.Content.Contains("notes.txt", StringComparison.Ordinal) && run.ToJson()["reasoning_calls"]?.GetValue<int>() == 1,
                $"a call inside the reasoning is read and run, and counted ({run.End}, {run.ReasoningCalls}, {run.ToolCalls})");

            var off = FakeChatModel.Script(FakeChatModel.Answer("", reasoning));
            Check(new CodingAgent(off, BareAgent with { CallsInReasoning = false }).RunAsync("What files are there?", new CodingTools(root)).GetAwaiter().GetResult()
                      is { End: CodingAgentEnd.Answered, ReasoningCalls: 0, ToolCalls: 0, Rounds: 1 },
                "CallsInReasoning off: the call inside the reasoning is not read");

            var outside = FakeChatModel.Script(new ChatMessage("assistant", "", reasoning, [new ToolCall("read_file", new JsonObject { ["path"] = "notes.txt" })]), FakeChatModel.Answer("Read it."));
            var both = new CodingAgent(outside, BareAgent).RunAsync("Read notes.txt", new CodingTools(root)).GetAwaiter().GetResult();
            Check(both is { ReasoningCalls: 0, ToolCalls: 1 } && outside.Requests[1].Messages[^1].Content.Contains("a note", StringComparison.Ordinal),
                $"a reply with a call outside its reasoning runs that call only ({both.ReasoningCalls}, {both.ToolCalls})");
            Check(CodingAgent.ReadCallsInReasoning(FakeChatModel.Answer("", "<tool_call>\n{\"name\": \"not_a_tool\", \"arguments\": {}}\n</tool_call>"),
                      CodingAgent.CallContext(null, both.Tools)).ToolCalls is null,
                "a call in the reasoning naming no offered tool is not taken");
        });
    }

    private static void AgentLeavesOutTools(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            string[] all = ["list_files", "read_file", "search", "edit_file", "write_file", "run_command"];
            var noRun = new CodingTools(root, new CodingToolOptions { LeftOut = ["run_command"] });
            var noWrite = new CodingTools(root, new CodingToolOptions { LeftOut = ["write_file"] });
            var readOnly = new CodingTools(root, new CodingToolOptions { ReadOnly = true });
            string[] Names(CodingTools t) => [.. t.All.Select(x => x.Definition.Name)];
            Check(Names(new CodingTools(root)).SequenceEqual(all) && Names(noRun).SequenceEqual(all[..5]) && Names(noWrite).SequenceEqual(["list_files", "read_file", "search", "edit_file", "run_command"])
                  && Names(readOnly).SequenceEqual(all[..3]),
                $"each tool left out on its own: {string.Join(",", Names(noRun))} / {string.Join(",", Names(noWrite))} / read-only {string.Join(",", Names(readOnly))}");
            bool refused = false;
            try
            {
                _ = new CodingTools(root, new CodingToolOptions { LeftOut = ["run_tests"] });
            }
            catch (ArgumentException e)
            {
                refused = e.Message.Contains("run_tests", StringComparison.Ordinal) && e.Message.Contains("run_command", StringComparison.Ordinal);
            }

            Check(refused, "a name that is no coding tool's is refused, naming the tools");

            // The prompt: every tool's is the one before; without run_command no build or test; read-only no edits.
            Check(CodingAgent.SystemPrompt([], all) == CodingAgent.DefaultSystemPrompt, "every tool offered: the prompt as before");
            string withoutRun = CodingAgent.SystemPrompt([], Names(noRun)), reading = CodingAgent.SystemPrompt([], Names(readOnly)), withoutWrite = CodingAgent.SystemPrompt([], Names(noWrite));
            Check(!withoutRun.Contains("run commands", StringComparison.Ordinal) && !withoutRun.Contains("Check your work", StringComparison.Ordinal) && !withoutRun.Contains("how you checked", StringComparison.Ordinal)
                  && withoutRun.Contains("edit_file", StringComparison.Ordinal) && withoutRun.Contains("write_file", StringComparison.Ordinal),
                $"without run_command the prompt asks for no build or test:\n{withoutRun}");
            Check(!reading.Contains("edit", StringComparison.Ordinal) && !reading.Contains("write_file", StringComparison.Ordinal) && !reading.Contains("tests", StringComparison.Ordinal)
                  && reading.Replace("\n", " ", StringComparison.Ordinal).Contains("list, read and search the project's files.", StringComparison.Ordinal) && reading.Contains("say briefly what you found.", StringComparison.Ordinal),
                $"read-only: the prompt says nothing of changes, builds or tests:\n{reading}");
            Check(!withoutWrite.Contains("write_file", StringComparison.Ordinal) && withoutWrite.Contains("edit files", StringComparison.Ordinal), $"without write_file it is not named:\n{withoutWrite}");
            Check(withoutRun.Split('\n').All(l => l.Length <= 110) && reading.Split('\n').All(l => l.Length <= 110), "the prompts' lines are cut at the width");

            // The agent's own prompt follows the tools offered.
            var fake = FakeChatModel.Script(FakeChatModel.Answer("Nothing to do."));
            var run = new CodingAgent(fake, BareAgent).RunAsync("x", noRun).GetAwaiter().GetResult();
            Check(run.Tools.All(t => t.Name != "run_command") && fake.Requests[0].Messages[0].Content == withoutRun, "the agent offers the tools left and prompts for them");
        });
    }

    private static void AgentStopsRepeatingCycles(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "a.txt"), "alpha\n");
            ChatMessage List() => FakeChatModel.ToolCall("list_files", new JsonObject());
            ChatMessage Find() => FakeChatModel.ToolCall("search", new JsonObject { ["pattern"] = "alpha" });
            // list, search, list run; the next search closes a cycle of two; so do the two after; the third ends the run.
            var fake = FakeChatModel.Script(List(), Find(), List(), Find(), List(), Find());
            var run = new CodingAgent(fake, BareAgent).RunAsync("Look around", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Repeating, Repeats: 2, Rounds: 6, ToolCalls: 5 } && fake.Requests[4].Messages[^1] is { Role: "tool" } told
                  && told.Content.StartsWith("Error: Not run again: your last 2 replies repeat the 2 before them", StringComparison.Ordinal)
                  && run.Note.Contains("a cycle of 2 replies", StringComparison.Ordinal) && run.ToJson()["repeats"]?.GetValue<int>() == 2,
                $"a cycle of two replies is not run, told, then the run ends as repeating ({run.End}, {run.Repeats}, {run.Rounds}: {run.Note})");
            Check(CodingAgent.RepeatPeriod(["a", "b", "a"], "b", 8) == 2 && CodingAgent.RepeatPeriod(["a"], "a", 8) == 1 && CodingAgent.RepeatPeriod(["a", "b", "c"], "a", 8) == 0
                  && CodingAgent.RepeatPeriod(["a", "b", "c", "a", "b"], "c", 8) == 3 && CodingAgent.RepeatPeriod(["a", "b", "c", "a", "b"], "c", 4) == 0
                  && CodingAgent.RepeatPeriod(["a"], "a", 0) == 0,
                "the period: 2 for a b a b, 1 for a a, 3 for a b c a b c within a window of 6, none past the window or at 0");

            // The same call as just before, then a different one: not run, told; the run goes on.
            var twice = FakeChatModel.Script(List(), List(), Find(), FakeChatModel.Answer("Found alpha in a.txt."));
            var again = new CodingAgent(twice, BareAgent).RunAsync("Look around", new CodingTools(root)).GetAwaiter().GetResult();
            Check(again is { End: CodingAgentEnd.Answered, Repeats: 1, Rounds: 4 } && twice.Requests[2].Messages[^1].Content.Contains("the same call as the one just before", StringComparison.Ordinal),
                $"the same calls as just before are not run, and the run goes on ({again.End}, {again.Repeats})");

            var none = FakeChatModel.Script(List(), List(), FakeChatModel.Answer("Done."));
            Check(new CodingAgent(none, BareAgent with { RepeatWindow = 0 }).RunAsync("Look around", new CodingTools(root)).GetAwaiter().GetResult() is { Repeats: 0, ToolErrors: 0, Rounds: 3 },
                "a window of 0 compares none: the repeated call runs");
        });
    }

    private static void AgentRunsSameCallOnce(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "a.txt"), "alpha\n");
            var search = new ToolCall("search", new JsonObject { ["pattern"] = "alpha" });
            ChatMessage Many() => new("assistant", ToolCalls: [.. Enumerable.Repeat(search, 138)]);
            var fake = FakeChatModel.Script(Many(), FakeChatModel.Answer("alpha is in a.txt."));
            var run = new CodingAgent(fake, BareAgent).RunAsync("Find alpha", new CodingTools(root)).GetAwaiter().GetResult();
            var sent = fake.Requests[1].Messages;
            Check(run is { End: CodingAgentEnd.Answered, SameCalls: 15, CallsOverCap: 122, ToolCalls: 16 } && sent.Count(m => m.Role == "tool") == 16
                  && sent.First(m => m.Role == "tool").Content.Contains("a.txt", StringComparison.Ordinal)
                  && sent.Where(m => m.Role == "tool").Skip(1).All(m => m.Content == "Error: Not run: the same call as call 1 above in this reply; its result is there.")
                  && sent[^1] is { Role: "user" } capped && capped.Content.StartsWith("Your last reply made 138 tool calls; only its first 16 were run", StringComparison.Ordinal)
                  && sent.Single(m => m.Role == "assistant").ToolCalls!.Count == 16,
                $"138 identical calls: one run, 15 answered as the same, 122 past the cap told ({run.SameCalls}, {run.CallsOverCap}, {run.ToolCalls})");

            var uncapped = FakeChatModel.Script(Many(), FakeChatModel.Answer("alpha is in a.txt."));
            Check(new CodingAgent(uncapped, BareAgent with { MaxCallsPerReply = 0 }).RunAsync("Find alpha", new CodingTools(root)).GetAwaiter().GetResult() is { SameCalls: 137, CallsOverCap: 0, ToolCalls: 138 },
                "a cap of 0: every call kept, still run once");
        });
    }

    private static void AgentRunsTextCallBesideTemplateCall(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "a.txt"), "alpha\n");
            const string text = "Reading it, and writing the summary:\n```json\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"summary.txt\", \"content\": \"one file\\n\"}}\n```";
            var mixed = new ChatMessage("assistant", text, ToolCalls: [new ToolCall("read_file", new JsonObject { ["path"] = "a.txt" })]);
            var fake = FakeChatModel.Script(mixed, FakeChatModel.Answer("Wrote summary.txt."));
            var run = new CodingAgent(fake, BareAgent).RunAsync("Summarize", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, ToolCalls: 2, ToolErrors: 0 } && File.Exists(Path.Combine(root, "summary.txt"))
                  && fake.Requests[1].Messages.Count(m => m.Role == "tool") == 2,
                $"the template's call and the one written as text both run ({run.ToolCalls}, {run.ToolErrors})");

            // The same call in the template and in the text: run once.
            const string sameText = "```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n```";
            var same = CodingAgent.ReadCallsInText(new ChatMessage("assistant", sameText, ToolCalls: [new ToolCall("read_file", new JsonObject { ["path"] = "a.txt" })]),
                CodingAgent.CallContext(null, run.Tools));
            Check(same.ToolCalls is { Count: 1 }, "a text call that is the template's call is not taken twice");
        });
    }

    private static void AgentFlagsNoChange(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "Program.cs"), "Console.WriteLine(1);\n");
            const string claim = "I changed Program.cs so it prints 42, and checked it.";
            var fake = FakeChatModel.Script(FakeChatModel.ToolCall("read_file", new JsonObject { ["path"] = "Program.cs" }), FakeChatModel.Answer(claim), FakeChatModel.Answer(claim));
            var run = new CodingAgent(fake).RunAsync("Make Program.cs print 42", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, NoChangeMade: true, NoChangeNudges: 1, Rounds: 3 } && fake.Requests[2].Messages[^1] is { Role: "user" } note
                  && note.Content == CodingAgent.NoChangeReminder(["edit_file", "write_file"]) && run.ToJson()["no_change_made"]?.GetValue<bool>() == true,
                $"an answer claiming a change none made is reminded, and the run is flagged ({run.End}, {run.NoChangeMade}, {run.NoChangeNudges}, {run.Rounds})");

            var made = FakeChatModel.Script(FakeChatModel.ToolCall("read_file", new JsonObject { ["path"] = "Program.cs" }),
                FakeChatModel.ToolCall("edit_file", new JsonObject { ["path"] = "Program.cs", ["old_text"] = "1", ["new_text"] = "42" }), FakeChatModel.Answer(claim));
            Check(new CodingAgent(made).RunAsync("Make Program.cs print 42", new CodingTools(root)).GetAwaiter().GetResult() is { End: CodingAgentEnd.Answered, NoChangeMade: false, NoChangeNudges: 0 },
                "a change made: no reminder, no flag");
            var reading = FakeChatModel.Script(FakeChatModel.ToolCall("read_file", new JsonObject { ["path"] = "Program.cs" }), FakeChatModel.Answer("It prints 42."));
            Check(new CodingAgent(reading).RunAsync("What does it print?", new CodingTools(root, new CodingToolOptions { ReadOnly = true })).GetAwaiter().GetResult()
                      is { End: CodingAgentEnd.Answered, NoChangeMade: false, NoChangeNudges: 0, Rounds: 2 },
                "no changing tool offered: no reminder, no flag");
        });
    }

    private static void AgentGivesCutReplyATurn(Device device)
    {
        _ = device;
        InAgentWorkspace(root =>
        {
            File.WriteAllText(Path.Combine(root, "a.txt"), "alpha\n");
            var cut = FakeChatModel.Answer("I will now search for alpha alpha alpha alpha");
            var model = new DoneReasonModel((cut, "length"), (FakeChatModel.ToolCall("search", new JsonObject { ["pattern"] = "alpha" }), "stop"), (FakeChatModel.Answer("alpha is in a.txt."), "stop"));
            var run = new CodingAgent(model, BareAgent).RunAsync("Find alpha", new CodingTools(root)).GetAwaiter().GetResult();
            Check(run is { End: CodingAgentEnd.Answered, CutNudges: 1, Rounds: 3 } && model.Requests[1].Messages[^1] is { Role: "user" } told
                  && told.Content == CodingAgent.CutReminder(512) && model.Requests.All(r => r.Options?.NumPredict == 512),
                $"a cut reply gets a turn to continue; the reply's length is a quarter of the default 2,048-token window ({run.End}, {run.CutNudges}, {model.Requests[0].Options?.NumPredict})");

            var twice = new DoneReasonModel((cut, "length"), (cut, "length"));
            var ended = new CodingAgent(twice, BareAgent).RunAsync("Find alpha", new CodingTools(root)).GetAwaiter().GetResult();
            Check(ended is { End: CodingAgentEnd.OutOfBudget, CutNudges: 1, Rounds: 2 } && ended.Note.Contains("cut at its length limit (512 tokens) again", StringComparison.Ordinal),
                $"a second cut reply ends the run out of budget ({ended.End}: {ended.Note})");

            var set = new DoneReasonModel((FakeChatModel.Answer("Done."), "stop"));
            _ = new CodingAgent(set, BareAgent with { Sampling = new GenerationOptions { NumCtx = 8192, NumPredict = 300 } }).RunAsync("x", new CodingTools(root)).GetAwaiter().GetResult();
            var shared = new DoneReasonModel((FakeChatModel.Answer("Done."), "stop"));
            _ = new CodingAgent(shared, BareAgent with { Sampling = new GenerationOptions { NumCtx = 8192 } }).RunAsync("x", new CodingTools(root)).GetAwaiter().GetResult();
            var off = new DoneReasonModel((FakeChatModel.Answer("Done."), "stop"));
            _ = new CodingAgent(off, BareAgent with { ReplyShare = 0 }).RunAsync("x", new CodingTools(root)).GetAwaiter().GetResult();
            Check(set.Requests[0].Options?.NumPredict == 300 && shared.Requests[0].Options?.NumPredict == 2048 && off.Requests[0].Options is null,
                $"a length set is kept, a window of 8,192 gives 2,048, a share of 0 sets none ({set.Requests[0].Options?.NumPredict}, {shared.Requests[0].Options?.NumPredict})");
        });
    }
}
