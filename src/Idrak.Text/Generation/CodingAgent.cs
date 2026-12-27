// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Text.Abstractions;

namespace Idrak.Text.Generation;

/// <summary>How <see cref="CodingAgent"/> works.</summary>
public sealed record AgentOptions
{
    /// <summary>
    /// The system prompt; null (the default) for
    /// <see cref="CodingAgent.SystemPrompt(IReadOnlyList{ICodingLanguage}, IReadOnlyCollection{string})"/> of the tools'
    /// coding languages (<see cref="CodingTools.Languages"/>, chosen by <see cref="CodingToolOptions.Languages"/> in
    /// <see cref="Tools"/>) and the tools offered (<see cref="CodingToolOptions.LeftOut"/>).
    /// </summary>
    public string? SystemPrompt { get; init; }

    /// <summary>Reasoning mode for every request.</summary>
    public bool? Think { get; init; }

    /// <summary>Sampling and length options for every request.</summary>
    public GenerationOptions? Sampling { get; init; }

    /// <summary>Model replies allowed per task.</summary>
    public int MaxRounds { get; init; } = 40;

    /// <summary>Wall-clock limit per task (model and tools; not setup or verification).</summary>
    public TimeSpan TimeLimit { get; init; } = TimeSpan.FromMinutes(20);

    /// <summary>What the tools may do, and the coding languages they and the prompt work with (<see cref="CodingToolOptions.Languages"/>).</summary>
    public CodingToolOptions Tools { get; init; } = new();

    /// <summary>
    /// Tools offered beside the coding tools (an editor's code search, a project's own lookups), after them, in order: none
    /// by default. A name a coding tool already has, or one given twice, is refused when the run starts (no tool shadows
    /// another silently).
    /// </summary>
    public IReadOnlyList<ITool> ExtraTools { get; init; } = [];

    /// <summary>
    /// Whether tool calls a reply writes as text instead of in its template's format (markdown fences, JSON in the
    /// prose) are read after the turn and run (<see cref="ToolCallText.CallsInText"/>: only values naming an offered tool):
    /// true by default; false reads calls only as the template writes them (a reply of calls as text then gets a
    /// correction, <see cref="Nudges"/>).
    /// </summary>
    public bool CallsInText { get; init; } = true;

    /// <summary>
    /// Corrections in a row the agent sends when a reply has no call it could read but looks like calls
    /// (<see cref="ToolCallText.LooksLikeCall"/>: a JSON fence, <c>"name"</c> with an offered tool's name): the model is
    /// told how its template writes a call, with an example (<see cref="CodingAgent.Correction"/>), and the run goes on.
    /// One more such reply ends the run with <see cref="CodingAgentEnd.CallsNotRead"/>; a reply whose calls are read
    /// starts the count again. 2 by default; 0 sends none (the run ends on the first such reply).
    /// </summary>
    public int Nudges { get; init; } = 2;

    /// <summary>
    /// Reminders the agent sends, per run, when the model answers while a failed call of a changing tool
    /// (<see cref="ChangingTools"/>) on a path has no later successful call of a changing tool on that path: the model is
    /// told which calls failed and did not take effect, and to fix them or say plainly what was not done, and the run goes
    /// on (each reminder clears the failures it listed). 1 by default; 0 sends none (the run ends on the answer).
    /// </summary>
    public int FailedCallNudges { get; init; } = 1;

    /// <summary>
    /// Reminders the agent sends, per run, when the model gives its final answer without having made any tool call in
    /// the conversation (and no correction of unread calls was sent, <see cref="Nudges"/>): it is told it used no tool, to do the task with the tools if it needs files changed or commands run, or
    /// else to repeat its answer (<see cref="CodingAgent.NoToolReminder"/>), and the run goes on. 1 by default; 0 sends
    /// none (an answer without a call ends the run).
    /// </summary>
    public int NoToolNudges { get; init; } = 1;

    /// <summary>
    /// The tools whose calls change a file named by their <c>path</c> argument, for <see cref="FailedCallNudges"/>:
    /// edit_file and write_file by default.
    /// </summary>
    public IReadOnlyList<string> ChangingTools { get; init; } = ["edit_file", "write_file"];

    /// <summary>
    /// Reminders the agent sends, per run, when the model gives its final answer while the run offered a changing tool
    /// (<see cref="ChangingTools"/>) and no call of one has succeeded, after calls of other tools or with fenced code
    /// blocks in the answer (whatever the answer says it did: a claim is not read): it is told that no file was changed
    /// and to make the changes with those tools, or to say plainly that none is needed
    /// (<see cref="CodingAgent.NoChangeReminder"/>), and the run goes on; the run's <see cref="CodingAgentRun.NoChangeMade"/>
    /// says so at its end. Not sent after a reminder of failed changes (<see cref="FailedCallNudges"/>); sent before
    /// <see cref="NoToolNudges"/>' reminder, which then is not sent too. 1 by default; 0 sends none.
    /// </summary>
    public int NoChangeNudges { get; init; } = 1;

    /// <summary>
    /// Reminders the agent sends, per run, when a reply's prose is mostly in a writing system the user's request does not
    /// use at all (Han against a Latin request, say): compared by Unicode ranges of the letters only, without language
    /// detection, code blocks, inline code and tool calls left out, at least 20 letters of prose and more than half of
    /// them in that script (<see cref="CodingAgent.LanguageReminder"/>, in English). A reply with calls gets the reminder
    /// after its results; a final answer gets it instead of ending the run. 1 by default; 0 sends none.
    /// </summary>
    public int LanguageNudges { get; init; } = 1;

    /// <summary>
    /// The chat template the model's prompts are rendered with, for reading calls written as text (its arguments key)
    /// and for the corrections' example (its tool-call format); null (the default): the model's own when it is a
    /// <see cref="ChatGenerator"/>, else none (the correction's example is a generic one).
    /// </summary>
    public IChatTemplate? Template { get; init; }

    /// <summary>The variable of <see cref="CallsInReasoning"/>: "IDRAK_AGENT_REASONING_CALLS" (0, false, off or no: not read).</summary>
    public const string CallsInReasoningVariable = "IDRAK_AGENT_REASONING_CALLS";

    /// <summary>
    /// Whether complete calls a reply wrote inside its reasoning, in its template's own call format (between its call
    /// markers), are read and run when the reply has no call outside its reasoning (<see cref="CodingAgent.ReadCallsInReasoning"/>;
    /// counted in <see cref="CodingAgentRun.ReasoningCalls"/>): true by default (IDRAK_AGENT_REASONING_CALLS).
    /// </summary>
    public bool CallsInReasoning { get; init; } = Flag(CallsInReasoningVariable, true);

    /// <summary>The variable of <see cref="RepeatWindow"/>: "IDRAK_AGENT_REPEAT_WINDOW".</summary>
    public const string RepeatWindowVariable = "IDRAK_AGENT_REPEAT_WINDOW";

    /// <summary>
    /// The recent replies whose calls are compared to find a repeating cycle (<see cref="CodingAgent.RepeatPeriod"/>): a
    /// reply whose calls, with the replies just before it, repeat the same replies' calls before them (any period up to
    /// half the window: the same calls as the reply just before, build then test then build then test, …) is not run, and
    /// the model is told. 8 by default (IDRAK_AGENT_REPEAT_WINDOW: periods of 1 to 4 replies); 2 compares with the reply just
    /// before only; 0 or 1 compares none.
    /// </summary>
    public int RepeatWindow { get; init; } = Count(RepeatWindowVariable, 8);

    /// <summary>The variable of <see cref="RepeatNudges"/>: "IDRAK_AGENT_REPEAT_NUDGES".</summary>
    public const string RepeatNudgesVariable = "IDRAK_AGENT_REPEAT_NUDGES";

    /// <summary>
    /// Repeating replies in a row answered with a note and not run (<see cref="RepeatWindow"/>); one more ends the run with
    /// <see cref="CodingAgentEnd.Repeating"/>. 2 by default (IDRAK_AGENT_REPEAT_NUDGES); a reply that repeats nothing starts
    /// the count again.
    /// </summary>
    public int RepeatNudges { get; init; } = Count(RepeatNudgesVariable, 2);

    /// <summary>The variable of <see cref="MaxCallsPerReply"/>: "IDRAK_AGENT_MAX_CALLS".</summary>
    public const string MaxCallsVariable = "IDRAK_AGENT_MAX_CALLS";

    /// <summary>
    /// The calls one reply may make: the reply keeps its first ones, the rest are not run and the model is told after the
    /// results. 16 by default (IDRAK_AGENT_MAX_CALLS); 0 for no cap. Identical calls in one reply run once whatever the cap:
    /// each later one is answered as the same call as the one above.
    /// </summary>
    public int MaxCallsPerReply { get; init; } = Count(MaxCallsVariable, 16);

    /// <summary>The variable of <see cref="ReplyShare"/>: "IDRAK_AGENT_REPLY_SHARE".</summary>
    public const string ReplyShareVariable = "IDRAK_AGENT_REPLY_SHARE";

    /// <summary>
    /// The share of the context window (<see cref="GenerationOptions.NumCtx"/> of <see cref="Sampling"/>, within the
    /// model's own context when it is a <see cref="ChatGenerator"/>) one reply may fill when <see cref="Sampling"/> sets
    /// no <see cref="GenerationOptions.NumPredict"/>: 0.25 by default (IDRAK_AGENT_REPLY_SHARE), so a reply that runs on
    /// (the same search written over and over) stops well before it fills the window; 0 for none (a reply may fill it).
    /// </summary>
    public double ReplyShare { get; init; } = Share(ReplyShareVariable, 0.25);

    /// <summary>The variable of <see cref="CutNudges"/>: "IDRAK_AGENT_CUT_NUDGES".</summary>
    public const string CutNudgesVariable = "IDRAK_AGENT_CUT_NUDGES";

    /// <summary>
    /// Turns a run gives a reply cut at its length limit with no call that could be read (<see cref="CodingAgent.CutReminder"/>:
    /// to continue in a shorter reply or call a tool) before such a reply ends the run with
    /// <see cref="CodingAgentEnd.OutOfBudget"/>. 1 by default (IDRAK_AGENT_CUT_NUDGES); 0 ends the run at the first.
    /// </summary>
    public int CutNudges { get; init; } = Count(CutNudgesVariable, 1);

    // A variable's switch: 0, false, off or no is off, 1, true, on or yes on, unset the fallback; anything else refused.
    private static bool Flag(string variable, bool fallback) => Environment.GetEnvironmentVariable(variable)?.Trim().ToLowerInvariant() switch
    {
        null or "" => fallback,
        "0" or "false" or "off" or "no" => false,
        "1" or "true" or "on" or "yes" => true,
        var other => throw new ArgumentException($"{variable} '{other}': give on or off."),
    };

    // A variable's count (0 or more), else the fallback; anything else refused.
    private static int Count(string variable, int fallback) => Environment.GetEnvironmentVariable(variable) is { Length: > 0 } text
        ? int.TryParse(text.Trim(), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int count) ? count
            : throw new ArgumentException($"{variable} '{text}': a whole number, 0 or more.")
        : fallback;

    // A variable's share (from 0 to 1), else the fallback; anything else refused.
    private static double Share(string variable, double fallback) => Environment.GetEnvironmentVariable(variable) is { Length: > 0 } text
        ? double.TryParse(text.Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double share) && share is >= 0 and <= 1 ? share
            : throw new ArgumentException($"{variable} '{text}': a share from 0 to 1.")
        : fallback;
}

/// <summary>How the agent's loop ended (<see cref="CodingAgentRun.End"/>).</summary>
public enum CodingAgentEnd
{
    /// <summary>The model answered without a tool call: it says it is done.</summary>
    Answered,

    /// <summary>The agent used all its rounds or time, or its last reply was cut at the length limit.</summary>
    OutOfBudget,

    /// <summary>The model failed (for example the server was unreachable).</summary>
    Error,

    /// <summary>
    /// The model kept writing calls the agent could not read (in a shape its template's format does not read, naming no
    /// offered tool, or JSON that does not parse) after every correction (<see cref="AgentOptions.Nudges"/>): nothing
    /// from its last reply was run; the note says so.
    /// </summary>
    CallsNotRead,

    /// <summary>
    /// The model kept repeating the same calls (a cycle of replies, <see cref="AgentOptions.RepeatWindow"/>) after every note
    /// that they were not run (<see cref="AgentOptions.RepeatNudges"/>): nothing from its last reply was run; the note says so.
    /// </summary>
    Repeating,
}

/// <summary>One run of the agent's loop on a prompt: the conversation and its figures (no task, no verification).</summary>
/// <param name="Messages">System, user, assistant and tool messages.</param>
/// <param name="Tools">The tools the model was offered.</param>
/// <param name="Think">The reasoning mode used.</param>
/// <param name="End">How the loop ended.</param>
/// <param name="Note">Why it stopped, when it did not answer (the budget, the error); empty when it answered.</param>
/// <param name="Rounds">Model replies.</param>
/// <param name="ToolCalls">Tool calls made.</param>
/// <param name="ToolErrors">Tool calls that returned an error.</param>
/// <param name="GeneratedTokens">Tokens the model generated (when it reports them).</param>
/// <param name="ModelTime">Time spent waiting for the model.</param>
/// <param name="ToolTime">Time spent running tools.</param>
/// <param name="Workspace">The folder the agent worked in.</param>
public sealed record CodingAgentRun(IReadOnlyList<ChatMessage> Messages, IReadOnlyList<ToolDefinition> Tools, bool? Think, CodingAgentEnd End, string Note,
    int Rounds, int ToolCalls, int ToolErrors, int GeneratedTokens, TimeSpan ModelTime, TimeSpan ToolTime, string Workspace)
{
    /// <summary>Corrections sent because a reply's calls could not be read (<see cref="AgentOptions.Nudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int Nudges { get; init; }

    /// <summary>Reminders sent because the model answered with failed changes left (<see cref="AgentOptions.FailedCallNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int FailureNudges { get; init; }

    /// <summary>Reminders sent because the model answered without any tool call in the run (<see cref="AgentOptions.NoToolNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int NoToolNudges { get; init; }

    /// <summary>Reminders sent because the model answered with code blocks and no file changed (<see cref="AgentOptions.NoChangeNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int NoChangeNudges { get; init; }

    /// <summary>Reminders sent because a reply was written in a script the request does not use (<see cref="AgentOptions.LanguageNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int LanguageNudges { get; init; }

    /// <summary>Calls read from replies' reasoning, which had no call outside it (<see cref="AgentOptions.CallsInReasoning"/>), and run.</summary>
    public int ReasoningCalls { get; init; }

    /// <summary>Replies whose calls repeated a cycle of the replies before them and were not run (<see cref="AgentOptions.RepeatWindow"/>).</summary>
    public int Repeats { get; init; }

    /// <summary>Calls not run because the same call came earlier in the same reply (each answered as the same call as above).</summary>
    public int SameCalls { get; init; }

    /// <summary>Calls not run because their reply made more than <see cref="AgentOptions.MaxCallsPerReply"/>.</summary>
    public int CallsOverCap { get; init; }

    /// <summary>Turns given to replies cut at their length limit with no call (<see cref="AgentOptions.CutNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int CutNudges { get; init; }

    /// <summary>
    /// Whether the run offered a changing tool (<see cref="AgentOptions.ChangingTools"/>) and no call of one succeeded: an
    /// answer then changed nothing, whatever it says (<see cref="AgentOptions.NoChangeNudges"/>'s reminder is sent on it).
    /// </summary>
    public bool NoChangeMade { get; init; }

    /// <summary>The run as one JSON line: the conversation in the chat format with the figures as extra fields.</summary>
    public JsonObject ToJson()
    {
        var json = ChatJson.Transcript(Messages, Tools, Think);
        AddFigures(json);
        return json;
    }

    /// <summary>Adds the figures (rounds, tool calls and errors, tokens, seconds) to <paramref name="json"/>, after what it holds.</summary>
    public void AddFigures(JsonObject json)
    {
        ArgumentNullException.ThrowIfNull(json);
        json["rounds"] = Rounds;
        json["tool_calls"] = ToolCalls;
        json["tool_errors"] = ToolErrors;
        json["generated_tokens"] = GeneratedTokens;
        json["model_seconds"] = Math.Round(ModelTime.TotalSeconds, 2);
        json["tool_seconds"] = Math.Round(ToolTime.TotalSeconds, 2);
        if (Nudges > 0)
        {
            json["nudges"] = Nudges;
        }

        if (FailureNudges > 0)
        {
            json["failure_nudges"] = FailureNudges;
        }

        if (NoToolNudges > 0)
        {
            json["no_tool_nudges"] = NoToolNudges;
        }

        if (NoChangeNudges > 0)
        {
            json["no_change_nudges"] = NoChangeNudges;
        }

        if (LanguageNudges > 0)
        {
            json["language_nudges"] = LanguageNudges;
        }

        foreach (var (name, count) in (ReadOnlySpan<(string, int)>)[("reasoning_calls", ReasoningCalls), ("repeats", Repeats), ("same_calls", SameCalls), ("calls_over_cap", CallsOverCap), ("cut_nudges", CutNudges)])
        {
            if (count > 0)
            {
                json[name] = count;
            }
        }

        if (NoChangeMade)
        {
            json["no_change_made"] = true;
        }
    }
}

/// <summary>The tool calls of one assistant reply, run as the agent runs them (<see cref="CodingAgent.RunToolCallsAsync"/>).</summary>
/// <param name="Results">Each call's result, in call order.</param>
/// <param name="Messages">The tool messages sent back to the model, in call order (an error as "Error: …").</param>
/// <param name="Errors">The calls that failed or returned an error.</param>
/// <param name="Key">The calls as one text, to compare with the next reply's (<c>previousCalls</c>).</param>
public sealed record CodingToolTurn(IReadOnlyList<ToolResult> Results, IReadOnlyList<ChatMessage> Messages, int Errors, string Key)
{
    /// <summary>The calls that were not run, by their place in the reply: a repeat of the replies before, or the same call as one above.</summary>
    public IReadOnlyList<int> NotRun { get; init; } = [];

    /// <summary>The calls not run because the same call came earlier in the reply.</summary>
    public int SameCalls { get; init; }
}

/// <summary>
/// A coding agent: a chat model with <see cref="CodingTools"/> in a workspace, looping on a prompt until it answers
/// without a tool call (<see cref="RunAsync"/>). The coding tasks (a project, setup, hidden tests, verification) are the
/// coding plug-in's (Idrak.Reinforcement.Plugins), which runs this loop to evaluate a model on a task suite.
/// </summary>
public sealed class CodingAgent(IChatModel model, AgentOptions? options = null)
{
    // The coding tools the prompt can name (CodingTools: every one offered unless left out).
    private static readonly string[] CodingToolNames = ["list_files", "read_file", "search", "edit_file", "write_file", "run_command"];

    /// <summary>
    /// The reminder sent when the model answers without any tool call in the run (<see cref="AgentOptions.NoToolNudges"/>),
    /// in English as the agent's other messages.
    /// </summary>
    public const string NoToolReminder = "You answered without using any tool. If the task needs files changed or commands run, do it now with the tools (one fenced json call per block); otherwise repeat your answer.";

    /// <summary>
    /// The reminder sent when the model's final answer shows code while no file was changed in the run
    /// (<see cref="AgentOptions.NoChangeNudges"/>), naming the changing tools (<see cref="AgentOptions.ChangingTools"/>).
    /// </summary>
    public static string NoChangeReminder(IReadOnlyList<string> changingTools)
    {
        ArgumentNullException.ThrowIfNull(changingTools);
        string tools = changingTools.Count == 0 ? "the tools" : string.Join(" or ", changingTools);
        return $"No file was changed in this run: code in your answer is only shown, not written to any file. Make the changes now with {tools} "
               + "(read a file before you edit it), then answer; if no file needs changing, say so plainly.";
    }

    /// <summary>
    /// The reminder sent when a reply's prose is mostly in <paramref name="script"/>, a script the user's request does not
    /// use (<see cref="AgentOptions.LanguageNudges"/>), in English.
    /// </summary>
    public static string LanguageReminder(string script) =>
        $"Your last reply is written mostly in {script} script, which the user's request does not use. Write all your replies in the language of the user's request.";

    /// <summary>
    /// The correction sent after a reply whose calls were run when one more call in its text could not be read
    /// (<see cref="ToolCallText.MalformedCall"/>; <see cref="AgentOptions.Nudges"/>): that call was not run, what is wrong
    /// with its JSON, and to write it again. Null when the reply holds no such call.
    /// </summary>
    public static string? MalformedCallCorrection(ChatMessage reply, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(reply);
        ArgumentNullException.ThrowIfNull(context);
        return ToolCallText.MalformedCall(reply.Content, context) is { } malformed
            ? $"One tool call in your last reply could not be read, so it was not run and changed nothing: {malformed.Describe()}. "
              + "The calls that could be read were run; their results are above. Write that call again as valid JSON."
            : null;
    }

    // The prompt's lines are cut at this width, continued with two spaces.
    private const int PromptWidth = 110;

    /// <summary>
    /// The instructions the agent gets with no coding language (<see cref="SystemPrompt(IReadOnlyList{ICodingLanguage})"/> of none): how to work, the line
    /// on checking the work naming no build or test command. With languages handed over, <see cref="SystemPrompt(IReadOnlyList{ICodingLanguage})"/> of them.
    /// </summary>
    public static string DefaultSystemPrompt => SystemPrompt([]);

    /// <summary>
    /// The instructions the agent gets by default with <paramref name="languages"/> and every coding tool offered: how to
    /// work, and in the line on checking the work each language's way to build and test
    /// (<see cref="ICodingLanguage.PromptLines"/>, in order); with none, a prompt that names no build or test command. Lines
    /// end with '\n' on every platform.
    /// </summary>
    public static string SystemPrompt(IReadOnlyList<ICodingLanguage> languages) => SystemPrompt(languages, CodingToolNames);

    /// <summary>
    /// <see cref="SystemPrompt(IReadOnlyList{ICodingLanguage})"/> for the tools named <paramref name="tools"/> (the coding
    /// tools offered, <see cref="CodingToolOptions.LeftOut"/>): it names only what those can do. Without edit_file and
    /// write_file it says nothing of changing files (nor of tests to keep); without run_command, nothing of building or
    /// running tests (the languages' ways are not listed); each line names only tools offered.
    /// </summary>
    public static string SystemPrompt(IReadOnlyList<ICodingLanguage> languages, IReadOnlyCollection<string> tools)
    {
        ArgumentNullException.ThrowIfNull(languages);
        ArgumentNullException.ThrowIfNull(tools);
        bool Has(string name) => tools.Contains(name);
        string[] readers = [.. new[] { "list", "read", "search" }.Where((_, i) => Has(CodingToolNames[i]))];
        string[] changers = [.. new[] { "edit", "write" }.Where((_, i) => Has(CodingToolNames[3 + i]))];
        bool edits = changers.Length > 0, runs = Has("run_command");
        static string Joined(IReadOnlyList<string> words) => words.Count <= 1 ? string.Concat(words) : string.Join(", ", words.Take(words.Count - 1)) + " and " + words[^1];
        var can = new List<string>();
        if (readers.Length > 0)
        {
            can.Add($"{Joined(readers)} the project's files");
        }

        if (edits)
        {
            can.Add($"{Joined(changers)} files");
        }

        if (runs)
        {
            can.Add("run commands such as builds and tests");
        }

        var text = new StringBuilder();
        string intro = "You are a coding agent working in a software project on the user's machine."
                       + (can.Count == 0 ? "" : " You have tools to " + (can.Count == 1 ? can[0] : string.Join(", ", can.Take(can.Count - 1)) + ", and " + can[^1]) + ".");
        text.Append(Wrapped(intro, "")).Append("\n\nHow to work:\n");
        void Bullet(string line) => text.Append(Wrapped(line, "  ")).Append('\n');
        string[] finders = [.. new[] { "list_files", "search" }.Where(Has)];
        if (edits)
        {
            Bullet(finders.Length > 0 ? $"- Understand before changing: find the relevant files ({string.Join(", ", finders)}) and read them before editing."
                : "- Understand before changing: read the relevant files before editing.");
        }

        if (Has("edit_file") && Has("read_file"))
        {
            Bullet("- Read a file with read_file before you edit it; never guess its text (edit_file refuses a file not read).");
        }

        if (Has("edit_file"))
        {
            Bullet("- Make focused changes with edit_file; copy old_text exactly as the file has it"
                   + (Has("read_file") ? " (read_file shows line numbers before a \"| \" separator: they are not part of the file)." : ".")
                   + (Has("write_file") ? " Create new files with write_file." : ""));
        }
        else if (Has("write_file"))
        {
            Bullet("- Create a file, or replace a file's whole content, with write_file.");
        }

        if (edits)
        {
            Bullet("- Follow the project's conventions: its naming, formatting, file layout, frameworks and library versions.");
        }

        Bullet("- Write every reply in the language of the user's request.");
        if (runs)
        {
            text.Append(CheckLine(languages)).Append('\n');
        }

        if (edits)
        {
            Bullet("- Do not weaken or delete tests to make them pass, unless the user asks for it.");
        }

        Bullet("- Do only what was asked; mention anything else worth doing instead of doing it.");
        text.Append(Wrapped("- When the task is done, answer without a tool call: say briefly what you "
                            + (edits ? runs ? "changed and how you checked it." : "changed." : "found."), "  "));
        return text.ToString();
    }

    // A line cut at the prompt's width, each continuation starting with `indent`.
    private static string Wrapped(string line, string indent)
    {
        var cut = new PromptLine(PromptWidth, indent);
        foreach (var word in line.Split(' '))
        {
            cut.Put(word);
        }

        return cut.ToString();
    }

    // The line on checking the work: each language's way to build and test (PromptLines).
    private static string CheckLine(IReadOnlyList<ICodingLanguage> languages)
    {
        var ways = CodingLanguages.Merge([.. languages.Select(l => l.PromptLines)]);
        var line = new PromptLine(PromptWidth);
        foreach (var word in "- Check your work: build and run the tests after changing code".Split(' '))
        {
            line.Put(ways.Count == 0 && word == "code" ? "code." : word);
        }

        for (int i = 0; i < ways.Count; i++)
        {
            // A way stays whole on a line when it fits; else it breaks after its "Name:", then between words.
            string way = (i == 0 ? "(" : "") + ways[i] + (i == ways.Count - 1 ? ")." : ";");
            int label = way.IndexOf(": ", StringComparison.Ordinal);
            if (line.Fits(way) || label < 0)
            {
                line.PutWords(way);
            }
            else
            {
                line.PutWords(way[..(label + 1)]);
                line.PutWords(way[(label + 2)..]);
            }
        }

        foreach (var word in "Read the errors, fix them and run the checks again until they pass.".Split(' '))
        {
            line.Put(word);
        }

        return line.ToString();
    }

    // A bullet line cut at a width: a piece goes on the line when it fits, else it starts the next one (`indent` in: two
    // spaces by default).
    private sealed class PromptLine(int width, string indent = "  ")
    {
        private readonly string _indent = indent;
        private readonly StringBuilder _text = new();
        private int _column;

        public bool Fits(string piece) => _column == 0 || _column + 1 + piece.Length <= width;

        public void Put(string piece)
        {
            if (_column == 0)
            {
                _text.Append(piece);
                _column = piece.Length;
            }
            else if (Fits(piece))
            {
                _text.Append(' ').Append(piece);
                _column += 1 + piece.Length;
            }
            else
            {
                _text.Append('\n').Append(_indent).Append(piece);
                _column = _indent.Length + piece.Length;
            }
        }

        // A piece kept whole when it fits on this line or the next, else word by word.
        public void PutWords(string piece)
        {
            if (Fits(piece) || _indent.Length + piece.Length <= width)
            {
                Put(piece);
                return;
            }

            foreach (var word in piece.Split(' '))
            {
                Put(word);
            }
        }

        public override string ToString() => _text.ToString();
    }

    private readonly AgentOptions _options = options ?? new AgentOptions();
    private readonly System.Collections.Concurrent.ConcurrentQueue<string> _steering = new();

    /// <summary>How the agent works.</summary>
    public AgentOptions Options => _options;

    /// <summary>Called with each piece of the model's replies as they stream.</summary>
    public Action<ChatDelta>? OnDelta { get; init; }

    /// <summary>Called after each tool call.</summary>
    public Action<ToolResult>? OnToolResult { get; init; }

    /// <summary>The steering notes given (<see cref="Steer"/>) and not yet read by the model.</summary>
    public int PendingNotes => _steering.Count;

    /// <summary>
    /// Gives the running agent a note from the user (from any thread): before its next request to the model, every note
    /// given since the last one is added to the conversation as a user message (<c>Note from the user: …</c>), so the
    /// model reads it before its next step and it stays in the conversation from then on. A note given while no run is
    /// going waits for the next run's first request.
    /// </summary>
    /// <exception cref="ArgumentException">The note is empty or white space.</exception>
    public void Steer(string note)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(note);
        _steering.Enqueue(note.Trim());
    }

    /// <summary>
    /// Runs the agent on <paramref name="prompt"/> with <paramref name="tools"/> as they are: the model replies, its tool
    /// calls run, until it answers without a call, uses its rounds (<see cref="AgentOptions.MaxRounds"/>) or its time
    /// (<see cref="AgentOptions.TimeLimit"/>), or fails. Calls a reply writes as text are read beside its template's
    /// (<see cref="AgentOptions.CallsInText"/>), and with no call outside its reasoning, the complete ones inside it
    /// (<see cref="AgentOptions.CallsInReasoning"/>); the same call twice in a reply runs once, a reply makes at most
    /// <see cref="AgentOptions.MaxCallsPerReply"/>, and a reply whose calls repeat a cycle of the replies before is not run
    /// (<see cref="AgentOptions.RepeatWindow"/>; the run ends with <see cref="CodingAgentEnd.Repeating"/> after
    /// <see cref="AgentOptions.RepeatNudges"/> in a row). A reply that looks like calls but has none that can be read gets a
    /// correction and the run goes on, at most <see cref="AgentOptions.Nudges"/> in a row (then it ends with
    /// <see cref="CodingAgentEnd.CallsNotRead"/>); one cut at its length limit (a share of the context,
    /// <see cref="AgentOptions.ReplyShare"/>) with no call gets <see cref="AgentOptions.CutNudges"/> turns to continue.
    /// </summary>
    public Task<CodingAgentRun> RunAsync(string prompt, CodingTools tools, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(tools);
        tools.ForgetReads();                                    // a new task reads a file before it edits it (CodingToolOptions.ReadBeforeEdit)
        return LoopAsync([new("system", _options.SystemPrompt ?? SystemPrompt(tools.Languages, OfferedNames(tools))), new("user", prompt)], tools, cancellationToken);
    }

    /// <summary>
    /// Continues the conversation of <paramref name="earlier"/> (a run of this agent or another, on the same workspace):
    /// its messages are kept as they are (the system prompt, the tasks, the replies and the tool results), and
    /// <paramref name="prompt"/> follows as the next user message; then the loop runs as <see cref="RunAsync"/>'s, with its
    /// own rounds and time. The returned run holds the whole conversation, so it can be continued again. An earlier run
    /// whose messages do not start with a system message gets this agent's system prompt first.
    /// </summary>
    public Task<CodingAgentRun> ContinueAsync(CodingAgentRun earlier, string prompt, CodingTools tools, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(earlier);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(tools);
        var messages = new List<ChatMessage>(earlier.Messages.Count + 2);
        if (earlier.Messages.Count == 0 || earlier.Messages[0].Role != "system")
        {
            messages.Add(new("system", _options.SystemPrompt ?? SystemPrompt(tools.Languages, OfferedNames(tools))));
        }

        messages.AddRange(earlier.Messages);
        messages.Add(new("user", prompt));
        return LoopAsync(messages, tools, cancellationToken);
    }

    private async Task<CodingAgentRun> LoopAsync(List<ChatMessage> messages, CodingTools tools, CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(_options.Nudges, nameof(AgentOptions.Nudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.FailedCallNudges, nameof(AgentOptions.FailedCallNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.NoToolNudges, nameof(AgentOptions.NoToolNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.NoChangeNudges, nameof(AgentOptions.NoChangeNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.LanguageNudges, nameof(AgentOptions.LanguageNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.RepeatWindow, nameof(AgentOptions.RepeatWindow));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.RepeatNudges, nameof(AgentOptions.RepeatNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.MaxCallsPerReply, nameof(AgentOptions.MaxCallsPerReply));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.CutNudges, nameof(AgentOptions.CutNudges));
        if (_options.ReplyShare is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(AgentOptions.ReplyShare), _options.ReplyShare, "A share of the context from 0 to 1.");
        }

        var unresolved = new FailedChanges(_options.ChangingTools);
        int failureNudges = 0, noToolNudges = 0, noChangeNudges = 0, languageNudges = 0, malformedNudges = 0;
        int reasoningCalls = 0, repeats = 0, repeatsInRow = 0, sameCalls = 0, overCap = 0, cutNudges = 0;
        bool changed = false;                                                 // a call of a changing tool succeeded
        string request = messages[^1].Content;                                // the user's request, for LanguageNudges
        var registry = Registry(tools, _options.ExtraTools);
        var definitions = ToolDefinitions(tools, _options.ExtraTools);
        var callContext = CallContext(_options.Template ?? (model as ChatGenerator)?.Template, definitions);
        // The changing tools the run offers: an answer after none of them succeeded changed nothing (NoChangeMade).
        var changing = _options.ChangingTools.Where(n => definitions.Any(d => d.Name == n)).ToList();
        var sampling = WithReplyLimit(_options.Sampling, model, _options.ReplyShare);
        int rounds = 0, calls = 0, errors = 0, generated = 0, nudges = 0, inRow = 0;
        var modelTime = TimeSpan.Zero;
        var toolTime = TimeSpan.Zero;
        var recent = new List<string>();                                      // the replies' calls as text (CodingToolTurn.Key), the latest last
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        limit.CancelAfter(_options.TimeLimit);
        CodingAgentRun Result(CodingAgentEnd end, string note) =>
            new(messages, definitions, _options.Think, end, note, rounds, calls, errors, generated, modelTime, toolTime, tools.Workspace)
            {
                Nudges = nudges, FailureNudges = failureNudges, NoToolNudges = noToolNudges, NoChangeNudges = noChangeNudges, LanguageNudges = languageNudges,
                ReasoningCalls = reasoningCalls, Repeats = repeats, SameCalls = sameCalls, CallsOverCap = overCap, CutNudges = cutNudges,
                NoChangeMade = changing.Count > 0 && !changed,
            };

        try
        {
            while (true)
            {
                if (rounds >= _options.MaxRounds)
                {
                    return Result(CodingAgentEnd.OutOfBudget, $"stopped after {rounds} rounds");
                }

                while (_steering.TryDequeue(out var note))
                {
                    messages.Add(new ChatMessage("user", "Note from the user: " + note));
                }

                var watch = Stopwatch.StartNew();
                ChatChunk? final = null;
                await foreach (var chunk in model.StreamAsync(new ChatRequest([.. messages], definitions, _options.Think, sampling), limit.Token).ConfigureAwait(false))
                {
                    if (!chunk.Delta.IsEmpty)
                    {
                        OnDelta?.Invoke(chunk.Delta);
                    }

                    if (chunk.Done)
                    {
                        final = chunk;
                    }
                }

                modelTime += watch.Elapsed;
                rounds++;
                var reply = final?.Message ?? throw new InvalidOperationException("The model ended without a final message.");
                generated += final.Stats?.GeneratedTokens ?? 0;
                // The calls: the template's, those written as text beside them, and only when there is none outside the
                // reasoning, the complete ones written inside it in the template's own format.
                if (_options.CallsInText)
                {
                    reply = ReadCallsInText(reply, callContext);
                }

                if (_options.CallsInReasoning && reply.ToolCalls is not { Count: > 0 } && ReadCallsInReasoning(reply, callContext) is { ToolCalls.Count: > 0 } reasoned)
                {
                    reasoningCalls += reasoned.ToolCalls!.Count;
                    reply = reasoned;
                }

                // A reply that makes more calls than a reply may keeps its first ones (the rest are told after the results).
                int made = reply.ToolCalls?.Count ?? 0;
                if (_options.MaxCallsPerReply > 0 && made > _options.MaxCallsPerReply)
                {
                    reply = reply with { ToolCalls = [.. reply.ToolCalls!.Take(_options.MaxCallsPerReply)] };
                    overCap += made - _options.MaxCallsPerReply;
                }

                messages.Add(reply);
                string? foreign = languageNudges < _options.LanguageNudges ? ReplyScripts.Foreign(reply.Content, request, callContext) : null;
                if (reply.ToolCalls is not { Count: > 0 })
                {
                    if (final.DoneReason == "length")
                    {
                        if (cutNudges >= _options.CutNudges)
                        {
                            return Result(CodingAgentEnd.OutOfBudget, cutNudges == 0
                                ? $"the reply was cut at its length limit ({LimitOf(sampling)})"
                                : $"the reply was cut at its length limit ({LimitOf(sampling)}) again, after {cutNudges} turn{(cutNudges == 1 ? "" : "s")} to continue");
                        }

                        messages.Add(new ChatMessage("user", CutReminder(sampling?.NumPredict ?? 0)));
                        cutNudges++;
                        continue;
                    }

                    if (Correction(reply, callContext) is not { } correction)
                    {
                        if (foreign is not null)
                        {
                            messages.Add(new ChatMessage("user", LanguageReminder(foreign)));
                            languageNudges++;
                            continue;
                        }

                        // Failed changes left: the calls that did not take effect, first (the most precise).
                        if (failureNudges < _options.FailedCallNudges && unresolved.Reminder() is { } reminder)
                        {
                            messages.Add(new ChatMessage("user", reminder));
                            failureNudges++;
                            continue;
                        }

                        // No change made though changing tools were offered: after calls (or code shown in the answer),
                        // whatever the answer says, it is reminded that no file changed (unless its failures were told).
                        bool anyCall = messages.Any(m => m.ToolCalls is { Count: > 0 });
                        if (noChangeNudges < _options.NoChangeNudges && failureNudges == 0 && !changed && changing.Count > 0
                            && (anyCall || reply.Content.Contains("```", StringComparison.Ordinal)))
                        {
                            messages.Add(new ChatMessage("user", NoChangeReminder(changing)));
                            noChangeNudges++;
                            continue;
                        }

                        if (noToolNudges < _options.NoToolNudges && noChangeNudges == 0 && nudges == 0 && !anyCall)   // no call in the conversation, no correction sent
                        {
                            messages.Add(new ChatMessage("user", NoToolReminder));
                            noToolNudges++;
                            continue;
                        }

                        return Result(CodingAgentEnd.Answered, "");
                    }

                    if (inRow >= _options.Nudges)
                    {
                        return Result(CodingAgentEnd.CallsNotRead, inRow == 0
                            ? "the model wrote tool calls that could not be read (no correction allowed); nothing from its last reply was run"
                            : $"the model wrote tool calls that could not be read, after {inRow} correction{(inRow == 1 ? "" : "s")}; nothing from its last reply was run");
                    }

                    messages.Add(new ChatMessage("user", correction));
                    nudges++;
                    inRow++;
                    continue;
                }

                inRow = 0;
                // A reply whose calls repeat a cycle of the replies before it (the same calls as the reply just before,
                // build then test then build then test) is not run; after the notes the run ends.
                string key = KeyOf(reply.ToolCalls);
                int period = RepeatPeriod(recent, key, _options.RepeatWindow);
                recent.Add(key);
                if (recent.Count > Math.Max(2, _options.RepeatWindow))
                {
                    recent.RemoveAt(0);
                }

                if (period > 0 && repeatsInRow >= _options.RepeatNudges)
                {
                    return Result(CodingAgentEnd.Repeating, $"the model kept repeating the same calls (a cycle of {period} repl{(period == 1 ? "y" : "ies")}) after "
                                                            + $"{repeatsInRow} note{(repeatsInRow == 1 ? "" : "s")}; nothing from its last reply was run");
                }

                repeats += period > 0 ? 1 : 0;
                repeatsInRow = period > 0 ? repeatsInRow + 1 : 0;

                watch.Restart();
                // Each call's result is told as that call ends (a later call may wait for an approval, or the turn be
                // cancelled part way), never only when the whole turn has run.
                tools.BeginReply();                                  // the results before this reply were given back (ReadBeforeEdit)
                var turn = await RunCallsAsync(registry, reply, period, limit.Token, OnToolResult).ConfigureAwait(false);
                var ran = turn.Results.Where((_, i) => !turn.NotRun.Contains(i)).ToList();
                unresolved.Add(ran);                                 // what was not run is no failure
                changed = changed || ran.Any(r => r.Succeeded && !r.Content.StartsWith("Error:", StringComparison.Ordinal)
                                                  && _options.ChangingTools.Contains(r.Call.Name, StringComparer.Ordinal));
                sameCalls += turn.SameCalls;
                calls += turn.Results.Count;
                errors += turn.Errors;
                messages.AddRange(turn.Messages);
                if (made > reply.ToolCalls.Count)
                {
                    messages.Add(new ChatMessage("user", $"Your last reply made {made} tool calls; only its first {reply.ToolCalls.Count} were run, since a reply makes at most "
                                                         + $"{_options.MaxCallsPerReply}. Make the others in your next reply if you still need them, a few at a time."));
                }

                // A call among the read ones that could not be read itself, then the reply's language: each told after the results.
                if (malformedNudges < _options.Nudges && MalformedCallCorrection(reply, callContext) is { } malformedCall)
                {
                    messages.Add(new ChatMessage("user", malformedCall));
                    malformedNudges++;
                    nudges++;
                }

                if (foreign is not null)
                {
                    messages.Add(new ChatMessage("user", LanguageReminder(foreign)));
                    languageNudges++;
                }

                toolTime += watch.Elapsed;
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return Result(CodingAgentEnd.OutOfBudget, $"stopped at the time limit ({_options.TimeLimit})");
        }
        catch (Exception ex) when (ex is HttpRequestException or InvalidOperationException or IOException)
        {
            return Result(CodingAgentEnd.Error, ex.Message);
        }
    }

    /// <summary>
    /// The turn given to a reply cut at its length limit with no call that could be read
    /// (<see cref="AgentOptions.CutNudges"/>; <paramref name="limit"/> its tokens, 0 when not known), in English as the
    /// agent's other messages.
    /// </summary>
    public static string CutReminder(int limit) =>
        $"Your last reply was cut at the length limit{(limit > 0 ? $" of {limit} tokens" : "")} before it ended, so nothing in it was run. "
        + "Continue in a shorter reply, or call a tool; split long content over several calls.";

    // The request's options with the reply's length limit: a share of the context window where none is set
    // (AgentOptions.ReplyShare), the window the options' within the model's own context when it is a ChatGenerator.
    private static GenerationOptions? WithReplyLimit(GenerationOptions? sampling, IChatModel model, double share)
    {
        if (share <= 0 || sampling is { NumPredict: > 0 })
        {
            return sampling;
        }

        var options = sampling ?? new GenerationOptions();
        int context = model is ChatGenerator generator ? Math.Min(options.NumCtx, generator.Generator.ContextLength) : options.NumCtx;
        return options with { NumPredict = Math.Max(1, (int)(context * share)) };
    }

    private static string LimitOf(GenerationOptions? sampling) => sampling is { NumPredict: > 0 } s ? $"{s.NumPredict} tokens" : "the context window";

    // A reply's calls as one text (CodingToolTurn.Key).
    private static string KeyOf(IReadOnlyList<ToolCall>? calls) => string.Join("\n", (calls ?? []).Select(c => c.Name + " " + c.Arguments.ToJsonString()));

    /// <summary>
    /// The period of the cycle <paramref name="key"/> (a reply's calls, <see cref="CodingToolTurn.Key"/>) closes over the
    /// replies before it (<paramref name="recent"/>, the latest last): the smallest p, at most half of
    /// <paramref name="window"/>, for which the last p replies' calls with this one repeat the p replies' before them call for
    /// call (p = 1: the same calls as the reply just before; p = 2: build, test, build, test). 0 when it closes none, or
    /// <paramref name="window"/> is below 2.
    /// </summary>
    public static int RepeatPeriod(IReadOnlyList<string> recent, string key, int window)
    {
        ArgumentNullException.ThrowIfNull(recent);
        ArgumentNullException.ThrowIfNull(key);
        for (int p = 1; 2 * p <= window && 2 * p <= recent.Count + 1; p++)
        {
            // The sequence is recent then key; its last p (ending with key) against the p before them.
            bool same = true;
            for (int i = 0; i < p && same; i++)
            {
                string late = i == p - 1 ? key : recent[recent.Count - p + 1 + i];
                string early = recent[recent.Count - 2 * p + 1 + i];
                same = late == early;
            }

            if (same)
            {
                return p;
            }
        }

        return 0;
    }

    /// <summary>
    /// Runs the tool calls of <paramref name="reply"/> through <paramref name="registry"/> as the agent's loop does: one
    /// after another, the same calls as the reply before (<paramref name="previousCalls"/>, the last turn's
    /// <see cref="CodingToolTurn.Key"/>) not run again but answered with a note to use that result (small models repeat a
    /// call instead of answering from it), a call the same as one earlier in the reply run once and answered as that one,
    /// a failure sent back as "Error: …". Any environment that steps a coding agent turn by turn uses this, so its
    /// conversations are the loop's.
    /// </summary>
    /// <remarks>
    /// <paramref name="onResult"/> is told each call's result as soon as that call ends, in call order (a registry that
    /// runs a reply's calls together, <see cref="ToolRegistry.Parallel"/>, tells them when all have ended), so a call that
    /// waits (an approval) or a turn cancelled part way (the time limit, a stop) never hides the calls already done.
    /// </remarks>
    public static Task<CodingToolTurn> RunToolCallsAsync(IToolRegistry registry, ChatMessage reply, string? previousCalls, CancellationToken cancellationToken = default,
        Action<ToolResult>? onResult = null)
    {
        ArgumentNullException.ThrowIfNull(registry);
        ArgumentNullException.ThrowIfNull(reply);
        return RunCallsAsync(registry, reply, KeyOf(reply.ToolCalls) == previousCalls ? 1 : 0, cancellationToken, onResult);
    }

    // The calls of a reply run (RunToolCallsAsync): none where they repeat a cycle of `period` replies (> 0), else each
    // distinct call once.
    private static async Task<CodingToolTurn> RunCallsAsync(IToolRegistry registry, ChatMessage reply, int period, CancellationToken cancellationToken, Action<ToolResult>? onResult)
    {
        var toolCalls = reply.ToolCalls ?? [];
        string key = KeyOf(toolCalls);
        var results = new ToolResult?[toolCalls.Count];
        var notRun = new List<int>();
        int same = 0;
        if (period > 0)
        {
            // Calls that repeat what came just before cannot give anything new (small models repeat a call, or a cycle of
            // them, instead of answering from the results): not run again, and the model is told so.
            string why = period == 1
                ? "Not run again: this is the same call as the one just before, and its result is above. Use that result to answer, or make a different call."
                : $"Not run again: your last {period} replies repeat the {period} before them call for call, so these calls cannot give anything new; their results are above. "
                  + "Use them to answer, or do something different.";
            for (int i = 0; i < toolCalls.Count; i++)
            {
                results[i] = new ToolResult(toolCalls[i], "", false, why, TimeSpan.Zero);
                notRun.Add(i);
            }
        }
        else
        {
            // The same call twice in one reply runs once; each later one is answered as the one above.
            var distinct = new List<int>(toolCalls.Count);
            var texts = toolCalls.Select(c => c.Name + " " + c.Arguments.ToJsonString()).ToArray();
            for (int i = 0; i < toolCalls.Count; i++)
            {
                int first = Array.IndexOf(texts, texts[i]);
                if (first < i)
                {
                    results[i] = new ToolResult(toolCalls[i], "", false, $"Not run: the same call as call {first + 1} above in this reply; its result is there.", TimeSpan.Zero);
                    notRun.Add(i);
                    same++;
                }
                else
                {
                    distinct.Add(i);
                }
            }

            if (onResult is null || registry is ToolRegistry { Parallel: true })
            {
                var ranTogether = await registry.InvokeAsync([.. distinct.Select(i => toolCalls[i])], cancellationToken).ConfigureAwait(false);
                for (int k = 0; k < distinct.Count; k++)
                {
                    results[distinct[k]] = ranTogether[k];
                }
            }
            else
            {
                // One call after another, as the registry runs a reply's calls, each told as it ends.
                foreach (int i in distinct)
                {
                    results[i] = await registry.InvokeAsync(toolCalls[i], cancellationToken).ConfigureAwait(false);
                    onResult(results[i]!);
                }

                onResult = null;                                      // told already, in call order
            }
        }

        if (onResult is not null)
        {
            foreach (var result in results)
            {
                onResult(result!);
            }
        }

        var messages = new ChatMessage[results.Length];
        int errors = 0;
        for (int i = 0; i < results.Length; i++)
        {
            var result = results[i]!;
            bool failed = !result.Succeeded || result.Content.StartsWith("Error:", StringComparison.Ordinal);
            errors += failed ? 1 : 0;
            messages[i] = result.Succeeded ? result.ToMessage() : new ChatMessage("tool", $"Error: {result.Error}", ToolName: result.Call.Name);
        }

        return new CodingToolTurn([.. results.Select(r => r!)], messages, errors, key) { NotRun = notRun, SameCalls = same };
    }

    /// <summary>
    /// What the agent reads calls written as text with (<see cref="ReadCallsInText"/>, <see cref="Correction"/>):
    /// <paramref name="template"/> (null when it is not known: the correction's example is then a generic one) and the
    /// request's <paramref name="tools"/>, whose names are the only ones a call may have. Made once per run.
    /// </summary>
    public static ToolCallContext CallContext(IChatTemplate? template, IReadOnlyList<ToolDefinition> tools)
    {
        ArgumentNullException.ThrowIfNull(tools);
        return new ToolCallContext(template ?? UnknownTemplate.Instance, tools, tools.Select(t => t.Name).ToArray());   // walked in order, ordinal
    }

    /// <summary>
    /// <paramref name="reply"/> with the calls its text holds (<see cref="ToolCallText.CallsInText"/>: fenced or bare JSON
    /// naming an offered tool) besides those its template's parser found, after them (a call already among them is not
    /// taken twice); the reply itself when its text holds none. Its text is kept as the model wrote it. Used after each
    /// turn by the agent's loop and by any loop that steps it (the CLI's agent); a call in the text that cannot be read is
    /// told after the results (<see cref="MalformedCallCorrection"/>).
    /// </summary>
    public static ChatMessage ReadCallsInText(ChatMessage reply, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(reply);
        ArgumentNullException.ThrowIfNull(context);
        if (ToolCallText.CallsInText(reply.Content, context) is not { Count: > 0 } written)
        {
            return reply;
        }

        if (reply.ToolCalls is not { Count: > 0 } calls)
        {
            return reply with { ToolCalls = written };
        }

        var all = new List<ToolCall>(calls);
        foreach (var call in written)
        {
            if (!all.Any(c => c.Name == call.Name && c.Arguments.ToJsonString() == call.Arguments.ToJsonString()))
            {
                all.Add(call);
            }
        }

        return all.Count == calls.Count ? reply : reply with { ToolCalls = all };
    }

    /// <summary>
    /// <paramref name="reply"/> with the complete calls its reasoning holds in its template's own call format (read by the
    /// template's call parser, <see cref="IToolCallFormat.Create"/>: only calls naming an offered tool) when it has no call
    /// outside its reasoning (a model that writes its call before it closes its reasoning, and nothing after); the reply
    /// itself otherwise, or when the format's calls have no markers to tell them from the reasoning's own text (a bare JSON
    /// answer). Its reasoning and text are kept as the model wrote them.
    /// </summary>
    public static ChatMessage ReadCallsInReasoning(ChatMessage reply, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(reply);
        ArgumentNullException.ThrowIfNull(context);
        if (reply.ToolCalls is { Count: > 0 } || string.IsNullOrEmpty(reply.Thinking)
            || ToolCallFormatNameOf(context) == ToolCallFormats.Json && context.Template.ToolCalls.Open.Length == 0)
        {
            return reply;
        }

        var parser = context.Template.ToolCallsFormat.Create(context);
        var calls = new List<ToolCall>(parser.Feed(reply.Thinking).ToolCalls);
        calls.AddRange(parser.Finish().ToolCalls);
        calls.RemoveAll(c => !context.Allows(c.Name));
        return calls.Count > 0 ? reply with { ToolCalls = calls } : reply;
    }

    /// <summary>
    /// The correction to send after <paramref name="reply"/> when it has no call but its text looks like calls
    /// (<see cref="ToolCallText.LooksLikeCall"/>): that nothing in it was run, how the template writes a call with an
    /// example (in its markers for the "json" format, the bare JSON for a template whose answer is the call, else a
    /// generic line), the offered tools, and how to say the task is done. Null when the reply has calls or looks like
    /// none.
    /// </summary>
    public static string? Correction(ChatMessage reply, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(reply);
        ArgumentNullException.ThrowIfNull(context);
        if (reply.ToolCalls is { Count: > 0 } || !ToolCallText.LooksLikeCall(reply.Content, context))
        {
            return null;
        }

        var tools = context.Tools;
        var example = tools.FirstOrDefault(t => t.Name == "write_file") ?? tools.FirstOrDefault();
        string call = new JsonObject
        {
            ["name"] = example?.Name ?? "tool_name",
            [context.Template.ToolCalls.ArgumentsKey] = ExampleArguments(example),
        }.ToJsonString();
        var format = context.Template.ToolCalls;
        string how = context.Template is UnknownTemplate || ToolCallFormatNameOf(context) != ToolCallFormats.Json
            ? "To call a tool, write the call in your chat template's own tool-call format, as you were trained to, never inside a markdown code block. "
              + "As JSON, a call reads:\n" + call
            : format.Open.Length == 0
                ? "To call a tool, write the call itself as your whole reply, with nothing before or after it and not in a code block:\n"
                  + (format.List ? "[" + call + "]" : call)
                : $"To call a tool, write the call itself between {format.Open} and {format.Close}, not in a code block and not as a description, one block per call:\n"
                  + format.Open + "\n" + (format.List ? "[" + call + "]" : call) + "\n" + format.Close;
        string why = ToolCallText.MalformedCall(reply.Content, context) is { } malformed ? char.ToUpperInvariant(malformed.Describe()[0]) + malformed.Describe()[1..] + ". " : "";
        return "Your last reply has no tool call that could be read, so nothing in it was run and no file was changed. " + why + how
               + "\nThe tools: " + string.Join(", ", tools.Select(t => t.Name)) + ".\nIf the task is done, answer in words, without any JSON or tool call.";
    }

    // The example call's arguments: the tool's required parameters (all of them when it lists none), each "...".
    private static JsonObject ExampleArguments(ToolDefinition? tool)
    {
        var arguments = new JsonObject();
        if (tool?.Parameters is not JsonObject schema || schema["properties"] is not JsonObject properties)
        {
            return arguments;
        }

        var required = schema["required"] as JsonArray;
        foreach (var (name, _) in properties)
        {
            if (required is null || required.Count == 0 || required.Any(n => n?.ToString() == name))
            {
                arguments[name] = "...";
            }
        }

        return arguments;
    }

    // The name of the format the context's template writes its calls in (IChatTemplate.ToolCallsFormat).
    private static string ToolCallFormatNameOf(ToolCallContext context) => context.Template.ToolCallsFormat.Name;

    // A template that is not known: calls are read with the common "arguments" key, and the correction's example is generic.
    private sealed class UnknownTemplate : ChatTemplate
    {
        public static readonly UnknownTemplate Instance = new();

        public override IReadOnlyList<string> StopSequences => [];

        public override void Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, StringBuilder prompt) =>
            throw new NotSupportedException("The agent's template is not known; it renders nothing.");
    }

    // The coding tools offered, by name (the prompt names what they can do).
    private static IReadOnlyCollection<string> OfferedNames(CodingTools tools) => [.. tools.All.Select(t => t.Definition.Name)];

    private static IReadOnlyList<ToolDefinition> ToolDefinitions(CodingTools tools, IReadOnlyList<ITool> extra) =>
        [.. tools.All.Select(t => t.Definition), .. extra.Select(t => t.Definition)];

    // The coding tools, then the extra ones; a name given twice is refused by the builder, naming the tool.
    private static IToolRegistry Registry(CodingTools tools, IReadOnlyList<ITool> extra)
    {
        if (extra.Count == 0)
        {
            return tools.Registry();
        }

        var builder = ToolRegistry.Create().Add(tools.All);
        foreach (var tool in extra)
        {
            ArgumentNullException.ThrowIfNull(tool, nameof(AgentOptions.ExtraTools));
            if (tools.All.Any(t => t.Definition.Name == tool.Definition.Name))
            {
                throw new ArgumentException($"The extra tool '{tool.Definition.Name}' has the name of a coding tool; give it another name.", nameof(AgentOptions.ExtraTools));
            }

            builder.Add(tool);
        }

        return builder.Build();
    }
}

// The failed calls of changing tools (AgentOptions.ChangingTools) a run has made, by tool and path, that no later
// successful call of a changing tool on that path has made good (AgentOptions.FailedCallNudges). Insertion order kept.
internal sealed class FailedChanges(IReadOnlyList<string> changingTools)
{
    // Characters of a failure's message the reminder quotes (its first line).
    private const int MaxMessage = 200;

    private readonly List<(string Tool, string Path, string Message)> _failed = [];

    public void Add(IReadOnlyList<ToolResult> results)
    {
        foreach (var result in results)
        {
            if (!changingTools.Contains(result.Call.Name, StringComparer.Ordinal)
                || result.Call.Arguments["path"] is not JsonValue value || !value.TryGetValue<string>(out var raw) || raw.Length == 0)
            {
                continue;
            }

            string path = Normal(raw);
            bool failed = !result.Succeeded || result.Content.StartsWith("Error:", StringComparison.Ordinal);
            if (!failed)
            {
                _failed.RemoveAll(f => f.Path == path);
                continue;
            }

            string message = (result.Error ?? result.Content).Trim();
            int line = message.IndexOf('\n', StringComparison.Ordinal);
            message = line >= 0 ? message[..line] : message;
            message = message.Length > MaxMessage ? message[..MaxMessage] + " …" : message;
            _failed.RemoveAll(f => f.Tool == result.Call.Name && f.Path == path);
            _failed.Add((result.Call.Name, path, message));
        }
    }

    // The reminder for the failures left, which it clears; null when none is left.
    public string? Reminder()
    {
        if (_failed.Count == 0)
        {
            return null;
        }

        var text = new StringBuilder("These calls failed and did not take effect:\n");
        foreach (var (tool, path, message) in _failed)
        {
            text.Append("- ").Append(tool).Append(' ').Append(path).Append(": ").Append(message).Append('\n');
        }

        text.Append("Fix them, or say plainly what was not done.");
        _failed.Clear();
        return text.ToString();
    }

    private static string Normal(string path)
    {
        string p = path.Replace('\\', '/');
        while (p.StartsWith("./", StringComparison.Ordinal))
        {
            p = p[2..];
        }

        return p;
    }
}
