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
    /// The system prompt; null (the default) for <see cref="CodingAgent.SystemPrompt(IReadOnlyList{ICodingLanguage}, IReadOnlyCollection{string})"/>
    /// of the tools' coding languages (<see cref="CodingTools.Languages"/>, chosen by <see cref="CodingToolOptions.Languages"/>
    /// in <see cref="Tools"/>) and of the tools the run offers, so it speaks only of those.
    /// </summary>
    public string? SystemPrompt { get; init; }

    /// <summary>Reasoning mode for every request.</summary>
    public bool? Think { get; init; }

    /// <summary>
    /// Sampling and length options for every request. Its <see cref="GenerationOptions.NumCtx"/> is the context window the
    /// whole conversation must fit in (2048 tokens unless set, little for an agent: give it the model's own or what the
    /// device has room for); its <see cref="GenerationOptions.NumPredict"/>, when set, is the longest reply (else <see cref="ReplyTokens"/>).
    /// </summary>
    public GenerationOptions? Sampling { get; init; }

    /// <summary>
    /// The most tokens one reply may have, so a reply that never ends cannot fill the context window: 0 (the default) for
    /// <see cref="Sampling"/>'s own <see cref="GenerationOptions.NumPredict"/> when it is set, else half the context window
    /// (<see cref="GenerationOptions.NumCtx"/>, at most a <see cref="ChatGenerator"/>'s own; no limit for another model whose
    /// window <see cref="Sampling"/> does not set); a number for that many; -1 for no limit but the window. A reply cut
    /// there is told to the model (<see cref="CutNudges"/>).
    /// </summary>
    public int ReplyTokens { get; init; }

    /// <summary>
    /// Reminders in a row the agent sends when a reply without a call was cut at its length limit (or ended because it
    /// repeated itself, <see cref="GenerationOptions.RepeatStop"/>): the model is told so and to write briefly, and the run
    /// goes on. One more such reply ends the run with <see cref="CodingAgentEnd.OutOfBudget"/>
    /// (<see cref="CodingAgentLimit.ReplyLength"/>); a reply with calls starts the count again. 1 by default; 0 sends none
    /// (the first cut reply ends the run).
    /// </summary>
    public int CutNudges { get; init; } = 1;

    /// <summary>
    /// Characters of a cut reply's text (and of its reasoning) kept in the conversation, from its start: what a reply that
    /// went on to its limit wrote would else be read again before every reply after it. 2000 by default; 0 keeps none.
    /// </summary>
    public int CutReplyCharacters { get; init; } = 2000;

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
    /// Makes the registry a run's calls go through, from the tools offered (the coding tools, then <see cref="ExtraTools"/>):
    /// for an app that asks before some calls, allows only some arguments, sets a time limit or records them
    /// (<see cref="ToolRegistry.Create"/> and its builder's rules, or a registry of its own). The model is offered the
    /// registry's <see cref="IToolRegistry.Definitions"/>. Null (the default) for a registry of those tools without rules.
    /// </summary>
    public Func<IReadOnlyList<ITool>, IToolRegistry>? Registry { get; init; }

    /// <summary>
    /// Whether tool calls a reply writes as text instead of in its template's format (markdown fences, JSON in the
    /// prose) are read after the turn and run (<see cref="ToolCallText.CallsInText"/>: only values naming an offered tool):
    /// true by default; false reads calls only as the template writes them (a reply of calls as text then gets a
    /// correction, <see cref="Nudges"/>).
    /// </summary>
    public bool CallsInText { get; init; } = true;

    /// <summary>
    /// Whether the calls a reply's reasoning ends with are run when the reply holds nothing else (no answer and no call
    /// after the reasoning: the model called the tool before it closed its reasoning): true by default. A call elsewhere in
    /// the reasoning, or any with false, is not run: when the reply has no other call, the model is told so
    /// (<see cref="Nudges"/>).
    /// </summary>
    public bool CallsInThinking { get; init; } = true;

    /// <summary>
    /// Whether a call the model has just made is not run again: the same call (name and arguments) earlier in the reply,
    /// with no call in between that may change its result (any tool but the coding tools that read), which is left out of
    /// the conversation too; and the calls of a reply that makes the same ones as the reply before it, which are answered
    /// with a note. True by default; false runs every call. <see cref="CodingAgentRun.RepeatedCalls"/> counts them.
    /// </summary>
    public bool SkipRepeatedCalls { get; init; } = true;

    /// <summary>
    /// The rounds in a row that bring nothing new (every call was made before, with the same result: build, test, build,
    /// test…) after which the model is told that it goes round in circles, and after as many more, the run ends with
    /// <see cref="CodingAgentEnd.Repeating"/>: 3 by default; 0 never. A round with a new call, another result or a new change
    /// starts the count again, and so does a note of the user (<see cref="CodingAgent.Steer"/>); results are compared
    /// without their digits, since a build's time differs run after run.
    /// </summary>
    public int RepeatedRounds { get; init; } = 3;

    /// <summary>
    /// Reminders in a row the agent sends to a model that goes round in circles before it ends the run
    /// (<see cref="RepeatedRounds"/>): 1 by default; 0 sends none (the run ends at once).
    /// </summary>
    public int RepeatNudges { get; init; } = 1;

    /// <summary>
    /// Corrections in a row the agent sends when a reply has no call it could read but looks like calls
    /// (<see cref="ToolCallText.LooksLikeCall"/>: a JSON fence, <c>"name"</c> with an offered tool's name): the model is
    /// told how its template writes a call, with an example (<see cref="CodingAgent.Correction"/>), and the run goes on.
    /// One more such reply ends the run with <see cref="CodingAgentEnd.CallsNotRead"/>; a reply whose calls are read
    /// starts the count again. A call the model wrote beside the ones that were run (as text, or with JSON that does not
    /// parse) or inside its reasoning is told after the results, as many times in a run at most. 2 by default; 0 sends none
    /// (the run ends on the first such reply).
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
    /// Reminders the agent sends, per run, when the model's final answer holds fenced code blocks while no call of a
    /// changing tool (<see cref="ChangingTools"/>) has succeeded in the run: the code was shown, not written to a file, so
    /// it is told that no file was changed and to make the changes with those tools, or to say plainly that none is needed
    /// (<see cref="CodingAgent.NoChangeReminder"/>), and the run goes on. Sent before <see cref="NoToolNudges"/>' reminder,
    /// which then is not sent too; never sent when no changing tool is offered. 1 by default; 0 sends none.
    /// </summary>
    public int NoChangeNudges { get; init; } = 1;

    /// <summary>
    /// Whether the task needs a file changed (a repair, a new feature: the app knows, the agent does not): true reminds the
    /// model of it when it answers while no file has changed, whatever its answer shows (<see cref="NoChangeNudges"/>), and
    /// an answer that still changed nothing ends the run with <see cref="CodingAgentEnd.Unchanged"/>. False by default: an
    /// answer ends the run with <see cref="CodingAgentEnd.Answered"/>, and <see cref="CodingAgentRun.ChangedFiles"/> tells
    /// what it changed. Needs a changing tool among the offered ones (<see cref="ArgumentException"/>).
    /// </summary>
    public bool ChangesExpected { get; init; }

    /// <summary>
    /// Reminders the agent sends, per run, when a reply is empty (no answer and no call, only reasoning at most): the
    /// model is told to go on or to answer, and the run goes on. The next empty reply ends the run with
    /// <see cref="CodingAgentEnd.NoAnswer"/>. 1 by default; 0 sends none.
    /// </summary>
    public int EmptyNudges { get; init; } = 1;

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
}

/// <summary>How the agent's loop ended (<see cref="CodingAgentRun.End"/>).</summary>
public enum CodingAgentEnd
{
    /// <summary>The model answered without a tool call: it says it is done.</summary>
    Answered,

    /// <summary>The agent used all its rounds or time, or its replies were cut at the length limit (<see cref="CodingAgentRun.Limit"/> says which).</summary>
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
    /// The model went round in circles: its last replies only made calls it had made before and got the same results,
    /// also after it was told (<see cref="AgentOptions.RepeatedRounds"/>).
    /// </summary>
    Repeating,

    /// <summary>The model's last reply was empty (no answer and no call), also after it was told (<see cref="AgentOptions.EmptyNudges"/>).</summary>
    NoAnswer,

    /// <summary>The model answered, but no file was changed in a run whose task needs a change (<see cref="AgentOptions.ChangesExpected"/>).</summary>
    Unchanged,
}

/// <summary>Which limit ended a run with <see cref="CodingAgentEnd.OutOfBudget"/> (<see cref="CodingAgentRun.Limit"/>).</summary>
public enum CodingAgentLimit
{
    /// <summary>None: the run ended otherwise.</summary>
    None,

    /// <summary>The replies allowed (<see cref="AgentOptions.MaxRounds"/>).</summary>
    Rounds,

    /// <summary>The time allowed (<see cref="AgentOptions.TimeLimit"/>).</summary>
    Time,

    /// <summary>The length of a reply (<see cref="AgentOptions.ReplyTokens"/>, <see cref="AgentOptions.CutNudges"/>).</summary>
    ReplyLength,
}

/// <summary>A change the model asked for that did not happen and that no later change of the same file made good (<see cref="CodingAgentRun.FailedChanges"/>).</summary>
/// <param name="Tool">The changing tool called ("edit_file").</param>
/// <param name="Path">The file it was to change, as the model named it.</param>
/// <param name="Error">Why it failed (the first line of what the model was told).</param>
public sealed record FailedChange(string Tool, string Path, string Error);

/// <summary>One run of the agent's loop on a prompt: the conversation and its figures (no task, no verification).</summary>
/// <param name="Messages">
/// System, user, assistant and tool messages, as the model was sent them: without the calls left out of a reply
/// (<see cref="RepeatedCalls"/>), and with a cut reply's text shortened (<see cref="AgentOptions.CutReplyCharacters"/>).
/// </param>
/// <param name="Tools">The tools the model was offered.</param>
/// <param name="Think">The reasoning mode used.</param>
/// <param name="End">How the loop ended.</param>
/// <param name="Note">Why it stopped, when it did not answer (the budget, the error); empty when it answered.</param>
/// <param name="Rounds">Model replies.</param>
/// <param name="ToolCalls">Tool calls made (without the ones left out of a reply that repeated them, <see cref="RepeatedCalls"/>).</param>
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

    /// <summary>Reminders sent because the model went round in circles (<see cref="AgentOptions.RepeatNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int RepeatNudges { get; init; }

    /// <summary>Reminders sent because a reply was cut at its length limit (<see cref="AgentOptions.CutNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int CutNudges { get; init; }

    /// <summary>Reminders sent because a reply was empty (<see cref="AgentOptions.EmptyNudges"/>); each is a user message in <see cref="Messages"/>.</summary>
    public int EmptyNudges { get; init; }

    /// <summary>Which limit ended the run; <see cref="CodingAgentLimit.None"/> unless <see cref="End"/> is <see cref="CodingAgentEnd.OutOfBudget"/>.</summary>
    public CodingAgentLimit Limit { get; init; }

    /// <summary>
    /// The files whose text the run left different from what it was when it began, relative to the workspace, in the order
    /// they were first written: by write_file and edit_file, and by the app's own changing tools
    /// (<see cref="AgentOptions.ChangingTools"/>: the <c>path</c> of a call that succeeded). A file written back as it was
    /// is not one; what a command changed is not known here. Empty for an answer that claims changes nobody made.
    /// </summary>
    public IReadOnlyList<string> ChangedFiles { get; init; } = [];

    /// <summary>The changes that failed and that no later change of the same file made good, in the order they were last tried.</summary>
    public IReadOnlyList<FailedChange> FailedChanges { get; init; } = [];

    /// <summary>
    /// Calls not run because they had just been made (<see cref="AgentOptions.SkipRepeatedCalls"/>): the ones left out of a
    /// reply that repeated them, and those of a reply that made the same calls as the one before it (these are in
    /// <see cref="ToolCalls"/> and <see cref="ToolErrors"/> too: the model was told).
    /// </summary>
    public int RepeatedCalls { get; init; }

    /// <summary>
    /// Calls the model wrote that were not run although others of the reply, or its answer, were taken: as text beside a
    /// call in its template's format, as JSON that does not parse, or inside its reasoning. The model is told of them
    /// (<see cref="AgentOptions.Nudges"/>).
    /// </summary>
    public int SkippedCalls { get; init; }

    /// <summary>Calls run from the end of a reply's reasoning (<see cref="AgentOptions.CallsInThinking"/>); they are in <see cref="ToolCalls"/> too.</summary>
    public int ThinkingCalls { get; init; }

    /// <summary>Replies without a call that were cut at their length limit, or ended because they repeated themselves.</summary>
    public int CutReplies { get; init; }

    /// <summary>
    /// Replies for which the conversation did not fit the context window (when the model reports it): the start of it, with
    /// the instructions and the task, was not read, or was dropped while the reply was written. Give a larger window
    /// (<see cref="GenerationOptions.NumCtx"/>) or a smaller task.
    /// </summary>
    public int ContextOverflows { get; init; }

    /// <summary>Time the model spent writing its replies, without reading the prompts (when it reports it); part of <see cref="ModelTime"/>.</summary>
    public TimeSpan GenerationTime { get; init; }

    /// <summary>The run as one JSON line: the conversation in the chat format with the figures as extra fields.</summary>
    public JsonObject ToJson()
    {
        var json = ChatJson.Transcript(Messages, Tools, Think);
        AddFigures(json);
        return json;
    }

    /// <summary>
    /// Adds how the run ended and its figures (rounds, tool calls and errors, tokens, seconds, files changed) to
    /// <paramref name="json"/>, after what it holds; what did not happen in the run (a reminder, a repeated call) is left out.
    /// </summary>
    public void AddFigures(JsonObject json)
    {
        ArgumentNullException.ThrowIfNull(json);
        json["end"] = End.ToString();
        if (Limit != CodingAgentLimit.None)
        {
            json["limit"] = Limit.ToString();
        }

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

        if (RepeatNudges > 0)
        {
            json["repeat_nudges"] = RepeatNudges;
        }

        if (CutNudges > 0)
        {
            json["cut_nudges"] = CutNudges;
        }

        if (EmptyNudges > 0)
        {
            json["empty_nudges"] = EmptyNudges;
        }

        json["changed_files"] = new JsonArray([.. ChangedFiles.Select(f => (JsonNode)f)]);
        if (FailedChanges.Count > 0)
        {
            json["failed_changes"] = new JsonArray([.. FailedChanges.Select(f => (JsonNode)new JsonObject { ["tool"] = f.Tool, ["path"] = f.Path, ["error"] = f.Error })]);
        }

        if (RepeatedCalls > 0)
        {
            json["repeated_calls"] = RepeatedCalls;
        }

        if (SkippedCalls > 0)
        {
            json["skipped_calls"] = SkippedCalls;
        }

        if (ThinkingCalls > 0)
        {
            json["thinking_calls"] = ThinkingCalls;
        }

        if (CutReplies > 0)
        {
            json["cut_replies"] = CutReplies;
        }

        if (ContextOverflows > 0)
        {
            json["context_overflows"] = ContextOverflows;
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
    /// <summary>The calls not run because they had just been made, each answered with a note that says so (they are among <see cref="Errors"/>).</summary>
    public int Repeated { get; init; }
}

/// <summary>
/// A coding agent: a chat model with <see cref="CodingTools"/> in a workspace, looping on a prompt until it answers
/// without a tool call (<see cref="RunAsync"/>). The coding tasks (a project, setup, hidden tests, verification) are the
/// coding plug-in's (Idrak.Reinforcement.Plugins), which runs this loop to evaluate a model on a task suite.
/// </summary>
public sealed class CodingAgent(IChatModel model, AgentOptions? options = null)
{
    // The prompt's language-free parts; the line on checking the work lists each language's way (PromptLines).
    private const string PromptHead = "You are a coding agent working in a software project on the user's machine. You have tools to list, read and\n"
                                      + "search the project's files, edit and write files, and run commands such as builds and tests.\n\n"
                                      + "How to work:\n"
                                      + "- Understand before changing: find the relevant files (list_files, search) and read them before editing.\n"
                                      + "- Read a file with read_file before you edit it; never guess its text (edit_file refuses a file not read).\n"
                                      + "- Make focused changes with edit_file; copy old_text exactly as the file has it (read_file shows line numbers\n"
                                      + "  before a \"| \" separator: they are not part of the file). Create new files with write_file.\n"
                                      + "- Follow the project's conventions: its naming, formatting, file layout, frameworks and library versions.\n"
                                      + "- Write every reply in the language of the user's request.\n";

    private const string PromptTail = "\n- Do not weaken or delete tests to make them pass, unless the user asks for it.\n"
                                      + "- Do only what was asked; mention anything else worth doing instead of doing it.\n"
                                      + "- When the task is done, answer without a tool call: say briefly what you changed and how you checked it.";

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
    /// The instructions the agent gets by default with every registered coding language (<see cref="CodingLanguages.All"/>):
    /// <see cref="SystemPrompt(IReadOnlyList{ICodingLanguage})"/> of <see cref="CodingLanguages.Registered"/>.
    /// </summary>
    public static string DefaultSystemPrompt => SystemPrompt(CodingLanguages.Registered);

    /// <summary>
    /// The instructions the agent gets by default with <paramref name="languages"/>: how to work, and in the line on checking
    /// the work each language's way to build and test (<see cref="ICodingLanguage.PromptLines"/>, in order); with none, a
    /// prompt that names no build or test command. Lines end with '\n' on every platform.
    /// </summary>
    public static string SystemPrompt(IReadOnlyList<ICodingLanguage> languages) => SystemPrompt(languages, CodingToolOptions.ToolNames);

    /// <summary>
    /// The instructions the agent gets by default with <paramref name="languages"/> when it is offered
    /// <paramref name="tools"/> (names; the coding tools' decide what the text says, <see cref="CodingToolOptions.ToolNames"/>):
    /// <see cref="SystemPrompt(IReadOnlyList{ICodingLanguage})"/> with all of them; with fewer, only what can be done with
    /// those: without run_command nothing asks for a build or a test, without edit_file and write_file nothing asks for a
    /// change.
    /// </summary>
    public static string SystemPrompt(IReadOnlyList<ICodingLanguage> languages, IReadOnlyCollection<string> tools)
    {
        ArgumentNullException.ThrowIfNull(languages);
        ArgumentNullException.ThrowIfNull(tools);
        if (AgentTexts.Complete(tools))
        {
            return PromptHead + CheckLine(languages, "- Check your work: build and run the tests after changing code", "Read the errors, fix them and run the checks again until they pass.") + PromptTail;
        }

        string check = !tools.Contains(CodingToolOptions.RunCommand) ? AgentTexts.PromptCheck(tools)
            : (tools.Contains(CodingToolOptions.EditFile) || tools.Contains(CodingToolOptions.WriteFile)
                ? CheckLine(languages, "- Check your work: build and run the tests after changing code", "Read the errors, fix them and run the checks again until they pass.")
                : CheckLine(languages, "- Check what you say with a build or the tests when they can show it", "")) + "\n";
        return AgentTexts.PromptHead(tools) + check + AgentTexts.PromptTail(tools);
    }

    // The bullet on checking the work: `start`, each language's ways in brackets, then `end`.
    private static string CheckLine(IReadOnlyList<ICodingLanguage> languages, string start, string end)
    {
        var ways = CodingLanguages.Merge([.. languages.Select(l => l.PromptLines)]);
        var line = new PromptLine(PromptWidth);
        foreach (var word in (ways.Count == 0 ? start + "." : start).Split(' '))
        {
            line.Put(word);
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

        foreach (var word in end.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            line.Put(word);
        }

        return line.ToString();
    }

    // A bullet line cut at a width: a piece goes on the line when it fits, else it starts the next one (two spaces in).
    private sealed class PromptLine(int width)
    {
        private const string Indent = "  ";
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
                _text.Append('\n').Append(Indent).Append(piece);
                _column = Indent.Length + piece.Length;
            }
        }

        // A piece kept whole when it fits on this line or the next, else word by word.
        public void PutWords(string piece)
        {
            if (Fits(piece) || Indent.Length + piece.Length <= width)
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

    /// <summary>
    /// Called with each reply of the model once it is complete, as it is added to the conversation and before its calls run:
    /// its text, its reasoning and the calls that will run.
    /// </summary>
    public Action<ChatMessage>? OnReply { get; init; }

    /// <summary>Called before each tool call (before the registry's own checks: an approval is asked after it).</summary>
    public Action<ToolCall>? OnToolCall { get; init; }

    /// <summary>Called after each tool call.</summary>
    public Action<ToolResult>? OnToolResult { get; init; }

    /// <summary>
    /// Called with each user message the agent adds to the conversation itself: its corrections and reminders, and the
    /// user's notes (<see cref="Steer"/>) as the model is given them.
    /// </summary>
    public Action<ChatMessage>? OnMessage { get; init; }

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
    /// calls run (a call repeated right after itself is not run again), until it answers without a call, uses its rounds
    /// (<see cref="AgentOptions.MaxRounds"/>) or its time (<see cref="AgentOptions.TimeLimit"/>), goes round in circles
    /// (<see cref="AgentOptions.RepeatedRounds"/>), or fails; <see cref="CodingAgentRun.End"/> says which. Calls a reply
    /// writes as text are read after the turn (<see cref="AgentOptions.CallsInText"/>); a reply that looks like calls but
    /// has none that can be read gets a correction and the run goes on, at most <see cref="AgentOptions.Nudges"/> in a row
    /// (then it ends with <see cref="CodingAgentEnd.CallsNotRead"/>).
    /// </summary>
    public Task<CodingAgentRun> RunAsync(string prompt, CodingTools tools, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(tools);
        tools.ForgetReads();                                    // a new task reads a file before it edits it (CodingToolOptions.ReadBeforeEdit)
        return LoopAsync([new("user", prompt)], tools, cancellationToken);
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
        return LoopAsync([.. earlier.Messages, new("user", prompt)], tools, cancellationToken);
    }

    private async Task<CodingAgentRun> LoopAsync(List<ChatMessage> messages, CodingTools tools, CancellationToken cancellationToken)
    {
        CheckOptions();
        var registry = Registry(tools);
        var definitions = registry.Definitions;
        var offered = definitions.Select(t => t.Name).ToHashSet(StringComparer.Ordinal);
        IReadOnlyList<string> changing = [.. _options.ChangingTools.Where(offered.Contains)];         // the reminders name only these
        if (_options.ChangesExpected && changing.Count == 0)
        {
            throw new ArgumentException($"AgentOptions.{nameof(AgentOptions.ChangesExpected)} needs a tool that changes files: none of {string.Join(", ", _options.ChangingTools)} is offered "
                                        + $"(CodingToolOptions.{nameof(CodingToolOptions.Offered)}, {nameof(CodingToolOptions.ReadOnly)}).", nameof(AgentOptions.ChangesExpected));
        }

        string request = messages[^1].Content;                                // the user's request, for LanguageNudges
        if (messages[0].Role != "system")
        {
            messages.Insert(0, new ChatMessage("system", _options.SystemPrompt ?? SystemPrompt(tools.Languages, offered)));
        }

        tools.BeginRun();                                                     // the changed files are this run's
        var ownTools = tools.All.Select(t => t.Definition.Name).ToHashSet(StringComparer.Ordinal);
        var changedByOthers = new List<string>();                             // paths changed by the app's own changing tools
        bool changedByOther = false;                                          // one succeeded, with a path or without
        bool Changed() => changedByOther || tools.ChangedFiles.Count > 0;
        var unresolved = new FailedChanges(_options.ChangingTools);
        var circles = new RoundsWithoutNews(_options.ChangingTools);
        var callContext = CallContext(_options.Template ?? (model as ChatGenerator)?.Template, definitions);
        int? window = Window();
        var sampling = ReplySampling(window);
        int rounds = 0, calls = 0, errors = 0, generated = 0;
        int nudges = 0, inRow = 0, besideNudges = 0, failureNudges = 0, noToolNudges = 0, noChangeNudges = 0, languageNudges = 0, repeatNudges = 0, cutNudges = 0, cutsInRow = 0, emptyNudges = 0;
        int repeatedCalls = 0, skippedCalls = 0, thinkingCalls = 0, cutReplies = 0, overflows = 0;
        bool reasoningTold = false;                                           // an answer beside a call in its reasoning is asked about once
        var modelTime = TimeSpan.Zero;
        var generationTime = TimeSpan.Zero;
        var toolTime = TimeSpan.Zero;
        string? previousCalls = null;
        using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        limit.CancelAfter(_options.TimeLimit);
        CodingAgentRun Result(CodingAgentEnd end, string note, CodingAgentLimit ended = CodingAgentLimit.None) =>
            new(messages, definitions, _options.Think, end, note, rounds, calls, errors, generated, modelTime, toolTime, tools.Workspace)
            {
                Nudges = nudges, FailureNudges = failureNudges, NoToolNudges = noToolNudges, NoChangeNudges = noChangeNudges, LanguageNudges = languageNudges, RepeatNudges = repeatNudges,
                CutNudges = cutNudges, EmptyNudges = emptyNudges, Limit = ended, ChangedFiles = [.. tools.ChangedFiles.Union(changedByOthers, StringComparer.Ordinal)], FailedChanges = unresolved.Left,
                RepeatedCalls = repeatedCalls, SkippedCalls = skippedCalls, ThinkingCalls = thinkingCalls, CutReplies = cutReplies, ContextOverflows = overflows, GenerationTime = generationTime,
            };
        void Tell(string text)
        {
            var message = new ChatMessage("user", text);
            messages.Add(message);
            OnMessage?.Invoke(message);
        }

        try
        {
            while (true)
            {
                if (rounds >= _options.MaxRounds)
                {
                    return Result(CodingAgentEnd.OutOfBudget, $"stopped after {rounds} rounds", CodingAgentLimit.Rounds);
                }

                while (_steering.TryDequeue(out var note))
                {
                    Tell("Note from the user: " + note);
                    previousCalls = null;                                     // the user may want just that call again
                    circles.Restart();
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
                int tokens = final.Stats?.GeneratedTokens ?? 0;
                generated += tokens;
                generationTime += final.Stats?.GenerationDuration ?? TimeSpan.Zero;
                overflows += final.Stats is { } stats && (stats.ContextResets > 0 || window is { } size && stats.PromptTokens >= size - 1) ? 1 : 0;
                bool cut = final.DoneReason is "length" or "repetition";

                // The calls: as the template writes them, else written as text, else the ones an unfinished reasoning ends with.
                bool ownFormat = reply.ToolCalls is { Count: > 0 };
                if (!ownFormat && _options.CallsInText)
                {
                    reply = ReadCallsInText(reply, callContext);
                }

                if (reply.ToolCalls is not { Count: > 0 } && !cut && _options.CallsInThinking && string.IsNullOrWhiteSpace(reply.Content)
                    && CallsEndingReasoning(reply.Thinking, callContext) is { } unfinished)
                {
                    reply = reply with { ToolCalls = unfinished.Calls, Thinking = unfinished.Before };
                    thinkingCalls += unfinished.Calls.Count;
                }

                if (_options.SkipRepeatedCalls && reply.ToolCalls is { Count: > 1 } written && WithoutRepeats(written) is { } once)
                {
                    repeatedCalls += written.Count - once.Count;
                    reply = reply with { ToolCalls = once };
                }

                if (cut && reply.ToolCalls is not { Count: > 0 })
                {
                    reply = Shortened(reply);                                 // else it would be read again before every reply after it
                }

                messages.Add(reply);
                OnReply?.Invoke(reply);
                string? foreign = languageNudges < _options.LanguageNudges ? ReplyScripts.Foreign(reply.Content, request, callContext) : null;
                if (reply.ToolCalls is not { Count: > 0 })
                {
                    if (cut)
                    {
                        cutReplies++;
                        bool repeating = final.DoneReason == "repetition";
                        if (cutsInRow >= _options.CutNudges)
                        {
                            return Result(CodingAgentEnd.OutOfBudget, repeating ? "the model's last reply went on repeating itself and was ended"
                                : $"the model's last reply was cut at its length limit{(tokens > 0 ? $" ({tokens} tokens)" : "")}", CodingAgentLimit.ReplyLength);
                        }

                        Tell(AgentTexts.Cut(tokens, repeating));
                        cutNudges++;
                        cutsInRow++;
                        continue;
                    }

                    bool empty = string.IsNullOrWhiteSpace(reply.Content);
                    var inReasoning = CallsInReasoning(reply.Thinking, callContext);
                    string? correction = Correction(reply, callContext);
                    if (correction is null && inReasoning.Count > 0)
                    {
                        skippedCalls += inReasoning.Count;
                        if (empty || !reasoningTold && inRow < _options.Nudges)
                        {
                            correction = AgentTexts.InReasoning(inReasoning);
                            reasoningTold = true;
                        }
                    }

                    if (correction is not null)
                    {
                        if (inRow >= _options.Nudges)
                        {
                            return Result(CodingAgentEnd.CallsNotRead, inRow == 0
                                ? "the model wrote tool calls that could not be read (no correction allowed); nothing from its last reply was run"
                                : $"the model wrote tool calls that could not be read, after {inRow} correction{(inRow == 1 ? "" : "s")}; nothing from its last reply was run");
                        }

                        Tell(correction);
                        nudges++;
                        inRow++;
                        continue;
                    }

                    if (empty)
                    {
                        if (emptyNudges >= _options.EmptyNudges)
                        {
                            return Result(CodingAgentEnd.NoAnswer, "the model's last reply was empty: no answer and no tool call");
                        }

                        Tell(AgentTexts.Empty);
                        emptyNudges++;
                        continue;
                    }

                    if (foreign is not null)
                    {
                        Tell(LanguageReminder(foreign));
                        languageNudges++;
                        continue;
                    }

                    if (noChangeNudges < _options.NoChangeNudges && changing.Count > 0 && !Changed()
                        && (_options.ChangesExpected || reply.Content.Contains("```", StringComparison.Ordinal)))
                    {
                        Tell(_options.ChangesExpected ? AgentTexts.ChangesExpected(changing, offered.Contains(CodingToolOptions.ReadFile)) : NoChangeReminder(changing));
                        noChangeNudges++;
                        continue;
                    }

                    if (noToolNudges < _options.NoToolNudges && noChangeNudges == 0 && nudges == 0 && offered.Count > 0 && !messages.Any(m => m.ToolCalls is { Count: > 0 }))   // no call in the conversation, no correction sent
                    {
                        Tell(AgentTexts.NoTool(offered));
                        noToolNudges++;
                        continue;
                    }

                    if (failureNudges < _options.FailedCallNudges && unresolved.Reminder() is { } reminder)
                    {
                        Tell(reminder);
                        failureNudges++;
                        continue;
                    }

                    return _options.ChangesExpected && !Changed() ? Result(CodingAgentEnd.Unchanged, "the model answered, but no file was changed") : Result(CodingAgentEnd.Answered, "");
                }

                inRow = 0;
                cutsInRow = 0;

                watch.Restart();
                // Each call's result is told as that call ends (a later call may wait for an approval, or the turn be
                // cancelled part way), never only when the whole turn has run.
                tools.BeginReply();                                  // the results before this reply were given back (ReadBeforeEdit)
                var turn = await RunTurnAsync(registry, reply, _options.SkipRepeatedCalls ? previousCalls : null, _options.SkipRepeatedCalls, OnToolCall, OnToolResult, limit.Token).ConfigureAwait(false);
                unresolved.Add(turn.Results);
                foreach (var result in turn.Results)
                {
                    if (!ownTools.Contains(result.Call.Name) && Worked(result) && changing.Contains(result.Call.Name, StringComparer.Ordinal))
                    {
                        changedByOther = true;                       // the coding tools know theirs (CodingTools.ChangedFiles)
                        if (result.Call.Arguments["path"] is JsonValue value && value.TryGetValue<string>(out var path) && path.Length > 0)
                        {
                            changedByOthers.Add(FailedChanges.Normal(path));
                        }
                    }
                }

                previousCalls = turn.Key;
                calls += turn.Results.Count;
                errors += turn.Errors;
                repeatedCalls += turn.Repeated;
                messages.AddRange(turn.Messages);
                // A call beside the ones run that was not run itself (its JSON does not parse, or it was written as text),
                // then the reply's language: each told after the results.
                string? beside = MalformedCallCorrection(reply, callContext);
                if (beside is not null)
                {
                    skippedCalls++;
                }
                else if (ownFormat && CallsBeside(reply, callContext) is { Count: > 0 } left)
                {
                    beside = AgentTexts.LeftOut(left);
                    skippedCalls += left.Count;
                }

                if (beside is not null && besideNudges < _options.Nudges)
                {
                    Tell(beside);
                    besideNudges++;
                    nudges++;
                }

                if (foreign is not null)
                {
                    Tell(LanguageReminder(foreign));
                    languageNudges++;
                }

                toolTime += watch.Elapsed;
                circles.Add(turn.Results);
                if (_options.RepeatedRounds > 0 && circles.InRow > 0 && circles.InRow % _options.RepeatedRounds == 0)
                {
                    if (circles.InRow / _options.RepeatedRounds > _options.RepeatNudges)
                    {
                        return Result(CodingAgentEnd.Repeating, $"stopped after {circles.InRow} rounds in a row that made the same calls again and got the same results");
                    }

                    Tell(AgentTexts.GoingRound(circles.InRow));
                    repeatNudges++;
                }
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return Result(CodingAgentEnd.OutOfBudget, $"stopped at the time limit ({_options.TimeLimit})", CodingAgentLimit.Time);
        }
        catch (Exception ex) when (ex is HttpRequestException or InvalidOperationException or IOException)
        {
            return Result(CodingAgentEnd.Error, ex.Message);
        }
    }

    private void CheckOptions()
    {
        ArgumentOutOfRangeException.ThrowIfNegative(_options.Nudges, nameof(AgentOptions.Nudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.FailedCallNudges, nameof(AgentOptions.FailedCallNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.NoToolNudges, nameof(AgentOptions.NoToolNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.NoChangeNudges, nameof(AgentOptions.NoChangeNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.LanguageNudges, nameof(AgentOptions.LanguageNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.RepeatedRounds, nameof(AgentOptions.RepeatedRounds));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.RepeatNudges, nameof(AgentOptions.RepeatNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.CutNudges, nameof(AgentOptions.CutNudges));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.CutReplyCharacters, nameof(AgentOptions.CutReplyCharacters));
        ArgumentOutOfRangeException.ThrowIfNegative(_options.EmptyNudges, nameof(AgentOptions.EmptyNudges));
        ArgumentOutOfRangeException.ThrowIfLessThan(_options.ReplyTokens, -1, nameof(AgentOptions.ReplyTokens));
    }

    // The context window of the requests: a ChatGenerator's own caps what the options ask for. Another model's is known
    // only when the options set one: the default may mean nothing to it (a server with its own window).
    private int? Window()
    {
        int standard = new GenerationOptions().NumCtx, asked = _options.Sampling?.NumCtx ?? standard;
        return model is ChatGenerator chat ? Math.Min(asked, chat.Generator.ContextLength) : asked != standard ? asked : null;
    }

    // The options every request is sent with: Sampling, with the longest reply (ReplyTokens).
    private GenerationOptions? ReplySampling(int? window)
    {
        if (_options.ReplyTokens < 0)
        {
            return _options.Sampling is { NumPredict: > 0 } limited ? limited with { NumPredict = -1 } : _options.Sampling;
        }

        int tokens = _options.ReplyTokens > 0 ? _options.ReplyTokens : _options.Sampling is { NumPredict: > 0 } ? 0 : window / 2 ?? 0;
        return tokens > 0 ? (_options.Sampling ?? new GenerationOptions()) with { NumPredict = tokens } : _options.Sampling;
    }

    // A cut reply as the conversation keeps it: the start of its text and of its reasoning (CutReplyCharacters).
    private ChatMessage Shortened(ChatMessage reply)
    {
        int keep = _options.CutReplyCharacters;
        string Start(string text)
        {
            if (text.Length <= keep)
            {
                return text;
            }

            int end = keep > 0 && char.IsHighSurrogate(text[keep - 1]) ? keep - 1 : keep;
            return text[..end] + " … (cut)";
        }

        return reply.Content.Length <= keep && (reply.Thinking?.Length ?? 0) <= keep ? reply
            : new ChatMessage(reply.Role, Start(reply.Content), reply.Thinking is { } thinking ? Start(thinking) : null, reply.ToolCalls, reply.ToolName);
    }

    // The offered calls a reply's reasoning ends with, in the template's format or as a last block of JSON, and the
    // reasoning before them; null when it ends with none.
    private static (IReadOnlyList<ToolCall> Calls, string Before)? CallsEndingReasoning(string? thinking, ToolCallContext context)
    {
        if (string.IsNullOrWhiteSpace(thinking) || !FormatRegistered(context))
        {
            return null;
        }

        string text = thinking.TrimEnd();
        for (int from = 0; from < text.Length;)
        {
            var (calls, prose) = Parsed(text[from..], context);
            if (calls.Count == 0)
            {
                break;
            }

            // The parser gives the text around the calls: when they end the reasoning, that text is the reasoning's start.
            string before = prose.TrimEnd();
            int same = text.AsSpan(from).CommonPrefixLength(before);
            if (same == before.Length)
            {
                return calls.All(c => context.Allows(c.Name)) ? (calls, text[..(from + same)]) : null;
            }

            from += same + 1;                                                 // past the opening of a call with prose after it
        }

        return new ChatOutputParser(context.Template, context.Tools).CallsInAnswer(text) is { } last ? (last.Calls, last.Text) : null;
    }

    // The offered calls anywhere in a reply's reasoning, in the template's format (or as its last block of JSON).
    private static IReadOnlyList<ToolCall> CallsInReasoning(string? thinking, ToolCallContext context)
    {
        if (string.IsNullOrWhiteSpace(thinking) || !FormatRegistered(context))
        {
            return [];
        }

        var calls = Parsed(thinking, context).Calls.Where(c => context.Allows(c.Name)).ToList();
        return calls.Count > 0 ? calls : new ChatOutputParser(context.Template, context.Tools).CallsInAnswer(thinking)?.Calls ?? [];
    }

    // Whether the reasoning can be read: a template an app names (AgentOptions.Template) may have a format of its own server's.
    private static bool FormatRegistered(ToolCallContext context) => ToolCallFormats.Names.Contains(context.Template.ToolCallFormatName, StringComparer.OrdinalIgnoreCase);

    // What the template's call format reads in `text`: the calls and the text around them.
    private static (IReadOnlyList<ToolCall> Calls, string Prose) Parsed(string text, ToolCallContext context)
    {
        var parser = ToolCallFormats.Create(context.Template.ToolCallFormatName, context);
        var (fed, rest) = (parser.Feed(text), parser.Finish());
        return ([.. fed.ToolCalls, .. rest.ToolCalls], fed.Content + rest.Content);
    }

    // The calls a reply writes as text beside the ones in its template's format, without those it did make.
    private static List<ToolCall>? CallsBeside(ChatMessage reply, ToolCallContext context) =>
        ToolCallText.CallsInText(reply.Content, context) is { } text
            ? [.. text.Where(t => !reply.ToolCalls!.Any(c => c.Name == t.Name && JsonNode.DeepEquals(c.Arguments, t.Arguments)))] : null;

    // The calls without the ones that repeat an earlier one (Repeats); null when none does.
    private static List<ToolCall>? WithoutRepeats(IReadOnlyList<ToolCall> calls)
    {
        bool[] repeats = Repeats(calls);
        return repeats.Contains(true) ? [.. calls.Where((_, i) => !repeats[i])] : null;
    }

    // Which calls of one reply repeat an earlier one that nothing made since may have changed the result of: only the
    // coding tools that read are known to change nothing.
    private static bool[] Repeats(IReadOnlyList<ToolCall> calls)
    {
        var repeats = new bool[calls.Count];
        if (calls.Count < 2)
        {
            return repeats;
        }

        var made = new Dictionary<string, int>(calls.Count, StringComparer.Ordinal);
        int changed = -1;                                                     // the last call run that may have changed something
        for (int i = 0; i < calls.Count; i++)
        {
            string key = CallKey(calls[i]);
            if (made.TryGetValue(key, out int at) && changed <= at)
            {
                repeats[i] = true;
                continue;
            }

            made[key] = i;
            changed = AgentTexts.Reads(calls[i].Name) ? changed : i;
        }

        return repeats;
    }

    // A call as one text, to compare calls.
    internal static string CallKey(ToolCall call) => call.Name + " " + call.Arguments.ToJsonString();

    // Whether a call did what it was made for: neither failed nor answered with an error.
    internal static bool Worked(ToolResult result) => result.Succeeded && !result.Content.StartsWith("Error:", StringComparison.Ordinal);

    // Whether the result is the note of a call that was not run because it had just been made.
    internal static bool IsNotRunAgain(ToolResult result) => ReferenceEquals(result.Error, NotRunAgain) || ReferenceEquals(result.Error, NotRunAgainInReply);

    private const string NotRunAgain = "Not run again: this is the same call as the one just before, and its result is above. Use that result to answer, or make a different call.";
    private const string NotRunAgainInReply = "Not run again: this reply made the same call before, and its result is above.";

    /// <summary>
    /// Runs the tool calls of <paramref name="reply"/> through <paramref name="registry"/> as the agent's loop does: one
    /// after another, the same calls as the reply before (<paramref name="previousCalls"/>, the last turn's
    /// <see cref="CodingToolTurn.Key"/>) not run again but answered with a note to use that result (small models repeat a
    /// call instead of answering from it), and so is a call the reply has made before, with no call in between that may have
    /// changed its result; a failure is sent back as "Error: …". Any environment that steps a coding agent
    /// turn by turn uses this, so its conversations are the loop's.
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
        return RunTurnAsync(registry, reply, previousCalls, skipRepeats: true, null, onResult, cancellationToken);
    }

    private static async Task<CodingToolTurn> RunTurnAsync(IToolRegistry registry, ChatMessage reply, string? previousCalls, bool skipRepeats, Action<ToolCall>? onCall, Action<ToolResult>? onResult,
        CancellationToken cancellationToken)
    {
        var toolCalls = reply.ToolCalls ?? [];
        // The same calls as the round before, with nothing in between, cannot give anything new (small models repeat a
        // call instead of answering from its result): they are not run again, and the model is told so.
        string key = string.Join("\n", toolCalls.Select(CallKey));
        bool again = key == previousCalls;
        bool[] repeats = skipRepeats && !again ? Repeats(toolCalls) : new bool[toolCalls.Count];
        var results = new ToolResult[toolCalls.Count];
        static ToolResult NotRun(ToolCall call, string why) => new(call, "", false, why, TimeSpan.Zero);
        if (!again && (registry is ToolRegistry { Parallel: true } || onCall is null && onResult is null))
        {
            // As the registry runs a reply's calls (together, when it does): each told when all have ended.
            var run = toolCalls.Where((_, i) => !repeats[i]).ToList();
            foreach (var call in run)
            {
                onCall?.Invoke(call);
            }

            var done = await registry.InvokeAsync(run, cancellationToken).ConfigureAwait(false);
            for (int i = 0, at = 0; i < results.Length; i++)
            {
                results[i] = repeats[i] ? NotRun(toolCalls[i], NotRunAgainInReply) : done[at++];
                onResult?.Invoke(results[i]);
            }
        }
        else
        {
            // One call after another, each told as it ends.
            for (int i = 0; i < results.Length; i++)
            {
                onCall?.Invoke(toolCalls[i]);
                results[i] = again ? NotRun(toolCalls[i], NotRunAgain) : repeats[i] ? NotRun(toolCalls[i], NotRunAgainInReply)
                    : await registry.InvokeAsync(toolCalls[i], cancellationToken).ConfigureAwait(false);
                onResult?.Invoke(results[i]);
            }
        }

        var messages = new ChatMessage[results.Length];
        int errors = 0;
        for (int i = 0; i < results.Length; i++)
        {
            var result = results[i];
            errors += Worked(result) ? 0 : 1;
            messages[i] = result.Succeeded ? result.ToMessage() : new ChatMessage("tool", $"Error: {result.Error}", ToolName: result.Call.Name);
        }

        return new CodingToolTurn(results, messages, errors, key) { Repeated = again ? results.Length : repeats.Count(r => r) };
    }

    /// <summary>
    /// What the agent reads calls written as text with (<see cref="ReadCallsInText"/>, <see cref="Correction"/>):
    /// <paramref name="template"/> (null when it is not known: the correction's example is then a generic one) and the
    /// request's <paramref name="tools"/>, whose names are the only ones a call may have. Made once per run.
    /// </summary>
    public static ToolCallContext CallContext(IChatTemplate? template, IReadOnlyList<ToolDefinition> tools)
    {
        ArgumentNullException.ThrowIfNull(tools);
        return new ToolCallContext(template ?? UnknownTemplate.Instance, tools, tools.Select(t => t.Name).ToHashSet(StringComparer.Ordinal));
    }

    /// <summary>
    /// <paramref name="reply"/> with the calls its text holds (<see cref="ToolCallText.CallsInText"/>: fenced or bare JSON
    /// naming an offered tool) when its template's parser found none; the reply itself otherwise. Its text is kept as the
    /// model wrote it. Used after each turn by the agent's loop and by any loop that steps it (the CLI's agent).
    /// </summary>
    public static ChatMessage ReadCallsInText(ChatMessage reply, ToolCallContext context)
    {
        ArgumentNullException.ThrowIfNull(reply);
        ArgumentNullException.ThrowIfNull(context);
        return reply.ToolCalls is not { Count: > 0 } && ToolCallText.CallsInText(reply.Content, context) is { } calls ? reply with { ToolCalls = calls } : reply;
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
        string how = context.Template is UnknownTemplate || context.Template.ToolCallFormatName != ToolCallFormats.Json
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

        var required = schema["required"] is JsonArray list ? list.Select(n => n?.ToString()).ToHashSet(StringComparer.Ordinal) : null;
        foreach (var (name, _) in properties)
        {
            if (required is null || required.Count == 0 || required.Contains(name))
            {
                arguments[name] = "...";
            }
        }

        return arguments;
    }

    // A template that is not known: calls are read with the common "arguments" key, and the correction's example is generic.
    private sealed class UnknownTemplate : ChatTemplate
    {
        public static readonly UnknownTemplate Instance = new();

        public override IReadOnlyList<string> StopSequences => [];

        public override string ToolCallFormatName => ToolCallFormats.Json;                 // the tagged JSON most templates write

        public override void Render(IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition> tools, bool? think, StringBuilder prompt) =>
            throw new NotSupportedException("The agent's template is not known; it renders nothing.");
    }

    // The coding tools offered, then the extra ones, through the options' registry (or a plain one); a name given twice is
    // refused, naming the tool.
    private IToolRegistry Registry(CodingTools tools)
    {
        var all = new List<ITool>(tools.All);
        foreach (var tool in _options.ExtraTools)
        {
            ArgumentNullException.ThrowIfNull(tool, nameof(AgentOptions.ExtraTools));
            if (tools.All.Any(t => t.Definition.Name == tool.Definition.Name))
            {
                throw new ArgumentException($"The extra tool '{tool.Definition.Name}' has the name of a coding tool; give it another name.", nameof(AgentOptions.ExtraTools));
            }

            all.Add(tool);
        }

        return _options.Registry is { } make ? make(all) ?? throw new InvalidOperationException($"AgentOptions.{nameof(AgentOptions.Registry)} gave no registry.") : ToolRegistry.Create().Add(all).Build();
    }
}

// The failed calls of changing tools (AgentOptions.ChangingTools) a run has made, by tool and path, that no later
// successful call of a changing tool on that path has made good (AgentOptions.FailedCallNudges). Insertion order kept.
internal sealed class FailedChanges(IReadOnlyList<string> changingTools)
{
    // Characters of a failure's message the reminder quotes (its first line).
    private const int MaxMessage = 200;

    private readonly List<(FailedChange Change, bool Told)> _failed = [];

    // The failures left, told or not (CodingAgentRun.FailedChanges).
    public IReadOnlyList<FailedChange> Left => [.. _failed.Select(f => f.Change)];

    public void Add(IReadOnlyList<ToolResult> results)
    {
        foreach (var result in results)
        {
            if (!changingTools.Contains(result.Call.Name, StringComparer.Ordinal) || CodingAgent.IsNotRunAgain(result)   // nothing was tried
                || result.Call.Arguments["path"] is not JsonValue value || !value.TryGetValue<string>(out var raw) || raw.Length == 0)
            {
                continue;
            }

            string path = Normal(raw);
            if (CodingAgent.Worked(result))
            {
                _failed.RemoveAll(f => f.Change.Path == path);
                continue;
            }

            string message = (result.Error ?? result.Content).Trim();
            int line = message.IndexOf('\n', StringComparison.Ordinal);
            message = line >= 0 ? message[..line] : message;
            message = message.Length > MaxMessage ? message[..MaxMessage] + " …" : message;
            _failed.RemoveAll(f => f.Change.Tool == result.Call.Name && f.Change.Path == path);
            _failed.Add((new FailedChange(result.Call.Name, path, message), false));
        }
    }

    // The reminder for the failures left that it has not told yet; null when there is none.
    public string? Reminder()
    {
        if (_failed.All(f => f.Told))
        {
            return null;
        }

        var text = new StringBuilder("These calls failed and did not take effect:\n");
        for (int i = 0; i < _failed.Count; i++)
        {
            var (change, told) = _failed[i];
            if (!told)
            {
                text.Append("- ").Append(change.Tool).Append(' ').Append(change.Path).Append(": ").Append(change.Error).Append('\n');
                _failed[i] = (change, true);
            }
        }

        text.Append("Fix them, or say plainly what was not done.");
        return text.ToString();
    }

    internal static string Normal(string path)
    {
        string p = path.Replace('\\', '/');
        while (p.StartsWith("./", StringComparison.Ordinal))
        {
            p = p[2..];
        }

        return p;
    }
}
