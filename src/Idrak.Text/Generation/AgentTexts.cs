// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Text.Generation;

/// <summary>
/// The coding agent's own texts (<see cref="CodingAgent"/>'s prompt, corrections and reminders), written for the tools a
/// run offers: none of them names a tool, or asks for work, the model has no tool for.
/// </summary>
internal static class AgentTexts
{
    // A tool that only reads: a call of it changes nothing another call reads.
    internal static bool Reads(string tool) => tool is CodingToolOptions.ListFiles or CodingToolOptions.ReadFile or CodingToolOptions.Search;

    /// <summary>Whether <paramref name="tools"/> holds every coding tool: the texts are then the ones written for all of them.</summary>
    internal static bool Complete(IReadOnlyCollection<string> tools) => CodingToolOptions.ToolNames.All(tools.Contains);

    /// <summary>The prompt's part before the line on checking the work, for the tools offered.</summary>
    internal static string PromptHead(IReadOnlyCollection<string> tools)
    {
        bool read = tools.Contains(CodingToolOptions.ReadFile), edit = tools.Contains(CodingToolOptions.EditFile), write = tools.Contains(CodingToolOptions.WriteFile);
        var reading = Verbs(tools, (CodingToolOptions.ListFiles, "list"), (CodingToolOptions.ReadFile, "read"), (CodingToolOptions.Search, "search"));
        var writing = Verbs(tools, (CodingToolOptions.EditFile, "edit"), (CodingToolOptions.WriteFile, "write"));
        var abilities = new List<string>(3);
        if (reading.Count > 0)
        {
            abilities.Add(And(reading) + " the project's files");
        }

        if (writing.Count > 0)
        {
            abilities.Add(And(writing) + " files");
        }

        if (tools.Contains(CodingToolOptions.RunCommand))
        {
            abilities.Add("run commands such as builds and tests");
        }

        string have = abilities.Count switch
        {
            0 => "",
            1 => $" You have tools to {abilities[0]}.",
            _ => $" You have tools to {string.Join(", ", abilities.Take(abilities.Count - 1))}, and {abilities[^1]}.",
        };
        var finders = Verbs(tools, (CodingToolOptions.ListFiles, CodingToolOptions.ListFiles), (CodingToolOptions.Search, CodingToolOptions.Search));
        string find = finders.Count == 0 ? "find the relevant files" : $"find the relevant files ({string.Join(", ", finders)})";
        bool changes = edit || write;
        var lines = new List<string>(6);
        if (reading.Count > 0)
        {
            lines.Add(changes ? $"Understand before changing: {find} and read them before editing." : $"{char.ToUpperInvariant(find[0])}{find[1..]} and read them before you answer; never guess what they hold.");
        }

        if (read && changes)
        {
            lines.Add(edit ? "Read a file with read_file before you edit it; never guess its text (edit_file refuses a file not read)." : "Read a file with read_file before you replace it; never guess its text.");
        }

        if (edit)
        {
            lines.Add("Make focused changes with edit_file; copy old_text exactly as the file has it" + (read ? " (read_file shows line numbers\n  before a \"| \" separator: they are not part of the file)." : ".")
                      + (write ? " Create new files with write_file." : ""));
        }
        else if (write)
        {
            lines.Add("Change a file with write_file: give its complete new content, with everything that stays as it was.");
        }

        if (changes)
        {
            lines.Add("Follow the project's conventions: its naming, formatting, file layout, frameworks and library versions.");
        }

        lines.Add("Write every reply in the language of the user's request.");
        return $"You are a coding agent working in a software project on the user's machine.{have}\n\nHow to work:\n" + string.Concat(lines.Select(l => $"- {l}\n"));
    }

    /// <summary>The line on checking the work when no tool runs commands; empty when nothing can be changed either.</summary>
    internal static string PromptCheck(IReadOnlyCollection<string> tools) =>
        !Changes(tools) ? "" : tools.Contains(CodingToolOptions.ReadFile) ? "- Check your work: read the code you changed again. Say only what you did check.\n" : "- Say only what you did check.\n";

    /// <summary>The prompt's part after the line on checking the work, for the tools offered.</summary>
    internal static string PromptTail(IReadOnlyCollection<string> tools) => Changes(tools)
        ? "- Do not weaken or delete tests to make them pass, unless the user asks for it.\n"
          + "- Do only what was asked; mention anything else worth doing instead of doing it.\n"
          + "- When the task is done, answer without a tool call: say briefly what you changed and how you checked it."
        : "- Do only what was asked; mention anything else worth doing instead of doing it.\n"
          + "- When the task is done, answer without a tool call: say briefly what you found and in which files.";

    /// <summary><see cref="CodingAgent.NoToolReminder"/> for the tools offered.</summary>
    internal static string NoTool(IReadOnlyCollection<string> tools)
    {
        if (Complete(tools))
        {
            return CodingAgent.NoToolReminder;
        }

        bool changes = Changes(tools), runs = tools.Contains(CodingToolOptions.RunCommand);
        string needs = changes && runs ? "files changed or commands run" : changes ? "files changed" : runs ? "commands run" : "something the tools can look up";
        return $"You answered without using any tool. If the task needs {needs}, do it now with the tools (one fenced json call per block); otherwise repeat your answer.";
    }

    /// <summary>The reminder of an answer with nothing changed in a run whose task needs a change (<see cref="AgentOptions.ChangesExpected"/>).</summary>
    internal static string ChangesExpected(IReadOnlyList<string> changingTools, bool reads) =>
        $"No file was changed in this run, and the task needs a change. Make it now with {string.Join(" or ", changingTools)}"
        + $"{(reads ? " (read a file before you edit it)" : "")}, then answer; if no file needs changing, say so plainly.";

    /// <summary>The reminder after an empty reply (<see cref="AgentOptions.EmptyNudges"/>).</summary>
    internal const string Empty = "Your last reply was empty: it has no answer and no tool call. Go on with the task with the tools; if it is done, answer in words: say what you did and what you checked.";

    /// <summary>The reminder after a reply cut at its length limit, or ended because it repeated itself (<see cref="AgentOptions.CutNudges"/>).</summary>
    internal static string Cut(int tokens, bool repeating) =>
        (repeating ? "Your last reply went on repeating itself, so it was ended and nothing in it was run."
            : tokens > 0 ? string.Create(CultureInfo.InvariantCulture, $"Your last reply was cut after {tokens} tokens, before it was complete, so nothing in it was run.") : "Your last reply was cut before it was complete, so nothing in it was run.")
        + " Think and write briefly: make the next tool call now, a long file in parts, or give your answer in a few sentences.";

    /// <summary>The reminder after <paramref name="rounds"/> replies that brought nothing new (<see cref="AgentOptions.RepeatedRounds"/>).</summary>
    internal static string GoingRound(int rounds) => string.Create(CultureInfo.InvariantCulture,
        $"Your last {rounds} replies only made calls you had made before, and got the same results: making them again will not change anything. ")
        + "Use the results above: do the next step the task needs with a different call, or answer and say plainly what is done and what is not.";

    /// <summary>The correction after a reply that wrote <paramref name="calls"/> as text beside a call in the template's format.</summary>
    internal static string LeftOut(IReadOnlyList<ToolCall> calls) => calls.Count == 1
        ? $"Your last reply also wrote a call of {calls[0].Name} as text: it was not run and changed nothing. Only the calls in the tool-call format were run; their results are above. If you still want it, make that call now."
        : string.Create(CultureInfo.InvariantCulture, $"Your last reply also wrote {calls.Count} calls as text ({string.Join(", ", calls.Select(c => c.Name).Distinct(StringComparer.Ordinal))}): they were not run and changed nothing. ")
          + "Only the calls in the tool-call format were run; their results are above. If you still want them, make those calls now.";

    /// <summary>The correction after a reply without a call whose reasoning holds <paramref name="calls"/>.</summary>
    internal static string InReasoning(IReadOnlyList<ToolCall> calls) =>
        $"Your last reply has {(calls.Count == 1 ? "a tool call" : "tool calls")} inside its reasoning ({string.Join(", ", calls.Select(c => c.Name).Distinct(StringComparer.Ordinal))}), and nothing there is run: "
        + "end the reasoning first, then write the call. Make it now if the task needs it; otherwise give your answer again.";

    // Whether a tool that changes files is offered.
    private static bool Changes(IReadOnlyCollection<string> tools) => tools.Contains(CodingToolOptions.EditFile) || tools.Contains(CodingToolOptions.WriteFile);

    private static List<string> Verbs(IReadOnlyCollection<string> tools, params (string Tool, string Verb)[] all) => [.. all.Where(v => tools.Contains(v.Tool)).Select(v => v.Verb)];

    // "a", "a and b", "a, b and c".
    private static string And(List<string> words) => words.Count == 1 ? words[0] : $"{string.Join(", ", words.Take(words.Count - 1))} and {words[^1]}";
}

/// <summary>
/// The rounds in a row that brought a run nothing new (<see cref="AgentOptions.RepeatedRounds"/>): every call was made
/// before with the same result. A result is compared without its digits (a build's time differs run after run); a call
/// other than a change counts as new again the first time it is made after a change that was itself new, so checks run
/// again after an edit are not repeats while an edit made and undone again is.
/// </summary>
internal sealed class RoundsWithoutNews(IReadOnlyList<string> changingTools)
{
    private readonly Dictionary<string, (string Result, int Change)> _seen = new(StringComparer.Ordinal);
    private int _changes;

    /// <summary>The rounds in a row up to now.</summary>
    public int InRow { get; private set; }

    /// <summary>Starts the count again (the user has said something new).</summary>
    public void Restart() => InRow = 0;

    /// <summary>A round's calls and their results.</summary>
    public void Add(IReadOnlyList<ToolResult> results)
    {
        bool news = false;
        foreach (var result in results)
        {
            if (CodingAgent.IsNotRunAgain(result))
            {
                continue;
            }

            string call = CodingAgent.CallKey(result.Call), text = WithoutDigits(result.Error ?? result.Content);
            bool change = CodingAgent.Worked(result) && changingTools.Contains(result.Call.Name, StringComparer.Ordinal);
            bool old = _seen.TryGetValue(call, out var before) && before.Result == text && (change || before.Change == _changes);
            if (change && !old)
            {
                _changes++;
            }

            _seen[call] = (text, _changes);
            news |= !old;
        }

        InRow = news ? 0 : InRow + 1;
    }

    private static string WithoutDigits(string text)
    {
        int digits = 0;
        foreach (char c in text)
        {
            digits += char.IsAsciiDigit(c) ? 1 : 0;
        }

        return digits == 0 ? text : string.Create(text.Length - digits, text, static (span, source) =>
        {
            int at = 0;
            foreach (char c in source)
            {
                if (!char.IsAsciiDigit(c))
                {
                    span[at++] = c;
                }
            }
        });
    }
}
