// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Generation;
using Idrak.Text.Abstractions;
using Idrak.Text.Generation;

namespace Idrak.Cli.Commands.Run;

/// <summary><c>idrak agent MODEL</c>: the coding agent (read, search, edit, run commands in a folder).</summary>
internal sealed class AgentCommand : Command
{
    public override string Name => "agent";

    public override string Summary => "The coding agent: reads, searches, edits files and runs commands in a folder";

    public override string Usage => """
        MODEL ["task"] [options]

        The model works in the folder (--workspace, default the current one) with the coding tools: list_files,
        read_file, search, edit_file, write_file and run_command (allowlisted programs started without a shell:
        git and the coding languages' build and test runners, such as dotnet, npm, tsc; --commands or
        IDRAK_AGENT_COMMANDS names others, such as node; paths cannot leave the folder, nor follow a link out of
        it). Commands run in the sandbox --sandbox names (IDRAK_SANDBOX, default process: a plain process with
        your rights, nothing isolated, said in the first line; container runs each in Docker or Podman, for a
        model you do not trust). The coding languages (Idrak.Text.Plugins registers C#, TypeScript, Angular and Python) set the programs, the
        folders skipped and the prompt's build and test commands: all registered ones by default, --languages
        detected for those the folder shows, or names. A folder no chosen language detects gets a note naming
        the plug-in to register. With a task it works on it and exits; without one it reads tasks line by line,
        as chat does, keeping the conversation (/exit ends). Every command the model wants to run, every file
        it wants to write or edit and every call of a --tools tool is shown and asked about (y to go on) unless
        --yes is given; without a terminal and without --yes, they are refused. Calls the model writes as text (markdown json fences, JSON in its prose) naming an offered tool
        are read and run, and so are the calls an unfinished reasoning ends with, unless --strict-calls is given;
        a reply that looks like calls none of which can be read gets a correction showing the template's call
        format, at most --nudges in a row, then the task ends saying so.

        The model is reminded when it answers without using a tool, shows code it wrote to no file, leaves a
        failed change, answers with nothing, or repeats itself (--reminders). A call it has just made is not run
        again; when --repeat-rounds replies in a row only make earlier calls with the same results, it is told,
        and after as many more the task ends. Each task ends with the files it changed, and why it stopped when
        the model did not answer. Exit code 1: a task given with --expect-changes changed no file.

        Options:
              --workspace DIR    the folder to work in (default: the current folder)
          -y, --yes              run commands, write files and call --tools tools without asking
              --sandbox NAME     where commands run: process (a plain process, the default) or container
                                 (Docker or Podman; IDRAK_SANDBOX)
              --commands LIST    the programs commands may start, such as dotnet,npm,node,git (default:
                                 IDRAK_AGENT_COMMANDS, else the languages' build and test runners and git)
              --read-only        only the reading tools (no edits, writes or commands)
              --offer LIST       the tools the model is offered, such as list_files,read_file,search,edit_file
                                 (default: IDRAK_AGENT_TOOLS, else all)
              --rounds N         model replies allowed per task (default 40)
              --time-limit MIN   minutes allowed per task (default: no limit)
              --repeat-rounds N  replies in a row that bring nothing new before the model is told, and as many
                                 more before the task ends (default 3; 0: never)
              --reminders N      reminders of each kind sent per task (default 1; 0: none)
              --expect-changes   the task needs a file changed: an answer that changed none is reminded of it,
                                 and exits with 1
              --nudges N         corrections in a row for calls that could not be read (default 2; 0: none)
              --strict-calls     read calls only as the chat template writes them, not from fences, bare JSON or
                                 the reasoning
              --languages LIST   the coding languages: all, detected, none or names such as csharp,typescript
                                 (default: IDRAK_CODING_LANGUAGES, else all)
          -w, --weights FORMAT   int8, int4, bf16 or a registered packed format (default: auto)
          --head-weights F       the output head's format beside -w (bf16: the checkpoint's own scores and one
                                 vocabulary table for tied models, less memory than int8/int4 heads, slower)
          -k, --kv FORMAT        KV cache format: float32, int8, bfloat16 or a registered one (default: the run's type)
              --context N        context window in tokens (default 4096, at most the model's); the whole
                                 conversation must fit in it, and a reply may take half of it unless
                                 --max-tokens sets its length (-1: no limit)
              --adapter DIR      merge a LoRA adapter into the weights as they are read
        """ + "\n" + GenerationSettings.Help.Replace("  -s, --system TEXT      the system prompt\n", "  -s, --system TEXT      instructions instead of the agent's own\n") + """

        Examples:
          idrak agent Qwen/Qwen3-8B "Add a unit test for Parse" --workspace ./src
          idrak agent qwen -y --context 16384
          idrak agent qwen "Fix the average" --offer list_files,read_file,search,edit_file --expect-changes
        """;

    public override IReadOnlyCollection<string> ValueOptions => [.. ModelChoices.ValueOptions, .. GenerationSettings.ValueOptions, "--workspace", "--rounds", "--languages", "--nudges", "--sandbox", "--commands", "--offer", "--time-limit", "--repeat-rounds", "--reminders"];

    public override IReadOnlyCollection<string> Flags => [.. GenerationSettings.Flags, "--yes", "--read-only", "--strict-calls", "--expect-changes"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } =
        new Dictionary<string, string>(ModelChoices.ShortForms.Concat(GenerationSettings.ShortForms).Append(KeyValuePair.Create("-y", "--yes")));

    public override int Run(CommandContext context)
    {
        string name = context.Argument(0, "MODEL (a Hugging Face id, a folder, a .gguf file or an alias)");
        string workspace = Path.GetFullPath(context.Option("--workspace") ?? Directory.GetCurrentDirectory());
        if (!Directory.Exists(workspace))
        {
            throw new UsageException($"Workspace folder not found: {workspace}");
        }

        int rounds = context.IntOption("--rounds", 40);
        int nudges = context.IntOption("--nudges", 2);
        if (nudges < 0)
        {
            throw new UsageException($"--nudges takes 0 or more corrections, not {nudges}.");
        }

        int reminders = context.IntOption("--reminders", 1), repeatRounds = context.IntOption("--repeat-rounds", new AgentOptions().RepeatedRounds), minutes = context.IntOption("--time-limit", 0);
        foreach (var (option, value) in new[] { ("--reminders", reminders), ("--repeat-rounds", repeatRounds), ("--time-limit", minutes) })
        {
            if (value < 0)
            {
                throw new UsageException($"{option} takes 0 or more, not {value}.");
            }
        }

        var settings = GenerationSettings.From(context);
        string? task = context.Positional.Count > 1 ? string.Join(' ', context.Positional.Skip(1)) : null;
        var input = StandardInput.Reader;
        bool interactive = !StandardInput.IsRedirected;
        bool yes = context.Flag("--yes");

        // Writes are asked about as commands are (the "ask" write policy, registered for this run), unless --yes.
        using var asking = AskWrites(context, input, interactive);
        CodingTools coding;
        try
        {
            var options = new CodingToolOptions
            {
                ReadOnly = context.Flag("--read-only"), Languages = context.Option("--languages") ?? CodingLanguages.DefaultChoice,
                WritePolicy = yes ? WritePolicies.Allow : WritePolicies.Ask,
            };
            coding = new CodingTools(workspace, options with
            {
                Sandbox = context.Option("--sandbox") ?? options.Sandbox,
                Commands = context.Option("--commands") is { } commands ? Names(commands) : options.Commands,
                Offered = context.Option("--offer") is { } offer ? Names(offer) : options.Offered,
            });
        }
        catch (ArgumentException e) when (e.ParamName == nameof(CodingToolOptions.Offered))
        {
            throw new UsageException(e.Message);
        }
        catch (NotRegisteredException e) when (e.Registry is nameof(CodingLanguages) or nameof(CommandSandboxes))
        {
            throw new UsageException(e.Message);
        }

        if (context.Flag("--expect-changes") && !coding.All.Any(t => t.Definition.Name is "edit_file" or "write_file"))
        {
            throw new UsageException($"--expect-changes needs a tool that changes files (edit_file or write_file): --offer, {CodingToolOptions.ToolsEnvironmentVariable} or --read-only leaves none.");
        }

        if (coding.All.Any(t => t.Definition.Name == "run_command"))
        {
            // The first line: where the model's commands run, and how to isolate them.
            context.Error(coding.Sandbox.Name.Equals(CommandSandboxes.Process, StringComparison.OrdinalIgnoreCase)
                ? $"Commands run in the {CommandSandboxes.Process} sandbox: a plain process of this machine with your rights, nothing isolated (for models you trust); "
                  + $"for one you do not, run them in a container: --sandbox {CommandSandboxes.Container} or {CommandSandboxes.EnvironmentVariable}={CommandSandboxes.Container} (Docker or Podman)."
                : $"Commands run in the {coding.Sandbox.Name} sandbox: {coding.Sandbox.Summary}.");
        }

        if (coding.LanguageNotice is { } notice)
        {
            context.Error(notice);
        }

        var extra = ToolAssemblies.Load(settings.ToolAssemblies);
        ValueTask<bool> Ask(string what)
        {
            if (!interactive && StandardInput.Override is null)
            {
                context.Error($"Refused {what}: no terminal to ask; give --yes to allow it.");
                return ValueTask.FromResult(false);
            }

            context.Output.Write($"{char.ToUpperInvariant(what[0])}{what[1..]}? [y/N] ");
            context.Output.Flush();
            string answer = input.ReadLine()?.Trim().ToLowerInvariant() ?? "";
            return ValueTask.FromResult(answer is "y" or "yes");
        }

        var registry = Tools(coding, extra, yes ? null : Ask);
        settings.ToolAssemblies = [];
        using var loaded = LoadedChat.Load(context, name, settings);
        var color = Terminal.UseColour(context);
        var writer = new ReplyWriter(context.Json ? null : context.Output, context.Json || context.Quiet ? null : context.Output, color);
        var agent = new CodingAgent(loaded.Chat, new AgentOptions
        {
            SystemPrompt = settings.System, Think = settings.Think, Sampling = settings.ToOptions(loaded.Context), MaxRounds = rounds,
            TimeLimit = minutes > 0 ? TimeSpan.FromMinutes(minutes) : Timeout.InfiniteTimeSpan, ExtraTools = extra, Registry = _ => registry,
            CallsInText = !context.Flag("--strict-calls"), CallsInThinking = !context.Flag("--strict-calls"), Nudges = nudges, ChangesExpected = context.Flag("--expect-changes"),
            ReplyTokens = context.Option("--max-tokens") == "-1" ? -1 : 0, RepeatedRounds = repeatRounds, RepeatNudges = reminders, FailedCallNudges = reminders, NoToolNudges = reminders,
            NoChangeNudges = reminders, LanguageNudges = reminders, CutNudges = reminders, EmptyNudges = reminders,
        })
        {
            OnDelta = writer.Add,
            OnReply = _ => writer.EndReply(),
            OnToolCall = writer.Call,
            OnToolResult = writer.Result,
            OnMessage = message => writer.Note(Messages.T("> the model is told: {0}", ReplyWriter.FirstLine(message.Content, 160))),
        };
        var runs = new List<CodingAgentRun>();
        void Work(string text)
        {
            var run = (runs.Count == 0 ? agent.RunAsync(text, coding) : agent.ContinueAsync(runs[^1], text, coding)).GetAwaiter().GetResult();
            runs.Add(run);
            if (run.End == CodingAgentEnd.Error)
            {
                throw new InvalidOperationException(run.Note);
            }

            foreach (string line in Report(run))
            {
                context.Error(line);
            }

            double seconds = run.GenerationTime.TotalSeconds;
            context.Write($"[{run.Rounds} replies, {run.ToolCalls} tool calls ({run.ToolErrors} errors), "
                          + $"{(run.Nudges > 0 ? $"{run.Nudges} corrections, " : "")}{run.GeneratedTokens} tokens at {(seconds > 0 ? run.GeneratedTokens / seconds : 0):F1} tokens/s]");
            if (run.ChangedFiles.Count > 0)
            {
                context.Write(Messages.T("Files changed: {0}", string.Join(", ", run.ChangedFiles)));
            }
        }

        if (task is not null)
        {
            Work(task);
        }
        else
        {
            if (interactive)
            {
                context.Write($"Coding agent with {loaded.Describe(context)} in {workspace}. Type a task; /exit ends.");
            }

            while (true)
            {
                if (interactive && !context.Json)
                {
                    context.Output.Write("> ");
                }

                if (input.ReadLine()?.Trim() is not { } line || line is "/exit" or "/quit")
                {
                    break;
                }

                if (line.Length > 0)
                {
                    Work(line);
                }
            }
        }

        context.WriteJson(new JsonObject
        {
            ["model"] = loaded.Choice.Model,
            ["workspace"] = workspace,
            ["tasks"] = runs.Count,
            ["tool_calls"] = runs.Sum(r => r.ToolCalls),
            ["tool_errors"] = runs.Sum(r => r.ToolErrors),
            ["generated_tokens"] = runs.Sum(r => r.GeneratedTokens),
            ["nudges"] = runs.Sum(r => r.Nudges),
            ["calls_not_read"] = runs.Count(r => r.End == CodingAgentEnd.CallsNotRead),
            ["runs"] = new JsonArray([.. runs.Select(r =>
            {
                var figures = new JsonObject();
                r.AddFigures(figures);
                return (JsonNode)figures;
            })]),
            ["messages"] = ChatJson.Messages(runs.Count == 0 ? [] : runs[^1].Messages),
        });
        return runs.Any(r => r.End == CodingAgentEnd.Unchanged) ? ExitCodes.Failed : ExitCodes.Ok;
    }

    private static string[] Names(string list) => list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    // What a person should know of how a task ended: why it stopped when the model did not answer, the changes that
    // failed, and a conversation too long for the window. Empty for a run that ended well.
    internal static IEnumerable<string> Report(CodingAgentRun run)
    {
        string? stopped = (run.End, run.Limit) switch
        {
            (CodingAgentEnd.OutOfBudget, CodingAgentLimit.Rounds) => Messages.T("Stopped after {0} replies: the task may not be done (--rounds allows more).", run.Rounds),
            (CodingAgentEnd.OutOfBudget, CodingAgentLimit.Time) => Messages.T("Stopped at the time limit: the task may not be done (--time-limit allows more)."),
            (CodingAgentEnd.OutOfBudget, _) => Messages.T("Stopped: the model's replies were cut at their length limit before they were complete (--max-tokens or --context allows more)."),
            (CodingAgentEnd.CallsNotRead, _) => $"The model wrote tool calls that could not be read{(run.Nudges > 0 ? $", after {run.Nudges} correction{(run.Nudges == 1 ? "" : "s")}" : "")}; "
                                                + "nothing from its last reply was run.",
            (CodingAgentEnd.Repeating, _) => Messages.T("Stopped: the model went round in circles, making the same calls again with the same results (--repeat-rounds)."),
            (CodingAgentEnd.NoAnswer, _) => Messages.T("Stopped: the model's last reply was empty."),
            (CodingAgentEnd.Unchanged, _) => Messages.T("The model answered, but no file was changed."),
            _ => null,
        };
        if (stopped is not null)
        {
            yield return stopped;
        }

        foreach (var failed in run.FailedChanges)
        {
            yield return Messages.T("Not done: {0} of {1}: {2}", failed.Tool, failed.Path, failed.Error);
        }

        if (run.ContextOverflows > 0)
        {
            yield return Messages.T("The conversation did not fit the context window in {0} replies, so its start was not read: give a larger one with --context.", run.ContextOverflows);
        }
    }

    /// <summary>
    /// The agent's tools: the coding tools, then the <c>--tools</c> assemblies' <paramref name="extra"/>. Every tool that
    /// changes something outside the model's text is asked about through <paramref name="ask"/> (null: <c>--yes</c>, none
    /// is): run_command, and every extra tool, whatever it does; write_file and edit_file ask through the write policy.
    /// </summary>
    internal static ToolRegistry Tools(CodingTools coding, IReadOnlyList<ITool> extra, Func<string, ValueTask<bool>>? ask)
    {
        var builder = ToolRegistry.Create().Add(coding.All).Add(extra);
        if (ask is not null)
        {
            if (coding.All.Any(t => t.Definition.Name == "run_command"))
            {
                builder.RequireApproval("run_command", (call, _) => ask($"run '{(string?)call.Arguments["command"] ?? call.Arguments.ToJsonString()}'"));
            }

            foreach (var tool in extra)
            {
                builder.RequireApproval(tool.Definition.Name, (call, _) => ask($"call the tool '{call.Name}' with {call.Arguments.ToJsonString()}"));
            }
        }

        return builder.Build();
    }

    // The "ask" write policy for this run (WritePolicies.Ask): each write_file and edit_file shown and asked about on the
    // terminal (y to write), refused without one; unregistered when the run ends.
    private static AskRegistration AskWrites(CommandContext context, TextReader input, bool interactive)
    {
        WritePolicies.Register(new AskingWritePolicy((write, _) =>
        {
            string what = $"{(write.Tool == "edit_file" ? "Edit" : "Write")} '{write.Path}' ({(write.Creates ? "new file, " : "")}{write.Change})";
            if (!interactive && StandardInput.Override is null)
            {
                context.Error($"Refused: {what}: no terminal to ask; give --yes to allow writes.");
                return ValueTask.FromResult(false);
            }

            context.Output.Write($"{what}? [y/N] ");
            context.Output.Flush();
            string answer = input.ReadLine()?.Trim().ToLowerInvariant() ?? "";
            return ValueTask.FromResult(answer is "y" or "yes");
        }));
        return new AskRegistration();
    }

    private sealed class AskRegistration : IDisposable
    {
        public void Dispose() => WritePolicies.Unregister(WritePolicies.Ask);
    }
}
