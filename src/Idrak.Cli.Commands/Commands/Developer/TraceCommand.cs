// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Diagnostics;

namespace Idrak.Cli.Commands.Developer;

/// <summary>
/// <c>idrak trace [options] [--] COMMAND ...</c>: runs another idrak command in this process with Idrak's telemetry
/// (Idrak.Diagnostics) subscribed: printed live, or written to a JSON Lines file with <c>--out</c>. With <c>--stacks</c>
/// it samples the command's stacks instead (Stacks.TraceStacks: a child process with the .NET runtime's tracing on), and
/// <c>--read</c> reports a stacks trace made before.
/// </summary>
internal sealed class TraceCommand : Command
{
    /// <summary>The telemetry kinds by the names <c>--levels</c> takes.</summary>
    public static readonly (string Name, TelemetryLevel Level)[] Levels =
    [
        ("training", TelemetryLevel.Training),
        ("batches", TelemetryLevel.Batches),
        ("gradients", TelemetryLevel.Gradients),
        ("layers", TelemetryLevel.Layers),
        ("operations", TelemetryLevel.Operations),
        ("inference", TelemetryLevel.Inference),
        ("tools", TelemetryLevel.Tools),
        ("engine", TelemetryLevel.Engine),
        ("devices", TelemetryLevel.Devices),
        ("network", TelemetryLevel.Network),
        ("mcp", TelemetryLevel.Mcp),
        ("all", TelemetryLevel.All),
    ];

    /// <summary>What is traced without <c>--levels</c>: everything but the per-operation events and gradient norms.</summary>
    public const TelemetryLevel DefaultLevels = TelemetryLevel.Training | TelemetryLevel.Batches | TelemetryLevel.Layers
        | TelemetryLevel.Inference | TelemetryLevel.Tools | TelemetryLevel.Engine | TelemetryLevel.Devices | TelemetryLevel.Suggestions | TelemetryLevel.Network | TelemetryLevel.Mcp;

    public override string Name => "trace";

    public override string Summary => "Runs an idrak command with telemetry shown live or written to JSON Lines, or samples its stacks (--stacks)";

    public override string Usage =>
        "[-o FILE.jsonl] [--levels LIST] [--sync] [--] COMMAND [arguments] [options]\n" +
        "       --stacks [-o FILE.nettrace] [report options] [--] COMMAND [arguments] [options]\n" +
        "       --read FILE.nettrace [report options]\n\n" +
        "Runs COMMAND (any idrak command) with Idrak's telemetry subscribed: training epochs and batches, every layer's\n" +
        "forward pass, inference calls, tool calls and engine events, printed as they\n" +
        "happen (to the error output with --json), or written to FILE.jsonl with --out. Put '--' before COMMAND when it has\n" +
        "options of its own; the common options given before it (--device, --json, --quiet, --verbose, --config, --cache)\n" +
        "are passed on to it.\n\n" +
        "Options:\n" +
        "  -o, --out FILE      write the events as JSON Lines to FILE instead of printing them\n" +
        "      --levels LIST   what to trace, separated by commas: training, batches, gradients, layers, operations\n" +
        "                      (every tensor operation and kernel, very verbose), inference, tools, engine,\n" +
        "                      devices (GPU failures and operations retried on the CPU),\n" +
        "                      network (a cluster's transfers, collectives, ranks and faults),\n" +
        "                      mcp (MCP sessions, requests, tool calls, refusals, cancellations sent), all\n" +
        "                      (default: all but operations and gradients)\n" +
        "      --sync          synchronize the device before each timing (true GPU times, slower)\n\n" +
        "Stacks (--stacks): where every thread's time went, from the .NET runtime's own sampling of COMMAND (run as a child\n" +
        "process): the time running .NET code, outside it (native calls such as a GPU driver's, and the runtime itself), spinning,\n" +
        "stopped by the runtime (garbage collections) and waiting (locks, events, idle thread pools); the methods by their own\n" +
        "time and by their total time (with what they call); the allocations by type and the code that made them. The trace\n" +
        "(.nettrace) and its stacks for a viewer (.speedscope.json, https://www.speedscope.app) are written under\n" +
        "test-output/trace (or -o FILE.nettrace); --read reports it again with other options, without running again.\n" +
        "      --stacks        sample the stacks of COMMAND (instead of the telemetry)\n" +
        "      --read FILE     report a trace made before (no COMMAND)\n" +
        "      --focus TEXT    a method (any part of its name, any case): its callers, its callees and the time inside it\n" +
        "      --from S, --to S  only the moments between S and S seconds after the run's start (the timeline shows the phases)\n" +
        "      --timeline      the run in slices: threads busy and stopped, the method running most  (--slices N, default 20)\n" +
        "      --by-thread     each thread: busy time, its kinds of time, the method it ran most\n" +
        "      --compare FILE  against an earlier trace: each kind of time and the methods whose own time changed most\n" +
        "      --waits         count waiting and stopped time in the method tables too (by default busy time only)\n" +
        "      --all-frames    list the .NET libraries' methods in the total-time table too\n" +
        "      --top N         rows a table shows (default 15)\n\n" +
        "Examples:\n" +
        "  idrak trace -- onnx check model.onnx -d vulkan:0\n" +
        "  idrak trace -o train.jsonl --levels training,batches -- train network.json --data houses.csv\n" +
        "  idrak trace --levels operations --sync -- bench --kernels matmul\n" +
        "  idrak trace --stacks -- bench Qwen/Qwen3-0.6B -w q4_0 -d cpu --prompt-tokens 128 --tokens 32\n" +
        "  idrak trace --read test-output/trace/bench-20261115-120000.nettrace --timeline --focus Linear --from 4\n" +
        "  idrak trace --stacks -o test-output/trace/after.nettrace --compare test-output/trace/before.nettrace -- bench Qwen/Qwen3-0.6B -d cpu";

    public override IReadOnlyCollection<string> ValueOptions => ["--out", "--levels", .. Stacks.TraceStacks.ValueOptions];

    public override IReadOnlyCollection<string> Flags => ["--sync", .. Stacks.TraceStacks.Flags];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = ShortFormTable.Of(("-o", "--out"));

    public override int Run(CommandContext context)
    {
        if (Stacks.TraceStacks.Asked(context))
        {
            return Stacks.TraceStacks.Run(context, Forwarded);
        }

        if (Stacks.TraceStacks.Stray(context) is { } stray)
        {
            throw new UsageException($"{stray} is a stacks report's option: give --stacks (or --read FILE) with it.");
        }

        if (context.Positional.Count == 0)
        {
            throw new UsageException("Missing the COMMAND to trace (e.g. idrak trace -- onnx check model.onnx).");
        }

        if (CommandLine.Find(CommandTable.All, context.Positional, out _) is not { } inner)
        {
            throw new UsageException($"Unknown command '{context.Positional[0]}'. Run 'idrak help' for the commands.");
        }

        if (inner is TraceCommand)
        {
            throw new UsageException("idrak trace cannot trace itself.");
        }

        var levels = ParseLevels(context.Option("--levels"));
        string? path = context.Option("--out") is { } given ? Path.GetFullPath(given) : null;
        var args = Forwarded(context);

        var counter = new Counter(levels);
        var configuration = Telemetry.Configure().Hook(counter).SynchronizeForTiming(context.Flag("--sync"));
        if (path is not null)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            configuration.JsonLines(path, levels);
        }
        else if (!context.Quiet)
        {
            configuration.Console(levels, output: context.Json ? context.ErrorOutput : context.Output);
        }

        // With --json the traced command's document is captured and wrapped in trace's own, so the output stays one document.
        var output = context.Json ? new StringWriter() : context.Output;
        int exit;
        var session = configuration.Start();
        try
        {
            exit = CommandLine.Run(args, output, context.ErrorOutput);
        }
        finally
        {
            session.Dispose();
        }

        string counts = string.Join(", ", counter.Counts.Where(c => c.Count > 0).Select(c => string.Create(CultureInfo.InvariantCulture, $"{c.Count:N0} {c.Kind}")));
        context.Write($"trace: {inner.Name} exited with {exit}; {(counts.Length == 0 ? "no events" : counts)}{(path is null ? "" : $"; events in {path}")}");
        if (context.Json)
        {
            string text = output.ToString()!;
            JsonNode? result;
            try
            {
                result = text.Length == 0 ? null : JsonNode.Parse(text);
            }
            catch (System.Text.Json.JsonException)
            {
                result = text;
            }

            context.WriteJson(new JsonObject
            {
                ["command"] = string.Join(' ', context.Positional),
                ["exitCode"] = exit,
                ["levels"] = levels.ToString(),
                ["events"] = new JsonObject([.. counter.Counts.Select(c => KeyValuePair.Create(c.Kind, (JsonNode?)c.Count))]),
                ["out"] = path,
                ["result"] = result,
            });
        }

        return exit;
    }

    // The traced command's arguments: its own, then the common options given to trace.
    private static List<string> Forwarded(CommandContext context)
    {
        var args = new List<string>(context.Positional);
        foreach (string option in CommandContext.CommonValueOptions)
        {
            args.AddRange(context.Options(option).SelectMany(v => new[] { option, v }));
        }

        foreach (string flag in new[] { "--json", "--quiet", "--verbose" }.Where(context.Flag))
        {
            args.Add(flag);
        }

        return args;
    }

    // The level `name` names (case ignored), or null.
    private static TelemetryLevel? LevelNamed(string name)
    {
        foreach (var (known, level) in Levels)
        {
            if (string.Equals(known, name, StringComparison.OrdinalIgnoreCase))
            {
                return level;
            }
        }

        return null;
    }

    internal static TelemetryLevel ParseLevels(string? text)
    {
        if (text is null)
        {
            return DefaultLevels;
        }

        var levels = TelemetryLevel.None;
        foreach (string name in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            levels |= LevelNamed(name) ?? throw new UsageException($"Unknown telemetry level '{name}'; choose from {string.Join(", ", Levels.Select(l => l.Name))}.");
        }

        return levels == TelemetryLevel.None ? throw new UsageException("--levels needs at least one level.") : levels;
    }

    // Counts the events of each kind (for the summary line and the JSON): a slot per kind, counted without a lock or a
    // lookup, as every operation of the traced command reports here.
    private sealed class Counter(TelemetryLevel levels) : ITelemetryHook
    {
        // The kinds in the order the summary and the JSON list them.
        private static readonly string[] Kinds = ["training", "epochs", "batches", "layers", "operations", "inference", "tools", "engine", "devices", "mcp"];

        private readonly int[] _counts = new int[Kinds.Length];

        public TelemetryLevel Levels { get; } = levels;

        // Each kind's count, in the kinds' order.
        public IReadOnlyList<(string Kind, int Count)> Counts
        {
            get
            {
                var counts = new (string, int)[Kinds.Length];
                for (int i = 0; i < Kinds.Length; i++)
                {
                    counts[i] = (Kinds[i], Volatile.Read(ref _counts[i]));
                }

                return counts;
            }
        }

        public void OnTrainingStarted(in TrainingStarted e) => Interlocked.Increment(ref _counts[0]);

        public void OnEpochCompleted(in EpochCompleted e) => Interlocked.Increment(ref _counts[1]);

        public void OnBatchCompleted(in BatchCompleted e) => Interlocked.Increment(ref _counts[2]);

        public void OnLayerForward(in LayerForward e) => Interlocked.Increment(ref _counts[3]);

        public void OnOperation(in OperationCompleted e) => Interlocked.Increment(ref _counts[4]);

        public void OnInference(in InferenceCompleted e) => Interlocked.Increment(ref _counts[5]);

        public void OnToolCall(in ToolCallCompleted e) => Interlocked.Increment(ref _counts[6]);

        public void OnEngine(in EngineEvent e) => Interlocked.Increment(ref _counts[7]);

        public void OnDeviceFailed(in DeviceFailed e) => Interlocked.Increment(ref _counts[8]);

        public void OnMcp(in McpEvent e) => Interlocked.Increment(ref _counts[9]);
    }
}
