// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Diagnostics;

/// <summary>One measured value of a <see cref="ProfileRun"/>.</summary>
/// <param name="Name">What it is ("prefill", "allocated", "operations").</param>
/// <param name="Value">The value, in <paramref name="Unit"/>.</param>
/// <param name="Unit">"ms", "MB", "tok/s", "calls", … (empty for a plain number).</param>
/// <param name="Source">The probe that measured it (<see cref="IProfileProbe.Name"/>), or null for the workload and the runner.</param>
public readonly record struct ProfileValue(string Name, double Value, string Unit, string? Source);

/// <summary>A table a probe or a workload adds to a run (the kernels of a pass, the operations by count), its cells as text.</summary>
/// <param name="Name">The table's title.</param>
/// <param name="Columns">The column headings.</param>
/// <param name="Rows">The rows, each as many cells as there are columns.</param>
public sealed record ProfileTable(string Name, IReadOnlyList<string> Columns, IReadOnlyList<IReadOnlyList<string>> Rows);

/// <summary>What a <see cref="ProfileRun"/> was for.</summary>
public enum ProfileRunKind
{
    /// <summary>The first run, reported apart (one-time work: building, loading kernels, measuring choices).</summary>
    Cold,

    /// <summary>A timed run after the first; the summary's statistic is over these.</summary>
    Warm,

    /// <summary>A run for one intrusive probe (<see cref="IProfileProbe.Intrusive"/>), not timed: only that probe's values count.</summary>
    Probe,

    /// <summary>
    /// The one run of work that cannot be repeated (a command, an app's session), watched as it ran (<see cref="Profiler.Watch"/>):
    /// neither cold nor warm, its values reported as they are.
    /// </summary>
    Once,
}

/// <summary>How the warm runs of a profile are summed up into one value.</summary>
public enum ProfileStatistic
{
    /// <summary>The middle value (the lower of the two middle ones for an even count).</summary>
    Median,

    /// <summary>The mean.</summary>
    Mean,

    /// <summary>The smallest.</summary>
    Min,

    /// <summary>The largest.</summary>
    Max,
}

/// <summary>
/// One run of a profiled workload: the workload marks its stages and records what it knows (tokens, items), the probes add
/// what they measured around it. Not thread-safe: record from the thread running the workload.
/// </summary>
public sealed class ProfileRun
{
    private readonly List<ProfileValue> _values = [];
    private readonly List<ProfileTable> _tables = [];

    internal ProfileRun(int index, ProfileRunKind kind, Device device, string? probe) => (Index, Kind, Device, Probe) = (index, kind, device, probe);

    /// <summary>The run's place in the profile, from 0.</summary>
    public int Index { get; }

    /// <summary>Cold, warm, the pass of one intrusive probe, or the one run watched.</summary>
    public ProfileRunKind Kind { get; }

    /// <summary>The device profiled.</summary>
    public Device Device { get; }

    /// <summary>The intrusive probe this run was for (<see cref="ProfileRunKind.Probe"/>), else null.</summary>
    public string? Probe { get; }

    /// <summary>The values recorded so far, in order.</summary>
    public IReadOnlyList<ProfileValue> Values => _values;

    /// <summary>The tables added so far, in order.</summary>
    public IReadOnlyList<ProfileTable> Tables => _tables;

    // The probe whose end is recording (its values carry it as their Source), or null.
    internal string? Source { get; set; }

    /// <summary>The value named <paramref name="name"/>, or null.</summary>
    public double? Value(string name)
    {
        foreach (var value in _values)
        {
            if (value.Name == name)
            {
                return value.Value;
            }
        }

        return null;
    }

    /// <summary>Records <paramref name="value"/> as <paramref name="name"/> (replacing an earlier value of that name).</summary>
    public void Record(string name, double value, string unit = "")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(unit);
        int at = _values.FindIndex(v => v.Name == name);
        var entry = new ProfileValue(name, value, unit, Source);
        if (at >= 0)
        {
            _values[at] = entry;
        }
        else
        {
            _values.Add(entry);
        }
    }

    /// <summary>Records a stage's time as <paramref name="name"/>, in ms (a stage the workload timed itself, or one a library reports).</summary>
    public void Stage(string name, TimeSpan elapsed) => Record(name, elapsed.TotalMilliseconds, "ms");

    /// <summary>Runs <paramref name="body"/> as the stage <paramref name="name"/>: its time, the device's queued work included, in ms.</summary>
    public T Stage<T>(string name, Func<T> body)
    {
        ArgumentNullException.ThrowIfNull(body);
        long start = Stopwatch.GetTimestamp();
        var result = body();
        Device.Synchronize();
        Stage(name, Stopwatch.GetElapsedTime(start));
        return result;
    }

    /// <summary>Runs <paramref name="body"/> as the stage <paramref name="name"/>: its time, the device's queued work included, in ms.</summary>
    public void Stage(string name, Action body)
    {
        ArgumentNullException.ThrowIfNull(body);
        Stage(name, () =>
        {
            body();
            return 0;
        });
    }

    /// <summary>Adds <paramref name="table"/> to the run.</summary>
    public void Add(ProfileTable table)
    {
        ArgumentNullException.ThrowIfNull(table);
        _tables.Add(table);
    }
}

/// <summary>A value of a profile summed up: the cold run's, the statistic over the warm runs, their least and most.</summary>
/// <param name="Name">The value's name.</param>
/// <param name="Unit">Its unit.</param>
/// <param name="Source">The probe that measured it, or null for the workload and the runner.</param>
/// <param name="Cold">The cold run's value, or null (no cold run, or not measured in it).</param>
/// <param name="Value">The statistic over the warm runs; for an intrusive probe's value, its pass's value; for a watched run (<see cref="ProfileRunKind.Once"/>), its value.</param>
/// <param name="Min">The least of the warm runs (the pass's or the watched run's value).</param>
/// <param name="Max">The most of the warm runs (the pass's or the watched run's value).</param>
/// <param name="Count">The warm runs that measured it (1 for an intrusive probe's pass and for a watched run).</param>
public sealed record ProfileSummary(string Name, string Unit, string? Source, double? Cold, double? Value, double? Min, double? Max, int Count);

/// <summary>
/// What to profile and how: the runs, the probes, the statistic, and how the report is written. Every field can come from
/// the environment (<see cref="FromEnvironment"/>), so whoever runs a profile picks the criteria without code.
/// </summary>
public sealed record ProfileOptions
{
    /// <summary>Whether a first run is made and reported apart (true by default).</summary>
    public bool Cold { get; init; } = true;

    /// <summary>The timed runs after the cold one (3 by default; at least 1).</summary>
    public int WarmRuns { get; init; } = 3;

    /// <summary>
    /// The probes to measure with, by name (<see cref="ProfileProbes"/>); null for every probe of that list the device
    /// supports (in a watched run, <see cref="Profiler.Watch"/>, those that do not change it). A named probe the device does
    /// not support is skipped and listed in <see cref="ProfileReport.Skipped"/>.
    /// </summary>
    public IReadOnlyList<string>? Probes { get; init; }

    /// <summary>
    /// Probes handed over besides the library's (an outside package's, such as Idrak.Mcp's "mcp"): walked after
    /// <see cref="ProfileProbes.All"/>, both for the names <see cref="Probes"/> gives and, when it gives none, as probes
    /// the run takes. None by default.
    /// </summary>
    public IReadOnlyList<IProfileProbe> Added { get; init; } = [];

    /// <summary>How the warm runs are summed up (the median by default).</summary>
    public ProfileStatistic Statistic { get; init; } = ProfileStatistic.Median;

    /// <summary>The writer <see cref="ProfileReport.Write()"/> uses, by name (<see cref="ProfileWriters"/>; "table" by default).</summary>
    public string Format { get; init; } = ProfileWriters.Table;

    /// <summary>A file <see cref="ProfileReport.Write()"/> appends to, or null for the console.</summary>
    public string? Output { get; init; }

    /// <summary>
    /// <paramref name="defaults"/> (or the defaults) with what the environment sets: <c>IDRAK_PROFILE_COLD</c> (1 or 0),
    /// <c>IDRAK_PROFILE_WARM</c> (the warm runs), <c>IDRAK_PROFILE_PROBES</c> (names separated by commas, "all" for every
    /// probe, the intrusive ones included in a watched run too, "none" for none), <c>IDRAK_PROFILE_STATISTIC</c> (median, mean, min or max), <c>IDRAK_PROFILE_FORMAT</c>
    /// (a writer's name) and <c>IDRAK_PROFILE_OUT</c> (a file).
    /// </summary>
    /// <exception cref="ArgumentException">A value that does not parse.</exception>
    public static ProfileOptions FromEnvironment(ProfileOptions? defaults = null) => From(Environment.GetEnvironmentVariable, defaults);

    internal static ProfileOptions From(Func<string, string?> variable, ProfileOptions? defaults)
    {
        var options = defaults ?? new ProfileOptions();
        if (variable("IDRAK_PROFILE_COLD") is { Length: > 0 } cold)
        {
            options = options with { Cold = cold.Trim() is "1" or "true" or "True" ? true : cold.Trim() is "0" or "false" or "False" ? false : throw Bad("IDRAK_PROFILE_COLD", cold, "1 or 0") };
        }

        if (variable("IDRAK_PROFILE_WARM") is { Length: > 0 } warm)
        {
            options = options with { WarmRuns = int.TryParse(warm, NumberStyles.Integer, CultureInfo.InvariantCulture, out int runs) && runs >= 1 ? runs : throw Bad("IDRAK_PROFILE_WARM", warm, "a count of 1 or more") };
        }

        if (variable("IDRAK_PROFILE_PROBES") is { Length: > 0 } probes)
        {
            options = options with
            {
                Probes = probes.Trim().ToLowerInvariant() switch
                {
                    "all" => [.. ProfileProbes.Names, .. options.Added.Select(p => p.Name)],   // named, so a watched run takes the intrusive ones too
                    "none" => [],
                    _ => [.. probes.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)],
                },
            };
        }

        if (variable("IDRAK_PROFILE_STATISTIC") is { Length: > 0 } statistic)
        {
            options = options with { Statistic = Enum.TryParse<ProfileStatistic>(statistic.Trim(), ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw Bad("IDRAK_PROFILE_STATISTIC", statistic, "median, mean, min or max") };
        }

        if (variable("IDRAK_PROFILE_FORMAT") is { Length: > 0 } format)
        {
            options = options with { Format = format.Trim() };
        }

        if (variable("IDRAK_PROFILE_OUT") is { Length: > 0 } output)
        {
            options = options with { Output = output.Trim() };
        }

        return options;

        static ArgumentException Bad(string name, string value, string expected) => new($"{name}={value} is not {expected}.");
    }
}

/// <summary>
/// A profile: the workload's runs (cold, warm, and one pass for each intrusive probe) with what was measured, summed up by
/// <see cref="ProfileOptions.Statistic"/>. Written by any of <see cref="ProfileWriters"/> (<see cref="Write(TextWriter, string?)"/>).
/// </summary>
public sealed class ProfileReport
{
    internal ProfileReport(string name, Device device, ProfileOptions options, IReadOnlyList<ProfileRun> runs, IReadOnlyList<string> probes, IReadOnlyList<string> skipped,
        IReadOnlyList<string>? notes = null)
    {
        (Name, Device, Options, Runs, Probes, Skipped, Notes) = (name, device, options, runs, probes, skipped, notes ?? []);
        Summary = Summarize();
    }

    /// <summary>What was profiled.</summary>
    public string Name { get; }

    /// <summary>The device it ran on.</summary>
    public Device Device { get; }

    /// <summary>The criteria it ran with.</summary>
    public ProfileOptions Options { get; }

    /// <summary>Every run in order: the cold one, the warm ones, then the intrusive probes' passes.</summary>
    public IReadOnlyList<ProfileRun> Runs { get; }

    /// <summary>The probes measured with.</summary>
    public IReadOnlyList<string> Probes { get; }

    /// <summary>The probes asked for that the device does not support.</summary>
    public IReadOnlyList<string> Skipped { get; }

    /// <summary>
    /// Lines the writers print under the title: what a watched run was and how it ended, the probes it left out
    /// (<see cref="ProfileSession.Note"/>, <see cref="Profiler.Watch"/>); empty for <see cref="Profiler.Run"/>.
    /// </summary>
    public IReadOnlyList<string> Notes { get; }

    /// <summary>Whether the report is of one run watched as it ran (<see cref="Profiler.Watch"/>), not of runs repeated.</summary>
    public bool Watched => Runs.Count > 0 && Runs.All(r => r.Kind == ProfileRunKind.Once);

    /// <summary>Every value summed up: the timed runs' values first (in the order first recorded), then the intrusive probes' own.</summary>
    public IReadOnlyList<ProfileSummary> Summary { get; }

    /// <summary>The summary of the value <paramref name="name"/>, or null.</summary>
    public ProfileSummary? this[string name] => Summary.FirstOrDefault(s => s.Name == name);

    /// <summary>Writes the report with the writer <paramref name="format"/> (<see cref="ProfileOptions.Format"/> when null).</summary>
    /// <exception cref="NotSupportedException">No writer has that name.</exception>
    public void Write(TextWriter output, string? format = null)
    {
        ArgumentNullException.ThrowIfNull(output);
        // The writer the text names (the options' or the caller's): the writers walked here, each one's own name compared.
        string name = format ?? Options.Format;
        var writer = ProfileWriters.All.FirstOrDefault(w => w.Name.Equals(name, StringComparison.OrdinalIgnoreCase)) ?? throw ProfileWriters.Unnamed(name);
        writer.Write(this, output);
    }

    /// <summary>Writes the report with <see cref="ProfileOptions.Format"/> to <see cref="ProfileOptions.Output"/> (appended), or to the console.</summary>
    public void Write()
    {
        if (Options.Output is { } path)
        {
            using var file = new StreamWriter(path, append: true);
            Write(file);
        }
        else
        {
            Write(Console.Out);
        }
    }

    // Each value of the timed runs over the warm ones (and the cold one's apart); each intrusive probe's own values from its pass.
    private List<ProfileSummary> Summarize()
    {
        var cold = Runs.FirstOrDefault(r => r.Kind == ProfileRunKind.Cold);
        var warm = Runs.Where(r => r.Kind is ProfileRunKind.Warm or ProfileRunKind.Once).ToList();   // a watched run stands for the warm ones
        var summary = new List<ProfileSummary>();

        // The values in order, the timed runs' then each intrusive probe's own; a name summarized at its first value only.
        var timed = Runs.Where(r => r.Kind != ProfileRunKind.Probe).SelectMany(r => r.Values).ToList();
        var probed = Runs.Where(r => r.Kind == ProfileRunKind.Probe).SelectMany(pass => pass.Values.Where(v => v.Source == pass.Probe)).ToList();
        var first = FirstOfNames([.. timed.Select(v => v.Name), .. probed.Select(v => v.Name)]);
        for (int i = 0; i < timed.Count; i++)
        {
            var value = timed[i];
            if (!first[i])
            {
                continue;
            }

            var values = warm.Select(r => r.Value(value.Name)).OfType<double>().Order().ToArray();
            double? statistic = values.Length == 0 ? null : Options.Statistic switch
            {
                ProfileStatistic.Mean => values.Average(),
                ProfileStatistic.Min => values[0],
                ProfileStatistic.Max => values[^1],
                _ => values[(values.Length - 1) / 2],
            };
            summary.Add(new ProfileSummary(value.Name, value.Unit, value.Source, cold?.Value(value.Name), statistic,
                values.Length == 0 ? null : values[0], values.Length == 0 ? null : values[^1], values.Length));
        }

        for (int i = 0; i < probed.Count; i++)
        {
            if (first[timed.Count + i])
            {
                var value = probed[i];
                summary.Add(new ProfileSummary(value.Name, value.Unit, value.Source, null, value.Value, value.Value, value.Value, 1));
            }
        }

        return summary;
    }

    // For each of `names`, whether it is the first of its name (ordinal): the places sorted by name, then by place.
    private static bool[] FirstOfNames(string[] names)
    {
        var order = new int[names.Length];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (x, y) => string.CompareOrdinal(names[x], names[y]) is var c and not 0 ? c : x.CompareTo(y));
        var first = new bool[names.Length];
        for (int i = 0; i < order.Length; i++)
        {
            first[order[i]] = i == 0 || !string.Equals(names[order[i]], names[order[i - 1]], StringComparison.Ordinal);
        }

        return first;
    }
}

/// <summary>
/// Measures something around each run of a profiled workload: time on the processor, the managed heap, device memory, the
/// operations run, the device's kernels. <see cref="ProfileProbes"/> lists the library's under their <see cref="Name"/>.
/// </summary>
public interface IProfileProbe
{
    /// <summary>The probe's name in <see cref="ProfileProbes"/> ("cpu", "heap").</summary>
    string Name { get; }

    /// <summary>One line for help and listings.</summary>
    string Summary { get; }

    /// <summary>
    /// Whether measuring changes the run's time (a trace of every call, kernels waited for one by one): such a probe gets a
    /// run of its own, kept out of the timed runs.
    /// </summary>
    bool Intrusive { get; }

    /// <summary>Whether the probe can measure on <paramref name="device"/> (kernel timing only where the device has it).</summary>
    bool Supports(Device device);

    /// <summary>
    /// Whether <see cref="Profiler.Watch"/> measures with the probe when the options name none: by default every probe
    /// that is not <see cref="Intrusive"/>. A watched run happens once, so a probe that changes it (an intrusive one) or
    /// does work of its own on the device before it (the bandwidth's copies through device memory) says false; named in
    /// <see cref="ProfileOptions.Probes"/>, it is measured with all the same.
    /// </summary>
    bool Watched => !Intrusive;

    /// <summary>
    /// Starts measuring before the workload runs; returns what ends it after the run, recording into
    /// <paramref name="run"/> (<see cref="ProfileRun.Record"/>, <see cref="ProfileRun.Add"/>). Ended even when the
    /// workload throws.
    /// </summary>
    Action Begin(ProfileRun run);
}

/// <summary>
/// Writes a <see cref="ProfileReport"/>: a table for people, JSON, CSV or Markdown for tools and documents, or a format
/// of one's own. <see cref="ProfileWriters"/> lists the library's under their <see cref="Name"/>.
/// </summary>
public interface IProfileWriter
{
    /// <summary>The writer's name in <see cref="ProfileWriters"/> ("table", "json").</summary>
    string Name { get; }

    /// <summary>One line for help and listings.</summary>
    string Summary { get; }

    /// <summary>Writes <paramref name="report"/> to <paramref name="output"/>.</summary>
    void Write(ProfileReport report, TextWriter output);
}

/// <summary>
/// Profiles a workload: runs it cold once (unless <see cref="ProfileOptions.Cold"/> is off), then
/// <see cref="ProfileOptions.WarmRuns"/> times, each between the device's queued work finished, with every non-intrusive
/// probe around it and its wall time ("wall", ms); then once more for each intrusive probe alone. Whatever the workload
/// is (a page read, a training step, a transform), whoever runs it chooses what is measured and how it is written.
/// </summary>
/// <example>
/// <code>
/// var report = Profiler.Run("read a page", device, run =>
/// {
///     var image = run.Stage("prepare", () => reader.Prepared(request));
///     var reading = run.Stage("read", () => reader.Read(request));
///     run.Record("answer tokens", reading.Stats!.GeneratedTokens, "tok");
/// }, ProfileOptions.FromEnvironment());
/// report.Write();
/// </code>
/// </example>
public static class Profiler
{
    /// <summary>Profiles <paramref name="workload"/> on <paramref name="device"/> by <paramref name="options"/>.</summary>
    /// <exception cref="NotSupportedException">A probe named in the options is neither one of <see cref="ProfileProbes"/> nor one of <see cref="ProfileOptions.Added"/> (the message names them).</exception>
    public static ProfileReport Run(string name, Device device, Action<ProfileRun> workload, ProfileOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(workload);
        options ??= new ProfileOptions();
        ArgumentOutOfRangeException.ThrowIfLessThan(options.WarmRuns, 1, nameof(options));
        // The probes the options name, matched here, where their text comes in (the library's, then those handed over,
        // walked for each name, each probe's own name compared); none named: every probe.
        var all = Walked(options);
        List<IProfileProbe> named = options.Probes is { } names ? [.. names.Select(n => Named(all, n))] : [.. all];
        var probes = named.Where(p => p.Supports(device)).ToList();
        var skipped = named.Where(p => !p.Supports(device)).Select(p => p.Name).ToList();
        var runs = new List<ProfileRun>();
        if (options.Cold)
        {
            runs.Add(Once(runs.Count, ProfileRunKind.Cold, null, probes.Where(p => !p.Intrusive)));
        }

        for (int i = 0; i < options.WarmRuns; i++)
        {
            runs.Add(Once(runs.Count, ProfileRunKind.Warm, null, probes.Where(p => !p.Intrusive)));
        }

        foreach (var probe in probes.Where(p => p.Intrusive))
        {
            runs.Add(Once(runs.Count, ProfileRunKind.Probe, probe.Name, [probe]));
        }

        return new ProfileReport(name, device, options, runs, [.. probes.Select(p => p.Name)], skipped);

        ProfileRun Once(int index, ProfileRunKind kind, string? pass, IEnumerable<IProfileProbe> around)
        {
            var run = new ProfileRun(index, kind, device, pass);
            device.Synchronize();
            var ends = new List<(string Name, Action End)>();
            try
            {
                foreach (var probe in around)
                {
                    ends.Add((probe.Name, probe.Begin(run)));
                }

                long start = Stopwatch.GetTimestamp();
                workload(run);
                device.Synchronize();
                run.Stage("wall", Stopwatch.GetElapsedTime(start));
            }
            finally
            {
                for (int i = ends.Count - 1; i >= 0; i--)
                {
                    run.Source = ends[i].Name;
                    try
                    {
                        ends[i].End();
                    }
                    finally
                    {
                        run.Source = null;
                    }
                }
            }

            return run;
        }
    }

    /// <summary>
    /// Starts watching one run of work that cannot be repeated (a command line, an app's session): every selected probe
    /// begins now and ends at <see cref="ProfileSession.End"/>, which returns a report of that one run
    /// (<see cref="ProfileRunKind.Once"/>) with its wall time ("wall", ms: host time; the device's queued work is not waited
    /// for, so a watch can end from another thread, at Ctrl+C). <see cref="ProfileOptions.Cold"/>,
    /// <see cref="ProfileOptions.WarmRuns"/> and <see cref="ProfileOptions.Statistic"/> do not apply. With no probes named,
    /// the probes that are <see cref="IProfileProbe.Watched"/> are measured; the others are listed in a note.
    /// An intrusive probe cannot have a run of its own here: named in <see cref="ProfileOptions.Probes"/>, it measures the
    /// same run, and a note says the times include its cost.
    /// </summary>
    /// <exception cref="NotSupportedException">A probe named in the options is neither one of <see cref="ProfileProbes"/> nor one of <see cref="ProfileOptions.Added"/> (the message names them).</exception>
    /// <example>
    /// <code>
    /// using var watch = Profiler.Watch("idrak reinforce …", device, ProfileOptions.FromEnvironment());
    /// RunTheCommand();
    /// watch.End().Write();
    /// </code>
    /// </example>
    public static ProfileSession Watch(string name, Device device, ProfileOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(device);
        options ??= new ProfileOptions();
        // The probes the options name, matched here, where their text comes in (the library's, then those handed over,
        // walked for each name, each probe's own name compared); none named: every probe a watched run takes.
        var all = Walked(options);
        List<IProfileProbe> named = options.Probes is { } names ? [.. names.Select(n => Named(all, n))] : [.. all.Where(p => p.Watched)];
        var probes = named.Where(p => p.Supports(device)).ToList();
        var skipped = named.Where(p => !p.Supports(device)).Select(p => p.Name).ToList();
        var notes = new List<string>();
        if (options.Probes is null && all.Where(p => !p.Watched).Select(p => p.Name).ToList() is { Count: > 0 } left)
        {
            notes.Add($"not measured in a watched run (they would change it): {string.Join(", ", left)}; name them in IDRAK_PROFILE_PROBES to add them");
        }

        if (probes.Where(p => p.Intrusive).Select(p => p.Name).ToList() is { Count: > 0 } intrusive)
        {
            notes.Add($"intrusive probes measured in the run itself: its times include their cost ({string.Join(", ", intrusive)})");
        }

        return new ProfileSession(name, device, options, probes, skipped, notes);
    }

    // The probes a profile walks: the library's (ProfileProbes.All), then those its options hand over.
    private static IReadOnlyList<IProfileProbe> Walked(ProfileOptions options) =>
        options.Added.Count == 0 ? ProfileProbes.All : [.. ProfileProbes.All, .. options.Added];

    // The probe of that name among `probes` (case ignored), else the refusal naming them all.
    private static IProfileProbe Named(IReadOnlyList<IProfileProbe> probes, string name)
    {
        foreach (var probe in probes)
        {
            if (probe.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return probe;
            }
        }

        throw new NotSupportedException($"No profile probe '{name}' (probes: {string.Join(", ", probes.Select(p => p.Name))}).");
    }
}

/// <summary>
/// One run of work watched as it runs (<see cref="Profiler.Watch"/>): the probes began when it was made and end at
/// <see cref="End"/> (or <see cref="Dispose"/>), once, from any thread. A probe whose end fails leaves a note instead of
/// its values, so the rest of the report still comes.
/// </summary>
public sealed class ProfileSession : IDisposable
{
    private readonly Lock _lock = new();
    private readonly string _name;
    private readonly ProfileOptions _options;
    private readonly List<string> _probes;
    private readonly List<string> _skipped;
    private readonly List<string> _notes;
    private readonly List<(string Name, Action End)> _ends = [];
    private readonly long _start;
    private ProfileReport? _report;

    internal ProfileSession(string name, Device device, ProfileOptions options, List<IProfileProbe> probes, List<string> skipped, List<string> notes)
    {
        (_name, _options, _skipped, _notes) = (name, options, skipped, notes);
        Run = new ProfileRun(0, ProfileRunKind.Once, device, null);
        _probes = [.. probes.Select(p => p.Name)];
        try
        {
            foreach (var probe in probes)
            {
                _ends.Add((probe.Name, probe.Begin(Run)));
            }
        }
        catch
        {
            EndProbes();
            throw;
        }

        _start = Stopwatch.GetTimestamp();
    }

    /// <summary>The run being watched: record the work's own values and stages into it (from the thread doing the work).</summary>
    public ProfileRun Run { get; }

    /// <summary>Whether <see cref="End"/> was called.</summary>
    public bool Ended
    {
        get
        {
            lock (_lock)
            {
                return _report is not null;
            }
        }
    }

    /// <summary>Adds a line to the report's <see cref="ProfileReport.Notes"/> (how the work ended, what it was); ignored once ended.</summary>
    public void Note(string line)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(line);
        lock (_lock)
        {
            if (_report is null)
            {
                _notes.Add(line);
            }
        }
    }

    /// <summary>Ends every probe (the last begun first) and returns the report; again, the same report.</summary>
    public ProfileReport End()
    {
        lock (_lock)
        {
            if (_report is null)
            {
                Run.Stage("wall", Stopwatch.GetElapsedTime(_start));
                EndProbes();
                _report = new ProfileReport(_name, Run.Device, _options, [Run], _probes, _skipped, _notes);
            }

            return _report;
        }
    }

    /// <summary>Ends the watch (<see cref="End"/>) if it was not ended.</summary>
    public void Dispose() => End();

    private void EndProbes()
    {
        for (int i = _ends.Count - 1; i >= 0; i--)
        {
            Run.Source = _ends[i].Name;
            try
            {
                _ends[i].End();
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                _notes.Add($"probe {_ends[i].Name} failed at its end: {e.Message.Split('\n')[0]}");
            }
            finally
            {
                Run.Source = null;
            }
        }

        _ends.Clear();
    }
}

/// <summary>
/// The probes a <see cref="Profiler"/> measures with, a fixed list found by name (ignoring case), in this order:
/// <list type="bullet">
/// <item>"bandwidth": the device's memory bandwidth ("device bandwidth", GB/s): copies through device memory, measured once
/// per device before its first run, so a run's rate of bytes read (a decoding step's weights) has its ceiling beside it.
/// Not <see cref="IProfileProbe.Watched"/>: its copies would run inside a watched command.</item>
/// <item>"cpu": the process's processor time ("cpu", ms) and the cores it kept busy ("cores busy": processor time over wall time).</item>
/// <item>"heap": the managed heap: bytes allocated on every thread ("allocated", MB), collections of each generation
/// ("gc0", "gc1", "gc2") and the time paused for them ("gc pause", ms).</item>
/// <item>"jit": the methods the .NET JIT compiled during the run, on every thread (<see cref="System.Runtime.JitInfo"/>):
/// the time spent compiling ("jit time", ms), the methods compiled ("jit methods": first compilations, tier-ups and
/// on-stack replacements) and their IL ("jit IL", KB). What a first call pays beyond its kernels.</item>
/// <item>"memory": the device's memory when the run ends ("device in use", "device cached", MB; a command's model released
/// by then), its peak during the run ("device peak", MB), the largest single block taken ("device largest block", MB), the
/// device's tensors kept in pinned system memory ("device offloaded", MB), the pinned blocks it keeps for reuse ("host
/// cached", MB: an offloaded tensor's, released or moved back) and the page-locked slots its host staging holds ("host
/// staging", MB), on devices that report it what their driver has free ("device free", MB) and what neither the library
/// nor that holds ("device other", MB: the driver's context and kernels, other programs; on a device whose driver's free
/// figure drops by the system memory it pins, as the device measured once at its first large pinned block (Backend.
/// PinnedMemoryInFree, "pinned in device free" 1 or 0 once measured), the pinned bytes of "device offloaded", "host cached"
/// and "host staging" are taken out of it, so they are counted once), and the process's working set
/// ("process", MB) and peak since it started ("process peak", MB). Where the run read answers, the same device figures
/// read at the end of its last stage, its model still held ("device in use at the last stage", "device cached at the last
/// stage", "device offloaded at the last stage", "host cached at the last stage", "host staging at the last stage",
/// "device free at the last stage", "device other at the last stage", MB).</item>
/// <item>"tuning": the kernel choices the devices measured during the run (a shape class met for the first time, from the
/// telemetry's <see cref="TuningCompleted"/>): "tunings" (count), "tuning time" (ms, nested measurements counted within
/// their outer one), "tuned operations", and the table "tuning" by device and operation, slowest first.</item>
/// <item>"fallbacks": the operations the run's device ran through the host fallback (each call copies its operands to the
/// CPU and back): "fallback calls" (calls) and "fallback operations", with the table "host fallbacks" by operation (the
/// device's counts by operation while the probe listens at <see cref="TelemetryLevel.Devices"/>, and the first fallback of
/// an operation on another device from <see cref="HostFallback"/>).</item>
/// <item>"graphs": the graph recordings that failed during the run (<see cref="GraphRecordingFailed"/>: the work ran as
/// ordinary steps instead, and ran again what the recording did before it failed): "graph recordings failed" (count), with
/// the table "graph recordings failed" by device, work and reason.</item>
/// <item>"inference": the stages of reading an answer (<see cref="InferenceStage"/>) listened to at
/// <see cref="TelemetryLevel.Stages"/>, which waits for nothing: for each stage seen "{stage} time" (ms), "{stage} events"
/// and "{stage} count" (what it counts: tokens for the prompt's pass and decoding), "prefill pieces", "prompt rate" and
/// "decode rate" (tok/s), and the table "inference stages" (events, count, rows, pieces, piece size, ms, MB, share). The
/// prompt's pass and the decoding chunks end with their tokens read back, so their times are complete; the other stages'
/// times are the host's (queued device work counts in the next stage).</item>
/// <item>"operations" (intrusive): every operation called on the device ("operations", calls; "operation kinds") and every
/// host fallback ("host fallbacks", calls), with tables of both by operation.</item>
/// <item>"kernels" (intrusive; devices that time their kernels, such as CUDA): the device's time in kernels ("kernel time",
/// ms), the launches ("launches"), the matrix products' rate ("matrix TFLOPS"), and a table of the kernels by time; recorded
/// graphs run step by step meanwhile (<see cref="ComputeGraph.RunStepsDirectly"/>), so a decoding step's kernels show too.</item>
/// <item>"stages" (intrusive: listening at <see cref="TelemetryLevel.Inference"/> makes <c>Module.Predict</c> wait for the
/// device): the stages of reading an answer (<see cref="InferenceStage"/>) in the run: "{stage} time" (ms), "{stage} count"
/// and "{stage} size" (MB) for each stage seen (the caches allocated, the encoder's output, a recorded graph's memory), and
/// the device's peak above the run's start when the encoder ends ("encoder peak above start", MB: its activations and output).</item>
/// <item>"timings" (intrusive: the device is waited for at every operation, <see cref="Telemetry.SynchronizeForTiming"/>):
/// the time of every operation by name, direction and output shape, and of every layer by type and depth, from the
/// telemetry's operation and layer events ("operation time", ms; "operation calls"; "operation shapes"; "layer calls"),
/// with the tables "operation timings" and "layer timings", slowest first. Nothing is subscribed outside its run.</item>
/// </list>
/// The probes are one fixed list (<see cref="All"/>); the profiler matches the names its options give where they come in,
/// walking the list and comparing each probe's own name.
/// </summary>
public static class ProfileProbes
{
    /// <summary>
    /// The probes, each stating its own name: one immutable list in source. The bandwidth first: its one measurement
    /// (before the first run) is done before the other probes start theirs.
    /// </summary>
    public static IReadOnlyList<IProfileProbe> All { get; } = Array.AsReadOnly<IProfileProbe>(
    [
        new BandwidthProbe(), new CpuProbe(), new HeapProbe(), new JitProbe(), new MemoryProbe(), new TuningProbe(), new FallbacksProbe(), new GraphsProbe(), new InferenceProbe(),
        new OperationsProbe(), new KernelsProbe(), new StagesProbe(), new TimingsProbe(),
    ]);

    /// <summary>The probes' names, in order.</summary>
    public static IReadOnlyCollection<string> Names { get; } = [.. All.Select(p => p.Name)];

    /// <summary>The refusal of a probe name (a person's text) that no probe of <see cref="All"/> has, naming the probes.</summary>
    public static NotSupportedException Unnamed(string name) => new($"No profile probe '{name}' (probes: {string.Join(", ", Names)}).");

    /// <summary>Each probe as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", All.Select(p => $"{p.Name}{(p.Intrusive ? " (a run of its own)" : "")}: {p.Summary}"));

    /// <summary>
    /// GB/s that <see cref="Backend.Copy"/> moves on <paramref name="backend"/> (bytes read and written), measured once per
    /// device: buffers from 16 MiB, doubled while the rate still falls by more than a tenth (the device's caches hold the
    /// small ones, whatever their size), up to an eighth of the memory it reports available (the host's for a device that
    /// reports none); the best of three copies at each size. 0 when not even the first size fits.
    /// </summary>
    internal static double Bandwidth(Backend backend)
    {
        // The bandwidth measured on the device, kept with its backend (made by the first to ask).
        if (Volatile.Read(ref backend.CopyBandwidth) is not { } box)
        {
            Interlocked.CompareExchange(ref backend.CopyBandwidth, new StrongBox<double>(double.NaN), null);
            box = backend.CopyBandwidth!;
        }

        lock (box)
        {
            if (double.IsNaN(box.Value))
            {
                box.Value = MeasureBandwidth(backend);
            }

            return box.Value;
        }
    }

    internal static double MeasureBandwidth(Backend backend)
    {
        long free = backend.AvailableMemory() ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        long limit = Math.Min(free / 8, (long)int.MaxValue * sizeof(float));
        double previous = 0, rate = 0;
        for (long bytes = 16L << 20; 2 * bytes <= limit; bytes *= 2)
        {
            int n = (int)(bytes / sizeof(float));
            var x = backend.Allocate(n, zeroed: true);
            var y = backend.Allocate(n, zeroed: false);
            try
            {
                backend.Copy(x, y, n);
                backend.Synchronize();
                double best = double.MaxValue;
                for (int i = 0; i < 3; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    backend.Copy(x, y, n);
                    backend.Synchronize();
                    best = Math.Min(best, Stopwatch.GetElapsedTime(start).TotalSeconds);
                }

                rate = 2.0 * bytes / Math.Max(best, 1e-9) / 1e9;
            }
            finally
            {
                x.Release();
                y.Release();
            }

            if (previous > 0 && rate >= 0.9 * previous)
            {
                break;                                                       // past the caches: the rate holds
            }

            previous = rate;
        }

        return rate;
    }

    // A number as the tables show it, the same on every machine.
    internal static string Text(double value) => value.ToString(Math.Abs(value) >= 100 ? "0" : "0.###", CultureInfo.InvariantCulture);
}

internal sealed class BandwidthProbe : IProfileProbe
{
    public string Name => "bandwidth";

    public string Summary => "the device's memory bandwidth as copies through it measure it, once per device before its first run: the ceiling of a rate of bytes read";

    public bool Intrusive => false;

    public bool Watched => false;                                           // its copies would run inside a watched command

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        double rate = ProfileProbes.Bandwidth(run.Device.Backend);
        return () =>
        {
            if (rate > 0)
            {
                run.Record("device bandwidth", rate, "GB/s");
            }
        };
    }
}

// The kernel choices measured during a run (TuningCompleted, at TelemetryLevel.Devices): count, candidates and time by
// device and operation. Not intrusive: the event is published once per shape class, when the device has measured.
internal sealed class TuningProbe : IProfileProbe
{
    public string Name => "tuning";

    public string Summary => "the kernel choices the devices measured in the run (shape classes met for the first time): count and time by operation and device";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var hook = new TuningSums();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            lock (hook)
            {
                var rows = hook.Sums.OrderByDescending(t => t.Ms).ThenBy(t => t.Operation, StringComparer.Ordinal).ToList();
                run.Record("tunings", rows.Sum(t => t.Count));
                run.Record("tuning time", hook.OuterMs, "ms");
                run.Record("tuned operations", rows.Count);
                if (rows.Count > 0)
                {
                    run.Add(new ProfileTable("tuning", ["device", "operation", "tunings", "nested", "candidates", "ms", "share"],
                        [.. rows.Select(t => (IReadOnlyList<string>)[t.Device, t.Operation, ProfileProbes.Text(t.Count), ProfileProbes.Text(t.Nested), ProfileProbes.Text(t.Candidates),
                            ProfileProbes.Text(t.Ms), ProfileProbes.Text(hook.OuterMs > 0 ? 100 * t.Ms / hook.OuterMs : 0) + "%"])]));
                }
            }
        };
    }

    private sealed class TuningSums : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        // Each device's operation in the order first measured, with its sums (walked: measurements are few).
        public List<(string Device, string Operation, long Count, long Nested, long Candidates, double Ms)> Sums { get; } = [];

        // The time of the measurements not inside another's (a nested one's time lies within its outer one's).
        public double OuterMs { get; private set; }

        public void OnTuning(in TuningCompleted e)
        {
            lock (this)
            {
                int at = 0;
                while (at < Sums.Count && !(string.Equals(Sums[at].Device, e.Device, StringComparison.Ordinal) && string.Equals(Sums[at].Operation, e.Operation, StringComparison.Ordinal)))
                {
                    at++;
                }

                if (at == Sums.Count)
                {
                    Sums.Add((e.Device, e.Operation, 0, 0, 0, 0));
                }

                double ms = e.Duration.TotalMilliseconds;
                var sum = Sums[at];
                Sums[at] = (sum.Device, sum.Operation, sum.Count + 1, sum.Nested + (e.Nested ? 1 : 0), sum.Candidates + e.Candidates, sum.Ms + ms);
                OuterMs += e.Nested ? 0 : ms;
            }
        }
    }
}

// The host fallbacks of a run: the run's device's counts by operation (Kernels.HostCallsByOperation, counted while the
// probe listens at TelemetryLevel.Devices) and the first fallback of an operation on any other device (HostFallback).
// Not intrusive: a fallback is counted where it happens, nothing is traced.
internal sealed class FallbacksProbe : IProfileProbe
{
    public string Name => "fallbacks";

    public string Summary => "the operations run through the host fallback (operands copied to the CPU and back): calls by operation";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var backend = run.Device.Backend;
        var hook = new FirstFallbacks();
        var subscription = Telemetry.Subscribe(hook);                      // counting by operation starts with it
        long calls = Operations.Kernels.HostCalls(backend);
        var before = Operations.Kernels.HostCallsByOperation(backend);
        return () =>
        {
            long total = Operations.Kernels.HostCalls(backend) - calls;
            var after = Operations.Kernels.HostCallsByOperation(backend);
            subscription.Dispose();
            // Why: the device's kernels unavailable as a whole (IKernelAvailability), else no kernel of its own for it.
            string own = total > 0 && (backend as IKernelAvailability)?.KernelsUnavailable() is { } off ? $"kernels unavailable: {off}" : "no kernel of its own";
            var rows = after.Select(c => (Device: backend.Kind, Operation: c.Key, Calls: c.Value - before.GetValueOrDefault(c.Key)))
                .Where(c => c.Calls > 0).OrderByDescending(c => c.Calls).ThenBy(c => c.Operation, StringComparer.Ordinal)
                .Select(c => (c.Device, c.Operation, Calls: ProfileProbes.Text(c.Calls), Why: own)).ToList();
            lock (hook)
            {
                // Another device's first fallback of an operation: its count is that device's, not watched here.
                rows.AddRange(hook.Seen.Where(f => f.Device != backend.Kind)
                    .Select(f => (f.Device, f.Operation, Calls: "first", Why: f.Why is { } why ? $"kernels unavailable: {why}" : "no kernel of its own")));
            }

            run.Record("fallback calls", total, "calls");
            run.Record("fallback operations", rows.Count);
            if (rows.Count > 0)
            {
                run.Add(new ProfileTable("host fallbacks", ["device", "operation", "calls", "why"], [.. rows.Select(r => (IReadOnlyList<string>)[r.Device, r.Operation, r.Calls, r.Why])]));
            }
        };
    }

    private sealed class FirstFallbacks : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public List<(string Device, string Operation, string? Why)> Seen { get; } = [];

        public void OnHostFallback(in HostFallback e)
        {
            lock (this)
            {
                Seen.Add((e.Device, e.Operation, e.KernelsUnavailable));
            }
        }
    }
}

// The graph recordings that failed in a run (GraphRecordingFailed, at TelemetryLevel.Devices): count by device, work and
// reason. Not intrusive: the event is published where a recording fails, nothing is traced.
internal sealed class GraphsProbe : IProfileProbe
{
    public string Name => "graphs";

    public string Summary => "the graph recordings that failed (the work ran as ordinary steps instead): count by device, work and reason";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var hook = new FailedRecordings();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            lock (hook)
            {
                var rows = hook.Counts.OrderByDescending(f => f.Times).ThenBy(f => f.Reason, StringComparer.Ordinal).ToList();
                run.Record("graph recordings failed", rows.Sum(f => f.Times));
                if (rows.Count > 0)
                {
                    run.Add(new ProfileTable("graph recordings failed", ["device", "work", "times", "reason"],
                        [.. rows.Select(f => (IReadOnlyList<string>)[f.Device, f.Work, ProfileProbes.Text(f.Times), f.Reason])]));
                }
            }
        };
    }

    private sealed class FailedRecordings : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        // Each device, work and reason in the order first failed, with its count (walked: failures are few).
        public List<(string Device, string Work, string Reason, long Times)> Counts { get; } = [];

        public void OnGraphRecordingFailed(in GraphRecordingFailed e)
        {
            lock (this)
            {
                int at = 0;
                while (at < Counts.Count && !(string.Equals(Counts[at].Device, e.Device, StringComparison.Ordinal) && string.Equals(Counts[at].Work, e.Work, StringComparison.Ordinal)
                                              && string.Equals(Counts[at].Reason, e.Reason, StringComparison.Ordinal)))
                {
                    at++;
                }

                if (at == Counts.Count)
                {
                    Counts.Add((e.Device, e.Work, e.Reason, 0));
                }

                Counts[at] = Counts[at] with { Times = Counts[at].Times + 1 };
            }
        }
    }
}

// The stages of reading an answer (InferenceStage) at TelemetryLevel.Stages, which waits for nothing (unlike the
// Inference level, whose Predict events wait for the device): each stage's events, counts, rows, pieces, time and bytes.
internal sealed class InferenceProbe : IProfileProbe
{
    // Each stage's name in values and tables ("decode chunk"), made once.
    private static readonly string[] StageNames = [.. Enum.GetValues<InferenceStageKind>().Select(k =>
        string.Concat(k.ToString().Select((c, i) => char.IsUpper(c) && i > 0 ? " " + char.ToLowerInvariant(c) : char.ToLowerInvariant(c).ToString())))];

    public string Name => "inference";

    public string Summary => "the stages of reading an answer without waiting for the device: the prompt's passes and their pieces, decoding chunks, "
                             + "encoders, caches and graphs: events, tokens, time and rates";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    private static string StageName(InferenceStageKind stage) => (int)stage < StageNames.Length ? StageNames[(int)stage] : stage.ToString();

    public Action Begin(ProfileRun run)
    {
        var hook = new StageSums();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            lock (hook)
            {
                var sums = hook.Stages().ToList();
                double total = sums.Sum(v => v.Sum.Ms);
                foreach (var (stage, sum) in sums)
                {
                    string name = StageName(stage);
                    run.Record(string.Create(CultureInfo.InvariantCulture, $"{name} time"), sum.Ms, "ms");
                    run.Record(string.Create(CultureInfo.InvariantCulture, $"{name} events"), sum.Events);
                    run.Record(string.Create(CultureInfo.InvariantCulture, $"{name} count"), sum.Count);
                }

                if (hook.Seen(InferenceStageKind.Prefill) is { } prefill)
                {
                    run.Record("prefill pieces", prefill.Pieces);
                    run.Record("prompt rate", prefill.Ms > 0 ? prefill.Count / (prefill.Ms / 1000) : 0, "tok/s");
                }

                if (hook.Seen(InferenceStageKind.DecodeChunk) is { } decode)
                {
                    run.Record("decode rate", decode.Ms > 0 ? decode.Count / (decode.Ms / 1000) : 0, "tok/s");
                }

                if (sums.Count > 0)
                {
                    run.Add(new ProfileTable("inference stages", ["stage", "events", "count", "rows", "pieces", "piece size", "ms", "MB", "share"],
                        [.. sums.OrderByDescending(s => s.Sum.Ms).Select(s => (IReadOnlyList<string>)[StageName(s.Stage), ProfileProbes.Text(s.Sum.Events), ProfileProbes.Text(s.Sum.Count),
                            ProfileProbes.Text(s.Sum.Rows), ProfileProbes.Text(s.Sum.Pieces), s.Sum.PieceSize > 0 ? ProfileProbes.Text(s.Sum.PieceSize) : "", ProfileProbes.Text(s.Sum.Ms),
                            s.Sum.Bytes > 0 ? ProfileProbes.Text(s.Sum.Bytes / 1048576.0) : "", ProfileProbes.Text(total > 0 ? 100 * s.Sum.Ms / total : 0) + "%"])]));
                }
            }
        };
    }

    private sealed class StageSums : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Stages;

        // Per stage, by its number (grown for a number past the kinds named): events, what they count, the most rows read
        // together, the pieces, the largest piece, ms, bytes. A stage with no event has none.
        private (long Events, long Count, int Rows, long Pieces, int PieceSize, double Ms, long Bytes)[] _sums = new (long, long, int, long, int, double, long)[StageNames.Length];

        // The stages seen, in their order, with their sums.
        public IEnumerable<(InferenceStageKind Stage, (long Events, long Count, int Rows, long Pieces, int PieceSize, double Ms, long Bytes) Sum)> Stages()
        {
            for (int i = 0; i < _sums.Length; i++)
            {
                if (_sums[i].Events > 0)
                {
                    yield return ((InferenceStageKind)i, _sums[i]);
                }
            }
        }

        // The sums of `stage`, or null when none was seen.
        public (long Events, long Count, int Rows, long Pieces, int PieceSize, double Ms, long Bytes)? Seen(InferenceStageKind stage) =>
            (uint)stage < (uint)_sums.Length && _sums[(int)stage].Events > 0 ? _sums[(int)stage] : null;

        public void OnInferenceStage(in InferenceStage e)
        {
            if ((int)e.Stage < 0)
            {
                return;                                             // no such stage
            }

            lock (this)
            {
                if ((int)e.Stage >= _sums.Length)
                {
                    Array.Resize(ref _sums, (int)e.Stage + 1);
                }

                ref var s = ref _sums[(int)e.Stage];
                s = (s.Events + 1, s.Count + e.Count, Math.Max(s.Rows, e.Rows), s.Pieces + e.Pieces, Math.Max(s.PieceSize, e.PieceSize),
                    s.Ms + e.Duration.TotalMilliseconds, s.Bytes + e.Bytes);
            }
        }
    }
}

// The stages of reading an answer (InferenceStage events) in a run: each stage's time, count and bytes summed, and the
// device's peak above the run's start when the encoder ends (its activations and output). Intrusive: listening at the
// Inference level makes Module.Predict wait for the device.
internal sealed class StagesProbe : IProfileProbe
{
    public string Name => "stages";

    public string Summary => "the stages of reading an answer (image decode and transforms, encoder, cache allocations, prefill, decoding chunks, graph "
                             + "captures): time, counts and MB each, and the device's peak above the run's start when the encoder ends";

    public bool Intrusive => true;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var backend = run.Device.Backend;

        // Blocks of tensors already unreachable go back first: freed by the finalizer during the run, they would lower
        // what is in use below the start and the encoder's peak above it with it.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        backend.ResetPeakMemoryUsage();
        var hook = new StageSums(backend, backend.GetMemoryUsage().InUse);
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            lock (hook)
            {
                foreach (var (stage, (ms, count, bytes)) in hook.Stages())
                {
                    run.Record(string.Create(CultureInfo.InvariantCulture, $"{stage} time"), ms, "ms");
                    run.Record(string.Create(CultureInfo.InvariantCulture, $"{stage} count"), count);
                    if (bytes > 0)
                    {
                        run.Record(string.Create(CultureInfo.InvariantCulture, $"{stage} size"), bytes / 1048576.0, "MB");
                    }
                }

                if (hook.EncoderPeak is { } peak)
                {
                    run.Record("encoder peak above start", peak / 1048576.0, "MB");
                }
            }
        };
    }

    private sealed class StageSums(Backend backend, long startInUse) : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Inference;

        // Per stage, by its number (grown for a number past the kinds named): whether one was seen, ms, count, bytes.
        private (bool Seen, double Ms, long Count, long Bytes)[] _sums = new (bool, double, long, long)[Enum.GetValues<InferenceStageKind>().Length];

        public long? EncoderPeak { get; private set; }

        // The stages seen, in their order, with their sums.
        public IEnumerable<(InferenceStageKind Stage, (double Ms, long Count, long Bytes) Sum)> Stages()
        {
            for (int i = 0; i < _sums.Length; i++)
            {
                if (_sums[i].Seen)
                {
                    yield return ((InferenceStageKind)i, (_sums[i].Ms, _sums[i].Count, _sums[i].Bytes));
                }
            }
        }

        public void OnInferenceStage(in InferenceStage e)
        {
            if ((int)e.Stage < 0)
            {
                return;                                             // no such stage
            }

            lock (this)
            {
                if ((int)e.Stage >= _sums.Length)
                {
                    Array.Resize(ref _sums, (int)e.Stage + 1);
                }

                ref var s = ref _sums[(int)e.Stage];
                s = (true, s.Ms + e.Duration.TotalMilliseconds, s.Count + e.Count, s.Bytes + e.Bytes);
                if (e.Stage == InferenceStageKind.Encoder)
                {
                    EncoderPeak = Math.Max(EncoderPeak ?? 0, backend.GetMemoryUsage().Peak - startInUse);
                }
            }
        }
    }
}

// Time per operation (by name, direction and output shape) and per layer (by type and depth), from the telemetry's
// operation and layer events, the device waited for before each measurement so the times are execution times.
// Intrusive: that waiting changes the run's time. A key is stored once per new operation and shape (no string per call).
internal sealed class TimingsProbe : IProfileProbe
{
    public string Name => "timings";

    public string Summary => "the time of every operation by name and output shape, and of every layer by type and depth, the device waited for at each";

    public bool Intrusive => true;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        bool synchronize = Telemetry.SynchronizeForTiming;
        Telemetry.SynchronizeForTiming = true;
        var hook = new TimingSums();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            Telemetry.SynchronizeForTiming = synchronize;
            lock (hook)
            {
                var operations = hook.Operations().OrderByDescending(o => o.Ms).ThenBy(o => o.Key.Operation, StringComparer.Ordinal).ToList();
                var layers = hook.Layers().OrderByDescending(l => l.Ms).ThenBy(l => l.Type, StringComparer.Ordinal).ThenBy(l => l.Depth).ToList();
                double total = operations.Sum(o => o.Ms);
                run.Record("operation time", total, "ms");
                run.Record("operation calls", operations.Sum(o => o.Calls), "calls");
                run.Record("operation shapes", operations.Count);
                run.Record("layer calls", layers.Sum(l => l.Calls), "calls");
                run.Add(new ProfileTable("operation timings", ["operation", "shape", "calls", "ms", "share"],
                    [.. operations.Select(o => (IReadOnlyList<string>)[o.Key.Backward ? o.Key.Operation + " (backward)" : o.Key.Operation, Tensor.FormatShape(o.Key.Shape),
                        ProfileProbes.Text(o.Calls), ProfileProbes.Text(o.Ms), ProfileProbes.Text(total > 0 ? 100 * o.Ms / total : 0) + "%"])]));
                run.Add(new ProfileTable("layer timings", ["layer", "depth", "calls", "ms"],
                    [.. layers.Select(l => (IReadOnlyList<string>)[l.Type, ProfileProbes.Text(l.Depth), ProfileProbes.Text(l.Calls), ProfileProbes.Text(l.Ms)])]));
            }
        };
    }

    // An operation by name, direction and output shape (the shape compared by its values).
    private readonly record struct OperationKey(string Operation, bool Backward, int[] Shape);

    // The sums by key in the order each key was first met (as a table by key holds them), each call's time added in the order
    // the calls came. A key is found by halving the keys sorted (each with its place), a new key put in order; before that
    // search, the keys met lately sit in a fixed array of places by the key's bits (its name's object, its direction, its
    // shape's dimensions; a layer's type's object and depth): a slot holding another key is searched again and takes this one.
    private sealed class TimingSums : ITelemetryHook
    {
        private const int RecentBits = 14;

        private readonly List<(OperationKey Key, long Calls, double Ms)> _operations = [];
        private readonly List<(OperationKey Key, int At)> _operationsByKey = [];
        private readonly int[] _recentOperations = new int[1 << RecentBits];   // a place one more, 0 an empty slot

        private readonly List<(string Type, int Depth, long Calls, double Ms)> _layers = [];
        private readonly List<(string Type, int Depth, int At)> _layersByKey = [];
        private readonly int[] _recentLayers = new int[1 << RecentBits];

        public TelemetryLevel Levels => TelemetryLevel.Operations | TelemetryLevel.Layers;

        // Each operation's calls and time, in the order first met.
        public IReadOnlyList<(OperationKey Key, long Calls, double Ms)> Operations() => _operations;

        // Each layer's calls and time by type and depth, in the order first met.
        public IReadOnlyList<(string Type, int Depth, long Calls, double Ms)> Layers() => _layers;

        public void OnOperation(in OperationCompleted e)
        {
            uint bits = ((uint)RuntimeHelpers.GetHashCode(e.Operation) * 0x9E3779B1u) ^ (e.Backward ? 0x85EBCA77u : 0u);
            foreach (int d in e.Shape)
            {
                bits = (bits ^ (uint)d) * 0x9E3779B1u;
            }

            lock (this)
            {
                ref int slot = ref _recentOperations[bits >> (32 - RecentBits)];
                int at = slot - 1;
                if (at < 0 || !Same(_operations[at].Key, e))
                {
                    at = FindOperation(e);
                    slot = at + 1;
                }

                ref var sum = ref System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_operations)[at];
                sum = (sum.Key, sum.Calls + 1, sum.Ms + e.Duration.TotalMilliseconds);
            }
        }

        public void OnLayerForward(in LayerForward e)
        {
            uint bits = (((uint)RuntimeHelpers.GetHashCode(e.LayerType) * 0x9E3779B1u) ^ (uint)e.Depth) * 0x9E3779B1u;
            lock (this)
            {
                ref int slot = ref _recentLayers[bits >> (32 - RecentBits)];
                int at = slot - 1;
                if (at < 0 || _layers[at].Depth != e.Depth || !string.Equals(_layers[at].Type, e.LayerType, StringComparison.Ordinal))
                {
                    at = FindLayer(e);
                    slot = at + 1;
                }

                ref var sum = ref System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_layers)[at];
                sum = (sum.Type, sum.Depth, sum.Calls + 1, sum.Ms + e.Duration.TotalMilliseconds);
            }
        }

        private static bool Same(OperationKey key, in OperationCompleted e) =>
            key.Backward == e.Backward && string.Equals(key.Operation, e.Operation, StringComparison.Ordinal) && key.Shape.AsSpan().SequenceEqual(e.Shape);

        private static int Compare(OperationKey key, in OperationCompleted e)
        {
            int c = string.CompareOrdinal(key.Operation, e.Operation);
            if (c == 0)
            {
                c = key.Backward.CompareTo(e.Backward);
            }

            return c != 0 ? c : key.Shape.AsSpan().SequenceCompareTo(e.Shape);
        }

        // The place of `e`'s key among the sums, a new key's sum added (its own copy of the shape: the key must not change
        // with a reused array).
        private int FindOperation(in OperationCompleted e)
        {
            var keys = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_operationsByKey);
            int lo = 0, hi = keys.Length - 1;
            while (lo <= hi)
            {
                int mid = lo + ((hi - lo) >> 1);
                int c = Compare(keys[mid].Key, e);
                if (c == 0)
                {
                    return keys[mid].At;
                }

                if (c < 0)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            var key = new OperationKey(e.Operation, e.Backward, [.. e.Shape]);
            _operations.Add((key, 0, 0));
            _operationsByKey.Insert(lo, (key, _operations.Count - 1));
            return _operations.Count - 1;
        }

        private int FindLayer(in LayerForward e)
        {
            var keys = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_layersByKey);
            int lo = 0, hi = keys.Length - 1;
            while (lo <= hi)
            {
                int mid = lo + ((hi - lo) >> 1);
                int c = string.CompareOrdinal(keys[mid].Type, e.LayerType);
                if (c == 0)
                {
                    c = keys[mid].Depth.CompareTo(e.Depth);
                }

                if (c == 0)
                {
                    return keys[mid].At;
                }

                if (c < 0)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            _layers.Add((e.LayerType, e.Depth, 0, 0));
            _layersByKey.Insert(lo, (e.LayerType, e.Depth, _layers.Count - 1));
            return _layers.Count - 1;
        }
    }
}

internal sealed class CpuProbe : IProfileProbe
{
    public string Name => "cpu";

    public string Summary => "the process's processor time and the cores it kept busy";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var process = Process.GetCurrentProcess();
        var before = process.TotalProcessorTime;
        long start = Stopwatch.GetTimestamp();
        return () =>
        {
            double wall = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            process.Refresh();
            double cpu = (process.TotalProcessorTime - before).TotalMilliseconds;
            run.Record("cpu", cpu, "ms");
            run.Record("cores busy", wall > 0 ? cpu / wall : 0, "cores");
            process.Dispose();
        };
    }
}

internal sealed class HeapProbe : IProfileProbe
{
    public string Name => "heap";

    public string Summary => "the managed heap: bytes allocated, collections of each generation, time paused";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        var paused = GC.GetTotalPauseDuration();
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        return () =>
        {
            run.Record("allocated", (GC.GetTotalAllocatedBytes(precise: true) - allocated) / 1048576.0, "MB");
            run.Record("gc0", GC.CollectionCount(0) - gen0);
            run.Record("gc1", GC.CollectionCount(1) - gen1);
            run.Record("gc2", GC.CollectionCount(2) - gen2);
            run.Record("gc pause", (GC.GetTotalPauseDuration() - paused).TotalMilliseconds, "ms");
        };
    }
}

internal sealed class JitProbe : IProfileProbe
{
    public string Name => "jit";

    public string Summary => "the methods the .NET JIT compiled on every thread: time compiling, methods, IL";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var time = System.Runtime.JitInfo.GetCompilationTime(currentThread: false);
        long methods = System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: false);
        long il = System.Runtime.JitInfo.GetCompiledILBytes(currentThread: false);
        return () =>
        {
            run.Record("jit time", (System.Runtime.JitInfo.GetCompilationTime(currentThread: false) - time).TotalMilliseconds, "ms");
            run.Record("jit methods", System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: false) - methods);
            run.Record("jit IL", (System.Runtime.JitInfo.GetCompiledILBytes(currentThread: false) - il) / 1024.0, "KB");
        };
    }
}

internal sealed class MemoryProbe : IProfileProbe
{
    public string Name => "memory";

    public string Summary => "the device's memory in use, cached and at its peak, and the process's working set and peak";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var backend = run.Device.Backend;
        backend.ResetPeakMemoryUsage();
        var last = new LastStage(backend);                               // the figures while the model is held: at each stage's end
        var subscription = Telemetry.Subscribe(last);
        return () =>
        {
            subscription.Dispose();
            var usage = backend.GetMemoryUsage();
            run.Record("device in use", usage.InUse / 1048576.0, "MB");
            run.Record("device cached", usage.Cached / 1048576.0, "MB");
            run.Record("device peak", usage.Peak / 1048576.0, "MB");
            run.Record("device largest block", usage.Largest / 1048576.0, "MB");
            RecordDevice("", usage, backend.FreeMemory());
            if (last.Read() is { } atStage)
            {
                RecordDevice(" at the last stage", atStage.Usage, atStage.Free);
            }

            using var process = Process.GetCurrentProcess();
            run.Record("process", process.WorkingSet64 / 1048576.0, "MB");
            run.Record("process peak", process.PeakWorkingSet64 / 1048576.0, "MB");
        };

        // The figures read at one moment: system memory the device holds, and what its driver has free and what neither
        // holds (the driver's context, its loaded kernels, other programs).
        void RecordDevice(string suffix, MemoryUsage usage, long? free)
        {
            if (suffix.Length > 0)
            {
                run.Record("device in use" + suffix, usage.InUse / 1048576.0, "MB");
                run.Record("device cached" + suffix, usage.Cached / 1048576.0, "MB");
            }

            run.Record("device offloaded" + suffix, usage.Offloaded / 1048576.0, "MB");
            run.Record("host cached" + suffix, usage.HostCached / 1048576.0, "MB");
            run.Record("host staging" + suffix, usage.HostStaging / 1048576.0, "MB");
            if (free is { } available && backend.Hardware.MemoryBytes is { } total)
            {
                bool? pinned = backend.PinnedMemoryInFree;
                run.Record("device free" + suffix, available / 1048576.0, "MB");
                run.Record("device other" + suffix, Other(total, available, usage, pinned == true) / 1048576.0, "MB");
                if (suffix.Length == 0 && pinned is { } measured)
                {
                    run.Record("pinned in device free", measured ? 1 : 0);
                }
            }
        }
    }

    /// <summary>
    /// What neither the library nor the driver's free figure holds of a device's memory: its total less its free, the bytes
    /// in use and cached, and (where <paramref name="pinnedInFree"/>: pinning system memory lowers the driver's free) the
    /// pinned bytes the device holds (offloaded, kept for reuse, host staging), which are figures of their own.
    /// </summary>
    internal static long Other(long total, long free, MemoryUsage usage, bool pinnedInFree) =>
        Math.Max(0, total - free - usage.InUse - usage.Cached - (pinnedInFree ? usage.Offloaded + usage.HostCached + usage.HostStaging : 0));

    // The device's figures at the end of each stage of reading an answer (InferenceStage, at TelemetryLevel.Stages, which
    // waits for nothing), the last kept: what a command's model holds before the command releases it.
    private sealed class LastStage(Backend backend) : ITelemetryHook
    {
        private readonly Lock _gate = new();
        private (MemoryUsage Usage, long? Free)? _last;

        public TelemetryLevel Levels => TelemetryLevel.Stages;

        public void OnInferenceStage(in InferenceStage e)
        {
            var read = (backend.GetMemoryUsage(), backend.FreeMemory());
            lock (_gate)
            {
                _last = read;
            }
        }

        public (MemoryUsage Usage, long? Free)? Read()
        {
            lock (_gate)
            {
                return _last;
            }
        }
    }
}

internal sealed class OperationsProbe : IProfileProbe
{
    public string Name => "operations";

    public string Summary => "every operation called on the device and every host fallback, by operation";

    public bool Intrusive => true;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var trace = Operations.Kernels.Trace(run.Device.Backend);
        return () =>
        {
            trace.Dispose();
            var calls = Operations.Ops.All.Select(op => (op.Name, Calls: trace.Calls(op)))
                .Where(c => c.Calls > 0).OrderByDescending(c => c.Calls).ToList();
            var fallbacks = trace.HostCallsByOperation.OrderByDescending(f => f.Value).ToList();
            run.Record("operations", calls.Sum(c => c.Calls), "calls");
            run.Record("operation kinds", calls.Count);
            run.Record("host fallbacks", trace.HostCalls, "calls");
            run.Add(new ProfileTable("operations", ["operation", "calls"], [.. calls.Select(c => (IReadOnlyList<string>)[c.Name, ProfileProbes.Text(c.Calls)])]));
            if (fallbacks.Count > 0)
            {
                run.Add(new ProfileTable("host fallbacks", ["operation", "calls"], [.. fallbacks.Select(f => (IReadOnlyList<string>)[f.Key, ProfileProbes.Text(f.Value)])]));
            }
        };
    }
}

internal sealed class KernelsProbe : IProfileProbe
{
    public string Name => "kernels";

    public string Summary => "each kernel's launches, time and matrix-product rate, recorded graphs run step by step (devices that time their kernels, such as CUDA)";

    public bool Intrusive => true;

    public bool Supports(Device device) => device.Backend is IKernelProfiler;

    public Action Begin(ProfileRun run)
    {
        var profiler = (IKernelProfiler)run.Device.Backend;                   // Supports said it times its kernels
        var direct = ComputeGraph.RunStepsDirectly();                         // a graph's kernels are timed one by one too
        run.Device.Synchronize();
        profiler.StartProfile();
        return () =>
        {
            run.Device.Synchronize();
            direct.Dispose();
            var kernels = profiler.StopProfile()
                .Select(e => (Key: e.Name, e.Calls, Ms: e.Ticks * 1000.0 / Stopwatch.Frequency, e.Flops))
                .OrderByDescending(k => k.Ms).ToList();
            double total = kernels.Sum(k => k.Ms), productMs = kernels.Where(k => k.Flops > 0).Sum(k => k.Ms), flops = kernels.Sum(k => k.Flops);
            run.Record("kernel time", total, "ms");
            run.Record("launches", kernels.Sum(k => k.Calls));
            run.Record("matrix TFLOPS", productMs > 0 ? flops / (productMs * 1e9) : 0, "TFLOPS");
            run.Add(new ProfileTable("kernels", ["kernel", "calls", "ms", "share", "TFLOPS"],
                [.. kernels.Select(k => (IReadOnlyList<string>)[k.Key, ProfileProbes.Text(k.Calls), ProfileProbes.Text(k.Ms), ProfileProbes.Text(total > 0 ? 100 * k.Ms / total : 0) + "%", k.Flops > 0 && k.Ms > 0 ? ProfileProbes.Text(k.Flops / (k.Ms * 1e9)) : ""])]));
        };
    }
}
