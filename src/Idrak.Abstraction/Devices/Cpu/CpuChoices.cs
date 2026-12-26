// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Text;

namespace Idrak.Abstraction.Devices.Cpu;

/// <summary>
/// The CPU's measured choices kept per machine: each shape's candidate (a width of the float lanes, a lane of the
/// described lane), measured once with every candidate timed alike (<see cref="RoundTimes{TC}"/>, a tie within 3 % re-timed
/// head to head: <see cref="Pick{TC}"/>) and kept in a file of
/// this machine's own (the processor, its threads and the instruction sets the runtime runs with), so the next process
/// reads it instead of measuring again. The key holds the vector paths setting (IDRAK_CPU_VECTORS): a choice made under
/// one setting is never taken under another; and the code its candidates ran (CpuCode's fingerprint of their IL: a
/// variant of the shape's group), so a build whose candidates changed measures again while one whose candidates are as
/// they were reads it, and two builds run in turn each keep their own. A group keeps its <see cref="MostVariants"/> most
/// recently measured variants (each entry's time measured after its value). <c>IDRAK_TUNING_CACHE=0</c> keeps none
/// (measured each process); a path keeps them there. Every candidate gives the same bits, so a choice changes speed alone.
/// </summary>
internal static class CpuChoices
{
    private const string Magic = "idrak-cpu-choices 1";

    // Each measurement's settling and rounds on the error stream (IDRAK_TUNE_LOG=1, as the CUDA and Vulkan tuners log
    // theirs): where a choice's seconds go.
    private static readonly bool s_log = Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true";

    // The most rounds RoundTimes takes (fewer where settled first: TuneRounds): each candidate's median over them.
    private const int Rounds = 9;

    // RoundTimes' settling: every candidate in turns, at least SettleMs, then until two windows of about WindowMs take
    // the same time a pass within Agree and the runtime has compiled nothing for QuietMs (longer than .NET's tiering delay,
    // 100 ms with no new code compiled before the code in use is recompiled, so no candidate is timed as first compiled),
    // at most MaxSettleMs; all of it wall time.
    private const double SettleMs = 100, QuietMs = 250, MaxSettleMs = 2000, WindowMs = 25, Agree = 0.02;

    // A tie (Pick): a candidate whose median is within 3 % of the fastest's (the owner's tie rule), re-timed head to head
    // over HeadToHeadRounds rounds.
    private const double TieMargin = 0.97;
    private const int HeadToHeadRounds = 8;

    // A round's run of a candidate at least this long (its calls repeated, every candidate the same number of times).
    private const double SampleMs = 0.05;

    /// <summary>
    /// The variants (codes, builds) a group keeps, the most recently measured (<see cref="ComputeResources.TuningBuildsKept"/>,
    /// IDRAK_TUNING_KEEP: 4 by default).
    /// </summary>
    internal static int MostVariants => ComputeResources.TuningBuildsKept;

    private static readonly ConcurrentDictionary<string, string> s_kept = new(StringComparer.Ordinal);
    private static readonly Lock s_gate = new();
    private static volatile bool s_loaded;

    /// <summary>What the choices apply to: the processor, its threads, the architecture, the runtime and the instruction sets it runs with.</summary>
    public static string Identity { get; } = MakeIdentity();

    private static string MakeIdentity()
    {
        var cpu = CpuInfo.Current;
        var sets = new StringBuilder();
        foreach (var (name, on) in new (string, bool)[]
                 {
                     ("avx512f", Avx512F.IsSupported), ("avx2", Avx2.IsSupported), ("fma", Fma.IsSupported), ("avxvnni", AvxVnni.IsSupported),
                     ("advsimd", AdvSimd.IsSupported), ("dp", Dp.IsSupported), ("v512", Vector512.IsHardwareAccelerated),
                     ("v256", Vector256.IsHardwareAccelerated), ("v128", Vector128.IsHardwareAccelerated),
                 })
        {
            sets.Append(on ? name : "no-" + name).Append(' ');
        }

        return string.Create(CultureInfo.InvariantCulture,
            $"{(cpu.Model.Length > 0 ? cpu.Model : "unnamed processor")}; {Environment.ProcessorCount} threads; {RuntimeInformation.ProcessArchitecture}; {RuntimeInformation.FrameworkDescription}; {sets.ToString().TrimEnd()}");
    }

    /// <summary>The file this machine's choices are kept in, or null when none are kept (IDRAK_TUNING_CACHE=0).</summary>
    public static string? FilePath
    {
        get
        {
            string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
            if (TuningFiles.IsOff(setting))
            {
                return null;
            }

            string folder = !string.IsNullOrWhiteSpace(setting) && !setting.Trim().Equals("1", StringComparison.Ordinal)
                && !setting.Trim().Equals("on", StringComparison.OrdinalIgnoreCase) && !setting.Trim().Equals("true", StringComparison.OrdinalIgnoreCase)
                ? Path.Combine(Path.GetFullPath(setting.Trim()), "cpu")
                : Path.Combine(ComputeResources.CacheFolder, "tuning", "cpu");
            string hash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(Identity)))[..16];
            return Path.Combine(folder, "choices-" + hash + ".txt");
        }
    }

    /// <summary>
    /// The kept choice of <paramref name="group"/> (a shape, with the vector paths setting and the threads in it) under
    /// <paramref name="variant"/> (what its candidates were: "c" and CpuCode's fingerprint), if any.
    /// </summary>
    public static bool TryGet(string group, string variant, out string value)
    {
        EnsureLoaded();
        if (s_kept.TryGetValue(group + " " + variant, out var entry))
        {
            int tab = entry.IndexOf('\t', StringComparison.Ordinal);
            value = tab < 0 ? entry : entry[..tab];
            return true;
        }

        value = "";
        return false;
    }

    /// <summary>
    /// Keeps <paramref name="value"/> for <paramref name="group"/> under <paramref name="variant"/>: here, and in this
    /// machine's file when one is kept, with the time it was measured; the group's variants past the
    /// <see cref="MostVariants"/> most recent are dropped.
    /// </summary>
    public static void Keep(string group, string variant, string value)
    {
        EnsureLoaded();
        string key = group + " " + variant, entry = value + "\t" + DateTime.UtcNow.Ticks.ToString(CultureInfo.InvariantCulture);
        s_kept[key] = entry;
        if (FilePath is not { } file)
        {
            return;
        }

        try
        {
            using var held = TuningFiles.Lock(file);
            var entries = Read(file);
            entries[key] = entry;
            foreach (string old in Older(entries, group))
            {
                entries.Remove(old);
                s_kept.TryRemove(old, out _);
            }

            string temporary = file + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture) + ".tmp";
            var text = new StringBuilder();
            text.Append(Magic).Append('\n').Append(Identity).Append('\n');
            foreach (var (k, v) in entries.OrderBy(e => e.Key, StringComparer.Ordinal))
            {
                text.Append(k).Append('\t').Append(v).Append('\n');
            }

            File.WriteAllText(temporary, text.ToString(), new UTF8Encoding(false));
            File.Move(temporary, file, overwrite: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // A folder that cannot be written keeps the choice in this process alone.
        }
    }

    /// <summary>
    /// Keeps <paramref name="value"/> for <paramref name="group"/> under <paramref name="variant"/> in this process alone, never
    /// in the machine's file: an open tie's code (CpuBackend.TieEntry) while the pass re-times it; its decision is kept by
    /// <see cref="Keep"/>, as every decided choice is.
    /// </summary>
    public static void KeepHere(string group, string variant, string value)
    {
        EnsureLoaded();
        s_kept[group + " " + variant] = value + "\t" + DateTime.UtcNow.Ticks.ToString(CultureInfo.InvariantCulture);
    }

    // The group's variants (keys of its words and one more) past the MostVariants most recently measured.
    private static List<string> Older(Dictionary<string, string> entries, string group)
    {
        var variants = new List<(string Key, long Measured)>();
        foreach (var (key, entry) in entries)
        {
            if (key.Length > group.Length + 1 && key.StartsWith(group, StringComparison.Ordinal) && key[group.Length] == ' '
                && key.IndexOf(' ', group.Length + 1) < 0)
            {
                int tab = entry.IndexOf('\t', StringComparison.Ordinal);
                long measured = tab >= 0 && long.TryParse(entry.AsSpan(tab + 1), NumberStyles.None, CultureInfo.InvariantCulture, out long ticks) ? ticks : 0;
                variants.Add((key, measured));
            }
        }

        variants.Sort((a, b) => b.Measured.CompareTo(a.Measured) is var order and not 0 ? order : string.CompareOrdinal(a.Key, b.Key));
        return [.. variants.Skip(MostVariants).Select(v => v.Key)];
    }

    /// <summary>Forgets the choices read or made in this process (tests); the file stays.</summary>
    public static void Forget()
    {
        lock (s_gate)
        {
            s_kept.Clear();
            s_loaded = false;
        }

        CpuRetimes.Forget();                                               // the ties the pass re-times: measured anew
    }

    private static void EnsureLoaded()
    {
        if (s_loaded)
        {
            return;
        }

        lock (s_gate)
        {
            if (s_loaded)
            {
                return;
            }

            if (FilePath is { } file)
            {
                try
                {
                    foreach (var (k, v) in Read(file))
                    {
                        s_kept.TryAdd(k, v);
                    }
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    // An unreadable file: measured again.
                }
            }

            s_loaded = true;
        }
    }

    // A file's entries: none when it is missing, not a choices file, or another machine's.
    private static Dictionary<string, string> Read(string file)
    {
        var entries = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!File.Exists(file))
        {
            return entries;
        }

        string[] lines = File.ReadAllLines(file, Encoding.UTF8);
        if (lines.Length < 2 || lines[0] != Magic || lines[1] != Identity)
        {
            return entries;
        }

        for (int i = 2; i < lines.Length; i++)
        {
            int tab = lines[i].IndexOf('\t', StringComparison.Ordinal);
            if (tab > 0)
            {
                entries[lines[i][..tab]] = lines[i][(tab + 1)..];
            }
        }

        return entries;
    }

    /// <summary>Candidates of a choice, each run on the operands it is measured on.</summary>
    internal interface ICandidates
    {
        /// <summary>Runs candidate <paramref name="index"/> once.</summary>
        void Run(int index);
    }

    /// <summary>
    /// Every candidate timed alike, none against a holder and none given a head start: all run in turns until their times
    /// settle (at least <see cref="SettleMs"/>, then until two windows agree and the runtime has compiled nothing for
    /// <see cref="QuietMs"/>: a choice is measured at its first use, early in a process, and timed sooner its candidates
    /// run as first compiled; so timed, warmed once, a product's lane came out differently from process to process), then
    /// at most <see cref="Rounds"/> rounds, the candidates forwards in even rounds and backwards in odd ones, each one's run after an
    /// untimed one and repeated as often as the others' (enough that the fastest settled run fills
    /// <see cref="SampleMs"/>), each candidate's median over the rounds in ms a call. The rounds stop at an even count once
    /// every candidate's median is settled inside or outside Pick's tie within its measured spread, or once they have run
    /// their share of the tuning budget (<see cref="TuneRounds"/>). <see cref="Pick{TC}"/> chooses from them.
    /// <paramref name="settledQuiet"/>: a field of the candidates' owner (the width tuner's, the product tuner's), true once
    /// a measurement of its candidates settled with the runtime quiet in this process: their code is compiled as it runs
    /// (tiered up while it settled), so the owner's next measurement, at another shape, skips the wait for the runtime's quiet
    /// while its own thread compiles nothing during its settling (code it reaches anew is compiled there, and then the wait
    /// runs as before; another thread's compiles are not its code's), and settles for two windows rather than SettleMs (the
    /// processor kept busy by the measurements before). IDRAK_CPU_HIDE=tune.quiet: every measurement waits.
    /// </summary>
    public static double[] RoundTimes<TC>(ref TC candidates, int count, ref bool settledQuiet) where TC : struct, ICandidates
    {
        CpuRetimes.Measured();                                             // a pass's segment this runs inside is taken again
        bool known = settledQuiet && !CpuRetimes.QuietAlways, quietEnded = false;
        double fastest = double.MaxValue, window = 0, previous = double.NaN;
        int passes = 0;
        long compiled = System.Runtime.JitInfo.GetCompiledMethodCount(), ownCompiled = System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: true);
        long begun = System.Diagnostics.Stopwatch.GetTimestamp(), quietFrom = begun;
        for (int pass = 0; pass < 100_000; pass++)
        {
            long p0 = System.Diagnostics.Stopwatch.GetTimestamp();
            fastest = double.MaxValue;
            for (int c = 0; c < count; c++)
            {
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                candidates.Run(c);
                fastest = Math.Min(fastest, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
            }

            (window, passes) = (window + System.Diagnostics.Stopwatch.GetElapsedTime(p0).TotalMilliseconds, passes + 1);
            long now = System.Runtime.JitInfo.GetCompiledMethodCount();
            if (now != compiled)
            {
                (compiled, quietFrom) = (now, System.Diagnostics.Stopwatch.GetTimestamp());
            }

            double wall = System.Diagnostics.Stopwatch.GetElapsedTime(begun).TotalMilliseconds;
            if (wall >= MaxSettleMs)
            {
                break;
            }

            if (window < WindowMs)
            {
                continue;
            }

            double perPass = window / passes;
            bool ownQuiet = known && System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: true) == ownCompiled;
            bool quiet = ownQuiet || System.Diagnostics.Stopwatch.GetElapsedTime(quietFrom).TotalMilliseconds >= QuietMs;
            if (wall >= (ownQuiet ? 2 * WindowMs : SettleMs) && quiet && !double.IsNaN(previous) && Math.Abs(perPass - previous) <= Agree * previous)
            {
                quietEnded = true;
                break;
            }

            (previous, window, passes) = (perPass, 0, 0);
        }

        settledQuiet |= quietEnded;
        double settledMs = System.Diagnostics.Stopwatch.GetElapsedTime(begun).TotalMilliseconds, quietMs = System.Diagnostics.Stopwatch.GetElapsedTime(quietFrom).TotalMilliseconds;
        long timedFrom = System.Diagnostics.Stopwatch.GetTimestamp();
        var stop = TuneRounds.Settings();                                  // the timed rounds, from their start
        int calls = (int)Math.Clamp(Math.Ceiling(SampleMs / Math.Max(fastest, 1e-5)), 1, 64);
        var rounds = new double[count * Rounds];
        var scratch = new double[Rounds];
        var (low, high) = (new double[count], new double[count]);
        int taken = 0;
        string why = "";
        for (int r = 0; r < Rounds; r++)
        {
            for (int k = 0; k < count; k++)
            {
                int c = r % 2 == 0 ? k : count - 1 - k;
                candidates.Run(c);                                         // untimed
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                for (int i = 0; i < calls; i++)
                {
                    candidates.Run(c);
                }

                rounds[c * Rounds + r] = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds / calls;
            }

            taken = r + 1;
            if (TuneRounds.MayStop(taken, Rounds))
            {
                bool capped = stop.Capped;
                if (capped || TimesSettled(rounds, count, taken, stop, scratch, low, high))
                {
                    why = " " + stop.Why(capped);
                    break;
                }
            }
        }

        var times = new double[count];
        for (int c = 0; c < count; c++)
        {
            var own = rounds.AsSpan(c * Rounds, taken);
            own.Sort();
            times[c] = taken % 2 == 1 ? own[taken / 2] : (own[taken / 2 - 1] + own[taken / 2]) / 2;
        }

        if (s_log)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune cpu ({count} candidates, {calls} calls a timing): settled {settledMs:F0} ms ({(settledMs >= MaxSettleMs ? "at its most" : $"quiet {quietMs:F0} ms")}{(known ? ", its code settled before" : "")}), {taken} of {Rounds} rounds{why} {System.Diagnostics.Stopwatch.GetElapsedTime(timedFrom).TotalMilliseconds:F0} ms"));
        }

        return times;
    }

    // Whether RoundTimes' ranking is settled after `taken` rounds: every candidate's median time's interval (TuneRounds.Interval)
    // puts it inside Pick's tie (within TieMargin of the fastest) whatever the others' medians within theirs, or outside it
    // whatever they are (TuneRounds.Settled). `rounds` holds each candidate's times at its place times Rounds.
    private static bool TimesSettled(double[] rounds, int count, int taken, TuneRounds stop, double[] scratch, double[] low, double[] high)
    {
        for (int c = 0; c < count; c++)
        {
            rounds.AsSpan(c * Rounds, taken).CopyTo(scratch);
            if (!stop.Interval(scratch.AsSpan(0, taken), out low[c], out high[c]))
            {
                return false;
            }
        }

        return TuneRounds.Settled(low, high, TieMargin);
    }

    /// <summary>
    /// The candidate to keep from <paramref name="times"/> (<see cref="RoundTimes{TC}"/>): the fastest median, and where
    /// others come within 3 % of it (<see cref="TieMargin"/>) they tie, whatever their order, and are re-timed head to head
    /// (at most <see cref="HeadToHeadRounds"/> rounds, the tied forwards in even rounds and backwards in odd ones, each one's run
    /// after an untimed one and repeated as in the rounds; fewer where its leader settles within the measured spread or the
    /// rounds run their share of the tuning budget: <see cref="TuneRounds"/>); the least total wins by any amount (the
    /// owner's tie rule: neither the earlier candidate nor a lucky median settles a tie).
    /// </summary>
    public static int Pick<TC>(ref TC candidates, ReadOnlySpan<double> times, List<int>? tie = null) where TC : struct, ICandidates
    {
        tie?.Clear();
        int best = 0;
        for (int c = 1; c < times.Length; c++)
        {
            if (times[c] < times[best])
            {
                best = c;
            }
        }

        var tied = new List<int>();
        for (int c = 0; c < times.Length; c++)
        {
            if (times[best] >= TieMargin * times[c])
            {
                tied.Add(c);
            }
        }

        if (tied.Count < 2)
        {
            return best;
        }

        int calls = (int)Math.Clamp(Math.Ceiling(SampleMs / Math.Max(times[best], 1e-5)), 1, 64);
        long retimedFrom = System.Diagnostics.Stopwatch.GetTimestamp();
        var stop = TuneRounds.Settings();                                  // the head to head's rounds, from their start
        var totals = new double[tied.Count];
        var each = new double[tied.Count * HeadToHeadRounds];
        var scratch = new double[HeadToHeadRounds / 2 + 1];
        int taken = 0;
        string why = "";
        for (int r = 0; r < HeadToHeadRounds; r++)
        {
            for (int k = 0; k < tied.Count; k++)
            {
                int t = r % 2 == 0 ? k : tied.Count - 1 - k;
                candidates.Run(tied[t]);                                   // untimed
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                for (int i = 0; i < calls; i++)
                {
                    candidates.Run(tied[t]);
                }

                double ms = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                totals[t] += ms;
                each[t * HeadToHeadRounds + r] = ms;
            }

            taken = r + 1;
            if (TuneRounds.MayStop(taken, HeadToHeadRounds))
            {
                bool capped = stop.Capped;
                if (capped || stop.LeaderSettled(each, tied.Count, HeadToHeadRounds, taken, Least(totals), scratch))
                {
                    why = " " + stop.Why(capped);
                    break;
                }
            }
        }

        int won = Least(totals);
        if (s_log)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune cpu ({tied.Count} tied): re-timed head to head, {taken} of {HeadToHeadRounds} rounds{why} {System.Diagnostics.Stopwatch.GetElapsedTime(retimedFrom).TotalMilliseconds:F0} ms"));
        }

        if (tie is not null)
        {
            // The tie handed back (the winner first): its caller re-times it again inside the real pass (CpuRetimes).
            tie.Add(tied[won]);
            for (int t = 0; t < tied.Count; t++)
            {
                if (t != won)
                {
                    tie.Add(tied[t]);
                }
            }
        }

        return tied[won];
    }

    // The place of the least of `totals` (the first among equals).
    private static int Least(double[] totals)
    {
        int won = 0;
        for (int t = 1; t < totals.Length; t++)
        {
            if (totals[t] < totals[won])
            {
                won = t;
            }
        }

        return won;
    }
}
