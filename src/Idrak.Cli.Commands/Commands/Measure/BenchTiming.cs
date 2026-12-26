// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Cli.Commands.Measure;

/// <summary>
/// How a kernel benchmark warms up before it times a measurement (<c>idrak bench</c> without a model): warm-up rounds
/// of at least <see cref="Round"/> each run until the medians of the last <see cref="Rounds"/> rounds agree within
/// <see cref="Tolerance"/> and the last round compiled no method (the tiered JIT and on-stack replacement have
/// finished), or until <see cref="Budget"/> or <see cref="MaxCalls"/> is spent. Each is set by an option and an
/// environment variable (the option wins).
/// </summary>
/// <param name="Tolerance">How far apart the last rounds' medians may be, as a fraction of the smallest (0.05: 5%).</param>
/// <param name="Rounds">How many rounds in a row must agree.</param>
/// <param name="Round">The shortest round (a round is at least one call).</param>
/// <param name="Budget">The longest warm-up of one measurement; zero: no warm-up beyond the first (cold) call.</param>
/// <param name="MaxCalls">The most warm-up calls of one measurement.</param>
internal sealed record BenchSettle(double Tolerance, int Rounds, TimeSpan Round, TimeSpan Budget, int MaxCalls)
{
    /// <summary>The variable of <see cref="Tolerance"/>, in percent (<c>--settle</c>).</summary>
    public const string SettleVariable = "IDRAK_BENCH_SETTLE";

    /// <summary>The variable of <see cref="Rounds"/> (<c>--settle-rounds</c>).</summary>
    public const string RoundsVariable = "IDRAK_BENCH_SETTLE_ROUNDS";

    /// <summary>The variable of <see cref="Round"/> (<c>--warmup-round</c>).</summary>
    public const string RoundVariable = "IDRAK_BENCH_WARMUP_ROUND";

    /// <summary>The variable of <see cref="Budget"/> (<c>--warmup</c>).</summary>
    public const string BudgetVariable = "IDRAK_BENCH_WARMUP";

    /// <summary>The variable of <see cref="MaxCalls"/> (<c>--warmup-calls</c>).</summary>
    public const string CallsVariable = "IDRAK_BENCH_WARMUP_CALLS";

    /// <summary>5%, 3 rounds of at least 100 ms, at most 2 s or 100,000 calls (the time is the usual limit; the calls stay above three rounds of a 10 µs kernel).</summary>
    public static BenchSettle Default { get; } = new(0.05, 3, TimeSpan.FromMilliseconds(100), TimeSpan.FromSeconds(2), 100_000);
}

/// <summary>
/// How a model benchmark fills a device's choices before its timed runs (<c>idrak bench MODEL</c>): while the device
/// still re-times a measured choice's tie in the real step or pass (Backend.ChoicesOpen), the warm-up runs on, at most
/// <see cref="Rounds"/> rounds. A round is a whole generation while a tie takes its samples in decoding steps
/// (Backend.StepChoicesOpen); while only a prompt's ties are open it is the prompt alone (its pass and first token, no
/// decoding step), except every <see cref="FullEvery"/>-th such round in a row, which is whole. The fill stops before its
/// bound once <see cref="Stall"/> rounds in a row leave the device's open choices as they were (<see cref="FillStall"/>:
/// a tie the run never reaches, such as a decoding step's whose step does not replay in chunks with a mixture's experts
/// placed apart, would otherwise hold it to its bound). Each is set by an option and an environment variable (the option
/// wins).
/// </summary>
/// <param name="Rounds">The most rounds a fill adds (a bound on a device that never settles); 0: none.</param>
/// <param name="FullEvery">While only a prompt's ties are open, every this-many-th round in a row is a whole generation
/// (so a prompt's tie used only while decoding still gets its samples); 1: every round is whole.</param>
/// <param name="Stall">The rounds in a row that leave every open choice as it was (the same sites, nothing more taken or
/// timed) after which the fill stops; 0: it never stops for that.</param>
internal sealed record BenchFill(int Rounds, int FullEvery, int Stall)
{
    /// <summary>The variable of <see cref="Rounds"/> (<c>--fill-rounds</c>).</summary>
    public const string RoundsVariable = "IDRAK_BENCH_FILL_ROUNDS";

    /// <summary>The variable of <see cref="FullEvery"/> (<c>--fill-full-every</c>).</summary>
    public const string FullEveryVariable = "IDRAK_BENCH_FILL_FULL_EVERY";

    /// <summary>The variable of <see cref="Stall"/> (<c>--fill-stall</c>).</summary>
    public const string StallVariable = "IDRAK_BENCH_FILL_STALL";

    /// <summary>At most 1000 rounds, a whole generation every 32 rounds of the prompt alone, stopped after 3 rounds in a row that changed no open choice.</summary>
    public static BenchFill Default { get; } = new(1000, 32, 3);
}

/// <summary>
/// Whether a bench's fill still makes progress (<see cref="BenchFill.Stall"/>): each round's open choices as the device says
/// them (Backend.OpenChoices: each tie's site and how far it stands) against the round before; <see cref="Round"/> says to
/// stop once <paramref name="rounds"/> rounds in a row changed none (0: never).
/// </summary>
internal sealed class FillStall(int rounds)
{
    private string[]? _before;
    private int _still;

    /// <summary>The rounds in a row so far that left the open choices as they were.</summary>
    public int Still => _still;

    /// <summary>Notes a round's open choices; true where the fill should stop (that many rounds in a row changed nothing).</summary>
    public bool Round(IReadOnlyList<string> open)
    {
        _still = _before is not null && open.SequenceEqual(_before, StringComparer.Ordinal) ? _still + 1 : 0;
        _before = [.. open];
        return rounds > 0 && _still >= rounds;
    }
}

/// <summary>One timed measurement.</summary>
/// <param name="ColdMicros">The first call, in µs: what a first token pays (compiling methods, building and tuning kernels).</param>
/// <param name="Micros">The median of the timed calls after the warm-up, in µs.</param>
/// <param name="WarmupCalls">The warm-up calls between the first call and the timed ones.</param>
/// <param name="Settled">Whether the warm-up settled (false: it stopped at its budget or call limit).</param>
/// <param name="ColdJitMilliseconds">The time the JIT spent compiling during the first call, on every thread, in ms: the
/// part of <paramref name="ColdMicros"/> that is .NET compiling the call's path rather than the device's work.</param>
/// <param name="ColdJitMethods">The methods the JIT compiled during the first call, on every thread.</param>
/// <param name="AllocatedBytes">The managed bytes allocated per timed call, on every thread (a warm call of a decoding step's work should allocate none).</param>
internal readonly record struct BenchTime(double ColdMicros, double Micros, int WarmupCalls, bool Settled, double ColdJitMilliseconds = 0, long ColdJitMethods = 0,
    double AllocatedBytes = 0);

/// <summary>The kernel benchmarks' timing: the first call apart (cold), a warm-up until the timing settles, then the median.</summary>
internal static class BenchTiming
{
    /// <summary>
    /// The method's name, kept in saved results (<c>timing</c>) so <c>--compare</c> can tell results timed another way
    /// (saved before it, without the field: the mean of the calls after one warm-up call).
    /// </summary>
    public const string Method = "settled-median";

    /// <summary>The statistic of the timed calls, as the results name it.</summary>
    public const string Statistic = "median";

    /// <summary>
    /// Times <paramref name="run"/>: its first call alone (cold), then warm-up rounds until <paramref name="settle"/>
    /// says the timing settled, then the median of <paramref name="repeats"/> calls. Every call is timed alone, the
    /// device drained (<paramref name="drain"/>) before and after it; <paramref name="between"/> runs untimed before
    /// each call (resetting state the call changes, e.g. a cache's length).
    /// </summary>
    /// <param name="timestamp">The clock (default <see cref="Stopwatch.GetTimestamp"/>); a test passes a fake one.</param>
    /// <param name="ticksPerSecond">The clock's ticks per second (default <see cref="Stopwatch.Frequency"/>).</param>
    /// <param name="compiledMethods">The methods compiled so far in the process (default the JIT's count).</param>
    /// <param name="compilationTime">The time the JIT has spent compiling so far in the process (default the JIT's, every thread).</param>
    public static BenchTime Measure(Action run, Action drain, int repeats, BenchSettle settle, Action? between = null,
        Func<long>? timestamp = null, double ticksPerSecond = 0, Func<long>? compiledMethods = null, Func<TimeSpan>? compilationTime = null)
    {
        timestamp ??= Stopwatch.GetTimestamp;
        if (ticksPerSecond <= 0)
        {
            ticksPerSecond = Stopwatch.Frequency;
        }

        compiledMethods ??= static () => System.Runtime.JitInfo.GetCompiledMethodCount(currentThread: false);
        compilationTime ??= static () => System.Runtime.JitInfo.GetCompilationTime(currentThread: false);
        double Call()
        {
            between?.Invoke();
            drain();
            long start = timestamp();
            run();
            drain();
            return (timestamp() - start) * 1e6 / ticksPerSecond;
        }

        // The JIT's share of the first call: what it compiled (on every thread) while the call ran.
        long coldMethods = compiledMethods();
        var coldCompiling = compilationTime();
        double cold = Call();
        double coldJitMs = (compilationTime() - coldCompiling).TotalMilliseconds;
        coldMethods = compiledMethods() - coldMethods;
        int calls = 0;
        bool settled = false;
        double budget = settle.Budget.TotalSeconds * ticksPerSecond, round = settle.Round.TotalSeconds * ticksPerSecond;
        var medians = new List<double>();
        var times = new List<double>();
        long warmStart = timestamp();
        while (!settled && calls < settle.MaxCalls && timestamp() - warmStart < budget)
        {
            times.Clear();
            long compiled = compiledMethods(), roundStart = timestamp();
            do
            {
                times.Add(Call());
                calls++;
            }
            while (timestamp() - roundStart < round && calls < settle.MaxCalls);

            medians.Add(Median(times));
            settled = compiledMethods() == compiled && Agree(medians, settle.Rounds, settle.Tolerance);
        }

        times.Clear();
        int timed = Math.Max(1, repeats);
        times.EnsureCapacity(timed);                                         // no growth inside the measured calls
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        for (int i = 0; i < timed; i++)
        {
            times.Add(Call());
        }

        allocated = GC.GetTotalAllocatedBytes(precise: true) - allocated;
        return new BenchTime(cold, Median(times), calls, settled, coldJitMs, coldMethods, (double)allocated / timed);
    }

    /// <summary>Whether the last <paramref name="rounds"/> values lie within <paramref name="tolerance"/> of the smallest of them.</summary>
    public static bool Agree(IReadOnlyList<double> values, int rounds, double tolerance)
    {
        if (values.Count < Math.Max(1, rounds))
        {
            return false;
        }

        double low = double.MaxValue, high = double.MinValue;
        for (int i = values.Count - Math.Max(1, rounds); i < values.Count; i++)
        {
            low = Math.Min(low, values[i]);
            high = Math.Max(high, values[i]);
        }

        return high <= low * (1 + tolerance);
    }

    /// <summary>The median (the mean of the middle two for an even count); 0 for none. Sorts <paramref name="values"/>.</summary>
    public static double Median(List<double> values)
    {
        values.Sort();
        int n = values.Count;
        return n == 0 ? 0 : n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
    }
}
