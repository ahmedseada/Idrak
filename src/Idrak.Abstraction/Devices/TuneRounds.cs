// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// How many rounds a measurement takes, on every device (CUDA's, Vulkan's and HIP's TuneTiming.Choose and HeadToHead, the
/// CPU's CpuChoices.RoundTimes and Pick). A phase's rounds stop at an even count, so each candidate has run as often
/// before its reference as after it. They stop once the candidates' ranking is settled within their own measured spread
/// (<see cref="ComputeResources.TuningConfidence"/>), or once the timed phase has run its share of the tuning budget
/// (<see cref="ComputeResources.TuningRoundsShare"/>), whichever comes first. Otherwise they run every round the caller
/// gives. A spread is a median's interval from the samples' own order statistics (<see cref="Rank"/>), with no
/// assumption about how they are distributed. So a quiet measurement settles in a few rounds and a noisy one takes
/// more, and the fewest rounds that can settle follow from the confidence. One instance serves one measurement: its
/// clock starts when it is made, and it keeps each phase's rounds for the log (<see cref="Said"/>).
/// </summary>
internal sealed class TuneRounds
{
    private readonly double _confidence, _capMs;
    private readonly Func<double>? _clock;
    private readonly long _started = Stopwatch.GetTimestamp();
    private readonly List<string> _said = [];

    /// <summary>
    /// Rounds settled at <paramref name="confidence"/> (1: never, every round taken) and capped once
    /// <paramref name="capMs"/> has passed since now (0: no cap). <paramref name="clock"/>, where given, gives the elapsed
    /// milliseconds in place of the wall clock (tests).
    /// </summary>
    internal TuneRounds(double confidence, double capMs, Func<double>? clock = null) => (_confidence, _capMs, _clock) = (confidence, capMs, clock);

    /// <summary>The library's settings: <see cref="ComputeResources.TuningConfidence"/>, and the cap at <see cref="ComputeResources.TuningRoundsShare"/> times <see cref="ComputeResources.TuningBudget"/>.</summary>
    internal static TuneRounds Settings() =>
        new(ComputeResources.TuningConfidence, ComputeResources.TuningRoundsShare * ComputeResources.TuningBudget.TotalMilliseconds);

    /// <summary>Every round taken: never settled early, no cap (tests counting a measurement's timings).</summary>
    internal static TuneRounds Every() => new(1, 0);

    /// <summary>The milliseconds since the measurement's rounds began.</summary>
    internal double ElapsedMs => _clock?.Invoke() ?? Stopwatch.GetElapsedTime(_started).TotalMilliseconds;

    /// <summary>Whether the timed phase has run its share of the budget (no cap: never).</summary>
    internal bool Capped => _capMs > 0 && ElapsedMs >= _capMs;

    /// <summary>
    /// Whether a phase that has taken <paramref name="taken"/> of its <paramref name="rounds"/> rounds may stop here: an
    /// even count short of them, at least two.
    /// </summary>
    internal static bool MayStop(int taken, int rounds) => taken >= 2 && taken % 2 == 0 && taken < rounds;

    /// <summary>
    /// The order statistic <c>j</c> (from 1) whose interval, the <c>j</c>-th smallest of <paramref name="n"/> samples to the
    /// <c>j</c>-th largest, holds their median at <paramref name="confidence"/>: the largest with
    /// 1 − 2·P(Binomial(n, ½) ≤ j − 1) at least the confidence. 0 where none does: too few samples, or a confidence of 1.
    /// </summary>
    internal static int Rank(int n, double confidence)
    {
        if (!(confidence < 1) || n < 2)
        {
            return 0;
        }

        double term = Math.Pow(0.5, n), below = 0;                         // term: C(n, j − 1) / 2^n
        int rank = 0;
        for (int j = 1; j <= n / 2; j++)
        {
            below += term;
            if (1 - 2 * below < confidence)
            {
                break;
            }

            rank = j;
            term = term * (n - j + 1) / j;
        }

        return rank;
    }

    /// <summary>
    /// The interval of the median of <paramref name="values"/> (sorted in place) at this measurement's confidence: false
    /// where there are too few for one (<see cref="Rank"/>).
    /// </summary>
    internal bool Interval(Span<double> values, out double low, out double high)
    {
        int j = Rank(values.Length, _confidence);
        (low, high) = (double.NaN, double.NaN);
        if (j == 0)
        {
            return false;
        }

        values.Sort();
        (low, high) = (values[j - 1], values[values.Length - j]);
        return true;
    }

    /// <summary>
    /// Whether a tie set over medians (each candidate's within the bounds <paramref name="low"/> and
    /// <paramref name="high"/>) is settled: every candidate is in it whatever the others' medians within theirs (its
    /// high bound, times <paramref name="margin"/>, at most every other one's low bound) or out of it whatever they are
    /// (its low bound, times the margin, past some other one's high bound). The set is every candidate whose median,
    /// times the margin, is at most the least median: TuneTiming.TieSet's, CpuChoices.Pick's.
    /// </summary>
    internal static bool Settled(ReadOnlySpan<double> low, ReadOnlySpan<double> high, double margin)
    {
        for (int c = 0; c < low.Length; c++)
        {
            double othersLow = double.PositiveInfinity, othersHigh = double.PositiveInfinity;
            for (int d = 0; d < low.Length; d++)
            {
                if (d != c)
                {
                    othersLow = Math.Min(othersLow, low[d]);
                    othersHigh = Math.Min(othersHigh, high[d]);
                }
            }

            if (!(high[c] * margin <= othersLow) && !(low[c] * margin > othersHigh))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Whether a head to head is settled after <paramref name="taken"/> rounds. <paramref name="each"/> holds each of
    /// <paramref name="lanes"/> lanes' time in every round, a lane's at its place times <paramref name="stride"/>. The
    /// lanes are compared by pairs of rounds (forwards and backwards, so a clock drifting through them slows each alike),
    /// and it is settled where, against <paramref name="leader"/> (the least total so far), every other lane's excess per
    /// pair has an interval wholly above zero. <paramref name="scratch"/> holds the pairs, at least <paramref name="taken"/> / 2.
    /// </summary>
    internal bool LeaderSettled(ReadOnlySpan<double> each, int lanes, int stride, int taken, int leader, Span<double> scratch)
    {
        int pairs = taken / 2;
        for (int i = 0; i < lanes; i++)
        {
            if (i == leader)
            {
                continue;
            }

            for (int p = 0; p < pairs; p++)
            {
                scratch[p] = each[i * stride + 2 * p] + each[i * stride + 2 * p + 1] - each[leader * stride + 2 * p] - each[leader * stride + 2 * p + 1];
            }

            if (!Interval(scratch[..pairs], out double low, out _) || !(low > 0))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// A phase ended after <paramref name="taken"/> of its <paramref name="rounds"/> rounds, for the log. <paramref name="why"/>:
    /// settled, capped, or empty where it took every round.
    /// </summary>
    internal void Ended(string phase, int taken, int rounds, string why) =>
        _said.Add(string.Create(CultureInfo.InvariantCulture, $"{phase} {taken} of {rounds}{(why.Length > 0 ? " " + why : "")}"));

    /// <summary>Why a phase stopped early: its ranking settled, or the timed phase past its share of the budget.</summary>
    internal string Why(bool capped) => capped
        ? string.Create(CultureInfo.InvariantCulture, $"(the rounds' share of the budget, {_capMs:F0} ms, reached)")
        : string.Create(CultureInfo.InvariantCulture, $"(settled at {_confidence:0.###})");

    /// <summary>Each phase's rounds, for the log ("rounds: pairs 6 of 24 (settled at 0.9), head to head 10 of 24 (settled at 0.9)"); empty before any.</summary>
    internal string Said => _said.Count == 0 ? "" : "rounds: " + string.Join(", ", _said);
}
