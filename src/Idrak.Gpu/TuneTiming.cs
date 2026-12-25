// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Gpu;

/// <summary>
/// How measured candidates are compared, for every device's tuner (CUDA's CudaBackend.Tuning.cs, Vulkan's
/// VulkanBackend.KernelTuning.cs, HIP's HipBackend.Tuning.cs). Pure: the timer is passed in, so tests check the choice
/// without a device.
/// </summary>
internal static class TuneTiming
{
    /// <summary>
    /// The most rounds of paired timings per candidate; the median of the pair ratios is kept, so up to eleven outliers
    /// (either way) cannot move the choice. Even, so each candidate runs as often before its reference as after it. 24
    /// (cold; a replayed measurement half of it): the tuner's measured rule, K12's stage 2 (8 rounds before). Fewer where
    /// the ranking settles within its measured spread first, or the rounds reach their share of the budget
    /// (<see cref="TuneRounds"/>).
    /// </summary>
    internal const int Rounds = 24;

    /// <summary>
    /// The tie margin (3%): every candidate whose median is within it of the fastest's is a tie (<see cref="TieSet"/>), and
    /// a single candidate other than the formula's choice replaces it only when its confirmation is at least this much faster.
    /// </summary>
    internal const float Margin = 0.97f;

    /// <summary>
    /// The formula's band (10%): a tie set (<see cref="TieSet"/>, the candidates within <see cref="Margin"/> of the
    /// fastest) that leaves the formula's choice out, its median within this much of the set's winner's (the formula's
    /// median times this at most the winner's), is confirmed head to head against it (<see cref="Choose"/>), so one
    /// measurement's medians never put a near formula's choice past every later re-time (the set is what the pass re-times).
    /// </summary>
    internal const float FormulaBand = 0.90f;

    /// <summary>Device time (ms) every candidate runs, in turns, before timing, at the least (Warm)…</summary>
    internal const float WarmMinMs = 25f;

    /// <summary>… and at the most, when its speed has not settled before.</summary>
    internal const float WarmMaxMs = 250f;

    /// <summary>The device time (ms) of each of the windows whose agreement ends a warm-up (<see cref="Warm"/>).</summary>
    internal const float WarmWindowMs = 5f;

    /// <summary>
    /// A device's warm-up before a process's first measurement on it, or the first after it ran nothing for
    /// <see cref="DeviceIdleMs"/> (<see cref="DeviceWarm"/>): a fixed workload timed in windows of about this much device
    /// time (ms), longer than a measurement's own (5 ms), so a clock that holds a while part way up its ramp (an APU's,
    /// raising its clocks in steps after idling) does not pass for settled…
    /// </summary>
    internal const float DeviceWarmWindowMs = 50f;

    /// <summary>… until two windows in a row take the same time a pass within this fraction (tighter than a measurement's 3 %)…</summary>
    internal const float DeviceWarmTolerance = 0.02f;

    /// <summary>… or this much device time in all (ms), a clock that never settles bounded.</summary>
    internal const float DeviceWarmMaxMs = 2000f;

    /// <summary>The time (ms) a device ran nothing after which its next measurement warms it up again (<see cref="DeviceWarm"/>).</summary>
    internal const float DeviceIdleMs = 200f;

    /// <summary>
    /// The device warm-up: <see cref="Warm"/> with windows of <paramref name="windowMs"/> agreeing within
    /// <paramref name="tolerance"/>, at least two windows, at most <paramref name="maxMs"/>; the device time spent (ms).
    /// </summary>
    internal static float DeviceWarm(Func<float> pass, float windowMs = DeviceWarmWindowMs, float tolerance = DeviceWarmTolerance, float maxMs = DeviceWarmMaxMs) =>
        Warm(pass, minMs: 2f * windowMs, maxMs: maxMs, windowMs: windowMs, tolerance: tolerance);

    /// <summary>
    /// Where a tuner times from the host's clock (Vulkan's width probe on a device without timestamps), the time its passes
    /// run with the runtime compiling nothing before they count as settled (Warm's quietMs): longer than .NET's tiering
    /// delay (100 ms with no new code compiled before the code in use is recompiled), so the host's code is timed as
    /// recompiled, not as first compiled…
    /// </summary>
    internal const float HostQuietMs = 250f;

    /// <summary>… and the most such a settling runs.</summary>
    internal const float HostWarmMaxMs = 1500f;

    /// <summary>
    /// The index of the candidate to keep. Each candidate is timed in pairs with the reference (the formula's choice, at
    /// <paramref name="formula"/> among the candidates as their maker placed it, or −1 where it is none: the first), the two
    /// timings back to back, over
    /// <paramref name="rounds"/> rounds; the reference runs first in even rounds and second in odd ones, and the
    /// candidates take their turns forwards, then backwards. Each pair gives the ratio of the candidate's timing to the
    /// reference's, and the medians of these ratios are compared. Every candidate whose median is within the margin of
    /// the fastest's is a tie (<see cref="TieSet"/>), whatever its launches, and the tied lanes are re-timed head to head
    /// and the faster wins by any amount (the owner's tie rule, 2026-12-07, extended 2026-12-11: cold single timings ranked
    /// as ties lanes that ran clearly apart in the real pass, and the earliest, the formula's choice or the fewest launches
    /// kept the slower; neither settles a tie): here by <paramref name="time"/> (<see cref="HeadToHead"/>, the structure the
    /// measurement times them in: a decoding step's replay, a warm queue, a prompt's cold runs). Where
    /// <paramref name="tied"/> is given it receives the tie set's indices, the head to head's winner first, then the others
    /// by median (empty without a tie): a caller whose step asks the choice once a use re-times them again inside the real
    /// pass (CUDA's and Vulkan's prompts: <see cref="PassRetimes"/>), the winner here standing until the pass decides and
    /// where it cannot. Pairs cancel a clock that changes during the measurement: a device still raising its clocks (a
    /// laptop's within its first milliseconds of work) or lowering them under a power limit. <paramref name="time"/>(index)
    /// returns one timing of that candidate (ms per run); <paramref name="medians"/>, when given, receives each
    /// candidate's median ratio (diagnostics). A single pick other than the formula's choice is timed against it again, in
    /// <paramref name="rounds"/> new pairs (<paramref name="confirm"/>; its median there goes to
    /// <paramref name="confirmation"/>[0], NaN when nothing needed confirming): kept where it wins by the margin a second
    /// time, the formula's choice where that is faster by the margin, and where the two come within the margin of each
    /// other they tie, re-timed head to head as above (a lucky first median rarely repeats, while a real gain does). A tie
    /// set that leaves the formula's choice out, where the formula's median is within <paramref name="band"/> of the set's
    /// head to head winner's (<see cref="FormulaBand"/>), is confirmed against it the same way: the two re-timed head to
    /// head, the faster kept, and the formula's choice joins <paramref name="tied"/> (after the winner) so the pass
    /// re-times it with the set. <paramref name="rounds"/> is each phase's most: <paramref name="stop"/> (the library's
    /// settings where null: <see cref="TuneRounds.Settings"/>) ends the pairs once every candidate's median ratio is
    /// settled inside or outside the tie set within its measured spread (<see cref="PairsSettled"/>), the confirmation
    /// once its median is clear of the margin either way or within it both ways, and a head to head once its leader is
    /// (<see cref="HeadToHead"/>); and it ends each of them at its next even round once the whole measurement has run its
    /// share of the budget. It keeps each phase's rounds for the log.
    /// </summary>
    internal static int Choose(ReadOnlySpan<int> candidates, int formula, Func<int, float> time, int rounds = Rounds, float margin = Margin,
        float[]? medians = null, bool confirm = true, float[]? confirmation = null, List<int>? tied = null, float band = FormulaBand, TuneRounds? stop = null)
    {
        stop ??= TuneRounds.Settings();
        int count = candidates.Length;
        int reference = Math.Max(formula, 0);
        var ratios = new float[count * rounds];
        var scratch = new double[rounds];
        var (low, high) = (new double[count], new double[count]);
        int taken = 0;
        string why = "";
        for (int round = 0; round < rounds; round++)
        {
            for (int i = 0; i < count; i++)
            {
                int c = round % 2 == 0 ? i : count - 1 - i;
                if (c == reference)
                {
                    continue;
                }

                float t, r;
                if (round % 2 == 0)
                {
                    r = time(reference);
                    t = time(c);
                }
                else
                {
                    t = time(c);
                    r = time(reference);
                }

                ratios[c * rounds + round] = t / Math.Max(r, 1e-9f);
            }

            taken = round + 1;
            if (TuneRounds.MayStop(taken, rounds))
            {
                bool capped = stop.Capped;
                if (capped || PairsSettled(ratios, count, rounds, taken, reference, margin, stop, scratch, low, high))
                {
                    why = stop.Why(capped);
                    break;
                }
            }
        }

        stop.Ended("pairs", taken, rounds, why);
        medians ??= new float[count];
        for (int c = 0; c < count; c++)
        {
            medians[c] = c == reference ? 1f : Median(ratios.AsSpan(c * rounds, taken));
        }

        if (confirmation is { Length: > 0 })
        {
            confirmation[0] = float.NaN;
        }

        tied?.Clear();
        Span<int> set = count <= 64 ? stackalloc int[count] : new int[count];
        int members = TieSet(medians, margin, set);
        if (members > 1)
        {
            int won = Retimed(set[..members], time, rounds, tied, stop);
            if (formula < 0 || !confirm || set[..members].Contains(formula) || medians[formula] * band > medians[won])
            {
                return won;
            }

            // The formula's choice near the set's winner but outside the set (its median past the margin, within the band):
            // the two re-timed head to head, the faster kept; the formula's choice joins the set the pass re-times.
            Span<int> near = [won, formula];
            int kept = near[HeadToHead(near, time, rounds, stop)];
            if (tied is not null)
            {
                if (kept == formula)
                {
                    tied.Insert(0, formula);
                }
                else
                {
                    tied.Add(formula);
                }
            }

            return kept;
        }

        int pick = set[0];
        if (formula < 0 || pick == formula || !confirm)
        {
            return pick;
        }

        var again = new float[rounds];
        taken = 0;
        why = "";
        for (int round = 0; round < rounds; round++)
        {
            float t, r;
            if (round % 2 == 0)
            {
                r = time(reference);
                t = time(pick);
            }
            else
            {
                t = time(pick);
                r = time(reference);
            }

            again[round] = t / Math.Max(r, 1e-9f);
            taken = round + 1;
            if (TuneRounds.MayStop(taken, rounds))
            {
                bool capped = stop.Capped;
                if (capped || ConfirmationSettled(again.AsSpan(0, taken), margin, stop, scratch))
                {
                    why = stop.Why(capped);
                    break;
                }
            }
        }

        stop.Ended("confirmation", taken, rounds, why);
        float second = Median(again.AsSpan(0, taken));
        if (confirmation is { Length: > 0 })
        {
            confirmation[0] = second;
        }

        if (second < margin || second * margin > 1f)
        {
            return second < margin ? pick : formula;                       // one clearly faster than the other
        }

        Span<int> pair = [pick, formula];                                  // within the margin of each other: a tie
        return Retimed(pair, time, rounds, tied, stop);
    }

    /// <summary>
    /// Whether the pairs' ranking is settled within their spread after <paramref name="taken"/> rounds: every candidate's
    /// median ratio's interval (<see cref="TuneRounds.Interval"/>, the reference's 1 exactly) puts it inside the tie set
    /// whatever the others' medians within theirs, or outside it whatever they are (<see cref="TuneRounds.Settled"/>).
    /// <paramref name="ratios"/> holds each candidate's ratios at its place times <paramref name="rounds"/>;
    /// <paramref name="scratch"/>, <paramref name="low"/> and <paramref name="high"/> are the caller's.
    /// </summary>
    internal static bool PairsSettled(float[] ratios, int count, int rounds, int taken, int reference, float margin, TuneRounds stop, double[] scratch,
        double[] low, double[] high)
    {
        for (int c = 0; c < count; c++)
        {
            if (c == reference)
            {
                (low[c], high[c]) = (1, 1);
                continue;
            }

            for (int r = 0; r < taken; r++)
            {
                scratch[r] = ratios[c * rounds + r];
            }

            if (!stop.Interval(scratch.AsSpan(0, taken), out low[c], out high[c]))
            {
                return false;
            }
        }

        return TuneRounds.Settled(low.AsSpan(0, count), high.AsSpan(0, count), margin);
    }

    // Whether a confirmation's ratios (the pick's time over the formula's choice's) are settled: their median's interval
    // wholly below the margin (the pick clearly faster), wholly past its inverse (the formula's choice clearly faster), or
    // wholly between the two (a tie).
    private static bool ConfirmationSettled(ReadOnlySpan<float> again, float margin, TuneRounds stop, double[] scratch)
    {
        for (int r = 0; r < again.Length; r++)
        {
            scratch[r] = again[r];
        }

        if (!stop.Interval(scratch.AsSpan(0, again.Length), out double low, out double high))
        {
            return false;
        }

        return high < margin || low * margin > 1 || (low >= margin && high * margin <= 1);
    }

    // The tie `set` (indices, the fastest median first) re-timed head to head: its winner's index; `tied`, where given, the
    // set with the winner first.
    private static int Retimed(Span<int> set, Func<int, float> time, int rounds, List<int>? tied, TuneRounds stop)
    {
        int won = HeadToHead(set, time, rounds, stop);
        if (tied is not null)
        {
            tied.Clear();
            tied.Add(set[won]);
            for (int i = 0; i < set.Length; i++)
            {
                if (i != won)
                {
                    tied.Add(set[i]);
                }
            }
        }

        return set[won];
    }

    /// <summary>
    /// The tie set into <paramref name="into"/> (its count returned): every candidate whose median is within
    /// <paramref name="margin"/> of the fastest's (median · margin at most the fastest's), whatever its launches, the
    /// fastest median first. One member: the pick; more: the lanes re-timed head to head (<see cref="Choose"/>). Neither
    /// the formula's choice, a candidate's place in the list nor its launches settle a tie.
    /// </summary>
    internal static int TieSet(ReadOnlySpan<float> medians, float margin, Span<int> into)
    {
        int fastest = 0;
        for (int c = 1; c < medians.Length; c++)
        {
            if (medians[c] < medians[fastest])
            {
                fastest = c;
            }
        }

        int count = 0;
        for (int c = 0; c < medians.Length; c++)
        {
            if (medians[c] * margin <= medians[fastest])
            {
                // Insertion by median: the fastest first (a stable order among equal medians).
                int at = count++;
                while (at > 0 && medians[into[at - 1]] > medians[c])
                {
                    into[at] = into[at - 1];
                    at--;
                }

                into[at] = c;
            }
        }

        return count;
    }

    /// <summary>
    /// The candidates a measurement gives its full rounds where every one's would outlast its budget: their indices into
    /// <paramref name="into"/>, in the candidates' order, the count returned. <paramref name="once"/>: one timed run of each
    /// (ms); a candidate's full rounds cost <paramref name="cost"/> of its runs. Every candidate whose run takes at most
    /// <paramref name="margin"/> times the quickest's is kept, whatever the budget; of the clearly slower ones, the quickest
    /// first, as many as the kept ones' full rounds and theirs still fit <paramref name="budget"/> (ms). All are kept where
    /// all fit. The budget never leaves out a candidate within the margin, so it never decides the choice: it bounds only
    /// how many clearly slower ones are measured in full.
    /// </summary>
    internal static int Survivors(ReadOnlySpan<double> once, double cost, double budget, double margin, Span<int> into)
    {
        int count = once.Length;
        double quickest = double.PositiveInfinity, all = 0;
        for (int c = 0; c < count; c++)
        {
            quickest = Math.Min(quickest, once[c]);
            all += cost * once[c];
        }

        Span<bool> keep = count <= 64 ? stackalloc bool[count] : new bool[count];
        double spent = 0;
        for (int c = 0; c < count; c++)
        {
            keep[c] = all <= budget || once[c] <= margin * quickest;
            spent += keep[c] ? cost * once[c] : 0;
        }

        // The clearly slower ones while their full rounds still fit, the quickest first.
        while (spent < budget)
        {
            int next = -1;
            for (int c = 0; c < count; c++)
            {
                if (!keep[c] && (next < 0 || once[c] < once[next]))
                {
                    next = c;
                }
            }

            if (next < 0 || spent + cost * once[next] > budget)
            {
                break;
            }

            keep[next] = true;
            spent += cost * once[next];
        }

        int kept = 0;
        for (int c = 0; c < count; c++)
        {
            if (keep[c])
            {
                into[kept++] = c;
            }
        }

        return kept;
    }

    /// <summary>
    /// The tied lanes <paramref name="tied"/> (indices) re-timed head to head: each round times every one of them once,
    /// forwards in even rounds and backwards in odd ones (A B B A: a clock drifting through the rounds slows each alike),
    /// and the one whose times add up to the least wins (no margin: they tied). Returns its position in
    /// <paramref name="tied"/>. <paramref name="rounds"/> is the most: <paramref name="stop"/> (the library's settings
    /// where null) ends them once every other lane is slower than the leader within the measured spread (each pair of
    /// rounds' excess over the leader's, its interval wholly above zero: <see cref="TuneRounds.LeaderSettled"/>), or at
    /// the next even round once the measurement has run its share of the budget.
    /// </summary>
    internal static int HeadToHead(ReadOnlySpan<int> tied, Func<int, float> time, int rounds = Rounds, TuneRounds? stop = null)
    {
        stop ??= TuneRounds.Settings();
        int n = tied.Length;
        Span<double> sums = n <= 64 ? stackalloc double[n] : new double[n];
        sums.Clear();
        var each = new double[n * rounds];
        var scratch = new double[rounds / 2 + 1];
        int taken = 0;
        string why = "";
        for (int round = 0; round < rounds; round++)
        {
            for (int i = 0; i < n; i++)
            {
                int at = round % 2 == 0 ? i : n - 1 - i;
                float t = time(tied[at]);
                sums[at] += t;
                each[at * rounds + round] = t;
            }

            taken = round + 1;
            if (TuneRounds.MayStop(taken, rounds))
            {
                bool capped = stop.Capped;
                if (capped || stop.LeaderSettled(each, n, rounds, taken, Least(sums), scratch))
                {
                    why = stop.Why(capped);
                    break;
                }
            }
        }

        stop.Ended("head to head", taken, rounds, why);
        return Least(sums);
    }

    // The place of the least of `sums` (the first among equals).
    private static int Least(ReadOnlySpan<double> sums)
    {
        int best = 0;
        for (int i = 1; i < sums.Length; i++)
        {
            if (sums[i] < sums[best])
            {
                best = i;
            }
        }

        return best;
    }

    /// <summary>
    /// Whether a calibration timed as a measurement starts and as it ends says the device was busy (IDRAK_TUNE_BUSY):
    /// either past <paramref name="limit"/> (a fraction) over its idle time; NaN at the start: the end alone.
    /// </summary>
    internal static bool Busy(float start, float end, float idle, float limit) =>
        float.IsFinite(idle) && idle > 0 && (MathF.Max(float.IsFinite(start) ? start : end, end) / idle - 1f) > limit;

    /// <summary>The attempts a measurement refused as made on a busy device gets in all (IDRAK_TUNE_BUSY).</summary>
    internal const int BusyAttempts = 3;

    /// <summary>
    /// Runs <paramref name="measure"/>(attempt) until it reports its choice kept (not refused as made on a busy device)
    /// or <paramref name="attempts"/> are made; returns the attempts made. A fill on an idle device thus saves every choice
    /// (a refusal there is a passing state, and the next attempt keeps it); only a device busy through every attempt
    /// leaves a choice unsaved.
    /// </summary>
    internal static int Retried(Func<int, bool> measure, int attempts = BusyAttempts)
    {
        int made = 0;
        while (made < attempts)
        {
            if (measure(made++))
            {
                break;
            }
        }

        return made;
    }

    /// <summary>
    /// Runs <paramref name="pass"/> (every candidate once; returns its device time in ms) until the device's speed has settled:
    /// at least <paramref name="minMs"/> of device time, then until two consecutive windows of about
    /// <paramref name="windowMs"/> each take the same time per pass within <paramref name="tolerance"/>, or
    /// <paramref name="maxMs"/> in all. Returns the device time spent. A device that was idle runs at a fraction of its clocks
    /// for the first milliseconds of work; timings taken then compare candidates at another speed than decoding runs at.
    /// With <paramref name="quietMs"/> (a host-timed pass: <see cref="HostQuietMs"/>), the passes also run until the
    /// runtime has compiled nothing for that long of them.
    /// </summary>
    internal static float Warm(Func<float> pass, float minMs = WarmMinMs, float maxMs = WarmMaxMs, float windowMs = WarmWindowMs, float tolerance = 0.03f,
        float quietMs = 0f)
    {
        float total = 0f, window = 0f, previous = float.NaN, quiet = 0f;
        long compiled = quietMs > 0f ? System.Runtime.JitInfo.GetCompiledMethodCount() : 0;
        int passes = 0;
        for (int i = 0; i < 100_000; i++)
        {
            float t = Math.Max(0f, pass());
            total += t;
            window += t;
            passes++;
            if (quietMs > 0f)
            {
                long now = System.Runtime.JitInfo.GetCompiledMethodCount();
                quiet = now == compiled ? quiet + t : 0f;
                compiled = now;
            }

            if (total >= maxMs)
            {
                break;
            }

            if (window >= windowMs)
            {
                float perPass = window / passes;
                if (total >= minMs && quiet >= quietMs && !float.IsNaN(previous) && MathF.Abs(perPass - previous) <= tolerance * previous)
                {
                    break;
                }

                previous = perPass;
                (window, passes) = (0f, 0);
            }
        }

        return total;
    }

    /// <summary>
    /// A decoding step's tie widened for the real step (<see cref="ComputeResources.StepTieBand"/>): <paramref name="tied"/>
    /// (the head to head's set, its winner first) takes every other candidate whose median (<paramref name="medians"/>, time
    /// over the reference's) is within <paramref name="band"/> of the winner's, fastest first, after the set's own. The step
    /// decides among them as it runs them (StepRetimes); nothing else changes. A measurement with no tie (<paramref name="tied"/>
    /// empty) starts from its <paramref name="winner"/> and becomes a tie where another candidate is within the band. Nothing
    /// where the band is 0.
    /// </summary>
    internal static void WidenForStep(List<int> tied, int winner, ReadOnlySpan<float> medians, double band)
    {
        if (band <= 0 || medians.IsEmpty || (uint)winner >= (uint)medians.Length)
        {
            return;
        }

        int first = tied.Count > 0 ? tied[0] : winner;
        float limit = (float)(medians[first] * (1 + band));
        var extra = new List<int>();
        for (int c = 0; c < medians.Length; c++)
        {
            if (c != first && !tied.Contains(c) && float.IsFinite(medians[c]) && medians[c] <= limit)
            {
                extra.Add(c);
            }
        }

        if (extra.Count == 0)
        {
            return;
        }

        for (int i = 1; i < extra.Count; i++)                              // fastest first (a few lanes: in place)
        {
            int moved = extra[i], j = i;
            for (; j > 0 && medians[extra[j - 1]] > medians[moved]; j--)
            {
                extra[j] = extra[j - 1];
            }

            extra[j] = moved;
        }

        if (tied.Count == 0)
        {
            tied.Add(first);                                               // a single winner becomes a tie the step decides
        }

        tied.AddRange(extra);
    }

    /// <summary>The median of <paramref name="values"/> (sorted in place; the mean of the middle two for an even count).</summary>
    internal static float Median(Span<float> values)
    {
        values.Sort();
        int n = values.Length;
        return n == 0 ? float.NaN : n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
    }
}

/// <summary>
/// Tie sets of a decoding step's choices re-timed head to head inside the real decoding step (the owner's tie rule): the
/// choice's replayed measurement (one product over its weights rotated past the L2 after the kernel before it) short-lists,
/// and the decoding step as the decode runs it decides, the kernels after the product (launched as its dependents) and
/// the step's own neighbours and caches with it. One set at a time, the most recently opened of those the latest recording
/// of the step asked: its lanes take whole chunks of decoding steps in turns, forwards then backwards (A B B A), each chunk
/// replaying a recording of the step made with that lane, timed by halves on the device (two samples a chunk); after every
/// lane's two chunks the lane of the least median step time wins by any amount, unless one lane's two chunks lie further
/// apart than <see cref="ComputeResources.StepDrift"/> (<see cref="Drift"/>: the step's time jumped inside the set, as a
/// device leaving a low clock state does), where the set starts its chunks over, at most
/// <see cref="ComputeResources.StepRestarts"/> times. Every other set runs the lane it stands
/// for (the replay's winner until decided). An active set the latest recording did not ask (its choice left the step) is
/// decided with what it has. Inner choices first (<see cref="HoldsForInner"/>, the rule HIP's segments keep too): a set
/// the step asks only on one of the active set's lanes (first asked by a recording made with that lane, opened before it:
/// a choice inside that lane, such as a composition's products against a fused pass) takes the chunks first, the active
/// set held on that lane meanwhile (its value that lane); once no such set is undecided, the held set's chunks start
/// again, so its lanes are compared with their inner choices decided in the real step.
/// <see cref="Epoch"/> changes whenever a value the sets give changes (a turn to another lane, a decision): a step recorded
/// at another epoch is recorded again before its chunks are timed. Fixed arrays, by place: no lookup.
/// A second instance times a prompt's ties over whole prompt passes (<see cref="IsPassCode"/>: the backend's
/// Backend.PassBegins and PassEnds): a pass is a chunk of one sample, each lane taking <see cref="PassChunks"/> passes.
/// A whole-pass set is decided by paired rounds, as a segment set is (TieRetime): each round (each lane's two passes,
/// forwards then backwards) gives each lane its passes' sum over the round's mean of them, so a drift of the passes'
/// times within the round cancels, and the lane of the least median of those ratios wins where it clears the 3 % a tie
/// may differ by against every other lane, or where every round agrees it is the faster (<see cref="Paired"/>). Only
/// where the rounds disagree and the median stays within the 3 % does it give up (<see cref="GaveUp"/>): the passes
/// cannot tell the lanes apart, and the backend re-times its uses by their segments from then on.
/// </summary>
internal sealed class StepRetimes
{
    /// <summary>
    /// Tie sets open at once (a tie past them keeps the replay's winner): a decoding step's products measure a choice
    /// inside each candidate lane's (its splits, its threads), so every lane's ties open, the step asking only its own.
    /// </summary>
    internal const int Capacity = 1024;

    /// <summary>Passes a lane of a prompt's tie takes (two rounds of its turns forwards, then backwards): a sample each.</summary>
    internal const int PassChunks = 4;

    // Samples a chunk gives at most (its halves).
    private const int Halves = 2;

    private sealed class StepSet(int[] lanes, long opened, int chunks, bool inner, bool keepFirst)
    {
        public readonly int[] Lanes = lanes;

        // Whether it may be taken as a choice inside another set's lane (inner first; Open's `inner`).
        public readonly bool Inner = inner;

        // Whether its first lane stands where it ties the fastest (Open's `keepFirst`).
        public readonly bool KeepFirst = keepFirst;
        public readonly float[] Samples = new float[lanes.Length * chunks * Halves];
        public readonly int[] Counts = new int[lanes.Length];
        public readonly long Opened = opened;
        public readonly int Chunks = chunks;
        public int Turn, Decided = -1;
        public long Asked = -1;
        public bool GaveUp;

        // The recording that first asked it after one that did not (an inner choice shows there), and, while it is held for
        // its inner choices (inner first), the lane position it holds and the recording the hold began at (−1: not held).
        public long ArrivedAt = -1;
        public int HeldAt = -1;
        public long HeldFrom = -1;

        // For the log: when it first took the chunks and when it was decided (Stopwatch ticks; 0: not yet), and how it ended.
        public long Began, Ended;
        public string Ending = "";

        // A decoding step's set: the times it started its chunks over (the step's time moved inside it: Drift), the drift
        // of its latest complete chunks, and the chunks it timed in all (its turns count those of its latest start).
        public int Restarts, Timed;
        public float Drift;

        public void End(string ending) => (Ended, Ending) = (Stopwatch.GetTimestamp(), ending);

        // The choice's site, for the log (Open's `site`).
        public string Site = "";

        public int OrderOf(int turn)
        {
            int n = Lanes.Length;
            turn %= 2 * n;
            return turn < n ? turn : 2 * n - 1 - turn;
        }

        public bool Done => Turn >= Chunks * Lanes.Length;
    }

    // Chunks a lane takes (forwards, then backwards): two for a decoding step's sets, PassChunks for a prompt's.
    private readonly int _chunksPerLane;

    /// <summary>Sets whose lanes take <paramref name="chunksPerLane"/> chunks each (two: a decoding step's).</summary>
    internal StepRetimes(int chunksPerLane = 2) => _chunksPerLane = chunksPerLane;

    private readonly StepSet?[] _sets = new StepSet?[Capacity];
    private long _opened;
    private int _active = -1;

    // The sets held for their inner choices (inner first), the latest last.
    private readonly List<int> _held = [];

    /// <summary>Changes whenever a value the sets give changes: a recording made at another is stale.</summary>
    internal long Epoch { get; private set; }

    /// <summary>The set whose lanes take the chunks now, or −1.</summary>
    internal int Active => _active;

    /// <summary>The record value that stands for step set <paramref name="index"/> until it is decided (after <see cref="PassRetimes"/>' codes).</summary>
    internal static int Code(int index) => int.MinValue + PassRetimes.Capacity + index;

    /// <summary>Whether <paramref name="value"/> is a step set's <see cref="Code"/>, and its place.</summary>
    internal static bool IsCode(int value, out int index)
    {
        index = value - int.MinValue - PassRetimes.Capacity;
        return (uint)index < Capacity;
    }

    /// <summary>The record value that stands for whole-pass set <paramref name="index"/> until it is decided (after the step sets').</summary>
    internal static int PassCode(int index) => int.MinValue + PassRetimes.Capacity + Capacity + index;

    /// <summary>Whether <paramref name="value"/> is a whole-pass set's <see cref="PassCode"/>, and its place.</summary>
    internal static bool IsPassCode(int value, out int index)
    {
        index = value - int.MinValue - PassRetimes.Capacity - Capacity;
        return (uint)index < Capacity;
    }

    /// <summary>
    /// Opens a set of <paramref name="lanes"/> (the replay's winner first): its place, or −1 where every place is taken.
    /// <paramref name="inner"/>: whether it may be taken first as a choice inside another set's lane (inner first); false
    /// for a lane's own settings the backend keeps out of it, which then wait their turn as the newest asked.
    /// <paramref name="keepFirst"/>: a decoding step's set whose first lane (the formula's choice, not a measurement's
    /// winner) is kept where its median step time is within the 3 % a tie may differ by (<see cref="TuneTiming.Margin"/>)
    /// of the fastest's (Vulkan's graph form: replayed unless a form is clearly faster); else the fastest by any amount.
    /// </summary>
    internal int Open(int[] lanes, bool inner = true, bool keepFirst = false, string site = "")
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lanes.Length, 2);
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is null)
            {
                _sets[i] = new StepSet(lanes, ++_opened, _chunksPerLane, inner, keepFirst) { Site = site };
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// The oldest open set no recording has asked and none times (a choice inside a lane the step has not run), or −1: its
    /// place is taken for a new set once it keeps the replay's winner (<see cref="Settle"/>), where every place is taken.
    /// </summary>
    internal int Unasked()
    {
        int oldest = -1;
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0, Asked: < 0 } set && i != _active && (oldest < 0 || set.Opened < _sets[oldest]!.Opened))
            {
                oldest = i;
            }
        }

        return oldest;
    }

    /// <summary>Set <paramref name="index"/> keeps the replay's winner, decided without chunks (its value unchanged).</summary>
    internal void Settle(int index)
    {
        _sets[index]!.Decided = 0;
        _sets[index]!.End("kept the replay's winner, never asked by the step");
    }

    /// <summary>Whether place <paramref name="index"/> holds a set.</summary>
    internal bool Holds(int index) => (uint)index < Capacity && _sets[index] is not null;

    /// <summary>The tied lanes of set <paramref name="index"/>.</summary>
    internal int[] Lanes(int index) => _sets[index]!.Lanes;

    /// <summary>Whether set <paramref name="index"/> is decided.</summary>
    internal bool Decided(int index) => _sets[index]!.Decided >= 0;

    /// <summary>Whether set <paramref name="index"/> has taken no chunk yet (a whole-pass set still waiting for its passes).</summary>
    internal bool Untimed(int index) => _sets[index]!.Turn == 0;

    /// <summary>
    /// Whether whole-pass set <paramref name="index"/> gave up after its rounds (decided as the head to head's winner, which
    /// it stands for): its paired rounds straddled within the 3 % a tie may differ by (<see cref="Paired"/>).
    /// </summary>
    internal bool GaveUp(int index) => _sets[index]!.GaveUp;

    /// <summary>
    /// What set <paramref name="index"/> cost, for IDRAK_TUNE_LOG: the chunks it timed, the time from its first chunk to its
    /// decision (to now while undecided), and how it ended.
    /// </summary>
    internal (int Chunks, double Seconds, string Ending) Cost(int index)
    {
        var set = _sets[index]!;
        long end = set.Ended != 0 ? set.Ended : Stopwatch.GetTimestamp();
        return (set.Timed, set.Began == 0 ? 0 : (end - set.Began) / (double)Stopwatch.Frequency, set.Ending.Length > 0 ? set.Ending : "undecided");
    }

    /// <summary><see cref="Cost"/> as the log's words: "N chunks timed in S s, how it ended" (<paramref name="ending"/> where given).</summary>
    internal string CostText(int index, string? ending = null)
    {
        var (chunks, seconds, ended) = Cost(index);
        return string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{chunks} chunk{(chunks == 1 ? "" : "s")} timed in {seconds:F1} s, {ending ?? ended}");
    }

    /// <summary>
    /// A whole-pass set's paired rounds: <paramref name="samples"/> holds each of <paramref name="lanes"/> lanes' pass times
    /// in the order taken (a lane's at its place times <paramref name="stride"/>, two a round: forwards, then backwards).
    /// Each of <paramref name="rounds"/> rounds gives each lane its two passes' sum over the round's mean of the lanes' sums
    /// (a drift within the round cancels; <paramref name="each"/>, where given: lane by lane, round by round), and each
    /// lane's median of those into <paramref name="ratios"/>. Returns the lane of the least median ratio;
    /// <paramref name="straddle"/> where against another lane its median stays within the 3 % a tie may differ by
    /// (TuneTiming.Margin) and the rounds disagree on which is the faster: the passes cannot tell them apart.
    /// </summary>
    internal static int Paired(ReadOnlySpan<float> samples, int lanes, int rounds, int stride, Span<float> ratios, out bool straddle, Span<float> each = default)
    {
        var round = each.Length >= lanes * rounds ? each[..(lanes * rounds)] : new float[lanes * rounds];
        for (int r = 0; r < rounds; r++)
        {
            float mean = 0;
            for (int i = 0; i < lanes; i++)
            {
                mean += (samples[i * stride + 2 * r] + samples[i * stride + 2 * r + 1]) / lanes;
            }

            for (int i = 0; i < lanes; i++)
            {
                round[i * rounds + r] = (samples[i * stride + 2 * r] + samples[i * stride + 2 * r + 1]) / Math.Max(mean, 1e-9f);
            }
        }

        int best = 0;
        Span<float> own = stackalloc float[rounds];
        for (int i = 0; i < lanes; i++)
        {
            round.Slice(i * rounds, rounds).CopyTo(own);
            ratios[i] = TuneTiming.Median(own);
            best = ratios[i] < ratios[best] ? i : best;
        }

        straddle = false;
        for (int j = 0; j < lanes; j++)
        {
            bool clears = ratios[best] < TuneTiming.Margin * ratios[j], agrees = true;
            for (int r = 0; r < rounds; r++)
            {
                agrees &= round[best * rounds + r] < round[j * rounds + r];
            }

            straddle |= j != best && !clears && !agrees;
        }

        return best;
    }

    /// <summary>
    /// How far a decoding step's set's chunks drifted: <paramref name="samples"/> holds each of <paramref name="lanes"/>
    /// lanes' two chunks (forwards, then backwards; two halves each, a lane's at its place times <paramref name="stride"/>);
    /// each chunk counts as its faster half (a half the step's first replays after a recording slowed is left out), and the
    /// result is the most one lane's two chunks differ by, as a share of the faster. Lanes short of both chunks are skipped.
    /// </summary>
    internal static float Drift(ReadOnlySpan<float> samples, int lanes, int stride)
    {
        float most = 0;
        for (int i = 0; i < lanes; i++)
        {
            var own = samples.Slice(i * stride, 2 * Halves);
            float forwards = MathF.Min(own[0], own[1]), backwards = MathF.Min(own[2], own[3]), faster = MathF.Min(forwards, backwards);
            if (faster > 0 && float.IsFinite(forwards) && float.IsFinite(backwards))
            {
                most = MathF.Max(most, MathF.Abs(forwards - backwards) / faster);
            }
        }

        return most;
    }

    // How a decoding step's set ended, for the log: over every lane's chunks, and where it started them over, how often and
    // how far its last chunks lay apart.
    private static string StepEnding(StepSet set) => set.Restarts == 0 ? "decided over every lane's chunks"
        : string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"decided over every lane's chunks after starting them over {set.Restarts} time{(set.Restarts == 1 ? "" : "s")} (a lane's chunks drifted past {100 * ComputeResources.StepDrift:0.#} %; its last ones {100 * set.Drift:0.#} % apart)");

    // The complete rounds of whole-pass set `set` (each lane's two passes of a round taken).
    private static int RoundsOf(StepSet set)
    {
        int rounds = int.MaxValue;
        foreach (int count in set.Counts)
        {
            rounds = Math.Min(rounds, count / 2);
        }

        return rounds;
    }

    /// <summary>
    /// For IDRAK_TUNE_LOG: whole-pass set <paramref name="index"/>'s paired rounds, "paired rounds a=1.012 0.998, b=0.988
    /// 1.002; relative a=1.005, b=0.995" (each lane's ratio a round, then their medians, the least winning), or empty
    /// before a complete round.
    /// </summary>
    internal string PairedText(int index)
    {
        var set = _sets[index]!;
        int rounds = RoundsOf(set), n = set.Lanes.Length;
        if (rounds == 0)
        {
            return "";
        }

        var ratios = new float[n];
        var each = new float[n * rounds];
        _ = Paired(set.Samples, n, rounds, set.Chunks * Halves, ratios, out _, each);
        var c = System.Globalization.CultureInfo.InvariantCulture;
        return "paired rounds " + string.Join(", ", set.Lanes.Select((lane, i) => lane.ToString(c) + "=" + string.Join(" ", each.AsSpan(i * rounds, rounds).ToArray().Select(r => r.ToString("F3", c)))))
               + "; relative " + string.Join(", ", set.Lanes.Select((lane, i) => lane.ToString(c) + "=" + ratios[i].ToString("F3", c)));
    }

    /// <summary>The lane set <paramref name="index"/> stands for now: decided, its turn's while active, else the replay's winner.</summary>
    internal int Value(int index)
    {
        var set = _sets[index]!;
        return set.Decided >= 0 ? set.Lanes[set.Decided] : index == _active ? set.Lanes[set.OrderOf(set.Turn)] : set.HeldAt >= 0 ? set.Lanes[set.HeldAt] : set.Lanes[0];
    }

    /// <summary>Whether set <paramref name="index"/> is held on a lane while choices inside it take the chunks first (inner first).</summary>
    internal bool Held(int index) => _sets[index]!.HeldAt >= 0;

    /// <summary>The lane set <paramref name="index"/> is saved as until decided: the decided one, else the replay's winner.</summary>
    internal int Standing(int index)
    {
        var set = _sets[index]!;
        return set.Lanes[Math.Max(set.Decided, 0)];
    }

    /// <summary>Whether set <paramref name="index"/> was asked while recording <paramref name="capture"/>.</summary>
    internal bool AskedIn(int index, long capture) => _sets[index]!.Asked == capture;

    /// <summary>Set <paramref name="index"/> was asked while recording <paramref name="capture"/> (the step holds its choice).</summary>
    internal void Asked(int index, long capture)
    {
        var set = _sets[index]!;
        if (set.Asked < capture - 1)
        {
            set.ArrivedAt = capture;                                       // not asked by the recording before: arrived now
        }

        set.Asked = capture;
    }

    /// <summary>
    /// For the log: each undecided set the recording <paramref name="capture"/> asked (<see cref="Pending"/>'s), by its site,
    /// with where its chunks stand, added to <paramref name="into"/>; <paramref name="kind"/> names the sets ("a decoding
    /// step's tie", "a prompt's tie over whole passes").
    /// </summary>
    internal void DescribeOpen(List<string> into, long capture, string kind)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0 } set && set.Asked == capture && !Overdue(set))
            {
                into.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{(set.Site.Length > 0 ? set.Site : "a tie")} ({kind}: lanes {string.Join(" ", set.Lanes)}, {set.Turn} of {set.Chunks * set.Lanes.Length} chunks taken, {set.Timed} timed, started over {set.Restarts} time{(set.Restarts == 1 ? "" : "s")}{(i == _active ? ", taking the chunks now" : set.HeldAt >= 0 ? ", held for a choice inside its lane" : ", waiting its turn")})"));
            }
        }
    }

    /// <summary>Whether a set the recording <paramref name="capture"/> asked is undecided (a fill decodes on while one is).</summary>
    internal bool Pending(long capture)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0 } set && set.Asked == capture && !Overdue(set))
            {
                return true;
            }
        }

        return false;
    }

    // Whether `set` has stayed undecided past the re-time's limit since its first chunk (ComputeResources.RetimeLimit; zero:
    // no limit): Next closes it on its first lane, and no fill decodes on for it.
    private static bool Overdue(StepSet set) =>
        ComputeResources.RetimeLimit > TimeSpan.Zero && set.Decided < 0 && set.Began != 0 && Stopwatch.GetElapsedTime(set.Began) > ComputeResources.RetimeLimit;

    /// <summary>
    /// The set to time the chunks of recording <paramref name="capture"/> (−1: none): the active one where that recording
    /// asked it, unless a choice inside the lane it runs is undecided (inner first: that choice taken, the active set held
    /// on its lane); else (the active one decided with what it has: <paramref name="settled"/>, else −1) a held set's next
    /// inner choice, or the held set itself again (its chunks started over), or the most recently opened undecided set it
    /// asked.
    /// </summary>
    internal int Next(long capture, out int settled)
    {
        settled = -1;
        _held.RemoveAll(h => _sets[h] is not { Decided: < 0 });              // released or decided meanwhile
        if (_active >= 0 && _sets[_active] is { } late && Overdue(late))
        {
            // Undecided past the re-time's limit since its first chunk (lanes the step cannot tell apart, chunks started
            // over and over): closed on its first lane, the replay's winner.
            int was = Value(_active);
            late.Decided = 0;
            late.End(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"closed on its first lane: undecided past the re-time's limit of {ComputeResources.RetimeLimit.TotalSeconds:0.#} s (IDRAK_RETIME_LIMIT_S)"));
            settled = _active;
            _active = -1;
            if (Value(settled) != was)
            {
                Epoch++;
            }
        }
        else if (_active >= 0 && _sets[_active] is { } current && current.Asked != capture)
        {
            int was = Value(_active);
            Decide(current);
            current.End(current.Chunks > Halves ? "decided with the passes it had: the prompt passes stopped asking it" : "decided with the chunks it had: the step stopped asking it");
            settled = _active;
            _active = -1;
            if (Value(settled) != was)
            {
                Epoch++;
            }
        }

        // Inner first: a choice inside the lane the active set runs now (first asked on that lane, opened before the set)
        // takes the chunks before it; the active set holds that lane meanwhile.
        if (_active >= 0 && _sets[_active] is { } running)
        {
            int inner = Inner(capture, running, capture), at = running.OrderOf(running.Turn);
            if (HoldsForInner(running.Lanes, running.Decided, running.Lanes[at], inner >= 0))
            {
                (running.HeldAt, running.HeldFrom) = (at, capture);
                _held.Add(_active);
                _active = inner;
            }
        }

        // A held set's next inner choice, else the held set again, its chunks started over (its lanes now with their inner
        // choices decided).
        while (_active < 0 && _held.Count > 0)
        {
            int held = _held[^1];
            var outer = _sets[held]!;
            if (Inner(capture, outer, outer.HeldFrom) is int next and >= 0)
            {
                _active = next;
                break;
            }

            _held.RemoveAt(_held.Count - 1);
            int was = Value(held);
            (outer.HeldAt, outer.HeldFrom, outer.Turn) = (-1, -1, 0);
            Array.Clear(outer.Counts);
            _active = held;
            if (Value(held) != was)
            {
                Epoch++;
            }
        }

        if (_active < 0)
        {
            long newest = -1;
            for (int i = 0; i < Capacity; i++)
            {
                if (_sets[i] is { Decided: < 0, HeldAt: < 0 } set && set.Asked == capture && set.Opened > newest)
                {
                    (newest, _active) = (set.Opened, i);
                }
            }
        }

        if (_active >= 0 && _sets[_active]!.Began == 0)
        {
            _sets[_active]!.Began = Stopwatch.GetTimestamp();                 // its first chunk: the cost the log shows
        }

        return _active;
    }

    /// <summary>
    /// Inner choices first, the one rule every backend's re-time in the real step keeps (the decoding step's chunks here, for
    /// CUDA and Vulkan; HIP's segments, HipRetimes.Use): an undecided set (<paramref name="decided"/> below 0) about to run
    /// <paramref name="lane"/>, one of its <paramref name="lanes"/>, whose path asks a choice still re-timed inside it
    /// (<paramref name="innerOpen"/>: a composition's group or its products' lanes, against a fused pass) takes no sample
    /// there and holds on that lane until the inner choice is decided. The inner choice samples first, and every sample the
    /// set counts is taken once it is decided, so its lanes are compared with their inner choices decided in the real step,
    /// not the isolated measurement's winners (a composition timed with misranked inner winners loses to a fused pass it
    /// beats once they are decided). Which lane asks an inner choice is the caller's to tell: HIP's routing names the
    /// composition's choices (HipBackend.SplitArmOpen); a decoding step's sets see them arrive (<see cref="Next"/>: first
    /// asked by a recording made with that lane, opened before the set), and a set held after its chunks began starts them
    /// over.
    /// </summary>
    internal static bool HoldsForInner(ReadOnlySpan<int> lanes, int decided, int lane, bool innerOpen) =>
        innerOpen && decided < 0 && lanes.IndexOf(lane) >= 0;

    // The oldest undecided set that recording `capture` asked and that arrived at or after `from` (first asked then, after a
    // recording that did not ask it: with the lane `outer` ran), after `outer` itself was asked (a recording asking both
    // for the first time tells nothing), and was opened before `outer`: a choice inside that lane (−1: none).
    private int Inner(long capture, StepSet outer, long from)
    {
        if (outer.Decided >= 0)
        {
            return -1;
        }

        int oldest = -1;
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0, HeldAt: < 0, Inner: true } set && !ReferenceEquals(set, outer) && set.Asked == capture && set.ArrivedAt >= from
                && set.ArrivedAt > outer.ArrivedAt && set.Opened < outer.Opened && (oldest < 0 || set.Opened < _sets[oldest]!.Opened))
            {
                oldest = i;
            }
        }

        return oldest;
    }

    /// <summary>
    /// A chunk of the active set's turn timed by halves (a step's device time each; <paramref name="second"/> NaN: a chunk
    /// of one sample, a whole pass): its samples kept, the turn moved on; after every lane's chunks the set decided
    /// (returned, else −1).
    /// </summary>
    internal int Sample(float first, float second = float.NaN)
    {
        if (_active < 0 || _sets[_active] is not { } set)
        {
            return -1;
        }

        int lane = set.OrderOf(set.Turn), at = lane * set.Chunks * Halves;
        if (set.Counts[lane] + Halves <= set.Chunks * Halves)
        {
            set.Samples[at + set.Counts[lane]++] = first;
            if (!float.IsNaN(second))
            {
                set.Samples[at + set.Counts[lane]++] = second;
            }
        }

        int was = set.Lanes[lane];
        set.Turn++;
        set.Timed++;

        // Whole passes are decided by their paired rounds once every round is taken (Decide; a drift of the passes' times
        // cancels within each round, which an unpaired look after the first round did not: the laptop's Q8_0 down product
        // ran its plain tile 9 to 12 % of a pass faster in every one of four fills, and that look gave the set up each
        // time, the passes drifting 20 to 25 %). A decoding step's set takes no look before its chunks backwards either:
        // those forwards carry the step's drift, which the chunks backwards cancel (measured 2026-12-23: a 7-lane head set
        // read 72 among the slowest after its forwards chunks, kept the replay's 33, and decoded 2 % slower than with 72,
        // which every chunk chose).
        bool passes = set.Chunks > Halves;
        if (set.Done && !passes)
        {
            // A step's time that moved inside the set (a device leaving a low clock state part way through it, after an
            // idle gap: measured 2026-12-24 on CUDA, a re-opened tie's first chunks far slower than the step's own speed,
            // which came back from one chunk to the next) is cancelled by the order A B B A only where it moves evenly;
            // one that jumps misranks the lanes (the gate/up pair's fused pass, the faster in that step, lost to the
            // composition so). The lane first and last in the order straddles any such jump: where a lane's two chunks
            // lie further apart than ComputeResources.StepDrift, the set starts its chunks over, at most
            // ComputeResources.StepRestarts times.
            set.Drift = Drift(set.Samples, set.Lanes.Length, set.Chunks * Halves);
            if (set.Drift > ComputeResources.StepDrift && set.Restarts < ComputeResources.StepRestarts)
            {
                set.Restarts++;
                set.Turn = 0;
                Array.Clear(set.Counts);
            }
        }

        if (!set.Done)
        {
            if (set.Lanes[set.OrderOf(set.Turn)] != was)
            {
                Epoch++;
            }

            return -1;
        }

        Decide(set);
        set.End(set.GaveUp ? "given up after its rounds: its paired rounds straddle within the 3 % a tie may differ by"
            : passes ? "decided over every lane's paired rounds" : StepEnding(set));
        int decided = _active;
        _active = -1;
        if (set.Lanes[set.Decided] != was)
        {
            Epoch++;
        }

        return decided;
    }

    /// <summary>Each lane's median step time of set <paramref name="index"/> (ms; NaN without a sample), for the log.</summary>
    internal float[] Medians(int index)
    {
        var set = _sets[index]!;
        var medians = new float[set.Lanes.Length];
        for (int i = 0; i < medians.Length; i++)
        {
            medians[i] = set.Counts[i] == 0 ? float.NaN : TuneTiming.Median(set.Samples.AsSpan(i * set.Chunks * Halves, set.Counts[i]).ToArray());
        }

        return medians;
    }

    // A whole-pass set: the lane of the least median paired ratio over its complete rounds (Paired; none: the head to
    // head's winner), given up where every round is taken and they straddle within the 3 % a tie may differ by. A decoding
    // step's: the lane of the least median step time (the replay's winner where no lane has a sample).
    private void Decide(StepSet set)
    {
        if (set.Chunks > Halves)
        {
            int rounds = RoundsOf(set);
            if (rounds == 0)
            {
                set.Decided = 0;
                return;
            }

            Span<float> ratios = stackalloc float[set.Lanes.Length];
            int lane = Paired(set.Samples, set.Lanes.Length, rounds, set.Chunks * Halves, ratios, out bool straddle);
            set.GaveUp = straddle && set.Done;
            set.Decided = set.GaveUp ? 0 : lane;
            return;
        }

        int best = -1;
        float least = float.PositiveInfinity;
        for (int i = 0; i < set.Lanes.Length; i++)
        {
            if (set.Counts[i] > 0)
            {
                float median = TuneTiming.Median(set.Samples.AsSpan(i * set.Chunks * Halves, set.Counts[i]).ToArray());
                if (median < least)
                {
                    (least, best) = (median, i);
                }
            }
        }

        bool every = true;
        for (int i = 0; i < set.Lanes.Length; i++)
        {
            every &= set.Counts[i] > 0;
        }

        if (every && set.KeepFirst && best > 0
            && TuneTiming.Margin * TuneTiming.Median(set.Samples.AsSpan(0, set.Counts[0]).ToArray()) <= least)
        {
            best = 0;                                                      // the first lane ties the fastest: it stands
        }

        set.Decided = every ? best : 0;                                    // a lane without its turn: the replay's winner stands
    }

    /// <summary>Releases set <paramref name="index"/>.</summary>
    internal void Release(int index)
    {
        if (index == _active)
        {
            _active = -1;
        }

        _held.Remove(index);
        _sets[index] = null;
    }

    /// <summary>Forgets every set (tests: measured anew).</summary>
    internal void Clear()
    {
        Array.Clear(_sets);
        _active = -1;
        _held.Clear();
        Epoch++;
    }
}

/// <summary>
/// What tells, before a prompt's tie takes whole passes, whether they could tell its lanes apart (the owner's rule,
/// 2026-12-22). A backend times every marked prompt pass; those no measurement ran inside, at one count of positions
/// (the latest <see cref="Kept"/>), give the passes' own spread: their noise as the set's paired rounds see it, each pass
/// against the midpoint of its neighbours, so a drift of the passes' times cancels as it does in a round (the range of
/// the passes, slowest − quickest, counted the drift: the laptop's passes drifted 20 to 25 % over a fill, which handed
/// sets a whole pass could tell apart to their segments). A whole-pass set opened
/// in a pass carries its use's device time from its measurement and counts its uses in that pass; at that pass's end its
/// share of a pass is those uses' time over the passes' median, and where the tie bound's part of that share
/// (1 − <see cref="TuneTiming.Margin"/>, 3 %) stays below the spread, the passes could not tell its lanes apart: the
/// backend re-times it by its uses' segments instead. No spread yet (fewer than three passes), or no use time: no test,
/// the set's paired rounds tell (<see cref="StepRetimes.GaveUp"/>). Pure: times are handed in. Fixed arrays by place.
/// </summary>
internal sealed class PassSpread
{
    /// <summary>
    /// The latest clean passes kept, at one count of positions: sixteen, so the spread's median holds fourteen deviations
    /// (with eight, passes of ±1 % noise put a share of 25 % below it in one fill in ten; with sixteen, in one in twenty-five).
    /// </summary>
    internal const int Kept = 16;

    private readonly float[] _ms = new float[Kept];
    private int _count, _next, _positions = -1;

    // Each whole-pass set's pass it was opened in, its use's device time (NaN: not known) and its uses in that pass, by place.
    private readonly long[] _openedIn = new long[StepRetimes.Capacity];
    private readonly float[] _useMs = new float[StepRetimes.Capacity];
    private readonly int[] _uses = new int[StepRetimes.Capacity];

    /// <summary>Whole-pass set <paramref name="place"/> opened in pass <paramref name="pass"/>, one use of it taking <paramref name="useMs"/> (NaN: not known).</summary>
    internal void Opened(int place, long pass, float useMs) => (_openedIn[place], _useMs[place], _uses[place]) = (pass, useMs, 1);

    /// <summary>One use's device time set <paramref name="place"/> opened with (ms; NaN: not known), as a later process re-opens it (OpenTies).</summary>
    internal float UseMs(int place) => _useMs[place];

    /// <summary>A use of whole-pass set <paramref name="place"/> in pass <paramref name="pass"/> (counted in the pass it was opened in).</summary>
    internal void Used(int place, long pass)
    {
        if (_openedIn[place] == pass)
        {
            _uses[place]++;
        }
    }

    // The count of positions of the latest pass ended (clean or not; −1: none yet).
    private int _endedAt = -1;

    /// <summary>
    /// A prompt pass of <paramref name="positions"/> positions ended: whether it is the first since a pass of another count
    /// (or the first of all), the pass that loads that count's kernels, reads or measures its choices and compiles its
    /// code: many times a warm pass (a process's first prompt pass), so not clean. Kept in the spread, it alone would make
    /// the passes' spread several times a pass, and every whole-pass set would go to its uses' segments.
    /// </summary>
    internal bool FirstAt(int positions)
    {
        bool first = positions != _endedAt;
        _endedAt = positions;
        return first;
    }

    /// <summary>
    /// A prompt pass of <paramref name="positions"/> positions ended, <paramref name="ms"/> its device time (NaN: not timed),
    /// <paramref name="measured"/> where a measurement ran inside it or a profile timed it: whether it is clean (none of
    /// those, timed, and not the first at its count: <see cref="FirstAt"/>, which sees every pass), its time then kept in the
    /// spread (<see cref="Passed"/>). The one rule CUDA's, HIP's and Vulkan's PassEnds ask: a slow first pass is no sample.
    /// </summary>
    internal bool Ended(int positions, float ms, bool measured)
    {
        bool first = FirstAt(positions);
        bool clean = !measured && !first && ms > 0;
        if (clean)
        {
            Passed(positions, ms);
        }

        return clean;
    }

    /// <summary>A clean prompt pass of <paramref name="positions"/> positions took <paramref name="ms"/> on the device.</summary>
    internal void Passed(int positions, float ms)
    {
        if (float.IsNaN(ms) || ms <= 0)
        {
            return;
        }

        if (positions != _positions)
        {
            (_positions, _count, _next) = (positions, 0, 0);
        }

        _ms[_next] = ms;
        _next = (_next + 1) % Kept;
        _count = Math.Min(_count + 1, Kept);
    }

    /// <summary>
    /// The clean passes' spread at <paramref name="positions"/> positions, as a share of their median: the noise of a whole-pass
    /// set's paired median (<see cref="StepRetimes.Paired"/>). Each pass but the first and last against the midpoint of its
    /// neighbours (a drift of the passes' times, linear over three passes, cancels), the median of those deviations scaled
    /// to one pass's standard deviation (normal noise: 1.4826 / √1.5), over √2 for the set's two rounds. NaN with fewer than
    /// three passes.
    /// </summary>
    internal float Spread(int positions)
    {
        if (positions != _positions || _count < 3)
        {
            return float.NaN;
        }

        Span<float> deviations = stackalloc float[Kept];
        int first = _count < Kept ? 0 : _next, n = 0;
        for (int i = 1; i + 1 < _count; i++)
        {
            float before = _ms[(first + i - 1) % Kept], at = _ms[(first + i) % Kept], after = _ms[(first + i + 1) % Kept];
            deviations[n++] = MathF.Abs(at - (before + after) / 2);
        }

        return NoiseScale * TuneTiming.Median(deviations[..n]) / Median();
    }

    // One pass's standard deviation from the median absolute deviation of a pass from its neighbours' midpoint (normal
    // noise: 1.4826 / √1.5), over √(StepRetimes.PassChunks / 2): the paired median of a whole-pass set's rounds.
    private static readonly float NoiseScale = 1.4826f / MathF.Sqrt(1.5f) / MathF.Sqrt(StepRetimes.PassChunks / 2f);

    /// <summary>The clean passes' median device time at <paramref name="positions"/> positions (ms), NaN with none.</summary>
    internal float MedianMs(int positions) => positions != _positions || _count == 0 ? float.NaN : Median();

    /// <summary>
    /// At the end of pass <paramref name="pass"/> of <paramref name="positions"/> positions: whether whole-pass set
    /// <paramref name="place"/>, opened in it, has too small a share of a pass for whole passes to tell its lanes apart.
    /// <paramref name="share"/> and <paramref name="spread"/> say why (NaN where no test could be made: false).
    /// </summary>
    internal bool TooSmall(int place, long pass, int positions, out float share, out float spread)
    {
        (share, spread) = (float.NaN, float.NaN);
        if (_openedIn[place] != pass || float.IsNaN(_useMs[place]))
        {
            return false;
        }

        spread = Spread(positions);
        float median = MedianMs(positions);
        if (float.IsNaN(spread) || !(median > 0))
        {
            return false;
        }

        share = _uses[place] * _useMs[place] / median;
        return (1f - TuneTiming.Margin) * share < spread;
    }

    /// <summary>Whether whole-pass set <paramref name="place"/> was opened in pass <paramref name="pass"/>.</summary>
    internal bool OpenedIn(int place, long pass) => _openedIn[place] == pass;

    /// <summary>
    /// <see cref="TooSmall"/>'s test at any pass of <paramref name="positions"/> positions, not only the end of the one the
    /// set was opened in: for a whole-pass set still waiting for its passes, re-tested at each clean pass's end once the clean
    /// passes give a spread (the pass it opened in held its measurement, so no spread could test it there). Its share (its
    /// uses in the pass it opened in, its use's time, over the clean passes' median) and the spread are given back wherever
    /// they are known (NaN where not), for the log; true where the tie bound's part of the share stays below the spread.
    /// </summary>
    internal bool TooSmallNow(int place, int positions, out float share, out float spread)
    {
        (share, spread) = (float.NaN, float.NaN);
        if (float.IsNaN(_useMs[place]))
        {
            return false;
        }

        spread = Spread(positions);
        float median = MedianMs(positions);
        if (median > 0)
        {
            share = _uses[place] * _useMs[place] / median;
        }

        return !float.IsNaN(spread) && !float.IsNaN(share) && (1f - TuneTiming.Margin) * share < spread;
    }

    private float Median()
    {
        Span<float> held = stackalloc float[Kept];
        _ms.AsSpan(0, _count).CopyTo(held);
        return TuneTiming.Median(held[.._count]);
    }
}
