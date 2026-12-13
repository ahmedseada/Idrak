// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu;

/// <summary>
/// How measured candidates are compared, for every device's tuner (CUDA's CudaBackend.Tuning.cs, Vulkan's
/// VulkanBackend.KernelTuning.cs, HIP's HipBackend.Tuning.cs). Pure: the timer is passed in, so tests check the choice
/// without a device.
/// </summary>
internal static class TuneTiming
{
    /// <summary>
    /// Rounds of paired timings per candidate; the median of the pair ratios is kept, so up to eleven outliers (either
    /// way) cannot move the choice. Even, so each candidate runs as often before its reference as after it. 24 (cold;
    /// a replayed measurement half of it): the tuner's measured rule, K12's stage 2 (8 rounds before).
    /// </summary>
    internal const int Rounds = 24;

    /// <summary>
    /// The tie margin (3%): every candidate whose median is within it of the fastest's is a tie (<see cref="TieSet"/>), and
    /// a single candidate other than the formula's choice replaces it only when its confirmation is at least this much faster.
    /// </summary>
    internal const float Margin = 0.97f;

    /// <summary>GPU time (ms) every candidate runs, in turns, before timing, at the least (Warm)…</summary>
    internal const float WarmMinMs = 25f;

    /// <summary>… and at the most, when its speed has not settled before.</summary>
    internal const float WarmMaxMs = 250f;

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
    /// The index of the candidate to keep. Each candidate is timed in pairs with the reference (the formula's choice,
    /// <paramref name="fallback"/>, when it is a candidate, else the first), the two timings back to back, over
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
    /// other they tie, re-timed head to head as above (a lucky first median rarely repeats, while a real gain does).
    /// </summary>
    internal static int Choose(ReadOnlySpan<int> candidates, int fallback, Func<int, float> time, int rounds = Rounds, float margin = Margin,
        float[]? medians = null, bool confirm = true, float[]? confirmation = null, List<int>? tied = null)
    {
        int count = candidates.Length;
        int formula = candidates.IndexOf(fallback);
        int reference = Math.Max(formula, 0);
        var ratios = new float[count * rounds];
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
        }

        medians ??= new float[count];
        for (int c = 0; c < count; c++)
        {
            medians[c] = c == reference ? 1f : Median(ratios.AsSpan(c * rounds, rounds));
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
            return Retimed(set[..members], time, rounds, tied);
        }

        int pick = set[0];
        if (formula < 0 || pick == formula || !confirm)
        {
            return pick;
        }

        var again = new float[rounds];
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
        }

        float second = Median(again);
        if (confirmation is { Length: > 0 })
        {
            confirmation[0] = second;
        }

        if (second < margin || second * margin > 1f)
        {
            return second < margin ? pick : formula;                       // one clearly faster than the other
        }

        Span<int> pair = [pick, formula];                                  // within the margin of each other: a tie
        return Retimed(pair, time, rounds, tied);
    }

    // The tie `set` (indices, the fastest median first) re-timed head to head: its winner's index; `tied`, where given, the
    // set with the winner first.
    private static int Retimed(Span<int> set, Func<int, float> time, int rounds, List<int>? tied)
    {
        int won = HeadToHead(set, time, rounds);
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
    /// <paramref name="tied"/>.
    /// </summary>
    internal static int HeadToHead(ReadOnlySpan<int> tied, Func<int, float> time, int rounds = Rounds)
    {
        int n = tied.Length;
        Span<double> sums = n <= 64 ? stackalloc double[n] : new double[n];
        sums.Clear();
        for (int round = 0; round < rounds; round++)
        {
            for (int i = 0; i < n; i++)
            {
                int at = round % 2 == 0 ? i : n - 1 - i;
                sums[at] += time(tied[at]);
            }
        }

        int best = 0;
        for (int i = 1; i < n; i++)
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
    /// Runs <paramref name="pass"/> (every candidate once; returns its GPU time in ms) until the GPU's speed has settled:
    /// at least <paramref name="minMs"/> of GPU time, then until two consecutive windows of about
    /// <paramref name="windowMs"/> each take the same time per pass within <paramref name="tolerance"/>, or
    /// <paramref name="maxMs"/> in all. Returns the GPU time spent. A GPU that was idle runs at a fraction of its clocks
    /// for the first milliseconds of work; timings taken then compare candidates at another speed than decoding runs at.
    /// With <paramref name="quietMs"/> (a host-timed pass: <see cref="HostQuietMs"/>), the passes also run until the
    /// runtime has compiled nothing for that long of them.
    /// </summary>
    internal static float Warm(Func<float> pass, float minMs = WarmMinMs, float maxMs = WarmMaxMs, float windowMs = 5f, float tolerance = 0.03f,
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

    /// <summary>The median of <paramref name="values"/> (sorted in place; the mean of the middle two for an even count).</summary>
    internal static float Median(Span<float> values)
    {
        values.Sort();
        int n = values.Length;
        return n == 0 ? float.NaN : n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
    }
}

/// <summary>
/// One tie set re-timed head to head inside the real pass (<see cref="PassRetimes"/>): its lanes take the uses of the
/// choice in turns, forwards then backwards (A B B A, three such groups), each use timed as the segment of the pass it
/// starts, and the lane whose segments add up to the least time over the complete groups wins by any amount. A use whose
/// segment did not run as the pass runs it (the device idle within it, a measurement inside it) is refused and taken again
/// by the same lane, so each group stays whole. Pure: the samples are handed in.
/// </summary>
internal sealed class TieRetime
{
    /// <summary>Groups of the lanes' turns (forwards, backwards) the decision waits for.</summary>
    internal const int Groups = 3;

    /// <summary>Uses a sample may take in all (refusals included) before the set is decided with what it has.</summary>
    internal const int AttemptsPerSample = 4;

    private readonly float[] _times;
    private int _taken, _timed, _uses;

    /// <summary>
    /// A tie set of <paramref name="lanes"/> (the candidates' values, the winner of the head to head where it was measured
    /// first).
    /// </summary>
    internal TieRetime(int[] lanes, int groups = Groups)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lanes.Length, 2);
        Lanes = lanes;
        _times = new float[2 * lanes.Length * Math.Max(1, groups)];
        _times.AsSpan().Fill(float.NaN);
    }

    /// <summary>
    /// The tied lanes: the candidates' values, the head to head's winner where it was measured first (the value saved until
    /// decided).
    /// </summary>
    internal int[] Lanes { get; }

    /// <summary>The decided lane's position in <see cref="Lanes"/>, or −1.</summary>
    internal int Decided { get; private set; } = -1;

    /// <summary>
    /// The value the choice stands for now: the decided lane, else the winner of the head to head where it was measured.
    /// </summary>
    internal int Value => Lanes[Math.Max(Decided, 0)];

    /// <summary>Uses taken in all (refused ones included).</summary>
    internal int Attempts { get; private set; }

    /// <summary>The number of the pass's point of the latest use, or of the last point before the set opened (<see cref="PassRetimes"/>).</summary>
    internal long LastPoint { get; set; } = -1;

    /// <summary>The lane the latest use ran.</summary>
    internal int LastLane { get; private set; }

    /// <summary>Every sample is taken (the rest of the uses only mark the pass's segments for the other sets).</summary>
    internal bool Full => _taken >= _times.Length;

    /// <summary>Every sample is timed.</summary>
    internal bool Complete => _timed >= _times.Length;

    /// <summary>The uses allowed are spent without completing (a pass that does not run on the device as it is launched).</summary>
    internal bool Exhausted => Attempts >= AttemptsPerSample * _times.Length;

    /// <summary>The samples a decision waits for.</summary>
    internal int Samples => _times.Length;

    /// <summary>The position in <see cref="Lanes"/> turn <paramref name="turn"/> runs (forwards, then backwards).</summary>
    internal int OrderOf(int turn)
    {
        int n = Lanes.Length;
        turn %= 2 * n;
        return turn < n ? turn : 2 * n - 1 - turn;
    }

    /// <summary>
    /// A use: the sample it times (−1 where every sample is taken or the set is decided) and, in <paramref name="lane"/>,
    /// the lane it runs.
    /// </summary>
    internal int Take(out int lane)
    {
        Attempts++;
        if (Decided >= 0)
        {
            LastLane = lane = Lanes[Decided];
            return -1;
        }

        if (Full)
        {
            LastLane = lane = Lanes[OrderOf(_uses++)];                    // a marker: the turns go on, untimed
            return -1;
        }

        LastLane = lane = Lanes[OrderOf(_taken)];
        _times[_taken] = float.NaN;
        return _taken++;
    }

    /// <summary>
    /// A use that takes no sample (<see cref="PassRetimes.Alone"/>: another set's sample at its point, or its own all
    /// taken): the lane the set stands for now (<see cref="Value"/>), which a use again at the same point runs too.
    /// </summary>
    internal int Hold() => LastLane = Value;

    /// <summary>Sample <paramref name="sample"/> (the latest taken) did not run as the pass runs it: its turn is taken again.</summary>
    internal void Refuse(int sample)
    {
        if (sample >= 0 && sample == _taken - 1)
        {
            _taken = sample;
        }
    }

    /// <summary>Sample <paramref name="sample"/>'s segment took <paramref name="ms"/> on the device.</summary>
    internal void Timed(int sample, float ms)
    {
        if (sample >= 0 && sample < _taken && float.IsNaN(_times[sample]))
        {
            _times[sample] = ms;
            _timed++;
        }
    }

    /// <summary>
    /// Decides the set: of the complete groups (each lane's turns forwards and backwards, every sample timed), the lane
    /// whose samples add up to the least; where no group is complete (a pass that does not repeat the choice, or does not
    /// run it queued), the winner of the head to head where it was measured (position 0).
    /// <paramref name="means"/> receives each lane's mean sample (ms; NaN without a complete group), and the complete
    /// groups are returned.
    /// </summary>
    internal int Decide(float[] means)
    {
        int n = Lanes.Length, per = 2 * n, groups = 0;
        while ((groups + 1) * per <= _times.Length && (groups + 1) * per <= _taken)
        {
            bool whole = true;
            for (int s = groups * per; s < (groups + 1) * per; s++)
            {
                whole &= !float.IsNaN(_times[s]);
            }

            if (!whole)
            {
                break;
            }

            groups++;
        }

        // Each group: each lane's two samples added, over the group's mean of them (a drift within the group cancels); a
        // lane's score is the median of its groups' (a segment the pass upset in one group does not decide).
        var scores = new float[n];
        var sums = new float[n * Math.Max(groups, 1)];
        for (int g = 0; g < groups; g++)
        {
            float mean = 0;
            for (int s = g * per; s < (g + 1) * per; s++)
            {
                sums[OrderOf(s) * groups + g] += _times[s];
                mean += _times[s] / n;
            }

            for (int i = 0; i < n; i++)
            {
                sums[i * groups + g] /= Math.Max(mean, 1e-9f);
            }
        }

        int best = 0;
        for (int i = 0; i < n; i++)
        {
            var own = sums.AsSpan(i * groups, groups);
            scores[i] = groups == 0 ? float.NaN : TuneTiming.Median(own);
            if (scores[i] < scores[best])
            {
                best = i;
            }
        }

        // The log's means: each lane's median group (its two samples' mean), in ms.
        for (int i = 0; i < n; i++)
        {
            var own = new float[groups];
            for (int g = 0; g < groups; g++)
            {
                for (int s = g * per; s < (g + 1) * per; s++)
                {
                    own[g] += OrderOf(s) == i ? _times[s] / 2 : 0;
                }
            }

            means[i] = groups == 0 ? float.NaN : TuneTiming.Median(own);
        }

        Decided = groups == 0 ? 0 : best;
        return groups;
    }
}

/// <summary>
/// How a device marks the pass's points for <see cref="PassRetimes"/>: point slot <c>slot</c>'s time recorded on its work
/// queue (an event, a timestamp), whether the device has passed it, the device time between two it has passed, and a wait
/// for one.
/// </summary>
internal interface IPassClock
{
    /// <summary>Records point slot <paramref name="slot"/>'s time on the work queue, after the work issued so far.</summary>
    void Mark(int slot);

    /// <summary>Whether the device has passed point slot <paramref name="slot"/> (without waiting).</summary>
    bool Reached(int slot);

    /// <summary>The device time (ms) from point slot <paramref name="from"/> to <paramref name="to"/> (both passed).</summary>
    float Between(int from, int to);

    /// <summary>Waits until the device has passed point slot <paramref name="slot"/>.</summary>
    void Await(int slot);
}

/// <summary>
/// Tie sets re-timed head to head inside the real pass (the owner's tie rule, 2026-12-07): a prompt's choices are timed
/// cold, one product alone after a read of twice the L2, and lanes those timings tie ran clearly apart in the real pass
/// (Q4_K's gate/up lanes 232 and 244, the rest of the prompt's kernels the same). Each tied choice opened here
/// (<see cref="Open"/>: the choice's record holds <see cref="Code"/> of its place until it is decided) runs its lanes in
/// turns at its uses in the pass (<see cref="TieRetime"/>), and every use marks a point on the device's work queue: the
/// segment from one point to the next is the time the pass spends from that use to the next tied use, the product and the
/// work after it as the pass runs them (its neighbours, the L2 as the pass leaves it, a kernel launched while the one
/// before it ends). Uses with no launch between them share a point (a product's lane and the choices made for that lane).
/// A segment counts only where the device had not reached its first point when its last was marked (it ran queued, as a
/// pass runs; a host wait or a measurement inside it fails that), else its sample is taken again. A set is decided when
/// its groups are timed, when its uses are spent (<see cref="TieRetime.Exhausted"/>) or when it is not used for
/// <see cref="Stale"/> points while others are (a choice the pass does not repeat: the winner of the head to head where it
/// was measured, <see cref="TuneTiming.Choose"/>); decided sets
/// keep marking their uses until every set is decided, so no segment changes what it holds while others are timed. Fixed
/// arrays held by the backend, indexed by place: no lookup.
/// </summary>
internal sealed class PassRetimes
{
    /// <summary>Tie sets re-timed at once (a tie past them is re-timed head to head where it is measured).</summary>
    internal const int Capacity = 128;

    /// <summary>Points in flight: the device's own slots (events, timestamps) the clock holds.</summary>
    internal const int Points = 256;

    /// <summary>
    /// Marks the host may be ahead of the device before it waits for the oldest segment's end: the segments are then read,
    /// and the sets decided, a few layers after they run (the device keeps the rest queued, so it does not idle).
    /// </summary>
    internal const int InFlight = 64;

    /// <summary>Samples one point carries (a product's choices made at one place).</summary>
    internal const int PerPoint = 8;

    /// <summary>Points a set may go unused while others are used before it is decided with what it has.</summary>
    internal const int Stale = 64;

    private readonly TieRetime?[] _sets = new TieRetime?[Capacity];
    private readonly int[] _pointSet = new int[Points * PerPoint];
    private readonly int[] _pointSample = new int[Points * PerPoint];
    private readonly int[] _pointCount = new int[Points];
    private readonly bool[] _pointValid = new bool[Points];
    private long _recorded, _drained, _markedAt = long.MinValue;
    private int _open;

    /// <summary>The record value that stands for tie set <paramref name="index"/> until it is decided.</summary>
    internal static int Code(int index) => int.MinValue + index;

    /// <summary>Whether <paramref name="value"/> is a tie set's <see cref="Code"/>, and its place.</summary>
    internal static bool IsCode(int value, out int index)
    {
        index = value - int.MinValue;
        return (uint)index < Capacity;
    }

    /// <summary>Tie set <paramref name="index"/>.</summary>
    internal TieRetime this[int index] => _sets[index]!;

    /// <summary>Tie set <paramref name="index"/>, or null where that place is free.</summary>
    internal TieRetime? At(int index) => (uint)index < Capacity ? _sets[index] : null;

    /// <summary>Whether any set is open.</summary>
    internal bool Any => _open > 0;

    /// <summary>
    /// One set re-timed at a point (default): of the undecided sets used at one point (no launch between their uses: a
    /// product's lane and the choices made for that lane, a group's products), only the first takes its sample there; the
    /// others run the lane they stand for (<see cref="TieRetime.Hold"/>), as does a set whose samples are all taken while
    /// they wait to be timed. A segment then differs between its samples by one set's lane alone: sets that took their
    /// samples together were each timed over the others' turns (a lane's own choices alternating under it, a group's
    /// other product changing lanes), and kept lanes the pass ran clearly slower (VK3L). The sets of one point are so
    /// re-timed in the order they are asked (a lane's own choices after it). False (IDRAK_CUDA_HIDE's or IDRAK_VULKAN_HIDE's
    /// retime.alone): every undecided set used at a point takes its sample there, and a set whose samples are all taken
    /// takes its turns on, untimed.
    /// </summary>
    internal bool Alone { get; set; } = true;

    /// <summary>
    /// Opens a tie set of <paramref name="lanes"/> (the head to head's winner where it was measured first; every lane of the
    /// tie re-timed, in as many groups as give about twelve samples, at least one): its place, or −1 where every place is
    /// taken (the winner of the head to head where it was measured then stands).
    /// </summary>
    internal int Open(int[] lanes)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is null)
            {
                _sets[i] = new TieRetime(lanes, Math.Max(1, 2 * TieRetime.Groups / lanes.Length)) { LastPoint = _recorded - 1 };
                _open++;
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// A use of set <paramref name="index"/> in the pass, the device having had <paramref name="launches"/> launches: marks
    /// a point where a launch came since the last one (closing the segment before it), takes the set's sample there, and
    /// returns the lane to run. A use again at the set's own latest point (no launch since) runs the same lane, untaken.
    /// </summary>
    internal int Use(int index, long launches, IPassClock clock)
    {
        var set = this[index];
        if (launches != _markedAt || _recorded == 0)
        {
            if (_recorded - _drained >= InFlight)
            {
                clock.Await(Slot(_drained + 1));                           // the oldest segment's end: the host that far ahead
                Drain(clock);
            }

            if (_recorded > 0)
            {
                Close(_recorded - 1, clock);
            }

            int slot = Slot(_recorded);
            _pointCount[slot] = 0;
            clock.Mark(slot);
            _recorded++;
            _markedAt = launches;
        }
        else if (set.LastPoint == _recorded - 1 && set.Attempts > 0)
        {
            return set.LastLane;                                           // used again at its own point: the same lane
        }

        long point = _recorded - 1;
        set.LastPoint = point;
        if (Alone && set.Decided < 0 && (set.Full || _pointCount[Slot(point)] > 0))
        {
            return set.Hold();                                             // another set's sample here, or its own all taken
        }

        int sample = set.Take(out int lane);
        if (sample >= 0)
        {
            int at = Slot(point);
            if (_pointCount[at] < PerPoint)
            {
                _pointSet[at * PerPoint + _pointCount[at]] = index;
                _pointSample[at * PerPoint + _pointCount[at]++] = sample;
            }
            else
            {
                set.Refuse(sample);
            }
        }

        return lane;
    }

    // Point `point`'s segment ends where the next is marked: it counts where the device had not reached the point yet
    // (the segment ran queued, as the pass runs), else its samples are taken again.
    private void Close(long point, IPassClock clock)
    {
        int at = Slot(point);
        bool valid = !clock.Reached(at);
        _pointValid[at] = valid;
        if (!valid)
        {
            for (int j = 0; j < _pointCount[at]; j++)
            {
                _sets[_pointSet[at * PerPoint + j]]?.Refuse(_pointSample[at * PerPoint + j]);
            }

            _pointCount[at] = 0;
        }
    }

    /// <summary>Times the closed segments the device has run (in order; stops at the first it has not).</summary>
    internal void Drain(IPassClock clock)
    {
        while (_drained < _recorded - 1)
        {
            int at = Slot(_drained), next = Slot(_drained + 1);
            if (_pointValid[at] && _pointCount[at] > 0)
            {
                if (!clock.Reached(next))
                {
                    return;
                }

                float ms = clock.Between(at, next);
                for (int j = 0; j < _pointCount[at]; j++)
                {
                    _sets[_pointSet[at * PerPoint + j]]?.Timed(_pointSample[at * PerPoint + j], ms);
                }
            }

            _drained++;
        }
    }

    /// <summary>
    /// The place of an open set ready to be decided (complete, spent, or unused for <see cref="Stale"/> points), or −1.
    /// </summary>
    internal int Ready()
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0 } set && (set.Complete || set.Exhausted || _recorded - 1 - set.LastPoint >= Stale))
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>Whether every open set is decided (they may all be closed then).</summary>
    internal bool AllDecided
    {
        get
        {
            for (int i = 0; i < Capacity; i++)
            {
                if (_sets[i] is { Decided: < 0 })
                {
                    return false;
                }
            }

            return true;
        }
    }

    /// <summary>Releases set <paramref name="index"/> (every set once <see cref="AllDecided"/>); the points start over when none is left.</summary>
    internal void Release(int index)
    {
        if (_sets[index] is not null)
        {
            _sets[index] = null;
            _open--;
        }

        if (_open == 0)
        {
            (_recorded, _drained, _markedAt) = (0, 0, long.MinValue);
        }
    }

    /// <summary>Forgets every set (tests: measured anew).</summary>
    internal void Clear()
    {
        Array.Clear(_sets);
        _open = 0;
        (_recorded, _drained, _markedAt) = (0, 0, long.MinValue);
    }

    private static int Slot(long point) => (int)(point % Points);
}
