// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Abstraction.Devices;

// The real pass's re-time of measured choices' ties (the owner's tie rule), shared by every device's tuner: CUDA's and
// Vulkan's (Idrak.Gpu: CudaBackend.Retime.cs, VulkanBackend.Retime.cs, on the device's events or timestamps) and the
// CPU's (CpuBackend.Retime.cs, on the host's clock: IPassClock.Synchronous). Pure: the device's clock is handed in.
/// <summary>
/// One tie set re-timed head to head inside the real pass (<see cref="PassRetimes"/>): its lanes take the uses of the
/// choice in turns, forwards then backwards (A B B A, three such groups), each use timed as the segment of the pass it
/// starts. In each complete group a lane's two samples are added and divided by the group's mean of the lanes' sums (a
/// drift within the group cancels); the lane whose median of those ratios over the groups is the least wins by any amount
/// (a segment the pass upset in one group does not decide). A use whose
/// segment did not run as the pass runs it (the device idle within it, a measurement inside it) is refused and taken again
/// by the same lane, so each group stays whole. Pure: the samples are handed in.
/// </summary>
internal sealed class TieRetime
{
    /// <summary>
    /// Groups of the lanes' turns (forwards, backwards) the decision waits for, whatever the lanes: three, so the median of
    /// their ratios leaves out a group the pass upset (a single group, as a tie of four or more lanes took when the groups
    /// were cut to about twelve samples, decided the laptop's decoding gate/up pair on a 0.7 % reading the replayed step
    /// did not bear out).
    /// </summary>
    internal const int Groups = 3;

    /// <summary>Uses a sample may take in all (refusals included) before the set is decided with what it has.</summary>
    internal const int AttemptsPerSample = 4;

    private readonly float[] _times, _partial;
    private readonly int[] _segments, _need, _tickets;
    private int _taken, _timed, _uses, _ticket;

    // The launches between the set's uses at points of their own, newest last (a ring), and how many were seen: its period.
    private readonly long[] _deltas = new long[8];
    private int _seen;
    private long _lastLaunches = -1;

    /// <summary>
    /// A tie set of <paramref name="lanes"/> (the candidates' values, the winner of the head to head where it was measured
    /// first).
    /// </summary>
    internal TieRetime(int[] lanes, int groups = Groups)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lanes.Length, 2);
        Lanes = lanes;
        int samples = 2 * lanes.Length * Math.Max(1, groups);
        _times = new float[samples];
        _times.AsSpan().Fill(float.NaN);
        (_partial, _segments, _need, _tickets) = (new float[samples], new int[samples], new int[samples], new int[samples]);
    }

    /// <summary>
    /// The set's uses a sample takes (<see cref="PassRetimes.Alone"/>): one at each place the pass uses the choice at (a
    /// shape two products of a layer share: its queries' and its output's), learned from the launches between its uses
    /// (<see cref="Observe"/>: the smallest k whose last 2k of them repeat every k); 0 while learning. A sample runs one
    /// lane at all of them and is timed by their segments added, so a lane is timed wherever its choice applies.
    /// </summary>
    internal int Period { get; private set; }

    /// <summary>The uses still to come in the sample being taken, and that sample (−1: none).</summary>
    internal int CycleLeft { get; set; }

    internal int CycleSample { get; set; } = -1;

    /// <summary>The number of the pass's point of the set's latest use (−1: none yet).</summary>
    internal long UsedAt { get; set; } = -1;

    /// <summary>The set's uses at points of its own, and the most points between two of them (0: fewer than two uses).</summary>
    internal int Uses { get; private set; }

    internal long Gap { get; private set; }

    /// <summary>
    /// The device's launches at the set's latest use, or at the ask that measured it where it opened there (−1: neither), and
    /// the most launches between two of them (0: not known yet).
    /// </summary>
    internal long LastLaunches { get; private set; } = -1;

    internal long LaunchGap { get; private set; }

    /// <summary>
    /// Whether the pass or step reached the set's choice: a use, or the ask that measured it (a decoding step's set opened
    /// inside a running step: <see cref="PassRetimes.Open"/>'s askedAt), which the step evidently runs.
    /// </summary>
    internal bool Reached => UsedAt >= 0 || _askedAtOpen;

    private bool _askedAtOpen;

    /// <summary>The ask that measured the set, the device having had <paramref name="launches"/> launches (it opened there).</summary>
    internal void AskedAtOpen(long launches) => (_askedAtOpen, LastLaunches) = (true, launches);

    /// <summary>
    /// A use at the pass's point <paramref name="point"/> (a point of its own), the device having had
    /// <paramref name="launches"/> launches: its gaps from the one before counted, the use made the latest.
    /// </summary>
    internal void UsedAtPoint(long point, long launches)
    {
        if (UsedAt >= 0 && point > UsedAt)
        {
            Gap = Math.Max(Gap, point - UsedAt);
        }

        if (LastLaunches >= 0 && launches > LastLaunches)
        {
            LaunchGap = Math.Max(LaunchGap, launches - LastLaunches);
        }

        (LastPoint, UsedAt, Uses, LastLaunches) = (point, point, Uses + 1, launches);
    }

    /// <summary>
    /// A use at a point of its own, the device having had <paramref name="launches"/> launches: learns the set's period
    /// (<see cref="Period"/>; after 16 uses without one, a use a sample).
    /// </summary>
    internal void Observe(long launches)
    {
        if (Period > 0)
        {
            return;
        }

        if (_lastLaunches >= 0)
        {
            _deltas[_seen++ % _deltas.Length] = launches - _lastLaunches;
        }

        _lastLaunches = launches;
        int known = Math.Min(_seen, _deltas.Length);
        for (int k = 1; 2 * k <= known; k++)
        {
            bool repeats = true;
            for (int i = 0; i < k; i++)
            {
                repeats &= Delta(i) == Delta(i + k);
            }

            if (repeats)
            {
                Period = k;
                return;
            }
        }

        if (_seen >= 2 * _deltas.Length)
        {
            Period = 1;
        }

        // The i-th newest delta.
        long Delta(int i) => _deltas[(_seen - 1 - i) % _deltas.Length];
    }

    /// <summary>The ticket of sample <paramref name="sample"/>'s latest take (its segments carry it: a refused take's do not count).</summary>
    internal int Ticket(int sample) => (uint)sample < (uint)_tickets.Length ? _tickets[sample] : 0;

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

    /// <summary>
    /// Whether it is a decoding step's set (HIP's ties of a step's size): its uses come in the decoding steps, so a fill
    /// decodes for it (PassRetimes.StepPending, Backend.StepChoicesOpen). It changes nothing in how it is re-timed.
    /// </summary>
    internal bool Step { get; init; }

    /// <summary>For IDRAK_TUNE_LOG: the time from its first sample taken to its decision (to now while undecided), in seconds.</summary>
    internal double Seconds => _began == 0 ? 0 : ((_ended != 0 ? _ended : Stopwatch.GetTimestamp()) - _began) / (double)Stopwatch.Frequency;

    private long _began, _ended;

    /// <summary>
    /// For IDRAK_TUNE_LOG, once decided: the scores the decision compared (<see cref="Decide"/>'s), "relative a=1.004,
    /// b=0.996": each lane's median, over the complete groups, of its two samples' sum to the group's mean of the lanes'
    /// sums, the least winning (the device times beside them are each lane's own median group, which may differ).
    /// </summary>
    internal string RelativeText(float[] scores) => "relative " + string.Join(", ",
        Lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={scores[i]:F3}")));

    /// <summary>For IDRAK_TUNE_LOG, once decided: "N uses in S s, how it ended".</summary>
    internal string CostText() => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{Attempts} uses in {Seconds:F1} s, ")
        + (_closed.Length > 0 ? _closed : Complete ? "decided over every group" : Exhausted ? "decided with what its uses gave" : "decided when the pass stopped using it");

    /// <summary>For the log: why the set closed on its first lane (its limit passed, or it can never be timed); empty where it was decided over its samples.</summary>
    internal string ClosedText => _closed;

    /// <summary>The number of the pass's point of the latest use, or of the last point before the set opened (<see cref="PassRetimes"/>).</summary>
    internal long LastPoint { get; set; } = -1;

    /// <summary>The lane the latest use ran.</summary>
    internal int LastLane { get; private set; }

    /// <summary>Every sample is taken (the rest of the uses only mark the pass's segments for the other sets).</summary>
    internal bool Full => _taken >= _times.Length;

    /// <summary>Every sample is timed.</summary>
    internal bool Complete => _timed >= _times.Length;

    /// <summary>
    /// The uses allowed are spent without completing (a pass that does not run on the device as it is launched): its
    /// samples' takes (refusals included), or its uses past every sample taken (<see cref="WaitedFull"/>) once they pass
    /// what the segments' reading lags behind them (<see cref="PassRetimes.InFlight"/>) and a set unused may wait
    /// (<see cref="PassRetimes.Stale"/>): a sample whose segments are never all timed held the set's uses for good.
    /// </summary>
    internal bool Exhausted => Attempts >= AttemptsPerSample * _times.Length || _fullWaits > PassRetimes.InFlight + PassRetimes.Stale;

    private int _fullWaits;

    /// <summary>A use while every sample is taken and some is not timed yet (<see cref="Exhausted"/> counts them).</summary>
    internal void WaitedFull() => _fullWaits++;

    private readonly long _opened = Stopwatch.GetTimestamp();

    /// <summary>
    /// Whether the set has stayed undecided past the re-time's limit since it opened (ComputeResources.RetimeLimit; zero:
    /// no limit): it is then decided on its first lane, whatever its samples (<see cref="Decide"/>).
    /// </summary>
    internal bool Overdue => ComputeResources.RetimeLimit > TimeSpan.Zero && Decided < 0 && Stopwatch.GetElapsedTime(_opened) > ComputeResources.RetimeLimit;

    /// <summary>
    /// Whether the set can never be timed (CpuRetimes.PassEnds: a pass used it only on threads whose pass is not the one
    /// timed, a parallel loop's workers): it is then decided on its first lane, its measurement's (<see cref="Decide"/>).
    /// </summary>
    internal bool Untimeable { get; set; }

    // Why the set closed on its first lane (empty: decided over its samples), for the log.
    private string _closed = "";

    /// <summary>The samples a decision waits for.</summary>
    internal int Samples => _times.Length;

    /// <summary>The choice's site, for the log (its operation and shape; empty where its backend names none).</summary>
    internal string Site { get; init; } = "";

    /// <summary>
    /// Uses of the set from a thread whose pass is not the one being timed (the CPU's: a parallel loop's worker), which run
    /// its standing lane and take no sample (CpuRetimes.Use); since the last pass ended, and in all.
    /// </summary>
    internal int ForeignUses { get; set; }

    internal int ForeignInPass { get; set; }

    /// <summary>The set's own uses since the last pass ended (CpuRetimes.PassEnds).</summary>
    internal int UsesInPass { get; set; }

    /// <summary>For the log: where the set stands (its site, lanes, uses, samples taken and timed, places learnt).</summary>
    internal string StatusText(long unusedFor) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"{(Site.Length > 0 ? Site : "a tie")} (lanes {string.Join(" ", Lanes)}: {Uses} uses at points of its own, {Attempts} samples taken of {Samples} (taken now {_taken}, timed {_timed}), places {(Period == 0 ? "being learnt" : Period.ToString(System.Globalization.CultureInfo.InvariantCulture))}, unused for {unusedFor} points{(ForeignUses > 0 ? $", {ForeignUses} uses on other threads" : "")}{(Reached ? "" : ", not reached")})");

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
    internal int Take(out int lane, int segments = 1)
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
        (_times[_taken], _partial[_taken], _segments[_taken], _need[_taken], _tickets[_taken]) = (float.NaN, 0f, 0, Math.Max(1, segments), ++_ticket);
        if (_began == 0)
        {
            _began = Stopwatch.GetTimestamp();                             // its first sample: the cost the log shows
        }

        return _taken++;
    }

    /// <summary>
    /// A use that takes no sample (<see cref="PassRetimes.Alone"/>: another set's sample at its point, or its own all
    /// taken): the lane the set stands for now (<see cref="Value"/>), which a use again at the same point runs too.
    /// </summary>
    internal int Hold() => LastLane = Value;

    /// <summary>A use held on <paramref name="lane"/> (<see cref="PassRetimes.Hold"/>), no sample taken: a use again at the same point runs it too.</summary>
    internal int HoldOn(int lane) => LastLane = lane;

    /// <summary>Sample <paramref name="sample"/> (the latest taken) did not run as the pass runs it: its turn is taken again.</summary>
    internal void Refuse(int sample)
    {
        if (sample >= 0 && sample == _taken - 1)
        {
            _taken = sample;
            _tickets[sample] = 0;                                          // its segments still to be read do not count
            if (sample == CycleSample)
            {
                (CycleLeft, CycleSample) = (0, -1);
            }
        }
    }

    /// <summary>
    /// A segment of sample <paramref name="sample"/> (taken with <paramref name="ticket"/>) took <paramref name="ms"/> on the
    /// device: the sample is timed once each of its uses' segments is.
    /// </summary>
    internal void Timed(int sample, int ticket, float ms)
    {
        if (sample >= 0 && sample < _taken && float.IsNaN(_times[sample]) && ticket != 0 && _tickets[sample] == ticket)
        {
            _partial[sample] += ms;
            if (++_segments[sample] >= _need[sample])
            {
                _times[sample] = _partial[sample];
                _timed++;
            }
        }
    }

    /// <summary>
    /// Decides the set: of the complete groups (each lane's turns forwards and backwards, every sample timed), each lane's
    /// two samples of a group added and divided by the group's mean of the lanes' sums, and the lane whose median of those
    /// ratios is the least wins; where no group is complete (a pass that does not repeat the choice, or does not run it
    /// queued), the winner of the head to head where it was measured (position 0). <paramref name="means"/> receives each
    /// lane's median group mean (ms; NaN without a complete group), <paramref name="scores"/> (where given) the medians of
    /// the ratios the decision compared (NaN so too), and the complete groups are returned.
    /// </summary>
    internal int Decide(float[] means, float[]? scores = null)
    {
        _ended = Stopwatch.GetTimestamp();
        if (!Complete && (Untimeable || Overdue))
        {
            // Closed on its first lane: a set no pass can time (its uses all on threads whose pass is not timed), or one
            // undecided past the re-time's limit (lanes the pass cannot tell apart, segments never all timed).
            _closed = Untimeable
                ? "closed on its measurement's winner: the pass used it only on threads whose pass is not timed (a parallel loop's workers)"
                : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"closed on its first lane: undecided past the re-time's limit of {ComputeResources.RetimeLimit.TotalSeconds:0.#} s (IDRAK_RETIME_LIMIT_S)");
            means.AsSpan().Fill(float.NaN);
            scores?.AsSpan().Fill(float.NaN);
            Decided = 0;
            return 0;
        }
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
        var ranked = new float[n];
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
            ranked[i] = groups == 0 ? float.NaN : MedianOf(own);
            if (ranked[i] < ranked[best])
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

            means[i] = groups == 0 ? float.NaN : MedianOf(own);
        }

        if (scores is not null)
        {
            ranked.AsSpan(0, Math.Min(n, scores.Length)).CopyTo(scores);
        }

        Decided = groups == 0 ? 0 : best;
        return groups;
    }

    // The median of `values` (sorted in place; the mean of the middle two for an even count).
    private static float MedianOf(Span<float> values)
    {
        values.Sort();
        int n = values.Length;
        return n == 0 ? float.NaN : n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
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

    /// <summary>
    /// Whether the device has passed point slot <paramref name="slot"/> (without waiting); a <see cref="Synchronous"/>
    /// clock's: whether the segment from it was upset (a measurement ran inside it).
    /// </summary>
    bool Reached(int slot);

    /// <summary>
    /// Whether the work runs as it is issued (the CPU: the host's clock): every point is passed when the next is marked, a
    /// segment counts unless <see cref="Reached"/> says it was upset, and it is read at once. Default: false.
    /// </summary>
    bool Synchronous => false;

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
/// was measured, TuneTiming.Choose); decided sets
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

    /// <summary>
    /// Points a decoding step's set (<see cref="TieRetime.Step"/>) may go unused before its own gap between uses is known: it
    /// is used about once a step (a model's head), and a step's other ties mark more points than <see cref="Stale"/> between
    /// two of its uses. Once it has one, four times its longest gap (at least <see cref="Stale"/>).
    /// </summary>
    internal const int StepStale = 1024;

    /// <summary>
    /// Launches a decoding step's set may go unused before its own gap between uses is known (the device runs on, the steps
    /// as they are, while no other tie marks a point: a set the steps no longer reach would otherwise hold their recording
    /// off for good, HipBackend.CaptureEnabled). Once it has one, four times its longest gap in launches.
    /// </summary>
    internal const long StepStaleLaunches = 16384;

    private readonly TieRetime?[] _sets = new TieRetime?[Capacity];
    private readonly int[] _pointSet = new int[Points * PerPoint];
    private readonly int[] _pointSample = new int[Points * PerPoint];
    private readonly int[] _pointTicket = new int[Points * PerPoint];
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
    /// re-timed in the order they are asked (a lane's own choices after it). A sample runs one lane at every place the
    /// set is used in the pass (TieRetime.Period: a shape a layer's queries and output share) and is timed by those places'
    /// segments added; where another set's sample holds one of its places, the sample is taken again: a set sampled at one
    /// of its places while holding at another was timed where its choice only partly applied. False (IDRAK_CUDA_HIDE's or
    /// IDRAK_VULKAN_HIDE's retime.alone): every undecided set used at a point takes its sample there, a use a sample, and a
    /// set whose samples are all taken takes its turns on, untimed.
    /// </summary>
    internal bool Alone { get; set; } = true;

    /// <summary>
    /// Opens a tie set of <paramref name="lanes"/> (the head to head's winner where it was measured first; every lane of the
    /// tie re-timed, in <see cref="TieRetime.Groups"/> groups whatever its lanes): its place, or −1 where every place is
    /// taken (the winner of the head to head where it was measured then stands).
    /// </summary>
    internal int Open(int[] lanes, bool step = false, long askedAt = -1, string site = "")
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is null)
            {
                _sets[i] = new TieRetime(lanes) { LastPoint = _recorded - 1, Step = step, Site = site };
                if (step && askedAt >= 0)
                {
                    _sets[i]!.AskedAtOpen(askedAt);                        // measured at a use of the step: the step reaches it
                }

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
    /// <paramref name="stepLaunches"/> (−1: <paramref name="launches"/>): the launches a decoding step's set's launch bound
    /// counts (<see cref="Unused"/>: HIP's, its measurements' launches left out).
    /// </summary>
    internal int Use(int index, long launches, IPassClock clock, long stepLaunches = -1)
    {
        var set = this[index];
        if (launches != _markedAt || _recorded == 0)
        {
            MarkPoint(launches, clock);
        }
        else if (set.UsedAt == _recorded - 1)
        {
            return set.LastLane;                                           // used again at its own point: the same lane
        }

        long point = _recorded - 1;
        set.UsedAtPoint(point, stepLaunches >= 0 ? stepLaunches : launches);
        int at = Slot(point);
        if (Alone && set.Decided < 0)
        {
            // One set's sample a point, and a sample one lane at every place the set is used (its period: TieRetime.Period),
            // timed by those places' segments added: a sample interrupted by another set's at one of its places is taken
            // again, the set running the lane it stands for there.
            set.Observe(launches);
            bool another = _pointCount[at] > 0;
            if (set.CycleLeft > 0)
            {
                if (another || !Record(at, index, set.CycleSample, set.Ticket(set.CycleSample)))
                {
                    set.Refuse(set.CycleSample);
                    return set.Hold();
                }

                set.CycleLeft--;
                return set.LastLane;
            }

            if (set.Period == 0 || set.Full || another)
            {
                if (set.Full)
                {
                    set.WaitedFull();                                      // all taken, some not timed: bounded (TieRetime.Exhausted)
                }

                return set.Hold();                                         // learning its places, all taken, or another set's sample here
            }

            int taken = set.Take(out int cycleLane, set.Period);
            (set.CycleSample, set.CycleLeft) = (taken, set.Period - 1);
            if (!Record(at, index, taken, set.Ticket(taken)))
            {
                set.Refuse(taken);
            }

            return cycleLane;
        }

        int sample = set.Take(out int lane);
        if (sample >= 0 && !Record(at, index, sample, set.Ticket(sample)))
        {
            set.Refuse(sample);
        }

        return lane;
    }

    /// <summary>
    /// A use of set <paramref name="index"/> that takes no sample and runs <paramref name="lane"/>, one of its lanes (HIP's
    /// composition, Split, while a choice it asks inside is still re-timed: that inner choice takes its samples at this point
    /// first, and the set samples once it is decided, timing the composition the step then runs). The point is marked as
    /// <see cref="Use"/> marks it, and the set stays pending and is kept from going stale (<see cref="Ready"/>), its places
    /// learnt (<see cref="TieRetime.Period"/>); a sample it had begun is taken again later. A use again at the same point runs
    /// the same lane. <paramref name="stepLaunches"/>: <see cref="Use"/>'s.
    /// </summary>
    internal int Hold(int index, long launches, IPassClock clock, int lane, long stepLaunches = -1)
    {
        var set = this[index];
        if (launches != _markedAt || _recorded == 0)
        {
            MarkPoint(launches, clock);
        }
        else if (set.UsedAt == _recorded - 1)
        {
            return set.LastLane;                                           // used again at its own point: the same lane
        }

        long point = _recorded - 1;
        set.UsedAtPoint(point, stepLaunches >= 0 ? stepLaunches : launches);
        if (set.CycleLeft > 0)
        {
            set.Refuse(set.CycleSample);                                   // a sample begun over its places: taken again
        }

        set.Observe(launches);
        return set.HoldOn(lane);
    }

    // Marks the pass's next point at `launches` launches (closing the segment before it), waiting for the oldest segment's
    // end first where the host is InFlight marks ahead of the device.
    private void MarkPoint(long launches, IPassClock clock)
    {
        if (_recorded - _drained >= InFlight)
        {
            clock.Await(Slot(_drained + 1));                               // the oldest segment's end: the host that far ahead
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

    /// <summary>
    /// A point with no use, the device having had <paramref name="launches"/> launches (a pass ending: the CPU's prompt pass,
    /// CpuRetimes.PassEnds): closes the latest use's segment there, so the segment holds no work past it; the point carries
    /// no sample, and nothing where no set is open or nothing was marked since the last point.
    /// </summary>
    internal void End(long launches, IPassClock clock)
    {
        if (_open == 0 || _recorded == 0 || launches == _markedAt)
        {
            return;
        }

        if (_recorded - _drained >= InFlight)
        {
            clock.Await(Slot(_drained + 1));
            Drain(clock);
        }

        Close(_recorded - 1, clock);
        int slot = Slot(_recorded);
        _pointCount[slot] = 0;
        clock.Mark(slot);
        _recorded++;
        _markedAt = launches;
    }

    // Records set `index`'s sample (and its take's ticket) at point slot `at`; false where the point carries PerPoint already.
    private bool Record(int at, int index, int sample, int ticket)
    {
        if (_pointCount[at] >= PerPoint)
        {
            return false;
        }

        _pointSet[at * PerPoint + _pointCount[at]] = index;
        _pointTicket[at * PerPoint + _pointCount[at]] = ticket;
        _pointSample[at * PerPoint + _pointCount[at]++] = sample;
        return true;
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
                if (!clock.Synchronous && !clock.Reached(next))
                {
                    return;
                }

                float ms = clock.Between(at, next);
                for (int j = 0; j < _pointCount[at]; j++)
                {
                    _sets[_pointSet[at * PerPoint + j]]?.Timed(_pointSample[at * PerPoint + j], _pointTicket[at * PerPoint + j], ms);
                }
            }

            _drained++;
        }
    }

    /// <summary>
    /// The place of an open set ready to be decided (complete, spent, or unused for <see cref="Stale"/> points), or −1.
    /// </summary>
    internal int Ready(long launches = -1)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0 } set && (set.Complete || set.Exhausted || set.Untimeable || set.Overdue || Unused(set, launches)))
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

    /// <summary>
    /// Whether a set the pass still uses is undecided (used, within the last <see cref="Stale"/> points; one not used yet
    /// is not): a fill runs passes on while one is (a set the pass no longer uses is decided at its next look, Ready, with
    /// what it has). One no pass can time (<see cref="TieRetime.Untimeable"/>) or past the re-time's limit
    /// (<see cref="TieRetime.Overdue"/>) is not: no pass would decide it.
    /// </summary>
    internal bool Pending => PendingOf(steps: false);

    /// <summary>
    /// Whether a decoding step's set (<see cref="TieRetime.Step"/>) is <see cref="Pending"/>: its samples come from the
    /// decoding steps, so a fill decodes for it (Backend.StepChoicesOpen).
    /// </summary>
    internal bool StepPending => PendingOf(steps: true);

    /// <summary>
    /// <see cref="Pending"/> and <see cref="StepPending"/> where the device has had <paramref name="launches"/> launches: a
    /// decoding step's set also unused once the device ran past its launch bound without it (<see cref="Unused"/>).
    /// </summary>
    internal bool PendingAt(long launches, bool steps) => PendingOf(steps, launches);

    /// <summary>
    /// Whether <paramref name="set"/> has gone unused while others were used for long enough to be decided with what it has
    /// (the pass or step no longer reaching it): <see cref="Stale"/> points; a decoding step's set four times its own longest
    /// gap between uses, at least <see cref="Stale"/>, and <see cref="StepStale"/> before it has one, or, the device having
    /// had <paramref name="launches"/> launches (−1: not known), four times its longest gap in launches, and
    /// <see cref="StepStaleLaunches"/> before it has one.
    /// </summary>
    internal bool Unused(TieRetime set, long launches = -1)
    {
        long lag = _recorded - 1 - set.LastPoint;
        if (!set.Step)
        {
            return lag >= Stale;
        }

        return lag >= (set.Gap > 0 ? Math.Max(Stale, 4 * set.Gap) : StepStale)
               || launches >= 0 && set.LastLaunches >= 0 && launches - set.LastLaunches > (set.LaunchGap > 0 ? 4 * set.LaunchGap : StepStaleLaunches);
    }

    /// <summary>For the log: each undecided set's status (<see cref="TieRetime.StatusText"/>) added to <paramref name="into"/>.</summary>
    internal void DescribeOpen(List<string> into)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0 } set)
            {
                into.Add(set.StatusText(UnusedFor(set)));
            }
        }
    }

    /// <summary>For IDRAK_TUNE_LOG: the points <paramref name="set"/> has gone unused for.</summary>
    internal long UnusedFor(TieRetime set) => Math.Max(0, _recorded - 1 - set.LastPoint);

    /// <summary>
    /// For IDRAK_TUNE_LOG, every backend's words: why <paramref name="set"/>, decided with no complete group, kept the head
    /// to head's winner: never asked after it opened (no path the pass or step runs asks it), asked but no sample taken (its
    /// places still being learnt when the pass or steps stopped reaching it), or samples but no complete group (its uses
    /// spent on segments refused and taken again, or the pass or steps no longer reaching it).
    /// </summary>
    internal string NoGroupText(TieRetime set)
    {
        var c = System.Globalization.CultureInfo.InvariantCulture;
        if (set.ClosedText.Length > 0)
        {
            return set.ClosedText;
        }

        string where = set.Step ? "steps" : "pass";
        string unused = string.Create(c, $"then not for {UnusedFor(set)} points while other ties were (the {where} no longer reaching it)");
        return (set.UsedAt < 0
                ? $"never asked after it was measured (no path the {where} runs asks it)"
                : set.Attempts == 0
                ? string.Create(c, $"no sample taken: asked {set.Uses} time{(set.Uses == 1 ? "" : "s")}, its places still being learnt, ") + unused
                : set.Exhausted
                ? string.Create(c, $"no complete group in {set.Attempts} uses: its uses spent, segments the {where} did not run queued (a host wait or a measurement inside them) refused and taken again")
                : string.Create(c, $"no complete group in {set.Attempts} uses, ") + unused)
            + ", the head to head's winner where it was measured";
    }

    // Pending, of every set or of the decoding step's only.
    private bool PendingOf(bool steps, long launches = -1)
    {
        for (int i = 0; i < Capacity; i++)
        {
            if (_sets[i] is { Decided: < 0, Reached: true, Untimeable: false } set && !set.Overdue && !Unused(set, launches) && (!steps || set.Step))
            {
                return true;
            }
        }

        return false;
    }
}
