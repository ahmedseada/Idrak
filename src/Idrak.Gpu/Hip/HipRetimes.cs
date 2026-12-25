// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

/// <summary>
/// HIP's ties re-timed in the real pass (the owner's tie rule, as CUDA's CudaBackend.Retime.cs): a stored product's tie
/// that its measurement re-timed head to head (TuneTiming.Choose) is re-timed again where the pass runs it, over whole
/// prompt passes where a text generator marks them and the tie was measured inside one (Backend.PassBegins and PassEnds:
/// StepRetimes' pass codes, one lane a pass, the pass timed on the device), else by its uses' segments in the pass
/// (PassRetimes, each use a point on the device's work stream). The choice's record holds the set's code until the pass
/// decides; the decision replaces it (<see cref="Decided"/>: the caller keeps it in its table and saves it). Whole passes
/// are kept only where they can tell the lanes apart: every marked pass is timed, the clean ones give the passes' spread
/// (PassSpread), and a set whose share of a pass is too small for it at the end of the pass it opened in, or whose paired
/// rounds straddle within the 3 % a tie may differ by (StepRetimes.GaveUp: each round's lanes over the round's mean, so
/// the passes' drift cancels), is re-timed by its uses' segments from then on.
/// Pure: the
/// device's clock and the passes' device times are handed in, so tests play passes on made-up clocks. Thread-safe; one per
/// HIP device's table, shared by a cluster's followers (which read the lanes the sets stand for, unmarked).
/// </summary>
internal sealed class HipRetimes
{
    private readonly Lock _gate = new();

    // The sets re-timed by their uses' segments and their keys (by place).
    private readonly PassRetimes _sets = new();
    private readonly TuneKey[] _keys = new TuneKey[PassRetimes.Capacity];

    // The sets re-timed over whole prompt passes, their keys and each set's positions a pass (its passes compared only at
    // those); the prompt passes begun, the set the open one times, its positions and thread, whether a measurement ran
    // inside it, and whether a text generator marks its passes at all.
    private readonly StepRetimes _passSets = new(StepRetimes.PassChunks);
    private readonly TuneKey[] _passKeys = new TuneKey[StepRetimes.Capacity];
    private readonly int[] _passPositions = new int[StepRetimes.Capacity];
    private long _passes;
    private int _passActive = -1, _passAt, _passThread;
    private bool _passOpen, _passMeasured, _passesMarked;

    // The clean passes' spread and each whole-pass set's share of a pass (whether whole passes could tell its lanes apart).
    private readonly PassSpread _spread = new();

    /// <summary>Tests: the clean passes' spread at <paramref name="positions"/> positions (PassSpread.Spread).</summary>
    internal float SpreadForTests(int positions)
    {
        lock (_gate)
        {
            return _spread.Spread(positions);
        }
    }

    /// <summary>A set's decision for the caller to keep: its choice's key, the lane decided and how (CUDA's log's words, IDRAK_TUNE_LOG).</summary>
    internal readonly record struct Decided(TuneKey Key, int Value, string How);

    // Each segment set's decision as the log reads it, made when it decides (by place).
    private readonly string?[] _how = new string?[PassRetimes.Capacity];

    /// <summary>Whether <paramref name="value"/> is a set's code (its choice's record holds it until the pass decides).</summary>
    internal static bool IsCode(int value) => PassRetimes.IsCode(value, out _) || StepRetimes.IsPassCode(value, out _);

    /// <summary><see cref="Use"/>'s hold when the use takes its turn as usual (lanes are never negative).</summary>
    internal const int NoHold = -1;

    // Whether a segment set is open (read without the gate on every group's choice: HipBackend.SplitArmOpen).
    private bool _segmentsOpen;

    /// <summary>
    /// Whether a set re-timed by its uses' segments is open (a cheap look first: only then does a group's choice ask whether
    /// a choice inside its composition is still re-timed, HipBackend.SplitArmOpen).
    /// </summary>
    internal bool AnyOpen => Volatile.Read(ref _segmentsOpen);

    /// <summary>
    /// Whether <paramref name="code"/> is a set the pass still re-times, undecided (a choice inside another choice's
    /// composition, whose samples come first: HipBackend.SplitArmOpen).
    /// </summary>
    internal bool IsUndecided(int code)
    {
        lock (_gate)
        {
            if (PassRetimes.IsCode(code, out int index))
            {
                return _sets.At(index) is { Decided: < 0 };
            }

            return StepRetimes.IsPassCode(code, out int pass) && _passSets.Holds(pass) && !_passSets.Decided(pass);
        }
    }

    /// <summary>Whether a prompt's pass is open now (between <see cref="PassBegins"/> and <see cref="PassEnds"/>).</summary>
    internal bool PassOpen
    {
        get
        {
            lock (_gate)
            {
                return _passOpen;
            }
        }
    }

    /// <summary>
    /// Opens the re-time of <paramref name="lanes"/> (the tie's lanes, its head to head's winner first) for
    /// <paramref name="key"/>: over whole prompt passes where <paramref name="wholePasses"/> and the tie was measured inside
    /// a marked prompt pass, else by its uses' segments. The code its record holds until decided, or the winner itself where
    /// no place is free. <paramref name="runMs"/>: one use's device time from the measurement (NaN or 0: not known), which
    /// a whole-pass set's share test reads. <paramref name="stepSized"/>: a product of a decoding step's size, whose
    /// segment set takes its uses in the decoding steps (TieRetime.Step: a fill decodes for it); <paramref name="launches"/>
    /// (−1: not inside a running step), the device's launches at the ask that measured it: the step reaches the set, which is
    /// pending at once (no recording takes the steps before its first use, HipBackend.CaptureEnabled).
    /// </summary>
    internal int Open(TuneKey key, int[] lanes, bool wholePasses, float runMs = float.NaN, bool stepSized = false, long launches = -1)
    {
        ArgumentNullException.ThrowIfNull(lanes);
        if (lanes.Length < 2)
        {
            return lanes.Length == 1 ? lanes[0] : 0;
        }

        lock (_gate)
        {
            if (wholePasses && _passesMarked && _passOpen)
            {
                int place = _passSets.Open(lanes, site: SiteOf(key));
                if (place < 0 && _passSets.Unasked() is int unasked and >= 0)
                {
                    _passSets.Settle(unasked);                                  // a set no pass asked keeps its winner
                    place = _passSets.Open(lanes, site: SiteOf(key));
                }

                if (place >= 0)
                {
                    (_passKeys[place], _passPositions[place]) = (key, 0);
                    _spread.Opened(place, _passes, runMs > 0 ? runMs : float.NaN);
                    return StepRetimes.PassCode(place);
                }
            }

            int index = _sets.Open(lanes, step: stepSized, askedAt: stepSized ? launches : -1, site: SiteOf(key));
            if (index < 0)
            {
                return lanes[0];
            }

            _keys[index] = key;
            Volatile.Write(ref _segmentsOpen, true);
            return PassRetimes.Code(index);
        }
    }

    /// <summary>
    /// The tie set <paramref name="code"/> re-times as a later process re-opens it (OpenTies: its lanes, the head to head's
    /// winner first, how it is re-timed, a whole-pass set's use time), or null where it is decided or released.
    /// </summary>
    internal OpenTie? Describe(int code)
    {
        lock (_gate)
        {
            if (PassRetimes.IsCode(code, out int index))
            {
                return _sets.At(index) is { Decided: < 0 } set ? new OpenTie(set.Lanes, OpenTies.SegmentsKind(set), float.NaN, 0) : null;
            }

            return StepRetimes.IsPassCode(code, out int pass) && _passSets.Holds(pass) && !_passSets.Decided(pass)
                ? new OpenTie(_passSets.Lanes(pass), OpenTieKind.Passes, _spread.UseMs(pass), 0)
                : null;
        }
    }

    /// <summary>The lane set <paramref name="code"/> is saved as and stands for, unmarked (a follower's read, a save): decided, else its head to head's winner.</summary>
    internal int Standing(int code)
    {
        lock (_gate)
        {
            if (PassRetimes.IsCode(code, out int index))
            {
                return _sets.At(index)?.Value ?? 0;
            }

            return StepRetimes.IsPassCode(code, out int pass) && _passSets.Holds(pass) ? _passSets.Standing(pass) : 0;
        }
    }

    /// <summary>
    /// A use of set <paramref name="code"/> in the pass, the device having had <paramref name="launches"/> launches: the lane
    /// its turn runs. A segment set marks the pass's point on <paramref name="clock"/> (null: the standing lane, unmarked),
    /// reads the segments the device has run and decides the sets ready, their decisions added to
    /// <paramref name="decided"/> once every set is (so no segment changes what it holds while others are timed). A
    /// whole-pass set asked in the open pass on its thread is marked as held by that pass. <paramref name="hold"/> (not
    /// <see cref="NoHold"/>): an undecided segment set that has that lane among its own takes no sample and runs it
    /// (PassRetimes.Hold: a choice its composition asks is still re-timed, and samples here first).
    /// </summary>
    internal int Use(int code, long launches, IPassClock? clock, List<Decided> decided, int hold = NoHold, long stepLaunches = -1)
    {
        ArgumentNullException.ThrowIfNull(decided);
        lock (_gate)
        {
            if (StepRetimes.IsPassCode(code, out int pass))
            {
                if (!_passSets.Holds(pass))
                {
                    return 0;
                }

                if (_passOpen && _passThread == Environment.CurrentManagedThreadId)
                {
                    _passSets.Asked(pass, _passes);
                    _spread.Used(pass, _passes);
                }

                return _passSets.Value(pass);
            }

            if (!PassRetimes.IsCode(code, out int index) || _sets.At(index) is not { } set)
            {
                return 0;
            }

            if (clock is null)
            {
                return set.Value;
            }

            int lane = StepRetimes.HoldsForInner(set.Lanes, set.Decided, hold, hold != NoHold)      // inner choices first: the one rule
                ? _sets.Hold(index, launches, clock, hold, stepLaunches)
                : _sets.Use(index, launches, clock, stepLaunches);
            _sets.Drain(clock);
            for (int ready; (ready = _sets.Ready(stepLaunches >= 0 ? stepLaunches : launches)) >= 0;)
            {
                var means = new float[_sets[ready].Lanes.Length];
                var scores = new float[_sets[ready].Lanes.Length];
                int groups = _sets[ready].Decide(means, scores);
                _how[ready] = SegmentsHow(_sets[ready], groups, means, scores, _sets.NoGroupText(_sets[ready]));
            }

            if (_sets.AllDecided)
            {
                for (int i = 0; i < PassRetimes.Capacity; i++)
                {
                    if (_sets.At(i) is { } done)
                    {
                        decided.Add(new Decided(_keys[i], done.Value, _how[i] ?? "tie re-timed in the pass"));
                        _how[i] = null;
                        _sets.Release(i);
                    }
                }

                Volatile.Write(ref _segmentsOpen, _sets.Any);
            }

            return lane;
        }
    }

    /// <summary>
    /// A prompt's pass of <paramref name="positions"/> positions begins on this thread: the set the passes time (StepRetimes.Next
    /// over the sets the latest pass asked; one that pass did not ask decided with what it has, into
    /// <paramref name="decided"/>) runs its turn's lane through this pass. True where the caller times this pass on the
    /// device (a set is active).
    /// </summary>
    internal bool PassBegins(int positions, List<Decided> decided)
    {
        ArgumentNullException.ThrowIfNull(decided);
        lock (_gate)
        {
            _passesMarked = true;
            int active = _passSets.Next(_passes, out int settled);
            if (settled >= 0)
            {
                KeepPass(settled, decided);
            }

            _passes++;
            (_passActive, _passAt, _passThread, _passMeasured, _passOpen) = (active, positions, Environment.CurrentManagedThreadId, false, true);
            return active >= 0;
        }
    }

    /// <summary>
    /// The prompt's pass ended, <paramref name="ms"/> its device time (NaN where it was not timed): the active set's sample
    /// where the pass ran that set's turn whole (it asked the set, no measurement ran inside it, its positions are the
    /// set's); after every lane's passes the lane of the least median pass wins by any amount, its decision added to
    /// <paramref name="decided"/>. A set this pass opened is tested against the clean passes' spread (its share of a pass:
    /// too small, its uses' segments from here); one still waiting for its passes is tested again at each clean pass's end,
    /// once the clean passes give a spread (the pass it opened in held its measurement, so it could not be tested there).
    /// <paramref name="notes"/>, where given, receives what each set opened here was tested on (its share and the spread,
    /// or that they are not known yet), for the log.
    /// </summary>
    internal void PassEnds(float ms, List<Decided> decided, List<(TuneKey Key, string Note)>? notes = null)
    {
        ArgumentNullException.ThrowIfNull(decided);
        lock (_gate)
        {
            if (!_passOpen)
            {
                return;
            }

            _passOpen = false;
            // A pass is no sample where a measurement ran inside it, it was not timed or it is the first at its count of
            // positions (PassSpread.Ended, as CUDA's and Vulkan's); a clean pass's time is the passes' own spread.
            bool clean = _spread.Ended(_passAt, ms, _passMeasured);

            // The sets this pass opened, whose share of a pass the passes' spread already outweighs: segments now; and those
            // still waiting for their passes, tested again now that a clean pass gives the spread.
            for (int place = 0; place < StepRetimes.Capacity; place++)
            {
                if (!_passSets.Holds(place) || _passSets.Decided(place))
                {
                    continue;
                }

                if (_spread.TooSmall(place, _passes, _passAt, out float share, out float spread))
                {
                    ToSegments(place, string.Create(CultureInfo.InvariantCulture,
                        $"its share of a pass {100 * share:0.###} %, the 3 % a tie may differ by below the passes' spread {100 * spread:0.###} %"), decided);
                }
                else if (_spread.OpenedIn(place, _passes))
                {
                    _spread.TooSmallNow(place, _passAt, out share, out spread);
                    notes?.Add((_passKeys[place], "over whole prompt passes from here: " + ShareText(share, spread, _passAt)
                        + (float.IsNaN(spread) ? ", tested again at each clean pass's end" : "")));
                }
                else if (clean && _passSets.Untimed(place) && _spread.TooSmallNow(place, _passAt, out share, out spread))
                {
                    ToSegments(place, string.Create(CultureInfo.InvariantCulture,
                        $"tested again at a clean pass's end: its share of a pass {100 * share:0.###} %, the 3 % a tie may differ by below the passes' spread {100 * spread:0.###} %"), decided);
                }
            }

            int index = _passActive;
            if (index < 0 || !clean || !_passSets.Holds(index) || _passSets.Decided(index) || !_passSets.AskedIn(index, _passes)
                || _passPositions[index] != 0 && _passPositions[index] != _passAt)
            {
                return;
            }

            _passPositions[index] = _passAt;
            int done = _passSets.Sample(ms);
            if (done >= 0 && _passSets.GaveUp(done))
            {
                var medians = _passSets.Medians(done);
                _spread.TooSmallNow(done, _passAt, out float doneShare, out float doneSpread);
                ToSegments(done, "its paired rounds straddle within the 3 % a tie may differ by: a pass's median device time "
                    + string.Join(", ", _passSets.Lanes(done).Select((lane, i) => string.Create(CultureInfo.InvariantCulture, $"{lane}={medians[i]:F3} ms")))
                    + "; " + _passSets.PairedText(done) + "; " + ShareText(doneShare, doneSpread, _passAt), decided);
            }
            else if (done >= 0)
            {
                KeepPass(done, decided);
            }
        }
    }

    /// <summary>A measurement ran: inside an open prompt pass, that pass is not a sample.</summary>
    internal void Measured()
    {
        lock (_gate)
        {
            _passMeasured |= _passOpen;
        }
    }

    /// <summary>Whether a tie the pass or the passes still use is undecided (a bench's fill runs on while one is: Backend.ChoicesOpen).</summary>
    internal bool Pending
    {
        get
        {
            lock (_gate)
            {
                return _sets.Pending || _passSets.Pending(_passes);
            }
        }
    }

    /// <summary>For the log: each tie still re-timed in its segments or over whole passes, by its key, and where it stands.</summary>
    internal IReadOnlyList<string> OpenSites
    {
        get
        {
            var sites = new List<string>();
            lock (_gate)
            {
                _sets.DescribeOpen(sites);
                _passSets.DescribeOpen(sites, _passes, "a prompt's tie over whole passes");
            }

            return sites;
        }
    }

    // A tie's site for the log: its key as the tuning log writes it.
    private static string SiteOf(TuneKey key) =>
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}");

    /// <summary>
    /// <see cref="Pending"/> and <see cref="StepPending"/> where the device has had <paramref name="launches"/> launches (a
    /// decoding step's set the device ran on past its launch bound without is no longer pending: PassRetimes.Unused).
    /// </summary>
    internal bool PendingAt(long launches, bool steps)
    {
        lock (_gate)
        {
            return _sets.PendingAt(launches, steps) || !steps && _passSets.Pending(_passes);
        }
    }

    /// <summary>Whether a decoding step's tie (a step-sized product's segment set: TieRetime.Step) is undecided: a fill decodes for it.</summary>
    internal bool StepPending
    {
        get
        {
            lock (_gate)
            {
                return _sets.StepPending;
            }
        }
    }

    /// <summary>The sets undecided now (both kinds), for tests and diagnostics.</summary>
    internal int Undecided
    {
        get
        {
            lock (_gate)
            {
                int open = 0;
                for (int i = 0; i < PassRetimes.Capacity; i++)
                {
                    open += _sets.At(i) is { Decided: < 0 } ? 1 : 0;
                }

                for (int i = 0; i < StepRetimes.Capacity; i++)
                {
                    open += _passSets.Holds(i) && !_passSets.Decided(i) ? 1 : 0;
                }

                return open;
            }
        }
    }

    /// <summary>Forgets every set (a table read again, tests).</summary>
    internal void Clear()
    {
        lock (_gate)
        {
            _sets.Clear();
            _passSets.Clear();
            (_passes, _passActive, _passOpen, _passMeasured, _passesMarked) = (0, -1, false, false, false);
            Volatile.Write(ref _segmentsOpen, false);
        }
    }

    // Whole-pass set `index`'s decision into `decided`, the set released. Under the gate.
    private void KeepPass(int index, List<Decided> decided)
    {
        var lanes = _passSets.Lanes(index);
        var medians = _passSets.Medians(index);
        string how = "tie re-timed over whole prompt passes: a lane's passes forwards then backwards, twice; a pass's median device time "
                     + string.Join(", ", lanes.Select((lane, i) => string.Create(CultureInfo.InvariantCulture, $"{lane}={medians[i]:F3} ms")))
                     + (_passSets.PairedText(index) is { Length: > 0 } paired ? "; " + paired : "")
                     + $"; {_passSets.CostText(index)}";
        decided.Add(new Decided(_passKeys[index], _passSets.Value(index), how));
        _passSets.Release(index);
    }

    // Whole-pass set `index` handed to its uses' segments for the uses still to come (whole passes could not tell its lanes
    // apart, `why`): the segment set's code as its record's value, or the head to head's winner where no segment place is
    // free; the whole-pass set released. Under the gate.
    private void ToSegments(int index, string why, List<Decided> decided)
    {
        var key = _passKeys[index];
        var lanes = _passSets.Lanes(index);
        int slot = _sets.Open(lanes);
        if (slot >= 0)
        {
            _keys[slot] = key;
            Volatile.Write(ref _segmentsOpen, true);
        }

        decided.Add(new Decided(key, slot >= 0 ? PassRetimes.Code(slot) : lanes[0],
            $"whole passes could not tell its lanes apart ({why}): {(slot >= 0 ? "its uses' segments from here" : "the head to head's winner, no segment place free")}; "
            + _passSets.CostText(index, "handed to its uses' segments")));
        _passSets.Release(index);
    }

    // A whole-pass set's share of a pass and the clean passes' spread at `positions` positions, as the log says them (each
    // "not known yet" where it is not).
    private static string ShareText(float share, float spread, int positions) =>
        (float.IsNaN(share) ? "its share of a pass not known yet" : string.Create(CultureInfo.InvariantCulture, $"its share of a pass {100 * share:0.###} %"))
        + (float.IsNaN(spread)
            ? string.Create(CultureInfo.InvariantCulture, $", the passes' spread not known yet (fewer than three clean passes of {positions} positions)")
            : string.Create(CultureInfo.InvariantCulture, $", the passes' spread {100 * spread:0.###} %"));

    // A segment set's decision in CUDA's log's words: its groups of uses, each lane's median group's device time a sample and
    // the relative scores the decision compared (TieRetime.RelativeText: the least wins, the times may order otherwise). A set the
    // pass never asked after it was measured (a choice inside a composition the step does not run, such as a product's own
    // lane under a group that runs one launch) keeps the head to head's winner: nothing the step runs reads it.
    private static string SegmentsHow(TieRetime set, int groups, float[] means, float[] scores, string noGroup) => "tie re-timed in the pass: " + (groups == 0
        ? noGroup
        : string.Create(CultureInfo.InvariantCulture,
              $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a sample over its {Math.Max(set.Period, 1)} place{(set.Period > 1 ? "s" : "")} in the pass, a sample's device time ")
          + string.Join(", ", set.Lanes.Select((lane, i) => string.Create(CultureInfo.InvariantCulture, $"{lane}={1000f * means[i]:F1} us")))
          + ", " + set.RelativeText(scores))
        + "; " + set.CostText();
}

/// <summary>
/// The launches a decoding step's tie's launch bound counts (PassRetimes.Unused): the device's launches less those its
/// measurements spent, so a measurement's timed runs (thousands of launches for a step's first choices) do not settle a
/// tie the steps still reach before its next use. Each measurement's span is counted from <see cref="Began"/> to
/// <see cref="Ended"/> (under its table's Measuring lock); while one runs, the clock stands at its start. Pure: the
/// device's launch counts are handed in.
/// </summary>
internal sealed class StepLaunchClock
{
    private long _measured, _from = -1;
    private int _depth;

    /// <summary>A measurement begins, the device having had <paramref name="launches"/> launches (one inside another counts once).</summary>
    internal void Began(long launches)
    {
        if (_depth++ == 0)
        {
            Volatile.Write(ref _from, launches);
        }
    }

    /// <summary>The measurement ends at <paramref name="launches"/>: its launches left out from here on.</summary>
    internal void Ended(long launches)
    {
        if (_depth > 0 && --_depth == 0)
        {
            Interlocked.Add(ref _measured, launches - Volatile.Read(ref _from));  // first: a reader between the two sees the clock behind, never ahead
            Volatile.Write(ref _from, -1);
        }
    }

    /// <summary>The steps' own launches at the device's <paramref name="launches"/>.</summary>
    internal long At(long launches)
    {
        long from = Volatile.Read(ref _from);
        return (from >= 0 ? from : launches) - Volatile.Read(ref _measured);
    }
}
