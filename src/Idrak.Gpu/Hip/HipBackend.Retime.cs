// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Cuda;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// The owner's tie rule in HIP's real pass, as CUDA's (CudaBackend.Retime.cs): a stored product's choice (Tune's inPass:
// the described lanes, TuneOp.ProductRoute; the float32 product's kernel, TuneOp.FloatTile) whose candidates its
// measurement tied, re-timed head to head there (TuneTiming.Choose), is re-timed again where the pass runs it (HipRetimes):
// over whole prompt passes where a text generator marks them (Backend.PassBegins and PassEnds, one lane a pass, the pass
// timed between two events on the device's stream) and the tie was measured inside one, else by its uses' segments in the
// pass (each use a point: an event on the stream, PassClock). The record holds the set's code until the pass decides; the
// decision replaces it and is saved, and the measurement's winner runs until then (and where nothing can be marked: a
// follower of another backend, a profile, no events). A grouped product's choice (VK3N's grouped products and gate/up
// pair: TuneOp.ProductRoute 7100 + n and 7200 + activation) and its parts' own choices, which the split asks as it runs,
// share one point (GroupPoint): its segment holds the group's whole work whichever candidate runs, the split's products
// and their asks included, as the CPU's CpuRetimes.GroupPoint. IDRAK_HIP_HIDE's retime.pass: the head to head's winner,
// as before; retime.passes: by segments, never over whole passes; retime.group: a point an ask, as before.
// A fused pass's choice against its composition (the gate/up pair's 7200 + activation, the residual and norm's 7300) is
// not known to the step's routing while its tie is open (StoredEpilogueFused: null), so the step asks the fused pass every
// time and its use runs the turn's arm, the composition among them (HipBackend.Compositions.cs); and a choice whose
// composition asks a choice still re-timed holds on the composition until that inner one is decided (HoldTurn).
// A tie still open when the process saves is kept beside its winner (OpenTies), and the next process re-opens it at its
// choice's first use (ResumeTie), no new measurement; one three processes re-opened without deciding keeps its winner.
internal sealed unsafe partial class HipBackend
{
    /// <summary>The variable naming HIP's ways with a fallback to take away (comma separated): retime.pass, retime.passes, retime.group, offload, stage, prefetch, digits, tile.piped, tile.piped2, attention.tiled.h, attention.tiled.hs, attention.tiled.stored, tile.gated, rows.quads, tile.wide, tile.wide4, tile.late.</summary>
    internal const string HideVariable = "IDRAK_HIP_HIDE";

    /// <summary>Whether IDRAK_HIP_HIDE's "retime.pass" leaves a tie with its head to head's winner, not re-timed in the real pass (tests set it).</summary>
    internal static bool RetimeHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "retime.pass");

    /// <summary>Whether IDRAK_HIP_HIDE's "retime.passes" re-times a prompt's tie by its uses' segments, never over whole prompt passes (tests set it).</summary>
    internal static bool PassesHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "retime.passes");

    /// <summary>Whether IDRAK_HIP_HIDE's "retime.group" gives each ask of a grouped product a point of its own (as before), not one point for the group (tests set it).</summary>
    internal static bool GroupHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "retime.group");

    // Whether `setting` names `wanted`; an unknown name throws (as IDRAK_CUDA_HIDE's and IDRAK_CPU_HIDE's do).
    internal static bool HideNames(string? setting, string wanted)
    {
        bool found = false;
        foreach (var name in (setting ?? "").Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (!string.Equals(name, "retime.pass", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "retime.passes", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "retime.group", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "offload", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "stage", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "prefetch", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "digits", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "tile.piped", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "tile.piped2", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "attention.tiled.h", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "attention.tiled.stored", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "tile.gated", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "attention.deep", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "attention.tiled.hs", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "rows.preload", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "rows.ahead", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "rows.quads", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "rows.quads.ahead", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "tile.wide", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "tile.wide4", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "tile.late", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException(
                    $"{HideVariable}: unknown '{name}' (known: retime.pass, retime.passes, retime.group, offload, stage, prefetch, digits, tile.piped, tile.piped2, attention.tiled.h, attention.tiled.hs, attention.tiled.stored, tile.gated, attention.deep, rows.preload, rows.ahead, rows.quads, rows.quads.ahead, tile.wide, tile.wide4, tile.late)");
            }

            found |= string.Equals(name, wanted, StringComparison.OrdinalIgnoreCase);
        }

        return found;
    }

    // The launches issued on the stream (a pass's points are marked where a launch came since the last), and the steps' own
    // of them (its measurements' left out: a decoding step's tie's launch bound, PassRetimes.Unused).
    private long _launches;
    private readonly StepLaunchClock _stepClock = new();

    private long StepLaunches => _stepClock.At(Volatile.Read(ref _launches));

    // A grouped product's shared point (GroupPoint): the launch its asks take, and the thread running it (0: none open).
    private long _groupPoint;
    private int _groupThread;

    /// <summary>
    /// Opens one point of the pass for a grouped product on this thread, until the scope is disposed: its choice's ask and
    /// every ask its parts make as it runs (the split's own products) take one launch, so a tie re-timed there is timed over
    /// the group's whole work whichever candidate runs, one open tie sampling at the point while the others run the lane
    /// they stand for (PassRetimes.Alone). None where the re-time is hidden or off here, IDRAK_HIP_HIDE's retime.group
    /// asks for a point an ask, or another thread's group is open on this backend.
    /// </summary>
    internal GroupScope GroupPoint()
    {
        if (GroupHidden || !CanRetime || Interlocked.CompareExchange(ref _groupThread, Environment.CurrentManagedThreadId, 0) != 0)
        {
            return default;
        }

        _groupPoint = Interlocked.Increment(ref _launches);                 // a launch of the group's own: a point apart from the last
        return new GroupScope(this);
    }

    /// <summary>The scope GroupPoint opens (default: none): the group's point closed when disposed.</summary>
    internal readonly struct GroupScope(HipBackend? backend) : IDisposable
    {
        public void Dispose()
        {
            if (backend is not null)
            {
                Volatile.Write(ref backend._groupThread, 0);
            }
        }
    }

    /// <summary>
    /// The launch a use is marked at: the open group's on its thread (<paramref name="groupThread"/>, its
    /// <paramref name="groupPoint"/>), else the launches so far. Pure, for tests.
    /// </summary>
    internal static long PointOf(long launches, long groupPoint, int groupThread, int thread) => groupThread != 0 && groupThread == thread ? groupPoint : launches;

    // The points' events (PassRetimes.Points), made when the first segment set is used; the events that time a prompt's
    // pass and whether the open one is timed; the decisions a use or a pass hands back, kept under _retimeLock.
    private IntPtr[]? _passEvents;
    private PassClock? _passClock;
    private (IntPtr Start, IntPtr End) _passTimes;
    private bool _passTimed;
    private readonly Lock _retimeLock = new();
    private readonly List<HipRetimes.Decided> _decided = [];
    private Func<int, int>? _turn, _holdTurn;

    // The events of the pass's points on the device's stream.
    private sealed class PassClock(HipBackend backend, IntPtr[] events) : IPassClock
    {
        public void Mark(int slot)
        {
            using var use = backend.UseStream();
            Check(hipEventRecord(events[slot], backend._stream), nameof(hipEventRecord));
        }

        public bool Reached(int slot) => hipEventQuery(events[slot]) == Success;

        public float Between(int from, int to)
        {
            float ms;
            Check(hipEventElapsedTime(&ms, events[from], events[to]), nameof(hipEventElapsedTime));
            return ms;
        }

        public void Await(int slot) => Check(hipEventSynchronize(events[slot]), nameof(hipEventSynchronize));
    }

    // Whether a tie can be re-timed in this backend's pass: the re-time not hidden, its own choices (no leader), the
    // runtime's events there.
    private bool CanRetime => !RetimeHidden && _leader is null && hipEventCreate != null && hipEventRecord != null && hipEventQuery != null
                              && hipEventSynchronize != null && hipEventElapsedTime != null;

    // The lane a tie's use runs (the table's TryKnown hands the set's code): its turn's where the pass can be marked (the
    // point recorded on the stream, the segments the device has run read, the sets ready decided and kept), else the lane
    // it stands for. `hold` (HipRetimes.NoHold: none): the lane an undecided set holds on, no sample taken (HoldTurn).
    private int TakeTurn(int code, int hold)
    {
        var retimes = Tuning.Retimes;
        if (!CanRetime || !CanMeasure || !MakePassEvents())
        {
            return retimes.Standing(code);
        }

        lock (_retimeLock)
        {
            MakeCurrent();
            _decided.Clear();
            long at = PointOf(Volatile.Read(ref _launches), _groupPoint, Volatile.Read(ref _groupThread), Environment.CurrentManagedThreadId);
            int lane = retimes.Use(code, at, _passClock, _decided, hold, StepLaunches);
            KeepDecided();
            return lane;
        }
    }

    private int RetimeTurn(int code) => TakeTurn(code, HipRetimes.NoHold);

    // A tie an earlier process left open, re-opened at its choice's first use here (HipTuningTable.Resume) as it was
    // re-timed: over whole prompt passes where they are marked and open now (else by its uses' segments), by segments,
    // or by segments in the decoding steps too; the winner standing until it is decided. A lane (carried as it was) where
    // the re-time is hidden or off here or this backend follows another; null where nothing can be measured now (a
    // recording, a measurement, a profile), asked again at the next use.
    private int? ResumeTie(TuneKey key, OpenTie tie)
    {
        if (!Autotune || !CanRetime)
        {
            return tie.Lanes[0];
        }

        if (!CanMeasure)
        {
            return null;
        }

        return Tuning.Retimes.Open(key, tie.Lanes, wholePasses: tie.Kind == OpenTieKind.Passes && !PassesHidden, tie.RunMs,
            stepSized: tie.Kind == OpenTieKind.StepSegments, launches: StepLaunches);
    }

    private int RetimeHeld(int code) => TakeTurn(code, Split);

    // The re-time's turn as the table takes it (made once).
    private Func<int, int> Turn => _turn ??= RetimeTurn;

    // The turn of a choice whose composition (Split) asks a choice still re-timed (SplitArmOpen): an undecided tie with
    // Split among its lanes holds on it, no sample, so the inner choice samples at the point first (made once).
    private Func<int, int> HoldTurn => _holdTurn ??= RetimeHeld;

    private bool MakePassEvents()
    {
        if (_passClock is not null)
        {
            return true;
        }

        lock (_retimeLock)
        {
            if (_passClock is not null)
            {
                return true;
            }

            MakeCurrent();
            var events = new IntPtr[PassRetimes.Points];
            for (int i = 0; i < events.Length; i++)
            {
                IntPtr made;
                if (hipEventCreate(&made) != Success)
                {
                    for (int j = 0; j < i; j++)
                    {
                        _ = hipEventDestroy != null ? hipEventDestroy(events[j]) : Success;
                    }

                    return false;
                }

                events[i] = made;
            }

            (_passEvents, _passClock) = (events, new PassClock(this, events));
            return true;
        }
    }

    // Keeps the decisions handed back (each where its record still holds the set's code), logged with IDRAK_TUNE_LOG in
    // CUDA's words (how the tie was re-timed, each lane's device time). Under _retimeLock.
    private void KeepDecided()
    {
        foreach (var (key, value, how) in _decided)
        {
            if (Tuning.Keep(key, value) && LogTuning)
            {
                // A set handed to segments holds their code: the lane it stands for until they decide.
                int lane = HipRetimes.IsCode(value) ? Tuning.Retimes.Standing(value) : value;
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({how}) -> {lane}"));
            }
        }

        _decided.Clear();
    }

    /// <summary>
    /// IDRAK_TUNE_LOG=1: every measured choice (its candidates' times to the formula's, a tie re-timed head to head), every
    /// tie's decision in the pass and every choice lent, on the error stream in CUDA's words.
    /// </summary>
    internal static readonly bool LogTuning = Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true";

    /// <summary>Whether a tie is still re-timed in the real pass or over prompt passes (a bench's fill runs on while one is).</summary>
    public override bool ChoicesOpen => Autotune && Tuning.Retimes.PendingAt(StepLaunches, steps: false);

    /// <summary>For the log: each tie still re-timed, by its key, and where it stands (HipRetimes.OpenSites).</summary>
    public override IReadOnlyList<string> OpenChoices => Tuning.Retimes.OpenSites;

    /// <summary>
    /// Whether a decoding step's tie (a step-sized product's segment set, timed in the decoding steps) is still undecided:
    /// a fill decodes for it (Backend.StepChoicesOpen); a prompt's ties take their samples in its passes.
    /// </summary>
    public override bool StepChoicesOpen => Autotune && Tuning.Retimes.PendingAt(StepLaunches, steps: true);

    /// <summary>
    /// A prompt's pass begins: the whole-pass set the passes time (one the latest pass did not ask decided with what it has)
    /// runs its turn's lane through this pass, timed from here on the device's stream.
    /// </summary>
    public override void PassBegins(int positions)
    {
        if (!Autotune || RetimeHidden || PassesHidden || _leader is not null)
        {
            return;
        }

        lock (_retimeLock)
        {
            _ = Tuning.Retimes.PassBegins(positions, _decided);
            KeepDecided();
        }

        // Every marked pass is timed (two events): the clean ones give the passes' spread the share test reads, the active
        // set's turn its sample.
        _passTimed = CanMeasure && CanRetime;
        if (_passTimed)
        {
            MakeCurrent();
            if (_passTimes.Start == IntPtr.Zero)
            {
                IntPtr start, end;
                Check(hipEventCreate(&start), nameof(hipEventCreate));
                Check(hipEventCreate(&end), nameof(hipEventCreate));
                _passTimes = (start, end);
            }

            using var use = UseStream();
            Check(hipEventRecord(_passTimes.Start, _stream), nameof(hipEventRecord));
        }
    }

    /// <summary>
    /// The prompt's pass is issued: its device time is the active set's sample where the pass ran that set's turn whole;
    /// after every lane's passes the lane of the least median pass wins by any amount, and the decision replaces the set's
    /// code in the record and is saved.
    /// </summary>
    public override void PassEnds()
    {
        if (!Autotune || RetimeHidden || PassesHidden || _leader is not null)
        {
            return;
        }

        float ms = float.NaN;
        if (_passTimed)
        {
            _passTimed = false;
            MakeCurrent();
            using var use = UseStream();
            Check(hipEventRecord(_passTimes.End, _stream), nameof(hipEventRecord));
            Check(hipEventSynchronize(_passTimes.End), nameof(hipEventSynchronize));
            float elapsed;
            Check(hipEventElapsedTime(&elapsed, _passTimes.Start, _passTimes.End), nameof(hipEventElapsedTime));
            ms = _profile is null ? elapsed : float.NaN;                        // a profile times every launch: not the pass's time
        }

        var notes = LogTuning ? new List<(TuneKey Key, string Note)>() : null;
        lock (_retimeLock)
        {
            Tuning.Retimes.PassEnds(ms, _decided, notes);
            KeepDecided();
        }

        foreach (var (key, note) in notes ?? [])
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture, $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({note})"));
        }
    }

    // The re-time's events given back (the backend's dispose).
    private void DestroyRetimeEvents()
    {
        if (hipEventDestroy == null)
        {
            return;
        }

        foreach (var e in _passEvents ?? [])
        {
            _ = hipEventDestroy(e);
        }

        foreach (var e in new[] { _passTimes.Start, _passTimes.End })
        {
            if (e != IntPtr.Zero)
            {
                _ = hipEventDestroy(e);
            }
        }

        (_passEvents, _passClock, _passTimes) = (null, null, default);
    }
}
