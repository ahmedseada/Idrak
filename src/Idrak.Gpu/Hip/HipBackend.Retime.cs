// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// The owner's tie rule in HIP's real pass, as CUDA's (CudaBackend.Retime.cs): a stored product's choice (Tune's inPass:
// the described lanes, TuneOp.ProductRoute; the float32 product's kernel, TuneOp.FloatTile) whose candidates its
// measurement tied, re-timed head to head there (TuneTiming.Choose), is re-timed again where the pass runs it (HipRetimes):
// over whole prompt passes where a text generator marks them (Backend.PassBegins and PassEnds, one lane a pass, the pass
// timed between two events on the device's stream) and the tie was measured inside one, else by its uses' segments in the
// pass (each use a point: an event on the stream, PassClock). The record holds the set's code until the pass decides; the
// decision replaces it and is saved, and the measurement's winner runs until then (and where nothing can be marked: a
// follower of another backend, a profile, no events). IDRAK_HIP_HIDE's retime.pass: the head to head's winner, as before;
// retime.passes: by segments, never over whole passes.
internal sealed unsafe partial class HipBackend
{
    /// <summary>The variable naming HIP's tuner ways to take away (comma separated): retime.pass, retime.passes.</summary>
    internal const string HideVariable = "IDRAK_HIP_HIDE";

    /// <summary>Whether IDRAK_HIP_HIDE's "retime.pass" leaves a tie with its head to head's winner, not re-timed in the real pass (tests set it).</summary>
    internal static bool RetimeHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "retime.pass");

    /// <summary>Whether IDRAK_HIP_HIDE's "retime.passes" re-times a prompt's tie by its uses' segments, never over whole prompt passes (tests set it).</summary>
    internal static bool PassesHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "retime.passes");

    // Whether `setting` names `wanted`; an unknown name throws (as IDRAK_CUDA_HIDE's and IDRAK_CPU_HIDE's do).
    internal static bool HideNames(string? setting, string wanted)
    {
        bool found = false;
        foreach (var name in (setting ?? "").Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (!string.Equals(name, "retime.pass", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "retime.passes", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"{HideVariable}: unknown '{name}' (known: retime.pass, retime.passes)");
            }

            found |= string.Equals(name, wanted, StringComparison.OrdinalIgnoreCase);
        }

        return found;
    }

    // The launches issued on the stream (a pass's points are marked where a launch came since the last).
    private long _launches;

    // The points' events (PassRetimes.Points), made when the first segment set is used; the events that time a prompt's
    // pass and whether the open one is timed; the decisions a use or a pass hands back, kept under _retimeLock.
    private IntPtr[]? _passEvents;
    private PassClock? _passClock;
    private (IntPtr Start, IntPtr End) _passTimes;
    private bool _passTimed;
    private readonly Lock _retimeLock = new();
    private readonly List<HipRetimes.Decided> _decided = [];
    private Func<int, int>? _turn;

    // The events of the pass's points on the device's stream.
    private sealed class PassClock(HipBackend backend, IntPtr[] events) : IPassClock
    {
        public void Mark(int slot) => Check(hipEventRecord(events[slot], backend._stream), nameof(hipEventRecord));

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
    // it stands for.
    private int RetimeTurn(int code)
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
            int lane = retimes.Use(code, Volatile.Read(ref _launches), _passClock, _decided);
            KeepDecided();
            return lane;
        }
    }

    // The re-time's turn as the table takes it (made once).
    private Func<int, int> Turn => _turn ??= RetimeTurn;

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

    // Keeps the decisions handed back (each where its record still holds the set's code), logged with IDRAK_TUNE_LOG.
    // Under _retimeLock.
    private void KeepDecided()
    {
        foreach (var (key, value) in _decided)
        {
            if (Tuning.Keep(key, value) && LogTuning)
            {
                Console.Error.WriteLine($"idrak tune hip {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass) -> {value}");
            }
        }

        _decided.Clear();
    }

    // IDRAK_TUNE_LOG=1: the pass's decisions on the error stream, as CUDA's and Vulkan's tuners log theirs.
    private static readonly bool LogTuning = Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true";

    /// <summary>Whether a tie is still re-timed in the real pass or over prompt passes (a bench's fill runs on while one is).</summary>
    public override bool ChoicesOpen => Autotune && Tuning.Retimes.Pending;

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

        bool timed;
        lock (_retimeLock)
        {
            timed = Tuning.Retimes.PassBegins(positions, _decided);
            KeepDecided();
        }

        _passTimed = timed && CanMeasure && CanRetime;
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
            Check(hipEventRecord(_passTimes.End, _stream), nameof(hipEventRecord));
            Check(hipEventSynchronize(_passTimes.End), nameof(hipEventSynchronize));
            float elapsed;
            Check(hipEventElapsedTime(&elapsed, _passTimes.Start, _passTimes.End), nameof(hipEventElapsedTime));
            ms = _profile is null ? elapsed : float.NaN;                        // a profile times every launch: not the pass's time
        }

        lock (_retimeLock)
        {
            Tuning.Retimes.PassEnds(ms, _decided);
            KeepDecided();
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
