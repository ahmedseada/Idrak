// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The owner's tie rule (2026-12-07, extended 2026-12-11) for a prompt's stored products (Tune's inPass: a choice asked
// once a product): every lane a cold measurement ties, whatever its launches, re-timed head to head where it is measured
// (TuneTiming.Choose) and again inside the real pass (PassRetimes), each use of the choice marked by an event on the work
// stream. The measurement keeps the winner of its head to head for the choice (saved, and run until the pass decides,
// and where it cannot), and the choice's record holds the set's code (PassRetimes.Code) until then; the decision
// replaces it and is saved. A decoding-sized choice is re-timed in its replay (MeasureReplayed: TuneTiming.Choose's head
// to head over the step's graphs), a warm one where it is timed.
internal sealed unsafe partial class CudaBackend
{
    // The tie sets re-timed in the pass and their keys (by place), shared with a cluster rank that follows this backend.
    private PassRetimes _retimes = new();
    private TuneKey[] _retimeKeys = new TuneKey[PassRetimes.Capacity];

    // The points' events (PassRetimes.Points), made when the first set opens.
    private IntPtr[]? _passEvents;
    private PassClock? _passClock;

    // The events of the pass's points on the work stream.
    private sealed class PassClock(CudaBackend backend, IntPtr[] events) : IPassClock
    {
        public void Mark(int slot) => Check(cuEventRecord(events[slot], backend._stream), nameof(cuEventRecord));

        public bool Reached(int slot) => cuEventQuery(events[slot]) == 0;

        public float Between(int from, int to)
        {
            Check(cuEventElapsedTime(out float ms, events[from], events[to]), nameof(cuEventElapsedTime));
            return ms;
        }

        public void Await(int slot) => Check(cuEventSynchronize(events[slot]), nameof(cuEventSynchronize));
    }

    // Opens the re-time of `lanes` (the tie set's values, the winner of the head to head where it was measured first) for
    // `key`: its code for the record, or that winner's value where no place is free or the events cannot be made. Under the
    // _tuned lock.
    private int OpenRetimeLocked(TuneKey key, int[] lanes)
    {
        if (_leader is not null || _passEvents is null && !MakePassEvents())
        {
            return lanes[0];
        }

        _retimes.Alone = !_limits.RetimeTogether;                         // IDRAK_CUDA_HIDE's retime.alone: every set at a point samples
        int index = _retimes.Open(lanes);
        if (index < 0)
        {
            return lanes[0];
        }

        _retimeKeys[index] = key;
        return PassRetimes.Code(index);
    }

    private bool MakePassEvents()
    {
        var events = new IntPtr[PassRetimes.Points];
        for (int i = 0; i < events.Length; i++)
        {
            if (cuEventCreate(out events[i], 0) != 0)
            {
                for (int j = 0; j < i; j++)
                {
                    cuEventDestroy(events[j]);
                }

                return false;
            }
        }

        (_passEvents, _passClock) = (events, new PassClock(this, events));
        return true;
    }

    // Saves the choices on a thread of its own, a foreground one (the process waits for it): the pass's decisions are
    // saved without holding up the pass they are made in (a save reads, merges and writes the file under its lock).
    private void SaveTuningAside() => new Thread(SaveTuning) { IsBackground = false, Name = "idrak tuning save" }.Start();

    // The value a record entry stands for: a tie set's code is its decided lane, else the winner of its head to head where it
    // was measured.
    private int RecordValue(int value) =>
        PassRetimes.IsCode(value, out int index) && _retimes.At(index) is { } set ? set.Value : value;

    // A use of tie set `index` (TryTuned found its code): where the pass can be marked, the lane its turn runs, the point
    // marked, the segments timed so far read and the sets ready decided (`saved`: a decision to save); else the value it
    // stands for. Under the _tuned lock.
    private int RetimedUseLocked(int index, ref bool saved)
    {
        var set = _retimes.At(index);
        if (set is null)
        {
            return 0;                                                      // released: not a candidate (the formula's then)
        }

        // The stream gate without waiting (this thread holds the _tuned lock, which a thread recording a graph may wait for).
        if (_leader is not null || _passClock is null || !CanMeasure || _streamGate.IsWriteLockHeld || !_streamGate.TryEnterReadLock(0))
        {
            return set.Value;
        }

        try
        {
            MakeCurrent();
            return UseRetimeLocked(index, ref saved);
        }
        finally
        {
            _streamGate.ExitReadLock();
        }
    }

    private int UseRetimeLocked(int index, ref bool saved)
    {
        int lane = _retimes.Use(index, Volatile.Read(ref _launches), _passClock!);
        _retimes.Drain(_passClock!);
        for (int ready; (ready = _retimes.Ready()) >= 0;)
        {
            DecideRetimedLocked(ready);
        }

        if (_retimes.AllDecided)
        {
            saved = true;                                                  // once, every decision at once
            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (_retimes.At(i) is { } done)
                {
                    _tuned[_retimeKeys[i]] = done.Value;
                    _retimes.Release(i);
                }
            }
        }

        return lane;
    }

    // Decides tie set `index` from its segments (TieRetime.Decide) and logs it (IDRAK_TUNE_LOG).
    private void DecideRetimedLocked(int index)
    {
        var set = _retimes.At(index)!;
        var means = new float[set.Lanes.Length];
        int groups = set.Decide(means);
        if (LogTuning)
        {
            var key = _retimeKeys[index];
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass: ") +
                (groups == 0
                    ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"no complete group in {set.Attempts} uses, the head to head's winner where it was measured")
                    : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a segment's device time ") +
                        string.Join(", ", set.Lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={1000f * means[i]:F1} us")))) +
                $") -> {set.Value}");
        }
    }

    /// <summary>Tests and diagnostics: the tie sets being re-timed in the pass now.</summary>
    internal int RetimesOpen
    {
        get
        {
            lock (_tuned)
            {
                int open = 0;
                for (int i = 0; i < PassRetimes.Capacity; i++)
                {
                    open += _retimes.At(i) is { Decided: < 0 } ? 1 : 0;
                }

                return open;
            }
        }
    }
}
