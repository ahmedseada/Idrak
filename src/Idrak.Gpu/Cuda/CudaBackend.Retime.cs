// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The owner's tie rule (2026-12-07, extended 2026-12-11) for a prompt's stored products (Tune's inPass: a choice asked
// once a product): every lane a cold measurement ties, whatever its launches, re-timed head to head where it is measured
// (TuneTiming.Choose) and again in the real pass: over whole prompt passes where a text generator marks them
// (Backend.PassBegins and PassEnds: StepRetimes' pass codes, one lane a pass), else by its uses' segments in the pass
// (PassRetimes), each use of the choice marked by an event on the work stream. The measurement keeps the winner of its
// head to head for the choice (saved, and run until the pass decides, and where it cannot), and the choice's record holds
// the set's code until then; the decision replaces it and is saved. A decoding-sized choice is short-listed in its replay
// (MeasureReplayed: TuneTiming.Choose's head to head over the step's graphs) and decided in the real decoding step's
// chunks (StepRetimes). A tie still open when the choices are saved is kept beside its winner (OpenTies), and the next
// process re-opens it at its choice's first use (TakePersistedLocked), no new measurement; one three processes re-opened
// without deciding keeps its winner.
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
    private void SaveTuningAside()
    {
        if (SaveInlineForTests)
        {
            SaveTuning();
            return;
        }

        new Thread(SaveTuning) { IsBackground = false, Name = "idrak tuning save" }.Start();
    }

    /// <summary>Tests: the pass's saves made on the thread that asks them, so a test reads the file after.</summary>
    internal static bool SaveInlineForTests { get; set; }

    /// <summary>
    /// Tests: the lane a use of <paramref name="key"/> runs among <paramref name="candidates"/> (TryTuned: known, read from
    /// the cache file, a tie left open there re-opened at its first use), or −1 where it would be measured.
    /// </summary>
    internal int AskForTests(TuneKey key, int[] candidates) => TryTuned(key, candidates, -1, out int choice) && choice >= 0 ? choice : -1;

    // The value a record entry stands for: a tie set's code is its decided lane, else the winner of its head to head where it
    // was measured.
    private int RecordValue(int value) =>
        PassRetimes.IsCode(value, out int index) && _retimes.At(index) is { } set ? set.Value
        : StepRetimes.IsCode(value, out int step) && _steps.Holds(step) ? _steps.Standing(step)
        : StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass) ? _passSets.Standing(pass) : value;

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
        var scores = new float[set.Lanes.Length];
        int groups = set.Decide(means, scores);
        if (LogTuning)
        {
            var key = _retimeKeys[index];
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass: ") +
                (groups == 0
                    ? _retimes.NoGroupText(set)
                    : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a sample over its {Math.Max(set.Period, 1)} place{(set.Period > 1 ? "s" : "")} in the pass, a sample's device time ") +
                        string.Join(", ", set.Lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={1000f * means[i]:F1} us"))) +
                        ", " + set.RelativeText(scores)) +
                $"; {set.CostText()}) -> {set.Value}");
        }
    }

    // The decoding step's tie sets (StepRetimes: a replayed measurement's tie, decided in the real decoding step) and their
    // keys (by place); the recordings of the step counted (each asks the sets its step holds), the epoch the one being made
    // began at, and the latest recording: its executable, epoch and number. The events that time a chunk by halves.
    private StepRetimes _steps = new();
    private TuneKey[] _stepKeys = new TuneKey[StepRetimes.Capacity];
    private long _captures, _captureEpoch = -1, _stepCapture = -1, _stepCapturedEpoch = -1;
    private IntPtr _stepExecutable;
    private bool _stepRecording;
    private IntPtr _stepStart, _stepMiddle, _stepEnd;

    long IGraphCaptureBackend.RecordingEpoch
    {
        get
        {
            lock (_tuned)
            {
                return _steps.Epoch;
            }
        }
    }

    /// <summary>
    /// Whether a tie is still re-timed in the real step or pass, or the token loop's choice for the latest recording is
    /// unsettled (a fill decodes on while it is: Backend.ChoicesOpen).
    /// </summary>
    public override bool ChoicesOpen
    {
        get
        {
            lock (_tuned)
            {
                return _steps.Pending(_stepCapture) || _passSets.Pending(_passes) || _retimes.Pending || _loopUnsettled;
            }
        }
    }

    /// <summary>
    /// Whether a decoding step's tie (StepRetimes) is still re-timed in its chunks, or the token loop's choice is unsettled:
    /// a fill decodes for those (Backend.StepChoicesOpen); a prompt's ties take their samples in its passes.
    /// </summary>
    public override bool StepChoicesOpen
    {
        get
        {
            lock (_tuned)
            {
                return _steps.Pending(_stepCapture) || _loopUnsettled;
            }
        }
    }

    // Opens the decoding step's re-time of `lanes` (the tie set's values, the replay's winner first) for `key`: its code
    // for the record, or that winner where no place is free or this backend follows another. Under the _tuned lock.
    private int OpenStepLocked(TuneKey key, int[] lanes)
    {
        if (_leader is not null)
        {
            return lanes[0];
        }

        bool inner = ComputeResources.StepInnerLanes || !IsLaneKey(key);   // a lane's own settings: inner first only where set
        int index = _steps.Open(lanes, inner);
        if (index < 0 && _steps.Unasked() is int unasked and >= 0)
        {
            _steps.Settle(unasked);                                         // a set the step never asked keeps its winner
            KeepStepLocked(unasked);
            index = _steps.Open(lanes, inner);
        }

        if (index < 0)
        {
            return lanes[0];
        }

        _stepKeys[index] = key;
        return StepRetimes.Code(index);
    }

    // A use of step set `index` (TryTuned found its code): the lane it stands for now (its turn's while its lanes take the
    // chunks); asked while the step is recorded, the set is marked as held by that recording. Under the _tuned lock.
    private int StepUseLocked(int index)
    {
        if (_stepRecording && Volatile.Read(ref _captureThread) == Environment.CurrentManagedThreadId)
        {
            _steps.Asked(index, _captures);
        }

        return _steps.Value(index);
    }

    // A recording of the decoding step begins (BeginCapture) and ends with `executable` (EndCapture).
    private void StepRecordingBegins()
    {
        lock (_tuned)
        {
            _captures++;
            _captureEpoch = _steps.Epoch;
        }

        _stepRecording = true;
    }

    private void StepRecorded(IntPtr executable)
    {
        lock (_tuned)
        {
            (_stepExecutable, _stepCapturedEpoch, _stepCapture) = (executable, _captureEpoch, _captures);
        }
    }

    // A chunk of `times` replays of `executable` while a step set's lanes take the chunks (StepRetimes): a launch a step,
    // timed by halves where the chunk replays the latest recording made at the current epoch (one with the active set's
    // turn), else untimed (a stale recording its caller records again). False where no set takes chunks (the chunk runs as
    // the token loop's choice has it). The decision replaces the set's code in the record and is saved.
    private bool StepChunk(IntPtr executable, int times)
    {
        if (_limits.ReplayTiesAlone || !Autotune)
        {
            return false;
        }

        bool timed, save = false;
        lock (_tuned)
        {
            if (_stepCapture < 0 || _steps.Active < 0 && !_steps.Pending(_stepCapture))
            {
                return false;
            }

            int active = _steps.Next(_stepCapture, out int settled);
            if (settled >= 0)
            {
                save |= KeepStepLocked(settled);
            }

            if (active < 0)
            {
                if (save)
                {
                    SaveTuningAside();
                }

                return false;
            }

            timed = executable == _stepExecutable && _stepCapturedEpoch == _steps.Epoch && times >= TimedSteps && _profile is null;
        }

        if (!timed)
        {
            RunTokenLane(0, executable, null, times);                       // a stale recording: its caller records it again
            if (save)
            {
                SaveTuningAside();
            }

            return true;
        }

        if (_stepStart == IntPtr.Zero)
        {
            Check(cuEventCreate(out _stepStart, 0), nameof(cuEventCreate));
            Check(cuEventCreate(out _stepMiddle, 0), nameof(cuEventCreate));
            Check(cuEventCreate(out _stepEnd, 0), nameof(cuEventCreate));
        }

        int half = times / 2;
        using (UseStream())
        {
            Check(cuEventRecord(_stepStart, _stream), nameof(cuEventRecord));
        }

        RunTokenLane(0, executable, null, half);
        using (UseStream())
        {
            Check(cuEventRecord(_stepMiddle, _stream), nameof(cuEventRecord));
        }

        RunTokenLane(0, executable, null, times - half);
        using (UseStream())
        {
            Check(cuEventRecord(_stepEnd, _stream), nameof(cuEventRecord));
        }

        Check(cuEventSynchronize(_stepEnd), nameof(cuEventSynchronize));
        Check(cuEventElapsedTime(out float first, _stepStart, _stepMiddle), nameof(cuEventElapsedTime));
        Check(cuEventElapsedTime(out float second, _stepMiddle, _stepEnd), nameof(cuEventElapsedTime));
        lock (_tuned)
        {
            int decided = _steps.Sample(first / half, second / (times - half));
            if (decided >= 0)
            {
                save |= KeepStepLocked(decided);
            }
        }

        if (save)
        {
            SaveTuningAside();
        }

        return true;
    }

    // Keeps step set `index`'s decision in the record (where its key still holds its code), logs it and releases the set;
    // true where the record changed. Under the _tuned lock.
    private bool KeepStepLocked(int index)
    {
        var key = _stepKeys[index];
        int value = _steps.Value(index);
        if (LogTuning)
        {
            var lanes = _steps.Lanes(index);
            var medians = _steps.Medians(index);
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the decoding step: chunks a lane forwards then backwards, recorded with it, by halves; a step's median device time ") +
                string.Join(", ", lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={1000f * medians[i]:F1} us"))) + $"; {_steps.CostText(index)}) -> {value}");
        }

        bool kept = _tuned.TryGetValue(key, out int held) && StepRetimes.IsCode(held, out int at) && at == index;
        if (kept)
        {
            _tuned[key] = value;
        }

        _steps.Release(index);
        return kept;
    }

    // A prompt's ties re-timed over whole prompt passes (StepRetimes, its pass codes; IDRAK_CUDA_HIDE's retime.passes: by
    // segments, PassRetimes) and their keys (by place), each set's positions a pass (its passes compared only at those); the
    // prompt passes begun (each asks the sets its products hold), the set the open one times, its positions and thread,
    // whether a measurement ran inside it, whether a text generator marks its passes at all, and the events that time it.
    private StepRetimes _passSets = new(StepRetimes.PassChunks);
    private TuneKey[] _passKeys = new TuneKey[StepRetimes.Capacity];
    private int[] _passPositions = new int[StepRetimes.Capacity];
    private long _passes;
    private int _passActive = -1, _passAt, _passThread;
    private bool _passOpen, _passMeasured, _passesMarked;
    private IntPtr _passStart, _passEnd;

    // The clean passes' spread (every marked pass timed) and each whole-pass set's share of a pass: whether whole passes
    // could tell its lanes apart (PassSpread; a set they could not goes to its uses' segments).
    private PassSpread _passSpread = new();

    // Opens the re-time of a prompt's tie `lanes` (the head to head's winner first) for `key` over whole prompt passes: its
    // code for the record, or null where passes are not marked (no text generator's yet), IDRAK_CUDA_HIDE's retime.passes
    // asks for segments, this backend follows another, or no place is free. `runMs`: one use's time from the measurement
    // (NaN: not known), for the share test at the end of the pass it opens in. Under the _tuned lock.
    private int? OpenPassLocked(TuneKey key, int[] lanes, float runMs = float.NaN)
    {
        if (!_passesMarked || _limits.PassTiesInSegments || _leader is not null)
        {
            return null;
        }

        int index = _passSets.Open(lanes);
        if (index < 0 && _passSets.Unasked() is int unasked and >= 0)
        {
            _passSets.Settle(unasked);                                      // a set no pass asked keeps its winner
            KeepPassLocked(unasked);
            index = _passSets.Open(lanes);
        }

        if (index < 0)
        {
            return null;
        }

        (_passKeys[index], _passPositions[index]) = (key, 0);
        _passSpread.Opened(index, _passes, runMs > 0 ? runMs : float.NaN);
        return StepRetimes.PassCode(index);
    }

    // A use of whole-pass set `index` (TryTuned found its code): the lane it stands for now (its turn's while it times the
    // passes); asked in a prompt's pass on the pass's thread, marked as held by that pass. Under the _tuned lock.
    private int PassUseLocked(int index)
    {
        if (_passOpen && _passThread == Environment.CurrentManagedThreadId)
        {
            _passSets.Asked(index, _passes);
            _passSpread.Used(index, _passes);
        }

        return _passSets.Value(index);
    }

    /// <summary>
    /// A prompt's pass begins: the set the passes time (StepRetimes.Next over the sets the latest pass asked; one that pass
    /// did not ask decided with what it has) runs its turn's lane through this pass, timed from here on the device.
    /// </summary>
    public override void PassBegins(int positions)
    {
        if (_limits.PassTiesInSegments || !Autotune || _leader is not null)
        {
            return;
        }

        bool save = false;
        lock (_tuned)
        {
            _passesMarked = true;
            int active = _passSets.Next(_passes, out int settled);
            if (settled >= 0)
            {
                save |= KeepPassLocked(settled);
            }

            _passes++;
            (_passActive, _passAt, _passThread, _passMeasured, _passOpen) = (active, positions, Environment.CurrentManagedThreadId, false, true);
        }

        if (save)
        {
            SaveTuningAside();
        }

        // Every marked pass is timed: the clean ones give the passes' spread the share test reads, the active set's turn its
        // sample.
        MakeCurrent();
        if (_passStart == IntPtr.Zero)
        {
            Check(cuEventCreate(out _passStart, 0), nameof(cuEventCreate));
            Check(cuEventCreate(out _passEnd, 0), nameof(cuEventCreate));
        }

        using (UseStream())
        {
            Check(cuEventRecord(_passStart, _stream), nameof(cuEventRecord));
        }
    }

    /// <summary>
    /// The prompt's pass is issued: its device time is the active set's sample where the pass ran that set's turn whole (it
    /// asked the set, no measurement ran inside it, its positions are the set's); after every lane's passes the lane of the
    /// least median pass wins by any amount, and the decision replaces the set's code in the record and is saved.
    /// </summary>
    public override void PassEnds()
    {
        if (!_passOpen)
        {
            return;
        }

        _passOpen = false;
        int index = _passActive;
        MakeCurrent();
        using (UseStream())
        {
            Check(cuEventRecord(_passEnd, _stream), nameof(cuEventRecord));
        }

        Check(cuEventSynchronize(_passEnd), nameof(cuEventSynchronize));
        Check(cuEventElapsedTime(out float ms, _passStart, _passEnd), nameof(cuEventElapsedTime));
        bool save = false;
        lock (_tuned)
        {
            bool clean = !_passMeasured && _profile is null;
            if (clean)
            {
                _passSpread.Passed(_passAt, ms);                            // the passes' own spread
            }

            // The sets this pass opened, whose share of a pass the passes' spread already outweighs: segments now; and those
            // still waiting for their passes, tested again at a clean pass's end (the pass they opened in held their
            // measurement: no spread could test them there).
            for (int place = 0; place < StepRetimes.Capacity; place++)
            {
                if (_passSets.Holds(place) && !_passSets.Decided(place) && _passSpread.TooSmall(place, _passes, _passAt, out float share, out float spread))
                {
                    save |= ToSegmentsLocked(place, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"its share of a pass {100 * share:0.###} %, the 3 % a tie may differ by below the passes' spread {100 * spread:0.###} %"));
                }
                else if (clean && _passSets.Holds(place) && !_passSets.Decided(place) && !_passSpread.OpenedIn(place, _passes) && _passSets.Untimed(place)
                         && _passSpread.TooSmallNow(place, _passAt, out share, out spread))
                {
                    save |= ToSegmentsLocked(place, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"tested again at a clean pass's end: its share of a pass {100 * share:0.###} %, the 3 % a tie may differ by below the passes' spread {100 * spread:0.###} %"));
                }
            }

            if (index >= 0 && clean && _passSets.Holds(index) && !_passSets.Decided(index) && _passSets.AskedIn(index, _passes)
                && (_passPositions[index] == 0 || _passPositions[index] == _passAt))
            {
                _passPositions[index] = _passAt;
                int decided = _passSets.Sample(ms);
                if (decided >= 0 && _passSets.GaveUp(decided))
                {
                    var lanes = _passSets.Lanes(decided);
                    var medians = _passSets.Medians(decided);
                    save |= ToSegmentsLocked(decided, "its paired rounds straddle within the 3 % a tie may differ by: a pass's median device time "
                        + string.Join(", ", lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={medians[i]:F3} ms")))
                        + "; " + _passSets.PairedText(decided));
                }
                else if (decided >= 0)
                {
                    save |= KeepPassLocked(decided);
                }
            }
        }

        if (save)
        {
            SaveTuningAside();
        }
    }

    // Whole-pass set `index` handed to its uses' segments for the uses still to come (whole passes could not tell its lanes
    // apart, `why`): the segment set's code in the record (where its key still holds the pass set's), or the head to head's
    // winner where no segment set can open; logged; the whole-pass set released. True where the record changed. Under the
    // _tuned lock.
    private bool ToSegmentsLocked(int index, string why)
    {
        var key = _passKeys[index];
        var lanes = _passSets.Lanes(index);
        int code = OpenRetimeLocked(key, lanes);
        bool kept = _tuned.TryGetValue(key, out int held) && StepRetimes.IsPassCode(held, out int at) && at == index;
        if (kept)
        {
            _tuned[key] = code;
        }

        if (LogTuning)
        {
            Console.Error.WriteLine($"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (whole passes could not tell its lanes apart ({why}): "
                + (PassRetimes.IsCode(code, out _) ? "its uses' segments from here" : "the head to head's winner, no segment set free")
                + $"; {_passSets.CostText(index, "handed to its uses' segments")}) -> {lanes[0]}");
        }

        _passSets.Release(index);
        return kept;
    }

    // Keeps whole-pass set `index`'s decision in the record (where its key still holds its code), logs it and releases the
    // set; true where the record changed. Under the _tuned lock.
    private bool KeepPassLocked(int index)
    {
        var key = _passKeys[index];
        int value = _passSets.Value(index);
        if (LogTuning)
        {
            var lanes = _passSets.Lanes(index);
            var medians = _passSets.Medians(index);
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed over whole prompt passes: a lane's passes forwards then backwards, twice; a pass's median device time ") +
                string.Join(", ", lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={medians[i]:F3} ms")))
                + (_passSets.PairedText(index) is { Length: > 0 } paired ? "; " + paired : "") + $"; {_passSets.CostText(index)}) -> {value}");
        }

        bool kept = _tuned.TryGetValue(key, out int held) && StepRetimes.IsPassCode(held, out int at) && at == index;
        if (kept)
        {
            _tuned[key] = value;
        }

        _passSets.Release(index);
        return kept;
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
