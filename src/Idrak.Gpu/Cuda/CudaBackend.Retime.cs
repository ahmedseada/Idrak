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
    // The tie sets re-timed in the pass and their keys (by place), shared with a cluster rank that follows this backend; and
    // the prompt pass each was opened or last asked in (_passes then; asked outside a prompt pass: never), so one no use
    // asks through a whole pass after that is settled at the pass's end (SettleUnaskedLocked).
    private PassRetimes _retimes = new();
    private TuneKey[] _retimeKeys = new TuneKey[PassRetimes.Capacity];
    private long[] _retimeAskedIn = new long[PassRetimes.Capacity];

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
        int index = _retimes.Open(lanes, site: SiteOf(key));
        if (index < 0)
        {
            return lanes[0];
        }

        (_retimeKeys[index], _retimeAskedIn[index]) = (key, _passes);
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

    // Saves the choices off the pass they are decided in (a save reads, merges and writes the file under its lock): asked
    // while a prompt's pass is open (a decision at its begin or inside it) at that pass's end, once its device time is
    // read (PassEnds); then, or asked outside a pass, by one thread-pool worker, which saves again where more is asked
    // while it saves: no thread is made for a save on the thread that asks it, in a pass or out of one. A save still
    // waiting is made before the process exits (ProcessExit) and as the backend is disposed (FlushSaves).
    private void SaveTuningAside()
    {
        if (SaveInlineForTests)
        {
            SaveTuning();
            return;
        }

        if (Volatile.Read(ref _passOpen))
        {
            Volatile.Write(ref _saveAtPassEnd, true);                    // (PassEnds hands it to the worker)
            return;
        }

        QueueSave();
    }

    // The saves' state: 0 none waiting, 1 the worker saving, 2 a save asked (the worker saves, again where one is asked
    // while it saves); a save asked inside the open pass; the worker's and the exit's gate; the exit's hook once made.
    private int _saveState;
    private bool _saveAtPassEnd;
    private readonly Lock _saveGate = new();
    private EventHandler? _saveAtExit;

    // A save for the worker: queued where none is waiting or under way (one under way saves again after its save).
    private void QueueSave()
    {
        if (Volatile.Read(ref _saveAtExit) is null)
        {
            EventHandler hook = (_, _) => FlushSaves();
            if (Interlocked.CompareExchange(ref _saveAtExit, hook, null) is null)
            {
                AppDomain.CurrentDomain.ProcessExit += hook;
            }
        }

        if (Interlocked.Exchange(ref _saveState, 2) == 0)
        {
            ThreadPool.UnsafeQueueUserWorkItem(static backend => backend.RunSaves(), this, preferLocal: false);
        }
    }

    // The worker: saves until no save was asked while it saved.
    private void RunSaves()
    {
        lock (_saveGate)
        {
            do
            {
                Volatile.Write(ref _saveState, 1);
                SaveTuning();
            }
            while (Interlocked.CompareExchange(ref _saveState, 0, 1) != 1);
        }
    }

    /// <summary>
    /// Saves the choices a save is still waiting for (one asked inside a pass that has not ended, one queued), after a save
    /// under way: the process's exit and the backend's disposal.
    /// </summary>
    internal void FlushSaves()
    {
        bool waiting = Volatile.Read(ref _saveAtPassEnd);
        Volatile.Write(ref _saveAtPassEnd, false);
        lock (_saveGate)
        {
            if (waiting || Volatile.Read(ref _saveState) != 0)
            {
                Volatile.Write(ref _saveState, 1);
                SaveTuning();
                Volatile.Write(ref _saveState, 0);
            }
        }
    }

    // Unhooks the exit's save (a separate backend disposed: its saves flushed first).
    private void UnhookSaves()
    {
        if (Interlocked.Exchange(ref _saveAtExit, null) is { } hook)
        {
            AppDomain.CurrentDomain.ProcessExit -= hook;
        }
    }

    /// <summary>Tests: the pass's saves made on the thread that asks them, so a test reads the file after.</summary>
    internal static bool SaveInlineForTests { get; set; }

    /// <summary>
    /// Tests: the lane a use of <paramref name="key"/> runs among <paramref name="candidates"/> (TryTuned: known, read from
    /// the cache file, a tie left open there re-opened at its first use), or −1 where it would be measured.
    /// </summary>
    internal int AskForTests(TuneKey key, int[] candidates) => TryTuned(key, candidates, -1, out int choice) && choice >= 0 ? choice : -1;

    /// <summary>Measures <paramref name="key"/> over <paramref name="candidates"/> as a product's choice is measured (tests).</summary>
    internal int TuneForTests(TuneKey key, int[] candidates, int formula, Action<int> run) => Tune(key, candidates, formula, run);

    /// <summary>
    /// Measures <paramref name="key"/> as a decoding step's choice is measured (tests): each candidate's first run by
    /// <paramref name="run"/>, then replayed in graphs by <paramref name="replayed"/> over <paramref name="rotated"/> or its
    /// copies rotated past the L2.
    /// </summary>
    internal int TuneReplayedForTests(TuneKey key, int[] candidates, int formula, Action<int> run, Storage[] rotated, Action<int, Storage[]> replayed) =>
        Tune(key, candidates, formula, run, replay: new Replayed(rotated, (c, _, ops) => replayed(c, ops)) { Step = true });

    /// <summary>A product's split partials of <paramref name="length"/> floats for <paramref name="m"/> rows, as a product asks them (tests).</summary>
    internal Storage PartialsForTests(int length, int m) => Partials(length, m);

    /// <summary>The floats of the kept split partials' block (tests).</summary>
    internal int KeptPartialsForTests => _splitPartials.KeptLength;

    /// <summary>Whether <paramref name="key"/>'s choice is lent: used in this process, never saved (tests).</summary>
    internal bool LentForTests(TuneKey key)
    {
        lock (_tuned)
        {
            return _tuned.TryGetValue(key, out int value) && IsLent(value);
        }
    }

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

        _retimeAskedIn[index] = _passOpen ? _passes : long.MaxValue;      // (asked outside a prompt pass: never settled unasked)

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

    // A prompt's tie set re-timed by its uses' segments that no use asked through the whole prompt pass that just ended,
    // begun after it was opened or last asked (a choice the pass reads only without a turn: the gate/up pair's fused tile
    // reading its products' launch, StoredEpilogueFused's settled reads): settled on its standing winner, the lane its
    // cold head to head called in a tie (TieRetime.Decide without a complete group), its record that lane, logged, the set
    // released; never carried to a later process to be re-opened, re-timed by none of its uses there either. A decoding
    // step's sets are its chunks' (StepRetimes), not these. True where the record changed. Under the _tuned lock.
    private bool SettleUnaskedLocked(int index)
    {
        var set = _retimes.At(index)!;
        var key = _retimeKeys[index];
        _ = set.Decide(new float[set.Lanes.Length]);
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass: settled on its standing winner: its uses never came, no use asked it through a whole prompt pass after it was opened or last asked; {set.CostText()}) -> {set.Value}"));
        }

        bool kept = _tuned.TryGetValue(key, out int held) && PassRetimes.IsCode(held, out int at) && at == index;
        if (kept)
        {
            _tuned[key] = set.Value;
        }

        _retimes.Release(index);
        return kept;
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

    /// <summary>For the log: each tie still re-timed in the real step or pass, by its key, and where it stands.</summary>
    public override IReadOnlyList<string> OpenChoices
    {
        get
        {
            var sites = new List<string>();
            lock (_tuned)
            {
                _retimes.DescribeOpen(sites);
                _steps.DescribeOpen(sites, _stepCapture, "a decoding step's tie");
                _passSets.DescribeOpen(sites, _passes, "a prompt's tie over whole passes");
                if (_loopUnsettled)
                {
                    sites.Add("the token loop's choice for the latest recording (unsettled)");
                }
            }

            return sites;
        }
    }

    // A tie's site for the log: its key as the tuning log writes it.
    private static string SiteOf(TuneKey key) =>
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}");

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
        int index = _steps.Open(lanes, inner, site: SiteOf(key));
        if (index < 0 && _steps.Unasked() is int unasked and >= 0)
        {
            _steps.Settle(unasked);                                         // a set the step never asked keeps its winner
            KeepStepLocked(unasked);
            index = _steps.Open(lanes, inner, site: SiteOf(key));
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

        int index = _passSets.Open(lanes, site: SiteOf(key));
        if (index < 0 && _passSets.Unasked() is int unasked and >= 0)
        {
            _passSets.Settle(unasked);                                      // a set no pass asked keeps its winner
            KeepPassLocked(unasked);
            index = _passSets.Open(lanes, site: SiteOf(key));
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
            // A pass is clean where no measurement ran inside it, no profile timed it and it is not the first at its count of
            // positions (PassSpread.Ended: the first loads that count's kernels and compiles its code, many times a warm one:
            // in the spread it would hand every tie to segments); a clean pass's time is the passes' own spread.
            bool clean = _passSpread.Ended(_passAt, ms, _passMeasured || _profile is not null);

            // The segment sets no use asked through this whole pass, begun after they were opened or last asked: settled.
            for (int place = 0; place < PassRetimes.Capacity; place++)
            {
                if (_retimes.At(place) is { Decided: < 0, Step: false } && _retimeAskedIn[place] < _passes)
                {
                    save |= SettleUnaskedLocked(place);
                }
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

        if (save || Volatile.Read(ref _saveAtPassEnd))
        {
            Volatile.Write(ref _saveAtPassEnd, false);                   // (the pass is closed: the worker saves now)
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

    // The lanes of `key`'s choice where it is a tie still re-timed (in the pass by its uses' segments, in decoding steps, or
    // over whole prompt passes: a use's lane meanwhile is that turn's), or null where it is decided (FirstSaid).
    private int[]? TieLanesOpen(TuneKey key)
    {
        lock (_tuned)
        {
            if (!KnownLocked(key, out int known))
            {
                return null;
            }

            return PassRetimes.IsCode(known, out int index) ? _retimes.At(index) is { Decided: < 0 } set ? set.Lanes : null
                : StepRetimes.IsCode(known, out int step) && _steps.Holds(step) ? _steps.Lanes(step)
                : StepRetimes.IsPassCode(known, out int pass) && _passSets.Holds(pass) ? _passSets.Lanes(pass) : null;
        }
    }

    /// <summary>
    /// Tests: the candidates of a stored weight's product at <paramref name="m"/> rows of <paramref name="k"/> (the lanes its
    /// measured choice is among: RoutedLane's), none where no lane reads it.
    /// </summary>
    internal int[] RouteCandidatesForTests(Storage weight, int m, int k)
    {
        if (weight.Description is not { } description || DescribedOf(description) is not { } plan)
        {
            return [];
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        return [.. candidates[..(Float4Reads(weight) ? count : WithoutFloat4(candidates, count))]];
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
