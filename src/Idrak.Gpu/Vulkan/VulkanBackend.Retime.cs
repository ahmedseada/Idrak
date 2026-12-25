// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The owner's tie rule (2026-12-07, extended 2026-12-11) for a prompt's choices, as CUDA's CudaBackend.Retime.cs: every
// lane a cold measurement ties, whatever its dispatches, re-timed head to head where it is measured (TuneTiming.Choose)
// and again in the real pass: over whole prompt passes where a text generator marks them (StepRetimes' pass codes), else
// by its uses' segments (PassRetimes), each use of the choice marked by a timestamp on the queue (VulkanBackend.Timing.cs). The measurement stores the winner of its head to head (run until the pass decides, and where
// it cannot) and the record holds the set's code; the decision replaces it and is stored. The tie is stored open beside
// its winner (OpenTies: a line its decision's line closes), and a later process that finds it still open re-opens it at
// its choice's first use (TakeOpenLocked), no new measurement; one three processes re-opened without deciding keeps its
// winner.
internal sealed partial class VulkanBackend
{
    // The tie sets re-timed in the pass and their keys (by place), shared with a cluster rank that follows this backend.
    private PassRetimes _retimes = new();
    private VulkanTuneKey[] _retimeKeys = new VulkanTuneKey[PassRetimes.Capacity];

    // Opens the re-time of `lanes` (the tie set's values, the winner of the head to head where it was measured first) for
    // `key`: its code for the record, or null where no place is free, the device has no timestamps or this backend follows
    // another (that winner then stands).
    private int? OpenRetime(VulkanTuneKey key, int[] lanes)
    {
        if (_leader is not null || !DeviceTimestamps)
        {
            return null;
        }

        lock (_tuned)
        {
            _retimes.Alone = !VulkanHide.Process.RetimeTogether;           // IDRAK_VULKAN_HIDE's retime.alone: every set at a point samples
            int index = _retimes.Open(lanes, site: SiteOf(key));
            if (index < 0)
            {
                return null;
            }

            _passClock ??= new PassClock(this);
            _retimeKeys[index] = key;
            return PassRetimes.Code(index);
        }
    }

    // The lanes of `key`'s choice where it is a tie still re-timed (in the pass by its uses' segments, in decoding steps, or
    // over whole prompt passes: a use's lane meanwhile is that turn's), or null where it is decided (Reported).
    private int[]? TieLanesOpen(VulkanTuneKey key)
    {
        lock (_tuned)
        {
            if (!OwnLocked(key, out int value))
            {
                return null;
            }

            return PassRetimes.IsCode(value, out int index) ? _retimes.At(index) is { Decided: < 0 } set ? set.Lanes : null
                : StepRetimes.IsCode(value, out int step) && _steps.Holds(step) ? _steps.Lanes(step)
                : StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass) ? _passSets.Lanes(pass) : null;
        }
    }

    // The kinds of shapes Reported reports (0 a prompt product, 1 the experts' products, 2 a gate/up pair), each its bits
    // twice: decided, and while its choice is a tie still re-timed.
    private const int SaidKinds = 3;

    // Whether this use reports its shape's choice (ProductRoutes.Chose), as the weight's own bits say (VulkanStorage.Said, by
    // `what` and the rows' size class): a choice measured here, at once (`open` its tie's lanes where it is a tie still
    // re-timed, the measured lane then only a turn's, reported as such: OpenSaid), and a choice reported open, again at its
    // first use once decided; so the line a bench prints names the decided lane, never a turn's (ProductRoutes keeps a
    // product's last report). A choice read from the cache is not reported, as before; once a shape's decided choice is
    // said, nothing is looked up.
    private bool Reported(Storage weight, int what, int m, VulkanTuneKey key, bool measured, out int[]? open)
    {
        open = null;
        if (weight is not VulkanStorage storage || Said(storage, what, m) || (!measured && !Said(storage, SaidKinds + what, m)))
        {
            return false;
        }

        open = TieLanesOpen(key);
        return open is null ? FirstSaid(storage, what, m) : measured && FirstSaid(storage, SaidKinds + what, m);
    }

    // Whether bit `what` of the shape's rows class is set on `storage` (without setting it).
    private static bool Said(VulkanStorage storage, int what, int m)
    {
        int bit = what * TuneSizes.ClassPlaces + TuneSizes.ClassIndex(m);
        return Volatile.Read(ref storage.Said) is { } said && (Volatile.Read(ref said[bit >> 6]) & (1UL << (bit & 63))) != 0;
    }

    // Sets bit `what` of the shape's rows class on `storage`; whether it was clear.
    private static bool FirstSaid(VulkanStorage storage, int what, int m)
    {
        int bit = what * TuneSizes.ClassPlaces + TuneSizes.ClassIndex(m);
        var said = Volatile.Read(ref storage.Said) ?? Interlocked.CompareExchange(ref storage.Said, new ulong[(2 * SaidKinds * TuneSizes.ClassPlaces + 63) / 64], null)
            ?? storage.Said!;
        ulong mask = 1UL << (bit & 63);
        return (Interlocked.Or(ref said[bit >> 6], mask) & mask) == 0;
    }

    // A choice reported while it is a tie still re-timed (Reported's `open`): the tie's lanes, and this use's turn.
    private static string OpenSaid(string lane, int[] open) =>
        $"a tie still re-timed among lanes {string.Join(", ", open.Select(l => l.ToString(System.Globalization.CultureInfo.InvariantCulture)))}, decided by their uses (this use's turn: {lane})";

    // The value a record entry stands for: a tie set's code is its decided lane, else the winner of its head to head where it
    // was measured.
    private int RecordValue(int value) =>
        PassRetimes.IsCode(value, out int index) && _retimes.At(index) is { } set ? set.Value
        : StepRetimes.IsCode(value, out int step) && _steps.Holds(step) ? _steps.Standing(step)
        : StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass) ? _passSets.Standing(pass) : value;

    // The decoding step's tie sets (StepRetimes: a replayed measurement's tie, decided in the real decoding step), as CUDA's
    // (CudaBackend.Retime.cs): their keys by place; the recordings of the step counted (each asks the sets its step holds),
    // the epoch the one being made began at, and the latest: its executable, epoch and number. A measurement's own
    // recordings (MeasureReplayed) are not the step's.
    private StepRetimes _steps = new();
    private VulkanTuneKey[] _stepKeys = new VulkanTuneKey[StepRetimes.Capacity];
    private long _captures, _captureEpoch = -1, _stepCapture = -1, _stepCapturedEpoch = -1;
    private IntPtr _stepExecutable;
    private bool _stepRecording, _measureRecording;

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

    /// <summary>Whether a tie is still re-timed in the real step or pass (a fill decodes on while it is: Backend.ChoicesOpen).</summary>
    public override bool ChoicesOpen
    {
        get
        {
            lock (_tuned)
            {
                return _steps.Pending(_stepCapture) || _passSets.Pending(_passes) || _retimes.Pending;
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
            }

            return sites;
        }
    }

    // A tie's site for the log: its key as the tuning log writes it.
    private static string SiteOf(VulkanTuneKey key) =>
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}");

    /// <summary>
    /// Whether a decoding step's tie (StepRetimes) is still re-timed in its chunks: a fill decodes for it
    /// (Backend.StepChoicesOpen); a prompt's ties take their samples in its passes.
    /// </summary>
    public override bool StepChoicesOpen
    {
        get
        {
            lock (_tuned)
            {
                return _steps.Pending(_stepCapture);
            }
        }
    }

    // Opens the decoding step's re-time of `lanes` (the replay's winner first) for `key`: its code, or null where no place is
    // free, the device has no timestamps or this backend follows another (the winner then stands). Under the _tuned lock.
    private int? OpenStepLocked(VulkanTuneKey key, int[] lanes)
    {
        if (_leader is not null || !DeviceTimestamps || VulkanHide.Process.ReplayTiesAlone)
        {
            return null;
        }

        // The graph form (VulkanBackend.GraphForm.cs) is no choice inside another set's lane, and a tie holding its
        // formula's replayed keeps it.
        bool form = key.Op == VulkanTuneOp.GraphForm;
        int index = _steps.Open(lanes, inner: !form, keepFirst: form, site: SiteOf(key));
        if (index < 0 && _steps.Unasked() is int unasked and >= 0)
        {
            _steps.Settle(unasked);                                         // a set the step never asked keeps its winner
            KeepStepLocked(unasked);
            index = _steps.Open(lanes, inner: !form, keepFirst: form, site: SiteOf(key));
        }

        if (index < 0)
        {
            return null;
        }

        _stepKeys[index] = key;
        return StepRetimes.Code(index);
    }

    private int? OpenStep(VulkanTuneKey key, int[] lanes)
    {
        lock (_tuned)
        {
            return OpenStepLocked(key, lanes);
        }
    }

    // A use of step set `index`: the lane it stands for now; asked while the step is recorded (or a live chunk's first step
    // runs: RunLiveSteps), marked as held by it. Under the _tuned lock.
    private int StepUseLocked(int index)
    {
        int thread = Environment.CurrentManagedThreadId;
        if (_stepRecording && _capture is { } capture && capture.Thread == thread || _liveThread == thread && !_measureRecording)
        {
            _steps.Asked(index, _captures);
        }

        return _steps.Value(index);
    }

    // A recording begins (BeginCapture: the step's, unless a measurement records its runs) and ends with `executable`.
    private void StepRecordingBegins()
    {
        if (_measureRecording)
        {
            return;
        }

        lock (_tuned)
        {
            _captures++;
            _captureEpoch = _steps.Epoch;
        }

        _stepRecording = true;
    }

    private void StepRecorded(IntPtr executable)
    {
        if (!_stepRecording)
        {
            return;
        }

        _stepRecording = false;
        lock (_tuned)
        {
            (_stepExecutable, _stepCapturedEpoch, _stepCapture) = (executable, _captureEpoch, _captures);
        }
    }

    void IGraphCaptureBackend.ReplayGraph(IntPtr executable, IntPtr graph, int times, ref object? loop)
    {
        var graphs = (IGraphCaptureBackend)this;
        if (StepChunk(executable, times, count =>
            {
                for (int i = 0; i < count; i++)
                {
                    graphs.ReplayGraph(executable);
                }
            }))
        {
            return;                                                        // a decoding step's tie re-timed in this chunk
        }

        for (int i = 0; i < times; i++)
        {
            graphs.ReplayGraph(executable);
        }
    }

    // A chunk of `times` steps of `executable` (`run(count)`: that many replays of it, or live steps where it is
    // LiveExecutable) while a step set's lanes take the chunks (StepRetimes): timed by halves on the device's timestamps
    // where the chunk runs the latest recording made at the current epoch (one with the active set's turn), else untimed (a
    // stale recording its caller records again, or the graph form's set while the tests fix the form). False where no set
    // takes chunks.
    private bool StepChunk(IntPtr executable, int times, Action<int> run)
    {
        if (!DeviceTimestamps || !Autotune)
        {
            return false;
        }

        bool timed;
        lock (_tuned)
        {
            if (_stepCapture < 0 || _steps.Active < 0 && !_steps.Pending(_stepCapture))
            {
                return false;
            }

            int active = _steps.Next(_stepCapture, out int settled);
            if (settled >= 0)
            {
                KeepStepLocked(settled);
            }

            if (active < 0)
            {
                return false;
            }

            timed = executable == _stepExecutable && _stepCapturedEpoch == _steps.Epoch && times >= 4 && !PinnedFormSetLocked(active);
        }

        if (!timed)
        {
            run(times);
            return true;
        }

        int half = times / 2;
        float Half(int count)
        {
            WriteTimestamp(TimerStart, serial: true);
            run(count);
            WriteTimestamp(TimerEnd, serial: false);
            lock (_gate)
            {
                SubmitAndWait();
            }

            return (float)(Elapsed(TimerStart, TimerEnd) / count);
        }

        float first = Half(half), second = Half(times - half);
        lock (_tuned)
        {
            int decided = _steps.Sample(first, second);
            if (decided >= 0)
            {
                KeepStepLocked(decided);
            }
        }

        return true;
    }

    // Keeps step set `index`'s decision (where its key still holds its code), logs it, stores it and releases the set.
    // Under the _tuned lock.
    private void KeepStepLocked(int index)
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

        if (_tuned.TryGetValue(key, out int held) && StepRetimes.IsCode(held, out int at) && at == index)
        {
            _tuned[key] = value;
            new Thread(() => SaveTuning(key, value)) { IsBackground = false, Name = "idrak tuning save" }.Start();
            if (key.Op == VulkanTuneOp.GraphForm)
            {
                _graphFormHow = $"decided in the decoding step's chunks ({_steps.CostText(index)}): a step's median device time {GraphFormsText(_steps.Lanes(index), _steps.Medians(index))}";
            }
        }

        _steps.Release(index);
    }

    // A prompt's ties re-timed over whole prompt passes, as CUDA's (CudaBackend.Retime.cs; IDRAK_VULKAN_HIDE's
    // retime.passes: by segments, PassRetimes): their keys and each set's positions a pass, by place; the prompt passes
    // begun, the set the open one times, its positions and thread, whether a measurement ran inside it and whether a text
    // generator marks its passes at all. Timed by the queue's PassStart and PassEnd timestamps.
    private StepRetimes _passSets = new(StepRetimes.PassChunks);
    private VulkanTuneKey[] _passKeys = new VulkanTuneKey[StepRetimes.Capacity];
    private int[] _passPositions = new int[StepRetimes.Capacity];
    private long _passes;
    private int _passActive = -1, _passAt, _passThread;
    private bool _passOpen, _passMeasured, _passesMarked;

    // The clean passes' spread (every marked pass timed) and each whole-pass set's share of a pass: whether whole passes
    // could tell its lanes apart (PassSpread; a set they could not goes to its uses' segments).
    private PassSpread _passSpread = new();

    // Opens the re-time of a prompt's tie `lanes` (the head to head's winner first) for `key` over whole prompt passes: its
    // code, or null where passes are not marked, the device has no timestamps, IDRAK_VULKAN_HIDE's retime.passes asks for
    // segments, this backend follows another or no place is free. `runMs`: one use's time from the measurement (NaN: not
    // known), for the share test at the end of the pass it opens in.
    private int? OpenPass(VulkanTuneKey key, int[] lanes, float runMs = float.NaN)
    {
        if (!_passesMarked || VulkanHide.Process.PassTiesInSegments || _leader is not null || !DeviceTimestamps)
        {
            return null;
        }

        lock (_tuned)
        {
            int index = _passSets.Open(lanes, site: SiteOf(key));
            if (index < 0 && _passSets.Unasked() is int unasked and >= 0)
            {
                _passSets.Settle(unasked);                                  // a set no pass asked keeps its winner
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
    }

    // A use of whole-pass set `index`: the lane it stands for now; asked in a prompt's pass on its thread, marked as held by
    // that pass. Under the _tuned lock.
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
    /// A prompt's pass begins: its batches are a pass's (their device time bounded by their own kind's cap:
    /// VulkanBackend.BatchTime.cs); the set the passes time runs its turn's lane through it, timed from here (as CUDA's).
    /// </summary>
    public override void PassBegins(int positions)
    {
        BatchKind(inPass: true);
        if (VulkanHide.Process.PassTiesInSegments || !Autotune || _leader is not null || !DeviceTimestamps)
        {
            return;
        }

        lock (_tuned)
        {
            _passesMarked = true;
            int active = _passSets.Next(_passes, out int settled);
            if (settled >= 0)
            {
                KeepPassLocked(settled);
            }

            _passes++;
            (_passActive, _passAt, _passThread, _passMeasured, _passOpen) = (active, positions, Environment.CurrentManagedThreadId, false, true);
        }

        WriteTimestamp(PassStart, serial: true);                         // every marked pass: the passes' spread, the active set's sample
    }

    /// <summary>
    /// The prompt's pass is issued: its device time is the active set's sample where the pass ran that set's turn whole (as
    /// CUDA's); the decision replaces the set's code and is stored. The batches after it are no pass's.
    /// </summary>
    public override void PassEnds()
    {
        PassTimed();
        BatchKind(inPass: false);
    }

    // The end of a prompt's pass the passes time: its sample, the sets it decides.
    private void PassTimed()
    {
        if (!_passOpen)
        {
            return;
        }

        _passOpen = false;
        int index = _passActive;
        WriteTimestamp(PassEnd, serial: false);
        lock (_gate)
        {
            SubmitAndWait();
        }

        float ms = (float)Elapsed(PassStart, PassEnd);
        lock (_tuned)
        {
            // A pass is no sample where a measurement ran inside it, it was not timed or it is the first at its count of
            // positions (PassSpread.Ended, as CUDA's and HIP's); a clean pass's time is the passes' own spread.
            bool clean = _passSpread.Ended(_passAt, ms, _passMeasured);

            // The sets this pass opened, whose share of a pass the passes' spread already outweighs: segments now; and those
            // still waiting for their passes, tested again at a clean pass's end (the pass they opened in held their
            // measurement: no spread could test them there).
            for (int place = 0; place < StepRetimes.Capacity; place++)
            {
                if (_passSets.Holds(place) && !_passSets.Decided(place) && _passSpread.TooSmall(place, _passes, _passAt, out float share, out float spread))
                {
                    ToSegmentsLocked(place, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"its share of a pass {100 * share:0.###} %, the 3 % a tie may differ by below the passes' spread {100 * spread:0.###} %"));
                }
                else if (clean && _passSets.Holds(place) && !_passSets.Decided(place) && !_passSpread.OpenedIn(place, _passes) && _passSets.Untimed(place)
                         && _passSpread.TooSmallNow(place, _passAt, out share, out spread))
                {
                    ToSegmentsLocked(place, string.Create(System.Globalization.CultureInfo.InvariantCulture,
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
                    ToSegmentsLocked(decided, "its paired rounds straddle within the 3 % a tie may differ by: a pass's median device time "
                        + string.Join(", ", lanes.Select((lane, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane}={medians[i]:F3} ms")))
                        + "; " + _passSets.PairedText(decided));
                }
                else if (decided >= 0)
                {
                    KeepPassLocked(decided);
                }
            }
        }
    }

    // Whole-pass set `index` handed to its uses' segments for the uses still to come (whole passes could not tell its lanes
    // apart, `why`): the segment set's code in the record (where its key still holds the pass set's), or the head to head's
    // winner where no segment set can open; logged; the whole-pass set released. Under the _tuned lock.
    private void ToSegmentsLocked(int index, string why)
    {
        var key = _passKeys[index];
        var lanes = _passSets.Lanes(index);
        int code = OpenRetime(key, lanes) ?? lanes[0];
        if (_tuned.TryGetValue(key, out int held) && StepRetimes.IsPassCode(held, out int at) && at == index)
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
    }

    // Keeps whole-pass set `index`'s decision (where its key still holds its code), logs it, stores it and releases the set.
    // Under the _tuned lock.
    private void KeepPassLocked(int index)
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

        if (_tuned.TryGetValue(key, out int held) && StepRetimes.IsPassCode(held, out int at) && at == index)
        {
            _tuned[key] = value;
            new Thread(() => SaveTuning(key, value)) { IsBackground = false, Name = "idrak tuning save" }.Start();
        }

        _passSets.Release(index);
    }

    // A use of tie set `index` (TryTuned found its code): where the pass can be marked, the lane its turn runs, the mark
    // written, the segments timed so far read and the sets ready decided (and stored); else the value it stands for.
    // Under the _tuned lock.
    private int RetimedUseLocked(int index)
    {
        var set = _retimes.At(index);
        if (set is null)
        {
            return -1;
        }

        if (_leader is not null || _passClock is null || !CanTune || t_firstRunsOf is not null)
        {
            return set.Value;                                                  // (a measurement's first runs are not the pass's uses)
        }

        int lane;
        lock (_gate)
        {
            lane = _retimes.Use(index, Dispatches, _passClock);
            _retimes.Drain(_passClock);
        }

        for (int ready; (ready = _retimes.Ready()) >= 0;)
        {
            var decided = _retimes.At(ready)!;
            var means = new float[decided.Lanes.Length];
            var scores = new float[decided.Lanes.Length];
            int groups = decided.Decide(means, scores);
            var key = _retimeKeys[ready];
            if (LogTuning)
            {
                Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass: ") +
                    (groups == 0
                        ? _retimes.NoGroupText(decided)
                        : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a sample over its {Math.Max(decided.Period, 1)} place{(decided.Period > 1 ? "s" : "")} in the pass, a sample's device time ") +
                            string.Join(", ", decided.Lanes.Select((l, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{l}={1000f * means[i]:F1} us"))) +
                            ", " + decided.RelativeText(scores)) +
                    $"; {decided.CostText()}) -> {decided.Value}");
            }
        }

        if (_retimes.AllDecided)
        {
            // Every decision stored at once, on a thread of its own (a foreground one: the process waits for it), so the
            // pass they end in is not held up by the file.
            var stored = new List<(VulkanTuneKey Key, int Value)>();
            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (_retimes.At(i) is { } done)
                {
                    _tuned[_retimeKeys[i]] = done.Value;
                    stored.Add((_retimeKeys[i], done.Value));
                    _retimes.Release(i);
                }
            }

            new Thread(() => stored.ForEach(s => SaveTuning(s.Key, s.Value))) { IsBackground = false, Name = "idrak tuning save" }.Start();
        }

        return lane;
    }
}
