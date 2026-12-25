// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// HIP's measured choices (plan 35, G7a), as CUDA's (CudaBackend.Tuning.cs, TuningCache.cs, CudaBackend.SharedTuning.cs):
// a choice that depends on the device is measured on the device in use the first time a shape needs it, never set from one
// card's benchmarks. Every candidate runs on the real inputs (it writes y, which the chosen one then writes again), is
// timed between two HIP events by CUDA's comparison (TuneTiming: a warm-up until the clocks settle, then pairs with the
// default's choice, medians, a 3% margin and a second confirmation): the candidates within 3% of the fastest tie,
// whatever their launches, and are re-timed head to head where they are timed, the faster winning (the owner's tie rule);
// a single faster pick replaces the default where it is clearly faster when timed again, and ties with it, re-timed so,
// where it comes within 3%; a tie set that leaves the default out is confirmed against it where the default comes within
// TuneTiming.FormulaBand; IDRAK_AUTOTUNE=0 keeps the defaults. A prompt's product is timed cold as CUDA's and Vulkan's
// are (each run alone after a read of twice the L2, its tie re-timed in the pass only so timed), the others warm; with
// IDRAK_TUNE_BUSY, a measurement made while the device was busy is used in this process only and made again
// (HipBackend.TuneBusy.cs). Where every candidate's full rounds would outlast ComputeResources.TuningBudget
// (IDRAK_TUNE_BUDGET_MS), those whose run is past PruneMargin times the quickest's are left out of the rounds, as Vulkan's
// are (TuneTiming.Survivors); the formula's choice and every candidate within the margin are always timed in full.
// Nothing is measured while a profile times the launches or the runtime lacks events. Choices are kept per device (its
// name, target, compute units, memory), runtime and driver, and library build with its GCN kernels, in the cache folder's
// tuning/hip/ (TuningCache's format; IDRAK_TUNING_CACHE=0 keeps none), and shared between a cluster's ranks
// (ClusterOptions.ShareTuning). Attention's split counts and a prompt's lane are measured (TuneOp.DecodeSplits,
// TuneOp.AttentionPath 200, HipBackend.Attention.cs). Not measured yet: the finish form (IDRAK_HIP_FINISH), the
// element-wise grids and the add-and-norm product (its tail is not safe to run twice); their settings and formulas decide.
internal sealed unsafe partial class HipBackend
{
    /// <summary>Measure device-dependent choices (default); off (IDRAK_AUTOTUNE=0): the defaults and formulas only.</summary>
    internal static bool Autotune { get; set; } = !Idrak.Abstraction.Devices.TuningFiles.IsOff(Environment.GetEnvironmentVariable("IDRAK_AUTOTUNE"));

    /// <summary>
    /// Whether a backend's choices table, made from now on, is kept in the cache folder (read and written; the default),
    /// or in this process only: a test that must see a choice measured turns it off, as CUDA's PersistTuning.
    /// </summary>
    internal static bool PersistTuning = true;

    // This backend's choices (null until first needed), or a cluster leader's it follows (ClusterOptions.ShareTuning).
    private HipTuningTable? _tuning;
    private HipBackend? _leader;
    private (IntPtr Start, IntPtr End) _tuneEvents;

    // While candidates are timed, the product they run takes the choice it is given (one measurement never starts another).
    [ThreadStatic]
    private static bool t_timing;

    /// <summary>The choices table of this backend: its own (read from its cache file when first needed) or its leader's.</summary>
    internal HipTuningTable Tuning
    {
        get
        {
            var table = Volatile.Read(ref _tuning);
            if (table is not null)
            {
                return table;
            }

            var made = new HipTuningTable(TuningIdentity, Autotune && PersistTuning ? TuningCache.Folder(kind: "hip") : null) { Resume = ResumeTie };
            return Interlocked.CompareExchange(ref _tuning, made, null) ?? made;
        }
    }

    /// <summary>
    /// What this device's cache file belongs to: the device, the runtime and driver, the library build with its GCN kernels
    /// and the precision gate's share where it is not the default (ProductPrecision.ShareNote: x's digits and the lanes offered).
    /// </summary>
    // The device as the runtime names it (DeviceLimits.Name, as CUDA's), never the backend's display name, which a cluster's
    // carved ranks of one HIP device prefix with their own (sim:N): ranks of one device, driver and build share one identity.
    internal TuningIdentity TuningIdentity => new(
        string.Create(CultureInfo.InvariantCulture, $"{DeviceLimits.Name}; {DeviceLimits.Architecture}; {DeviceLimits.ComputeUnits} CUs; {DeviceLimits.TotalMemory >> 20} MiB"),
        string.Create(CultureInfo.InvariantCulture, $"HIP runtime {FormatVersion(RuntimeVersion)}; driver {DriverVersion}"),
        TuningCache.LibraryBuild(HipKernelCache.KeyOf(GcnKernels.All, [], DeviceLimits.Architecture, "", ""), typeof(GcnKernels)) + ProductPrecision.ShareNote);

    /// <summary>What this backend's measured choices apply to: the device's UUID (else its PCI address) and the cache file's identity.</summary>
    internal string ChoicesIdentity
    {
        get
        {
            var identity = TuningIdentity;
            string id = DeviceLimits.Uuid is { } uuid ? uuid.ToString("N") : DeviceLimits.PciAddress;
            return $"hip/{id}/{identity.Device}/{identity.Driver}/{identity.Library}";
        }
    }

    /// <summary>The backend whose choices this one runs (a cluster rank following rank 0), or null.</summary>
    internal HipBackend? Leader => _leader;

    /// <summary>Whether candidates can be timed now: autotuning on, not inside a measurement, no profile, the runtime's events there, no hold on measuring.</summary>
    private bool CanMeasure => Autotune && !t_timing && _profile is null && hipEventCreate != null && hipEventRecord != null && hipEventSynchronize != null
                               && hipEventElapsedTime != null && Volatile.Read(ref _recordingThread) == 0   // none while a graph records (HipBackend.Graphs.cs)
                               && !MeasurementsHeld;                                                          // nor while the device's proof runs (Backend.HoldMeasurements)

    // The fastest of `candidates` for `key`, measured once (or kept, or lent by the nearest measured class of its shape);
    // the default (at `formula` among the candidates as their maker placed it; −1: the first) while it cannot be measured.
    // `inPass`: a stored product's choice asked once a product, whose tie is re-timed again in the real pass
    // (HipBackend.Retime.cs); a use of such a tie runs its turn's lane. `widen`: a very large stored product's (RowsLending)
    // rows classes lent this many times as far (HipTuningTable.TryKnown); 0 for every other choice. `rows`: the product's
    // rows (0: not a product's): one of a decoding step's size (at most the few-row lanes' GemvRows, such as a prompt's last
    // position's head, which every decoding step runs too) has its tie re-timed by its uses' segments, in the decoding
    // steps as in the passes, never over whole prompt passes, where its share of a pass is lost in the pass's own spread.
    // `cold`: a prompt's product, timed as CUDA and Vulkan time it (HipBackend.TuneBusy.cs): each run alone after a read of
    // twice the L2, its tie re-timed in the real pass only where it was so timed (warm where the read cannot run here).
    // With IDRAK_TUNE_BUSY, a measurement made while the device was busy is used in this process only (not saved) and
    // made again, at most TuneTiming.BusyAttempts times, as CUDA's and Vulkan's.
    private int Tune(TuneKey key, int[] candidates, int formula, Action<int> run, bool inPass = false, double widen = 0, int rows = 0, bool cold = false)
    {
        if (TryChosen(key, candidates, formula, out int fallback, widen))
        {
            return fallback;
        }

        var table = Tuning;
        int known;
        var (flush, flushFloats) = cold || BusyCheck ? FlushBlock() : (0UL, 0);   // made before the measurement, outside its timing
        flush = cold ? flush : 0UL;
        lock (table.Measuring)
        {
            if (table.TryKnown(key, candidates, out known, Turn, widen))
            {
                return known;                                              // another thread measured it meanwhile
            }

            // Counted and reported as CUDA's and Vulkan's tunings are (Backend.TuningMeasurements, TuningCompleted): a step
            // that measured is cold (rule 76). Its launches are left out of the steps' own (StepLaunchClock: a decoding step's
            // tie's launch bound).
            long began = TuningBegan();
            int[]? pooled = TuningDepth == 1 && ComputeResources.TuningGivesBack ? PoolCounts() : null;   // an outermost measurement
            _stepClock.Began(Volatile.Read(ref _launches));
            try
            {
                int attempts = BusyCheck ? TuneTiming.BusyAttempts : 1, chosen = candidates[Math.Max(formula, 0)];
                WarmDevice();                                              // the device's warm-up where due (HipBackend.TuneBusy.cs), before every run
                TuneTiming.Retried(attempt =>
                {
                    CalibrateBefore();
                    chosen = MeasureKept(key, candidates, formula, run, inPass, rows, cold, flush, flushFloats, attempt, attempts);
                    return !_refusedNow;
                }, attempts);
                return chosen;
            }
            finally
            {
                _stepClock.Ended(Volatile.Read(ref _launches));
                TuningMeasured(key.Op.ToString(), candidates.Length, began);
                if (pooled is not null)
                {
                    GiveBackMeasured(pooled, key.Op.ToString());
                }
            }
        }
    }

    // Whether the latest attempt of a measurement was refused as made on a busy device (MeasureKept; IDRAK_TUNE_BUSY).
    private bool _refusedNow;

    // One attempt of Tune's measurement, kept: recorded and saved, its tie re-timed in the real pass (a cold choice's only
    // where it was timed cold); or, made while the device was busy (IDRAK_TUNE_BUSY), used in this process only.
    private int MeasureKept(TuneKey key, int[] candidates, int formula, Action<int> run, bool inPass, int rows, bool cold, ulong flush, int flushFloats, int attempt,
        int attempts)
    {
        var table = Tuning;
        // The tie the head to head settled: for the pass's re-time where it can run, and for the log either way (a choice
        // outside the pass, such as a convolution's, is re-timed head to head as well, and its log says so). A prompt's
        // product asked cold is re-timed in the pass only where it was timed cold (CUDA's and Vulkan's rule).
        bool stepSized = rows > 0 && rows <= GcnKernels.GemvRows;
        bool retime = RetimedInPass(inPass && CanRetime, cold, flush != 0);
        var tied = retime || LogTuning ? new List<int>() : null;
        bool widens = retime && stepSized && ComputeResources.StepTieBand > 0;
        var medians = LogTuning || widens ? new float[candidates.Length] : null;
        var confirmation = LogTuning ? new float[1] : null;
        var runMs = retime ? new float[candidates.Length] : null;
        var phases = LogTuning ? new MeasurePhases() : null;
        int chosen = MeasureOnDevice(candidates, formula, run, tied, medians, confirmation, runMs, flush, flushFloats, phases);
        if (widens)
        {
            // A decoding step's product: the steps decide among every lane within the step's band of the measurement's
            // winner (its segments as the step runs them), not the head to head's alone.
            int before = tied!.Count;
            TuneTiming.WidenForStep(tied, Array.IndexOf(candidates, chosen), medians, ComputeResources.StepTieBand);
            if (LogTuning && tied.Count > Math.Max(before, 1))
            {
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (the decoding step's tie widened: within {100 * ComputeResources.StepTieBand:0.#} % of the measurement's winner {chosen}, ")
                    + string.Join(" ", tied.Skip(Math.Max(before, 1)).Select(i => candidates[i])) + " join the lanes the steps re-time)");
            }
        }
        float warmedMs = _deviceWarmedMs;
        (_deviceWarmedMs, _warmWithCandidates) = (float.NaN, false);      // the warm-up's on this attempt's log line alone
        string? busy = CalibrateAfter();
        _refusedNow = busy is not null;
        // A tie re-timed head to head (its winner first) is re-timed again in the real pass: the record holds the set's code
        // until the pass decides, the winner running until then; whole passes carry the winner's run time, which their share
        // test reads (PassSpread).
        int value = busy is null && retime && tied is { Count: > 1 }
            ? table.Retimes.Open(key, [.. tied.Select(i => candidates[i])], wholePasses: !PassesHidden && !stepSized, runMs![Array.IndexOf(candidates, chosen)], stepSized,
                StepLaunches)
            : chosen;
        if (busy is null)
        {
            table.Record(key, value);
        }
        else
        {
            table.KeepHere(key, chosen);                                   // refused: this process's alone, never saved
        }

        table.Retimes.Measured();                                          // inside a prompt's pass: that pass is no sample
        if (LogTuning && medians is not null)                              // medians are kept for a step's band too
        {
            LogScreened(key, candidates, phases!);
            LogMeasured(key, candidates, formula, chosen, value, medians, confirmation![0], tied, inPass, flush != 0 ? "cold L2" : "warm", warmedMs, _deviceWarmCapped, phases);
        }

        if (busy is not null)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune busy {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}: {busy}; attempt {attempt + 1} of {attempts}, ") +
                (attempt + 1 < attempts ? "measured again" : "kept in this process only, not saved"));
        }

        return chosen;
    }

    /// <summary>
    /// Whether a measured tie is re-timed again in the real pass: where the pass can re-time it (<paramref name="pass"/>),
    /// a choice asked cold (<paramref name="cold"/>: a prompt's product) only where it was timed cold
    /// (<paramref name="flushed"/>: CUDA's and Vulkan's inPass = pass &amp;&amp; flush != 0), a choice timed warm by design (a
    /// decoding step's, a few rows' group's, which HIP has no replay to time otherwise) as before.
    /// </summary>
    internal static bool RetimedInPass(bool pass, bool cold, bool flushed) => pass && (!cold || flushed);

    /// <summary>
    /// Tune's choice where it measures nothing (tuning off, one candidate, the choice known, or nothing measurable: the
    /// formula's), with no closure to make: a hot path asks it first and makes Tune's run only where this is false.
    /// `widen`: Tune's. `turn`: how a tie's use takes its turn (null: Turn; HoldTurn: held on the composition while a choice
    /// it asks is still re-timed, HipBackend.SplitArmOpen).
    /// </summary>
    private bool TryChosen(TuneKey key, int[] candidates, int formula, out int chosen, double widen = 0, Func<int, int>? turn = null)
    {
        chosen = candidates.Length > 0 ? candidates[Math.Max(formula, 0)] : 0;
        if (!Autotune || candidates.Length <= 1)
        {
            chosen = candidates.Length == 1 ? candidates[0] : chosen;
            return true;
        }

        if (Tuning.TryKnown(key, candidates, out int known, turn ?? Turn, widen))
        {
            chosen = known;
            return true;
        }

        return !CanMeasure;
    }

    // A measured choice in CUDA's log's words (IDRAK_TUNE_LOG): each candidate's median time to the formula's choice, the
    // confirmation, a tie re-timed head to head and where it is re-timed again (`value`: the record, a set's code there).
    // `how`: as CUDA's log says it ("warm", "cold L2"). `warmedMs`: the device's warm-up before it (device ms; NaN: none),
    // `capped` where it ran to TuneTiming.DeviceWarmMaxMs. `phases` (where given): its parts' times, as Vulkan's line gives
    // them (first runs, warm runs: the screening's, settled and its device time, timed), and how many of the candidates
    // were timed in full; a candidate left out (its median NaN) is not listed.
    private static void LogMeasured(TuneKey key, int[] candidates, int formula, int chosen, int value, float[] medians, float confirmed, List<int>? tied, bool inPass,
        string how, float warmedMs = float.NaN, bool capped = false, MeasurePhases? phases = null)
    {
        bool retimed = HipRetimes.IsCode(value), wholePasses = StepRetimes.IsPassCode(value, out _);
        string where = !retimed ? inPass ? " (no place to re-time it in the pass or step)" : "" : wholePasses ? ", then over whole prompt passes" : ", then in the pass";
        string spent = phases is null ? "" : string.Create(CultureInfo.InvariantCulture,
            $"; first runs {phases.FirstMs:F0} ms, warm runs {phases.ScreenMs:F0} ms, settled {phases.SettleMs:F0} ms{(float.IsNaN(phases.SettledDeviceMs) ? "" : $" ({phases.SettledDeviceMs:F0} ms of device time)")}, timed {phases.TimedMs:F0} ms{(phases.Rounds.Length > 0 ? " (" + phases.Rounds + ")" : "")}; {phases.Kept.Length} of {candidates.Length} timed in full");
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture, $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({how}{spent}): ")
            + string.Join(", ", candidates.Select((c, i) => (c, i)).Where(p => !float.IsNaN(medians[p.i])).Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.c}={medians[p.i]:F3}")))
            + string.Create(CultureInfo.InvariantCulture, $" (time / formula {candidates[Math.Max(formula, 0)]}'s)")
            + (float.IsNaN(confirmed) ? "" : string.Create(CultureInfo.InvariantCulture, $", timed again {confirmed:F3}"))
            + (tied is not { Count: > 1 } ? "" : $", tie {string.Join(" ", tied.Select(i => candidates[i]))} re-timed head to head{where}")
            + string.Create(CultureInfo.InvariantCulture, $" -> {chosen}")
            + (float.IsNaN(warmedMs) ? "" : string.Create(CultureInfo.InvariantCulture, $"; the device warmed up first: {warmedMs:F0} ms{(capped ? " (its cap, not settled)" : "")}")));
    }

    // Logs (IDRAK_TUNE_LOG) a measurement's screening where its full rounds would have outlasted the budget, in Vulkan's
    // words: each candidate's run (the lesser of two) to the quickest's, and those left out of the full rounds (past
    // PruneMargin of the quickest, TuneTiming.Survivors; the formula's choice never).
    private static void LogScreened(TuneKey key, int[] candidates, MeasurePhases phases)
    {
        if (!phases.OverBudget || phases.Once.Length != candidates.Length)
        {
            return;
        }

        double quickest = phases.Once.Min();
        var left = candidates.Where((_, i) => Array.IndexOf(phases.Kept, i) < 0).ToArray();
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (a run each, the lesser of two past the budget, time / the quickest's): ")
            + string.Join(", ", candidates.Select((c, i) => string.Create(CultureInfo.InvariantCulture, $"{c}={phases.Once[i] / Math.Max(quickest, 1e-9):F3}")))
            + (left.Length == 0 ? "; all measured in full"
                : string.Create(CultureInfo.InvariantCulture, $"; past {PruneMargin} of the quickest and over the budget, left out: {string.Join(" ", left)}")));
    }

    // Times the candidates between two HIP events on this device's stream (each first run outside the timing loads its
    // kernel), CUDA's comparison deciding; `tied` (where given) receives the tie its head to head settled, as indices;
    // `medians` and `confirmation` (where given) each candidate's median time to the formula's and the confirmation (the log's).
    // `runMs` (where given): each candidate's latest timing's milliseconds a run. `flush` (not 0): cold timings, each run
    // timed alone after a read of the block's `flushFloats` floats (HipBackend.TuneBusy.cs), at most 4 a timing. `phases`
    // (where given): what each part spent and what the screening kept (MeasureChoice), the first runs' time here.
    private int MeasureOnDevice(int[] candidates, int formula, Action<int> run, List<int>? tied = null, float[]? medians = null, float[]? confirmation = null,
        float[]? runMs = null, ulong flush = 0, int flushFloats = 0, MeasurePhases? phases = null)
    {
        using var use = UseStream();                                             // its events and runs: no recording begins among them
        MakeCurrent();
        MakeTuneEvents();
        t_timing = true;
        try
        {
            long first = System.Diagnostics.Stopwatch.GetTimestamp();
            foreach (int candidate in candidates)
            {
                run(candidate);
            }

            if (phases is not null)
            {
                phases.FirstMs = System.Diagnostics.Stopwatch.GetElapsedTime(first).TotalMilliseconds;
            }

            var warmed = _warmWithCandidates ? new float[1] : null;
            int chosen = MeasureChoice(candidates, formula, (candidate, count) =>
            {
                float ms = flush != 0 ? TimedCold(candidate, count, run, flush, flushFloats) : TimedWarm(candidate, count, run);
                if (runMs is not null && Array.IndexOf(candidates, candidate) is int at and >= 0)
                {
                    runMs[at] = ms / Math.Max(count, 1);
                }

                return ms;
            }, tied, medians, confirmation, cold: flush != 0, deviceWarm: _warmWithCandidates, warmed: warmed, phases: phases);
            if (warmed is not null)
            {
                (_deviceWarmedMs, _deviceWarmCapped) = (warmed[0], warmed[0] >= TuneTiming.DeviceWarmMaxMs);
            }

            return chosen;
        }
        finally
        {
            t_timing = false;
        }
    }

    // Milliseconds of `count` runs of `candidate` back to back between the tuner's events.
    private float TimedWarm(int candidate, int count, Action<int> run)
    {
        Check(hipEventRecord(_tuneEvents.Start, _stream), nameof(hipEventRecord));
        for (int i = 0; i < count; i++)
        {
            run(candidate);
        }

        Check(hipEventRecord(_tuneEvents.End, _stream), nameof(hipEventRecord));
        Check(hipEventSynchronize(_tuneEvents.End), nameof(hipEventSynchronize));
        float ms;
        Check(hipEventElapsedTime(&ms, _tuneEvents.Start, _tuneEvents.End), nameof(hipEventElapsedTime));
        return ms;
    }

    // Milliseconds of `count` runs of `candidate`, each timed alone after the read that empties the L2 (CUDA's TimeRuns with
    // its flush): the read untimed, then the run between the tuner's events.
    private float TimedCold(int candidate, int count, Action<int> run, ulong flush, int flushFloats)
    {
        float total = 0f;
        for (int i = 0; i < count; i++)
        {
            FlushRead(flush, flushFloats);
            Check(hipEventRecord(_tuneEvents.Start, _stream), nameof(hipEventRecord));
            run(candidate);
            Check(hipEventRecord(_tuneEvents.End, _stream), nameof(hipEventRecord));
            Check(hipEventSynchronize(_tuneEvents.End), nameof(hipEventSynchronize));
            float once;
            Check(hipEventElapsedTime(&once, _tuneEvents.Start, _tuneEvents.End), nameof(hipEventElapsedTime));
            total += once;
        }

        return total;
    }

    /// <summary>
    /// Where every candidate's full rounds would outlast ComputeResources.TuningBudget (IDRAK_TUNE_BUDGET_MS), a candidate
    /// whose run (the lesser of two) takes more than this many times the quickest's is clearly slower, and the budget may
    /// leave it out of the full rounds (TuneTiming.Survivors), as Vulkan's PruneMargin (VulkanBackend.KernelTuning.cs) does
    /// there. Every other candidate, and the formula's choice always, is measured in full, so the budget never decides the
    /// choice: it bounds only how many clearly slower ones are timed in full. The same 2.5 as Vulkan's, which in HIP's prompt
    /// fills lies well above every winner's and tied candidate's run to the quickest one (the screening's line in
    /// IDRAK_TUNE_LOG gives each candidate's ratio, so HIP's own fills keep it checked).
    /// </summary>
    internal const double PruneMargin = 2.5;

    /// <summary>
    /// What one measurement spent and screened (MeasureChoice fills it, IDRAK_TUNE_LOG prints it, as Vulkan's line does): the
    /// candidates' first runs, the screening's runs (one each, the lesser of two past the budget), the settle (and its
    /// device time), the timed rounds (wall ms of the host's clock); each candidate's screening run to the quickest's, which
    /// were timed in full (indices into the candidates), and whether the budget was passed.
    /// </summary>
    internal sealed class MeasurePhases
    {
        public double FirstMs, ScreenMs, SettleMs, TimedMs;

        public float SettledDeviceMs = float.NaN;

        // Each timed phase's rounds (TuneRounds.Said): empty where none was timed.
        public string Rounds = "";

        public double[] Once = [];

        public int[] Kept = [];

        public bool OverBudget;
    }

    /// <summary>
    /// The choice among <paramref name="candidates"/>, <paramref name="time"/>(candidate, runs) giving the milliseconds of
    /// that many runs back to back. First one run each; where every candidate's full rounds (2 · TuneTiming.Rounds runs)
    /// would outlast <paramref name="budgetMs"/> (NaN: ComputeResources.TuningBudget), a second run each, the lesser kept,
    /// and those past <see cref="PruneMargin"/> times the quickest left out of the full rounds, the quickest of them kept
    /// while the rounds still fit (TuneTiming.Survivors, as Vulkan's); the formula's choice (the pairs' reference) is always
    /// kept. Then the kept ones in turns until the timings settle (<see cref="TuneTiming.Warm"/>), the runs a timing takes
    /// from one run's time (about 0.2 ms, at most 16; <paramref name="cold"/>: at most 4, each run timed alone after a read
    /// that empties the L2, CudaBackend.TimingRepeats), then CUDA's paired comparison against the formula's choice
    /// (<see cref="TuneTiming.Choose"/>; <paramref name="tied"/>, where given, receives the tie its head to head settled:
    /// indices into the candidates, the winner first; <paramref name="medians"/> each candidate's median, NaN for one left
    /// out). Pure, so tests run it with a made-up timer. <paramref name="deviceWarm"/>: every candidate warms the device up
    /// first, that settle the device warm-up's (<see cref="TuneTiming.DeviceWarm"/>: where no calibration read can), before
    /// the screening; <paramref name="warmed"/>, where given, receives the settle's device time (ms).
    /// <paramref name="phases"/>, where given, receives what each part spent and what the screening kept.
    /// </summary>
    internal static int MeasureChoice(int[] candidates, int formula, Func<int, int, float> time, List<int>? tied = null, float[]? medians = null,
        float[]? confirmation = null, bool cold = false, bool deviceWarm = false, float[]? warmed = null, double budgetMs = double.NaN, MeasurePhases? phases = null)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        ArgumentNullException.ThrowIfNull(time);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        float Pass(int[] each)
        {
            float total = 0f;
            foreach (int candidate in each)
            {
                total += time(candidate, 1);
            }

            return total;
        }

        // Where no calibration read can, every candidate warms the device up first (the screening then runs on it settled).
        float spent = deviceWarm ? TuneTiming.DeviceWarm(() => Pass(candidates)) : float.NaN;
        double settled = clock.Elapsed.TotalMilliseconds;

        // The screening: one run each, a second past the budget (the lesser kept: a run's noise only adds time).
        clock.Restart();
        int count = candidates.Length, reference = Math.Max(formula, 0);
        var once = new double[count];
        for (int i = 0; i < count; i++)
        {
            once[i] = time(candidates[i], 1);
        }

        double budget = double.IsNaN(budgetMs) ? ComputeResources.TuningBudget.TotalMilliseconds : budgetMs;
        bool over = 2 * TuneTiming.Rounds * once.Sum() > budget;
        if (over)
        {
            for (int i = 0; i < count; i++)
            {
                once[i] = Math.Min(once[i], time(candidates[i], 1));
            }
        }

        var kept = new int[count + 1];
        int survivors = TuneTiming.Survivors(once, 2 * TuneTiming.Rounds, budget, PruneMargin, kept);
        if (Array.IndexOf(kept, reference, 0, survivors) < 0)
        {
            // The formula's choice, the pairs' reference, always timed in full: placed in the candidates' order.
            int at = 0;
            while (at < survivors && kept[at] < reference)
            {
                at++;
            }

            Array.Copy(kept, at, kept, at + 1, survivors - at);
            kept[at] = reference;
            survivors++;
        }

        var keptAt = kept.AsSpan(0, survivors).ToArray();
        var timed = keptAt.Select(i => candidates[i]).ToArray();
        int timedFormula = formula < 0 ? -1 : Array.IndexOf(keptAt, formula);
        double screened = clock.Elapsed.TotalMilliseconds;

        // The kept ones settle (where the candidates did not warm the device up), their runs a timing, their rounds.
        clock.Restart();
        if (!deviceWarm)
        {
            spent = TuneTiming.Warm(() => Pass(timed));
        }

        if (warmed is { Length: > 0 })
        {
            warmed[0] = spent;
        }

        settled += clock.Elapsed.TotalMilliseconds;
        clock.Restart();
        var repeats = new int[timed.Length];
        for (int i = 0; i < timed.Length; i++)
        {
            repeats[i] = CudaBackend.TimingRepeats(time(timed[i], 1), cold);
        }

        var timedMedians = medians is null ? null : new float[timed.Length];
        var timedTied = tied is null ? null : new List<int>();
        var rounds = TuneRounds.Settings();
        int pick = timed.Length == 1 ? 0
            : TuneTiming.Choose(timed, timedFormula, i => time(timed[i], repeats[i]) / repeats[i], medians: timedMedians, confirmation: confirmation, tied: timedTied,
                stop: rounds);
        if (timed.Length == 1 && confirmation is { Length: > 0 })
        {
            confirmation[0] = float.NaN;
        }

        if (medians is not null)
        {
            medians.AsSpan(0, count).Fill(float.NaN);
            for (int i = 0; i < timed.Length; i++)
            {
                medians[keptAt[i]] = timed.Length == 1 ? 1f : timedMedians![i];
            }
        }

        if (tied is not null)
        {
            tied.Clear();
            foreach (int i in timedTied ?? [])
            {
                tied.Add(keptAt[i]);
            }
        }

        if (phases is not null)
        {
            (phases.ScreenMs, phases.SettleMs, phases.TimedMs, phases.SettledDeviceMs) = (screened, settled, clock.Elapsed.TotalMilliseconds, spent);
            phases.Rounds = rounds.Said;
            (phases.Once, phases.Kept, phases.OverBudget) = (once, keptAt, over);
        }

        return timed[pick];
    }

    // ---- Sharing between a cluster's ranks (ClusterOptions.ShareTuning) -----------------------------------------------------

    /// <inheritdoc />
    /// <remarks>The packed few-row products' depths and k splits: measured here ("t") and the cache file's (read again; "p").</remarks>
    public override MeasuredChoices ExportChoices() => new(Kind, ChoicesIdentity, Name, Tuning.Export());

    /// <inheritdoc />
    /// <remarks>Taken when measured on this HIP device, driver and build; never written to its cache file.</remarks>
    public override MeasuredChoicesResult ImportChoices(MeasuredChoices choices)
    {
        ArgumentNullException.ThrowIfNull(choices);
        if (Refusal(choices.Kind, choices.Identity, choices.Device) is { } refused)
        {
            return refused;
        }

        LeaveChoices();
        int taken = Tuning.Import(choices.Entries);
        return new MeasuredChoicesResult(true, taken, $"took rank 0's {taken} choices ({choices.Device})");
    }

    /// <inheritdoc />
    /// <remarks>Shares the leader's table and its measuring lock from now on, when it runs on this HIP device, driver and build.</remarks>
    public override MeasuredChoicesResult FollowChoices(Backend leader)
    {
        ArgumentNullException.ThrowIfNull(leader);
        if (ReferenceEquals(leader, this))
        {
            return new MeasuredChoicesResult(true, Tuning.Count, "rank 0's own backend");
        }

        return leader is HipBackend hip ? Follow(hip)
            : new MeasuredChoicesResult(false, 0, $"kept its own: rank 0 runs on another kind of device ({leader.Kind}: {leader.Name}) than {Name}");
    }

    private MeasuredChoicesResult Follow(HipBackend leader)
    {
        if (Refusal(leader.Kind, leader.ChoicesIdentity, leader.Name) is { } refused)
        {
            return refused;
        }

        var shared = leader.Tuning;
        Volatile.Write(ref _tuning, shared);
        _leader = leader;
        return new MeasuredChoicesResult(true, shared.Count, $"shares rank 0's choices ({leader.Name})");
    }

    /// <inheritdoc />
    /// <remarks>Its own choices again, read from its cache file when next needed.</remarks>
    public override void LeaveChoices()
    {
        _leader = null;
        Volatile.Write(ref _tuning, null);                                     // its own again, read from its cache file when next needed
    }

    private MeasuredChoicesResult? Refusal(string kind, string identity, string device)
    {
        if (!string.Equals(kind, Kind, StringComparison.Ordinal))
        {
            return new MeasuredChoicesResult(false, 0, $"kept its own: rank 0 runs on another kind of device ({kind}: {device}) than {Name}");
        }

        return identity == ChoicesIdentity ? null
            : new MeasuredChoicesResult(false, 0, $"kept its own: rank 0's choices were measured on another GPU, driver or build ({device}: {identity}) than {Name}");
    }
}

/// <summary>
/// One HIP device's measured choices: those measured here, those its cache file keeps (read once, when first needed) and
/// those taken from another process's rank 0 (never written to the file); a size class none measured takes the nearest
/// measured class's choice of its shape within ComputeResources.TuningNeighbourOctaves (lent: kept with
/// <see cref="Lent"/> on, never saved, exported or lent on, as CUDA's and Vulkan's TryLent); a tie the real pass re-times
/// (<see cref="Retimes"/>) is held as its set's code until decided, saved and exported as the lane it stands for.
/// Thread-safe; a cluster's followers in one process share their leader's table, its measuring lock and its re-times.
/// </summary>
internal sealed class HipTuningTable
{
    /// <summary>The bit a lent choice is held with (choices are lanes and counts far below it; a set's code is negative).</summary>
    internal const int Lent = 1 << 30;

    private readonly Lock _gate = new();
    private readonly Dictionary<TuneKey, int> _tuned = [];
    private readonly Dictionary<TuneKey, int> _imported = [];
    private readonly string? _path;
    private Dictionary<TuneKey, int>? _persisted;

    // The ties an earlier process left open in the file (OpenTies), read with its choices: those not asked here yet (written
    // back carried once more), those re-opened here (their re-openings counted, written while undecided), and those this
    // process dropped as carried unasked OpenTies.Carryings times (their lines gone at every save).
    private List<(TuneKey Key, OpenTie Tie)>? _open;
    private readonly List<(TuneKey Key, OpenTie Tie)> _resumed = [];
    private readonly List<TuneKey> _carriedOut = [];

    /// <summary>A table for <paramref name="identity"/>'s device kept in <paramref name="folder"/> (null: kept in this process only).</summary>
    internal HipTuningTable(TuningIdentity identity, string? folder)
    {
        Identity = identity;
        _path = folder is null ? null : Path.Combine(folder, TuningCache.FileName(identity.Device));
    }

    /// <summary>What the choices apply to.</summary>
    internal TuningIdentity Identity { get; }

    /// <summary>The cache file, or null when none is kept.</summary>
    internal string? File => _path;

    /// <summary>Held while candidates are timed: one measurement a device at a time (followers share it).</summary>
    internal Lock Measuring { get; } = new();

    /// <summary>The ties the real pass re-times for this device's choices (followers share them).</summary>
    internal HipRetimes Retimes { get; } = new();

    /// <summary>
    /// Re-opens a tie an earlier process left open (<see cref="OpenTies"/>) at its choice's first use here: its set's code
    /// (<see cref="HipRetimes.Open"/>, the winner standing), a lane where it cannot be re-timed in this process (the tie
    /// then written back as it was), or null where it cannot now but may at a later use. Null (tests): never re-opened.
    /// </summary>
    internal Func<TuneKey, OpenTie, int?>? Resume { get; init; }

    // Moves whenever a choice is recorded, a tie decided or choices taken (a recorded graph's RecordingEpoch).
    private long _changes;

    /// <summary>A count that moves whenever the table's choices change (HipBackend.Graphs.cs: a graph recorded before is stale).</summary>
    internal long Changes => Volatile.Read(ref _changes);

    /// <summary>Choices known now: measured or taken here (not those lent).</summary>
    internal int Count
    {
        get
        {
            lock (_gate)
            {
                int count = 0;
                foreach (var (_, value) in _tuned)
                {
                    count += value >= 0 && (value & Lent) != 0 ? 0 : 1;
                }

                return count;
            }
        }
    }

    /// <summary>
    /// The choice known for <paramref name="key"/> (measured, taken, kept in the file, or lent by the nearest measured class
    /// of its shape) when it is one of <paramref name="candidates"/>; a tie the pass re-times gives the lane its use runs
    /// (<paramref name="turn"/>: the set's code to its turn's lane, marking the pass; null: the lane it stands for).
    /// <paramref name="widen"/>: over 0 for a very large stored product (HipBackend.RowsLending), whose rows classes past
    /// 8 are lent from classes past 8 within this many times the reach; 0 for every other key.
    /// </summary>
    internal bool TryKnown(TuneKey key, ReadOnlySpan<int> candidates, out int value, Func<int, int>? turn = null, double widen = 0) =>
        TryKnown(key, candidates, out value, out _, turn, widen);

    /// <summary>
    /// <see cref="TryKnown(TuneKey, ReadOnlySpan{int}, out int, Func{int, int}?, double)"/>, and whether the choice is lent
    /// (<paramref name="lent"/>: a neighbour class's, not the key's own). A decoding split's key (TuneOp.DecodeSplits) none
    /// measured reads a file's record of an exact capacity in its class (the keys before capacities were classed).
    /// </summary>
    internal bool TryKnown(TuneKey key, ReadOnlySpan<int> candidates, out int value, out bool lent, Func<int, int>? turn = null, double widen = 0)
    {
        int code = 0;
        lent = false;
        string? resumed = null;
        lock (_gate)
        {
            if (_tuned.TryGetValue(key, out value))
            {
                if (!HipRetimes.IsCode(value))
                {
                    lent = value >= 0 && (value & Lent) != 0;
                    value = value >= 0 ? value & ~Lent : value;
                    return candidates.Contains(value);
                }

                code = value;                                                   // the set's turn, outside the table's lock
            }
            else
            {
                if (PersistedLocked().TryGetValue(key, out value) && candidates.Contains(value))
                {
                    // A tie an earlier process left open: re-opened at this first use, its turn taken below.
                    int held = _open is { Count: > 0 } ? ResumeLocked(key, candidates, value, out resumed) : value;
                    if (held == int.MaxValue)
                    {
                        return true;                                            // not now: the winner, asked again at the next use
                    }

                    _tuned[key] = held;
                    if (!HipRetimes.IsCode(held))
                    {
                        if (resumed is not null)
                        {
                            LogResumed(key, resumed, value);
                            SaveAside();
                        }

                        return true;
                    }

                    code = held;
                }

                if (code == 0 && key.Op == TuneOp.DecodeSplits && ExactCapacityLocked(key, out value) && candidates.Contains(value))
                {
                    _tuned[key] = value;                                        // an exact capacity's record, measured in this class
                    return true;
                }

                if (code == 0 && candidates.Length > 1 && NearestLocked(key, candidates, widen, out value))
                {
                    _tuned[key] = value | Lent;
                    lent = true;
                }
            }
        }

        if (lent)
        {
            if (HipBackend.LogTuning)
            {
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (lent by the nearest measured class of its shape, not saved) -> {value}"));
            }

            return true;
        }

        if (resumed is not null)
        {
            Interlocked.Increment(ref _changes);                                // a step recorded before records the set's turns again
            LogResumed(key, resumed, Retimes.Standing(code));
            SaveAside();                                                        // its re-opening counted in the file at once
        }

        if (code != 0)
        {
            value = turn is null ? Retimes.Standing(code) : turn(code);
            return candidates.Contains(value);
        }

        value = 0;
        return false;
    }

    // The file's choices, read once (with the ties left open there). Under the gate.
    private Dictionary<TuneKey, int> PersistedLocked()
    {
        if (_persisted is null)
        {
            _open = [];
            _persisted = _path is null ? [] : TuningCache.Load(_path, Identity, _open);
            for (int i = 0; i < _open.Count; i++)
            {
                _open[i] = (_open[i].Key, OpenTies.CarriedOnce(_open[i].Tie));     // this process carries it, until a use asks it
            }
        }

        return _persisted;
    }

    // A tie an earlier process left open for `key` (`winner` its record's lane), at its choice's first use here: re-opened
    // as it was re-timed (Resume: its set's code, the winner standing), dropped where OpenTies.Reopenings processes
    // re-opened it without deciding (the winner kept), or carried unasked (written back as it was) where it cannot be
    // re-timed in this process; int.MaxValue where it cannot be now but may at a later use (the record left as it is).
    // `log`: what was done, for IDRAK_TUNE_LOG and the save (null: nothing). Under the gate.
    private int ResumeLocked(TuneKey key, ReadOnlySpan<int> candidates, int winner, out string? log)
    {
        log = null;
        int at = -1;
        for (int i = 0; i < _open!.Count && at < 0; i++)
        {
            at = _open[i].Key == key ? i : -1;
        }

        if (at < 0)
        {
            return winner;
        }

        var tie = _open[at].Tie;
        if (tie.Reopened >= OpenTies.Reopenings)
        {
            _open.RemoveAt(at);                                                 // dropped: its line goes at the next save
            log = OpenTies.ResumedText(tie, reopened: false);
            return winner;
        }

        if (!OpenTies.Resumes(tie, candidates) || tie.Lanes[0] != winner || Resume is not { } resume)
        {
            return winner;                                                      // carried as it was
        }

        int? code = resume(key, tie);
        if (code is null)
        {
            return int.MaxValue;
        }

        if (!HipRetimes.IsCode(code.Value))
        {
            return winner;                                                      // not re-timed in this process: carried
        }

        _open.RemoveAt(at);
        _resumed.Add((key, tie with { Reopened = tie.Reopened + 1, Carried = 0 }));
        log = OpenTies.ResumedText(tie, reopened: true);
        return code.Value;
    }

    private static void LogResumed(TuneKey key, string text, int lane)
    {
        if (HipBackend.LogTuning)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({text}) -> {lane}"));
        }
    }

    // The ties this table leaves open as the file keeps them: each undecided set its record holds (its re-openings those
    // counted where an earlier process left it open), and those the file left open that no use asked here, carried once
    // more; one that makes OpenTies.Carryings processes in a row is dropped (into _carriedOut), its winner kept. Under the
    // gate.
    private List<(TuneKey Key, OpenTie Tie)> OpenNowLocked()
    {
        for (int i = (_open?.Count ?? 0) - 1; i >= 0; i--)
        {
            if (OpenTies.CarriedOut(_open![i].Tie))
            {
                LogResumed(_open[i].Key, OpenTies.CarriedOutText(_open[i].Tie), _open[i].Tie.Lanes[0]);
                _carriedOut.Add(_open[i].Key);
                _open.RemoveAt(i);
            }
        }

        var open = new List<(TuneKey Key, OpenTie Tie)>();
        foreach (var (key, value) in _tuned)
        {
            if (HipRetimes.IsCode(value) && Retimes.Describe(value) is { } tie)
            {
                int before = 0;
                foreach (var (resumedKey, resumedTie) in _resumed)
                {
                    before = resumedKey == key ? resumedTie.Reopened : before;
                }

                open.Add((key, tie with { Reopened = before }));
            }
        }

        open.AddRange(_open ?? []);
        return open;
    }

    // Saves on a thread of its own, a foreground one (the process waits for it): a tie re-opened inside a pass counts its
    // re-opening in the file without holding up the pass it is used in.
    private void SaveAside()
    {
        if (SaveInline)
        {
            Save();
            return;
        }

        new Thread(Save) { IsBackground = false, Name = "idrak tuning save" }.Start();
    }

    /// <summary>Tests: a re-opened tie's save made on the thread that asks it, so a test reads the file after.</summary>
    internal bool SaveInline { get; init; }

    /// <summary>
    /// The nearest measured capacity class's split count for decoding's <paramref name="key"/> (TuneOp.DecodeSplits, its B
    /// the capacity's class), within ComputeResources.TuningNeighbourOctaves of it and one of <paramref name="candidates"/>:
    /// lent (kept with <see cref="Lent"/> on, never saved, exported or lent on) until the key's own is measured; the
    /// nearer of two the same distance apart the smaller class's. For a decoding step that cannot measure (a profile, a
    /// graph's recording), so a capacity the cache grew to takes its neighbour's choice instead of the formula's.
    /// </summary>
    internal bool TryLend(TuneKey key, ReadOnlySpan<int> candidates, out int value)
    {
        value = 0;
        double reach = ComputeResources.TuningNeighbourOctaves;
        if (reach <= 0 || key.Op != TuneOp.DecodeSplits || key.B <= 0)
        {
            return false;
        }

        var classes = new List<int>();
        TuneSizes.ClassesWithin(key.B, reach, classes);
        bool found = false;
        lock (_gate)
        {
            var persisted = PersistedLocked();                                  // the file's choices, its open ties with them
            double best = double.MaxValue;
            foreach (int c in classes)
            {
                var near = key with { B = c };
                if (near == key || !(_tuned.TryGetValue(near, out int stored) || persisted.TryGetValue(near, out stored) || ExactCapacityLocked(near, out stored))
                    || stored >= 0 && (stored & Lent) != 0)
                {
                    continue;                                                   // none there, or a lent one (never lent on)
                }

                int choice = HipRetimes.IsCode(stored) ? Retimes.Standing(stored) : stored;
                double distance = Math.Abs(Math.Log2(c / (double)key.B));
                if (distance <= reach && distance < best && candidates.Contains(choice))
                {
                    (best, value, found) = (distance, choice, true);
                }
            }

            if (found)
            {
                _tuned[key] = value | Lent;
            }
        }

        if (found && HipBackend.LogTuning)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (lent by the nearest measured capacity class, not saved, until its own is measured) -> {value}"));
        }

        return found;
    }

    /// <summary>Forgets <paramref name="key"/>'s lent choice (a measurement of its own is about to replace it); nothing where its choice is its own.</summary>
    internal void DropLent(TuneKey key)
    {
        lock (_gate)
        {
            if (_tuned.TryGetValue(key, out int value) && value >= 0 && (value & Lent) != 0)
            {
                _tuned.Remove(key);
            }
        }
    }

    // A file's record of decoding's split under an exact capacity in `key`'s capacity class (the keys before capacities
    // were classed: TuneOp.DecodeSplits, the same fields but B, its capacity's class key.B): the largest such capacity's.
    // Under the table's lock.
    private bool ExactCapacityLocked(TuneKey key, out int value)
    {
        value = 0;
        int most = -1;
        foreach (var (stored, choice) in _persisted ?? [])
        {
            if (stored.Op == TuneOp.DecodeSplits && stored.B != key.B && stored.B > most && TuneSizes.Class(stored.B) == key.B && stored with { B = key.B } == key)
            {
                (most, value) = (stored.B, choice);
            }
        }

        return most >= 0;
    }

    /// <summary>
    /// Whether <paramref name="key"/>'s record holds a tie the pass still re-times, undecided (HipBackend.SplitArmOpen: a
    /// choice inside another's composition, sampled first).
    /// </summary>
    internal bool Undecided(TuneKey key)
    {
        int value;
        lock (_gate)
        {
            if (!_tuned.TryGetValue(key, out value) || !HipRetimes.IsCode(value))
            {
                return false;
            }
        }

        return Retimes.IsUndecided(value);
    }

    /// <summary>
    /// A measured value held for <paramref name="key"/> (measured here or read from the file), not a choice among
    /// candidates: a stored type's in-place reading (TuneOp.InPlaceRead, InPlaceReadings); false where none is held.
    /// </summary>
    internal bool TryMeasured(TuneKey key, out int value)
    {
        lock (_gate)
        {
            if (_tuned.TryGetValue(key, out value) && value > 0 && !HipRetimes.IsCode(value))
            {
                return true;
            }

            if (PersistedLocked().TryGetValue(key, out value) && value > 0)
            {
                _tuned[key] = value;
                return true;
            }
        }

        value = 0;
        return false;
    }

    /// <summary>
    /// Keeps <paramref name="value"/> for <paramref name="key"/> in this process only (lent: never saved, exported or lent
    /// on): a choice measured while the device was busy (IDRAK_TUNE_BUSY), as CUDA's and Vulkan's keep one.
    /// </summary>
    internal void KeepHere(TuneKey key, int value)
    {
        lock (_gate)
        {
            _tuned[key] = value | Lent;
            _imported.Remove(key);
        }
    }

    /// <summary>Keeps a choice measured here (or a tie's code while the pass re-times it) and writes the file (the choices measured here, merged with what others stored).</summary>
    internal void Record(TuneKey key, int value)
    {
        lock (_gate)
        {
            _tuned[key] = value;
            _imported.Remove(key);
        }

        Interlocked.Increment(ref _changes);
        Save();
    }

    /// <summary>
    /// Keeps a tie's decision for <paramref name="key"/> where its record still holds a set's code (a table read again or
    /// another measurement since holds its own), and writes the file; false where it did not.
    /// </summary>
    internal bool Keep(TuneKey key, int value)
    {
        lock (_gate)
        {
            if (!_tuned.TryGetValue(key, out int held) || !HipRetimes.IsCode(held))
            {
                return false;
            }

            _tuned[key] = value;
        }

        Interlocked.Increment(ref _changes);
        Save();
        return true;
    }

    // Writes the choices measured here (a tie's as the lane it stands for; none lent, none rank 0's) to the file, the
    // table's entries read as they stand under its gate (Own: filtered as they are enumerated, no copy).
    private void Save()
    {
        if (_path is null)
        {
            return;
        }

        lock (_gate)
        {
            TuningCache.Save(_path, Identity, Own(), OpenNowLocked(), _carriedOut);
        }
    }

    // The choices measured here, as they are enumerated: a tie's code as the lane it stands for, none lent, none taken from
    // rank 0. Enumerated under the gate.
    private IEnumerable<KeyValuePair<TuneKey, int>> Own()
    {
        foreach (var (key, value) in _tuned)
        {
            if (value >= 0 && (value & Lent) != 0)
            {
                continue;                                                       // lent: this process's alone
            }

            if (_imported.TryGetValue(key, out int taken) && taken == value)
            {
                continue;                                                       // rank 0's, not measured here
            }

            yield return new(key, HipRetimes.IsCode(value) ? Retimes.Standing(value) : value);
        }
    }

    // The choice from the nearest measured (or stored) class of `key`'s shape, its data-sized fields apart, within
    // ComputeResources.TuningNeighbourOctaves of the work they size (CUDA's NearestTunedLocked: a convolution's images
    // and height and width, a float32 product's rows and count, attention's rows and key rows; and a described stored
    // product's rows, exact up to 8 and then their class); false where none is, the reach is 0 or the op has no
    // data-sized fields. The neighbours are the keys made from the classes within reach (TuneSizes.ClassesWithin), each
    // read from the record by its key; a lent choice lends on to none, a tie's lends the lane it stands for. `widen` (over
    // 0: a very large stored product's, HipBackend.RowsLending): its rows classes past 8 lent from classes past 8 within
    // that many times the reach (the classes of 8 rows or fewer, a decoding step's, within the reach alone). Under the gate.
    private bool NearestLocked(TuneKey key, ReadOnlySpan<int> candidates, double widen, out int value)
    {
        value = 0;
        double reach = ComputeResources.TuningNeighbourOctaves;
        if (reach <= 0 || key.Op is not (TuneOp.Convolution or TuneOp.FloatTile or TuneOp.AttentionPath or TuneOp.ProductRoute))
        {
            return false;
        }

        double far = key.Op == TuneOp.ProductRoute && widen > 0 && key.A > 8 ? reach * widen : reach;

        var (first, second) = key.Op switch
        {
            TuneOp.Convolution => (key.A, key.D),
            TuneOp.FloatTile => (key.A, key.D),
            TuneOp.ProductRoute => (RouteRows(key.A), 1),
            _ => (key.B, key.C),
        };
        List<int> firsts = [], heights = [], seconds = [];
        TuneSizes.ClassesWithin(first, far, firsts);
        if (key.Op == TuneOp.Convolution)
        {
            TuneSizes.ClassesWithin(second >>> 16, reach, heights);
            TuneSizes.ClassesWithin(second & 0xFFFF, reach, seconds);
        }
        else
        {
            heights.Add(1);
            if (key.Op == TuneOp.ProductRoute)
            {
                seconds.Add(1);
            }
            else
            {
                TuneSizes.ClassesWithin(second, reach, seconds);
            }
        }

        long extent = Extent(key.Op, first, second);
        double best = double.MaxValue;
        foreach (int f in firsts)
        {
            foreach (int h in heights)
            {
                foreach (int w in seconds)
                {
                    int packed = key.Op == TuneOp.Convolution ? h << 16 | w : w;
                    var near = key.Op switch
                    {
                        TuneOp.Convolution => key with { A = f, D = packed },
                        TuneOp.FloatTile => key with { A = f, D = packed },
                        TuneOp.ProductRoute => key with { A = RouteClass(f) },
                        _ => key with { B = f, C = packed },
                    };
                    double distance = ConvolutionShapes.Octaves(extent, Extent(key.Op, f, packed));
                    if (near == key || distance > (key.Op == TuneOp.ProductRoute && f > 8 ? far : reach) || distance >= best
                        || !(_tuned.TryGetValue(near, out int stored) || (_persisted?.TryGetValue(near, out stored) ?? false))
                        || stored >= 0 && (stored & Lent) != 0)
                    {
                        continue;                                               // none there, or a lent one (never lent on)
                    }

                    int choice = HipRetimes.IsCode(stored) ? Retimes.Standing(stored) : stored;
                    if (candidates.Contains(choice))                            // the record's read: still one of the candidates
                    {
                        (best, value) = (distance, choice);
                    }
                }
            }
        }

        return best <= far;

        static long Extent(TuneOp op, int first, int second) => op == TuneOp.Convolution ? ConvolutionShapes.Positions(first, second) : (long)first * second;
    }

    // A described stored product's rows as its key holds them (HipBackend.Described.cs: exact up to 8, then 8 past their
    // class), and back.
    private static int RouteRows(int field) => field <= 8 ? field : field - 8;

    private static int RouteClass(int rows) => rows <= 8 ? rows : 8 + TuneSizes.Class(rows);

    /// <summary>Every choice known: "t key" for those measured or taken here, "p key" for those the file keeps (read again).</summary>
    internal List<MeasuredChoice> Export()
    {
        var entries = new List<MeasuredChoice>();
        lock (_gate)
        {
            if (_path is not null)
            {
                _persisted = TuningCache.Load(_path, Identity);
            }

            foreach (var (key, value) in _persisted ?? [])
            {
                entries.Add(new MeasuredChoice("p " + Format(key), value.ToString(CultureInfo.InvariantCulture)));
            }

            foreach (var (key, value) in _tuned)
            {
                if (value >= 0 && (value & Lent) != 0)
                {
                    continue;                                                   // lent: never exported
                }

                int stands = HipRetimes.IsCode(value) ? Retimes.Standing(value) : value;
                entries.Add(new MeasuredChoice("t " + Format(key), stands.ToString(CultureInfo.InvariantCulture)));
            }
        }

        return entries;
    }

    /// <summary>Takes another process's choices (<see cref="Export"/>'s entries) in place of these; they are never written to the file. Returns how many.</summary>
    internal int Import(IReadOnlyList<MeasuredChoice> entries)
    {
        lock (_gate)
        {
            _tuned.Clear();
            _imported.Clear();
            _persisted = [];
            _open = null;
            _resumed.Clear();
            _carriedOut.Clear();
            Retimes.Clear();
            foreach (var (name, text) in entries)
            {
                if (name.Length > 2 && name[1] == ' ' && (name[0] is 't' or 'p') && TryParse(name[2..], out var key)
                    && int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
                {
                    _tuned[key] = value;
                    _imported[key] = value;
                }
            }

            Interlocked.Increment(ref _changes);
            return _tuned.Count;
        }
    }

    private static string Format(TuneKey key) =>
        string.Create(CultureInfo.InvariantCulture, $"{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}");

    private static bool TryParse(string text, out TuneKey key)
    {
        key = default;
        string[] parts = text.Split(' ');
        if (parts.Length != 8 || !Enum.TryParse(parts[0], out TuneOp op) || !Enum.IsDefined(op))
        {
            return false;
        }

        Span<int> n = stackalloc int[7];
        for (int i = 0; i < 7; i++)
        {
            if (!int.TryParse(parts[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out n[i]))
            {
                return false;
            }
        }

        key = new TuneKey(op, n[0], n[1], n[2], n[3], n[4], n[5], n[6]);
        return true;
    }
}

