// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// Choices no reported limit decides (how many ways to split k or the cached positions, which kernel variant of a
// product, a row kernel's narrow or wide form) are measured on the device in use: the first time a shape needs one,
// every candidate runs on the real inputs (writing scratch copies of the outputs), timed on the device's timestamps
// (VulkanBackend.Timing.cs) by CUDA's rule (TuneTiming): the clocks settled, pairs with the formula's choice over 24
// rounds (12 replayed), the medians of their ratios compared. A decoding-sized choice is timed as a step runs it,
// recorded and replayed over its weights rotated past the L2 (VulkanReplay); a prompt's cold, each run after a read of
// twice the L2. A formula from the device's limits is the default: it is used while measuring is impossible
// (IDRAK_AUTOTUNE=0, or one measurement inside another), and a candidate replaces it only when clearly faster (3%); the
// candidates within 3% of the fastest tie, whatever their dispatches, and are re-timed head to head as they run, the
// faster winning (the owner's tie rule): a decoding step's in its replay, the others where they are timed, and a prompt's
// again inside the real pass where its caller asks it once a use (Tune's inPass: a stored product's lane;
// VulkanBackend.Retime.cs). Choices are kept for
// the process and in the runtime's cache file (TuningCacheFile, per device and driver UUID and driver version, and per
// kernel width and reductions), so later processes skip the measuring.

/// <summary>Which choice a measurement is for.</summary>
internal enum VulkanTuneOp : byte
{
    /// <summary>Decoding attention: splits of the cached positions.</summary>
    Attention,

    /// <summary>A float32 product: the small, tiled or register-blocked kernel, or the cooperative-matrix one.</summary>
    MatMul,

    /// <summary>A row kernel: one invocation per row (1) or a workgroup per row (0).</summary>
    Rows,

    /// <summary>Attention over many query rows: the tiled kernel (at a width) or the decoding kernel.</summary>
    TiledAttention,

    /// <summary>A two-pass reduction (column sums, group statistics): the splits of each column or group.</summary>
    Splits,

    /// <summary>A kernel with subgroup operations: the subgroup size its pipeline requires (0: the device's default).</summary>
    SubgroupSize,

    /// <summary>Attention either way (Backend.PrefersComposedAttention): AttentionSpans (0) or the composed scores (1).</summary>
    AttentionPath,

    /// <summary>Attention over key ranges (attention_spans): the workgroup width.</summary>
    SpanAttention,

    /// <summary>The gradient of attention over key ranges (attention_spans_backward_dq and _dkv): the workgroup width.</summary>
    SpanAttentionBackward,

    /// <summary>
    /// A convolution pass (forward, input or weight gradient): the composed path, an implicit product (tiled or blocked, at
    /// a width; the weight gradient at a split count) or the depthwise kernels.
    /// </summary>
    Convolution,

    /// <summary>
    /// Attention for rows of different lengths (Backend.AttentionRows): the tiled kernel (at a
    /// width) or the decoding kernel (its splits measured apart, as <see cref="Attention"/>'s).
    /// </summary>
    RowsAttention,

    /// <summary>
    /// A stored product's lane over a type's description (VulkanBackend.Described.cs): the variant is the lane kind's
    /// number (6000 the stored product, as CUDA's), the last field the description's key number
    /// (<see cref="TypeDescription.KeyNumber"/>), the others the shape.
    /// </summary>
    ProductRoute,

    /// <summary>
    /// The attention heads' norms and rotation (Backend.NormRopeHeads, VulkanBackend.Fused.cs): a workgroup a head (at a
    /// width, its reductions in subgroups or not) or a team of a subgroup's lanes a head (at a width: its heads a workgroup).
    /// </summary>
    HeadRows,

    /// <summary>
    /// The two-stage sampler (VulkanBackend.Sampling.cs): the candidate sampler's workgroup width and, with the pre-filter
    /// (variant 1), the distinct scores each slice keeps, one value for both; A the vocabulary, B the row count's class, C
    /// the top-k (0: none), D the cut-offs after it (1: top-p, 2: min-p).
    /// </summary>
    Sampler,

    /// <summary>
    /// How a decoding step runs (VulkanBackend.GraphForm.cs): replayed (0), replayed without simultaneous use (1) or live (2),
    /// re-timed in the decoding step's chunks; A the step's layers' caches (its shape), the other fields 0.
    /// </summary>
    GraphForm,

    /// <summary>
    /// A prompt's linear attention (VulkanBackend.LinearAttention.cs): its chunk length (1: the recurrence); the variant the
    /// rule and gate (3 · delta + the gate's kind), A the heads, B the key dim, C the value dim, D the tokens' class, E the
    /// sequences' class, F 1024 · key heads + value heads.
    /// </summary>
    LinearAttention,
}

/// <summary>What a measured choice is for: the operation, its variant (kernel, format) and its shape.</summary>
internal readonly record struct VulkanTuneKey(VulkanTuneOp Op, int Variant, int A, int B, int C, int D = 0, int E = 0, int F = 0);

internal sealed unsafe partial class VulkanBackend
{
    /// <summary>Measure device-dependent choices on the device (default); off (IDRAK_AUTOTUNE=0): the formulas only.</summary>
    internal static bool Autotune = !Idrak.Abstraction.Devices.TuningFiles.IsOff(Environment.GetEnvironmentVariable("IDRAK_AUTOTUNE"));

    /// <summary>
    /// Where every candidate's full rounds would outlast ComputeResources.TuningBudget, a candidate whose warm run (the lesser
    /// of two) takes more than this many times the quickest's is clearly slower, and the budget may leave it out of the full
    /// rounds (TuneTiming.Survivors); every other one is measured in full. Set from Vulkan prompt fills with every candidate
    /// measured in full: it lies well above the largest ratio a winner's or tied candidate's single run took to the quickest
    /// single run's, and above how far single runs' ratios moved from one fill to another (spikes, which only add time: the
    /// lesser of two runs drops one), so a candidate that could win or tie is never left out.
    /// </summary>
    private const double PruneMargin = 2.5;

    // Bumped when kernels change what their variants mean, so stored choices of an older version are not used.
    private const int TuningVersion = 7;                               // 3: products, splits and attention in one order; 4: convolution too; 5: a slow formula's choice no longer kept untried; 6: device timestamps, cold and replayed timings, ties re-timed head to head; 7: the budget leaves out only clearly slower candidates, never decides

    // Not readonly: a cluster rank shares rank 0's table (VulkanBackend.SharedTuning.cs).
    // The record: each key's choice, measured here, or lent (LentFlag set: a choice lent by the nearest measured class of
    // the same shape, ComputeResources.TuningNeighbourOctaves, known for its key, never saved and never lent on, so a choice
    // reaches one neighbourhood and no further).
    private Dictionary<VulkanTuneKey, int> _tuned = [];
    private bool _tuningLoaded;

    // The ties an earlier process left open in the cache file (OpenTies: an "open" line after the winner's, closed by a
    // later line of its choice), read with the choices; their choices stay out of the record until first asked here. Those
    // still unasked are carried once more by this process, written with its first line (FlushCarried).
    private List<(VulkanTuneKey Key, OpenTie Tie)>? _openTies;
    private bool _carryDue;

    // While candidates are timed, choices they need themselves use what is already known (or the formula), so one
    // measurement never starts another inside its timed region (their first runs, before it, measured them). Per thread:
    // nothing serializes measurements on a Vulkan backend (two threads may each be measuring a choice of their own).
    [ThreadStatic]
    private static bool t_timing;

    // The measurement whose candidates' first runs are running on this thread (null: none), for the log: a choice measured
    // inside them says so.
    [ThreadStatic]
    private static VulkanTuneKey? t_firstRunsOf;

    // A lent choice's mark in the record: lent values are candidates (from 0 to below the flag), apart from the re-time
    // codes, whose sign bit is set.
    private const int LentFlag = 1 << 30;

    private static bool IsLent(int value) => value >= 0 && (value & LentFlag) != 0;

    // `key`'s own choice (measured here, a lent one apart). Under the _tuned lock.
    private bool OwnLocked(VulkanTuneKey key, out int value) => _tuned.TryGetValue(key, out value) && !IsLent(value);

    // `key`'s lent choice (its mark taken off). Under the _tuned lock.
    private bool LentLocked(VulkanTuneKey key, out int value)
    {
        if (_tuned.TryGetValue(key, out value) && IsLent(value))
        {
            value &= ~LentFlag;
            return true;
        }

        value = 0;
        return false;
    }

    // Lends `value` to `key`, unless it holds an own choice (which a lookup reads first, as before). A value the flag cannot
    // mark (not a candidate's) is used, not kept. Under the _tuned lock.
    private void LendLocked(VulkanTuneKey key, int value)
    {
        if (value >= 0 && value < LentFlag && !OwnLocked(key, out _))
        {
            _tuned[key] = value | LentFlag;
        }
    }

    // Forgets the own choices, the lent ones kept. Under the _tuned lock.
    private void ForgetOwnLocked()
    {
        foreach (var key in _tuned.Where(e => !IsLent(e.Value)).Select(e => e.Key).ToList())
        {
            _tuned.Remove(key);
        }
    }

    private long _measurements;

    // A measurement's collection of what its candidates' first runs dispatch (PrebuildCandidates): the managed id of the
    // thread collecting (0: none; one at a time on a backend) and the kernels its dispatches asked for, in order. While it
    // runs, Enqueue on that thread only notes the kernel (nothing is recorded or built), and a measurement that would start
    // stops the collection (CollectionStopped).
    private int _collectingThread;
    private List<VulkanKernel>? _collected;
    private long _prebuilt;

    /// <summary>Pipelines built side by side before a measurement's first runs (PrebuildCandidates; tests and diagnostics).</summary>
    internal long PrebuiltPipelines => Interlocked.Read(ref _prebuilt);

    /// <summary>
    /// Whether a measurement's candidates build their pipelines in their first runs, one after another, instead of side by
    /// side before them: IDRAK_VULKAN_HIDE=tune.prebuild (<see cref="VulkanHide.BuildsInFirstRuns"/>); tests set it.
    /// </summary>
    internal static bool BuildsInFirstRuns { get; set; } = VulkanHide.Process.BuildsInFirstRuns;

    // Whether this thread is collecting (PrebuildCandidates).
    private bool CollectingHere => Volatile.Read(ref _collectingThread) is var thread and not 0 && thread == Environment.CurrentManagedThreadId;

    // A collected run that reached a measurement of its own: what it asked for before is kept, the rest built as it runs.
    private sealed class CollectionStopped : Exception
    {
        public static readonly CollectionStopped Instance = new();
    }

    // Whether candidates can be timed now: measuring is on, not inside another measurement, no graph is being recorded
    // (nothing recorded runs; the step before the recording measures its shapes), and no hold is on measuring (the
    // device's proof: Backend.HoldMeasurements).
    private bool CanTune => Autotune && !t_timing && _capture is null && !MeasurementsHeld;

    /// <summary>
    /// The operations measured (IDRAK_VULKAN_TUNE_OPS: VulkanTuneOp names, comma-separated, to isolate one operation's
    /// measurement); the others keep their stored or formula's choice. Null (the default): every operation.
    /// </summary>
    internal static bool[]? TunedOps { get; set; } = ParseTunedOps(Environment.GetEnvironmentVariable("IDRAK_VULKAN_TUNE_OPS"));

    // The ops the setting names (each parsed from its name), one flag each at the op's value; null: every op.
    private static bool[]? ParseTunedOps(string? setting)
    {
        if (string.IsNullOrWhiteSpace(setting))
        {
            return null;
        }

        var tuned = new bool[byte.MaxValue + 1];                              // by the op's value (a byte)
        foreach (string name in setting.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            tuned[(int)(Enum.TryParse(name, ignoreCase: true, out VulkanTuneOp op) ? op
                : throw new ArgumentException($"IDRAK_VULKAN_TUNE_OPS: '{name}' is not one of {string.Join(", ", Enum.GetNames<VulkanTuneOp>())}."))] = true;
        }

        return tuned;
    }

    // Whether `op` is measured (TunedOps).
    private static bool TunesOp(VulkanTuneOp op) => TunedOps is not { } only || only[(int)op];

    /// <summary>Choices measured by this backend (tests: stored choices are not measured again).</summary>
    internal long Measurements => Interlocked.Read(ref _measurements);

    /// <summary>Choices known on this device (for tests and diagnostics).</summary>
    internal int TunedCount
    {
        get
        {
            lock (_tuned)
            {
                return _tuned.Values.Count(v => !IsLent(v));
            }
        }
    }

    /// <summary>
    /// Forgets the choices known in this process (tests); the stored file is left as is, and read again at the next ask
    /// where <paramref name="readAgain"/> (a later process's start).
    /// </summary>
    internal void ForgetTuning(bool readAgain = false)
    {
        lock (_tuned)
        {
            _tuned.Clear();
            _openTies = null;
            _carryDue = false;
            _retimes.Clear();
            _steps.Clear();
            _passSets.Clear();
            _tuningLoaded = !readAgain;
        }
    }

    /// <summary>Tests: the lane a use of <paramref name="key"/> runs (TryTuned: a tie left open in the file re-opened at its first use), or −1 where none is known.</summary>
    internal int AskForTests(VulkanTuneKey key) => TryTuned(key, out int value) ? value : -1;

    /// <summary>Tests: stores <paramref name="tie"/> left open for <paramref name="key"/> as a measurement stores it (the winner's line, then the open tie's).</summary>
    internal void StoreOpenTieForTests(VulkanTuneKey key, OpenTie tie)
    {
        SaveTuning(key, tie.Lanes[0]);
        SaveOpenTie(key, tie);
    }

    // A choice lent to `key` before (TryLent), read without its candidates: the caller checks it fits the shape at hand.
    private bool TryLentKnown(VulkanTuneKey key, out int value)
    {
        lock (_tuned)
        {
            return LentLocked(key, out value);
        }
    }

    // A convolution's, a float32 product's or a row kernel's choice lent by the nearest known class of the same shape, the
    // data-sized fields apart, within ComputeResources.TuningNeighbourOctaves of the work that follows the data (a
    // convolution's positions, a product's batch × m × k: a trainer's batches change its rows, and a weight's gradient sums
    // over them as k; a row kernel's rows), one of `candidates`; kept for the key once found.
    private bool TryLent(VulkanTuneKey key, ReadOnlySpan<int> candidates, out int value)
    {
        lock (_tuned)
        {
            if (LentLocked(key, out value))
            {
                return candidates.Contains(value);
            }

            double reach = ComputeResources.TuningNeighbourOctaves;
            if (reach <= 0 || key.Op is not (VulkanTuneOp.Convolution or VulkanTuneOp.MatMul or VulkanTuneOp.Rows))
            {
                return false;
            }

            if (key.Op != VulkanTuneOp.Convolution)
            {
                return LendSized(key, candidates, reach, out value);
            }

            // The neighbours: the keys made from the image, height and width classes within reach (TuneSizes.ClassesWithin),
            // each read from the record by its key, the nearest kept (the first met where two are as near).
            long positions = ConvolutionShapes.Positions(key.A, key.D);
            double best = double.MaxValue;
            List<int> images = [], heights = [], widths = [];
            TuneSizes.ClassesWithin(key.A, reach, images);
            TuneSizes.ClassesWithin(key.D >>> 16, reach, heights);
            TuneSizes.ClassesWithin(key.D & 0xFFFF, reach, widths);
            foreach (int a in images)
            {
                foreach (int h in heights)
                {
                    foreach (int w in widths)
                    {
                        var near = key with { A = a, D = h << 16 | w };
                        double distance = ConvolutionShapes.Octaves(positions, ConvolutionShapes.Positions(a, near.D));
                        if (near == key || distance > reach || distance >= best || !OwnLocked(near, out int stored))
                        {
                            continue;
                        }

                        int choice = RecordValue(stored);                  // a tie the pass re-times: its value now
                        if (candidates.Contains(choice))                   // the record's read: still one of the candidates
                        {
                            (best, value) = (distance, choice);
                        }
                    }
                }
            }

            if (best <= reach)
            {
                LendLocked(key, value);
                return true;
            }

            return false;
        }
    }

    // The nearest measured class within `reach` octaves of the work that follows the data: a float32 product's batch × m × k
    // (each a class, A, B and D of the key; n, C, stays its own), a row kernel's rows (A; its columns, B, stay its own). One
    // of `candidates`, the first met where two are as near. Called under the _tuned lock.
    private bool LendSized(VulkanTuneKey key, ReadOnlySpan<int> candidates, double reach, out int value)
    {
        value = 0;
        bool product = key.Op == VulkanTuneOp.MatMul;
        List<int> batches = [], rows = [], sums = [];
        TuneSizes.ClassesWithin(key.A, reach, batches);
        if (product)
        {
            TuneSizes.ClassesWithin(key.B, reach, rows);
            TuneSizes.ClassesWithin(key.D, reach, sums);
        }
        else
        {
            rows.Add(key.B);                                                // a row kernel: its rows (A) alone
            sums.Add(key.D);
        }

        long extent = (long)key.A * (product ? (long)key.B * key.D : 1);
        double best = double.MaxValue;
        foreach (int a in batches)
        {
            foreach (int m in rows)
            {
                foreach (int k in sums)
                {
                    var near = key with { A = a, B = m, D = k };
                    double distance = ConvolutionShapes.Octaves(extent, a * (product ? (long)m * k : 1));
                    if (near == key || distance > reach || distance >= best || !OwnLocked(near, out int stored))
                    {
                        continue;
                    }

                    int choice = RecordValue(stored);                      // a tie the pass re-times: its value now
                    if (candidates.Contains(choice))                       // the record's read: still one of the candidates
                    {
                        (best, value) = (distance, choice);
                    }
                }
            }
        }

        if (best <= reach)
        {
            LendLocked(key, value);
            return true;
        }

        return false;
    }

    // The choice for `key` if known (measured in this process or stored by an earlier one).
    private bool TryTuned(VulkanTuneKey key, out int value)
    {
        lock (_tuned)
        {
            if (!_tuningLoaded)
            {
                _tuningLoaded = true;
                LoadTuning();
            }

            if (!OwnLocked(key, out value) && !(_openTies is { Count: > 0 } && TakeOpenLocked(key, out value)))
            {
                return false;
            }

            if (PassRetimes.IsCode(value, out int index))
            {
                value = RetimedUseLocked(index);                           // a tie re-timed in the pass: its turn's lane
            }
            else if (StepRetimes.IsCode(value, out int step) && _steps.Holds(step))
            {
                value = StepUseLocked(step);                               // a tie re-timed in the decoding step: its turn's lane
            }
            else if (StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass))
            {
                value = PassUseLocked(pass);                               // a tie re-timed over whole prompt passes: its turn's lane
            }

            return true;
        }
    }

    /// <summary>
    /// How a decoding-sized measurement's candidates run in the replays that time them: <c>Run(candidate, operands)</c> on
    /// <see cref="Rotated"/> or a copy of them in their order (rotated past the L2, so each run reads them from memory as a
    /// step reads each layer's weights; what the runs read besides stays where the L2 holds it, as a step's activations).
    /// </summary>
    internal sealed record VulkanReplay(Storage[] Rotated, Action<int, Storage[]> Run);

    /// <summary>
    /// How a measurement's candidates run on a part of the operation's <see cref="Whole"/> (TuneTimed's Screened): its rows,
    /// a row kernel's columns (each row's first ones) or the rows an expert takes, as <see cref="Of"/> names them for the log.
    /// <c>Fits(candidate, part)</c>, whether a candidate takes a part that small; <c>Run(candidate, part)</c>, the candidate on
    /// the first <c>part</c> of them (the same storages read and written within their first elements: no more work than the
    /// whole's, and less).
    /// </summary>
    internal sealed record VulkanParts(int Whole, string Of, Func<int, int, bool> Fits, Action<int, int> Run);

    // A product of at most this many rows is a decoding step's: its choices are timed replayed (CUDA's TypedGemvRows).
    private const int DecodeRows = 8;

    // Rounds of paired timings a replayed measurement takes: half the cold rounds (CUDA's measured rule, TuneTiming.Rounds).
    private const int ReplayRounds = TuneTiming.Rounds / 2;

    // Device time a replay's recorded runs are sized to take (ms), and the most runs and copies of its rotated operands.
    private const float ReplayMs = 0.15f;
    private const int ReplayMaxRuns = 512, ReplayMaxCopies = 128;

    // When the last measurement ended (a Stopwatch timestamp; IDRAK_VULKAN_HIDE's settle.each: one within BusyMs of it
    // settles over BusyWarmMs of device time, as before), and the device's work as the host saw it end (Retire: WorkDone):
    // when its last batch was seen done, and since when it has worked with no pause past BusyMs. The clocks drop only
    // after a pause.
    private long _measuredAt, _workDoneAt, _busySince;
    private const double BusyMs = 200;
    private const float BusyWarmMs = 5f;

    // A batch seen done (Retire): the device's work, a new stretch of it where the last ended past BusyMs ago.
    private void WorkDone()
    {
        long now = Stopwatch.GetTimestamp();
        if (Stopwatch.GetElapsedTime(Volatile.Read(ref _workDoneAt), now).TotalMilliseconds > BusyMs)
        {
            Volatile.Write(ref _busySince, now);
        }

        Volatile.Write(ref _workDoneAt, now);
    }

    /// <summary>
    /// The warm-up a measurement takes before its timings: null where the device is at its clocks (its work ended within
    /// BusyMs, <paramref name="sinceWorkMs"/> ago, after a stretch of <paramref name="busyForMs"/> with no pause past
    /// BusyMs of at least TuneTiming.WarmMinMs: a device that only just woke is not), each candidate then run once (its
    /// first run after a pipeline's build loads it); else the least device time TuneTiming.Warm settles the clocks over
    /// (WarmMinMs, then until two windows agree). Settled again each time, a measurement right after another waited for
    /// the windows past the BusyWarmMs it was given, its passes one run a submission. <paramref name="settleAlways"/>
    /// (IDRAK_VULKAN_HIDE's tune.settle): WarmMinMs always. <paramref name="settleEach"/> (settle.each): as before, one within
    /// BusyMs of the last measurement's end (<paramref name="sinceMeasuredMs"/>) over BusyWarmMs, else WarmMinMs.
    /// </summary>
    internal static float? SettleFor(double sinceWorkMs, double busyForMs, double sinceMeasuredMs, bool settleAlways, bool settleEach) =>
        settleAlways ? TuneTiming.WarmMinMs
        : settleEach ? (sinceMeasuredMs < BusyMs ? BusyWarmMs : TuneTiming.WarmMinMs)
        : sinceWorkMs < BusyMs && busyForMs >= TuneTiming.WarmMinMs ? null : TuneTiming.WarmMinMs;

    // The warm-up this measurement takes (SettleFor, from the device's work so far).
    private float? MeasurementWarm()
    {
        long now = Stopwatch.GetTimestamp(), done = Volatile.Read(ref _workDoneAt);
        return SettleFor(Stopwatch.GetElapsedTime(done, now).TotalMilliseconds, Stopwatch.GetElapsedTime(Volatile.Read(ref _busySince), done).TotalMilliseconds,
            Stopwatch.GetElapsedTime(Volatile.Read(ref _measuredAt), now).TotalMilliseconds, VulkanHide.Process.SettleAlways, VulkanHide.Process.SettleEach);
    }

    /// <summary>Print every measurement (candidates, median time ratios to the formula's choice, the choice) to stderr (IDRAK_TUNE_LOG=1).</summary>
    internal static bool LogTuning = Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true";

    /// <summary>
    /// Refuse a measurement made while the device was busy and measure it again (IDRAK_TUNE_BUSY=1; off by default), as
    /// CUDA does: a read of twice the L2 timed as each measurement starts and ends against its idle time; past three times its
    /// idle spread (at least 3 %) the choice is used in this process only and measured again, at most
    /// <see cref="TuneTiming.BusyAttempts"/> times; at the start the device is kept reading until it is back within it, at
    /// most 2 s (the clocks settle).
    /// </summary>
    internal static bool BusyCheck = Environment.GetEnvironmentVariable("IDRAK_TUNE_BUSY") is "1" or "true";

    // The fastest of `candidates` for `key`, measured now (callers look up known choices first, and measure again when a
    // stored one no longer fits); the formula's choice (at `formula` among the candidates as their maker placed it; −1
    // where it is none of them: the first) while it cannot be measured. `run(candidate)` runs the
    // operation with that choice writing only scratch storage. `replay`: a decoding-sized choice, timed as a step runs it
    // (recorded and replayed over its weights rotated past the L2); else timed cold (each run after a read of twice the
    // L2), as a prompt's pass runs its products one after another, or warm where no L2 is measured. `inPass`: a tie of a
    // cold timing is re-timed inside the real pass (VulkanBackend.Retime.cs), where the caller asks the choice once a use
    // (a product's lane at its dispatch); elsewhere head to head where it is timed. `stepSized`: a decoding step's product
    // (at most DecodeRows rows, such as a prompt's last position's head), whose tie is never re-timed over whole prompt
    // passes, where its share of a pass is lost in the pass's own spread.
    private int Tune(VulkanTuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, VulkanReplay? replay = null, bool inPass = false,
        VulkanParts? parts = null, bool stepSized = false)
    {
        int fallback = candidates.IsEmpty ? 0 : candidates[Math.Max(formula, 0)];
        if (candidates.Length <= 1)
        {
            return candidates.Length == 1 ? candidates[0] : fallback;
        }

        if (!CanTune || !TunesOp(key.Op))
        {
            return fallback;
        }

        if (CollectingHere)
        {
            throw CollectionStopped.Instance;                              // a collected run reached a measurement: what it asked so far is kept
        }

        long began = TuningBegan();
        int[]? pooled = TuningDepth == 1 && ComputeResources.TuningGivesBack ? PoolCounts() : null;   // an outermost measurement
        try
        {
            return TuneTimed(key, candidates, formula, run, replay, inPass, parts, stepSized);
        }
        finally
        {
            TuningMeasured(key.Op.ToString(), candidates.Length, began);
            if (TuningDepth == 0)
            {
                ReleaseMeasuredParts();                                    // the partial sums its candidates shared
            }

            if (pooled is not null)
            {
                GiveBackMeasured(pooled, key.Op.ToString());
            }
        }
    }

    // CUDA's tuner winner on the device's timestamps: a first run of each candidate outside the timing (its pipelines built,
    // the choices it needs settled, its dispatches counted for the log), the clocks settled (TuneTiming.Warm), then the
    // candidates timed in pairs with the formula's choice (TuneTiming.Choose: 24 cold rounds, 12 replayed), every candidate
    // within 3 % of the fastest a tie whatever its dispatches, the tied lanes re-timed head to head where they are timed (a
    // replayed choice's in its replay), a cold one's again inside the real pass (PassRetimes). Where the rounds of all would
    // outlast ComputeResources.TuningBudget (a slow device, a large shape, many candidates), one warm run each leaves out
    // only the clearly slower ones (TuneTiming.Survivors, PruneMargin); the rest are measured in full all the same.
    //
    // A submission of a measurement holds one candidate's run at most: the work recorded before goes to the device first,
    // and each candidate's first runs go alone in their submission (as every timed run does). Where the operation runs a
    // part of its work (`parts`: the float32 product and a stored product's prompt lanes on their first rows, a row
    // kernel on each row's first columns, a mixture's experts on each expert's first rows), the candidates far slower than
    // the formula's are left out on parts before any whole run of theirs (Screened; IDRAK_VULKAN_HIDE=tune.parts runs
    // every one whole, as before), so no submission holds the device much longer than the formula's choice's own run
    // (which the operation runs whole wherever nothing is measured): no candidate runs past the driver's time limit where
    // the formula does not, on any device, whatever the rows' count or length.
    private int TuneTimed(VulkanTuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, VulkanReplay? replay, bool inPass, VulkanParts? parts,
        bool stepSized = false)
    {
        Interlocked.Increment(ref _measurements);
        var all = candidates.ToArray();
        var outer = t_firstRunsOf;
        try
        {
            lock (_gate)
            {
                Submit();                                                  // the step's work before the measurement, on its own
            }

            if (!BuildsInFirstRuns)
            {
                PrebuildCandidates(key, all, formula, run, parts);
            }

            var phase = LogTuning ? Stopwatch.StartNew() : null;               // the measurement's phases, for the log
            int wholeFormula = formula;                                        // the formula's position among `whole`
            var whole = parts is { Whole: > 1 } && !VulkanHide.Process.WholeRunsOnly ? Screened(key, all, formula, run, parts, out wholeFormula) : all;

            // The first runs before the timing state (CanTune holds in them, as in the real step): a choice a candidate needs
            // is measured there in its own mode, as wherever its key is first asked (a few rows' product replayed over its
            // weights rotated past the L2, a prompt's cold, its ties re-timed head to head or in the pass), so the candidates
            // are timed with the choices the step will run, not the formulas. A first run that measured choices of its own
            // runs again for its dispatches (its count would hold theirs). The timing alone is inside t_timing.
            t_firstRunsOf = key;
            KernelUnavailableException? refused = null;
            var list = new List<int>(all.Length);
            var launches = new List<int>(all.Length);
            int formulaAt = -1;                                                // the formula's choice's place in `list` (−1: not a candidate, or refused)
            for (int at = 0; at < whole.Length; at++)
            {
                int candidate = whole[at];
                long measured = Measurements, dispatched = Dispatches;
                try
                {
                    run(candidate);
                    if (Measurements != measured)
                    {
                        dispatched = Dispatches;
                        run(candidate);
                    }
                }
                catch (KernelUnavailableException e)
                {
                    refused = e;                                           // left out (VulkanBackend.Refusals.cs)
                    continue;
                }

                lock (_gate)
                {
                    Submit();                                              // a candidate's first runs alone in their submission
                }

                if (at == wholeFormula)
                {
                    formulaAt = list.Count;
                }

                list.Add(candidate);
                launches.Add((int)(Dispatches - dispatched));
            }

            t_firstRunsOf = outer;
            t_timing = true;
            double firstMs = phase?.Elapsed.TotalMilliseconds ?? 0;
            phase?.Restart();
            if (list.Count == 0)
            {
                throw refused!;                                            // every candidate refused: the caller's fallback
            }

            if (list.Count == 1)
            {
                return Keep(key, list[0], all);
            }

            // One warm run each. Where every candidate's full rounds would outlast ComputeResources.TuningBudget, a second run
            // each (the lesser kept: a run's noise only adds time), and the clearly slower ones (past PruneMargin times the
            // quickest) are left out, the quickest of them kept while the rounds still fit (TuneTiming.Survivors); every other
            // candidate is measured in full below, as the real step runs it, its ties re-timed: the budget never decides.
            // Before a replay the clearly slower ones are left out whatever the budget (IDRAK_VULKAN_HIDE=tune.screen: only
            // past it, as before): a replay times each candidate over every copy of its rotated weights, so a candidate many
            // times slower than the quickest held each of its timings, and every pair with it as the reference, that many
            // times longer, while it could neither win nor tie (VK3L: in Vulkan fills a replayed measurement's winner and every
            // candidate within the tie margin of it took well under PruneMargin of the quickest's warm run; CUDA's single
            // launched run does not rank its replays so, and CUDA measures every candidate).
            bool screenAll = replay is not null && !VulkanHide.Process.ScreenOverBudgetOnly;
            var once = list.Select(c => TimeRuns(c, 1, run)).ToArray();
            double budget = ComputeResources.TuningBudget.TotalMilliseconds;
            if (screenAll || 2 * TuneTiming.Rounds * once.Sum() > budget)
            {
                for (int i = 0; i < once.Length; i++)
                {
                    once[i] = Math.Min(once[i], TimeRuns(list[i], 1, run));
                }
            }

            var kept = new int[once.Length];
            int survivors = TuneTiming.Survivors(once, 2 * TuneTiming.Rounds, screenAll ? 0 : budget, PruneMargin, kept);
            LogScreened(key, [.. list], once, kept.AsSpan(0, survivors), screenAll);
            string phases = phase is null ? "" : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"; first runs {firstMs:F0} ms, warm runs {phase.Elapsed.TotalMilliseconds:F0} ms");
            // The survivors in the candidates' order, and whether the formula's choice is among them (the pairs' reference in
            // TuneTiming.Choose where it is, else the first survivor: the log says which).
            var timed = new int[survivors];
            var counts = new int[survivors];
            int timedFormula = -1;                                             // its position among the survivors (−1: left out)
            for (int i = 0; i < survivors; i++)
            {
                (timed[i], counts[i]) = (list[kept[i]], launches[kept[i]]);
                timedFormula = kept[i] == formulaAt ? i : timedFormula;
            }

            if (survivors == 1)
            {
                return Keep(key, timed[0], all);
            }

            int fallback = all[Math.Max(formula, 0)], chosen = fallback;
            TuneTiming.Retried(attempt =>
            {
                CalibrateBefore();
                chosen = (replay is not null ? MeasureReplayed(key, timed, counts, timedFormula, fallback, replay, phases) : null)
                         ?? MeasureCold(key, timed, counts, timedFormula, fallback, run, inPass, phases, stepSized);
                return !_refusedNow;
            }, BusyCheck ? TuneTiming.BusyAttempts : 1);
            return chosen;
        }
        finally
        {
            t_timing = false;
            t_firstRunsOf = outer;
        }
    }

    // Before an untuned key's measurement (TuneTimed), the pipelines its candidates'
    // first runs will build, built side by side on the thread pool, outside the dispatch gate (PipelineOf), instead of one
    // after another inside those runs (VK3L: a first fill's builds took over half its run, most of it inside the tuner's
    // measurements). Each candidate's first run, as the measurement will make it first, runs collecting the kernels its
    // dispatches ask for and recording nothing: where parts screen the candidates (Screened), the formula's whole run and
    // every other candidate's first part; else its whole run. Only those kernels are built, so the measurement builds the
    // pipelines it built before, the same choices following: a run's dispatches follow from its operands and the choices
    // known, so its collected run asks for what its first run will, up to a point the two could part, where its collection
    // stops (what it asked before is built, the rest as it runs): a measurement of a choice of its own (Tune), or a read of
    // the device's memory by the host (DownloadRange: the collected run wrote nothing there). One that fails keeps what it
    // asked (its first run fails as before). A kernel refused stays refused, its first run saying so; one or no kernel to build is
    // left to its run. Not where this thread holds the gate (the builds publish under it) or another thread collects.
    private void PrebuildCandidates(VulkanTuneKey key, int[] all, int formula, Action<int> run, VulkanParts? parts)
    {
        if (_gate.IsHeldByCurrentThread || Interlocked.CompareExchange(ref _collectingThread, Environment.CurrentManagedThreadId, 0) != 0)
        {
            return;
        }

        var kernels = new List<VulkanKernel>();
        try
        {
            bool screened = parts is { Whole: > 1 } && !VulkanHide.Process.WholeRunsOnly && formula >= 0 && parts.Fits(all[formula], parts.Whole);
            _collected = kernels;
            for (int at = 0; at < all.Length; at++)
            {
                int candidate = all[at], part = screened && at != formula ? FirstPart(parts!, candidate) : 0;
                try
                {
                    if (part > 0)
                    {
                        parts!.Run(candidate, part);
                    }
                    else
                    {
                        run(candidate);
                    }
                }
                catch (CollectionStopped)
                {
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    // its first run fails there as well: what it asked before is built
                }
            }
        }
        finally
        {
            _collected = null;
            Volatile.Write(ref _collectingThread, 0);
        }

        lock (_gate)
        {
            Submit();                                                      // what the runs recorded besides (scratch zeroed) before the first runs
        }

        var missing = kernels.Where(k => Built(k) is null && RefusalOf(k) is null).ToArray();
        if (missing.Length < 2)
        {
            return;
        }

        string asked = $"TuneTimed {key.Op}: built side by side before its candidates' first runs";
        Parallel.ForEach(missing, kernel =>
        {
            try
            {
                using var quiet = DeviceException.Handled();
                _ = PipelineOf(kernel, asked);
                Interlocked.Increment(ref _prebuilt);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                // refused (kept: its first run says so) or not buildable here (its first run says so)
            }
        });
    }

    // The first part of the rows Screened runs `candidate` on (the least it takes, doubling from one), or 0 where none
    // below the whole: its first run is whole.
    private static int FirstPart(VulkanParts parts, int candidate)
    {
        for (int size = 1; size < parts.Whole; size = (int)Math.Min(parts.Whole, 2L * size))
        {
            if (parts.Fits(candidate, size))
            {
                return size;
            }
        }

        return 0;
    }

    // The candidates a measurement runs whole (TuneTimed): every one whose parts (VulkanParts: of the rows, of each row's
    // columns, of each expert's rows) stay within PruneMargin times the formula's choice's whole run. The formula's whole
    // run is timed first, alone (the lesser of two: a run's noise only adds time); then each other candidate runs on a
    // first part, alone in its submission, the part growing from one to as many as its pace so far would run within that
    // bound (at least twice the last part), until the next part would be the whole. A part past the bound (the lesser of two runs) leaves the candidate out: its whole run takes
    // longer still, so it can neither win nor tie, and it would hold the device longest. No part runs much past the bound
    // (twice a part within it, at most), on any device. Where the formula is not a candidate (`formula`, its position in
    // `all`, −1), is refused, or does not take the whole, every candidate is kept; `keptFormula`: its position among those
    // kept. The timed runs are inside t_timing (choices the parts need use what is known).
    private int[] Screened(VulkanTuneKey key, int[] all, int formula, Action<int> run, VulkanParts parts, out int keptFormula)
    {
        keptFormula = formula;
        if (formula < 0 || !parts.Fits(all[formula], parts.Whole))
        {
            return all;
        }

        int fallback = all[formula];

        bool timing = t_timing;
        t_timing = true;
        try
        {
            double whole;
            try
            {
                whole = Math.Min(TimeRuns(fallback, 1, run), TimeRuns(fallback, 1, run));
            }
            catch (KernelUnavailableException)
            {
                return all;                                                // the first runs say so
            }

            double bound = PruneMargin * whole;
            var kept = new List<int>(all.Length);
            var left = LogTuning ? new List<string>() : null;
            for (int at = 0; at < all.Length; at++)
            {
                int candidate = all[at];
                bool slower = false;
                try
                {
                    for (int size = 1; at != formula && size < parts.Whole;)
                    {
                        if (!parts.Fits(candidate, size))
                        {
                            size = (int)Math.Min(parts.Whole, 2L * size);
                            continue;
                        }

                        int part = size;
                        double time = TimeRuns(candidate, 1, c => parts.Run(c, part));
                        if (time > bound)
                        {
                            time = Math.Min(time, TimeRuns(candidate, 1, c => parts.Run(c, part)));
                        }

                        if (time > bound)
                        {
                            slower = true;
                            left?.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{candidate} ({part} {parts.Of}: {time / Math.Max(whole, 1e-9):F3})"));
                            break;
                        }

                        size = (int)Math.Min(parts.Whole, part * Math.Max(2.0, Math.Floor(bound / Math.Max(time, 1e-9))));
                    }
                }
                catch (KernelUnavailableException)
                {
                    // refused on a part: its first runs say whether it runs whole
                }

                if (!slower)
                {
                    keptFormula = at == formula ? kept.Count : keptFormula;
                    kept.Add(candidate);
                }
            }

            if (left is { Count: > 0 })
            {
                Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (parts of its {parts.Whole} {parts.Of}, each alone, time / formula {fallback}'s whole run): left out past {PruneMargin}: ")
                    + string.Join(", ", left));
            }

            return [.. kept];
        }
        finally
        {
            t_timing = timing;
        }
    }

    // Times `list` cold (each run alone after a read of twice the L2; warm where no L2 is measured or there is no room for
    // the read) and keeps the choice; a tie of a cold timing is re-timed inside the real pass. `formula`: the formula's
    // choice `fallback`'s position in `list`, −1 where it is not there (TuneTimed). `phases`: the measurement's phases so far
    // for the log (empty without IDRAK_TUNE_LOG), its settling and timing added.
    private int MeasureCold(VulkanTuneKey key, int[] list, int[] launches, int formula, int fallback, Action<int> run, bool pass, string phases = "", bool stepSized = false)
    {
        var phase = LogTuning ? Stopwatch.StartNew() : null;
        Storage? flush = null;
        try
        {
            long l2 = L2Bytes;
            if (FlushFits(l2))
            {
                try
                {
                    flush = Allocate((int)(2 * l2 / sizeof(float)), zeroed: true);
                }
                catch (Exception e) when (e is OutOfMemoryException or ResourceLimitExceededException)
                {
                    flush = null;                                          // warm timings
                }
            }

            var once = list.Select(c => TimeRuns(c, 1, run, flush)).ToArray();
            var repeats = once.Select(ms => Math.Clamp((int)Math.Ceiling(0.2 / Math.Max(ms, 1e-3)), 1, flush is null ? 16 : 4)).ToArray();
            float warmedMs;
            if (MeasurementWarm() is not { } warmMs)
            {
                warmedMs = (float)list.Sum(c => TimeRuns(c, 1, run, flush));     // at its clocks: each candidate once
            }
            else if (VulkanHide.Process.SettleEach)
            {
                warmedMs = TuneTiming.Warm(() =>
                {
                    double pass = 0;
                    foreach (int c in list)
                    {
                        pass += TimeRuns(c, 1, run, flush);
                    }

                    return (float)pass;
                }, minMs: warmMs);
            }
            else
            {
                // The clocks settled by each candidate's runs back to back in one submission (no read of the L2 between
                // them), about one of the warm-up's windows a pass: one run a submission, the device ran a fraction of the
                // time the host waited on it.
                var warmRuns = once.Select(ms => Math.Clamp((int)Math.Ceiling(TuneTiming.WarmWindowMs / list.Length / Math.Max(ms, 1e-3)), 1, ReplayMaxRuns)).ToArray();
                warmedMs = TuneTiming.Warm(() =>
                {
                    double pass = 0;
                    for (int i = 0; i < list.Length; i++)
                    {
                        pass += TimeRuns(list[i], warmRuns[i], run);
                    }

                    return (float)pass;
                }, minMs: warmMs);
            }

            double settledMs = phase?.Elapsed.TotalMilliseconds ?? 0;
            phase?.Restart();
            bool inPass = pass && flush is not null;
            var tied = new List<int>();
            var medians = LogTuning ? new float[list.Length] : null;
            var runMs = new float[list.Length];                            // each candidate's latest run time: the share test's
            var rounds = TuneRounds.Settings();
            int chosen = list[TuneTiming.Choose(list, formula, i => runMs[i] = (float)(TimeRuns(list[i], repeats[i], run, flush) / repeats[i]), medians: medians,
                tied: tied, stop: rounds)];
            return KeepMeasured(key, list, launches, formula, fallback, chosen, medians, tied, inPass, (flush is not null ? "cold L2" : "warm")
                + Phases(phases, settledMs, warmedMs, phase, rounds), runMs: runMs[Array.IndexOf(list, chosen)], stepSized: stepSized);
        }
        finally
        {
            flush?.Release();
            Volatile.Write(ref _measuredAt, Stopwatch.GetTimestamp());
        }
    }

    // Times `list` as a step runs it: each candidate's runs over the rotated operands' copies recorded into a graph (enough
    // to take about ReplayMs, at least one on each copy) and replayed whole between two timestamps; a tie re-timed head to
    // head in these replays. Null where the device records no graphs, has no timestamps or no room for the copies.
    // `formula`: the formula's choice `fallback`'s position in `list`, −1 where it is not there (TuneTimed). `phases`: as
    // MeasureCold's.
    private int? MeasureReplayed(VulkanTuneKey key, int[] list, int[] launches, int formula, int fallback, VulkanReplay replay, string phases = "")
    {
        var phase = LogTuning ? Stopwatch.StartNew() : null;
        if (!GraphsOn || !DeviceTimestamps || RotationCopies(replay.Rotated) is not { } copies)   // (whatever form the steps take)
        {
            return null;
        }

        var graphs = (IGraphCaptureBackend)this;
        var recorded = new (IntPtr Executable, IntPtr Graph, List<Storage> Owned, int Runs)[list.Length];
        try
        {
            for (int c = 0; c < list.Length; c++)
            {
                int candidate = list[c];
                double once = TimeRuns(candidate, 1, k => replay.Run(k, copies[0]));
                int runs = (int)Math.Clamp(Math.Ceiling(ReplayMs / Math.Max(once, 1e-4)), 1, ReplayMaxRuns);
                runs = Math.Min(ReplayMaxRuns, (runs + copies.Length - 1) / copies.Length * copies.Length);
                _measureRecording = true;                                  // the measurement's recording, not the step's
                try
                {
                    graphs.BeginCapture();
                }
                finally
                {
                    _measureRecording = false;
                }

                try
                {
                    for (int r = 0; r < runs; r++)
                    {
                        replay.Run(candidate, copies[r % copies.Length]);
                    }
                }
                catch
                {
                    graphs.AbortCapture().ForEach(s => s.Release());
                    throw;
                }

                var (executable, graph, owned) = graphs.EndCapture();
                recorded[c] = (executable, graph, owned, runs);
            }

            float Time(int c)
            {
                WriteTimestamp(TimerStart, serial: true);
                graphs.ReplayGraph(recorded[c].Executable);
                WriteTimestamp(TimerEnd, serial: false);
                lock (_gate)
                {
                    SubmitAndWait();
                }

                return (float)(Elapsed(TimerStart, TimerEnd) / recorded[c].Runs);
            }

            float Pass()
            {
                float pass = 0;
                for (int c = 0; c < list.Length; c++)
                {
                    pass += Time(c) * recorded[c].Runs;
                }

                return pass;
            }

            float warmedMs = MeasurementWarm() is { } warmMs ? TuneTiming.Warm(Pass, minMs: warmMs) : Pass();   // at its clocks: each graph once

            double settledMs = phase?.Elapsed.TotalMilliseconds ?? 0;      // the graphs recorded and the clocks settled
            phase?.Restart();
            var tied = new List<int>();
            bool widens = !VulkanHide.Process.ReplayTiesAlone && ComputeResources.StepTieBand > 0;
            var medians = LogTuning || widens ? new float[list.Length] : null;
            var rounds = TuneRounds.Settings();
            int chosen = list[TuneTiming.Choose(list, formula, Time, rounds: ReplayRounds, medians: medians, tied: tied, stop: rounds)];
            if (widens)
            {
                // The decoding step decides among every lane within the step's band of the replay's winner, not the head
                // to head's alone: a product replayed on its own ranks its lanes other than the step runs them.
                int before = tied.Count;
                TuneTiming.WidenForStep(tied, Array.IndexOf(list, chosen), medians, ComputeResources.StepTieBand);
                if (LogTuning && tied.Count > Math.Max(before, 1))
                {
                    Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (the decoding step's tie widened: within {100 * ComputeResources.StepTieBand:0.#} % of the replay's winner {chosen}, ")
                        + string.Join(" ", tied.Skip(Math.Max(before, 1)).Select(i => list[i])) + " join the lanes the step re-times)");
                }
            }

            return KeepMeasured(key, list, launches, formula, fallback, chosen, medians, tied, false,
                $"replayed: {recorded[0].Runs} runs a graph, {copies.Length} cop{(copies.Length == 1 ? "y" : "ies")} of {replay.Rotated.Length} operand{(replay.Rotated.Length == 1 ? "" : "s")}"
                + Phases(phases, settledMs, warmedMs, phase, rounds), step: true);
        }
        finally
        {
            foreach (var r in recorded)
            {
                if (r.Executable != IntPtr.Zero)
                {
                    graphs.DestroyGraph(r.Executable, r.Graph);
                    r.Owned.ForEach(s => s.Release());
                }
            }

            for (int c = 1; c < copies.Length; c++)
            {
                foreach (var copy in copies[c])
                {
                    copy.Release();
                }
            }

            Volatile.Write(ref _measuredAt, Stopwatch.GetTimestamp());
        }
    }

    // The rotated operands and their copies ([copy][operand], copy 0 the operands themselves), as many sets as pass twice
    // the L2 with the operands (at most ReplayMaxCopies; one where they pass it alone or no L2 is measured): each copy the
    // operand's words as stored (a typed operand keeps its type), nothing widened. Null where there is no room for them.
    private Storage[][]? RotationCopies(Storage[] operands)
    {
        long words = 0;
        foreach (var o in operands)
        {
            words += o.Length;
        }

        long twice = 2 * L2Bytes / sizeof(float);
        int count = operands.Length == 0 || words == 0 ? 1 : (int)Math.Clamp((twice + words - 1) / words, 1, ReplayMaxCopies);
        var copies = new Storage[count][];
        copies[0] = operands;
        try
        {
            for (int c = 1; c < count; c++)
            {
                copies[c] = new Storage[operands.Length];
                for (int i = 0; i < operands.Length; i++)
                {
                    var o = operands[i];
                    var copy = Allocate(o.Length, zeroed: false);
                    copies[c][i] = copy;
                    lock (_gate)
                    {
                        RecordCopy(BlockOf(o), 0, BlockOf(copy), 0, (long)o.Length * sizeof(float));
                    }

                    if (o.Typed)
                    {
                        copy.SetType(o.Type, o.ElementCount);
                    }
                }
            }

            return copies;
        }
        catch (Exception e) when (e is OutOfMemoryException or ResourceLimitExceededException)
        {
            for (int c = 1; c < count; c++)
            {
                foreach (var copy in copies[c] ?? [])
                {
                    copy?.Release();
                }
            }

            return null;
        }
    }

    // A measurement's phases for its log line (IDRAK_TUNE_LOG): those before (`before`: its first runs and warm runs), the
    // settling (and a replay's recording) and the timed rounds with their ties re-timed head to head, with each phase's
    // rounds (`rounds`: TuneRounds.Said); empty without the log.
    private static string Phases(string before, double settledMs, float warmedMs, Stopwatch? timed, TuneRounds? rounds = null) => timed is null ? ""
        : before + string.Create(System.Globalization.CultureInfo.InvariantCulture, $", settled {settledMs:F0} ms ({warmedMs:F0} ms of device time), timed {timed.Elapsed.TotalMilliseconds:F0} ms")
          + (rounds is { Said.Length: > 0 } ? " (" + rounds.Said + ")" : "");

    // Logs (IDRAK_TUNE_LOG) the one run each candidate took before its measurement, as a share of the quickest's, and those
    // the budget left out of the full rounds (TuneTiming.Survivors: past PruneMargin of the quickest); `always`: before a
    // replay, where the clearly slower ones are left out whatever the budget.
    private static void LogScreened(VulkanTuneKey key, int[] list, double[] once, ReadOnlySpan<int> kept, bool always)
    {
        if (!LogTuning)
        {
            return;
        }

        double quickest = once.Min();
        var left = new List<int>();
        for (int i = 0, k = 0; i < list.Length; i++)
        {
            if (k < kept.Length && kept[k] == i)
            {
                k++;
            }
            else
            {
                left.Add(list[i]);
            }
        }

        Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (a warm run each, the lesser of two {(always ? "before a replay" : "past the budget")}, time / the quickest's): ")
            + string.Join(", ", list.Select((c, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{c}={once[i] / Math.Max(quickest, 1e-9):F3}")))
            + (left.Count == 0 ? "; all measured in full" : $"; past {PruneMargin.ToString(System.Globalization.CultureInfo.InvariantCulture)} of the quickest{(always ? "" : " and over the budget")}, left out: {string.Join(" ", left)}"));
    }

    // Keeps a measured choice and logs it (IDRAK_TUNE_LOG). `tied`: the tie set's indices in `list`, re-timed head to head
    // already (TuneTiming.Choose: `chosen` its winner, first); where `inPass`, re-timed again inside the real pass (the record
    // holds the set's code until the pass decides; `chosen` runs and is stored until then, and stands where the pass
    // cannot). A measurement made while the device was busy (IDRAK_TUNE_BUSY) is used in this process only and measured
    // again. `formula`: the formula's choice `fallback`'s position in `list` (−1: not there), the pairs' reference (else the
    // first is), carried from where `list` was made (TuneTimed), for the log.
    // `runMs`: the winner's run time from the measurement (NaN: not known), which a whole-pass set's share test reads;
    // `stepSized`: a decoding step's product, its tie in a prompt's pass re-timed by segments, never over whole passes.
    private int KeepMeasured(VulkanTuneKey key, int[] list, int[] launches, int formula, int fallback, int chosen, float[]? medians, List<int> tied,
        bool inPass, string how, bool step = false, float runMs = float.NaN, bool stepSized = false)
    {
        string? busy = CalibrateAfter();
        _refusedNow = busy is not null;
        _passMeasured |= _passOpen;                                        // a measurement inside a prompt's pass: not timed
        int kept = chosen;
        bool retimed = false, wholePasses = false;
        if (busy is not null)
        {
            lock (_tuned)
            {
                LendLocked(key, chosen);
            }
        }
        else if (step && tied.Count > 1 && OpenStep(key, [.. tied.Select(i => list[i])]) is int stepCode)
        {
            lock (_tuned)
            {
                _tuned[key] = stepCode;                                    // the real decoding step decides (StepRetimes)
            }

            SaveTuning(key, chosen);
            SaveOpenTie(key, new OpenTie([.. tied.Select(i => list[i])], OpenTieKind.Step, float.NaN, 0));
            retimed = true;
        }
        else if (inPass && tied.Count > 1 && ((stepSized ? null : OpenPass(key, [.. tied.Select(i => list[i])], runMs)) ?? OpenRetime(key, [.. tied.Select(i => list[i])])) is int code)
        {
            wholePasses = StepRetimes.IsPassCode(code, out _);              // over whole prompt passes where they are marked
            lock (_tuned)
            {
                _tuned[key] = code;
            }

            SaveTuning(key, chosen);
            SaveOpenTie(key, new OpenTie([.. tied.Select(i => list[i])], wholePasses ? OpenTieKind.Passes : OpenTieKind.Segments, wholePasses ? runMs : float.NaN, 0));
            retimed = true;
        }
        else
        {
            kept = Keep(key, chosen, list);
        }

        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({how}): ") +
                (medians is null ? "" : string.Join(", ", list.Select((c, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{c}={medians[i]:F3}")))
                    + (formula >= 0 ? $" (time / formula {fallback}'s)" : $" (time / {list[0]}'s; the formula's {fallback} left out)")) +
                ", launches " + string.Join(" ", launches) +
                (tied.Count > 1 ? $", tie {string.Join(" ", tied.Select(i => list[i]))} re-timed head to head{(retimed ? step ? ", then in the decoding step" : wholePasses ? ", then over whole prompt passes" : ", then in the pass" : inPass ? " (no place to re-time it in the pass)" : "")}" : "") +
                (busy is null ? "" : $"; busy: {busy}, attempt again") + $" -> {kept}" +
                (t_firstRunsOf is { } outer ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $" (inside the first runs of {outer.Op} {outer.Variant} {outer.A} {outer.B} {outer.C} {outer.D} {outer.E} {outer.F})") : ""));
        }

        return kept;
    }

    // ------------------------------------------------------------------ busy device (IDRAK_TUNE_BUSY)

    private readonly KeptScratch _calibration = new();
    private float _calibrationIdle = float.NaN, _calibrationLimit, _calibrationStart = float.NaN;
    private bool _refusedNow;

    private void CalibrateBefore()
    {
        if (!BusyCheck)
        {
            return;
        }

        var waited = Stopwatch.StartNew();
        float start = CalibrationTime();
        while (TuneTiming.Busy(start, start, _calibrationIdle, _calibrationLimit) && waited.Elapsed.TotalMilliseconds < 2000)
        {
            start = CalibrationTime();
        }

        _calibrationStart = start;
    }

    // The reason the device was busy during the measurement now kept, or null (always null without IDRAK_TUNE_BUSY).
    private string? CalibrateAfter()
    {
        if (!BusyCheck)
        {
            return null;
        }

        float end = CalibrationTime(), start = float.IsNaN(_calibrationStart) ? end : _calibrationStart;
        _calibrationStart = float.NaN;
        return TuneTiming.Busy(start, end, _calibrationIdle, _calibrationLimit)
            ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"calibration {start:F1} us at the start, {end:F1} at the end against {_calibrationIdle:F1} idle (past +{100 * _calibrationLimit:F1} %)")
            : null;
    }

    // A read of twice the L2 timed (us; the median of 3), the idle time and limit measured at the first call (the median
    // and spread of 9 after the warm-up); NaN where no L2 is measured.
    private float CalibrationTime()
    {
        long l2 = L2Bytes;
        if (!FlushFits(l2))
        {
            return float.NaN;
        }

        var block = _calibration.Get(this, (int)(2 * l2 / sizeof(float)));
        float Once() => 1000f * (float)TimeRuns(0, 1, _ => ReadThrough(block));
        if (float.IsNaN(_calibrationIdle))
        {
            TuneTiming.Warm(() => Once() / 1000f);
            var idle = new float[9];
            for (int i = 0; i < idle.Length; i++)
            {
                idle[i] = Once();
            }

            Array.Sort(idle);
            _calibrationIdle = idle[4];
            _calibrationLimit = Math.Max(3f * (idle[^1] - idle[0]) / idle[4], 0.03f);
        }

        var times = new float[3];
        for (int i = 0; i < times.Length; i++)
        {
            times[i] = Once();
        }

        Array.Sort(times);
        return times[1];
    }

    // Candidate counts 1, 2, 4, … up to `max`.
    private static int[] PowersOfTwo(int max)
    {
        var values = new List<int>();
        for (int s = 1; s <= Math.Max(1, max); s *= 2)
        {
            values.Add(s);
        }

        return [.. values];
    }

    // The largest of PowersOfTwo(max) (1 when max < 2), without building them: the formulas run on every call.
    private static int LargestPowerOfTwo(int max) => 1 << BitOperations.Log2((uint)Math.Max(1, max));

    // Storages of `lengths` floats for candidates to write (none where a length is 0), released after `body`. Outside a
    // measurement (the scratch is made before Tune begins and released after it ends), the pool goes back afterwards to
    // what it held before the scratch was made (ComputeResources.TuningGivesBack: GiveBackMeasured), so the scratch's
    // blocks go with the measurement's.
    private void WithScratch(ReadOnlySpan<int> lengths, Action<Storage[]> body)
    {
        int[]? pooled = TuningDepth == 0 && ComputeResources.TuningGivesBack ? PoolCounts() : null;
        var scratch = new Storage[lengths.Length];
        try
        {
            for (int i = 0; i < scratch.Length; i++)
            {
                scratch[i] = lengths[i] > 0 ? Allocate(lengths[i], zeroed: true) : null!;
            }

            body(scratch);
        }
        finally
        {
            foreach (var s in scratch)
            {
                s?.Release();
            }

            if (pooled is not null)
            {
                GiveBackMeasured(pooled, "measurement scratch");
            }
        }
    }

    // ------------------------------------------------------------------ the stored choices

    // The prefix of this device's kernel choices in the cache file: apart from the runtime's (which start with the
    // device key), per device and driver, the kernel generators' fingerprint (GeneratorDigest: a build whose kernels
    // changed, committed or not, reads no choice measured with others), kernel width, reductions, the cooperative-matrix
    // shape where the products use one (their candidates join the measurement, so choices stored without them are measured
    // again), the features a lowered backend runs with (IDRAK_VULKAN_HIDE: its choices are its own, never a full device's),
    // the precision gate's shares where they are not an eighth for every form (ProductPrecision.ShareNote: x's digits and
    // the lanes offered, as CUDA's and HIP's identities hold them) and version of the kernels' variants.
    private string KernelTuningPrefix() =>
        $"{KernelTuningBase(TuningKey())}g{GeneratorDigest}/w{Width}/{(Limits.SubgroupReductions ? "subgroups" : "plain")}/{(MatrixShape is { } shape ? $"coop-bf16x3-{shape}/" : "")}"
        + $"{(_features.Lowered is null ? "" : string.Create(CultureInfo.InvariantCulture, $"f{(ulong)_features.Features:x}a{_features.ApiVersion >> 12:x}/"))}"
        + $"{(Idrak.Abstraction.Devices.ProductPrecision.ShareNote is { Length: > 0 } note ? $"{note.TrimStart(';', ' ').Replace(' ', '-').Replace(",", "")}/" : "")}v{TuningVersion}/";

    // What every kernel choice of the device `tuningKey` starts with, whatever build stored it.
    private static string KernelTuningBase(string tuningKey) => $"kernels/{tuningKey}/";

    // The kernel generators (the IL of their methods and of every method they reach in this namespace): the kernels'
    // builders, the SPIR-V they write, the described types' readers and plans.
    private static readonly Lazy<string> s_generatorDigest = new(() => Idrak.Abstraction.Devices.Cpu.CpuCode.Of(
        typeof(VulkanKernels), typeof(KernelBuilder), typeof(SpirvModule), typeof(VulkanReader), typeof(VulkanTypePlan)));

    /// <summary>
    /// The fingerprint of the Vulkan kernel generators (Idrak.Abstraction's CpuCode, 16 hex digits, as CUDA's and HIP's
    /// tuning identities hold theirs): it changes where the generators' code changes and nowhere else (the same in every run
    /// of a build and for a rebuild of the same source). Made once a process, kept in the CPU's choices file for the modules'
    /// builds.
    /// </summary>
    internal static string GeneratorDigest => s_generatorDigest.Value;

    /// <summary>
    /// The generator fingerprints whose kernel choices a device keeps in the shared cache file (IDRAK_VULKAN_TUNING_KEEP,
    /// else <see cref="ComputeResources.TuningBuildsKept"/>, 4 by default; at least 1, the running build's): the newest, by
    /// their latest line.
    /// </summary>
    internal static int KeptBuilds => PositiveSetting("IDRAK_VULKAN_TUNING_KEEP") ?? ComputeResources.TuningBuildsKept;

    // The generator fingerprint a kernel choice's line names after `base` (16 hex digits after a "g"), or "" for a line
    // written before fingerprints were named.
    private static string DigestOfLine(string line, int from) =>
        line.Length > from + 18 && line[from] == 'g' && line[from + 17] == '/' ? line.Substring(from + 1, 16) : "";

    /// <summary>
    /// The fingerprints the kernel choices of device <paramref name="tuningKey"/> in <paramref name="lines"/> were stored
    /// under (DigestOfLine; "" for lines from before fingerprints were named), newest first: by each one's latest line.
    /// </summary>
    internal static List<string> StoredBuilds(IReadOnlyList<string> lines, string tuningKey)
    {
        string prefix = KernelTuningBase(tuningKey);
        var builds = new List<(string Digest, int Latest)>();
        for (int i = 0; i < lines.Count; i++)
        {
            if (!lines[i].StartsWith(prefix, StringComparison.Ordinal))
            {
                continue;
            }

            string digest = DigestOfLine(lines[i], prefix.Length);
            int at = builds.FindIndex(b => b.Digest == digest);
            if (at >= 0)
            {
                builds[at] = (digest, i);
            }
            else
            {
                builds.Add((digest, i));
            }
        }

        builds.Sort((a, b) => b.Latest.CompareTo(a.Latest));
        return [.. builds.Select(b => b.Digest)];
    }

    /// <summary>
    /// <paramref name="lines"/> with the kernel choices of device <paramref name="tuningKey"/> kept for at most
    /// <paramref name="keep"/> builds: <paramref name="current"/>'s and the newest others (StoredBuilds); every other line
    /// (other devices', the runtime's choices) as it is, in its order. <paramref name="dropped"/>: the lines left out.
    /// </summary>
    internal static List<string> PruneBuilds(IReadOnlyList<string> lines, string tuningKey, string current, int keep, out int dropped)
    {
        string prefix = KernelTuningBase(tuningKey);
        var kept = new List<string> { current };
        foreach (string digest in StoredBuilds(lines, tuningKey))
        {
            if (kept.Count >= Math.Max(keep, 1))
            {
                break;
            }

            if (digest != current)
            {
                kept.Add(digest);
            }
        }

        var result = new List<string>(lines.Count);
        dropped = 0;
        foreach (string line in lines)
        {
            if (line.StartsWith(prefix, StringComparison.Ordinal) && !kept.Contains(DigestOfLine(line, prefix.Length)))
            {
                dropped++;
                continue;
            }

            result.Add(line);
        }

        return result;
    }

    // Leaves the kernel choices of this device in the cache file for KeptBuilds builds (this one's and the newest others),
    // where `builds` (StoredBuilds of the file as read) holds more: the file rewritten under its lock (another process's
    // merge waits), every other line kept. Best effort: a busy or read-only file is left as it is.
    private void PruneStoredBuilds(string path, List<string> builds)
    {
        int keep = Math.Max(KeptBuilds, 1), stored = builds.Count + (builds.Contains(GeneratorDigest) ? 0 : 1);
        if (stored <= keep)
        {
            return;
        }

        try
        {
            int dropped;
            using (Idrak.Abstraction.Devices.TuningFiles.Lock(path))
            {
                var lines = PruneBuilds(File.ReadAllLines(path), TuningKey(), GeneratorDigest, keep, out dropped);
                if (dropped == 0)
                {
                    return;
                }

                string temporary = $"{path}.{Environment.ProcessId}.{Environment.CurrentManagedThreadId}.tmp";
                File.WriteAllLines(temporary, lines);
                File.Move(temporary, path, overwrite: true);
            }

            if (LogTuning)
            {
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"idrak tune: {Name}'s kernel choices of {stored - keep} older build(s) left out of {path} ({dropped} lines; the newest {keep} kept, IDRAK_VULKAN_TUNING_KEEP)"));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    // Reads the stored kernel choices ("prefix op variant a b c d e f", tab, value, tab, device name); `keepKnown`: only
    // those not known here (a cluster's rank 0 reading what others stored since). Unreadable files are ignored. Called
    // with _tuned locked.
    private void LoadTuning(bool keepKnown = false)
    {
        try
        {
            if (TuningCacheFile is not { } path || !File.Exists(path))
            {
                return;
            }

            string prefix = KernelTuningPrefix();
            _openTies = keepKnown ? _openTies : [];
            var read = File.ReadAllLines(path);
            if (!keepKnown)
            {
                PruneStoredBuilds(path, StoredBuilds(read, TuningKey()));    // older builds' choices of this device beyond the newest few
            }

            foreach (string line in read)
            {
                string[] fields = line.Split('\t');
                if (fields.Length < 2 || !fields[0].StartsWith(prefix, StringComparison.Ordinal))
                {
                    continue;
                }

                string[] parts = fields[0][prefix.Length..].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (!keepKnown && TryOpenLine(parts, fields[1], out var openKey, out var tie))
                {
                    _openTies!.RemoveAll(entry => entry.Key == openKey);
                    _openTies.Add((openKey, tie));
                    continue;
                }

                if (parts.Length != 8 || !Enum.TryParse(parts[0], out VulkanTuneOp op) || !int.TryParse(fields[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
                {
                    continue;
                }

                var numbers = new int[7];
                bool ok = true;
                for (int i = 0; i < 7; i++)
                {
                    ok &= int.TryParse(parts[i + 1], NumberStyles.Integer, CultureInfo.InvariantCulture, out numbers[i]);
                }

                var key = new VulkanTuneKey(op, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5], numbers[6]);
                if (ok && !(keepKnown && OwnLocked(key, out _)))
                {
                    _tuned[key] = value;
                    _openTies?.RemoveAll(entry => entry.Key == key);          // a later line of its choice closes an open tie
                }
            }

            // A tie left open: its choice out of the record until its first use here re-opens it (TakeOpenLocked).
            if (!keepKnown && _openTies is not null)
            {
                foreach (var (key, tie) in _openTies)
                {
                    if (_tuned.TryGetValue(key, out int winner) && winner == tie.Lanes[0])
                    {
                        _tuned.Remove(key);
                    }
                }

                _openTies.RemoveAll(entry => _tuned.ContainsKey(entry.Key));  // one whose winner another line replaced
                for (int i = 0; i < _openTies.Count; i++)
                {
                    _openTies[i] = (_openTies[i].Key, OpenTies.CarriedOnce(_openTies[i].Tie));   // carried here, until a use asks it
                }

                _carryDue = _openTies.Count > 0;
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Measured again.
        }
    }

    // An open tie's line ("open op variant a b c d e f", tab, OpenTies.Text): its key and tie; false for any other line.
    internal static bool TryOpenLine(string[] parts, string fields, out VulkanTuneKey key, out OpenTie tie)
    {
        (key, tie) = (default, default);
        var tieParts = fields.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != 9 || parts[0] != OpenTies.Word || !Enum.TryParse(parts[1], out VulkanTuneOp op) || !OpenTies.TryParse(tieParts, out tie))
        {
            return false;
        }

        Span<int> n = stackalloc int[7];
        for (int i = 0; i < 7; i++)
        {
            if (!int.TryParse(parts[i + 2], NumberStyles.Integer, CultureInfo.InvariantCulture, out n[i]))
            {
                return false;
            }
        }

        key = new VulkanTuneKey(op, n[0], n[1], n[2], n[3], n[4], n[5], n[6]);
        return true;
    }

    // `key`'s tie an earlier process left open (OpenTies), at its choice's first use here: re-opened as it was re-timed (its
    // set's code in the record, the winner standing; its line written again, its re-openings counted), dropped where
    // OpenTies.Reopenings processes re-opened it without deciding (the winner kept and written, which closes the line), or
    // carried (the winner in the record, the line left as it is) where it cannot be re-timed here. Not now (a recording,
    // a measurement, the device's proof): the winner, the record left as it is for a later use. False where `key` has no
    // open tie. Under the _tuned lock.
    private bool TakeOpenLocked(VulkanTuneKey key, out int value)
    {
        value = 0;
        var ties = _openTies ?? [];
        int at = -1;
        for (int i = 0; i < ties.Count && at < 0; i++)
        {
            at = ties[i].Key == key ? i : -1;
        }

        if (at < 0)
        {
            return false;
        }

        var tie = ties[at].Tie;
        value = tie.Lanes[0];
        if (tie.Reopened >= OpenTies.Reopenings || !OpenTies.Resumes(tie, []) || _leader is not null || !DeviceTimestamps)
        {
            bool dropped = tie.Reopened >= OpenTies.Reopenings;
            ties.RemoveAt(at);
            _tuned[key] = value;
            if (dropped)
            {
                LogResumed(key, OpenTies.ResumedText(tie, reopened: false), value);
                SaveTuning(key, value);                                    // the winner's line closes the open one
            }

            return true;
        }

        // A decoding step's tie is asked while the step is recorded (its recording holds the set's turn, StepUseLocked);
        // the others take their turns outside a recording.
        bool now = tie.Kind == OpenTieKind.Step ? Autotune && !t_timing && !MeasurementsHeld : CanTune;
        if (!now || t_firstRunsOf is not null)
        {
            return true;                                                   // not now: asked again at the next use
        }

        int? code = tie.Kind switch
        {
            OpenTieKind.Step => OpenStepLocked(key, tie.Lanes),
            OpenTieKind.Passes => OpenPass(key, tie.Lanes, tie.RunMs) ?? OpenRetime(key, tie.Lanes),
            _ => OpenRetime(key, tie.Lanes),
        };
        ties.RemoveAt(at);
        _tuned[key] = code ?? value;
        if (code is { } held)
        {
            var again = tie with { Reopened = tie.Reopened + 1, Carried = 0 };
            LogResumed(key, OpenTies.ResumedText(tie, reopened: true), value);
            SaveOpenTie(key, again);                                       // its re-opening counted in the file at once
            value = held;
        }

        return true;
    }

    private static void LogResumed(VulkanTuneKey key, string text, int lane)
    {
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({text}) -> {lane}"));
        }
    }

    // Adds a tie left open to the cache file: a line after its winner's (SaveTuning), which a later line of its choice
    // closes; an older build skips it (no operation is named "open"), reading the winner.
    private void SaveOpenTie(VulkanTuneKey key, OpenTie tie)
    {
        FlushCarried();
        AppendKernelLine(OpenLine(key, tie));
    }

    // Adds one choice to the cache file (a line appended; the runtime's rewrite of its own lines keeps it).
    private void SaveTuning(VulkanTuneKey key, int value)
    {
        FlushCarried();
        AppendKernelLine(ChoiceLine(key, value));
    }

    private string ChoiceLine(VulkanTuneKey key, int value) => string.Create(CultureInfo.InvariantCulture,
        $"{KernelTuningPrefix()}{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}\t{value}\t{_physical.DeviceName}\n");

    private string OpenLine(VulkanTuneKey key, OpenTie tie) => string.Create(CultureInfo.InvariantCulture,
        $"{KernelTuningPrefix()}{OpenTies.Word} {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}\t{OpenTies.Text(tie)}\t{_physical.DeviceName}\n");

    // The ties this process carries unasked (read from the file, no use asked them yet), written once with its first line:
    // each open line again, carried once more, or its winner's line (closing it, the winner back in the record) where that
    // makes OpenTies.Carryings processes in a row.
    private void FlushCarried()
    {
        if (!Volatile.Read(ref _carryDue))
        {
            return;
        }

        var text = new System.Text.StringBuilder();
        lock (_tuned)
        {
            if (!_carryDue || _openTies is not { } ties)
            {
                return;
            }

            _carryDue = false;
            for (int i = ties.Count - 1; i >= 0; i--)
            {
                var (key, tie) = ties[i];
                if (OpenTies.CarriedOut(tie))
                {
                    LogResumed(key, OpenTies.CarriedOutText(tie), tie.Lanes[0]);
                    text.Append(ChoiceLine(key, tie.Lanes[0]));
                    _tuned[key] = tie.Lanes[0];
                    ties.RemoveAt(i);
                }
                else
                {
                    text.Append(OpenLine(key, tie));
                }
            }
        }

        AppendKernelLine(text.ToString());
    }

    // Appends lines to the cache file (best effort: a read-only or busy cache only means measuring again).
    private void AppendKernelLine(string lines)
    {
        try
        {
            if (lines.Length == 0 || TuningCacheFile is not { } path)
            {
                return;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            File.AppendAllText(path, lines);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Kept in memory only: the next process measures again or trusts the winner.
        }
    }
}
