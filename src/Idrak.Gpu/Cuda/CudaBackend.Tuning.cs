// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Choices that depend on the card (how many ways to split k, which of two kernels, which tile) are measured on the card
// in use, not set from one card's benchmarks: the first time a shape needs one, every candidate runs on the real inputs
// and is timed with events, and the fastest is kept. Sizes that follow the data (batches, rows, lengths, an image's
// height and width) are keyed by their size class (TuneSizes), so work whose sizes change every step measures a few
// classes, not nearly every step; a kept choice is used for a shape only when it is one of that shape's candidates. Candidates write either the caller's output (which the chosen
// kernel then writes again) or scratch memory (outputs that are added to). The formula from the device's own counts
// (SMs, tiles) is the default: it is used while measuring is impossible (a graph is being recorded, the profiler runs,
// no device memory for scratch) and with IDRAK_AUTOTUNE=0, and a candidate replaces it only when its median time is
// clearly faster (TuneTiming: after a warm-up until the CUDA device's clocks settle, timed in pairs with the formula's choice),
// so timing noise and a drifting clock do not move the choice; candidates within that margin of the fastest tie, whatever
// their launches, and are re-timed head to head as they run, the faster winning (the owner's tie rule): a decoding step's
// in its replay, the others where they are timed, and a prompt's stored products' again in the real pass
// (CudaBackend.Retime.cs). Stored products are timed as a pass runs them, their
// weights rotated past the L2 (ProductReplay): every layer's weights pass through the cache between two uses of one
// layer, so timings of warm repeats favour other choices; without graphs or room for the copies, cold (each timed run
// after a read of twice the L2 size the device reports). Each
// choice is measured with the kernel that then runs (a fused kernel's choice is its own, keyed by its variant, never the
// plain kernel's of the same shape). Measured choices are kept per CUDA device, driver and library build in the user's cache
// folder (TuningCache; IDRAK_TUNING_CACHE=0 turns that off), so the next start reads them instead of measuring again.
/// <summary>Which choice a measurement is for.</summary>
internal enum TuneOp : byte
{
    FloatTile,
    DecodeSplits,
    DecodeMinChunk,
    AttentionPath,
    Convolution,

    /// <summary>
    /// The described lane's measured choices (CudaBackend.Typed.cs, CudaBackend.Many.cs): a stored weight's product, a
    /// group's and a fused epilogue's lane (variant: the kind and the description's number; then the shape).
    /// </summary>
    ProductRoute,

    /// <summary>
    /// Threads a block of a one-block-a-row kernel whose rows are short (variant: the kernel, 0 norm_rope_heads_f32; then the
    /// row length and the rows' class): the kernels spread a row over any block size, and a head of 64 or 128 values leaves
    /// most of a 256-thread block idle.
    /// </summary>
    RowThreads,

    /// <summary>
    /// A recorded decoding step's replays several at once (CudaBackend.Loop.cs): 0 a launch a step, 1 one launch of the
    /// token loop (variant 0; then the step graph's nodes).
    /// </summary>
    TokenLoop,

    /// <summary>
    /// The kind of HIP's offloaded blocks in system memory (HipBackend.HostMemory.cs): 0 coherent (fine-grained), 1
    /// non-coherent (coarse-grained, the device's caches kept), whichever a kernel reads in place faster (variant 0).
    /// </summary>
    HostMemory,

    /// <summary>
    /// A stored type's in-place reading (Backend.StoredReadRate in place), not a choice: the bytes a second the device's
    /// stored product reads a weight of the type where it lives in system memory, kept as megabytes a second (variant: the
    /// kind of the blocks it was read from, HIP's HostMemory; A the type's key number; B the probe's size class in MiB; C the
    /// rows' size class, 0 for a decoding step's one row).
    /// </summary>
    InPlaceRead,

    /// <summary>
    /// A stored type's reading in device memory at a prompt pass's rows (Backend.StoredReadRate, not in place), not a
    /// choice: the staged lane's reading the placements compare an in-place one with, kept as megabytes a second (A the
    /// type's key number; B the probe's size class in MiB; C the rows' size class).
    /// </summary>
    StoredRead,

    /// <summary>
    /// A linear attention's prompt chunk length (CudaBackend.LinearAttention.cs; variant: 3 for the delta rule, then the
    /// gate's kind; A the heads, B the key dim, C the value dim, D the tokens' class, E the sequences' class, F the key heads
    /// · 1024 + the value heads).
    /// </summary>
    LinearAttention,
}

/// <summary>
/// What a measured choice is for: the operation, its kernel variant and its shape. Numbers only (no strings), so a lookup
/// on the per-token path allocates nothing and hashes a few integers.
/// </summary>
internal readonly record struct TuneKey(TuneOp Op, int Variant, int A, int B, int C, int D = 0, int E = 0, int F = 0);

internal sealed unsafe partial class CudaBackend
{
    /// <summary>Measure card-dependent choices on the device (default); off (IDRAK_AUTOTUNE=0): the formulas only.</summary>
    internal static bool Autotune = !Idrak.Abstraction.Devices.TuningFiles.IsOff(Environment.GetEnvironmentVariable("IDRAK_AUTOTUNE"));

    /// <summary>Keep measured choices in the user's cache folder and read them at the next start (IDRAK_TUNING_CACHE=0: off).</summary>
    internal static bool PersistTuning = TuningCache.Folder() is not null;

    // Not readonly: a cluster rank shares rank 0's tables and measuring lock (CudaBackend.SharedTuning.cs).
    // The record: each key's choice, measured or taken here, or lent (LentFlag set: a choice lent by the nearest measured
    // class of the same shape, ComputeResources.TuningNeighbourOctaves, known for its key, never saved and never lent on,
    // so a choice reaches one neighbourhood and no further).
    private Dictionary<TuneKey, int> _tuned = [];

    // Choices read from the cache file (null until first needed); each is used only when it is still one of the
    // candidates the shape offers, so a file from a build with other candidates cannot pick an invalid one.
    private Dictionary<TuneKey, int>? _persisted;
    private (string Path, TuningIdentity Identity)? _tuningFile;

    // The ties an earlier process left open in the cache file (OpenTies), read with its choices: those not asked here yet
    // (written back carried once more), those re-opened here (their re-openings counted, written while undecided), and those
    // this process dropped as carried unasked OpenTies.Carryings times (their lines gone at every save).
    private List<(TuneKey Key, OpenTie Tie)>? _openTies;
    private readonly List<(TuneKey Key, OpenTie Tie)> _resumedTies = [];
    private readonly List<TuneKey> _carriedOut = [];
    private (IntPtr Start, IntPtr End) _tuneEvents;

    // While candidates are timed, choices they need themselves use what is already known (or the formula), so one
    // measurement never starts another inside its timed region.
    // The managed id of the thread timing candidates on this device (0: none; one measurement at a time, under _measuring).
    private int _timingThread;

    // Whether this thread is inside a timed region of this device's measurement.
    private bool Timing => Volatile.Read(ref _timingThread) == Environment.CurrentManagedThreadId;

    // This thread starts timing candidates. Measurements run one at a time on a device: Tune reaches Measure and
    // MeasureReplayed only through TuneMeasured, under _measuring, and no measurement starts inside a timed region
    // (CanMeasure). A timing begun outside that lock, or while another is marked, fails here: the mark is one field.
    private void BeginTiming()
    {
        int other = Volatile.Read(ref _timingThread);
        if (!_measuring.IsHeldByCurrentThread || other != 0)
        {
            throw new InvalidOperationException(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"CUDA tuning: thread {Environment.CurrentManagedThreadId} began timing candidates {(other != 0 ? $"while thread {other} was timing them" : "outside the measurement lock")}; measurements on a device run one at a time."));
        }

        Volatile.Write(ref _timingThread, Environment.CurrentManagedThreadId);
    }

    // A lent choice's mark in the record: lent values are candidates (from 0 to below the flag), apart from the re-time
    // codes, whose sign bit is set.
    private const int LentFlag = 1 << 30;

    private static bool IsLent(int value) => value >= 0 && (value & LentFlag) != 0;

    // `key`'s own choice (measured or taken here, a lent one apart). Under the _tuned lock.
    private bool OwnLocked(TuneKey key, out int value) => _tuned.TryGetValue(key, out value) && !IsLent(value);

    // `key`'s choice, own or lent (its mark taken off). Under the _tuned lock.
    private bool KnownLocked(TuneKey key, out int value)
    {
        if (!_tuned.TryGetValue(key, out value))
        {
            return false;
        }

        value = IsLent(value) ? value & ~LentFlag : value;
        return true;
    }

    // Lends `value` to `key`, unless it holds an own choice (which a lookup reads first, as before). A value the flag cannot
    // mark (not a candidate's) is used, not kept. Under the _tuned lock.
    private void LendLocked(TuneKey key, int value)
    {
        if (value >= 0 && value < LentFlag && !OwnLocked(key, out _))
        {
            _tuned[key] = value | LentFlag;
        }
    }

    // Forgets `key`'s lent choice, not an own one. Under the _tuned lock.
    private void UnlendLocked(TuneKey key)
    {
        if (_tuned.TryGetValue(key, out int value) && IsLent(value))
        {
            _tuned.Remove(key);
        }
    }

    /// <summary>Choices measured on this device so far (for tests and diagnostics).</summary>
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

    /// <summary>Forgets the measured choices and those read from the cache file; the file is read again when next needed (tests).</summary>
    internal void ForgetTuning()
    {
        lock (_tuned)
        {
            _tuned.Clear();
            _persisted = null;
            _openTies = null;
            _resumedTies.Clear();
            _carriedOut.Clear();
            _tuningFile = null;
            _retimes.Clear();
            _steps.Clear();
            _passSets.Clear();
        }
    }

    /// <summary>Choices timed on the device in this process (not read from the cache file; tests and diagnostics).</summary>
    internal int MeasuredCount { get; private set; }

    /// <summary>
    /// Forgets the choices of <paramref name="op"/> (every choice when null) measured or read from the cache file, without
    /// reading it again (tests: measure anew).
    /// </summary>
    internal void ForgetMeasurements(TuneOp? op = null)
    {
        lock (_tuned)
        {
            _openTies?.RemoveAll(entry => op is null || entry.Key.Op == op);
            foreach (var table in (Dictionary<TuneKey, int>[])[_tuned, PersistedLocked()])
            {
                foreach (var key in table.Keys.Where(k => op is null || k.Op == op).ToList())
                {
                    table.Remove(key);
                }
            }

            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (_retimes.At(i) is not null && (op is null || _retimeKeys[i].Op == op))
                {
                    _retimes.Release(i);                                   // its record entry is gone with the others
                }
            }

            for (int i = 0; i < StepRetimes.Capacity; i++)
            {
                if (_steps.Holds(i) && (op is null || _stepKeys[i].Op == op))
                {
                    _steps.Release(i);
                }

                if (_passSets.Holds(i) && (op is null || _passKeys[i].Op == op))
                {
                    _passSets.Release(i);
                }
            }
        }
    }

    /// <summary>What the cache file of this CUDA device belongs to (tests and diagnostics).</summary>
    // The device (its compute capability as the backend runs it), the driver (its CUDA version, the highest PTX ISA it
    // takes), and the kernels: the build, the main module's hash, the digest of the per-type modules' generators
    // (TuningCache.GeneratorDigest of PtxKernels and DescribedPlan: an uncommitted build whose described or generation
    // kernels changed reads no choice made with the others), and the PTX ISA, target and features the modules are
    // generated and loaded at (IDRAK_CUDA_HIDE's lowering among them), and the precision gate's share where it is not the
    // default (ProductPrecision.ShareNote: x's digits and the lanes offered): choices and proofs made with other kernels are not read.
    // The token loop (CudaFeatures.GraphLoop), the digits' writers (CudaFeatures.XWriters: the same digits, each
    // candidate measured without them) and the prompt pair's fused tile (CudaFeatures.GatedTile: hidden, its key is not
    // read) and the few rows' words and wide lanes (CudaFeatures.RowsWords, RowsWide, RowsXShared: hidden, the shape's lanes
    // count keys their choices) change no kernel and no choice: a run without them (IDRAK_CUDA_HIDE=loop, writers,
    // tile.gated, rows.words, rows.wide, rows.xshared) reads the same
    // file, its steps through the same kernels.
    internal TuningIdentity TuningIdentity => new(
        $"{_deviceName}; compute {_computeMajor}.{_computeMinor}; {_multiprocessors} SMs; {_totalMemory >> 20} MiB; power {PowerSource.Current}",
        $"CUDA {_driverVersion}; PTX {CudaDeviceLimits.Dotted(_limits.DriverPtxVersion)}; {TuningCache.DriverRelease()}",
        $"{_kernelsBuild}; PTX {CudaDeviceLimits.Dotted(_limits.PtxVersion)} sm_{_limits.Target}; {CudaDeviceLimits.NamesOf(_limits.Features & ~(CudaFeatures.GraphLoop | CudaFeatures.XWriters | CudaFeatures.GatedTile | CudaFeatures.RowsWords | CudaFeatures.RowsWide | CudaFeatures.RowsXShared))}{ProductPrecision.ShareNote}");

    /// <summary>The library build and its kernels' hash, as the tuning file's identity names them: a proof made with other kernels is not read.</summary>
    public override string KernelsIdentity => TuningIdentity.Library;

    /// <summary>The cache file of this CUDA device, or null when the cache is off (tests and diagnostics).</summary>
    internal string? TuningFile
    {
        get
        {
            lock (_tuned)
            {
                return TuningFileLocked()?.Path;
            }
        }
    }

    // The cache file and its identity, or null when the cache is off. Called under the _tuned lock.
    private (string Path, TuningIdentity Identity)? TuningFileLocked()
    {
        if (!PersistTuning || TuningCache.Folder() is not { } folder)
        {
            return null;
        }

        if (_tuningFile is not { } file)
        {
            var identity = TuningIdentity;
            file = (Path.Combine(folder, TuningCache.FileName(identity.Device)), identity);
            _tuningFile = file;
        }

        return file;
    }

    // A choice read from the cache file for `key`, when it is one of `candidates`. Called under the _tuned lock.
    private bool TryPersistedLocked(TuneKey key, ReadOnlySpan<int> candidates, out int value) =>
        PersistedLocked().TryGetValue(key, out value) && candidates.Contains(value);

    // The cache file's choices, read once (with the ties a process left open there). Under the _tuned lock.
    private Dictionary<TuneKey, int> PersistedLocked()
    {
        if (_persisted is null)
        {
            _openTies = [];
            _persisted = TuningFileLocked() is { } file ? TuningCache.Load(file.Path, file.Identity, _openTies) : [];
            for (int i = 0; i < _openTies.Count; i++)
            {
                _openTies[i] = (_openTies[i].Key, OpenTies.CarriedOnce(_openTies[i].Tie));   // this process carries it, until a use asks it
            }
        }

        return _persisted;
    }

    // `key`'s choice read from the cache file (`kept`, one of `candidates`) taken into the record at its first use here: a
    // tie an earlier process left open there (OpenTies) re-opened as it was re-timed (its set's code, the winner standing),
    // dropped where OpenTies.Reopenings processes re-opened it without deciding (the winner kept), or carried unasked
    // (written back as it was) where it cannot be re-timed here; false where it cannot be re-opened now but may at a later
    // use (a recording, a measurement, a profile, the device's proof): the record then left as it is. `value`: what the
    // record holds. A re-opening or a drop is saved at once. Under the _tuned lock.
    private bool TakePersistedLocked(TuneKey key, ReadOnlySpan<int> candidates, int kept, out int value)
    {
        value = kept;
        var ties = _openTies ?? [];
        int at = -1;
        for (int i = 0; i < ties.Count && at < 0; i++)
        {
            at = ties[i].Key == key ? i : -1;
        }

        if (at >= 0)
        {
            var tie = ties[at].Tie;
            if (tie.Reopened >= OpenTies.Reopenings)
            {
                ties.RemoveAt(at);
                _tuned[key] = kept;                                        // the save speaks for it: its open line goes
                LogResumedLocked(key, OpenTies.ResumedText(tie, reopened: false), kept);
                SaveTuningAside();
                return true;
            }
            else if (OpenTies.Resumes(tie, candidates) && tie.Lanes[0] == kept && _leader is null && Autotune)
            {
                bool step = tie.Kind == OpenTieKind.Step;
                if (!step && !CanMeasure || step && (_profile is not null || Timing || MeasurementsHeld))
                {
                    return false;                                          // not now: asked again at the next use
                }

                int code = step ? _limits.ReplayTiesAlone ? kept : OpenStepLocked(key, tie.Lanes)
                    : (tie.Kind == OpenTieKind.Passes ? OpenPassLocked(key, tie.Lanes, tie.RunMs) : null) ?? OpenRetimeLocked(key, tie.Lanes);
                if (code != kept)
                {
                    ties.RemoveAt(at);
                    _resumedTies.Add((key, tie with { Reopened = tie.Reopened + 1, Carried = 0 }));
                    LogResumedLocked(key, OpenTies.ResumedText(tie, reopened: true), kept);
                    value = code;
                    _tuned[key] = code;
                    SaveTuningAside();                                     // its re-opening counted in the file at once
                    return true;
                }
            }
        }

        _tuned[key] = kept;
        return true;
    }

    private static void LogResumedLocked(TuneKey key, string text, int lane)
    {
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({text}) -> {lane}"));
        }
    }

    // The ties this backend leaves open as the cache file keeps them: each undecided set its record holds (its re-openings
    // those counted where an earlier process left it open), and those the file left open that no use asked here, carried
    // once more; one that makes OpenTies.Carryings processes in a row is dropped (into _carriedOut), its winner kept. Under
    // the _tuned lock.
    private List<(TuneKey Key, OpenTie Tie)> OpenTiesLocked()
    {
        for (int i = (_openTies?.Count ?? 0) - 1; i >= 0; i--)
        {
            if (OpenTies.CarriedOut(_openTies![i].Tie))
            {
                LogResumedLocked(_openTies[i].Key, OpenTies.CarriedOutText(_openTies[i].Tie), _openTies[i].Tie.Lanes[0]);
                _carriedOut.Add(_openTies[i].Key);
                _openTies.RemoveAt(i);
            }
        }

        var open = new List<(TuneKey Key, OpenTie Tie)>();
        foreach (var (key, value) in _tuned)
        {
            OpenTie? tie = PassRetimes.IsCode(value, out int index) && _retimes.At(index) is { Decided: < 0 } set
                ? new OpenTie(set.Lanes, OpenTies.SegmentsKind(set), float.NaN, 0)
                : StepRetimes.IsCode(value, out int step) && _steps.Holds(step) && !_steps.Decided(step) ? new OpenTie(_steps.Lanes(step), OpenTieKind.Step, float.NaN, 0)
                : StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass) && !_passSets.Decided(pass)
                    ? new OpenTie(_passSets.Lanes(pass), OpenTieKind.Passes, _passSpread.UseMs(pass), 0)
                    : null;
            if (tie is { } found)
            {
                int before = 0;
                foreach (var (resumedKey, resumedTie) in _resumedTies)
                {
                    before = resumedKey == key ? resumedTie.Reopened : before;
                }

                open.Add((key, found with { Reopened = before }));
            }
        }

        open.AddRange(_openTies ?? []);
        return open;
    }

    // Writes the measured choices to the cache file (keeping those other processes wrote there).
    private void SaveTuning()
    {
        (string Path, TuningIdentity Identity)? file;
        Dictionary<TuneKey, int> snapshot;
        List<(TuneKey Key, OpenTie Tie)> open;
        TuneKey[] closed;
        lock (_tuned)
        {
            file = TuningFileLocked();
            snapshot = OwnChoicesLocked();                                 // not what another process's rank 0 gave
            open = OpenTiesLocked();
            closed = [.. _carriedOut];
        }

        if (file is { } f)
        {
            TuningCache.Save(f.Path, f.Identity, snapshot, open, closed);
        }
    }

    // The choice from the nearest measured (or stored) class of the same shape, the data-sized fields apart, within
    // ComputeResources.TuningNeighbourOctaves of its positions; false when none is, the distance is 0, or the key has no
    // data-sized fields. The neighbours are the keys made from the size classes within reach of each data-sized class
    // (TuneSizes.ClassesWithin: a float32 product's n and k stay its own), each read from the record by its key, the
    // nearest kept (the first met where two are as near). A stored product's key past a few rows (its route, a lane's
    // sizes, its split: ProductRoute, rows A over TypedGemvRows' last) takes its rows class from the nearest measured
    // class within the reach (NearestRowsLocked): a mixture's experts each run their own count of rows, every class of
    // them met in a prompt's pass, and each class measured its lanes' sizes for itself, hundreds of measurements a model;
    // `widen` over 0 (RowsLending: a stored product whose measurement costs more than the work it tunes) reaches this many
    // times as far; 0 for every other key. IDRAK_CUDA_HIDE's rows.lend: only the widened lending (as before).
    private bool NearestTunedLocked(TuneKey key, ReadOnlySpan<int> candidates, double widen, out int value)
    {
        value = 0;
        double reach = ComputeResources.TuningNeighbourOctaves;
        if (key.Op == TuneOp.ProductRoute && key.A > PtxKernels.TypedGemvRows[^1] && (widen > 0 || !_limits.FewRowsOwn))
        {
            return NearestRowsLocked(key, candidates, reach * Math.Max(widen, 1), out value);
        }

        if (key.Op == TuneOp.ProductRoute && key.A > 1 && key.A <= PtxKernels.TypedGemvRows[^1] && !_limits.FewRowsOwn)
        {
            return NearestFewRowsLocked(key, candidates, reach, out value);
        }

        if (reach <= 0 || key.Op is not (TuneOp.Convolution or TuneOp.FloatTile or TuneOp.AttentionPath))
        {
            return false;
        }

        // The two class fields each op's extent follows: a convolution's images and its height and width (packed in D),
        // a float32 product's rows and count, attention's rows and key rows.
        var (first, second) = key.Op switch
        {
            TuneOp.Convolution => (key.A, key.D),
            TuneOp.FloatTile => (key.A, key.D),
            _ => (key.B, key.C),
        };
        List<int> firsts = [], heights = [], seconds = [];
        TuneSizes.ClassesWithin(first, reach, firsts);
        if (key.Op == TuneOp.Convolution)
        {
            TuneSizes.ClassesWithin(second >>> 16, reach, heights);
            TuneSizes.ClassesWithin(second & 0xFFFF, reach, seconds);
        }
        else
        {
            heights.Add(1);
            TuneSizes.ClassesWithin(second, reach, seconds);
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
                        _ => key with { B = f, C = packed },
                    };
                    double distance = ConvolutionShapes.Octaves(extent, Extent(key.Op, f, packed));
                    if (near == key || distance > reach || distance >= best
                        || !(OwnLocked(near, out int stored) || (_persisted?.TryGetValue(near, out stored) ?? false)))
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

        return best <= reach;

        static long Extent(TuneOp op, int first, int second) => op == TuneOp.Convolution ? ConvolutionShapes.Positions(first, second) : (long)first * second;
    }

    // A stored product's choice at a rows class nobody measured (A) from the nearest measured rows class of the same key
    // within `reach` octaves, among the classes of more than a few rows (a few rows' keys hold their rows exactly, as a
    // decoding step's own: lanes of their own).
    private bool NearestRowsLocked(TuneKey key, ReadOnlySpan<int> candidates, double reach, out int value)
    {
        value = 0;
        if (reach <= 0)
        {
            return false;
        }

        List<int> classes = [];
        TuneSizes.ClassesWithin(key.A, reach, classes);
        double best = double.MaxValue;
        foreach (int rows in classes)
        {
            var near = key with { A = rows };
            double distance = ConvolutionShapes.Octaves(key.A, rows);
            if (rows <= PtxKernels.TypedGemvRows[^1] || near == key || distance > reach || distance >= best
                || !(OwnLocked(near, out int stored) || (_persisted?.TryGetValue(near, out stored) ?? false)))
            {
                continue;
            }

            int choice = RecordValue(stored);                              // a tie the pass re-times: its value now
            if (candidates.Contains(choice))
            {
                (best, value) = (distance, choice);
            }
        }

        return best <= reach;
    }

    /// <summary>
    /// A few rows' stored product's choice (its route, a lane's sizes, its split: every ProductRoute key whose rows, A, are
    /// 2 to TypedGemvRows' last) from the nearest count of rows of the same key measured (or stored) within
    /// <paramref name="reach"/> octaves (ComputeResources.TuningNeighbourOctaves), among counts of 2 and more: a mixture's
    /// experts are routed every count of rows from 1 up, and each count's route measured its lanes' sizes for itself, a
    /// hundred measurements a count. One row (a decoding step's) is always measured for itself and lends to none. False
    /// where no such count is measured, the reach is 0, or its choice is not a candidate here. IDRAK_CUDA_HIDE's rows.lend
    /// measures every count (as before).
    /// </summary>
    private bool NearestFewRowsLocked(TuneKey key, ReadOnlySpan<int> candidates, double reach, out int value)
    {
        value = 0;
        Span<int> near = stackalloc int[PtxKernels.TypedGemvRows[^1]];
        foreach (int rows in near[..FewRowsWithin(key.A, reach, near)])
        {
            var neighbour = key with { A = rows };
            if ((OwnLocked(neighbour, out int stored) || (_persisted?.TryGetValue(neighbour, out stored) ?? false))
                && RecordValue(stored) is int choice && candidates.Contains(choice))   // a tie the pass re-times: its value now
            {
                value = choice;
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The counts of rows a few rows' key of <paramref name="rows"/> may take a measured choice from (NearestFewRowsLocked):
    /// 2 to TypedGemvRows' last, not <paramref name="rows"/> itself, within <paramref name="reach"/> octaves of it, the
    /// nearest first (the fewer rows first among equals), into <paramref name="into"/>; their count. None for one row or a
    /// reach of 0.
    /// </summary>
    internal static int FewRowsWithin(int rows, double reach, Span<int> into)
    {
        int count = 0;
        if (rows < 2 || !(reach > 0))
        {
            return 0;
        }

        for (int r = 2; r <= PtxKernels.TypedGemvRows[^1]; r++)
        {
            double distance = Math.Abs(Math.Log2(r / (double)rows));
            if (r == rows || distance > reach)
            {
                continue;
            }

            int at = count++;
            while (at > 0 && Math.Abs(Math.Log2(into[at - 1] / (double)rows)) > distance)
            {
                into[at] = into[at - 1];
                at--;
            }

            into[at] = r;
        }

        return count;
    }

    // Keeps `chosen` for `key` as this backend's own choice without a measurement of its key (another measurement made it: a
    // route whose screen left one lane, MeasureRouted), and saves it as a measured choice is saved.
    private void KeepChosen(TuneKey key, int chosen)
    {
        lock (_tuned)
        {
            _tuned[key] = chosen;
            _imported?.Remove(key);
        }

        SaveTuning();
    }

    // Whether `key` was measured already, or has a lent choice (callers skip preparing candidates then).
    private bool TunedKnown(TuneKey key)
    {
        lock (_tuned)
        {
            return _tuned.ContainsKey(key);                                // own or lent
        }
    }

    /// <summary>Print every measurement (candidates, median time ratios to the formula's choice, the choice) to stderr (IDRAK_TUNE_LOG=1).</summary>
    internal static bool LogTuning = Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true";

    /// <summary>
    /// Refuse a measurement made while the device was busy and measure it again (IDRAK_TUNE_BUSY=1; off by default): a
    /// calibration read of twice the L2 is timed as each measurement starts and ends against its idle time, and past three
    /// times its idle spread (at least 3 %) the choice is used in this process only and measured again, at most
    /// <see cref="TuneTiming.BusyAttempts"/> times (a device busy through all of them leaves it unsaved). K12's segment C:
    /// it found the measurements made under another process's load (refused) and none on an idle device, at some more
    /// tuning time; it moved no pick on an idle machine, so it is a protection, not the default.
    /// </summary>
    internal static bool BusyCheck = Environment.GetEnvironmentVariable("IDRAK_TUNE_BUSY") is "1" or "true";

    // Launches of each candidate's untimed run, for the log (IDRAK_TUNE_LOG: a tie's lanes, whatever their launches): set by
    // TuneMeasuredTimed for the measurement it makes.
    private int[]? _candidateLaunches;

    /// <summary>
    /// The placements' reading of <paramref name="description"/> (Backend.StoredReadRate), kept with this device's measured
    /// choices (TuneOp.InPlaceRead or StoredRead: once per machine, device, driver, build, type, probe size, rows' size
    /// class and place): the record (this process's, else the cache file's) where one is held, else measured and kept
    /// (saved to the file).
    /// </summary>
    public override double? StoredReadRate(TypeDescription description, long probeBytes, int rows, bool inPlace, Func<double?> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var key = InPlaceReadings.Key(0, description, probeBytes, rows, inPlace);
        lock (_tuned)
        {
            if (OwnLocked(key, out int kept) && kept > 0)
            {
                return InPlaceReadings.Rate(kept);
            }

            if (PersistedLocked().TryGetValue(key, out kept) && kept > 0)
            {
                _tuned[key] = kept;
                return InPlaceReadings.Rate(kept);
            }
        }

        double? rate = measure();
        if (rate is { } r && r > 0)
        {
            KeepChoice(key, InPlaceReadings.Record(r));
        }

        return rate;
    }

    // Keeps `value` for `key` as this backend's measured choice, and saves it (a choice settled by a measurement of the
    // whole it belongs to: RowsSizesFor's WholeSizes).
    private void KeepChoice(TuneKey key, int value)
    {
        lock (_tuned)
        {
            _tuned[key] = value;                                           // in place of a lent choice
            _imported?.Remove(key);
        }

        SaveTuning();
    }

    // Floats read to evict the L2 cache before a cold timing: twice the size the device reports (a read through a cache
    // that does not replace strictly the least recently used line leaves part of one cache size behind); none when the
    // device reports no L2 size.
    internal static long L2FlushFloats(int l2Bytes) => l2Bytes <= 0 ? 0 : 2L * l2Bytes / sizeof(float);

    // Runs per timing: back-to-back runs adding up to about 0.2 ms, at most 16; cold timings (each run after a flush,
    // timed alone) at most 4, since every run then also costs a read of twice the L2 size.
    internal static int TimingRepeats(float onceMs, bool cold) =>
        Math.Clamp((int)MathF.Ceiling(0.2f / Math.Max(onceMs, 1e-3f)), 1, cold ? 4 : 16);

    // The fastest of `candidates` for `key`, measured once (or read from the cache file); the formula's choice (at
    // `formula` among the candidates as their maker placed it; −1 where it is none of them: the first) while it cannot be
    // measured. `run(candidate)` runs the operation with that choice; it must leave nothing the
    // caller relies on changed (it writes the output the caller writes again, or scratch memory). `cold`: each timed run
    // starts with an L2 cache holding none of its operands (decoding-sized products; see L2FlushFloats).
    // `part` and `parts`: the operation is timed as `parts` separate runs (`part(candidate, i)`, which `run` runs all of),
    // and a candidate's time is the geometric mean of its parts' times, so each part counts alike however long it takes
    // (decoding attention at filled lengths 64 ... capacity). `replay`: the candidates are timed as a model's pass runs
    // them, recorded into graphs and replayed, the operands it names rotated past the L2 (MeasureReplayed), where the
    // device records graphs; else as above.
    // `before`: cold, a pass's kernel launched before each timed run and timed with it (the same for every candidate), so
    // a run starts as it does in a step, its blocks launched as the dependents of a short kernel (Spacer).
    // `inPass`: a tie of a cold timing is re-timed inside the real pass (CudaBackend.Retime.cs), where the caller asks the
    // choice once a use (a product's lane at its launch: its lane, launch and split choices); elsewhere where it is timed.
    // A replayed measurement's tie is re-timed in the real decoding step (Replayed.Step: StepRetimes) or pass.
    // `tied`, where given, receives the measurement's tie (its values, the head to head's winner first) where no later
    // re-time takes it (empty otherwise, or where nothing was measured): a caller measuring a choice in parts settles it.
    // The formula's choice among `candidates` (at `formula`; −1: the first).
    private static int FallbackOf(ReadOnlySpan<int> candidates, int formula) => candidates.IsEmpty ? 0 : candidates[Math.Max(formula, 0)];

    private int Tune(TuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, bool cold = false, Action<int, int>? part = null, int parts = 0,
        Replayed? replay = null, Action? before = null, bool inPass = false, List<int>? tied = null)
    {
        tied?.Clear();
        return TryTuned(key, candidates, FallbackOf(candidates, formula), out int settled) ? settled : TuneMeasured(key, candidates, formula, run, cold, part, parts, replay, before, inPass, tied);
    }

    /// <summary>
    /// How a measurement's candidates run in the graphs that time them (<see cref="MeasureReplayed"/>): <c>Run(candidate,
    /// part, operands)</c> runs the candidate (for part <c>part</c> of <see cref="Parts"/>, as Tune's parts) on
    /// <c>operands</c>, which are <see cref="Rotated"/> themselves or a copy of them in their order. The copies are
    /// rotated past the L2, so each run reads them from memory as a model's pass reads its weights; what the runs read
    /// besides stays where the L2 holds it, as a pass's activations do (none rotated: a run's operands are all such).
    /// <c>Before</c>: a pass's kernel recorded before each run (timed with it, the same for every candidate).
    /// <c>Prepare</c>: run on the host before each replay of a candidate's graph (a lane's split given to its kernels: a
    /// function's attribute, read as the graph runs; LaneCarveout).
    /// </summary>
    private sealed record Replayed(Storage[] Rotated, Action<int, int, Storage[]> Run, int Parts = 1, Action? Before = null, Action<int>? Prepare = null)
    {
        /// <summary>
        /// A decoding step's choice (its tie re-timed in the real decoding step: StepRetimes); else a prompt's, its tie
        /// re-timed in the real pass (PassRetimes).
        /// </summary>
        public bool Step { get; init; }

        /// <summary>
        /// The tie handed back to the caller (Tune's tied list), not re-timed in the step or pass: a screen whose winner and
        /// tie the caller measures again against other lanes in the key the step or pass reads (a step's tie still widened).
        /// </summary>
        public bool HandsBack { get; init; }
    }

    // How a stored product's candidates (a lane, a group's or a fused pass's lane, a rows size) are timed: x's `m` rows a
    // few, as a decoding step runs them, recorded into graphs and replayed, the weights `rotated` past the L2 (each run reads
    // its copy from memory, as a step reads each layer's), each run after `before`, a short kernel of the step (an RMS norm:
    // a step's products follow its norms and short kernels, and a product's weights are read ahead before it waits for the
    // kernel before). Timed cold (each run alone after a read of twice the L2), the step disagreed: Q5_0's 1x6144->2048
    // timed its direct lane at 16 lanes a row and the staged at 4 lanes a row and 16 warps close together, where the
    // step ran the direct lane clearly faster; replayed without the norm before each run (each run right after the one
    // before), the step's order of the rows sizes was turned round (Q5_0's staged 1x6144->2048: 8 lanes a row timed
    // faster than 4, and 4 ran faster in the step). A prompt's (null: cold, after the norm): its pass is launched by
    // the host a kernel at a time, the device idle between them, each product alone as a cold run is; back to back, in
    // graphs or launched so, consecutive runs overlapped as the pass's never do and favoured k splits (more split sums
    // in Q4_K's prompt, which then ran slower).
    private static Replayed? ProductReplay(Storage[] rotated, Action<int, Storage[]> run, Action? before, int m = 1) =>
        m > PtxKernels.TypedGemvRows[^1] ? null : new(rotated, (c, _, ops) => run(c, ops), Before: before) { Step = true };

    // Measurements one at a time on a device: they share the timing events and the work stream, and two threads measuring
    // at once read each other's events (CUDA_ERROR_NOT_READY) and time each other's kernels. Reentrant: a candidate's first
    // run may settle a choice of its own.
    private Lock _measuring = new();

    // Tune's measuring part (its closure is created here, not on every call).
    private int TuneMeasured(TuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, bool cold, Action<int, int>? part, int parts,
        Replayed? replay, Action? before, bool inPass, List<int>? tied)
    {
        // Inside an operation before the lock (the move guard): a thread holding it is never one a move keeps waiting while
        // another thread's operation waits for the lock.
        using var operation = EnterOperation();
        lock (_measuring)
        {
            // Another thread may have measured it while this one waited.
            return TryTuned(key, candidates, FallbackOf(candidates, formula), out int settled) ? settled : TuneMeasuredLocked(key, candidates, formula, run, cold, part, parts, replay, before, inPass, tied);
        }
    }

    private int TuneMeasuredLocked(TuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, bool cold, Action<int, int>? part, int parts,
        Replayed? replay, Action? before, bool inPass, List<int>? tied)
    {
        long began = TuningBegan();
        bool outermost = TuningDepth == 1;
        int[]? pooled = outermost && ComputeResources.TuningGivesBack ? PoolCounts() : null;   // an outermost measurement
        try
        {
            return TuneMeasuredTimed(key, candidates, formula, run, cold, part, parts, replay, before, inPass, tied);
        }
        finally
        {
            TuningMeasured(key.Op.ToString(), candidates.Length, began);
            if (outermost)
            {
                _splitPartials.EndMeasuring();                             // the partials a measurement grew, not kept past it
            }

            if (pooled is not null)
            {
                GiveBackMeasured(pooled, key.Op.ToString());
            }
        }
    }

    // A product's split partials (`length` floats; `m`: its rows): the kept block (KeptScratch), or, for a prompt's product
    // (more rows than a decoding step's: no graph records it) run inside a measurement on this thread, the measurement's
    // own, given back when it ends: a lane the run may never choose keeps no scratch past its measurement.
    private Storage Partials(int length, int m) => _splitPartials.Get(this, length, TuningDepth > 0 && m > PtxKernels.TypedGemvRows[^1]);

    private int TuneMeasuredTimed(TuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, bool cold, Action<int, int>? part, int parts,
        Replayed? replay, Action? before, bool inPass, List<int>? tied)
    {
        MakeCurrent();

        // A first run of each candidate outside the timing: loads its kernel and settles the choices it needs itself. Its
        // launches are counted for the log (counted again where the first run measured choices of its own: its count would
        // hold theirs). Outside the stream gate too, as any operation runs (each launch takes the gate
        // for reading): a choice settled here is measured as its own key is measured wherever it is first asked, as the
        // real step runs it (a few rows' product replayed over its weights rotated past the L2, its ties re-timed head to
        // head in that replay). Held for reading here, the gate kept such a measurement from recording its graphs (a
        // reader cannot become the writer a recording needs), and it timed cold what the step runs replayed (a prompt's
        // experts apart: each expert's rows a product of a few rows).
        // A candidate whose first run cannot have its memory (its scratch past the device's room: an allocation failure) is
        // dropped from this measurement, said to the telemetry; the others are measured, their choice kept in this process
        // only (a device with more room measures them all again). None left: the formula's choice, unmeasured, lent.
        var counts = new int[candidates.Length];
        List<int>? fits = null;
        List<string>? dropped = null;
        for (int i = 0; i < candidates.Length; i++)
        {
            int measured = MeasuredCount;
            long launched = Volatile.Read(ref _launches);
            try
            {
                run(candidates[i]);
                if (MeasuredCount != measured)
                {
                    launched = Volatile.Read(ref _launches);
                    run(candidates[i]);
                }
            }
            catch (Exception error) when (Idrak.Abstraction.Training.OutOfMemoryPolicies.IsAllocationFailure(error))
            {
                fits ??= [.. Enumerable.Range(0, i)];
                (dropped ??= []).Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{candidates[i]} ({error.Message.Split(" (")[0]})"));
                Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new Idrak.Abstraction.Diagnostics.OutOfMemoryRecovered("tuning", "skip candidate",
                    $"{error.GetType().Name}: {error.Message.Split(" (")[0]}", 0, 0, dropped.Count, Name, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{key.Op} {key.A}x{key.B}x{key.C}: candidate {candidates[i]} skipped, its memory does not fit; the others measured")));
                continue;
            }

            counts[i] = (int)(Volatile.Read(ref _launches) - launched);
            fits?.Add(i);
        }

        if (fits is not null)
        {
            int formulaCandidate = FallbackOf(candidates, formula);
            if (fits.Count == 0)
            {
                lock (_tuned)
                {
                    LendLocked(key, formulaCandidate);                     // used in this process, never saved
                }

                if (LogTuning)
                {
                    Console.Error.WriteLine($"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}: no candidate's memory fits ({string.Join(", ", dropped!)}) -> {formulaCandidate}, unmeasured");
                }

                return formulaCandidate;
            }

            var kept = new int[fits.Count];
            var keptCounts = new int[fits.Count];
            for (int j = 0; j < fits.Count; j++)
            {
                (kept[j], keptCounts[j]) = (candidates[fits[j]], counts[fits[j]]);
            }

            counts = keptCounts;
            formula = Array.IndexOf(kept, formulaCandidate);
            candidates = kept;
        }

        var (shortBefore, droppedBefore) = (_shortNow, _droppedNow);
        (_shortNow, _droppedNow) = (fits is not null, dropped);
        try
        {
            return TuneMeasuredFitting(key, candidates, formula, run, cold, part, parts, replay, before, inPass, tied, counts);
        }
        finally
        {
            (_shortNow, _droppedNow) = (shortBefore, droppedBefore);
        }
    }

    // A measurement whose own work cannot have its memory (a weight's slice or a spacer it makes, a candidate's run once
    // timing began): the formula's choice `formulaCandidate`, unmeasured, lent (this process only), said to the
    // telemetry; never an error for the product that asked.
    private int MeasuredOrFormula(TuneKey key, int formulaCandidate, Func<int> measure)
    {
        try
        {
            return measure();
        }
        catch (Exception error) when (Idrak.Abstraction.Training.OutOfMemoryPolicies.IsAllocationFailure(error))
        {
            lock (_tuned)
            {
                LendLocked(key, formulaCandidate);
            }

            Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new Idrak.Abstraction.Diagnostics.OutOfMemoryRecovered("tuning", "formula's choice",
                $"{error.GetType().Name}: {error.Message.Split(" (")[0]}", 0, 0, 1, Name, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{key.Op} {key.A}x{key.B}x{key.C}: its measurement's memory does not fit; candidate {formulaCandidate}, the formula's, used unmeasured")));
            return formulaCandidate;
        }
    }

    // Whether the measurement being kept dropped candidates whose memory did not fit (TuneMeasuredTimed), and which: its
    // choice is then kept in this process only, never saved.
    private bool _shortNow;
    private List<string>? _droppedNow;

    // TuneMeasuredTimed after the candidates' first runs: `candidates` those whose memory fits, `counts` their launches.
    private int TuneMeasuredFitting(TuneKey key, ReadOnlySpan<int> candidates, int formula, Action<int> run, bool cold, Action<int, int>? part, int parts,
        Replayed? replay, Action? before, bool inPass, List<int>? tied, int[] counts)
    {
        // A replayed measurement records its graphs on the stream: the gate held for writing (as BeginCapture holds it), so
        // no other thread's work lands in them or meets a synchronization the recording refuses. Else for reading, as every
        // operation; a thread already reading it (no write may follow a read) times the candidates as they are launched.
        bool record = replay is not null && GraphsRecorded && (!_streamGate.IsReadLockHeld || _streamGate.IsWriteLockHeld);
        if (record)
        {
            _streamGate.EnterWriteLock();
        }
        else
        {
            _streamGate.EnterReadLock();
        }

        try
        {
            if (_tuneEvents.Start == IntPtr.Zero)
            {
                Check(cuEventCreate(out var start, 0), nameof(cuEventCreate));
                Check(cuEventCreate(out var end, 0), nameof(cuEventCreate));
                _tuneEvents = (start, end);
            }

            _candidateLaunches = counts;
            var list = candidates.ToArray();
            int chosen = list[Math.Max(formula, 0)];

            // A choice refused as made on a busy device (IDRAK_TUNE_BUSY) is measured again, so a fill on an idle device saves
            // every choice.
            BusyRetried(key, () =>
            {
                CalibrateBefore();
                chosen = MeasureDropping(key, ref list, ref formula, ref counts, run, record, cold, part, parts, replay, before, inPass, tied);
            });
            return chosen;
        }
        finally
        {
            if (record)
            {
                _streamGate.ExitWriteLock();
            }
            else
            {
                _streamGate.ExitReadLock();
            }
        }
    }

    // MeasureOnce of `list`, a candidate whose run inside the measurement cannot have its memory (CandidateMemoryException:
    // its scratch beside the measurement's own, the replay's rotated copies) dropped, said to the telemetry, and the rest
    // measured again; the choice then kept in this process only (_shortNow, as TuneMeasuredTimed's drops), never an error
    // for the work that asked. None left: the formula's choice, unmeasured, lent.
    private int MeasureDropping(TuneKey key, ref int[] list, ref int formula, ref int[] counts, Action<int> run, bool record, bool cold, Action<int, int>? part,
        int parts, Replayed? replay, Action? before, bool inPass, List<int>? tied)
    {
        while (true)
        {
            try
            {
                return MeasureOnce(key, list, formula, run, record, cold, part, parts, replay, before, inPass, tied);
            }
            catch (CandidateMemoryException dropped)
            {
                int formulaCandidate = FallbackOf(list, formula), at = Array.IndexOf(list, dropped.Candidate);
                if (at < 0)
                {
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(dropped.InnerException!).Throw();   // not this measurement's: the allocation failure as it was
                }

                string why = dropped.InnerException!.Message.Split(" (")[0];
                (_droppedNow ??= []).Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{dropped.Candidate} ({why})"));
                _shortNow = true;
                Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new Idrak.Abstraction.Diagnostics.OutOfMemoryRecovered("tuning", "skip candidate",
                    $"{dropped.InnerException.GetType().Name}: {why}", 0, 0, _droppedNow.Count, Name, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{key.Op} {key.A}x{key.B}x{key.C}: candidate {dropped.Candidate} skipped as it was timed, its memory does not fit ({why}); the others measured")));
                list = [.. list[..at], .. list[(at + 1)..]];
                counts = counts.Length == list.Length + 1 ? [.. counts[..at], .. counts[(at + 1)..]] : counts;
                _candidateLaunches = counts;
                if (list.Length == 0)
                {
                    lock (_tuned)
                    {
                        LendLocked(key, formulaCandidate);                 // used in this process, never saved
                    }

                    return formulaCandidate;
                }

                formula = Math.Max(0, Array.IndexOf(list, formulaCandidate));
            }
        }
    }

    // A candidate's run inside a measurement that could not have its memory (an allocation failure, `inner`), naming the
    // candidate for MeasureDropping.
    private sealed class CandidateMemoryException(int candidate, Exception inner) : Exception($"Candidate {candidate}'s memory does not fit beside its measurement's.", inner)
    {
        public int Candidate { get; } = candidate;
    }

    // One measurement of `list` (TuneMeasuredTimed's, after the candidates' first runs): replayed where it records, else
    // cold or warm timings.
    private int MeasureOnce(TuneKey key, int[] list, int formula, Action<int> run, bool record, bool cold, Action<int, int>? part, int parts, Replayed? replay,
        Action? before, bool inPass, List<int>? tied)
    {
        if (record && MeasureReplayed(key, list, formula, replay!, tied) is int replayed)
        {
            return replayed;
        }

        // Cold timings: a scratch block of twice the L2 size, read by the sum kernel before each timed run (reads, so no
        // dirty lines are left to be written back during the run). Without room for it, warm timings.
        long flushFloats = cold ? L2FlushFloats(_limits.L2Bytes) : 0;
        if (flushFloats > 0 && flushFloats < int.MaxValue)
        {
            int chosenCold = list[Math.Max(formula, 0)];
            if (WithScratch(flushFloats + 1, block => chosenCold = Measure(key, list, formula, run, block, (int)flushFloats, before: before, pass: inPass, tiedOut: tied)))
            {
                return chosenCold;
            }
        }

        return Measure(key, list, formula, run, 0, 0, part, parts, tiedOut: tied);
    }

    // Runs `measure` (a measurement of `key` that ends in KeepMeasured) again while its choice is refused as made on a busy
    // device, at most TuneTiming.BusyAttempts times with IDRAK_TUNE_BUSY (once without); a refusal left after the last
    // attempt keeps the choice in this process only. A nested measurement keeps the outer's count.
    private int _busyAttempt, _busyAttempts = 1;
    private bool _refusedNow;

    private void BusyRetried(TuneKey key, Action measure)
    {
        var (attempt, attempts) = (_busyAttempt, _busyAttempts);
        try
        {
            _busyAttempts = BusyCheck ? TuneTiming.BusyAttempts : 1;
            TuneTiming.Retried(n =>
            {
                _busyAttempt = n;
                _refusedNow = false;
                lock (_tuned)
                {
                    UnlendLocked(key);                                     // a refused attempt's lent choice: measured again
                }

                measure();
                return !_refusedNow;
            }, _busyAttempts);
        }
        finally
        {
            (_busyAttempt, _busyAttempts) = (attempt, attempts);
        }
    }

    /// <summary>Whether the device records graphs (<see cref="CudaFeatures.Graphs"/>: a CUDA 11.4 driver; IDRAK_CUDA_HIDE's "graphs" takes it away).</summary>
    internal bool GraphsRecorded => (_limits.Features & CudaFeatures.Graphs) != 0;

    // Device time a replayed measurement's graph is sized to take (ms): enough runs that the replay's own start is a small
    // part of it.
    private const float ReplayMs = 0.15f;

    // Rounds of paired timings a replayed measurement takes (TuneTiming.Choose): each timing a graph of many runs, steady
    // where a single launch is not; half the cold rounds (K12's stage 2 measured 24 cold and 12 replayed against 8 and 4:
    // the fill longer, the picks' regret lower).
    private const int ReplayRounds = TuneTiming.Rounds / 2;

    // When the last replayed measurement ended (a Stopwatch timestamp): one within BusyMs of it finds the device at its
    // clocks (they drop only after a pause), its warm-up ReplayWarm's.
    private long _measuredAt;
    private const double BusyMs = 200;
    private const float BusyWarmMs = 5f;

    /// <summary>
    /// The warm-up a replayed measurement takes before its timings, <paramref name="sinceMs"/> after the last one ended:
    /// right after another (within BusyMs), null: each graph replayed once (its first replay loads it), the clocks settled
    /// already, once, by the first after a pause; else the least device time TuneTiming.Warm settles the clocks over
    /// (WarmMinMs, then until two windows agree). Settled again each time, the two windows TuneTiming.Warm waits for took
    /// a measurement right after another past the BusyWarmMs it was given, over the hundreds a first run makes.
    /// <paramref name="settleEach"/> (IDRAK_CUDA_HIDE's settle.each): one right after another settles over at least
    /// BusyWarmMs, as before.
    /// </summary>
    internal static float? ReplayWarm(double sinceMs, bool settleEach) =>
        sinceMs >= BusyMs ? TuneTiming.WarmMinMs : settleEach ? BusyWarmMs : null;

    // Runs a replayed measurement's graph holds at most, and copies of its rotated operands at most (the copies of a small
    // weight that would pass twice the L2 are bounded so: past them the runs read what the L2 keeps).
    private const int ReplayMaxRuns = 512, ReplayMaxCopies = 128;

    // Times `list` as a model's pass runs them: each candidate's runs (for each part) recorded into a graph, enough to take
    // about ReplayMs and at least one on each copy of the rotated operands, and the graph replayed whole between two
    // events, so a time is the CUDA device's for runs back to back as a recorded decoding step or a prompt's queue runs them (no
    // launch of the host's between them; a dependent launch overlapping the run before), each reading the rotated operands
    // from memory. The candidates are compared as Measure compares them (TuneTiming.Choose over the time a run, the parts'
    // geometric mean), after the warm-up. Null where a recording fails or there is no room for the copies (Tune's timings
    // then). The caller holds the stream gate for writing.
    private int? MeasureReplayed(TuneKey key, int[] list, int formula, Replayed replay, List<int>? tiedOut)
    {
        var copies = RotationCopies(replay.Rotated, out CudaBlock? block);
        if (copies is null)
        {
            return null;
        }

        int parts = Math.Max(1, replay.Parts);
        var phase = LogTuning ? Stopwatch.StartNew() : null;               // the measurement's phases, for the log
        double recordedMs = 0, settledMs = 0, timedMs = 0;
        var graphs = new (IntPtr Executable, IntPtr Graph, List<Storage> Owned, int Runs)[list.Length * parts];
        int chosen;
        bool widens = replay.Step && !_limits.ReplayTiesAlone && ComputeResources.StepTieBand > 0;
        var medians = LogTuning || widens ? new float[list.Length] : null;
        var confirmation = LogTuning ? new float[1] : null;
        var tied = new List<int>();
        TuneRounds? rounds = null;                                         // the timed rounds, from their start
        try
        {
            for (int c = 0; c < list.Length; c++)
            {
                for (int p = 0; p < parts; p++)
                {
                    int candidate = list[c], part = p;
                    (IntPtr Executable, IntPtr Graph, List<Storage> Owned)? recorded;
                    int runs;
                    try
                    {
                        // The runs a graph holds: from one run's time as launched (an upper bound of its time in the graph).
                        float once = TimeRuns(candidate, 1, k =>
                        {
                            replay.Before?.Invoke();
                            replay.Run(k, part, copies[0]);
                        });
                        runs = (int)Math.Clamp(MathF.Ceiling(ReplayMs / Math.Max(once, 1e-4f)), 1, ReplayMaxRuns);
                        runs = Math.Min(ReplayMaxRuns, (runs + copies.Length - 1) / copies.Length * copies.Length);
                        int held = runs;
                        recorded = RecordRuns(() =>
                        {
                            for (int r = 0; r < held; r++)
                            {
                                replay.Before?.Invoke();
                                replay.Run(candidate, part, copies[r % copies.Length]);
                            }
                        });
                    }
                    catch (Exception error) when (Idrak.Abstraction.Training.OutOfMemoryPolicies.IsAllocationFailure(error))
                    {
                        throw new CandidateMemoryException(candidate, error);      // beside the copies its memory does not fit
                    }

                    if (recorded is not { } made)
                    {
                        return null;
                    }

                    graphs[c * parts + p] = (made.Executable, made.Graph, made.Owned, runs);
                }
            }

            void RunPart(int index, bool prepare = true)
            {
                if (prepare)
                {
                    replay.Prepare?.Invoke(list[index / parts]);
                }

                Check(cuGraphLaunch(graphs[index].Executable, _stream), nameof(cuGraphLaunch));
            }

            recordedMs = phase?.Elapsed.TotalMilliseconds ?? 0;                // the graphs recorded
            phase?.Restart();
            BeginTiming();
            float Pass()
            {
                Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
                for (int index = 0; index < graphs.Length; index++)
                {
                    RunPart(index);
                }

                Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
                Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
                Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
                return ms;
            }

            if (ReplayWarm(Stopwatch.GetElapsedTime(Volatile.Read(ref _measuredAt)).TotalMilliseconds, _limits.SettleEach) is { } warmMs)
            {
                TuneTiming.Warm(Pass, minMs: warmMs);
            }
            else
            {
                Pass();                                                    // right after another: each graph once
            }

            settledMs = phase?.Elapsed.TotalMilliseconds ?? 0;                 // the clocks settled
            phase?.Restart();

            float Time(int c)
            {
                double logs = 0;
                for (int p = 0; p < parts; p++)
                {
                    var g = graphs[c * parts + p];
                    replay.Prepare?.Invoke(list[c]);                           // on the host, before the timing
                    Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
                    RunPart(c * parts + p, prepare: false);
                    Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
                    Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
                    Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
                    logs += Math.Log(Math.Max(ms / g.Runs, 1e-9f));
                }

                return (float)Math.Exp(logs / parts);
            }

            // A tie (whatever its lanes' launches) re-timed head to head here, in the step's replay (the decoding step's own
            // structure).
            rounds = TuneRounds.Settings();
            chosen = list[TuneTiming.Choose(list, formula, Time, rounds: ReplayRounds, medians: medians, confirmation: confirmation, tied: tied, stop: rounds)];
            timedMs = phase?.Elapsed.TotalMilliseconds ?? 0;
            if (widens)
            {
                // The decoding step decides among every lane within the step's band of the replay's winner, not the head
                // to head's alone: a product replayed on its own ranks its lanes other than the step runs them.
                int before = tied.Count;
                TuneTiming.WidenForStep(tied, Array.IndexOf(list, chosen), medians, ComputeResources.StepTieBand);
                if (LogTuning && tied.Count > Math.Max(before, 1))
                {
                    Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (the decoding step's tie widened: within {100 * ComputeResources.StepTieBand:0.#} % of the replay's winner {chosen}, ")
                        + string.Join(" ", tied.Skip(Math.Max(before, 1)).Select(i => list[i])) + " join the lanes the step re-times)");
                }
            }
            if (LogTuning)
            {
                Console.Error.WriteLine("idrak tune times (us a run): " + string.Join(", ", list.Select((c, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{c}={1000f * Enumerable.Range(0, 5).Select(_ => Time(i)).Order().ElementAt(2):F2}"))));
            }
        }
        finally
        {
            Volatile.Write(ref _timingThread, 0);                   // the timing ends
            Volatile.Write(ref _measuredAt, Stopwatch.GetTimestamp());
            foreach (var g in graphs)
            {
                if (g.Executable != IntPtr.Zero)
                {
                    cuGraphExecDestroy(g.Executable);
                    cuGraphDestroy(g.Graph);
                    g.Owned.ForEach(o => o.Release());
                }
            }

            if (block is not null)
            {
                lock (_pool)
                {
                    ReturnDeviceBlockLocked(block);
                }
            }
        }

        KeepMeasured(key, list, formula, chosen, medians, confirmation, string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"replayed: {graphs[0].Runs} runs a graph, {copies.Length} cop{(copies.Length == 1 ? "y" : "ies")} of {replay.Rotated.Length} operand{(replay.Rotated.Length == 1 ? "" : "s")}{(parts > 1 ? $", geometric mean of {parts} parts" : "")}")
            + (phase is null ? "" : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"; recorded {recordedMs:F0} ms, settled {settledMs:F0} ms, timed {timedMs:F0} ms")
                + (rounds is { Said.Length: > 0 } ? " (" + rounds.Said + ")" : "")),
            tied, inPass: !replay.Step && !replay.HandsBack && !_limits.ReplayTiesAlone, step: replay.Step && !replay.HandsBack, tiedOut: tiedOut);
        return chosen;
    }

    // The timing events, made the first time a measurement needs them.
    private void MakeTuneEvents()
    {
        if (_tuneEvents.Start == IntPtr.Zero)
        {
            Check(cuEventCreate(out var start, 0), nameof(cuEventCreate));
            Check(cuEventCreate(out var end, 0), nameof(cuEventCreate));
            _tuneEvents = (start, end);
        }
    }

    // One run's time (ms) as a decoding step runs it, `run` on the operands `rotated` or a copy of them (rotated past the L2,
    // RotationCopies), `before` recorded before each run: a graph of the runs as MeasureReplayed records them, warmed by 3
    // replays and timed by the median of 5. NaN where there is no room for the copies or the recording fails. The caller
    // holds the measuring lock and the stream gate for writing.
    private float ReplayTime(Storage[] rotated, Action<Storage[]> run, Action? before)
    {
        var copies = RotationCopies(rotated, out CudaBlock? block);
        if (copies is null)
        {
            return float.NaN;
        }

        (IntPtr Executable, IntPtr Graph, List<Storage> Owned)? recorded = null;
        try
        {
            float once = TimeRuns(0, 1, _ =>
            {
                before?.Invoke();
                run(copies[0]);
            });
            int runs = (int)Math.Clamp(MathF.Ceiling(ReplayMs / Math.Max(once, 1e-4f)), 1, ReplayMaxRuns);
            runs = Math.Min(ReplayMaxRuns, (runs + copies.Length - 1) / copies.Length * copies.Length);
            recorded = RecordRuns(() =>
            {
                for (int r = 0; r < runs; r++)
                {
                    before?.Invoke();
                    run(copies[r % copies.Length]);
                }
            });
            if (recorded is not { } graph)
            {
                return float.NaN;
            }

            float Once()
            {
                Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
                Check(cuGraphLaunch(graph.Executable, _stream), nameof(cuGraphLaunch));
                Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
                Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
                Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
                return ms / runs;
            }

            for (int i = 0; i < 3; i++)
            {
                Once();
            }

            var times = new float[5];
            for (int i = 0; i < times.Length; i++)
            {
                times[i] = Once();
            }

            Array.Sort(times);
            return times[2];
        }
        finally
        {
            if (recorded is { } done)
            {
                cuGraphExecDestroy(done.Executable);
                cuGraphDestroy(done.Graph);
                done.Owned.ForEach(o => o.Release());
            }

            if (block is not null)
            {
                lock (_pool)
                {
                    ReturnDeviceBlockLocked(block);
                }
            }
        }
    }

    // The kernel a product's measurement runs before each timed run (Spacer), held from the measurement's start (the launch
    // right before the product, MeasuredFrom) through every measurement inside it (its sizes, its type's split), whose
    // own launches come between: null outside one.
    private Action? _measuredBefore;

    // Holds the launch right before now (where it is repeatable) as the spacer of the measurements made until the scope is
    // disposed, unless an outer measurement holds one already (MeasuredFrom: `using var from = MeasuredFrom();`).
    private MeasuredScope MeasuredFrom()
    {
        bool outer = _measuredBefore is null;
        if (outer)
        {
            _measuredBefore = Predecessor();
        }

        return new MeasuredScope(this, outer);
    }

    private readonly struct MeasuredScope(CudaBackend backend, bool outer) : IDisposable
    {
        public void Dispose()
        {
            if (outer)
            {
                backend._measuredBefore = null;
            }
        }
    }

    // A pass's kernel before a product's timed run (Tune's `before`): the step's own kernel before the product where it can
    // run again (Predecessor: a norm, the activation, attention; IQ1_S's 1x6144->2048 in 8 lanes x 16 warps timed after
    // a norm ran far faster than after the activation, its own neighbour, which the step's time matched); else the RMS
    // norm of x's m rows of k values (x its own gain) into scratch, as a step's products follow its norms and short
    // kernels; null where x's rows take no norm.
    private readonly KeptScratch _spacer = new();

    private Action? Spacer(Storage x, int m, int k)
    {
        if ((_measuredBefore ?? Predecessor()) is { } neighbour)
        {
            return neighbour;                                              // the product's own neighbour in the step
        }

        if (m <= 0 || k <= 0 || (long)m * k > int.MaxValue || x.Length < (long)m * k)
        {
            return null;
        }

        var scratch = _spacer.Get(this, m * k);
        return () => LaunchNorm(_k.RmsNormAffineF32, m, k, P(x), P(x), P(scratch), U(k), F(1e-6f), F(0f), U(m));
    }

    // The rotated operands and their copies ([copy][operand], copy 0 the operands themselves), as many sets as pass twice
    // the L2 the device reports with the operands (at most ReplayMaxCopies; one where the operands pass it alone, there
    // are none, or the device reports no L2): each copy its operand's words as stored, nothing widened, in one device block
    // (`block`, null where none; returned by the caller; the copies are views of it, never released). Null where there is
    // no room for the copies on the device (never system memory, where the runs' times would mislead).
    private Storage[][]? RotationCopies(Storage[] operands, out CudaBlock? block)
    {
        block = null;
        long words = 0;
        foreach (var o in operands)
        {
            words += (o.Length + 63) & ~63L;                               // each copy on 256 bytes
        }

        long twice = 2L * Math.Max(0, _limits.L2Bytes) / sizeof(float);
        int count = operands.Length == 0 || words == 0 ? 1 : (int)Math.Clamp((twice + words - 1) / words, 1, ReplayMaxCopies);
        var copies = new Storage[count][];
        copies[0] = operands;
        if (count == 1)
        {
            return copies;
        }

        long total = words * (count - 1);
        if (total > int.MaxValue || (block = TryDeviceBlock((int)total, 0, useCache: true)) is null)
        {
            return null;
        }

        ulong at = block.Pointer;
        for (int c = 1; c < count; c++)
        {
            copies[c] = new Storage[operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                var o = operands[i];
                var copy = new CudaStorage(this, at, o.Length);
                if (o.Typed)
                {
                    copy.SetType(o.Type, o.ElementCount);
                }

                Check(cuMemcpyDtoDAsync(at, P(o), (nuint)o.ByteLength, _stream), nameof(cuMemcpyDtoDAsync));
                copies[c][i] = copy;
                at += (ulong)(((o.Length + 63) & ~63L) * sizeof(float));
            }
        }

        return copies;
    }

    // Records `body`'s launches into a graph as BeginCapture and EndCapture do (the caller holds the stream gate for
    // writing): blocks freed while it records are the graph's (Owned) until it is destroyed. Null where the driver refuses
    // the recording or its instantiation.
    private (IntPtr Executable, IntPtr Graph, List<Storage> Owned)? RecordRuns(Action body)
    {
        lock (_pool)
        {
            if (_captureFree is not null)
            {
                return null;
            }

            _captureFree = new Stack<CudaBlock>?[SizeClasses.Count];
            _captureThread = Environment.CurrentManagedThreadId;
        }

        if (cuStreamBeginCapture(_stream, StreamCaptureModeRelaxed) != 0)
        {
            TakeCaptureBlocks().ForEach(o => o.Release());
            return null;
        }

        List<Storage> owned;
        IntPtr graph;
        try
        {
            body();
        }
        catch
        {
            owned = TakeCaptureBlocks();
            if (cuStreamEndCapture(_stream, out graph) == 0 && graph != IntPtr.Zero)
            {
                cuGraphDestroy(graph);
            }

            owned.ForEach(o => o.Release());
            throw;
        }

        owned = TakeCaptureBlocks();
        if (cuStreamEndCapture(_stream, out graph) != 0 || graph == IntPtr.Zero)
        {
            owned.ForEach(o => o.Release());
            return null;
        }

        if (cuGraphInstantiateWithFlags(out IntPtr executable, graph, 0) != 0)
        {
            cuGraphDestroy(graph);
            owned.ForEach(o => o.Release());
            return null;
        }

        return (executable, graph, owned);
    }

    // What Tune returns without measuring: the formula's choice with IDRAK_AUTOTUNE=0, a choice measured before or read
    // from the cache file (when one of `candidates`), the only candidate, or the formula's choice while nothing can be
    // measured. False when Tune would measure: per-token callers ask this first and prepare the candidates' runs (their
    // closures, scratch memory) only then.
    // `widen`: a stored product whose measurement costs more than the work it tunes (RowsLending) lends its rows class from
    // the nearest measured one this many times as far (NearestTunedLocked); 0 for every other choice.
    private bool TryTuned(TuneKey key, ReadOnlySpan<int> candidates, int fallback, out int choice, double widen = 0)
    {
        choice = fallback;
        if (!Autotune)
        {
            return true;                                                   // IDRAK_AUTOTUNE=0: the formulas only
        }

        lock (_tuned)
        {
            if (KnownLocked(key, out int known))
            {
                bool saved = false;
                if (PassRetimes.IsCode(known, out int index))
                {
                    known = RetimedUseLocked(index, ref saved);            // a tie re-timed in the pass: its turn's lane
                }
                else if (StepRetimes.IsCode(known, out int stepSet) && _steps.Holds(stepSet))
                {
                    known = StepUseLocked(stepSet);                        // a tie re-timed in the decoding step: its turn's lane
                }
                else if (StepRetimes.IsPassCode(known, out int passSet) && _passSets.Holds(passSet))
                {
                    known = PassUseLocked(passSet);                        // a tie re-timed over whole prompt passes: its turn's lane
                }

                choice = candidates.Contains(known) ? known : fallback;    // another shape of the class may offer other candidates
                if (saved)
                {
                    SaveTuningAside();                                     // the pass's re-timed ties decided, outside the pass
                }

                return true;
            }

            if (candidates.Length > 1 && TryPersistedLocked(key, candidates, out int kept))
            {
                choice = kept;
                if (TakePersistedLocked(key, candidates, kept, out int held) && held != kept)
                {
                    // A tie an earlier process left open, re-opened here: this first use takes its turn.
                    bool saved = false;
                    choice = PassRetimes.IsCode(held, out int index) ? RetimedUseLocked(index, ref saved)
                        : StepRetimes.IsCode(held, out int stepSet) && _steps.Holds(stepSet) ? StepUseLocked(stepSet)
                        : StepRetimes.IsPassCode(held, out int passSet) && _passSets.Holds(passSet) ? PassUseLocked(passSet) : kept;
                    choice = candidates.Contains(choice) ? choice : kept;
                    if (saved)
                    {
                        SaveTuningAside();
                    }
                }

                return true;
            }

            if (candidates.Length > 1 && NearestTunedLocked(key, candidates, widen, out int lent))
            {
                LendLocked(key, lent);
                choice = lent;
                return true;
            }
        }

        if (candidates.Length <= 1)
        {
            choice = candidates.Length == 1 ? candidates[0] : fallback;
            return true;
        }

        return !CanMeasure;
    }

    // Times `list` (after the warm-up) and keeps the choice. `flush`: the address of `flushFloats` floats (and one more for
    // the sum) read before each timed run, or 0 for warm timings.
    private int Measure(TuneKey key, int[] list, int formula, Action<int> run, ulong flush, int flushFloats, Action<int, int>? part = null, int parts = 0,
        Action? before = null, bool pass = false, List<int>? tiedOut = null)
    {
        // Each candidate is timed as it runs in practice, several launches back to back (as many as take about 0.2 ms,
        // at most 16): a launch timed alone misses how splits overlap with the work around them. First the candidates
        // run in turns until the CUDA device's speed has settled (TuneTiming.Warm: an idle CUDA device, laptops above all, runs the first
        // milliseconds at a fraction of its clocks); then each is timed in pairs with the formula's choice over
        // TuneTiming.Rounds rounds and the medians of the pair ratios are compared (TuneTiming.Choose), so neither a clock
        // that still changes nor one lucky or unlucky timing decides. Cold (flush != 0): each run is timed alone, after
        // the read that empties the L2 cache.
        var repeats = new int[list.Length];
        float[]? runMs = null;                                             // each candidate's latest run time (whole runs only)
        var medians = LogTuning ? new float[list.Length] : null;
        var confirmation = LogTuning ? new float[1] : null;

        // A tie (whatever its lanes' launches): re-timed head to head here, and where the choice is a prompt's, timed cold one
        // product at a time, and the caller asks it once a use (`pass`), re-timed again in the real pass (PassRetimes: the
        // winner here runs until the pass decides, and where it cannot).
        var tied = new List<int>();
        bool inPass = pass && flush != 0 && (part is null || parts <= 0);
        int chosen;
        TuneRounds? rounds = null;                                         // the timed rounds, from their start
        BeginTiming();
        try
        {
            TuneTiming.Warm(() =>
            {
                Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
                foreach (int candidate in list)
                {
                    run(candidate);
                }

                Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
                Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
                Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
                return ms;
            });

            if (part is not null && parts > 0)
            {
                var runs = Enumerable.Range(0, parts).Select(i => (Action<int>)(c => part(c, i))).ToArray();
                var partRepeats = new int[list.Length, parts];
                for (int c = 0; c < list.Length; c++)
                {
                    for (int i = 0; i < parts; i++)
                    {
                        partRepeats[c, i] = TimingRepeats(TimeRuns(list[c], 1, runs[i], flush, flushFloats), flush != 0);
                    }
                }

                float Geometric(int c)
                {
                    double logs = 0;
                    for (int i = 0; i < parts; i++)
                    {
                        logs += Math.Log(Math.Max(TimeRuns(list[c], partRepeats[c, i], runs[i], flush, flushFloats) / partRepeats[c, i], 1e-9f));
                    }

                    return (float)Math.Exp(logs / parts);
                }

                rounds = TuneRounds.Settings();
                chosen = list[TuneTiming.Choose(list, formula, Geometric, medians: medians, confirmation: confirmation, tied: tied, stop: rounds)];
            }
            else
            {
                for (int c = 0; c < list.Length; c++)
                {
                    repeats[c] = TimingRepeats(TimeRuns(list[c], 1, run, flush, flushFloats, before), flush != 0);
                }

                runMs = new float[list.Length];
                rounds = TuneRounds.Settings();
                chosen = list[TuneTiming.Choose(list, formula, c => runMs[c] = TimeRuns(list[c], repeats[c], run, flush, flushFloats, before) / repeats[c], medians: medians,
                    confirmation: confirmation, tied: tied, stop: rounds)];
            }
        }
        finally
        {
            Volatile.Write(ref _timingThread, 0);                   // the timing ends
        }

        // The winner's latest run time (a whole run, not a part's): a whole-pass set's share test reads it (PassSpread).
        float chosenMs = runMs is null ? float.NaN : runMs[Array.IndexOf(list, chosen)];
        KeepMeasured(key, list, formula, chosen, medians, confirmation,
            $"{(flush != 0 ? "cold L2" : "warm")}{(flush != 0 && before is not null ? ", each run after a norm" : "")}{(parts > 0 ? $", geometric mean of {parts} parts" : "")}{(rounds is { Said.Length: > 0 } ? "; " + rounds.Said : "")}",
            tied, inPass, tiedOut: tiedOut, runMs: chosenMs);
        return chosen;
    }

    // Keeps a measured choice (this backend's own), logs it (IDRAK_TUNE_LOG: `how` it was timed, each candidate's median
    // ratio to the formula's choice) and saves the choices. `tied`: the tie set's indices in `list`, re-timed head to head
    // already (TuneTiming.Choose: `chosen` its winner, first); where `inPass`, re-timed again in the pass (the record holds
    // the set's code until the pass decides; `chosen` runs and is saved until then, and stands where the pass cannot).
    // With IDRAK_TUNE_BUSY, a measurement made while the device was busy is refused: its choice used in this process only
    // (lent: never saved), and BusyRetried measures it again.
    // `runMs`: the winner's run time from the measurement (NaN: not known), which a whole-pass set's share test reads.
    private void KeepMeasured(TuneKey key, int[] list, int formula, int chosen, float[]? medians, float[]? confirmation, string how, List<int>? tied = null,
        bool inPass = false, bool step = false, List<int>? tiedOut = null, float runMs = float.NaN)
    {
        string? busy = CalibrateAfter();
        bool retimed = false, wholePasses = false;
        lock (_tuned)
        {
            if (busy is null && !_shortNow)
            {
                int value = chosen;
                if (step && tied is { Count: > 1 } && !_limits.ReplayTiesAlone)
                {
                    value = OpenStepLocked(key, [.. tied.Select(i => list[i])]);   // the real decoding step decides
                    retimed = value != chosen;
                }
                else if (inPass && tied is { Count: > 1 })
                {
                    // Over whole prompt passes where a text generator marks them, else by its uses' segments in the pass.
                    value = OpenPassLocked(key, [.. tied.Select(i => list[i])], runMs) ?? OpenRetimeLocked(key, [.. tied.Select(i => list[i])]);
                    retimed = value != chosen;
                    wholePasses = StepRetimes.IsPassCode(value, out _);
                }

                _tuned[key] = value;
                _imported?.Remove(key);                                    // measured here: this backend's own
            }
            else
            {
                LendLocked(key, chosen);
            }

            MeasuredCount++;
            _passMeasured |= _passOpen;                                    // a measurement inside a prompt's pass: not timed
        }

        // The tie handed back to a caller that settles it itself, where no re-time in the real pass or step takes it.
        if (tiedOut is not null && tied is { Count: > 1 } && !retimed)
        {
            tiedOut.Clear();
            tiedOut.AddRange(tied.Select(i => list[i]));
        }

        if (LogTuning && medians is not null)                              // medians are kept for a step's band too
        {
            var launches = _candidateLaunches is { } l && l.Length == list.Length ? l : null;
            string where = !retimed ? inPass || step ? " (no place to re-time it in the pass or step)" : ""
                : step && !_limits.ReplayTiesAlone ? ", then in the decoding step" : wholePasses ? ", then over whole prompt passes" : ", then in the pass";
            Console.Error.WriteLine($"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} ({how}): " +
                string.Join(", ", list.Select((c, i) => $"{c}={medians[i]:F3}")) + $" (time / formula {(formula >= 0 ? list[formula] : list[0])}'s)" +
                (float.IsNaN(confirmation![0]) ? "" : $", timed again {confirmation[0]:F3}") + (launches is null ? "" : ", launches " + string.Join(" ", launches)) +
                (tied is not { Count: > 1 } ? "" : $", tie {string.Join(" ", tied.Select(i => list[i]))} re-timed head to head{where}") +
                $" -> {chosen}");
        }

        _refusedNow = busy is not null;
        if (busy is not null)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune busy {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}: {busy}; attempt {_busyAttempt + 1} of {_busyAttempts}, ") +
                (_busyAttempt + 1 < _busyAttempts ? "measured again" : "kept in this process only, not saved"));
            return;
        }

        if (_shortNow)
        {
            if (LogTuning)
            {
                Console.Error.WriteLine($"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F}: measured without {string.Join(", ", _droppedNow ?? [])} (their memory did not fit) -> {chosen}, kept in this process only, not saved");
            }

            return;
        }

        SaveTuning();
    }

    // IDRAK_TUNE_BUSY: a calibration timed as a measurement starts and as it ends, the sum kernel reading a fixed block of
    // twice the L2 (the median of 3 timings), against its idle time (the median of 9 after the warm-up, at the first
    // measurement); past three times its idle spread (at least 3 %) the device was busy. Past the limit at the start, the
    // device is kept reading the block until it is back within it, at most SettleMs (after a model's load the clocks stay
    // low through small kernels: a plateau TuneTiming.Warm's settled test can take for settled).
    private readonly KeptScratch _calibration = new();
    private float _calibrationIdle = float.NaN, _calibrationLimit, _calibrationStart = float.NaN;
    private long _calibratedAt;
    private const double SettleMs = 2000;

    private void CalibrateBefore()
    {
        if (!BusyCheck)
        {
            return;
        }

        var waited = Stopwatch.StartNew();
        float start = CalibrationTime();
        while (TuneTiming.Busy(start, start, _calibrationIdle, _calibrationLimit) && waited.Elapsed.TotalMilliseconds < SettleMs)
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

        bool held = _streamGate.IsReadLockHeld || _streamGate.IsWriteLockHeld;
        if (!held)
        {
            _streamGate.EnterReadLock();
        }

        try
        {
            float end = CalibrationTime(), start = float.IsNaN(_calibrationStart) ? end : _calibrationStart;
            return TuneTiming.Busy(start, end, _calibrationIdle, _calibrationLimit)
                ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"calibration {start:F1} us at the start, {end:F1} at the end against {_calibrationIdle:F1} idle (+{100 * (Math.Max(start, end) / _calibrationIdle - 1f):F1} % past +{100 * _calibrationLimit:F1} %)")
                : null;
        }
        finally
        {
            _calibrationStart = float.NaN;
            if (!held)
            {
                _streamGate.ExitReadLock();
            }
        }
    }

    // The calibration's time (us): the median of 3 (the idle time and limit measured first, at the first call; a warm-up
    // first after a pause of BusyMs).
    private float CalibrationTime()
    {
        long floats = L2FlushFloats(_limits.L2Bytes);
        if (floats <= 0 || floats >= int.MaxValue)
        {
            return float.NaN;
        }

        var block = P(_calibration.Get(this, (int)floats + 1));
        MakeTuneEvents();
        uint blocks = (uint)Math.Min((floats + _shapes.BlockSize - 1) / _shapes.BlockSize, Math.Max(1, _multiprocessors) * 8);
        float Once()
        {
            // A lead read first, untimed: the timed one is launched while it runs, so a host that launches late does not
            // leave the device idle inside the timing; only the device's own speed is timed.
            Launch(_sum, blocks, 1, (uint)_shapes.BlockSize, 1, block, block + (ulong)floats * sizeof(float), block, U((int)floats), F(0f));
            Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
            Launch(_sum, blocks, 1, (uint)_shapes.BlockSize, 1, block, block + (ulong)floats * sizeof(float), block, U((int)floats), F(0f));
            Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
            Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
            Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
            return 1000f * ms;
        }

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
        else if (Stopwatch.GetElapsedTime(Volatile.Read(ref _calibratedAt)).TotalMilliseconds >= BusyMs)
        {
            TuneTiming.Warm(() => Once() / 1000f);
        }

        var times = new float[3];
        for (int i = 0; i < times.Length; i++)
        {
            times[i] = Once();
        }

        Volatile.Write(ref _calibratedAt, Stopwatch.GetTimestamp());
        Array.Sort(times);
        return times[1];
    }

    // Whether candidates can be timed now: not inside another measurement, not while the profiler runs or a graph is
    // being recorded, nor while a hold is on measuring (the device's proof: Backend.HoldMeasurements).
    private bool CanMeasure => Autotune && !Timing && _profile is null && _captureFree is null && Volatile.Read(ref _captureThread) == 0 && !MeasurementsHeld;

    // Milliseconds of `count` runs of one candidate, measured with events on the work stream: back to back, or with
    // `flush` (cold), each run alone after a read of `flushFloats` floats there (the read not timed).
    private float TimeRuns(int candidate, int count, Action<int> run, ulong flush = 0, int flushFloats = 0, Action? before = null)
    {
        if (flush != 0)
        {
            uint blocks = (uint)Math.Min((flushFloats + _shapes.BlockSize - 1) / _shapes.BlockSize, Math.Max(1, _multiprocessors) * 8);
            float total = 0f;
            for (int i = 0; i < count; i++)
            {
                Launch(_sum, blocks, 1, (uint)_shapes.BlockSize, 1, flush, flush + (ulong)flushFloats * sizeof(float), flush, U(flushFloats), F(0f));   // a read: the sums land in the flushed block
                Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
                before?.Invoke();
                run(candidate);
                Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
                Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
                Check(cuEventElapsedTime(out float once, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
                total += once;
            }

            return total;
        }

        Check(cuEventRecord(_tuneEvents.Start, _stream), nameof(cuEventRecord));
        for (int i = 0; i < count; i++)
        {
            run(candidate);
        }

        Check(cuEventRecord(_tuneEvents.End, _stream), nameof(cuEventRecord));
        Check(cuEventSynchronize(_tuneEvents.End), nameof(cuEventSynchronize));
        Check(cuEventElapsedTime(out float ms, _tuneEvents.Start, _tuneEvents.End), nameof(cuEventElapsedTime));
        return ms;
    }

    // Split counts to try where any count works (chunks of k need no particular alignment): 1, 2, 3, 4, 6, 8, 12, ...
    // up to `max` (the measured best on prompt-sized products was often 3 or 6).
    internal static int[] SplitCounts(int max)
    {
        Span<int> values = stackalloc int[64];                            // 12 counts up to 64, 58 up to 2^29
        return values[..SplitCounts(max, values)].ToArray();
    }

    // The same into `values` (SplitCountsLength long, enough for any max up to 64), without allocating; returns how many.
    internal static int SplitCounts(int max, Span<int> values)
    {
        int count = 0;
        for (int s = 1; s <= Math.Max(1, max); s *= 2)
        {
            values[count++] = s;
            if (s >= 2 && s + s / 2 <= max)
            {
                values[count++] = s + s / 2;
            }
        }

        return count;
    }

    // Room for the split counts up to 64 (12 of them) and one more value (DecodeSplit adds the formula's).
    internal const int SplitCountsLength = 16;

    // Runs `body` with a device scratch block of `floats` (its address), then frees it; false when there is no room (the
    // caller then keeps the formula). Never falls back to system memory, where timings would mislead.
    private bool WithScratch(long floats, Action<ulong> body)
    {
        if (floats <= 0 || floats > int.MaxValue)
        {
            return false;
        }

        if (TryDeviceBlock((int)floats, 0, useCache: true) is not { } block)
        {
            return false;
        }

        try
        {
            body(block.Pointer);
        }
        finally
        {
            lock (_pool)
            {
                ReturnDeviceBlockLocked(block);
            }
        }

        return true;
    }
}
