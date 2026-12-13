// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// The products of stored weights on CUDA: the described lane (PtxKernels.Typed.cs), which reads any type from its
// description alone (TypeDescription), its variants measured once per shape (Tune).
internal sealed unsafe partial class CudaBackend
{
    // The modules' loading lock, and why the last one did not load (diagnostics).
    private readonly Lock _typedLock = new();

    /// <summary>Why the last described module did not load, or null (diagnostics).</summary>
    internal string? TypedUnavailableReason { get; private set; }

    // Stored weights: the described lane's product.
    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (StoredRouted(x, weight, y, m, n, k))
        {
            return;
        }

        base.StoredMatMulKernel(x, weight, y, m, n, k);
    }

    // The kernel adding a product's k splits in split order (PtxKernels.SplitSum), loaded on first use.
    private IntPtr _splitSum;

    private IntPtr SplitSum()
    {
        if (_splitSum != IntPtr.Zero)
        {
            return _splitSum;
        }

        lock (_typedLock)
        {
            if (_splitSum == IntPtr.Zero)
            {
                var (name, source) = PtxKernels.SplitSum();
                _splitSum = LoadDynamicModule(name, [name], source, static _ => 0, out string? reason) is { } kernels ? kernels[name]
                    : throw new CudaException($"The described lane's split sum did not load: {reason}");
            }

            return _splitSum;
        }
    }

    // ------------------------------------------------------------------ the described lane (any type read from its description)

    /// <summary>
    /// The described lane's plan of <paramref name="description"/> (compiled once and held by the description, in its CUDA
    /// plan slot: <see cref="CudaTypePlan"/>), or null where it does not read it.
    /// </summary>
    /// <remarks>Null too where this device's proof refused the type (<see cref="RefuseType"/>).</remarks>
    internal DescribedPlan? DescribedOf(TypeDescription? description) =>
        description is not null && CudaTypePlan.Of(description) is { Plan: { } plan } typePlan && !Kept(typePlan).Refused ? plan : null;

    /// <summary>The rate this device reads the type at, kept in the type's CUDA plan for this device (CudaTypePlan's Rate).</summary>
    public override double ReadRate(TypeDescription description, Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var kept = Kept(CudaTypePlan.Of(description));
        return kept.Rate ??= measure();
    }

    /// <summary>The described lane no longer reads <paramref name="description"/> on this device (its proof refused it): its products go through the host.</summary>
    public override bool RefuseType(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var typePlan = CudaTypePlan.Of(description);
        if (typePlan.Plan is null)
        {
            return false;
        }

        Kept(typePlan).Refused = true;
        return true;
    }

    /// <summary>Why the described lane does not read <paramref name="description"/>, or null where it does (diagnostics, tests).</summary>
    internal static string? DescribedReason(TypeDescription? description) =>
        description is null ? "the weight has no description" : CudaTypePlan.Of(description).Reason;

    // What this backend keeps of a type, in the type's plan: its device's part (the device's own backend, by ordinal), or a
    // part of its own (a separate backend, whose modules go when it is disposed), which the plan holds for it until then.
    private CudaTypePlan.OnDevice Kept(CudaTypePlan plan)
    {
        if (!_separate && plan.On(_ordinal) is { } own)
        {
            return own;
        }

        var kept = plan.Separate(this, out bool added);
        if (added)
        {
            lock (_keptPlans)
            {
                _keptPlans.Add(plan);
            }
        }

        return kept;
    }

    // The plans holding a part of this separate backend's own: each forgets it when the backend is disposed.
    private readonly List<CudaTypePlan> _keptPlans = [];

    private void ForgetKeptPlans()
    {
        lock (_keptPlans)
        {
            foreach (var plan in _keptPlans)
            {
                plan.Forget(this);
            }

            _keptPlans.Clear();
        }
    }

    // A plan's kernels for rows of one alignment: the rows products (by DescribedRowCounts; zero where the plan has no rows
    // lanes: DescribedPlan.RowsReason), the tensor-core product (zero where the module has none), the widening of x (a wide
    // plan's): zero where the module has none. Each kernel the generator made (PtxKernels.DescribedKernel: its name, role,
    // place, parameters and dynamic shared memory) resolved from the loaded module in the order made, into its role's slot;
    // all published together once resolved.
    private sealed class DescribedFunctions
    {
        public DescribedFunctions(LoadedModule module, PtxKernels.DescribedKernel[] kernels, int carveout)
        {
            int few = 0;
            foreach (int rows in PtxKernels.DescribedRowCounts)
            {
                few += rows <= PtxKernels.TypedGemvRows[^1] ? 1 : 0;
            }

            (Rows, RowsDirect) = (new IntPtr[PtxKernels.DescribedRowCounts.Length], new IntPtr[PtxKernels.DescribedRowCounts.Length]);
            (RowsMany, RowsManyDirect, RowsGated, RowsAddNorm) = (new IntPtr[few], new IntPtr[few], new IntPtr[few], new IntPtr[few]);
            (Mma, HalfMma) = (new IntPtr[PtxKernels.NarrowTiles.Length], new IntPtr[PtxKernels.NarrowTiles.Length]);
            Narrow = new IntPtr[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants];
            Tile = new IntPtr[PtxKernels.DescribedTiles.Length];
            foreach (var kernel in kernels)
            {
                IntPtr function = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                switch (kernel.Role)
                {
                    case PtxKernels.DescribedRole.Rows: Rows[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.RowsDirect: RowsDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.RowsMany: RowsMany[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.RowsManyDirect: RowsManyDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.RowsGated: RowsGated[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.RowsAddNorm: RowsAddNorm[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Mma: Mma[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Pack: Pack = function; break;
                    case PtxKernels.DescribedRole.HalfMma: HalfMma[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.HalfPack: HalfPack = function; break;
                    case PtxKernels.DescribedRole.Widen: Widen = function; break;
                    case PtxKernels.DescribedRole.Gather: Gather = function; break;
                    case PtxKernels.DescribedRole.Quant: Quant = function; break;
                    case PtxKernels.DescribedRole.Int: Int = function; break;
                    case PtxKernels.DescribedRole.Narrow: Narrow[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Tile: Tile[kernel.Index] = function; break;
                    default: throw new CudaException($"{kernel.Name}: a described kernel of no lane's role ({kernel.Role})");
                }
            }

            All = [.. module.Resolved];
            module.Publish();                                       // before the first launch
        }

        public IntPtr[] Rows { get; }

        // The same reading the weights where they lie (no staging; rows of whole pattern blocks).
        public IntPtr[] RowsDirect { get; }

        // The same over a group of 2 or 3 weights sharing x in one launch (few rows: DescribedRowCounts up to 8), staged or
        // reading the weights where they lie.
        public IntPtr[] RowsMany { get; }

        public IntPtr[] RowsManyDirect { get; }

        // The fused few-row variants (DescribedRowCounts up to 8; zero where the module has none: its shared memory past the
        // device's): the gate/up pair's act(gate) · up, a product's residual + y and its RMS norm.
        public IntPtr[] RowsGated { get; }

        public IntPtr[] RowsAddNorm { get; }

        public IntPtr[] Mma { get; }

        // x packed to bfloat16 pairs for the tensor-core product (zero where the module has none).
        public IntPtr Pack { get; }

        // The float16 tensor-core product and its packing of x (zero where the module has none: values not all float16).
        public IntPtr[] HalfMma { get; }

        public IntPtr HalfPack { get; }

        public IntPtr Widen { get; }

        // A whole-byte integer code's integer product and x's rounding to int8 (zero where the module has none).
        public IntPtr Quant { get; }

        public IntPtr Int { get; }

        // The integer product over narrow codes, [shape · NarrowVariants + variant] (zero where the module has none).
        public IntPtr[] Narrow { get; }

        // The float tile (a plain float weight's prompts: PtxKernels.DescribedTile), a tile shape each (zero where the module has none).
        public IntPtr[] Tile { get; }

        // The blocks of a stream-k narrow kernel resident at once ([shape · NarrowVariants + variant]; 0 until read, at the
        // split the kernel is loaded with: a lane's own split may hold fewer, and its grid's extra blocks then wait their
        // turn, as a tile's last block adds the partials and none waits for another).
        public int[] NarrowResident { get; } = new int[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants];

        // The stored lookup: a table's rows read through the plan (zero where the module has none: its shared memory past the device's).
        public IntPtr Gather { get; }

        // Every kernel of the module, in the order resolved.
        public IntPtr[] All { get; }

        // The generation module's kernels (GenerationOf: loaded the first time a few-row product asks), null where none
        // loads; GenerationTried once it was asked (written after Generation).
        public GenerationFunctions? Generation { get; set; }

        public bool GenerationTried
        {
            get => Volatile.Read(ref _generationTried);
            set => Volatile.Write(ref _generationTried, value);
        }

        private bool _generationTried;

        // The experts' module's kernels (ExpertsOf, CudaBackend.Experts.cs: loaded the first time a mixture of experts kept
        // as stored asks), null where none loads; ExpertsTried once it was asked (written after Experts).
        public ExpertFunctions? Experts { get; set; }

        // The gain-rows kernel (GainRowsOf, CudaBackend.Inference.cs: a norm's gain kept as stored in a type of blocks), 0
        // where it does not load; GainRowsTried once it was asked (written after GainRows).
        public IntPtr GainRows { get; set; }

        public bool GainRowsTried
        {
            get => Volatile.Read(ref _gainRowsTried);
            set => Volatile.Write(ref _gainRowsTried, value);
        }

        private bool _gainRowsTried;

        public bool ExpertsTried
        {
            get => Volatile.Read(ref _expertsTried);
            set => Volatile.Write(ref _expertsTried, value);
        }

        private bool _expertsTried;
    }

    // A plan's generation module (PtxKernels.DescribedGenerationModule) for rows of one alignment: the rows product's dp4a
    // and decode forms by the few rows' counts (DescribedRowCounts up to TypedGemvRows' last), staged and reading the
    // weights where they lie (zero where it has none), and x's rounding where the described module has none; each kernel
    // resolved in the order made into its role's slot.
    private sealed class GenerationFunctions
    {
        public GenerationFunctions(LoadedModule module, PtxKernels.DescribedKernel[] kernels, int carveout, bool converts)
        {
            int few = 0;
            foreach (int rows in PtxKernels.DescribedRowCounts)
            {
                few += rows <= PtxKernels.TypedGemvRows[^1] ? 1 : 0;
            }

            (Dot, DotDirect, Decode, DecodeDirect) = (new IntPtr[few], new IntPtr[few], new IntPtr[few], new IntPtr[few]);
            foreach (var kernel in kernels)
            {
                IntPtr function = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                switch (kernel.Role)
                {
                    case PtxKernels.DescribedRole.Dot: Dot[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.DotDirect: DotDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Decode: Decode[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.DecodeDirect: DecodeDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Quant: Quant = function; break;
                    default: throw new CudaException($"{kernel.Name}: a generation kernel of no lane's role ({kernel.Role})");
                }
            }

            Converts = converts;
            All = [.. module.Resolved];
            module.Publish();                                       // before the first launch
        }

        public IntPtr[] Dot { get; }

        public IntPtr[] DotDirect { get; }

        public IntPtr[] Decode { get; }

        public IntPtr[] DecodeDirect { get; }

        // x rounded to int8 (DescribedQuant), where the described module has none.
        public IntPtr Quant { get; }

        // Whether the decode form converts e2m1 pairs (else the table's int8s by byte permutes).
        public bool Converts { get; }

        public IntPtr[] All { get; }
    }

    // The generation module of a plan's kernels for rows of `align` (DescribedFunctions.Generation), loaded once: the text
    // of the device's own features, then (where it does not load) without the float4 conversion, then plain (no feature:
    // the decode form by byte permutes alone); null where no form reads the plan or none loads. KernelPaths says which.
    private GenerationFunctions? GenerationOf(DescribedPlan plan, int align, bool pairs, DescribedFunctions functions)
    {
        if (functions.GenerationTried)
        {
            return functions.Generation;
        }

        lock (_typedLock)
        {
            if (functions.GenerationTried)
            {
                return functions.Generation;
            }

            string name = PtxKernels.DescribedModuleName(plan, align, pairs) + "_generation";
            string? specific = _limits.SpecificTarget;
            var features = _limits.Features;
            GenerationFunctions? loaded = null;
            string? reason = null;
            ReadOnlySpan<CudaFeatures> ways = features == CudaFeatures.None ? [features]
                : (features & CudaFeatures.ConvertFloat4) != 0 ? [features, features & ~CudaFeatures.ConvertFloat4, CudaFeatures.None] : [features, CudaFeatures.None];
            foreach (var tried in ways)
            {
                if (!PtxKernels.DotReads(plan, tried) && !PtxKernels.DecodeReads(plan, tried, specific))
                {
                    continue;
                }

                var (kernels, source) = PtxKernels.DescribedGenerationModule(plan, align, pairs, _limits.SharedPerBlockOptin, tried, specific, functions.Quant == 0);
                if (kernels.Length == 0)
                {
                    continue;
                }

                if (BelowTarget(PtxKernels.DeclaredTarget(source)) is { } below)
                {
                    reason = below;
                    continue;
                }

                if (LoadModuleText(name, source, out reason) is { } module)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        loaded = new GenerationFunctions(module, kernels, Carveout(plan), PtxKernels.DecodeConverts(plan, tried, specific));
                    }
                    catch (CudaException e)
                    {
                        reason = $"{name}: {e.Message}";
                    }
                }

                if (loaded is not null)
                {
                    if (tried != features)
                    {
                        KeepPath($"{name}: {(tried == CudaFeatures.None ? "plain, no feature" : "without the float4 conversion")} (its features' text did not load: {reason})");
                    }

                    break;
                }

                if (tried == features)
                {
                    KeepFailure($"{name}: its features' text did not load: {reason}");
                }
            }

            functions.Generation = loaded;
            functions.GenerationTried = true;
            return loaded;
        }
    }

    // A wide plan's x widened to float64 (a call's, in queue order).
    private readonly KeptScratch _describedWide = new();

    private DescribedFunctions? Described(DescribedPlan plan, int align, bool pairs) =>
        Kept(plan.Owner!).TryFunctions(align, pairs, out var functions) ? (DescribedFunctions?)functions : LoadDescribed(plan, align, pairs);

    // The split of each SM's L1 and shared memory (OneCarveout: the percent of it shared memory, -1 the driver's own) a
    // lane prefers, measured per lane at the lane's own shape (LaneCarveout), else its candidates' first, which the type's
    // kernels are loaded with. The candidates are both ends and the driver's own, the description ordering them only: the
    // most L1 first where its codes are read through a table in global memory (DescribedPlan.BookGlobal, a word a code
    // through L1: IQ1_S's grid, whose step's products ran far slower in the most shared memory), else the most shared
    // memory first (the staged products and the tensor cores' tiles hold their blocks in it; Q4_K's decoding ran slower
    // in the most L1). One split a type, timed on its first decoding product, applied to all its kernels before: K12's
    // segment C replays showed IQ1_S's decoding far slower with the most shared memory on all its plans and faster with
    // the most L1 on its helper plans alone, and the 16-bit types' prompts slower in the fills where the type's split,
    // timed once on one row at the low clocks after a model's load, came out the most L1.
    private static int[] CarveoutCandidates(DescribedPlan plan) => plan.BookGlobal ? [0, 100, -1] : [100, 0, -1];

    // The split the type's kernels are loaded with: the candidates' first (a lane's own split is given to it as launched).
    private static int Carveout(DescribedPlan plan) => CarveoutCandidates(plan)[0];

    // The key of the split of the lane chosen at `key` (a key of its own: the lane key's variant · 100000 + 90000 + the lane).
    private static TuneKey LaneCarveoutKey(TuneKey key, int lane) => key with { Variant = key.Variant * 100000 + 90000 + lane };

    // The split of the lane chosen at `key`, measured at the key's own shape as the lane was (cold for a prompt, replayed as
    // a step runs it): `run` runs the chosen lane with every launch of it given the split being timed, `runOn` the same on
    // rotated weights. K12's stage 2 measured it against the type's one split (a lower prompt regret, and none of the
    // 16-bit types' slow prompts the one split gave). The split is a function's attribute: each launch of a lane sets
    // it (LaunchGrid), so a kernel shared by shapes takes each shape's own as it is launched; a replay's graphs get it
    // before each replay (Replayed.Prepare).
    private int LaneCarveout(TuneKey key, DescribedPlan plan, int lane, int m, Action run, Action<Storage[]>? runOn, Storage[] rotated, Action? spacer)
    {
        var candidates = CarveoutCandidates(plan);
        var carveKey = LaneCarveoutKey(key, lane);
        if (TryTuned(carveKey, candidates, candidates[0], out int known))
        {
            return known;
        }

        var functions = new List<IntPtr>();
        void Under(int carveout, Action body)
        {
            var (was, list) = (t_laneCarveout, t_carveFunctions);
            (t_laneCarveout, t_carveFunctions) = (carveout, functions.Count == 0 ? functions : null);   // the lane's kernels, from its first run
            try
            {
                body();
            }
            finally
            {
                (t_laneCarveout, t_carveFunctions) = (was, list);
            }
        }

        var replay = runOn is null ? null : ProductReplay(rotated, (c, w) => Under(c, () => runOn(w)), spacer, m);
        if (replay is not null)
        {
            replay = replay with { Prepare = c => functions.ForEach(f => OneCarveout(f, c)) };
        }

        return Tune(carveKey, candidates, candidates[0], c => Under(c, run), cold: true, before: spacer, replay: replay, inPass: true);
    }

    // Whether the split of the lane chosen at `key` is known (measured or read), and it.
    private bool LaneCarveoutKnown(TuneKey key, DescribedPlan plan, int lane, out int carveout)
    {
        var candidates = CarveoutCandidates(plan);
        return TryTuned(LaneCarveoutKey(key, lane), candidates, candidates[0], out carveout);
    }

    // Runs `body` with every launch given `carveout` (NoCarveout: as it is). One overload only: a second one taking an
    // Action, called with `() => done = body()`, bound back to this one (the lambda is a Func<bool>) and recursed until the
    // stack overflowed (K11's dc0bae97).
    internal static bool WithLaneCarveout(int carveout, Func<bool> body)
    {
        if (carveout == NoCarveout)
        {
            return body();
        }

        int was = t_laneCarveout;
        t_laneCarveout = carveout;
        try
        {
            return body();
        }
        finally
        {
            t_laneCarveout = was;
        }
    }

    // The split given to the launches being made now (NoCarveout: none; tests).
    internal static int LaneCarveoutNow => t_laneCarveout;

    // The split for the launches being made (NoCarveout: none), and the kernels launched under it (a replay's Prepare).
    internal const int NoCarveout = int.MinValue;

    [ThreadStatic]
    private static int t_laneCarveoutStore;

    // Stored offset so that a thread's default (0) reads as NoCarveout.
    private static int t_laneCarveout
    {
        get => t_laneCarveoutStore == 0 ? NoCarveout : t_laneCarveoutStore - 2;
        set => t_laneCarveoutStore = value == NoCarveout ? 0 : value + 2;
    }

    [ThreadStatic]
    private static List<IntPtr>? t_carveFunctions;
    [MethodImpl(MethodImplOptions.NoInlining)]
    private DescribedFunctions? LoadDescribed(DescribedPlan plan, int align, bool pairs)
    {
        lock (_typedLock)
        {
            var kept = Kept(plan.Owner!);
            if (kept.TryFunctions(align, pairs, out var known))
            {
                return (DescribedFunctions?)known;
            }

            // The module of the device's own features (CudaDeviceLimits.Features): its tensor-core kernels only where the
            // device has their kinds, cp.async copies only where it has them (else loads and stores), its target the least
            // those need (sm_80, else sm_50 as the main module's): the rows product and the lookup run on every device.
            // A module that does not load so loads plain (no feature: the rows product and the lookup, synchronous copies, PTX
            // 6.0 and sm_50 at least), never failing the type there; KernelPaths says so.
            string moduleName = PtxKernels.DescribedModuleName(plan, align, pairs);
            var (kernels, source) = PtxKernels.DescribedModule(plan, align, pairs, _limits.SharedPerBlockOptin, _limits.Features);
            bool tried = BelowTarget(PtxKernels.DeclaredTarget(source)) is null;
            var functions = BelowTarget(PtxKernels.DeclaredTarget(source)) is { } below ? null : LoadDescribedText(plan, moduleName, kernels, source, out below);
            if (functions is null && tried)
            {
                // The text of the device's own features, refused by its driver: the generator's fault (a proof fails on it).
                KeepFailure($"{moduleName}: its features' text did not load: {below}");
            }

            if (functions is null && (_limits.Features & ~CudaFeatures.Graphs) != CudaFeatures.None)
            {
                (kernels, source) = PtxKernels.DescribedModule(plan, align, pairs, _limits.SharedPerBlockOptin, CudaFeatures.None);
                functions = LoadDescribedText(plan, moduleName, kernels, source, out string? plain);
                string why = (below ?? "").Replace(moduleName + ": ", "", StringComparison.Ordinal);
                KeepPath(functions is null ? $"{moduleName}: did not load ({why}); plain neither ({plain})" : $"{moduleName}: plain, no feature (its features' text did not load: {why})");
                below = plain ?? below;
            }

            if (functions is null)
            {
                TypedUnavailableReason = below;
            }

            kept.Keep(align, pairs, functions);
            return functions;
        }
    }

    // A described module's text loaded and each kernel its generator made resolved into its lane's slot (DescribedFunctions),
    // or null (`reason` says why: the text refused, or a kernel's shared memory past the device's limits).
    private DescribedFunctions? LoadDescribedText(DescribedPlan plan, string moduleName, PtxKernels.DescribedKernel[] kernels, string source, out string? reason)
    {
        if (LoadModuleText(moduleName, source, out reason) is not { } loaded)
        {
            return null;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            return new DescribedFunctions(loaded, kernels, Carveout(plan));
        }
        catch (CudaException e)
        {
            reason = $"{moduleName}: {e.Message}";
            return null;
        }
    }

    // DescribedRow for the rows lanes (the rows products, their grouped and fused forms): false where they do not read the
    // plan (DescribedPlan.RowsReason: a plane of digits).
    private static bool RowsRow(DescribedPlan plan, TypeDescription description, int k, out int rowBytes, out int align)
    {
        bool row = DescribedRow(plan, description, k, out rowBytes, out align);
        return row && plan.RowsReason is null;
    }

    // The bytes of a row of k values and the alignment its pattern blocks start at (16 at most): what a plan's kernels are
    // compiled for. False where a row passes 2 GB.
    private static bool DescribedRow(DescribedPlan plan, TypeDescription description, int k, out int rowBytes, out int align)
    {
        long bytes = k % description.UnitValues == 0 ? (long)k / description.UnitValues * description.UnitBytes : long.MaxValue;
        rowBytes = (int)Math.Min(bytes, int.MaxValue);
        align = DescribedPlan.Gcd(16, DescribedPlan.Gcd(rowBytes, plan.PatternBytes));
        return bytes <= int.MaxValue;
    }

    // The described lane's rows product: y [m, n] = x [m, k] · Wᵀ, any row count: the variant of
    // the fewest rows that hold m, past 16 the grid's y over chunks of 16; a wide plan's x widened to float64 first. `split`:
    // log2 of the warps a group of weight rows takes (0 - 3: 1, 2, 4 or 8 warps; a block of the sizes' warps W, its rows
    // W · R >> split: RowsSizes.PerBlock).
    private bool RunDescribedRows(DescribedPlan plan, Storage x, Storage w, Storage y, int m, int n, int k, int split = 3, bool direct = false,
        PtxKernels.RowsSizes? sizes = null)
    {
        if (!RowsRow(plan, w.Description!, k, out int rowBytes, out int align) || (long)m * k > int.MaxValue / 2
            || Described(plan, align, k % 2 == 0) is not { } functions || direct && k % plan.PatternValues != 0)
        {
            return false;
        }

        if (m == 0 || n == 0)
        {
            return true;
        }

        if (k == 0)
        {
            Fill(y, m * n, 0f);
            return true;
        }

        var counts = PtxKernels.DescribedRowCounts;
        int variant = counts.Length - 1;
        for (int i = 0; i < counts.Length; i++)
        {
            if (m <= counts[i])
            {
                variant = i;
                break;
            }
        }

        int rows = counts[variant];
        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, direct: direct, sizes: z);
        IntPtr function = z == PtxKernels.RowsSizes.First(plan) ? (direct ? functions.RowsDirect[variant] : functions.Rows[variant])
            : RowsVariant(plan, align, k % 2 == 0, rows, direct ? "_direct" : "", z, shared);
        if (function == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        int perBlock = z.PerBlock(split);
        t_sharedBytes = (uint)shared;
        Launch(function, (uint)((n + perBlock - 1) / perBlock), (uint)((m + rows - 1) / rows),
            (uint)z.Threads, 1, P(input), P(w), P(y), U(m), U(n), U(k), U(rowBytes), U(split));
        return true;
    }

    // A rows product kernel in sizes other than the module's (a measured candidate, or a measured choice: RowsSizesFor), a
    // module of its own loaded once a type and device and kept in the type's CUDA plan; 0 where its shared memory passes
    // what a block may take here or it does not load.
    private IntPtr RowsVariant(DescribedPlan plan, int align, bool pairs, int rows, string kind, PtxKernels.RowsSizes sizes, int shared, bool parallel = false)
    {
        var kept = Kept(plan.Owner!);
        string name = PtxKernels.DescribedRowsName(plan, align, pairs, rows, kind, sizes);
        if (kept.TryVariant(name, out IntPtr known))
        {
            return known;
        }

        return LoadRowsVariant(kept, plan, align, pairs, rows, kind, sizes, shared, name, parallel);
    }

    // Loads the rows product's kernels in `sizes` that are not loaded yet side by side (each a module of its own, the
    // driver's compiler on a thread of its own), as a measurement's candidates: one after another, their compiles took most
    // of a model's first run (Q5_0, measuring every lane at its own sizes).
    private void PreloadRowsVariants(DescribedPlan plan, int align, bool pairs, int rows, string kind, PtxKernels.Epilogue epilogue, bool direct,
        PtxKernels.RowsSizes[] sizes)
    {
        var kept = Kept(plan.Owner!);
        var missing = sizes.Where(z => z != PtxKernels.RowsSizes.First(plan) && !kept.TryVariant(PtxKernels.DescribedRowsName(plan, align, pairs, rows, kind, z), out _))
            .Distinct().ToArray();
        if (missing.Length < 2)
        {
            return;
        }

        Parallel.ForEach(missing, z => RowsVariant(plan, align, pairs, rows, kind, z, PtxKernels.DescribedRowsShared(plan, align, rows, epilogue, direct, z), parallel: true));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private IntPtr LoadRowsVariant(CudaTypePlan.OnDevice kept, DescribedPlan plan, int align, bool pairs, int rows, string kind, PtxKernels.RowsSizes sizes, int shared,
        string name, bool parallel = false)
    {
        if (parallel)
        {
            // Compiled outside the lock (each its own module); kept under it, the first kept where two raced.
            IntPtr loaded = IntPtr.Zero;
            if (shared <= _limits.SharedPerBlockOptin)
            {
                var (kernel, source) = PtxKernels.DescribedRowsModule(plan, align, pairs, rows, kind, sizes, _limits.Features, _limits.SpecificTarget);
                if (BelowTarget(PtxKernels.DeclaredTarget(source)) is null && LoadDynamicModule(kernel, [kernel], source, _ => shared, out _, Carveout(plan)) is { } kernels)
                {
                    loaded = kernels[kernel];
                }
            }

            lock (_typedLock)
            {
                if (kept.TryVariant(name, out IntPtr known))
                {
                    return known;
                }

                kept.KeepVariant(name, loaded);
                return loaded;
            }
        }

        lock (_typedLock)
        {
            if (kept.TryVariant(name, out IntPtr known))
            {
                return known;
            }

            IntPtr function = IntPtr.Zero;
            if (shared <= _limits.SharedPerBlockOptin)
            {
                var (kernel, source) = PtxKernels.DescribedRowsModule(plan, align, pairs, rows, kind, sizes, _limits.Features, _limits.SpecificTarget);
                if (BelowTarget(PtxKernels.DeclaredTarget(source)) is null && LoadDynamicModule(kernel, [kernel], source, _ => shared, out _, Carveout(plan)) is { } kernels)
                {
                    function = kernels[kernel];
                }
            }

            kept.KeepVariant(name, function);
            return function;
        }
    }

    // The rows product's sizes (PtxKernels.RowsSizes) for a lane measured at a shape: each size in turn, the staged kernels'
    // ring of stages and then their span, the direct kernels' pattern blocks a turn and then those asked for ahead, then
    // the lanes a weight row takes and the warps a block, measured among its candidates (those whose shared memory and
    // threads fit what a block may take here, and whose block holds the lane's group of warps) on the real operands (cold,
    // as the lanes are), the sizes before it as measured; the module's own (RowsSizes.First) before a measurement can be
    // made. `key` is the lane's choice's key, its variant made the size's own (with the lane, the size's place and the size
    // before it); `run(state, sizes)` the lane's launch in those sizes (no closure unless a size is measured). False where
    // `run` is null and a size would be measured (`sizes` then as far as they are known).
    private bool RowsSizesFor<TState>(TuneKey key, int lane, DescribedPlan plan, int align, bool pairs, int rows, string kind, PtxKernels.Epilogue epilogue, bool direct,
        (Storage X, int M, int K) spacer, TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool>? run, out PtxKernels.RowsSizes sizes, Storage[]? rotated = null)
    {
        sizes = PtxKernels.RowsSizes.First(plan);
        Span<int> candidates = stackalloc int[16], values = stackalloc int[16];
        Span<bool> keyed = stackalloc bool[SizePlaces];
        int[]?[]? tiedAt = null;                                           // a measured place's tie (its values, the winner first)
        int before = 0, split = LaneSplit(lane);
        for (int place = 0; place < SizePlaces; place++)
        {
            int first = SizeOf(sizes, direct, place), count = 0;
            int offered = SizeCandidates(plan, direct, place, candidates);
            for (int i = 0; i < offered; i++)
            {
                var candidate = WithSize(sizes, direct, place, candidates[i]);
                if (PtxKernels.DescribedRowsShared(plan, align, rows, epilogue, direct, candidate) <= _limits.SharedPerBlockOptin
                    && candidate.Threads <= _limits.MaxThreadsPerBlock && candidate.Holds(split))
                {
                    values[count++] = candidates[i];
                }
            }

            // A place with one candidate here, or none that loads besides the module's: its size stays the module's (where the
            // first of a kind's two stays, so does the second, measured in its terms).
            bool stays = count <= 1 || !values[..count].Contains(first);
            int chosen = first;
            var sizeKey = key with { Variant = key.Variant * 100000 + lane * 100 + SizeKeyOf(place, before) };
            if (!stays && !TryTuned(sizeKey, values[..count], first, out chosen))
            {
                // The candidates whose kernels load here (each loaded once a type and device: its first measurement), the
                // driver compiling those not loaded yet side by side.
                var compiled = new PtxKernels.RowsSizes[count];
                for (int i = 0; i < count; i++)
                {
                    compiled[i] = WithSize(sizes, direct, place, values[i]);
                }

                PreloadRowsVariants(plan, align, pairs, rows, kind, epilogue, direct, compiled);
                int loads = 0;
                for (int i = 0; i < count; i++)
                {
                    var candidate = WithSize(sizes, direct, place, values[i]);
                    if (values[i] == first || RowsVariant(plan, align, pairs, rows, kind, candidate,
                        PtxKernels.DescribedRowsShared(plan, align, rows, epilogue, direct, candidate)) != IntPtr.Zero)
                    {
                        values[loads++] = values[i];
                    }
                }

                stays = loads <= 1;
                if (!stays)
                {
                    if (run is null)
                    {
                        return false;
                    }

                    var tie = new List<int>();
                    chosen = MeasureSize(sizeKey, values[..loads].ToArray(), first, sizes, direct, place, spacer, state, run, rotated ?? [], tie);
                    if (tie.Count > 1 && place < SizePlaces - 1 && !_limits.SizeTiesAlone)
                    {
                        (tiedAt ??= new int[]?[SizePlaces])[place] = [.. tie];  // a tie no re-time in the real step or pass took
                    }
                }
            }

            if (stays)
            {
                place = place == 0 ? 1 : place;
                before = SizeOf(sizes, direct, place);
                continue;
            }

            keyed[place] = true;
            sizes = WithSize(sizes, direct, place, chosen);
            before = chosen;
        }

        for (int place = 0; tiedAt is not null && place < SizePlaces - 1; place++)
        {
            if (tiedAt[place] is { } tie)
            {
                sizes = WholeSizes(key, lane, place, tie, keyed[place + 1], sizes, direct, spacer, state, run!, rotated ?? []);
            }
        }

        return true;
    }

    // The sizes a size place's tie leaves (RowsSizesFor): the place's tied values (the head to head's winner first, which
    // the places after it were measured on) each in its place with those later sizes, re-timed whole as the lane's
    // product runs (replayed for a few rows, cold for a prompt's), the faster kept by any amount; where another value wins,
    // the place's key and the next place's for that value are kept so (a run that reads them takes these sizes). Settled
    // at its place alone, a tie was decided with the later places at the module's sizes, and the later ones' best then
    // depended on it: MXFP4's 1x6144->2048 dp4a lane at four warps took 4 pattern blocks ahead where 1 had tied, its
    // lanes and warps then fell clearly behind 1's, and the lane, timed so, tied with the one-warp lane, which the step
    // ran clearly slower (VK3L). IDRAK_CUDA_HIDE's sizes.whole: each place's tie settled at its place alone, as before.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private PtxKernels.RowsSizes WholeSizes<TState>(TuneKey key, int lane, int place, int[] tie, bool nextKeyed, PtxKernels.RowsSizes sizes, bool direct,
        (Storage X, int M, int K) before, TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool> run, Storage[] rotated)
    {
        var whole = new PtxKernels.RowsSizes[tie.Length];
        var positions = new int[tie.Length];
        for (int i = 0; i < tie.Length; i++)
        {
            (whole[i], positions[i]) = (WithSize(sizes, direct, place, tie[i]), i);
        }

        // The size keys a place's value is read by: the place's own (keyed by the size before it, 0 for the first place).
        TuneKey SizeKey(int at, PtxKernels.RowsSizes of) =>
            key with { Variant = key.Variant * 100000 + lane * 100 + SizeKeyOf(at, at == 0 ? 0 : SizeOf(of, direct, at - 1)) };

        var spacer = Spacer(before.X, before.M, before.K);
        var wholeKey = key with { Variant = key.Variant * 100000 + lane * 100 + 90 + place };
        int won = Tune(wholeKey, positions, 0, i => run(state, whole[i], null), cold: true, before: spacer,
            replay: rotated.Length == 0 ? null : ProductReplay(rotated, (i, ops) => run(state, whole[i], ops), spacer, before.M));
        if (won > 0 && won < tie.Length)
        {
            KeepChoice(SizeKey(place, whole[won]), tie[won]);
            if (nextKeyed)
            {
                KeepChoice(SizeKey(place + 1, whole[won]), SizeOf(whole[won], direct, place + 1));
            }

            return whole[won];
        }

        return sizes;
    }

    // One size's measurement (RowsSizesFor), its closure here.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureSize<TState>(TuneKey key, int[] values, int first, PtxKernels.RowsSizes sizes, bool direct, int place, (Storage X, int M, int K) before,
        TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool> run, Storage[] rotated, List<int> tied)
    {
        var spacer = Spacer(before.X, before.M, before.K);
        return Tune(key, values, first, v => run(state, WithSize(sizes, direct, place, v), null), cold: true, before: spacer,
            replay: rotated.Length == 0 ? null : ProductReplay(rotated, (v, ops) => run(state, WithSize(sizes, direct, place, v), ops), spacer, before.M), tied: tied);
    }

    // The rows product's sizes measured in turn: two of the staged or direct kernels' own, then the lanes a row takes and
    // the warps a block together (both kinds'): measured one after the other, the first's choice at the module's warps
    // decided where the second went, and the step's best pair was never timed (MXFP4's 1x6144->2048: 16 lanes then its
    // warps, where 8 lanes x 32 warps ran faster in the step).
    private const int SizePlaces = 3;

    // A size's place in its choice's key (and the size before it, the place's own measurement): places 0 and 1 as they
    // were keyed before, the lanes and warps' 50 + the size before.
    private static int SizeKeyOf(int place, int before) => place switch
    {
        < 2 => place * 10 + before,
        _ => 50 + before,
    };

    // The split of a rows lane (log2 of the warps a group of rows takes): each kind's lanes count it from their first.
    private static int LaneSplit(int lane) => lane switch
    {
        _ when IsGenerationLane(lane) => GenerationSplit(lane),
        >= DescribedDirectLane => lane - DescribedDirectLane,
        >= DescribedRowsLane => lane - DescribedRowsLane,
        >= DescribedFusedDirectLane => lane - DescribedFusedDirectLane,
        _ => lane - DescribedFusedLane,
    };

    // A rows size's candidates into `into`: the staged kernels' stages 1 - 4 and span half, once and twice the module's;
    // the direct kernels' pattern blocks a turn 1, 2, 4 and ahead 0, 1, 2, 4; the lanes a weight row takes 4, 8, 16, 32 (8,
    // 4, 2, 1 rows a warp) and the warps a block 4, 8, 16, 32 (those the device's blocks take: RowsSizesFor). Returns how
    // many.
    private static int SizeCandidates(DescribedPlan plan, bool direct, int place, Span<int> into)
    {
        int span = PtxKernels.RowsSizes.First(plan).Span;
        ReadOnlySpan<int> values = (direct, place) switch
        {
            (_, 2) => [4004, 4008, 4016, 4032, 8004, 8008, 8016, 8032, 16004, 16008, 16016, 16032, 32004, 32008, 32016, 32032],
            (false, 0) => [1, 2, 3, 4],
            (false, _) => span > 1 ? [span / 2, span, 2 * span] : [span, 2 * span],
            (true, 0) => [1, 2, 4],
            _ => [0, 1, 2, 4],
        };
        values.CopyTo(into);
        return values.Length;
    }

    // The lanes and warps' place holds both: lanes · 1000 + warps.
    private static int SizeOf(PtxKernels.RowsSizes sizes, bool direct, int place) => (direct, place) switch
    {
        (_, 2) => sizes.Lanes * 1000 + sizes.Warps,
        (false, 0) => sizes.Stages,
        (false, _) => sizes.Span,
        (true, 0) => sizes.Turn,
        _ => sizes.Ahead,
    };

    private static PtxKernels.RowsSizes WithSize(PtxKernels.RowsSizes sizes, bool direct, int place, int value) => (direct, place) switch
    {
        (_, 2) => sizes with { Lanes = value / 1000, Warps = value % 1000 },
        (false, 0) => sizes with { Stages = value },
        (false, _) => sizes with { Span = value },
        (true, 0) => sizes with { Turn = value },
        _ => sizes with { Ahead = value },
    };

    // The rows count of the rows product's variant that holds m rows of x (DescribedRowCounts; past the last, its last).
    private static int DescribedRowsOf(int m)
    {
        foreach (int count in PtxKernels.DescribedRowCounts)
        {
            if (m <= count)
            {
                return count;
            }
        }

        return PtxKernels.DescribedRowCounts[^1];
    }

    // The measured sizes of a stored product's rows lane at its shape (StoredRouted's key).
    private PtxKernels.RowsSizes? RoutedSizes(int lane, DescribedPlan plan, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        bool generation = IsGenerationLane(lane), direct = generation ? DirectOf(lane) : lane >= DescribedDirectLane;
        if (!RowsRow(plan, weight.Description!, k, out _, out int align))
        {
            return null;
        }

        bool few = m <= PtxKernels.TypedGemvRows[^1];
        var key = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, 0, 0, plan.Owner!.KeyNumber);
        string kind = (generation ? PtxKernels.FormSuffix(FormOf(lane)) : "") + (direct ? "_direct" : "");
        RowsSizesFor(key, lane, plan, align, k % 2 == 0, DescribedRowsOf(m), kind, PtxKernels.Epilogue.None, direct, (x, m, k),
            (Backend: this, plan, x, weight, y, m, n, k, lane),
            static (st, z, w) => st.Backend.RunSized(st.lane, st.plan, st.x, w?[0] ?? st.weight, st.y, st.m, st.n, st.k, z), out var sizes, [weight]);
        return sizes;
    }

    // A rows lane (staged, direct, or a generation lane's) in sizes `z`.
    private bool RunSized(int lane, DescribedPlan plan, Storage x, Storage w, Storage y, int m, int n, int k, PtxKernels.RowsSizes z) =>
        IsGenerationLane(lane) ? RunDescribedForm(plan, FormOf(lane), x, w, y, m, n, k, GenerationSplit(lane), DirectOf(lane), z)
            : RunDescribedRows(plan, x, w, y, m, n, k, lane - (lane >= DescribedDirectLane ? DescribedDirectLane : DescribedRowsLane), lane >= DescribedDirectLane, z);

    // The described rows product over a group of 2 or 3 weights of one type sharing x (few rows) in one launch, each block
    // one weight's rows (RowsSizes.PerBlock): each output its own product's bits.
    private bool RunDescribedMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int split, bool direct = false,
        PtxKernels.RowsSizes? sizes = null)
    {
        var description = products[0].Values.Description!;
        if (products.Length is < 2 or > 3 || m is <= 0 or > 8 || k <= 0 || DescribedOf(description) is not { } plan || !RowsRow(plan, description, k, out int rowBytes, out int align)
            || (long)m * k > int.MaxValue / 2 || Described(plan, align, k % 2 == 0) is not { } functions
            || direct && (k % plan.PatternValues != 0 || functions.RowsManyDirect[0] == 0))
        {
            return false;
        }

        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        long blocks = 0;
        int perBlock = z.PerBlock(split);
        Span<ulong> args = stackalloc ulong[14];
        args.Clear();
        for (int i = 0; i < products.Length; i++)
        {
            var (values, output, columns) = products[i];
            if (!Equals(values.Description, description) || columns <= 0)
            {
                return false;
            }

            (args[1 + 2 * i], args[2 + 2 * i], args[10 + i]) = (P(values), P(output), U(columns));
            blocks += (columns + perBlock - 1) / perBlock;
        }

        args[13] = U(split);

        int variant = m <= 1 ? 0 : m <= 2 ? 1 : m <= 4 ? 2 : 3, rows = PtxKernels.DescribedRowCounts[variant];
        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, direct: direct, sizes: z);
        IntPtr function = z == PtxKernels.RowsSizes.First(plan) ? (direct ? functions.RowsManyDirect : functions.RowsMany)[variant]
            : RowsVariant(plan, align, k % 2 == 0, rows, direct ? "_many_direct" : "_many", z, shared);
        if (function == IntPtr.Zero)
        {
            return false;
        }

        (args[0], args[7], args[8], args[9]) = (P(input), U(m), U(k), U(rowBytes));
        t_sharedBytes = (uint)shared;
        Launch(function, (uint)blocks, 1, (uint)z.Threads, 1, args);
        return true;
    }

    // The described rows product's variant of the fewest rows that hold m (few rows: up to 8).
    private static int DescribedFewVariant(int m) => m <= 1 ? 0 : m <= 2 ? 1 : m <= 4 ? 2 : 3;

    // The described lane's fused gate/up pair (few rows): both weights' same rows in one launch, each lane decoding the
    // gate's and the up's values against one load of x, their sums as their own launches add them (split: log2 of the
    // warps a group of 8 rows takes), then hidden = act(gate) · up as gated_act_f32 computes it; neither product stored.
    // False where the plan, the shapes or the device do not take it.
    private bool RunDescribedGated(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden, int split, PtxKernels.RowsSizes? sizes = null)
    {
        if (products.Length != 2 || m is <= 0 or > 8 || k <= 0 || activation is < 0 or > 2)
        {
            return false;
        }

        var (gate, up) = (products[0], products[1]);
        var description = gate.Values.Description;
        if (!Equals(up.Values.Description, description) || gate.Columns != up.Columns || gate.Columns <= 0
            || DescribedOf(description) is not { } plan || !RowsRow(plan, description!, k, out int rowBytes, out int align) || (long)m * k > int.MaxValue / 2
            || Described(plan, align, k % 2 == 0) is not { } functions || functions.RowsGated[DescribedFewVariant(m)] == 0)
        {
            return false;
        }

        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        int n = gate.Columns, variant = DescribedFewVariant(m), rows = PtxKernels.DescribedRowCounts[variant], perBlock = z.PerBlock(split);
        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, PtxKernels.Epilogue.Gated, sizes: z);
        var kernel = z == PtxKernels.RowsSizes.First(plan) ? functions.RowsGated[variant]
            : RowsVariant(plan, align, k % 2 == 0, rows, PtxKernels.EpilogueSuffix(PtxKernels.Epilogue.Gated), z, shared);
        if (kernel == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        t_sharedBytes = (uint)shared;
        _unrounded = hidden;                                               // (x for the down projection, not rounded here)
        Launch(kernel, (uint)((n + perBlock - 1) / perBlock), 1, (uint)z.Threads, 1, P(input), P(gate.Values),
            P(hidden), P(up.Values), U(m), U(n), U(k), U(rowBytes), U(split), U(activation));
        return true;
    }

    // Each block's sums of squares of the fused residual and norm (a call's, in queue order): [blocks, m].
    private readonly KeptScratch _describedNormParts = new();

    // The described lane's fused residual and norm (few rows): y = x · Wᵀ by the rows product
    // (split as above), sum = residual + y in registers and stored, normalized = sum · 1 / sqrt(mean of the row's squares +
    // eps) · (gain + offset) by the last block to finish, as add_rms_norm_affine_f32 computes it; y not stored. False where
    // the plan, the shapes or the device do not take it.
    private bool RunDescribedAddNorm(Storage x, Storage weight, int m, int n, int k, Storage residual, Storage sum, Storage gain, Storage normalized,
        float eps, float offset, int split, PtxKernels.RowsSizes? sizes = null)
    {
        var description = weight.Description!;
        if (m is <= 0 or > 8 || n <= 0 || k <= 0 || StoredGainNorms(gain) is not null || DescribedOf(description) is not { } plan || !RowsRow(plan, description, k, out int rowBytes, out int align)
            || (long)m * k > int.MaxValue / 2 || Described(plan, align, k % 2 == 0) is not { } functions || functions.RowsAddNorm[DescribedFewVariant(m)] == 0)
        {
            return false;
        }

        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        int variant = DescribedFewVariant(m), rows = PtxKernels.DescribedRowCounts[variant], perBlock = z.PerBlock(split), blocks = (n + perBlock - 1) / perBlock;
        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, PtxKernels.Epilogue.AddNorm, sizes: z);
        var kernel = z == PtxKernels.RowsSizes.First(plan) ? functions.RowsAddNorm[variant]
            : RowsVariant(plan, align, k % 2 == 0, rows, PtxKernels.EpilogueSuffix(PtxKernels.Epilogue.AddNorm), z, shared);
        if (kernel == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        var parts = _describedNormParts.Get(this, blocks * m);
        t_sharedBytes = (uint)shared;
        _unrounded = normalized;                                           // (x for the products after it, not rounded here)
        Launch(kernel, (uint)blocks, 1, (uint)z.Threads, 1, P(input), P(weight), P(residual), P(sum), P(gain), P(normalized),
            P(parts), EpilogueCount(), U(m), U(n), U(k), U(rowBytes), U(split), F(eps), F(offset));
        return true;
    }

    // The stored lookup (Gather of a table stored as a type the described lane reads): each id's row read through the plan
    // from its stored bytes into y, an id outside the table zeros, as the CPU's described read. False where the lane does
    // not read the table (its type, rows that are not whole groups, int32 indices not given): the host's then.
    private bool RunDescribedGather(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        var description = table.Description;
        if (count < 0 || dim <= 0 || vocabulary <= 0 || !IndexWords(indices) || DescribedOf(description) is not { } plan
            || !DescribedRow(plan, description!, dim, out int rowBytes, out int align) || (long)count * dim > int.MaxValue
            || Described(plan, align, dim % 2 == 0) is not { Gather: not 0 } functions)
        {
            return false;
        }

        if (count == 0)
        {
            return true;
        }

        int threads = GatherThreads(plan, functions.Gather, table, indices, y, count, dim, vocabulary, rowBytes);
        LaunchGather(plan, functions.Gather, threads, table, indices, y, count, dim, vocabulary, rowBytes);
        return true;
    }

    private void LaunchGather(DescribedPlan plan, IntPtr gather, int threads, Storage table, Storage indices, Storage y, int count, int dim, int vocabulary, int rowBytes)
    {
        int chunks = (dim + plan.PatternValues - 1) / plan.PatternValues;
        chunks = (chunks + threads / 4 - 1) / (threads / 4);
        t_sharedBytes = (uint)PtxKernels.DescribedGatherShared(plan, threads);
        Launch(gather, (uint)((long)count * chunks), 1, (uint)threads, 1, P(table), P(indices), P(y), U(count), U(dim), U(vocabulary), U(rowBytes), U(chunks));
    }

    // The stored lookup's threads a block (whole groups of four lanes, a warp at least): of 32, 64, 128 and 256 (those the
    // device's blocks and shared memory take), the fastest measured once for the row's length and the ids' class, replayed
    // in a graph (MeasureReplayed: a lookup of a few rows takes a few microseconds); 64 before.
    private int GatherThreads(DescribedPlan plan, IntPtr gather, Storage table, Storage indices, Storage y, int count, int dim, int vocabulary, int rowBytes)
    {
        Span<int> candidates = stackalloc int[4];
        int offered = 0;
        for (int threads = _limits.WarpSize; threads <= PtxKernels.DescribedGatherThreads; threads *= 2)
        {
            if (threads <= _limits.MaxThreadsPerBlock && PtxKernels.DescribedGatherShared(plan, threads) <= _limits.SharedPerBlockOptin && offered < candidates.Length)
            {
                candidates[offered++] = threads;
            }
        }

        int formula = candidates[..offered].Contains(64) ? 64 : candidates[0];
        var key = new TuneKey(TuneOp.RowThreads, 1, dim, TuneSizes.Class(count), 0, 0, 0, plan.Owner!.KeyNumber);
        return TryTuned(key, candidates[..offered], formula, out int known) ? known : MeasureGather(key, candidates[..offered].ToArray(), formula, plan, gather, table, indices, y,
            count, dim, vocabulary, rowBytes);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureGather(TuneKey key, int[] candidates, int formula, DescribedPlan plan, IntPtr gather, Storage table, Storage indices, Storage y, int count, int dim,
        int vocabulary, int rowBytes) =>
        Tune(key, candidates, formula, t => LaunchGather(plan, gather, t, table, indices, y, count, dim, vocabulary, rowBytes),
            replay: new Replayed([], (t, _, _) => LaunchGather(plan, gather, t, table, indices, y, count, dim, vocabulary, rowBytes)) { Step = count <= PtxKernels.TypedGemvRows[^1] });

    // The k splits the described tensor-core product is measured with.
    private static readonly int[] DescribedSplits = [1, 2, 4, 8];

    // The values x's bfloat16 rows are padded to for the tensor-core product: whole spans of W and the native kind's 128.
    private static int DescribedPadded(DescribedPlan plan, int k)
    {
        int span = PtxKernels.DescribedMmaSpan(plan), unit = span / DescribedPlan.Gcd(span, 128) * 128;
        return (k + unit - 1) / unit * unit;
    }

    // x packed to bfloat16 pairs for the tensor-core product (a call's, in queue order): [m, kp] values.
    private readonly KeptScratch _describedPacked = new();

    // Whether the described tensor-core product of a kind takes the product: prompts, a plan of float32 values (not wide)
    // whose values are the codes' numbers themselves (no scales or minimums: a scaled value rounded to 16 bits after its
    // factors loses what the int8 lanes keep, measured: Q4_K's perplexity 21.300 -> 21.614 through bfloat16), x in pairs,
    // and the kind's kernels load here. The description decides the kind: float16 (`half`) where every value is exactly a
    // float16; bfloat16 where every value is exactly a bfloat16; both measured where both hold them. Where neither holds
    // them (a float32 code) there is none: rounding the weights would narrow them (StoredReference found the float32 type's
    // bfloat16 way 1.2e-3 off the product of x rounded to bfloat16).
    private bool DescribedMmaTakes(DescribedPlan plan, TypeDescription description, int m, int k, bool half, int shape) =>
        m > PtxKernels.TypedGemvRows[^1] && !plan.Wide && plan.Factors.Length == 0 && k % 2 == 0
        && (half ? plan.ExactHalf : plan.ExactBFloat16) && DescribedRow(plan, description, k, out _, out int align)
        && (long)m * DescribedPadded(plan, k) <= int.MaxValue / 2
        && Described(plan, align, true) is { } functions && (half ? functions.HalfMma[shape] != 0 && functions.HalfPack != 0 : functions.Mma[shape] != 0 && functions.Pack != 0);

    // The described tensor-core product, k split in up to `splits` parts (each whole spans of W; their sums added in order):
    // x packed once (bfloat16 pairs, DescribedPack; or float16 pairs, each row brought into float16's range by a power of
    // two the outputs undo, DescribedHalfPack), then the tile shape's tiles by the kind's tensor cores, the weights the mma's
    // A, decoded in registers from the stored bytes or their stored pairs themselves (PtxKernels.DescribedMma).
    private bool RunDescribedMma(DescribedPlan plan, int shape, int splits, bool half, Storage x, Storage w, Storage y, int m, int n, int k)
    {
        if (!DescribedMmaTakes(plan, w.Description!, m, k, half, shape) || !DescribedRow(plan, w.Description!, k, out int rowBytes, out int align)
            || Described(plan, align, true) is not { } functions)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        int kp = DescribedPadded(plan, k), spans = kp / PtxKernels.DescribedMmaSpan(plan);
        int per = (spans + splits - 1) / splits, used = (spans + per - 1) / per;
        var packed = _describedPacked.Get(this, m * kp / 2 + (half ? m : 0));
        ulong px = P(packed), scales = px + (ulong)((long)m * kp / 2 * sizeof(float));
        if (half)
        {
            Launch(functions.HalfPack, (uint)m, 1, 256, 1, P(x), px, scales, U(m), U(k), U(kp));
        }
        else
        {
            Launch(functions.Pack, (uint)(((long)m * kp / 2 + 255) / 256), 1, 256, 1, P(x), px, U(m), U(k), U(kp));
        }

        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        var tile = PtxKernels.NarrowTiles[shape];
        t_sharedBytes = (uint)PtxKernels.DescribedMmaShared(plan, align, shape);
        uint gridX = (uint)((n + tile.RowsW - 1) / tile.RowsW), gridY = (uint)((m + tile.RowsX - 1) / tile.RowsX);
        if (half)
        {
            Launch(functions.HalfMma[shape], gridX, gridY, (uint)used, (uint)tile.Threads, 1, px, P(w), P(target), scales, U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        }
        else
        {
            Launch(functions.Mma[shape], gridX, gridY, (uint)used, (uint)tile.Threads, 1, px, P(w), P(target), U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        }

        if (used > 1)
        {
            var sum = SplitSum();
            Launch(sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    // x rounded to int8 for the integer product (a call's, in queue order): the codes, then the blocks' scales.
    private readonly KeptScratch _describedQuant = new();

    // Whether the described integer product takes the product: a whole-byte integer code (DescribedPlan.IntegerBytes),
    // prompts (x rounded to int8 a block of 32 values), rows of whole 16-byte chunks, and the kernels load here.
    // Not a wide plan's (a 32-bit code past 24 bits, a 64-bit one): its plane sums would join in float32, narrowing what the
    // rows product keeps in float64.
    private bool DescribedIntTakes(DescribedPlan plan, TypeDescription description, int m, int k) =>
        plan.IntegerBytes > 0 && !plan.Wide && m > PtxKernels.TypedGemvRows[^1] && DescribedRow(plan, description, k, out _, out int align) && align == 16
        && (long)m * ((k + 31) / 32 * 32) <= int.MaxValue / 2 && Described(plan, 16, true) is { Int: not 0, Quant: not 0 };

    // The described integer product, k split in up to `splits` parts (each whole steps of 32; their sums added in order):
    // x rounded to int8 a block of 32 values once (DescribedQuant), then the codes' byte planes by int8 tensor cores.
    private bool RunDescribedInt(DescribedPlan plan, int splits, Storage x, Storage w, Storage y, int m, int n, int k)
    {
        if (!DescribedIntTakes(plan, w.Description!, m, k) || !DescribedRow(plan, w.Description!, k, out int rowBytes, out _) || Described(plan, 16, true) is not { } functions)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        int kp = (k + 31) / 32 * 32, steps = kp / 32;
        int per = (steps + splits - 1) / splits, used = (steps + per - 1) / per;
        var (q, s, _) = DescribedQuantize(plan, functions.Quant, x, m, k, kp, sums: false);
        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        t_sharedBytes = (uint)PtxKernels.DescribedIntShared(plan);
        Launch(functions.Int, (uint)((n + PtxKernels.DescribedMmaTile - 1) / PtxKernels.DescribedMmaTile), (uint)((m + PtxKernels.DescribedMmaTile - 1) / PtxKernels.DescribedMmaTile),
            (uint)used, PtxKernels.DescribedMmaThreads, 1, q, s, P(w), P(target), U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    // Whether the integer product over narrow codes in tile shape `shape` takes the product (DescribedPlan.NarrowChunk:
    // codes of 8 bits or fewer whose numbers are whole within int8 at a power of two): prompts (x rounded to int8 a block
    // of 32), x in pairs, and the shape's kernel loads here (the device has int8 tensor cores and ldmatrix, and the shape's
    // shared memory fits what a block may take).
    // Few rows (a decoding step's) only in the few-rows tiles, where no rows product reads the plan (DescribedPlan.RowsReason);
    // the few-rows tiles for few rows alone.
    private bool DescribedNarrowTakes(DescribedPlan plan, TypeDescription description, int m, int k, int shape, int variant = 0) =>
        plan.NarrowChunk > 0 && (m > PtxKernels.TypedGemvRows[^1] ? PtxKernels.NarrowTiles[shape].SplitWarps == 1 && !PtxKernels.NarrowTiles[shape].Direct
            : shape >= PtxKernels.FewTile && plan.RowsReason is not null && m > 0)
        && k % 2 == 0 && DescribedRow(plan, description, k, out _, out int align)
        && (long)m * DescribedPadded(plan, k) <= int.MaxValue / 2 && Described(plan, align, true) is { Quant: not 0 } functions
        && functions.Narrow[shape * PtxKernels.NarrowVariants + variant] != 0;

    // x rounded to int8 for the integer products (DescribedQuant), a call's: the codes [m, kp], the blocks' scales
    // [kp / 32, ms] and (minimums) the chunks' code sums [kp / chunk, ms], ms the rows rounded up to 4. Its scratch and
    // the launch; the scales' and sums' addresses.
    private (ulong Codes, ulong Scales, ulong Sums) DescribedQuantize(DescribedPlan plan, IntPtr quantKernel, Storage x, int m, int k, int kp, bool sums)
    {
        int digits = Math.Max(1, plan.XDigits), ms = (m + 3) & ~3, chunk = plan.NarrowChunk > 0 ? plan.NarrowChunk : 16, codes = digits * m * kp / 4;
        var layout = new Rounding(k, kp, chunk, sums, digits);
        if (_rounded is { } kept && ReferenceEquals(kept.X, x) && kept.M == m && kept.Layout == layout && kept.Launch == Volatile.Read(ref _launches))
        {
            _rounded = null;
            return (kept.Codes, kept.Scales, kept.Sums);                     // the norm that wrote x rounded it so (RoundingAhead)
        }

        _rounded = null;
        KeepLayout(layout, few: m <= PtxKernels.TypedGemvRows[^1]);
        var quant = _describedQuant.Get(this, codes + kp / 32 * ms + (sums ? kp / chunk * ms : 0));
        ulong q = P(quant), s = q + (ulong)codes * sizeof(float), sumsAt = sums ? s + (ulong)(kp / 32 * ms) * sizeof(float) : 0UL;
        Launch(quantKernel, (uint)(((long)m * kp / 4 + 255) / 256), 1, 256, 1, P(x), q, s, sumsAt, U(m), U(k), U(kp));
        return (q, s, sumsAt);
    }

    // A layout a rounding of x leaves for the writers of the next x of its row length (the latest first, the last two row
    // lengths' kept: a prompt's, or few rows' apart).
    private void KeepLayout(Rounding layout, bool few)
    {
        ref var latest = ref few ? ref _roundingFew0 : ref _rounding0;
        ref var before = ref few ? ref _roundingFew1 : ref _rounding1;
        if (latest is { } last && last.K != layout.K)
        {
            before = last;
        }

        latest = layout;
    }

    // x's int8 rounding for the integer products over narrow codes, as DescribedQuantize lays it out: rows of K values in
    // rows of Kp codes, the chunks' sums (Sums) of Chunk codes. With Float4 (the float4 lane's kernels of its plan): x as
    // Digits E2M1 digits a block of 16, as Float4Quantize lays them out (K = Kp, no chunks); its writers are that module's.
    private readonly record struct Rounding(int K, int Kp, int Chunk, bool Sums, int Digits = 1, Float4Functions? Float4 = null);

    // The layouts of the last two prompt roundings of different row lengths (the latest first): a norm writing rows of one
    // of those lengths rounds them so as it writes them (RoundingAhead), for the products after it. Few rows (a decoding
    // step's) keep their own two (_roundingFew0, RoundingAheadFew): its q/k/v and gate/up take x from the norm's rounding,
    // as a prompt's do, no rounding launch of their own.
    private Rounding? _rounding0, _rounding1;

    // The rounding a norm made of its output (AddRmsNormRounded): taken by the next DescribedQuantize of that output in that
    // layout when no kernel was launched between them (the launches' count unchanged: nothing wrote x or the scratch).
    private (Storage X, int M, Rounding Layout, long Launch, ulong Codes, ulong Scales, ulong Sums)? _rounded;

    // Kernels launched on this backend (each launch counts one): what a kept rounding is checked against.
    private long _launches;

    // The output a fused rows pass wrote last for the products after it (RunDescribedGated's act(gate) · up for the down
    // projection, RunDescribedAddNorm's norm for the next group), which it does not round: until a kernel that rounds x as
    // it writes it (a norm, the gated activation, the decoding attention) writes it again, its products' dp4a lanes round it with a launch of
    // their own, and their measurements time them so (DotRounding leaves it to them).
    private Storage? _unrounded;

    // `y` is written by a kernel that rounds x as it writes it for the products after it (where it knows their layout):
    // not a fused pass's unrounded output any more.
    private void WrittenByRounder(Storage y)
    {
        if (ReferenceEquals(_unrounded, y))
        {
            _unrounded = null;
        }
    }

    private Rounding? RoundingAhead(int cols) => _rounding0 is { } a && a.K == cols ? a : _rounding1 is { } b && b.K == cols ? b : null;

    private Rounding? _roundingFew0, _roundingFew1;

    private Rounding? RoundingAheadFew(int cols) => _roundingFew0 is { } a && a.K == cols ? a : _roundingFew1 is { } b && b.K == cols ? b : null;

    // The layout an output of n values written by a kernel before a product is rounded in for it (GatedRounded,
    // DecodeRounding): of the last roundings (a prompt's two, or few rows' two), the longest row whose length divides n into
    // whole rows (n / length of a prompt's rows or of few rows as the layout's own), a multiple of `unit` (a block of 32, a
    // writer's own unit) whose codes are not padded, an integer lane's in one or two digits or (`float4`: the writer has
    // the float4 lane's form) the float4 lane's; with its rows and the scratch it is rounded into (as DescribedQuantize or
    // Float4Quantize lays it out: the digits' codes, the scales, and the chunks' sums or the rows' powers of two). Null
    // where none is known.
    private (Rounding Layout, int Rows, ulong Codes, ulong Scales, ulong Sums)? RoundingFor(int n, int unit, bool float4 = false)
    {
        Rounding? chosen = null;
        int rows = 0;
        foreach (var (candidate, few) in (ReadOnlySpan<(Rounding?, bool)>)[(_rounding0, false), (_rounding1, false), (_roundingFew0, true), (_roundingFew1, true)])
        {
            if (candidate is { } layout && layout.Kp == layout.K && layout.K % 32 == 0 && layout.K % unit == 0
                && (layout.Float4 is null ? layout.Digits is 1 or 2 : float4) && n > 0
                && n % layout.K == 0 && n / layout.K <= PtxKernels.TypedGemvRows[^1] == few && (chosen is null || layout.K > chosen.Value.K))
            {
                (chosen, rows) = (layout, n / layout.K);
            }
        }

        if (chosen is not { } rounding)
        {
            return null;
        }

        if (rounding.Float4 is not null)
        {
            var (codesAt, scalesAt, rowsAt) = Float4Scratch(rounding.Digits, rows, rounding.K);
            return (rounding, rows, codesAt, scalesAt, rowsAt);
        }

        int ms = (rows + 3) & ~3, cols = rounding.K, codes = rounding.Digits * rows * cols / 4;
        var quant = _describedQuant.Get(this, codes + cols / 32 * ms + (rounding.Sums ? cols / rounding.Chunk * ms : 0));
        ulong q = P(quant), s = q + (ulong)codes * sizeof(float), sumsAt = rounding.Sums ? s + (ulong)(cols / 32 * ms) * sizeof(float) : 0UL;
        return (rounding, rows, q, s, sumsAt);
    }

    // A decoding attention's outputs (n values, rows of dim) rounded as they are written (attention_decode_quant_f32): the
    // layout and scratch, or null (none known, or dim not whole blocks of 32).
    private (Rounding Layout, int Rows, ulong Codes, ulong Scales, ulong Sums)? DecodeRounding(int n, int dim) =>
        dim % 32 == 0 ? RoundingFor(n, dim) : null;

    // act(gate) · up, its outputs also rounded to int8 (gated_act_quant_f32: the codes DescribedQuant makes of them) in
    // RoundingFor's layout, or to the float4 lane's E2M1 digits (its module's gated writer: the digits Float4Quantize makes
    // of them, a block of 256 threads a row), kept for the product after it (_rounded: the down projection takes them, no
    // rounding launch of its own). False where no layout is known or the launch's blocks are not whole warps.
    private bool GatedRounded(Storage gate, Storage up, Storage y, int n, int kind)
    {
        if (_shapes.BlockSize % 32 != 0 || RoundingFor(n, 32, float4: true) is not { } found)
        {
            return false;
        }

        var (rounding, rows, q, s, sumsAt) = found;
        int cols = rounding.K;
        if (rounding.Float4 is { } float4)
        {
            if (float4.Gated == IntPtr.Zero || kind is < 0 or > 3)
            {
                return false;
            }

            MarkRepeatable([P(y), q, s, sumsAt], [P(gate), P(up)]);
            Launch(float4.Gated, (uint)rows, 1, 256, 1, P(gate), P(up), P(y), q, s, sumsAt, U(rows), U(cols), U(kind));
            _rounded = (y, rows, rounding, Volatile.Read(ref _launches), q, s, sumsAt);
            return true;
        }

        MarkRepeatable([P(y), q, s], [P(gate), P(up)]);
        Launch1D(K(rounding.Digits == 1 ? "gated_act_quant_f32" : "gated_act_quant2_f32"), n, P(gate), P(up), P(y), q, s, sumsAt, U(kind), U(cols),
            U(rounding.Sums ? rounding.Chunk : 0), U(rows), U(n));
        _rounded = (y, rows, rounding, Volatile.Read(ref _launches), q, s, sumsAt);
        return true;
    }

    // residual + y and its RMS norm, its outputs also rounded to int8 in `layout` (add_rms_norm_affine_quant_f32_v4: the codes
    // DescribedQuant makes of them) or to the float4 lane's E2M1 digits (its module's norm: the digits Float4Quantize makes
    // of them), kept for the products after it (_rounded). False where the layout's rows are not the norm's columns
    // (padded codes) or the norm does not take the row.
    // `stored`: a gain kept as stored in a type of its own, its norms' writers those reading it through its type (null: float32's;
    // the float4 lane's norm reads a float32 gain only).
    private bool AddRmsNormRounded(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset, Rounding layout,
        StoredGainFunctions? stored = null)
    {
        if (layout.Float4 is { } float4)
        {
            // (its block's norm_most beside the chunks' sums)
            if (stored is not null || layout.K != cols || cols % 32 != 0 || float4.Norm == IntPtr.Zero || (long)layout.Digits * rows * cols / 2 > int.MaxValue
                || 4L * ((cols + PtxKernels.NormChunk - 1) / PtxKernels.NormChunk) + 128 > _limits.SharedPerBlock)
            {
                return false;
            }

            var (codesAt, scalesAt, rowsAt) = Float4Scratch(layout.Digits, rows, cols);
            if (!LaunchNorm(float4.Norm, rows, cols, P(a), P(b), P(sum), P(gain), P(y), codesAt, scalesAt, rowsAt, U(cols), F(eps), F(offset), U(rows)))
            {
                return false;
            }

            _rounded = (y, rows, layout, Volatile.Read(ref _launches), codesAt, scalesAt, rowsAt);
            return true;
        }

        if (layout.Kp != cols || layout.Digits is < 1 or > 2 || cols % 32 != 0 || (long)rows * cols > int.MaxValue / 4)
        {
            return false;                                                  // (its kernels write x's first one or two digits)
        }

        int ms = (rows + 3) & ~3, codes = layout.Digits * rows * cols / 4;
        var quant = _describedQuant.Get(this, codes + cols / 32 * ms + (layout.Sums ? cols / layout.Chunk * ms : 0));
        ulong q = P(quant), s = q + (ulong)codes * sizeof(float), sumsAt = layout.Sums ? s + (ulong)(cols / 32 * ms) * sizeof(float) : 0UL;
        var writer = stored is { } own ? layout.Digits == 1 ? own.Quant : own.Quant2
            : K(layout.Digits == 1 ? "add_rms_norm_affine_quant_f32_v4" : "add_rms_norm_affine_quant2_f32_v4");
        if (!LaunchNorm(writer, rows, cols, P(a), P(b), P(sum), P(gain), P(y), q, s, sumsAt,
            U(cols), F(eps), F(offset), U(cols),
            U(layout.Sums ? layout.Chunk / 4 : 0), U(rows)))
        {
            return false;
        }

        _rounded = (y, rows, layout, Volatile.Read(ref _launches), q, s, sumsAt);
        return true;
    }

    // ------------------------------------------------------------------ the proof of the kernels that round x as they write it

    // The kernels that round x for a plan's integer lane over narrow codes as they write it (one or two int8 digits, as
    // DescribedQuant does), each at a prompt's rows and at a decoding step's few: the norm (AddRmsNormRounded) at 19 rows
    // and 3, the gated activation (GatedRounded) at 19 and 3, the decoding attention (DecodeRounding: 2 rows of 4 heads of
    // 128) in one split (the split's rounding) and in four (the merge's); the attention lanes' writers (2 rows of 4 cache
    // heads of 2 query heads of 128): SIMT over a float32 cache in one split and in four (the combine's), SIMT over a
    // float16 cache, and the tensor cores over a float16 cache in one block, in a cluster and in three splits (the combine's).
    // Then (Float4Writers) the kernels that round x for the plan's float4 lane as they write it (its E2M1 digits, as
    // Float4Quantize makes them), at a prompt's rows (the lane's only): the norm and the gated activation at 19 rows.
    private const int XRoundingWriterCount = 12, XRoundingCols = 512, Float4Writers = 2;

    public override int XRoundingWriters(TypeDescription description) =>
        Float4WritersOf(description) is not null ? XRoundingWriterCount + Float4Writers : XRoundingFunctions(description) is not null ? XRoundingWriterCount : 0;

    // The plan and the module whose DescribedQuant the writers are held to, where a writer rounds x for the plan.
    private (DescribedPlan Plan, DescribedFunctions Functions)? XRoundingFunctions(TypeDescription description) =>
        DescribedOf(description) is { NarrowChunk: > 0, XDigits: 1 or 2 } plan && DescribedRow(plan, description, XRoundingCols, out _, out int align)
        && Described(plan, align, true) is { Quant: not 0 } functions ? (plan, functions) : null;

    // The plan and the float4 lane's kernels whose x digits (Float4Quantize) its writers are held to, where the device has
    // the lane for the plan and its module has the writers.
    private (DescribedPlan Plan, Float4Functions Functions)? Float4WritersOf(TypeDescription description) =>
        DescribedOf(description) is { Float4Digits: > 0 } plan && plan.Admits(Float4Rounding(plan))
        && Float4Module(plan) is { Quant: not 0, Norm: not 0, Gated: not 0 } functions ? (plan, functions) : null;

    public override XRoundingRun? XRoundingWriter(int writer, TypeDescription description, Random random)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(random);
        bool float4 = writer >= XRoundingWriterCount;
        DescribedPlan plan;
        DescribedFunctions? functions = null;
        Rounding layout;
        const int cols = XRoundingCols, dim = 128, capacity = 256;
        bool sums = false;
        if (float4)
        {
            if (writer >= XRoundingWriterCount + Float4Writers || Float4WritersOf(description) is not { } float4Found)
            {
                return null;
            }

            plan = float4Found.Plan;
            layout = Float4Layout(plan, float4Found.Functions, cols);
        }
        else
        {
            if (writer < 0 || XRoundingFunctions(description) is not { } found)
            {
                return null;
            }

            (plan, functions) = found;
            sums = plan.Factors.Any(f => f.Min);
            layout = new Rounding(cols, cols, plan.NarrowChunk, sums, plan.XDigits);
        }

        bool prompt = writer is 0 or 2 || float4;
        int rows = writer >= 4 && !float4 ? 2 : prompt ? 19 : 3;
        var made = new List<Storage>();
        Storage Values(int length, float spread)
        {
            var values = new float[length];
            for (int i = 0; i < length; i++)
            {
                values[i] = (float)((random.NextDouble() * 2 - 1) * spread);
            }

            var storage = Allocate(length, zeroed: false);
            made.Add(storage);
            Upload(values, storage);
            return storage;
        }

        var kept = (_rounding0, _rounding1, _roundingFew0, _roundingFew1);
        try
        {
            // The writer's layout the only one known (RoundingFor, RoundingAhead), at a prompt's rows or few.
            _rounding0 = prompt ? layout : null;
            _roundingFew0 = prompt ? null : layout;
            _rounding1 = null;
            _roundingFew1 = null;
            _rounded = null;
            Storage y;
            string name;
            switch (writer)
            {
                case 0 or 1 or XRoundingWriterCount:
                {
                    var (a, b, gain) = (Values(rows * cols, 4f), Values(rows * cols, 1f), Values(cols, 2f));
                    var sum = Values(rows * cols, 0f);
                    y = Values(rows * cols, 0f);
                    name = float4 ? $"the norm rounding x to {layout.Digits} E2M1 digits ({PtxKernels.Float4NormName(plan)}_v4), {rows}x{cols}"
                        : $"the norm rounding x (add_rms_norm_affine_quant{(layout.Digits == 2 ? "2" : "")}_f32_v4), {rows}x{cols}";
                    if (!AddRmsNormRounded(a, b, sum, gain, y, rows, cols, 1e-6f, 0f, layout))
                    {
                        return null;
                    }

                    break;
                }

                case 2 or 3 or XRoundingWriterCount + 1:
                {
                    var (gate, up) = (Values(rows * cols, 6f), Values(rows * cols, 3f));
                    y = Values(rows * cols, 0f);
                    name = float4 ? $"the gated activation rounding x to {layout.Digits} E2M1 digits ({PtxKernels.Float4GatedName(plan)}), {rows}x{cols}"
                        : $"the gated activation rounding x (gated_act_quant{(layout.Digits == 2 ? "2" : "")}_f32), {rows}x{cols}";
                    if (!GatedRounded(gate, up, y, rows * cols, 0))
                    {
                        return null;
                    }

                    break;
                }

                case >= 6:
                {
                    // The attention lanes (RunLane): lane · 128 + splits, the cache's form.
                    (int choice, int form, string what) = writer switch
                    {
                        6 => (384 + 1, 0, "SIMT over a float32 cache, 1 split"),
                        7 => (384 + 4, 0, "SIMT over a float32 cache, 4 splits and their combine"),
                        8 => (384 + 1, 1, "SIMT over a float16 cache, 1 split"),
                        9 => (128 + 1, 1, "the tensor cores over a float16 cache, one block"),
                        10 => (128 + 4, 1, "the tensor cores over a float16 cache, a cluster of 4"),
                        _ => (256 + 3, 1, "the tensor cores over a float16 cache, 3 splits and their combine"),
                    };
                    const int cacheHeads = 4;
                    int queries = rows * cols / dim, rowsPerHead = queries / cacheHeads;
                    if (Lanes(dim) is not { } lanes || (choice / 128 == 3 ? lanes.Plain[PtxKernels.SimtPartSlot + form]
                            : choice / 128 == 2 ? lanes.Tensor[PtxKernels.MmaPartSlot] : lanes.Tensor[PtxKernels.MmaCluster(BitOperations.Log2((uint)(choice % 128)), 0)]) == 0)
                    {
                        return null;                                       // no such lane here
                    }

                    var q = Values(queries * dim, 1f);
                    var (keys, values) = (Values(cacheHeads * capacity * dim, 1f), Values(cacheHeads * capacity * dim, 2f));
                    var position = Allocate(1, zeroed: false);
                    made.Add(position);
                    if (form == 1)
                    {
                        var (halfKeys, halfValues) = (Allocate(cacheHeads * capacity * dim / 2, zeroed: false), Allocate(cacheHeads * capacity * dim / 2, zeroed: false));
                        made.Add(halfKeys);
                        made.Add(halfValues);
                        Upload([0f], position);
                        int pairs = cacheHeads * capacity * dim;
                        Launch1D(lanes.Plain[PtxKernels.HalfWriteSlot], pairs, P(keys), P(values), P(halfKeys), P(halfValues), P(position), U(cacheHeads), U(capacity),
                            U(capacity), U(pairs));
                        (keys, values) = (halfKeys, halfValues);
                    }

                    Upload([capacity - 57f], position);
                    y = Values(queries * dim, 0f);
                    name = $"the attention lane rounding x ({what}), {cacheHeads} cache heads of {rowsPerHead} query rows of {dim}";
                    RunLane(choice, new LaneAttention(form, q, keys, values, y, cacheHeads, rowsPerHead, 1, capacity, dim, 1f / MathF.Sqrt(dim), default), lanes,
                        P(position), null);
                    break;
                }

                default:
                {
                    int heads = rows * cols / dim, splits = writer == 4 ? 1 : 4;
                    var (q, keys, values) = (Values(heads * dim, 1f), Values(heads * capacity * dim, 1f), Values(heads * capacity * dim, 2f));
                    var position = Allocate(1, zeroed: false);
                    made.Add(position);
                    Upload([capacity - 57f], position);
                    y = Values(heads * dim, 0f);
                    name = $"the decoding attention rounding x (attention_decode_quant{(layout.Digits == 2 ? "2" : "")}_f32), {heads} heads of {dim}, {splits} split{(splits == 1 ? "" : "s")}";
                    RunDecode(new DecodeAttention(0, q, keys, values, y, 1, 1, capacity, dim, 1f / MathF.Sqrt(dim), default, heads), SplitCounters(heads), splits, 1, P(position));
                    break;
                }
            }

            if (_rounded is not { } written || !ReferenceEquals(written.X, y) || written.M != rows || written.Layout != layout)
            {
                return null;                                               // the writer did not round x here
            }

            var x = new float[rows * cols];
            Synchronize();
            Download(y, x);
            if (layout.Float4 is { } float4Functions)
            {
                var (codes4, scales4, rows4) = Float4Read(layout.Digits, rows, cols, written.Codes, written.Scales, written.Sums);
                _rounded = null;
                var own4 = Float4Quantize(plan, float4Functions, y, rows, cols);
                Synchronize();
                var (ownCodes4, ownScales4, ownRows4) = Float4Read(layout.Digits, rows, cols, own4.Codes, own4.Scales, own4.Rows);
                return new XRoundingRun(name, rows, cols, layout.Digits, 0, x, codes4, scales4, rows4, ownCodes4, ownScales4, ownRows4) { Form = XForm.E2M1Blocks16 };
            }

            var (codes, scales, chunkSums) = XRoundingRead(layout, rows, written.Codes, written.Scales, written.Sums);
            _rounded = null;
            var own = DescribedQuantize(plan, functions!.Quant, y, rows, cols, cols, sums);
            Synchronize();
            var (ownCodes, ownScales, ownSums) = XRoundingRead(layout, rows, own.Codes, own.Scales, own.Sums);
            return new XRoundingRun(name, rows, cols, layout.Digits, sums ? layout.Chunk : 0, x, codes, scales, chunkSums, ownCodes, ownScales, ownSums);
        }
        finally
        {
            Synchronize();
            (_rounding0, _rounding1, _roundingFew0, _roundingFew1) = kept;
            _rounded = null;
            foreach (var storage in made)
            {
                storage.Release();
            }
        }
    }

    // A rounding of x as DescribedQuantize lays it out, read back: the digits [digits, rows, cols], the block scales
    // [rows, cols / 32] and the chunks' sums [rows, cols / chunk] (none where the layout keeps none), from the scales' and
    // sums' [block, rows rounded up to 4].
    private (sbyte[] Codes, float[] Scales, float[] Sums) XRoundingRead(Rounding layout, int rows, ulong codesAt, ulong scalesAt, ulong sumsAt)
    {
        int cols = layout.K, ms = (rows + 3) & ~3, blocks = cols / 32, chunks = layout.Sums ? cols / layout.Chunk : 0;
        var words = new float[layout.Digits * rows * cols / 4];
        var blockScales = new float[blocks * ms];
        var chunkSums = new float[chunks * ms];
        DownloadAt(codesAt, words);
        DownloadAt(scalesAt, blockScales);
        if (chunks > 0)
        {
            DownloadAt(sumsAt, chunkSums);
        }

        var codes = System.Runtime.InteropServices.MemoryMarshal.Cast<float, sbyte>(words).ToArray();
        var scales = new float[rows * blocks];
        var sums = new float[rows * chunks];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocks; b++)
            {
                scales[r * blocks + b] = blockScales[b * ms + r];
            }

            for (int c = 0; c < chunks; c++)
            {
                sums[r * chunks + c] = chunkSums[c * ms + r];
            }
        }

        return (codes, scales, sums);
    }

    // A rounding of x to E2M1 digits as Float4Quantize lays it out, read back: each value's 4-bit code a digit [digits, rows,
    // cols] (of each 32 values' 16 bytes, byte c holds value c's code low and value 16 + c's high), each group's scale as
    // its number (the UE4M3 code c: c · 2^-9 below 8, else (8 + c mod 8) · 2^(c / 8 − 10)) [digits, rows, cols / 16], and
    // the rows' powers of two [rows].
    private (sbyte[] Codes, float[] Scales, float[] Rows) Float4Read(int digits, int rows, int cols, ulong codesAt, ulong scalesAt, ulong rowsAt)
    {
        int codeBytes = digits * rows * cols / 2, scaleBytes = digits * rows * cols / 16;
        var codeWords = new float[(codeBytes + 3) / 4];
        var scaleWords = new float[(scaleBytes + 3) / 4];
        var powers = new float[rows];
        DownloadAt(codesAt, codeWords);
        DownloadAt(scalesAt, scaleWords);
        DownloadAt(rowsAt, powers);
        var packed = System.Runtime.InteropServices.MemoryMarshal.AsBytes(codeWords.AsSpan())[..codeBytes];
        var scaleCodes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(scaleWords.AsSpan())[..scaleBytes];
        var codes = new sbyte[digits * rows * cols];
        for (int i = 0; i < codeBytes; i++)
        {
            int value = i / 16 * 32 + i % 16;                              // (i: of digit d, row r, block b, byte c)
            codes[value] = (sbyte)(packed[i] & 15);
            codes[value + 16] = (sbyte)(packed[i] >> 4);
        }

        var scales = new float[scaleBytes];
        for (int i = 0; i < scaleBytes; i++)
        {
            int code = scaleCodes[i];
            scales[i] = code < 8 ? MathF.ScaleB(code, -9) : MathF.ScaleB(8 + (code & 7), (code >> 3) - 10);
        }

        return (codes, scales, powers);
    }

    // Device memory at `address` into `destination` (the queue's work before it done).
    private void DownloadAt(ulong address, Span<float> destination)
    {
        using var operation = EnterOperation();
        MakeCurrent();
        using var use = UseStream();
        fixed (float* p = destination)
        {
            CudaDriver.Check(CudaDriver.cuMemcpyDtoH(p, address, (nuint)destination.Length * sizeof(float)), nameof(CudaDriver.cuMemcpyDtoH));
        }
    }

    // The integer product over narrow codes in tile shape `shape`, k split in up to `splits` parts (each whole spans of W;
    // their sums added in order): x rounded to int8 a block of 32 values once (DescribedQuantize, with its chunks' code
    // sums where the plan has minimums), then the codes made int8 in registers by int8 tensor cores (PtxKernels.DescribedNarrow).
    // `rounded`: x as DescribedQuantize rounded it already for this plan (a group sharing x), not rounded again.
    // `variant` (PtxKernels.NarrowVariants): the pragma's kernel (NarrowThroughput); stream-k (NarrowStreamed: `splits`
    // unused) on a grid of the blocks resident at once, a tile split between blocks added by its last block from the planes
    // of partials (at most the steps a block takes over a tile's spans, plus one), its counts in StreamCounters.
    // `independent`: launched after the kernel before it has ended (not as its programmatic dependent).
    private bool RunDescribedNarrow(DescribedPlan plan, int shape, int variant, int splits, Storage x, Storage w, Storage y, int m, int n, int k,
        (ulong Codes, ulong Scales, ulong Sums)? rounded = null, bool independent = false)
    {
        if (!DescribedNarrowTakes(plan, w.Description!, m, k, shape, variant) || !DescribedRow(plan, w.Description!, k, out int rowBytes, out int align)
            || Described(plan, align, true) is not { } functions)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        bool mins = plan.Factors.Any(f => f.Min);
        var tile = PtxKernels.NarrowTiles[shape];
        int index = shape * PtxKernels.NarrowVariants + variant;
        uint shared = (uint)PtxKernels.DescribedNarrowShared(plan, align, shape);
        int kp = DescribedPadded(plan, k), spans = kp / PtxKernels.DescribedMmaSpan(plan);
        var (q, s, sums) = rounded ?? DescribedQuantize(plan, functions.Quant, x, m, k, kp, mins);
        if ((variant & PtxKernels.NarrowStreamed) != 0)
        {
            long tiles = (long)((n + tile.RowsW - 1) / tile.RowsW) * ((m + tile.RowsX - 1) / tile.RowsX), total = tiles * spans;
            if (functions.NarrowResident[index] == 0)
            {
                MakeCurrent();
                functions.NarrowResident[index] = CudaDriver.cuOccupancyMaxActiveBlocksPerMultiprocessor(out int each, functions.Narrow[index], tile.Threads, shared) == 0
                    ? Math.Max(1, each) * Math.Max(1, _limits.Multiprocessors) : Math.Max(1, _limits.Multiprocessors);
            }

            int grid = (int)Math.Min(total, functions.NarrowResident[index]);
            int planes = (int)Math.Min(grid, spans / Math.Max(1, total / grid) + 2);    // a block takes at least total / grid steps
            var parts = _splitPartials.Get(this, planes * m * n);
            t_sharedBytes = shared;
            t_independent = independent;
            Launch(functions.Narrow[index], (uint)grid, 1, 1, (uint)tile.Threads, 1,
                q, s, P(w), P(y), sums, P(parts), P(StreamCounters((int)tiles)), U(m), U(n), U(k), U(kp), U(rowBytes), 0UL);
            return true;
        }

        int per = (spans + splits - 1) / splits, used = (spans + per - 1) / per;
        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        t_sharedBytes = shared;
        t_independent = independent;
        Launch(functions.Narrow[index], (uint)((n + tile.RowsW - 1) / tile.RowsW), (uint)((m + tile.RowsX - 1) / tile.RowsX), (uint)used, (uint)tile.Threads, 1,
            q, s, P(w), P(target), sums, 0UL, 0UL, U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    private Storage? _streamCounters;

    // Zeroed arrival counts of the stream-k products' split tiles, one a tile (the last block of a tile sets its count
    // to zero again). A larger buffer replaces a smaller one without freeing it: recorded graphs may still use the old one.
    private Storage StreamCounters(int tiles)
    {
        var current = Volatile.Read(ref _streamCounters);
        if (current is null || current.Length < tiles)
        {
            current = Allocate(Math.Max(tiles, 4096), zeroed: true);
            Volatile.Write(ref _streamCounters, current);
        }

        return current;
    }

    // The described lane's variants: the rows product's lanes 30 + split (log2 of the warps a group of 8 weight rows takes:
    // 0 - 3), the tensor-core product's 100 + 4 · its tile shape + its k split's place in DescribedSplits, the float16
    // tensor cores' 120 + the same, the integer product's 40 + it, the integer product over narrow codes' 200 + 16 · its
    // tile shape (PtxKernels.NarrowTiles) + 8 where the kernel carries the mma_throughput pragma + its way (its k split's
    // place, or NarrowStreamWay: stream-k), the rows product reading the weights where they lie (few rows, rows of whole
    // pattern blocks) 60 + split, the float tile 300 + 4 · its tile shape (PtxKernels.DescribedTiles: its rows, columns and
    // block of sums) + its k split's place.
    private const int DescribedRowsLane = 30, DescribedMmaLane = 100, DescribedIntLane = 40, DescribedNarrowLane = 200, DescribedHalfLane = 120,
        DescribedDirectLane = 60, NarrowStreamWay = 4, DescribedTileLane = 300;

    // The float tile's lanes' range (every tile shape's).
    private static readonly int TileLaneEnd = DescribedTileLane + 4 * PtxKernels.DescribedTiles.Length;

    // Whether the float tile in tile shape `shape` takes the product (PtxKernels.DescribedTileReads: a plain float weight):
    // prompts, any k and n (the kernel's loads as wide as the rows' alignment lets them be, k's tail its last step, n's
    // and m's edges inside it), the module of the rows' alignment (the rows product's) has the kernel; its kernels.
    private bool DescribedTileTakes(DescribedPlan plan, TypeDescription description, int m, int k, int shape,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out DescribedFunctions? functions)
    {
        functions = m > PtxKernels.TypedGemvRows[^1] && k > 0 && PtxKernels.DescribedTileReads(plan) && DescribedRow(plan, description, k, out _, out int align)
            && (long)m * k <= int.MaxValue ? Described(plan, align, k % 2 == 0) : null;
        return functions is not null && functions.Tile[shape] != 0;
    }

    // The float tile's k splits a shape is offered (each part at least two steps of 8, k's tail one).
    private static bool TileSplits(int k, int splits) => splits == 1 || (k + 7) / 8 >= 2 * splits;

    // The float tile in tile shape `shape`, k split in up to `splits` parts (each whole steps of 8, the last split's last step
    // k's tail; their sums added in order by SplitSum): x float32 as it is, W's stored values widened in registers
    // (PtxKernels.DescribedTile). Its loads as wide as the rows' alignment lets them be: at a k off the grid of 8 (3547: a
    // float32 row of 14188 bytes, 4-byte aligned) the same lane in its order (the zeros past k add nothing), where it was not
    // offered before and the rows product took the prompt. R5: K2 measured
    // the float32 SIMT tile with 16-bit weights widened in registers faster than its research kernel's 16-bit tensor-core
    // routes that pass the 1e-6 floor (f16 x 2 terms, bf16 x 3 terms); Idrak's own (the term lanes, CudaBackend.Terms.cs)
    // are measured beside it, the tile the first candidate. One float32 sum over k = 6144 fails the floor on a real down
    // projection (1.40e-6), block sums of 8, 32 and 64 values pass (5.1e-7, 2.7e-7, 2.3e-7): the three are the tuner's
    // candidates.
    private bool RunDescribedTile(DescribedPlan plan, int shape, int splits, Storage x, Storage w, Storage y, int m, int n, int k)
    {
        if (!DescribedTileTakes(plan, w.Description!, m, k, shape, out var functions))
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        // The splits' partials one scratch block at most (an int's count of floats); k's steps of 8, its tail one.
        var (rows, columns, _) = PtxKernels.DescribedTiles[shape];
        splits = (int)Math.Clamp(int.MaxValue / Math.Max(1L, (long)m * n), 1, splits);
        int steps = (k + 7) / 8, per = (steps + splits - 1) / splits * 8, used = (k + per - 1) / per;
        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        Launch(functions.Tile[shape], (uint)((n + columns - 1) / columns), (uint)((m + rows - 1) / rows), (uint)used, 256, 1,
            P(x), P(w), P(target), U(m), U(n), U(k), U(per), used == 1 ? 0UL : (ulong)m * (ulong)n);
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    // The generation lanes (few rows; PtxKernels.DescribedGenerationModule): the rows product by dp4a (x as int8 digits)
    // 70 + split, reading the weights where they lie 74 + split; the rows product decoding four codes at once (x as it is)
    // 80 + split and 84 + split.
    private const int DescribedDotLane = 70, DescribedDotDirectLane = 74, DescribedDecodeLane = 80, DescribedDecodeDirectLane = 84;

    private static bool IsGenerationLane(int lane) => lane is >= DescribedDotLane and < DescribedDecodeDirectLane + 4 and not (>= DescribedDotDirectLane + 4 and < DescribedDecodeLane);

    private static bool IsDotLane(int lane) => lane is >= DescribedDotLane and < DescribedDotDirectLane + 4;

    // A generation lane's form, whether it reads the weights where they lie, and its split.
    private static PtxKernels.RowsForm FormOf(int lane) => IsDotLane(lane) ? PtxKernels.RowsForm.Dot : PtxKernels.RowsForm.Decode;

    private static bool DirectOf(int lane) => (lane - DescribedDotLane) % 10 >= 4;

    private static int GenerationSplit(int lane) => (lane - DescribedDotLane) % 10 % 4;

    // The narrow lanes' range (every tile shape's).
    private static readonly int NarrowLaneEnd = DescribedNarrowLane + 16 * PtxKernels.NarrowTiles.Length;

    // A measured lane launched after the kernel before it has ended, not as its programmatic dependent (the lane's bit):
    // a prompt's narrow lane is measured both ways where the device launches dependents (IndependentKey).
    private const int IndependentLane = 1 << 12;

    private static int NarrowLane(int shape, bool throughput, int way) => DescribedNarrowLane + 16 * shape + (throughput ? 8 : 0) + way;

    private static bool IsNarrowLane(int lane) => (lane & ~IndependentLane) is var l && l >= DescribedNarrowLane && l < NarrowLaneEnd;

    // A narrow lane's tile shape, kernel variant (PtxKernels.NarrowVariants) and k split (1 for stream-k).
    private static (int Shape, int Variant, int Splits) NarrowOf(int lane)
    {
        int r = (lane & ~IndependentLane) - DescribedNarrowLane, way = r % 8;
        int variant = (r % 16 >= 8 ? PtxKernels.NarrowThroughput : 0) | (way == NarrowStreamWay ? PtxKernels.NarrowStreamed : 0);
        return (r / 16, variant, way == NarrowStreamWay ? 1 : DescribedSplits[way]);
    }

    private static string NarrowName(int lane)
    {
        var (shape, variant, splits) = NarrowOf(lane);
        var tile = PtxKernels.NarrowTiles[shape];
        string way = (variant & PtxKernels.NarrowStreamed) != 0 ? ", stream-k" : splits > 1 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $", k split in {splits}") : "";
        string pragma = (variant & PtxKernels.NarrowThroughput) != 0 ? ", the mma_throughput pragma" : "";
        string launch = (lane & IndependentLane) != 0 ? ", launched after the kernel before it" : "";
        string warps = tile.SplitWarps > 1 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $", {tile.SplitWarps} warps taking the spans in turn") : "";
        string direct = !tile.Direct ? "" : string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $", x read where it lies, {tile.Stages} stages of W");
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, int8 tensor cores over narrow codes (made int8 in registers, x as int8 digits a block of 32; {tile.RowsW} x {tile.RowsX} tiles{warps}{direct}){way}{pragma}{launch}");
    }

    // Runs a narrow lane (`rounded`: x as DescribedQuantize rounded it already).
    private bool RunNarrowLane(int lane, DescribedPlan plan, Storage x, Storage weight, Storage y, int m, int n, int k, (ulong Codes, ulong Scales, ulong Sums)? rounded = null)
    {
        var (shape, variant, splits) = NarrowOf(lane);
        return RunDescribedNarrow(plan, shape, variant, splits, x, weight, y, m, n, k, rounded, (lane & IndependentLane) != 0);
    }

    // How a described lane takes x (ProductPrecision): the rows products as it is (float32; a wide plan's in float64); the
    // integer products rounded to int8 a block of 32; the tensor cores' to bfloat16 or (each row in its power of two) float16.
    // A lane is offered only where its rounding passes the type's gate (DescribedPlan.Admits).
    private static XRounding RoutedRounding(int lane, DescribedPlan plan) => lane switch
    {
        >= DescribedHalfLane and < DescribedHalfLane + 16 => PtxKernels.MmaRounding(true),
        >= DescribedMmaLane and < DescribedMmaLane + 16 => PtxKernels.MmaRounding(false),
        _ when IsNarrowLane(lane) || IsDotLane(lane) => new XRounding(XForm.Int8Blocks, Math.Max(1, plan.XDigits)),
        _ when IsFloat4Lane(lane) => Float4Rounding(plan),
        _ when IsTermLane(lane) => TermRounding(plan),
        >= DescribedIntLane and < DescribedIntLane + 4 => PtxKernels.IntRounding,
        _ => XRounding.Exact,
    };


    /// <summary>
    /// The product of a stored weight by the described lane: its variants that take the shape, the fastest measured once
    /// on the real operands (Tune). False where the described lane does not read the weight's description.
    /// </summary>
    // `rounded`: x as DescribedQuantize rounded it already (a measurement's, for a dp4a lane).
    private bool StoredRouted(Storage x, Storage weight, Storage y, int m, int n, int k, (ulong Codes, ulong Scales, ulong Sums)? rounded = null)
    {
        if (RoutedLane(x, weight, y, m, n, k, out int carveout) is not { } lane)
        {
            return false;
        }

        return m == 0 || n == 0 || WithLaneCarveout(carveout, () => RunRouted(lane, DescribedOf(weight.Description), x, weight, y, m, n, k, sized: true, rounded));
    }

    private int? RoutedLane(Storage x, Storage weight, Storage y, int m, int n, int k) => RoutedLane(x, weight, y, m, n, k, out _);

    // The described lane's variant of a stored weight's product at the shape (StoredRouted), measured once on the real
    // operands (writing y, which the caller writes again), or null where none takes it. Recorded (ProductRoutes.Chose) once
    // a shape. `carveout`: the lane's own split at the shape (LaneCarveout), measured after the lane.
    private int? RoutedLane(Storage x, Storage weight, Storage y, int m, int n, int k, out int carveout)
    {
        carveout = NoCarveout;
        if (weight.Description is not { } description || DescribedOf(description) is not { } plan)
        {
            return null;
        }

        bool few = m <= PtxKernels.TypedGemvRows[^1];
        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        if (!Float4Reads(weight))
        {
            count = WithoutFloat4(candidates, count);                     // (scales the float4 kind's UE4M3 does not hold)
        }

        if (count == 0)
        {
            return null;
        }

        int lane = candidates[0];
        if (count > 1 && m > 0 && n > 0)
        {
            // The description's number (its fields' fingerprint, the same in every run) in F: a key saved to disk names the
            // same type in the next run.
            var key = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
            if (!TryTuned(key, candidates[..count], candidates[0], out lane))
            {
                using var from = MeasuredFrom();                           // the product's neighbour, before anything is measured
                var layouts = (_roundingFew0, _roundingFew1);
                lane = MeasureRouted(key, candidates[..count].ToArray(), x, weight, y, m, n, k);
                if (few && !IsDotLane(lane))
                {
                    // The dp4a lanes' runs left their layout for the writers of x (a norm rounding what it writes): not chosen,
                    // nothing should round x for them.
                    (_roundingFew0, _roundingFew1) = layouts;
                }
            }
        }

        if (!few && IsNarrowLane(lane) && DependentLaunches && m > 0 && n > 0)
        {
            // A prompt's narrow lane launched as the programmatic dependent of the kernel before it or after it has ended:
            // measured (cold, after its neighbour); without PDL K2 measured Q4_K's whole prompt faster.
            var independent = new TuneKey(TuneOp.ProductRoute, 6001, TuneSizes.Class(m), n, k, lane, 0, plan.Owner!.KeyNumber);
            Span<int> ways = [lane, lane | IndependentLane];
            if (!TryTuned(independent, ways, lane, out int way))
            {
                using var from = MeasuredFrom();
                way = MeasureRouted(independent, ways.ToArray(), x, weight, y, m, n, k);
            }

            lane = way;
        }

        if (m > 0 && n > 0)
        {
            var laneKey = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
            int chosenLane = lane;
            if (!LaneCarveoutKnown(laneKey, plan, chosenLane, out carveout))
            {
                using var from = MeasuredFrom();
                carveout = LaneCarveout(laneKey, plan, chosenLane, m, () => RunRouted(chosenLane, plan, x, weight, y, m, n, k, sized: true),
                    w => RunRouted(chosenLane, plan, x, w[0], y, m, n, k, sized: true), [weight], Spacer(x, m, k));
            }
        }

        if (Kept(plan.Owner!).FirstSaid(few ? m : TuneSizes.Class(m), n, k))
        {
            SayStored(description, m, n, k, $"{RoutedName(lane)}{(count > 1 ? $" (of {count} lanes)" : " (the only lane)")}");
        }

        return lane;
    }

    // The most candidates AddDescribed gives a shape (a prompt's float tile's 48 and term lanes' 20 among them).
    private const int RoutedLanes = 128;

    // The described lane's candidates: for prompts a whole-byte integer code's integer product by its k
    // splits and the integer product over narrow codes by its k splits, the float tile and the term lane by their tile
    // shapes and k splits, the block-scaled float4 product by its k splits (offered by the plan and the device; a weight
    // whose scales its kind does not hold leaves it: RoutedLane), then the rows product.
    private int AddDescribed(DescribedPlan plan, TypeDescription description, int m, int k, Span<int> into)
    {
        int count = 0;
        if (DescribedIntTakes(plan, description, m, k) && plan.Admits(RoutedRounding(DescribedIntLane, plan)))
        {
            int steps = (k + 31) / 32;
            for (int s = 0; s < DescribedSplits.Length; s++)
            {
                if (DescribedSplits[s] == 1 || steps >= 2 * DescribedSplits[s])
                {
                    into[count++] = DescribedIntLane + s;
                }
            }
        }

        foreach (bool half in (ReadOnlySpan<bool>)[true, false])
        {
            for (int shape = 0; shape < PtxKernels.NarrowTiles.Length; shape++)
            {
                if (!DescribedMmaTakes(plan, description, m, k, half, shape) || !plan.Admits(RoutedRounding(half ? DescribedHalfLane : DescribedMmaLane, plan)))
                {
                    continue;
                }

                int spans = DescribedPadded(plan, k) / PtxKernels.DescribedMmaSpan(plan);
                for (int s = 0; s < DescribedSplits.Length; s++)
                {
                    if (DescribedSplits[s] == 1 || spans >= 2 * DescribedSplits[s])
                    {
                        into[count++] = (half ? DescribedHalfLane : DescribedMmaLane) + 4 * shape + s;
                    }
                }
            }
        }

        for (int shape = 0; shape < PtxKernels.NarrowTiles.Length; shape++)
        {
            foreach (bool throughput in (ReadOnlySpan<bool>)[false, true])
            {
                int variant = throughput ? PtxKernels.NarrowThroughput : 0;
                if (!DescribedNarrowTakes(plan, description, m, k, shape, variant) || !plan.Admits(RoutedRounding(DescribedNarrowLane, plan)))
                {
                    continue;
                }

                int spans = DescribedPadded(plan, k) / PtxKernels.DescribedMmaSpan(plan);
                for (int s = 0; s < DescribedSplits.Length; s++)
                {
                    if (DescribedSplits[s] == 1 || spans >= 2 * DescribedSplits[s])
                    {
                        into[count++] = NarrowLane(shape, throughput, s);
                    }
                }

                if (DescribedNarrowTakes(plan, description, m, k, shape, variant | PtxKernels.NarrowStreamed))
                {
                    into[count++] = NarrowLane(shape, throughput, NarrowStreamWay);
                }
            }
        }

        for (int shape = 0; shape < PtxKernels.DescribedTiles.Length; shape++)
        {
            if (DescribedTileTakes(plan, description, m, k, shape, out _))
            {
                for (int s = 0; s < DescribedSplits.Length; s++)
                {
                    if (TileSplits(k, DescribedSplits[s]))
                    {
                        into[count++] = DescribedTileLane + 4 * shape + s;
                    }
                }
            }
        }

        count = AddTerms(plan, description, m, k, into, count);                     // (CudaBackend.Terms.cs)
        count = AddFloat4(plan, description, m, k, into, count);                    // (CudaBackend.Float4.cs)

        if (RowsRow(plan, description, k, out _, out _))
        {
            for (int split = 3; split >= 0; split--)
            {
                into[count++] = DescribedRowsLane + split;                          // 8, 4, 2 or 1 warps a group of 8 rows
            }

            if (m <= PtxKernels.TypedGemvRows[^1] && k % plan.PatternValues == 0)
            {
                for (int split = 3; split >= 0; split--)
                {
                    into[count++] = DescribedDirectLane + split;                    // the same, no staging
                }
            }

            count += AddGeneration(plan, description, m, k, into[count..]);
        }

        return count;
    }

    // The generation lanes where their module has the shape's kernels (few rows): the dp4a form where x's digits pass the
    // type's gate (DescribedPlan.DotReason) and x can be rounded here, the decode form; each by split, staged then direct.
    private int AddGeneration(DescribedPlan plan, TypeDescription description, int m, int k, Span<int> into)
    {
        int count = 0;
        bool pairs = k % 2 == 0;
        if (m is <= 0 or > 8 || !RowsRow(plan, description, k, out _, out int align) || (long)m * DescribedPadded(plan, k) > int.MaxValue / 2
            || Described(plan, align, pairs) is not { } functions || GenerationOf(plan, align, pairs, functions) is not { } generation)
        {
            return 0;
        }

        int variant = DescribedFewVariant(m);
        bool dot = plan.Admits(RoutedRounding(DescribedDotLane, plan)) && (functions.Quant != 0 || generation.Quant != 0);
        foreach (var (lane, kernels, on) in (ReadOnlySpan<(int, IntPtr[], bool)>)[(DescribedDotLane, generation.Dot, dot), (DescribedDotDirectLane, generation.DotDirect, dot),
            (DescribedDecodeLane, generation.Decode, true), (DescribedDecodeDirectLane, generation.DecodeDirect, true)])
        {
            if (!on || kernels[variant] == IntPtr.Zero || DirectOf(lane) && k % plan.PatternValues != 0)
            {
                continue;
            }

            for (int split = 3; split >= 0; split--)
            {
                into[count++] = lane + split;
            }
        }

        return count;
    }

    // The generation lanes' product (PtxKernels.RowsForm Dot or Decode; few rows), as RunDescribedRows runs the rows
    // product: the dp4a form on x rounded to int8 (DescribedQuantize, or `rounded`: x as it rounded it already).
    private bool RunDescribedForm(DescribedPlan plan, PtxKernels.RowsForm form, Storage x, Storage w, Storage y, int m, int n, int k, int split, bool direct,
        PtxKernels.RowsSizes? sizes = null, (ulong Codes, ulong Scales, ulong Sums)? rounded = null)
    {
        bool pairs = k % 2 == 0, dot = form == PtxKernels.RowsForm.Dot;
        if (m is < 0 or > 8 || !RowsRow(plan, w.Description!, k, out int rowBytes, out int align) || (long)Math.Max(m, 1) * DescribedPadded(plan, k) > int.MaxValue / 2
            || Described(plan, align, pairs) is not { } functions || GenerationOf(plan, align, pairs, functions) is not { } generation || direct && k % plan.PatternValues != 0)
        {
            return false;
        }

        if (m == 0 || n == 0)
        {
            return true;
        }

        int variant = DescribedFewVariant(m), rows = PtxKernels.DescribedRowCounts[variant];
        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, direct: direct, sizes: z);
        IntPtr function = z == PtxKernels.RowsSizes.First(plan) ? (dot ? (direct ? generation.DotDirect : generation.Dot) : direct ? generation.DecodeDirect : generation.Decode)[variant]
            : RowsVariant(plan, align, pairs, rows, PtxKernels.FormSuffix(form) + (direct ? "_direct" : ""), z, shared);
        IntPtr quant = functions.Quant != IntPtr.Zero ? functions.Quant : generation.Quant;
        if (function == IntPtr.Zero || dot && quant == IntPtr.Zero && rounded is null)
        {
            return false;
        }

        int perBlock = z.PerBlock(split);
        uint grid = (uint)((n + perBlock - 1) / perBlock);
        if (!dot)
        {
            t_sharedBytes = (uint)shared;
            Launch(function, grid, 1, (uint)z.Threads, 1, P(x), P(w), P(y), U(m), U(n), U(k), U(rowBytes), U(split));
            return true;
        }

        int kp = DescribedPadded(plan, k);
        var (q, s, sums) = rounded ?? DescribedQuantize(plan, quant, x, m, k, kp, plan.Factors.Any(f => f.Min));
        t_sharedBytes = (uint)shared;
        Launch(function, grid, 1, (uint)z.Threads, 1, q, P(w), P(y), s, sums, U(m), U(n), U(k), U(rowBytes), U(split), U(kp));
        return true;
    }

    // x rounded once for the dp4a lanes among `candidates` (null where none is one): their measurement times them on it,
    // as a step runs them, where the kernel that writes x (a norm, the decoding attention, the gated activation) rounds it
    // as it writes it (RoundingAheadFew, DecodeRounding, GatedRounded: the layout this rounding leaves). Null where a fused
    // rows pass wrote x (_unrounded): nothing rounds it before its products, so each dp4a lane's measured run rounds it
    // itself, as the step's run then does.
    private (ulong Codes, ulong Scales, ulong Sums)? DotRounding(DescribedPlan? plan, int[] candidates, Storage x, int m, int k)
    {
        if (plan is null || ReferenceEquals(_unrounded, x) || !candidates.Any(IsDotLane) || !RowsRow(plan, plan.Description, k, out _, out int align) || Described(plan, align, k % 2 == 0) is not { } functions
            || GenerationOf(plan, align, k % 2 == 0, functions) is not { } generation)
        {
            return null;
        }

        IntPtr quant = functions.Quant != IntPtr.Zero ? functions.Quant : generation.Quant;
        return quant == IntPtr.Zero ? null : DescribedQuantize(plan, quant, x, m, k, DescribedPadded(plan, k), plan.Factors.Any(f => f.Min));
    }

    // Each lane at its own measured sizes (a rows lane's sizes measured in its first run), as a pass runs it (ProductReplay):
    // at the module's sizes the lanes' order is not theirs (Q5_0's 1x6144->2048: the direct lane of one warp a group of 8
    // rows far slower than the staged lane at the module's sizes, at 32 lanes a row and 32 warps a block the faster of
    // the two in the step).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureRouted(TuneKey key, int[] candidates, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        var plan = DescribedOf(weight.Description);
        var spacer = Spacer(x, m, k);
        var rounded = m <= PtxKernels.TypedGemvRows[^1] ? DotRounding(plan, candidates, x, m, k) : null;
        return Tune(key, candidates, candidates[0], c => RunRouted(c, plan, x, weight, y, m, n, k, sized: true, rounded), cold: true, before: spacer,
            replay: ProductReplay([weight], (c, w) => RunRouted(c, plan, x, w[0], y, m, n, k, sized: true, rounded), spacer, m), inPass: true);
    }

    // One variant of the described lane's product (StoredRouted's candidates); `sized`: a rows lane in the sizes measured
    // for it at the shape (RoutedSizes), else the module's own.
    // `rounded`: x as DescribedQuantize rounded it already (a dp4a lane's).
    private bool RunRouted(int lane, DescribedPlan? plan, Storage x, Storage weight, Storage y, int m, int n, int k, bool sized = false,
        (ulong Codes, ulong Scales, ulong Sums)? rounded = null) => lane switch
    {
        _ when IsGenerationLane(lane) => RunDescribedForm(plan!, FormOf(lane), x, weight, y, m, n, k, GenerationSplit(lane), DirectOf(lane),
            sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k) : null, IsDotLane(lane) ? rounded : null),
        >= DescribedRowsLane and < DescribedRowsLane + 4 => RunDescribedRows(plan!, x, weight, y, m, n, k, lane - DescribedRowsLane,
            sizes: sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k) : null),
        >= DescribedDirectLane and < DescribedDirectLane + 4 => RunDescribedRows(plan!, x, weight, y, m, n, k, lane - DescribedDirectLane, direct: true,
            sizes: sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k) : null),
        >= DescribedMmaLane and < DescribedMmaLane + 16 => RunDescribedMma(plan!, (lane - DescribedMmaLane) / 4, DescribedSplits[(lane - DescribedMmaLane) % 4], false, x, weight, y, m, n, k),
        >= DescribedHalfLane and < DescribedHalfLane + 16 => RunDescribedMma(plan!, (lane - DescribedHalfLane) / 4, DescribedSplits[(lane - DescribedHalfLane) % 4], true, x, weight, y, m, n, k),
        >= DescribedIntLane and < DescribedIntLane + 4 => RunDescribedInt(plan!, DescribedSplits[lane - DescribedIntLane], x, weight, y, m, n, k),
        _ when IsNarrowLane(lane) => RunNarrowLane(lane, plan!, x, weight, y, m, n, k),
        _ when lane >= DescribedTileLane && lane < TileLaneEnd => RunDescribedTile(plan!, (lane - DescribedTileLane) / 4, DescribedSplits[(lane - DescribedTileLane) % 4], x, weight, y, m, n, k),
        _ when IsFloat4Lane(lane) => RunFloat4(lane, plan!, x, weight, y, m, n, k),
        _ when IsTermLane(lane) => RunTerms(lane, plan!, x, weight, y, m, n, k),
        _ => false,
    };

    private static string RoutedName(int lane) => lane switch
    {
        >= DescribedRowsLane and < DescribedRowsLane + 4 => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product (values decoded in registers from the stored bytes; {1 << (lane - DescribedRowsLane)} warps a group of 8 rows)"),
        >= DescribedDirectLane and < DescribedDirectLane + 4 => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product reading the stored bytes where they lie (decoded in registers; {1 << (lane - DescribedDirectLane)} warps a group of 8 rows)"),
        >= DescribedMmaLane and < DescribedMmaLane + 16 => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, bfloat16 tensor cores (the values exactly bfloat16, the weights the mma's A; x rounded to bfloat16; {PtxKernels.NarrowTiles[(lane - DescribedMmaLane) / 4].RowsW} x {PtxKernels.NarrowTiles[(lane - DescribedMmaLane) / 4].RowsX} tiles){((lane - DescribedMmaLane) % 4 == 0 ? "" : $", k split in {DescribedSplits[(lane - DescribedMmaLane) % 4]}")}"),
        >= DescribedHalfLane and < DescribedHalfLane + 16 => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, float16 tensor cores (the values exactly float16, the weights the mma's A; x rounded to float16, each row scaled into its range by a power of two; {PtxKernels.NarrowTiles[(lane - DescribedHalfLane) / 4].RowsW} x {PtxKernels.NarrowTiles[(lane - DescribedHalfLane) / 4].RowsX} tiles){((lane - DescribedHalfLane) % 4 == 0 ? "" : $", k split in {DescribedSplits[(lane - DescribedHalfLane) % 4]}")}"),
        >= DescribedIntLane and < DescribedIntLane + 4 => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, int8 tensor cores (the codes' byte planes exact, x rounded to int8 a block of 32){(lane == DescribedIntLane ? "" : $", k split in {DescribedSplits[lane - DescribedIntLane]}")}"),
        _ when IsNarrowLane(lane) => NarrowName(lane),
        _ when lane >= DescribedTileLane && lane < TileLaneEnd => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, float32 tile (x as it is, the stored values widened in registers; {PtxKernels.DescribedTiles[(lane - DescribedTileLane) / 4].Rows} x {PtxKernels.DescribedTiles[(lane - DescribedTileLane) / 4].Columns} tiles, sums a block of {PtxKernels.DescribedTiles[(lane - DescribedTileLane) / 4].Block}){((lane - DescribedTileLane) % 4 == 0 ? "" : $", k split in {DescribedSplits[(lane - DescribedTileLane) % 4]}")}"),
        _ when IsFloat4Lane(lane) => Float4Name(lane),
        _ when IsTermLane(lane) => TermLaneName(lane),
        _ when IsDotLane(lane) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product by dp4a (the codes made int8 in registers, x as int8 digits a block of 32{(DirectOf(lane) ? ", the stored bytes read where they lie" : "")}; {1 << GenerationSplit(lane)} warps a group of 8 rows)"),
        _ when IsGenerationLane(lane) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product decoding four codes at once (e2m1 pairs by cvt.rn.bf16x2.e2m1x2 where the device has it, else the table's int8s by byte permutes{(DirectOf(lane) ? ", the stored bytes read where they lie" : "")}; {1 << GenerationSplit(lane)} warps a group of 8 rows)"),
        _ => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"lane {lane}"),
    };

    // `part`: what of the shape's work the lane does, where it is not the product (a fused pass, a group's launches).
    private void SayStored(TypeDescription description, int m, int n, int k, string lane, string? part = null) =>
        ProductRoutes.Chose(Kind, string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described ({description.Values} values in {description.Bytes} bytes) {m}x{k}->{n}{(part is null ? "" : ", " + part)}"), lane);

    /// <summary>
    /// The described lane's variants that take the shape (its measured choice's candidates), and the rows product's sizes
    /// besides the module's own (SizeWays), for a proof to run each.
    /// </summary>
    public override int StoredProductWays(TypeDescription description, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        Span<int> candidates = stackalloc int[RoutedLanes];
        return DescribedOf(description) is { } plan ? AddDescribed(plan, description, m, k, candidates) + SizeWays(plan, description, m, k).Length : 0;
    }

    /// <summary>Runs the described lane's variant <paramref name="way"/> of the shape's candidates (then its sizes' ways): its name, or null where none.</summary>
    public override string? StoredProductWay(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(weight);
        using var operation = EnterOperation();
        Span<int> candidates = stackalloc int[RoutedLanes];
        if (weight.Description is not { } description || DescribedOf(description) is not { } plan || way < 0)
        {
            return null;
        }

        int lanes = AddDescribed(plan, description, m, k, candidates);
        if (way < lanes)
        {
            return RunRouted(candidates[way], plan, x, weight, y, m, n, k) ? RoutedName(candidates[way]) : null;
        }

        var sized = SizeWays(plan, description, m, k);
        if (way - lanes >= sized.Length)
        {
            return null;
        }

        var (lane, sizes) = sized[way - lanes];
        bool direct = lane >= DescribedDirectLane;
        return RunDescribedRows(plan, x, weight, y, m, n, k, lane - (direct ? DescribedDirectLane : DescribedRowsLane), direct, sizes)
            ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"{RoutedName(lane)}, sizes: {sizes.Stages} stages, spans of {sizes.Span} pattern blocks, {sizes.Turn} a turn, {sizes.Ahead} ahead, {sizes.Lanes} lanes a row, {sizes.Warps} warps a block")
            : null;
    }

    /// <summary>
    /// Runs the float tile (a plain float weight's prompts) in tile shape <paramref name="shape"/> (PtxKernels.DescribedTiles),
    /// k split in up to <paramref name="splits"/> parts, as its lane runs it (tests: each shape and split at any width); false
    /// where it does not take the product.
    /// </summary>
    internal bool FloatTile(int shape, int splits, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(weight);
        using var operation = EnterOperation();
        return weight.Description is { } description && DescribedOf(description) is { } plan && RunDescribedTile(plan, shape, splits, x, weight, y, m, n, k);
    }

    /// <summary>The float tile's lanes among the measured choice's candidates at a shape (tests: each tile shape by its k splits).</summary>
    internal int FloatTileLanes(TypeDescription description, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = DescribedOf(description) is { } plan ? AddDescribed(plan, description, m, k, candidates) : 0, tiles = 0;
        foreach (int lane in candidates[..count])
        {
            tiles += lane >= DescribedTileLane && lane < TileLaneEnd ? 1 : 0;
        }

        return tiles;
    }

    /// <summary>
    /// How the described lane's way <paramref name="way"/> takes x (its sizes' ways: as the rows product does), or the
    /// measured choice's at the shape (way −1; null before it is measured): a proof holds it to the type's gate.
    /// </summary>
    public override XRounding? StoredProductRounding(int way, TypeDescription description, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (DescribedOf(description) is not { } plan)
        {
            return null;
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int lanes = AddDescribed(plan, description, m, k, candidates);
        if (way >= 0)
        {
            return way < lanes ? RoutedRounding(candidates[way], plan) : way - lanes < SizeWays(plan, description, m, k).Length ? XRounding.Exact : null;
        }

        if (lanes == 0)
        {
            return null;
        }

        bool few = m <= PtxKernels.TypedGemvRows[^1];
        var key = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, lanes, 0, plan.Owner!.KeyNumber);
        return lanes == 1 ? RoutedRounding(candidates[0], plan) : TryTuned(key, candidates[..lanes], candidates[0], out int lane) ? RoutedRounding(lane, plan) : null;
    }

    // The rows product's sizes a proof runs besides the module's own: each size's other candidates whose shared memory and
    // threads fit here, the others the module's, on the 8-warp lanes (a size's code is the same for every split; 4 warps a
    // block on the 4-warp lanes), staged and (few rows of whole pattern blocks) direct.
    private (int Lane, PtxKernels.RowsSizes Sizes)[] SizeWays(DescribedPlan plan, TypeDescription description, int m, int k)
    {
        if (!RowsRow(plan, description, k, out _, out int align))
        {
            return [];
        }

        var ways = new List<(int, PtxKernels.RowsSizes)>();
        var first = PtxKernels.RowsSizes.First(plan);
        Span<int> values = stackalloc int[16];
        foreach (bool direct in (ReadOnlySpan<bool>)[false, true])
        {
            if (direct && (m > PtxKernels.TypedGemvRows[^1] || k % plan.PatternValues != 0))
            {
                continue;
            }

            for (int place = 0; place < SizePlaces; place++)
            {
                int count = SizeCandidates(plan, direct, place, values);
                for (int i = 0; i < count; i++)
                {
                    var sizes = WithSize(first, direct, place, values[i]);
                    if (values[i] != SizeOf(first, direct, place) && sizes.Threads <= _limits.MaxThreadsPerBlock
                        && PtxKernels.DescribedRowsShared(plan, align, DescribedRowsOf(m), PtxKernels.Epilogue.None, direct, sizes) <= _limits.SharedPerBlockOptin)
                    {
                        ways.Add(((direct ? DescribedDirectLane : DescribedRowsLane) + (sizes.Holds(3) ? 3 : 2), sizes));
                    }
                }
            }
        }

        return [.. ways];
    }
}
