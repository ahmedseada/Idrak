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
    [ReadsStored(nameof(weight))]
    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (StoredRouted(x, weight, y, m, n, k))
        {
            return;
        }

        base.StoredMatMulKernel(x, weight, y, m, n, k);
    }

    // The kernels adding a product's k splits in split order (PtxKernels.SplitSum: split_sum_parts writes their sum,
    // split_add_parts adds it to what the output holds, times beta), loaded together on first use.
    private CudaFunction? _splitSum, _splitAdd;

    private CudaFunction? SplitSum()
    {
        LoadSplitSums();
        return _splitSum;
    }

    private CudaFunction? SplitAdd()
    {
        LoadSplitSums();
        return _splitAdd;
    }

    private void LoadSplitSums()
    {
        if (_splitSum != IntPtr.Zero)
        {
            return;
        }

        lock (_typedLock)
        {
            if (_splitSum == IntPtr.Zero)
            {
                var ((name, _), text) = Ptx(PtxKernels.SplitSum, made => made.Source);
                var kernels = LoadDynamicModule(name, [name, "split_add_parts"], text, [0, 0], out string? reason)
                    ?? throw new CudaException($"The described lane's split sum did not load: {reason}");
                _splitAdd = kernels[1];
                _splitSum = kernels[0];
            }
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

        var kept = plan.Separate(SeparateSlot, out bool added);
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
                plan.Forget(SeparateSlot);
            }

            _keptPlans.Clear();
        }

        if (_separate && Interlocked.Exchange(ref _separateSlotFreed, 1) == 0)
        {
            lock (s_freeSeparateSlots)
            {
                s_freeSeparateSlots.Push(SeparateSlot);                    // the number passes to the next separate backend
            }
        }
    }

    // A separate backend's number of its own while it lives (CudaTypePlan.Separate holds its parts of each type there): a
    // number given back by a disposed one, else the next; 0 for a device's own backend (which keeps its parts by ordinal).
    internal int SeparateSlot { get; }

    private static readonly Stack<int> s_freeSeparateSlots = new();
    private static int s_nextSeparateSlot;
    private int _separateSlotFreed;

    private static int TakeSeparateSlot()
    {
        lock (s_freeSeparateSlots)
        {
            return s_freeSeparateSlots.Count > 0 ? s_freeSeparateSlots.Pop() : s_nextSeparateSlot++;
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

            (Rows, RowsDirect) = (new CudaFunction?[PtxKernels.DescribedRowCounts.Length], new CudaFunction?[PtxKernels.DescribedRowCounts.Length]);
            (RowsMany, RowsManyDirect, RowsGated, RowsAddNorm) = (new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few]);
            (Mma, HalfMma) = (new CudaFunction?[PtxKernels.NarrowTiles.Length], new CudaFunction?[PtxKernels.NarrowTiles.Length]);
            Narrow = new CudaFunction?[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants];
            Tile = new CudaFunction?[PtxKernels.DescribedTiles.Length];
            All = new CudaFunction[kernels.Length];
            for (int made = 0; made < kernels.Length; made++)
            {
                var kernel = kernels[made];
                var function = All[made] = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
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

        }

        public CudaFunction?[] Rows { get; }

        // The same reading the weights where they lie (no staging; rows of whole pattern blocks).
        public CudaFunction?[] RowsDirect { get; }

        // The same over a group of 2 or 3 weights sharing x in one launch (few rows: DescribedRowCounts up to 8), staged or
        // reading the weights where they lie.
        public CudaFunction?[] RowsMany { get; }

        public CudaFunction?[] RowsManyDirect { get; }

        // The fused few-row variants (DescribedRowCounts up to 8; zero where the module has none: its shared memory past the
        // device's): the gate/up pair's act(gate) · up, a product's residual + y and its RMS norm.
        public CudaFunction?[] RowsGated { get; }

        public CudaFunction?[] RowsAddNorm { get; }

        public CudaFunction?[] Mma { get; }

        // x packed to bfloat16 pairs for the tensor-core product (zero where the module has none).
        public CudaFunction? Pack { get; }

        // The float16 tensor-core product and its packing of x (zero where the module has none: values not all float16).
        public CudaFunction?[] HalfMma { get; }

        public CudaFunction? HalfPack { get; }

        public CudaFunction? Widen { get; }

        // A whole-byte integer code's integer product and x's rounding to int8 (zero where the module has none).
        public CudaFunction? Quant { get; }

        public CudaFunction? Int { get; }

        // The integer product over narrow codes, [shape · NarrowVariants + variant] (zero where the module has none).
        public CudaFunction?[] Narrow { get; }

        // The float tile (a plain float weight's prompts: PtxKernels.DescribedTile), a tile shape each (zero where the module has none).
        public CudaFunction?[] Tile { get; }

        // The blocks of a stream-k narrow kernel resident at once ([shape · NarrowVariants + variant]; 0 until read, at the
        // split the kernel is loaded with: a lane's own split may hold fewer, and its grid's extra blocks then wait their
        // turn, as a tile's last block adds the partials and none waits for another).
        public int[] NarrowResident { get; } = new int[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants];

        // The fused gate/up tiles (NarrowGatedOf, CudaBackend.PromptGated.cs: each its own module, loaded the first time a
        // prompt's pair asks for it), [(shape · NarrowVariants + variant) · 4 + activation]: null where it does not load;
        // NarrowGatedTried once asked (written after NarrowGated).
        public CudaFunction?[] NarrowGated { get; } = new CudaFunction?[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants * 4];

        public bool[] NarrowGatedTried { get; } = new bool[PtxKernels.NarrowTiles.Length * PtxKernels.NarrowVariants * 4];

        // The stored lookup: a table's rows read through the plan (zero where the module has none: its shared memory past the device's).
        public CudaFunction? Gather { get; }

        // Every kernel of the module, in the order resolved.
        public CudaFunction[] All { get; }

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
        public CudaFunction? GainRows { get; set; }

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

        // The gradient kernel (GradientOf, CudaBackend.StoredGradient.cs: loaded the first time the input's gradient through a
        // weight of the type asks), null where it does not load; GradientTried once it was asked (written after Gradient).
        public CudaFunction? Gradient { get; set; }

        public bool GradientTried
        {
            get => Volatile.Read(ref _gradientTried);
            set => Volatile.Write(ref _gradientTried, value);
        }

        private bool _gradientTried;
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

            (Dot, DotDirect, Decode, DecodeDirect) = (new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few]);
            (Words, WordsDirect, WideDirect, WideSharedDirect) = (new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few], new CudaFunction?[few]);
            All = new CudaFunction[kernels.Length];
            for (int made = 0; made < kernels.Length; made++)
            {
                var kernel = kernels[made];
                var function = All[made] = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                switch (kernel.Role)
                {
                    case PtxKernels.DescribedRole.Dot: Dot[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.DotDirect: DotDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Decode: Decode[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.DecodeDirect: DecodeDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Words: Words[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.WordsDirect: WordsDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.WideDirect: WideDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.WideSharedDirect: WideSharedDirect[kernel.Index] = function; break;
                    case PtxKernels.DescribedRole.Quant: Quant = function; break;
                    default: throw new CudaException($"{kernel.Name}: a generation kernel of no lane's role ({kernel.Role})");
                }
            }

            Converts = converts;
        }

        public CudaFunction?[] Dot { get; }

        public CudaFunction?[] DotDirect { get; }

        public CudaFunction?[] Decode { get; }

        public CudaFunction?[] DecodeDirect { get; }

        // The words form's (PtxKernels.RowsForm.Words), staged and direct, by rows count.
        public CudaFunction?[] Words { get; }

        public CudaFunction?[] WordsDirect { get; }

        // The wide form's (PtxKernels.RowsForm.Wide), reading the weights where they lie, by rows count.
        public CudaFunction?[] WideDirect { get; }

        // The wide form's with x staged in shared memory (PtxKernels.RowsForm.WideShared), by rows count.
        public CudaFunction?[] WideSharedDirect { get; }

        // x rounded to int8 (DescribedQuant), where the described module has none.
        public CudaFunction? Quant { get; }

        // Whether the decode form converts e2m1 pairs (else the table's int8s by byte permutes).
        public bool Converts { get; }

        public CudaFunction[] All { get; }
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
                if (!PtxKernels.DotReads(plan, tried) && !PtxKernels.DecodeReads(plan, tried, specific) && !PtxKernels.WordsReads(plan, tried) && !PtxKernels.WideReads(plan, tried))
                {
                    continue;
                }

                var ((kernels, _), text) = Ptx(header => PtxKernels.DescribedGenerationModule(header, plan, align, pairs, _limits.SharedPerBlockOptin, tried, specific, functions.Quant is null),
                    made => made.Source);
                if (kernels.Length == 0)
                {
                    continue;
                }

                if (BelowTarget(text.Target) is { } below)
                {
                    reason = below;
                    continue;
                }

                if (LoadModuleText(name, text, out reason) is { } module)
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

    // Whether `key` is a lane's own setting (its split, its rows and warps: the lane key's variant · 100000 + a code, as
    // LaneCarveoutKey and the rows product's two-step search make them), not a choice among compositions or kernels.
    internal static bool IsLaneKey(TuneKey key) => key.Variant >= 100000;

    // The key of the split of the lane chosen at `key` (a key of its own: the lane key's variant · 100000 + 90000 + the lane).
    private static TuneKey LaneCarveoutKey(TuneKey key, int lane) => key with { Variant = key.Variant * 100000 + 90000 + lane };

    // The split of the lane chosen at `key`, measured at the key's own shape as the lane was (cold for a prompt, replayed as
    // a step runs it): `run` runs the chosen lane with every launch of it given the split being timed (LaneCarve), `runOn`
    // the same on rotated weights. K12's stage 2 measured it against the type's one split (a lower prompt regret, and none
    // of the 16-bit types' slow prompts the one split gave). The split is a function's attribute: each launch of a lane
    // sets it (LaunchGrid), so a kernel shared by shapes takes each shape's own as it is launched; a replay's graphs get it
    // before each replay (Replayed.Prepare), on the kernels the lane's first run launched.
    private int LaneCarveout(TuneKey key, DescribedPlan plan, int lane, int m, Action<LaneCarve> run, Action<Storage[], LaneCarve>? runOn, Storage[] rotated,
        Action? spacer)
    {
        var candidates = CarveoutCandidates(plan);
        var carveKey = LaneCarveoutKey(key, lane);
        if (TryTuned(carveKey, candidates, candidates[0], out int known))
        {
            return known;
        }

        var functions = new List<CudaFunction>();
        LaneCarve Under(int carveout) => new(carveout, functions.Count == 0 ? functions : null);   // the lane's kernels, from its first run
        var replay = runOn is null ? null : ProductReplay(rotated, (c, w) => runOn(w, Under(c)), spacer, m);
        if (replay is not null)
        {
            replay = replay with { Prepare = c => functions.ForEach(f => OneCarveout(f, c)) };
        }

        return Tune(carveKey, candidates, 0, c => run(Under(c)), cold: true, before: spacer, replay: replay, inPass: true);
    }

    // Whether the split of the lane chosen at `key` is known (measured or read), and it.
    private bool LaneCarveoutKnown(TuneKey key, DescribedPlan plan, int lane, out int carveout, double widen = 0)
    {
        var candidates = CarveoutCandidates(plan);
        return TryTuned(LaneCarveoutKey(key, lane), candidates, candidates[0], out carveout, widen);
    }

    // The split for the launches being made (NoCarveout: none).
    internal const int NoCarveout = int.MinValue;

    /// <summary>
    /// The split of each SM's L1 and shared memory (OneCarveout) a lane's launches take, handed down with them to each
    /// launch (LaunchSettings.Carve), never left on a thread: none (the default: each kernel launched as it is), or a lane's
    /// split, with the list a measurement's first run adds the kernels it launched to (its replays' Prepare gives them the
    /// split being timed). A lane inside another's (a group's products, a fused pass's product) takes its own split, the
    /// list kept.
    /// </summary>
    internal readonly struct LaneCarve
    {
        // The split + 2 (OneCarveout's -1 to 100), 0 for none: the default value is none.
        private readonly int _stored;

        public LaneCarve(int carveout, List<CudaFunction>? functions = null)
        {
            _stored = carveout == NoCarveout ? 0 : carveout + 2;
            Functions = functions;
        }

        /// <summary>Whether a split is given (else each kernel is launched as it is).</summary>
        public bool Given => _stored != 0;

        /// <summary>The split given; NoCarveout where none is.</summary>
        public int Carveout => _stored == 0 ? NoCarveout : _stored - 2;

        /// <summary>The list the kernels launched with the split are added to (a measurement's first run), or null.</summary>
        public List<CudaFunction>? Functions { get; }

        /// <summary>A lane's launches inside this one's: <paramref name="carveout"/> (NoCarveout: none), this one's list kept.</summary>
        public LaneCarve With(int carveout) => new(carveout, Functions);

        /// <summary>The same where <paramref name="carveout"/> is a split; this one where it is NoCarveout (a lane whose split is unknown keeps the enclosing one's).</summary>
        public LaneCarve Within(int carveout) => carveout == NoCarveout ? this : With(carveout);
    }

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
            var ((kernels, _), text) = Ptx(header => PtxKernels.DescribedModule(header, plan, align, pairs, _limits.SharedPerBlockOptin, _limits.Features), made => made.Source);
            bool tried = BelowTarget(text.Target) is null;
            var functions = BelowTarget(text.Target) is { } below ? null : LoadDescribedText(plan, moduleName, kernels, text, out below);
            if (functions is null && tried)
            {
                // The text of the device's own features, refused by its driver: the generator's fault (a proof fails on it).
                KeepFailure($"{moduleName}: its features' text did not load: {below}");
            }

            if (functions is null && (_limits.Features & ~CudaFeatures.Graphs) != CudaFeatures.None)
            {
                ((kernels, _), text) = Ptx(header => PtxKernels.DescribedModule(header, plan, align, pairs, _limits.SharedPerBlockOptin, CudaFeatures.None), made => made.Source);
                functions = LoadDescribedText(plan, moduleName, kernels, text, out string? plain);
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
    private DescribedFunctions? LoadDescribedText(DescribedPlan plan, string moduleName, PtxKernels.DescribedKernel[] kernels, PtxText source, out string? reason)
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
        PtxKernels.RowsSizes? sizes = null, LaneCarve carve = default)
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
        CudaFunction? function = z == PtxKernels.RowsSizes.First(plan) ? (direct ? functions.RowsDirect[variant] : functions.Rows[variant])
            : RowsVariant(plan, align, k % 2 == 0, rows, direct ? PtxKernels.RowsKind.Direct : PtxKernels.RowsKind.Plain, z, shared);
        if (function == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(new LaunchSettings(Carve: carve), functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        int perBlock = z.PerBlock(split);
        Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), function, (uint)((n + perBlock - 1) / perBlock), (uint)((m + rows - 1) / rows),
            (uint)z.Threads, 1, P(input), P(w), P(y), U(m), U(n), U(k), U(rowBytes), U(split));
        return true;
    }

    // A rows product kernel in sizes other than the module's (a measured candidate, or a measured choice: RowsSizesFor), a
    // module of its own loaded once a type and device and kept in the type's CUDA plan; 0 where its shared memory passes
    // what a block may take here or it does not load.
    private CudaFunction? RowsVariant(DescribedPlan plan, int align, bool pairs, int rows, PtxKernels.RowsKind kind, PtxKernels.RowsSizes sizes, int shared, bool parallel = false)
    {
        var kept = Kept(plan.Owner!);
        var at = new CudaTypePlan.VariantAt(align, pairs, rows, kind, sizes);
        if (!at.Fits)
        {
            return null;                                                   // sizes no measurement offers: no variant
        }

        if (kept.TryVariant(at, out CudaFunction? known))
        {
            return known;
        }

        return LoadRowsVariant(kept, plan, align, pairs, rows, kind, sizes, shared, at, parallel);
    }

    // Loads the rows product's kernels in `sizes` that are not loaded yet side by side (each a module of its own, the
    // driver's linker on a thread of its own: ComputeResources.CudaParallelCompile, on ComputeResources.CudaCompileThreads),
    // as a measurement's candidates: one after another, their compiles took most of a model's first run (Q5_0, measuring
    // every lane at its own sizes).
    private void PreloadRowsVariants(DescribedPlan plan, int align, bool pairs, int rows, PtxKernels.RowsKind kind, PtxKernels.Epilogue epilogue, bool direct,
        PtxKernels.RowsSizes[] sizes)
    {
        var kept = Kept(plan.Owner!);
        // (each size once: the candidates are distinct as made)
        var missing = sizes.Where(z => z != PtxKernels.RowsSizes.First(plan) && !kept.TryVariant(new CudaTypePlan.VariantAt(align, pairs, rows, kind, z), out _))
            .ToArray();
        if (missing.Length < 2)
        {
            return;
        }

        var parallelism = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, ComputeResources.CudaCompileThreads ?? ComputeResources.MaxCpuThreads) };
        Parallel.ForEach(missing, parallelism, z => RowsVariant(plan, align, pairs, rows, kind, z, RowsLoadShared(plan, align, rows, kind, epilogue, direct, z), parallel: true));
    }

    // The dynamic shared memory a rows product variant is loaded with: its own (DescribedRowsShared), or for the wide form
    // with x staged (RowsKind.WideSharedDirect, whose launches add x's rows of k floats) what a block may take here.
    private int RowsLoadShared(DescribedPlan plan, int align, int rows, PtxKernels.RowsKind kind, PtxKernels.Epilogue epilogue, bool direct, PtxKernels.RowsSizes sizes) =>
        kind == PtxKernels.RowsKind.WideSharedDirect ? _limits.SharedPerBlockOptin : PtxKernels.DescribedRowsShared(plan, align, rows, epilogue, direct, sizes);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private CudaFunction? LoadRowsVariant(CudaTypePlan.OnDevice kept, DescribedPlan plan, int align, bool pairs, int rows, PtxKernels.RowsKind kind, PtxKernels.RowsSizes sizes,
        int shared, CudaTypePlan.VariantAt at, bool parallel = false)
    {
        if (parallel)
        {
            // Compiled outside the lock (each its own module); kept under it, the first kept where two raced.
            CudaFunction? loaded = null;
            if (shared <= _limits.SharedPerBlockOptin)
            {
                var ((kernel, _), text) = Ptx(header => PtxKernels.DescribedRowsModule(header, plan, align, pairs, rows, PtxKernels.RowsKindSuffix(kind), sizes, _limits.Features, _limits.SpecificTarget),
                    made => made.Source);
                if (BelowTarget(text.Target) is null && LoadDynamicModule(kernel, [kernel], text, [shared], out _, Carveout(plan)) is { } kernels)
                {
                    loaded = kernels[0];
                }
            }

            lock (_typedLock)
            {
                if (kept.TryVariant(at, out CudaFunction? known))
                {
                    return known;
                }

                kept.KeepVariant(at, loaded);
                return loaded;
            }
        }

        lock (_typedLock)
        {
            if (kept.TryVariant(at, out CudaFunction? known))
            {
                return known;
            }

            CudaFunction? function = null;
            if (shared <= _limits.SharedPerBlockOptin)
            {
                var ((kernel, _), text) = Ptx(header => PtxKernels.DescribedRowsModule(header, plan, align, pairs, rows, PtxKernels.RowsKindSuffix(kind), sizes, _limits.Features, _limits.SpecificTarget),
                    made => made.Source);
                if (BelowTarget(text.Target) is null && LoadDynamicModule(kernel, [kernel], text, [shared], out _, Carveout(plan)) is { } kernels)
                {
                    function = kernels[0];
                }
            }

            kept.KeepVariant(at, function);
            return function;
        }
    }

    // The rows product's sizes (PtxKernels.RowsSizes) for a lane measured at a shape: each size in turn, the staged kernels'
    // ring of stages and then their span, the direct kernels' pattern blocks a turn and then those asked for ahead, then
    // the lanes a weight row takes and the warps a block, measured among its candidates (those whose shared memory and
    // threads fit what a block may take here, and whose block holds the lane's group of warps) on the real operands (cold,
    // as the lanes are), the sizes before it as measured; the module's own (RowsSizes.First) before a measurement can be
    // made. `key` is the lane's choice's key, its variant made the size's own (with the lane, the size's place and the size
    // before it) and its rows as SizeRows keys them; `run(state, sizes)` the lane's launch in those sizes (no closure
    // unless a size is measured). False where `run` is null and a size would be measured (`sizes` then as far as they are
    // known). `streamed`: the weights the lane's launch reads lie past the device's last cache (Streamed), its lanes and
    // warps then timed every pair.
    private bool RowsSizesFor<TState>(TuneKey key, int lane, DescribedPlan plan, int align, bool pairs, int rows, PtxKernels.RowsKind kind, PtxKernels.Epilogue epilogue, bool direct,
        (Storage X, int M, int K) spacer, TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool>? run, out PtxKernels.RowsSizes sizes, Storage[]? rotated = null,
        double widen = 0, bool streamed = false)
    {
        sizes = PtxKernels.RowsSizes.First(plan);
        Span<int> candidates = stackalloc int[16], values = stackalloc int[16], step = stackalloc int[16];
        Span<bool> keyed = stackalloc bool[SizePlaces];
        int[]?[]? tiedAt = null;                                           // a measured place's tie (its values, the winner first)
        int before = 0, split = LaneSplit(lane);
        for (int place = 0; place < SizePlaces; place++)
        {
            int first = SizeOf(sizes, direct, place), count = 0, firstAt = -1;   // the module's size: its position as placed
            int offered = SizeCandidates(plan, direct, place, candidates);
            for (int i = 0; i < offered; i++)
            {
                var candidate = WithSize(sizes, direct, place, candidates[i]);
                if ((kind == PtxKernels.RowsKind.WideSharedDirect ? XStagedFits(plan, align, rows, spacer.K, candidate)
                        : PtxKernels.DescribedRowsShared(plan, align, rows, epilogue, direct, candidate) <= _limits.SharedPerBlockOptin)
                    && candidate.Threads <= _limits.MaxThreadsPerBlock && candidate.Holds(split))
                {
                    firstAt = candidates[i] == first ? count : firstAt;
                    values[count++] = candidates[i];
                }
            }

            // A place with one candidate here, or none that loads besides the module's: its size stays the module's (where the
            // first of a kind's two stays, so does the second, measured in its terms).
            bool stays = count <= 1 || firstAt < 0;
            int chosen = first;
            var sizeKey = SizeKey(key, lane, rows, place, before);
            bool known = stays || TryTuned(sizeKey, values[..count], first, out chosen, widen);
            if (!known && place == SizePlaces - 1 && !_limits.SizesJoint && !streamed && TwoSteps(values[..count], out int startWarps))
            {
                // The lanes and warps in two steps (TwoSteps): the lanes a row at the start's warps (a key of its own), then
                // the warps a block at the lanes chosen (the place's key), each step's candidates compiled and timed alone.
                int stepCount = 0, stepAt = -1;
                foreach (int value in values[..count])
                {
                    if (value % 1000 == startWarps)
                    {
                        stepAt = value == first ? stepCount : stepAt;      // the module's own size, always kept
                        step[stepCount++] = value;
                    }
                }

                int lanesPick = step[0];
                var lanesKey = sizeKey with { Variant = sizeKey.Variant + LanesStepKey };
                if (stepCount > 1 && !TryTuned(lanesKey, step[..stepCount], stepAt >= 0 ? step[stepAt] : step[0], out lanesPick, widen))
                {
                    int loaded = LoadedSizes(step[..stepCount], ref stepAt, sizes, plan, align, pairs, rows, kind, epilogue, direct, place);
                    lanesPick = loaded > 0 ? step[0] : first;
                    if (loaded > 1)
                    {
                        if (run is null)
                        {
                            return false;
                        }

                        lanesPick = MeasureSize(lanesKey, step[..loaded].ToArray(), Math.Max(0, stepAt), sizes, direct, place, spacer, state, run, rotated ?? [], []);
                    }
                }

                stepCount = 0;
                stepAt = -1;
                foreach (int value in values[..count])
                {
                    if (value / 1000 == lanesPick / 1000)
                    {
                        stepAt = value == first ? stepCount : stepAt;
                        step[stepCount++] = value;
                    }
                }

                int warpsLoaded = LoadedSizes(step[..stepCount], ref stepAt, sizes, plan, align, pairs, rows, kind, epilogue, direct, place);
                int pickAt = step[..warpsLoaded].IndexOf(lanesPick);            // the first step's choice: the timing's reference
                chosen = warpsLoaded == 0 ? first : pickAt >= 0 ? lanesPick : step[0];
                if (warpsLoaded > 1)
                {
                    if (run is null)
                    {
                        return false;
                    }

                    chosen = MeasureSize(sizeKey, step[..warpsLoaded].ToArray(), pickAt >= 0 ? pickAt : Math.Max(0, stepAt), sizes, direct, place, spacer, state, run,
                        rotated ?? [], []);
                }

                stays = false;
            }
            else if (!known)
            {
                int loads = LoadedSizes(values[..count], ref firstAt, sizes, plan, align, pairs, rows, kind, epilogue, direct, place);
                stays = loads <= 1;
                if (!stays)
                {
                    if (run is null)
                    {
                        return false;
                    }

                    var tie = new List<int>();
                    chosen = MeasureSize(sizeKey, values[..loads].ToArray(), firstAt, sizes, direct, place, spacer, state, run, rotated ?? [], tie);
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
                sizes = WholeSizes(key, lane, rows, place, tie, keyed[place + 1], sizes, direct, spacer, state, run!, rotated ?? []);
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
    private PtxKernels.RowsSizes WholeSizes<TState>(TuneKey key, int lane, int rows, int place, int[] tie, bool nextKeyed, PtxKernels.RowsSizes sizes, bool direct,
        (Storage X, int M, int K) before, TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool> run, Storage[] rotated)
    {
        var whole = new PtxKernels.RowsSizes[tie.Length];
        var positions = new int[tie.Length];
        for (int i = 0; i < tie.Length; i++)
        {
            (whole[i], positions[i]) = (WithSize(sizes, direct, place, tie[i]), i);
        }

        // The size keys a place's value is read by: the place's own (keyed by the size before it, 0 for the first place).
        TuneKey PlaceKey(int at, PtxKernels.RowsSizes of) => SizeKey(key, lane, rows, at, at == 0 ? 0 : SizeOf(of, direct, at - 1));

        var spacer = Spacer(before.X, before.M, before.K);
        var wholeKey = key with { Variant = key.Variant * 100000 + lane * 100 + 90 + place };
        int won = Tune(wholeKey, positions, 0, i => run(state, whole[i], null), cold: true, before: spacer,
            replay: rotated.Length == 0 ? null : ProductReplay(rotated, (i, ops) => run(state, whole[i], ops), spacer, before.M));
        if (won > 0 && won < tie.Length)
        {
            KeepChoice(PlaceKey(place, whole[won]), tie[won]);
            if (nextKeyed)
            {
                KeepChoice(PlaceKey(place + 1, whole[won]), SizeOf(whole[won], direct, place + 1));
            }

            return whole[won];
        }

        return sizes;
    }

    // The candidates of `set` (a size place's values) whose kernels load here, kept first in `set` in their order, and how
    // many: each loaded once a type and device (its first measurement), the driver compiling those not loaded yet side by
    // side (PreloadRowsVariants). The one at `keptAt` (the module's own size: its kernel is the module's) is kept
    // whatever happens and its position moved with it; -1 where none is (each loads or is left).
    private int LoadedSizes(Span<int> set, ref int keptAt, PtxKernels.RowsSizes sizes, DescribedPlan plan, int align, bool pairs, int rows,
        PtxKernels.RowsKind kind, PtxKernels.Epilogue epilogue, bool direct, int place)
    {
        var compiled = new PtxKernels.RowsSizes[set.Length];
        for (int i = 0; i < set.Length; i++)
        {
            compiled[i] = WithSize(sizes, direct, place, set[i]);
        }

        PreloadRowsVariants(plan, align, pairs, rows, kind, epilogue, direct, compiled);
        int loads = 0, kept = keptAt;
        for (int i = 0; i < set.Length; i++)
        {
            var candidate = WithSize(sizes, direct, place, set[i]);
            bool always = i == kept;
            if (always || RowsVariant(plan, align, pairs, rows, kind, candidate, RowsLoadShared(plan, align, rows, kind, epilogue, direct, candidate)) is not null)
            {
                keptAt = always ? loads : keptAt;
                set[loads++] = set[i];
            }
        }

        return loads;
    }

    /// <summary>
    /// Whether a rows product's last size place (the lanes a weight row takes and the warps a block, its
    /// <paramref name="values"/> lanes · 1000 + warps, those the device's limits let through) is measured in two steps:
    /// where it offers more than one of each, the lanes at <paramref name="startWarps"/> first, then the warps at the lanes
    /// chosen, about half its pairs compiled and timed. The start is the middle of the warps offered (the lower of the two
    /// middle ones): the device's threads a block, shared memory and the lane's group of warps bound them, and its middle
    /// (8 of 4 to 32 here) found the joint search's fastest pair, within 3 %, at 96 % of a dense Q4_K model's first-run
    /// measurements, 97 % of MXFP4's and 95 % of the experts' few-row shapes, and gave every lane in its route's tie band
    /// at MXFP4's 1x6144->2048 its joint fastest pair (8 lanes x 32 warps among them, the pair a sequential search from
    /// the module's lanes once missed); from the fewest warps, 91 % and MXFP4's lane 86 7 % slower; from 16, 93 % and 94 %.
    /// Weights past the device's last cache (Streamed: read from memory every decoding step, a vocabulary's head) keep
    /// every pair. IDRAK_CUDA_HIDE's sizes.joint times every pair everywhere (as before).
    /// </summary>
    internal static bool TwoSteps(ReadOnlySpan<int> values, out int startWarps)
    {
        Span<int> warps = stackalloc int[16];
        int count = 0, lanes = 0, firstLanes = -1;
        foreach (int value in values)
        {
            int w = value % 1000, l = value / 1000;
            if (!warps[..count].Contains(w))
            {
                warps[count++] = w;
            }

            lanes += l != firstLanes && firstLanes >= 0 ? 1 : 0;
            firstLanes = firstLanes < 0 ? l : firstLanes;
        }

        warps[..count].Sort();
        startWarps = count > 0 ? warps[(count - 1) / 2] : 0;
        return count > 1 && lanes > 0;
    }

    // The first step's key of the two (TwoSteps): the place's own key's variant past every size, whole and lane key.
    private const int LanesStepKey = 50000;

    // One size's measurement (RowsSizesFor), its closure here.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureSize<TState>(TuneKey key, int[] values, int firstAt, PtxKernels.RowsSizes sizes, bool direct, int place, (Storage X, int M, int K) before,
        TState state, Func<TState, PtxKernels.RowsSizes, Storage[]?, bool> run, Storage[] rotated, List<int> tied)
    {
        var spacer = Spacer(before.X, before.M, before.K);
        return Tune(key, values, firstAt, v => run(state, WithSize(sizes, direct, place, v), null), cold: true, before: spacer,
            replay: rotated.Length == 0 ? null : ProductReplay(rotated, (v, ops) => run(state, WithSize(sizes, direct, place, v), ops), spacer, before.M), tied: tied);
    }

    // The rows product's sizes measured in turn: two of the staged or direct kernels' own, then the lanes a row takes and
    // the warps a block. The last were once measured one after the other from the module's warps and missed the step's
    // best pair (MXFP4's 1x6144->2048: 16 lanes then its warps, where 8 lanes x 32 warps ran faster in the step), then
    // together, every pair (IDRAK_CUDA_HIDE's sizes.joint); they are measured in two steps from the middle of the warps
    // offered (TwoSteps), which the full tables of the joint search found the pair from.
    private const int SizePlaces = 3;

    // A size's place in its choice's key (and the size before it, the place's own measurement): places 0 and 1 as they
    // were keyed before, the lanes and warps' 50 + the size before.
    private static int SizeKeyOf(int place, int before) => place switch
    {
        < 2 => place * 10 + before,
        _ => 50 + before,
    };

    // The key of a size `place` of the lane chosen at `key` (the lane's key's variant made the size's own: the lane, the
    // place and the size before it), its rows as SizeRows keys them (`rows`: the rows the lane's kernel holds,
    // DescribedRowsOf).
    private TuneKey SizeKey(TuneKey key, int lane, int rows, int place, int before) =>
        key with { Variant = key.Variant * 100000 + lane * 100 + SizeKeyOf(place, before), A = SizeRows(key.A, rows, place, _limits.SizesEachRows) };

    /// <summary>
    /// The rows a size place's choice is keyed by. A few rows' product (its key's <paramref name="keyRows"/> the rows
    /// themselves, at most TypedGemvRows' last) runs the kernel of the rows count holding them (<paramref name="kernelRows"/>:
    /// 3 rows the kernel of 4, 5 to 7 the kernel of 8); its places 0 and 1 (the stages and the span, the turn and the pattern
    /// blocks ahead) are keyed by that count, so the row counts sharing a kernel share them, measured by whichever comes
    /// first: in the experts' cold run, a neighbour's choice at those places came within 3 % of a count's own fastest at
    /// 93 to 100 % of its keys (place 2, the lanes and warps, much less: it stays keyed by the rows themselves). Prompts
    /// (keyed by their size class) and the kernel's own count are keyed as they are; <paramref name="each"/>
    /// (IDRAK_CUDA_HIDE's sizes.each) keeps every count's own.
    /// </summary>
    internal static int SizeRows(int keyRows, int kernelRows, int place, bool each) =>
        !each && place < 2 && keyRows < kernelRows && kernelRows <= PtxKernels.TypedGemvRows[^1] ? kernelRows : keyRows;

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

    // The measured sizes of a stored product's rows lane at its shape (StoredRouted's key). `keyN`: the product's n where
    // x · W here is a measurement's slice of it (MeasuredSlice), so the sizes are kept for the whole product; 0 where it
    // is the product itself (its sizes then measured on a slice of it where its weight is very large).
    private PtxKernels.RowsSizes? RoutedSizes(int lane, DescribedPlan plan, Storage x, Storage weight, Storage y, int m, int n, int k, int keyN = 0)
    {
        bool generation = IsGenerationLane(lane), direct = generation ? DirectOf(lane) : lane >= DescribedDirectLane;
        if (!RowsRow(plan, weight.Description!, k, out int rowBytes, out int align))
        {
            return null;
        }

        bool streamed = Streamed((long)(keyN > 0 ? keyN : n) * rowBytes);  // the whole product's weight, a slice measured or not
        if (IsWideLane(lane) && !_limits.WideOwnSizes && WordsDirectOffered(plan, align, m, k))
        {
            // The wide form at its words direct sibling's sizes (the same split), measured as that lane's: the route measures
            // the sibling among its other lanes (MeasureRouted), the wide form then once at its winner's split.
            lane = DescribedWordsDirectLane + GenerationSplit(lane);
        }

        bool few = m <= PtxKernels.TypedGemvRows[^1];
        var key = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), keyN > 0 ? keyN : n, k, 0, 0, plan.Owner!.KeyNumber);
        var kind = generation ? PtxKernels.FormKind(FormOf(lane), direct) : direct ? PtxKernels.RowsKind.Direct : PtxKernels.RowsKind.Plain;
        double widen = RowsLending(plan, weight.Description!, m, keyN > 0 ? keyN : n, k);
        if (keyN <= 0 && RowsSizesFor(key, lane, plan, align, k % 2 == 0, DescribedRowsOf(m), kind, PtxKernels.Epilogue.None, direct, (x, m, k), 0, null, out var known,
            widen: widen, streamed: streamed))
        {
            return known;                                                  // every size known (or none to measure): no slice made
        }

        var (w, o, rows) = keyN > 0 ? (weight, y, n) : MeasuredSlice(plan, weight, y, m, n, k);
        try
        {
            RowsSizesFor(key, lane, plan, align, k % 2 == 0, DescribedRowsOf(m), kind, PtxKernels.Epilogue.None, direct, (x, m, k),
                (Backend: this, plan, x, w, o, m, rows, k, lane),
                static (st, z, ws) => st.Backend.RunSized(st.lane, st.plan, st.x, ws?[0] ?? st.w, st.o, st.m, st.rows, st.k, z), out var sizes, [w], widen, streamed);
            return sizes;
        }
        finally
        {
            ReleaseSlice(w, o, weight);
        }
    }

    // A product whose weight reaches past SliceCaches times the device's last cache is measured on a slice of it: its
    // weight's first rows, whole SliceGrain rows at a time, at least that many bytes, and the first m · rows floats of y as
    // the slice's output (each run writes the y the caller writes again). Every run still reads its weight from memory as
    // the real call does (more than the cache holds, as the whole weight is), and the slice's choices are kept for the
    // whole product's shape (its keys hold the product's n). The head of a large vocabulary measured whole cost a fine-tune's
    // first steps far more than its own runs in them.
    private const int SliceCaches = 4, SliceGrain = 256;

    /// <summary>Tests: the last cache's bytes the slice and the lending reckon with, in place of the device's L2 (null: the device's).</summary>
    internal static long? LastCacheForTests { get; set; }

    // The device's last cache (its L2) as the slice and the lending reckon with it; 0 where it reports none.
    private long LastCache => LastCacheForTests ?? Math.Max(0, _limits.L2Bytes);

    // Whether weights of `bytes` (all a lane's launch reads) lie past the device's last cache as it reports it: read from
    // memory on every decoding step, where a rows lane's lanes and warps are timed every pair (RowsSizesFor), not in two
    // steps (TwoSteps). Two steps once set the vocabulary's head of Q4_K's 151936x2048 (past this device's L2, under four
    // times it) at a pair clearly slower in the decoding step than every pair's fastest.
    private bool Streamed(long bytes) => StreamedPast(bytes, LastCache);

    /// <summary>Whether <paramref name="bytes"/> of weights lie past a last cache of <paramref name="cache"/> bytes (none reported: never).</summary>
    internal static bool StreamedPast(long bytes, long cache) => cache > 0 && bytes > cache;

    // The operands a measurement of x · Wᵀ (W n rows of k) runs on: the product's own, or a slice of its weight's rows
    // (views over their memory, released by ReleaseSlice) and their count.
    private (Storage Weight, Storage Y, int Rows) MeasuredSlice(DescribedPlan? plan, Storage weight, Storage y, int m, int n, int k)
    {
        long cache = LastCache;
        if (plan is null || cache == 0 || m <= 0 || n <= SliceGrain || weight.Description is not { } description
            || !DescribedRow(plan, description, k, out int rowBytes, out _) || rowBytes <= 0)
        {
            return (weight, y, n);
        }

        long rows = (SliceCaches * cache + rowBytes - 1) / rowBytes;
        rows = (rows + SliceGrain - 1) / SliceGrain * SliceGrain;
        if (rows >= n || (long)m * rows > y.Length)
        {
            return (weight, y, n);
        }

        var view = new CudaStorage(this, P(weight), (int)((rows * rowBytes + 3) / 4)) { Float4Base = ((CudaStorage)weight).Float4Base };
        view.SetType(weight.Type, rows * k);
        return (view, new CudaStorage(this, P(y), (int)(m * rows)), (int)rows);
    }

    // A stored product whose measurement costs more than the work it tunes: one of more than a few rows whose weight reaches
    // past SliceCaches times the device's last cache (as MeasuredSlice slices), which every run streams from memory and a
    // measurement runs hundreds of times (a step a few: the head of a vocabulary once a chunk of a loss's rows, whose last
    // chunk's rows change every step). Its rows classes nobody measured take the nearest measured class's choices
    // (NearestTunedLocked: lent, as a float32 product's are) within RowsLendWidening times ComputeResources.
    // TuningNeighbourOctaves (0 there: every class measured); every other stored product past a few rows lends within the
    // reach itself; the classes measured keep the tie rule. 0 for every other.
    private const double RowsLendWidening = 4;

    private double RowsLending(DescribedPlan plan, TypeDescription description, int m, int n, int k)
    {
        long cache = LastCache;
        return m > PtxKernels.TypedGemvRows[^1] && cache > 0 && DescribedRow(plan, description, k, out int rowBytes, out _) && (long)n * rowBytes > SliceCaches * cache
            ? RowsLendWidening : 0;
    }

    // Releases a measurement's slice (MeasuredSlice: views, which give no memory back); nothing where it ran on `weight` itself.
    private static void ReleaseSlice(Storage sliced, Storage output, Storage weight)
    {
        if (!ReferenceEquals(sliced, weight))
        {
            sliced.Release();
            output.Release();
        }
    }

    // Whether the few rows' words direct lane has the shape's kernel (the wide form's sizes are its: RoutedSizes).
    private bool WordsDirectOffered(DescribedPlan plan, int align, int m, int k) =>
        m is > 0 and <= 8 && k % plan.PatternValues == 0 && Described(plan, align, k % 2 == 0) is { } functions
        && GenerationOf(plan, align, k % 2 == 0, functions) is { } generation && generation.WordsDirect[DescribedFewVariant(m)] != null;

    // A rows lane (staged, direct, or a generation lane's) in sizes `z`.
    private bool RunSized(int lane, DescribedPlan plan, Storage x, Storage w, Storage y, int m, int n, int k, PtxKernels.RowsSizes z) =>
        IsGenerationLane(lane) ? RunDescribedForm(plan, FormOf(lane), x, w, y, m, n, k, GenerationSplit(lane), DirectOf(lane), z)
            : RunDescribedRows(plan, x, w, y, m, n, k, lane - (lane >= DescribedDirectLane ? DescribedDirectLane : DescribedRowsLane), lane >= DescribedDirectLane, z);

    // The described rows product over a group of 2 or 3 weights of one type sharing x (few rows) in one launch, each block
    // one weight's rows (RowsSizes.PerBlock): each output its own product's bits.
    private bool RunDescribedMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int split, bool direct = false,
        PtxKernels.RowsSizes? sizes = null, LaneCarve carve = default)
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
            Launch(new LaunchSettings(Carve: carve), functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, direct: direct, sizes: z);
        CudaFunction? function = z == PtxKernels.RowsSizes.First(plan) ? (direct ? functions.RowsManyDirect : functions.RowsMany)[variant]
            : RowsVariant(plan, align, k % 2 == 0, rows, direct ? PtxKernels.RowsKind.ManyDirect : PtxKernels.RowsKind.Many, z, shared);
        if (function == IntPtr.Zero)
        {
            return false;
        }

        (args[0], args[7], args[8], args[9]) = (P(input), U(m), U(k), U(rowBytes));
        Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), function, (uint)blocks, 1, (uint)z.Threads, 1, args);
        return true;
    }

    // The described rows product's variant of the fewest rows that hold m (few rows: up to 8).
    private static int DescribedFewVariant(int m) => m <= 1 ? 0 : m <= 2 ? 1 : m <= 4 ? 2 : 3;

    // The described lane's fused gate/up pair (few rows): both weights' same rows in one launch, each lane decoding the
    // gate's and the up's values against one load of x, their sums as their own launches add them (split: log2 of the
    // warps a group of 8 rows takes), then hidden = act(gate) · up as gated_act_f32 computes it; neither product stored.
    // False where the plan, the shapes or the device do not take it.
    private bool RunDescribedGated(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden, int split, PtxKernels.RowsSizes? sizes = null, LaneCarve carve = default)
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
            : RowsVariant(plan, align, k % 2 == 0, rows, PtxKernels.RowsKind.Gated, z, shared);
        if (kernel == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(new LaunchSettings(Carve: carve), functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), kernel, (uint)((n + perBlock - 1) / perBlock), 1, (uint)z.Threads, 1, P(input), P(gate.Values),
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
        float eps, float offset, int split, PtxKernels.RowsSizes? sizes = null, LaneCarve carve = default)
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
            : RowsVariant(plan, align, k % 2 == 0, rows, PtxKernels.RowsKind.AddNorm, z, shared);
        if (kernel == IntPtr.Zero)
        {
            return false;
        }

        var input = x;
        if (plan.Wide)
        {
            input = _describedWide.Get(this, 2 * m * k);
            Launch(new LaunchSettings(Carve: carve), functions.Widen, (uint)((m * k + 255) / 256), 1, 256, 1, P(x), P(input), U(m * k));
        }

        var parts = _describedNormParts.Get(this, blocks * m);
        Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), kernel, (uint)blocks, 1, (uint)z.Threads, 1, P(input), P(weight), P(residual), P(sum), P(gain), P(normalized),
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
            || Described(plan, align, dim % 2 == 0) is not { Gather: not null } functions)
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

    private void LaunchGather(DescribedPlan plan, CudaFunction? gather, int threads, Storage table, Storage indices, Storage y, int count, int dim, int vocabulary, int rowBytes)
    {
        int chunks = (dim + plan.PatternValues - 1) / plan.PatternValues;
        chunks = (chunks + threads / 4 - 1) / (threads / 4);
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.DescribedGatherShared(plan, threads));
        Launch(settings, gather, (uint)((long)count * chunks), 1, (uint)threads, 1, P(table), P(indices), P(y), U(count), U(dim), U(vocabulary), U(rowBytes), U(chunks));
    }

    // The stored lookup's threads a block (whole groups of four lanes, a warp at least): of 32, 64, 128 and 256 (those the
    // device's blocks and shared memory take), the fastest measured once for the row's length and the ids' class, replayed
    // in a graph (MeasureReplayed: a lookup of a few rows takes a few microseconds); 64 before.
    private int GatherThreads(DescribedPlan plan, CudaFunction? gather, Storage table, Storage indices, Storage y, int count, int dim, int vocabulary, int rowBytes)
    {
        Span<int> candidates = stackalloc int[4];
        int offered = 0, formulaAt = 0;                                     // 64 where offered (its position as placed), else the first
        for (int threads = _limits.WarpSize; threads <= PtxKernels.DescribedGatherThreads; threads *= 2)
        {
            if (threads <= _limits.MaxThreadsPerBlock && PtxKernels.DescribedGatherShared(plan, threads) <= _limits.SharedPerBlockOptin && offered < candidates.Length)
            {
                formulaAt = threads == 64 ? offered : formulaAt;
                candidates[offered++] = threads;
            }
        }

        int formula = candidates[formulaAt];
        var key = new TuneKey(TuneOp.RowThreads, 1, dim, TuneSizes.Class(count), 0, 0, 0, plan.Owner!.KeyNumber);
        return TryTuned(key, candidates[..offered], formula, out int known) ? known : MeasureGather(key, candidates[..offered].ToArray(), formulaAt, plan, gather, table, indices, y,
            count, dim, vocabulary, rowBytes);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureGather(TuneKey key, int[] candidates, int formulaAt, DescribedPlan plan, CudaFunction? gather, Storage table, Storage indices, Storage y, int count, int dim,
        int vocabulary, int rowBytes) =>
        Tune(key, candidates, formulaAt, t => LaunchGather(plan, gather, t, table, indices, y, count, dim, vocabulary, rowBytes),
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
    private bool RunDescribedMma(DescribedPlan plan, int shape, int splits, bool half, Storage x, Storage w, Storage y, int m, int n, int k, LaneCarve carve = default)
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
            Launch(new LaunchSettings(Carve: carve), functions.HalfPack, (uint)m, 1, 256, 1, P(x), px, scales, U(m), U(k), U(kp));
        }
        else
        {
            Launch(new LaunchSettings(Carve: carve), functions.Pack, (uint)(((long)m * kp / 2 + 255) / 256), 1, 256, 1, P(x), px, U(m), U(k), U(kp));
        }

        var target = used == 1 ? y : Partials(used * m * n, m);
        var tile = PtxKernels.NarrowTiles[shape];
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.DescribedMmaShared(plan, align, shape), Carve: carve);
        uint gridX = (uint)((n + tile.RowsW - 1) / tile.RowsW), gridY = (uint)((m + tile.RowsX - 1) / tile.RowsX);
        if (half)
        {
            Launch(settings, functions.HalfMma[shape], gridX, gridY, (uint)used, (uint)tile.Threads, 1, px, P(w), P(target), scales, U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        }
        else
        {
            Launch(settings, functions.Mma[shape], gridX, gridY, (uint)used, (uint)tile.Threads, 1, px, P(w), P(target), U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        }

        if (used > 1)
        {
            var sum = SplitSum();
            Launch(new LaunchSettings(Carve: carve), sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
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
        && (long)m * ((k + 31) / 32 * 32) <= int.MaxValue / 2 && Described(plan, 16, true) is { Int: not null, Quant: not null };

    // The described integer product, k split in up to `splits` parts (each whole steps of 32; their sums added in order):
    // x rounded to int8 a block of 32 values once (DescribedQuant), then the codes' byte planes by int8 tensor cores.
    private bool RunDescribedInt(DescribedPlan plan, int splits, Storage x, Storage w, Storage y, int m, int n, int k, LaneCarve carve = default)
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
        var (q, s, _) = DescribedQuantize(plan, functions.Quant, x, m, k, kp, sums: false, carve: carve);
        var target = used == 1 ? y : Partials(used * m * n, m);
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.DescribedIntShared(plan), Carve: carve);
        Launch(settings, functions.Int, (uint)((n + PtxKernels.DescribedMmaTile - 1) / PtxKernels.DescribedMmaTile), (uint)((m + PtxKernels.DescribedMmaTile - 1) / PtxKernels.DescribedMmaTile),
            (uint)used, PtxKernels.DescribedMmaThreads, 1, q, s, P(w), P(target), U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(new LaunchSettings(Carve: carve), sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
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
        && (long)m * DescribedPadded(plan, k) <= int.MaxValue / 2 && Described(plan, align, true) is { Quant: not null } functions
        && functions.Narrow[shape * PtxKernels.NarrowVariants + variant] != 0;

    // x rounded to int8 for the integer products (DescribedQuant), a call's: the codes [m, kp], the blocks' scales
    // [kp / 32, ms] and (minimums) the chunks' code sums [kp / chunk, ms], ms the rows rounded up to 4. Its scratch and
    // the launch; the scales' and sums' addresses. A group of products of one x (CudaBackend.Many.cs) rounds it once and
    // hands the rounding to each; a product alone rounds its own.
    private (ulong Codes, ulong Scales, ulong Sums) DescribedQuantize(DescribedPlan plan, CudaFunction? quantKernel, Storage x, int m, int k, int kp, bool sums,
        LaneCarve carve = default)
    {
        int digits = Math.Max(1, plan.XDigits), ms = (m + 3) & ~3, chunk = plan.NarrowChunk > 0 ? plan.NarrowChunk : 16, codes = digits * m * kp / 4;
        var quant = _describedQuant.Get(this, codes + kp / 32 * ms + (sums ? kp / chunk * ms : 0));
        ulong q = P(quant), s = q + (ulong)codes * sizeof(float), sumsAt = sums ? s + (ulong)(kp / 32 * ms) * sizeof(float) : 0UL;
        Launch(new LaunchSettings(Carve: carve), quantKernel, (uint)(((long)m * kp / 4 + 255) / 256), 1, 256, 1, P(x), q, s, sumsAt, U(m), U(k), U(kp));
        return (q, s, sumsAt);
    }

    // x's int8 rounding for the integer products over narrow codes, as DescribedQuantize lays it out: rows of K values in
    // rows of Kp codes, the chunks' sums (Sums) of Chunk codes. With Float4 (the float4 lane's kernels of its plan): x as
    // Digits E2M1 digits a block of 16, as Float4Quantize lays them out (K = Kp, no chunks); its writers are that module's.
    private readonly record struct Rounding(int K, int Kp, int Chunk, bool Sums, int Digits = 1, Float4Functions? Float4 = null);

    // Kernels launched on this backend (each launch counts one): what a repeatable launch and a pass's retiming count.
    private long _launches;

    // x's digits a kernel writes as it writes x (the norm, the gated activation), asked for explicitly with their layout
    // (Backend.AddRmsNormAffineDigits, GatedActivationDigits; the writers' proof): scratches of their own, apart from the
    // products' own roundings' (DescribedQuantize, Float4Quantize), so a product that rounds another x between the writer
    // and the products it wrote for leaves them as they are. One a set of digits held at once (CudaBackend.Digits.cs): a
    // decoder step holds at most the queries', keys' and values', the gate's and up's, and the down projection's.
    private readonly KeptScratch[] _writtenX = [new(), new(), new()];

    // x's digits a writer wrote: their layout, rows and scratch (WrittenScratch, its slot), handed to the products of x.
    private readonly record struct Written(Rounding Layout, int Rows, ulong Codes, ulong Scales, ulong Sums, int Slot = 0);

    // The scratch of slot `slot` x's digits of `rows` rows are written into in `layout`, as DescribedQuantize or
    // Float4Quantize lays them out (the digits' codes, the scales, and the chunks' sums or the rows' powers of two).
    private Written WrittenScratch(Rounding layout, int rows, int slot)
    {
        if (layout.Float4 is not null)
        {
            long codes4 = (long)layout.Digits * rows * layout.K / 2, scales4 = (long)layout.Digits * rows * layout.K / 16;
            var scratch = _writtenX[slot].Get(this, (int)((codes4 + scales4 + 4L * rows + sizeof(float) - 1) / sizeof(float)));
            ulong q4 = P(scratch), s4 = q4 + (ulong)codes4;
            return new Written(layout, rows, q4, s4, s4 + (ulong)scales4, slot);
        }

        int ms = (rows + 3) & ~3, cols = layout.K, codes = layout.Digits * rows * cols / 4;
        var quant = _writtenX[slot].Get(this, codes + cols / 32 * ms + (layout.Sums ? cols / layout.Chunk * ms : 0));
        ulong q = P(quant), s = q + (ulong)codes * sizeof(float), sumsAt = layout.Sums ? s + (ulong)(cols / 32 * ms) * sizeof(float) : 0UL;
        return new Written(layout, rows, q, s, sumsAt, slot);
    }

    // act(gate) · up, its outputs also rounded to int8 (gated_act_quant_f32: the codes DescribedQuant makes of them) into
    // `into` (WrittenScratch: its layout, rows and scratch), or to the float4 lane's E2M1 digits (its module's gated writer:
    // the digits Float4Quantize makes of them, a block of 256 threads a row). Asked for explicitly with its target. False
    // where the layout does not take the outputs or the launch's blocks are not whole warps (nothing launched).
    private bool GatedRounded(Storage gate, Storage up, Storage y, int n, int kind, Written into)
    {
        var (rounding, rows, q, s, sumsAt, _) = into;
        int cols = rounding.K;
        if (_shapes.BlockSize % 32 != 0 || cols % 32 != 0 || rounding.Kp != cols || (long)rows * cols != n)
        {
            return false;
        }

        if (rounding.Float4 is { } float4)
        {
            if (float4.Gated == null || kind is < 0 or > 3)
            {
                return false;
            }

            Launch(new LaunchSettings(Repeatable: MayRepeat([P(y), q, s, sumsAt], [P(gate), P(up)])), float4.Gated, (uint)rows, 1, 256, 1,
                P(gate), P(up), P(y), q, s, sumsAt, U(rows), U(cols), U(kind));
            return true;
        }

        if (rounding.Digits is < 1 or > 2)
        {
            return false;
        }

        var settings = new LaunchSettings(Repeatable: MayRepeat([P(y), q, s], [P(gate), P(up)]));
        Launch1D(settings, (rounding.Digits == 1 ? _k.GatedActQuantF32 : _k.GatedActQuant2F32), n, P(gate), P(up), P(y), q, s, sumsAt, U(kind), U(cols),
            U(rounding.Sums ? rounding.Chunk : 0), U(rows), U(n));
        return true;
    }

    // residual + y and its RMS norm, its outputs also rounded into `into` (WrittenScratch): to int8 in its layout
    // (add_rms_norm_affine_quant_f32_v4: the codes DescribedQuant makes of them) or to the float4 lane's E2M1 digits (its
    // module's norm: the digits Float4Quantize makes of them). Asked for explicitly with its target. False where the
    // layout's rows are not the norm's columns (padded codes) or the norm does not take the row (nothing launched).
    // `stored`: a gain kept as stored in a type of its own, its norms' writers those reading it through its type (null: float32's;
    // the float4 lane's norm reads a float32 gain only).
    private bool AddRmsNormRounded(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset, Written into,
        StoredGainFunctions? stored = null)
    {
        var (layout, written, q, s, sumsAt, _) = into;
        if (written != rows || layout.K != cols)
        {
            return false;
        }

        if (layout.Float4 is { } float4)
        {
            // (its block's norm_most beside the chunks' sums)
            return stored is null && cols % 32 == 0 && float4.Norm != null && (long)layout.Digits * rows * cols / 2 <= int.MaxValue
                && 4L * ((cols + PtxKernels.NormChunk - 1) / PtxKernels.NormChunk) + 128 <= _limits.SharedPerBlock
                && LaunchNorm(float4.Norm, rows, cols, P(a), P(b), P(sum), P(gain), P(y), q, s, sumsAt, U(cols), F(eps), F(offset), U(rows));
        }

        if (layout.Kp != cols || layout.Digits is < 1 or > 2 || cols % 32 != 0 || (long)rows * cols > int.MaxValue / 4)
        {
            return false;                                                  // (its kernels write x's first one or two digits)
        }

        var writer = stored is { } own ? layout.Digits == 1 ? own.Quant : own.Quant2
            : (layout.Digits == 1 ? _k.AddRmsNormAffineQuantF32V4 : _k.AddRmsNormAffineQuant2F32V4);
        return LaunchNorm(writer, rows, cols, P(a), P(b), P(sum), P(gain), P(y), q, s, sumsAt, U(cols), F(eps), F(offset), U(cols), U(layout.Sums ? layout.Chunk / 4 : 0), U(rows));
    }

    // ------------------------------------------------------------------ the proof of the kernels that round x as they write it

    // The kernels that round x for a plan's integer lane over narrow codes as they write it (one or two int8 digits, as
    // DescribedQuant does), the step's (Backend.AddRmsNormAffineDigits, GatedActivationDigits), each asked with its target
    // explicitly, at a prompt's rows and at a decoding step's few: the norm (AddRmsNormRounded) at 19 rows and 3, the gated
    // activation (GatedRounded) at 19 and 3. Then (Float4Writers) the kernels that round x for the plan's float4 lane as they
    // write it (its E2M1 digits, as Float4Quantize makes them), at a prompt's rows (the lane's only): the norm and the gated
    // activation at 19 rows.
    private const int XRoundingWriterCount = 4, XRoundingCols = 512, Float4Writers = 2;

    public override int XRoundingWriters(TypeDescription description) =>
        Float4WritersOf(description) is not null ? XRoundingWriterCount + Float4Writers : XRoundingFunctions(description) is not null ? XRoundingWriterCount : 0;

    // The plan and the module whose DescribedQuant the writers are held to, where a writer rounds x for the plan.
    private (DescribedPlan Plan, DescribedFunctions Functions)? XRoundingFunctions(TypeDescription description) =>
        DescribedOf(description) is { NarrowChunk: > 0, XDigits: 1 or 2 } plan && DescribedRow(plan, description, XRoundingCols, out _, out int align)
        && Described(plan, align, true) is { Quant: not null } functions ? (plan, functions) : null;

    // The plan and the float4 lane's kernels whose x digits (Float4Quantize) its writers are held to, where the device has
    // the lane for the plan and its module has the writers.
    private (DescribedPlan Plan, Float4Functions Functions)? Float4WritersOf(TypeDescription description) =>
        DescribedOf(description) is { Float4Digits: > 0 } plan && plan.Admits(Float4Rounding(plan))
        && Float4Module(plan) is { Quant: not null, Norm: not null, Gated: not null } functions ? (plan, functions) : null;

    public override XRoundingRun? XRoundingWriter(int writer, TypeDescription description, Random random)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(random);
        bool float4 = writer >= XRoundingWriterCount;
        DescribedPlan plan;
        DescribedFunctions? functions = null;
        Rounding layout;
        const int cols = XRoundingCols;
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

        if (!float4 && writer >= XRoundingWriterCount)
        {
            return null;
        }

        bool prompt = writer is 0 or 2 || float4;
        int rows = prompt ? 19 : 3;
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

        try
        {
            // Each writer asked for its rounding in the layout explicitly (into its scratch: WrittenScratch).
            Storage y;
            string name;
            var written = WrittenScratch(layout, rows, 0);
            switch (writer)
            {
                case 0 or 1 or XRoundingWriterCount:
                {
                    var (a, b, gain) = (Values(rows * cols, 4f), Values(rows * cols, 1f), Values(cols, 2f));
                    var sum = Values(rows * cols, 0f);
                    y = Values(rows * cols, 0f);
                    name = float4 ? $"the norm rounding x to {layout.Digits} E2M1 digits ({PtxKernels.Float4NormName(plan)}_v4), {rows}x{cols}"
                        : $"the norm rounding x (add_rms_norm_affine_quant{(layout.Digits == 2 ? "2" : "")}_f32_v4), {rows}x{cols}";
                    if (!AddRmsNormRounded(a, b, sum, gain, y, rows, cols, 1e-6f, 0f, written))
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
                    if (!GatedRounded(gate, up, y, rows * cols, 0, written))
                    {
                        return null;
                    }

                    break;
                }

                default:
                    return null;
            }

            var rounded = written;
            var x = new float[rows * cols];
            Synchronize();
            Download(y, x);
            if (layout.Float4 is { } float4Functions)
            {
                var (codes4, scales4, rows4) = Float4Read(layout.Digits, rows, cols, rounded.Codes, rounded.Scales, rounded.Sums);
                var own4 = Float4Quantize(plan, float4Functions, y, rows, cols);
                Synchronize();
                var (ownCodes4, ownScales4, ownRows4) = Float4Read(layout.Digits, rows, cols, own4.Codes, own4.Scales, own4.Rows);
                return new XRoundingRun(name, rows, cols, layout.Digits, 0, x, codes4, scales4, rows4, ownCodes4, ownScales4, ownRows4) { Form = XForm.E2M1Blocks16 };
            }

            var (codes, scales, chunkSums) = XRoundingRead(layout, rows, rounded.Codes, rounded.Scales, rounded.Sums);
            var own = DescribedQuantize(plan, functions!.Quant, y, rows, cols, cols, sums);
            Synchronize();
            var (ownCodes, ownScales, ownSums) = XRoundingRead(layout, rows, own.Codes, own.Scales, own.Sums);
            return new XRoundingRun(name, rows, cols, layout.Digits, sums ? layout.Chunk : 0, x, codes, scales, chunkSums, ownCodes, ownScales, ownSums);
        }
        finally
        {
            Synchronize();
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
        (ulong Codes, ulong Scales, ulong Sums)? rounded = null, bool independent = false, LaneCarve carve = default)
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
        var (q, s, sums) = rounded ?? DescribedQuantize(plan, functions.Quant, x, m, k, kp, mins, carve);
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
            // The cut tiles' partials alone, a slot of `planes` tile-sized planes for each tile cut between blocks (at a block's
            // place, or a tile's where the grid has more blocks than tiles), where they take less than planes of the whole
            // output (a tile past the output's rows or columns pads its planes); the layout is the kernel's p_per top bit.
            long slots = Math.Min(grid, tiles) * planes * tile.RowsW * tile.RowsX, whole = (long)planes * m * n;
            bool compact = slots < whole;
            long floats = compact ? slots : whole;
            if (floats > int.MaxValue)
            {
                return false;
            }

            LastStreamPartials = (grid, planes, tiles, floats);
            var parts = Partials((int)floats, m);
            Launch(new LaunchSettings(Shared: shared, Independent: independent, Carve: carve), functions.Narrow[index], (uint)grid, 1, 1, (uint)tile.Threads, 1,
                q, s, P(w), P(y), sums, P(parts), P(StreamCounters((int)tiles)), U(m), U(n), U(k), U(kp), U(rowBytes), (ulong)(uint)planes | (compact ? 0x80000000UL : 0));
            return true;
        }

        int per = (spans + splits - 1) / splits, used = (spans + per - 1) / per;
        var target = used == 1 ? y : Partials(used * m * n, m);
        var settings = new LaunchSettings(Shared: shared, Independent: independent, Carve: carve);
        Launch(settings, functions.Narrow[index], (uint)((n + tile.RowsW - 1) / tile.RowsW), (uint)((m + tile.RowsX - 1) / tile.RowsX), (uint)used, (uint)tile.Threads, 1,
            q, s, P(w), P(target), sums, 0UL, 0UL, U(m), U(n), U(k), U(kp), U(rowBytes), U(per));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(new LaunchSettings(Carve: carve), sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    private Storage? _streamCounters;

    /// <summary>The last stream-k narrow product's grid, planes a cut tile, product tiles and partial floats (tests and diagnostics).</summary>
    internal (int Grid, int Planes, long Tiles, long Floats) LastStreamPartials { get; private set; }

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
    private bool RunDescribedTile(DescribedPlan plan, int shape, int splits, Storage x, Storage w, Storage y, int m, int n, int k, LaneCarve carve = default)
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
        var target = used == 1 ? y : Partials(used * m * n, m);
        Launch(new LaunchSettings(Carve: carve), functions.Tile[shape], (uint)((n + columns - 1) / columns), (uint)((m + rows - 1) / rows), (uint)used, 256, 1,
            P(x), P(w), P(target), U(m), U(n), U(k), U(per), used == 1 ? 0UL : (ulong)m * (ulong)n);
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(new LaunchSettings(Carve: carve), sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }

    // The generation lanes (few rows; PtxKernels.DescribedGenerationModule): the rows product by dp4a (x as int8 digits)
    // 70 + split, reading the weights where they lie 74 + split; the rows product decoding four codes at once (x as it is)
    // 80 + split and 84 + split.
    private const int DescribedDotLane = 70, DescribedDotDirectLane = 74, DescribedDecodeLane = 80, DescribedDecodeDirectLane = 84;

    // The words form's lanes (PtxKernels.RowsForm.Words: the integer lane's int8s against x as it is) 90 + split, reading
    // the weights where they lie 94 + split; the wide form's (PtxKernels.RowsForm.Wide: the words form over the integer
    // lane's wide reading, the weights read where they lie) 140 + split, with x staged in shared memory (RowsForm.WideShared)
    // 144 + split.
    private const int DescribedWordsLane = 90, DescribedWordsDirectLane = 94, DescribedWideDirectLane = 140, DescribedWideSharedLane = 144;

    private static bool IsGenerationLane(int lane) => lane is >= DescribedDotLane and < DescribedDecodeDirectLane + 4 and not (>= DescribedDotDirectLane + 4 and < DescribedDecodeLane)
        || IsWordsLane(lane) || IsWideLane(lane);

    private static bool IsWordsLane(int lane) => lane is >= DescribedWordsLane and < DescribedWordsDirectLane + 4;

    private static bool IsWideLane(int lane) => lane is >= DescribedWideDirectLane and < DescribedWideSharedLane + 4;

    private static bool IsWideSharedLane(int lane) => lane is >= DescribedWideSharedLane and < DescribedWideSharedLane + 4;

    private static bool IsDotLane(int lane) => lane is >= DescribedDotLane and < DescribedDotDirectLane + 4;

    // A generation lane's form, whether it reads the weights where they lie, and its split.
    private static PtxKernels.RowsForm FormOf(int lane) => IsDotLane(lane) ? PtxKernels.RowsForm.Dot : IsWordsLane(lane) ? PtxKernels.RowsForm.Words
        : IsWideSharedLane(lane) ? PtxKernels.RowsForm.WideShared : IsWideLane(lane) ? PtxKernels.RowsForm.Wide : PtxKernels.RowsForm.Decode;

    private static bool DirectOf(int lane) => IsWideLane(lane) || (lane - DescribedDotLane) % 10 >= 4;

    private static int GenerationSplit(int lane) => IsWideLane(lane) ? (lane - DescribedWideDirectLane) % 4 : (lane - DescribedDotLane) % 10 % 4;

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

    // Runs a narrow lane (`rounded`: x as DescribedQuantize rounded it already; `carve`: its launches' split, LaneCarve).
    private bool RunNarrowLane(int lane, DescribedPlan plan, Storage x, Storage weight, Storage y, int m, int n, int k, (ulong Codes, ulong Scales, ulong Sums)? rounded = null,
        LaneCarve carve = default)
    {
        var (shape, variant, splits) = NarrowOf(lane);
        return RunDescribedNarrow(plan, shape, variant, splits, x, weight, y, m, n, k, rounded, (lane & IndependentLane) != 0, carve);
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
    // `written`: x's digits a writer wrote for this product (Backend.StoredMatMulOnDigits), read where its lane takes x in
    // their layout (else it rounds x itself). `carve`: the enclosing lane's split (a group's, a fused pass's), kept where
    // this lane's own is not known (LaneCarve.Within).
    private bool StoredRouted(Storage x, Storage weight, Storage y, int m, int n, int k, Written? written = null, LaneCarve carve = default)
    {
        if (RoutedLane(x, weight, y, m, n, k, out int carveout) is not { } lane)
        {
            return false;
        }

        var plan = DescribedOf(weight.Description);
        var rounded = plan is null ? null : WrittenFor(written, lane, plan, m, k);
        return m == 0 || n == 0 || RunRouted(lane, plan, x, weight, y, m, n, k, sized: true, rounded, carve: carve.Within(carveout));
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
        double widen = RowsLending(plan, description, m, n, k);
        TuneKey? routeKey = null, independentKey = null;                  // (the choices the lane comes from: FirstSaid)
        if (PinnedRouteForTests is int pinned && pinned < count)
        {
            lane = candidates[pinned];                                     // (tests: a lane pinned, nothing measured)
        }
        else if (count > 1 && m > 0 && n > 0)
        {
            // The description's number (its fields' fingerprint, the same in every run) in F: a key saved to disk names the
            // same type in the next run.
            var key = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
            routeKey = key;
            if (!TryTuned(key, candidates[..count], candidates[0], out lane, widen))
            {
                using var from = MeasuredFrom();                           // the product's neighbour, before anything is measured
                var routed = candidates[..count].ToArray();
                lane = MeasuredOrFormula(key, routed[0], () => MeasureRouted(key, routed, x, weight, y, m, n, k));
            }
        }

        if (!few && IsNarrowLane(lane) && DependentLaunches && m > 0 && n > 0)
        {
            // A prompt's narrow lane launched as the programmatic dependent of the kernel before it or after it has ended:
            // measured (cold, after its neighbour); without PDL K2 measured Q4_K's whole prompt faster.
            var independent = new TuneKey(TuneOp.ProductRoute, 6001, TuneSizes.Class(m), n, k, lane, 0, plan.Owner!.KeyNumber);
            independentKey = independent;
            Span<int> ways = [lane, lane | IndependentLane];
            if (!TryTuned(independent, ways, lane, out int way, widen))
            {
                using var from = MeasuredFrom();
                var both = ways.ToArray();
                way = MeasuredOrFormula(independent, both[0], () => MeasureRouted(independent, both, x, weight, y, m, n, k));
            }

            lane = way;
        }

        if (m > 0 && n > 0)
        {
            var laneKey = new TuneKey(TuneOp.ProductRoute, 6000, few ? m : TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
            int chosenLane = lane;
            if (!LaneCarveoutKnown(laneKey, plan, chosenLane, out carveout, widen))
            {
                using var from = MeasuredFrom();
                var (sliced, output, rows) = MeasuredSlice(plan, weight, y, m, n, k);
                try
                {
                    carveout = LaneCarveout(laneKey, plan, chosenLane, m, c => RunRouted(chosenLane, plan, x, sliced, output, m, rows, k, sized: true, keyN: n, carve: c),
                        (w, c) => RunRouted(chosenLane, plan, x, w[0], output, m, rows, k, sized: true, keyN: n, carve: c), [sliced], Spacer(x, m, k));
                }
                finally
                {
                    ReleaseSlice(sliced, output, weight);
                }
            }
        }

        if (FirstSaid(weight, 0, m, routeKey, out int[]? open, independentKey))
        {
            string name = $"{RoutedName(lane)}{(count > 1 ? $" (of {count} lanes)" : " (the only lane)")}";
            SayStored(description, m, n, k, open is null ? name : OpenSaid(name, open));
        }

        return lane;
    }

    // The kinds of shapes FirstSaid reports, each its bits twice: decided, and while its choice is a tie still re-timed.
    private const int SaidKinds = 6;

    // Whether the shape of `what` over `weight` (0 a product, 1 a group sharing x, 2 and 3 a fused pass, 4 and 5 the
    // experts'; the rows by their size class, TuneSizes.ClassIndex) is reported now, its choice that of `key` (and `also`,
    // a choice inside it; null where nothing is tuned): the first use once the choice is decided, and the first use while it
    // is a tie still re-timed (TieLanesOpen: `open` the tie's lanes, the use's lane only its turn's; reported as such, OpenSaid).
    // So the line a bench prints names the decided lane, never a turn's: ProductRoutes keeps a product's last report. A
    // bit each on the weight itself (made the first time); once the decided one is said, nothing is looked up.
    private bool FirstSaid(Storage weight, int what, int m, TuneKey? key, out int[]? open, TuneKey? also = null)
    {
        open = null;
        if (weight is not CudaStorage storage || Said(storage, what, m))
        {
            return false;
        }

        open = (key is { } tuned ? TieLanesOpen(tuned) : null) ?? (also is { } inner ? TieLanesOpen(inner) : null);
        return FirstSaid(storage, open is null ? what : SaidKinds + what, m);
    }

    // Whether bit `what` of the shape's rows class is set on `storage` (without setting it).
    private static bool Said(CudaStorage storage, int what, int m)
    {
        int bit = what * TuneSizes.ClassPlaces + TuneSizes.ClassIndex(m);
        return Volatile.Read(ref storage.Said) is { } said && (Volatile.Read(ref said[bit >> 6]) & (1UL << (bit & 63))) != 0;
    }

    // Sets bit `what` of the shape's rows class on `storage`; whether it was clear.
    private static bool FirstSaid(CudaStorage storage, int what, int m)
    {
        int bit = what * TuneSizes.ClassPlaces + TuneSizes.ClassIndex(m);
        var said = Volatile.Read(ref storage.Said) ?? Interlocked.CompareExchange(ref storage.Said, new ulong[(2 * SaidKinds * TuneSizes.ClassPlaces + 63) / 64], null)
            ?? storage.Said!;
        ulong mask = 1UL << (bit & 63);
        return (Interlocked.Or(ref said[bit >> 6], mask) & mask) == 0;
    }

    // A choice reported while it is a tie still re-timed (FirstSaid's `open`): the tie's lanes, and this use's turn.
    private static string OpenSaid(string lane, int[] open) =>
        $"a tie still re-timed among lanes {string.Join(", ", open.Select(l => l.ToString(System.Globalization.CultureInfo.InvariantCulture)))}, decided by their uses (this use's turn: {lane})";

    // The most candidates AddDescribed gives a shape (a prompt's float tile's 48 and term lanes' 20 among them).
    private const int RoutedLanes = 128;

    /// <summary>
    /// Tests: a position among a stored weight's product's candidates that RoutedLane (and SettledLane) take where there are
    /// that many, measuring nothing; null: the measured choice.
    /// </summary>
    internal static int? PinnedRouteForTests { get; set; }

    // A lane's family: its range of lanes, a route of its own (the rows, integer, direct, dp4a and decoding lanes by their
    // tens; the tensor cores' by theirs; the narrow, float tile, float4 and term lanes by their hundreds).
    private const int RouteFamilies = 32;

    private static int RouteFamily(int lane) => (lane & ~IndependentLane) is var l && l < 200 ? l / 10 : Math.Min(RouteFamilies - 1, 20 + l / 100);

    /// <summary>
    /// Tests: one candidate of each route family of a stored weight's product at the shape (the first of its range), as
    /// positions among the candidates (<see cref="PinnedRouteForTests"/>).
    /// </summary>
    internal int[] RouteCoverForTests(Storage weight, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(weight);
        if (weight.Description is not { } description || DescribedOf(description) is not { } plan)
        {
            return [];
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        if (!Float4Reads(weight))
        {
            count = WithoutFloat4(candidates, count);
        }

        Span<bool> seen = stackalloc bool[RouteFamilies];
        var cover = new List<int>();
        for (int i = 0; i < count; i++)
        {
            int family = RouteFamily(candidates[i]);
            if (!seen[family])
            {
                seen[family] = true;
                cover.Add(i);
            }
        }

        return [.. cover];
    }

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

    // Whether the wide form with x staged (PtxKernels.RowsForm.WideShared) holds x's `rows` rows of k floats past its own
    // shared memory at sizes `sizes` within what a block may take on this device.
    private bool XStagedFits(DescribedPlan plan, int align, int rows, int k, PtxKernels.RowsSizes sizes) =>
        PtxKernels.DescribedXAt(plan, align, rows, sizes) + PtxKernels.DescribedXBytes(rows, k) <= _limits.SharedPerBlockOptin;

    // The generation lanes where their module has the shape's kernels (few rows): the dp4a form where x's digits pass the
    // type's gate (DescribedPlan.DotReason) and x can be rounded here, the decode form, the words form (x as it is, rows of
    // whole pattern blocks); each by split, staged then direct.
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
        foreach (var (lane, kernels, on) in (ReadOnlySpan<(int, CudaFunction?[], bool)>)[(DescribedDotLane, generation.Dot, dot), (DescribedDotDirectLane, generation.DotDirect, dot),
            (DescribedDecodeLane, generation.Decode, true), (DescribedDecodeDirectLane, generation.DecodeDirect, true),
            (DescribedWordsLane, generation.Words, true), (DescribedWordsDirectLane, generation.WordsDirect, true), (DescribedWideDirectLane, generation.WideDirect, true),
            (DescribedWideSharedLane, generation.WideSharedDirect, XStagedFits(plan, align, PtxKernels.DescribedRowCounts[variant], k, PtxKernels.RowsSizes.First(plan)))])
        {
            if (!on || kernels[variant] == null || (DirectOf(lane) || IsWordsLane(lane) || IsWideLane(lane)) && k % plan.PatternValues != 0)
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
        PtxKernels.RowsSizes? sizes = null, (ulong Codes, ulong Scales, ulong Sums)? rounded = null, LaneCarve carve = default)
    {
        bool pairs = k % 2 == 0, dot = form == PtxKernels.RowsForm.Dot, words = form is PtxKernels.RowsForm.Words or PtxKernels.RowsForm.Wide or PtxKernels.RowsForm.WideShared;
        if (m is < 0 or > 8 || !RowsRow(plan, w.Description!, k, out int rowBytes, out int align) || (long)Math.Max(m, 1) * DescribedPadded(plan, k) > int.MaxValue / 2
            || Described(plan, align, pairs) is not { } functions || GenerationOf(plan, align, pairs, functions) is not { } generation || (direct || words) && k % plan.PatternValues != 0
            || form is PtxKernels.RowsForm.Wide or PtxKernels.RowsForm.WideShared && !direct)
        {
            return false;
        }

        if (m == 0 || n == 0)
        {
            return true;
        }

        if (words && (P(x) & 15) != 0)
        {
            // The words and wide forms read x four floats at once: an x that does not start on 16 bytes (a view inside a
            // row) takes the rows lane of the same split.
            return RunDescribedRows(plan, x, w, y, m, n, k, split, direct: direct, carve: carve);
        }

        int variant = DescribedFewVariant(m), rows = PtxKernels.DescribedRowCounts[variant];
        var z = sizes ?? PtxKernels.RowsSizes.First(plan);
        if (!z.Holds(split))
        {
            return false;
        }

        int shared = PtxKernels.DescribedRowsShared(plan, align, rows, direct: direct, sizes: z), loadShared = shared;
        if (form == PtxKernels.RowsForm.WideShared)
        {
            if (!XStagedFits(plan, align, rows, k, z))
            {
                // x's rows do not fit a block's shared memory at these sizes: the wide lane of the same split (its bits).
                return RunDescribedForm(plan, PtxKernels.RowsForm.Wide, x, w, y, m, n, k, split, direct, sizes, rounded, carve);
            }

            (shared, loadShared) = ((int)(PtxKernels.DescribedXAt(plan, align, rows, z) + PtxKernels.DescribedXBytes(rows, k)), _limits.SharedPerBlockOptin);
        }

        CudaFunction? function = z == PtxKernels.RowsSizes.First(plan) ? (form switch
            {
                PtxKernels.RowsForm.Dot => direct ? generation.DotDirect : generation.Dot,
                PtxKernels.RowsForm.Words => direct ? generation.WordsDirect : generation.Words,
                PtxKernels.RowsForm.Wide => generation.WideDirect,
                PtxKernels.RowsForm.WideShared => generation.WideSharedDirect,
                _ => direct ? generation.DecodeDirect : generation.Decode,
            })[variant]
            : RowsVariant(plan, align, pairs, rows, PtxKernels.FormKind(form, direct), z, loadShared);
        CudaFunction? quant = functions.Quant != null ? functions.Quant : generation.Quant;
        if (function == null || dot && quant == null && rounded is null)
        {
            return false;
        }

        int perBlock = z.PerBlock(split);
        uint grid = (uint)((n + perBlock - 1) / perBlock);
        if (!dot)
        {
            Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), function, grid, 1, (uint)z.Threads, 1, P(x), P(w), P(y), U(m), U(n), U(k), U(rowBytes), U(split));
            return true;
        }

        int kp = DescribedPadded(plan, k);
        var (q, s, sums) = rounded ?? DescribedQuantize(plan, quant, x, m, k, kp, plan.Factors.Any(f => f.Min), carve);
        Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), function, grid, 1, (uint)z.Threads, 1, q, P(w), P(y), s, sums, U(m), U(n), U(k), U(rowBytes), U(split), U(kp));
        return true;
    }

    // Each lane at its own measured sizes (a rows lane's sizes measured in its first run), as a pass runs it (ProductReplay):
    // at the module's sizes the lanes' order is not theirs (Q5_0's 1x6144->2048: the direct lane of one warp a group of 8
    // rows far slower than the staged lane at the module's sizes, at 32 lanes a row and 32 warps a block the faster of
    // the two in the step). A prompt's route (more than a few rows) runs its size cascade (each rows lane's sizes measured
    // in turn) for the lanes within the tie band of its winner alone, not for every rows lane: where more than one rows lane
    // is a candidate, the route is screened first at the module's sizes (its own key, ScreenVariant), and its winner and
    // tie (every lane within 3 % of the fastest, re-timed head to head) are measured again at their measured sizes, the tie
    // rule kept; a screen that leaves one lane keeps it (its sizes measured in its first sized run). There the rows lanes
    // trail a prompt's tile and term lanes many times over at their own sizes too. A few rows' route measures every lane
    // at its measured sizes: there the rows lanes are the route and the module's sizes misorder them past any band
    // (Q5_0's 1x6144->2048: the direct lanes of one and two warps a group of 8 rows among the slowest at the module's
    // sizes and the fastest of all at their own), and its replayed measurement is short.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureRouted(TuneKey key, int[] candidates, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        var plan = DescribedOf(weight.Description);
        var spacer = Spacer(x, m, k);
        // Each candidate rounds x itself where it takes x as digits, as a product alone does in the step: timed alike. A
        // very large weight measured on a slice of its rows (MeasuredSlice), its choices the whole product's.
        var (w, o, rows) = MeasuredSlice(plan, weight, y, m, n, k);
        try
        {
            int[] measured = candidates;
            if (key.Variant == RouteVariant && m <= PtxKernels.TypedGemvRows[^1] && !_limits.WideOwnSizes && candidates.Any(IsWideLane))
            {
                // A few rows' route with the wide form (RowsForm.Wide): the other lanes first, each at its measured sizes (a key
                // of their own, WideScreenVariant; their tie, widened as a step's, handed back: Replayed.HandsBack), then their
                // winner and tie against the wide form at the winner's split (WideAgainst), at its words direct sibling's sizes
                // (RoutedSizes: measured among the others), in the route's key, its tie re-timed in the step. Measured among the
                // others, each of the wide form's splits searched sizes of its own on every such key of a cold fill, for the one
                // split kept.
                int[] others = [.. candidates.Where(c => !IsWideLane(c))];
                var tie = new List<int>();
                var screen = ProductReplay([w], (c, ws) => RunRouted(c, plan, x, ws[0], o, m, rows, k, sized: true, keyN: n), spacer, m);
                int winner = others.Length == 1 ? others[0] : Tune(key with { Variant = WideScreenVariant }, others, 0,
                    c => RunRouted(c, plan, x, w, o, m, rows, k, sized: true, keyN: n), cold: true, before: spacer, replay: screen is null ? null : screen with { HandsBack = true },
                    tied: tie);
                int wide = WideAgainst(winner, candidates);
                measured = [.. (tie.Count > 1 ? tie : [winner]), .. (wide >= 0 ? [wide] : Array.Empty<int>())];
                if (measured.Length == 1)
                {
                    KeepChosen(key, winner);                                // the route's choice: no wide form at its split
                    return winner;
                }
            }
            else if (key.Variant == RouteVariant && m > PtxKernels.TypedGemvRows[^1] && candidates.Count(SizedLane) > 1)
            {
                var tie = new List<int>();
                var screen = ProductReplay([w], (c, ws) => RunRouted(c, plan, x, ws[0], o, m, rows, k), spacer, m);
                int winner = Tune(key with { Variant = ScreenVariant }, candidates, 0, c => RunRouted(c, plan, x, w, o, m, rows, k), cold: true, before: spacer,
                    replay: screen is null ? null : screen with { Step = false }, tied: tie);
                measured = tie.Count > 1 ? [.. tie] : [winner];
                if (measured.Length == 1)
                {
                    KeepChosen(key, winner);                                // the route's choice: its screen's lone lane
                    return winner;
                }
            }

            return Tune(key, measured, 0, c => RunRouted(c, plan, x, w, o, m, rows, k, sized: true, keyN: n), cold: true, before: spacer,
                replay: ProductReplay([w], (c, ws) => RunRouted(c, plan, x, ws[0], o, m, rows, k, sized: true, keyN: n), spacer, m), inPass: true);
        }
        finally
        {
            ReleaseSlice(w, o, weight);
        }
    }

    // The stored product's route key's variant, its screen's at the module's sizes, and a few rows' other lanes' before the
    // wide form (MeasureRouted).
    private const int RouteVariant = 6000, ScreenVariant = 6002, WideScreenVariant = 6003;

    /// <summary>
    /// The wide form's lane a few rows' route measures against its other lanes' winner (MeasureRouted): the wide form at
    /// the winner's split where the winner is a rows product (the rows, direct and generation lanes: their split the warps
    /// a group of rows takes) and that lane is among the candidates, else −1 (no head to head).
    /// </summary>
    internal static int WideAgainst(int winner, ReadOnlySpan<int> candidates)
    {
        int split = winner switch
        {
            _ when IsWideLane(winner) => -1,
            _ when IsGenerationLane(winner) => GenerationSplit(winner),
            >= DescribedDirectLane and < DescribedDirectLane + 4 => winner - DescribedDirectLane,
            >= DescribedRowsLane and < DescribedRowsLane + 4 => winner - DescribedRowsLane,
            _ => -1,
        };

        return split >= 0 && candidates.Contains(DescribedWideDirectLane + split) ? DescribedWideDirectLane + split : -1;
    }

    /// <summary>The lanes WideAgainst reads (tests): the rows lane's, the direct lane's, the words direct lane's and the wide form's first.</summary>
    internal static (int Rows, int Direct, int WordsDirect, int Wide) WideLanesForTests => (DescribedRowsLane, DescribedDirectLane, DescribedWordsDirectLane, DescribedWideDirectLane);

    // Whether a lane runs in sizes measured for it at the shape (RunRouted's sized lanes: the rows lanes, staged, direct
    // and the generation lanes), whose route measurement measures its sizes first.
    private static bool SizedLane(int lane) => IsGenerationLane(lane) || lane is >= DescribedRowsLane and < DescribedRowsLane + 4 or >= DescribedDirectLane and < DescribedDirectLane + 4;

    // One variant of the described lane's product (StoredRouted's candidates); `sized`: a rows lane in the sizes measured
    // for it at the shape (RoutedSizes), else the module's own.
    // `rounded`: x's digits in the lane's layout made already (a group's rounding, or a writer's: WrittenFor), read by a
    // lane that takes x as digits (dp4a, the narrow lanes, the float4 lane) instead of rounding x itself.
    // `keyN`: the product's n where this is a measurement's slice of it (MeasuredSlice: the sizes kept for the product).
    // `carve`: the split its launches take (LaneCarve; a measurement of its sizes launches as it is).
    private bool RunRouted(int lane, DescribedPlan? plan, Storage x, Storage weight, Storage y, int m, int n, int k, bool sized = false,
        (ulong Codes, ulong Scales, ulong Sums)? rounded = null, int keyN = 0, LaneCarve carve = default) => lane switch
    {
        _ when IsGenerationLane(lane) => RunDescribedForm(plan!, FormOf(lane), x, weight, y, m, n, k, GenerationSplit(lane), DirectOf(lane),
            sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k, keyN) : null, IsDotLane(lane) ? rounded : null, carve),
        >= DescribedRowsLane and < DescribedRowsLane + 4 => RunDescribedRows(plan!, x, weight, y, m, n, k, lane - DescribedRowsLane,
            sizes: sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k, keyN) : null, carve: carve),
        >= DescribedDirectLane and < DescribedDirectLane + 4 => RunDescribedRows(plan!, x, weight, y, m, n, k, lane - DescribedDirectLane, direct: true,
            sizes: sized ? RoutedSizes(lane, plan!, x, weight, y, m, n, k, keyN) : null, carve: carve),
        >= DescribedMmaLane and < DescribedMmaLane + 16 => RunDescribedMma(plan!, (lane - DescribedMmaLane) / 4, DescribedSplits[(lane - DescribedMmaLane) % 4], false,
            x, weight, y, m, n, k, carve),
        >= DescribedHalfLane and < DescribedHalfLane + 16 => RunDescribedMma(plan!, (lane - DescribedHalfLane) / 4, DescribedSplits[(lane - DescribedHalfLane) % 4], true,
            x, weight, y, m, n, k, carve),
        >= DescribedIntLane and < DescribedIntLane + 4 => RunDescribedInt(plan!, DescribedSplits[lane - DescribedIntLane], x, weight, y, m, n, k, carve),
        _ when IsNarrowLane(lane) => RunNarrowLane(lane, plan!, x, weight, y, m, n, k, rounded, carve),
        _ when lane >= DescribedTileLane && lane < TileLaneEnd => RunDescribedTile(plan!, (lane - DescribedTileLane) / 4, DescribedSplits[(lane - DescribedTileLane) % 4], x, weight, y,
            m, n, k, carve),
        _ when IsFloat4Lane(lane) => RunFloat4(lane, plan!, x, weight, y, m, n, k, rounded, carve),
        _ when IsTermLane(lane) => RunTerms(lane, plan!, x, weight, y, m, n, k, carve),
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
        _ when IsWideSharedLane(lane) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product over the codes made int8 in registers 8 contiguous values a thread, x staged in shared memory a block (each plane's bytes in one load, four values made float32 by byte permutes, each chunk's sum scaled after, the stored bytes read where they lie; {1 << GenerationSplit(lane)} warps a group of 8 rows)"),
        _ when IsWideLane(lane) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product over the codes made int8 in registers 8 contiguous values a thread (each plane's bytes of them in one load, four values made float32 by byte permutes, x as it is, each chunk's sum scaled after, the stored bytes read where they lie; {1 << GenerationSplit(lane)} warps a group of 8 rows)"),
        _ when IsWordsLane(lane) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, rows product over the codes made int8 in registers a word at a time (four values made float32 by byte permutes, x as it is, each chunk's sum scaled after{(DirectOf(lane) ? ", the stored bytes read where they lie" : "")}; {1 << GenerationSplit(lane)} warps a group of 8 rows)"),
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
        PreloadSizeWays(plan, description, sized, m, k);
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
        return lanes == 1 ? RoutedRounding(candidates[0], plan)
            : TryTuned(key, candidates[..lanes], candidates[0], out int lane, RowsLending(plan, description, m, n, k)) ? RoutedRounding(lane, plan) : null;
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

    // The rows product's kernels of a proof's sized ways (SizeWays: each a module of its own), those not loaded yet loaded
    // side by side as the first is run (PreloadRowsVariants): one after another, as each way asked for its own, they took
    // most of the proof's compiles.
    private void PreloadSizeWays(DescribedPlan plan, TypeDescription description, (int Lane, PtxKernels.RowsSizes Sizes)[] sized, int m, int k)
    {
        if (!RowsRow(plan, description, k, out _, out int align) || Described(plan, align, k % 2 == 0) is null)
        {
            return;
        }

        int rows = DescribedRowsOf(m);
        foreach (bool direct in (ReadOnlySpan<bool>)[false, true])
        {
            var sizes = sized.Where(way => (way.Lane >= DescribedDirectLane) == direct).Select(way => way.Sizes).ToArray();
            PreloadRowsVariants(plan, align, k % 2 == 0, rows, direct ? PtxKernels.RowsKind.Direct : PtxKernels.RowsKind.Plain, PtxKernels.Epilogue.None, direct, sizes);
        }
    }
}
