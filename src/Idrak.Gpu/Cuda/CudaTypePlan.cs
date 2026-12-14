// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>
/// CUDA's plan of one type's description, held by the description itself (<see cref="TypeDescription.CudaPlan{T}"/>), made
/// the first time a CUDA backend reads the type: no table keyed by the description or its type. It holds the described
/// lane's plan or the reason there is none, the number its measured choices are keyed by (from the description's own
/// fields, so a choice saved to disk names the same type in the next run), and for each process-wide device (its own
/// backend, by ordinal) the kernels loaded for it and the shapes already reported, and the rate the device measured for
/// the type. A separate backend keeps its own kernels (it unloads its modules when disposed).
/// </summary>
internal sealed class CudaTypePlan
{
    private readonly OnDevice[] _devices;

    private CudaTypePlan(TypeDescription description)
    {
        Plan = DescribedPlan.Of(description, out string? reason);
        Reason = Plan is null ? reason : null;
        if (Plan is not null)
        {
            Plan.Owner = this;
        }

        KeyNumber = description.KeyNumber;
        _devices = new OnDevice[Math.Max(0, CudaBackend.DeviceCount)];
        for (int i = 0; i < _devices.Length; i++)
        {
            _devices[i] = new OnDevice();
        }
    }

    /// <summary>The plan <paramref name="description"/> holds, made the first time.</summary>
    public static CudaTypePlan Of(TypeDescription description) => description.CudaPlan(static d => new CudaTypePlan(d))!;

    /// <summary>The described lane's plan, or null where the lane does not read the description (<see cref="Reason"/>).</summary>
    public DescribedPlan? Plan { get; }

    /// <summary>Why the described lane does not read the description, or null where it does.</summary>
    public string? Reason { get; }

    /// <summary>The description's number in the measured choices' keys (<see cref="TypeDescription.KeyNumber"/>).</summary>
    public int KeyNumber { get; }

    /// <summary>What device <paramref name="ordinal"/>'s own backend keeps of the type, or null for an ordinal past the probe's.</summary>
    public OnDevice? On(int ordinal) => (uint)ordinal < (uint)_devices.Length ? _devices[ordinal] : null;

    // The separate backends' own parts (each its own kernels, unloaded when it is disposed), at each backend's separate slot
    // (CudaBackend.SeparateSlot: a number of its own while it lives), made the first time it keeps something of the type.
    private OnDevice?[] _separate = [];
    private readonly Lock _gate = new();

    public OnDevice Separate(int slot, out bool added)
    {
        var parts = Volatile.Read(ref _separate);
        if ((uint)slot < (uint)parts.Length && Volatile.Read(ref parts[slot]) is { } kept)
        {
            added = false;
            return kept;
        }

        lock (_gate)
        {
            if (slot >= _separate.Length)
            {
                var grown = new OnDevice?[Math.Max(slot + 1, 2 * _separate.Length)];
                _separate.CopyTo(grown, 0);
                Volatile.Write(ref _separate, grown);
            }

            if (_separate[slot] is { } made)
            {
                added = false;
                return made;
            }

            added = true;
            return _separate[slot] = new OnDevice();
        }
    }

    public void Forget(int slot)
    {
        lock (_gate)
        {
            if (slot < _separate.Length)
            {
                _separate[slot] = null;
            }
        }
    }

    /// <summary>
    /// Where a rows product variant is kept (OnDevice.TryVariant): a place in fixed arrays of three tiers, each extent
    /// derived from what the kernels and the measurements take (no growth): the row (alignment 1 to 32 bytes by log2 · 2 +
    /// pairs, rows 1 to 16 by log2, the kind), the sizes' pair (stages, the span by log2, turn, ahead) and the block (lanes
    /// and warps by log2), each a position computed directly from the values. Sizes past the bounds have no place: no
    /// variant is loaded for them.
    /// </summary>
    internal readonly record struct VariantAt(int Align, bool Pairs, int Rows, PtxKernels.RowsKind Kind, PtxKernels.RowsSizes Sizes)
    {
        // The extents: alignments (FunctionsSlot) and rows (DescribedRowCounts) the module's kernels take, then the sizes'
        // bounds (RowsSizes.Most*: SizeCandidates').
        private const int AlignPlaces = 12, RowsPlaces = 5, StagePlaces = PtxKernels.RowsSizes.MostStages + 1, SpanPlaces = 9,
            TurnPlaces = PtxKernels.RowsSizes.MostTurn + 1, AheadPlaces = PtxKernels.RowsSizes.MostAhead + 1, LanePlaces = 6, WarpPlaces = 6;

        /// <summary>The rows' places, the pairs' and the blocks'.</summary>
        public const int RowPlaces = AlignPlaces * RowsPlaces * PtxKernels.RowsKinds, PairPlaces = StagePlaces * SpanPlaces * TurnPlaces * AheadPlaces,
            BlockPlaces = LanePlaces * WarpPlaces;

        /// <summary>Whether every value is within its bounds (a place of its own).</summary>
        public bool Fits => PowerOfTwo(Align, 32) && PowerOfTwo(Rows, 16) && Sizes.Stages is >= 0 and <= PtxKernels.RowsSizes.MostStages
            && PowerOfTwo(Sizes.Span, PtxKernels.RowsSizes.MostSpan) && Sizes.Turn is >= 0 and <= PtxKernels.RowsSizes.MostTurn
            && Sizes.Ahead is >= 0 and <= PtxKernels.RowsSizes.MostAhead && PowerOfTwo(Sizes.Lanes, PtxKernels.RowsSizes.MostLanes)
            && PowerOfTwo(Sizes.Warps, PtxKernels.RowsSizes.MostWarps);

        /// <summary>Its row's place.</summary>
        public int Row => ((Log2(Align) * 2 + (Pairs ? 1 : 0)) * RowsPlaces + Log2(Rows)) * PtxKernels.RowsKinds + (int)Kind;

        /// <summary>Its sizes' pair's place.</summary>
        public int Pair => ((Sizes.Stages * SpanPlaces + Log2(Sizes.Span)) * TurnPlaces + Sizes.Turn) * AheadPlaces + Sizes.Ahead;

        /// <summary>Its block's place.</summary>
        public int Block => Log2(Sizes.Lanes) * WarpPlaces + Log2(Sizes.Warps);

        private static bool PowerOfTwo(int value, int most) => value > 0 && value <= most && (value & (value - 1)) == 0;

        private static int Log2(int value) => System.Numerics.BitOperations.Log2((uint)value);
    }

    internal sealed class OnDevice
    {
        // The kernels loaded for each (alignment, pairs) at log2 of the alignment · 2 + pairs (a row's alignment is a power
        // of two up to 32 bytes), null where they could not be; each slot written once, as its module loads.
        private readonly KeptFunctions?[] _functions = new KeptFunctions?[12];

        // A slot's kernels once their module was tried (null where they could not load).
        private sealed record KeptFunctions(object? Functions);

        private static int FunctionsSlot(int align, bool pairs) => System.Numerics.BitOperations.Log2((uint)align) * 2 + (pairs ? 1 : 0);

        /// <summary>The rate the device measured for the type's product (values a second), or null before it is measured.</summary>
        public double? Rate { get; set; }

        /// <summary>Whether the device's proof refused the type's described lane (its products differed from the CPU's): the device no longer reads it.</summary>
        public bool Refused
        {
            get => Volatile.Read(ref _refused);
            set => Volatile.Write(ref _refused, value);
        }

        private bool _refused;

        /// <summary>The kernels loaded for (<paramref name="align"/>, <paramref name="pairs"/>): found (and what, null when they could not load) or not yet.</summary>
        public bool TryFunctions(int align, bool pairs, out object? functions)
        {
            var kept = Volatile.Read(ref _functions[FunctionsSlot(align, pairs)]);
            functions = kept?.Functions;
            return kept is not null;
        }

        /// <summary>Keeps the kernels loaded for (<paramref name="align"/>, <paramref name="pairs"/>) (the caller holds its load lock).</summary>
        public void Keep(int align, bool pairs, object? functions) => Volatile.Write(ref _functions[FunctionsSlot(align, pairs)], new KeptFunctions(functions));

        // The block-scaled float4 lane's kernels (CudaBackend.Float4.cs: one module a type and device), once loaded.
        private object? _float4;
        private bool _float4Loaded;

        /// <summary>Whether the float4 lane's kernels were loaded (<see cref="Float4"/>: what, null where they could not be).</summary>
        public bool Float4Loaded => Volatile.Read(ref _float4Loaded);

        /// <summary>The float4 lane's kernels, or null (not loaded, or they could not be).</summary>
        public object? Float4 => Volatile.Read(ref _float4);

        /// <summary>Keeps the float4 lane's kernels (the caller holds its load lock).</summary>
        public void KeepFloat4(object? functions)
        {
            Volatile.Write(ref _float4, functions);
            Volatile.Write(ref _float4Loaded, true);
        }

        // The RMS norms' kernels over a gain kept as stored in the type (CudaBackend.Inference.cs: one module a type and
        // device), once loaded.
        private object? _norms;
        private bool _normsLoaded;

        /// <summary>Whether the stored gain's norm kernels were loaded (<see cref="Norms"/>: what, null where the type has none or they could not load).</summary>
        public bool NormsLoaded => Volatile.Read(ref _normsLoaded);

        /// <summary>The stored gain's norm kernels, or null (not loaded, the type not read so, or they could not load).</summary>
        public object? Norms => Volatile.Read(ref _norms);

        /// <summary>Keeps the stored gain's norm kernels (the caller holds its load lock).</summary>
        public void KeepNorms(object? functions)
        {
            Volatile.Write(ref _norms, functions);
            Volatile.Write(ref _normsLoaded, true);
        }

        // The kernels over operands kept as stored in the type (a bias, a layer norm's gain and shift, a group's scale and
        // shift, a convolution's filters: CudaBackend.StoredOperands.cs, one module a type and device), once loaded.
        private object? _operands;
        private bool _operandsLoaded;

        /// <summary>Whether the stored operands' kernels were loaded (<see cref="Operands"/>: what, null where the type has none or they could not load).</summary>
        public bool OperandsLoaded => Volatile.Read(ref _operandsLoaded);

        /// <summary>The stored operands' kernels, or null (not loaded, the type not read so, or they could not load).</summary>
        public object? Operands => Volatile.Read(ref _operands);

        /// <summary>Keeps the stored operands' kernels (the caller holds its load lock).</summary>
        public void KeepOperands(object? functions)
        {
            Volatile.Write(ref _operands, functions);
            Volatile.Write(ref _operandsLoaded, true);
        }

        // The term lane's kernels (CudaBackend.Terms.cs: one module a type and device), once loaded.
        private object? _terms;
        private bool _termsLoaded;

        /// <summary>Whether the term lane's kernels were loaded (<see cref="Terms"/>: what, null where they could not be).</summary>
        public bool TermsLoaded => Volatile.Read(ref _termsLoaded);

        /// <summary>The term lane's kernels, or null (not loaded, or they could not be).</summary>
        public object? Terms => Volatile.Read(ref _terms);

        /// <summary>Keeps the term lane's kernels (the caller holds its load lock).</summary>
        public void KeepTerms(object? functions)
        {
            Volatile.Write(ref _terms, functions);
            Volatile.Write(ref _termsLoaded, true);
        }

        // Kernels in sizes other than the module's (measured candidates and choices), each a module of its own, null where
        // one did not load: at their places (VariantAt: a row's array made the first time one of its variants is kept, a
        // pair's then), and every one kept in the order kept (Loaded).
        private readonly KeptVariant?[]?[]?[] _variants = new KeptVariant?[]?[]?[VariantAt.RowPlaces];
        private readonly List<CudaFunction?> _variantList = [];

        public bool TryVariant(in VariantAt at, out CudaFunction? function)
        {
            if (at.Fits && Volatile.Read(ref _variants[at.Row]) is { } row && Volatile.Read(ref row[at.Pair]) is { } pair
                && Volatile.Read(ref pair[at.Block]) is { } kept)
            {
                function = kept.Function;
                return true;
            }

            function = null;
            return false;
        }

        // Under the plan's typed lock (CudaBackend._typedLock); `at` within its bounds (VariantAt.Fits).
        public void KeepVariant(in VariantAt at, CudaFunction? function)
        {
            var row = Volatile.Read(ref _variants[at.Row]);
            if (row is null)
            {
                row = new KeptVariant?[]?[VariantAt.PairPlaces];
                Volatile.Write(ref _variants[at.Row], row);
            }

            var pair = Volatile.Read(ref row[at.Pair]);
            if (pair is null)
            {
                pair = new KeptVariant?[VariantAt.BlockPlaces];
                Volatile.Write(ref row[at.Pair], pair);
            }

            Volatile.Write(ref pair[at.Block], new KeptVariant(function));
            _variantList.Add(function);
        }

        private sealed record KeptVariant(CudaFunction? Function);

        public (object?[] Modules, CudaFunction?[] Variants) Loaded() =>
            ([.. _functions.Where(f => f is not null).Select(f => f!.Functions)], [.. _variantList.Where(f => f is not null)]);
    }
}
