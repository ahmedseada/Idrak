// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The grouped few-row products of stored weights (StoredMatMulManyKernel): 2 or 3 weights of one description sharing x
// (queries, keys and values; gate and up) in one dispatch of the rows lane's grouped variant (VulkanKernels.DescribedRows
// with products: each workgroup's rows all of one weight, the same body), so each output is exactly as the rows lane's own
// dispatch at that group computes it. Measured once a shape against the products dispatched one by one (each by its own
// measured lane, the default), as CUDA's CudaBackend.Many.cs measures its group's one launch against the split launches.
// The gate/up pair's fused pass (the rows lane's gated variant: both weights' rows and act(gate) · up in one dispatch) is
// measured the same way against the group then the gated_activation kernel, and the product with its residual and RMS norm
// (the rows lane's addNorm variant, its last workgroup normalizing) against the product then add_rms_norm_affine. The
// grouped, gated and residual-norm kernels are held in the type plan's Fused slot, made together the first time a group
// reads the type.
internal sealed partial class VulkanBackend
{
    // A group's lanes: each product by its own measured lane, then the rows lane's one dispatch at a place (+ 1: a split's place times the groups' count plus a group's place; past the places, its factored form's at the place less their count).
    private const int ManySplit = 0;

    /// <summary>The grouped kernels' places: the rows lane's (VulkanKernels.DescribedPlaces), then its factored form's at each.</summary>
    internal static int GroupedPlaces => 2 * VulkanKernels.DescribedPlaces;

    // The grouped kernels' kinds: 2 weights, 3 weights, the gate/up pair with its activation (GroupedGated), one weight
    // with the residual and its norm (GroupedAddNorm: only where the device has the Vulkan memory model).
    private const int GroupedGated = 4, GroupedAddNorm = 5;

    /// <summary>
    /// One type's grouped rows kernels on a device: [kind (weights - 2, the gated pair or the residual and norm), the rows
    /// lane's place (VulkanKernels.DescribedPlaces; past them its factored form's, GroupedPlaces), rows class place], each
    /// made the first time it runs; null where its place is not one the type takes, its workgroup memory passes the device's,
    /// or its kind is not made here.
    /// </summary>
    private sealed class GroupedKernels(VulkanBackend backend, VulkanReader reader)
    {
        private readonly VulkanKernel?[] _kernels = new VulkanKernel?[4 * GroupedPlaces * 4];
        private readonly bool[] _made = new bool[4 * GroupedPlaces * 4];
        private readonly Lock _gate = new();

        public VulkanKernel? this[int products, int place, int classAt]
        {
            get
            {
                int at = ((products - 2) * GroupedPlaces + place) * 4 + classAt;
                lock (_gate)
                {
                    if (!_made[at])
                    {
                        _kernels[at] = backend.MakeGrouped(reader, products, place, classAt);
                        _made[at] = true;
                    }

                    return _kernels[at];
                }
            }
        }
    }

    // A grouped rows kernel of `reader`'s type (its rows lane's reading; whether its rows' pattern blocks start on whole
    // words follows from the type alone: a row is whole pattern blocks). The residual and norm's kernels are built at the
    // rows lane's width as the row kernels are (their norm's reductions through workgroup memory: the same bits at any
    // width or finish).
    private VulkanKernel? MakeGrouped(VulkanReader reader, int kind, int grouped, int classAt)
    {
        bool factored = grouped >= VulkanKernels.DescribedPlaces;
        int place = grouped % VulkanKernels.DescribedPlaces;
        if (kind == GroupedAddNorm && !Has(VulkanFeatures.MemoryModel) || !RowsPlace(reader, place) || factored && !FactoredRows(reader))
        {
            return null;
        }

        var rows = RowsReaderOf(reader);
        bool aligned = reader.PatternBytes % 4 == 0;
        int group = GroupOf(place), splitAt = SplitAtOf(place), rowClass = VulkanKernels.DescribedRowClasses[classAt];
        bool subgroups = Limits.SubgroupReductions && group <= Limits.Butterfly;
        // The residual and norm pass's tail held in registers and reduced through subgroups where it may (IDRAK_VULKAN_HIDE
        // addnormheld: through workgroup memory, read twice): the same bits.
        bool held = Has(VulkanFeatures.AddNormHeld);
        int tailButterfly = held && Limits.SubgroupReductions ? Math.Min(DescribedWidth, Limits.Butterfly) : 0;
        var built = kind == GroupedAddNorm
            ? VulkanKernels.BuiltAt(() => VulkanKernels.DescribedRows(rows, group, rowClass, aligned, subgroups, DescribedWidth, addNorm: true, splitAt: splitAt, heldTail: held,
                factored: factored), DescribedWidth, tailButterfly)
            : VulkanKernels.DescribedRows(rows, group, rowClass, aligned, subgroups, DescribedWidth, digits: 0, kind == GroupedGated ? 2 : kind, gated: kind == GroupedGated, splitAt: splitAt,
                factored: factored);
        return built.SharedBytes > Limits.SharedBytes ? null
            : new VulkanKernel(built) { DefaultSubgroupSize = true };
    }

    /// <summary>
    /// A group of stored weights' products sharing x: few rows (at most 8, the rows lane's classes) may run in one dispatch;
    /// a prompt's run each by its own lane, x's terms made once for all of them (PromptMany).
    /// </summary>
    public override bool StoredMatMulManyAvailable(int m) => m > 0 && !KernelsOff;

    public override bool StoredMatMulManyKernel(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        if (m > 8)
        {
            return PromptMany(x, m, k, products);
        }

        if (!ManyShape(x, m, k, products, out var reader, out long rowBytes, out int blocks))
        {
            return false;                                                  // the caller runs each product on its own
        }

        var array = products.ToArray();
        var candidates = ManyCandidates(reader, blocks);
        var key = ManyKey(reader, m, k, array);
        if (!TryTuned(key, out int choice) || !FusedLane(choice))
        {
            choice = ManySplit;
            if (CanTune && TunesOp(VulkanTuneOp.ProductRoute))
            {
                var saved = new Storage[1 + 2 * array.Length];
                saved[0] = x;
                ulong writes = 0;
                for (int p = 0; p < array.Length; p++)
                {
                    (saved[1 + p], saved[1 + array.Length + p]) = (array[p].Values, array[p].Output);
                    writes |= 1UL << (1 + array.Length + p);
                }

                // At most 8 rows (a decoding step's): timed replayed over copies of the weights rotated past the L2, as a step
                // reads them, a tie re-timed in that replay (CUDA's groups likewise).
                choice = TuneWithScratch(key, candidates, 0, saved, writes,
                    (candidate, bound) => RunMany(candidate, reader, bound[0], m, k, Bound(array, bound), rowBytes, blocks),
                    rotated: ((1UL << array.Length) - 1) << 1);
            }
        }

        return RunMany(choice, reader, x, m, k, array, rowBytes, blocks) || RunMany(ManySplit, reader, x, m, k, array, rowBytes, blocks);

        // The group with its weights and outputs as `bound` holds them (a measurement's scratch outputs).
        static (Storage Values, Storage Output, int Columns)[] Bound((Storage Values, Storage Output, int Columns)[] group, Storage[] bound)
        {
            var result = new (Storage Values, Storage Output, int Columns)[group.Length];
            for (int p = 0; p < group.Length; p++)
            {
                result[p] = (bound[1 + p], bound[1 + group.Length + p], group[p].Columns);
            }

            return result;
        }
    }

    // Whether a group runs here: 2 or 3 weights of one description the reader reads, each a stored product this device
    // takes (ProductShape), at most 8 rows; the reader, a row's bytes and its pattern blocks (the same for every weight).
    private bool ManyShape(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, out VulkanReader reader,
        out long rowBytes, out int blocks)
    {
        (reader, rowBytes, blocks) = (null!, 0, 0);
        if (products.Length is < 2 or > 3 || m is <= 0 or > 8 || products[0].Values.Description is not { } description)
        {
            return false;
        }

        foreach (var (values, output, columns) in products)
        {
            if (!Equals(values.Description, description) || !ProductShape(x, values, output, m, columns, k, out reader, out rowBytes, out blocks))
            {
                return false;
            }
        }

        return true;
    }

    // The group's candidates: each product by its own lane first (the default), then the one dispatch at the rows lane's
    // formula place, then at the other places the type takes (1 + the place), then its factored form's at each place the
    // type takes (1 + the places' count + the place) where the type has one.
    private int[] ManyCandidates(VulkanReader reader, int blocks)
    {
        int formula = FormulaPlace(reader, blocks);
        var candidates = new List<int>(1 + GroupedPlaces) { ManySplit, 1 + formula };
        for (int place = 0; place < VulkanKernels.DescribedPlaces; place++)
        {
            if (place != formula && RowsPlace(reader, place))
            {
                candidates.Add(1 + place);
            }
        }

        for (int place = 0; FactoredRows(reader) && place < VulkanKernels.DescribedPlaces; place++)
        {
            if (RowsPlace(reader, place))
            {
                candidates.Add(1 + VulkanKernels.DescribedPlaces + place);
            }
        }

        return [.. candidates];
    }

    // Each product of a group by its own measured lane (asked once each, first), x's digits made once in the format of the
    // first lane that takes x as int8 digits and read by every lane taking that format (released after the last); false
    // where a product is not one this device takes (ManyShape held for all of them).
    private bool EachProduct(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        Span<int> choices = stackalloc int[3], formulas = stackalloc int[3];
        VulkanReader reader = null!;
        (long RowBytes, int Blocks) shape = default;
        for (int p = 0; p < products.Length; p++)
        {
            var (values, output, columns) = products[p];
            if (!ProductChoice(x, values, output, m, columns, k, out reader, out shape.RowBytes, out shape.Blocks, out choices[p], out formulas[p]))
            {
                return false;
            }
        }

        MadeDigits? digits = null;
        try
        {
            for (int p = 0; p < products.Length && digits is null; p++)
            {
                if (DotLane(reader, choices[p] / 16))
                {
                    digits = MakeDigits(x, m, k, DotFormat(reader, choices[p] / 16));
                }
            }

            for (int p = 0; p < products.Length; p++)
            {
                var (values, output, columns) = products[p];
                if (!RunProduct(choices[p], reader, x, values, output, m, columns, k, shape.RowBytes, shape.Blocks, digits)
                    && !RunProduct(formulas[p], reader, x, values, output, m, columns, k, shape.RowBytes, shape.Blocks, digits))
                {
                    return false;
                }
            }

            return true;
        }
        finally
        {
            digits?.Release();
        }
    }

    /// <summary>Tests: a few rows' group's split runs (each product by its own lane, x's digits made once for the lanes taking them), not measured.</summary>
    internal bool StoredGroupSplitForTests(Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products) =>
        ManyShape(x, m, k, products, out _, out _, out _) && EachProduct(x, m, k, products);

    // A group's key: the rows lane's route variant 6000 + the weights' count, m, each weight's rows (the third 0 for a
    // pair), k and the description's key number.
    private static VulkanTuneKey ManyKey(VulkanReader reader, int m, int k, (Storage Values, Storage Output, int Columns)[] products) =>
        new(VulkanTuneOp.ProductRoute, 6000 + products.Length, m, products[0].Columns, products[1].Columns, products.Length > 2 ? products[2].Columns : 0, k,
            VulkanTypePlan.Of(reader.Description).KeyNumber);

    // Runs a group's lane: ManySplit each product by its own measured lane, 1 + a rows lane's place the one dispatch there;
    // false where its kernel is not made here.
    private bool RunMany(int choice, VulkanReader reader, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, long rowBytes, int blocks)
    {
        if (choice == ManySplit)
        {
            return EachProduct(x, m, k, products);
        }

        int place = choice - 1, classAt = RowClassAt(m);
        var kernels = Kept(VulkanTypePlan.Of(reader.Description)).Form(VulkanForm.Fused, () => new GroupedKernels(this, reader));
        if ((uint)place >= (uint)GroupedPlaces || kernels[products.Length, place, classAt] is not { } kernel)
        {
            return false;
        }

        int rowClass = VulkanKernels.DescribedRowClasses[classAt];
        int rowsPer = DescribedWidth / GroupOf(place);
        long workgroups = 0;
        var storages = new Storage[1 + 2 * products.Length];
        storages[0] = x;
        for (int p = 0; p < products.Length; p++)
        {
            workgroups += (products[p].Columns + rowsPer - 1) / rowsPer;
            (storages[1 + p], storages[1 + products.Length + p]) = (products[p].Values, products[p].Output);
        }

        uint groups = (uint)Math.Clamp(workgroups, 1, Limits.MaxGroupsX);
        Span<byte> b = stackalloc byte[4 * (5 + products.Length)];
        for (int first = 0; first < m; first += rowClass)
        {
            var push = new Push(b).I(m);
            foreach (var product in products)
            {
                push = push.I(product.Columns);
            }

            Dispatch(kernel, groups, 1, 1, storages, push.I(k).U((uint)rowBytes).I(blocks).I(first).Bytes);
        }

        return true;
    }

    // ------------------------------------------------------------------ the fused epilogues

    // The fused epilogues are candidates, not defaults (as CUDA's): the gate/up pair's products then act(gate) · up as a pass
    // of its own (0: the group's measured lane, then the gated_activation kernel) against the rows lane's gated pass at each
    // group (1 + its place), measured once a shape on the real operands. The residual and norm (kind 1) the same way: the
    // product by its own measured lane then add_rms_norm_affine (0) against the rows lane's residual and norm pass at each
    // group (1 + its place), whose norm needs every row's whole outputs: the workgroups count themselves on a word as they
    // finish and the last one normalizes (CUDA's finished blocks), only where the device has the Vulkan memory model.
    public override bool? StoredEpilogueFused(int kind, int detail, TypeDescription description, int m, int n, int k)
    {
        if (kind == 0 && m > 8)
        {
            return PromptEpilogueFused(detail, description, m, n, k);      // a prompt's pair (VulkanBackend.PromptGated.cs)
        }

        if (kind is not (0 or 1) || kind == 1 && !Has(VulkanFeatures.MemoryModel) || m is <= 0 or > 8 || ReaderOf(description) is not { } reader
            || k % reader.PatternValues != 0)
        {
            return false;
        }

        var key = kind == 0 ? EpilogueKey(reader, detail, m, n, k) : AddNormKey(reader, m, n, k);
        return TryTuned(key, out int lane) && FusedLane(lane) ? lane != ManySplit : null;
    }

    // Whether a stored choice is one of a fused pass's lanes (ManyCandidates: ManySplit, or 1 + a grouped place), from the
    // choice itself (an older one is measured again).
    private static bool FusedLane(int lane) => (uint)lane <= (uint)GroupedPlaces;

    // The one-word count of the residual and norm pass's finished workgroups (zero between dispatches: the last workgroup
    // sets it back), made zeroed the first time the pass runs outside a graph's recording.
    private Storage? _epilogueCount;

    [ReadsStored(nameof(weight), nameof(gain))]
    public override bool StoredMatMulAddRmsNormKernel(Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset)
    {
        if (!AddNormShape(x, weight, y, m, n, k, residual, sum, gain, normalized, out var reader, out long rowBytes, out int blocks))
        {
            return false;                                                  // the caller composes
        }

        var candidates = ManyCandidates(reader, blocks);
        var key = AddNormKey(reader, m, n, k);
        if (!TryTuned(key, out int lane) || !FusedLane(lane))
        {
            lane = ManySplit;
            if (CanTune && TunesOp(VulkanTuneOp.ProductRoute))
            {
                // A decoding step's (at most 8 rows): replayed over copies of the weight rotated past the L2.
                lane = TuneWithScratch(key, candidates, 0, [x, weight, y, residual, sum, gain, normalized], 0b1010100,
                    (candidate, bound) => RunAddNorm(candidate, reader, bound[0], bound[1], bound[2], m, n, k, bound[3], bound[4], bound[5], bound[6], eps, offset,
                        rowBytes, blocks), rotated: 1UL << 1);
            }
        }

        return RunAddNorm(lane, reader, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, rowBytes, blocks)
            || RunAddNorm(ManySplit, reader, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, rowBytes, blocks);
    }

    // Whether the residual and norm pass runs here: the Vulkan memory model (IDRAK_VULKAN_HIDE=memorymodel takes it away),
    // a float32 gain (a gain kept as stored: the caller composes, its norm reading it), at most 8 rows, and a stored product
    // this device takes (ProductShape).
    private bool AddNormShape(Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain, Storage normalized,
        out VulkanReader reader, out long rowBytes, out int blocks)
    {
        (reader, rowBytes, blocks) = (null!, 0, 0);
        long values = (long)m * n;
        return Has(VulkanFeatures.MemoryModel) && !StoredOperand(gain) && m is > 0 and <= 8 && residual.Length >= values && sum.Length >= values
               && normalized.Length >= values && gain.Length >= n && Fit(residual, sum, gain, normalized)
               && ProductShape(x, weight, y, m, n, k, out reader, out rowBytes, out blocks);
    }

    // The residual and norm's key: route variant 6200, m, n, k and the description's key number.
    private static VulkanTuneKey AddNormKey(VulkanReader reader, int m, int n, int k) =>
        new(VulkanTuneOp.ProductRoute, 6200, m, n, k, 0, 0, VulkanTypePlan.Of(reader.Description).KeyNumber);

    // Runs the residual and norm's lane: ManySplit the product by its own measured lane then add_rms_norm_affine, 1 + a
    // rows lane's place the rows lane's residual and norm pass there; false where its kernel is not made here (or its count
    // cannot be made while a graph records).
    private bool RunAddNorm(int lane, VulkanReader reader, Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset, long rowBytes, int blocks)
    {
        if (lane == ManySplit)
        {
            if (!StoredProduct(x, weight, y, m, n, k))
            {
                return false;
            }

            AddRmsNormAffine(residual, y, sum, gain, normalized, m, n, eps, offset);
            return true;
        }

        int place = lane - 1, classAt = RowClassAt(m);
        var kernels = Kept(VulkanTypePlan.Of(reader.Description)).Form(VulkanForm.Fused, () => new GroupedKernels(this, reader));
        if ((uint)place >= (uint)GroupedPlaces || kernels[GroupedAddNorm, place, classAt] is not { } kernel
            || (_epilogueCount is null && _capture is not null))
        {
            return false;
        }

        var count = _epilogueCount ??= Allocate(1, zeroed: true);
        int rowClass = VulkanKernels.DescribedRowClasses[classAt];
        int rowsPer = DescribedWidth / GroupOf(place);
        uint groups = (uint)Math.Clamp((n + rowsPer - 1) / rowsPer, 1, Limits.MaxGroupsX);
        Span<byte> b = stackalloc byte[32];
        for (int first = 0; first < m; first += rowClass)
        {
            Dispatch(kernel, groups, 1, 1, [x, weight, y, residual, sum, gain, normalized, count],
                new Push(b).I(m).I(n).I(k).U((uint)rowBytes).I(blocks).I(first).F(eps).F(offset).Bytes);
        }

        return true;
    }

    public override bool StoredMatMulGatedPairKernel(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden)
    {
        if (m > 8 && products.Length == 2 && products[0].Columns == products[1].Columns && products[0].Values.Description is { } description
            && Equals(products[1].Values.Description, description))
        {
            return PromptGatedPair(activation, x, m, k, products, hidden, description);   // a prompt's pair (VulkanBackend.PromptGated.cs)
        }

        if (products.Length != 2 || products[0].Columns != products[1].Columns || activation is < 0 or > 2
            || !ManyShape(x, m, k, products, out var reader, out long rowBytes, out int blocks) || hidden.Length < (long)m * products[0].Columns || !Fit(hidden))
        {
            return false;                                                  // the caller composes
        }

        var array = products.ToArray();
        int n = array[0].Columns;
        var candidates = ManyCandidates(reader, blocks);
        var key = EpilogueKey(reader, activation, m, n, k);
        if (!TryTuned(key, out int lane) || !FusedLane(lane))
        {
            lane = ManySplit;
            if (CanTune && TunesOp(VulkanTuneOp.ProductRoute))
            {
                // A decoding step's (at most 8 rows): replayed over copies of the gate's and up's weights rotated past the L2
                // (CUDA's gated pass likewise).
                lane = TuneWithScratch(key, candidates, 0, [x, array[0].Values, array[1].Values, array[0].Output, array[1].Output, hidden], 0b111000,
                    (candidate, bound) => RunGated(candidate, activation, reader, bound[0], m, k,
                        [(bound[1], bound[3], n), (bound[2], bound[4], n)], bound[5], rowBytes, blocks), rotated: 0b110);
            }
        }

        return RunGated(lane, activation, reader, x, m, k, array, hidden, rowBytes, blocks)
            || RunGated(ManySplit, activation, reader, x, m, k, array, hidden, rowBytes, blocks);
    }

    // The epilogue's key: route variant 6100 + the activation, m, n, k and the description's key number.
    private static VulkanTuneKey EpilogueKey(VulkanReader reader, int activation, int m, int n, int k) =>
        new(VulkanTuneOp.ProductRoute, 6100 + activation, m, n, k, 0, 0, VulkanTypePlan.Of(reader.Description).KeyNumber);

    // Runs the gate/up pair's lane: ManySplit the group (its own measured lane) then gated_activation, 1 + a rows lane's place
    // the rows lane's gated pass there; false where its kernel is not made here.
    private bool RunGated(int lane, int activation, VulkanReader reader, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products,
        Storage hidden, long rowBytes, int blocks)
    {
        int n = products[0].Columns;
        if (lane == ManySplit)
        {
            if (!StoredMatMulManyKernel(x, m, k, products))
            {
                return false;
            }

            GatedActivation(products[0].Output, products[1].Output, hidden, m * n, activation);
            return true;
        }

        int place = lane - 1, classAt = RowClassAt(m);
        var kernels = Kept(VulkanTypePlan.Of(reader.Description)).Form(VulkanForm.Fused, () => new GroupedKernels(this, reader));
        if ((uint)place >= (uint)GroupedPlaces || kernels[GroupedGated, place, classAt] is not { } kernel)
        {
            return false;
        }

        int rowClass = VulkanKernels.DescribedRowClasses[classAt];
        int rowsPer = DescribedWidth / GroupOf(place);
        uint groups = (uint)Math.Clamp((n + rowsPer - 1) / rowsPer, 1, Limits.MaxGroupsX);
        Span<byte> b = stackalloc byte[36];
        for (int first = 0; first < m; first += rowClass)
        {
            Dispatch(kernel, groups, 1, 1, [x, products[0].Values, products[1].Values, products[0].Output, products[1].Output, hidden],
                new Push(b).I(m).I(n).I(n).I(k).U((uint)rowBytes).I(blocks).I(first).I(activation).Bytes);
        }

        return true;
    }

    /// <summary>Tests: the gate/up pair's lane run directly (0 the group then gated_activation, 1 + a rows lane's place the gated pass there), not measured; false where it does not run here.</summary>
    internal bool StoredGatedLane(int lane, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden) =>
        products.Length == 2 && ManyShape(x, m, k, products, out var reader, out long rowBytes, out int blocks)
        && RunGated(lane, activation, reader, x, m, k, products, hidden, rowBytes, blocks);

    /// <summary>Tests: the residual and norm's lane run directly (0 the product's measured lane then add_rms_norm_affine, 1 + a rows lane's place the fused pass there), not measured; false where it does not run here.</summary>
    internal bool StoredAddNormLane(int lane, Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset) =>
        AddNormShape(x, weight, y, m, n, k, residual, sum, gain, normalized, out var reader, out long rowBytes, out int blocks)
        && RunAddNorm(lane, reader, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, rowBytes, blocks);

    /// <summary>Tests: a group's lane run directly (0 each product by its own lane, 1 + a rows lane's place the one dispatch there), not measured; false where it does not run here.</summary>
    internal bool StoredManyLane(int lane, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products) =>
        ManyShape(x, m, k, products, out var reader, out long rowBytes, out int blocks) && RunMany(lane, reader, x, m, k, products, rowBytes, blocks);

    /// <summary>
    /// Tests: a stored product by the rows lane at a place (x exact: a split's place times the groups' count plus a group's
    /// place, VulkanKernels.DescribedPlaces; past them its factored form at the place less their count, GroupedPlaces), not
    /// measured; false where it does not run here (a split the type does not take, no factored form).
    /// </summary>
    internal bool StoredRowsLane(int place, Storage x, Storage weight, Storage y, int m, int n, int k) =>
        (uint)place < (uint)GroupedPlaces && ProductShape(x, weight, y, m, n, k, out var reader, out long rowBytes, out int blocks)
        && RunProduct((place >= VulkanKernels.DescribedPlaces ? LaneFactored : LaneRows) * 16 + place % VulkanKernels.DescribedPlaces, reader, x, weight, y, m, n, k,
            rowBytes, blocks);
}
