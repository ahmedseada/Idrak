// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Convolutions, average pooling and image resampling as generated kernels (VulkanKernels.Convolution.cs).
//
// A convolution or one of its gradients runs one of: the composed path (patches unfolded by im2col and the measured float32
// product: Backend.Convolution.cs), an implicit product that reads the
// operands where they lie (register-blocked or one output per invocation, at a candidate width; the weight gradient also
// at 1 to 64 splits of its sum, ConvSplitPlan), the weight gradient's unfolded product (im2col's patches read by the
// weight gradient's product, at a width and a split count), or the depthwise kernels (one input channel per group). Which
// is fastest is measured per shape the first time it runs (VulkanTuneOp.Convolution, keyed by the shape, the pass, the
// precision, the activation and the groups) and kept in the tuning cache; while nothing can be measured (IDRAK_AUTOTUNE=0,
// a graph being recorded) the formula's choice runs: the depthwise kernels where they apply, else the implicit product,
// blocked when its blocks would be at least half full, with the splits of ConvolutionShapes.FormulaSplits. Neither the
// implicit products nor the depthwise kernels keep anything beyond their output (and the weight gradient's partial sums).
//
// Every choice of a pass gives the same bits (VulkanKernels.Convolution.cs and Order.cs: one order per pass, fixed by the
// shape): the measurement decides only speed. The composed forward pass and input gradient take their products' order
// (the same unless a product measured the cooperative matrices); the composed weight gradient sums its positions in turn,
// not in the tree its splits need, so in float32 the unfolded product stands in for it (the same patches, the tree's
// order) and it runs only where nothing else does.
internal sealed partial class VulkanBackend
{
    private const int ConvComposed = 0, ConvTile = 1, ConvBlocked = 2, ConvDepthwise = 3, ConvUnfoldedTile = 4, ConvUnfoldedBlocked = 5;

    // Whether a path is a product in the register-blocked tiling (else one output per invocation).
    private static bool ConvIsBlocked(int variant) => variant is ConvBlocked or ConvUnfoldedBlocked;

    // Tests and benchmarks: forces one path (ConvComposed, ConvTile, ConvBlocked, ConvDepthwise, ConvUnfoldedTile or
    // ConvUnfoldedBlocked; at the device's width, the formula's splits) where it can run.
    internal static int? ConvolutionPath { get; set; }

    // Tests and benchmarks: the weight gradient's splits of its positions (a power of two, fitted by ConvSplitPlan) instead of
    // the measured or formula's.
    internal static int? ConvolutionSplits { get; set; }

    [ReadsStored(nameof(weight), nameof(bias))]
    public override void ConvolutionKernel(Storage x, Storage weight, Storage? bias, Storage y, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        // Filters kept as stored (and a bias of their type, or float32's): read through their type (StoredConvolution), else
        // the host's convolution, which reads them through their type in registers (the operands moved as stored, never
        // widened).
        if (StoredOperand(weight) || StoredOperand(bias))
        {
            if (!StoredConvolution(x, weight, bias, y, in g, filters, groups, activation))
            {
                using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.Convolution);
                Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.Convolution(h[x], h[weight], h.Maybe(bias), h[y], g, filters, groups, activation);
            }

            return;
        }

        if (!ConvFits(in g, filters, groups) || !Fit(x, weight, bias ?? weight, y))
        {
            base.ConvolutionKernel(x, weight, bias, y, in g, filters, groups, activation);
            return;
        }

        int flags = (bias is null ? 0 : 1) | (int)activation << 1;
        ReadOnlySpan<Storage> storages = [x, weight, bias ?? weight, y];
        Span<int> buffer = stackalloc int[ConvCandidatesMost];
        var candidates = ConvCandidates(ConvolutionShapes.Forward, in g, filters, groups, buffer, out var at);
        int choice = ConvChoice(ConvolutionShapes.Forward, in g, filters, groups, activation, candidates, at, out var key, out bool measure);
        if (measure)
        {
            choice = MeasureConvolution(key, candidates.ToArray(), at, storages, g, filters, groups, flags, activation);
        }

        RunConvolution(choice, storages, g, filters, groups, flags, activation);
    }

    [ReadsStored(nameof(weight))]
    public override void ConvolutionBackwardInputKernel(Storage dy, Storage weight, Storage dx, in ConvGeometry g, int filters, int groups)
    {
        if (StoredOperand(weight))
        {
            // Filters kept as stored: read through their type (StoredConvolutionInput), else the host's, which reads them
            // through their type in registers (never widened).
            if (!StoredConvolutionInput(dy, weight, dx, in g, filters, groups))
            {
                using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.ConvolutionBackwardInput);
                Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.ConvolutionBackwardInput(h[dy], h[weight], h[dx], g, filters, groups);
            }

            return;
        }

        if (!ConvFits(in g, filters, groups) || !Fit(dy, weight, dx))
        {
            base.ConvolutionBackwardInputKernel(dy, weight, dx, in g, filters, groups);
            return;
        }

        ReadOnlySpan<Storage> storages = [dy, weight, dx];
        Span<int> buffer = stackalloc int[ConvCandidatesMost];
        var candidates = ConvCandidates(ConvolutionShapes.Input, in g, filters, groups, buffer, out var at);
        int choice = ConvChoice(ConvolutionShapes.Input, in g, filters, groups, ConvActivation.None, candidates, at, out var key, out bool measure);
        if (measure)
        {
            choice = MeasureConvolutionInput(key, candidates.ToArray(), at, storages, g, filters, groups);
        }

        RunConvolutionInput(choice, storages, g, filters, groups);
    }

    public override void ConvolutionBackwardWeightKernel(Storage x, Storage dy, Storage dweight, in ConvGeometry g, int filters, int groups)
    {
        if (!ConvFits(in g, filters, groups) || !Fit(x, dy, dweight))
        {
            base.ConvolutionBackwardWeightKernel(x, dy, dweight, in g, filters, groups);
            return;
        }

        ReadOnlySpan<Storage> storages = [x, dy, dweight];
        Span<int> buffer = stackalloc int[ConvCandidatesMost];
        var candidates = ConvCandidates(ConvolutionShapes.Weight, in g, filters, groups, buffer, out var at);
        int choice = ConvChoice(ConvolutionShapes.Weight, in g, filters, groups, ConvActivation.None, candidates, at, out var key, out bool measure);
        if (measure)
        {
            var distinct = DistinctConvolutionWeight(candidates, choice, (long)g.N * g.OH * g.OW);   // the formula's first
            choice = MeasureConvolutionWeight(key, distinct, new ConvPlaces(0, -1, distinct[0] == WithWidth(Width, ConvComposed) ? 0 : -1), storages, g, filters, groups);
        }

        RunConvolutionWeight(choice, storages, g, filters, groups);
    }

    // The forward pass over filters kept as stored (a bias of their type, float32's or none): the type's kernel of the
    // shape's measured or formula's choice (StoredConvolutionVariant). False where it does not run here.
    private bool StoredConvolution(Storage x, Storage weight, Storage? bias, Storage y, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        bool storedBias = StoredOperand(bias);
        if (!StoredOperand(weight) || storedBias && !Equals(weight.Description, bias!.Description) || ReaderOf(weight.Description) is not { } reader
            || !VulkanKernels.ReadsElements(reader) || !ConvFits(in g, filters, groups) || !Fit(x, weight, bias ?? weight, y))
        {
            return false;
        }

        int variant = StoredConvolutionVariant(ConvolutionShapes.Forward, in g, filters, groups, activation);
        if (variant < 0)
        {
            return false;
        }

        if (StoredOperandsOf(reader).Filters(input: false, storedBias, variant) is not { } kernel)
        {
            return false;
        }

        Span<byte> b = stackalloc byte[ConvPushBytes];
        var push = ConvPush(b, g, filters, groups, (bias is null ? 0 : 1) | (int)activation << 1, 1);
        if (variant == ConvDepthwise)
        {
            DispatchKernel(kernel, GridGroups((long)g.N * filters * g.OH * g.OW), 1, 1, [x, weight, bias ?? weight, y], push);
        }
        else
        {
            var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Forward, in g, filters, groups);
            StoredConvolutionProduct(kernel, variant, rows, columns, batch, [x, weight, bias ?? weight, y], push);
        }

        return true;
    }

    // The input gradient over filters kept as stored, as StoredConvolution.
    private bool StoredConvolutionInput(Storage dy, Storage weight, Storage dx, in ConvGeometry g, int filters, int groups)
    {
        if (ReaderOf(weight.Description) is not { } reader || !VulkanKernels.ReadsElements(reader) || !ConvFits(in g, filters, groups) || !Fit(dy, weight, dx))
        {
            return false;
        }

        int variant = StoredConvolutionVariant(ConvolutionShapes.Input, in g, filters, groups, ConvActivation.None);
        if (variant < 0)
        {
            return false;
        }

        if (StoredOperandsOf(reader).Filters(input: true, bias: false, variant) is not { } kernel)
        {
            return false;
        }

        Span<byte> b = stackalloc byte[ConvPushBytes];
        var push = ConvPush(b, g, filters, groups, 0, 1);
        if (variant == ConvDepthwise)
        {
            DispatchKernel(kernel, GridGroups((long)g.N * g.C * g.H * g.W), 1, 1, [dy, weight, dx], push);
        }
        else
        {
            var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Input, in g, filters, groups);
            StoredConvolutionProduct(kernel, variant, rows, columns, batch, [dy, weight, dx], push);
        }

        return true;
    }

    // The kernel a pass over stored filters runs (ConvBlocked, ConvTile or ConvDepthwise; -1: none fits), from the float32
    // pass's measured or formula's choice at the shape: every choice gives the same bits (one order a pass), so the stored
    // filters' kernels exist at the device's width alone, and the composed path is the formula's implicit product.
    private int StoredConvolutionVariant(int pass, in ConvGeometry g, int filters, int groups, ConvActivation activation)
    {
        Span<int> buffer = stackalloc int[ConvCandidatesMost];
        var candidates = ConvCandidates(pass, in g, filters, groups, buffer, out var at);
        int variant = ConvChoice(pass, in g, filters, groups, activation, candidates, at, out _, out _) & 15;
        if (variant == ConvDepthwise)
        {
            return ConvDepthwise;
        }

        var (rows, columns, _) = ConvProduct(pass, in g, filters, groups);
        int tile = VulkanKernels.MatSide(Width), block = tile * VulkanKernels.MatPer;
        bool blocked = MatFits(block, rows, columns), tiled = MatFits(tile, rows, columns);
        if (blocked && (variant == ConvBlocked || variant != ConvTile && rows >= block / 2 && columns >= block / 2))
        {
            return ConvBlocked;
        }

        return tiled ? ConvTile : blocked ? ConvBlocked : -1;
    }

    // Dispatches a stored-filter implicit product at the device's width, as RunConvProduct.
    private void StoredConvolutionProduct(VulkanKernel kernel, int variant, int rows, int columns, int batch, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        int edge = VulkanKernels.MatSide(Width) * (variant == ConvBlocked ? VulkanKernels.MatPer : 1);
        DispatchKernel(kernel, (uint)((columns + edge - 1) / edge), (uint)((rows + edge - 1) / edge), (uint)Math.Clamp(batch, 1, Limits.MaxGroupsZ), storages, push);
    }

    // Measuring each pass, kept apart from the operations so their usual calls make no closure.
    private int MeasureConvolution(VulkanTuneKey key, int[] candidates, ConvPlaces at, ReadOnlySpan<Storage> storages, ConvGeometry g, int filters, int groups,
        int flags, ConvActivation activation) =>
        ConvMeasure(key, candidates, at, storages.ToArray(), 1UL << 3, (c, s) => RunConvolution(c, s, g, filters, groups, flags, activation));

    private int MeasureConvolutionInput(VulkanTuneKey key, int[] candidates, ConvPlaces at, ReadOnlySpan<Storage> storages, ConvGeometry g, int filters,
        int groups) =>
        ConvMeasure(key, candidates, at, storages.ToArray(), 1UL << 2, (c, s) => RunConvolutionInput(c, s, g, filters, groups));

    private int MeasureConvolutionWeight(VulkanTuneKey key, int[] candidates, ConvPlaces at, ReadOnlySpan<Storage> storages, ConvGeometry g, int filters,
        int groups) =>
        ConvMeasure(key, candidates, at, storages.ToArray(), 1UL << 2, (c, s) => RunConvolutionWeight(c, s, g, filters, groups));

    // Whether the kernels index every operand within an int (the storages' lengths are ints; the sums of positions too).
    private static bool ConvFits(in ConvGeometry g, int filters, int groups) =>
        groups > 0 && filters > 0 && g.C % groups == 0 && filters % groups == 0 && g.OH > 0 && g.OW > 0
        && (long)g.N * g.C * g.H * g.W <= int.MaxValue && (long)g.N * filters * g.OH * g.OW <= int.MaxValue && (long)g.N * g.OH * g.OW <= int.MaxValue / 2
        && (long)filters * (g.PatchSize / groups) * 64 <= int.MaxValue;

    // The rows, columns and batch entries of a pass's product.
    private static (int Rows, int Columns, int Batch) ConvProduct(int pass, in ConvGeometry g, int filters, int groups) => pass switch
    {
        ConvolutionShapes.Forward => (filters / groups, g.OH * g.OW, g.N * groups),
        ConvolutionShapes.Input => (g.C / groups, g.H * g.W, g.N * groups),
        _ => (filters / groups, g.PatchSize / groups, groups),
    };

    // The path of one pass for this shape among `candidates` (ConvCandidates): stored, forced, or the formula's (see the
    // file's comment). `measure` is set when the shape should be measured now (ConvMeasure, under `key`; the formula's
    // choice is returned then).
    private int ConvChoice(int pass, in ConvGeometry g, int filters, int groups, ConvActivation activation, ReadOnlySpan<int> candidates, ConvPlaces at,
        out VulkanTuneKey key, out bool measure)
    {
        key = default;
        measure = false;
        int fallback = candidates.Length > 0 ? candidates[Math.Max(at.Formula, 0)] : WithWidth(Width, ConvComposed);
        if (ConvolutionPath is int forced)
        {
            if (forced == ConvComposed)
            {
                return WithWidth(Width, ConvComposed);                     // runs anywhere (the composition goes in chunks)
            }

            if (at.Forced >= 0)
            {
                return candidates[at.Forced];                              // the forced path at the device's width
            }

            return fallback;
        }

        if (!ConvolutionShapes.Key(in g, filters, groups, out var shape))
        {
            return fallback;
        }

        key = new VulkanTuneKey(VulkanTuneOp.Convolution, ConvolutionShapes.Variant(pass, activation, groups), shape.A, shape.B, shape.C, shape.D, shape.E, shape.F);
        if (TryTuned(key, out int known) && candidates.Contains(known))      // the record's read: still one of the candidates
        {
            return known;
        }

        if (candidates.Length > 1 && TryLent(key, candidates, out int lent))
        {
            return lent;                                                   // the nearest measured class's choice
        }

        measure = CanTune && candidates.Length > 1;
        return fallback;
    }

    // Measures a pass's candidates on scratch copies of what it writes (bit i of `writes`: storage i); the formula's
    // choice where memory runs short.
    private int ConvMeasure(VulkanTuneKey key, int[] candidates, ConvPlaces at, Storage[] storages, ulong writes, Action<int, Storage[]> run)
    {
        int formula = candidates.Length > 0 ? candidates[Math.Max(at.Formula, 0)] : WithWidth(Width, ConvComposed), chosen = formula;
        var lengths = new int[storages.Length];
        for (int i = 0; i < storages.Length; i++)
        {
            lengths[i] = (writes & (1UL << i)) != 0 ? storages[i].Length : 0;
        }

        try
        {
            WithScratch(lengths, scratch =>
            {
                var bound = new Storage[storages.Length];
                for (int i = 0; i < storages.Length; i++)
                {
                    bound[i] = (writes & (1UL << i)) != 0 ? scratch[i] : storages[i];
                }

                // The composed path once before the timing, so the products it runs measure their own choices first.
                if (at.Composed >= 0)
                {
                    run(WithWidth(Width, ConvComposed), bound);
                }

                chosen = Tune(key, candidates, at.Formula, c => run(c, bound));
            });
        }
        catch (ResourceLimitExceededException)
        {
            return formula;
        }

        return chosen;
    }

    // Candidates of a pass at most: the composed path, the depthwise kernels, and the implicit product tiled and blocked
    // and the weight gradient's unfolded product tiled and blocked at each split count (ConvSplitCounts) and each candidate
    // width (at most three: CandidateWidths).
    private const int ConvCandidatesMost = 2 + 4 * 7 * 3;

    // The weight gradient's split counts tried (each at least 256 positions a split, ConvolutionShapes.SplitTried): every
    // power of two to 64, since a split takes an aligned power of two of the leaves (ConvSplitPlan) and the counts between
    // ConvolutionShapes.SplitChoices' are the ones whose last split is nearly full for some sizes (the same plan is
    // measured once: DistinctConvolutionWeight).
    private static ReadOnlySpan<int> ConvSplitCounts => [1, 2, 4, 8, 16, 32, 64];

    // The candidates of a pass, written to `into` (ConvCandidatesMost long): the composed path where its patches fit the
    // device (a binding, and the workspace share of the memory it reports free) and it adds in the pass's one order (the
    // forward pass and the input gradient; the weight gradient under reduced precision, or where nothing else runs), the
    // implicit product tiled and blocked at each candidate width where the workgroup counts take it (the weight gradient
    // at each split count whose partial sums fit a binding, and unfolded where the patches fit), the depthwise kernels
    // where every group reads one channel.
    private ReadOnlySpan<int> ConvCandidates(int pass, in ConvGeometry g, int filters, int groups, Span<int> into, out ConvPlaces at)
    {
        int count = 0, composedAt = -1, forcedAt = -1;
        Span<int> tileAt = [-1, -1, -1, -1];                                    // at the device's width: [preferred at the formula's splits, at one; the small tile so]
        long patches = (long)g.Positions * g.PatchSize;
        long free = AvailableMemory() ?? long.MaxValue;
        bool composed = patches <= int.MaxValue && BlockBytes((int)Math.Min(patches, int.MaxValue)) <= MaxStorageBytes
            && 4 * patches <= free * ComputeResources.WorkspaceShare;
        bool unfold = composed && pass == ConvolutionShapes.Weight;
        if (composed && pass != ConvolutionShapes.Weight)
        {
            composedAt = count;
            into[count++] = WithWidth(Width, ConvComposed);
            composed = false;
        }

        var (rows, columns, _) = ConvProduct(pass, in g, filters, groups);
        long positions = (long)g.N * g.OH * g.OW;
        int formulaEdge = VulkanKernels.MatPer * VulkanKernels.MatSide(Width);
        int preferred = rows >= formulaEdge / 2 && columns >= formulaEdge / 2 ? ConvBlocked : ConvTile;
        int formulaSplits = pass == ConvolutionShapes.Weight ? ConvolutionShapes.FormulaSplits(positions) : 1;
        long weights = (long)filters * (g.PatchSize / groups);
        ReadOnlySpan<int> splits = pass == ConvolutionShapes.Weight ? ConvSplitCounts : [1];
        ReadOnlySpan<int> variants = unfold ? [ConvTile, ConvBlocked, ConvUnfoldedTile, ConvUnfoldedBlocked] : [ConvTile, ConvBlocked];
        foreach (int width in CandidateWidths)
        {
            foreach (int variant in variants)
            {
                int edge = VulkanKernels.MatSide(width) * (ConvIsBlocked(variant) ? VulkanKernels.MatPer : 1);
                if (!MatFits(edge, rows, columns))
                {
                    continue;
                }

                foreach (int s in splits)
                {
                    if (!ConvolutionShapes.SplitTried(s, positions))
                    {
                        continue;
                    }

                    int choice = WithWidth(width, variant | System.Numerics.BitOperations.Log2((uint)s) << 4);
                    long parts = pass == ConvolutionShapes.Weight ? ConvSplitPlan(choice, positions).Splits : 1;
                    if (parts == 1 || parts * weights <= int.MaxValue && BlockBytes((int)(parts * weights)) <= MaxStorageBytes)
                    {
                        int slot = width != Width ? -1 : variant == preferred ? 0 : variant == ConvTile ? 2 : -1;
                        if (slot >= 0)
                        {
                            tileAt[slot] = s == formulaSplits && tileAt[slot] < 0 ? count : tileAt[slot];
                            tileAt[slot + 1] = s == 1 && tileAt[slot + 1] < 0 ? count : tileAt[slot + 1];
                        }

                        forcedAt = forcedAt < 0 && width == Width && ConvolutionPath == variant ? count : forcedAt;
                        into[count++] = choice;
                    }
                }
            }
        }

        int depthwiseAt = -1;
        if (ConvolutionShapes.Depthwise(in g, groups))
        {
            depthwiseAt = count;
            forcedAt = forcedAt < 0 && ConvolutionPath == ConvDepthwise ? count : forcedAt;
            into[count++] = WithWidth(Width, ConvDepthwise);
        }

        if (composed && count == 0)
        {
            composedAt = count;
            into[count++] = WithWidth(Width, ConvComposed);               // the only path that runs
        }

        // The formula's choice (see the file's comment): the depthwise kernels where offered; else at the device's width the
        // preferred tile at the formula's splits, at one split, the small tile so; else the composed path; else the first.
        int formula = depthwiseAt >= 0 ? depthwiseAt
            : tileAt[0] >= 0 ? tileAt[0] : tileAt[1] >= 0 ? tileAt[1] : tileAt[2] >= 0 ? tileAt[2] : tileAt[3] >= 0 ? tileAt[3]
            : composedAt >= 0 ? composedAt : 0;
        at = new ConvPlaces(formula, forcedAt, composedAt);
        return into[..count];
    }

    // The weight gradient's splits of its positions and the positions per split for an implicit product's choice, in the
    // weight gradient's one order (VulkanKernels.Convolution.cs): the positions in leaves of ConvLeaf, P the power of two at
    // or above their count; a split takes P / splits of them (an aligned subtree), at least one and at most what the
    // kernel's pairwise stack walks (2^ConvBlockedStackEntries or 2^ConvTileStackEntries leaves). The choice's splits (or
    // ConvolutionSplits) are kept within that: any choice gives the same sums, it decides only how the work is spread.
    // Splits wholly past the positions are not dispatched.
    private (int Splits, int Chunk) ConvSplitPlan(int choice, long positions)
    {
        const int Leaf = VulkanKernels.ConvLeaf;
        long tree = (long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)Math.Max(1, (positions + Leaf - 1) / Leaf));
        int entries = ConvIsBlocked(choice & 15) ? VulkanKernels.ConvBlockedStackEntries : VulkanKernels.ConvTileStackEntries;
        long fewest = Math.Max(1, tree >> entries);
        long wanted = ConvolutionSplits is int forced ? LargestPowerOfTwo(forced) : 1L << ((choice >> 4) & 7);
        wanted = Math.Clamp(wanted, fewest, tree);
        long chunk = tree / wanted * Leaf;
        long splits = Math.Max(1, (positions + chunk - 1) / chunk);
        return ((int)splits, (int)(splits == 1 ? Math.Max(Leaf, (positions + Leaf - 1) / Leaf * Leaf) : chunk));
    }

    // The weight gradient's candidates that ConvSplitPlan spreads differently, the formula's choice first: choices it
    // makes the same plan of would only be measured twice.
    private int[] DistinctConvolutionWeight(ReadOnlySpan<int> candidates, int fallback, long positions)
    {
        // Each (width, kind)'s splits kept last (the candidates come by width and kind, their splits ascending: ConvCandidates)
        // and the formula's, at the width's place (half, the device's, twice: 0 to 2) and the kind: a candidate the plan
        // spreads as one of those is measured already. The composed path and the depthwise kernels spread as one.
        var last = new int[3 * 16];
        var formulaSplits = new int[3 * 16];
        var kept = new List<int>(candidates.Length + 1);
        Keep(fallback, formula: true);
        foreach (int c in candidates)
        {
            Keep(c, formula: false);
        }

        return [.. kept];

        void Keep(int c, bool formula)
        {
            int kind = c & 15;
            int slot = Math.Clamp(System.Numerics.BitOperations.Log2((uint)WidthOf(c)) - System.Numerics.BitOperations.Log2((uint)Width) + 1, 0, 2) * 16 + kind;
            int splits = kind is ConvComposed or ConvDepthwise ? 1 : ConvSplitPlan(c, positions).Splits;
            if (last[slot] == splits || formulaSplits[slot] == splits)
            {
                return;
            }

            kept.Add(c);
            last[slot] = splits;
            formulaSplits[slot] = formula ? splits : formulaSplits[slot];
        }
    }

    // Positions among a pass's candidates (ConvCandidates), noted as each is placed: the formula's choice, the forced
    // path's at the device's width (ConvolutionPath; −1 none), the composed path's (−1 none).
    private readonly record struct ConvPlaces(int Formula, int Forced, int Composed);

    // The 76 bytes of push constants of every convolution kernel (chunk: the weight gradient's positions per split).
    private const int ConvPushBytes = 76;

    private static ReadOnlySpan<byte> ConvPush(Span<byte> bytes, in ConvGeometry g, int filters, int groups, int flags, int splits, int chunk = 0) =>
        new Push(bytes).I(g.N).I(g.C).I(g.H).I(g.W).I(g.KH).I(g.KW).I(g.SH).I(g.SW).I(g.PH).I(g.PW).I(g.OH).I(g.OW).I(g.DH).I(g.DW)
            .I(filters).I(groups).I(flags).I(splits).I(chunk).Bytes;

    // Dispatches an implicit product (`kernel` blocked, `tile` its tiled variant): blocks of the tile along x (columns)
    // and y (rows), the batch entries along z (the kernels loop over those past the device's count).
    private void RunConvProduct(VulkanKernelSpec kernel, VulkanKernelSpec tile, int choice, int rows, int columns, int batch, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        int width = WidthOf(choice), variant = choice & 15;
        int edge = VulkanKernels.MatSide(width) * (ConvIsBlocked(variant) ? VulkanKernels.MatPer : 1);
        RunAt(ConvIsBlocked(variant) ? kernel : tile, width, (uint)((columns + edge - 1) / edge), (uint)((rows + edge - 1) / edge),
            (uint)Math.Clamp(batch, 1, Limits.MaxGroupsZ), storages, push);
    }

    // storages: x, weight, bias (the weight when none), y.
    private void RunConvolution(int choice, ReadOnlySpan<Storage> s, ConvGeometry g, int filters, int groups, int flags, ConvActivation activation)
    {
        switch (choice & 15)
        {
            case ConvComposed:
                base.ConvolutionKernel(s[0], s[1], (flags & 1) != 0 ? s[2] : null, s[3], in g, filters, groups, activation);
                return;
            case ConvDepthwise:
            {
                Span<byte> b = stackalloc byte[ConvPushBytes];
                Grid(VulkanKernels.ConvDepthwiseKernel, (long)g.N * filters * g.OH * g.OW, s, ConvPush(b, g, filters, groups, flags, 1));
                return;
            }

            default:
            {
                Span<byte> b = stackalloc byte[ConvPushBytes];
                var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Forward, in g, filters, groups);
                RunConvProduct(VulkanKernels.ConvForwardKernel, VulkanKernels.ConvForwardTileKernel, choice, rows, columns, batch, s, ConvPush(b, g, filters, groups, flags, 1));
                return;
            }
        }
    }

    // storages: dy, weight, dx.
    private void RunConvolutionInput(int choice, ReadOnlySpan<Storage> s, ConvGeometry g, int filters, int groups)
    {
        Span<byte> b = stackalloc byte[ConvPushBytes];
        switch (choice & 15)
        {
            case ConvComposed:
                base.ConvolutionBackwardInputKernel(s[0], s[1], s[2], in g, filters, groups);
                return;
            case ConvDepthwise:
                Grid(VulkanKernels.ConvDepthwiseBackwardInputKernel, (long)g.N * g.C * g.H * g.W, s, ConvPush(b, g, filters, groups, 0, 1));
                return;
            default:
                var (rows, columns, batch) = ConvProduct(ConvolutionShapes.Input, in g, filters, groups);
                RunConvProduct(VulkanKernels.ConvBackwardInputKernel, VulkanKernels.ConvBackwardInputTileKernel, choice, rows, columns, batch, s, ConvPush(b, g, filters, groups, 0, 1));
                return;
        }
    }

    // storages: x, dy, dweight. Several splits (ConvSplitPlan) write their partial sums to a temporary [splits, filters,
    // patch] that conv_split_reduce adds to dweight in the splits' pairwise tree. Unfolded, the product reads im2col's
    // patches of x (a temporary [positions, patch]) instead of gathering them.
    private void RunConvolutionWeight(int choice, ReadOnlySpan<Storage> s, ConvGeometry g, int filters, int groups)
    {
        Span<byte> b = stackalloc byte[ConvPushBytes];
        switch (choice & 15)
        {
            case ConvComposed:
                base.ConvolutionBackwardWeightKernel(s[0], s[1], s[2], in g, filters, groups);
                return;
            case ConvDepthwise:
                Run(VulkanKernels.ConvDepthwiseBackwardWeightKernel, RowGroups((long)filters * g.KH * g.KW), 1, 1, s, ConvPush(b, g, filters, groups, 0, 1));
                return;
        }

        var (splits, chunk) = ConvSplitPlan(choice, (long)g.N * g.OH * g.OW);
        var (rows, columns, _) = ConvProduct(ConvolutionShapes.Weight, in g, filters, groups);
        int count = filters * (g.PatchSize / groups);
        bool unfolded = (choice & 15) is ConvUnfoldedTile or ConvUnfoldedBlocked;
        var (kernel, tile) = unfolded ? (VulkanKernels.ConvUnfoldedWeightKernel, VulkanKernels.ConvUnfoldedWeightTileKernel)
            : (VulkanKernels.ConvBackwardWeightKernel, VulkanKernels.ConvBackwardWeightTileKernel);
        Storage? cols = null, part = null;
        try
        {
            var input = s[0];
            if (unfolded)
            {
                cols = Allocate(g.Positions * g.PatchSize, zeroed: false);
                Im2Col(s[0], cols, in g);
                input = cols;
            }

            if (splits == 1)
            {
                RunConvProduct(kernel, tile, choice, rows, columns, groups, [input, s[1], s[2], s[2]], ConvPush(b, g, filters, groups, 0, 1, chunk));
                return;
            }

            part = Allocate(splits * count, zeroed: false);
            RunConvProduct(kernel, tile, choice, rows, columns, groups * splits, [input, s[1], s[2], part], ConvPush(b, g, filters, groups, 0, splits, chunk));
            Span<byte> r = stackalloc byte[8];
            Grid(VulkanKernels.ConvSplitReduceKernel, count, [part, s[2]], new Push(r).I(count).I(splits).Bytes);
        }
        finally
        {
            part?.Release();                                                   // reused in queue order
            cols?.Release();
        }
    }

    // ------------------------------------------------------------------ average pooling

    public override void AvgPoolKernel(Storage x, Storage y, in ConvGeometry g, bool countIncludePad, int padBottom, int padRight)
    {
        if ((long)g.N * g.C * g.H * g.W > int.MaxValue || !Fit(x, y))
        {
            base.AvgPoolKernel(x, y, in g, countIncludePad, padBottom, padRight);
            return;
        }

        Span<byte> b = stackalloc byte[68];
        Grid(VulkanKernels.AvgPoolKernel, (long)g.N * g.C * g.OH * g.OW, [x, y], PushPool(b, g, countIncludePad, padBottom, padRight));
    }

    public override void AvgPoolBackwardKernel(Storage dy, Storage dx, in ConvGeometry g, bool countIncludePad, int padBottom, int padRight)
    {
        if ((long)g.N * g.C * g.H * g.W > int.MaxValue || !Fit(dy, dx))
        {
            base.AvgPoolBackwardKernel(dy, dx, in g, countIncludePad, padBottom, padRight);
            return;
        }

        Span<byte> b = stackalloc byte[68];
        Grid(VulkanKernels.AvgPoolBackwardKernel, (long)g.N * g.C * g.H * g.W, [dy, dx], PushPool(b, g, countIncludePad, padBottom, padRight));
    }

    private static ReadOnlySpan<byte> PushPool(Span<byte> bytes, in ConvGeometry g, bool countIncludePad, int padBottom, int padRight) =>
        new Push(bytes).I(g.N).I(g.C).I(g.H).I(g.W).I(g.KH).I(g.KW).I(g.SH).I(g.SW).I(g.PH).I(g.PW).I(g.OH).I(g.OW).I(1).I(1).B(countIncludePad)
            .I(padBottom).I(padRight).Bytes;

    // ------------------------------------------------------------------ resampling

    public override void ResizeNormalizeKernel(Storage x, Storage coefficients, Storage values, Storage y, int planes, int channels, int height, int width,
        int outHeight, int outWidth, int xTaps, int yTaps, bool bytes)
    {
        if ((long)planes * height * width > int.MaxValue || (long)planes * outHeight * outWidth > int.MaxValue || !Fit(x, coefficients, values, y))
        {
            base.ResizeNormalizeKernel(x, coefficients, values, y, planes, channels, height, width, outHeight, outWidth, xTaps, yTaps, bytes);
            return;
        }

        Span<byte> b = stackalloc byte[36];
        Grid(VulkanKernels.ResizeNormalizeKernel, (long)planes * outHeight * outWidth, [x, coefficients, values, y],
            new Push(b).I(planes).I(Math.Max(channels, 1)).I(height).I(width).I(outHeight).I(outWidth).I(xTaps).I(yTaps).B(bytes).Bytes);
    }

    // ------------------------------------------------------------------ interpolation and adaptive pooling

    public override void Interpolate2dKernel(Storage x, Storage y, int planes, int height, int width, int outHeight, int outWidth, InterpolationMode mode,
        bool alignCorners, float scaleHeight, float scaleWidth)
    {
        if ((long)planes * outHeight * outWidth > int.MaxValue || (long)planes * height * width > int.MaxValue || !Fit(x, y))
        {
            base.Interpolate2dKernel(x, y, planes, height, width, outHeight, outWidth, mode, alignCorners, scaleHeight, scaleWidth);
            return;
        }

        Span<byte> b = stackalloc byte[36];
        Grid(VulkanKernels.InterpolateKernel, (long)planes * outHeight * outWidth, [x, y], PushInterpolation(b, planes, height, width, outHeight, outWidth, mode, alignCorners, scaleHeight, scaleWidth));
    }

    public override void Interpolate2dBackwardKernel(Storage dy, Storage dx, int planes, int height, int width, int outHeight, int outWidth, InterpolationMode mode,
        bool alignCorners, float scaleHeight, float scaleWidth)
    {
        if ((long)planes * outHeight * outWidth > int.MaxValue || (long)planes * height * width > int.MaxValue || !Fit(dy, dx))
        {
            base.Interpolate2dBackwardKernel(dy, dx, planes, height, width, outHeight, outWidth, mode, alignCorners, scaleHeight, scaleWidth);
            return;
        }

        Span<byte> b = stackalloc byte[36];
        Grid(VulkanKernels.InterpolateBackwardKernel, (long)planes * height * width, [dy, dx],
            PushInterpolation(b, planes, height, width, outHeight, outWidth, mode, alignCorners, scaleHeight, scaleWidth));
    }

    private static ReadOnlySpan<byte> PushInterpolation(Span<byte> bytes, int planes, int height, int width, int outHeight, int outWidth, InterpolationMode mode,
        bool alignCorners, float scaleHeight, float scaleWidth) =>
        new Push(bytes).I(planes).I(height).I(width).I(outHeight).I(outWidth).I(mode == InterpolationMode.Nearest ? 0 : 1).B(alignCorners).F(scaleHeight).F(scaleWidth).Bytes;

    // Whether the adaptive windows' index arithmetic ((o + 1) · size and (i + 1) · outSize) and the element counts stay
    // within an int.
    private static bool AdaptiveFits(int planes, int height, int width, int outHeight, int outWidth) =>
        (long)planes * height * width <= int.MaxValue && (long)planes * outHeight * outWidth <= int.MaxValue
        && (long)(outHeight + 1) * (height + 1) <= int.MaxValue && (long)(outWidth + 1) * (width + 1) <= int.MaxValue;

    public override void AdaptiveAvgPoolKernel(Storage x, Storage y, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(planes, height, width, outHeight, outWidth) || !Fit(x, y))
        {
            base.AdaptiveAvgPoolKernel(x, y, planes, height, width, outHeight, outWidth);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.AdaptiveAvgPoolKernel, (long)planes * outHeight * outWidth, [x, y], new Push(b).I(planes).I(height).I(width).I(outHeight).I(outWidth).Bytes);
    }

    public override void AdaptiveAvgPoolBackwardKernel(Storage dy, Storage dx, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(planes, height, width, outHeight, outWidth) || !Fit(dy, dx))
        {
            base.AdaptiveAvgPoolBackwardKernel(dy, dx, planes, height, width, outHeight, outWidth);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.AdaptiveAvgPoolBackwardKernel, (long)planes * height * width, [dy, dx], new Push(b).I(planes).I(height).I(width).I(outHeight).I(outWidth).Bytes);
    }

    public override void AdaptiveMaxPoolKernel(Storage x, Storage y, Storage argmax, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(planes, height, width, outHeight, outWidth) || !Fit(x, y, argmax))
        {
            base.AdaptiveMaxPoolKernel(x, y, argmax, planes, height, width, outHeight, outWidth);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.AdaptiveMaxPoolKernel, (long)planes * outHeight * outWidth, [x, y, argmax], new Push(b).I(planes).I(height).I(width).I(outHeight).I(outWidth).Bytes);
    }

    public override void AdaptiveMaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, int planes, int height, int width, int outHeight, int outWidth)
    {
        if (!AdaptiveFits(planes, height, width, outHeight, outWidth) || !Fit(dy, argmax, dx))
        {
            base.AdaptiveMaxPoolBackwardKernel(dy, argmax, dx, planes, height, width, outHeight, outWidth);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.AdaptiveMaxPoolBackwardKernel, (long)planes * height * width, [dy, argmax, dx], new Push(b).I(planes).I(height).I(width).I(outHeight).I(outWidth).Bytes);
    }
}
