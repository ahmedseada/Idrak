// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// A prompt's gate/up pair (StoredMatMulGatedPair past 8 rows) by the fused tile of its products' narrow lane
// (PtxKernels.DescribedNarrow's gated form: its own module a tile, variant and activation, loaded the first time it is asked
// for): hidden [m, n] = act(x · Gᵀ) · (x · Uᵀ) in one launch, x rounded to int8 once and staged once a block for both
// weights, neither product written to memory. Its candidates: the composition (0: what the library runs where the fused
// pass declines, the pair as a prompt's group, PromptMany, then GatedActivation) and the fused tile (PairFused). The tile
// is offered only where the products' own measured lane at the shape (the gate's and the up's: one key) is settled on a
// narrow lane whose tile has a pair form (PtxKernels.NarrowPairs), unsplit and not stream-k: the tile's sums are then that
// lane's own, the same instructions in k's order, and its epilogue gated_act_f32's instructions on them, so its hidden is
// the composition's bit for bit. It launches as the products' lane does (after the kernel before it has ended or as its
// dependent: their 6001 choice) in their lane's split (its carveout), both read as settled, no turn used.
// Which runs is measured once a shape (PairKey: the products' lane in the key, so a lane measured again keys a pair of its
// own; the lane without its launch bit, which changes no bit and not which of the two is faster: a tie on the products'
// launch, whichever way it stands or is being re-timed, keeps the pair's key, so a later process that re-opens that tie
// measures nothing for the pair inside its passes), cold, a prompt's tie re-timed in the real pass (Tune's inPass: over whole prompt passes where a text generator
// marks them, else by its uses' segments). The composition is timed as the step runs it: its products over x's digits as
// the norm before writes them (rounded once outside the timing), where the device writes digits for their lane; the
// fused tile rounds x itself, as it does in the step (the norm writes no digits while the pair may fuse: FeedForward's
// InputReaders). The down projection's rounding of hidden (its own after the fused tile, the gated activation's writer's
// after the composition) is outside both, as at few rows. StoredEpilogueFused answers from the same key without a turn
// (SettledChoice): null while it is unmeasured or a tie on it is undecided by segments, so the pair kernel takes the turn
// in the real step and runs that turn's arm; a tie re-timed over whole passes answers the lane of the pass.
// IDRAK_CUDA_HIDE's tile.gated (CudaFeatures.GatedTile) leaves the tile out: the composition alone, as before.
internal sealed unsafe partial class CudaBackend
{
    // The prompt pair's candidates: the composition (0) and the fused tile.
    private const int PairFused = 1;

    private static readonly int[] PairCandidates = [0, PairFused];

    // The fused tile the pair is offered at a shape: the products' lane (its launch bit included), its tile shape and
    // variant, and its split (NoCarveout where none is settled).
    private readonly record struct PairOffer(int Lane, int Shape, int Variant, int Carveout);

    // Whether the fused tile is offered at all (IDRAK_CUDA_HIDE's tile.gated hides it).
    private bool TilesGated => (_limits.Features & CudaFeatures.GatedTile) != 0;

    // The fused tile a prompt's pair of two weights of `description` (n rows of k values each) over m rows is offered, or
    // null: the products' measured lane at the shape, read without measuring and without a turn (as SettledLane reads it:
    // the 6000 key), where it is settled on a narrow lane of a pair form, unsplit, not stream-k, and the lane's kernels
    // load; its launch (the 6001 key: where a tie on it is re-timed by its uses' segments, which the pair does not take, the
    // lane it stands for) and split (the lane's carveout key) where those are settled. A type whose candidates hold the float4 lanes is not offered
    // (their count, which keys the choice, follows each weight's scales).
    private PairOffer? PromptPairOffer(TypeDescription description, int activation, int m, int n, int k)
    {
        if (!TilesGated || activation is < 0 or > 3 || m <= PtxKernels.TypedGemvRows[^1] || n <= 0 || k <= 0 || DescribedOf(description) is not { } plan)
        {
            return null;
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        if (count == 0 || WithoutFloat4(candidates, count) != count)
        {
            return null;
        }

        var key = new TuneKey(TuneOp.ProductRoute, RouteVariant, TuneSizes.Class(m), n, k, count, 0, plan.Owner!.KeyNumber);
        int lane = candidates[0];
        if (PinnedRouteForTests is int pinned && pinned < count)
        {
            lane = candidates[pinned];                                     // (tests: the lane RoutedLane takes pinned)
        }
        else if (count > 1 && !SettledChoice(key, candidates[..count], candidates[0], out lane))
        {
            return null;                                                   // the products' lane not settled: the composition
        }

        if (!PairsLane(lane))
        {
            return null;
        }

        var narrow = NarrowOf(lane);
        if (!DescribedNarrowTakes(plan, description, m, k, narrow.Shape, narrow.Variant))
        {
            return null;
        }

        // Its launch and split as the products' are settled (neither changes a bit: unsettled, as its dependent and in the
        // split the kernel is loaded with); a launch tie re-timed by its uses' segments as it stands, so the pair launches in
        // the split its products' measurement left.
        if (DependentLaunches)
        {
            var independent = new TuneKey(TuneOp.ProductRoute, 6001, TuneSizes.Class(m), n, k, lane, 0, plan.Owner!.KeyNumber);
            Span<int> ways = [lane, lane | IndependentLane];
            lane = SettledChoice(independent, ways, lane, out int way, standing: true) ? way : lane;
        }

        var carveouts = CarveoutCandidates(plan);
        int carveout = SettledChoice(LaneCarveoutKey(key, lane), carveouts, carveouts[0], out int settled) ? settled : NoCarveout;
        return new PairOffer(lane, narrow.Shape, narrow.Variant, carveout);
    }

    // Whether a product's lane has the fused gate/up tile: a narrow lane, unsplit, not stream-k, whose tile shape has the
    // pair form (PtxKernels.NarrowPairs).
    private static bool PairsLane(int lane)
    {
        if (!IsNarrowLane(lane))
        {
            return false;
        }

        var (shape, variant, splits) = NarrowOf(lane);
        return splits == 1 && (variant & PtxKernels.NarrowStreamed) == 0 && PtxKernels.NarrowPairs(shape);
    }

    // The prompt pair's key: its rows' class, the shape, the activation, the products' lane without its launch bit (the
    // same key however a tie on the launch stands) and the description's number.
    internal static TuneKey PairKey(TypeDescription description, int activation, int m, int n, int k, int lane) =>
        new(TuneOp.ProductRoute, PairVariant, TuneSizes.Class(m), n, k, activation, lane & ~IndependentLane, CudaTypePlan.Of(description).KeyNumber);

    // The prompt pair's key variant (the few rows' pair keys 4000).
    private const int PairVariant = 4100;

    // StoredEpilogueFused's answer past 8 rows (the pair: kind 0): whether the measured lane is the fused tile; false where
    // the tile is not offered (or nothing can be measured and nothing is known), null while the key is unmeasured or a tie
    // on it is undecided by segments (the pair kernel takes the turn).
    private bool? PromptEpilogueFused(int activation, TypeDescription description, int m, int n, int k)
    {
        if (PromptPairOffer(description, activation, m, n, k) is not { } offer)
        {
            return false;
        }

        return SettledChoice(PairKey(description, activation, m, n, k, offer.Lane), PairCandidates, 0, out int lane) ? lane != 0 : CanMeasure ? null : false;
    }

    // The pair past 8 rows (StoredMatMulGatedPairKernel's): the measured lane, the composition or the fused tile; false
    // where the tile is not offered (the caller composes).
    private bool PromptGatedPair(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Storage hidden,
        TypeDescription description)
    {
        int n = products[0].Columns;
        if (x.Length < (long)m * k || hidden.Length < (long)m * n || PromptPairOffer(description, activation, m, n, k) is not { } offer)
        {
            return false;
        }

        var key = PairKey(description, activation, m, n, k, offer.Lane);
        if (!TryTuned(key, PairCandidates, 0, out int lane))
        {
            using var from = MeasuredFrom();                               // the pair's neighbour, before anything is measured
            lane = MeasurePromptPair(key, offer, activation, x, m, k, products.ToArray(), hidden);
        }

        if (FirstSaid(products[0].Values, 2, m, key, out int[]? open))
        {
            string name = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"{(lane == PairFused ? $"the fused tile of the products' lane ({NarrowName(offer.Lane)})" : "the products, then the pass of its own")} (of 2 lanes)");
            SayStored(description, m, n, k, open is null ? name : OpenSaid(name, open), "gate/up pair, act(gate) · up");
        }

        return RunPromptPair(lane, offer, activation, x, m, k, products, hidden)
               || lane != 0 && RunPromptPair(0, offer, activation, x, m, k, products, hidden);
    }

    // The pair's lane measured at `key` (Tune's, cold, its tie re-timed in the pass): the composition over x's digits as the
    // step's norm writes them for its lane (rounded once here, outside the timing; none where the device writes none), the
    // fused tile rounding x itself; apart from the pair so that its calls make no closure.
    private int MeasurePromptPair(TuneKey key, PairOffer offer, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden)
    {
        var plan = DescribedOf(products[0].Values.Description)!;
        Written? pre = null;
        if (Writes && LaneLayout(offer.Lane, plan, k) is { } layout && WriterTakes(layout) && DescribedRow(plan, products[0].Values.Description!, k, out _, out int align)
            && Described(plan, align, true) is { Quant: not null } functions)
        {
            var (q, s, sums) = DescribedQuantize(plan, functions.Quant, x, m, k, layout.Kp, layout.Sums);
            pre = new Written(layout, m, q, s, sums);
        }

        var spacer = Spacer(x, m, k);
        return Tune(key, PairCandidates, 0, c => RunPromptPair(c, offer, activation, x, m, k, products, hidden, c == 0 ? pre : null), cold: true, before: spacer, inPass: true);
    }

    // Lane `lane` of the pair (0 the composition: the pair as a prompt's group, then GatedActivation; PairFused the fused
    // tile), launched; false where it does not run here. `written`: x's digits for the composition's products.
    private bool RunPromptPair(int lane, PairOffer offer, int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden, Written? written = null)
    {
        int n = products[0].Columns;
        if (lane == 0)
        {
            if (!PromptMany(x, m, k, products, written))
            {
                return false;
            }

            GatedActivation(products[0].Output, products[1].Output, hidden, m * n, activation);
            return true;
        }

        return RunNarrowGated(offer, activation, x, products[0].Values, products[1].Values, hidden, m, n, k);
    }

    // The fused tile of `offer` over gate and up (n rows of k values each) into hidden [m, n]: x rounded to int8 (DescribedQuantize,
    // as the products' lane rounds it), then one launch of RowsW / 2 outputs by RowsX rows of x a block, unsplit, as the
    // lane launches (its independent bit) in its split.
    private bool RunNarrowGated(PairOffer offer, int activation, Storage x, Storage gate, Storage up, Storage hidden, int m, int n, int k)
    {
        var description = gate.Description!;
        if (DescribedOf(description) is not { } plan || !DescribedRow(plan, description, k, out int rowBytes, out int align) || Described(plan, align, true) is not { Quant: not null } functions
            || NarrowGatedOf(plan, align, functions, offer.Shape, offer.Variant, activation) is not { } kernel)
        {
            return false;
        }

        var tile = PtxKernels.NarrowTiles[offer.Shape];
        int outputs = tile.RowsW / 2;
        long blocksX = (n + outputs - 1) / outputs, blocksY = (m + tile.RowsX - 1) / tile.RowsX;
        if (blocksY > _limits.MaxGridY || blocksX > int.MaxValue)
        {
            return false;
        }

        var carve = new LaneCarve(offer.Carveout);
        bool mins = plan.Factors.Any(f => f.Min);
        int kp = DescribedPadded(plan, k), spans = kp / PtxKernels.DescribedMmaSpan(plan);
        var (q, s, sums) = DescribedQuantize(plan, functions.Quant, x, m, k, kp, mins, carve);
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.DescribedNarrowShared(plan, align, offer.Shape), Independent: (offer.Lane & IndependentLane) != 0, Carve: carve);
        Launch(settings, kernel, (uint)blocksX, (uint)blocksY, 1, (uint)tile.Threads, 1,
            q, s, P(gate), P(hidden), sums, 0UL, 0UL, P(up), U(m), U(n), U(k), U(kp), U(rowBytes), U(spans));
        return true;
    }

    // The fused tile of tile shape `shape`, variant `variant` and `activation` for a plan's rows of `align` (DescribedFunctions'
    // NarrowGated), its module written, loaded and resolved the first time; null where it does not load (KernelFailures says why).
    private CudaFunction? NarrowGatedOf(DescribedPlan plan, int align, DescribedFunctions functions, int shape, int variant, int activation)
    {
        int slot = (shape * PtxKernels.NarrowVariants + variant) * 4 + activation;
        if (Volatile.Read(ref functions.NarrowGatedTried[slot]))
        {
            return functions.NarrowGated[slot];
        }

        lock (_typedLock)
        {
            if (functions.NarrowGatedTried[slot])
            {
                return functions.NarrowGated[slot];
            }

            string name = PtxKernels.DescribedNarrowGatedName(plan, align, shape, variant, activation);
            CudaFunction? loaded = null;
            var (made, text) = Ptx(header => PtxKernels.DescribedNarrowGatedModule(header, plan, align, shape, variant, activation, _limits.SharedPerBlockOptin, _limits.Features),
                module => module.Source);
            if (made.Kernels is [var kernel])
            {
                string? reason = BelowTarget(text.Target);
                if (reason is null && LoadModuleText(name, text, out reason) is { } module)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        loaded = module.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, Carveout(plan));
                    }
                    catch (CudaException e)
                    {
                        reason = e.Message;
                    }
                }

                if (loaded is null)
                {
                    KeepFailure($"{name}: {reason}");
                }
            }

            functions.NarrowGated[slot] = loaded;
            Volatile.Write(ref functions.NarrowGatedTried[slot], true);
            return loaded;
        }
    }

    /// <summary>
    /// Tests (on a device): the fused tile a prompt's gate/up pair over weights of <paramref name="description"/> would be
    /// offered at the shape (the products' settled narrow lane, its launch bit included), or null where none is.
    /// </summary>
    internal int? PromptPairLaneForTests(TypeDescription description, int activation, int m, int n, int k) =>
        PromptPairOffer(description, activation, m, n, k)?.Lane;

    /// <summary>
    /// Tests (on a device): the fused tile of the products' narrow lane <paramref name="lane"/> (a lane of a pair form:
    /// <see cref="PtxKernels.NarrowPairs"/>, unsplit, not stream-k) over the pair's gate and up into
    /// <paramref name="hidden"/>, run directly (not measured against the composition); false where it does not run here.
    /// </summary>
    internal bool PromptPairFusedForTests(int lane, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden)
    {
        ArgumentNullException.ThrowIfNull(products);
        if (!PairsLane(lane) || products.Length != 2)
        {
            return false;
        }

        var narrow = NarrowOf(lane);
        return RunNarrowGated(new PairOffer(lane, narrow.Shape, narrow.Variant, NoCarveout), activation, x, products[0].Values, products[1].Values, hidden, m, products[0].Columns, k);
    }

    /// <summary>Tests: the prompt pair's measured lane at the shape (0 the composition, 1 the fused tile), or null where none is settled.</summary>
    internal int? PromptPairChoiceForTests(TypeDescription description, int activation, int m, int n, int k) =>
        PromptPairOffer(description, activation, m, n, k) is { } offer && SettledChoice(PairKey(description, activation, m, n, k, offer.Lane), PairCandidates, 0, out int lane)
            ? lane : null;

    /// <summary>Tests: the narrow lanes of a prompt's product at the shape (StoredRouted's candidates) whose tile has the fused gate/up form: unsplit, not stream-k.</summary>
    internal int[] PairLanesForTests(TypeDescription description, int m, int k)
    {
        if (DescribedOf(description) is not { } plan)
        {
            return [];
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        var lanes = new List<int>();
        foreach (int lane in candidates[..count])
        {
            if (PairsLane(lane))
            {
                lanes.Add(lane);
            }
        }

        return [.. lanes];
    }

    /// <summary>Tests: the stream-k narrow lanes among a prompt's product's candidates at the shape (StoredRouted's), each with its k-split sibling's lane (way 0).</summary>
    internal (int Streamed, int Unsplit)[] StreamLanesForTests(TypeDescription description, int m, int k)
    {
        if (DescribedOf(description) is not { } plan)
        {
            return [];
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        var lanes = new List<(int, int)>();
        foreach (int lane in candidates[..count])
        {
            if (IsNarrowLane(lane) && (lane & IndependentLane) == 0 && (NarrowOf(lane).Variant & PtxKernels.NarrowStreamed) != 0)
            {
                lanes.Add((lane, lane - NarrowStreamWay));
            }
        }

        return [.. lanes];
    }

    /// <summary>Tests: the position of <paramref name="lane"/> among a prompt's product's candidates at the shape (for <see cref="PinnedRouteForTests"/>), or −1.</summary>
    internal int RoutePositionForTests(TypeDescription description, int m, int k, int lane)
    {
        if (DescribedOf(description) is not { } plan)
        {
            return -1;
        }

        Span<int> candidates = stackalloc int[RoutedLanes];
        int count = AddDescribed(plan, description, m, k, candidates);
        return candidates[..count].IndexOf(lane);
    }
}
