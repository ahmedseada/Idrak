// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The grouped few-row products of stored weights (StoredMatMulManyKernel): 2 or 3 weights of one description sharing x
// (queries, keys and values; gate and up) in one launch of the described lane's rows product, its _many variant (the
// column over all the weights' rows remapped to its own product's at the start, then the same body), so each output is
// exactly as its own launch computes it; and the fused epilogues of the described lane (the gate/up pair's activation, a
// product's residual and norm), each a candidate measured against the composition.
internal sealed unsafe partial class CudaBackend
{
    public override bool StoredMatMulManyKernel(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products) =>
        m <= PtxKernels.TypedGemvRows[^1] ? FewMany(x, m, k, products) : PromptMany(x, m, k, products);

    // A prompt's group (more than a few rows): each product by its own measured lane (RoutedLane, as its own launch takes
    // it), x rounded to int8 once where every product takes the integer lane over narrow codes (the products of one type
    // round x alike: the codes, scales and sums each product's own launch would make), or to its E2M1 digits once where
    // every one takes the float4 lane (CudaBackend.Float4.cs), then each lane's launch on that rounding: two of q/k/v's
    // three roundings and one of gate/up's two not launched. Where the lanes do not share a rounding, each product by the
    // lane asked for it here, as its own launch runs it (StoredRouted): a lane is asked once a product, so a tie re-timed in
    // the pass (PassRetimes) takes one use a product, the lane its turn gave running there. Asked again by the caller
    // after the first product's launches (IDRAK_CUDA_HIDE's group.each: the group refused), each later product took a
    // second turn at a point of its own: the first turn's segment held another product's launches alone, and a lane that
    // broke the group was timed by a fraction of the work it set off (VK3L: MXFP4's keys and values kept a narrow lane
    // whose prompt ran clearly slower than the float4 lanes it was compared with). False where the products are not all
    // of one description (refused before any lane is asked: the caller runs each on its own).
    // `written`: x's digits a writer wrote for the group (StoredMatMulOnDigits), read instead of that one rounding where
    // they are in the lanes' layout (a group whose lanes share none rounds nothing once: each product by its own lane).
    // `carve`: the enclosing lane's split (a group's: LaneCarve), the rounding's; each product's lane takes its own.
    private bool PromptMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Written? written = null,
        LaneCarve carve = default)
    {
        if (products.Length is < 2 or > 3 || products[0].Values.Description is not { } description || DescribedOf(description) is not { } plan
            || !DescribedRow(plan, description, k, out _, out int align) || Described(plan, align, true) is not { } functions || functions.Quant == 0)
        {
            return false;
        }

        // One rounding and one plan for the group: every product of the first's description (a group of mixed types, as a
        // model's values stored wider than its queries, is refused: the caller runs each on its own).
        for (int i = 1; i < products.Length; i++)
        {
            if (!Equals(products[i].Values.Description, description))
            {
                return false;
            }
        }

        Span<int> lanes = stackalloc int[3], carveouts = stackalloc int[3];
        bool float4 = false, shared = true;
        for (int i = 0; i < products.Length; i++)
        {
            // Every lane the integer lane over narrow codes, or every one the float4 lane (x rounded once to its E2M1 digits).
            if (RoutedLane(x, products[i].Values, products[i].Output, m, products[i].Columns, k, out carveouts[i]) is not { } lane)
            {
                return false;                                              // none takes it: the caller runs each on its own
            }

            shared &= i == 0 ? IsNarrowLane(lane) || IsFloat4Lane(lane) : float4 ? IsFloat4Lane(lane) : IsNarrowLane(lane);
            float4 |= i == 0 && IsFloat4Lane(lane);
            lanes[i] = lane;
            if (!shared && _limits.GroupRefusesMixed)
            {
                return false;
            }
        }

        var float4Functions = shared && float4 ? Float4Module(plan) : null;
        if (!shared || float4 && float4Functions is null)
        {
            if (_limits.GroupRefusesMixed)
            {
                return false;
            }

            for (int i = 0; i < products.Length; i++)
            {
                // Each lane's own split at its shape.
                if (!RunRouted(lanes[i], plan, x, products[i].Values, products[i].Output, m, products[i].Columns, k, sized: true, carve: carve.With(carveouts[i])))
                {
                    throw new InvalidOperationException($"The lane {lanes[i]} measured for {m}x{k}->{products[i].Columns} did not take it.");
                }
            }

            return true;
        }

        if (float4)
        {
            if (float4Functions is null)
            {
                return false;
            }

            var digits = WrittenFor(written, lanes[0], plan, m, k) ?? Float4Quantize(plan, float4Functions, x, m, k, carve);
            for (int i = 0; i < products.Length; i++)
            {
                if (!RunFloat4(lanes[i], plan, x, products[i].Values, products[i].Output, m, products[i].Columns, k, digits, carve.With(carveouts[i])))
                {
                    throw new InvalidOperationException($"The float4 lane {lanes[i]} measured for {m}x{k}->{products[i].Columns} did not take it.");
                }
            }

            return true;
        }

        var rounded = WrittenFor(written, lanes[0], plan, m, k)
            ?? DescribedQuantize(plan, functions.Quant, x, m, k, DescribedPadded(plan, k), plan.Factors.Any(f => f.Min), carve);
        for (int i = 0; i < products.Length; i++)
        {
            if (!RunNarrowLane(lanes[i], plan, x, products[i].Values, products[i].Output, m, products[i].Columns, k, rounded, carve.With(carveouts[i])))
            {
                throw new InvalidOperationException($"The narrow lane {lanes[i]} measured for {m}x{k}->{products[i].Columns} did not take it.");
            }
        }

        return true;
    }

    // A few rows' group: of the group's one launches (the described rows product's by each warp split: DescribedFusedLane +
    // split; each output as its own launch by that lane computes it) and the split launches (each product by its own
    // measured lane: 0), the fastest measured once a shape on the real operands as the products are (ProductReplay; the
    // reference is the grouped launch of the first product's own lane, where it has one).
    // Timed as the step runs the group: where the step's writer rounds x for its split launches (WriterRounding), x rounded
    // once outside the candidates, the writer's work not theirs; else each rounds x itself (a group once for all its
    // products). `written`: x's digits a writer wrote for the group (StoredMatMulOnDigits), read by the chosen lanes in
    // their layout. `carve`: the enclosing lane's (a fused pass's composition: LaneCarve), its list kept under the group's
    // own split.
    private bool FewMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Written? written = null,
        LaneCarve carve = default)
    {
        if (products.Length == 0 || products[0].Values.Description is not { } description)
        {
            return false;
        }

        Span<int> candidates = stackalloc int[GroupLanes];
        int count = GroupCandidates(products, m, k, candidates);
        var key = GroupKey(description, m, k, products);
        using var from = TunedKnown(key) ? default : MeasuredFrom();      // the group's neighbour, before its reference is measured
        int referenceAt = GroupReference(x, m, k, products, count), reference = candidates[referenceAt];
        if (!TryTuned(key, candidates[..count], reference, out int lane))
        {
            var array = products.ToArray();                                // measured once a shape
            var spacer = Spacer(x, m, k);
            var list = candidates[..count].ToArray();
            SettleLanes(x, m, k, products);
            var pre = written ?? WriterRounding(x, m, k, products);
            lane = Tune(key, list, referenceAt, c => GroupLane(c, x, m, k, array, sized: true, pre), cold: true, before: spacer,
                replay: ProductReplay(Weights(array), (c, w) => GroupLane(c, x, m, k, WithWeights(array, w), sized: true, pre), spacer));
        }

        if (FirstSaid(products[0].Values, 1, m, key, out int[]? open))
        {
            string name = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{lane switch
            {
                0 => "each product by its own lane",
                >= DescribedFusedDirectLane => $"described lane's one launch reading the weights where they lie ({1 << (lane - DescribedFusedDirectLane)} warps a group of 8 rows)",
                _ => $"described lane's one launch ({1 << (lane - DescribedFusedLane)} warps a group of 8 rows)",
            }} (of {count} lanes)");
            SayStored(description, m, products[0].Columns, k, open is null ? name : OpenSaid(name, open), string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"a group of {products.Length} sharing x ({string.Join(", ", products.ToArray().Select(p => p.Columns))} outputs)"));
        }

        int carveout = NoCarveout;
        if (DescribedOf(description) is { } carvePlan && !LaneCarveoutKnown(key, carvePlan, lane, out carveout))
        {
            // The group's lane's own split at this shape (on the x its lanes were measured on).
            var array = products.ToArray();
            int chosen = lane;
            var pre = written ?? WriterRounding(x, m, k, products);
            using var carveFrom = MeasuredFrom();
            carveout = LaneCarveout(key, carvePlan, chosen, m, c => GroupLane(chosen, x, m, k, array, sized: true, pre, c),
                (w, c) => GroupLane(chosen, x, m, k, WithWeights(array, w), sized: true, pre, c), Weights(array), Spacer(x, m, k));
        }

        return GroupLane(lane, x, m, k, products, sized: true, written, carve.With(carveout));     // the group's lane's own split
    }

    // Each product's own lane settled (measured where it is not yet) before a pass that runs them is measured, so no
    // measurement runs inside another's timing.
    private void SettleLanes(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        foreach (var (values, output, columns) in products)
        {
            _ = RoutedLane(x, values, output, m, columns, k);
        }
    }

    // x rounded once for a measurement of a few rows' group whose products all take a dp4a lane in one layout, where the
    // step's writer rounds x for them (Writes: the norm before the group, asked for their layout, Backend.StoredXLayout):
    // the split launches then timed as the step runs them, reading the writer's digits. Null where the writers are hidden
    // (each candidate rounds x itself, as the step then does) or a product's settled lane takes x otherwise.
    private Written? WriterRounding(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        if (!Writes || products.Length is < 2 or > 3 || products[0].Values.Description is not { } description || DescribedOf(description) is not { } plan
            || !RowsRow(plan, description, k, out _, out int align) || Described(plan, align, k % 2 == 0) is not { } functions
            || GenerationOf(plan, align, k % 2 == 0, functions) is not { } generation)
        {
            return null;
        }

        Rounding? layout = null;
        foreach (var (values, _, columns) in products)
        {
            if (!Equals(values.Description, description) || SettledLane(values, m, columns, k) is not { } lane || !IsDotLane(lane)
                || LaneLayout(lane, plan, k) is not { } own || layout is { } first && first != own)
            {
                return null;
            }

            layout = own;
        }

        CudaFunction? quant = functions.Quant != null ? functions.Quant : generation.Quant;
        if (layout is not { } chosen || !WriterTakes(chosen) || quant == IntPtr.Zero)
        {
            return null;
        }

        var (q, s, sums) = DescribedQuantize(plan, quant, x, m, k, chosen.Kp, chosen.Sums);
        return new Written(chosen, m, q, s, sums);
    }

    // A group's lanes at most: the split launches, then the described lane's one launch by each split, staged and direct.
    private const int GroupLanes = 9;

    // The group's key: the description's number (its fields' fingerprint, the same in every run: CudaTypePlan.KeyNumber) in F.
    private static TuneKey GroupKey(TypeDescription description, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products) =>
        new(TuneOp.ProductRoute, 7000, m, k, products[0].Columns, products.Length > 1 ? products[1].Columns : 0,
            products.Length > 2 ? products[2].Columns : 0, CudaTypePlan.Of(description).KeyNumber);

    // The group's candidates: the split launches (0) first, then the described lane's one launches where it reads the group
    // (all of one description).
    private int GroupCandidates(ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int m, int k, Span<int> into)
    {
        int count = 0;
        into[count++] = 0;
        var description = products[0].Values.Description;
        if (description is null || products.Length is < 2 or > 3 || m is <= 0 or > 8 || k <= 0)
        {
            return count;
        }

        foreach (var (values, _, columns) in products)
        {
            if (!Equals(values.Description, description) || columns <= 0)
            {
                return count;
            }
        }

        if (DescribedOf(description) is { } plan && RowsRow(plan, description, k, out _, out int align) && (long)m * k <= int.MaxValue / 2
            && Described(plan, align, k % 2 == 0) is not null)
        {
            for (int split = 3; split >= 0; split--)
            {
                into[count++] = DescribedFusedLane + split;
            }

            if (k % plan.PatternValues == 0)
            {
                for (int split = 3; split >= 0; split--)
                {
                    into[count++] = DescribedFusedDirectLane + split;
                }
            }
        }

        return count;
    }

    // The group's reference, as its position among the `count` candidates GroupCandidates placed (0; the fused lane at
    // splits 3 to 0 from 1; the fused direct lane so from 5): the one launch of the first product's own lane (RoutedLane)
    // where the group has it, else the split launches (0).
    private int GroupReference(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int count)
    {
        if (count == 1)
        {
            return 0;
        }

        var first = products[0];
        int own = RoutedLane(x, first.Values, first.Output, m, first.Columns, k) ?? -1;
        return own switch
        {
            >= DescribedRowsLane and < DescribedRowsLane + 4 when count >= 5 => 1 + 3 - (own - DescribedRowsLane),
            >= DescribedDirectLane and < DescribedDirectLane + 4 when count >= 9 => 5 + 3 - (own - DescribedDirectLane),
            _ => 0,
        };
    }

    // One lane of a group: 0 each product by its own measured lane, DescribedFusedLane + split the described rows product's
    // one launch; `sized`: in the sizes measured for it at the group's shape (GroupSizes), else the module's own. `written`:
    // x's digits a writer wrote for the group, read by the split launches' lanes in their layout. `carve`: the split its
    // launches take (LaneCarve; a measurement of its sizes launches as it is).
    private bool GroupLane(int lane, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, bool sized = false,
        Written? written = null, LaneCarve carve = default) => lane switch
    {
        >= DescribedFusedDirectLane => RunDescribedMany(x, m, k, products, lane - DescribedFusedDirectLane, direct: true, sizes: sized ? GroupSizes(lane, x, m, k, products) : null,
            carve: carve),
        >= DescribedFusedLane => RunDescribedMany(x, m, k, products, lane - DescribedFusedLane, sizes: sized ? GroupSizes(lane, x, m, k, products) : null, carve: carve),
        _ => EachRouted(x, m, k, products, written, carve),
    };

    // A group's one launch's sizes at its shape (RowsSizesFor, the group's key): known, or measured on the group's operands.
    private PtxKernels.RowsSizes? GroupSizes(int lane, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        var description = products[0].Values.Description!;
        if (DescribedOf(description) is not { } plan || !RowsRow(plan, description, k, out int rowBytes, out int align))
        {
            return null;
        }

        long columns = 0;
        foreach (var product in products)
        {
            columns += product.Columns;
        }

        bool streamed = Streamed(columns * rowBytes);                      // the group's weights, all its one launch reads
        bool direct = lane >= DescribedFusedDirectLane;
        int split = lane - (direct ? DescribedFusedDirectLane : DescribedFusedLane), rows = DescribedRowsOf(m);
        var key = GroupKey(description, m, k, products);
        var kind = direct ? PtxKernels.RowsKind.ManyDirect : PtxKernels.RowsKind.Many;
        if (RowsSizesFor(key, lane, plan, align, k % 2 == 0, rows, kind, PtxKernels.Epilogue.None, direct, (x, m, k), 0, null, out var sizes, streamed: streamed))
        {
            return sizes;
        }

        var array = products.ToArray();                                    // measured once a shape
        RowsSizesFor(key, lane, plan, align, k % 2 == 0, rows, kind, PtxKernels.Epilogue.None, direct, (x, m, k), (Backend: this, x, m, k, array, split, direct),
            static (st, z, w) => st.Backend.RunDescribedMany(st.x, st.m, st.k, WithWeights(st.array, w), st.split, st.direct, z), out sizes, Weights(array), streamed: streamed);
        return sizes;
    }

    // A group's weights (the operands a replayed measurement rotates past the L2), and the group with `weights` in their
    // places (a copy of them; the group itself where null).
    private static Storage[] Weights((Storage Values, Storage Output, int Columns)[] products) => [.. products.Select(p => p.Values)];

    private static (Storage Values, Storage Output, int Columns)[] WithWeights((Storage Values, Storage Output, int Columns)[] products, Storage[]? weights)
    {
        if (weights is null)
        {
            return products;
        }

        var copy = new (Storage Values, Storage Output, int Columns)[products.Length];
        for (int i = 0; i < copy.Length; i++)
        {
            copy[i] = (weights[i], products[i].Output, products[i].Columns);
        }

        return copy;
    }

    /// <summary>Tests: a group's split launches (each product by its own lane, x rounded once for the lanes that share its rounding), not measured.</summary>
    internal bool StoredGroupSplitForTests(Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products) => EachRouted(x, m, k, products);

    /// <summary>Tests: the lane a few rows' group settled on (GroupLane's: 0 each product by its own lane), or null where none is measured yet.</summary>
    internal int? StoredGroupChoice(Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products)
    {
        Span<int> candidates = stackalloc int[GroupLanes];
        int count = GroupCandidates(products, m, k, candidates);
        int reference = candidates[GroupReference(x, m, k, products, count)];
        return products[0].Values.Description is { } description && TryTuned(GroupKey(description, m, k, products), candidates[..count], reference, out int lane) ? lane : null;
    }

    // Each product of a group by its own measured lane (StoredRouted); false where one is not taken so (the caller runs them all).
    // `written`: x's digits a writer wrote for the group, read by the lanes in their layout. `carve`: the group's split
    // (LaneCarve), each product's lane taking its own where it is known.
    private bool EachRouted(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Written? written = null,
        LaneCarve carve = default)
    {
        // Few rows whose products all take the integer lane over narrow codes (a plane of digits): x rounded once, as a
        // prompt's group (PromptMany).
        if (m <= PtxKernels.TypedGemvRows[^1] && products.Length > 1 && products[0].Values.Description is { } description
            && DescribedOf(description) is { RowsReason: not null } && PromptMany(x, m, k, products, written, carve))
        {
            return true;
        }

        if (m <= PtxKernels.TypedGemvRows[^1] && products.Length > 1 && FewDotMany(x, m, k, products, written, carve))
        {
            return true;
        }

        foreach (var (values, output, columns) in products)
        {
            if (!StoredRouted(x, values, output, m, columns, k, written, carve))
            {
                return false;
            }
        }

        return true;
    }

    // Few rows whose products of one description all take a dp4a lane (the generation lanes): x rounded once for the group
    // (each product's own launch rounds it alike), then each lane's launch on that rounding. False where one takes another
    // lane (the caller runs each on its own). `written`: x's digits a writer wrote for the group, read instead of that one
    // rounding where they are in the lanes' layout. `carve`: the group's split (LaneCarve), the rounding's; each lane takes
    // its own.
    private bool FewDotMany(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Written? written = null,
        LaneCarve carve = default)
    {
        if (products.Length is < 2 or > 3 || products[0].Values.Description is not { } description || DescribedOf(description) is not { RowsReason: null } plan
            || !RowsRow(plan, description, k, out _, out int align) || Described(plan, align, k % 2 == 0) is not { } functions
            || GenerationOf(plan, align, k % 2 == 0, functions) is not { } generation)
        {
            return false;
        }

        Span<int> lanes = stackalloc int[3], carveouts = stackalloc int[3];
        for (int i = 0; i < products.Length; i++)
        {
            if (!Equals(products[i].Values.Description, description)
                || RoutedLane(x, products[i].Values, products[i].Output, m, products[i].Columns, k, out carveouts[i]) is not { } lane || !IsDotLane(lane))
            {
                return false;
            }

            lanes[i] = lane;
        }

        CudaFunction? quant = functions.Quant != null ? functions.Quant : generation.Quant;
        var rounded = WrittenFor(written, lanes[0], plan, m, k);
        if (quant == null && rounded is null)
        {
            return false;
        }

        rounded ??= DescribedQuantize(plan, quant, x, m, k, DescribedPadded(plan, k), plan.Factors.Any(f => f.Min), carve);
        for (int i = 0; i < products.Length; i++)
        {
            // Each lane's own split at its shape.
            if (!RunRouted(lanes[i], plan, x, products[i].Values, products[i].Output, m, products[i].Columns, k, sized: true, rounded, carve: carve.With(carveouts[i])))
            {
                throw new InvalidOperationException($"The dp4a lane {lanes[i]} measured for {m}x{k}->{products[i].Columns} did not take it.");
            }
        }

        return true;
    }

    // Few rows (the grouped launches) and prompts (PromptMany: one rounding of x for the group's integer lanes).
    public override bool StoredMatMulManyAvailable(int m) => m > 0;

    // CUDA reads a stored type where its described lane has a plan of it (the type's CUDA plan slot): a plan the integer lanes
    // alone read (a plane of digits: DescribedPlan.RowsReason) where the device has their int8 tensor cores and ldmatrix;
    // any other type's product goes through the host.
    public override bool Reads(TypeDescription description) => CudaTypePlan.Of(description) is { Plan: { } described } plan && !Kept(plan).Refused
        && (described.RowsReason is null || (_limits.Features & (CudaFeatures.MmaInt8 | CudaFeatures.LoadMatrix)) == (CudaFeatures.MmaInt8 | CudaFeatures.LoadMatrix));

    // The fused epilogues are candidates, not defaults: each shape measures, once and on the real operands, the products
    // followed by the pass of its own (GatedActivation, AddRmsNormAffine: 0) against the described lane's fused pass by each
    // warp split of its rows product (DescribedFusedLane + split, where it reads the description), and a fused one runs
    // only where it is clearly faster (Tune's fallback is the composition), timed as the few-row products are. The
    // key's F is the description's number (its fields' fingerprint, the same in every run: CudaTypePlan.KeyNumber).

    // The described lane's fused passes: DescribedFusedLane + split (log2 of the warps a group of 8 rows takes, 0 - 3); a
    // group's one launch reading the weights where they lie, DescribedFusedDirectLane + split.
    private const int DescribedFusedLane = 10, DescribedFusedDirectLane = 14;

    private static TuneKey EpilogueKey(int kind, int detail, TypeDescription description, int m, int n, int k) =>
        new(TuneOp.ProductRoute, kind == 0 ? 4000 : 5000, m, n, k, detail, 1, CudaTypePlan.Of(description).KeyNumber);

    // The epilogue's candidates at the shape (kind 0 the gate/up pair, 1 the residual and norm), the composition first.
    private int EpilogueCandidates(int kind, TypeDescription? description, int m, int k, Span<int> into)
    {
        int count = 0;
        into[count++] = 0;
        if (description is not null && DescribedFuses(kind, description, m, k))
        {
            for (int split = 3; split >= 0; split--)
            {
                into[count++] = DescribedFusedLane + split;
            }
        }

        return count;
    }

    // Whether the described lane's module has the description's fused variant for m rows (its shared memory within the device's).
    private bool DescribedFuses(int kind, TypeDescription description, int m, int k) => m is > 0 and <= 8 && DescribedOf(description) is { } plan
        && RowsRow(plan, description, k, out _, out int align) && (long)m * k <= int.MaxValue / 2 && Described(plan, align, k % 2 == 0) is { } functions
        && (kind == 0 ? functions.RowsGated : functions.RowsAddNorm)[DescribedFewVariant(m)] != 0;

    public override bool? StoredEpilogueFused(int kind, int detail, TypeDescription description, int m, int n, int k)
    {
        if (m > PtxKernels.TypedGemvRows[^1])
        {
            return kind == 0 ? PromptEpilogueFused(detail, description, m, n, k) : false;      // a prompt's pair (CudaBackend.PromptGated.cs)
        }

        if (m <= 0)
        {
            return false;
        }

        Span<int> candidates = stackalloc int[8];
        int count = EpilogueCandidates(kind, description, m, k, candidates);
        if (count == 1)
        {
            return false;
        }

        return TryTuned(EpilogueKey(kind, detail, description, m, n, k), candidates[..count], 0, out int lane) ? lane != 0 : null;
    }

    public override bool StoredMatMulGatedPairKernel(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden)
    {
        if (products.Length != 2 || products[0].Columns != products[1].Columns || activation is < 0 || m <= 0
            || products[0].Values.Description is not { } description || !Equals(products[1].Values.Description, description))
        {
            return false;                                                  // (a pair of two types: the caller composes)
        }

        if (m > PtxKernels.TypedGemvRows[^1])
        {
            return PromptGatedPair(activation, x, m, k, products, hidden, description);   // a prompt's pair (CudaBackend.PromptGated.cs)
        }

        if (activation > 2)
        {
            return false;
        }

        var array = products.ToArray();
        int n = array[0].Columns;
        Span<int> candidates = stackalloc int[8];
        int count = EpilogueCandidates(0, description, m, k, candidates);
        if (count == 1)
        {
            return false;                                                  // no fused pass: the caller composes
        }

        var key = EpilogueKey(0, activation, description, m, n, k);
        if (!TryTuned(key, candidates[..count], 0, out int lane))
        {
            using var from = MeasuredFrom();                               // the pass's neighbour, before anything is measured
            var spacer = Spacer(x, m, k);
            var list = candidates[..count].ToArray();
            SettleLanes(x, m, k, array);
            var pre = WriterRounding(x, m, k, array);                      // (the composition's x as the step's writer rounds it)
            lane = Tune(key, list, 0, c => GatedLane(c, activation, x, m, k, array, hidden, sized: true, pre), cold: true, before: spacer,
                replay: ProductReplay(Weights(array), (c, w) => GatedLane(c, activation, x, m, k, WithWeights(array, w), hidden, sized: true, pre), spacer));
        }

        SayEpilogue(products[0].Values, 0, description, m, n, k, lane, count, key);
        int carveout = NoCarveout;
        if (DescribedOf(description) is { } carvePlan && !LaneCarveoutKnown(key, carvePlan, lane, out carveout))
        {
            // The gated pass's lane's own split at this shape.
            int chosen = lane;
            using var carveFrom = MeasuredFrom();
            carveout = LaneCarveout(key, carvePlan, chosen, m, c => GatedLane(chosen, activation, x, m, k, array, hidden, sized: true, carve: c),
                (w, c) => GatedLane(chosen, activation, x, m, k, WithWeights(array, w), hidden, sized: true, carve: c), Weights(array), Spacer(x, m, k));
        }

        return GatedLane(lane, activation, x, m, k, array, hidden, sized: true, carve: new LaneCarve(carveout));
    }

    // Each epilogue shape is recorded once a weight (ProductRoutes.Chose), measured here or read from the tuning cache
    // (FirstSaid: the weight's own bits; `key` its choice, said again once a tie it is decides), as the products' and the
    // groups' shapes.
    private void SayEpilogue(Storage weight, int kind, TypeDescription description, int m, int n, int k, int lane, int count, TuneKey key)
    {
        if (FirstSaid(weight, 2 + kind, m, key, out int[]? open))
        {
            string what = lane == 0 ? "the products, then the pass of its own" : $"described lane's fused pass ({1 << (lane - DescribedFusedLane)} warps a group of 8 rows)";
            string name = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{what} (of {count} lanes)");
            SayStored(description, m, n, k, open is null ? name : OpenSaid(name, open),
                kind == 0 ? "gate/up pair, act(gate) · up" : "residual + y and its RMS norm");
        }
    }

    /// <summary>
    /// Tests: a fused gate/up pass run directly by <paramref name="lane"/> (DescribedFusedLane + split the described lane's:
    /// StoredEpilogueCandidates), in <paramref name="sizes"/> where given (else the module's), not measured against the
    /// composition.
    /// </summary>
    internal bool StoredGatedFused(int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden,
        int lane = DescribedFusedLane, PtxKernels.RowsSizes? sizes = null) =>
        lane != 0 && (sizes is null ? GatedLane(lane, activation, x, m, k, products, hidden)
            : RunDescribedGated(activation, x, m, k, products, hidden, lane - DescribedFusedLane, sizes));

    /// <summary>Tests: a fused residual and norm pass run directly by <paramref name="lane"/> (as StoredGatedFused's), not measured against the composition.</summary>
    internal bool StoredAddNormFused(Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset, int lane = DescribedFusedLane, PtxKernels.RowsSizes? sizes = null) =>
        lane != 0 && (sizes is null ? AddNormLane(lane, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset)
            : RunDescribedAddNorm(x, weight, m, n, k, residual, sum, gain, normalized, eps, offset, lane - DescribedFusedLane, sizes));

    /// <summary>Tests: a group's one launch by <paramref name="lane"/> (DescribedFusedLane or DescribedFusedDirectLane + split) in <paramref name="sizes"/>.</summary>
    internal bool StoredGroupSized(int lane, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, PtxKernels.RowsSizes sizes) =>
        lane >= DescribedFusedDirectLane ? RunDescribedMany(x, m, k, products, lane - DescribedFusedDirectLane, direct: true, sizes: sizes)
            : RunDescribedMany(x, m, k, products, lane - DescribedFusedLane, sizes: sizes);

    /// <summary>Tests: the epilogue's lanes at the shape (kind 0 the gate/up pair, 1 the residual and norm), the composition (0) first.</summary>
    internal int[] StoredEpilogueCandidates(int kind, TypeDescription description, int m, int k)
    {
        Span<int> candidates = stackalloc int[8];
        return candidates[..EpilogueCandidates(kind, description, m, k, candidates)].ToArray();
    }

    /// <summary>Tests: the epilogue lane the shape settled on (detail: the activation, or 0), or null where none is measured yet.</summary>
    internal int? StoredEpilogueChoice(int kind, int detail, TypeDescription description, int m, int n, int k)
    {
        var candidates = StoredEpilogueCandidates(kind, description, m, k);
        return TryTuned(EpilogueKey(kind, detail, description, m, n, k), candidates, 0, out int lane) ? lane : null;
    }

    /// <summary>Tests: the product lane a fused lane's own products take (the described rows product of the fused lane's split), for StoredRoutedLane.</summary>
    internal static int StoredEpilogueProductLane(int fusedLane) => DescribedRowsLane + fusedLane - DescribedFusedLane;

    /// <summary>Tests: a stored weight's product by one of the described lane's variants (StoredRouted's candidates), not measured.</summary>
    internal bool StoredRoutedLane(int lane, Storage x, Storage weight, Storage y, int m, int n, int k) =>
        RunRouted(lane, DescribedOf(weight.Description), x, weight, y, m, n, k);

    // 0 the grouped products, then act(gate) · up as a pass of its own; DescribedFusedLane + split the described lane's,
    // `sized`: in the sizes measured for it at the shape (else the module's own).
    // `written`: x's digits for the composition's products (a measurement's: WriterRounding). `carve`: the split its
    // launches take (LaneCarve): the fused pass's and the products' (the group's own split, the list kept); the
    // composition's activation goes through Backend's operation, as it is.
    private bool GatedLane(int lane, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden,
        bool sized = false, Written? written = null, LaneCarve carve = default)
    {
        if (lane >= DescribedFusedLane)
        {
            PtxKernels.RowsSizes? sizes = null;
            var description = products[0].Values.Description!;
            if (sized && DescribedOf(description) is { } plan && RowsRow(plan, description, k, out int rowBytes, out int align))
            {
                bool streamed = Streamed((long)(products[0].Columns + products[1].Columns) * rowBytes);   // the gate's and the up's weights
                RowsSizesFor(EpilogueKey(0, activation, description, m, products[0].Columns, k), lane, plan, align, k % 2 == 0, DescribedRowsOf(m),
                    PtxKernels.RowsKind.Gated, PtxKernels.Epilogue.Gated, false, (x, m, k), (Backend: this, activation, x, m, k, products, hidden, split: lane - DescribedFusedLane),
                    static (st, z, w) => st.Backend.RunDescribedGated(st.activation, st.x, st.m, st.k, WithWeights(st.products, w), st.hidden, st.split, z), out var measured,
                    Weights(products), streamed: streamed);
                sizes = measured;
            }

            return RunDescribedGated(activation, x, m, k, products, hidden, lane - DescribedFusedLane, sizes, carve);
        }

        if (!FewMany(x, m, k, products, written, carve))
        {
            return false;
        }

        GatedActivation(products[0].Output, products[1].Output, hidden, m * products[0].Columns, activation);
        return true;
    }

    // The fused epilogues' count of finished blocks (one word, zero between launches: the last block resets it).
    private Storage? _epilogueCount;

    private ulong EpilogueCount() => P(_epilogueCount ??= Allocate(1, zeroed: true));

    [ReadsStored(nameof(weight), nameof(gain))]
    public override bool StoredMatMulAddRmsNormKernel(Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset)
    {
        if (m <= 0 || m > PtxKernels.TypedGemvRows[^1] || k <= 0 || n <= 0 || weight.Description is not { } description || StoredGainNorms(gain) is not null)
        {
            return false;                                                  // (a gain kept as stored: the caller composes, its norm reading it)
        }

        Span<int> candidates = stackalloc int[8];
        int count = EpilogueCandidates(1, description, m, k, candidates);
        if (count == 1)
        {
            return false;                                                  // no fused pass: the caller composes
        }

        var key = EpilogueKey(1, 0, description, m, n, k);
        if (!TryTuned(key, candidates[..count], 0, out int lane))
        {
            using var from = MeasuredFrom();                               // the pass's neighbour, before anything is measured
            var spacer = Spacer(x, m, k);
            var list = candidates[..count].ToArray();
            _ = RoutedLane(x, weight, y, m, n, k);                         // (the product's own lane settled first)
            lane = Tune(key, list, 0, c => AddNormLane(c, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, sized: true), cold: true,
                before: spacer, replay: ProductReplay([weight], (c, w) => AddNormLane(c, x, w[0], y, m, n, k, residual, sum, gain, normalized, eps, offset, sized: true), spacer));
        }

        SayEpilogue(weight, 1, description, m, n, k, lane, count, key);
        int carveout = NoCarveout;
        if (DescribedOf(description) is { } carvePlan && !LaneCarveoutKnown(key, carvePlan, lane, out carveout))
        {
            // The fused pass's lane's own split at this shape.
            int chosen = lane;
            using var carveFrom = MeasuredFrom();
            carveout = LaneCarveout(key, carvePlan, chosen, m, c => AddNormLane(chosen, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, sized: true, carve: c),
                (w, c) => AddNormLane(chosen, x, w[0], y, m, n, k, residual, sum, gain, normalized, eps, offset, sized: true, carve: c), [weight],
                Spacer(x, m, k));
        }

        return AddNormLane(lane, x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, sized: true, carve: new LaneCarve(carveout));
    }

    // 0 the product (the routed few-row lane), then residual + y and its norm as a pass of its own; DescribedFusedLane +
    // split the described lane's, `sized`: in the sizes measured for it at the shape (else the module's own). `carve`: the
    // split its launches take (LaneCarve): the fused pass's and the product's (its own split where known); the
    // composition's norm goes through Backend's operation, as it is.
    private bool AddNormLane(int lane, Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset, bool sized = false, LaneCarve carve = default)
    {
        if (lane >= DescribedFusedLane)
        {
            PtxKernels.RowsSizes? sizes = null;
            var description = weight.Description!;
            if (sized && DescribedOf(description) is { } plan && RowsRow(plan, description, k, out int rowBytes, out int align))
            {
                bool streamed = Streamed((long)n * rowBytes);
                RowsSizesFor(EpilogueKey(1, 0, description, m, n, k), lane, plan, align, k % 2 == 0, DescribedRowsOf(m),
                    PtxKernels.RowsKind.AddNorm, PtxKernels.Epilogue.AddNorm, false, (x, m, k),
                    (Backend: this, x, weight, m, n, k, residual, sum, gain, normalized, eps, offset, split: lane - DescribedFusedLane),
                    static (st, z, w) => st.Backend.RunDescribedAddNorm(st.x, w?[0] ?? st.weight, st.m, st.n, st.k, st.residual, st.sum, st.gain, st.normalized, st.eps, st.offset,
                        st.split, z), out var measured, [weight], streamed: streamed);
                sizes = measured;
            }

            return RunDescribedAddNorm(x, weight, m, n, k, residual, sum, gain, normalized, eps, offset, lane - DescribedFusedLane, sizes, carve);
        }

        if (!StoredRouted(x, weight, y, m, n, k, carve: carve))
        {
            return false;
        }

        AddRmsNormAffine(residual, y, sum, gain, normalized, m, n, eps, offset);
        return true;
    }
}
