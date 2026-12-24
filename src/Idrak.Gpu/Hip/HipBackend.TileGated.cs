// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// A prompt's gate/up pair (StoredMatMulGatedPair past 8 rows) on HIP's fused tiles (GcnKernels.TileGated.cs): the gate and
// up products of stored weights (one type, equal widths) and hidden = act(gate) · up in one launch, neither product
// written to memory. Its candidates (PromptGatedCandidates): the composition (Split: what the library runs where the fused
// pass declines, FeedForward's Linear.ForwardMany then the activation: RunPairComposed, the pair by its group's route
// (7102) then the activation, where this device offers the group at m rows; else each product by its own measured lane,
// then GatedActivation), the fused tile of 64 output columns of each weight a block, and its narrow form of 32 (less LDS
// and half the sums: more blocks a compute unit), each where the type's patterns fit the tile's steps and a row is whole
// steps. Which runs is measured once a shape (GatedKey, its rows 8 + their class as the stored product's past 8; the tie
// rule, a tie re-timed in the pass, held on the composition while an inner choice it asks is still re-timed: GroupTurn,
// HipBackend.Compositions.cs), the composition while nothing can be measured. StoredEpilogueFused answers from the same
// key through EpilogueFused, as at few rows: while the key is unmeasured or its tie open, null, so the pair kernel takes
// the tie's turn in the real step and runs that turn's arm.
// Every fused tile's sums are described_tile's in k's order and its activation GatedActivation's, so its hidden is the
// composition's bit for bit where the composition's products take a tiled lane (described_tile and its pipelined forms,
// the same bits): the fused tiles are offered only while the products' own measured choice at the shape is one
// (ProductsTiled; unmeasured, a tie open or the few-row kernel in passes of 8, whose sums run in another order: the
// composition alone). IDRAK_HIP_HIDE's tile.gated leaves the fused tiles out: the composition alone, as before.
internal sealed unsafe partial class HipBackend
{
    /// <summary>Whether IDRAK_HIP_HIDE's "tile.gated" leaves the fused gate/up tiles out of a prompt's gate/up pair: the composition alone, as before (tests set it).</summary>
    internal static bool TileGatedHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.gated");

    /// <summary>A prompt pair's lanes beside the composition (0): the fused tile of 64 output columns a block (1) and its narrow form of 32 (2).</summary>
    internal const int TileGatedWide = 1, TileGatedNarrow = 2;

    // The prompt pair's candidate lists (a list a choice reads on every call: made once).
    private static readonly int[] PromptComposed = [Split], PromptFused = [Split, TileGatedWide, TileGatedNarrow], PromptWide = [Split, TileGatedWide],
        PromptNarrow = [Split, TileGatedNarrow];

    /// <summary>
    /// The candidates of a prompt's gate/up pair over weights of <paramref name="plan"/>'s type and rows of
    /// <paramref name="k"/> values: the composition (0), then the fused tiles (1, 2) where they read the type
    /// (GcnKernels.DescribedTileGates), a row is whole steps of the tile, and IDRAK_HIP_HIDE's tile.gated does not leave
    /// them out (<see cref="TileGatedHidden"/>).
    /// </summary>
    internal static int[] PromptGatedCandidates(HipTypePlan plan, int k) =>
        !TileGatedHidden && GcnKernels.DescribedTileGates(plan) && k % GcnKernels.DescribedDepth == 0 ? PromptFused : PromptComposed;

    // The prompt pair's key: the pair's (GatedKey), its rows 8 + their class (the stored product's past 8).
    private static TuneKey PromptGatedKey(HipTypePlan plan, int activation, int m, int n, int k) => GatedKey(plan, activation, 8 + TuneSizes.Class(m), n, k);

    // StoredEpilogueFused's answer past 8 rows (kind 0, the pair; EpilogueFused's, as at few rows): whether the measured lane
    // is a fused tile; false where only the composition is offered (or nothing can be measured, or the products take no
    // tiled lane: the composition then), null while the key is unmeasured or a tie on it is open (the pair kernel takes
    // the tie's turn).
    private bool? PromptEpilogueFused(int activation, TypeDescription description, int m, int n, int k)
    {
        if (activation is < 0 or > 3 || n <= 0 || HipTypePlan.Of(description).For(k) is not { Readable: true } plan || !Reads(description) || KernelSet is null)
        {
            return false;
        }

        int[] candidates = PromptGatedCandidates(plan, k);
        if (candidates.Length == 1 || !Autotune || !ProductsTiled(Described(plan), plan, m, n, k))
        {
            return false;
        }

        return EpilogueFused(Tuning, PromptGatedKey(plan, activation, m, n, k), candidates);     // a tie still open: null (HipBackend.Compositions.cs)
    }

    // Whether the composition's products take a tiled lane at m × n × k (their own measured choice: the stored product's
    // key, the gate's and the up's alike), so the fused tiles' sums are theirs; false while it is unmeasured or a tie on it
    // is open (read without its turn) and where it is another lane.
    private bool ProductsTiled(DescribedState state, HipTypePlan plan, int m, int n, int k)
    {
        int units = k / plan.PatternValues;
        int[] runnable = RunnableOf(state, plan, ListRunnable, LaneClass(plan, m, units), LanesOf(state, plan, m, units));
        return Tuning.TryKnown(ProductKey(plan, m, n, k), runnable, out int lane, TieOpen, RowsLending(LastCache, m, n, plan.RowBytes(k))) && IsTileLane(lane);
    }

    // The pair past 8 rows (StoredMatMulGatedPairKernel's): the measured lane among the candidates whose kernels load here;
    // false where this device does not take the shape (the caller composes).
    private bool PromptGatedPair(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Storage hidden)
    {
        if (!PromptShape(activation, x, m, k, products, hidden, out var plan, out var state, out int units, out int rowBytes))
        {
            return false;
        }

        var key = PromptGatedKey(plan, activation, m, products[0].Columns, k);
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        using var point = GroupPoint();                                    // the pair's choice and its products' at one point of the pass
        int[] runnable = ProductsTiled(state, plan, m, products[0].Columns, k) ? PromptRunnable(state, plan, activation, k) : PromptComposed;
        if (!TryChosen(key, runnable, 0, out int chosen, turn: PromptTurn(state, plan, m, k, units, products, activation)))
        {
            chosen = MeasurePromptGated(key, runnable, state, plan, activation, x, m, k, products.ToArray(), units, rowBytes, hidden);
        }

        return RunPromptGated(chosen, state, plan, activation, x, m, k, products, units, rowBytes, hidden)
               || RunPromptGated(Split, state, plan, activation, x, m, k, products, units, rowBytes, hidden);
    }

    /// <summary>
    /// Tests (on a device): runs candidate <paramref name="lane"/> of a prompt's gate/up pair (0 the composition,
    /// <see cref="TileGatedWide"/> the fused tile, <see cref="TileGatedNarrow"/> its narrow form) at its shape, past the
    /// measured choice, as the pair runs it; false where the shape or the lane does not run here.
    /// </summary>
    internal bool PromptGatedLaneForTests(int lane, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden)
    {
        if (!PromptShape(activation, x, m, k, products, hidden, out var plan, out var state, out int units, out int rowBytes))
        {
            return false;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        return RunPromptGated(lane, state, plan, activation, x, m, k, products, units, rowBytes, hidden);
    }

    // The pair's turn (GroupTurn's): held on the composition while an inner choice its composition asks is still re-timed,
    // the group's route (7102) where this device offers the group at m rows, else the products' own lanes (7000).
    private Func<int, int>? PromptTurn(DescribedState state, HipTypePlan plan, int m, int k, int units, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        int activation) =>
        GroupTurn(state, plan, m, k, units, products, StoredMatMulManyAvailable(m) ? activation : -1);

    // The candidates whose kernels load here (each fused tile assembled and loaded the first time it is asked for).
    private int[] PromptRunnable(DescribedState state, HipTypePlan plan, int activation, int k)
    {
        int[] candidates = PromptGatedCandidates(plan, k);
        if (candidates.Length == 1)
        {
            return candidates;
        }

        bool wide = TileGatedKernel(state, plan, activation, narrow: false) is not null, narrow = TileGatedKernel(state, plan, activation, narrow: true) is not null;
        return wide && narrow ? PromptFused : wide ? PromptWide : narrow ? PromptNarrow : PromptComposed;
    }

    // The pair's lane measured at `key` (Tune's; the composition run once first, so its inner choices are measured before
    // and it runs them as the step does: the group's route, SettlePairRoute's, or the products' own lanes; the fused tiles
    // kept only where the products then take a tiled lane), apart from the pair so that its calls make no closure.
    private int MeasurePromptGated(TuneKey key, int[] runnable, DescribedState state, HipTypePlan plan, int activation, Storage x, int m, int k,
        (Storage Values, Storage Output, int Columns)[] products, int units, int rowBytes, Storage hidden)
    {
        ComposedPair(state, plan, activation, x, m, k, products, units, rowBytes, hidden);
        if (!ProductsTiled(state, plan, m, products[0].Columns, k))
        {
            return Split;
        }

        return Tune(key, runnable, 0, lane => RunPromptGated(lane, state, plan, activation, x, m, k, products, units, rowBytes, hidden), inPass: true, rows: m);
    }

    // Lane `lane` of the pair (Split: the composition; else a fused tile), launched; false where it does not run here.
    private bool RunPromptGated(int lane, DescribedState state, HipTypePlan plan, int activation, Storage x, int m, int k,
        ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int units, int rowBytes, Storage hidden)
    {
        if (lane == Split)
        {
            return ComposedPair(state, plan, activation, x, m, k, products, units, rowBytes, hidden);
        }

        bool narrow = lane == TileGatedNarrow;
        if (TileGatedKernel(state, plan, activation, narrow) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        int n = products[0].Columns, columns = GcnKernels.DescribedTileGatedColumns(narrow);
        long blocksX = (n + columns - 1) / columns, blocksY = (m + GcnKernels.DescribedTile - 1) / GcnKernels.DescribedTile;
        if (blocksX > DeviceLimits.MaxGridDimX || blocksY > DeviceLimits.MaxGridDimY)
        {
            return false;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{2 * n}x{k}"), 4.0 * m * n * k);
        }

        LaunchKernel(function, (uint)blocksX, (uint)blocksY, P(x), P(products[0].Values), P(products[1].Values), P(hidden), P(tables), U(m), U(n), U(k), U(units),
            U(rowBytes));
        return true;
    }

    // The composition the library runs where the fused pass declines (FeedForward: Linear.ForwardMany, then the
    // activation): where this device offers the pair's group at m rows (StoredMatMulManyAvailable), the few rows' own
    // composition (RunPairComposed: the group's route, 7102, then act(gate) · up); else, as Linear.ForwardMany then runs
    // them, each product by its own measured lane, then GatedActivation. False where a product does not run here.
    private bool ComposedPair(DescribedState state, HipTypePlan plan, int activation, Storage x, int m, int k,
        ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, int units, int rowBytes, Storage hidden)
    {
        if (StoredMatMulManyAvailable(m))
        {
            return RunPairComposed(state, plan, x, m, k, products, units, rowBytes, activation, hidden);
        }

        foreach (var (values, output, columns) in products)
        {
            if (DescribedProduct(-1, x, values, output, m, columns, k) is null)
            {
                return false;
            }
        }

        GatedActivationKernel(products[0].Output, products[1].Output, hidden, m * products[0].Columns, activation);
        return true;
    }

    // What a prompt's pair reads: more than 8 rows, an activation of GatedActivation's, two weights of one readable type and
    // equal widths, each weight and output within the kernels' offsets, hidden of m · n; false where this device does not
    // take it.
    private bool PromptShape(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Storage hidden,
        out HipTypePlan plan, out DescribedState state, out int units, out int rowBytes)
    {
        (plan, state, units, rowBytes) = (null!, null!, 0, 0);
        if (activation is < 0 or > 3 || products.Length != 2 || products[0].Columns != products[1].Columns || m <= GcnKernels.DescribedRows[^1] || k <= 0
            || !products[0].Values.Typed || products[0].Values.Description is not { } description || x.Length < (long)m * k || 4L * m * k > uint.MaxValue
            || hidden.Length < (long)m * products[0].Columns)
        {
            return false;
        }

        if (HipTypePlan.Of(description).For(k) is not { Readable: true } held || KernelSet is null)
        {
            return false;
        }

        (plan, state) = (held, Described(held));
        long bytes = plan.RowBytes(k);
        foreach (var (values, output, columns) in products)
        {
            if (!values.Typed || !description.Equals(values.Description) || columns <= 0 || bytes * columns > 4L * values.Length || bytes * columns > uint.MaxValue
                || output.Length < (long)m * columns || 4L * m * columns > uint.MaxValue)
            {
                return false;
            }
        }

        (units, rowBytes) = (k / plan.PatternValues, (int)bytes);
        return !state.TypeRefused;
    }

    // The type's fused gate/up tile of `activation` (its narrow form with `narrow`), written, assembled and loaded the first
    // time; null where it is not (why kept), or where a block may not have its LDS (the device's reported limit).
    private GcnFunction? TileGatedKernel(DescribedState state, HipTypePlan plan, int activation, bool narrow)
    {
        int slot = DescribedTileGatedFirst + 2 * activation + (narrow ? 1 : 0);
        if (Volatile.Read(ref state.Kernels[slot]) is { } known)
        {
            return known;
        }

        if (GcnKernels.DescribedTileGatedLdsBytes(narrow) > DeviceLimits.SharedMemoryPerBlock)
        {
            return null;
        }

        lock (state.Gate)
        {
            if (state.Kernels[slot] is not null || state.Refused[slot] is not null)
            {
                return state.Kernels[slot];
            }

            try
            {
                var source = GcnKernels.DescribedTileGatedKernel(plan, activation, narrow);
                var isa = GcnIsaVersion.Parse(DeviceLimits.Architecture);
                var loaded = LoadGcn(target =>
                {
                    using var asm = new GcnAssembler(target, isa);
                    return asm.AssembleKernel(source.Text);
                });
                Volatile.Write(ref state.Kernels[slot], loaded);            // published whole for the read above, outside the lock
                return loaded;
            }
            catch (Exception e) when (e is HipException or GcnSyntaxException or GcnAllocationException or ArgumentException or NotSupportedException or FormatException)
            {
                state.Refused[slot] = e.Message;
                ReportKernelsFailed(string.Create(CultureInfo.InvariantCulture, $"the fused gate/up tile {GcnKernels.DescribedTileGatedName(plan, activation, narrow)}: {e.Message}"));
                return null;
            }
        }
    }
}
