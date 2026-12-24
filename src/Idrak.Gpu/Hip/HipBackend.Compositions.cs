// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// The fused passes of few rows against their compositions (HipBackend.Described.cs: the gate/up pair's 7200 + activation,
// the residual and norm's 7300), and how their ties are re-timed in the real step (the owner's tie rule):
// - The step's routing (StoredEpilogueFused, asked by Linear.StoredGatedPair, Decoder.InputReaders and
//   Linear.StoredAddNormOffered) reads such a choice as not known while its tie is open (EpilogueFused: null), so the step
//   asks the fused pass every time; the pass's use takes the tie's turn at its group's point and runs that arm, the
//   composition the step would run without it among them. Read as the lane the tie stood for, a head to head's winner of
//   Split sent the step to the composition, which never asks the fused pass's key, and the tie was settled on no use.
// - The gate/up pair's composition (Split) is the pair by its group's route (StoredMatMulManyKernel's choice, 7102) then
//   act(gate) · up, as the step composes it; the group's choice is measured before the pair's, so the pair's candidate 0 is
//   that composition wherever it is timed (warm, head to head, in the pass).
// - A choice whose composition asks a choice still re-timed (the pair's group, a group's or the residual and norm's
//   products' own lanes) holds on the composition, no sample, until that inner choice is decided (SplitArmOpen, HoldTurn,
//   PassRetimes.Hold): the inner one samples at the group's point first, and the outer one then times the composition the
//   step runs. One choice inside a composition the step never runs (a product's own lane under a group that runs one
//   launch) keeps its head to head's winner, as nothing the step runs reads it (HipRetimes' log says so).
internal sealed unsafe partial class HipBackend
{
    // Read by the routing for a tie still open: a lane no candidate is, so the choice reads as not known yet (EpilogueFused).
    private static readonly Func<int, int> TieOpen = static _ => -1;

    /// <summary>
    /// StoredEpilogueFused's answer from <paramref name="table"/>: whether the lane known for <paramref name="key"/> is a
    /// fused one (any but Split); null where none is known yet or its tie is still re-timed in the pass (the caller then asks
    /// the fused pass, whose use runs the tie's turn: the fused lanes and the composition alike). Pure, for tests.
    /// </summary>
    internal static bool? EpilogueFused(HipTuningTable table, TuneKey key, ReadOnlySpan<int> candidates)
    {
        ArgumentNullException.ThrowIfNull(table);
        return table.TryKnown(key, candidates, out int lane, TieOpen) ? lane != Split : null;
    }

    /// <summary>
    /// Whether the composition (Split) of a group's or a fused pass's choice asks a choice the pass still re-times: the
    /// pair's group (<paramref name="many"/>, its candidates <paramref name="manyLanes"/>; null where the composition has
    /// none) undecided, or, where there is no group or the group stands at Split, a product's own lane (the keys of
    /// <paramref name="parts"/>). While one does, the outer choice's use holds on Split (HoldTurn): the inner choice samples
    /// at the group's point first, and the outer one, once that is decided, times the composition the step then runs. Only
    /// a look at the re-times while none is open. Pure, for tests.
    /// </summary>
    internal static bool SplitArmOpen(HipTuningTable table, TuneKey? many, ReadOnlySpan<int> manyLanes, ReadOnlySpan<TuneKey> parts)
    {
        ArgumentNullException.ThrowIfNull(table);
        if (!table.Retimes.AnyOpen)
        {
            return false;
        }

        if (many is { } group)
        {
            if (table.Undecided(group))
            {
                return true;
            }

            if (!table.TryKnown(group, manyLanes, out int lane) || lane != Split)
            {
                return false;                                              // one launch of the group: no product's own lane asked
            }
        }

        foreach (var part in parts)
        {
            if (table.Undecided(part))
            {
                return true;
            }
        }

        return false;
    }

    // The turn for a group's choice (activation ≥ 0: the gate/up pair's; −1: a group's of its own or the residual and
    // norm's, of its products): HoldTurn while its composition asks a choice still re-timed, else null (Turn).
    private Func<int, int>? GroupTurn(DescribedState state, HipTypePlan plan, int m, int k, int units, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> group,
        int activation)
    {
        var table = Tuning;
        if (!table.Retimes.AnyOpen)
        {
            return null;
        }

        Span<TuneKey> parts = stackalloc TuneKey[group.Length];
        for (int i = 0; i < group.Length; i++)
        {
            parts[i] = ProductKey(plan, m, group[i].Columns, k);
        }

        bool open = activation >= 0
            ? SplitArmOpen(table, ManyKey(plan, m, k, group), ManyRunnable(state, plan, m, units), parts)
            : SplitArmOpen(table, null, [], parts);
        return open ? HoldTurn : null;
    }

    // A stored product's measured lane's key (DescribedProduct's) and a group's (StoredMatMulManyKernel's).
    private static TuneKey ProductKey(HipTypePlan plan, int m, int n, int k) =>
        new(TuneOp.ProductRoute, 7000, m <= 8 ? m : 8 + TuneSizes.Class(m), n, k, 0, 0, plan.KeyNumber);

    private static TuneKey ManyKey(HipTypePlan plan, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products) =>
        new(TuneOp.ProductRoute, 7100 + products.Length, m, products[0].Columns, k, products[1].Columns, products.Length == 3 ? products[2].Columns : 0, plan.KeyNumber);

    // A pair's group's candidates that run here (GroupChoice's for two products).
    private int[] ManyRunnable(DescribedState state, HipTypePlan plan, int m, int units) =>
        RunnableOf(state, plan, ListManyRunnable, LaneClass(plan, m, units), GroupCandidates(state, plan, m, units, staged: true));

    // The gate/up pair's composition (its Split) as the step composes it: the pair by its group's route (its measured
    // choice, StoredMatMulManyKernel's), then act(gate) · up into hidden; false where the products do not run here.
    private bool RunPairComposed(DescribedState state, HipTypePlan plan, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> pair,
        int units, int rowBytes, int activation, Storage hidden)
    {
        int route = GroupChoice(ManyKey(plan, m, k, pair), plan, state, x, m, k, pair, units, rowBytes, -1, null);
        if (!RunGroup(route, state, plan, x, m, k, pair, units, rowBytes, -1, null) && !RunGroup(Split, state, plan, x, m, k, pair, units, rowBytes, -1, null))
        {
            return false;
        }

        GatedActivationKernel(pair[0].Output, pair[1].Output, hidden, m * pair[0].Columns, activation);
        return true;
    }

    // Before the gate/up pair's choice is measured: its group's choice, measured where it is not known, so the pair's
    // composition (candidate 0) runs the group's route as the step does.
    private void SettlePairRoute(DescribedState state, HipTypePlan plan, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] pair, int units, int rowBytes)
    {
        var many = ManyKey(plan, m, k, pair);
        if (!Tuning.TryKnown(many, ManyRunnable(state, plan, m, units), out _))
        {
            _ = GroupChoice(many, plan, state, x, m, k, pair, units, rowBytes, -1, null);
        }
    }
}
