// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// The few-row forms reading a periodic plan 16 bytes at a time (GcnKernels.RowsQuads.cs: their fields in runs of four
// words, the row's factors once a weight), ways of their own beside each few-row way of every form (the plain product,
// the groups of 2 and 3 weights, the gate/up pair, the residual and norm pass, the experts' kernels), the tuner choosing:
// a form's way QuadWays + its place, its kernel at DescribedQuadFirst + 16 · the form + the place. IDRAK_HIP_HIDE's
// rows.quads leaves them out.
// For one row of x (a decoding step), each of those of the plain product, the groups of 2 and 3 weights and the gate/up
// pair with its loads issued ahead too (HipBackend.Described.cs's StagedWaysOf): the round's at once and a block ahead,
// way QuadStagedWays + 16 · (1 the round's, 2 a block ahead) + the place, its kernel at DescribedQuadStagedFirst + 16 ·
// (its kind's index · SplitForms + the form) + the place. Offered only where both parts are: rows.quads.ahead, and either
// part's own name (rows.quads; rows.preload or rows.ahead), leaves them out.
internal sealed unsafe partial class HipBackend
{
    /// <summary>Whether IDRAK_HIP_HIDE's "rows.quads" leaves the few-row forms reading a periodic plan 16 bytes at a time out of the stored products' candidates (tests set it).</summary>
    internal static bool RowsQuadsHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "rows.quads");

    // A few-row form's way reading its fields 16 bytes at a time: QuadWays + its place (past every other way); with its
    // loads issued ahead: QuadStagedWays + 16 · the kind (1 the round's, 2 a block ahead) + the place.
    private const int QuadWays = 256, QuadStagedWays = 512;

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "rows.quads.ahead" leaves out the few-row forms reading a periodic plan 16 bytes at a time
    /// with their loads issued ahead (a decoding step's: the round's at once and a block ahead; tests set it).
    /// </summary>
    internal static bool RowsQuadsAheadHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "rows.quads.ahead");

    // Whether `lane` (a slot) is a quads form's with its loads issued ahead.
    private static bool IsQuadStagedLane(int lane) => lane >= DescribedQuadStagedFirst && lane < DescribedTileWideLateLane;

    // Whether `lane` (a slot) is a few-row form's reading its fields 16 bytes at a time.
    private static bool IsQuadLane(int lane) => lane >= DescribedQuadFirst && lane < DescribedQuadStagedFirst;

    // Whether the few-row forms of `plan` are offered reading its fields 16 bytes at a time.
    private static bool QuadsOffered(HipTypePlan? plan) => !RowsQuadsHidden && plan is not null && GcnKernels.DescribedQuadsOffered(plan);

    /// <summary>Tests: how many of the plain product's lanes at <paramref name="m"/> rows over rows of <paramref name="units"/> patterns read the fields 16 bytes at a time, and how many of a group's candidates do.</summary>
    internal static (int Lanes, int Group) QuadLanesForTests(HipTypePlan plan, int m, int units) =>
        (DescribedLanes(plan, m, units).Count(IsQuadLane), GroupCandidates(new DescribedState(), plan, m, units).Count(c => c != Split && c - 1 >= QuadWays));

    /// <summary>
    /// Tests: the plain product's lanes at <paramref name="m"/> rows over rows of <paramref name="units"/> patterns reading
    /// the fields 16 bytes at a time with the round's loads at once and a block ahead, and a group's staged candidates so.
    /// </summary>
    internal static (int Round, int Block, int GroupRound, int GroupBlock) QuadStagedLanesForTests(HipTypePlan plan, int m, int units)
    {
        int[] lanes = DescribedLanes(plan, m, units), group = GroupCandidates(new DescribedState(), plan, m, units, staged: true);
        static int Kind(int lane) => (lane - DescribedQuadStagedFirst) / (16 * SplitForms) + 1;
        static int WayKind(int c) => c - 1 >= QuadStagedWays ? (c - 1 - QuadStagedWays) / 16 : 0;
        return (lanes.Count(l => IsQuadStagedLane(l) && Kind(l) == StagedRound), lanes.Count(l => IsQuadStagedLane(l) && Kind(l) == StagedBlock),
            group.Count(c => c != Split && WayKind(c) == StagedRound), group.Count(c => c != Split && WayKind(c) == StagedBlock));
    }

    // A quads slot's kernel with its loads issued ahead (`rows`, `lanes`: its place's): the plain kernel's, the groups' of
    // 2 and 3 weights or the gate/up pair's, its fields 16 bytes at a time and its loads the round's at once or a block ahead.
    private static GcnKernelSource QuadStagedSource(HipTypePlan plan, int lane, int rows, int lanes)
    {
        int at = lane - DescribedQuadStagedFirst, form = at / 16 % SplitForms, ahead = at / (16 * SplitForms) == 0 ? GcnKernels.RowsAheadRound : GcnKernels.RowsAheadBlock;
        return form switch
        {
            SplitPlain => GcnKernels.DescribedRowsKernel(plan, rows, lanes, quads: true, ahead: ahead),
            < SplitGated => GcnKernels.DescribedManyKernel(plan, rows, lanes, 2 + form - SplitMany, quads: true, ahead: ahead),
            < SplitAddNorm => GcnKernels.DescribedGatedKernel(plan, rows, lanes, form - SplitGated, quads: true, ahead: ahead),
            _ => throw new ArgumentException($"No few-row form {form} reading a periodic plan 16 bytes at a time with its loads issued ahead."),
        };
    }

    // A quads slot's kernel (`rows`, `lanes`: its place's): its form's, reading the fields 16 bytes at a time.
    private static GcnKernelSource QuadSource(HipTypePlan plan, int lane, int rows, int lanes)
    {
        int form = (lane - DescribedQuadFirst) / 16;
        return form switch
        {
            SplitPlain => GcnKernels.DescribedRowsKernel(plan, rows, lanes, quads: true),
            < SplitGated => GcnKernels.DescribedManyKernel(plan, rows, lanes, 2 + form - SplitMany, quads: true),
            < SplitAddNorm => GcnKernels.DescribedGatedKernel(plan, rows, lanes, form - SplitGated, quads: true),
            SplitAddNorm => GcnKernels.DescribedAddNormKernel(plan, rows, lanes, quads: true),
            SplitExperts => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, -1, quads: true),
            _ => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, form - SplitExpertsGated, quads: true),
        };
    }
}
