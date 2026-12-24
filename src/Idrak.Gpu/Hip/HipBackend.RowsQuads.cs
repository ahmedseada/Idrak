// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// The few-row forms reading a periodic plan 16 bytes at a time (GcnKernels.RowsQuads.cs: their fields in runs of four
// words, the row's factors once a weight), ways of their own beside each few-row way of every form (the plain product,
// the groups of 2 and 3 weights, the gate/up pair, the residual and norm pass, the experts' kernels), the tuner choosing:
// a form's way QuadWays + its place, its kernel at DescribedQuadFirst + 16 · the form + the place. IDRAK_HIP_HIDE's
// rows.quads leaves them out.
internal sealed unsafe partial class HipBackend
{
    /// <summary>Whether IDRAK_HIP_HIDE's "rows.quads" leaves the few-row forms reading a periodic plan 16 bytes at a time out of the stored products' candidates (tests set it).</summary>
    internal static bool RowsQuadsHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "rows.quads");

    // A few-row form's way reading its fields 16 bytes at a time: QuadWays + its place (past every other way).
    private const int QuadWays = 256;

    // Whether `lane` (a slot) is a few-row form's reading its fields 16 bytes at a time.
    private static bool IsQuadLane(int lane) => lane >= DescribedQuadFirst;

    // Whether the few-row forms of `plan` are offered reading its fields 16 bytes at a time.
    private static bool QuadsOffered(HipTypePlan? plan) => !RowsQuadsHidden && plan is not null && GcnKernels.DescribedQuadsOffered(plan);

    /// <summary>Tests: how many of the plain product's lanes at <paramref name="m"/> rows over rows of <paramref name="units"/> patterns read the fields 16 bytes at a time, and how many of a group's candidates do.</summary>
    internal static (int Lanes, int Group) QuadLanesForTests(HipTypePlan plan, int m, int units) =>
        (DescribedLanes(plan, m, units).Count(IsQuadLane), GroupCandidates(new DescribedState(), plan, m, units).Count(c => c != Split && c - 1 >= QuadWays));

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
