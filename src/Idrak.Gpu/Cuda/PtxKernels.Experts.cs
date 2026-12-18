// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The mixture-of-experts products over experts kept as stored (Backend.Experts.cs; CudaBackend.Experts.cs): the described
// lane's rows product (DescribedRows with `experts`) over every expert of a launch at once, each block of the grid's z its
// expert's weights from the launch's slots and its rows from the routing's offsets, read where they are (nothing comes back
// to the host, so a decoding step through them is recorded and replayed). The plain product and the gate/up pair's
// act(gate) · up, by the few rows' counts (DescribedRowCounts up to TypedGemvRows' last: a block's chunk of an expert's
// rows), staged and (the plain product) reading the weights where they lie; each expert's rows hold the bits the rows
// product gives over just those rows at the same split.
internal static partial class PtxKernels
{
    /// <summary>
    /// The experts one launch of the experts' rows product takes: each expert's weights are parameters of their own (a slot,
    /// and the up's a slot of its own for the gate/up pair), read by the expert's blocks. A mixture with more experts takes a
    /// launch for each such group.
    /// </summary>
    internal const int ExpertsPerStoredLaunch = 64;

    /// <summary>The experts' rows product's suffix in its kernels' names.</summary>
    internal const string ExpertsSuffix = "_experts";

    // The experts' rows product's parameters after p_x: the offsets, the output; the weights' rows, depth, bytes a row, the
    // split, the launch's first expert (and the activation); then every slot's weight (and the up's).
    private static string ExpertRowsParameters(bool gated)
    {
        var sb = new StringBuilder(gated ? ".param .u64 p_off, .param .u64 p_h" : ".param .u64 p_off, .param .u64 p_y");
        sb.Append(",\n    .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_split, .param .u32 p_first");
        if (gated)
        {
            sb.Append(", .param .u32 p_act");
        }

        for (int slot = 0; slot < ExpertsPerStoredLaunch; slot++)
        {
            sb.Append(CultureInfo.InvariantCulture, $",\n    .param .u64 p_w{slot}");
        }

        if (gated)
        {
            for (int slot = 0; slot < ExpertsPerStoredLaunch; slot++)
            {
                sb.Append(CultureInfo.InvariantCulture, $",\n    .param .u64 p_u{slot}");
            }
        }

        return sb.ToString();
    }

    /// <summary>The experts' module's name of a plan's kernels for rows aligned to <paramref name="align"/> bytes, x read in pairs or not.</summary>
    internal static string ExpertRowsModuleName(DescribedPlan p, int align, bool pairs) => DescribedModuleName(p, align, pairs) + ExpertsSuffix;

    /// <summary>
    /// The experts' module of a plan (CudaBackend.Experts.cs): the rows product over every expert of a launch by the few
    /// rows' counts, staged (role Rows) and, where its shared memory fits, reading the weights where they lie (RowsDirect),
    /// and the gate/up pair's act(gate) · up (RowsGated), each where its shared memory fits <paramref name="sharedLimit"/>;
    /// its copies as <see cref="DescribedRowsModule"/>'s float product's (cp.async where <paramref name="features"/> has it).
    /// None where the rows product does not read the plan.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) ExpertRowsModule(PtxHeader header, DescribedPlan p, int align, bool pairs, int sharedLimit, CudaFeatures features)
    {
        if (p.RowsReason is not null)
        {
            return ([], "");
        }

        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            var sb = new StringBuilder(t_asyncCopy ? $".version {header.Version("7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n" : $".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n");
            int words = DescribedModuleTables(sb, p);
            var kernels = new List<DescribedKernel>();
            int start = sb.Length;
            for (int r = 0; r < DescribedRowCounts.Length && DescribedRowCounts[r] <= TypedGemvRows[^1]; r++)
            {
                int rows = DescribedRowCounts[r];
                foreach (var (epilogue, direct, role) in (ReadOnlySpan<(Epilogue, bool, DescribedRole)>)[(Epilogue.None, false, DescribedRole.Rows),
                    (Epilogue.None, true, DescribedRole.RowsDirect), (Epilogue.Gated, false, DescribedRole.RowsGated)])
                {
                    int shared = DescribedRowsShared(p, align, rows, epilogue, direct);
                    if (shared > sharedLimit)
                    {
                        continue;
                    }

                    DescribedRows(sb, p, align, pairs, rows, words, epilogue: epilogue, direct: direct, experts: true);
                    kernels.Add(Declared(sb, start, DescribedRowsName(p, align, pairs, rows) + EpilogueSuffix(epilogue) + (direct ? "_direct" : "") + ExpertsSuffix, role, r, shared));
                    start = sb.Length;
                }
            }

            return ([.. kernels], sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }
}
