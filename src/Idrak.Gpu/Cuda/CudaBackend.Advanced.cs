// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// Host-side launches for the kernels in PtxKernels.Advanced.cs.
internal sealed unsafe partial class CudaBackend
{
    private readonly Dictionary<string, IntPtr> _kernels;

    private IntPtr K(string name) => _kernels[name];

    private static ulong Pn(Storage? s) => s is null ? 0UL : P(s);

    public override void SoftmaxKernel(Storage x, Storage y, int rows, int cols, bool log) =>
        LaunchRows(K("softmax_f32"), rows, P(x), P(y), U(cols), U(log ? 1 : 0), U(rows));

    public override void SoftmaxBackwardKernel(Storage y, Storage dy, Storage dx, int rows, int cols, bool log) =>
        LaunchRows(K("softmax_bwd_f32"), rows, P(y), P(dy), P(dx), U(cols), U(log ? 1 : 0), U(rows));

    public override void ArgMaxKernel(Storage x, Storage y, int rows, int cols) =>
        LaunchRows(K("argmax_f32"), rows, P(x), P(y), U(cols), U(rows));

    public override void LogSoftmaxTopKKernel(Storage x, Storage values, Storage indices, int rows, int cols, int k) =>
        LaunchRows(K("log_softmax_topk_f32"), rows, P(x), P(values), P(indices), U(cols), U(k), U(rows));

    public override void ClassMatchKernel(Storage predictions, Storage targets, Storage y, int rows, int cols, float threshold) =>
        LaunchRows(K("class_match_f32"), rows, P(predictions), P(targets), P(y), U(cols), F(threshold), U(rows));

    // A group of at least two chunks (PtxKernels.GroupChunk elements; sizes alone decide) runs split: a block per chunk of
    // every group writes its partial result to scratch, then a block per group combines its chunks in chunk order, so a
    // few large groups (batch norm's channels over N·H·W) fill the device (rule 81). Smaller groups take one block each.
    private static bool GroupSplit(int outer, int groups, int inner, out int chunks)
    {
        long m = (long)outer * inner;
        chunks = (int)Math.Min((m + PtxKernels.GroupChunk - 1) / PtxKernels.GroupChunk, int.MaxValue);
        return groups > 0 && m >= 2L * PtxKernels.GroupChunk && m <= int.MaxValue && (long)chunks * groups <= int.MaxValue / 2;
    }

    public override void NormStatsKernel(Storage x, Storage mean, Storage variance, Storage invStd, int outer, int groups, int inner, float eps)
    {
        if (groups <= 0)
        {
            return;
        }

        if (!GroupSplit(outer, groups, inner, out int chunks))
        {
            Launch(K("norm_stats_f32"), (uint)groups, 1, (uint)_shapes.BlockSize, 1,
                P(x), P(mean), P(variance), P(invStd), U(outer), U(groups), U(inner), F(eps));
            return;
        }

        // Each chunk's mean and sum of squares around it, then their merge per group (no E[x²] − E[x]²).
        int blocks = chunks * groups;
        var part = Allocate(2 * blocks, zeroed: false);
        try
        {
            Launch(K("norm_stats_part_f32"), (uint)blocks, 1, PtxKernels.GroupThreads, 1, P(x), P(part), U(outer), U(groups), U(inner), U(chunks));
            Launch(K("norm_stats_final_f32"), (uint)groups, 1, PtxKernels.GroupThreads, 1,
                P(part), P(mean), P(variance), P(invStd), U(outer), U(groups), U(inner), U(chunks), F(eps));
        }
        finally
        {
            part.Release();                                                    // reused in stream order
        }
    }

    public override void NormApplyKernel(Storage x, Storage mean, Storage invStd, Storage y, int outer, int groups, int inner)
    {
        int n = outer * groups * inner;
        Launch1D(K("norm_apply_f32"), n, P(x), P(mean), P(invStd), P(y), U(groups), U(inner), U(n));
    }

    public override void NormBackwardKernel(Storage dxhat, Storage xhat, Storage sum1, Storage sum2, Storage invStd, Storage dx, int outer, int groups, int inner)
    {
        int n = outer * groups * inner;
        Launch1D(K("norm_bwd_f32"), n, P(dxhat), P(xhat), P(sum1), P(sum2), P(invStd), P(dx), U(groups), U(inner), F(outer * inner), U(n));
    }

    public override void GroupScaleShiftKernel(Storage x, Storage? scale, Storage? shift, Storage y, int n, int groups, int inner, bool accumulate)
    {
        int flags = (scale is null ? 0 : 1) | (shift is null ? 0 : 2) | (accumulate ? 4 : 0);
        Launch1D(K("group_scale_shift_f32"), n, P(x), Pn(scale), Pn(shift), P(y), U(groups), U(inner), U(flags), U(n));
    }

    public override void WeightNormKernel(Storage gain, Storage direction, Storage weight, int rows, int columns) =>
        LaunchRows(K("weight_norm_f32"), rows, P(gain), P(direction), P(weight), U(columns), U(rows));

    public override void WeightNormBackwardKernel(Storage gain, Storage direction, Storage dweight, Storage? dgain, Storage? ddirection, int rows, int columns)
    {
        int flags = (dgain is null ? 0 : 1) | (ddirection is null ? 0 : 2);
        if (flags == 0)
        {
            return;
        }

        LaunchRows(K("weight_norm_bwd_f32"), rows, P(gain), P(direction), P(dweight), P(dgain ?? gain), P(ddirection ?? direction), U(columns), U(flags), U(rows));
    }

    public override void GroupReduceKernel(Storage a, Storage? b, Storage sumA, Storage? sumAB, int outer, int groups, int inner)
    {
        if (groups <= 0)
        {
            return;
        }

        bool hasB = b is not null && sumAB is not null;
        if (!GroupSplit(outer, groups, inner, out int chunks))
        {
            Launch(K("group_reduce_f32"), (uint)groups, 1, (uint)_shapes.BlockSize, 1,
                P(a), hasB ? P(b!) : P(a), P(sumA), hasB ? P(sumAB!) : P(sumA), U(outer), U(groups), U(inner), U(hasB ? 1 : 0));
            return;
        }

        // Each chunk's Σ a and Σ a·b, then each group's chunks added in order to sumA and sumAB.
        int blocks = chunks * groups;
        var part = Allocate(2 * blocks, zeroed: false);
        try
        {
            Launch(K("group_reduce_part_f32"), (uint)blocks, 1, PtxKernels.GroupThreads, 1,
                P(a), hasB ? P(b!) : P(a), P(part), U(outer), U(groups), U(inner), U(chunks), U(hasB ? 1 : 0));
            Launch(K("group_reduce_final_f32"), (uint)groups, 1, PtxKernels.GroupThreads, 1,
                P(part), P(sumA), hasB ? P(sumAB!) : P(sumA), U(groups), U(chunks), U(hasB ? 1 : 0));
        }
        finally
        {
            part.Release();                                                    // reused in stream order
        }
    }

    public override void InvSqrtKernel(Storage x, Storage y, int n, float eps) =>
        Launch1D(K("inv_sqrt_f32"), n, P(x), P(y), F(eps), U(n));

    public override void GatherBFloat16Kernel(Storage packed, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        int n = count * dim;
        Launch1D(K("gather_bf16_f32"), n, P(packed), P(indices), P(y), U(dim), U(vocabulary - 1), U((dim + 1) / 2), U(n));
    }

    public override void GatherBFloat16ColumnsKernel(Storage packed, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        int n = count * dim;
        Launch1D(K("gather_bf16_cols_f32"), n, P(packed), P(indices), P(y), U(dim), U(vocabulary - 1), U((vocabulary + 1) / 2), U(n));
    }

    public override void GatherKernel(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        int n = count * dim;
        Launch1D(K("gather_f32"), n, P(table), P(indices), P(y), U(dim), U(vocabulary - 1), U(n));
    }

    // The conversions on the device (no host round trip, recordable in a graph), as Vulkan's and HIP's: the index ones
    // between float32 and int32, and float32 to and from bfloat16 and float16, bit for bit the CPU's, NaNs included
    // (PtxKernels.Conversions.cs); any other pair takes the host fallback (which checks every value).
    public override void ConvertElementsKernel(Storage source, Storage destination)
    {
        var (from, to) = (source.ElementType, destination.ElementType);
        string? kernel = DeviceConversions.Kernel(from, to);
        long n = source.ElementCount;
        if (kernel is null || n != destination.ElementCount || n > int.MaxValue)
        {
            base.ConvertElementsKernel(source, destination);
            return;
        }

        int count = (int)n;
        if (count == 0)
        {
            return;
        }

        if (DeviceConversions.Narrows(kernel))
        {
            int words = (count + 1) / 2;                                       // a thread per word of two 16-bit values
            Launch1D(K(kernel), words, P(source), P(destination), U(count), U(words));
            return;
        }

        Launch1D(K(kernel), count, P(source), P(destination), U(count));
    }

    public override void OneHotKernel(Storage indices, Storage y, int count, int classes)
    {
        int n = count * classes;
        Launch1D(K("one_hot_f32"), n, P(indices), P(y), U(classes), U(classes - 1), U(n));
    }

    // Each id's rows added in position order (rule 86): the positions linked id by id, then each chain walked by its head.
    public override void ScatterAddKernel(Storage dy, Storage indices, Storage dtable, int count, int dim, int vocabulary)
    {
        if (count == 0 || dim == 0)
        {
            return;
        }

        var chain = Allocate(count, zeroed: false);
        try
        {
            Launch1D(K("scatter_chain_u32"), count, P(indices), P(chain), U(count), U(vocabulary - 1), U(count));
            int n = count * dim;
            Launch1D(K("scatter_walk_f32"), n, P(dy), P(chain), P(indices), P(dtable), U(dim), U(vocabulary - 1), U(count), U(n));
        }
        finally
        {
            chain.Release();                                                   // reused in stream order
        }
    }

    private void LaunchPatches(string kernel, Storage a, Storage b, in ConvGeometry g)
    {
        int n = g.Positions * g.PatchSize;
        Launch1D(K(kernel), n, P(a), P(b),
            U(g.C), U(g.H), U(g.W), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW),
            U(g.OW), U(g.PatchSize), U(g.KH * g.KW), U(g.OH * g.OW), U(g.DH), U(g.DW), U(n));
    }

    public override void Im2ColKernel(Storage x, Storage cols, in ConvGeometry g) => LaunchPatches("im2col_f32", x, cols, g);

    // A gather over dx's elements (each adds the column entries that read it, in a fixed order: rule 86).
    public override void Col2ImKernel(Storage dcols, Storage dx, in ConvGeometry g)
    {
        int n = g.N * g.C * g.H * g.W;
        Launch1D(K("col2im_f32"), n, P(dcols), P(dx),
            U(g.C), U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW), U(g.PatchSize), U(g.DH), U(g.DW), U(n));
    }

    public override void MaxPoolKernel(Storage x, Storage y, Storage argmax, in ConvGeometry g)
    {
        int n = g.N * g.C * g.OH * g.OW;
        Launch1D(K("maxpool_f32"), n, P(x), P(y), P(argmax),
            U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OW), U(g.OH * g.OW), U(n));
    }

    public override void MaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, int count) =>
        Launch1D(K("maxpool_bwd_f32"), count, P(dy), P(argmax), P(dx), U(count));

    // A gather over dx's elements (each adds the gradients of the windows whose maximum it is, in output order: rule 86).
    public override void MaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, in ConvGeometry g)
    {
        int n = g.N * g.C * g.H * g.W;
        Launch1D(K("maxpool_bwd_gather_f32"), n, P(dy), P(argmax), P(dx),
            U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW), U(n));
    }

    public override void PermuteKernel(Storage x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
    {
        const int R = PtxKernels.MaxPermuteRank;
        if (outShape.Length > R)
        {
            throw new NotSupportedException($"Permute supports at most {R} dimensions on CUDA.");
        }

        LaunchPermute(P(x), y, outShape, inStrides, accumulate);
    }

    /// <summary>A strided view made contiguous: the permutations' kernel, whose strides may be any, from the view's first element.</summary>
    public override void StridedCopyKernel(Storage x, long offset, ReadOnlySpan<int> shape, ReadOnlySpan<long> strides, Storage y)
    {
        Span<int> sizes = stackalloc int[PtxKernels.MaxPermuteRank], steps = stackalloc int[PtxKernels.MaxPermuteRank];
        int rank = StridedShapes.Merge(shape, strides, offset, sizes, steps, out int count);
        if (rank < 0)
        {
            base.StridedCopyKernel(x, offset, shape, strides, y);
        }
        else if (count > 0)
        {
            LaunchPermute(P(x) + ((ulong)offset * sizeof(float)), y, sizes[..rank], steps[..rank], accumulate: false);
        }
    }

    private void LaunchPermute(ulong x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
    {
        // Right-align the dimensions; unused leading slots have size 1 and stride 0.
        const int R = PtxKernels.MaxPermuteRank;
        Span<ulong> args = stackalloc ulong[2 + 2 * R + 2];
        int pad = R - outShape.Length, n = 1;
        args[0] = x;
        args[1] = P(y);
        for (int d = 0; d < R; d++)
        {
            int size = d < pad ? 1 : outShape[d - pad];
            args[2 + d] = (uint)size;
            args[2 + R + d] = d < pad ? 0UL : (uint)inStrides[d - pad];
            n *= size;
        }

        args[2 + 2 * R] = accumulate ? 1UL : 0UL;
        args[3 + 2 * R] = (uint)n;
        Launch1D(K("permute_f32"), n, args);
    }

    public override void Copy2D(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        int n = rows * cols;
        Launch1D(K("copy2d_f32"), n, P(src), P(dst), U(srcOffset), U(srcStride), U(dstOffset), U(dstStride), U(cols), U(accumulate ? 1 : 0), U(n));
    }

    public override void SumAxisKernel(Storage x, Storage y, int outer, int dim, int inner, float scale, bool accumulate)
    {
        if (inner == 1 && dim >= PtxKernels.WarpLanes && (long)outer * PtxKernels.WarpLanes <= int.MaxValue)
        {
            // A row sum: one warp a row reads coalesced, where the thread-per-output kernel reads each row serially.
            int lanes = outer * PtxKernels.WarpLanes;
            Launch1D(K("sum_axis_rows_f32"), lanes, P(x), P(y), U(dim), F(scale), U(accumulate ? 1 : 0), U(lanes));
            return;
        }

        int n = outer * inner;
        Launch1D(K("sum_axis_f32"), n, P(x), P(y), U(dim), U(inner), F(scale), U(accumulate ? 1 : 0), U(n));
    }

    public override void BroadcastAxisKernel(Storage dy, Storage dx, int outer, int dim, int inner, float scale)
    {
        int n = outer * dim * inner;
        Launch1D(K("broadcast_axis_f32"), n, P(dy), P(dx), U(dim * inner), U(inner), F(scale), U(n));
    }
}
