// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// Host-side launches for the kernels in PtxKernels.Advanced.cs.
internal sealed unsafe partial class CudaBackend
{
    // The main module's kernels the backend launches by name of field (made once as the module loads).
    private readonly MainKernels _k;

    private static ulong Pn(Storage? s) => s is null ? 0UL : P(s);

    public override void SoftmaxKernel(Storage x, Storage y, int rows, int cols, bool log) =>
        LaunchRows(_k.SoftmaxF32, rows, P(x), P(y), U(cols), U(log ? 1 : 0), U(rows));

    public override void SoftmaxBackwardKernel(Storage y, Storage dy, Storage dx, int rows, int cols, bool log) =>
        LaunchRows(_k.SoftmaxBwdF32, rows, P(y), P(dy), P(dx), U(cols), U(log ? 1 : 0), U(rows));

    public override void ArgMaxKernel(Storage x, Storage y, int rows, int cols) =>
        LaunchRows(_k.ArgmaxF32, rows, P(x), P(y), U(cols), U(rows));

    // The kernel writes int32 columns: float32 or 64-bit ones are the host's (Backend.IndexWords), as HIP's.
    [ReadsStored(nameof(indices))]
    public override void LogSoftmaxTopKKernel(Storage x, Storage values, Storage indices, int rows, int cols, int k)
    {
        if (!IndexWords(indices))
        {
            base.LogSoftmaxTopKKernel(x, values, indices, rows, cols, k);
            return;
        }

        LaunchRows(_k.LogSoftmaxTopkF32, rows, P(x), P(values), P(indices), U(cols), U(k), U(rows));
    }

    public override void ClassMatchKernel(Storage predictions, Storage targets, Storage y, int rows, int cols, float threshold) =>
        LaunchRows(_k.ClassMatchF32, rows, P(predictions), P(targets), P(y), U(cols), F(threshold), U(rows));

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
            Launch(_k.NormStatsF32, (uint)groups, 1, (uint)_shapes.BlockSize, 1,
                P(x), P(mean), P(variance), P(invStd), U(outer), U(groups), U(inner), F(eps));
            return;
        }

        // Each chunk's mean and sum of squares around it, then their merge per group (no E[x²] − E[x]²).
        int blocks = chunks * groups;
        var part = Allocate(2 * blocks, zeroed: false);
        try
        {
            Launch(_k.NormStatsPartF32, (uint)blocks, 1, PtxKernels.GroupThreads, 1, P(x), P(part), U(outer), U(groups), U(inner), U(chunks));
            Launch(_k.NormStatsFinalF32, (uint)groups, 1, PtxKernels.GroupThreads, 1,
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
        Launch1D(_k.NormApplyF32, n, P(x), P(mean), P(invStd), P(y), U(groups), U(inner), U(n));
    }

    public override void NormBackwardKernel(Storage dxhat, Storage xhat, Storage sum1, Storage sum2, Storage invStd, Storage dx, int outer, int groups, int inner)
    {
        int n = outer * groups * inner;
        Launch1D(_k.NormBwdF32, n, P(dxhat), P(xhat), P(sum1), P(sum2), P(invStd), P(dx), U(groups), U(inner), F(outer * inner), U(n));
    }

    [ReadsStored(nameof(scale), nameof(shift))]
    public override void GroupScaleShiftKernel(Storage x, Storage? scale, Storage? shift, Storage y, int n, int groups, int inner, bool accumulate)
    {
        int flags = (scale is null ? 0 : 1) | (shift is null ? 0 : 2) | (accumulate ? 4 : 0);
        if (StoredPair(scale, shift) is { } stored)
        {
            // A scale or shift kept as stored (a transposed convolution's bias, a flow's shift): its type's kernel, each
            // read through its type (or float32's words), else the host's.
            if (stored.Loaded)
            {
                Launch1D(stored.GroupScale, n, P(x), Pn(scale), Pn(shift), P(y), U(groups), U(inner), U(flags | StoredFlags(scale, shift)), U(n));
            }
            else
            {
                base.GroupScaleShiftKernel(x, scale, shift, y, n, groups, inner, accumulate);
            }

            return;
        }

        Launch1D(_k.GroupScaleShiftF32, n, P(x), Pn(scale), Pn(shift), P(y), U(groups), U(inner), U(flags), U(n));
    }

    public override void WeightNormKernel(Storage gain, Storage direction, Storage weight, int rows, int columns) =>
        LaunchRows(_k.WeightNormF32, rows, P(gain), P(direction), P(weight), U(columns), U(rows));

    public override void WeightNormBackwardKernel(Storage gain, Storage direction, Storage dweight, Storage? dgain, Storage? ddirection, int rows, int columns)
    {
        int flags = (dgain is null ? 0 : 1) | (ddirection is null ? 0 : 2);
        if (flags == 0)
        {
            return;
        }

        LaunchRows(_k.WeightNormBwdF32, rows, P(gain), P(direction), P(dweight), P(dgain ?? gain), P(ddirection ?? direction), U(columns), U(flags), U(rows));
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
            Launch(_k.GroupReduceF32, (uint)groups, 1, (uint)_shapes.BlockSize, 1,
                P(a), hasB ? P(b!) : P(a), P(sumA), hasB ? P(sumAB!) : P(sumA), U(outer), U(groups), U(inner), U(hasB ? 1 : 0));
            return;
        }

        // Each chunk's Σ a and Σ a·b, then each group's chunks added in order to sumA and sumAB.
        int blocks = chunks * groups;
        var part = Allocate(2 * blocks, zeroed: false);
        try
        {
            Launch(_k.GroupReducePartF32, (uint)blocks, 1, PtxKernels.GroupThreads, 1,
                P(a), hasB ? P(b!) : P(a), P(part), U(outer), U(groups), U(inner), U(chunks), U(hasB ? 1 : 0));
            Launch(_k.GroupReduceFinalF32, (uint)groups, 1, PtxKernels.GroupThreads, 1,
                P(part), P(sumA), hasB ? P(sumAB!) : P(sumA), U(groups), U(chunks), U(hasB ? 1 : 0));
        }
        finally
        {
            part.Release();                                                    // reused in stream order
        }
    }

    public override void InvSqrtKernel(Storage x, Storage y, int n, float eps) =>
        Launch1D(_k.InvSqrtF32, n, P(x), P(y), F(eps), U(n));

    [ReadsStored(nameof(table), nameof(indices))]
    public override void GatherKernel(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        if (!IndexWords(indices) && FloatIds(indices) && count > 0)
        {
            GatherFloatIds(table, indices, y, count, dim, vocabulary);     // float32 ids: made int32 words here, any table
            return;
        }

        if (table.Typed && table.Type.Native != NativeKind.Float32)
        {
            // A table stored as its type: its rows read through the type by the described lane, else the host's described read.
            if (!RunDescribedGather(table, indices, y, count, dim, vocabulary))
            {
                base.GatherKernel(table, indices, y, count, dim, vocabulary);
            }

            return;
        }

        if (!IndexWords(indices))
        {
            base.GatherKernel(table, indices, y, count, dim, vocabulary);  // gather_f32 reads int32 words: a 64-bit index, the host's
            return;
        }

        int n = count * dim;
        Launch1D(_k.GatherF32, n, P(table), P(indices), P(y), U(dim), U(vocabulary - 1), U(n));
    }

    // Whether ids are float32 values (a float tensor's: a public form of Gather's ids).
    private static bool FloatIds(Storage indices) => !indices.Typed || indices.Type.Native == NativeKind.Float32;

    // float32 values' indices as int32 words on the device (index_words_f32: truncated toward zero, NaN as -1, saturating),
    // as the CPU reads them; another pair of types, the host's.
    internal override void MakeIndexWords(Storage values, Storage words, int n)
    {
        if (n > 0 && FloatIds(values) && IndexWords(words))
        {
            Launch1D(_k.IndexWordsF32, n, P(values), P(words), U(n));
            return;
        }

        base.MakeIndexWords(values, words, n);
    }

    // Gather over float32 ids on the device, as the CPU's gather reads them: the ids made int32 words as the CPU reads an
    // index (index_words_f32: truncated toward zero, NaN as -1, saturating; where a Copy would round),
    // the gather over the words, then the rows whose id the CPU reads as outside the table (NaN, -1 or below, the vocabulary
    // or past it: its zero rows) made zeros, where the device's gather over a word clamps it into the table.
    private void GatherFloatIds(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
        try
        {
            MakeIndexWords(indices, words, count);
            GatherKernel(table, words, y, count, dim, vocabulary);
            int n = count * dim;
            Launch1D(_k.GatherOutsideZeroF32, n, P(indices), P(words), P(y), U(dim), U(vocabulary), U(n));
        }
        finally
        {
            words.Release();                                                  // reused in stream order
        }
    }

    // One-hot rows over int32 index words; float32 ids (a float tensor's labels) made words on the device first, as the CPU
    // reads an index (index_words_f32). An id outside the classes gives a zero row, as the CPU's. Another index type, the host's.
    [ReadsStored(nameof(indices))]
    public override void OneHotKernel(Storage indices, Storage y, int count, int classes)
    {
        if (!IndexWords(indices) && FloatIds(indices) && count > 0)
        {
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
            try
            {
                MakeIndexWords(indices, words, count);
                OneHotKernel(words, y, count, classes);
            }
            finally
            {
                words.Release();                                              // reused in stream order
            }

            return;
        }

        if (!IndexWords(indices))
        {
            base.OneHotKernel(indices, y, count, classes);
            return;
        }

        int n = count * classes;
        Launch1D(_k.OneHotF32, n, P(indices), P(y), U(classes), U(classes - 1), U(n));
    }

    // Each id's rows added in position order (rule 86): the positions linked id by id, then each chain walked by its head;
    // an id outside the table adds nothing, as the CPU's.
    [ReadsStored(nameof(indices))]
    public override void ScatterAddKernel(Storage dy, Storage indices, Storage dtable, int count, int dim, int vocabulary)
    {
        if (count == 0 || dim == 0)
        {
            return;
        }

        if (!IndexWords(indices) && FloatIds(indices) && count > 0)
        {
            // float32 ids (a float tensor's): made int32 words on the device first, as the CPU reads an index
            // (index_words_f32: truncated toward zero, NaN as -1, an id outside the table then adding nothing).
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
            try
            {
                MakeIndexWords(indices, words, count);
                ScatterAddKernel(dy, words, dtable, count, dim, vocabulary);
            }
            finally
            {
                words.Release();                                              // reused in stream order
            }

            return;
        }

        if (!IndexWords(indices))
        {
            base.ScatterAddKernel(dy, indices, dtable, count, dim, vocabulary);    // a 64-bit index, the host's
            return;
        }

        var chain = Allocate(count, zeroed: false);
        try
        {
            Launch1D(_k.ScatterChainU32, count, P(indices), P(chain), U(count), U(vocabulary - 1), U(count));
            int n = count * dim;
            Launch1D(_k.ScatterWalkF32, n, P(dy), P(chain), P(indices), P(dtable), U(dim), U(vocabulary - 1), U(count), U(n));
        }
        finally
        {
            chain.Release();                                                   // reused in stream order
        }
    }

    private void LaunchPatches(CudaFunction kernel, Storage a, Storage b, in ConvGeometry g)
    {
        int n = g.Positions * g.PatchSize;
        Launch1D(kernel, n, P(a), P(b),
            U(g.C), U(g.H), U(g.W), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW),
            U(g.OW), U(g.PatchSize), U(g.KH * g.KW), U(g.OH * g.OW), U(g.DH), U(g.DW), U(n));
    }

    public override void Im2ColKernel(Storage x, Storage cols, in ConvGeometry g) => LaunchPatches(_k.Im2colF32, x, cols, g);

    // A gather over dx's elements (each adds the column entries that read it, in a fixed order: rule 86).
    public override void Col2ImKernel(Storage dcols, Storage dx, in ConvGeometry g)
    {
        int n = g.N * g.C * g.H * g.W;
        Launch1D(_k.Col2imF32, n, P(dcols), P(dx),
            U(g.C), U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW), U(g.PatchSize), U(g.DH), U(g.DW), U(n));
    }

    public override void MaxPoolKernel(Storage x, Storage y, Storage argmax, in ConvGeometry g)
    {
        int n = g.N * g.C * g.OH * g.OW;
        Launch1D(_k.MaxpoolF32, n, P(x), P(y), P(argmax),
            U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OW), U(g.OH * g.OW), U(n));
    }

    public override void MaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, int count) =>
        Launch1D(_k.MaxpoolBwdF32, count, P(dy), P(argmax), P(dx), U(count));

    // A gather over dx's elements (each adds the gradients of the windows whose maximum it is, in output order: rule 86).
    public override void MaxPoolBackwardKernel(Storage dy, Storage argmax, Storage dx, in ConvGeometry g)
    {
        int n = g.N * g.C * g.H * g.W;
        Launch1D(_k.MaxpoolBwdGatherF32, n, P(dy), P(argmax), P(dx),
            U(g.H), U(g.W), U(g.KH), U(g.KW), U(g.SH), U(g.SW), U(g.PH), U(g.PW), U(g.OH), U(g.OW), U(n));
    }

    // A permutation on permute_f32; an operand kept as stored that its words would not give (CpuBackend.PermutesWords) the
    // host's, which reads it through its type, never its words as floats.
    [ReadsStored(nameof(x), nameof(y))]
    public override void PermuteKernel(Storage x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
    {
        if (!Idrak.Abstraction.Devices.Cpu.CpuBackend.PermutesWords(x, y, accumulate))
        {
            base.PermuteKernel(x, y, outShape, inStrides, accumulate);
            return;
        }

        const int R = PtxKernels.MaxPermuteRank;
        if (outShape.Length > R)
        {
            throw new NotSupportedException($"Permute supports at most {R} dimensions on CUDA.");
        }

        // Right-align the dimensions; unused leading slots have size 1 and stride 0.
        Span<ulong> args = stackalloc ulong[2 + 2 * R + 2];
        int pad = R - outShape.Length, n = 1;
        args[0] = P(x);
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
        Launch1D(_k.PermuteF32, n, args);
    }

    protected override void Copy2DOnDevice(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        int n = rows * cols;
        Launch1D(_k.Copy2dF32, n, P(src), P(dst), U(srcOffset), U(srcStride), U(dstOffset), U(dstStride), U(cols), U(accumulate ? 1 : 0), U(n));
    }

    public override void SumAxisKernel(Storage x, Storage y, int outer, int dim, int inner, float scale, bool accumulate)
    {
        if (inner == 1 && dim >= PtxKernels.WarpLanes && (long)outer * PtxKernels.WarpLanes <= int.MaxValue)
        {
            // A row sum: one warp a row reads coalesced, where the thread-per-output kernel reads each row serially.
            int lanes = outer * PtxKernels.WarpLanes;
            Launch1D(_k.SumAxisRowsF32, lanes, P(x), P(y), U(dim), F(scale), U(accumulate ? 1 : 0), U(lanes));
            return;
        }

        int n = outer * inner;
        Launch1D(_k.SumAxisF32, n, P(x), P(y), U(dim), U(inner), F(scale), U(accumulate ? 1 : 0), U(n));
    }

    public override void BroadcastAxisKernel(Storage dy, Storage dx, int outer, int dim, int inner, float scale)
    {
        int n = outer * dim * inner;
        Launch1D(_k.BroadcastAxisF32, n, P(dy), P(dx), U(dim * inner), U(inner), F(scale), U(n));
    }
}
