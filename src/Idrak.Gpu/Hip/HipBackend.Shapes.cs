// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// HIP's shape operations on its own GCN kernels (GcnKernels.Shapes.cs), where CUDA overrides them and with CUDA's
// arguments: the key/value cache write, the decoder mask, the gather, the permute (and on it the strided copy of
// Backend.StridedCopy, an expand's broadcast) and the adding strided copy (the plain one stays the runtime's 2-D copy,
// HipBackend.cs). Each
// kernel walks its elements grid-stride, one a work-item, so its grid fills the device as an element-wise launch's does
// (PointwiseBlocks over the elements, rule 81); each launch is labelled for --profile with its kernel, its count and its
// floating-point operations (Cost). The host fallback takes over when the kernels are unavailable or a buffer the kernel
// indexes holds 2^30 floats or more (its 32-bit byte offsets), as it does for every operation without a kernel.
internal sealed unsafe partial class HipBackend
{
    // A shape kernel, or null when the kernels are unavailable.
    private GcnFunction? ShapeKernel(GcnKernelRef kernel) => Gcn(kernel);

    /// <summary>The blocks a one-element-a-work-item launch over <paramref name="n"/> elements takes: an element-wise launch's grid for as many work-items.</summary>
    internal uint ShapeBlocks(long n) => PointwiseBlocks(4 * n);

    // Launches a shape kernel over n > 0 work-items, labelled for the profile.
    private void LaunchShape(GcnFunction function, int n, double flops, params ReadOnlySpan<ulong> values)
    {
        if (n <= 0)
        {
            return;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {n}"), flops);
        }

        LaunchKernel(function, ShapeBlocks(n), 1, values);
    }

    // Whether every count stays below the kernels' 2^30 floats.
    private static bool ShapeFits(long a, long b = 0, long c = 0) =>
        a < GcnKernels.ShapeMostElements && b < GcnKernels.ShapeMostElements && c < GcnKernels.ShapeMostElements;

    public override void KeyValueWriteKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim)
    {
        long n = (long)heads * steps * dim;
        if (dim <= 0 || steps <= 0 || !ShapeFits(n, (long)heads * capacity * dim) || ShapeKernel(Kernel.KvWriteF32) is not { } f)
        {
            base.KeyValueWriteKernel(source, cache, position, heads, steps, capacity, dim);
            return;
        }

        LaunchShape(f, (int)n, 0, P(source), P(cache), P(position), U(steps * dim), U(capacity * dim), U(dim), U((int)n));
    }

    public override void DecoderMaskKernel(Storage position, Storage mask, int rows, int capacity)
    {
        long n = (long)rows * capacity;
        if (capacity <= 0 || !ShapeFits(n) || ShapeKernel(Kernel.DecoderMaskF32) is not { } f)
        {
            base.DecoderMaskKernel(position, mask, rows, capacity);
            return;
        }

        LaunchShape(f, (int)n, 0, P(position), P(mask), U(capacity), U((int)n));
    }

    [ReadsStored(nameof(table), nameof(indices))]
    public override void GatherKernel(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        long n = (long)count * dim;
        if (table.Typed && table.Type.Native != NativeKind.Float32 && DescribedGather(table, indices, y, count, dim, vocabulary))
        {
            return;                                 // a table kept as its type: read by its description (HipBackend.Described.cs)
        }

        // gather_f32 reads float32 rows and int32 index words (an index outside the table gives a row of zeros, the CPU's):
        // a table stored as its type the described gather does not take, and ids of a 64-bit type, are read on the host.
        if (dim <= 0 || vocabulary <= 0 || table.Typed && table.Type.Native != NativeKind.Float32 || !IndexWords(indices) && !FloatIds(indices)
            || !ShapeFits(n, (long)vocabulary * dim) || ShapeKernel(Kernel.GatherF32) is not { } f)
        {
            base.GatherKernel(table, indices, y, count, dim, vocabulary);
            return;
        }

        if (!IndexWords(indices) && count > 0)
        {
            // float32 ids: made int32 words first, as the CPU reads an index (index_words_f32), then gathered over the words.
            var words = IndexWordsOf(indices, count);
            try
            {
                LaunchShape(f, (int)n, 0, P(table), P(words), P(y), U(dim), U(vocabulary - 1), U((int)n));
            }
            finally
            {
                words.Release();                                                // reused in stream order
            }

            return;
        }

        LaunchShape(f, (int)n, 0, P(table), P(indices), P(y), U(dim), U(vocabulary - 1), U((int)n));
    }

    // Whether ids are float32 values (a float tensor's: a public form of the index operations' ids).
    private static bool FloatIds(Storage indices) => !indices.Typed || indices.Type.Native == NativeKind.Float32;

    // float32 values' indices as int32 words on the device (index_words_f32: truncated toward zero, NaN as -1, saturating
    // at int32's ends), as the CPU reads them, where a copy would write the float's bits; another pair of types, or a count
    // past the kernel's 32-bit offsets, the host's.
    internal override void MakeIndexWords(Storage values, Storage words, int n)
    {
        if (n <= 0)
        {
            return;
        }

        if (!FloatIds(values) || !IndexWords(words) || !ShapeFits(n) || ShapeKernel(Kernel.IndexWordsF32) is not { } f)
        {
            base.MakeIndexWords(values, words, n);
            return;
        }

        LaunchShape(f, n, 0, P(values), P(words), U(n));
    }

    // `count` float32 ids made int32 words on the device (MakeIndexWords), in a storage the caller releases (the pool takes
    // it back in stream order, after the launches that read it).
    private Storage IndexWordsOf(Storage ids, int count)
    {
        var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
        try
        {
            MakeIndexWords(ids, words, count);
            return words;
        }
        catch
        {
            words.Release();
            throw;
        }
    }

    // A permutation on permute_f32; an operand kept as stored that its words would not give (CpuBackend.PermutesWords: a
    // recurrent layer's weights permuted into the float32 Uᵀ its gradient's step kernels read) the host's, which reads it
    // through its type, never its words as floats.
    // x kept as a per-element type into float32's y (a recurrent layer's weights into the float32 Uᵀ its gradient's step
    // kernels read): permute_f32's copy of its type (HipBackend.StoredOperands.cs), each element read through the type.
    [ReadsStored(nameof(x), nameof(y))]
    public override void PermuteKernel(Storage x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
    {
        const int R = GcnKernels.ShapePermuteRank;
        Span<long> strides = stackalloc long[R];
        bool ranked = outShape.Length <= R && outShape.Length == inStrides.Length;
        for (int d = 0; ranked && d < inStrides.Length; d++)
        {
            strides[d] = inStrides[d];
        }

        if (ranked && StoredOperand(x) && Idrak.Abstraction.Devices.Cpu.CpuBackend.NativeFloats(y)
            && StoredOperandKernel(x, GcnKernels.StoredPermute) is ({ } typed, var tables)
            && Permuted(x, 0, y, outShape, strides[..inStrides.Length], accumulate, typed, tables))
        {
            return;
        }

        if (!Idrak.Abstraction.Devices.Cpu.CpuBackend.PermutesWords(x, y, accumulate))
        {
            base.PermuteKernel(x, y, outShape, inStrides, accumulate);
            return;
        }

        if (!ranked || !Permuted(x, 0, y, outShape, strides[..inStrides.Length], accumulate))
        {
            base.PermuteKernel(x, y, outShape, inStrides, accumulate);
        }
    }

    // A view made contiguous or a broadcast copied (Backend.StridedCopy: an expand's copy, views being off here,
    // HipBackend.CapabilitiesFor) on permute_f32, read from x's element `offset`: float32 storages, up to six dimensions,
    // strides of 0 or more; any other (a stored type, a negative stride) the host's.
    public override void StridedCopyKernel(Storage x, long offset, ReadOnlySpan<int> shape, ReadOnlySpan<long> strides, Storage y)
    {
        if (StoredOperand(x) || StoredOperand(y) || !Permuted(x, offset, y, shape, strides, accumulate: false))
        {
            base.StridedCopyKernel(x, offset, shape, strides, y);
        }
    }

    // y[i] (+)= x[offset + Σ_k c_k · inStrides[k]] for each output element i at coordinates c of outShape, on permute_f32
    // (the source address moved to x's element `offset`): false when it cannot run here (more than six dimensions, a
    // negative size or stride, an element read past x or past the kernel's 32-bit offsets; the host's).
    // `typed`: x's type's copy (offset 0), its table buffer after y where it reads through one.
    private bool Permuted(Storage x, long offset, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<long> inStrides, bool accumulate, GcnFunction? typed = null,
        Storage? tables = null)
    {
        const int R = GcnKernels.ShapePermuteRank;
        long n = 1, last = 0;
        bool fits = outShape.Length <= R && outShape.Length == inStrides.Length && offset >= 0;
        for (int d = 0; fits && d < outShape.Length; d++)
        {
            fits = outShape[d] >= 0 && inStrides[d] is >= 0 and <= int.MaxValue;
            n *= outShape[d];
            last += Math.Max(0, outShape[d] - 1) * inStrides[d];
            fits &= ShapeFits(n, last);
        }

        // The last element read is within x's values (ElementCount: a typed x holds more values than words, bfloat16 two a
        // word; float32's and int32's words are their values).
        if (!fits || n > 0 && offset + last >= x.ElementCount || typed is not null && offset != 0 || (typed ?? ShapeKernel(Kernel.PermuteF32)) is not { } f)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        // Right-aligned to six dimensions; the unused leading ones of size 1 and stride 0 (CUDA's arguments).
        int p = tables is null ? 2 : 3;
        Span<ulong> arguments = stackalloc ulong[p + 2 * R + 2];
        int pad = R - outShape.Length;
        arguments[0] = P(x) + (ulong)offset * sizeof(float);
        arguments[1] = P(y);
        if (tables is not null)
        {
            arguments[2] = P(tables);
        }

        for (int d = 0; d < R; d++)
        {
            arguments[p + d] = d < pad ? 1UL : (uint)outShape[d - pad];
            arguments[p + R + d] = d < pad ? 0UL : (ulong)inStrides[d - pad];
        }

        arguments[p + 2 * R] = accumulate ? 1UL : 0UL;
        arguments[p + 1 + 2 * R] = (uint)n;
        LaunchShape(f, (int)n, Cost(f.Name, variant: accumulate).Flops * n, arguments);
        return true;
    }

    // The strided copy on copy2d_f32 (adding, within one storage, or with a pitch narrower than a row): false when it
    // cannot run here (the host's).
    private bool Copy2DKernel(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        if (rows <= 0 || cols <= 0)
        {
            return true;
        }

        long n = (long)rows * cols;
        if (srcOffset < 0 || dstOffset < 0 || srcStride < 0 || dstStride < 0
            || !ShapeFits(n, srcOffset + (long)(rows - 1) * srcStride + cols, dstOffset + (long)(rows - 1) * dstStride + cols)
            || ShapeKernel(Kernel.Copy2dF32) is not { } f)
        {
            return false;
        }

        LaunchShape(f, (int)n, Cost(f.Name, variant: accumulate).Flops * n, P(src), P(dst), U(srcOffset), U(srcStride), U(dstOffset), U(dstStride), U(cols),
            U(accumulate ? 1 : 0), U((int)n));
        return true;
    }
}
