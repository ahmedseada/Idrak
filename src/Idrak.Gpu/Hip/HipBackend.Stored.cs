// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// The key/value caches of stored rows (KeyValueLayouts.Stored, IStoredKeyValueBackend) on HIP's own GCN kernels
// (GcnKernels.Stored.cs): rows of bfloat16 values two a word and rows of int8 codes after their float32 scale (one a row,
// or one a group of 4 to 32 of their values: the _s8g kernels), told from the row type's description
// (PtxKernels.StoredReadOf; float16 rows are the float16 cache's own, HipBackend.Half.cs: where
// HIP holds a float16 cache it never makes such rows, and where it does not its stored rows would have the same limits).
// Each way has its write, rounding each row once bit for bit as KeyValueLayouts.RoundRows does, and its span kernel
// (attention_spans_sb, attention_spans_s8), which every attention over such a cache runs, reading the rows as stored and
// widening each value in a register: decoding (no lane of its own: the spans' causal ranges, their keys split over blocks
// as decoding's), a prompt, the composed paths and image spans. Causal from the position with no bias, a query head a
// cache row, the tiled kernels over the rows as stored (attention_tiled_r{R}_sb, _s8: TiledStored) are offered beside
// the span kernel, the lane measured as a prompt's (PromptLane); IDRAK_HIP_HIDE's attention.tiled.stored leaves them out. The fused heads' pass writes such a cache, and the float16
// cache, itself (norm_rope_heads_sb, _s8, _h: NormRopeCache), each row rounded as the write rounds it.
internal sealed unsafe partial class HipBackend : IStoredKeyValueBackend
{
    // The kernels of rows read as `read` (int8 rows' `scales`) and their row's words for head size `dim`, or null for rows
    // no kernel here reads (float16 scales among them).
    private static (GcnKernelRef Write, GcnKernelRef Spans, int Words)? StoredForm(PtxKernels.StoredRead read, PtxKernels.CodeScales scales, int dim) => read switch
    {
        PtxKernels.StoredRead.Brain16 => (Kernel.KvWriteSb, Kernel.AttentionSpansSb, dim / 2),
        PtxKernels.StoredRead.Codes8 when scales == PtxKernels.CodeScales.Row => (Kernel.KvWriteS8, Kernel.AttentionSpansS8, 1 + dim / 4),
        PtxKernels.StoredRead.Codes8 when !scales.Half && scales.Group >= 4 => (Kernel.KvWriteS8g, Kernel.AttentionSpansS8g, scales.RowBytes(dim) / 4),
        _ => null,
    };

    // norm_rope_heads' kernel for the keys and values it writes and the row's words it takes as its stride
    // (NormRopeHeadsKernel): float32 words (no cache, or one of `stride` floats a row); the float16 cache (an untyped cache
    // of rows of cols / 2 words, norm_rope_heads_h); typed keys and values of rows of cols values of bfloat16
    // (norm_rope_heads_sb, cols / 2 words) or of int8 codes after their scale (norm_rope_heads_s8, 1 + cols / 4; after a
    // scale a group of their values, norm_rope_heads_s8g, the groups' and cols / 4 words), the row
    // types this backend's caches hold. Null where no kernel here writes the cache (another stored type, mixed types, a head
    // past AttentionMaxDim, a block without the staged kernels' LDS: the device's reported limit), so the caller rounds the
    // rows with the layout's write after the float32 pass.
    private (GcnKernelRef Kernel, int Words)? NormRopeCache(Storage yk, Storage yv, Storage? position, int cols, int stride)
    {
        bool typed = yk.Typed || yv.Typed;
        if (!typed && (position is null || cols % 2 != 0 || 2L * stride != cols))
        {
            return (Kernel.NormRopeHeadsF32, stride);
        }

        (GcnKernelRef Kernel, int Words)? form = !typed ? (Kernel.NormRopeHeadsH, stride)
            : position is null || !yk.Typed || !yv.Typed || !Equals(yk.Type.Description, yv.Type.Description) || stride != cols ? null
            : PtxKernels.StoredReadOf(yk.Type.Description, out var scales) switch
            {
                PtxKernels.StoredRead.Brain16 when cols % 2 == 0 => (Kernel.NormRopeHeadsSb, cols / 2),
                PtxKernels.StoredRead.Codes8 when cols % 4 == 0 && scales == PtxKernels.CodeScales.Row => (Kernel.NormRopeHeadsS8, 1 + cols / 4),
                PtxKernels.StoredRead.Codes8 when cols % 4 == 0 && !scales.Half && scales.Group >= 4 => (Kernel.NormRopeHeadsS8g, scales.RowBytes(cols) / 4),
                _ => null,
            };
        return form is { } f && cols <= GcnKernels.AttentionMaxDim
                             && GcnKernels.NormRopeStagedLdsBytes(f.Kernel == Kernel.NormRopeHeadsS8 || f.Kernel == Kernel.NormRopeHeadsS8g) <= DeviceLimits.SharedMemoryPerBlock
            ? f : null;
    }

    // Why rows of `row` (read as `read`, int8 rows' `scales`) of head size `dim` would not be held here, or null where they would.
    private string? StoredRefusal(IElementType row, PtxKernels.StoredRead read, PtxKernels.CodeScales scales, int dim)
    {
        if (StoredForm(read, scales, dim) is not var (write, spans, _))
        {
            return $"{Name}'s kernels read cache rows of bfloat16 values and of int8 codes after their float32 scales (one a row, or one a group of 4 to 32 values; "
                   + $"float16 rows are the float16 cache's own), not {row.Name}";
        }

        bool codes = read == PtxKernels.StoredRead.Codes8;
        if (dim <= 0 || dim > GcnKernels.AttentionMaxDim || dim % (codes ? 4 : 2) != 0)
        {
            return $"{Name} holds caches of {row.Name} of head sizes {(codes ? "a multiple of 4" : "even")} up to {GcnKernels.AttentionMaxDim}, not {dim}";
        }

        if (GcnKernels.AttentionLdsBytes > DeviceLimits.SharedMemoryPerBlock)
        {
            return $"{Name}'s blocks may have {DeviceLimits.SharedMemoryPerBlock:N0} bytes of LDS, fewer than its cache kernels of {row.Name} take ({GcnKernels.AttentionLdsBytes:N0})";
        }

        return Gcn(write) is null || Gcn(spans) is null || Gcn(Kernel.AttentionMergeF32) is null
            ? $"{Name} holds no cache of {row.Name}: its kernels are unavailable ({KernelsUnavailableReason})" : null;
    }

    // A stored cache's operation runs on the device only: its form and the kernels' refusal, or NotSupportedException naming why.
    private (GcnKernelRef Write, GcnKernelRef Spans, int Words) StoredFits(IElementType row, int dim)
    {
        ArgumentNullException.ThrowIfNull(row);
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        if (StoredRefusal(row, read, scales, dim) is { } why)
        {
            throw new NotSupportedException($"A key/value cache of {row.Name} of head size {dim} has no kernels on {Name}: {why}.");
        }

        return StoredForm(read, scales, dim)!.Value;
    }

    string? IStoredKeyValueBackend.WhyNoStoredKeyValues(IElementType row, int dim, long bytes)
    {
        ArgumentNullException.ThrowIfNull(row);
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        return StoredRefusal(row, read, scales, dim)
               ?? (bytes >= 4 * GcnKernels.ShapeMostElements
                   ? $"its {bytes:N0} bytes a layer's keys pass the {4 * GcnKernels.ShapeMostElements:N0} bytes {Name}'s cache kernels of {row.Name} index (32-bit offsets)"
                   : null);
    }

    void IStoredKeyValueBackend.KeyValueWriteStored(IElementType row, Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position,
        int heads, int steps, int capacity, int dim)
    {
        var (write, _, words) = StoredFits(row, dim);
        if (heads <= 0 || steps <= 0)
        {
            return;
        }

        long rows = (long)heads * steps;
        if (capacity <= 0 || !ShapeFits(rows * dim, (long)heads * capacity * words) || Gcn(write) is not { } f)
        {
            throw new NotSupportedException($"A cache write of {row.Name} of {heads} heads x {steps} steps of head size {dim} into a capacity of {capacity} passes "
                                            + $"the 32-bit offsets of {Name}'s kernels.");
        }

        if (write == Kernel.KvWriteS8 || write == Kernel.KvWriteS8g)
        {
            // A block a row: the keys' rows, then the values'.
            LaunchRows(f, (int)(2 * rows), dim, Cost(f.Name).Flops, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U((int)rows), U(steps), U(capacity),
                U(dim), U(words), U((int)(2 * rows)));
            return;
        }

        long n = rows * words;                                                   // a word of keys and one of values a work-item
        LaunchShape(f, (int)n, 0, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(steps * words), U(words), U(capacity), U(capacity * words), U((int)n));
    }

    void IStoredKeyValueBackend.AttentionSpansStored(IElementType row, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position,
        Storage? bias, Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        var (_, spans, words) = StoredFits(row, dim);
        if (starts is null && ends is null && position is not null && bias is null && kvHeads == heads && variant.Merged == 0
            && TiledStored(new SpansLane(spans, row.Name, words), q, keys, values, position, y, heads, rows, steps, capacity, dim, scale, variant))
        {
            return;
        }

        CacheSpans(spans, row.Name, words, q, keys, values, starts, ends, position, bias, y, heads, kvHeads, headsPerTable, rows, steps, capacity, dim, biasRows,
            biasColumns, scale, variant);
    }

    // Attention over a cache of stored rows causal from the position, a query head a cache row (a prompt's rows, or a
    // decoding step's): R rows of a head a block sharing each tile of the rows as stored (attention_tiled_r{R}_sb, _s8, _s8g),
    // or the span kernel, a block a row, as the lane says (PromptLane over the rows' form: measured, or
    // IDRAK_HIP_ATTENTION_ROWS's; the formula's the tiled kernel only where one split takes the keys). False where the span
    // kernel is the lane or no tiled kernel takes the shape (IDRAK_HIP_HIDE's attention.tiled.stored among them): the
    // caller then runs the span kernel, as before.
    private bool TiledStored(SpansLane spans, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rows, int steps, int capacity,
        int dim, float scale, AttentionVariant variant)
    {
        var cache = spans.Kernel == Kernel.AttentionSpansS8 ? GcnKernels.AttentionCache.Codes8
            : spans.Kernel == Kernel.AttentionSpansS8g ? GcnKernels.AttentionCache.Codes8Groups : GcnKernels.AttentionCache.Brain16;
        Span<int> lanes = stackalloc int[2 * GcnKernels.AttentionTiledRows.Length + 1];
        int offered = OfferedLanes(cache, heads, rows, steps, capacity, dim, lanes);
        if (offered == 0 || lanes[offered - 1] < 2)
        {
            return false;
        }

        int lane = PromptLane(cache, lanes[..offered], q, keys, values, position, y, null, heads, rows, steps, capacity, dim, scale, variant, spans);
        if (lane < 2 || TiledKernel(lane, heads, rows, steps, capacity, dim, cache) is not { } tiled)
        {
            return false;
        }

        LaunchTiled(tiled, lane, q, keys, values, position, y, null, heads, rows, steps, capacity, dim, scale, variant,
            cache == GcnKernels.AttentionCache.Codes8Groups ? spans.Words : 0);
        return true;
    }

    // No decoding lane of its own: the caller attends through the span kernel (causal from the position), whose keys split
    // over blocks as decoding's.
    bool IStoredKeyValueBackend.AttentionDecodeStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant) => false;
}
