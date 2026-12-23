// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// The float16 key/value cache (IHalfKeyValueBackend) on HIP's own GCN kernels (GcnKernels.Half.cs): each key and value
// rounded once to float16 as it is written (kv_write_h: the CPU's (Half) conversion bit for bit), two to a word of the
// cache's rows ([heads, capacity, dim / 2] words), and every attention over the cache reading those words as stored, each
// value widened in a register: no path makes a wider copy of the cache.
// - decoding (attention_decode_h): the float32 cache's decoding kernel in its float16 form, its splits and their merge
//   the float32 cache's (CacheAttention, LaunchAttention);
// - prompts (AttentionTiledHalf, TiledHalf in HipBackend.Attention.cs): the float32 cache's tiled kernel in its float16
//   form (attention_tiled_r{R}_h: R rows of a head a block sharing each tile of the cache's words) offered beside
//   attention_decode_h at a block a row, the lane measured per shape as the float32 cache's (PromptLane); false where no
//   tiled kernel takes the shape or IDRAK_HIP_HIDE's attention.tiled.h leaves them out, so the caller attends with the
//   decoding pass, which takes any rows;
// - everything else (attention_spans_h): image spans from tables, causal ranges from the position with a window, capped
//   scores and a position bias, query heads sharing a cache row.
// Every head size the float32 cache's attention kernels take is held where it is even (two values a word), on a device
// whose blocks may have their LDS, with the kernels loaded. A cache tensor past the kernels' 32-bit offsets (2^30 words)
// is refused when its format is chosen, so auto caches float32 there.
internal sealed unsafe partial class HipBackend : IHalfKeyValueBackend
{
    // Why the float16 cache's kernels would not take head size `dim` here, or null where they would.
    private string? HalfRefusal(int dim)
    {
        if (dim <= 0 || dim % 2 != 0 || dim > GcnKernels.AttentionMaxDim)
        {
            return $"{Name} holds float16 key/value caches of even head sizes up to {GcnKernels.AttentionMaxDim}, not {dim}";
        }

        if (GcnKernels.AttentionLdsBytes > DeviceLimits.SharedMemoryPerBlock)
        {
            return $"{Name}'s blocks may have {DeviceLimits.SharedMemoryPerBlock:N0} bytes of LDS, fewer than the float16 cache's attention kernels take "
                   + $"({GcnKernels.AttentionLdsBytes:N0})";
        }

        return Gcn(Kernel.KvWriteH) is null || Gcn(Kernel.AttentionDecodeH) is null || Gcn(Kernel.AttentionSpansH) is null || Gcn(Kernel.AttentionMergeF32) is null
            ? $"{Name} holds no float16 key/value cache: its kernels are unavailable ({KernelsUnavailableReason})" : null;
    }

    // A float16 cache's operation runs on the device only (the host has no float16 cache to fall back to): refused naming
    // why where the kernels do not take the head size.
    private void HalfFits(int dim)
    {
        if (HalfRefusal(dim) is { } why)
        {
            throw new NotSupportedException($"A float16 key/value cache of head size {dim} has no kernels on {Name}: {why}.");
        }
    }

    bool IHalfKeyValueBackend.HoldsHalfKeyValues(int dim) => HalfRefusal(dim) is null;

    string? IHalfKeyValueBackend.WhyNoHalfKeyValues(int dim, long words) =>
        HalfRefusal(dim) ?? (words >= GcnKernels.ShapeMostElements
            ? $"its {4 * words:N0} bytes a layer's keys pass the {4 * GcnKernels.ShapeMostElements:N0} bytes {Name}'s float16 cache kernels index (32-bit offsets)"
            : null);

    void IHalfKeyValueBackend.KeyValueWriteHalf(Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps,
        int capacity, int dim)
    {
        HalfFits(dim);
        int words = dim / 2;
        long n = (long)heads * steps * words;                                    // a word of keys and one of values a work-item
        if (n <= 0)
        {
            return;
        }

        if (capacity <= 0 || !ShapeFits(2 * n, (long)heads * capacity * words) || Gcn(Kernel.KvWriteH) is not { } f)
        {
            throw new NotSupportedException($"A float16 cache write of {heads} heads x {steps} steps of head size {dim} into a capacity of {capacity} passes "
                                            + $"the 32-bit offsets of {Name}'s kernels.");
        }

        LaunchShape(f, (int)n, 0, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(steps * words), U(words), U(capacity), U(capacity * words), U((int)n));
    }

    void IHalfKeyValueBackend.AttentionDecodeHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        HalfFits(dim);
        if (!CacheAttention(Kernel.AttentionDecodeH, q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant, half: true, deep: true))
        {
            throw new NotSupportedException($"Decoding over a float16 cache of {heads} heads x {rowsPerHead} rows ({steps} steps), capacity {capacity}, head size "
                                            + $"{dim}: no pass on {Name} (no steps or capacity, or past its kernels' 32-bit offsets or grid).");
        }
    }

    // A prompt's tiled lane or the decoding kernel, measured (TiledHalf); false where no tiled kernel takes the shape (the
    // caller then attends with the decoding pass, which takes any rows).
    bool IHalfKeyValueBackend.AttentionTiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant) =>
        HalfRefusal(dim) is null && TiledHalf(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);

    void IHalfKeyValueBackend.AttentionSpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias,
        Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        HalfFits(dim);
        CacheSpans(Kernel.AttentionSpansH, "float16", dim / 2, q, keys, values, starts, ends, position, bias, y, heads, kvHeads, headsPerTable, rows, steps, capacity, dim,
            biasRows, biasColumns, scale, variant);
    }

    // A span kernel of a cache of stored rows (attention_spans_h, _sb, _s8: rows of `words` words) over q, y [heads, rows,
    // dim] and the cache [kvHeads, capacity] rows: from the tables (flags bit 0) or causal from the position, its split
    // measured either way (DecodeSplit); with the bias, flags bit 1. Absent pointers are 0 (never read).
    // Refused naming why where the kernel cannot take it (no host path holds such a cache).
    private void CacheSpans(GcnKernelRef kernel, string what, int words, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position,
        Storage? bias, Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        if ((starts is null) != (ends is null) || starts is null && position is null || kvHeads <= 0 || heads % kvHeads != 0)
        {
            throw new ArgumentException($"Attention over a {what} cache takes either both tables of ranges or the position, and query heads in whole groups of the cache's rows.");
        }

        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        long all = (long)heads * rows;
        if (AttentionKernel(kernel, dim) is not { } function || Gcn(Kernel.AttentionMergeF32) is not { } merge || capacity <= 0 || all > int.MaxValue
            || all * dim >= 1L << 31 || (long)capacity * words * sizeof(float) >= 1L << 32 || (long)kvHeads * capacity * words >= 1L << 31
            || SplitsFor((int)all, capacity, dim) is not { } split)
        {
            throw new NotSupportedException($"Attention over a {what} cache of {kvHeads} rows x {capacity} slots, head size {dim}, for {heads} heads x {rows} rows: "
                                            + $"no pass on {Name} (past its kernels' 32-bit offsets or grid).");
        }

        int flags = (starts is null ? 0 : 1) | (bias is null ? 0 : 2);
        static ulong Optional(Storage? s) => s is null ? 0UL : P(s);
        Span<ulong> arguments =
        [
            P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias), P(y), 0UL, 0UL, 0UL,
            U(heads), U(heads / kvHeads), U(Math.Max(1, headsPerTable)), U(rows), U(capacity), U(dim), F(scale), F(variant.Softcap), U(split.Chunk), U(split.Splits),
            0UL, U(rows * dim), U(dim), 0UL, U(capacity * words), U(words), 0UL, U(rows * dim), U(dim),
            U(Math.Max(1, steps)), U(Math.Max(0, variant.Window)), U(flags), U(Math.Max(1, biasRows)), U(Math.Max(0, biasColumns)), U((int)all),
        ];
        const int ChunkArgument = 19;                                            // the chunk, then the split count
        // Decoding's split (causal from the position, timed over a full cache) or the split over tables (timed on them).
        bool tables = starts is not null;
        var launch = new SplitLaunch(function, merge, (int)all, capacity, dim, Math.Max(1, steps), 9, tables ? -1 : 5, ChunkArgument, P(y), 0UL,
            (heads, rows, 0, rows * dim, dim));
        split = DecodeSplit(DecodeSplitVariant(kernel.Name, variant, capacity, logSumExp: false, tables, bias is not null), launch, arguments, split);
        arguments[ChunkArgument] = U(split.Chunk);
        arguments[ChunkArgument + 1] = U(split.Splits);

        LaunchAttention(function, merge, (int)all, capacity, dim, split, arguments, 9, launch.Y, 0UL, launch.Layout);
    }
}
