// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// The float16 key/value cache (IHalfKeyValueBackend): each key and value rounded once to float16 as it is written, two to
// a word of the cache's rows ([heads, capacity, dim / 2] words), and every attention over the cache reading those words as
// stored, each value widened only in a register (staged as the cache's words where a kernel stages): no path makes a
// wider copy of the cache. The kernels (VulkanKernels.Half.cs) are the float32 cache's in their float16 form, the same
// arithmetic in the same order over the widened values, and take the same measured choices under keys of their own:
// - the write (kv_write_h): round to nearest even by integer operations, the CPU's bits on every device; the fused
//   norm/rope pass writes the cache the same way (norm_rope_heads_h, VulkanBackend.Fused.cs);
// - decoding (attention_decode_h): its splits measured per shape and merged by attention_combine, as the float32 cache's;
// - prompts (attention_tiled_h): the tiled kernel at each candidate width against the decoding kernel, measured;
// - everything else (attention_spans_h): image spans from tables, causal ranges from the position with a window, capped
//   scores and a position bias, query heads sharing a cache row; its width measured.
// Every head size the float32 cache's kernels take (even, up to AttentionMaxDim) is held. Nothing needs an optional
// feature (the words are 32-bit; UnpackHalf2x16 is GLSL.std.450's), so the floor (IDRAK_VULKAN_HIDE=plain) holds the cache
// too. Each kernel is kept in a slot of its form, width and reductions (a fixed array made with the backend), built the
// first time it runs: no kernel is looked up by name.
internal sealed partial class VulkanBackend : IHalfKeyValueBackend
{
    // The kernel an attention dispatch runs (Attend, the tiled and row passes): a generated kernel by its name (the
    // float32 cache's), or a float16 cache kernel by its form.
    private readonly record struct AttentionKernel(string? Name, VulkanKernels.HalfForm Form)
    {
        public static implicit operator AttentionKernel(string name) => new(name, default);

        public static AttentionKernel Half(VulkanKernels.HalfForm form) => new(null, form);
    }

    // Widths a kernel is built for (MinWidth to MaxWidth, powers of two), and the float16 cache's kernels: a slot per
    // form, width and reduction (subgroup butterflies or workgroup memory alone).
    private static readonly int WidthClasses = BitOperations.Log2(VulkanKernels.MaxWidth) - BitOperations.Log2(VulkanKernels.MinWidth) + 1;
    private readonly VulkanKernel?[] _halfKernels = new VulkanKernel?[VulkanKernels.HalfForms * WidthClasses * 2];
    private readonly Lock _halfLock = new();

    // Decoding attention's tuning format over a float16 cache (Attend: 23 with a window), the tiled pass's variants (5
    // with a window) and the span pass's.
    private const int HalfDecodeFormat = 20, HalfTiledVariant = 4, HalfSpansVariant = 2;

    // The float16 cache's kernel of `form` at `width`, its reductions in subgroups where the device has them and
    // `subgroups` asks: built into its slot the first time.
    private VulkanKernel HalfKernel(VulkanKernels.HalfForm form, int width, bool subgroups)
    {
        bool sub = subgroups && Limits.SubgroupReductions;
        int slot = ((int)form * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0);
        if (Volatile.Read(ref _halfKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (_halfKernels[slot] is not { } kept)
            {
                var k = VulkanKernels.Half(form, width, sub ? Math.Min(width, Limits.Butterfly) : 0);
                kept = new VulkanKernel(k.Words, k.Bindings, k.PushBytes, k.Name, k.Writes);
                Volatile.Write(ref _halfKernels[slot], kept);
            }

            return kept;
        }
    }

    // Dispatches the attention kernel `kernel` built for workgroups of `width`, with subgroup reductions or not.
    private void RunAt(AttentionKernel kernel, int width, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push,
        bool? subgroups = null)
    {
        if (kernel.Name is { } name)
        {
            RunAt(name, width, groupsX, groupsY, groupsZ, storages, push, subgroups);
            return;
        }

        DispatchKernel(HalfKernel(kernel.Form, width, subgroups ?? Limits.SubgroupReductions), groupsX, groupsY, groupsZ, storages, push);
    }

    // A head size the float32 cache's kernels take, even (two values a word), and the kernels on with every float16 kernel
    // bindable here.
    bool IHalfKeyValueBackend.SupportsHalfKeyValues(int dim) =>
        dim > 0 && dim % 2 == 0 && dim <= VulkanKernels.AttentionMaxDim && !KernelsOff && HalfBindable;

    // Whether the device binds as many storages per stage as each float16 kernel declares.
    private bool HalfBindable
    {
        get
        {
            for (int form = 0; form < VulkanKernels.HalfForms; form++)
            {
                if (HalfKernel((VulkanKernels.HalfForm)form, Width, Limits.SubgroupReductions).Bindings > _physical.Properties.MaxPerStageDescriptorStorageBuffers)
                {
                    return false;
                }
            }

            return true;
        }
    }

    void IHalfKeyValueBackend.KeyValueWriteHalf(Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps,
        int capacity, int dim)
    {
        HalfFits(dim, keys, values, cacheKeys, cacheValues, position);
        long n = 2L * heads * steps * (dim / 2);                               // the keys' words, then the values'
        if (n <= 0)
        {
            return;
        }

        Span<byte> b = stackalloc byte[16];
        DispatchKernel(HalfKernel(VulkanKernels.HalfForm.Write, Width, Limits.SubgroupReductions), GridGroups(n), 1, 1, [keys, values, cacheKeys, cacheValues, position],
            new Push(b).I(heads).I(steps).I(capacity).I(dim / 2).Bytes);
    }

    void IHalfKeyValueBackend.AttentionDecodeHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        HalfFits(dim, q, keys, values, position, y);
        Span<Storage> storages = [q, keys, values, position, y];
        Attend(AttentionKernel.Half(VulkanKernels.HalfForm.Decode), HalfDecodeFormat, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // A prompt over the float16 cache: the tiled kernel against the decoding kernel, measured as the float32 cache's
    // (VulkanBackend.Prompt.cs); false for an output written token-major (not offered here: the caller attends with the
    // decoding pass).
    bool IHalfKeyValueBackend.AttentionTiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        if (variant.Merged > 0)
        {
            return false;
        }

        HalfFits(dim, q, keys, values, position, y);
        if (steps > 0 && heads * rowsPerHead > 0)
        {
            AttendTiled(half: true, [q, keys, values, position, y], heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        return true;
    }

    void IHalfKeyValueBackend.AttentionSpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias,
        Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        HalfFits(dim, q, keys, values, y);
        if ((starts is null) != (ends is null) || starts is null && position is null || kvHeads <= 0 || heads % kvHeads != 0)
        {
            throw new ArgumentException("Attention over a float16 cache takes either both tables of ranges or the position, and query heads in whole groups of the cache's rows.");
        }

        ReadOnlySpan<Storage?> optional = [starts, ends, position, bias];
        foreach (var s in optional)
        {
            if (s is not null)
            {
                HalfFits(dim, s);
            }
        }

        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        // Absent operands are bound to q (not read): flags bit 0 the tables, bit 1 the bias.
        int flags = (starts is null ? 0 : 1) | (bias is null ? 0 : 2);
        Span<Storage> storages = [q, keys, values, starts ?? q, ends ?? q, position ?? q, bias ?? q, y];
        Span<byte> b = stackalloc byte[52];
        var push = new Push(b).I(heads).I(rows).I(capacity).I(dim).I(heads / kvHeads).I(Math.Max(1, headsPerTable)).F(scale).F(variant.Softcap).I(flags)
            .I(Math.Max(1, steps)).I(variant.Window).I(Math.Max(1, biasRows)).I(biasColumns).Bytes;

        // The width (rows per block, keys per tile): the device's own until measured, then the fastest candidate for the shape.
        int width = Width;
        var key = new VulkanTuneKey(VulkanTuneOp.SpanAttention, HalfSpansVariant + (starts is null ? 1 : 0), heads, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim,
            kvHeads, headsPerTable);
        if (TryTuned(key, out int stored) && Array.IndexOf(CandidateWidths, stored) >= 0)
        {
            width = stored;
        }
        else if (CanTune && CandidateWidths.Length > 1)
        {
            width = MeasureHalfSpans(key, storages.ToArray(), push.ToArray(), heads, rows);
        }

        RunHalfSpans(width, storages, push, heads, rows);
    }

    // Measures the candidate widths of the span pass, writing a scratch output; apart from the operation so its usual
    // calls make no closure.
    private int MeasureHalfSpans(VulkanTuneKey key, Storage[] storages, byte[] push, int heads, int rows)
    {
        int width = Width;
        WithScratch([storages[^1].Length], scratch =>
        {
            Storage[] bound = [.. storages[..^1], scratch[0]];
            width = Tune(key, CandidateWidths, Width, w => RunHalfSpans(w, bound, push, heads, rows));
        });
        return width;
    }

    private void RunHalfSpans(int width, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push, int heads, int rows)
    {
        int rowsPerBlock = VulkanKernels.TiledAttentionRows(width);
        long blocks = (long)heads * ((rows + rowsPerBlock - 1) / rowsPerBlock);
        DispatchKernel(HalfKernel(VulkanKernels.HalfForm.Spans, width, Limits.SubgroupReductions), RowGroups(blocks), 1, 1, storages, push);
    }

    // A float16 cache's operation runs on the device only: the head size held and every storage in one binding, else it
    // is refused naming the reason (no host path holds such a cache).
    private void HalfFits(int dim, params ReadOnlySpan<Storage> storages)
    {
        if (dim <= 0 || dim % 2 != 0 || dim > VulkanKernels.AttentionMaxDim)
        {
            throw new NotSupportedException($"A float16 key/value cache of head size {dim} has no kernels on {Name} (even head sizes up to {VulkanKernels.AttentionMaxDim}).");
        }

        if (!Fit(storages))
        {
            throw new NotSupportedException(KernelsOff
                ? $"A float16 key/value cache needs {Name}'s kernels, which IDRAK_VULKAN_KERNELS=0 turned off."
                : $"A float16 key/value cache's storage is larger than {Name} binds ({MaxStorageBytes:N0} bytes); cache float32 there (IDRAK_KV_CACHE_TYPE=float32).");
        }
    }
}
