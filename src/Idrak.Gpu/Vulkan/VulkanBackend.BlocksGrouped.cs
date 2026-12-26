// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// Decoding attention's grouped block lane (VulkanKernels.BlocksGrouped): a workgroup a (key/value head, block of
// AttentionBlockPositions positions) for every query row of the head, so a grouped-query head reads its keys and values
// once a block; each key's score the tree of the partial dot products of a group of invocations, side by side over the
// key's words; the head's last filled workgroup merging its rows' blocks, their states' loads in flight together; a block
// past the positions doing nothing. Its own order, checked against float64 within the attention lanes' bounds, measured
// as a lane of its own beside the block lane and the others (VulkanBackend.Blocks.cs, VulkanBackend.Half.cs). Where the
// device has the Vulkan memory model; IDRAK_VULKAN_HIDE=blocks.grouped (or memorymodel, or blocks) takes it away.
internal sealed partial class VulkanBackend
{
    // The grouped block lane's choice among the decoding lanes (VulkanBackend.Half.cs: 0, 128 + s, 256 + s, BlocksChoice).
    private const int GroupedChoice = 512;

    // Added to the float16 cache's lane key where the grouped lane is offered (its formats 200 to 259, apart from every
    // other attention key's), and to the float32 cache's (92 and 93), so a choice measured without it is not kept.
    private const int GroupedHalfFormatShift = 176, GroupedFloatFormatShift = 2;

    /// <summary>Tests: forces the grouped block lane (true) or the other decoding lanes (false) where it is offered; null measures.</summary>
    internal static bool? GroupedLane { get; set; }

    /// <summary>Tests: the grouped block lane's dispatches on this backend so far, so a forced lane's check knows it ran.</summary>
    internal long GroupedLaneRuns;

    /// <summary>Tests: false adds the scores' partial dot products in workgroup memory where the device would add them in subgroups (the same bits); null as the device has it.</summary>
    internal static bool? GroupedSubgroups { get; set; }

    // The grouped lane's kernels: a slot per cache (float32, float16, int8 rows by their scales' CodeScales.Place), width,
    // reduction and rows together (1, 2, 4).
    private readonly VulkanKernel?[] _groupedKernels = new VulkanKernel?[GroupedCaches * WidthClasses * 2 * 3];

    // The caches the grouped lane's kernels are kept for: float32, float16, then int8 rows of each form of scales.
    private const int GroupedCaches = 2 + Idrak.Gpu.Cuda.PtxKernels.CodeScales.Places;

    // A cache's place among GroupedCaches.
    private static int GroupedCache(bool half, Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes) => codes is { } c ? 2 + c.Place : half ? 1 : 0;

    // The rows a pass of the grouped lane scores together for a head of `rowsPerHead` query rows: 1, 2, or 4 (more rows
    // in passes of 4).
    private static int GroupedTogether(int rowsPerHead) => rowsPerHead >= 3 ? VulkanKernels.GroupedRowsMax : Math.Max(1, rowsPerHead);

    // Whether the grouped lane runs at the shape: the block lane's conditions (its parts and counts), the counts' heads,
    // and every row of a head seeing the same blocks (no window, or one step).
    private bool GroupedOffered(ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int span, bool windowed, int dim) =>
        GroupedLane != false && !VulkanHide.Process.GroupedBlocksHidden && (!windowed || steps == 1) && heads is > 0 and <= BlockCountRows
        && BlocksOffered(storages, heads * rowsPerHead, span, dim);

    // The grouped lane's kernel over a cache (`half`: float16; `codes`: int8 rows of those scales) at `width` for `together`
    // rows, its partials added in subgroups where the device has them: built into its slot the first time.
    private VulkanKernel GroupedKernel(bool half, int width, int together, Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes = null)
    {
        bool sub = Limits.SubgroupReductions && GroupedSubgroups != false;
        int rowsSlot = together == 1 ? 0 : together == 2 ? 1 : 2;
        int slot = ((GroupedCache(half, codes) * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0)) * 3 + rowsSlot;
        if (Volatile.Read(ref _groupedKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (_groupedKernels[slot] is not { } kept)
            {
                var k = VulkanKernels.BlocksGrouped(half, width, together, sub ? Math.Min(width, Limits.Butterfly) : 0, handOff: true, codes);
                kept = new VulkanKernel(k);
                Volatile.Write(ref _groupedKernels[slot], kept);
            }

            return kept;
        }
    }

    // Runs the grouped lane over the decoding storages [q, keys, values, position, y] (`codes`: int8 rows of those scales);
    // false where it does not run here (not offered at the shape, or its counts not made while a graph records).
    private bool RunGrouped(bool half, ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant,
        Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes = null)
    {
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        if (!GroupedOffered(storages, heads, rowsPerHead, steps, span, windowed, dim) || _blockCounts is null && _capture is not null)
        {
            return false;
        }

        var counts = _blockCounts ??= Allocate(BlockCountRows, zeroed: true);
        int rows = heads * rowsPerHead;
        int blocks = (span + VulkanKernels.AttentionBlockPositions - 1) / VulkanKernels.AttentionBlockPositions;
        Span<byte> b = stackalloc byte[36];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(0).I(variant.Window).F(variant.Softcap).Bytes;
        var part = Allocate(rows * blocks * (dim + 2), zeroed: false);
        try
        {
            DispatchKernel(GroupedKernel(half, BlocksWidth(dim), GroupedTogether(rowsPerHead), codes), RowGroups(heads), (uint)blocks, 1,
                [storages[0], storages[1], storages[2], storages[3], storages[4], part, counts], push);
            Interlocked.Increment(ref GroupedLaneRuns);
        }
        finally
        {
            part.Release();                                                    // reused in queue order
        }

        return true;
    }

    // ------------------------------------------------------------------ the parts lane: the merge in a dispatch of its own

    // The grouped block lane over two dispatches (VulkanKernels.BlocksGrouped with no hand-off, then BlocksGroupedMerge): the
    // parts pass writes every filled block's states with plain stores, the merge reads them after the barrier between the
    // dispatches, in the lane's own order (the hand-off lane's bits). No Vulkan memory model needed: the lane a device
    // whose hand-off check fails takes. IDRAK_VULKAN_HIDE=blocks.parts (or blocks) takes it away.
    private const int PartsChoice = 640;

    // Added to the float16 cache's lane key where the parts lane is offered (beside GroupedHalfFormatShift), and to the
    // float32 cache's (94 to 97).
    private const int PartsHalfFormatShift = 352, PartsFloatFormatShift = 4;

    /// <summary>Tests: forces the grouped block lane's two-dispatch form (true) or the other decoding lanes (false) where it is offered; null measures.</summary>
    internal static bool? PartsLane { get; set; }

    /// <summary>Tests: the two-dispatch form's runs on this backend so far, so a forced lane's check knows it ran.</summary>
    internal long PartsLaneRuns;

    // The parts passes' kernels (a slot per cache, width, reduction and rows together) and the merges' (width, reduction).
    private readonly VulkanKernel?[] _partsKernels = new VulkanKernel?[GroupedCaches * WidthClasses * 2 * 3];
    private readonly VulkanKernel?[] _mergeKernels = new VulkanKernel?[WidthClasses * 2];

    // Whether the two-dispatch form runs at the shape: the block lanes' feature (no memory model), every row of a head
    // seeing the same blocks (no window, or one step), its blocks within a dispatch's, its parts and every storage within a
    // binding; not where a test forces the block lane either way (BlocksLane: the lane itself, or the lanes that are not
    // block lanes).
    private bool PartsOffered(ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int span, bool windowed, int dim)
    {
        long blocks = ((long)span + VulkanKernels.AttentionBlockPositions - 1) / VulkanKernels.AttentionBlockPositions;
        long parts = (long)heads * rowsPerHead * blocks * (dim + 2);
        return PartsLane != false && BlocksLane is null && !VulkanHide.Process.PartsHidden && Has(VulkanFeatures.AttentionBlocks) && (!windowed || steps == 1)
               && heads > 0 && rowsPerHead > 0 && dim is > 0 and <= VulkanKernels.AttentionMaxDim && blocks is > 0 and < 1 << 16 && blocks <= Limits.MaxGroupsY
               && Fit(storages) && parts <= int.MaxValue && BlockBytes((int)parts) <= MaxStorageBytes;
    }

    // The parts pass's kernel over a cache (`half`: float16; `codes`: int8 rows of those scales) at `width` for `together`
    // rows, or the merge's at `width`: built into its slot the first time.
    private VulkanKernel PartsKernel(bool half, int width, int together, bool merge, Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes = null)
    {
        bool sub = Limits.SubgroupReductions && GroupedSubgroups != false;
        int widthClass = BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth);
        int rowsSlot = together == 1 ? 0 : together == 2 ? 1 : 2;
        var slots = merge ? _mergeKernels : _partsKernels;
        int slot = merge ? widthClass * 2 + (sub ? 1 : 0) : ((GroupedCache(half, codes) * WidthClasses + widthClass) * 2 + (sub ? 1 : 0)) * 3 + rowsSlot;
        if (Volatile.Read(ref slots[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (slots[slot] is not { } kept)
            {
                int butterfly = sub ? Math.Min(width, Limits.Butterfly) : 0;
                kept = new VulkanKernel(merge ? VulkanKernels.BlocksGroupedMerge(width, butterfly) : VulkanKernels.BlocksGrouped(half, width, together, butterfly, handOff: false, codes));
                Volatile.Write(ref slots[slot], kept);
            }

            return kept;
        }
    }

    // Runs the two-dispatch form over the decoding storages [q, keys, values, position, y] (`codes`: int8 rows of those
    // scales); false where it is not offered.
    private bool RunParts(bool half, ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant,
        Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes = null)
    {
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        if (!PartsOffered(storages, heads, rowsPerHead, steps, span, windowed, dim))
        {
            return false;
        }

        int rows = heads * rowsPerHead, width = BlocksWidth(dim);
        int blocks = (span + VulkanKernels.AttentionBlockPositions - 1) / VulkanKernels.AttentionBlockPositions;
        Span<byte> b = stackalloc byte[36];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(0).I(variant.Window).F(variant.Softcap).Bytes;
        Span<byte> m = stackalloc byte[28];
        var mergePush = new Push(m).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).I(variant.Window).I(blocks).Bytes;
        var part = Allocate(rows * blocks * (dim + 2), zeroed: false);
        try
        {
            DispatchKernel(PartsKernel(half, width, GroupedTogether(rowsPerHead), merge: false, codes), RowGroups(heads), (uint)blocks, 1,
                [storages[0], storages[1], storages[2], storages[3], part], push);
            DispatchKernel(PartsKernel(half, width, 1, merge: true), RowGroups(rows), 1, 1, [storages[3], part, storages[4]], mergePush);
            Interlocked.Increment(ref PartsLaneRuns);
        }
        finally
        {
            part.Release();                                                    // reused in queue order
        }

        return true;
    }
}
