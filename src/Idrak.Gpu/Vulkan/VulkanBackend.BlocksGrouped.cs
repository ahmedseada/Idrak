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

    // The grouped lane's kernels: a slot per cache (float32, float16), width, reduction and rows together (1, 2, 4).
    private readonly VulkanKernel?[] _groupedKernels = new VulkanKernel?[2 * WidthClasses * 2 * 3];

    // The rows a pass of the grouped lane scores together for a head of `rowsPerHead` query rows: 1, 2, or 4 (more rows
    // in passes of 4).
    private static int GroupedTogether(int rowsPerHead) => rowsPerHead >= 3 ? VulkanKernels.GroupedRowsMax : Math.Max(1, rowsPerHead);

    // Whether the grouped lane runs at the shape: the block lane's conditions (its parts and counts), the counts' heads,
    // and every row of a head seeing the same blocks (no window, or one step).
    private bool GroupedOffered(ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int span, bool windowed, int dim) =>
        GroupedLane != false && !VulkanHide.Process.GroupedBlocksHidden && (!windowed || steps == 1) && heads is > 0 and <= BlockCountRows
        && BlocksOffered(storages, heads * rowsPerHead, span, dim);

    // The grouped lane's kernel over a cache (`half`: float16) at `width` for `together` rows, its partials added in
    // subgroups where the device has them: built into its slot the first time.
    private VulkanKernel GroupedKernel(bool half, int width, int together)
    {
        bool sub = Limits.SubgroupReductions && GroupedSubgroups != false;
        int rowsSlot = together == 1 ? 0 : together == 2 ? 1 : 2;
        int slot = (((half ? 1 : 0) * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0)) * 3 + rowsSlot;
        if (Volatile.Read(ref _groupedKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (_groupedKernels[slot] is not { } kept)
            {
                var k = VulkanKernels.BlocksGrouped(half, width, together, sub ? Math.Min(width, Limits.Butterfly) : 0);
                kept = new VulkanKernel(k);
                Volatile.Write(ref _groupedKernels[slot], kept);
            }

            return kept;
        }
    }

    // Runs the grouped lane over the decoding storages [q, keys, values, position, y]; false where it does not run here
    // (not offered at the shape, or its counts not made while a graph records).
    private bool RunGrouped(bool half, ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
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
            DispatchKernel(GroupedKernel(half, BlocksWidth(dim), GroupedTogether(rowsPerHead)), RowGroups(heads), (uint)blocks, 1,
                [storages[0], storages[1], storages[2], storages[3], storages[4], part, counts], push);
            Interlocked.Increment(ref GroupedLaneRuns);
        }
        finally
        {
            part.Release();                                                    // reused in queue order
        }

        return true;
    }
}
