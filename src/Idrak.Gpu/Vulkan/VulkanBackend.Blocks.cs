// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// Decoding attention's block lane (VulkanKernels.Blocks): a workgroup a (query row, block of AttentionBlockPositions
// positions), the row's last workgroup merging its blocks in the fixed tree of their indices, so no attention_combine
// launch follows. Its own order (each block as attention_decode's block body at this size, the blocks' tree), measured as
// a lane of its own beside the current decoding lanes: the float16 cache's (the SIMT kernel with its measured splits, the
// cooperative lanes; VulkanBackend.Half.cs) and the float32 cache's (the SIMT kernel). Only where the device has the
// Vulkan memory model (IDRAK_VULKAN_HIDE=memorymodel, or blocks, takes it away).
internal sealed partial class VulkanBackend
{
    // The block lane's choice among the decoding lanes (VulkanBackend.Half.cs: 0, 128 + s, 256 + s).
    private const int BlocksChoice = 384;

    // The float32 cache's choice between the SIMT kernel (0) and the block lane (BlocksChoice): tuning format 90 (91 with
    // a window).
    private const int BlocksFloatFormat = 90;

    // Query rows the block lane's counts hold (one word a row, zero between dispatches): a decoding step's at most.
    private const int BlockCountRows = 4096;

    /// <summary>Tests: forces the block lane (true) or the other decoding lanes (false) where it is offered; null measures.</summary>
    internal static bool? BlocksLane { get; set; }

    /// <summary>Tests: the block lane's dispatches on this backend so far, so a forced lane's check knows it ran.</summary>
    internal long BlockLaneRuns;

    // The counts of the rows' finished blocks, made zeroed the first time the lane runs outside a graph's recording.
    private Storage? _blockCounts;

    // The block lane's kernels: a slot per cache (float32, float16), width and reduction.
    private readonly VulkanKernel?[] _blockKernels = new VulkanKernel?[2 * WidthClasses * 2];

    // The block lane's width: the head size rounded up to a power of two (an invocation a dimension), at least a block's
    // positions, within the device's widths.
    private int BlocksWidth(int dim) =>
        Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(dim, VulkanKernels.AttentionBlockPositions)), VulkanKernels.MinWidth, Math.Max(Width, VulkanKernels.MinWidth));

    // Whether the block lane runs at the shape over the decoding storages [q, keys, values, position, y]: the Vulkan memory
    // model, the rows within its counts, its blocks within a dispatch's (and a merge's walk), and every storage it binds
    // within one binding of the device (the decoding storages, its parts and its counts), so a storage past it leaves the
    // decoding to the lanes that take it (or to the host) rather than reaching the dispatch.
    private bool BlocksOffered(ReadOnlySpan<Storage> storages, int rows, int span, int dim)
    {
        long blocks = ((long)span + VulkanKernels.AttentionBlockPositions - 1) / VulkanKernels.AttentionBlockPositions;
        long parts = rows * blocks * (dim + 2);
        return BlocksLane != false && Has(VulkanFeatures.MemoryModel | VulkanFeatures.AttentionBlocks) && rows is > 0 and <= BlockCountRows && dim is > 0 and <= VulkanKernels.AttentionMaxDim
               && blocks is > 0 and < 1 << 16 && blocks <= Limits.MaxGroupsY && Fit(storages) && parts <= int.MaxValue && BlockBytes((int)parts) <= MaxStorageBytes
               && BlockBytes(BlockCountRows) <= MaxStorageBytes;
    }

    // The block lane's kernel over a cache (`half`: float16) at `width`, its max in subgroups where the device has them:
    // built into its slot the first time.
    private VulkanKernel BlocksKernel(bool half, int width, bool subgroups)
    {
        bool sub = subgroups && Limits.SubgroupReductions;
        int slot = ((half ? 1 : 0) * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0);
        if (Volatile.Read(ref _blockKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (_blockKernels[slot] is not { } kept)
            {
                var k = VulkanKernels.Blocks(half, width, sub ? Math.Min(width, Limits.Butterfly) : 0);
                kept = new VulkanKernel(k);
                Volatile.Write(ref _blockKernels[slot], kept);
            }

            return kept;
        }
    }

    // Runs the block lane over the decoding storages [q, keys, values, position, y]; false where it does not run here (not
    // offered at the shape, or its counts not made while a graph records).
    private bool RunBlocks(bool half, ReadOnlySpan<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        int rows = heads * rowsPerHead;
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        if (!BlocksOffered(storages, rows, span, dim) || _blockCounts is null && _capture is not null)
        {
            return false;
        }

        var counts = _blockCounts ??= Allocate(BlockCountRows, zeroed: true);
        int blocks = (span + VulkanKernels.AttentionBlockPositions - 1) / VulkanKernels.AttentionBlockPositions;
        Span<byte> b = stackalloc byte[36];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(0).I(variant.Window).F(variant.Softcap).Bytes;
        var part = Allocate(rows * blocks * (dim + 2), zeroed: false);
        try
        {
            DispatchKernel(BlocksKernel(half, BlocksWidth(dim), subgroups: true), RowGroups(rows), (uint)blocks, 1,
                [storages[0], storages[1], storages[2], storages[3], storages[4], part, counts], push);
            Interlocked.Increment(ref BlockLaneRuns);
        }
        finally
        {
            part.Release();                                                    // reused in queue order
        }

        return true;
    }

    // The float32 cache's decoding: a block lane (the block lane, the grouped one, its two-dispatch form) where it was
    // measured faster than the SIMT kernel (with its own measured splits) at the shape class, measured over a full cache as
    // the float16 cache's lanes are; false where the caller runs the SIMT kernel (no block lane offered or chosen, splits
    // forced by a test).
    private bool DecodeFloatByBlocks(Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        int rows = heads * rowsPerHead;
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        if (AttentionSplits is not null)
        {
            return false;
        }

        bool blocks = BlocksOffered(storages, rows, span, dim);
        bool grouped = blocks && GroupedOffered(storages, heads, rowsPerHead, steps, span, windowed, dim);   // the grouped block lane (VulkanBackend.BlocksGrouped.cs)
        bool parted = PartsOffered(storages, heads, rowsPerHead, steps, span, windowed, dim);             // its two-dispatch form (no memory model)
        if (!blocks && !parted)
        {
            return false;
        }

        if (GroupedLane == true && grouped)
        {
            return RunGrouped(false, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        if (PartsLane == true && parted)
        {
            return RunParts(false, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        if (BlocksLane == true && blocks)
        {
            return RunBlocks(false, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        // A choice of the lanes offered (the key's format says which: 90 to 97), run; false for the SIMT kernel's (0).
        bool Run(int c, ReadOnlySpan<Storage> bound) =>
            c == BlocksChoice && RunBlocks(false, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant)
            || c == GroupedChoice && RunGrouped(false, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant)
            || c == PartsChoice && RunParts(false, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);

        var key = new VulkanTuneKey(VulkanTuneOp.Attention, BlocksFloatFormat + (windowed ? 1 : 0) + (grouped ? GroupedFloatFormatShift : 0) + (parted ? PartsFloatFormatShift : 0),
            TuneSizes.Class(rows), TuneSizes.Class(rowsPerHead), TuneSizes.Class(steps), TuneSizes.Class(capacity), dim, windowed ? span : 0);
        if (!TryTuned(key, out int choice) || !(choice == 0 || blocks && choice == BlocksChoice || grouped && choice == GroupedChoice || parted && choice == PartsChoice))
        {
            choice = 0;
            if (CanTune)
            {
                var saved = storages.ToArray();
                int[] candidates = [0, .. blocks ? new[] { BlocksChoice } : [], .. grouped ? new[] { GroupedChoice } : [], .. parted ? new[] { PartsChoice } : []];
                WithScratch([0, 0, 0, 1, saved[4].Length], scratch =>
                {
                    Fill(scratch[3], 1, capacity - 1);
                    Storage[] bound = [saved[0], saved[1], saved[2], scratch[3], scratch[4]];
                    Attend(VulkanKernels.AttentionDecodeKernel, 0, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);   // its splits measured first, untimed
                    choice = Tune(key, candidates, 0, c =>
                    {
                        if (!Run(c, bound))
                        {
                            Attend(VulkanKernels.AttentionDecodeKernel, 0, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                        }
                    });
                });
            }
        }

        return choice != 0 && Run(choice, storages);
    }
}
