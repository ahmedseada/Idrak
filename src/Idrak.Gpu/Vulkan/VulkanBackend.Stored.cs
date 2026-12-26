// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

// The key/value caches of stored rows (KeyValueLayouts.Stored) on Vulkan: rows of bfloat16 values and rows of int8 codes
// after their float32 scales (one a row, or one a group of its values: PtxKernels.CodeScales), told from the row type's
// description (PtxKernels.StoredReadOf; float16 rows are the float16 cache's own kernels'). Each way has its write,
// rounding each row once as KeyValueLayouts.RoundRows does, and its span kernel (VulkanKernels.Stored.cs), which every
// attention over such a cache runs, reading the rows as stored; a prompt over int8 rows takes a float cache's tiled pass
// over its visible slots widened to float16, or to float32 where set (AttentionTiledStored).
internal sealed partial class VulkanBackend : IStoredKeyValueBackend
{
    // The stored caches' kernels: a slot per form, width class, reductions (subgroups or not) and form of int8 rows'
    // scales (CodeScales.Place), built on first use.
    private readonly VulkanKernel?[] _storedKernels = new VulkanKernel?[VulkanKernels.StoredForms * WidthClasses * 2 * PtxKernels.CodeScales.Places];
    private readonly Lock _storedLock = new();

    // How rows of `row` are read here: as PtxKernels.StoredReadOf says, int8 rows only of the scales this backend's kernels
    // take (VulkanKernels.CodesTake: float32 ones, a row's or a group's), else none.
    private static PtxKernels.StoredRead StoredReadHere(IElementType row, out PtxKernels.CodeScales scales)
    {
        var read = PtxKernels.StoredReadOf(row.Description, out scales);
        return read == PtxKernels.StoredRead.Codes8 && !VulkanKernels.CodesTake(scales) ? PtxKernels.StoredRead.None : read;
    }

    // Why a cache tensor of `bytes` bytes of rows of `row` would not be held here: rows no kernel here reads, a head size
    // they do not take, kernels off, a kernel binding more storages than the device gives a stage, or a tensor larger than
    // one storage the kernels bind (they have no windowed form; the host's would read the cache through its type).
    string? IStoredKeyValueBackend.WhyNoStoredKeyValues(IElementType row, int dim, long bytes)
    {
        ArgumentNullException.ThrowIfNull(row);
        var read = StoredReadHere(row, out var scales);
        if (VulkanKernels.StoredFormsOf(read) is not var (write, spans))
        {
            return $"{Name}'s kernels read cache rows of bfloat16 values and of int8 codes after their float32 scales, one a row or one a group of 4 to 32 values (float16 rows are the float16 cache's own), not {row.Name}";
        }

        if (KernelsOff)
        {
            return $"{Name}'s kernels are off (IDRAK_VULKAN_KERNELS=0)";
        }

        if (StoredDim(read, dim) is { } refusal)
        {
            return $"{Name} holds caches of {row.Name} of head sizes {refusal}, not {dim}";
        }

        foreach (var form in new[] { write, spans })
        {
            if (StoredKernel(form, Width, Limits.SubgroupReductions, scales).Bindings > _physical.Properties.MaxPerStageDescriptorStorageBuffers)
            {
                return $"{Name} binds fewer storages a stage than its cache kernels of {row.Name} take";
            }
        }

        return bytes > 4L * int.MaxValue || BlockBytes((int)((bytes + 3) / 4)) > MaxStorageBytes
            ? $"its {bytes:N0} bytes a layer's keys exceed the {MaxStorageBytes:N0} bytes a storage {Name} binds" : null;
    }

    void IStoredKeyValueBackend.KeyValueWriteStored(IElementType row, Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position,
        int heads, int steps, int capacity, int dim)
    {
        var (read, write, _) = StoredFits(row, dim, keys, values, cacheKeys, cacheValues, position);
        if (heads <= 0 || steps <= 0)
        {
            return;
        }

        Span<byte> b = stackalloc byte[16];
        if (read == PtxKernels.StoredRead.Codes8)
        {
            // A workgroup a row: the keys' rows, then the values'.
            _ = StoredReadHere(row, out var scales);
            DispatchKernel(StoredKernel(write, Width, Limits.SubgroupReductions, scales), RowGroups(2L * heads * steps), 1, 1, [keys, values, cacheKeys, cacheValues, position],
                new Push(b).I(heads).I(steps).I(capacity).I(dim).Bytes);
            return;
        }

        long n = 2L * heads * steps * (dim / 2);                              // the keys' words, then the values'
        DispatchKernel(StoredKernel(write, Width, Limits.SubgroupReductions), GridGroups(n), 1, 1, [keys, values, cacheKeys, cacheValues, position],
            new Push(b).I(heads).I(steps).I(capacity).I(dim / 2).Bytes);
    }

    void IStoredKeyValueBackend.AttentionSpansStored(IElementType row, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position,
        Storage? bias, Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        var (_, _, spans) = StoredFits(row, dim, q, keys, values, y);
        if ((starts is null) != (ends is null) || starts is null && position is null || kvHeads <= 0 || heads % kvHeads != 0)
        {
            throw new ArgumentException($"Attention over a cache of {row.Name} takes either both tables of ranges or the position, and query heads in whole groups of the cache's rows.");
        }

        ReadOnlySpan<Storage?> optional = [starts, ends, position, bias];
        foreach (var s in optional)
        {
            if (s is not null)
            {
                StoredFits(row, dim, s);
            }
        }

        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        // Absent operands are bound to q (not read): flags bit 0 the tables, bit 1 the bias (as the float16 span kernel's).
        int flags = (starts is null ? 0 : 1) | (bias is null ? 0 : 2);
        Span<Storage> storages = [q, keys, values, starts ?? q, ends ?? q, position ?? q, bias ?? q, y];
        Span<byte> b = stackalloc byte[52];
        var push = new Push(b).I(heads).I(rows).I(capacity).I(dim).I(heads / kvHeads).I(Math.Max(1, headsPerTable)).F(scale).F(variant.Softcap).I(flags)
            .I(Math.Max(1, steps)).I(variant.Window).I(Math.Max(1, biasRows)).I(biasColumns).Bytes;
        int rowsPerBlock = VulkanKernels.TiledAttentionRows(Width);
        long blocks = (long)heads * ((rows + rowsPerBlock - 1) / rowsPerBlock);
        _ = StoredReadHere(row, out var scales);
        DispatchKernel(StoredKernel(spans, Width, Limits.SubgroupReductions, scales), RowGroups(blocks), 1, 1, storages, push);
    }

    // A prompt over int8 rows through a float cache's tiled pass: the slots the prompt's rows can see widened (each value
    // its code times its group's scale, as the span kernel reads a value) into two storages taken for the call (reused in
    // queue order), then that cache's pass over them, its lanes measured as its own prompts' are. By default to float16
    // (stored_widen_f16, rounded as the float16 cache's write rounds: the float16 cache's tiled pass, its cooperative lanes
    // among them); with ComputeResources.StoredPromptsInFloat32 (IDRAK_KV_PROMPT_WIDEN=float32) to float32, every value
    // exact (stored_widen_f32: the float32 cache's AttentionTiledKernel). False where the rows are not int8 rows, the
    // variant is merged, kernels are off, a head the kernels do not take, the widened rows past a binding or their
    // storages not to be had (the span kernel attends: AttentionSpansStored).
    bool IStoredKeyValueBackend.AttentionTiledStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        var read = StoredReadHere(row, out var scales);
        bool exact = ComputeResources.StoredPromptsInFloat32;
        long floats = (long)heads * capacity * (exact ? dim : dim / 2);    // the widened rows' words
        if (read != PtxKernels.StoredRead.Codes8 || variant.Merged > 0 || KernelsOff || StoredDim(read, dim) is not null || steps <= 0 || heads <= 0
            || rowsPerHead <= 0 || capacity <= 0 || floats > int.MaxValue || BlockBytes((int)floats) > MaxStorageBytes || !Fit(q, keys, values, position, y))
        {
            return false;
        }

        Storage? widenedKeys = null, widenedValues = null;
        try
        {
            try
            {
                widenedKeys = Allocate((int)floats, zeroed: false);
                widenedValues = Allocate((int)floats, zeroed: false);
            }
            catch (Exception e) when (Idrak.Abstraction.Training.OutOfMemoryPolicies.IsAllocationFailure(e))
            {
                return false;
            }

            var widen = StoredKernel(exact ? VulkanKernels.StoredForm.CodesWiden : VulkanKernels.StoredForm.CodesWidenHalf, Width, subgroups: false, scales);
            Span<byte> b = stackalloc byte[16];
            var push = new Push(b).I(heads * capacity).I(capacity).I(steps).I(dim).Bytes;
            DispatchKernel(widen, GridGroups(floats), 1, 1, [keys, widenedKeys, position], push);
            DispatchKernel(widen, GridGroups(floats), 1, 1, [values, widenedValues, position], push);
            if (exact)
            {
                AttentionTiledKernel(q, widenedKeys, widenedValues, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }
            else
            {
                AttendTiled(half: true, [q, widenedKeys, widenedValues, position, y], heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }
        }
        finally
        {
            widenedKeys?.Release();                                            // reused in queue order
            widenedValues?.Release();
        }

        Interlocked.Increment(ref s_tiledStoredRuns);
        return true;
    }

    // Prompts over int8 rows that took the tiled pass over their widened rows (tests: TiledStoredRunsForTests).
    private static int s_tiledStoredRuns;

    /// <summary>Prompts over int8 rows that took a float cache's tiled pass over their widened rows, in this process (tests).</summary>
    internal static int TiledStoredRunsForTests => Volatile.Read(ref s_tiledStoredRuns);

    // Decoding through the stored rows' decoding kernel (attention_decode_sb, attention_decode_s8: the float16 cache's
    // decoding kernel with the rows read as stored; over int8 rows also the grouped block lane and its parts form, measured
    // against it, below).
    // decoding kernel with the rows read as stored), its width and splits measured per shape as every decoding kernel's
    // (Attend: format 140 bfloat16 rows, 150 int8 rows of a scale a row, 200 + 4 · CodeScales.Place int8 rows of a scale a
    // group; 3 more windowed: apart from the float16 lanes' 24 + 8 · offered and the block lane's 90), the splits merged by
    // attention_combine.
    bool IStoredKeyValueBackend.AttentionDecodeStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        var read = StoredReadHere(row, out var scales);
        if (variant.Merged > 0 || VulkanKernels.StoredDecodeOf(read) is not { } form)
        {
            return false;
        }

        StoredFits(row, dim, q, keys, values, position, y);
        Span<Storage> storages = [q, keys, values, position, y];
        int format = read != PtxKernels.StoredRead.Codes8 ? 140 : scales == PtxKernels.CodeScales.Row ? 150 : 200 + 4 * scales.Place;
        var kernel = AttentionKernel.OfStored(form, scales);
        if (read != PtxKernels.StoredRead.Codes8)
        {
            Attend(kernel, format, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return true;
        }

        // Over int8 rows the grouped block lane and its two-dispatch form (VulkanBackend.BlocksGrouped.cs: a cache head's
        // keys and values read once a block for all its query rows), where offered, measured against the SIMT kernel under
        // a key of their own (1000 + 8 · the scales' place, + 1 windowed, + 2 the grouped lane offered, + 4 its parts form):
        // a choice measured without a lane is not kept. A forced split count (AttentionSplits) takes the SIMT kernel.
        int rows = heads * rowsPerHead;
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        bool grouped = AttentionSplits is null && rows > 0 && GroupedOffered(storages, heads, rowsPerHead, steps, span, windowed, dim);
        bool parted = AttentionSplits is null && rows > 0 && PartsOffered(storages, heads, rowsPerHead, steps, span, windowed, dim);
        int choice = 0;
        if (GroupedLane == true && grouped)
        {
            choice = GroupedChoice;
        }
        else if (PartsLane == true && parted)
        {
            choice = PartsChoice;
        }
        else if (grouped || parted)
        {
            var key = new VulkanTuneKey(VulkanTuneOp.Attention, 1000 + 8 * (scales == PtxKernels.CodeScales.Row ? 0 : 1 + scales.Place) + (windowed ? 1 : 0)
                + (grouped ? 2 : 0) + (parted ? 4 : 0), TuneSizes.Class(rows), TuneSizes.Class(rowsPerHead), TuneSizes.Class(steps), TuneSizes.Class(capacity), dim,
                windowed ? span : 0);
            int[] candidates = [0, .. grouped ? new[] { GroupedChoice } : [], .. parted ? new[] { PartsChoice } : []];
            if (!TryTuned(key, out choice) || Array.IndexOf(candidates, choice) < 0)
            {
                choice = 0;
                if (CanTune)
                {
                    choice = MeasureStoredDecodeLanes(key, candidates, kernel, format, scales, storages.ToArray(), heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }
            }
        }

        RunStoredDecodeLane(choice, kernel, format, scales, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        return true;
    }

    // Measures the SIMT kernel over int8 rows (its own split settled first, untimed, unless at its formula's it is past the
    // margin of the quickest other lane: FamilyOutpaced) against the grouped lanes over a full cache (the position read from
    // a scratch storage holding capacity - 1), the outputs written to a scratch storage.
    private int MeasureStoredDecodeLanes(VulkanTuneKey key, int[] candidates, AttentionKernel kernel, int format, PtxKernels.CodeScales scales, Storage[] storages,
        int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        int chosen = 0;
        WithScratch([0, 0, 0, 1, storages[4].Length], scratch =>
        {
            Fill(scratch[3], 1, capacity - 1);
            Storage[] bound = [storages[0], storages[1], storages[2], scratch[3], scratch[4]];
            void Run(int c) => RunStoredDecodeLane(c, kernel, format, scales, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            bool outpaced = FamilyOutpaced(key, candidates, 0, Run);
            if (!outpaced)
            {
                Run(0);                                                    // its own choice settled first, untimed
            }

            chosen = Tune(key, outpaced ? candidates[1..] : candidates, outpaced ? -1 : 0, Run);
        });
        return chosen;
    }

    // Runs decoding lane `choice` over int8 rows: GroupedChoice the grouped block lane, PartsChoice its two-dispatch form,
    // else (or where one of them does not run here) the SIMT kernel.
    private void RunStoredDecodeLane(int choice, AttentionKernel kernel, int format, PtxKernels.CodeScales scales, Span<Storage> storages, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        if (choice == GroupedChoice && RunGrouped(false, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant, scales)
            || choice == PartsChoice && RunParts(false, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant, scales))
        {
            return;
        }

        Attend(kernel, format, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // The head sizes the kernels of `read` take, or null where they take `dim`: even (bfloat16, two values a word) or a
    // multiple of 4 (int8 codes, four a word), up to the attention kernels' largest.
    private static string? StoredDim(PtxKernels.StoredRead read, int dim) =>
        read == PtxKernels.StoredRead.Codes8
            ? dim > 0 && dim % 4 == 0 && dim <= VulkanKernels.AttentionMaxDim ? null : $"a multiple of 4 up to {VulkanKernels.AttentionMaxDim}"
            : dim > 0 && dim % 2 == 0 && dim <= VulkanKernels.AttentionMaxDim ? null : $"even up to {VulkanKernels.AttentionMaxDim}";

    // A stored cache's operation runs on the device only: rows its kernels read, the head size held and every storage in
    // one binding, else it is refused naming the reason (no host path holds such a cache here).
    private (PtxKernels.StoredRead Read, VulkanKernels.StoredForm Write, VulkanKernels.StoredForm Spans) StoredFits(IElementType row, int dim,
        params ReadOnlySpan<Storage> storages)
    {
        var read = StoredReadHere(row, out _);
        if (VulkanKernels.StoredFormsOf(read) is not var (write, spans) || StoredDim(read, dim) is not null)
        {
            throw new NotSupportedException($"A key/value cache of {row.Name} of head size {dim} has no kernels on {Name}.");
        }

        if (!Fit(storages))
        {
            throw new NotSupportedException(KernelsOff
                ? $"A key/value cache of {row.Name} needs {Name}'s kernels, which IDRAK_VULKAN_KERNELS=0 turned off."
                : $"A key/value cache of {row.Name}'s storage is larger than {Name} binds ({MaxStorageBytes:N0} bytes); cache float32 there (IDRAK_KV_CACHE_TYPE=float32).");
        }

        return (read, write, spans);
    }

    // The stored cache's kernel of `form` at `width`, its reductions in subgroups where the device has them and `subgroups`
    // asks, for int8 rows of `scales`: built into its slot the first time.
    private VulkanKernel StoredKernel(VulkanKernels.StoredForm form, int width, bool subgroups, PtxKernels.CodeScales scales = default)
    {
        bool sub = subgroups && Limits.SubgroupReductions;
        int slot = ((((int)form * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0))
            * PtxKernels.CodeScales.Places) + scales.Place;
        if (Volatile.Read(ref _storedKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_storedLock)
        {
            if (_storedKernels[slot] is not { } kept)
            {
                kept = new VulkanKernel(VulkanKernels.Stored(form, width, sub ? Math.Min(width, Limits.Butterfly) : 0, scales));
                Volatile.Write(ref _storedKernels[slot], kept);
            }

            return kept;
        }
    }
}
