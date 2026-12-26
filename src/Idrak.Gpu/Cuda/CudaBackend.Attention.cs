// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// The attention lanes (PtxKernels.Attention.cs) and the float16 key/value cache: each head size's two modules, loaded
// when that head size first attends (the plain one on any device; the tensor-core one with the kernels the device's
// features allow), and the measured choice among the lanes per shape. Decoding over a float32 cache: the existing
// attention_decode_f32 with its own measured splits, or the SIMT lane with its splits. Decoding over a float16 cache:
// the tensor-core lane combined in one kernel (one block, or a cluster of 2, 4 or 8 through distributed shared memory)
// or by a second kernel after any split count; the SIMT lane where the device has no tensor-core kernel for it or the
// layer has a window or capped scores. Prompts over a float32 cache: attention_flash4_f32 or the tensor cores with
// every operand in three bfloat16 terms; over a float16 cache: the tensor cores with float16 operands. Everything else
// over a float16 cache (image spans, a position bias, windows and caps outside the lanes, head sizes the lanes do not
// take) runs on the float16 span kernels, which read the cache as stored too (SpansHalf): no path widens it.
internal sealed unsafe partial class CudaBackend : IHalfKeyValueBackend
{
    // One head size's lanes: the plain module's kernels and the tensor-core module's, by PtxKernels' slots (zero where a
    // kernel was not made or its module did not load).
    private sealed class AttentionLanes
    {
        public readonly CudaFunction?[] Plain = new CudaFunction?[PtxKernels.PlainSlots];
        public readonly CudaFunction?[] Tensor = new CudaFunction?[PtxKernels.TensorSlots];
        public bool Loaded;
    }

    // A slot per head size the lanes take (dim / 32 − 1), made up front; each is loaded when its head size first attends.
    private readonly AttentionLanes[] _attention = [.. Enumerable.Range(0, PtxKernels.AttentionMaxDim / 32).Select(_ => new AttentionLanes())];

    /// <summary>Tests and benchmarks: the decoding lane and split count (lane · 128 + splits; see DecodeLanes) instead of the measured one.</summary>
    internal static int? ForcedDecodeLane { get; set; }

    /// <summary>Tests and benchmarks: the prompt lane over a float32 cache (0 attention_flash4_f32, 1 the tensor cores) instead of the measured one.</summary>
    internal static int? ForcedPromptLane { get; set; }

    /// <summary>Tests: the generic float16 span kernel even where the tiled one takes the head size (true), instead of the tiled one where it loads.</summary>
    internal static bool ForcedGenericHalfSpans { get; set; }

    // The lanes of head size `dim` (loaded on its first use), or null where the lanes do not take it.
    private AttentionLanes? Lanes(int dim)
    {
        if (!PtxKernels.AttentionTakes(dim))
        {
            return null;
        }

        var lanes = _attention[dim / 32 - 1];
        if (Volatile.Read(ref lanes.Loaded))
        {
            return lanes;
        }

        lock (lanes)
        {
            if (!lanes.Loaded)
            {
                LoadLanes(lanes, dim);
                Volatile.Write(ref lanes.Loaded, true);
            }
        }

        return lanes;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadLanes(AttentionLanes lanes, int dim)
    {
        // Each generator lists the kernels it writes (each text generated again in another form lists them anew).
        var plain = new List<PtxKernels.AttentionKernel>();
        Load(Ptx(header => PtxKernels.AttentionPlain(header, dim, Anew(plain))), plain, lanes.Plain, $"the attention lanes of head size {dim}", refusable: false);
        var tensor = new List<PtxKernels.AttentionKernel>();
        if (Ptx(header => PtxKernels.AttentionTensor(header, dim, _limits.Features, Anew(tensor)), made => made ?? "") is ({ }, var text))
        {
            Load(text, tensor, lanes.Tensor, $"the tensor-core attention lanes of head size {dim}", refusable: _limits.PlainOnly);
        }

        // The clusters in a module of their own: one the driver refuses leaves the lanes above (its slots stay empty).
        var clustered = new List<PtxKernels.AttentionKernel>();
        if (Ptx(header => PtxKernels.AttentionClustered(header, dim, _limits.Features, Anew(clustered)), made => made ?? "") is ({ }, var clusters))
        {
            Load(clusters, clustered, lanes.Tensor, $"the clustered attention lanes of head size {dim}", refusable: _limits.PlainOnly);
        }

        static List<PtxKernels.AttentionKernel> Anew(List<PtxKernels.AttentionKernel> kernels)
        {
            kernels.Clear();
            return kernels;
        }

        // `refusable`: a text the device runs as one that loads only plain texts (IDRAK_CUDA_HIDE=plain) may refuse.
        void Load(PtxText source, List<PtxKernels.AttentionKernel> kernels, CudaFunction?[] slots, string what, bool refusable)
        {
            if (LoadModuleText(what, source, out string? reason) is not { } loaded)
            {
                KeepPath($"{what}: not loaded, the kernels before them run ({reason})");
                if (!refusable)
                {
                    KeepFailure($"{what}: {reason}");
                }

                return;
            }

            using var quiet = DeviceException.Handled();
            try
            {
                foreach (var kernel in kernels)
                {
                    slots[kernel.Slot] = loaded.Function(kernel.Name, kernel.Parameters, 0, -1);
                }

            }
            catch (CudaException e)
            {
                foreach (var kernel in kernels)
                {
                    slots[kernel.Slot] = null;                         // this module's kernels only
                }

                KeepFailure($"{what}: {e.Message}");
            }
        }
    }

    // ------------------------------------------------------------------ the float16 cache

    // A float16 cache of any even head size a generic span class takes, where that class's module loads here; a head size
    // the lanes take also needs their write, SIMT split and combine (the lanes then decode and prompt over it).
    bool IHalfKeyValueBackend.HoldsHalfKeyValues(int dim) => HalfGeneric(dim) is { Write: not null }
        && (!PtxKernels.AttentionTakes(dim) || HalfLaneKernels(dim) is { } lanes && lanes.Plain[PtxKernels.SimtPartSlot + 1] != 0 && lanes.Plain[PtxKernels.CombineSlot] != 0);

    // Why a float16 cache tensor of `words` four-byte words would not be held here: a head size no float16 kernel takes
    // (odd: two values a word; past the generic span kernel's largest class), a class whose span kernel needs more shared
    // memory a block than the device gives, kernels of the head size that did not load (the class's module; where the
    // lanes take the head size, also their write, SIMT split and combine), or a tensor larger than one storage holds
    // (int.MaxValue words; the writes index the cache's words with 32 bits, which that keeps within).
    string? IHalfKeyValueBackend.WhyNoHalfKeyValues(int dim, long words)
    {
        int d = PtxKernels.SpanHalfGenericDim(dim);
        if (d == 0)
        {
            return $"{Name} holds float16 key/value caches of even head sizes up to {PtxKernels.SpanHalfGenericMaxDim}, not {dim}";
        }

        if (PtxKernels.SpanHalfGenericShared(d) > _limits.SharedPerBlockOptin)
        {
            return $"{Name}'s float16 cache kernel of head size {dim} takes {PtxKernels.SpanHalfGenericShared(d):N0} bytes of shared memory a block, more than the "
                + $"{_limits.SharedPerBlockOptin:N0} the device gives one";
        }

        if (!((IHalfKeyValueBackend)this).HoldsHalfKeyValues(dim))
        {
            return $"{Name}'s float16 key/value cache kernels of head size {dim} did not load here";
        }

        return words > int.MaxValue ? $"its {words:N0} four-byte words a layer's keys exceed the {int.MaxValue:N0} one storage holds on {Name}" : null;
    }

    void IHalfKeyValueBackend.KeyValueWriteHalf(Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps,
        int capacity, int dim)
    {
        using var operation = EnterOperation();
        int n = heads * steps * dim;                                        // pairs of keys, then of values
        if (HalfLaneKernels(dim) is { } lanes)
        {
            Launch1D(lanes.Plain[PtxKernels.HalfWriteSlot], n, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(n));
            return;
        }

        Launch1D(HalfGenericOf(dim).Write, n, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(dim / 2), U(n));
    }

    void IHalfKeyValueBackend.AttentionSpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias,
        Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        using var operation = EnterOperation();
        SpansHalf(q, keys, values, starts, ends, position, bias, y, heads, kvHeads, headsPerTable, rows, steps, capacity, dim, biasRows, biasColumns, scale, variant);
    }

    void IHalfKeyValueBackend.AttentionDecodeHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        using var operation = EnterOperation();
        if (HalfLaneKernels(dim) is not { } lanes)
        {
            // A head size the lanes do not take: the span kernels, causal from the position (each cache row its queries').
            SpansHalf(q, keys, values, null, null, position, null, y, heads, heads, 1, rowsPerHead, steps, capacity, dim, 1, 0, scale, variant);
            return;
        }

        var a = new LaneAttention(1, q, keys, values, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        bool tensor = variant.IsPlain && lanes.Tensor[PtxKernels.MmaCluster(0)] != 0;
        Span<int> candidates = stackalloc int[4 + 2 * SplitCountsLength];
        int count = 0, limit = Math.Clamp(capacity / 64, 1, 64);
        Span<int> splits = stackalloc int[SplitCountsLength];
        splits = splits[..DecodeSplitCounts(limit, DecodeBlocks(heads, rowsPerHead), splits)];
        int formula, formulaAt = -1, forcedAt = -1;                      // positions as the candidates are placed (Place)
        if (tensor)
        {
            // One kernel: one block, or the clusters the device runs (each split at least the block's turn of 64 positions).
            formula = 128 + 1;
            for (int c = 0; c < PtxKernels.AttentionClusters.Length; c++)
            {
                int size = PtxKernels.AttentionClusters[c];
                if (lanes.Tensor[PtxKernels.MmaCluster(c)] is not null && size <= limit)
                {
                    (formula, formulaAt) = (128 + size, count);
                    Place(128 + size, candidates);
                }
            }

            // Two kernels: the splits' parts, then their combine.
            foreach (int s in splits)
            {
                if (s >= 2)
                {
                    Place(256 + s, candidates);
                }
            }
        }
        else
        {
            Span<int> simt = stackalloc int[SplitCountsLength];
            simt = simt[..DecodeSplitCounts(SimtSplits(capacity), DecodeBlocks(heads, rowsPerHead), simt)];
            foreach (int s in simt)
            {
                Place(384 + s, candidates);
            }

            formulaAt = Math.Min(simt.Length - 1, 4);                          // the SIMT lanes placed from 0
            formula = candidates[formulaAt];
        }

        candidates = candidates[..count];
        var key = new TuneKey(TuneOp.DecodeSplits, WindowedTuning(42, variant, capacity), TuneSizes.Class(heads * rowsPerHead), TuneSizes.Class(capacity), dim,
            rowsPerHead);
        int choice = ForcedDecodeLane is int forced ? Offered(forced, forcedAt, candidates)
            : TryTuned(key, candidates, formula, out int known) ? known : MeasureLanes(key, candidates.ToArray(), formulaAt, a, lanes, null);
        RunLane(choice, a, lanes, P(position), null, MayRepeat([P(y)], [P(q), P(keys), P(values), P(position)]));

        // A lane placed among the candidates, its position noted where it is the forced one (ForcedDecodeLane).
        void Place(int lane, Span<int> placed)
        {
            forcedAt = ForcedDecodeLane == lane ? count : forcedAt;
            placed[count++] = lane;
        }
    }

    // A prompt over a float16 cache: the tensor cores' prompt lane where the head size has one (plain causal), else, for a
    // head past FlashMaxDim (the decoding lanes would take the prompt's rows otherwise), the float16 span kernels causal
    // from the position (each cache row its queries', a window and a cap as the variant has them); false otherwise (the
    // decoding pass).
    bool IHalfKeyValueBackend.AttentionTiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        using var operation = EnterOperation();
        if (!variant.IsPlain || variant.Merged > 0 || HalfLaneKernels(dim) is not { } lanes || lanes.Tensor[PtxKernels.PromptHalfSlot] == 0)
        {
            int fd = PtxKernels.SpanFloatDim(dim);
            if (dim <= PtxKernels.FlashMaxDim || variant.Merged > 0 || dim > Capabilities.TiledAttentionHeadDim
                || !(fd > 0 && !ForcedGenericHalfSpans && HalfTiled(fd) is not null || HalfGeneric(dim) is not null))
            {
                return false;
            }

            SpansHalf(q, keys, values, null, null, position, null, y, heads, heads, 1, rowsPerHead, steps, capacity, dim, 1, 0, scale, variant);
            return true;
        }

        LaunchPrompt(lanes.Tensor[PtxKernels.PromptHalfSlot], q, keys, values, position, y, heads, rowsPerHead, steps, capacity, scale,
            MayRepeat([P(y)], [P(q), P(keys), P(values), P(position)]));
        return true;
    }

    // The lanes of a float16 cache of head size `dim` (their kernels loaded), or null where the lanes do not take it (the
    // span kernels then attend and write: SpansHalf, HalfGeneric).
    private AttentionLanes? HalfLaneKernels(int dim) =>
        PtxKernels.AttentionTakes(dim) && Lanes(dim) is { } lanes && lanes.Plain[PtxKernels.HalfWriteSlot] != 0 ? lanes : null;

    // ------------------------------------------------------------------ the float16 span kernels

    // A float16 span module's kernels (zero where its module cannot run here), loaded when first needed.
    private sealed class HalfSpanKernels
    {
        public CudaFunction? Attention;
        public CudaFunction? Write;
        public bool Loaded;
    }

    // A slot per class of the generic float16 span kernel (PtxKernels.SpansHalf.cs), and per padded head size of the tiled
    // one (PtxKernels.SpansTiled.cs), made up front; each loaded when a head size of it first attends.
    private readonly HalfSpanKernels[] _halfGeneric = [.. Enumerable.Range(0, PtxKernels.SpanHalfGenericClasses).Select(_ => new HalfSpanKernels())];
    private readonly HalfSpanKernels[] _halfTiled = [.. Enumerable.Range(0, PtxKernels.SpanSlots).Select(_ => new HalfSpanKernels())];

    // Attention over float16 caches as stored (IHalfKeyValueBackend.AttentionSpansHalf): the tiled kernel where it takes
    // the head size (a multiple of 4 up to 256) and its module loads here (the device's shared memory holds its tiles),
    // else the generic one of the head size's class.
    private void SpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias, Storage y, int heads,
        int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale, AttentionVariant variant)
    {
        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        int fd = PtxKernels.SpanFloatDim(dim);
        CudaFunction? kernel;
        int blockRows, shared;
        if (fd > 0 && !ForcedGenericHalfSpans && HalfTiled(fd) is { } tiled)
        {
            (kernel, blockRows, shared) = (tiled.Attention, PtxKernels.SpanFloatRows(fd), PtxKernels.SpanHalfShared(fd));
        }
        else
        {
            int d = PtxKernels.SpanHalfGenericDim(dim);
            (kernel, blockRows, shared) = (HalfGenericOf(dim).Attention, PtxKernels.SpanHalfGenericRows(d), PtxKernels.SpanHalfGenericShared(d));
        }

        static ulong Optional(Storage? storage) => storage is null ? 0UL : P(storage);
        bool repeatable = MayRepeat([P(y)], [P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias)]);
        Launch(new LaunchSettings(Shared: (uint)shared, Repeatable: repeatable), kernel, (uint)((rows + blockRows - 1) / blockRows), (uint)heads, 1, 128, 1,
            P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias), P(y), U(rows), U(capacity), U(dim), F(scale),
            U(heads / kvHeads), U(Math.Max(1, headsPerTable)), F(variant.Softcap), U(Math.Max(1, steps)), U(variant.Window), U(Math.Max(1, biasRows)),
            U(biasColumns));
    }

    // The generic float16 span module of head size `dim`'s class, or the reason there is none.
    private HalfSpanKernels HalfGenericOf(int dim) =>
        HalfGeneric(dim) ?? throw new NotSupportedException($"A float16 key/value cache of head size {dim} has no kernels on {Name}.");

    // The generic float16 span module of head size `dim`'s class (loaded on first use), or null where no class takes the
    // head size or its module cannot run here.
    private HalfSpanKernels? HalfGeneric(int dim)
    {
        int d = PtxKernels.SpanHalfGenericDim(dim);
        if (d == 0)
        {
            return null;
        }

        var slot = _halfGeneric[PtxKernels.SpanHalfGenericSlot(d)];
        if (!Volatile.Read(ref slot.Loaded))
        {
            lock (slot)
            {
                if (!slot.Loaded)
                {
                    var ((name, _), text) = Ptx(header => PtxKernels.SpanHalfGenericModule(header, d), made => made.Source);
                    LoadHalfSpans(slot, name, text, PtxKernels.SpanHalfGenericName(d), PtxKernels.SpanHalfGenericShared(d), PtxKernels.HalfWriteAnyName);
                    Volatile.Write(ref slot.Loaded, true);
                }
            }
        }

        return slot.Attention is not null ? slot : null;
    }

    // The tiled float16 span module of padded head size `d` (loaded on first use), or null where it cannot run here.
    private HalfSpanKernels? HalfTiled(int d)
    {
        var slot = _halfTiled[PtxKernels.SpanSlot(d)];
        if (!Volatile.Read(ref slot.Loaded))
        {
            lock (slot)
            {
                if (!slot.Loaded)
                {
                    var ((name, _), text) = Ptx(header => PtxKernels.SpanHalfModule(header, d), made => made.Source);
                    LoadHalfSpans(slot, name, text, PtxKernels.SpanHalfName(d), PtxKernels.SpanHalfShared(d), null);
                    Volatile.Write(ref slot.Loaded, true);
                }
            }
        }

        return slot.Attention is not null ? slot : null;
    }

    // Loads a float16 span module into `slot`: its attention kernel, of `dynamicBytes` of shared memory, and its write
    // where named. A module whose shared memory the device's reported limits do not hold is left (a path, judged before it
    // is loaded); one the driver refuses is a failure.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadHalfSpans(HalfSpanKernels slot, string moduleName, PtxText source, string attention, int dynamicBytes, string? write)
    {
        if (dynamicBytes > _limits.SharedPerBlockOptin)
        {
            KeepPath($"{moduleName}: not loaded, {SharedReason(attention, 0, dynamicBytes)}");
            return;
        }

        if (LoadModuleText(moduleName, source, out string? reason) is not { } loaded)
        {
            KeepPath($"{moduleName}: not loaded ({reason})");
            KeepFailure($"{moduleName}: {reason}");
            return;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            slot.Attention = loaded.Function(attention, PtxKernels.SpanHalfParameterCount, dynamicBytes, -1);
            if (write is not null)
            {
                slot.Write = loaded.Function(write, PtxKernels.HalfWriteAnyParameterCount, 0, -1);
            }

        }
        catch (CudaException e)
        {
            (slot.Attention, slot.Write) = (null, null);
            KeepPath($"{moduleName}: not loaded ({e.Message})");
            KeepFailure($"{moduleName}: {e.Message}");
        }
    }

    // ------------------------------------------------------------------ decoding lanes

    // A decoding attention's operands for the lanes: the cache form (0 float32, 1 float16), heads (the cache's rows), rows
    // per head (the query rows of a cache head), steps, capacity, head size, scale, variant.
    private readonly record struct LaneAttention(int Form, Storage Q, Storage Keys, Storage Values, Storage Y, int Heads, int RowsPerHead, int Steps,
        int Capacity, int Dim, float Scale, AttentionVariant Variant);

    // Decoding over a float32 cache through the lanes: attention_decode_f32 with its own measured splits (lane 0) or the
    // SIMT lane (384 + splits), measured per shape; false where the lanes do not take the head size (DecodeSplit runs).
    private bool DecodeLanes(int variant, in DecodeAttention attention, int heads, Storage position)
    {
        if (Lanes(attention.Dim) is not { } lanes || lanes.Plain[PtxKernels.SimtPartSlot] == 0 || lanes.Plain[PtxKernels.CombineSlot] == 0)
        {
            return false;
        }

        var counters = SplitCounters(attention.Rows);
        var config = DecodeConfig(variant, attention, counters);
        var a = new LaneAttention(0, attention.Q, attention.Keys, attention.Values, attention.Y, heads, attention.RowsPerHead, attention.Steps,
            attention.Capacity, attention.Dim, attention.Scale, attention.Variant);
        int limit = SimtSplits(attention.Capacity);
        Span<int> candidates = stackalloc int[1 + SplitCountsLength];
        int count = DecodeSplitCounts(limit, DecodeBlocks(heads, attention.RowsPerHead), candidates[1..]), forcedAt = ForcedDecodeLane == 0 ? 0 : -1;
        for (int i = 1; i <= count; i++)
        {
            candidates[i] += 384;
            forcedAt = ForcedDecodeLane == candidates[i] ? i : forcedAt;      // its position, noted as it is placed
        }

        candidates = candidates[..(count + 1)];
        candidates[0] = 0;
        var key = new TuneKey(TuneOp.DecodeSplits, variant + 40, TuneSizes.Class(attention.Rows), TuneSizes.Class(attention.Capacity), attention.Dim,
            attention.RowsPerHead);
        var existing = (attention, counters, config);
        int choice = ForcedDecodeLane is int forced ? Offered(forced, forcedAt, candidates)
            : TryTuned(key, candidates, 0, out int known) ? known : MeasureLanes(key, candidates.ToArray(), 0, a, lanes, existing);
        RunLane(choice, a, lanes, P(position), existing, MayRepeat([P(attention.Y)], [P(attention.Q), P(attention.Keys), P(attention.Values), P(position)]));
        return true;
    }

    // The most splits the SIMT lane is measured with: a split at least a block's turn of 16 positions, at most 64.
    private static int SimtSplits(int capacity) => Math.Clamp(capacity / 16, 1, 64);

    // The blocks a split of a decoding lane launches (RunLane's grid x: each head's rows of queries in blocks of
    // AttentionDecodeRows).
    private static int DecodeBlocks(int heads, int rowsPerHead) => heads * ((rowsPerHead + PtxKernels.AttentionDecodeRows - 1) / PtxKernels.AttentionDecodeRows);

    // A decoding lane's split counts into `values` (SplitCountsLength long): SplitCounts up to `limit`, then those whose
    // blocks (`blocks` a split) give the device's every SM one block and two (k · SMs / blocks, rounded up), where within
    // the limit and not among them already. A count from the powers of two and their halves alone can leave SMs idle (8
    // heads of 8 splits, 64 blocks, on a device of more SMs) or past the last whole wave; the counts placed after the
    // others, so the formula's place among them (the SIMT lanes' fifth) stays the count it was. Returns how many.
    private int DecodeSplitCounts(int limit, int blocks, Span<int> values) => DecodeSplitCounts(limit, blocks, _multiprocessors, values);

    /// <summary>
    /// A decoding lane's split counts for a device of <paramref name="multiprocessors"/> SMs (tests: as the backend offers
    /// them): SplitCounts up to <paramref name="limit"/>, then the counts whose <paramref name="blocks"/> a split give
    /// every SM one block and two, where within the limit and not among them; returns how many.
    /// </summary>
    internal static int DecodeSplitCounts(int limit, int blocks, int multiprocessors, Span<int> values)
    {
        int count = SplitCounts(limit, values);
        for (int k = 1; k <= 2 && blocks > 0; k++)
        {
            int fill = (k * multiprocessors + blocks - 1) / blocks;
            if (fill >= 2 && fill <= limit && values[..count].IndexOf(fill) < 0)
            {
                values[count++] = fill;
            }
        }

        return count;
    }

    // A forced lane (tests, benchmarks), refused where this shape does not offer it.
    // (`at`: its position among the candidates as they were placed, −1 where it is none of them).
    private static int Offered(int forced, int at, ReadOnlySpan<int> candidates) =>
        at >= 0 ? forced : throw new NotSupportedException($"The decoding lane {forced} is not offered here (offered: {string.Join(", ", candidates.ToArray())}).");

    // Measures the lanes' candidates over the filled lengths of DecodeTuneLengths (scratch positions), replayed with the
    // caches rotated past the L2 as a step reads each layer's (as MeasureDecode).
    private int MeasureLanes(TuneKey key, int[] candidates, int formulaAt, LaneAttention a, AttentionLanes lanes,
        (DecodeAttention Attention, Storage Counters, (int Splits, int MinChunk) Config)? existing)
    {
        int[] lengths = DecodeTuneLengths(a.Capacity);
        Storage? positions = null;
        ulong At(int i)
        {
            if (positions is null)
            {
                positions = Allocate(lengths.Length, zeroed: false);
                Upload([.. lengths.Select(n => n - 1f)], positions);
            }

            return P(positions) + (ulong)(4 * i);
        }

        try
        {
            return Tune(key, candidates, formulaAt, c =>
            {
                for (int i = 0; i < lengths.Length; i++)
                {
                    RunLane(c, a, lanes, At(i), existing);
                }
            }, part: (c, i) => RunLane(c, a, lanes, At(i), existing), parts: lengths.Length,
                replay: new Replayed([a.Keys, a.Values], (c, i, kv) => RunLane(c, a with { Keys = kv[0], Values = kv[1] }, lanes, At(i),
                    existing is { } e ? (e.Attention with { Keys = kv[0], Values = kv[1] }, e.Counters, e.Config) : null), lengths.Length) { Step = true });
        }
        finally
        {
            positions?.Release();
        }
    }

    // Runs decoding lane `choice` (lane · 128 + splits): 0 attention_decode_f32 with `existing`'s splits; 1 the tensor
    // cores combined in one kernel (splits = the cluster); 2 the tensor cores' parts and the combine; 3 SIMT (one split:
    // written directly; else the parts and the combine).
    // `repeatable`: whether its attention's launch may run again as it is (LaunchSettings.Repeatable).
    private void RunLane(int choice, in LaneAttention a, AttentionLanes lanes, ulong at,
        (DecodeAttention Attention, Storage Counters, (int Splits, int MinChunk) Config)? existing, bool repeatable = false)
    {
        int lane = choice / 128, splits = Math.Max(1, choice % 128);
        if (lane == 0)
        {
            var (attention, counters, (s, chunk)) = existing ?? throw new InvalidOperationException("The decoding lane 0 runs attention_decode_f32 over a float32 cache only.");
            RunDecode(attention, counters, s, chunk, at, repeatable);
            return;
        }

        int rows = a.Heads * a.RowsPerHead, zb = (a.RowsPerHead + PtxKernels.AttentionDecodeRows - 1) / PtxKernels.AttentionDecodeRows;
        uint gridX = (uint)(a.Heads * zb);
        bool direct = lane == 1 || (lane == 3 && splits == 1);
        Storage? part = direct ? null : Allocate(rows * splits * (a.Dim + 2), zeroed: false);
        try
        {
            ulong output = part is null ? P(a.Y) : P(part);
            Span<ulong> args = stackalloc ulong[20];
            int n = 0;
            args[n++] = P(a.Q);
            args[n++] = P(a.Keys);
            args[n++] = P(a.Values);
            args[n++] = at;
            args[n++] = output;
            args[n++] = U(a.RowsPerHead);
            args[n++] = U(a.Steps);
            args[n++] = U(a.Capacity);
            args[n++] = F(a.Scale);
            if (lane == 3)
            {
                args[n++] = U(a.Variant.Window);
                args[n++] = F(a.Variant.Softcap);
            }

            args[n++] = U((int)gridX);
            CudaFunction? kernel = lane switch
            {
                1 => lanes.Tensor[PtxKernels.MmaCluster(BitOperations.Log2((uint)splits))],
                2 => lanes.Tensor[PtxKernels.MmaPartSlot],
                _ => splits == 1 ? lanes.Plain[PtxKernels.SimtDirect(a.Form)] : lanes.Plain[PtxKernels.SimtPartSlot + a.Form],
            };
            Launch(new LaunchSettings(Repeatable: repeatable), kernel, gridX, (uint)splits, 1, PtxKernels.AttentionThreads, 1, args[..n]);
            if (part is not null)
            {
                n = 0;
                args[n++] = P(part);
                args[n++] = P(a.Y);
                args[n++] = U(splits);
                args[n++] = U(rows);
                Launch(lanes.Plain[PtxKernels.CombineSlot], (uint)rows, 1, 1, (uint)a.Dim, 1, args[..n]);
            }
        }
        finally
        {
            part?.Release();
        }
    }

    // ------------------------------------------------------------------ prompt lanes

    // A prompt over a float32 cache through the lanes: attention_flash4_f32 (0) or the tensor cores with every operand in
    // three bfloat16 terms (1), measured per shape (cold, as a prompt's operations are); false where the tensor-core
    // kernel is not here or the variant is not plain causal (Flash runs).
    private bool PromptLanes(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps, int capacity,
        int dim, float scale, AttentionVariant variant)
    {
        if (!variant.IsPlain || variant.Merged > 0 || Lanes(dim) is not { } lanes || lanes.Tensor[PtxKernels.PromptFloatSlot] == 0)
        {
            return false;
        }

        CudaFunction? prompt = lanes.Tensor[PtxKernels.PromptFloatSlot];
        void Run(int lane, bool repeatable)
        {
            if (lane == 1)
            {
                LaunchPrompt(prompt, q, keys, values, position, y, heads, rowsPerHead, steps, capacity, scale, repeatable);
            }
            else
            {
                Flash(q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant, repeatable);
            }
        }

        ReadOnlySpan<int> candidates = [0, 1];
        var key = new TuneKey(TuneOp.AttentionPath, 40, heads, TuneSizes.Class(rowsPerHead), TuneSizes.Class(capacity), dim);
        int choice = ForcedPromptLane is int forced and (0 or 1) ? forced                    // the two candidates
            : TryTuned(key, candidates, 1, out int known) ? known : Tune(key, candidates, 1, c => Run(c, false), cold: true);   // lane 1 at 1
        Run(choice, MayRepeat([P(y)], [P(q), P(keys), P(values), P(position)]));
        return true;
    }

    // A prompt kernel of the lanes: a block an m16 tile of a cache head's query rows (`repeatable`: LaunchSettings.Repeatable).
    private void LaunchPrompt(CudaFunction? kernel, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, float scale, bool repeatable = false)
    {
        uint tiles = (uint)((rowsPerHead + PtxKernels.AttentionPromptRows - 1) / PtxKernels.AttentionPromptRows);
        var settings = new LaunchSettings(Repeatable: repeatable);
        Launch(settings, kernel, tiles, (uint)heads, 1, PtxKernels.AttentionThreads, 1, P(q), P(keys), P(values), P(position), P(y), U(rowsPerHead), U(steps),
            U(capacity), F(scale), U((int)tiles));
    }
}
