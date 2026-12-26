// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// The key/value caches of stored rows (KeyValueLayouts.Stored): rows of int8 codes after their scales (one float32 or
// float16 scale over the row, or one a group of its values: PtxKernels.CodeScales), of bfloat16 and of float16 values,
// told from the row type's description (PtxKernels.StoredReadOf). Each class of head size, way of reading and form of the
// scales has its module (PtxKernels.SpansStored.cs): the cache's write, rounding each row once as
// KeyValueLayouts.RoundRows does, and the span kernel every attention over such a cache runs but a decoding step (a
// prompt, the composed paths, image spans), which reads the rows as stored and widens each value in a register only. A
// decoding step over bfloat16 or int8 rows runs the decoding lane below (PtxKernels.AttentionStored), and the attention
// layer's fused heads' pass (norm_rope_heads_f32, CudaBackend.NormRopeHeadsKernel) writes such rows itself with the
// write's rounding.
internal sealed unsafe partial class CudaBackend : IStoredKeyValueBackend
{
    // A slot per way of reading, class of head size and form of int8 rows' scales (CodeScales.Place; 0 for other rows),
    // made up front; each loaded when a head size of it is first used.
    private readonly HalfSpanKernels[,,] _stored = MakeStoredSlots();

    private static HalfSpanKernels[,,] MakeStoredSlots()
    {
        var slots = new HalfSpanKernels[4, PtxKernels.SpanHalfGenericClasses, PtxKernels.CodeScales.Places];
        for (int read = 0; read < 4; read++)
        {
            for (int c = 0; c < PtxKernels.SpanHalfGenericClasses; c++)
            {
                for (int place = 0; place < PtxKernels.CodeScales.Places; place++)
                {
                    slots[read, c, place] = new HalfSpanKernels();
                }
            }
        }

        return slots;
    }

    // Why a cache tensor of `bytes` bytes of rows of `row` would not be held here: rows no kernel here reads, a head size
    // their class does not take, a class whose kernel needs more shared memory a block than the device gives, a module
    // that did not load, or a tensor past one storage (int.MaxValue four-byte words; the kernels index it with 32 bits).
    string? IStoredKeyValueBackend.WhyNoStoredKeyValues(IElementType row, int dim, long bytes)
    {
        ArgumentNullException.ThrowIfNull(row);
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        if (read == PtxKernels.StoredRead.None)
        {
            return $"{Name}'s kernels read cache rows of 16-bit floats and of 8-bit codes after their float32 or float16 scales (one a row, or one a group of 4 to 32 values), not {row.Name}";
        }

        int d = PtxKernels.SpanStoredDim(dim, read);
        if (d == 0)
        {
            return $"{Name} holds caches of {row.Name} of head sizes up to {PtxKernels.SpanHalfGenericMaxDim} {(read == PtxKernels.StoredRead.Codes8 ? "a multiple of 4" : "even")}, not {dim}";
        }

        if (PtxKernels.SpanStoredShared(d, read, scales) > _limits.SharedPerBlockOptin)
        {
            return $"{Name}'s cache kernel of {row.Name} of head size {dim} takes {PtxKernels.SpanStoredShared(d, read, scales):N0} bytes of shared memory a block, more than the "
                + $"{_limits.SharedPerBlockOptin:N0} the device gives one";
        }

        if (Stored(read, dim, scales) is null)
        {
            return $"{Name}'s cache kernels of {row.Name} of head size {dim} did not load here";
        }

        return bytes > 4L * int.MaxValue ? $"its {bytes:N0} bytes a layer's keys exceed the {4L * int.MaxValue:N0} one storage holds on {Name}" : null;
    }

    void IStoredKeyValueBackend.KeyValueWriteStored(IElementType row, Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position,
        int heads, int steps, int capacity, int dim)
    {
        using var operation = EnterOperation();
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        var kernels = StoredOf(read, row, dim, scales);
        if (read == PtxKernels.StoredRead.Codes8)
        {
            int rows = 2 * heads * steps;                                   // a warp a row: the keys' rows, then the values'
            Launch1D(kernels.Write, 32 * rows, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(dim), U(rows));
            return;
        }

        int n = heads * steps * dim;                                        // pairs of keys, then of values
        Launch1D(kernels.Write, n, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(dim / 2), U(n));
    }

    void IStoredKeyValueBackend.AttentionSpansStored(IElementType row, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position,
        Storage? bias, Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        using var operation = EnterOperation();
        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        var kernels = StoredOf(read, row, dim, scales);
        int d = PtxKernels.SpanStoredDim(dim, read);
        static ulong Optional(Storage? storage) => storage is null ? 0UL : P(storage);
        bool repeatable = MayRepeat([P(y)], [P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias)]);
        int blockRows = PtxKernels.SpanHalfGenericRows(d);
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.SpanStoredShared(d, read, scales), Repeatable: repeatable);
        Launch(settings, kernels.Attention, (uint)((rows + blockRows - 1) / blockRows), (uint)heads, 1, 128, 1,
            P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias), P(y), U(rows), U(capacity), U(dim), F(scale),
            U(heads / kvHeads), U(Math.Max(1, headsPerTable)), F(variant.Softcap), U(Math.Max(1, steps)), U(variant.Window), U(Math.Max(1, biasRows)),
            U(biasColumns));
    }

    // ------------------------------------------------------------------ a prompt's tiled pass

    // A prompt over int8 rows through a float cache's tiled kernels: the slots the prompt's rows can see widened (each value
    // its code times its group's scale, as the span kernel reads a value) into two blocks kept for the purpose, a layer
    // after another, then that cache's pass over them: by default to float16 (stored_widen_f16, each value rounded to
    // nearest: one rounding past the int8 row's) and the float16 cache's tensor-core prompt kernel, where it takes the
    // shape; with ComputeResources.StoredPromptsInFloat32 (IDRAK_KV_PROMPT_WIDEN=float32), or a shape it does not take, to
    // float32 (stored_widen_f32, every value exact) and the float32 cache's AttentionTiledKernel (its tensor-core prompt
    // lanes and its flash kernel). False where the rows are not int8 rows, the head passes the flash kernels' (FlashMaxDim:
    // past it the float32 path is a span kernel as well), the variant is merged, the widening's module did not load or its
    // blocks cannot be had (the span kernel attends: AttentionSpansStored).
    private readonly KeptScratch _widenedKeys = new(), _widenedValues = new();
    private readonly CudaFunction?[] _widen = new CudaFunction?[2 * PtxKernels.CodeScales.Places * (PtxKernels.FlashMaxDim / 4 + 1)];
    private readonly bool[] _widenMade = new bool[2 * PtxKernels.CodeScales.Places * (PtxKernels.FlashMaxDim / 4 + 1)];

    bool IStoredKeyValueBackend.AttentionTiledStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        using var operation = EnterOperation();
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);

        // To float16 (the default) where the float16 cache's tensor-core prompt kernel takes the shape (plain causal, its
        // kernel loaded): that kernel over them, as a float16 cache's prompt runs; else (ComputeResources.StoredPromptsInFloat32,
        // IDRAK_KV_PROMPT_WIDEN=float32, or a shape it does not take) to float32, every value exact, and the float32 cache's
        // tiled pass.
        var prompt = !ComputeResources.StoredPromptsInFloat32 && variant.IsPlain && HalfLaneKernels(dim) is { } halfLanes
            ? halfLanes.Tensor[PtxKernels.PromptHalfSlot] : null;
        bool half = prompt is not null;
        long floats = (long)heads * capacity * (half ? dim / 2 : dim);     // the widened rows' words
        if (read != PtxKernels.StoredRead.Codes8 || variant.Merged > 0 || dim > PtxKernels.FlashMaxDim || dim % 4 != 0 || steps <= 0 || heads <= 0
            || rowsPerHead <= 0 || scales.Group > 0 && dim % scales.Group != 0 || floats > int.MaxValue || WidenKernel(dim, scales, half) is not { } widen)
        {
            return false;
        }

        Storage widenedKeys, widenedValues;
        try
        {
            widenedKeys = _widenedKeys.Get(this, (int)floats);
            widenedValues = _widenedValues.Get(this, (int)floats);
        }
        catch (Exception e) when (Idrak.Abstraction.Training.OutOfMemoryPolicies.IsAllocationFailure(e))
        {
            return false;
        }

        int rows = heads * capacity;
        uint blocks = (uint)(((long)rows * (dim / 4) + PtxKernels.StoredWidenThreads - 1) / PtxKernels.StoredWidenThreads);
        Launch(default, widen, blocks, 1, PtxKernels.StoredWidenThreads, 1, P(keys), P(widenedKeys), P(position), U(rows), U(capacity), U(steps));
        Launch(default, widen, blocks, 1, PtxKernels.StoredWidenThreads, 1, P(values), P(widenedValues), P(position), U(rows), U(capacity), U(steps));
        if (half)
        {
            LaunchPrompt(prompt, q, widenedKeys, widenedValues, position, y, heads, rowsPerHead, steps, capacity, scale,
                MayRepeat([P(y)], [P(q), P(widenedKeys), P(widenedValues), P(position)]));
            Interlocked.Increment(ref s_halfWidenedRuns);
        }
        else
        {
            AttentionTiledKernel(q, widenedKeys, widenedValues, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        Interlocked.Increment(ref s_tiledStoredRuns);
        return true;
    }

    // Tests: the prompts attended through the tiled path over widened rows (AttentionTiledStored), and those of them widened
    // to float16, in this process.
    private static int s_tiledStoredRuns, s_halfWidenedRuns;

    /// <summary>Tests: the prompts attended through the tiled path over widened int8 rows in this process.</summary>
    internal static int TiledStoredRunsForTests => Volatile.Read(ref s_tiledStoredRuns);

    /// <summary>Tests: those of them widened to float16 (the float16 cache's tensor-core prompt kernel over them).</summary>
    internal static int HalfWidenedRunsForTests => Volatile.Read(ref s_halfWidenedRuns);

    // The widening kernel of a head size and form of int8 rows' scales (`half`: to float16), made the first time; null
    // where it did not load.
    private CudaFunction? WidenKernel(int dim, PtxKernels.CodeScales scales, bool half) =>
        KernelOnce(_widen, _widenMade, ((half ? 1 : 0) * PtxKernels.CodeScales.Places + scales.Place) * (PtxKernels.FlashMaxDim / 4 + 1) + dim / 4, () =>
        {
            string name = PtxKernels.StoredWidenName(dim, scales, half);
            var text = Ptx(header => PtxKernels.StoredWidenModule(header, dim, scales, half).Source);
            if (LoadModuleText(name, text, out string? reason) is not { } loaded)
            {
                KeepFailure($"{name}: {reason}");
                return null;
            }

            using var quiet = DeviceException.Handled();
            try
            {
                return loaded.Function(name, PtxKernels.StoredWidenParameterCount, 0, -1);
            }
            catch (CudaException e)
            {
                KeepFailure($"{name}: {e.Message}");
                return null;
            }
        });

    // ------------------------------------------------------------------ the decoding lane

    // The SIMT decoding lane over stored rows (PtxKernels.AttentionStored): a slot per way of reading (bfloat16, int8), form
    // of int8 rows' scales (CodeScales.Place) and head size the lanes take (a multiple of 32 up to AttentionMaxDim), loaded
    // on first use; its splits combined by the plain module's combine.
    private sealed class StoredLaneKernels
    {
        public readonly CudaFunction?[] Kernels = new CudaFunction?[PtxKernels.StoredSlots];
        public bool Loaded;
    }

    private readonly StoredLaneKernels[] _storedLanes =
        [.. Enumerable.Range(0, (1 + PtxKernels.CodeScales.Places) * (PtxKernels.AttentionMaxDim / 32)).Select(_ => new StoredLaneKernels())];

    // Decoding over a cache of stored rows through the SIMT lane (384 + splits) and, over int8 rows causal, the tensor-core
    // lane (one block a cache head's rows, 128 + 1, or its splits' parts then the combine, 256 + splits, each split at least
    // the block's turn of 64 positions; the query rows read four floats at a time, so 16-byte aligned): the choice measured
    // per shape over the filled lengths (as float16's lanes), the splits combined; false where the SIMT lane does not take
    // the rows or the head size (the span kernel attends).
    bool IStoredKeyValueBackend.AttentionDecodeStored(IElementType row, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        using var operation = EnterOperation();
        var read = PtxKernels.StoredReadOf(row.Description, out var scales);
        if (variant.Merged > 0 || StoredLane(read, dim, scales) is not { } kernels || Lanes(dim) is not { } lanes || lanes.Plain[PtxKernels.CombineSlot] == 0)
        {
            return false;
        }

        int form = read == PtxKernels.StoredRead.Codes8 ? 3 : 2;
        var a = new LaneAttention(form, q, keys, values, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        int blocks = DecodeBlocks(heads, rowsPerHead);
        Span<int> candidates = stackalloc int[2 * SplitCountsLength];
        int count = DecodeSplitCounts(SimtSplits(capacity), blocks, candidates), forcedAt = -1;
        for (int i = 0; i < count; i++)
        {
            candidates[i] += 384;
            forcedAt = ForcedDecodeLane == candidates[i] ? i : forcedAt;
        }

        int formulaAt = Math.Min(count - 1, 4);                              // the SIMT lane's, placed first
        if (variant.IsPlain && (P(q) & 15) == 0 && kernels[PtxKernels.StoredTensorPartSlot] is not null && kernels[PtxKernels.StoredTensorDirectSlot] is not null)
        {
            Span<int> splits = stackalloc int[SplitCountsLength];
            splits = splits[..DecodeSplitCounts(Math.Clamp(capacity / 64, 1, 64), blocks, splits)];
            Place(128 + 1, candidates);
            foreach (int s in splits)
            {
                if (s >= 2)
                {
                    Place(256 + s, candidates);
                }
            }
        }

        candidates = candidates[..count];
        var key = new TuneKey(TuneOp.DecodeSplits, WindowedTuning(form == 3 ? 64 : 60, variant, capacity), TuneSizes.Class(heads * rowsPerHead),
            TuneSizes.Class(capacity), dim, rowsPerHead);
        int choice = ForcedDecodeLane is int forced ? Offered(forced, forcedAt, candidates)
            : TryTuned(key, candidates, candidates[formulaAt], out int known) ? known : MeasureStoredLane(key, candidates.ToArray(), formulaAt, a, kernels, lanes);
        RunStoredLane(choice, a, kernels, lanes, P(position), MayRepeat([P(y)], [P(q), P(keys), P(values), P(position)]));
        return true;

        // A lane placed among the candidates, its position noted where it is the forced one (ForcedDecodeLane).
        void Place(int lane, Span<int> placed)
        {
            forcedAt = ForcedDecodeLane == lane ? count : forcedAt;
            placed[count++] = lane;
        }
    }

    /// <summary>Whether this device decodes a float16 cache of head size <paramref name="dim"/> on the tensor cores (tests: the int8 rows' tensor-core lane is then offered too).</summary>
    internal bool TensorDecodesForTests(int dim) => Lanes(dim) is { } lanes && lanes.Tensor[PtxKernels.MmaCluster(0)] is not null;

    // Measures the stored lane's split counts over the filled lengths of DecodeTuneLengths (scratch positions), replayed with
    // the caches rotated past the L2 as a step reads each layer's (as MeasureLanes).
    private int MeasureStoredLane(TuneKey key, int[] candidates, int formulaAt, LaneAttention a, CudaFunction?[] kernels, AttentionLanes lanes)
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
                    RunStoredLane(c, a, kernels, lanes, At(i));
                }
            }, part: (c, i) => RunStoredLane(c, a, kernels, lanes, At(i)), parts: lengths.Length,
                replay: new Replayed([a.Keys, a.Values], (c, i, kv) => RunStoredLane(c, a with { Keys = kv[0], Values = kv[1] }, kernels, lanes, At(i)), lengths.Length)
                { Step = true });
        }
        finally
        {
            positions?.Release();
        }
    }

    // Runs the stored lane with `choice` (lane · 128 + splits): 1 the tensor cores in one block, 2 the tensor cores' splits'
    // parts, 3 SIMT (one split written directly); the parts combined by the plain module's combine. `repeatable`: whether
    // its attention's launch may run again as it is (LaunchSettings.Repeatable).
    private void RunStoredLane(int choice, in LaneAttention a, CudaFunction?[] kernels, AttentionLanes lanes, ulong at, bool repeatable = false)
    {
        int lane = choice / 128, splits = Math.Max(1, choice % 128);
        int rows = a.Heads * a.RowsPerHead, zb = (a.RowsPerHead + PtxKernels.AttentionDecodeRows - 1) / PtxKernels.AttentionDecodeRows;
        uint gridX = (uint)(a.Heads * zb);
        bool direct = lane == 1 || (lane == 3 && splits == 1);
        Storage? part = direct ? null : Allocate(rows * splits * (a.Dim + 2), zeroed: false);
        try
        {
            Span<ulong> args = stackalloc ulong[12];
            int n = 0;
            args[n++] = P(a.Q);
            args[n++] = P(a.Keys);
            args[n++] = P(a.Values);
            args[n++] = at;
            args[n++] = part is null ? P(a.Y) : P(part);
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
                1 => kernels[PtxKernels.StoredTensorDirectSlot],
                2 => kernels[PtxKernels.StoredTensorPartSlot],
                _ => kernels[part is null ? PtxKernels.StoredDirectSlot : PtxKernels.StoredPartSlot],
            };
            var settings = new LaunchSettings(Repeatable: repeatable);
            Launch(settings, kernel, gridX, (uint)splits, 1, PtxKernels.AttentionThreads, 1, args[..n]);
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

    // The stored lane of `read` (int8 rows' `scales`) and head size `dim` (loaded on first use), or null where it does not
    // take them or its module did not load.
    private CudaFunction?[]? StoredLane(PtxKernels.StoredRead read, int dim, PtxKernels.CodeScales scales = default)
    {
        if (!PtxKernels.AttentionTakes(dim) || read is not (PtxKernels.StoredRead.Brain16 or PtxKernels.StoredRead.Codes8)
            || (read == PtxKernels.StoredRead.Codes8 && !PtxKernels.SimtTakes(dim, scales)))
        {
            return null;
        }

        var slot = _storedLanes[(read == PtxKernels.StoredRead.Codes8 ? 1 + scales.Place : 0) * (PtxKernels.AttentionMaxDim / 32) + dim / 32 - 1];
        if (!Volatile.Read(ref slot.Loaded))
        {
            lock (slot)
            {
                if (!slot.Loaded)
                {
                    LoadStoredLane(slot, read, dim, scales);
                    Volatile.Write(ref slot.Loaded, true);
                }
            }
        }

        return slot.Kernels[PtxKernels.StoredPartSlot] is not null && slot.Kernels[PtxKernels.StoredDirectSlot] is not null ? slot.Kernels : null;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadStoredLane(StoredLaneKernels slot, PtxKernels.StoredRead read, int dim, PtxKernels.CodeScales scales)
    {
        var kernels = new List<PtxKernels.AttentionKernel>();
        string what = $"the stored rows' decoding lane ({read}{scales.Tag}) of head size {dim}";
        var text = Ptx(header =>
        {
            kernels.Clear();
            return PtxKernels.AttentionStored(header, dim, read, kernels, scales) ?? "";
        });
        if (LoadModuleText(what, text, out string? reason) is not { } loaded)
        {
            KeepPath($"{what}: not loaded, the span kernel attends ({reason})");
            KeepFailure($"{what}: {reason}");
            return;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            foreach (var kernel in kernels)
            {
                slot.Kernels[kernel.Slot] = loaded.Function(kernel.Name, kernel.Parameters, 0, -1);
            }
        }
        catch (CudaException e)
        {
            Array.Clear(slot.Kernels);
            KeepFailure($"{what}: {e.Message}");
            return;
        }

        // Over int8 rows, the tensor-core lane in a module of its own: one the device or driver refuses leaves the SIMT lane.
        var tensor = new List<PtxKernels.AttentionKernel>();
        string tensorWhat = $"the stored rows' tensor-core decoding lane ({read}{scales.Tag}) of head size {dim}";
        if (read != PtxKernels.StoredRead.Codes8 || Ptx(header =>
            {
                tensor.Clear();
                return PtxKernels.AttentionStoredTensor(header, dim, scales, _limits.Features, tensor);
            }, made => made ?? "") is not ({ }, var tensorText))
        {
            return;
        }

        if (LoadModuleText(tensorWhat, tensorText, out string? why) is not { } module)
        {
            KeepPath($"{tensorWhat}: not loaded, the SIMT lane decodes ({why})");
            if (!_limits.PlainOnly)
            {
                KeepFailure($"{tensorWhat}: {why}");
            }

            return;
        }

        try
        {
            foreach (var kernel in tensor)
            {
                slot.Kernels[kernel.Slot] = module.Function(kernel.Name, kernel.Parameters, 0, -1);
            }
        }
        catch (CudaException e)
        {
            slot.Kernels[PtxKernels.StoredTensorPartSlot] = null;
            slot.Kernels[PtxKernels.StoredTensorDirectSlot] = null;
            KeepFailure($"{tensorWhat}: {e.Message}");
        }
    }

    // The stored-row module of `read` (int8 rows' `scales`) for head size `dim`'s class, or the reason there is none.
    private HalfSpanKernels StoredOf(PtxKernels.StoredRead read, IElementType row, int dim, PtxKernels.CodeScales scales) =>
        Stored(read, dim, scales) ?? throw new NotSupportedException($"A key/value cache of {row.Name} of head size {dim} has no kernels on {Name}.");

    // The stored-row module of `read` (int8 rows' `scales`) for head size `dim`'s class (loaded on first use), or null where
    // no class takes the head size or its module cannot run here.
    private HalfSpanKernels? Stored(PtxKernels.StoredRead read, int dim, PtxKernels.CodeScales scales)
    {
        int d = PtxKernels.SpanStoredDim(dim, read);
        if (d == 0)
        {
            return null;
        }

        var slot = _stored[(int)read, PtxKernels.SpanHalfGenericSlot(d), read == PtxKernels.StoredRead.Codes8 ? scales.Place : 0];
        if (!Volatile.Read(ref slot.Loaded))
        {
            lock (slot)
            {
                if (!slot.Loaded)
                {
                    LoadStored(slot, read, d, scales);
                    Volatile.Write(ref slot.Loaded, true);
                }
            }
        }

        return slot is { Attention: not null, Write: not null } ? slot : null;
    }

    // Loads the stored-row module of `read` and class `d` into `slot`: its span kernel and its write. A module whose shared
    // memory the device's reported limits do not hold is left (judged before it is loaded); one the driver refuses is a
    // failure.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadStored(HalfSpanKernels slot, PtxKernels.StoredRead read, int d, PtxKernels.CodeScales scales)
    {
        int dynamicBytes = PtxKernels.SpanStoredShared(d, read, scales);
        string attention = PtxKernels.SpanStoredName(read, d, scales);
        if (dynamicBytes > _limits.SharedPerBlockOptin)
        {
            KeepPath($"{attention}: not loaded, {SharedReason(attention, 0, dynamicBytes)}");
            return;
        }

        var ((moduleName, _), text) = Ptx(header => PtxKernels.SpanStoredModule(header, d, read, scales), made => made.Source);
        if (LoadModuleText(moduleName, text, out string? reason) is not { } loaded)
        {
            KeepPath($"{moduleName}: not loaded ({reason})");
            KeepFailure($"{moduleName}: {reason}");
            return;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            slot.Attention = loaded.Function(attention, PtxKernels.SpanHalfParameterCount, dynamicBytes, -1);
            slot.Write = loaded.Function(PtxKernels.StoredWriteName(read, scales), PtxKernels.StoredWriteParameterCount, 0, -1);
        }
        catch (CudaException e)
        {
            (slot.Attention, slot.Write) = (null, null);
            KeepPath($"{moduleName}: not loaded ({e.Message})");
            KeepFailure($"{moduleName}: {e.Message}");
        }
    }
}
