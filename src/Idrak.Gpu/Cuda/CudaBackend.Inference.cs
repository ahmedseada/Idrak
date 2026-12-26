// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Inference kernels: norms, rotary embeddings, attention over caches and over spans, gated activations.
internal sealed unsafe partial class CudaBackend : IRowAttentionBackend
{
    /// <summary>Benchmarks only: the number of blocks decoding attention splits the cache over instead of the heuristic's.</summary>
    internal static int? DecodeSplits { get; set; }

    // The partial sums of split products (the described lane's k splits), kept between calls.
    private readonly KeptScratch _splitPartials = new();

    private Storage? _splitCounters;

    // Zeroed arrival counters for split products, one per column block; the last block of a range resets its counter.
    private Storage SplitCounters(int blocks)
    {
        // A larger buffer replaces a smaller one without freeing it: recorded graphs may still use the old one.
        var current = Volatile.Read(ref _splitCounters);
        if (current is null || current.Length < blocks)
        {
            current = Allocate(Math.Max(blocks, 4096), zeroed: true);
            Volatile.Write(ref _splitCounters, current);
        }

        return current;
    }

    public override void RmsNormKernel(Storage x, Storage y, Storage inv, int rows, int cols, float eps) =>
        LaunchRows(_k.RmsNormF32, rows, P(x), P(y), P(inv), U(cols), F(eps), U(rows));

    public override void RmsNormBackwardKernel(Storage dy, Storage y, Storage inv, Storage dx, int rows, int cols) =>
        LaunchRows(_k.RmsNormBackwardF32, rows, P(dy), P(y), P(inv), P(dx), U(cols), U(rows));

    public override void RopeKernel(Storage x, Storage y, Storage cos, Storage sin, Storage positions, int rows, int heads, int steps, int dim, int half, bool interleaved, float sign)
    {
        int n = rows * half;
        Launch1D(_k.RopeF32, n, P(x), P(y), P(cos), P(sin), P(positions), U(heads), U(steps), U(dim), U(half), U(interleaved ? 1 : 0), F(sign), U(n));
    }

    public override void AttentionDecodeKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (dim > PtxKernels.DecodeMaxDim)
        {
            throw new NotSupportedException($"Decoding attention supports head sizes up to {PtxKernels.DecodeMaxDim} on CUDA.");
        }

        var attention = new DecodeAttention(0, q, keys, values, y, rowsPerHead, steps, capacity, dim, scale, variant, heads * rowsPerHead);
        if (!DecodeLanes(WindowedTuning(0, variant, capacity), attention, heads, position))
        {
            DecodeSplit(WindowedTuning(0, variant, capacity), attention, position);
        }
    }

    // The tuning variant of a decoding attention kernel (0 float32, 6 rows of different lengths): a window shorter than the
    // capacity is measured under its own (the variant + 3), since its rows read only the window's positions.
    private static int WindowedTuning(int format, AttentionVariant variant, int capacity) =>
        variant.Window > 0 && variant.Window < capacity ? format + 3 : format;

    // Decoding attention has one block per query row (few rows: the heads of one token), so the cached positions are
    // split over several blocks per row; each writes (max, sum, weighted values) for its chunk and the last block of a
    // row to finish merges them (counted in the split counters). The split count depends only on the shapes, so
    // recorded graphs stay valid as the cache fills (chunks are computed on the device from the current length).
    // How many splits is measured once per shape (kernel `variant`, rows, capacity, head size) on the device in use,
    // over filled lengths 64, 128, ... up to the capacity (scratch positions), by the geometric mean of their times, so
    // each doubling of the context counts alike. (Measured at a full cache alone, the choice fitted the full cache and
    // ran a short context far slower than a smaller count did.) Candidates: 1, 2, 3, 4, 6, 8, ... up to one split per
    // 64 cached positions (at most 64). The formula, about five blocks per SM (faster than one split at long and short
    // contexts alike in --bench-gemv), is the default until then and when nothing can be measured.
    // A short filled length split as many ways reads a few positions per block and merges many parts: a short context
    // ran slower with the splits measured at a long capacity than with fewer. So each block also takes at least
    // `minChunk` positions (the blocks past the filled length then add an empty part), measured per shape after the
    // splits over the same lengths; 1, the plain chunks, is the reference and stays unless another is faster. `attention`: the kernel's operands (RunDecode).
    // Rows and capacity are keyed by their size class (TuneSizes): a prompt's pieces and every conversation's own length
    // would otherwise measure the splits again at nearly every call; a class-mate's choice that is not one of this shape's
    // candidates gives the formula's (TryTuned).
    private void DecodeSplit(int variant, in DecodeAttention attention, Storage position)
    {
        var counters = SplitCounters(attention.Rows);
        var (splits, minChunk) = DecodeConfig(variant, attention, counters);
        RunDecode(attention, counters, splits, minChunk, P(position), MayRepeat([P(attention.Y)], [P(attention.Q), P(attention.Keys), P(attention.Values), P(position)]));
    }

    // DecodeSplit's split count and least chunk for `attention` (measured once per shape, or the forced ones).
    private (int Splits, int MinChunk) DecodeConfig(int variant, in DecodeAttention attention, Storage counters)
    {
        int rows = attention.Rows, capacity = attention.Capacity, dim = attention.Dim;
        int limit = Math.Clamp(capacity / 64, 1, 64);
        int splits, minChunk = 1;
        if (DecodeSplits is int forced)
        {
            splits = Math.Clamp(forced, 1, 64);
            minChunk = DecodeMinChunk ?? 1;
        }
        else
        {
            // Once both are known, they are read without allocating (no candidate arrays, no closures).
            int formula = Math.Clamp((5 * Math.Max(1, _multiprocessors) + rows - 1) / rows, 1, Math.Min(32, limit));
            Span<int> candidates = stackalloc int[SplitCountsLength];
            candidates = candidates[..DecodeSplitCandidates(limit, formula, candidates, out int formulaAt)];
            Span<int> chunks = stackalloc int[DecodeChunksLength];
            bool known = TryTuned(new TuneKey(TuneOp.DecodeSplits, variant, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim), candidates, formula, out splits);
            if (known && DecodeMinChunk is int forcedChunk)
            {
                minChunk = forcedChunk;
            }
            else if (known)
            {
                chunks = chunks[..(splits > 1 ? DecodeMinChunks(capacity, splits, chunks) : 0)];
                known = TryTuned(new TuneKey(TuneOp.DecodeMinChunk, variant, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim, splits), chunks, 1, out minChunk);
            }

            if (!known)
            {
                (splits, minChunk) = MeasureDecode(variant, attention, counters, candidates.ToArray(), formulaAt);
            }
        }

        return (splits, minChunk);
    }

    // Split counts decoding attention is measured with: SplitCounts up to `limit` (in their ascending order), and the
    // formula's choice in order among them, placed as they are made (`at`: its position).
    private static int DecodeSplitCandidates(int limit, int formula, Span<int> values, out int at)
    {
        int count = 0;
        int place = -1;                                                       // `at` (a local function takes no out parameter)
        for (int s = 1; s <= Math.Max(1, limit); s *= 2)
        {
            Place(s, values);
            if (s >= 2 && s + s / 2 <= limit)
            {
                Place(s + s / 2, values);
            }
        }

        if (place < 0)
        {
            place = count;
            values[count++] = formula;                                   // past the last split count
        }

        at = place;
        return count;

        // A split count, with the formula's choice before it where it falls there (or it is that count).
        void Place(int value, Span<int> values)
        {
            if (place < 0 && formula <= value)
            {
                place = count;
                if (formula < value)
                {
                    values[count++] = formula;
                }
            }

            values[count++] = value;
        }
    }

    // Measures the split count, then the least chunk, over the filled lengths of DecodeTuneLengths (scratch positions).
    private (int Splits, int MinChunk) MeasureDecode(int variant, DecodeAttention attention, Storage counters, int[] candidates, int formulaAt)
    {
        int rows = attention.Rows, capacity = attention.Capacity, dim = attention.Dim;
        int[] lengths = DecodeTuneLengths(capacity);
        Storage? positions = null;
        ulong At(int i)
        {
            if (positions is null)
            {
                positions = Allocate(lengths.Length, zeroed: false);
                Upload([.. lengths.Select(n => n - 1f)], positions);     // every row then reads that many positions
            }

            return P(positions) + (ulong)(4 * i);
        }

        try
        {
            // Replayed (MeasureReplayed): the caches rotated past the L2, as a step reads each layer's from memory.
            int splits = Tune(new TuneKey(TuneOp.DecodeSplits, variant, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim), candidates, formulaAt, c =>
            {
                for (int i = 0; i < lengths.Length; i++)
                {
                    RunDecode(attention, counters, c, 1, At(i));             // writes y, which the launch after writes again
                }
            }, part: (c, i) => RunDecode(attention, counters, c, 1, At(i)), parts: lengths.Length,
                replay: new Replayed([attention.Keys, attention.Values], (c, i, kv) => RunDecode(attention with { Keys = kv[0], Values = kv[1] }, counters, c, 1, At(i)),
                    lengths.Length) { Step = true });
            int[] chunks = splits > 1 ? DecodeMinChunks(capacity, splits) : [];
            int minChunk = DecodeMinChunk ?? Tune(new TuneKey(TuneOp.DecodeMinChunk, variant, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim, splits), chunks, 0, c =>                    // the least chunk, 1, first
            {
                for (int i = 0; i < lengths.Length; i++)
                {
                    RunDecode(attention, counters, splits, c, At(i));
                }
            }, part: (c, i) => RunDecode(attention, counters, splits, c, At(i)), parts: lengths.Length,
                replay: new Replayed([attention.Keys, attention.Values], (c, i, kv) => RunDecode(attention with { Keys = kv[0], Values = kv[1] }, counters, splits, c, At(i)),
                    lengths.Length) { Step = true });
            return (splits, minChunk);
        }
        finally
        {
            positions?.Release();
        }
    }

    // A decoding attention launch but for its split count, least chunk, partial results, counters and position: the
    // kernel (0 attention_decode_f32; 3 rows of different lengths, attention_rows_f32, each from
    // starts[(head / HeadsPerRow) · steps + step]) and its operands (DecodeSplit).
    private readonly record struct DecodeAttention(int Format, Storage Q, Storage Keys, Storage Values, Storage Y, int RowsPerHead, int Steps, int Capacity,
        int Dim, float Scale, AttentionVariant Variant, int Rows, Storage? Starts = null, int HeadsPerRow = 1);

    // `repeatable`: whether its launch may run again as it is (LaunchSettings.Repeatable).
    private void RunDecode(in DecodeAttention a, Storage counters, int splits, int minChunk, ulong at, bool repeatable = false)
    {
        if (splits == 1)
        {
            LaunchDecode(a, 1, 1, a.Y, counters, at, repeatable);
            return;
        }

        var part = Allocate(a.Rows * splits * (a.Dim + 2), zeroed: false);
        try
        {
            LaunchDecode(a, splits, minChunk, part, counters, at, repeatable);
        }
        finally
        {
            part.Release();
        }
    }

    private void LaunchDecode(in DecodeAttention a, int splits, int minChunk, Storage part, Storage counters, ulong at, bool repeatable)
    {
        var settings = new LaunchSettings(Repeatable: repeatable);
        if (a.Format == 3)
        {
            Launch(settings, _k.AttentionRowsF32, (uint)a.Rows, (uint)splits, 1, PtxKernels.RowThreads, 1,
                P(a.Q), P(a.Keys), P(a.Values), at, P(a.Y), P(part), P(counters), P(a.Starts!), U(a.RowsPerHead), U(a.Steps), U(a.Capacity), U(a.Dim), F(a.Scale),
                U(minChunk), U(a.Variant.Window), F(a.Variant.Softcap), U(a.HeadsPerRow), U(a.Rows));
            return;
        }

        Launch(settings, _k.AttentionDecodeF32, (uint)a.Rows, (uint)splits, 1, PtxKernels.RowThreads, 1,
            P(a.Q), P(a.Keys), P(a.Values), at, P(a.Y), P(part), P(counters), U(a.RowsPerHead), U(a.Steps), U(a.Capacity), U(a.Dim), F(a.Scale), U(minChunk),
            U(a.Variant.Window), F(a.Variant.Softcap), U(a.Rows));
    }

    /// <summary>Tests and benchmarks: the least positions per block of decoding attention, instead of the measured one.</summary>
    internal static int? DecodeMinChunk { get; set; }

    // Filled lengths the least chunk of decoding attention is timed at: 64, 128, ... below the capacity, then the capacity.
    internal static int[] DecodeTuneLengths(int capacity)
    {
        var lengths = new List<int>();
        for (int n = 64; n < capacity; n *= 2)
        {
            lengths.Add(n);
        }

        lengths.Add(Math.Max(1, capacity));
        return [.. lengths];
    }

    // Candidates for the least positions per block: 1 (plain chunks), then 8 (one per warp of a block) and its doublings
    // while a full cache still gives every split more than that (above, the full cache would run on fewer blocks than
    // measured best).
    internal static int[] DecodeMinChunks(int capacity, int splits)
    {
        Span<int> chunks = stackalloc int[DecodeChunksLength];
        return chunks[..DecodeMinChunks(capacity, splits, chunks)].ToArray();
    }

    // The same into `chunks` (DecodeChunksLength long), without allocating; returns how many.
    private static int DecodeMinChunks(int capacity, int splits, Span<int> chunks)
    {
        int count = 0;
        chunks[count++] = 1;
        for (int c = 8; c * splits < capacity; c *= 2)
        {
            chunks[count++] = c;
        }

        return count;
    }

    // 1, then 8 and its doublings below any int capacity: at most 29.
    private const int DecodeChunksLength = 32;

    [ReadsStored(nameof(gain))]
    public override void RmsNormAffineKernel(Storage x, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        var stored = StoredGainNorms(gain);
        bool whole = Whole(cols, x, gain, y);
        if (stored is { Loaded: false } && BlockGainNorm(x, null, null, gain, y, rows, cols, eps, offset))
        {
            return;
        }

        bool repeatable = MayRepeat([P(y)], [P(x), P(gain)]);
        if (stored is { Loaded: false }
            || !LaunchNorm(repeatable, stored is { } own ? whole ? own.Rms4 : own.Rms : (whole ? _k.RmsNormAffineF32V4 : _k.RmsNormAffineF32), rows, cols, P(x), P(gain), P(y), U(cols), F(eps), F(offset), U(rows)))
        {
            base.RmsNormAffineKernel(x, gain, y, rows, cols, eps, offset);
        }
    }

    // The RMS norms' kernels over a gain kept as stored in a type of its own (not float32's words): those of its type's
    // per-element read (PtxKernels.StoredGainNorms, the gain read through its description in registers), loaded once a type
    // and device and held by the type's plan; Loaded false where the type is not read so (the host's norm reads it through
    // its type) or the module did not load. Null for a float32 gain (the module's own kernels).
    private StoredGainFunctions? StoredGainNorms(Storage gain)
    {
        if (!gain.Typed || gain.Type.Native == NativeKind.Float32)
        {
            return null;
        }

        var kept = Kept(CudaTypePlan.Of(gain.Description!));
        return kept.NormsLoaded ? (StoredGainFunctions)kept.Norms! : LoadStoredGainNorms(gain.Description!, kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private StoredGainFunctions LoadStoredGainNorms(TypeDescription description, CudaTypePlan.OnDevice kept)
    {
        lock (_typedLock)
        {
            if (kept.NormsLoaded)
            {
                return (StoredGainFunctions)kept.Norms!;
            }

            var functions = StoredGainFunctions.None;
            if (DescribedPlan.ElementRead(description) is { } read)
            {
                string moduleName = PtxKernels.StoredGainNormsName(description);
                if (LoadModuleText(moduleName, Ptx(header => PtxKernels.StoredGainNorms(header, read)), out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        var made = new CudaFunction?[PtxKernels.StoredGainNormKernels.Length];
                        for (int i = 0; i < made.Length; i++)
                        {
                            var (name, parameters) = PtxKernels.StoredGainNormKernels[i];
                            made[i] = loaded.Function(name, parameters, 0, -1);
                        }

                        functions = new StoredGainFunctions(true, made[0], made[1], made[2], made[3], made[4], made[5], made[6], made[7], made[8], made[9]);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{moduleName}: {e.Message}";
                    }
                }

                if (!functions.Loaded)
                {
                    KeepFailure($"{moduleName}: the stored gain's norms did not load: {reason}");
                }
            }

            kept.KeepNorms(functions);
            return functions;
        }
    }

    // A gain of zeros (BlockGainNorm's first pass, a call's, in queue order) and the rows its measurement scales.
    private readonly KeptScratch _zeroGain = new(), _gainRowsScratch = new();

    // An RMS norm (with the residual addition where `b` is given) over a gain kept as stored in a type its norms do not read
    // a value at a time (a type of blocks, decided from its description: DescribedPlan.ElementRead gives no read): the
    // float32 gain's norm over a gain of zeros with offset 1 (each output v · scale · 1, so v · scale exactly), then each
    // row scaled by the gain read through the described lane's plan in registers (GainRows: y · (gain + offset), the
    // float32 gain's add and multiply), so the float32 gain's bits; nothing of the gain is written anywhere. Its threads a
    // block measured once a row length, rows' class and type. False where the described lane does not read the gain's type
    // at the row's length (the host's norm then).
    private bool BlockGainNorm(Storage a, Storage? b, Storage? sum, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        if (rows <= 0 || cols <= 0 || (long)rows * cols > int.MaxValue || gain.Description is not { } description || DescribedOf(description) is not { } plan
            || !DescribedRow(plan, description, cols, out int rowBytes, out int align) || Described(plan, align, cols % 2 == 0) is not { } functions
            || GainRowsOf(plan, align, cols % 2 == 0, functions) is not { } scale || scale == IntPtr.Zero)
        {
            return false;
        }

        var zeros = _zeroGain.Get(this, cols);
        Fill(zeros, cols, 0f);
        bool whole = b is null ? Whole(cols, a, zeros, y) : Whole(cols, a, b, sum!, zeros, y);
        bool normed = b is null
            ? LaunchNorm((whole ? _k.RmsNormAffineF32V4 : _k.RmsNormAffineF32), rows, cols, P(a), P(zeros), P(y), U(cols), F(eps), F(1f), U(rows))
            : LaunchNorm((whole ? _k.AddRmsNormAffineF32V4 : _k.AddRmsNormAffineF32), rows, cols, P(a), P(b), P(sum!), P(zeros), P(y), U(cols), F(eps), F(1f), U(rows));
        if (!normed)
        {
            return false;
        }

        // The threads a block: whole groups of four lanes, a warp to the lookup's most, those the device's blocks and shared
        // memory take; measured on rows of their own (each run scales them again: its values are not read), 64 before.
        Span<int> candidates = stackalloc int[4];
        int offered = 0, fallback = 0, fallbackAt = -1;
        for (int threads = _limits.WarpSize; threads <= PtxKernels.DescribedGatherThreads; threads *= 2)
        {
            if (threads <= _limits.MaxThreadsPerBlock && PtxKernels.DescribedGatherShared(plan, threads) <= _limits.SharedPerBlockOptin)
            {
                if (threads == 64 || fallbackAt < 0)
                {
                    (fallback, fallbackAt) = (threads, offered);           // 64 where it is offered, else the first
                }

                candidates[offered++] = threads;
            }
        }

        if (offered == 0)
        {
            return false;
        }

        var key = new TuneKey(TuneOp.RowThreads, 2, cols, TuneSizes.Class(rows), 0, 0, 0, plan.Owner!.KeyNumber);
        if (!TryTuned(key, candidates[..offered], fallback, out int chosen))
        {
            var scratch = _gainRowsScratch.Get(this, rows * cols);
            chosen = Tune(key, candidates[..offered], fallbackAt, t => ScaleRows(plan, scale, t, gain, scratch, rows, cols, rowBytes, offset));
        }

        ScaleRows(plan, scale, chosen, gain, y, rows, cols, rowBytes, offset);
        return true;
    }

    // y [rows, cols] scaled in place by (gain + offset), the gain read through its plan (GainRows), `threads` a block.
    private void ScaleRows(DescribedPlan plan, CudaFunction? scale, int threads, Storage gain, Storage y, int rows, int cols, int rowBytes, float offset)
    {
        int chunks = (cols + plan.PatternValues - 1) / plan.PatternValues;
        chunks = (chunks + threads / 4 - 1) / (threads / 4);
        var settings = new LaunchSettings(Shared: (uint)PtxKernels.DescribedGatherShared(plan, threads));
        Launch(settings, scale, (uint)((long)rows * chunks), 1, (uint)threads, 1, P(gain), P(y), U(rows), U(cols), U(rowBytes), U(chunks), F(offset));
    }

    // A plan's gain-rows kernel for rows of `align` (DescribedFunctions.GainRows: PtxKernels.GainRowsModule), loaded once;
    // 0 where it does not load (KernelPaths says why).
    private CudaFunction? GainRowsOf(DescribedPlan plan, int align, bool pairs, DescribedFunctions functions)
    {
        if (functions.GainRowsTried)
        {
            return functions.GainRows;
        }

        lock (_typedLock)
        {
            if (!functions.GainRowsTried)
            {
                var ((name, _), text) = Ptx(header => PtxKernels.GainRowsModule(header, plan, align, pairs), made => made.Source);
                CudaFunction? loaded = null;
                if (LoadModuleText(name, text, out string? reason) is { } module)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        loaded = module.Function(name, 7, PtxKernels.DescribedGatherShared(plan), Carveout(plan));
                    }
                    catch (CudaException e)
                    {
                        reason = $"{name}: {e.Message}";
                    }
                }

                if (loaded == IntPtr.Zero)
                {
                    KeepFailure($"{name}: the stored gain's rows did not load: {reason}");
                }

                functions.GainRows = loaded;
                functions.GainRowsTried = true;
            }

            return functions.GainRows;
        }
    }

    // A stored gain's RMS norm kernels (StoredGainNorms): rms_norm_affine, add_rms_norm_affine (each for any row and for
    // rows of whole fours), the residual norm's rounding writers of one and two digits, and the q / k norms with the
    // rotation (rms_norm_rope, its pair, norm_rope_heads and its warp-a-head form); Loaded false: none.
    private sealed record StoredGainFunctions(bool Loaded, CudaFunction? Rms, CudaFunction? Rms4, CudaFunction? Add, CudaFunction? Add4, CudaFunction? Quant, CudaFunction? Quant2, CudaFunction? Rope, CudaFunction? Rope2,
        CudaFunction? Heads, CudaFunction? HeadsWarps)
    {
        public static readonly StoredGainFunctions None = new(false, null, null, null, null, null, null, null, null, null, null);
    }

    public override void GatedActivationKernel(Storage gate, Storage up, Storage y, int n, int kind)
    {
        Launch1D(new LaunchSettings(Repeatable: MayRepeat([P(y)], [P(gate), P(up)])), _k.GatedActF32, n, P(gate), P(up), P(y), U(kind), U(n));
    }

    public override void GatedActivationBackwardKernel(Storage gate, Storage up, Storage dy, Storage dgate, Storage dup, int n, int kind, int flags) =>
        Launch1D(_k.GatedActBwdF32, n, P(gate), P(up), P(dy), P(dgate), P(dup), U(kind), U(flags), U(n));

    // Windows and soft-caps included (attention_flash_f32 and its backward). A head past FlashMaxDim: the span kernels
    // over each row's causal range made on the device (TiledSpans) where this device holds them for the head size; else
    // without a log-sum-exp the decoding path, with one (training) the host's tiled pass, never a missing kernel.
    public override void AttentionTiledKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        NotMerged(variant, nameof(AttentionTiled));

        if (dim > PtxKernels.FlashMaxDim && TiledSpans(q, keys, values, position, y, logSumExp, null, heads, rowsPerHead, steps, capacity, dim, scale, variant))
        {
            return;
        }

        if (dim > PtxKernels.FlashMaxDim && logSumExp is null)
        {
            base.AttentionTiledKernel(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        if (dim > PtxKernels.FlashMaxDim)
        {
            using var h = new HostCall(this, Idrak.Abstraction.Operations.Ops.AttentionTiled);
            Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.AttentionTiled(h[q], h[keys], h[values], h[position], h[y], h.Maybe(logSumExp), heads, rowsPerHead, steps, capacity,
                dim, scale, variant);
            return;
        }

        if (logSumExp is null && PromptLanes(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, variant))
        {
            return;
        }

        Flash(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // A tiled pass's gradient operands (AttentionTiledBackward).
    private readonly record struct TiledGradient(Storage Output, Storage DOutput, Storage Dq, Storage Dkeys, Storage Dvalues);

    // Tiled attention (or, with `gradient`, its gradient) of a head past FlashMaxDim through the span kernels: each row's
    // causal range [start, end) made on the device from the position (tiled_ranges_f32: end = min(position[0] + row % steps
    // + 1, capacity), start = end − the window where shorter), one table read by every head, then the span kernel (its
    // gradient) over it, the variant's cap passed on. False where this device does not hold the span kernels for the head
    // size (its reported shared memory: SpanHeadDim; a head that is not whole fours), or the ranges' module did not load.
    // The gradient takes no position: its ranges are AttentionTiledBackward's, causal from offset 0 (row i over the keys up
    // to i % steps), as the CPU's.
    private bool TiledSpans(Storage q, Storage keys, Storage values, Storage? position, Storage? y, Storage? logSumExp, TiledGradient? gradient, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        int fd = PtxKernels.SpanFloatDim(dim);
        if (dim > Capabilities.SpanAttentionHeadDim || fd == 0 || steps <= 0 || (long)heads * rowsPerHead > int.MaxValue
            || (gradient is null ? SpanFunction(fd) is null : SpanBackwardWide() is null) || TiledRangesKernel() is not { } ranges)
        {
            return false;
        }

        if (heads <= 0 || rowsPerHead <= 0)
        {
            return true;
        }

        using var operation = EnterOperation();
        var starts = Allocate(rowsPerHead, zeroed: false);
        var ends = Allocate(rowsPerHead, zeroed: false);
        Storage? offset = null;
        try
        {
            if (position is null)
            {
                offset = Allocate(1, zeroed: false);
                Upload([0f], offset);
            }

            Launch(default, ranges, (uint)((rowsPerHead + PtxKernels.TiledRangesThreads - 1) / PtxKernels.TiledRangesThreads), 1, PtxKernels.TiledRangesThreads, 1,
                P(position ?? offset!), P(starts), P(ends), U(rowsPerHead), U(steps), U(capacity), U(variant.Window));
            var capped = new AttentionVariant(0, variant.Softcap);
            if (gradient is { } g)
            {
                AttentionSpansBackwardKernel(q, keys, values, starts, ends, g.Output, logSumExp!, g.DOutput, g.Dq, g.Dkeys, g.Dvalues, heads, heads, heads, rowsPerHead,
                    capacity, dim, scale, capped);
            }
            else
            {
                AttentionSpansKernel(q, keys, values, starts, ends, y!, logSumExp, heads, heads, heads, rowsPerHead, capacity, dim, scale, capped);
            }
        }
        finally
        {
            starts.Release();                                                 // reused in stream order
            ends.Release();
            offset?.Release();
        }

        return true;
    }

    // tiled_ranges_f32, made the first time a tiled pass past FlashMaxDim needs it (null where its module did not load).
    private CudaFunction? TiledRangesKernel()
    {
        if (Volatile.Read(ref _tiledRangesMade))
        {
            return _tiledRanges;
        }

        lock (_tiledRangesGate)
        {
            if (!_tiledRangesMade)
            {
                var text = Ptx(header => PtxKernels.TiledRangesModule(header).Source);
                if (LoadModuleText("tiled ranges", text, out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        _tiledRanges = loaded.Function(PtxKernels.TiledRangesName, PtxKernels.TiledRangesParameterCount, 0, -1);
                    }
                    catch (CudaException e)
                    {
                        KeepFailure($"tiled ranges: {e.Message}");
                    }
                }
                else
                {
                    KeepFailure($"tiled ranges: {reason}");
                }

                Volatile.Write(ref _tiledRangesMade, true);
            }

            return _tiledRanges;
        }
    }

    private CudaFunction? _tiledRanges;
    private bool _tiledRangesMade;
    private readonly Lock _tiledRangesGate = new();

    // attention_flash_f32 (attention_flash4_f32 where the head size is whole fours and the operands lie on 16 bytes: four
    // values a load). `repeatable`: LaunchSettings.Repeatable.
    private void Flash(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant, bool repeatable = false)
    {
        bool fours = dim % 4 == 0 && ((P(q) | P(keys) | P(values)) & 15) == 0;
        var settings = new LaunchSettings(Repeatable: repeatable);
        Launch(settings, (fours ? _k.AttentionFlash4F32 : _k.AttentionFlashF32), (uint)((rowsPerHead + PtxKernels.FlashTile - 1) / PtxKernels.FlashTile), (uint)heads, 1, 128, 1,
            P(q), P(keys), P(values), P(position), P(y), logSumExp is null ? 0UL : P(logSumExp),
            U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale), U(variant.Window), F(variant.Softcap));
    }

    // No pass writes token-major here (MergesAttention): a call asking for it is a caller's fault.
    private static void NotMerged(AttentionVariant variant, string operation)
    {
        if (variant.Merged > 0)
        {
            throw new InvalidOperationException($"{operation} was asked for token-major output (AttentionVariant.Merged) on a path that does not write it; ask Backend.MergesAttention first.");
        }
    }

    // Chunks of rows in parallel; several chunks' sums are added in chunk order by fold_chunks_f32 (rule 86: no atomics).
    public override void SumColumnsKernel(Storage x, long offset, int ld, Storage y, int rows, int cols)
    {
        const int Chunk = 64;
        int chunks = (rows + Chunk - 1) / Chunk;
        var partials = chunks > 1 ? Allocate(chunks * cols, zeroed: false) : null;
        try
        {
            Launch(_k.SumColsStridedF32, (uint)((cols + _shapes.BlockSize - 1) / _shapes.BlockSize), (uint)chunks, 1, (uint)_shapes.BlockSize, 1,
                P(x) + (ulong)offset * 4, P(y), partials is null ? P(y) : P(partials), U(rows), U(cols), U(ld), U(Chunk));
            if (partials is not null)
            {
                Launch1D(_k.FoldChunksF32, cols, P(partials), P(y), U(cols), U(chunks), U(cols));
            }
        }
        finally
        {
            partials?.Release();                                               // reused in stream order
        }
    }

    // attn_bwd_d_f32, attn_bwd_kv_f32 and attn_bwd_q_f32 (rows of up to FlashMaxDim in shared memory); a head past it the
    // span kernels' gradient over the rows' causal ranges where this device holds it (TiledSpans), else the host's.
    public override void AttentionTiledBackwardKernel(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput,
        Storage dq, Storage dkeys, Storage dvalues, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (dim > PtxKernels.FlashMaxDim
            && TiledSpans(q, keys, values, position: null, y: null, logSumExp, new TiledGradient(output, dOutput, dq, dkeys, dvalues), heads, rowsPerHead, steps,
                capacity, dim, scale, variant))
        {
            return;
        }

        if (dim > PtxKernels.FlashMaxDim)
        {
            base.AttentionTiledBackwardKernel(q, keys, values, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        int rows = heads * rowsPerHead;
        var delta = Allocate(rows, zeroed: false);
        try
        {
            Launch1D(_k.AttnBwdDF32, rows, P(output), P(dOutput), P(delta), U(dim), U(rows));
            ReadOnlySpan<ulong> args = [P(q), P(keys), P(values), P(dOutput), P(logSumExp), P(delta), P(dq), P(dkeys), P(dvalues),
                U(rowsPerHead), U(steps), U(capacity), U(dim), F(scale), U(variant.Window), F(variant.Softcap)];
            Launch(_k.AttnBwdKvF32, (uint)((capacity + 15) / 16), (uint)heads, 1, 128, 1, args);
            Launch(_k.AttnBwdQF32, (uint)((rowsPerHead + 31) / 32), (uint)heads, 1, 128, 1, args);
        }
        finally
        {
            delta.Release();
        }
    }

    // Rows of different lengths: on the decoding kernel with per-row starts (attention_rows_f32), which takes every head
    // size up to DecodeMaxDim, windows and caps.
    bool IRowAttentionBackend.SupportsRows(int dim, AttentionVariant variant) => dim <= PtxKernels.DecodeMaxDim;

    bool IRowAttentionBackend.TryAttentionRows(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage starts, int heads, int headsPerRow,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        if (dim > PtxKernels.DecodeMaxDim)
        {
            return false;
        }

        // The decoding kernel, each row also from its sequence's start (its splits measured as a kernel of its own).
        DecodeSplit(WindowedTuning(6, variant, capacity),
            new DecodeAttention(3, q, keys, values, y, rowsPerHead, steps, capacity, dim, scale, variant, heads * rowsPerHead, starts, headsPerRow),
            position);
        return true;
    }

    public override void SoftmaxCrossEntropyRowsKernel(Storage logits, Storage targets, Storage weights, Storage losses, int rows, int vocabulary, float scale) =>
        LaunchRows(_k.SoftmaxCeRowsF32, rows, PtxKernels.SoftmaxCrossEntropyThreads, P(logits), P(targets), P(weights), P(losses), U(vocabulary), F(scale), U(rows));

    [ReadsStored(nameof(gain))]
    public override void AddRmsNormAffineKernel(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        var stored = StoredGainNorms(gain);
        bool whole = Whole(cols, a, b, sum, gain, y);
        if (stored is { Loaded: false } && BlockGainNorm(a, b, sum, gain, y, rows, cols, eps, offset))
        {
            return;
        }

        bool repeatable = MayRepeat([P(sum), P(y)], [P(a), P(b), P(gain)]);
        if (stored is { Loaded: false } || !LaunchNorm(repeatable, stored is { } own ? whole ? own.Add4 : own.Add : (whole ? _k.AddRmsNormAffineF32V4 : _k.AddRmsNormAffineF32), rows, cols,
            P(a), P(b), P(sum), P(gain), P(y), U(cols), F(eps), F(offset), U(rows)))
        {
            base.AddRmsNormAffineKernel(a, b, sum, gain, y, rows, cols, eps, offset);
        }
    }

    // A register-held norm (PtxKernels.RegisterNorm): its sums the same bits whatever its block, so the block is the warps
    // that hold the row in one round (a warp a chunk, the outputs from the registers), within the device's threads a block
    // (whole warps of the kernel's 32 lanes): a choice the device's limits give, not a timing (a launch of about a
    // microsecond times as the host's launches do). Its dynamic shared memory holds a chunk's sum of squares a chunk; a row
    // of more chunks than a block may declare goes through the host.
    private bool LaunchNorm(CudaFunction? function, int rows, int cols, params ReadOnlySpan<ulong> args) => LaunchNorm(false, function, rows, cols, args);

    // The same, `repeatable`: whether the launch may run again as it is (LaunchSettings.Repeatable).
    private bool LaunchNorm(bool repeatable, CudaFunction? function, int rows, int cols, params ReadOnlySpan<ulong> args)
    {
        const int Lanes = 32;
        long chunks = ((long)cols + PtxKernels.NormChunk - 1) / PtxKernels.NormChunk;
        if (4 * chunks > _limits.SharedPerBlock)
        {
            return false;
        }

        int most = Math.Max(Lanes, Math.Min(_limits.MaxThreadsPerBlock, 32 * Lanes) / Lanes * Lanes);
        LaunchRows(new LaunchSettings(Shared: (uint)(4 * chunks), Repeatable: repeatable), function, rows, (int)Math.Clamp(chunks * Lanes, Lanes, most), args);
        return true;
    }

    // Whether a norm's rows are whole fours of columns and every operand 16-byte aligned: the "_v4" kernels' 16-byte accesses.
    private static bool Whole(int cols, params ReadOnlySpan<Storage> operands)
    {
        if (cols % PtxKernels.NormValues != 0)
        {
            return false;
        }

        foreach (var operand in operands)
        {
            if (P(operand) % 16 != 0)
            {
                return false;
            }
        }

        return true;
    }

    [ReadsStored(nameof(gain))]
    public override void RmsNormRopeKernel(Storage x, Storage gain, Storage cos, Storage sin, Storage positions, Storage y, int rows, int cols,
        float eps, float offset, int heads, int steps, int half, bool interleaved)
    {
        var stored = StoredGainNorms(gain);
        if (stored is { Loaded: false })
        {
            // A gain of a type its norms do not read in registers: its RMS norm (the host's), then the rotation in place.
            RmsNormAffineKernel(x, gain, y, rows, cols, eps, offset);
            RopeKernel(y, y, cos, sin, positions, rows, heads, steps, cols, half, interleaved, 1f);
            return;
        }

        // A gain kept as stored in a type of its own: the same pass, each gain value read through its type in registers.
        LaunchRows(stored?.Rope ?? _k.RmsNormRopeF32, rows, P(x), P(gain), P(cos), P(sin), P(positions), P(y),
            U(cols), F(eps), F(offset), U(heads), U(steps), U(half), U(interleaved ? 1 : 0), U(rows));
    }

    [ReadsStored(nameof(gain), nameof(gain2))]
    public override void RmsNormRopePairKernel(Storage x, Storage gain, Storage y, int rows1, float eps, float offset, int heads,
        Storage x2, Storage gain2, Storage y2, int rows2, float eps2, float offset2, int heads2,
        Storage cos, Storage sin, Storage positions, int cols, int steps, int half, bool interleaved)
    {
        var stored = StoredGainNorms(gain);
        if (stored is { Loaded: false } || !Equals(gain.Description, gain2.Description))
        {
            // Gains of two types (or one its norms do not read in registers): each tensor's pass on its own.
            RmsNormRopeKernel(x, gain, cos, sin, positions, y, rows1, cols, eps, offset, heads, steps, half, interleaved);
            RmsNormRopeKernel(x2, gain2, cos, sin, positions, y2, rows2, cols, eps2, offset2, heads2, steps, half, interleaved);
            return;
        }

        LaunchRows(stored?.Rope2 ?? _k.RmsNormRope2F32, rows1 + rows2, P(x), P(gain), P(cos), P(sin), P(positions), P(y), P(x2), P(gain2), P(y2),
            U(cols), F(eps), F(offset), U(heads), U(steps), U(half), U(interleaved ? 1 : 0), U(rows1), F(eps2), F(offset2), U(heads2),
            U(rows1 + rows2));
    }

    [ReadsStored(nameof(gainQ), nameof(gainK), nameof(yk), nameof(yv))]
    public override bool NormRopeHeadsKernel(Storage q, Storage k, Storage v, int batch, int steps, int heads, int kvHeads, int cols,
        Storage? gainQ, float epsQ, float offsetQ, Storage? gainK, float epsK, float offsetK, Storage? cos, Storage? sin, Storage? positions,
        int half, bool interleaved, Storage yq, Storage yk, Storage yv, Storage? position, int capacity, int stride)
    {
        // Gains kept as stored in a type of their own: the same pass with each gain value read through its type in registers
        // (one type for both); a type its norms do not read so, or two types, leave the gains to their norms (RmsNormRopePair).
        var storedQ = gainQ is null ? null : StoredGainNorms(gainQ);
        var storedK = gainK is null ? null : StoredGainNorms(gainK);
        if (storedQ is { Loaded: false } || storedK is { Loaded: false } || gainQ is not null && gainK is not null && !Equals(gainQ.Description, gainK.Description))
        {
            return false;
        }

        var stored = storedQ ?? storedK;

        // A cache of stored rows (typed keys and values, rows of cols values): bfloat16 rows (16), int8 rows of a float32
        // scale and cols codes (32), or int8 rows of a scale a group of 2^g values (32, g in bits 12 to 15, 64 for float16
        // scales; at most NormRopeGroups groups), each row rounded once as KeyValueLayouts.RoundRows rounds it; other types
        // are the layout's write.
        int rowFlag = 0;
        if (yk.Typed || yv.Typed)
        {
            var read = PtxKernels.StoredReadOf(yk.Type.Description, out var scales);
            rowFlag = read switch
            {
                PtxKernels.StoredRead.Brain16 when cols % 2 == 0 => 16,
                PtxKernels.StoredRead.Codes8 when cols % 4 == 0 && scales == PtxKernels.CodeScales.Row => 32,
                PtxKernels.StoredRead.Codes8 when cols % 4 == 0 && scales.Group > 0 && scales.Groups(cols) <= PtxKernels.NormRopeGroups
                    => 32 | (scales.Half ? 64 : 0) | (BitOperations.Log2((uint)scales.Group) << 12),
                _ => 0,
            };
            if (rowFlag == 0 || position is null || !yk.Typed || !yv.Typed || yv.Type.Description != yk.Type.Description || stride != cols)
            {
                return false;
            }
        }

        int rows1 = batch * steps * heads, rows2 = batch * steps * kvHeads;
        // A cache row of `stride` four-byte elements for `cols` values: two 16-bit floats an element where stride · 2 = cols
        // (KeyValueFormat.Float16), each key and value rounded once as it is written (8); or a stored row (rowFlag).
        int flags = (gainQ is not null ? 1 : 0) | (position is not null ? 4 : 0) | (position is not null && rowFlag == 0 && stride * 2 == cols ? 8 : 0) | rowFlag;
        static ulong Optional(Storage? s) => s is null ? 0UL : P(s);
        ReadOnlySpan<ulong> args = [P(q), Optional(gainQ), P(k), Optional(gainK), P(v), Optional(cos), Optional(sin),
            Optional(positions), Optional(position), P(yq), P(yk), P(yv), U(cols), F(epsQ), F(offsetQ), U(heads), F(epsK), F(offsetK), U(kvHeads),
            U(steps), U(cos is null ? 0 : half), U(interleaved ? 1 : 0), U(rows1), U(rows2), U(flags), U(capacity), U(stride), U(rows1 + 2 * rows2)];

        // A row is one head: its block's threads measured once per head size and row count class (about one thread a pair of
        // values before), since 256 threads over 64 or 128 values leave most idle and pay the block's barriers for nothing;
        // against them a warp a head (norm_rope_heads_warps_f32, WarpRows + the block's warps: 1, 2, 4 or 8 heads a block,
        // as K3's research kernel a warp a head). Each run writes the outputs (and cache slots) the final run writes again.
        // A stored gain's pass takes the float32 gain's choice at the shape (measured on whichever runs first): the block a
        // head and the warp a head sum the squares in their own orders, and one choice keeps the float32 gain's bits.
        int rows = rows1 + 2 * rows2, formula = RowThreadsFor(cols);
        var key = new TuneKey(TuneOp.RowThreads, 0, cols, TuneSizes.Class(rows), interleaved ? 1 : 0);
        var candidates = NormRopeCandidates();
        if (!TryTuned(key, candidates, formula, out int threads))
        {
            threads = MeasureRowThreads(key, candidates, RowThreadsAt(formula), rows, args.ToArray(), stored, batch * steps <= PtxKernels.TypedGemvRows[^1]);
        }

        LaunchNormRope(threads, rows, args, stored);
        return true;
    }

    // Block sizes a short-row kernel is measured with (each a whole number of warps the reductions take): 32 doubled.
    private static readonly int[] RowThreadCounts = [32, 64, 128, 256];

    // The position among RowThreadCounts (NormRopeCandidates' first) of a power-of-two block size RowThreadsFor gives.
    private static int RowThreadsAt(int threads) => BitOperations.Log2((uint)threads) - 5;

    // A warp a row's candidates: WarpRows + the block's warps.
    private const int WarpRows = 1000;

    // The fused norm and rope's candidates: the block a row's threads, then a warp a row by the block's warps (those the
    // device's blocks take); IDRAK_CUDA_HIDE has nothing to take here (the kernel is plain PTX).
    private int[] NormRopeCandidates() =>
        [.. RowThreadCounts, .. ((ReadOnlySpan<int>)[1, 2, 4, 8]).ToArray().Where(w => 32 * w <= _limits.MaxThreadsPerBlock).Select(w => WarpRows + w)];

    // The fused norm and rope by candidate `choice`: the block a row (its threads) or a warp a row (WarpRows + warps a block);
    // `stored`: gains kept as stored, their type's kernels (StoredGainNorms).
    private void LaunchNormRope(int choice, int rows, ReadOnlySpan<ulong> args, StoredGainFunctions? stored = null)
    {
        if (choice <= WarpRows)
        {
            LaunchRows(stored?.Heads ?? _k.NormRopeHeadsF32, rows, choice, args);
            return;
        }

        int warps = choice - WarpRows;
        if (rows > 0)
        {
            Launch(stored?.HeadsWarps ?? _k.NormRopeHeadsWarpsF32, (uint)((rows + warps - 1) / warps), 1, 1, (uint)(32 * warps), 1, args);
        }
    }

    // Before measuring: the power of two near half the row's length, from one warp to RowThreads.
    private static int RowThreadsFor(int cols) => Math.Clamp((int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cols / 2)), 32, PtxKernels.RowThreads);

    [MethodImpl(MethodImplOptions.NoInlining)]
    // Replayed (MeasureReplayed), nothing rotated: a row kernel's operands are a pass's activations, which the L2 holds.
    // `step`: a decoding step's (a few tokens' heads), its tie re-timed in the real decoding step; else a prompt's, in the pass.
    private int MeasureRowThreads(TuneKey key, int[] candidates, int formulaAt, int rows, ulong[] args, StoredGainFunctions? stored = null, bool step = false) =>
        Tune(key, candidates, formulaAt, choice => LaunchNormRope(choice, rows, args, stored),
            replay: new Replayed([], (choice, _, _) => LaunchNormRope(choice, rows, args, stored)) { Step = step });
}
