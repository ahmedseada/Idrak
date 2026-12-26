// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction;

// Fused inference-only operations and incremental-decoding primitives. None of these record gradients:
// callers use them only when autograd is off (inference), and fall back to the differentiable ops otherwise.
public sealed partial class Tensor
{    /// <summary>Copies <paramref name="destination"/>.Length elements starting at element <paramref name="offset"/> to the host.</summary>
    public void CopyTo(Span<float> destination, int offset = 0)
    {
        ThrowIfDisposed();
        if (offset < 0 || offset + destination.Length > Size)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"[{offset}, {offset + destination.Length}) is outside a tensor of {Size} elements.");
        }

        Backend.DownloadRange(Storage, offset, destination);
    }

    /// <summary>softmax(scale · x + mask) over the last dimension in one kernel; the mask's rows repeat over the rows of x.</summary>
    public Tensor ScaleMaskSoftmax(float scale, Tensor? mask)
    {
        ThrowIfDisposed();
        int cols = _shape[^1], rows = Size / cols;
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.ScaleMaskSoftmax(Storage, mask?.Storage, y.Storage, rows, cols, mask is null ? 1 : mask.Size / cols, scale);
        return Traced("scale_mask_softmax", y, start);
    }

    /// <summary>LayerNorm over the last dimension with gamma/beta, in one kernel.</summary>
    public Tensor LayerNormFused(Tensor gamma, Tensor beta, float eps)
    {
        ThrowIfDisposed();
        int cols = _shape[^1];
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.LayerNormFused(Storage, gamma.Storage, beta.Storage, y.Storage, Size / cols, cols, eps);
        return Traced("layernorm_fused", y, start);
    }

    /// <summary>LayerNorm over the last dimension for training: one forward kernel (keeping each row's mean and 1 / std) and one backward pass.</summary>
    public Tensor LayerNormTrain(Tensor gamma, Tensor beta, float eps)
    {
        ThrowIfDisposed();
        int cols = _shape[^1], rows = Size / cols;
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        var stats = Empty([2 * rows], Device, track: false);                 // kept for the backward pass, which frees it
        Backend.LayerNormTrain(Storage, gamma.Storage, beta.Storage, y.Storage, stats.Storage, rows, cols, eps);
        if ((RequiresGrad || gamma.RequiresGrad || beta.RequiresGrad) && Autograd.IsEnabled)
        {
            var x = this;
            y.Record("layernorm", g =>
            {
                x.Backend.LayerNormBackward(x.Storage, gamma.Storage, g.Storage, stats.Storage,
                    x.RequiresGrad ? x.GradStorage() : null, gamma.RequiresGrad ? gamma.GradStorage() : null, beta.RequiresGrad ? beta.GradStorage() : null,
                    rows, cols);
                stats.Dispose();
            }, x, gamma, beta);
        }
        else
        {
            stats.Dispose();
        }

        return Traced("layernorm", y, start);
    }

    /// <summary>gelu(x + bias) over the last dimension, in one kernel.</summary>
    public Tensor BiasGelu(Tensor bias)
    {
        ThrowIfDisposed();
        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.BiasGelu(Storage, bias.Storage, y.Storage, Size, bias.Size);
        return Traced("bias_gelu", y, start);
    }

    /// <summary>[rows, capacity] causal mask for queries at positions position..position+rows-1 (position read on the device).</summary>
    public static Tensor DecoderMask(Tensor position, int rows, int capacity, bool track = true)
    {
        var mask = Empty([rows, capacity], position.Device, track: track);
        position.Backend.DecoderMask(position.Storage, mask.Storage, rows, capacity);
        return mask;
    }

    /// <summary>Writes [heads, steps, dim] keys or values into a [heads, capacity, dim] cache at the device-side position.</summary>
    public static void WriteKeyValues(Tensor source, Tensor cache, Tensor position)
    {
        int heads = source._shape[0], steps = source._shape[1], dim = source._shape[2];
        if (source._pending && source.Backend.Capabilities.StridedInputs.Contains(Operations.Ops.KeyValueWriteStrided) && source.ElementOrder.HasRows(dim))
        {
            // Keys or values split from a projection and permuted (a view) written where they are (plan 37, V1b).
            source.Backend.KeyValueWriteStrided(source._storage, source.ElementOrder, cache.Storage, position.Storage, heads, steps, cache._shape[1], dim);
            return;
        }

        source.Backend.KeyValueWrite(source.Storage, cache.Storage, position.Storage, heads, steps, cache._shape[1], dim);
    }

    /// <summary>
    /// Attention of q [heads, rowsPerHead, dim] over a float cache filled up to <paramref name="position"/> (see
    /// Backend.AttentionDecode): the softmax and the weighted values in one pass, reading only filled positions.
    /// </summary>
    internal static Tensor AttentionDecode(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var y = Tensor.Empty([heads, rowsPerHead, dim], q.Device);
        q.Backend.AttentionDecode(q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage, heads, rowsPerHead, steps,
            cache.Keys._shape[1], dim, scale, variant);
        return Tensor.Traced("attention_decode", y, start);
    }

    // The float16 cache's operations (KeyValueFormat.Float16): the device's own kernels (IHalfKeyValueBackend), or a
    // NotSupportedException naming the device where it has none for this head size.
    private static IHalfKeyValueBackend HalfKernels(Tensor on, int dim) =>
        on.Backend.HalfKeyValues is { } half && half.HoldsHalfKeyValues(dim) ? half
            : throw new NotSupportedException($"A float16 key/value cache of head size {dim} needs kernels {on.Device} does not have; cache float32 there "
                                              + "(KeyValueFormat.Float32, IDRAK_KV_CACHE_TYPE=float32, or auto).");

    // The stored cache's kernels of `on`'s device (IStoredKeyValueBackend), which the stored layouts reach only where the device has them.
    private static IStoredKeyValueBackend StoredKernels(Tensor on) =>
        on.Backend.StoredKeyValues ?? throw new NotSupportedException($"{on.Device} has no kernels of its own over a cache of stored rows.");

    /// <summary>Rounds keys and values [heads, steps, dim] into a cache of stored rows at the device-side position, through the device's own kernels.</summary>
    internal static void WriteStoredKeyValues(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
    {
        int heads = keys._shape[0], steps = keys._shape[1], dim = keys._shape[2];
        StoredKernels(keys).KeyValueWriteStored(cache.Keys.Storage.Type, keys.Storage, values.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage,
            heads, steps, cache.Keys._shape[1], dim);
    }

    /// <summary><see cref="AttentionSpansHalf"/> over a cache of stored rows, through the device's own kernels.</summary>
    internal static Tensor AttentionSpansStored(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rows = q._shape[1], dim = q._shape[2], kvHeads = cache.Keys._shape[0];
        int tables = rows == 0 ? 1 : starts.Size / rows;
        if (q.Rank != 3 || dim != cache.HeadDim || kvHeads == 0 || heads % kvHeads != 0 || starts.Size != ends.Size || tables == 0 || tables * rows != starts.Size
            || heads % tables != 0)
        {
            throw new ArgumentException($"Attention over a cache of {kvHeads} rows of head size {cache.HeadDim} takes q [heads, rows, dim] (heads a multiple of the "
                + $"cache's rows) and tables of ranges that divide the heads; got {FormatShape(q._shape)} and {starts.Size} starts, {ends.Size} ends.");
        }

        var y = Empty([heads, rows, dim], q.Device);
        StoredKernels(q).AttentionSpansStored(cache.Keys.Storage.Type, q.Storage, cache.Keys.Storage, cache.Values.Storage, starts.Storage, ends.Storage, null, null,
            y.Storage, heads, kvHeads, heads / tables, rows, 1, cache.Keys._shape[1], dim, 1, 0, scale, new AttentionVariant(0, variant.Softcap));
        return Traced("attention_spans", y, start);
    }

    /// <summary>
    /// Decoding attention of q [heads, rowsPerHead, dim] over a cache of stored rows filled up to <paramref name="position"/>
    /// (as <see cref="AttentionDecode"/>) through the device's decoding lane; null where it has none for the rows, head size
    /// or variant.
    /// </summary>
    internal static Tensor? AttentionDecodeStored(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        if (!StoredKernels(q).AttentionDecodeStored(cache.Keys.Storage.Type, q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage,
                heads, rowsPerHead, steps, cache.Keys._shape[1], dim, scale, variant))
        {
            y.Dispose();
            return null;
        }

        return Traced("attention_decode", y, start);
    }

    /// <summary>
    /// A prompt's attention of q [heads, rowsPerHead, dim] over a cache of stored rows filled up to <paramref name="position"/>
    /// (as <see cref="AttentionTiled"/>, causal) through the device's tiled prompt path; null where it has none for the rows,
    /// head size or variant.
    /// </summary>
    internal static Tensor? AttentionTiledStored(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        if (q.Rank != 3 || heads != cache.Keys._shape[0] || dim != cache.HeadDim || steps <= 0 || rowsPerHead % steps != 0)
        {
            return null;
        }

        var y = Empty([heads, rowsPerHead, dim], q.Device);
        if (!StoredKernels(q).AttentionTiledStored(cache.Keys.Storage.Type, q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage,
                heads, rowsPerHead, steps, cache.Keys._shape[1], dim, scale, variant))
        {
            y.Dispose();
            return null;
        }

        return Traced("attention_tiled", y, start);
    }

    /// <summary><see cref="AttentionComposedHalf"/> over a cache of stored rows, through the device's own kernels: decoding, a prompt and the composed paths.</summary>
    internal static Tensor AttentionComposedStored(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant, Tensor? bias)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], queries = q._shape[1], dim = q._shape[2];
        int columns = bias is null ? 0 : bias._shape[^1], biasRows = bias is null ? 1 : bias.Size / Math.Max(1, columns);
        if (q.Rank != 3 || heads != cache.Keys._shape[0] || dim != cache.HeadDim || steps <= 0 || queries % steps != 0
            || bias is not null && (columns == 0 || (long)biasRows * columns != bias.Size || (long)heads * queries % biasRows != 0))
        {
            throw new ArgumentException($"Attention over a cache of {cache.Keys._shape[0]} rows of head size {cache.HeadDim} takes q [rows, group · steps, dim] and "
                + $"a bias whose rows divide the scores'; got {FormatShape(q._shape)}, {steps} steps{(bias is null ? "" : $", a bias {FormatShape(bias._shape)}")}.");
        }

        var y = Empty([heads, queries, dim], q.Device);
        StoredKernels(q).AttentionSpansStored(cache.Keys.Storage.Type, q.Storage, cache.Keys.Storage, cache.Values.Storage, null, null, position.Storage,
            bias?.Storage, y.Storage, heads, heads, 1, queries, steps, cache.Keys._shape[1], dim, biasRows, columns, scale, variant with { Merged = 0 });
        return Traced("attention_composed", y, start);
    }

    /// <summary>Rounds keys and values [heads, steps, dim] into a float16 cache at the device-side position (both in one pass).</summary>
    internal static void WriteHalfKeyValues(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
    {
        int heads = keys._shape[0], steps = keys._shape[1], dim = keys._shape[2];
        HalfKernels(keys, dim).KeyValueWriteHalf(keys.Storage, values.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, heads, steps, cache.Keys._shape[1], dim);
    }

    /// <summary>
    /// Attention of q [heads, rows, dim] over a float16 cache read as stored (heads a multiple of the cache's rows: query head
    /// h reads cache row h / (heads / cache rows)), each query row over its own range of slots from the tables
    /// <paramref name="starts"/>, <paramref name="ends"/> ([tables · rows], query head h reading table h / (heads / tables)),
    /// as <see cref="AttentionSpans"/> over the keys and values the cache holds; only the variant's soft-cap is read.
    /// </summary>
    internal static Tensor AttentionSpansHalf(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rows = q._shape[1], dim = q._shape[2], kvHeads = cache.Keys._shape[0];
        int tables = rows == 0 ? 1 : starts.Size / rows;
        if (q.Rank != 3 || dim != cache.HeadDim || kvHeads == 0 || heads % kvHeads != 0 || starts.Size != ends.Size || tables == 0 || tables * rows != starts.Size
            || heads % tables != 0)
        {
            throw new ArgumentException($"Attention over a float16 cache of {kvHeads} rows of head size {cache.HeadDim} takes q [heads, rows, dim] (heads a "
                + $"multiple of the cache's rows) and tables of ranges that divide the heads; got {FormatShape(q._shape)} and {starts.Size} starts, {ends.Size} ends.");
        }

        var half = HalfKernels(q, dim);
        var y = Empty([heads, rows, dim], q.Device);
        half.AttentionSpansHalf(q.Storage, cache.Keys.Storage, cache.Values.Storage, starts.Storage, ends.Storage, null, null, y.Storage, heads, kvHeads,
            heads / tables, rows, 1, cache.Keys._shape[1], dim, 1, 0, scale, new AttentionVariant(0, variant.Softcap));
        return Traced("attention_spans", y, start);
    }

    /// <summary>
    /// Attention of q [rows, queries, dim] (a cache row's queries: query heads sharing it stacked along them, queries =
    /// group · <paramref name="steps"/>) over a float16 cache read as stored, each query over the cached positions up to
    /// its own (position[0] + query % steps) within the variant's window; the scores scaled, soft-capped by the variant,
    /// plus <paramref name="bias"/> where given (additive, [biasRows, slots]: its rows repeating over the scores' rows
    /// [rows · queries], its columns the cache's first slots, those a query can see).
    /// </summary>
    internal static Tensor AttentionComposedHalf(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant, Tensor? bias)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], queries = q._shape[1], dim = q._shape[2];
        int columns = bias is null ? 0 : bias._shape[^1], biasRows = bias is null ? 1 : bias.Size / Math.Max(1, columns);
        if (q.Rank != 3 || heads != cache.Keys._shape[0] || dim != cache.HeadDim || steps <= 0 || queries % steps != 0
            || bias is not null && (columns == 0 || (long)biasRows * columns != bias.Size || (long)heads * queries % biasRows != 0))
        {
            throw new ArgumentException($"Attention over a float16 cache of {cache.Keys._shape[0]} rows of head size {cache.HeadDim} takes q [rows, group · steps, "
                + $"dim] and a bias whose rows divide the scores'; got {FormatShape(q._shape)}, {steps} steps{(bias is null ? "" : $", a bias {FormatShape(bias._shape)}")}.");
        }

        var half = HalfKernels(q, dim);
        var y = Empty([heads, queries, dim], q.Device);
        half.AttentionSpansHalf(q.Storage, cache.Keys.Storage, cache.Values.Storage, null, null, position.Storage, bias?.Storage, y.Storage, heads, heads, 1,
            queries, steps, cache.Keys._shape[1], dim, biasRows, columns, scale, variant with { Merged = 0 });
        return Traced("attention_composed", y, start);
    }

    /// <summary>Attention of q [heads, rowsPerHead, dim] over a float16 cache filled up to <paramref name="position"/> (as <see cref="AttentionDecode"/>).</summary>
    internal static Tensor AttentionDecodeHalf(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var half = HalfKernels(q, dim);
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        half.AttentionDecodeHalf(q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage, heads, rowsPerHead, steps,
            cache.Keys._shape[1], dim, scale, variant);

        return Traced("attention_decode", y, start);
    }

    /// <summary>
    /// Tiled attention of q [heads, rowsPerHead, dim] over a float16 cache (as <see cref="AttentionTiled"/>, head-major
    /// output); null where the device has no such pass for this head size and variant.
    /// </summary>
    internal static Tensor? AttentionTiledHalf(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var half = HalfKernels(q, dim);
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        if (!half.AttentionTiledHalf(q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage, heads, rowsPerHead, steps,
                cache.Keys._shape[1], dim, scale, variant))
        {
            y.Dispose();
            return null;
        }

        return Traced("attention_tiled", y, start);
    }

    /// <summary>
    /// Attention of q [heads, rowsPerHead, dim] over keys and values [heads, capacity, dim] up to the causal limit
    /// position[0] + (row % steps), tiled for many query rows (a prompt or a whole sequence; see Backend.AttentionTiled).
    /// </summary>
    internal static Tensor AttentionTiled(Tensor q, Tensor keys, Tensor values, Tensor position, int steps, float scale, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var y = Empty(AttentionShape(heads, rowsPerHead, steps, dim, variant), q.Device);
        if ((q._pending || keys._pending || values._pending) && q.Backend.Capabilities.StridedInputs.Contains(Operations.Ops.AttentionTiledStrided)
            && q.ElementOrder.HasRows(dim) && keys.ElementOrder.HasRows(dim) && values.ElementOrder.HasRows(dim))
        {
            // Heads split from a projection and permuted (views) read where they are (plan 37, V1b), as CausalAttention reads them.
            q.Backend.AttentionTiledStrided(q._storage, q.ElementOrder, keys._storage, keys.ElementOrder, values._storage, values.ElementOrder, position.Storage,
                y.Storage, null, heads, rowsPerHead, steps, keys._shape[1], dim, scale, variant);
        }
        else
        {
            q.Backend.AttentionTiled(q.Storage, keys.Storage, values.Storage, position.Storage, y.Storage, null, heads, rowsPerHead, steps,
                keys._shape[1], dim, scale, variant);
        }

        return Traced("attention_tiled", y, start);
    }

    // The shape attention writes: [heads, rowsPerHead, dim] as the queries are, or with the variant's Merged (key/value
    // heads per sequence) token-major, [sequences, steps, heads·dim] (AttentionVariant.OutputRow).
    internal static int[] AttentionShape(int heads, int rowsPerHead, int steps, int dim, AttentionVariant variant) =>
        variant.Merged > 0 ? [heads / variant.Merged, steps, variant.Merged * (rowsPerHead / steps) * dim] : [heads, rowsPerHead, dim];

    /// <summary>
    /// Causal attention of q [heads, rowsPerHead, dim] over keys and values [heads, steps, dim] (row i sees positions
    /// ≤ i % steps) with its gradient, without storing attention weights: the backward pass recomputes them from each
    /// row's log-sum-exp (FlashAttention-style). Memory grows with the sequence length, not its square. With a
    /// <paramref name="variant"/>, each row sees only its window and its scores are soft-capped, forward and backward.
    /// </summary>
    public static Tensor CausalAttention(Tensor q, Tensor keys, Tensor values, Tensor zero, int steps, float scale, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2], capacity = keys._shape[1];
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        bool record = Autograd.IsEnabled && (q.RequiresGrad || keys.RequiresGrad || values.RequiresGrad);
        // Every recording pass and a checkpoint's first pass ask for the log-sum-exp, whichever tensors need gradients, so a
        // first pass runs the kernel its recompute runs (Autograd.IsFirstPass: it cannot tell which of its tensors would).
        var lse = Autograd.IsEnabled || Autograd.IsFirstPass ? Empty([heads, rowsPerHead], q.Device, track: false) : null;
        bool strided = StridedAttention(q, keys, values, dim);
        if (strided)
        {
            // Heads split from a projection and permuted (views) read where they are (plan 37, V1b).
            q.Backend.AttentionTiledStrided(q._storage, q.ElementOrder, keys._storage, keys.ElementOrder, values._storage, values.ElementOrder, zero.Storage,
                y.Storage, lse?.Storage, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }
        else
        {
            q.Backend.AttentionTiled(q.Storage, keys.Storage, values.Storage, zero.Storage, y.Storage, lse?.Storage, heads, rowsPerHead, steps,
                capacity, dim, scale, variant);
        }

        if (!record)
        {
            lse?.Dispose();
        }
        else
        {
            y.Record("attention", g =>
            {
                // Gradients go to scratch buffers for inputs that do not need them.
                using var dq = q.RequiresGrad ? null : Empty(q._shape, q.Device, zeroed: true, track: false);
                using var dk = keys.RequiresGrad ? null : Empty(keys._shape, q.Device, zeroed: true, track: false);
                using var dv = values.RequiresGrad ? null : Empty(values._shape, q.Device, zeroed: true, track: false);
                // The output's own values, read only: its views (the merged heads) are not copied first, as Storage would.
                var output = y._storage;
                if (strided && StridedAttention(q, keys, values, dim))
                {
                    q.Backend.AttentionTiledStridedBackward(q._storage, q.ElementOrder, keys._storage, keys.ElementOrder, values._storage, values.ElementOrder,
                        output, lse!.Storage, g.Storage, dq?.Storage ?? q.GradStorage(), dk?.Storage ?? keys.GradStorage(),
                        dv?.Storage ?? values.GradStorage(), heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }
                else
                {
                    q.Backend.AttentionTiledBackward(q.Storage, keys.Storage, values.Storage, output, lse!.Storage, g.Storage,
                        dq?.Storage ?? q.GradStorage(), dk?.Storage ?? keys.GradStorage(), dv?.Storage ?? values.GradStorage(),
                        heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }

                lse.Dispose();
            }, q, keys, values);
        }

        return Traced("attention", y, start);
    }

    // Whether the tiled attention reads q, keys and values through their layouts: one of them a view, on a device whose
    // attention reads strides (BackendCapabilities.StridedInputs), each holding its rows of `dim` one after another.
    private static bool StridedAttention(Tensor q, Tensor keys, Tensor values, int dim) =>
        (q._pending || keys._pending || values._pending)
        && q.Backend.Capabilities.StridedInputs.Contains(Operations.Ops.AttentionTiledStrided)
        && q.Backend.Capabilities.StridedInputs.Contains(Operations.Ops.AttentionTiledStridedBackward)
        && q.ElementOrder.HasRows(dim) && keys.ElementOrder.HasRows(dim) && values.ElementOrder.HasRows(dim);

    /// <summary>
    /// Attention in which each query row sees one range of keys (any mask that is not plainly causal: bidirectional,
    /// sliding window, packed sequences, image blocks; see <see cref="KeySpans"/>), with its gradient, without storing the
    /// attention weights (Backend.AttentionSpans; the backward pass recomputes them from each row's log-sum-exp). q is
    /// [heads, rows, dim]; keys and values are [kvHeads, keyRows, dim], heads a multiple of kvHeads (query head h reads
    /// key/value head h / (heads / kvHeads)); <paramref name="starts"/> and <paramref name="ends"/> hold one half-open
    /// range per row, [tables · rows] integers as floats (<see cref="KeySpans.ToTensors"/>), heads a multiple of tables
    /// (query head h reads table h / (heads / tables): one table for every head, or one per sequence of a batch). A row
    /// whose range is empty gets zeros. Only the <paramref name="variant"/>'s soft-cap is read (a window belongs in the
    /// ranges).
    /// </summary>
    /// <exception cref="ArgumentException">The shapes do not fit together.</exception>
    public static Tensor AttentionSpans(Tensor q, Tensor keys, Tensor values, Tensor starts, Tensor ends, float scale, AttentionVariant variant = default)
    {
        ArgumentNullException.ThrowIfNull(q);
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(starts);
        ArgumentNullException.ThrowIfNull(ends);
        if (q.Rank != 3 || keys.Rank != 3 || !keys._shape.AsSpan().SequenceEqual(values._shape) || keys._shape[2] != q._shape[2])
        {
            throw new ArgumentException($"AttentionSpans takes q [heads, rows, dim] and keys, values [kvHeads, keyRows, dim]; got {FormatShape(q._shape)}, "
                + $"{FormatShape(keys._shape)} and {FormatShape(values._shape)}.");
        }

        int heads = q._shape[0], rows = q._shape[1], dim = q._shape[2], kvHeads = keys._shape[0], keyRows = keys._shape[1];
        int tables = rows == 0 ? 1 : starts.Size / rows;
        if (kvHeads == 0 || heads % kvHeads != 0 || starts.Size != ends.Size || tables == 0 || tables * rows != starts.Size || heads % tables != 0)
        {
            throw new ArgumentException($"{heads} query heads need key/value heads ({kvHeads}) and tables of ranges ({starts.Size} starts, {ends.Size} ends "
                + $"for {rows} rows) that divide them.");
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        int headsPerTable = heads / tables;
        var y = Empty([heads, rows, dim], q.Device);
        bool record = Autograd.IsEnabled && (q.RequiresGrad || keys.RequiresGrad || values.RequiresGrad);
        // Every recording pass and a checkpoint's first pass ask for the log-sum-exp, whichever tensors need gradients, so a
        // first pass runs the kernel its recompute runs (Autograd.IsFirstPass: it cannot tell which of its tensors would).
        var lse = Autograd.IsEnabled || Autograd.IsFirstPass ? Empty([heads, rows], q.Device, track: false) : null;
        q.Backend.AttentionSpans(q.Storage, keys.Storage, values.Storage, starts.Storage, ends.Storage, y.Storage, lse?.Storage, heads, kvHeads, headsPerTable,
            rows, keyRows, dim, scale, variant);
        if (!record)
        {
            lse?.Dispose();
        }
        else
        {
            y.Record("attention_spans", g =>
            {
                // Gradients go to scratch buffers for inputs that do not need them.
                using var dq = q.RequiresGrad ? null : Empty(q._shape, q.Device, zeroed: true, track: false);
                using var dk = keys.RequiresGrad ? null : Empty(keys._shape, q.Device, zeroed: true, track: false);
                using var dv = values.RequiresGrad ? null : Empty(values._shape, q.Device, zeroed: true, track: false);
                q.Backend.AttentionSpansBackward(q.Storage, keys.Storage, values.Storage, starts.Storage, ends.Storage, y.Storage, lse!.Storage, g.Storage,
                    dq?.Storage ?? q.GradStorage(), dk?.Storage ?? keys.GradStorage(), dv?.Storage ?? values.GradStorage(),
                    heads, kvHeads, headsPerTable, rows, keyRows, dim, scale, variant);
                lse.Dispose();
            }, q, keys, values);
        }

        return Traced("attention_spans", y, start);
    }

    /// <summary>
    /// <see cref="AttentionTiled"/> for rows of different lengths: head h's row i sees cached positions c with
    /// starts[(h / headsPerRow)·steps + i % steps] ≤ c ≤ position[0] + i % steps. Null when the device has no such pass.
    /// </summary>
    public static Tensor? AttentionRows(Tensor q, Tensor keys, Tensor values, Tensor position, int steps, float scale, Tensor starts, int headsPerRow,
        AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        if (!q.Backend.AttentionRows(q.Storage, keys.Storage, values.Storage, position.Storage, y.Storage, starts.Storage, heads, headsPerRow, rowsPerHead,
                steps, keys._shape[1], dim, scale, variant))
        {
            y.Dispose();
            return null;
        }

        return Traced("attention_rows", y, start);
    }

    /// <summary>Adds <paramref name="value"/> to every element in place (not recorded by autograd).</summary>
    public void AddInPlace(float value)
    {
        ThrowIfDisposed();
        Backend.Affine(Storage, Storage, Size, 1f, value);
    }

    /// <summary>Sets every element in place (not recorded by autograd).</summary>
    public void FillInPlace(float value)
    {
        ThrowIfDisposed();
        Backend.Fill(Storage, Size, value);
    }
}
