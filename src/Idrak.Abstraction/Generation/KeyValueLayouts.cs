// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Modules;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// How a <see cref="KeyValueCache"/> stores keys and values and attends over them: the attention layers write and read
/// a cache through its layout instead of branching on the format, and every attention reads the cache as its format
/// stores it (no wider copy of the cache is ever asked for). Chosen once when the cache is created (decoding steps
/// recorded as CUDA graphs keep the same kernels). The built-in format's layout comes from
/// <see cref="KeyValueLayouts.For"/>. <see cref="KeyValueLayout"/> is a base for a format of one's own; what a format can
/// do beyond attending is an interface of its own, tested once when the cache is made
/// (<see cref="IScaledLayout"/>, <see cref="IRecordableLayout"/>, <see cref="ISlidingWindowLayout"/>,
/// <see cref="IFusedWriteLayout"/>, <see cref="IRowStartsLayout"/>).
/// </summary>
public interface IKeyValueLayout
{
    /// <summary>
    /// Elements (four bytes each) per cached row of <paramref name="headDim"/> values: <see cref="KeyValueCache.Keys"/> and
    /// <see cref="KeyValueCache.Values"/> are [rows, capacity, RowWidth(headDim)].
    /// </summary>
    int RowWidth(int headDim);

    /// <summary>
    /// Writes keys and values [rows, steps, headDim] (float32) into <paramref name="cache"/> at the position held in the
    /// one-element device tensor <paramref name="position"/> (the positions already decoded).
    /// </summary>
    void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position);

    /// <summary>
    /// Attention of q [rows, queries, headDim] over the cached positions up to each query's own → [rows, queries, headDim].
    /// A decoder's query heads sharing a key/value head are stacked along the queries (queries = group ·
    /// <paramref name="steps"/>; the mask rows repeat).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="decoderKernels">
    /// True from decoder models (<c>DecoderSpec</c>), whose built-in formats use the decoding and tiled attention
    /// kernels; false from the multi-head attention layer. A format of one's own may ignore it.
    /// </param>
    Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels);

    /// <summary>
    /// <see cref="Attend"/> within the <paramref name="variant"/>'s window (each query sees the cached positions from its
    /// own back by the window), its scores soft-capped by the variant, and an additive <paramref name="bias"/> where given:
    /// what the paths outside the decoding kernels attend with (a layer with a position bias, windows and capped scores
    /// when the window kernels are off, the multi-head attention layer's bias), the cache read as its format stores it.
    /// The bias is [biasRows, slots] for the slots filled so far (<see cref="DecodingContext.LengthOf"/> + steps; its
    /// rows repeat over the scores' rows [rows · queries], as a mask's do in <see cref="Tensor.ScaleMaskSoftmax"/>), added
    /// to the soft-capped scaled scores.
    /// </summary>
    /// <param name="q">The queries, [rows, queries, headDim] (queries = group · steps).</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores.</param>
    /// <param name="variant">A sliding window or soft-capped scores (default: neither).</param>
    /// <param name="bias">An additive bias over the filled slots, or null.</param>
    Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias);

    /// <summary>
    /// Attention of q [heads, rows, headDim] over the cache's slots, each query row over its own range of them, as
    /// <see cref="Tensor.AttentionSpans"/> over the keys and values the cache holds (heads a multiple of the cache's rows:
    /// query head h reads cache row h / (heads / cache rows)): an image prefill step's attention, its ranges in
    /// <paramref name="starts"/> and <paramref name="ends"/> ([tables · rows], query head h reading table h / (heads /
    /// tables)). Only the variant's soft-cap is read (a window belongs in the ranges).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="starts">Each row's first slot.</param>
    /// <param name="ends">Each row's end (exclusive).</param>
    /// <param name="scale">The scale of the scores.</param>
    /// <param name="variant">Soft-capped scores (its window is not read).</param>
    /// <param name="mask">
    /// Builds the same ranges as an additive mask [tables · rows, capacity], for a format that may attend through the full
    /// scores where the device has no kernel of its own for the head size (<see cref="Tensor.AttentionFastest"/>); null
    /// where they must not be composed (soft-capped scores). It may return null.
    /// </param>
    Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask);
}

/// <summary>
/// A key/value cache format whose rows each have a scale: the cache then holds <see cref="KeyValueCache.KeyScales"/> and
/// <see cref="KeyValueCache.ValueScales"/>, [rows, capacity], which the format's <see cref="IKeyValueLayout.Write"/> fills
/// and its reads use.
/// </summary>
public interface IScaledLayout : IKeyValueLayout;

/// <summary>
/// A key/value cache format whose <see cref="IKeyValueLayout.Write"/> and <see cref="IKeyValueLayout.Attend"/> only queue
/// work on the device (no reads back to the host, no uploads), so a decoding step can be recorded once as a CUDA graph
/// and replayed. A format that is not runs every step as it is. The built-in formats are recordable.
/// </summary>
public interface IRecordableLayout : IKeyValueLayout, IRecordable;

/// <summary>
/// A key/value cache format for decoder layers with a sliding window or soft-capped scores: a sliding window's cache may
/// hold only its window (<see cref="DecodingContext.SlidingWindowSteps"/>), since the format writes and attends from the
/// cache's own position and mask (<see cref="DecodingContext.PositionOf"/>, <see cref="DecodingContext.MaskOf"/>), which
/// differ from the context's once the window's positions have moved to its front; and it attends with its own kernels
/// (<see cref="AttendVariant"/>). A format that is not keeps every cache at the context's capacity and attends through
/// basic operations over every cached slot. The built-in formats are.
/// </summary>
public interface ISlidingWindowLayout : IKeyValueLayout
{
    /// <summary>
    /// <see cref="IKeyValueLayout.Attend"/> for a decoder layer with a sliding window or soft-capped scores
    /// (<paramref name="variant"/>), through the format's own kernels, which start each query at its window and cap the
    /// scores; null when the format has none for this head size (the layer then attends through basic operations over
    /// every cached slot).
    /// </summary>
    Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant);
}

/// <summary>
/// A key/value cache format whose attention can write its output token-major: [sequences, steps, heads·headDim], the rows
/// an output projection reads, so no copy rearranges the heads after attention (the heads' results otherwise come as
/// <see cref="IKeyValueLayout.Attend"/> returns them, [rows, queries, headDim], and the caller merges them). Tested once,
/// when the cache is made (<see cref="KeyValueCache.MergedHeadsLayout"/>). The built-in formats are, on devices whose tiled
/// attention writes so (<see cref="Backend.MergesAttention"/>).
/// </summary>
public interface IMergedHeadsLayout : IKeyValueLayout
{
    /// <summary>
    /// <see cref="IKeyValueLayout.Attend"/> (with a <paramref name="variant"/>: <see cref="ISlidingWindowLayout.AttendVariant"/>)
    /// of q [sequences · <paramref name="kvHeads"/>, group · steps, headDim] written token-major: [sequences, steps,
    /// kvHeads · group · headDim], query head kv · group + g of step s at row s, columns (kv · group + g) · headDim, the
    /// same values bit for bit. Null when the format or device has no such pass here (the caller merges the heads itself).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="kvHeads">Key/value heads per sequence (the cache's rows per sequence).</param>
    /// <param name="variant">A sliding window or soft-capped scores (default: plain causal attention).</param>
    Tensor? AttendMerged(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, int kvHeads, AttentionVariant variant);
}

/// <summary>
/// A key/value cache format the fused projection kernel (norms, rotary positions, head layout) may write keys and values
/// straight into. The built-in float32 format is.
/// </summary>
public interface IFusedWriteLayout : IKeyValueLayout;

/// <summary>
/// A base for a key/value cache format of one's own (<see cref="IKeyValueLayout"/>): it implements <see cref="RowWidth"/>,
/// <see cref="Write"/> and <see cref="Attend"/>, attending over the cache as its format stores it (from basic operations
/// every backend has, or kernels of its own; the library never asks a format for a wider copy of what it holds).
/// <see cref="AttendComposed"/> with no window, cap or bias is <see cref="Attend"/>; with them, and
/// <see cref="AttendSpans"/>, a format attends where it overrides them and is refused naming itself otherwise. The
/// built-in formats (<see cref="KeyValueFormat"/>) use their own kernels. A format of one's own is passed as its layout;
/// what it can do beyond the base is the interface of that capability (<see cref="IScaledLayout"/> when its rows have
/// scales, <see cref="IRecordableLayout"/> when it only queues device work).
/// </summary>
/// <example>
/// <code> var layout = new MyLayout(); // its Name: "my-format" using var context = new
/// DecodingContext(device, batch: 1, capacity: 512, layout); var generator = new
/// TextGenerator(model, tokenizer, 512) { CacheLayout = layout };
/// </code>
/// </example>
public abstract class KeyValueLayout : IKeyValueLayout
{
    /// <summary>The format's name (the built-in: "float32").</summary>
    public abstract string Name { get; }

    /// <summary>One line for listings: the name unless the format says more.</summary>
    public virtual string Summary => Name;

    /// <inheritdoc />
    public abstract int RowWidth(int headDim);

    /// <summary>
    /// Writes keys and values [rows, steps, headDim] (float32) into <paramref name="cache"/> at the position held in the
    /// one-element device tensor <paramref name="position"/> (the positions already decoded).
    /// </summary>
    public abstract void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position);

    /// <summary>
    /// Attention of q [rows, queries, headDim] over the cached positions up to each query's own → [rows, queries, headDim],
    /// read as the format stores them (for example softmax(scale · q·Kᵀ + mask)·V from basic operations, with the
    /// context's causal mask <see cref="DecodingContext.MaskOf"/>, where its rows are what q multiplies). A decoder's query
    /// heads sharing a key/value head are stacked along the queries (queries = group · <paramref name="steps"/>; the mask
    /// rows repeat).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="decoderKernels">
    /// True from decoder models (<c>DecoderSpec</c>), whose built-in formats use the decoding and tiled attention
    /// kernels; false from the multi-head attention layer. A format of one's own may ignore it.
    /// </param>
    public abstract Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels);

    /// <summary>
    /// <see cref="IKeyValueLayout.AttendComposed"/>: with no window, cap or bias <see cref="Attend"/> (as the multi-head
    /// attention layer attends); otherwise refused, naming the format, unless it overrides this.
    /// </summary>
    /// <exception cref="NotSupportedException">A window, a soft-cap or a bias, and the format attends with none of them.</exception>
    public virtual Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias) =>
        variant.IsPlain && bias is null ? Attend(q, cache, context, steps, scale, decoderKernels: false)
            : throw new NotSupportedException($"The key/value cache format {Name} attends with no sliding window, soft-capped scores or position bias (it overrides AttendComposed for them).");

    /// <summary><see cref="IKeyValueLayout.AttendSpans"/>: refused, naming the format, unless it overrides this.</summary>
    /// <exception cref="NotSupportedException">The format attends over no ranges of slots.</exception>
    public virtual Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask) =>
        throw new NotSupportedException($"The key/value cache format {Name} attends over no ranges of slots (image prompts need it; it overrides AttendSpans for them).");

    /// <summary>
    /// Copies <paramref name="rows"/> [n, steps, width] (four-byte elements: floats, or values packed into them) into
    /// <paramref name="target"/> [n, capacity, width] at the position held in the one-element device tensor
    /// <paramref name="position"/>, on the device (recordable): what a format of one's own writes its rows with in
    /// <see cref="Write"/>. Per-row scales [n, steps] go into [n, capacity] reshaped with a width of 1.
    /// </summary>
    protected static void WriteRows(Tensor rows, Tensor target, Tensor position)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(position);
        if (rows.Rank != 3 || target.Rank != 3 || rows.Shape[0] != target.Shape[0] || rows.Shape[2] != target.Shape[2]
            || rows.Shape[1] > target.Shape[1] || rows.Device != target.Device)
        {
            throw new ArgumentException($"Rows [n, steps, width] go into a target [n, capacity, width] on the same device (got {Tensor.FormatShape(rows.Shape)} on {rows.Device}, {Tensor.FormatShape(target.Shape)} on {target.Device}).");
        }

        Tensor.WriteKeyValues(rows, target, position);
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// The contract of a key/value cache format that decodes rows of different lengths together (prompts of several lengths
/// padded on the left, <see cref="DecodingContext.RowStarts"/>): a layout implements it to take part in batched
/// generation of such rows (<see cref="KeyValueCache.RowStartsLayout"/> holds it); a layout that does not is replaced by
/// float32 for those batches. The rows' keys and values reach the cache through the layout's own
/// <see cref="IKeyValueLayout.Write"/>; this contract reads them back. The built-in float32 format implements it
/// (through <c>Backend.AttentionRows</c>).
/// </summary>
public interface IRowStartsLayout : IKeyValueLayout
{
    /// <summary>
    /// Attention of q [rows·kvHeads, group·steps, headDim] for rows of different lengths decoded together: query i of
    /// cache row h sees the cached positions from its row's start, <paramref name="starts"/>[(h / <paramref name="headsPerRow"/>)·steps + i % steps],
    /// to its own, <paramref name="position"/>[0] + i % steps (a row with none, padding, gets zeros). Null when the device
    /// has no such pass for this head size or variant.
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values (<see cref="IKeyValueLayout.Write"/>).</param>
    /// <param name="position">The one-element device tensor of the positions already decoded.</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="starts">Each new token's row start, [rows · steps] (<see cref="DecodingContext.TokenStarts"/>).</param>
    /// <param name="headsPerRow">Cache rows per sequence (the key/value heads).</param>
    /// <param name="variant">A sliding window or soft-capped scores.</param>
    Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant);
}

/// <summary>
/// The built-in key/value cache formats' layouts (<see cref="KeyValueFormat"/>): float32, float16, and the precision
/// gate's choice between them (<see cref="KeyValueFormat.Auto"/>, <see cref="Chosen"/>).
/// </summary>
public static class KeyValueLayouts
{
    // The built-ins, indexed by their format; then the gate's choice.
    private static readonly KeyValueLayout[] BuiltIn = [new Float32Layout(), new Float16Layout()];
    private static readonly KeyValueLayout AutoChoice = new AutoLayout();

    /// <summary>The variable <see cref="DefaultFormat"/> is read from: "IDRAK_KV_CACHE_TYPE" ("float16", "float32" or "auto").</summary>
    public const string FormatVariable = "IDRAK_KV_CACHE_TYPE";

    private static KeyValueFormat? s_defaultFormat;

    /// <summary>
    /// The built-in layouts, as an input edge walks them asking each its <see cref="KeyValueLayout.Name"/>: float32, float16
    /// and auto (the gate's choice).
    /// </summary>
    public static IReadOnlyList<KeyValueLayout> BuiltIns { get; } = [BuiltIn[0], BuiltIn[1], AutoChoice];

    /// <summary>The built-in layout <paramref name="name"/> names (float32, float16 or auto; case and spaces around ignored).</summary>
    /// <exception cref="NotSupportedException">No built-in layout has that name: the message names them.</exception>
    public static KeyValueLayout Of(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        foreach (var layout in BuiltIns)
        {
            if (layout.Name.Equals(name.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return layout;
            }
        }

        throw new NotSupportedException($"The key/value cache format '{name}' is not registered (the library's: {string.Join(", ", BuiltIns.Select(l => l.Name))}).");
    }

    /// <summary>
    /// The format a generator caches in when it is given none: what the app sets, else <see cref="FormatVariable"/>
    /// (IDRAK_KV_CACHE_TYPE: float16 or float32 forces that format, auto the gate's choice), else <see cref="KeyValueFormat.Auto"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">The variable names no built-in format.</exception>
    public static KeyValueFormat DefaultFormat
    {
        get
        {
            if (s_defaultFormat is { } set)
            {
                return set;
            }

            string? name = Environment.GetEnvironmentVariable(FormatVariable)?.Trim();
            if (string.IsNullOrEmpty(name))
            {
                return KeyValueFormat.Auto;
            }

            foreach (var layout in BuiltIns)
            {
                if (string.Equals(layout.Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    return FormatOf(layout);
                }
            }

            throw new InvalidOperationException($"{FormatVariable}={name}: not a key/value cache format (float16, float32 or auto).");
        }
        set => s_defaultFormat = value;
    }

    /// <summary>The built-in layout storing <paramref name="format"/> (<see cref="KeyValueFormat.Auto"/>: the gate's choice, made by <see cref="Chosen"/>).</summary>
    public static IKeyValueLayout For(KeyValueFormat format) => format switch
    {
        KeyValueFormat.Float32 or KeyValueFormat.Float16 => BuiltIn[(int)format],
        KeyValueFormat.Auto => AutoChoice,
        _ => throw new ArgumentException($"{format} is not a built-in format; pass the layout itself.", nameof(format)),
    };

    /// <summary>The built-in format <paramref name="layout"/> stores, or <see cref="KeyValueFormat.Custom"/> for a format of one's own.</summary>
    public static KeyValueFormat FormatOf(IKeyValueLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        if (ReferenceEquals(layout, AutoChoice))
        {
            return KeyValueFormat.Auto;
        }

        int index = Array.IndexOf(BuiltIn, layout);
        return index < 0 ? KeyValueFormat.Custom : (KeyValueFormat)index;
    }

    /// <summary>
    /// <paramref name="layout"/>, or for <see cref="KeyValueFormat.Auto"/> the precision gate's choice over
    /// <paramref name="layers"/>: float16 where there is at least one and every one caches half
    /// (<see cref="IAttentionCacheInfo.CachesHalf"/>: one float16 rounding of what its key and value projections make passes
    /// the gate of their weights' types, from the types' descriptions, and its device holds such a cache), else float32.
    /// </summary>
    public static IKeyValueLayout Chosen(IKeyValueLayout layout, IEnumerable<IAttentionCacheInfo> layers) => ChosenAt(layout, layers, 0);

    /// <summary>
    /// <see cref="Chosen"/> for caches of <paramref name="positions"/>
    /// positions for each key/value head (a context's capacity times its sequences; 0: not known): auto chooses float16
    /// only where every layer's device would also hold such a cache (<see cref="IAttentionCacheInfo.HalfCacheRefusal"/>:
    /// a storage its kernels bind, say), else float32; a float16 layout asked for is refused here, naming why, where one
    /// would not be held (rather than when a step first writes it).
    /// </summary>
    /// <exception cref="NotSupportedException">The float16 layout is asked for and a layer's device would not hold its cache.</exception>
    public static IKeyValueLayout ChosenAt(IKeyValueLayout layout, IEnumerable<IAttentionCacheInfo> layers, long positions)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(layers);
        if (!ReferenceEquals(layout, AutoChoice))
        {
            if (positions > 0 && ReferenceEquals(layout, BuiltIn[(int)KeyValueFormat.Float16]))
            {
                foreach (var layer in layers)
                {
                    if (layer.HalfCacheRefusal(positions) is { } reason)
                    {
                        throw new NotSupportedException($"A float16 key/value cache of {positions} positions: {reason}; cache float32 there (KeyValueFormat.Float32, "
                            + "IDRAK_KV_CACHE_TYPE=float32, or auto).");
                    }
                }
            }

            return layout;
        }

        bool any = false;
        foreach (var layer in layers)
        {
            if (!layer.CachesHalf || positions > 0 && layer.HalfCacheRefusal(positions) is not null)
            {
                return BuiltIn[(int)KeyValueFormat.Float32];
            }

            any = true;
        }

        return BuiltIn[(int)(any ? KeyValueFormat.Float16 : KeyValueFormat.Float32)];
    }

    /// <summary>
    /// Whether <paramref name="layout"/> holds caches of <paramref name="positions"/> positions for each key/value head of
    /// every layer: a format other than the built-in float16 does, float16 where no layer's device refuses such a cache
    /// (<see cref="IAttentionCacheInfo.HalfCacheRefusal"/>).
    /// </summary>
    public static bool Holds(IKeyValueLayout layout, IEnumerable<IAttentionCacheInfo> layers, long positions)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(layers);
        if (!ReferenceEquals(layout, BuiltIn[(int)KeyValueFormat.Float16]))
        {
            return true;
        }

        foreach (var layer in layers)
        {
            if (layer.HalfCacheRefusal(positions) is not null)
            {
                return false;
            }
        }

        return true;
    }

    // Whether the built-in formats' tiled pass over `cache` writes q's output token-major on q's device: q [rows, group ·
    // steps, dim] over the cache's rows, kvHeads of them per sequence.
    private static bool Merges(Tensor q, Operations.Operation operation, KeyValueCache cache, int kvHeads, AttentionVariant variant) =>
        kvHeads > 0 && q.Rank == 3 && q.Shape[0] % kvHeads == 0 && q.Shape[0] == cache.Keys.Shape[0]
        && q.Backend.MergesAttention(operation, cache.HeadDim, variant);

    // The gate's choice before it is made: a cache is never stored in it (Chosen replaces it first).
    private sealed class AutoLayout : KeyValueLayout
    {
        public override string Name => "auto";

        public override string Summary => "float16 where the weights' precision gate admits it, float32 otherwise";

        public override int RowWidth(int headDim) => throw Unchosen();

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position) => throw Unchosen();

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) => throw Unchosen();

        private static InvalidOperationException Unchosen() =>
            new("The auto key/value format is a choice between float16 and float32 (KeyValueLayouts.Chosen), made before a cache is.");
    }

    // 16-bit floats, two to a four-byte element: written (or the fused projection's writes) rounded once, and attended over
    // as stored by the device's own kernels (IHalfKeyValueBackend) on every path: the decoding and prompt lanes, and the
    // span kernels for the rest (image spans, a position bias, windows and caps outside the lanes, the multi-head attention
    // layer, every head size the device holds). No path makes a wider copy of the cache.
    private sealed class Float16Layout : KeyValueLayout, IRecordableLayout, ISlidingWindowLayout, IFusedWriteLayout
    {
        public override string Name => "float16";

        public override string Summary => "16-bit floats (each key and value rounded once)";

        public override int RowWidth(int headDim) => headDim % 2 == 0 ? headDim / 2
            : throw new NotSupportedException($"A float16 key/value cache holds two values to an element; head size {headDim} is odd.");

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position) => Tensor.WriteHalfKeyValues(keys, values, cache, position);

        // Decoder models through the lanes; the multi-head attention layer through the span kernels, causal from the position.
        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) =>
            decoderKernels ? Kernels(q, cache, context, steps, scale, default)
                : Tensor.AttentionComposedHalf(q, cache, context.PositionOf(cache), steps, scale, default, null);

        public override Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias) =>
            Tensor.AttentionComposedHalf(q, cache, context.PositionOf(cache), steps, scale, variant, bias);

        // The cache as stored: never the full scores (they would need its keys and values as float32).
        public override Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask) =>
            Tensor.AttentionSpansHalf(q, cache, starts, ends, scale, variant);

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            Kernels(q, cache, context, steps, scale, variant);

        private static Tensor Kernels(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant)
        {
            var position = context.PositionOf(cache);
            // A prompt tiled over the float16 cache where the device has such a pass for the head size and variant; else (and
            // decoding) the decoding pass, which takes any rows, windows, capped scores and every head size the device holds
            // a float16 cache of (the cache read as stored, never widened).
            if (steps >= 8 && cache.HeadDim <= q.Backend.Capabilities.TiledAttentionHeadDim && Tensor.AttentionTiledHalf(q, cache, position, steps, scale, variant) is { } tiled)
            {
                return tiled;
            }

            return Tensor.AttentionDecodeHalf(q, cache, position, steps, scale, variant);
        }
    }

    private sealed class Float32Layout : KeyValueLayout, IRowStartsLayout, IRecordableLayout, ISlidingWindowLayout, IFusedWriteLayout, IMergedHeadsLayout
    {
        public override string Name => "float32";

        public override string Summary => "32-bit floats (exact)";

        public override int RowWidth(int headDim) => headDim;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Tensor.WriteKeyValues(keys, cache.Keys, position);
            Tensor.WriteKeyValues(values, cache.Values, position);
        }

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            if (decoderKernels && Kernels(q, cache, context, steps, scale, default) is { } attended)
            {
                return attended;
            }

            // Every slot of the cache, the unwritten ones masked out.
            var weights = q.MatMul(cache.Keys, transposeB: true).ScaleMaskSoftmax(scale, context.MaskOf(cache));
            return weights.MatMul(cache.Values);
        }

        // From basic operations over the cache's own rows (read in place): softmax(cap(scale · q·Kᵀ) + bias + masks)·V.
        // Without a bias over every slot under device-side masks (so recordable); with one (never recorded: its rows follow
        // the host's position) over the filled slots only, the causal mask's columns of them only when the step has
        // several queries (one query sees every filled slot).
        public override Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias)
        {
            int? filled = bias is null ? null : context.LengthOf(cache) + steps;
            var keys = filled is { } f ? Filled(cache.Keys, f) : cache.Keys;
            var values = filled is { } g ? Filled(cache.Values, g) : cache.Values;
            int slots = keys.Shape[1];
            var raw = q.MatMul(keys, transposeB: true);
            if (variant.Softcap > 0f)
            {
                (raw, scale) = ((raw * (scale / variant.Softcap)).Tanh() * variant.Softcap, 1f);
            }

            Tensor? mask = filled is null || steps > 1 ? Filled(context.MaskOf(cache)!, slots) : null;
            if (bias is not null)
            {
                mask = mask is null ? bias : bias + mask;
            }

            if (variant.Window > 0)
            {
                // Key j is before query i's window when j <= position + i - window: the causal mask of a cache `window` slots
                // wider, read from slot `window` on, is 0 exactly there (-1e9 elsewhere), so -1e9 - it masks those keys.
                int window = variant.Window;
                var wider = Tensor.DecoderMask(context.PositionOf(cache), steps, cache.Capacity + window);
                var before = wider.Narrow(1, window, slots) * -1f + -1e9f;
                mask = mask is null ? before : mask + before;
            }

            return raw.ScaleMaskSoftmax(scale, mask).MatMul(values);
        }

        // As stored, in place: the span kernel, or the full scores where the device has no kernel of its own for the head size.
        public override Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask) =>
            cache.HeadDim > q.Backend.Capabilities.SpanAttentionHeadDim && mask?.Invoke() is { } full
                ? Tensor.AttentionFastest(q, cache.Keys, cache.Values, starts, ends, scale, everyKey: false, full)
                : Tensor.AttentionSpans(q, cache.Keys, cache.Values, starts, ends, scale, new AttentionVariant(0, variant.Softcap));

        // The first `slots` columns of the keys, values ([rows, capacity, headDim]) or a mask ([steps, capacity]): the tensor
        // itself when it has no more.
        private static Tensor Filled(Tensor rows, int slots) => rows.Shape[1] == slots ? rows : rows.Narrow(1, 0, slots);

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            Kernels(q, cache, context, steps, scale, variant);

        public Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow,
            AttentionVariant variant) =>
            Tensor.AttentionRows(q, cache.Keys, cache.Values, position, steps, scale, starts, headsPerRow, variant);

        // A prompt's tiled pass, its output token-major where the device writes so.
        public Tensor? AttendMerged(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, int kvHeads, AttentionVariant variant) =>
            steps >= 8 && cache.HeadDim <= q.Backend.Capabilities.TiledAttentionHeadDim && Merges(q, Operations.Ops.AttentionTiled, cache, kvHeads, variant)
                ? Tensor.AttentionTiled(q, cache.Keys, cache.Values, context.PositionOf(cache), steps, scale, variant with { Merged = kvHeads })
                : null;

        private static Tensor? Kernels(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant)
        {
            var capabilities = q.Backend.Capabilities;
            if (steps >= 8 && cache.HeadDim <= capabilities.TiledAttentionHeadDim)
            {
                return Tensor.AttentionTiled(q, cache.Keys, cache.Values, context.PositionOf(cache), steps, scale, variant);   // a prompt: tiled
            }

            return cache.HeadDim <= capabilities.DecodeAttentionHeadDim
                ? Tensor.AttentionDecode(q, cache, context.PositionOf(cache), steps, scale, variant)                        // only the filled positions
                : null;
        }
    }
}
