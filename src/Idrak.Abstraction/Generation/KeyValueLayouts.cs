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
/// straight into. The built-in float32 and float16 formats are, and the stored rows (int8, int8row, bfloat16): the kernel rounds
/// each key and value row once into the row type as <see cref="KeyValueLayouts.RoundRows"/> does, on a device whose kernel
/// writes that type (elsewhere the layout's own write takes the rows).
/// </summary>
public interface IFusedWriteLayout : IKeyValueLayout;

/// <summary>
/// A key/value cache format whose cache holds rows of an element type (<see cref="IElementType.ForRow"/>): the cache's
/// <see cref="KeyValueCache.Keys"/> and <see cref="KeyValueCache.Values"/> are tensors of that type, [rows, capacity,
/// headDim] values, each key and value rounded once into it as it is written, and every attention reads the rows as the
/// type stores them (the device's kernels widen a value only where a product takes it). A device holds such a cache where
/// its <see cref="Backend.StoredKeyValueRefusal"/> says so; the cache is refused, naming why, where it does not.
/// </summary>
public interface IStoredKeyValueLayout : IKeyValueLayout
{
    /// <summary>
    /// The type of a cached row of <paramref name="headDim"/> values on <paramref name="device"/>, or null where the format
    /// keeps its own words there (float16 on a device with float16 kernels of its own, <see cref="IHalfKeyValueBackend"/>).
    /// </summary>
    IElementType? StoredRow(int headDim, Device device);
}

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
/// gate's choice between them (<see cref="KeyValueFormat.Auto"/>, <see cref="Chosen"/>); and the built-in stored rows,
/// int8 rows with a scale per <see cref="Int8Group"/> values (int8), bfloat16, and int8 rows with one float32 scale a row
/// (int8row) (<see cref="Stored"/>: any element type's rows), each key and value rounded once into the type as it is written.
/// </summary>
public static class KeyValueLayouts
{
    // The built-ins, indexed by their format; then the gate's choice.
    private static readonly KeyValueLayout[] BuiltIn = [new Float32Layout(), new Float16Layout()];
    private static readonly KeyValueLayout AutoChoice = new AutoLayout();

    /// <summary>
    /// The values the built-in int8 layout's rows give each scale (where the head size is a multiple of it; else the largest
    /// power of two that divides the head size: a row is a whole number of groups).
    /// </summary>
    public const int Int8Group = 32;

    // The built-in int8 layout's scales' type.
    private static readonly NumberType Int8Scale = NumberType.Floating(8, 23);

    // The built-in stored rows: int8 rows of a scale per Int8Group values (GroupScale of I8), bfloat16, and int8 rows of
    // one float32 scale a row (int8row: I8's ForRow, RowScale).
    private static readonly KeyValueLayout[] StoredBuiltIn =
        [new StoredLayout(Types.I8.Type, "int8", Int8Group, Int8Scale), new StoredLayout(Types.BF16.Type), new StoredLayout(Types.I8.Type, "int8row")];

    // The float32 layout, whose paths the stored layouts attend by (the device's kernels read the typed cache).
    private static Float32Layout Plain => (Float32Layout)BuiltIn[(int)KeyValueFormat.Float32];

    // Rows of float16 values: the float16 layout's cache where a device has no float16 kernels for the head size.
    private static readonly StoredLayout StoredF16 = new(Types.F16.Type);

    /// <summary>The variable <see cref="DefaultFormat"/> and <see cref="DefaultLayout"/> are read from: "IDRAK_KV_CACHE_TYPE" ("float16", "float32", "int8", "bfloat16", "int8row" or "auto").</summary>
    public const string FormatVariable = "IDRAK_KV_CACHE_TYPE";

    private static KeyValueFormat? s_defaultFormat;

    /// <summary>
    /// The built-in layouts, as an input edge walks them asking each its <see cref="KeyValueLayout.Name"/>: float32, float16,
    /// the stored rows of int8 (a scale per <see cref="Int8Group"/> values), of bfloat16 and of int8row (a float32 scale a
    /// row), and auto (the gate's choice).
    /// </summary>
    public static IReadOnlyList<KeyValueLayout> BuiltIns { get; } = [BuiltIn[0], BuiltIn[1], StoredBuiltIn[0], StoredBuiltIn[1], StoredBuiltIn[2], AutoChoice];

    /// <summary>
    /// The layout caching keys and values as rows of <paramref name="element"/>, each key and value rounded once into the
    /// type as it is written and read as stored by every attention: the built-in one of that type's description (int8's:
    /// the int8 layout, a scale per <see cref="Int8Group"/> values), else one of its rows (<see cref="IElementType.ForRow"/>
    /// of the head size: an int8 row holds its float32 scale).
    /// </summary>
    public static KeyValueLayout Stored(IElementType element)
    {
        ArgumentNullException.ThrowIfNull(element);
        foreach (var layout in StoredBuiltIn)
        {
            if (((StoredLayout)layout).Element.Description == element.Description)
            {
                return layout;
            }
        }

        return new StoredLayout(element);
    }

    // A float16 row (a value to two bytes) written by the runtime's conversion, the nearest float16 with a tie to the even
    // one, as the type's own writer gives (the same bytes, a value at a time where the writer walks its description), in the
    // CPU's vector lanes (CpuBackend.HalvesOf: the same operations lane by lane); false for any other type, and for values
    // holding a NaN (whose payload the type's writer gives, over every byte of the row).
    private static bool HalvesWritten(IElementType row, ReadOnlySpan<float> values, Span<byte> stored)
    {
        if (!IsHalvesRow(row) || stored.Length < 2 * values.Length)
        {
            return false;
        }

        var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(stored[..(2 * values.Length)]);
        if (!Devices.Cpu.CpuBackend.HalvesOf(values, halves))
        {
            return false;
        }

        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < halves.Length; i++)
            {
                halves[i] = System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(halves[i]);
            }
        }

        return true;
    }

    // Whether RoundRows writes `row`'s rows as float16 halves, a value to two bytes (HalvesWritten): a kernel that writes
    // many rows asks once (CpuBackend.HalvesOf a row, RoundRows only for a row holding a NaN: the same bytes).
    internal static bool IsHalvesRow(IElementType row)
    {
        var d = row.Description;
        return row.Native == NativeKind.Float16 && d.Values == 1 && d.Bytes == 2;
    }

    /// <summary>
    /// Rounds float32 keys or values into <paramref name="row"/>'s stored rows, whole units of it, as every device's cache
    /// write does (each row once, the same bytes on every device): an int8 layout's row, int8 codes with a scale over each
    /// group of the row's values (a group the row, a float32 scale: int8row's, I8's <see cref="IElementType.ForRow"/>; a
    /// group of <see cref="Int8Group"/>: the int8 layout's, <see cref="Types.GroupScale"/> of I8, float32 scales or a
    /// layout's float16 ones), by the group's largest magnitude, its scale that over the largest code (127) rounded to the
    /// scale's type, the nearest with a tie to the even one, and each code the nearest to the value over the scale as
    /// stored, a tie to the even code, within the largest (a group of zeros: scale and codes 0); any other type by its own
    /// writer (as
    /// <see cref="IElementType.Write(ReadOnlySpan{float}, Span{byte})"/>: a per-element type to its nearest number, a tie to
    /// the even code; a stored block type such as q8_0 as its type writes it, even where its description reads as an int8
    /// row with a scale). The type's own writer of a scaled block searches its scale by squared error, which a cache written
    /// every step does not pay for.
    /// </summary>
    /// <exception cref="ArgumentException">The values are not whole units, or the bytes too few.</exception>
    public static void RoundRows(IElementType row, ReadOnlySpan<float> values, Span<byte> stored)
    {
        ArgumentNullException.ThrowIfNull(row);
        var d = row.Description;
        if (ScaledRow(row) is not var (scaleOffset, codeOffset, codeBytes, group, half))
        {
            if (!HalvesWritten(row, values, stored))
            {
                row.Write(values, stored);
            }

            return;
        }

        int n = d.Values;
        if (values.Length % n != 0 || stored.Length < values.Length / n * d.Bytes)
        {
            throw new ArgumentException($"{values.Length} values are not whole rows of {n} for {stored.Length} bytes of {row.Name}.", nameof(values));
        }

        int largest = (1 << (8 * codeBytes - 1)) - 1, scaleBytes = half ? 2 : 4;
        for (int r = 0; r < values.Length / n; r++)
        {
            var block = stored.Slice(r * d.Bytes, d.Bytes);
            for (int g = 0; g < n / group; g++)
            {
                var x = values.Slice(r * n + g * group, group);
                float extreme = 0f;
                foreach (float v in x)
                {
                    extreme = MathF.Max(extreme, MathF.Abs(v));
                }

                float scale = extreme / largest;
                var at = block[(scaleOffset + g * scaleBytes)..];
                if (half)
                {
                    var rounded = (Half)scale;
                    System.Buffers.Binary.BinaryPrimitives.WriteHalfLittleEndian(at, rounded);
                    scale = (float)rounded;
                }
                else
                {
                    System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(at, scale);
                }

                for (int i = 0; i < group; i++)
                {
                    int code = scale == 0f ? 0 : (int)Math.Clamp(MathF.Round(x[i] / scale, MidpointRounding.ToEven), -largest, largest);
                    var codeAt = block.Slice(codeOffset + (g * group + i) * codeBytes, codeBytes);
                    for (int b = 0; b < codeBytes; b++)
                    {
                        codeAt[b] = (byte)(code >> (8 * b));
                    }
                }
            }
        }
    }

    // The int8 layouts' own rows, as ScaledRow reads their descriptions: int8 codes after a scale per group of the row's
    // values (Types.GroupScale of I8: the int8 layout's, its float32 scales, or a layout of its float16 ones) or one float32
    // scale over the row (Types.RowScale of I8, I8's ForRow: int8row's); null for any other type, whose rows its own writer
    // writes (a stored type such as q8_0 keeps its type's bytes even where its description reads as such a row).
    internal static (int Scale, int Codes, int CodeBytes, int Group, bool Half)? ScaledRow(IElementType row) =>
        row is Types.GroupScale { Element: var grouped } && grouped.Description == Types.I8.Type.Description
            || row is Types.RowScale { Element: var whole } && whole.Description == Types.I8.Type.Description
            ? ScaledRow(row.Description) : null;

    // A row of signed integer codes of whole bytes in one plane after its scales, one float32 or float16 scale over each
    // group of the row's values (no minimum, sum, offset or code group): the first scale's byte, the first code's byte, a
    // code's bytes, the values a scale covers and whether the scales are float16; null for another description.
    private static (int Scale, int Codes, int CodeBytes, int Group, bool Half)? ScaledRow(TypeDescription d) =>
        d is { Scales: [{ Type: { Kind: NumberKind.Float, Signed: true, Subnormals: true, Specials: FloatSpecials.Ieee } scaleType, Pieces: null, Bias: 0 } scale],
                Mins: null or [], Sums: null or [], Code: { Kind: NumberKind.Integer, Signed: true, Bits: var bits }, CodeOffset: 0, Group: 1,
                Planes: [{ Group: 1, Stride: 0, Stream: false, Places: null, Radix: 0 } plane] }
            && scaleType is { Bits: 32, Exponent: 8, Mantissa: 23, ExponentBias: 127 } or { Bits: 16, Exponent: 5, Mantissa: 10, ExponentBias: 15 }
            && scale.Values > 0 && d.Values % scale.Values == 0 && bits % 8 == 0 && plane.Bits == bits
            && scale.Offset + d.Values / scale.Values * (scaleType.Bits / 8) <= plane.Offset && plane.Offset + d.Values * (bits / 8) <= d.Bytes
            ? (scale.Offset, plane.Offset, bits / 8, scale.Values, scaleType.Bits == 16) : null;

    /// <summary>The name a report gives <paramref name="layout"/>: its <see cref="KeyValueLayout.Name"/>, or "custom" for a layout of another base.</summary>
    public static string NameOf(IKeyValueLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        return layout is KeyValueLayout named ? named.Name : "custom";
    }

    /// <summary>
    /// The layout a generator caches with when it is given none: the format the app set (<see cref="DefaultFormat"/>), else
    /// the built-in layout <see cref="FormatVariable"/> names (float32, float16, int8, bfloat16 or auto), else auto.
    /// </summary>
    /// <exception cref="InvalidOperationException">The variable names no built-in layout.</exception>
    public static IKeyValueLayout DefaultLayout
    {
        get
        {
            if (s_defaultFormat is { } set)
            {
                return For(set);
            }

            string? name = Environment.GetEnvironmentVariable(FormatVariable)?.Trim();
            if (string.IsNullOrEmpty(name))
            {
                return AutoChoice;
            }

            foreach (var layout in BuiltIns)
            {
                if (string.Equals(layout.Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    return layout;
                }
            }

            throw new InvalidOperationException($"{FormatVariable}={name}: not a key/value cache format ({string.Join(", ", BuiltIns.Select(l => l.Name))}).");
        }
    }

    /// <summary>The built-in layout <paramref name="name"/> names (float32, float16, int8, bfloat16 or auto; case and spaces around ignored).</summary>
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
    /// (IDRAK_KV_CACHE_TYPE: float16 or float32 forces that format, auto the gate's choice; a stored built-in, int8 or
    /// bfloat16, is <see cref="KeyValueFormat.Custom"/>, its layout <see cref="DefaultLayout"/>), else <see cref="KeyValueFormat.Auto"/>.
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

            throw new InvalidOperationException($"{FormatVariable}={name}: not a key/value cache format ({string.Join(", ", BuiltIns.Select(l => l.Name))}).");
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
            if (layout is StoredLayout stored)
            {
                foreach (var layer in layers)
                {
                    if ((stored.RowRefusal(layer.HeadDim) ?? layer.StoredCacheRefusal(stored, positions)) is { } reason)
                    {
                        throw new NotSupportedException($"A key/value cache of {stored.Name}{(positions > 0 ? $" of {positions} positions" : "")}: {reason}; cache float32 there "
                            + "(KeyValueFormat.Float32, IDRAK_KV_CACHE_TYPE=float32, or auto).");
                    }
                }

                return layout;
            }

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
    /// every layer: float16 and a stored format's rows where no layer's device refuses such a cache
    /// (<see cref="IAttentionCacheInfo.HalfCacheRefusal"/>, <see cref="IAttentionCacheInfo.StoredCacheRefusal"/>), any other
    /// format always.
    /// </summary>
    public static bool Holds(IKeyValueLayout layout, IEnumerable<IAttentionCacheInfo> layers, long positions)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentNullException.ThrowIfNull(layers);
        if (layout is StoredLayout stored)
        {
            foreach (var layer in layers)
            {
                if ((stored.RowRefusal(layer.HeadDim) ?? layer.StoredCacheRefusal(stored, positions)) is not null)
                {
                    return false;
                }
            }

            return true;
        }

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
    // A device without float16 kernels of its own (IHalfKeyValueBackend) holds the cache as stored rows of float16 values
    // (IStoredKeyValueLayout), written and attended over as the stored layouts are, by the kernels that read a cache as its
    // type stores it: the same values, a value to two bytes.
    private sealed class Float16Layout : KeyValueLayout, IRecordableLayout, ISlidingWindowLayout, IFusedWriteLayout, IStoredKeyValueLayout, IMergedHeadsLayout
    {
        public override string Name => "float16";

        public override string Summary => "16-bit floats (each key and value rounded once)";

        public override int RowWidth(int headDim) => headDim % 2 == 0 ? headDim / 2
            : throw new NotSupportedException($"A float16 key/value cache holds two values to an element; head size {headDim} is odd.");

        // Rows of float16 values where the device has no float16 kernels for the head size.
        public IElementType? StoredRow(int headDim, Device device) => device.Backend.SupportsHalfKeyValues(headDim) ? null : Types.F16.Type.ForRow(headDim);

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            if (cache.Keys.Storage.Typed)
            {
                StoredF16.Write(keys, values, cache, position);
                return;
            }

            Tensor.WriteHalfKeyValues(keys, values, cache, position);
        }

        // Decoder models through the lanes; the multi-head attention layer through the span kernels, causal from the position.
        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) =>
            cache.Keys.Storage.Typed ? StoredF16.Attend(q, cache, context, steps, scale, decoderKernels)
            : decoderKernels ? Kernels(q, cache, context, steps, scale, default)
                : Tensor.AttentionComposedHalf(q, cache, context.PositionOf(cache), steps, scale, default, null);

        public override Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias) =>
            cache.Keys.Storage.Typed ? StoredF16.AttendComposed(q, cache, context, steps, scale, variant, bias)
                : Tensor.AttentionComposedHalf(q, cache, context.PositionOf(cache), steps, scale, variant, bias);

        // The cache as stored: never the full scores (they would need its keys and values as float32).
        public override Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask) =>
            cache.Keys.Storage.Typed ? StoredF16.AttendSpans(q, cache, starts, ends, scale, variant, null)
                : Tensor.AttentionSpansHalf(q, cache, starts, ends, scale, variant);

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            cache.Keys.Storage.Typed ? StoredF16.AttendVariant(q, cache, context, steps, scale, variant) : Kernels(q, cache, context, steps, scale, variant);

        // Token-major output where the cache is rows of float16 values attended over by the float32 layout's paths (StoredF16:
        // the float32 layout's tiled pass, the same values written where the output projection reads them, so no copy
        // rearranges the heads after); a device's own float16 kernels write head-major (null: the caller merges the heads).
        public Tensor? AttendMerged(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, int kvHeads, AttentionVariant variant) =>
            cache.Keys.Storage.Typed ? StoredF16.AttendMerged(q, cache, context, steps, scale, kvHeads, variant) : null;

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

    // Rows of an element type, the cache's keys and values tensors of that type: written through the device's write, which
    // rounds each new row once into the type, and attended over by the float32 layout's paths, whose kernels read the typed
    // cache as stored (a row range at a time, each value widened only where a product takes it). A row is the type's
    // ForRow of the head size (int8's holds its float32 scale), or with `group` (the layout's own: the int8 layout's
    // Int8Group) the type's codes after a scale of `scale` per group of the row (GroupScale: the group the largest power of
    // two up to `group` that divides the head size). `name` the layout's, where not the type's. The fused projection writes
    // the rows itself where the device's kernel rounds them into the type (IFusedWriteLayout, as RoundRows: the same bytes
    // as the write); rows of different lengths decode in float32 (no IRowStartsLayout).
    private sealed class StoredLayout(IElementType element, string? name = null, int group = 0, NumberType? scale = null) : KeyValueLayout, IStoredKeyValueLayout,
        IRecordableLayout, ISlidingWindowLayout, IMergedHeadsLayout, IFusedWriteLayout
    {
        public IElementType Element => element;

        public override string Name => name ?? element.Name;

        public override string Summary => group > 0
            ? $"rows of {element.Name} codes, a {(scale!.Bits == 16 ? "float16" : "float32")} scale per {group} values (each key and value rounded once as it is written)"
            : $"rows of {element.Name} (each key and value rounded once as it is written)";

        // A row of `headDim` values on `device`: the layout's own; with groups, on a device whose kernels read no rows of a
        // scale a group yet but read one of a scale a row (the type's ForRow: int8row's), that one, said once a layout
        // (Telemetry.DeviceFailed: its device, the layout's name, why) so a cache never takes another form in silence.
        public IElementType? StoredRow(int headDim, Device device)
        {
            ArgumentNullException.ThrowIfNull(device);
            var row = RowOf(headDim);
            if (group <= 0 || device.Backend.StoredKeyValueRefusal(row, headDim, 0) is not { } why
                || element.ForRow(headDim) is not { } whole || device.Backend.StoredKeyValueRefusal(whole, headDim, 0) is not null)
            {
                return row;
            }

            if (Interlocked.Exchange(ref _keptWhole, 1) == 0)
            {
                Diagnostics.Telemetry.DeviceFailed(new Diagnostics.DeviceFailed(device.Backend.Kind, Name,
                    $"the {Name} cache keeps one float32 scale a row ({whole.Name}) on {device}: {why}", RetriedOnHost: false,
                    Hint: $"its kernels read no rows of a scale per {group} values yet; int8row names this form everywhere"));
            }

            return whole;
        }

        // Whether a device's rows of one scale a row were said (StoredRow).
        private int _keptWhole;

        // The type of a row of `headDim` values.
        private IElementType RowOf(int headDim)
        {
            if (group <= 0)
            {
                return element.ForRow(headDim);
            }

            int g = group;
            while (g > 1 && headDim % g != 0)
            {
                g /= 2;                                                     // (a whole number of groups a row)
            }

            return Types.GroupScale.Of(element, headDim, g, scale!);
        }

        // Four-byte words a row takes: its stored bytes, which must be whole words (the cache's slots move as words, and a
        // device reads a row from a word's start).
        public override int RowWidth(int headDim) => RowRefusal(headDim) is { } why ? throw new NotSupportedException($"A key/value cache of {why}.")
            : checked((int)(RowOf(headDim).ByteCount(headDim) / sizeof(float)));

        // Why a row of `headDim` values is not whole words, or null.
        internal string? RowRefusal(int headDim)
        {
            long bytes = RowOf(headDim).ByteCount(headDim);
            return bytes % sizeof(float) == 0 ? null : $"{Name} holds whole four-byte words a row; a row of {headDim} values takes {bytes} bytes";
        }

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position) => WriteRows(keys, values, cache, position);

        // The keys and values [rows, steps, headDim] (float32) rounded once into the cache's type at the device-side
        // position: by the device's own kernels where it has them, else by its write of a typed cache.
        internal static void WriteRows(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            if (Own(cache))
            {
                Tensor.WriteStoredKeyValues(keys, values, cache, position);
                return;
            }

            Tensor.WriteKeyValues(keys, cache.Keys, position);
            Tensor.WriteKeyValues(values, cache.Values, position);
        }

        // Whether the cache's device attends over it with kernels of its own (IStoredKeyValueBackend: every path through its
        // span kernel); else through the float32 layout's paths, whose kernels read the typed cache through its type.
        internal static bool Own(KeyValueCache cache) => cache.Keys.Backend.StoredKeyValues is not null;

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) =>
            Own(cache) ? OwnKernels(q, cache, context, steps, scale, default, decoderKernels) : Plain.Attend(q, cache, context, steps, scale, decoderKernels);

        // A decoder's decoding step (fewer than 8 new positions) through the device's decoding lane where it has one for
        // the rows and head size; a prompt (8 positions or more) through its tiled prompt path where it has one; the
        // multi-head attention layer and the rest through its span kernel.
        private static Tensor OwnKernels(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, bool decoderKernels)
        {
            var position = context.PositionOf(cache);
            return decoderKernels && steps < 8 && Tensor.AttentionDecodeStored(q, cache, position, steps, scale, variant) is { } decoded ? decoded
                : steps >= 8 && Tensor.AttentionTiledStored(q, cache, position, steps, scale, variant) is { } tiled ? tiled
                : Tensor.AttentionComposedStored(q, cache, position, steps, scale, variant, null);
        }

        public override Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant, Tensor? bias) =>
            Own(cache) ? Tensor.AttentionComposedStored(q, cache, context.PositionOf(cache), steps, scale, variant, bias)
                : Plain.AttendComposed(q, cache, context, steps, scale, variant, bias);

        // The span kernel over the cache as stored, never the full scores.
        public override Tensor AttendSpans(Tensor q, KeyValueCache cache, Tensor starts, Tensor ends, float scale, AttentionVariant variant, Func<Tensor?>? mask) =>
            Own(cache) ? Tensor.AttentionSpansStored(q, cache, starts, ends, scale, variant) : Plain.AttendSpans(q, cache, starts, ends, scale, variant, null);

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            Own(cache) ? OwnKernels(q, cache, context, steps, scale, variant, decoderKernels: true) : Plain.AttendVariant(q, cache, context, steps, scale, variant);

        // Token-major output only through the float32 layout's tiled pass (a device's own span kernel writes head-major).
        public Tensor? AttendMerged(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, int kvHeads, AttentionVariant variant) =>
            Own(cache) ? null : Plain.AttendMerged(q, cache, context, steps, scale, kvHeads, variant);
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
