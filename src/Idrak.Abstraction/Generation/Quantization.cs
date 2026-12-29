// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// What a packed format packs (<see cref="IPackedFormat"/>): float weights [rows, columns] (host values, row-major) and the
/// device the packed weights are made on.
/// </summary>
/// <param name="values">The float weights, <paramref name="rows"/> × <paramref name="columns"/> values.</param>
/// <param name="rows">Input features (rows of the weight matrix).</param>
/// <param name="columns">Output features (columns).</param>
/// <param name="device">Where the packed weights are created.</param>
public readonly ref struct PackRequest(ReadOnlySpan<float> values, int rows, int columns, Device device)
{
    /// <summary>The float weights, <see cref="Rows"/> × <see cref="Columns"/> values.</summary>
    public ReadOnlySpan<float> Values { get; } = values;

    /// <summary>Input features (rows of the weight matrix).</summary>
    public int Rows { get; } = rows;

    /// <summary>Output features (columns).</summary>
    public int Columns { get; } = columns;

    /// <summary>Where the packed weights are created.</summary>
    public Device Device { get; } = device;
}

/// <summary>
/// A packed weight format, registered by its <see cref="IKind.Name"/> in <see cref="PackedWeightFormats"/> ("int8", "int4",
/// "bfloat16", or one of your own): how float weights are packed (<see cref="IKind{TRequest, T}.Create"/>), so options and
/// tools choose the format by name (<c>DecoderBuildOptions.PackedFormatName</c>).
/// </summary>
public interface IPackedFormat : IKind<PackRequest, IPackedWeight>
{
    /// <summary>
    /// Packs weights [<paramref name="rows"/>, <paramref name="columns"/>] that <paramref name="read"/> gives a block of
    /// columns at a time, in any order and size: the weights <see cref="IKind{TRequest, T}.Create"/> makes of the whole matrix,
    /// bit for bit, which is then never held as float32 (a layer read from a checkpoint). Null (the default) from a format
    /// that needs the matrix whole: <see cref="IKind{TRequest, T}.Create"/> is called with it.
    /// </summary>
    /// <param name="rows">Input features.</param>
    /// <param name="columns">Output features.</param>
    /// <param name="device">Where the packed weights are created.</param>
    /// <param name="read">Reads a block of columns, each one's rows after another.</param>
    IPackedWeight? CreateByColumns(int rows, int columns, Device device, ColumnBlockReader read) => null;
}

/// <summary>
/// A packed format that also packs a matrix read a block of rows at a time, so a load holds no float32 copy of it: what
/// every element type's format does (<see cref="PackedWeightFormats.For(ElementType)"/>). A format that does not is given
/// the whole matrix's values (<see cref="IKind{TRequest, T}.Create"/>).
/// </summary>
public interface IStreamedFormat : IPackedFormat
{
    /// <summary>
    /// The weights [<paramref name="rows"/>, <paramref name="columns"/>] of the matrix <paramref name="read"/> reads, or of its
    /// transpose, [columns, rows], when <paramref name="transposed"/> (an embedding table as a tied head's weights). Null
    /// when <paramref name="read"/> cannot read the first block.
    /// </summary>
    /// <param name="rows">The rows of the matrix read.</param>
    /// <param name="columns">Its columns.</param>
    /// <param name="device">Where the weights are made.</param>
    /// <param name="read">Reads rows [first, first + count) row-major into the span (first, count, destination); false when it cannot, for the first block only.</param>
    /// <param name="transposed">Make the weights of the transpose.</param>
    IPackedWeight? FromRows(int rows, int columns, Device device, Func<int, int, Span<float>, bool> read, bool transposed = false);

    /// <summary><see cref="FromRows"/> of a matrix whose values are held, row-major.</summary>
    IPackedWeight FromValues(float[] values, int rows, int columns, Device device, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(values);
        return FromRows(rows, columns, device, (first, count, destination) =>
        {
            values.AsSpan(first * columns, count * columns).CopyTo(destination);
            return true;
        }, transposed) ?? throw new InvalidOperationException($"The packed format '{Name}' made no weights of [{rows}, {columns}] values.");
    }
}

/// <summary>
/// Weights of a <c>Linear</c> layer held in a packed format: the built-in <see cref="Int8Weight"/>,
/// <see cref="Int4Weight"/> and <see cref="BFloat16Weight"/>, or a format defined outside Idrak (NF4, FP8, …). The layer
/// and the fused products go through this contract instead of checking which format a layer holds: each format says how
/// it multiplies, expands and moves. What a format can do beyond it is an interface of its own, tested once when the
/// layer takes the weights: <see cref="IRecordable"/> when its <see cref="MatMul"/> only issues device work (a decoding
/// step recorded as a device graph records it), <see cref="IKernelPackedWeight"/> for the built-in formats the device
/// kernels read directly. <see cref="PackedWeight"/> is a base that expands the weights for each product.
/// </summary>
public interface IPackedWeight : IDisposable
{
    /// <summary>The format's name, as registered in <see cref="PackedWeightFormats"/> ("int8", "int4", "bfloat16" for the built-in ones).</summary>
    string Name { get; }

    /// <summary>Input features (rows of the [rows, columns] weight).</summary>
    int Rows { get; }

    /// <summary>Output features (columns).</summary>
    int Columns { get; }

    /// <summary>Device memory used, in bytes.</summary>
    long Bytes { get; }

    /// <summary>The device the weights are on.</summary>
    Device Device { get; }

    /// <summary>The format in messages: "int8", "4-bit", "bfloat16".</summary>
    string Description { get; }

    /// <summary>The format's short name, as summaries show it.</summary>
    string ShortName { get; }

    /// <summary>How to get float weights back, as messages name it ("ToFloat32()").</summary>
    string FloatMethod { get; }

    /// <summary>The float weights, [rows, columns], on the same device, as a new tensor the caller disposes.</summary>
    Tensor Dequantize();

    /// <summary>Writes the float weights [rows, columns] into <paramref name="destination"/> (on the same device).</summary>
    void DequantizeInto(Storage destination);

    /// <summary>
    /// Writes the float weights of columns [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>)
    /// alone, [rows, <paramref name="count"/>], into <paramref name="destination"/> (on the same device): the values
    /// <see cref="DequantizeInto"/> gives them, without expanding the others. False, having written nothing, when the format
    /// expands the whole matrix only (the default).
    /// </summary>
    /// <param name="first">The first column.</param>
    /// <param name="count">The columns.</param>
    /// <param name="destination">At least rows · <paramref name="count"/> values.</param>
    bool ExpandColumns(int first, int count, Storage destination) => false;

    /// <summary>
    /// Writes the float weights of rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) alone,
    /// [<paramref name="count"/>, columns], into <paramref name="destination"/> (on the same device): the values
    /// <see cref="DequantizeInto"/> gives them, without expanding the others. The input's gradient through a large weight is
    /// computed from these a piece at a time (<see cref="PackedProducts.MatMulTransposed"/>), each of its sums whole. False,
    /// having written nothing, when the format has no such part (the default: its columns are used, else the whole matrix).
    /// </summary>
    /// <param name="first">The first row (an input feature).</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">At least <paramref name="count"/> · columns values.</param>
    bool ExpandRows(int first, int count, Storage destination) => false;

    /// <summary>
    /// Writes those columns' float weights to the host, each column's rows after another ([<paramref name="count"/>, rows]):
    /// what reads a large weight a piece at a time (an adapter's norms, a saved file). The default reads what
    /// <see cref="ExpandColumns"/> gives; false, having written nothing, when that is false.
    /// </summary>
    /// <param name="first">The first column.</param>
    /// <param name="count">The columns.</param>
    /// <param name="destination">Exactly their values.</param>
    bool ReadColumns(int first, int count, Span<float> destination) => PackedColumns.Read(this, first, count, destination);

    /// <summary>
    /// The tensors holding the weights (packed words, scales): the layer lists them as its <see cref="Module.Buffers"/>, so
    /// <c>Idrak.ModuleFiles.Save</c> writes them exactly as they are (and <c>Idrak.ModuleFiles.Load</c> reads them
    /// back into a model holding the same format), and offloading treats them as frozen weights.
    /// </summary>
    IEnumerable<Tensor> Buffers();

    /// <summary>
    /// Moves the weights to <paramref name="device"/> (what a layer holding them calls from its own <c>MoveTo</c>): each
    /// tensor held is replaced by <c>move(tensor, device)</c>, which returns it on the device and releases the old one.
    /// </summary>
    /// <param name="device">The destination.</param>
    /// <param name="move">Moves one tensor: returns it on the device and releases the old one.</param>
    void MoveWeights(Device device, Func<Tensor, Device, Tensor> move);

    /// <summary>
    /// input [..., <see cref="Rows"/>] · W → [..., <see cref="Columns"/>], gradients flowing to the input (the weights are
    /// frozen). A format that only issues device work here implements <see cref="IRecordable"/>, so a decoding step
    /// recorded as a device graph records the product; one that does not runs such steps without a graph.
    /// </summary>
    /// <param name="input">[..., <see cref="Rows"/>] on the weights' device.</param>
    Tensor MatMul(Tensor input);
}

/// <summary>
/// Packed weights in a built-in <see cref="PackedFormat"/>, which the device kernels read directly: the fused projections,
/// gate/up pairs, low-rank (LoRA) products and the activation read by the down projection take them. Their products only
/// issue device work (<see cref="IRecordable"/>). A format defined outside Idrak is not one: every layer holding it runs
/// its <see cref="IPackedWeight.MatMul"/>.
/// </summary>
public interface IKernelPackedWeight : IPackedWeight, IRecordable
{
    /// <summary>The built-in format the device kernels read.</summary>
    PackedFormat Format { get; }

    /// <summary>The packed words the device kernels read.</summary>
    Tensor PackedValues { get; }

    /// <summary>The scales the device kernels read with <see cref="PackedValues"/>, or null when the format has none.</summary>
    Tensor? ScaleValues { get; }

    /// <summary>Whether the fused low-rank (LoRA) products read this format packed; otherwise the base product runs on its own.</summary>
    bool LowRankProducts { get; }

    /// <summary>Whether an FP8 copy may be made for training products (the fused low-rank products read one).</summary>
    bool Float8Copy { get; }

    /// <summary>
    /// Whether a gated feed-forward block applies the activation as the down projection reads its input (4-bit: eight
    /// columns per word repay that work), rather than in the gate/up product.
    /// </summary>
    bool ActivationInDownProjection { get; }

    /// <summary>
    /// dx = beta·dx + g · Wᵀ (+ dt · Aᵀ when <paramref name="dt"/> is given) for g [m, n], reading W [k, n] as stored: the
    /// input gradient through the frozen weights, never expanded whole (the built-in formats': a product of the device's that
    /// reads the packed words, else <see cref="PackedProducts.MatMulTransposed"/>); false when the format has no such product.
    /// </summary>
    /// <param name="g">The output gradient [m, n].</param>
    /// <param name="dx">The input gradient [m, k].</param>
    /// <param name="m">Rows.</param>
    /// <param name="k">Input features.</param>
    /// <param name="n">Output features.</param>
    /// <param name="beta">0 to overwrite <paramref name="dx"/>, 1 to add to it.</param>
    /// <param name="dt">The low-rank term's gradient [m, rank], or null.</param>
    /// <param name="a">The adapter's down projection [k, rank], or null.</param>
    /// <param name="rank">The adapter's rank.</param>
    bool TransposedProduct(Tensor g, Storage dx, int m, int k, int n, float beta, Storage? dt, Storage? a, int rank);
}

// A range of a packed weight's rows, without the others.
internal static class PackedRows
{
    // What expands a packed matrix [rows, columns] made of the words of rows first.. of a larger one.
    public delegate void Expander(Storage packed, int first, int rows, Storage destination);

    // The rows of a matrix whose rows are packed `perWord` columns to a word, each row starting on one: their words, one run
    // of memory, are copied into a small packed matrix, which the format's own kernel expands as it does the whole one.
    // `together`: rows that share scales, expanded together.
    public static bool Expand(Tensor packed, int perWord, int together, int rows, int columns, int first, int count, Storage destination, Expander expand)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (first < 0 || count < 0 || first > rows - count || destination.Length < (long)count * columns)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + (long)count}) of [{rows}, {columns}] in {destination.Length} values.");
        }

        if (columns == 0 || count == 0)
        {
            return true;
        }

        var backend = packed.Backend;
        int stride = (columns + perWord - 1) / perWord, start = first / together * together, held = first + count - start;
        Storage? part = null, dense = null;
        try
        {
            part = backend.Allocate(checked(held * stride), zeroed: false);
            backend.Copy2D(packed.Storage, checked(start * stride), stride, part, 0, stride, held, stride, accumulate: false);
            if (start == first)
            {
                expand(part, start, held, destination);
                return true;
            }

            dense = backend.Allocate(checked(held * columns), zeroed: false);
            expand(part, start, held, dense);
            backend.Copy2D(dense, checked((first - start) * columns), columns, destination, 0, columns, count, columns, accumulate: false);
            return true;
        }
        finally
        {
            part?.Release();
            dense?.Release();
        }
    }
}

// A range of a packed weight's columns, without the others.
internal static class PackedColumns
{
    // The columns expanded on the device, then brought to the host turned ([count, rows]).
    public static bool Read(IPackedWeight weight, int first, int count, Span<float> destination)
    {
        MatrixPieces.CheckColumns(weight.Rows, weight.Columns, first, count, destination.Length);
        if (destination.IsEmpty)
        {
            return true;
        }

        var backend = weight.Device.Backend;
        var part = backend.Allocate(destination.Length, zeroed: false);
        try
        {
            if (!weight.ExpandColumns(first, count, part))
            {
                return false;
            }

            MatrixPieces.Download(backend, part, weight.Rows, count, destination);
            return true;
        }
        finally
        {
            part.Release();
        }
    }

    // What expands a packed matrix [rows, columns] made of the words of columns first.. of a larger one.
    public delegate void Expander(Storage packed, int first, int columns, Storage destination);

    // The columns of a matrix whose rows are packed `perWord` columns to a word, each row starting on one: the words that
    // hold them are gathered into a small packed matrix, which the format's own kernel expands as it does the whole one.
    public static bool Expand(Tensor packed, int perWord, int rows, int columns, int first, int count, Storage destination, Expander expand)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (destination.Length < (long)rows * count)
        {
            throw new ArgumentException($"{destination.Length} values cannot hold [{rows}, {count}].", nameof(destination));
        }

        MatrixPieces.CheckColumns(rows, columns, first, count, (long)rows * count);
        if (rows == 0 || count == 0)
        {
            return true;
        }

        var backend = packed.Backend;
        int stride = (columns + perWord - 1) / perWord, word = first / perWord, words = (first + count + perWord - 1) / perWord - word;
        int start = word * perWord, wide = Math.Min(columns - start, words * perWord);   // the columns those words hold
        Storage? part = null, dense = null;
        try
        {
            part = backend.Allocate(checked(rows * words), zeroed: false);
            backend.Copy2D(packed.Storage, word, stride, part, 0, words, rows, words, accumulate: false);
            if (wide == count)
            {
                expand(part, start, wide, destination);
                return true;
            }

            dense = backend.Allocate(checked(rows * wide), zeroed: false);
            expand(part, start, wide, dense);
            backend.Copy2D(dense, first - start, wide, destination, 0, count, rows, count, accumulate: false);
            return true;
        }
        finally
        {
            part?.Release();
            dense?.Release();
        }
    }

    // The scales of those columns: [groups, stride] cut to [groups, columns].
    public static Storage Scales(Tensor scales, int groups, int stride, int first, int columns)
    {
        var backend = scales.Backend;
        var part = backend.Allocate(checked(groups * columns), zeroed: false);
        backend.Copy2D(scales.Storage, first, stride, part, 0, columns, groups, columns, accumulate: false);
        return part;
    }
}

/// <summary>
/// A base for a packed weight format of one's own (<see cref="IPackedWeight"/>): it implements <see cref="Name"/>,
/// <see cref="Rows"/>, <see cref="Columns"/>, <see cref="Bytes"/>, <see cref="Dequantize"/>, <see cref="Buffers"/>,
/// <see cref="MoveTo"/> and <see cref="Dispose"/>; <see cref="MatMul"/> expands the weights for each product unless it is
/// overridden with a product that reads the packed form (a product that only issues device work makes the format an
/// <see cref="IRecordable"/>). Register the format (<see cref="IPackedFormat"/>) with <see cref="PackedWeightFormats.Register"/>
/// to create it by name (<see cref="PackedWeightFormats.Pack(string, ReadOnlySpan{float}, int, int, Device)"/>,
/// <c>DecoderBuildOptions.PackedFormatName</c>).
/// </summary>
public abstract class PackedWeight : IPackedWeight
{
    /// <inheritdoc />
    public abstract string Name { get; }

    /// <inheritdoc />
    public abstract int Rows { get; }

    /// <inheritdoc />
    public abstract int Columns { get; }

    /// <inheritdoc />
    public abstract long Bytes { get; }

    /// <summary>The device the weights are on (by default, that of the first of <see cref="Buffers"/>).</summary>
    public virtual Device Device => Buffers().First().Device;

    /// <inheritdoc />
    public abstract Tensor Dequantize();

    /// <inheritdoc />
    public abstract IEnumerable<Tensor> Buffers();

    /// <summary>
    /// Moves the weights to <paramref name="device"/> (<see cref="Module.To"/>): replace each tensor held by
    /// <c>move(tensor, device)</c>, which returns it on the device and releases the old one.
    /// </summary>
    /// <param name="device">The destination.</param>
    /// <param name="move">Moves one tensor.</param>
    protected abstract void MoveTo(Device device, Func<Tensor, Device, Tensor> move);

    /// <inheritdoc />
    public void MoveWeights(Device device, Func<Tensor, Device, Tensor> move) => MoveTo(device, move);

    /// <summary>
    /// input [..., <see cref="Rows"/>] · W → [..., <see cref="Columns"/>], gradients flowing to the input (the weights are
    /// frozen). By default the weights are expanded with <see cref="Dequantize"/> for the product (and again for the
    /// input's gradient) and freed after it, so a format works without a kernel of its own; override this with a product
    /// that reads the packed form. The default refuses to be recorded into a device graph, since it cannot tell whether
    /// <see cref="Dequantize"/> reads the host: such steps run without a graph.
    /// </summary>
    /// <param name="input">[..., <see cref="Rows"/>] on the weights' device.</param>
    public virtual Tensor MatMul(Tensor input) => input.MatMulExpanded(this);

    /// <inheritdoc />
    public abstract void Dispose();

    /// <summary>Writes the float weights [rows, columns] into <paramref name="destination"/> (on the same device).</summary>
    public virtual void DequantizeInto(Storage destination)
    {
        using var w = Dequantize();
        w.Backend.Copy(w.Storage, destination, Rows * Columns);
    }

    /// <inheritdoc />
    public virtual bool ExpandColumns(int first, int count, Storage destination) => false;

    /// <inheritdoc />
    public virtual bool ExpandRows(int first, int count, Storage destination) => false;

    /// <inheritdoc />
    public virtual bool ReadColumns(int first, int count, Span<float> destination) => PackedColumns.Read(this, first, count, destination);

    /// <summary>The format in messages: "int8", "4-bit", "bfloat16".</summary>
    public virtual string Description => Name;

    /// <summary>The format's short name, as summaries show it.</summary>
    public virtual string ShortName => Name;

    /// <summary>How to get float weights back, as messages name it ("ToFloat32()").</summary>
    public virtual string FloatMethod => "ToFloat32()";
}

/// <summary>
/// The packed weight formats by name (ignoring case): "int8", "int4" and "bfloat16" are registered; add a format of one's
/// own (<see cref="IPackedFormat"/>) with <see cref="Register"/>, so options and tools can choose it by name. Under a
/// built-in name the app's format overrides the library's, which stays behind it (see <see cref="SetPolicy"/>). Every
/// other registered element type (<see cref="ElementTypes"/>) that can be read and written is a format too, by its own
/// name, with nothing to register here (<see cref="For(ElementType)"/>, <see cref="StoredWeight"/>): float16, fp8, int2 with
/// a scale per block, or a type an app defines. The overload of <see cref="Pack(PackedFormat, ReadOnlySpan{float}, int, int, Device)"/> taking a
/// <see cref="PackedFormat"/> always makes the built-in weights.
/// </summary>
public static class PackedWeightFormats
{
    // The built-in formats, by enum: the enum overload of Pack always makes these (a registered name may replace its entry
    // in the registry below, not here), and the registry starts from them.
    private static readonly IReadOnlyDictionary<PackedFormat, IPackedFormat> BuiltIn = new Dictionary<PackedFormat, IPackedFormat>
    {
        [PackedFormat.Int8] = new BuiltInFormat("int8", "one signed byte a weight and a scale a column", request => Int8Weight.Quantize(request.Values, request.Rows, request.Columns, request.Device),
            Int8Weight.QuantizeColumns),
        [PackedFormat.Int4] = new BuiltInFormat("int4", "4-bit weights, a scale per 32 rows of a column", request => Int4Weight.Quantize(request.Values, request.Rows, request.Columns, request.Device),
            Int4Weight.QuantizeColumns),
        [PackedFormat.BFloat16] = new BuiltInFormat("bfloat16", "bfloat16 weights, half the float32 memory", request => BFloat16Weight.FromValues(request.Values, request.Rows, request.Columns, request.Device),
            (rows, columns, device, read) => BFloat16Weight.FromRows(columns, rows, device, (first, count, values) =>
            {
                read(first, count, values);
                return true;
            }, transposed: true)!),
    };

    private static readonly KindTable<IPackedFormat> Registry = Formats();

    private static KindTable<IPackedFormat> Formats()
    {
        var table = new KindTable<IPackedFormat>(nameof(PackedWeightFormats), "Packed format", "add it with PackedWeightFormats.Register", Guard, StringComparer.OrdinalIgnoreCase);
        foreach (var format in BuiltIn.Values)
        {
            table.RegisterDefault(format);
        }

        return table;
    }

    // Packing makes the weights once: an app's format falls back when it fails to make them. Under Shadow both pack the
    // sampled weights, which agree when their shapes do; the app's are then freed.
    private static IPackedFormat Guard(Slot slot, IPackedFormat app, IPackedFormat library) => new GuardedFormat(slot, app, library);

    /// <summary>Packs [rows, columns] float values in the built-in <paramref name="format"/> on <paramref name="device"/>.</summary>
    public static IKernelPackedWeight Pack(PackedFormat format, ReadOnlySpan<float> values, int rows, int columns, Device device) =>
        (IKernelPackedWeight)Pack(BuiltIn.TryGetValue(format, out var builtIn) ? builtIn
            : throw new ArgumentOutOfRangeException(nameof(format), format, "Not a built-in packed format."), values, rows, columns, device);

    /// <summary>
    /// Packs [rows, columns] float values in the format registered as <paramref name="format"/> (see <see cref="Names"/>)
    /// on <paramref name="device"/>.
    /// </summary>
    public static IPackedWeight Pack(string format, ReadOnlySpan<float> values, int rows, int columns, Device device) =>
        Pack(Get(format), values, rows, columns, device);

    /// <summary>The weights <paramref name="format"/> packs, checked against the [rows, columns] shape asked for.</summary>
    /// <exception cref="ArgumentException">The values do not fill the shape.</exception>
    /// <exception cref="InvalidOperationException">The format made weights of another shape.</exception>
    public static IPackedWeight Pack(IPackedFormat format, ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        ArgumentNullException.ThrowIfNull(format);
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        return Checked(format, format.Create(new PackRequest(values, rows, columns, device)), rows, columns);
    }

    /// <summary>
    /// The weights <paramref name="format"/> packs from blocks of columns (<see cref="IPackedFormat.CreateByColumns"/>), or
    /// from the matrix whole where the format needs it so.
    /// </summary>
    /// <param name="format">The format.</param>
    /// <param name="rows">Input features.</param>
    /// <param name="columns">Output features.</param>
    /// <param name="device">Where the packed weights are created.</param>
    /// <param name="read">Reads a block of columns, each one's rows after another.</param>
    /// <param name="whole">Gives the matrix [rows, columns] for a format that needs it whole; null to put it together from <paramref name="read"/>.</param>
    /// <exception cref="InvalidOperationException">The format made weights of another shape.</exception>
    public static IPackedWeight Pack(IPackedFormat format, int rows, int columns, Device device, ColumnBlockReader read, Func<float[]>? whole = null)
    {
        ArgumentNullException.ThrowIfNull(format);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(read);
        if (format.CreateByColumns(rows, columns, device, read) is { } weight)
        {
            return Checked(format, weight, rows, columns);
        }

        if (whole is not null)
        {
            return Pack(format, whole(), rows, columns, device);
        }

        var values = GC.AllocateUninitializedArray<float>(checked(rows * columns));
        if (values.Length > 0)
        {
            MatrixPieces.Fill(values, rows, (byColumns, first, count, block) =>
            {
                if (byColumns)
                {
                    read(first, count, block);
                }

                return byColumns;
            });
        }

        return Pack(format, values, rows, columns, device);
    }

    private static IPackedWeight Checked(IPackedFormat format, IPackedWeight weight, int rows, int columns)
    {
        if (weight.Rows != rows || weight.Columns != columns)
        {
            weight.Dispose();
            throw new InvalidOperationException($"The '{format.Name}' format made [{weight.Rows}, {weight.Columns}] weights for [{rows}, {columns}] values.");
        }

        return weight;
    }

    /// <summary>
    /// Registers <paramref name="format"/> under its <see cref="IKind.Name"/> (names ignore case), so options and tools can
    /// choose it by name; under a built-in name it overrides the library's format, which stays behind it (see
    /// <see cref="SetPolicy"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IPackedFormat format) => Registry.Register(format, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's format <paramref name="format"/> (a built-in name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string format) => Registry.Unregister(format);

    /// <summary>The registered format names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Names;

    // One format a type, by the type, not its name: an app may register another over a name.
    private static readonly ConditionalWeakTable<ElementType, ElementFormat> ByType = [];

    /// <summary>
    /// The format storing weights as <paramref name="type"/>, any registered element type or one an app holds: the format
    /// registered under its name where there is one (the built-in int8, int4 and bfloat16), else one made from the type
    /// itself (<see cref="StoredWeight"/>; a plain integer type with a scale per block: <see cref="ScaledTypes"/>), whose
    /// products read the weights as stored and give the input its gradient, so adapters train over them.
    /// </summary>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public static IPackedFormat For(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return Registered(type) ?? ByType.GetValue(TypeUses.For(type, StoredWeight.Use), static t => new ElementFormat(t));
    }

    // The format registered for `type`: the library's formats store the library's types in those types' own bytes, so a type an
    // app registered under one of their names, or one a method chosen by name writes, takes the app's own format of that name, or
    // one made from the type.
    private static IPackedFormat? Registered(ElementType type) =>
        Registry.TryGet(type.Name, out var format)
        && (Registry.Origin(type.Name) != Overrides.Library || (ElementTypes.Default(type.Name) is not { } known || ReferenceEquals(known, type)) && !type.WritingChosen) ? format : null;

    /// <summary>
    /// Which built-in format <paramref name="format"/> is, or null for any other: what a caller with a faster way for one of
    /// them (a checkpoint's own bfloat16 bytes read as they are) asks of the format a name gives (<see cref="Get"/>), as an app's
    /// format or element type may stand under the same name.
    /// </summary>
    public static PackedFormat? BuiltInOf(IPackedFormat format)
    {
        ArgumentNullException.ThrowIfNull(format);
        foreach (var (kind, builtIn) in BuiltIn)
        {
            if (ReferenceEquals(builtIn, format))
            {
                return kind;
            }
        }

        return null;
    }

    /// <summary>
    /// The format <paramref name="format"/> (any case) names: a registered one (an app's, guarded by its
    /// <see cref="SetPolicy">policy</see>), else an element type's (<see cref="For(ElementType)"/>; short names too: bf16, f16,
    /// fp8). Null when it names neither.
    /// </summary>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static IPackedFormat? Find(ReadOnlySpan<char> format)
    {
        format = format.Trim();
        bool registered = Registry.TryGet(format, out var named);
        return registered && Registry.Origin(format.ToString()) != Overrides.Library ? named            // an app's own of that very name
            : ElementTypes.Find(format) is { } type ? For(type) : named;
    }

    /// <summary>What a name that is no format is told: the registered formats, and that any element type's name is one.</summary>
    internal static string Accepted => $"{string.Join(", ", Registry.Names)}, or any registered element type that can be read and written ({nameof(ElementTypes)}: float16, fp8, int2, an app's own)";

    /// <summary>The format <paramref name="format"/> names (<see cref="Find"/>): a registered one, or an element type's.</summary>
    /// <exception cref="NotRegisteredException">Neither a format nor an element type of that name is registered.</exception>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static IPackedFormat Get(ReadOnlySpan<char> format) => Find(format)
        ?? throw new NotRegisteredException(nameof(PackedWeightFormats), format.ToString(), Registry.Names,
            $"No packed format '{format}' is registered ({Accepted}); add it with PackedWeightFormats.Register.");

    /// <summary>The library's format <paramref name="format"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IPackedFormat? Default(string format) => Registry.Default(format);

    /// <summary>Who registered the format <paramref name="format"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string format) => Registry.Origin(format);

    /// <summary>
    /// What happens when the app's format <paramref name="format"/> fails to pack (<see cref="SlotPolicy.Throw"/> unless set:
    /// the error reaches the caller; <see cref="SlotPolicy.FallBack"/> retries on the library's). Packed weights are made once, so the fallback is at packing; their products do not fall back.
    /// </summary>
    public static void SetPolicy(string format, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(format, policy, shadowRate);

    // Weights stored as an element type, with nothing registered: encoded a tile, or a block of rows, at a time.
    private sealed class ElementFormat(ElementType type) : IStreamedFormat
    {
        public string Name => type.Name;

        public string Summary => $"{type.Describe()}: {type.Summary}";

        public IReadOnlySet<string> Keys => OptionKeys.None;

        public IPackedWeight Create(PackRequest request) => StoredWeight.Encode(type, request.Values, request.Rows, request.Columns, request.Device);

        public IPackedWeight? FromRows(int rows, int columns, Device device, Func<int, int, Span<float>, bool> read, bool transposed = false) =>
            StoredWeight.FromRows(type, rows, columns, device, read, transposed);

        public override string ToString() => type.Name;
    }

    // A built-in format: its weights from the request.
    private sealed class BuiltInFormat(string name, string summary, Func<PackRequest, IPackedWeight> pack, Func<int, int, Device, ColumnBlockReader, IPackedWeight> byColumns)
        : IPackedFormat
    {
        public string Name => name;

        public string Summary => summary;

        public IReadOnlySet<string> Keys => OptionKeys.None;

        public IPackedWeight Create(PackRequest request) => pack(request);

        public IPackedWeight? CreateByColumns(int rows, int columns, Device device, ColumnBlockReader read) => byColumns(rows, columns, device, read);

        public override string ToString() => name;
    }

    private sealed class GuardedFormat(Slot slot, IPackedFormat app, IPackedFormat library) : IPackedFormat
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public IReadOnlySet<string> Keys => app.Keys;

        public IPackedWeight Create(PackRequest request)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.Create(request);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        using var other = app.Create(request);
                        run.Done(Comparisons.Exact((answer.Rows, answer.Columns), (other.Rows, other.Columns)));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return app.Create(request);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Create(request);
            }
        }

        // Under Shadow both pack the same matrix, which Create is given whole.
        public IPackedWeight? CreateByColumns(int rows, int columns, Device device, ColumnBlockReader read)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                return null;
            }

            try
            {
                return app.CreateByColumns(rows, columns, device, read);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.CreateByColumns(rows, columns, device, read);
            }
        }
    }
}

/// <summary>
/// The int8 weights of a quantized <c>Linear</c> layer: each weight is a signed byte times its output column's
/// scale (symmetric, per-column: scale = max |w| / 127). A quarter of the float32 memory; created by
/// <c>ModuleExtensions.QuantizeInt8</c>. Inputs, outputs, biases and LoRA adapters stay float32.
/// </summary>
public sealed class Int8Weight : PackedWeight, IKernelPackedWeight
{
    /// <inheritdoc />
    public override string Name => "int8";

    /// <inheritdoc />
    public PackedFormat Format => PackedFormat.Int8;

    /// <inheritdoc />
    public override Device Device => Packed.Device;

    /// <inheritdoc />
    public Tensor PackedValues => Packed;

    /// <inheritdoc />
    public Tensor? ScaleValues => Scales;

    /// <summary>input [..., rows] · W → [..., columns], reading the bytes (few rows) or expanding them once (more).</summary>
    public override Tensor MatMul(Tensor input) => input.MatMulInt8(this);

    /// <inheritdoc />
    public bool LowRankProducts => false;

    /// <inheritdoc />
    public bool Float8Copy => false;

    /// <inheritdoc />
    public bool ActivationInDownProjection => false;

    /// <inheritdoc />
    public bool TransposedProduct(Tensor g, Storage dx, int m, int k, int n, float beta, Storage? dt, Storage? a, int rank) =>
        PackedProducts.Transposed(this, g, dx, m, beta, dt, a, rank);

    /// <inheritdoc />
    public override string Description => "int8";

    /// <inheritdoc />
    public override string ShortName => "int8";

    /// <inheritdoc />
    public override string FloatMethod => "DequantizeInt8()";

    private Int8Weight(Tensor packed, Tensor scales, int rows, int columns)
    {
        Packed = packed;
        Scales = scales;
        Rows = rows;
        Columns = columns;
    }

    /// <summary>Input features (rows of the weight matrix).</summary>
    public override int Rows { get; }

    /// <summary>Output features (columns).</summary>
    public override int Columns { get; }

    /// <summary>Device memory used, in bytes (weights and scales).</summary>
    public override long Bytes => 4L * (Packed.Size + Scales.Size);

    /// <summary>The bytes, packed four per element along each row (rows padded to a multiple of four columns).</summary>
    public Tensor Packed { get; private set; }

    /// <summary>One scale per column.</summary>
    public Tensor Scales { get; private set; }

    /// <summary>Quantizes a float weight matrix [rows, columns] (on its device).</summary>
    public static Int8Weight Quantize(Tensor weight)
    {
        if (weight.Rank != 2)
        {
            throw new ArgumentException($"Int8 quantization needs a matrix, got {Tensor.FormatShape(weight.Shape)}.", nameof(weight));
        }

        return Quantize(weight.Shape[0], weight.Shape[1], weight.Device, take => RowBlocks.Each(weight, 1, take));
    }

    /// <summary>
    /// Quantizes weights given as host values [rows, columns] and uploads only the bytes to <paramref name="device"/>
    /// (large models never exist as float32 on the device).
    /// </summary>
    public static unsafe Int8Weight Quantize(ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        // The worker lambdas cannot capture a span: they read the pinned values through a pointer (no copy).
        fixed (float* pinned = values)
        {
            float* source = pinned;
            return Quantize(rows, columns, device, take => take(source, 0, rows));
        }
    }

    /// <summary>
    /// Quantizes [rows, columns] weights read a block of columns at a time by <paramref name="read"/> (each column's rows
    /// contiguous: a tied head's columns are its embedding table's rows), so neither the whole matrix nor its transpose is
    /// held as float32: the same bytes and scales as <see cref="Quantize(ReadOnlySpan{float}, int, int, Device)"/> of the
    /// matrix, bit for bit (a column's scale is its largest magnitude, whatever order the rows are read in).
    /// </summary>
    public static Int8Weight QuantizeColumns(int rows, int columns, Device device, ColumnBlockReader read)
    {
        ArgumentNullException.ThrowIfNull(read);
        int stride = (columns + 3) / 4 * 4;
        var scales = new float[columns];
        var bytes = new sbyte[rows * stride];
        int block = Int4Weight.ColumnBlock(rows, columns);
        float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(block * rows);      // returned in finally
        try
        {
            for (int j0 = 0; j0 < columns; j0 += block)
            {
                int n = Math.Min(block, columns - j0);
                read(j0, n, buffer.AsSpan(0, n * rows));
                HostParallel.For(n, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, rows)), (first, last) =>
                {
                    for (int c = first; c < last; c++)
                    {
                        var column = buffer.AsSpan(c * rows, rows);
                        float largest = 0f;
                        for (int r = 0; r < rows; r++)
                        {
                            largest = MathF.Max(largest, MathF.Abs(column[r]));
                        }

                        float scale = largest > 0f ? largest / 127f : 1f;
                        int j = j0 + c;
                        scales[j] = scale;
                        for (int r = 0; r < rows; r++)
                        {
                            bytes[r * stride + j] = (sbyte)Math.Clamp(MathF.Round(column[r] / scale), -127f, 127f);
                        }
                    }
                });
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(buffer);
        }

        var packed = MemoryMarshal.Cast<sbyte, float>(bytes);
        return new Int8Weight(
            Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false),
            Tensor.Persistent(scales, [columns], device, requiresGrad: false),
            rows, columns);
    }

    /// <summary>
    /// The version of the bytes and scales <see cref="Quantize(ReadOnlySpan{float}, int, int, Device)"/> makes: raised
    /// whenever the same values would pack to other bits, so int8 weights kept between loads (a load's packed-weight cache)
    /// are made again.
    /// </summary>
    public const int PackingVersion = 1;

    /// <summary>The words (four bytes each) [rows, columns] packs into.</summary>
    public static long PackedLength(int rows, int columns) => (long)rows * ((columns + 3) / 4);

    /// <summary>
    /// Weights from bytes and scales a quantization made (<see cref="PackedValues"/>, <see cref="ScaleValues"/>, read back
    /// from where they were kept), copied once to <paramref name="device"/>.
    /// </summary>
    /// <exception cref="ArgumentException">Their lengths are not those of [rows, columns].</exception>
    public static Int8Weight FromStored(ReadOnlySpan<float> packed, ReadOnlySpan<float> scales, int rows, int columns, Device device)
    {
        if (packed.Length != PackedLength(rows, columns) || scales.Length != columns)
        {
            throw new ArgumentException($"{packed.Length} words and {scales.Length} scales are not int8 [{rows}, {columns}]'s {PackedLength(rows, columns)} and {columns}.");
        }

        return new Int8Weight(Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false), Tensor.Persistent(scales, [columns], device, requiresGrad: false), rows, columns);
    }

    /// <summary>
    /// Packed bytes and scales for [rows, columns] allocated on <paramref name="device"/> without computing anything, for
    /// loading stored values into (<c>Idrak.ModuleFiles.Load</c>).
    /// </summary>
    public static Int8Weight Empty(int rows, int columns, Device device)
    {
        int stride = (columns + 3) / 4 * 4;
        return new Int8Weight(
            Tensor.PersistentZeros([rows * stride / 4], device),
            Tensor.PersistentZeros([columns], device),
            rows, columns);
    }

    // From the blocks of rows `each` gives, twice: a column's scale is the largest of all its rows.
    private static unsafe Int8Weight Quantize(int rows, int columns, Device device, Action<RowBlock> each)
    {
        int stride = (columns + 3) / 4 * 4, grain = Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, columns));

        // Column maxima per chunk of rows (all cores), then combined.
        var scales = new float[columns];
        var gate = new Lock();
        each((source, from, to) => HostParallel.For(to - from, grain, (first, last) =>
        {
            var local = new float[columns];
            for (long r = from + first; r < from + last; r++)
            {
                for (int j = 0; j < columns; j++)
                {
                    local[j] = MathF.Max(local[j], MathF.Abs(source[r * columns + j]));
                }
            }

            lock (gate)
            {
                for (int j = 0; j < columns; j++)
                {
                    scales[j] = MathF.Max(scales[j], local[j]);
                }
            }
        }));
        for (int j = 0; j < columns; j++)
        {
            scales[j] = scales[j] > 0f ? scales[j] / 127f : 1f;
        }

        var bytes = new sbyte[rows * stride];
        each((source, from, to) => HostParallel.For(to - from, grain, (first, last) =>
        {
            for (int r = from + first; r < from + last; r++)
            {
                for (int j = 0; j < columns; j++)
                {
                    bytes[r * stride + j] = (sbyte)Math.Clamp(MathF.Round(source[(long)r * columns + j] / scales[j]), -127f, 127f);
                }
            }
        }));

        var packed = MemoryMarshal.Cast<sbyte, float>(bytes);
        return new Int8Weight(
            Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false),
            Tensor.Persistent(scales, [columns], device, requiresGrad: false),
            rows, columns);
    }

    /// <summary>The float weights these bytes stand for, [rows, columns], on the same device.</summary>
    public override Tensor Dequantize()
    {
        var w = Tensor.Empty([Rows, Columns], Packed.Device, track: false);   // the kernel writes every value: not zeroed first
        DequantizeInto(w.Storage);
        return w;
    }

    /// <inheritdoc />
    public override void DequantizeInto(Storage destination) => Packed.Backend.Int8Dequantize(Packed.Storage, Scales.Storage, destination, Rows, Columns);

    /// <inheritdoc />
    public override bool ExpandColumns(int first, int count, Storage destination) =>
        PackedColumns.Expand(Packed, 4, Rows, Columns, first, count, destination, (packed, start, columns, dense) =>
        {
            var scales = PackedColumns.Scales(Scales, 1, Columns, start, columns);
            try
            {
                Packed.Backend.Int8Dequantize(packed, scales, dense, Rows, columns);
            }
            finally
            {
                scales.Release();
            }
        });

    /// <inheritdoc />
    public override bool ExpandRows(int first, int count, Storage destination) =>
        PackedRows.Expand(Packed, 4, 1, Rows, Columns, first, count, destination, (packed, _, rows, dense) =>
            Packed.Backend.Int8Dequantize(packed, Scales.Storage, dense, rows, Columns));

    /// <inheritdoc />
    protected override void MoveTo(Device device, Func<Tensor, Device, Tensor> move)
    {
        Packed = move(Packed, device);
        Scales = move(Scales, device);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => [Packed, Scales];

    /// <inheritdoc />
    public override void Dispose()
    {
        Packed.Dispose();
        Scales.Dispose();
    }
}

// Rows [first, last) of a matrix in host memory: source[r · columns + c] is its value at row r, whatever block it is given in.
internal unsafe delegate void RowBlock(float* source, int first, int last);

// A matrix's rows on the host: at once where they lie there, else downloaded a piece at a time (ComputeResources.WeightPieceBytes).
internal static class RowBlocks
{
    // Every block starts at a multiple of `multiple` rows.
    public static unsafe void Each(Tensor matrix, int multiple, RowBlock take)
    {
        int rows = matrix.Shape[0], columns = matrix.Shape[1];
        if (matrix.Storage is IHostStorage host && !matrix.Storage.Evicted)
        {
            fixed (float* values = host.HostMemory)
            {
                take(values, 0, rows);
            }

            return;
        }

        int piece = Math.Min(rows, ComputeResources.WeightPieceRows((long)columns * sizeof(float), rows, multiple));
        float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(checked(piece * columns));
        try
        {
            fixed (float* values = buffer)
            {
                for (int first = 0; first < rows; first += piece)
                {
                    int count = Math.Min(piece, rows - first);
                    matrix.CopyTo(buffer.AsSpan(0, count * columns), checked(first * columns));
                    take(values - (long)first * columns, first, first + count);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(buffer);
        }
    }
}

/// <summary>
/// Reads columns [<paramref name="firstColumn"/>, <paramref name="firstColumn"/> + <paramref name="count"/>) of a weight
/// matrix [rows, columns] into <paramref name="destination"/>, each column's rows contiguous (column c at
/// [(c - <paramref name="firstColumn"/>) · rows]): what <see cref="Int4Weight.QuantizeColumns"/> and
/// <see cref="Int8Weight.QuantizeColumns"/> pack from a block at a time (a tied head's columns are its table's rows).
/// </summary>
public delegate void ColumnBlockReader(int firstColumn, int count, Span<float> destination);

/// <summary>
/// The 4-bit weights of a <c>Linear</c> layer: each group of 32 input rows of a column shares one float scale and
/// every weight is a signed nibble in -8..7 (the scale is searched per group for the least squared error), about
/// 5 bits per weight; decoding reads 8× less than float32. Created by <c>ModuleExtensions.QuantizeInt4</c> or when
/// loading with 4-bit weights; inputs, outputs, biases and LoRA adapters stay float32 (QLoRA-style fine-tuning over this frozen int4 base; not QLoRA's NF4 with double quantization).
/// </summary>
public sealed class Int4Weight : PackedWeight, IKernelPackedWeight
{
    /// <inheritdoc />
    public override string Name => "int4";

    /// <inheritdoc />
    public PackedFormat Format => PackedFormat.Int4;

    /// <inheritdoc />
    public override Device Device => Packed.Device;

    /// <inheritdoc />
    public Tensor PackedValues => Packed;

    /// <inheritdoc />
    public Tensor? ScaleValues => Scales;

    /// <summary>input [..., rows] · W → [..., columns], reading the nibbles.</summary>
    public override Tensor MatMul(Tensor input) => input.MatMulInt4(this);

    /// <inheritdoc />
    public bool LowRankProducts => true;

    /// <inheritdoc />
    public bool Float8Copy => true;

    /// <inheritdoc />
    public bool ActivationInDownProjection => true;

    /// <inheritdoc />
    public bool TransposedProduct(Tensor g, Storage dx, int m, int k, int n, float beta, Storage? dt, Storage? a, int rank) =>
        PackedProducts.Transposed(this, g, dx, m, beta, dt, a, rank);

    /// <inheritdoc />
    public override string Description => "4-bit";

    /// <inheritdoc />
    public override string ShortName => "int4";

    /// <summary>Weight rows that share one scale per column.</summary>
    public const int GroupSize = 32;

    private Int4Weight(Tensor packed, Tensor scales, int rows, int columns)
    {
        Packed = packed;
        Scales = scales;
        Rows = rows;
        Columns = columns;
    }

    /// <summary>Input features (rows of the weight matrix).</summary>
    public override int Rows { get; }

    /// <summary>Output features (columns).</summary>
    public override int Columns { get; }

    /// <summary>Device memory used, in bytes (weights and scales).</summary>
    public override long Bytes => 4L * (Packed.Size + Scales.Size);

    /// <summary>The nibbles, eight per element along each row (nibble c of element w is column 8w + c).</summary>
    public Tensor Packed { get; private set; }

    /// <summary>One scale per group of <see cref="GroupSize"/> rows and column: [⌈rows / 32⌉, 8·⌈columns / 8⌉].</summary>
    public Tensor Scales { get; private set; }

    /// <summary>Quantizes a float weight matrix [rows, columns] (on its device).</summary>
    public static Int4Weight Quantize(Tensor weight)
    {
        if (weight.Rank != 2)
        {
            throw new ArgumentException($"Int4 quantization needs a matrix, got {Tensor.FormatShape(weight.Shape)}.", nameof(weight));
        }

        return Quantize(weight.Shape[0], weight.Shape[1], weight.Device, take => RowBlocks.Each(weight, GroupSize, take));
    }

    /// <summary>Quantizes host values [rows, columns] and uploads only the nibbles and scales to <paramref name="device"/>.</summary>
    public static unsafe Int4Weight Quantize(ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        // The worker lambdas cannot capture a span: they read the pinned values through a pointer (no copy).
        fixed (float* pinned = values)
        {
            float* source = pinned;
            return Quantize(rows, columns, device, take => take(source, 0, rows));
        }
    }

    /// <summary>
    /// Quantizes [rows, columns] weights read a block of columns at a time by <paramref name="read"/> (each column's rows
    /// contiguous: a tied head's columns are its embedding table's rows), so neither the whole matrix nor its transpose is
    /// held as float32: the same nibbles and scales as <see cref="Quantize(ReadOnlySpan{float}, int, int, Device)"/> of the
    /// matrix, bit for bit.
    /// </summary>
    public static unsafe Int4Weight QuantizeColumns(int rows, int columns, Device device, ColumnBlockReader read)
    {
        ArgumentNullException.ThrowIfNull(read);
        int words = (columns + 7) / 8, groups = (rows + GroupSize - 1) / GroupSize;
        var packed = new uint[rows * words];
        var scales = new float[groups * words * 8];
        bool vectors = VectorQuantize;
        int block = ColumnBlock(rows, columns);
        float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(block * rows);      // returned in finally
        try
        {
            for (int j0 = 0; j0 < columns; j0 += block)
            {
                int n = Math.Min(block, columns - j0);
                read(j0, n, buffer.AsSpan(0, n * rows));
                fixed (float* source = buffer)
                {
                    float* pinned = source;
                    // Eight columns at a time (one packed word a row): each worker writes words and scales no other writes.
                    HostParallel.For((n + 7) / 8, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, 8 * rows * 21)), (first, last) =>
                    {
                        Span<float> w = stackalloc float[GroupSize];
                        Span<sbyte> q = stackalloc sbyte[GroupSize];
                        Span<sbyte> best = stackalloc sbyte[GroupSize];
                        Span<Vector128<float>> wv = stackalloc Vector128<float>[GroupSize];
                        Span<Vector128<float>> qv = stackalloc Vector128<float>[GroupSize];
                        for (int c8 = first; c8 < last; c8++)
                        {
                            int lo = 8 * c8, hi = Math.Min(n, lo + 8);
                            for (int g = 0; g < groups; g++)
                            {
                                int r0 = g * GroupSize, count = Math.Min(rows, r0 + GroupSize) - r0;
                                int c = lo;
                                if (vectors)
                                {
                                    for (; c + 4 <= hi; c += 4)
                                    {
                                        if (!Columns4(pinned, 1, rows, c, r0, count, j0 + c, words, g, packed, scales, wv, qv))
                                        {
                                            for (int k = c; k < c + 4; k++)
                                            {
                                                Column(pinned, 1, rows, k, r0, count, j0 + k, words, g, packed, scales, w, q, best);
                                            }
                                        }
                                    }
                                }

                                for (; c < hi; c++)
                                {
                                    Column(pinned, 1, rows, c, r0, count, j0 + c, words, g, packed, scales, w, q, best);
                                }
                            }
                        }
                    });
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(buffer);
        }

        return new Int4Weight(
            Tensor.Persistent(MemoryMarshal.Cast<uint, float>(packed), [packed.Length], device, requiresGrad: false),
            Tensor.Persistent(scales, [scales.Length], device, requiresGrad: false),
            rows, columns);
    }

    /// <summary>
    /// The version of the nibbles and scales <see cref="Quantize(ReadOnlySpan{float}, int, int, Device)"/> makes: raised
    /// whenever the same values would pack to other bits, so int4 weights kept between loads (a load's packed-weight cache)
    /// are made again.
    /// </summary>
    public const int PackingVersion = 1;

    /// <summary>The words of nibbles [rows, columns] packs into.</summary>
    public static long PackedLength(int rows, int columns) => (long)rows * ((columns + 7) / 8);

    /// <summary>The scales [rows, columns] has.</summary>
    public static long ScalesLength(int rows, int columns) => (long)((rows + GroupSize - 1) / GroupSize) * ((columns + 7) / 8) * 8;

    /// <summary>
    /// Weights from nibbles and scales a quantization made (<see cref="PackedValues"/>, <see cref="ScaleValues"/>, read back
    /// from where they were kept), copied once to <paramref name="device"/>.
    /// </summary>
    /// <exception cref="ArgumentException">Their lengths are not those of [rows, columns].</exception>
    public static Int4Weight FromStored(ReadOnlySpan<float> packed, ReadOnlySpan<float> scales, int rows, int columns, Device device)
    {
        if (packed.Length != PackedLength(rows, columns) || scales.Length != ScalesLength(rows, columns))
        {
            throw new ArgumentException($"{packed.Length} words and {scales.Length} scales are not int4 [{rows}, {columns}]'s {PackedLength(rows, columns)} and {ScalesLength(rows, columns)}.");
        }

        return new Int4Weight(Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false), Tensor.Persistent(scales, [scales.Length], device, requiresGrad: false), rows, columns);
    }

    /// <summary>
    /// Nibbles and scales for [rows, columns] allocated on <paramref name="device"/> without computing anything, for
    /// loading stored values into (<c>Idrak.ModuleFiles.Load</c>).
    /// </summary>
    public static Int4Weight Empty(int rows, int columns, Device device)
    {
        int words = (columns + 7) / 8, groups = (rows + GroupSize - 1) / GroupSize;
        return new Int4Weight(
            Tensor.PersistentZeros([rows * words], device),
            Tensor.PersistentZeros([groups * words * 8], device),
            rows, columns);
    }

    // The columns a block of ColumnBlockReader holds: a multiple of eight (a packed word a row) whose values make about
    // 16 MB (the checkpoint reader's chunk, twice), at least eight, at most every column.
    internal static int ColumnBlock(int rows, int columns) => Math.Min(Math.Max(8, (1 << 22) / Math.Max(1, rows) / 8 * 8), Math.Max(8, (columns + 7) / 8 * 8));

    // Whether the quantizer takes its 128-bit vector path (four columns at once): where the runtime accelerates 128-bit
    // vectors and the setting allows vectors (ComputeResources.CpuVectors). The same bits either way.
    internal static bool VectorQuantize => Vector128.IsHardwareAccelerated && ComputeResources.CpuVectors != CpuVectorPaths.Scalar;

    // The candidate divisors around -8 the scale search tries (the group's extreme maps near -8), as the scalar rule
    // writes them: -8 + 0.1 · step for step -10..10.
    private const int SearchSteps = 10;

    private static float Divisor(int step) => -8f + 0.1f * step;

    // The smallest group extreme the vector path takes: below it a divisor over the extreme could leave float's range, and
    // the scalar rule (the reference) answers.
    private const float VectorSmallest = 1e-30f;

    // From the blocks of whole groups of rows `each` gives.
    private static unsafe Int4Weight Quantize(int rows, int columns, Device device, Action<RowBlock> each)
    {
        int words = (columns + 7) / 8, groups = (rows + GroupSize - 1) / GroupSize;
        var packed = new uint[rows * words];
        var scales = new float[groups * words * 8];
        bool vectors = VectorQuantize;
        each((source, from, to) => HostParallel.For((to - from + GroupSize - 1) / GroupSize, Math.Max(1, 2 * Abstraction.Devices.Cpu.CpuTuning.ParallelElements / GroupSize / Math.Max(1, columns)), (first, last) =>
        {
            Span<float> w = stackalloc float[GroupSize];
            Span<sbyte> q = stackalloc sbyte[GroupSize];
            Span<sbyte> best = stackalloc sbyte[GroupSize];
            Span<Vector128<float>> wv = stackalloc Vector128<float>[GroupSize];
            Span<Vector128<float>> qv = stackalloc Vector128<float>[GroupSize];
            for (int g = from / GroupSize + first; g < from / GroupSize + last; g++)
            {
                int r0 = g * GroupSize, count = Math.Min(rows, r0 + GroupSize) - r0;
                int j = 0;
                if (vectors)
                {
                    // Four adjacent columns at once, read row by row (each row's four values are contiguous).
                    for (; j + 4 <= columns; j += 4)
                    {
                        if (!Columns4(source, columns, 1, j, r0, count, j, words, g, packed, scales, wv, qv))
                        {
                            for (int c = j; c < j + 4; c++)
                            {
                                Column(source, columns, 1, c, r0, count, c, words, g, packed, scales, w, q, best);
                            }
                        }
                    }
                }

                for (; j < columns; j++)
                {
                    Column(source, columns, 1, j, r0, count, j, words, g, packed, scales, w, q, best);
                }
            }
        }));

        return new Int4Weight(
            Tensor.Persistent(MemoryMarshal.Cast<uint, float>(packed), [packed.Length], device, requiresGrad: false),
            Tensor.Persistent(scales, [scales.Length], device, requiresGrad: false),
            rows, columns);
    }

    // One column of a group (the reference rule): the scale with the least squared error among the divisors, and its
    // nibbles.
    // The element (row r, column c) of a source is source[r · rowStride + c · columnStride]: the head's own layout
    // (rowStride = columns, columnStride = 1) or a block of the table's rows, one column a row (rowStride = 1, columnStride
    // = rows); `column` is the local column read, `j` the weight's column written.
    private static unsafe void Column(float* source, long rowStride, long columnStride, int column, int r0, int count, int j, int words, int g, uint[] packed, float[] scales,
        Span<float> w, Span<sbyte> q, Span<sbyte> best)
    {
        float extreme = 0f;
        for (int i = 0; i < count; i++)
        {
            w[i] = source[(r0 + i) * rowStride + column * columnStride];
            extreme = MathF.Abs(w[i]) > MathF.Abs(extreme) ? w[i] : extreme;
        }

        // Zero nibbles unless a scale is taken: a group no candidate fits (a weight that is not finite) has scale 0 and
        // zero nibbles, whatever the previous column held.
        float scale = 0f;
        best.Clear();
        if (extreme != 0f)
        {
            // Divisors t around -8 (the group's extreme maps near -8); for each, the least-squares scale of
            // the rounded values; keep the smallest squared error (t = -8 is the plain rule, never worse).
            double bestError = double.MaxValue;
            for (int step = -SearchSteps; step <= SearchSteps; step++)
            {
                float t = Divisor(step), inverse = t / extreme;
                double wq = 0, qq = 0;
                for (int i = 0; i < count; i++)
                {
                    q[i] = (sbyte)Math.Clamp((int)MathF.Round(w[i] * inverse), -8, 7);
                    wq += w[i] * q[i];
                    qq += q[i] * q[i];
                }

                if (qq == 0)
                {
                    continue;
                }

                float d = (float)(wq / qq);
                double error = 0;
                for (int i = 0; i < count; i++)
                {
                    double e = w[i] - d * q[i];
                    error += e * e;
                }

                if (error < bestError)
                {
                    (bestError, scale) = (error, d);
                    q[..count].CopyTo(best);
                }
            }
        }

        scales[g * words * 8 + j] = scale;
        for (int i = 0; i < count; i++)
        {
            packed[(r0 + i) * words + (j >> 3)] |= (uint)(best[i] & 15) << (4 * (j & 7));
        }
    }

    // Columns j..j+3 of a group in 128-bit vectors: every lane computes what Column computes for its column, in the same
    // order (float products, double sums over the rows in turn, round half to even, the same comparisons), so the nibbles
    // and scales are the same bits. False (nothing written) for a block the reference must answer: a value that is not
    // finite, or a group extreme so small that a divisor over it could leave float's range.
    private static unsafe bool Columns4(float* source, long rowStride, long columnStride, int column, int r0, int count, int j, int words, int g, uint[] packed, float[] scales,
        Span<Vector128<float>> wv, Span<Vector128<float>> qv)
    {
        var extreme = Vector128<float>.Zero;
        var finite = Vector128<float>.Zero;
        for (int i = 0; i < count; i++)
        {
            float* at = source + (r0 + i) * rowStride + column * columnStride;
            var w = columnStride == 1 ? Vector128.Load(at) : Vector128.Create(at[0], at[columnStride], at[2 * columnStride], at[3 * columnStride]);
            wv[i] = w;
            finite |= w - w;                                                        // 0 for finite values, NaN otherwise
            extreme = Vector128.ConditionalSelect(Vector128.GreaterThan(Vector128.Abs(w), Vector128.Abs(extreme)), w, extreme);
        }

        var zero = Vector128.Equals(extreme, Vector128<float>.Zero);
        if (!Vector128.EqualsAll(finite.AsInt32(), Vector128<int>.Zero)
            || !Vector128.EqualsAll((zero | Vector128.GreaterThanOrEqual(Vector128.Abs(extreme), Vector128.Create(VectorSmallest))).AsInt32(), Vector128<int>.AllBitsSet))
        {
            return false;
        }

        // A zero extreme divides by one here (its lane ends with scale 0 and zero nibbles, as the reference's).
        var divisor = Vector128.ConditionalSelect(zero, Vector128<float>.One, extreme);
        var bestLow = Vector128.Create(double.MaxValue);
        var bestHigh = Vector128.Create(double.MaxValue);
        var bestScale = Vector128<float>.Zero;
        var bestStep = Vector128.Create(int.MinValue);
        var low8 = Vector128.Create(-8);
        var high7 = Vector128.Create(7);
        for (int step = -SearchSteps; step <= SearchSteps; step++)
        {
            var inverse = Vector128.Create(Divisor(step)) / divisor;
            Vector128<double> wqLow = Vector128<double>.Zero, wqHigh = Vector128<double>.Zero;
            var qq = Vector128<int>.Zero;
            for (int i = 0; i < count; i++)
            {
                var qi = Vector128.Min(Vector128.Max(Vector128.ConvertToInt32(Vector128.Round(wv[i] * inverse)), low8), high7);
                var qf = Vector128.ConvertToSingle(qi);
                qv[i] = qf;
                var product = wv[i] * qf;
                wqLow += Vector128.WidenLower(product);
                wqHigh += Vector128.WidenUpper(product);
                qq += qi * qi;
            }

            var (qqLow, qqHigh) = (Vector128.ConvertToDouble(Vector128.WidenLower(qq)), Vector128.ConvertToDouble(Vector128.WidenUpper(qq)));
            var d = Vector128.Narrow(wqLow / qqLow, wqHigh / qqHigh);
            Vector128<double> errorLow = Vector128<double>.Zero, errorHigh = Vector128<double>.Zero;
            for (int i = 0; i < count; i++)
            {
                var e = wv[i] - d * qv[i];
                var (eLow, eHigh) = (Vector128.WidenLower(e), Vector128.WidenUpper(e));
                errorLow += eLow * eLow;
                errorHigh += eHigh * eHigh;
            }

            // A lane whose nibbles are all zero (qq 0) takes nothing, as the reference skips it.
            var takenLow = Vector128.LessThan(errorLow, bestLow) & ~Vector128.Equals(qqLow, Vector128<double>.Zero);
            var takenHigh = Vector128.LessThan(errorHigh, bestHigh) & ~Vector128.Equals(qqHigh, Vector128<double>.Zero);
            bestLow = Vector128.ConditionalSelect(takenLow, errorLow, bestLow);
            bestHigh = Vector128.ConditionalSelect(takenHigh, errorHigh, bestHigh);
            var taken = Vector128.Narrow(takenLow.AsInt64(), takenHigh.AsInt64());
            bestScale = Vector128.ConditionalSelect(taken.AsSingle(), d, bestScale);
            bestStep = Vector128.ConditionalSelect(taken, Vector128.Create(step), bestStep);
        }

        for (int lane = 0; lane < 4; lane++)
        {
            int written = j + lane, chosen = bestStep.GetElement(lane);
            bool none = zero.AsInt32().GetElement(lane) != 0 || chosen == int.MinValue;
            scales[g * words * 8 + written] = none ? 0f : bestScale.GetElement(lane);
            if (none)
            {
                continue;                                                           // zero nibbles
            }

            // The chosen divisor's nibbles, made again as the search made them.
            float inverse = Divisor(chosen) / extreme.GetElement(lane);
            for (int i = 0; i < count; i++)
            {
                int nibble = Math.Clamp((int)MathF.Round(wv[i].GetElement(lane) * inverse), -8, 7);
                packed[(r0 + i) * words + (written >> 3)] |= (uint)(nibble & 15) << (4 * (written & 7));
            }
        }

        return true;
    }

    /// <summary>The float weights these nibbles stand for, [rows, columns], on the same device.</summary>
    public override Tensor Dequantize()
    {
        var w = Tensor.Empty([Rows, Columns], Packed.Device, track: false);   // the kernel writes every value: not zeroed first
        DequantizeInto(w.Storage);
        return w;
    }

    /// <inheritdoc />
    public override void DequantizeInto(Storage destination) => Packed.Backend.Int4Dequantize(Packed.Storage, Scales.Storage, destination, Rows, Columns);

    /// <inheritdoc />
    public override bool ExpandColumns(int first, int count, Storage destination) =>
        PackedColumns.Expand(Packed, 8, Rows, Columns, first, count, destination, (packed, start, columns, dense) =>
        {
            // A scale per group of rows and column, for every column its words have room for.
            var scales = PackedColumns.Scales(Scales, (Rows + GroupSize - 1) / GroupSize, (Columns + 7) / 8 * 8, start, (columns + 7) / 8 * 8);
            try
            {
                Packed.Backend.Int4Dequantize(packed, scales, dense, Rows, columns);
            }
            finally
            {
                scales.Release();
            }
        });

    /// <inheritdoc />
    public override bool ExpandRows(int first, int count, Storage destination) =>
        PackedRows.Expand(Packed, 8, GroupSize, Rows, Columns, first, count, destination, (packed, start, rows, dense) =>
        {
            // The scales of those rows' groups, whole rows of the scales.
            int stride = (Columns + 7) / 8 * 8, groups = (rows + GroupSize - 1) / GroupSize;
            var backend = Packed.Backend;
            var scales = backend.Allocate(checked(groups * stride), zeroed: false);
            try
            {
                backend.Copy2D(Scales.Storage, checked(start / GroupSize * stride), stride, scales, 0, stride, groups, stride, accumulate: false);
                backend.Int4Dequantize(packed, scales, dense, rows, Columns);
            }
            finally
            {
                scales.Release();
            }
        });

    /// <inheritdoc />
    protected override void MoveTo(Device device, Func<Tensor, Device, Tensor> move)
    {
        Packed = move(Packed, device);
        Scales = move(Scales, device);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => [Packed, Scales];

    /// <inheritdoc />
    public override void Dispose()
    {
        Packed.Dispose();
        Scales.Dispose();
    }
}

/// <summary>
/// The bfloat16 weights of a <c>Linear</c> layer: each weight keeps float32's range with an 8-bit mantissa (about
/// 3 significant digits), in half the memory; decoding reads half the bytes of float32. Hugging Face checkpoints are
/// usually stored this way, so loading them as bfloat16 is exact. Created by <c>ModuleExtensions.ToBFloat16</c>
/// or when loading with bfloat16 weights; inputs, outputs, biases and LoRA adapters stay float32.
/// </summary>
public sealed class BFloat16Weight : PackedWeight, IKernelPackedWeight
{
    /// <inheritdoc />
    public override string Name => "bfloat16";

    /// <inheritdoc />
    public PackedFormat Format => PackedFormat.BFloat16;

    /// <inheritdoc />
    public override Device Device => Packed.Device;

    /// <inheritdoc />
    public Tensor PackedValues => Packed;

    /// <inheritdoc />
    public Tensor? ScaleValues => null;

    /// <summary>input [..., rows] · W → [..., columns], reading the bfloat16 values.</summary>
    public override Tensor MatMul(Tensor input) => input.MatMulBFloat16(this);

    /// <inheritdoc />
    public bool LowRankProducts => true;

    /// <inheritdoc />
    public bool Float8Copy => true;

    /// <inheritdoc />
    public bool ActivationInDownProjection => false;

    /// <inheritdoc />
    public bool TransposedProduct(Tensor g, Storage dx, int m, int k, int n, float beta, Storage? dt, Storage? a, int rank) =>
        g.Backend.BFloat16TransposedMatMul(g.Storage, Packed.Storage, dx, m, k, n, beta, dt, a, rank) || PackedProducts.Transposed(this, g, dx, m, beta, dt, a, rank);

    /// <inheritdoc />
    public override string Description => "bfloat16";

    /// <inheritdoc />
    public override string ShortName => "bf16";

    private BFloat16Weight(Tensor packed, int rows, int columns)
    {
        Packed = packed;
        Rows = rows;
        Columns = columns;
    }

    /// <summary>Input features (rows of the weight matrix).</summary>
    public override int Rows { get; }

    /// <summary>Output features (columns).</summary>
    public override int Columns { get; }

    /// <summary>Device memory used, in bytes.</summary>
    public override long Bytes => 4L * Packed.Size;

    /// <summary>The values, two per element along each row (rows padded to an even number of columns).</summary>
    public Tensor Packed { get; private set; }

    /// <summary>Rounds a float weight matrix [rows, columns] (on its device) to bfloat16.</summary>
    public static BFloat16Weight Convert(Tensor weight)
    {
        if (weight.Rank != 2)
        {
            throw new ArgumentException($"bfloat16 weights need a matrix, got {Tensor.FormatShape(weight.Shape)}.", nameof(weight));
        }

        int columns = weight.Shape[1];
        return FromRows(weight.Shape[0], columns, weight.Device, (first, _, rows) =>
        {
            weight.CopyTo(rows, checked(first * columns));                  // a block of rows at a time to the host
            return true;
        })!;
    }

    /// <summary>Rounds host values [rows, columns] to bfloat16 (to nearest, ties to even) and uploads only those.</summary>
    public static unsafe BFloat16Weight FromValues(ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        // The worker lambdas cannot capture a span: they read the pinned values through a pointer (no copy).
        fixed (float* pinned = values)
        {
            return FromValues(pinned, rows, columns, device);
        }
    }

    /// <summary>
    /// bfloat16 weights [rows, columns] whose bits <paramref name="write"/> puts in place: a checkpoint's stored bfloat16
    /// values copied as they are (through <see cref="CopyStoredBits"/>), which are the weights
    /// <see cref="FromValues(ReadOnlySpan{float}, int, int, Device)"/> makes from their float32 copies, bit for bit, without
    /// those copies. On the CPU the bits are written straight into the weights' memory; on another device into one host
    /// buffer of 16-bit values (half a float32 copy), uploaded once. On the deferred device (<see cref="DeferredTensors"/>)
    /// nothing is written now: <paramref name="write"/> is kept, and called when the weights move to a device.
    /// </summary>
    /// <param name="rows">Input features (rows of the weight matrix).</param>
    /// <param name="columns">Output features (columns).</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="write">
    /// Writes row r's <paramref name="columns"/> values at [r · stride] of the span it gets (stride, its second argument:
    /// the columns rounded up to an even number; the padding after each row is zeroed after it) and returns true; returns
    /// false when it wrote nothing (the source does not hold these bits), and then the memory is freed and the result is null.
    /// </param>
    public static BFloat16Weight? FromBits(int rows, int columns, Device device, Func<Span<ushort>, int, bool> write)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(write);
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        int stride = (columns + 1) / 2 * 2, count = checked(rows * stride);
        var packed = Tensor.Empty([count / 2], device, track: false);   // every value is written below: not zeroed first
        try
        {
            if (DeferredTensors.IsDeferred(packed))
            {
                string name = $"[{rows}, {columns}] weights in bfloat16";
                DeferredTensors.SetSource(packed, name, words =>
                {
                    if (!Written(MemoryMarshal.Cast<float, ushort>(words)))
                    {
                        throw new InvalidDataException($"The values of the {name} could not be read.");
                    }
                });
                return new BFloat16Weight(packed, rows, columns);
            }

            var host = packed.Storage as IHostStorage;                       // in host memory: the words are written in place
            ushort[]? staged = host is null ? GC.AllocateUninitializedArray<ushort>(count) : null;
            var bits = host is not null ? MemoryMarshal.Cast<float, ushort>(host.HostMemory) : staged.AsSpan();
            if (!Written(bits))
            {
                packed.Dispose();
                return null;
            }

            if (staged is not null)
            {
                packed.Load(MemoryMarshal.Cast<ushort, float>(staged.AsSpan()));
            }

            return new BFloat16Weight(packed, rows, columns);
        }
        catch
        {
            packed.Dispose();
            throw;
        }

        // The rows written, and the value after each odd one zeroed.
        bool Written(Span<ushort> bits)
        {
            if (!write(bits, stride))
            {
                return false;
            }

            if (stride != columns)
            {
                for (int r = 0; r < rows; r++)
                {
                    bits[r * stride + columns] = 0;
                }
            }

            return true;
        }
    }

    /// <summary>
    /// bfloat16 weights rounded from the float32 values of a matrix [rows, columns] that <paramref name="read"/> gives a
    /// block of rows at a time (a float32 or float16 checkpoint's tensor), so the matrix is never held as float32, nor its
    /// transpose: the weights [rows, columns], or [columns, rows] when <paramref name="transposed"/> (a tied head from its
    /// table), with the bits <see cref="FromValues(ReadOnlySpan{float}, int, int, Device)"/> makes from the whole matrix (or
    /// its transpose), value by value. Null when <paramref name="read"/> cannot read the first block (the source does not
    /// read part of a tensor). A block is a piece of <see cref="ComputeResources.WeightPieceBytes"/>; a device with memory of
    /// its own is given each as it is rounded, so its weights are not held on the host either.
    /// </summary>
    /// <param name="rows">The rows of the matrix read.</param>
    /// <param name="columns">Its columns.</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="read">
    /// Reads rows [first, first + count) row-major into the span it gets (its arguments: first, count, destination) and
    /// returns true; false when it cannot, which only the first block may answer.
    /// </param>
    /// <param name="transposed">Make the weights of the transpose, [columns, rows].</param>
    /// <exception cref="InvalidDataException">A block after the first could not be read.</exception>
    public static unsafe BFloat16Weight? FromRows(int rows, int columns, Device device, Func<int, int, Span<float>, bool> read, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(read);
        if (device.Type != DeviceType.Cpu && device.Backend.Kind != DeferredTensors.Kind && rows > 0 && columns > 0)
        {
            float[] values = [];
            try
            {
                return FromPieces(rows, columns, device, (first, count, rounded) =>
                {
                    if (values.Length < rounded.Length)
                    {
                        System.Buffers.ArrayPool<float>.Shared.Return(values);
                        values = [];
                        values = System.Buffers.ArrayPool<float>.Shared.Rent(rounded.Length);
                    }

                    if (!read(first, count, values.AsSpan(0, rounded.Length)))
                    {
                        return false;
                    }

                    fixed (ushort* to = rounded)
                    {
                        RoundRows(values, count, columns, to, columns);
                    }

                    return true;
                }, transposed, sizeof(float));
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(values);
            }
        }

        int block = Math.Min(Math.Max(1, rows), ComputeResources.WeightPieceRows((long)columns * sizeof(float), rows));
        return FromBits(transposed ? columns : rows, transposed ? rows : columns, device, (bits, stride) =>
        {
            // Rented by the call that fills them: on the deferred device that is when the weights are placed, after this returned.
            float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(checked(block * columns));
            ushort[] rounded = System.Buffers.ArrayPool<ushort>.Shared.Rent(transposed ? buffer.Length : 0);
            try
            {
                fixed (ushort* target = bits)
                {
                    ushort* pinned = target;
                    for (int r0 = 0; r0 < rows; r0 += block)
                    {
                        int n = Math.Min(block, rows - r0), start = r0;
                        if (!read(r0, n, buffer.AsSpan(0, n * columns)))
                        {
                            return r0 == 0 ? false : throw new InvalidDataException($"Rows [{r0}, {r0 + n}) of [{rows}, {columns}] could not be read after the rows before them.");
                        }

                        if (!transposed)
                        {
                            RoundRows(buffer, n, columns, pinned + (long)start * stride, stride);
                            continue;
                        }

                        fixed (ushort* turned = rounded)
                        {
                            RoundRows(buffer, n, columns, turned, columns);
                            Turn(turned, n, columns, pinned + start, stride);
                        }
                    }
                }

                return true;
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(buffer);
                System.Buffers.ArrayPool<ushort>.Shared.Return(rounded);
            }
        });
    }

    /// <summary>
    /// bfloat16 weights from the stored bfloat16 rows of a matrix [rows, columns], as <see cref="FromRows"/> makes them from
    /// float32 ones: neither widened nor rounded, and given to a device with memory of its own a piece of
    /// <see cref="ComputeResources.WeightPieceBytes"/> at a time. Null when <paramref name="read"/> cannot read the first block.
    /// </summary>
    /// <param name="rows">The rows of the matrix read.</param>
    /// <param name="columns">Its columns.</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="read">
    /// Copies the bits of rows [first, first + count) row-major into the span it gets, as <see cref="CopyStoredBits"/> does
    /// (its arguments: first, count, destination), and returns true; false when it cannot, which only the first block may answer.
    /// </param>
    /// <param name="transposed">Make the weights of the transpose, [columns, rows].</param>
    /// <exception cref="InvalidDataException">A block after the first could not be read.</exception>
    public static BFloat16Weight? FromStoredRows(int rows, int columns, Device device, Func<int, int, Span<ushort>, bool> read, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(read);
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        return rows == 0 || columns == 0
            ? FromBits(transposed ? columns : rows, transposed ? rows : columns, device, (_, _) => true)
            : FromPieces(rows, columns, device, read, transposed, sizeof(ushort));
    }

    // `n` rows of `columns` values rounded into rows of the result, each `stride` after the one before.
    private static unsafe void RoundRows(float[] values, int n, int columns, ushort* result, int stride)
    {
        nint to = (nint)result;
        HostParallel.For(n, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, columns)), (first, last) =>
        {
            for (int r = first; r < last; r++)
            {
                Abstraction.Devices.BFloat16Bits.Round(values.AsSpan(r * columns, columns), new Span<ushort>((ushort*)to + (long)r * stride, columns));
            }
        });
    }

    // `n` rows of `columns` 16-bit values as `columns` rows of the result, each `stride` after the one before: a tile of the rows
    // at a time, so the strided reads stay in cache.
    private static unsafe void Turn(ushort* values, int n, int columns, ushort* result, int stride)
    {
        nint from = (nint)values, to = (nint)result;
        int tile = Abstraction.Devices.Cpu.CpuTuning.TransposeSide;
        HostParallel.For(columns, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / n), (first, last) =>
        {
            for (int t = 0; t < n; t += tile)
            {
                int end = Math.Min(n, t + tile);
                for (int c = first; c < last; c++)
                {
                    ushort* row = (ushort*)to + (long)c * stride, column = (ushort*)from + c;
                    for (int r = t; r < end; r++)
                    {
                        row[r] = column[(long)r * columns];
                    }
                }
            }
        });
    }

    // The packed weights made a block of 16-bit rows at a time, each given to the device before the next is read. The blocks of
    // a transposed weight are pairs of its columns, whose words are copied between the others' on the device. `valueBytes`: of a
    // value where it is read, which the pieces are measured by.
    internal static unsafe BFloat16Weight? FromPieces(int rows, int columns, Device device, Func<int, int, Span<ushort>, bool> read, bool transposed, int valueBytes)
    {
        int height = transposed ? columns : rows, width = transposed ? rows : columns, stride = (width + 1) / 2 * 2;
        long rowBytes = (long)columns * sizeof(ushort);
        int block = Math.Min(rows, ComputeResources.WeightPieceRows((long)columns * valueBytes, rows));
        block = device.Backend.QueuedUploadBytes is { } most && most >= rowBytes ? (int)Math.Min(block, most / rowBytes) : block;
        block = transposed ? Math.Max(2, block / 2 * 2) : block;
        var packed = Tensor.Empty([checked(height * stride) / 2], device, track: false);
        bool placed = !transposed && stride == columns;                      // read as the packed rows lie
        float[] words = System.Buffers.ArrayPool<float>.Shared.Rent(checked((transposed ? columns * block : block * stride) / 2));
        ushort[] values = System.Buffers.ArrayPool<ushort>.Shared.Rent(placed ? 0 : checked(block * columns));
        Storage? part = null;                                                // a transposed block, before it is spread over the rows
        bool made = false;
        try
        {
            for (int first = 0; first < rows; first += block)
            {
                int n = Math.Min(block, rows - first), step = transposed ? (n + 1) / 2 * 2 : stride;
                var piece = words.AsSpan(0, (transposed ? columns : n) * step / 2);
                if (!read(first, n, placed ? MemoryMarshal.Cast<float, ushort>(piece) : values.AsSpan(0, n * columns)))
                {
                    return first == 0 ? null : throw new InvalidDataException($"Rows [{first}, {first + n}) of [{rows}, {columns}] could not be read after the rows before them.");
                }

                fixed (float* to = piece)
                fixed (ushort* from = values)
                {
                    ushort* target = (ushort*)to;
                    if (transposed)
                    {
                        Turn(from, n, columns, target, step);
                    }

                    for (int r = 0; !transposed && !placed && r < n; r++)
                    {
                        new ReadOnlySpan<ushort>(from + (long)r * columns, columns).CopyTo(new Span<ushort>(target + (long)r * step, columns));
                    }

                    int across = transposed ? n : columns;
                    for (int r = 0; across < step && r < (transposed ? columns : n); r++)
                    {
                        target[(long)r * step + across] = 0;                 // the padding of an odd row
                    }
                }

                if (!transposed)
                {
                    device.Backend.UploadRange(piece, packed.Storage, checked((int)((long)first * stride / 2)));
                    continue;
                }

                part ??= device.Backend.Allocate(checked(columns * block / 2), zeroed: false);
                device.Backend.UploadRange(piece, part, 0);
                device.Backend.Copy2D(part, 0, step / 2, packed.Storage, first / 2, stride / 2, columns, step / 2, accumulate: false);
            }

            made = true;
            return new BFloat16Weight(packed, height, width);
        }
        finally
        {
            part?.Release();
            System.Buffers.ArrayPool<ushort>.Shared.Return(values);
            System.Buffers.ArrayPool<float>.Shared.Return(words);
            if (!made)
            {
                packed.Dispose();
            }
        }
    }

    /// <summary>
    /// Copies stored bfloat16 values as the bits <see cref="FromValues(ReadOnlySpan{float}, int, int, Device)"/> gives their
    /// float32 copies: each value as it is, except that a NaN is made quiet, as rounding makes it. <paramref name="stored"/>
    /// and <paramref name="destination"/> may be the same memory.
    /// </summary>
    /// <param name="stored">The stored values' bits.</param>
    /// <param name="destination">At least as long as <paramref name="stored"/>.</param>
    public static void CopyStoredBits(ReadOnlySpan<ushort> stored, Span<ushort> destination)
    {
        if (destination.Length < stored.Length)
        {
            throw new ArgumentException($"{destination.Length} values cannot hold {stored.Length}.", nameof(destination));
        }

        // A widened bfloat16 value rounds back to itself (its low 16 bits are zero, so the rounding adds nothing to the
        // high half); a NaN keeps its bits with the quiet bit (0x40 of the high half) set, as BFloat16Bits.Round does.
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            var magnitude = new System.Numerics.Vector<ushort>(0x7FFF);
            var infinity = new System.Numerics.Vector<ushort>(0x7F80);
            var quiet = new System.Numerics.Vector<ushort>(0x40);
            for (; i <= stored.Length - System.Numerics.Vector<ushort>.Count; i += System.Numerics.Vector<ushort>.Count)
            {
                var v = new System.Numerics.Vector<ushort>(stored[i..]);
                (v | (System.Numerics.Vector.GreaterThan(v & magnitude, infinity) & quiet)).CopyTo(destination[i..]);
            }
        }

        for (; i < stored.Length; i++)
        {
            int v = stored[i];
            destination[i] = (ushort)((v & 0x7FFF) > 0x7F80 ? v | 0x40 : v);
        }
    }

    /// <summary>
    /// Room for bfloat16 values [rows, columns] on <paramref name="device"/>, allocated without computing anything, for
    /// loading stored values into (<c>Idrak.ModuleFiles.Load</c>).
    /// </summary>
    public static BFloat16Weight Empty(int rows, int columns, Device device)
    {
        int stride = (columns + 1) / 2 * 2;
        return new BFloat16Weight(Tensor.PersistentZeros([rows * stride / 2], device), rows, columns);
    }

    private static unsafe BFloat16Weight FromValues(float* source, int rows, int columns, Device device)
    {
        int stride = (columns + 1) / 2 * 2;
        var halves = new ushort[rows * stride];
        HostParallel.For(rows, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / Math.Max(1, columns)), (first, last) =>
        {
            for (int r = first; r < last; r++)
            {
                Abstraction.Devices.BFloat16Bits.Round(new ReadOnlySpan<float>(source + (long)r * columns, columns), halves.AsSpan(r * stride, columns));
            }
        });

        var packed = MemoryMarshal.Cast<ushort, float>(halves);
        return new BFloat16Weight(Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false), rows, columns);
    }

    /// <summary>A value's bfloat16 bits (round to nearest, ties to even; NaN stays NaN).</summary>
    internal static ushort Round(float value) => BFloat16Bits.Round(value);

    /// <summary>The float weights, [rows, columns], on the same device.</summary>
    public override Tensor Dequantize()
    {
        var w = Tensor.Empty([Rows, Columns], Packed.Device, track: false);   // the kernel writes every value: not zeroed first
        DequantizeInto(w.Storage);
        return w;
    }

    /// <inheritdoc />
    public override void DequantizeInto(Storage destination) => Packed.Backend.BFloat16Dequantize(Packed.Storage, destination, Rows, Columns);

    /// <inheritdoc />
    public override bool ExpandColumns(int first, int count, Storage destination) =>
        PackedColumns.Expand(Packed, 2, Rows, Columns, first, count, destination, (packed, _, columns, dense) => Packed.Backend.BFloat16Dequantize(packed, dense, Rows, columns));

    /// <inheritdoc />
    public override bool ExpandRows(int first, int count, Storage destination) =>
        PackedRows.Expand(Packed, 2, 1, Rows, Columns, first, count, destination, (packed, _, rows, dense) => Packed.Backend.BFloat16Dequantize(packed, dense, rows, Columns));

    /// <inheritdoc />
    protected override void MoveTo(Device device, Func<Tensor, Device, Tensor> move) => Packed = move(Packed, device);

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => [Packed];

    /// <inheritdoc />
    public override void Dispose() => Packed.Dispose();
}

/// <summary>
/// IEEE half-precision weights of a <c>Linear</c> layer, as a float16 checkpoint stores them (about 3 significant
/// digits, range ±65504), in half the memory of float32. Every product widens them exactly
/// (<c>Backend.Float16Dequantize</c>) and runs the float32 one, so the layer computes what a float32 layer holding the
/// checkpoint's values computes, bit for bit. Not an <see cref="IKernelPackedWeight"/>: the fused projections of the
/// built-in formats never see it, and every layer holding it runs <see cref="MatMul"/>, which only issues device work
/// (<see cref="IRecordable"/>). Two values per 32-bit
/// word along each row, as <see cref="BFloat16Weight"/> packs bfloat16.
/// </summary>
public sealed class Float16Weight : PackedWeight, IRecordable
{
    /// <summary>The format's name.</summary>
    public const string FormatName = "float16";

    private Float16Weight(Tensor packed, int rows, int columns)
    {
        Packed = packed;
        Rows = rows;
        Columns = columns;
    }

    /// <inheritdoc />
    public override string Name => FormatName;

    /// <inheritdoc />
    public override Device Device => Packed.Device;

    /// <inheritdoc />
    public override int Rows { get; }

    /// <inheritdoc />
    public override int Columns { get; }

    /// <inheritdoc />
    public override long Bytes => 4L * Packed.Size;

    /// <summary>The values, two per element along each row (rows padded to an even number of columns).</summary>
    public Tensor Packed { get; private set; }

    /// <summary>input [..., rows] · W → [..., columns]: the half values widened on the device, then the float32 product.</summary>
    public override Tensor MatMul(Tensor input) => input.MatMulFloat16(this);

    /// <summary>
    /// Rounds host values [rows, columns] to half precision (to nearest, ties to even: exact for values a float16
    /// checkpoint stores) and uploads only those.
    /// </summary>
    public static Float16Weight FromValues(ReadOnlySpan<float> values, int rows, int columns, Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (values.Length != rows * columns)
        {
            throw new ArgumentException($"{values.Length} values do not fill [{rows}, {columns}].", nameof(values));
        }

        int stride = (columns + 1) / 2 * 2;
        var halves = new ushort[rows * stride];
        for (int r = 0; r < rows; r++)
        {
            var row = values.Slice(r * columns, columns);
            var target = halves.AsSpan(r * stride, columns);
            for (int j = 0; j < columns; j++)
            {
                target[j] = BitConverter.HalfToUInt16Bits((Half)row[j]);
            }
        }

        var packed = MemoryMarshal.Cast<ushort, float>(halves);
        return new Float16Weight(Tensor.Persistent(packed, [packed.Length], device, requiresGrad: false), rows, columns);
    }

    /// <summary>Rounds a float weight matrix [rows, columns] (on its device) to half precision.</summary>
    public static Float16Weight Convert(Tensor weight)
    {
        ArgumentNullException.ThrowIfNull(weight);
        if (weight.Rank != 2)
        {
            throw new ArgumentException($"float16 weights need a matrix, got {Tensor.FormatShape(weight.Shape)}.", nameof(weight));
        }

        int columns = weight.Shape[1];
        return FromRows(weight.Shape[0], columns, weight.Device, (first, _, rows) =>
        {
            weight.CopyTo(rows, checked(first * columns));                  // a block of rows at a time to the host
            return true;
        })!;
    }

    /// <summary>
    /// Half-precision weights of a matrix [rows, columns] read a block of rows at a time, each rounded and given to the device
    /// before the next is read: the bits <see cref="FromValues"/> gives the matrix, which is never held as float32. Null when
    /// <paramref name="read"/> cannot read the first block.
    /// </summary>
    /// <param name="rows">The rows of the matrix read.</param>
    /// <param name="columns">Its columns.</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="read">Reads rows [first, first + count) row-major into the span it gets (its arguments: first, count, destination) and returns true; false when it cannot, which only the first block may answer.</param>
    /// <param name="transposed">Make the weights of the transpose, [columns, rows].</param>
    /// <exception cref="InvalidDataException">A block after the first could not be read.</exception>
    public static Float16Weight? FromRows(int rows, int columns, Device device, Func<int, int, Span<float>, bool> read, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(read);
        if (rows <= 0 || columns <= 0)
        {
            return transposed ? Empty(columns, rows, device) : Empty(rows, columns, device);
        }

        // The words lie as bfloat16's do, two values each; only the rounding differs.
        float[] values = [];
        try
        {
            return BFloat16Weight.FromPieces(rows, columns, device, (first, count, halves) =>
            {
                if (values.Length < halves.Length)
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(values);
                    values = [];
                    values = System.Buffers.ArrayPool<float>.Shared.Rent(halves.Length);
                }

                if (!read(first, count, values.AsSpan(0, halves.Length)))
                {
                    return false;
                }

                Round(values, halves, columns);
                return true;
            }, transposed, sizeof(float)) is { } made ? new Float16Weight(made.Packed, made.Rows, made.Columns) : null;
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(values);
        }
    }

    private static unsafe void Round(float[] values, Span<ushort> halves, int columns)
    {
        fixed (ushort* pinned = halves)
        {
            nint to = (nint)pinned;
            HostParallel.For(halves.Length / columns, Math.Max(1, Abstraction.Devices.Cpu.CpuTuning.ParallelElements / columns), (first, last) =>
            {
                for (int i = first * columns; i < last * columns; i++)
                {
                    ((ushort*)to)[i] = BitConverter.HalfToUInt16Bits((Half)values[i]);
                }
            });
        }
    }

    /// <summary>Room for half values [rows, columns] on <paramref name="device"/>, for loading stored values into.</summary>
    public static Float16Weight Empty(int rows, int columns, Device device)
    {
        int stride = (columns + 1) / 2 * 2;
        return new Float16Weight(Tensor.PersistentZeros([rows * stride / 2], device), rows, columns);
    }

    /// <summary>The float weights, [rows, columns], on the same device.</summary>
    public override Tensor Dequantize()
    {
        var w = Tensor.Empty([Rows, Columns], Packed.Device, track: false);   // the kernel writes every value: not zeroed first
        DequantizeInto(w.Storage);
        return w;
    }

    /// <inheritdoc />
    public override void DequantizeInto(Storage destination) => Packed.Backend.Float16Dequantize(Packed.Storage, destination, Rows, Columns);

    /// <inheritdoc />
    public override bool ExpandColumns(int first, int count, Storage destination) =>
        PackedColumns.Expand(Packed, 2, Rows, Columns, first, count, destination, (packed, _, columns, dense) => Packed.Backend.Float16Dequantize(packed, dense, Rows, columns));

    /// <inheritdoc />
    public override bool ExpandRows(int first, int count, Storage destination) =>
        PackedRows.Expand(Packed, 2, 1, Rows, Columns, first, count, destination, (packed, _, rows, dense) => Packed.Backend.Float16Dequantize(packed, dense, rows, Columns));

    /// <inheritdoc />
    protected override void MoveTo(Device device, Func<Tensor, Device, Tensor> move) => Packed = move(Packed, device);

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => [Packed];

    /// <inheritdoc />
    public override void Dispose() => Packed.Dispose();
}
