// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>The element type of a stored tensor.</summary>
public enum SafeTensorType
{
    /// <summary>32-bit float.</summary>
    F32,

    /// <summary>16-bit IEEE float.</summary>
    F16,

    /// <summary>bfloat16.</summary>
    BF16,

    /// <summary>8-bit float, 4 exponent and 3 mantissa bits, no infinities (OCP E4M3FN, PyTorch's float8_e4m3fn); read only.</summary>
    F8_E4M3,

    /// <summary>8-bit float, 5 exponent and 2 mantissa bits (OCP E5M2, PyTorch's float8_e5m2); read only.</summary>
    F8_E5M2,

    /// <summary>A signed byte: a weight quantized to int8, read with the scale stored beside it; read only.</summary>
    I8,

    /// <summary>
    /// A type registered in <see cref="SafeTensorTypes"/> that is none of the above: <see cref="SafeTensorInfo.ElementType"/>
    /// and <see cref="SafeTensorInfo.DType"/> say which. Written by its element type (<see cref="SafeTensorsWriter"/>).
    /// </summary>
    Other,
}

/// <summary>A tensor's entry in a safetensors file: its type, shape and byte range.</summary>
public sealed record SafeTensorInfo(string Name, SafeTensorType Type, int[] Shape, long Offset, long Length, string File)
{
    /// <summary>Number of elements.</summary>
    public long Count => Shape.Aggregate(1L, (a, b) => a * b);

    /// <summary>
    /// The element type the bytes are stored in, whole rows of the shape one after another: the one registered for
    /// <see cref="DType"/> (<see cref="SafeTensorTypes"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException"><see cref="Type"/> is <see cref="SafeTensorType.Other"/> and no element type was given.</exception>
    public ElementType ElementType
    {
        get => field ?? Type switch
        {
            SafeTensorType.F32 => ElementType.Float32,
            SafeTensorType.F16 => ElementType.Float16,
            SafeTensorType.BF16 => ElementType.BFloat16,
            SafeTensorType.F8_E4M3 => ElementType.Float8E4M3,
            SafeTensorType.F8_E5M2 => ElementType.Float8E5M2,
            SafeTensorType.I8 => ElementType.Int8,
            _ => throw new InvalidOperationException($"'{Name}' says no element type (SafeTensorInfo.ElementType)."),
        };
        init;
    }

    /// <summary>The type's name in the file's header ("BF16", or a name registered in <see cref="SafeTensorTypes"/>).</summary>
    public string DType { get => field ?? Type.ToString(); init; }

    /// <summary>
    /// Stored bytes per value: 4 (F32), 2 (F16, BF16), 1 (F8_E4M3, F8_E5M2, I8); 0 for a type whose values do not take whole
    /// bytes each (a block format, 4-bit codes: <see cref="ElementType.BitsPerValue"/>).
    /// </summary>
    public int BytesPerValue => ElementType is { BlockSize: 1 } type && type.BlockBits % 8 == 0 ? type.BlockBits / 8 : 0;

    // F32, F16 or BF16: read by the paths of their own.
    internal bool IsPlain => Type is SafeTensorType.F32 or SafeTensorType.F16 or SafeTensorType.BF16;
}

/// <summary>
/// Reads safetensors weights: one file, or a sharded checkpoint (<c>model.safetensors.index.json</c> naming the file of
/// each tensor). Tensors are read one at a time, straight from disk, and converted to float32, or, for bfloat16 ones, also
/// copied as their 16-bit values (<see cref="ReadBFloat16"/>). Tensors of integer or boolean types (buffers a checkpoint
/// may carry beside its weights, such as position ids) are left out (<see cref="LeftOut"/>), not refused. The types are
/// those of <see cref="SafeTensorTypes"/>, an app's among them: such a tensor reads as float32 through its element type's
/// decoder, and a matrix of whole blocks a row is handed out as stored too. A type nobody registered is refused.
/// </summary>
/// <remarks>
/// Quantized checkpoints: F8_E4M3 and F8_E5M2 tensors are read as their float values, and an I8 tensor with a scale beside
/// it as a quantized weight. A weight's scale, <c>{name}_scale_inv</c> (DeepSeek and Hugging Face fine-grained FP8) or
/// <c>{name}_scale</c> (compressed-tensors, FBGEMM), and its zero point <c>{name}_zero_point</c>, are applied as the weight
/// is read, value = (w − zero point) · scale in float32: one scale for the tensor, one per row, or one per block of rows and
/// columns (per matrix of a stacked [experts, rows, columns] weight). The block's size is config.json's
/// <c>quantization_config.weight_block_size</c> when it fits, else the smallest power of two the scale's shape gives (128 for
/// DeepSeek's), else rows / scale rows when they divide. Other names and layouts are registered in
/// <see cref="SafeTensorScales"/>, and any type but F32, F16, BF16 and the buffers' may have a scale. The scales, and the activation scales such a checkpoint carries
/// (<c>input_scale</c>, <c>k_scale</c>, …), are not among <see cref="Tensors"/>: see <see cref="QuantizationScales"/>.
/// </remarks>
public sealed class SafeTensorsReader : IDisposable, IBFloat16TensorStore, IStoredWeightStore, IMappedTensorStore
{
    // A matrix's bytes in its file: float32 as stored (on a little-endian machine), or a type kept as stored
    // (F8, I8 with its scale: StoredTypeOf), each a contiguous range of whole rows.
    StoredLocation? IMappedTensorStore.Locate(string name, out string? why)
    {
        why = null;
        if (!_tensors.TryGetValue(name, out var info) || info.Shape.Length != 2)
        {
            why = "not a matrix of the checkpoint";
            return null;
        }

        var type = info.Type == SafeTensorType.F32 ? (BitConverter.IsLittleEndian ? ElementType.Float32 : null) : ((IStoredWeightStore)this).StoredTypeOf(name);
        if (type is null || info.Length != type.ByteCount(info.Count))
        {
            why = info.Type == SafeTensorType.F32 ? "float32 stored little-endian, on a machine of the other byte order"
                : !info.IsPlain && !WeightEncoding.WholeRows(info.ElementType, info.Shape[1]) ? $"stored as {info.DType}, whose blocks run across its rows of {info.Shape[1]} values (widened at load)"
                : $"stored as {info.DType}, computed in float32 (widened at load)";
            return null;
        }

        return new StoredLocation(info.File, info.Offset, info.Length, type);
    }

    IEnumerable<string> ITensorStore.Names => _tensors.Keys;

    // A matrix of any type but F32, F16 and BF16 (an I8 one with its scale) is kept as stored when its rows are whole
    // blocks: read with the same decoder and the same (value − zero point) · scale as Read. A stacked weight's matrices take
    // their own grids: read.
    ElementType? IStoredWeightStore.StoredTypeOf(string name)
    {
        return !_tensors.TryGetValue(name, out var info) || info.Shape.Length != 2 || info.IsPlain
            || _scalings.TryGetValue(name, out var scaling) && scaling.PerMatrix || !WeightEncoding.WholeRows(info.ElementType, info.Shape[1])
            ? null : info.ElementType;
    }

    bool IStoredWeightStore.ReadStored(string name, Span<byte> destination)
    {
        if (((IStoredWeightStore)this).StoredTypeOf(name) is null || _tensors[name] is not { } info || destination.Length != info.Length)
        {
            return false;
        }

        ReadTimed(_files[info.File].SafeFileHandle, destination, info.Offset);
        return true;
    }

    Idrak.Abstraction.Formats.StoredScaling? IStoredWeightStore.ScalingOf(string name)
    {
        if (!_scalings.TryGetValue(name, out var scaling) || scaling.PerMatrix)
        {
            return null;
        }

        var (scales, zeros) = ScalesOf(scaling);
        return new Idrak.Abstraction.Formats.StoredScaling(scales, zeros, scaling.Layout);
    }

    int[] ITensorStore.ShapeOf(string name) => _tensors[name].Shape;

    WeightFormat? ITensorStore.FormatOf(string name) => _tensors[name].Type switch
    {
        SafeTensorType.F32 => WeightFormat.Float32,
        SafeTensorType.F16 => WeightFormat.Float16,
        SafeTensorType.BF16 => WeightFormat.BFloat16,
        _ => null,
    };

    private readonly Dictionary<string, SafeTensorInfo> _tensors = [];
    private readonly Dictionary<string, string> _leftOut = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Entry> _entries = new(StringComparer.Ordinal);       // every stored tensor, as listed
    private readonly Dictionary<string, Scaling> _scalings = new(StringComparer.Ordinal);    // a quantized weight's scale
    private readonly Dictionary<string, string> _scales = new(StringComparer.Ordinal);       // scale → what it scales
    private int[]? _blockSize;                                                               // config.json's weight_block_size
    private readonly Dictionary<string, FileStream> _files = [];
    private long _readTicks;                                            // Stopwatch ticks spent reading tensor bytes
    private long _bytesRead;                                            // bytes of tensor values read

    private SafeTensorsReader()
    {
    }

    /// <summary>The tensors, by name.</summary>
    public IReadOnlyDictionary<string, SafeTensorInfo> Tensors => _tensors;

    /// <summary>
    /// The tensors of integer or boolean types ("I64", "I32", "U8", "BOOL", ...), by name with their type: not weights
    /// (buffers such as position ids), so they are not among <see cref="Tensors"/> and are not read.
    /// </summary>
    public IReadOnlyDictionary<string, string> LeftOut => _leftOut;

    /// <summary>
    /// The scales of a quantized checkpoint, by name, with the weight each scales (applied when it is read), or
    /// "activations" for the scales of a layer's inputs or cached keys and values: not among <see cref="Tensors"/>.
    /// </summary>
    public IReadOnlyDictionary<string, string> QuantizationScales => _scales;

    /// <summary>Metadata of the files (the "__metadata__" entries), merged.</summary>
    public Dictionary<string, string> Metadata { get; } = [];

    /// <summary>
    /// Opens a .safetensors file, a sharded checkpoint's index (.index.json), or a folder containing either
    /// (model.safetensors or model.safetensors.index.json).
    /// </summary>
    public static SafeTensorsReader Open(string path)
    {
        if (Directory.Exists(path))
        {
            string index = Path.Combine(path, "model.safetensors.index.json"), single = Path.Combine(path, "model.safetensors");
            path = File.Exists(index) ? index : File.Exists(single) ? single
                : Directory.GetFiles(path, "*.safetensors") is [var only] ? only
                : throw new FileNotFoundException($"{path} has no model.safetensors, model.safetensors.index.json or single .safetensors file.");
        }

        var reader = new SafeTensorsReader();
        try
        {
            if (path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            {
                var map = JsonNode.Parse(File.ReadAllText(path))!["weight_map"]!.AsObject();
                string folder = Path.GetDirectoryName(Path.GetFullPath(path))!;
                foreach (var file in map.Select(p => (string)p.Value!).Distinct())
                {
                    reader.ReadHeader(Path.Combine(folder, file));
                }
            }
            else
            {
                reader.ReadHeader(path);
            }

            reader._blockSize = WeightBlockSize(Path.GetDirectoryName(Path.GetFullPath(path))!);
            reader.LinkScales();
            return reader;
        }
        catch
        {
            reader.Dispose();
            throw;
        }
    }

    /// <summary>Whether a tensor named <paramref name="name"/> exists.</summary>
    public bool Contains(string name) => _tensors.ContainsKey(name);

    /// <summary>The tensor <paramref name="name"/> as float32 values (row-major, as stored).</summary>
    public float[] Read(string name)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        // Positional reads (no shared stream position, so tensors can be read concurrently) straight into the result:
        // float32 bytes land in place; 16-bit types are widened chunk by chunk through one pooled buffer.
        int count = checked((int)info.Count);
        var handle = _files[info.File].SafeFileHandle;
        var values = GC.AllocateUninitializedArray<float>(count);
        if (!info.IsPlain)
        {
            ReadTyped(info, 0, values);
            return values;
        }

        if (info.Type == SafeTensorType.F32 && BitConverter.IsLittleEndian)
        {
            ReadTimed(handle, MemoryMarshal.AsBytes(values.AsSpan()), info.Offset);
            return values;
        }

        const int ChunkValues = 1 << 22;                                            // 8 MB of 16-bit values
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Min(info.Length, 2L * ChunkValues));
        try
        {
            for (int first = 0; first < count; first += ChunkValues)
            {
                int n = Math.Min(ChunkValues, count - first);
                int width = info.Type == SafeTensorType.F32 ? 4 : 2;
                ReadTimed(handle, buffer.AsSpan(0, n * width), info.Offset + (long)first * width);
                DecodeInto(buffer, info.Type, values, first, n);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }

        return values;
    }

    /// <inheritdoc cref="ITensorStore.ReadRows"/>
    /// <remarks>The rows' byte range alone is read (positional reads, chunks of 8 MB widened in place for 16-bit types).</remarks>
    public bool ReadRows(string name, int first, int count, Span<float> destination)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        if (info.Shape.Length == 0)
        {
            return false;
        }

        long rowValues = info.Count / Math.Max(1, info.Shape[0]);
        if (first < 0 || count < 0 || first + count > info.Shape[0] || destination.Length < rowValues * count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' [{string.Join(", ", info.Shape)}] into {destination.Length} values.");
        }

        int values = checked((int)(rowValues * count));
        if (!info.IsPlain)
        {
            ReadTyped(info, first * rowValues, destination[..values]);
            return true;
        }

        int width = info.BytesPerValue;
        long offset = info.Offset + first * rowValues * width;
        var handle = _files[info.File].SafeFileHandle;
        if (info.Type == SafeTensorType.F32 && BitConverter.IsLittleEndian)
        {
            ReadTimed(handle, MemoryMarshal.AsBytes(destination[..values]), offset);
            return true;
        }

        const int ChunkValues = 1 << 22;                                            // 8 MB of 16-bit values
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Min(values, ChunkValues) * width);
        try
        {
            for (int at = 0; at < values; at += ChunkValues)
            {
                int n = Math.Min(ChunkValues, values - at);
                ReadTimed(handle, buffer.AsSpan(0, n * width), offset + (long)at * width);
                Widen(buffer.AsSpan(0, n * width), info.Type, destination.Slice(at, n));
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }

        return true;
    }

    /// <inheritdoc cref="ITensorStore.IdentityOf"/>
    /// <remarks>The file's full path, its size and time of last change (UTC ticks), and the tensor's byte range and type in it.</remarks>
    public string? IdentityOf(string name)
    {
        if (!_tensors.TryGetValue(name, out var info))
        {
            return null;
        }

        var file = new FileInfo(info.File);
        string identity = string.Create(CultureInfo.InvariantCulture, $"safetensors|{file.FullName}|{file.Length}|{file.LastWriteTimeUtc.Ticks}|{info.Offset}|{info.Length}|{info.DType}");
        if (info.Type == SafeTensorType.Other)
        {
            var type = info.ElementType;                                    // a registered type: the same name may be registered with another block
            identity += string.Create(CultureInfo.InvariantCulture, $"|{type.Name}|{type.BlockSize}|{type.BlockBits}");
        }

        if (_scalings.TryGetValue(name, out var scaling))
        {
            // The scale (and zero point) change the values too: their files and byte ranges are part of the identity.
            foreach (var entry in new[] { scaling.Scale, scaling.Zero })
            {
                if (entry is not null)
                {
                    var of = new FileInfo(entry.File);
                    identity += string.Create(CultureInfo.InvariantCulture, $"|{entry.Name}|{of.FullName}|{of.Length}|{of.LastWriteTimeUtc.Ticks}|{entry.Offset}|{entry.Length}|{entry.DType.Name}");
                }
            }
        }

        return identity;
    }

    // Widens stored values into float32 (a span: the rows' destination).
    private static void Widen(ReadOnlySpan<byte> bytes, SafeTensorType type, Span<float> values)
    {
        switch (type)
        {
            case SafeTensorType.F32:
                StoredFloats.ReadFloat32(bytes, values);
                break;
            case SafeTensorType.F16:
                StoredFloats.WidenFloat16(bytes, values);
                break;
            default:
                StoredFloats.WidenBFloat16(bytes, values);
                break;
        }
    }

    /// <inheritdoc cref="ITensorStore.SameValues"/>
    /// <remarks>
    /// Both tensors are read and widened a chunk at a time (1M values each, through pooled buffers) and compared chunk by
    /// chunk: the memory is a few chunks whatever the tensors' size, and the reading stops at the first chunk that differs.
    /// </remarks>
    public bool SameValues(string first, string second)
    {
        var a = _tensors.TryGetValue(first, out var t1) ? t1 : throw Missing(first);
        var b = _tensors.TryGetValue(second, out var t2) ? t2 : throw Missing(second);
        if (!a.Shape.AsSpan().SequenceEqual(b.Shape))
        {
            return false;
        }

        const int ChunkValues = 1 << 20;
        long count = a.Count;
        if (!a.IsPlain || !b.IsPlain)
        {
            return SameTypedValues(a, b, count, (int)Math.Min(count, ChunkValues));
        }

        int chunk = (int)Math.Min(count, ChunkValues);
        int widthA = a.BytesPerValue, widthB = b.BytesPerValue;
        byte[] bytesA = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Max(1, chunk * widthA));
        byte[] bytesB = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Max(1, chunk * widthB));
        float[] valuesA = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        float[] valuesB = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        try
        {
            var handleA = _files[a.File].SafeFileHandle;
            var handleB = _files[b.File].SafeFileHandle;
            for (long start = 0; start < count; start += ChunkValues)
            {
                int n = (int)Math.Min(ChunkValues, count - start);
                ReadTimed(handleA, bytesA.AsSpan(0, n * widthA), a.Offset + start * widthA);
                ReadTimed(handleB, bytesB.AsSpan(0, n * widthB), b.Offset + start * widthB);
                DecodeInto(bytesA, a.Type, valuesA, 0, n);
                DecodeInto(bytesB, b.Type, valuesB, 0, n);
                if (!valuesA.AsSpan(0, n).SequenceEqual(valuesB.AsSpan(0, n)))
                {
                    return false;
                }
            }

            return true;
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytesA);
            System.Buffers.ArrayPool<byte>.Shared.Return(bytesB);
            System.Buffers.ArrayPool<float>.Shared.Return(valuesA);
            System.Buffers.ArrayPool<float>.Shared.Return(valuesB);
        }
    }

    // SameValues where a tensor is of another type (decoded, scaled): the same chunks, each through ReadRange.
    private bool SameTypedValues(SafeTensorInfo a, SafeTensorInfo b, long count, int chunk)
    {
        float[] valuesA = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        float[] valuesB = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        try
        {
            for (long start = 0; start < count; start += chunk)
            {
                int n = (int)Math.Min(chunk, count - start);
                ReadRange(a, start, valuesA.AsSpan(0, n));
                ReadRange(b, start, valuesB.AsSpan(0, n));
                if (!valuesA.AsSpan(0, n).SequenceEqual(valuesB.AsSpan(0, n)))
                {
                    return false;
                }
            }

            return true;
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(valuesA);
            System.Buffers.ArrayPool<float>.Shared.Return(valuesB);
        }
    }

    /// <summary>The 2-D tensor <paramref name="name"/> [rows, columns] as float32 values transposed to [columns, rows].</summary>
    public float[] ReadTransposed(string name)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        if (info.Shape.Length != 2)
        {
            throw new ArgumentException($"'{name}' is [{string.Join(", ", info.Shape)}], not a matrix.", nameof(name));
        }

        if (!BitConverter.IsLittleEndian || !info.IsPlain)
        {
            return Idrak.Abstraction.Devices.HostParallel.Transpose(Read(name), info.Shape[0], info.Shape[1]);
        }

        // Chunks of stored rows are read through one pooled buffer and scattered, widened, into the transposed result.
        int rows = info.Shape[0], columns = info.Shape[1], width = info.BytesPerValue;
        var handle = _files[info.File].SafeFileHandle;
        var values = GC.AllocateUninitializedArray<float>(checked(rows * columns));
        int chunkRows = Math.Max(1, (1 << 22) / Math.Max(1, columns));
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Max(1, (int)Math.Min(info.Length, (long)chunkRows * columns * width)));
        try
        {
            for (int r0 = 0; r0 < rows; r0 += chunkRows)
            {
                int n = Math.Min(chunkRows, rows - r0), first = r0;
                ReadTimed(handle, buffer.AsSpan(0, n * columns * width), info.Offset + (long)r0 * columns * width);
                var type = info.Type;
                Idrak.Abstraction.Devices.HostParallel.For(columns, Math.Max(1, (1 << 14) / n), (c0, c1) =>
                {
                    const int Tile = 64;
                    for (int t0 = 0; t0 < n; t0 += Tile)
                    {
                        int t1 = Math.Min(n, t0 + Tile);
                        for (int c = c0; c < c1; c++)
                        {
                            var column = values.AsSpan(c * rows + first, n);
                            switch (type)
                            {
                                case SafeTensorType.F32:
                                    var floats = MemoryMarshal.Cast<byte, float>(buffer.AsSpan(0, n * columns * 4));
                                    for (int r = t0; r < t1; r++)
                                    {
                                        column[r] = floats[r * columns + c];
                                    }

                                    break;
                                case SafeTensorType.F16:
                                    var halves = MemoryMarshal.Cast<byte, Half>(buffer.AsSpan(0, n * columns * 2));
                                    for (int r = t0; r < t1; r++)
                                    {
                                        column[r] = (float)halves[r * columns + c];
                                    }

                                    break;
                                default:
                                    var bits = MemoryMarshal.Cast<byte, ushort>(buffer.AsSpan(0, n * columns * 2));
                                    var target = MemoryMarshal.Cast<float, uint>(column);
                                    for (int r = t0; r < t1; r++)
                                    {
                                        target[r] = (uint)bits[r * columns + c] << 16;
                                    }

                                    break;
                            }
                        }
                    }
                });
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }

        return values;
    }

    /// <inheritdoc cref="IBFloat16TensorStore.ReadBFloat16"/>
    /// <exception cref="ArgumentException">The tensor is not a matrix, or the destination or stride cannot hold the result.</exception>
    public unsafe bool ReadBFloat16(string name, bool transposed, Span<ushort> destination, int stride)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"No tensor named '{name}'.");
        if (info.Type != SafeTensorType.BF16 || !BitConverter.IsLittleEndian)
        {
            return false;
        }

        if (info.Shape.Length != 2)
        {
            throw new ArgumentException($"'{name}' is [{string.Join(", ", info.Shape)}], not a matrix.", nameof(name));
        }

        int rows = info.Shape[0], columns = info.Shape[1];
        int resultRows = transposed ? columns : rows, resultColumns = transposed ? rows : columns;
        if (stride < resultColumns)
        {
            throw new ArgumentOutOfRangeException(nameof(stride), stride, $"A row of the result holds {resultColumns} values.");
        }

        if (resultRows > 0 && destination.Length < (long)(resultRows - 1) * stride + resultColumns)
        {
            throw new ArgumentException($"{destination.Length} values cannot hold {resultRows} rows of {resultColumns} at a stride of {stride}.", nameof(destination));
        }

        if (rows == 0 || columns == 0)
        {
            return true;
        }

        // Chunks of stored rows are read through one pooled buffer and copied (or scattered, transposed) into the result
        // as 16-bit values: the stored order is never held whole, and nothing is widened to float32 and rounded back.
        var handle = _files[info.File].SafeFileHandle;
        int chunkRows = Math.Max(1, (1 << 22) / columns);                              // 8 MB of 16-bit values
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Min(info.Length, (long)chunkRows * columns * 2));
        try
        {
            fixed (ushort* result = destination)
            {
                for (int r0 = 0; r0 < rows; r0 += chunkRows)
                {
                    int n = Math.Min(chunkRows, rows - r0);
                    ReadTimed(handle, buffer.AsSpan(0, n * columns * 2), info.Offset + (long)r0 * columns * 2);
                    PlaceBFloat16(buffer, n, columns, result, r0, stride, transposed);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }

        return true;
    }

    /// <summary>The time spent reading tensor bytes from the files so far (all threads together).</summary>
    public TimeSpan ReadTime => Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _readTicks));

    TimeSpan? ITensorStore.ReadTime => ReadTime;

    // n stored rows of `columns` bfloat16 values from the start of buffer, stored rows first.. of the tensor, into the
    // result: as its rows first.. (each at its stride), or transposed, as columns first.. of every result row. Every value
    // goes through CopyStoredBits (a NaN made quiet, as rounding its float32 copy does), in parallel over rows or columns.
    private static unsafe void PlaceBFloat16(byte[] buffer, int n, int columns, ushort* result, int first, int stride, bool transposed)
    {
        if (!transposed)
        {
            Idrak.Abstraction.Devices.HostParallel.For(n, Math.Max(1, (1 << 16) / columns), (r0, r1) =>
            {
                var bits = MemoryMarshal.Cast<byte, ushort>(buffer.AsSpan(0, n * columns * 2));
                for (int r = r0; r < r1; r++)
                {
                    BFloat16Weight.CopyStoredBits(bits.Slice(r * columns, columns), new Span<ushort>(result + (long)(first + r) * stride, columns));
                }
            });
            return;
        }

        // NaNs made quiet in place, then each result row (a stored column) gets the chunk's n values, tiles of stored rows
        // at a time so the strided reads stay in cache, as ReadTransposed scatters.
        Idrak.Abstraction.Devices.HostParallel.For(n * columns, 1 << 16, (i0, i1) =>
        {
            var bits = MemoryMarshal.Cast<byte, ushort>(buffer.AsSpan(i0 * 2, (i1 - i0) * 2));
            BFloat16Weight.CopyStoredBits(bits, bits);
        });
        Idrak.Abstraction.Devices.HostParallel.For(columns, Math.Max(1, (1 << 14) / n), (c0, c1) =>
        {
            var bits = MemoryMarshal.Cast<byte, ushort>(buffer.AsSpan(0, n * columns * 2));
            const int Tile = 64;
            for (int t0 = 0; t0 < n; t0 += Tile)
            {
                int t1 = Math.Min(n, t0 + Tile);
                for (int c = c0; c < c1; c++)
                {
                    ushort* row = result + (long)c * stride + first;
                    for (int r = t0; r < t1; r++)
                    {
                        row[r] = bits[r * columns + c];
                    }
                }
            }
        });
    }

    // ReadAt, its time added to ReadTime (tensors may be read on several threads at once).
    private void ReadTimed(Microsoft.Win32.SafeHandles.SafeFileHandle handle, Span<byte> destination, long offset)
    {
        long start = Stopwatch.GetTimestamp();
        ReadAt(handle, destination, offset);
        Interlocked.Add(ref _readTicks, Stopwatch.GetTimestamp() - start);
        Interlocked.Add(ref _bytesRead, destination.Length);
    }

    /// <summary>The bytes of tensor values read from the files so far (each tensor's own byte range only).</summary>
    public long BytesRead => Interlocked.Read(ref _bytesRead);

    long? ITensorStore.BytesRead => BytesRead;

    private static void ReadAt(Microsoft.Win32.SafeHandles.SafeFileHandle handle, Span<byte> destination, long offset)
    {
        while (!destination.IsEmpty)
        {
            int read = RandomAccess.Read(handle, destination, offset);
            if (read <= 0)
            {
                throw new EndOfStreamException("The safetensors file ends before the tensor data.");
            }

            destination = destination[read..];
            offset += read;
        }
    }

    private void ReadHeader(string file)
    {
        var stream = File.OpenRead(file);
        _files[file] = stream;
        Span<byte> size = stackalloc byte[8];
        stream.ReadExactly(size);
        long headerLength = BinaryPrimitives.ReadInt64LittleEndian(size);
        if (headerLength <= 0 || headerLength > 100_000_000)
        {
            throw new InvalidDataException($"{file} is not a safetensors file (header size {headerLength}).");
        }

        var header = new byte[headerLength];
        stream.ReadExactly(header);
        long dataStart = 8 + headerLength;
        foreach (var (name, node) in JsonNode.Parse(header)!.AsObject())
        {
            if (name == "__metadata__")
            {
                foreach (var (key, value) in node!.AsObject())
                {
                    Metadata[key] = value?.ToString() ?? "";
                }

                continue;
            }

            string dtype = (string)node!["dtype"]!;
            int[] shape = [.. node["shape"]!.AsArray().Select(d => (int)d!)];
            var offsets = node["data_offsets"]!.AsArray();
            long begin = (long)offsets[0]!, end = (long)offsets[1]!;
            var type = SafeTensorTypes.Find(dtype) ?? throw SafeTensorTypes.Refused(dtype, name, file);
            var entry = new Entry(name, type, shape, dataStart + begin, end - begin, file);
            _entries[name] = entry;
            if (type.Use != SafeTensorUse.Weight)
            {
                _leftOut[name] = dtype;                                     // a buffer (position ids, a mask), not a weight; an
                continue;                                                   // I8 with a scale becomes one in LinkScales
            }

            _tensors[name] = Weight(entry);
        }
    }

    // A stored tensor as the header lists it (scales and zero points are read from these).
    private sealed record Entry(string Name, SafeTensorDType DType, int[] Shape, long Offset, long Length, string File);

    // The entry as a weight, its bytes checked to be its shape's in its type.
    private static SafeTensorInfo Weight(Entry entry)
    {
        var type = entry.DType.Type;
        var info = new SafeTensorInfo(entry.Name, TypeOf(type), entry.Shape, entry.Offset, entry.Length, entry.File) { ElementType = type, DType = entry.DType.Name };
        long count = info.Count;
        if (count < 0 || count % type.BlockSize != 0)
        {
            throw new InvalidDataException($"Tensor '{entry.Name}' in {entry.File} is {entry.DType.Name} [{string.Join(", ", entry.Shape)}]: {count} values are not whole blocks of {type.BlockSize}.");
        }

        if (type.ByteCount(count) != entry.Length)
        {
            throw new InvalidDataException($"Tensor '{entry.Name}' in {entry.File} is {entry.DType.Name} [{string.Join(", ", entry.Shape)}], {type.ByteCount(count)} bytes; the file gives it {entry.Length}.");
        }

        return info;
    }

    private static SafeTensorType TypeOf(ElementType type) =>
        ReferenceEquals(type, ElementType.Float32) ? SafeTensorType.F32
        : ReferenceEquals(type, ElementType.Float16) ? SafeTensorType.F16
        : ReferenceEquals(type, ElementType.BFloat16) ? SafeTensorType.BF16
        : ReferenceEquals(type, ElementType.Float8E4M3) ? SafeTensorType.F8_E4M3
        : ReferenceEquals(type, ElementType.Float8E5M2) ? SafeTensorType.F8_E5M2
        : ReferenceEquals(type, ElementType.Int8) ? SafeTensorType.I8
        : SafeTensorType.Other;

    // A quantized weight's scale (and zero point) and which scale each value of a [rows, columns] matrix takes
    // (scalesPerMatrix: a stacked weight whose matrices have grids of their own, one after another). Values read on first use.
    private sealed class Scaling(Entry scale, Entry? zero, bool reciprocal, int rows, int columns, SafeTensorScaleLayout layout)
    {
        // Which scale each value of one matrix takes, as Apply finds it; a stacked weight's are per matrix.
        public StoredScales Layout => layout.Blocks;

        public bool PerMatrix => layout.ScalesPerMatrix > 0;

        public bool Reciprocal => reciprocal;

        public Entry Scale => scale;

        public Entry? Zero => zero;

        public float[]? ScaleValues;

        public float[]? ZeroValues;

        // values (the weight's values first.. first + values.Length) = (values − zero) · scale, in float32: a run of values
        // with one scale at a time, on every thread for a large part.
        public unsafe void Apply(long first, Span<float> values, float[] s, float[]? z)
        {
            int count = values.Length;
            fixed (float* pinned = values)
            {
                nint at = (nint)pinned;                                       // the workers cannot capture the span
                HostParallel.For(count, 1 << 16, (lo, hi) => Part(first + lo, new Span<float>((float*)at + lo, hi - lo), s, z));
            }
        }

        private void Part(long first, Span<float> values, float[] s, float[]? z)
        {
            var (blockRows, blockColumns, scaleColumns) = layout.Blocks;
            for (int k = 0; k < values.Length;)
            {
                long v = first + k, row = v / columns;
                int c = (int)(v % columns), r = (int)(row % rows), block = c / blockColumns;
                long i = row / rows * layout.ScalesPerMatrix + (long)(r / blockRows) * scaleColumns + block;
                int end = (int)Math.Min(columns, (block + 1L) * blockColumns), n = Math.Min(end - c, values.Length - k);
                WeightEncoding.Scale(values.Slice(k, n), s[i], z?[i]);
                k += n;
            }
        }
    }

    // config.json's quantization_config.weight_block_size beside the checkpoint ([rows, columns]), or null.
    private static int[]? WeightBlockSize(string folder)
    {
        string config = Path.Combine(folder, "config.json");
        if (!File.Exists(config))
        {
            return null;
        }

        try
        {
            return JsonNode.Parse(File.ReadAllText(config))?["quantization_config"]?["weight_block_size"] is JsonArray { Count: 2 } size
                ? [(int)size[0]!, (int)size[1]!]
                : null;
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException)
        {
            return null;                                                    // the model's loader reports a broken config
        }
    }

    // Each weight's scale and zero point, found by the names of the registered conventions (SafeTensorScales) once every
    // file's header is read (a shard may hold a scale apart from its weight): any type but the plain floats and the buffers'
    // may have one, and an I8 tensor with a scale becomes a weight. The scales leave Tensors and LeftOut.
    private void LinkScales()
    {
        var conventions = SafeTensorScales.All;
        bool quantized = false;
        foreach (var entry in _entries.Values.ToList())
        {
            if (entry.DType.Use == SafeTensorUse.Buffer || WeightEncoding.PlainFormat(entry.DType.Type) is not null)
            {
                continue;
            }

            SafeTensorScaleConvention? convention = null;
            Entry? scale = null;
            foreach (var asked in conventions)
            {
                scale = Find(asked.ScaleName(entry.Name));
                if (scale is not null)
                {
                    convention = asked;
                    break;
                }
            }

            if (scale is null || convention is null)
            {
                continue;                                                   // F8: its values; I8: a buffer, left out
            }

            if (entry.DType.Use == SafeTensorUse.ScaledWeight)
            {
                _leftOut.Remove(entry.Name);
                _tensors[entry.Name] = Weight(entry);
            }

            var zero = Find(convention.ZeroPointName?.Invoke(entry.Name));
            _scalings[entry.Name] = Link(convention, entry, scale, zero);
            foreach (var part in new[] { scale, zero })
            {
                if (part is not null)
                {
                    _tensors.Remove(part.Name);
                    _leftOut.Remove(part.Name);
                    _scales[part.Name] = entry.Name;
                }
            }

            quantized = true;
        }

        quantized |= _tensors.Values.Any(t => !t.IsPlain);
        if (quantized)
        {
            string[] activations = [.. conventions.SelectMany(c => c.ActivationSuffixes).Distinct(StringComparer.Ordinal)];
            foreach (var name in _entries.Keys.Where(n => activations.Any(s => n.EndsWith(s, StringComparison.Ordinal))))
            {
                _tensors.Remove(name);
                _leftOut.Remove(name);
                _scales[name] = "activations";
            }
        }

        Entry? Find(string? name) => name is not null && _entries.TryGetValue(name, out var found) && !_scales.ContainsKey(name) ? found : null;
    }

    // Where a weight's values find their scale, as its convention lays it out, checked to cover the weight.
    private Scaling Link(SafeTensorScaleConvention convention, Entry weight, Entry scale, Entry? zero)
    {
        int rank = weight.Shape.Length;
        int columns = rank == 0 ? 1 : weight.Shape[^1], rows = rank >= 2 ? weight.Shape[^2] : 1;
        long scales = Values(scale.Shape);
        if (zero is not null && Values(zero.Shape) != scales)
        {
            throw Unfit(weight, $"a zero point of [{string.Join(", ", zero.Shape)}] beside a scale of [{string.Join(", ", scale.Shape)}]");
        }

        if (convention.Layout is null)
        {
            return new Scaling(scale, zero, convention.Reciprocal, rows, columns, Geometry(weight, scale, rows, columns, scales));
        }

        string shapes = $"a scale of [{string.Join(", ", scale.Shape)}] for a weight of [{string.Join(", ", weight.Shape)}]";
        var layout = convention.Layout(new SafeTensorScaleShapes(weight.Shape, scale.Shape, zero?.Shape, _blockSize))
            ?? throw new NotSupportedException($"The quantized weight '{weight.Name}' ({weight.DType.Name}) in {weight.File} has {shapes}, which the scale convention '{convention.Name}' does not lay out.");
        long values = Values(weight.Shape), matrix = (long)rows * columns, matrices = matrix == 0 ? 0 : values / matrix;
        var blocks = layout.Blocks;
        bool shaped = blocks.BlockRows > 0 && blocks.BlockColumns > 0 && blocks.ScaleColumns > 0 && layout.ScalesPerMatrix >= 0;
        long needed = !shaped || matrix == 0 ? 0 : (long)((rows - 1) / blocks.BlockRows) * blocks.ScaleColumns + (columns - 1) / blocks.BlockColumns + 1;
        if (!shaped || needed > (layout.ScalesPerMatrix > 0 ? layout.ScalesPerMatrix : scales) || layout.ScalesPerMatrix * matrices > scales)
        {
            throw new InvalidDataException($"The scale convention '{convention.Name}' lays out {shapes} ('{weight.Name}' in {weight.File}) in blocks of [{blocks.BlockRows}, {blocks.BlockColumns}], "
                + $"{blocks.ScaleColumns} a row and {layout.ScalesPerMatrix} a matrix: its {scales} scales do not cover the weight.");
        }

        return new Scaling(scale, zero, convention.Reciprocal, rows, columns, layout);
    }

    private static long Values(int[] shape) => shape.Aggregate(1L, (x, y) => x * y);

    private static NotSupportedException Unfit(Entry weight, string what) => new($"The quantized weight '{weight.Name}' ({weight.DType.Name}) in {weight.File} has {what}: "
        + "one scale, one per row, or one per block of rows and columns are supported (config.json's quantization_config.weight_block_size names the block), "
        + "and other layouts by a convention registered with SafeTensorScales.Register.");

    // The library's layout: one scale for the tensor, one per row ([rows] or [rows, 1] of a matrix), or a grid of blocks per
    // matrix (the scale's leading dimensions the weight's).
    private SafeTensorScaleLayout Geometry(Entry weight, Entry scale, int rows, int columns, long scales)
    {
        int rank = weight.Shape.Length;
        int a, b;
        bool perMatrix = false;
        if (scales == 1)
        {
            (a, b) = (1, 1);
        }
        else if (rank == 2 && scale.Shape.Length == 1 && scale.Shape[0] == rows)
        {
            (a, b) = (rows, 1);
        }
        else if (rank >= 2 && scale.Shape.Length == rank && scale.Shape.AsSpan(0, rank - 2).SequenceEqual(weight.Shape.AsSpan(0, rank - 2)))
        {
            (a, b) = (scale.Shape[^2], scale.Shape[^1]);
            perMatrix = rank > 2;
        }
        else
        {
            throw Unfit(weight, $"a scale of [{string.Join(", ", scale.Shape)}] for a weight of [{string.Join(", ", weight.Shape)}]");
        }

        int blockRows = Block(rows, a, _blockSize?[0]) ?? throw Unfit(weight, $"{a} scale rows for {rows} rows");
        int blockColumns = Block(columns, b, _blockSize?[1]) ?? throw Unfit(weight, $"{b} scale columns for {columns} columns");
        return new SafeTensorScaleLayout(new StoredScales(blockRows, blockColumns, b), perMatrix ? checked(a * b) : 0);
    }

    // Values per block of `size` values cut into `blocks` scales: the configured block when it gives that many, else the
    // smallest power of two that does, else size / blocks when it divides; null when none fits.
    private static int? Block(int size, int blocks, int? configured)
    {
        static int Count(int size, int block) => (size + block - 1) / block;
        if (blocks <= 0)
        {
            return null;
        }

        if (configured is > 0 and var c && Count(size, c) == blocks)
        {
            return c;
        }

        for (long p = 1; p <= Math.Max(1L, 2L * size); p *= 2)
        {
            if (Count(size, (int)p) == blocks)
            {
                return (int)p;
            }
        }

        return size % blocks == 0 ? size / blocks : null;
    }

    // Values first.. of a tensor, whatever its type.
    private void ReadRange(SafeTensorInfo info, long first, Span<float> destination)
    {
        if (!info.IsPlain)
        {
            ReadTyped(info, first, destination);
            return;
        }

        int width = info.BytesPerValue;
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Max(1, destination.Length * width));
        try
        {
            var bytes = buffer.AsSpan(0, destination.Length * width);
            ReadTimed(_files[info.File].SafeFileHandle, bytes, info.Offset + first * width);
            Widen(bytes, info.Type, destination);
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Values first.. of a tensor of any registered type into destination, then its scale: whole blocks read a chunk at a
    // time through one pooled buffer of their bytes and decoded in place, and where the range starts or ends inside a block,
    // that block decoded aside and its part copied.
    private void ReadTyped(SafeTensorInfo info, long first, Span<float> destination)
    {
        var handle = _files[info.File].SafeFileHandle;
        var type = info.ElementType;
        long count = info.Count;
        int unit = WeightEncoding.Unit(type), unitBytes = checked((int)type.ByteCount(unit));
        int chunk = Math.Max(1, Math.Min((8 << 20) / unitBytes, (1 << 26) / unit));                 // 8 MB of stored bytes, in units
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)Math.Min(chunk, destination.Length / unit + 1L) * unitBytes));
        float[]? aside = null;
        try
        {
            for (int done = 0; done < destination.Length;)
            {
                long at = first + done, start = at / unit * unit;
                int skip = (int)(at - start), left = destination.Length - done;
                int whole = skip > 0 ? 0 : at + left == count && left <= (long)chunk * unit ? left : Math.Min(left / unit, chunk) * unit;
                if (whole > 0)
                {
                    var bytes = buffer.AsSpan(0, (int)type.ByteCount(whole));
                    ReadTimed(handle, bytes, info.Offset + start / unit * unitBytes);
                    WeightEncoding.Decode(type, bytes, destination.Slice(done, whole));
                    done += whole;
                    continue;
                }

                aside ??= System.Buffers.ArrayPool<float>.Shared.Rent(unit);
                var values = aside.AsSpan(0, (int)Math.Min(unit, count - start));
                var block = buffer.AsSpan(0, (int)type.ByteCount(values.Length));
                ReadTimed(handle, block, info.Offset + start / unit * unitBytes);
                type.Decode(block, values);
                int n = Math.Min(left, values.Length - skip);
                values.Slice(skip, n).CopyTo(destination[done..]);
                done += n;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
            if (aside is not null)
            {
                System.Buffers.ArrayPool<float>.Shared.Return(aside);
            }
        }

        if (_scalings.TryGetValue(info.Name, out var scaling) && !destination.IsEmpty)
        {
            var (s, z) = ScalesOf(scaling);
            scaling.Apply(first, destination, s, z);
        }
    }

    // A weight's scales (what its values are multiplied by) and zero points, read once.
    private (float[] Scales, float[]? Zeros) ScalesOf(Scaling scaling)
    {
        if (scaling.ScaleValues is not { } scales)
        {
            scales = ReadSmall(scaling.Scale);
            if (scaling.Reciprocal)
            {
                for (int i = 0; i < scales.Length; i++)
                {
                    scales[i] = 1f / scales[i];
                }
            }

            scaling.ScaleValues = scales;
        }

        return (scales, scaling.Zero is null ? null : scaling.ZeroValues ??= ReadSmall(scaling.Zero));
    }

    // A scale or zero point (a small tensor) as float32.
    private float[] ReadSmall(Entry entry)
    {
        var type = entry.DType.Type;
        long count = Values(entry.Shape);
        if (type.ToFloat32 is null || count % type.BlockSize != 0 || type.ByteCount(count) != entry.Length)
        {
            throw new NotSupportedException($"The scale '{entry.Name}' in {entry.File} is {entry.DType.Name} [{string.Join(", ", entry.Shape)}] in {entry.Length} bytes; "
                + "a scale or zero point fills its shape with values of a registered type that converts to float32 (F32, F16, BF16, F8, I32, I8, U8, ...).");
        }

        var bytes = new byte[entry.Length];
        ReadTimed(_files[entry.File].SafeFileHandle, bytes, entry.Offset);
        var values = new float[count];
        if (WeightEncoding.PlainFormat(type) is { } format)
        {
            WeightCodec.For(format).Decode(bytes, values);                    // little-endian on every machine
        }
        else
        {
            type.Decode(bytes, values);
        }

        return values;
    }

    private Exception Missing(string name) => _leftOut.TryGetValue(name, out string? type)
        ? new NotSupportedException($"The tensor '{name}' is of type {type}, a buffer the reader leaves out (it reads the types SafeTensorTypes registers as weights, and I8 and other integer ones with a scale beside them).")
        : _scales.TryGetValue(name, out string? scaled)
            ? new NotSupportedException(scaled == "activations"
                ? $"The tensor '{name}' is an activation scale of a quantized checkpoint, not a weight (QuantizationScales)."
                : $"The tensor '{name}' is the quantization scale of '{scaled}', applied when '{scaled}' is read (QuantizationScales).")
            : new KeyNotFoundException($"No tensor named '{name}'.");

    internal static float[] Decode(byte[] bytes, SafeTensorType type, int count)
    {
        var values = GC.AllocateUninitializedArray<float>(count);
        DecodeInto(bytes, type, values, 0, count);
        return values;
    }

    // Widens `count` stored values from the start of bytes into values[offset..] (all cores for large chunks).
    private static void DecodeInto(byte[] bytes, SafeTensorType type, float[] values, int offset, int count)
    {
        switch (type)
        {
            case SafeTensorType.F32:
                StoredFloats.ReadFloat32(bytes.AsSpan(0, count * 4), values.AsSpan(offset, count));
                break;
            case SafeTensorType.F16:
                Idrak.Abstraction.Devices.HostParallel.For(count, 1 << 16, (first, last) =>
                    StoredFloats.WidenFloat16(bytes.AsSpan(first * 2, (last - first) * 2), values.AsSpan(offset + first, last - first)));
                break;
            default:
                // bfloat16 is the top half of a float32.
                Idrak.Abstraction.Devices.HostParallel.For(count, 1 << 16, (first, last) =>
                    StoredFloats.WidenBFloat16(bytes.AsSpan(first * 2, (last - first) * 2), values.AsSpan(offset + first, last - first)));
                break;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (var stream in _files.Values)
        {
            stream.Dispose();
        }

        _files.Clear();
    }
}

/// <summary>
/// Writes safetensors files (for example fine-tuned weights, for other tools): every tensor as F32, F16 or BF16, or the
/// matrices in any registered element type that has an encoder (<see cref="SafeTensorTypes"/>).
/// </summary>
/// <remarks>
/// In a registered type, the tensors it holds are the matrices ([rows, columns]) whose rows are whole blocks of it on byte
/// boundaries, embedding tables among them; every other tensor (norm gains, biases, stacked or convolution weights, a matrix
/// of another width) is kept in a float type, F32 unless another is asked for. A signed integer type's codes alone hold no
/// fractions, so its matrices are written with one scale per row (the row's largest magnitude over the type's largest value)
/// as an F32 tensor beside them, <c>{name}_scale</c> [rows, 1] (<see cref="SafeTensorScales.Written"/>). Every file reads
/// back through <see cref="SafeTensorsReader"/> with the type registered. Each tensor's values are encoded a chunk of whole
/// blocks at a time, on every thread, through one pooled buffer.
/// </remarks>
public static class SafeTensorsWriter
{
    /// <summary>Writes <paramref name="tensors"/> (name, shape, values) to <paramref name="path"/> in <paramref name="type"/>.</summary>
    public static void Write(string path, IEnumerable<(string Name, int[] Shape, float[] Values)> tensors, SafeTensorType type = SafeTensorType.BF16,
        IReadOnlyDictionary<string, string>? metadata = null) => Write(path, Produced(tensors), type, metadata);

    /// <summary>
    /// Writes tensors whose values are produced one at a time by <c>Values</c>, as each is written: the header comes from
    /// the shapes, so only one tensor's values (and one chunk of its bytes) exist at once (a model's weights are never all
    /// on the host together).
    /// </summary>
    public static void Write(string path, IReadOnlyList<(string Name, int[] Shape, Func<float[]> Values)> tensors, SafeTensorType type,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        var stored = Plain(type) ?? throw new NotSupportedException($"safetensors are written as F32, F16 or BF16 by their SafeTensorType; {type} is read only that way "
            + "(a quantized checkpoint's weights are read with their scales): write a registered type by its ElementType.");
        Write(path, tensors, new Target(stored, type.ToString()), new Target(stored, type.ToString()), metadata);
    }

    /// <summary>
    /// Writes <paramref name="tensors"/> (name, shape, values) to <paramref name="path"/> with their matrices in
    /// <paramref name="type"/>, under the dtype registered for it, and the others in <paramref name="rest"/> (every tensor in
    /// <paramref name="type"/> when it is float32, float16 or bfloat16).
    /// </summary>
    /// <exception cref="NotRegisteredException">No dtype is registered for the type (<see cref="SafeTensorTypes.Register"/>).</exception>
    /// <exception cref="NotSupportedException">Nothing writes the type, or it holds no weights.</exception>
    public static void Write(string path, IEnumerable<(string Name, int[] Shape, float[] Values)> tensors, ElementType type,
        IReadOnlyDictionary<string, string>? metadata = null, SafeTensorType rest = SafeTensorType.F32) => Write(path, Produced(tensors), type, metadata, rest);

    /// <summary>
    /// Writes tensors whose values are produced one at a time, in the order given, as each is written, with their matrices in
    /// <paramref name="type"/>, under the dtype registered for it, and the others in <paramref name="rest"/> (every tensor in
    /// <paramref name="type"/> when it is float32, float16 or bfloat16).
    /// </summary>
    /// <exception cref="NotRegisteredException">No dtype is registered for the type (<see cref="SafeTensorTypes.Register"/>).</exception>
    /// <exception cref="NotSupportedException">Nothing writes the type, or it holds no weights.</exception>
    public static void Write(string path, IReadOnlyList<(string Name, int[] Shape, Func<float[]> Values)> tensors, ElementType type,
        IReadOnlyDictionary<string, string>? metadata = null, SafeTensorType rest = SafeTensorType.F32)
    {
        var dtype = DTypeOf(type);
        var others = Plain(rest) ?? throw new ArgumentException($"The tensors not stored in {type} are written as F32, F16 or BF16, not {rest}.", nameof(rest));
        var target = new Target(type, dtype.Name);
        Write(path, tensors, target, WeightEncoding.PlainFormat(type) is null ? new Target(others, rest.ToString()) : target, metadata);
    }

    /// <summary>
    /// The dtype weights are saved under in <paramref name="type"/>, having checked that they can be: it has an encoder and a
    /// decoder, holds weights (a float or block type, or a signed integer type) and has a dtype registered as weights.
    /// </summary>
    /// <exception cref="NotRegisteredException">No dtype is registered for the type.</exception>
    /// <exception cref="NotSupportedException">Nothing writes the type, or it holds no weights.</exception>
    public static SafeTensorDType DTypeOf(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        WeightEncoding.CheckSaves(type);
        var dtype = SafeTensorTypes.For(type) ?? throw new NotRegisteredException(nameof(SafeTensorTypes), type.Name, SafeTensorTypes.Names,
            $"No safetensors dtype is registered for the element type {type.Name} (registered: {string.Join(", ", SafeTensorTypes.Names)}); add one with SafeTensorTypes.Register(dtype, elementType).");
        return dtype.Use != SafeTensorUse.Buffer ? dtype
            : throw new NotSupportedException($"safetensors tensors of type {dtype.Name} ({type.Name}) are buffers, never read as weights: no weight is saved in it.");
    }

    private static ElementType? Plain(SafeTensorType type) => type switch
    {
        SafeTensorType.F32 => ElementType.Float32,
        SafeTensorType.F16 => ElementType.Float16,
        SafeTensorType.BF16 => ElementType.BFloat16,
        _ => null,
    };

    private static List<(string, int[], Func<float[]>)> Produced(IEnumerable<(string Name, int[] Shape, float[] Values)> tensors)
    {
        var list = new List<(string, int[], Func<float[]>)>();
        foreach (var (name, shape, values) in tensors)
        {
            Check(name, shape, values);
            list.Add((name, shape, () => values));
        }

        return list;
    }

    // An element type and the dtype it is written under.
    private readonly record struct Target(ElementType Type, string DType)
    {
        // The bytes a tensor's start is a multiple of (readers take views of whole numbers): 1 for blocks and codes.
        public int Alignment => Type is { BlockSize: 1 } && Type.BlockBits % 8 == 0 ? Type.BlockBits / 8 : 1;
    }

    // A tensor of the file: where its bytes go from the start of the data.
    private sealed class Part(string name, int[] shape, Target target)
    {
        public string Name => name;

        public int[] Shape => shape;

        public Target Target => target;

        public long Bytes { get; } = target.Type.ByteCount(shape.Aggregate(1L, (a, b) => a * b));

        public long Offset { get; set; }
    }

    private static void Write(string path, IReadOnlyList<(string Name, int[] Shape, Func<float[]> Values)> tensors, Target type, Target rest,
        IReadOnlyDictionary<string, string>? metadata)
    {
        bool scaled = WeightEncoding.TakesRowScales(type.Type);
        var convention = scaled ? SafeTensorScales.Get(SafeTensorScales.Written) : null;
        var parts = new (Part Values, Part? Scales)[tensors.Count];
        var all = new List<Part>(tensors.Count);
        var names = scaled ? tensors.Select(t => t.Name).ToHashSet(StringComparer.Ordinal) : null;
        for (int t = 0; t < parts.Length; t++)
        {
            var (name, shape, _) = tensors[t];
            bool stored = WeightEncoding.PlainFormat(type.Type) is not null || WeightEncoding.Stores(type.Type, shape);
            var values = new Part(name, shape, stored ? type : rest);
            Part? scales = null;
            if (stored && scaled)
            {
                string scale = convention!.ScaleName(name) ?? throw new NotSupportedException($"The scale convention '{convention.Name}' names no scale for '{name}', which {type.Type} weights need.");
                scales = names!.Add(scale) ? new Part(scale, [shape[0], 1], new Target(ElementType.Float32, nameof(SafeTensorType.F32)))
                    : throw new ArgumentException($"'{scale}' is a tensor to write already; {type.Type} weights store the scales of '{name}' under that name.");
            }

            parts[t] = (values, scales);
            all.Add(values);
            if (scales is not null)
            {
                all.Add(scales);
            }
        }

        // The widest numbers first (the order given among equals), so each starts on a multiple of its size with no gap.
        long offset = 0;
        foreach (var part in all.OrderByDescending(p => p.Target.Alignment))
        {
            part.Offset = offset;
            offset += part.Bytes;
        }

        var header = new JsonObject();
        if (metadata is not null)
        {
            var meta = new JsonObject();
            foreach (var (key, value) in metadata)
            {
                meta[key] = value;
            }

            header["__metadata__"] = meta;
        }

        foreach (var part in all)
        {
            header[part.Name] = new JsonObject
            {
                ["dtype"] = part.Target.DType,
                ["shape"] = new JsonArray([.. part.Shape.Select(d => (JsonNode)d)]),
                ["data_offsets"] = new JsonArray(part.Offset, part.Offset + part.Bytes),
            };
        }

        var headerJson = new System.Buffers.ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(headerJson))                   // the UTF-8 of header.ToJsonString()
        {
            header.WriteTo(writer);
        }

        var headerBytes = headerJson.WrittenSpan;
        int padding = (8 - headerBytes.Length % 8) % 8;                      // the data starts 8-byte aligned
        using var stream = File.Create(path);
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(length, headerBytes.Length + padding);
        stream.Write(length);
        stream.Write(headerBytes);
        length.Fill((byte)' ');
        stream.Write(length[..padding]);
        long data = 8L + headerBytes.Length + padding;
        for (int t = 0; t < parts.Length; t++)
        {
            var (name, shape, produce) = tensors[t];
            var (stored, scales) = parts[t];
            var values = produce();
            Check(name, shape, values);
            var rowScales = scales is null ? null : WeightEncoding.RowScales(values, shape[1], stored.Target.Type);
            Seek(stream, data + stored.Offset);
            WeightEncoding.Write(stream, values, stored.Target.Type, rowScales is null ? 0 : shape[1], rowScales);
            if (scales is not null)
            {
                Seek(stream, data + scales.Offset);
                WeightEncoding.Write(stream, convention!.Reciprocal ? Array.ConvertAll(rowScales!, s => 1f / s) : rowScales!, ElementType.Float32);
            }
        }
    }

    // To where a tensor's bytes go: nothing to do for tensors of one width, written in the order of the file.
    private static void Seek(FileStream stream, long position)
    {
        if (stream.Position != position)
        {
            stream.Position = position;
        }
    }

    private static void Check(string name, int[] shape, float[] values)
    {
        if (values.Length != shape.Aggregate(1L, (a, b) => a * b))
        {
            throw new ArgumentException($"'{name}': {values.Length} values do not fill [{string.Join(", ", shape)}].");
        }
    }
}

// Stored little-endian floats read into float32 (the checkpoint readers and the weight codecs): on a little-endian machine
// float32 bytes are copied as they are, and bfloat16 and float16 are widened whole vectors at a time by HalfFloats (as
// the CPU device widens its bfloat16 and float16 weights) with a scalar tail; elsewhere value by value. The same values
// either way.
internal static class StoredFloats
{
    public static void ReadFloat32(ReadOnlySpan<byte> bytes, Span<float> values)
    {
        if (BitConverter.IsLittleEndian)
        {
            MemoryMarshal.Cast<byte, float>(bytes[..(values.Length * 4)]).CopyTo(values);
            return;
        }

        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes[(i * 4)..]);
        }
    }

    // bfloat16 stored little-endian, widened by HalfFloats (whole vectors at a time); on a big-endian machine value by
    // value, the same values.
    public static void WidenBFloat16(ReadOnlySpan<byte> bytes, Span<float> values)
    {
        if (BitConverter.IsLittleEndian)
        {
            HalfFloats.WidenBFloat16(MemoryMarshal.Cast<byte, ushort>(bytes[..(values.Length * 2)]), values);
            return;
        }

        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BitConverter.UInt32BitsToSingle((uint)BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]) << 16);
        }
    }

    // IEEE halves stored little-endian, widened by HalfFloats (whole vectors at a time); on a big-endian machine value by
    // value, the same values.
    public static void WidenFloat16(ReadOnlySpan<byte> bytes, Span<float> values)
    {
        if (BitConverter.IsLittleEndian)
        {
            HalfFloats.WidenFloat16(MemoryMarshal.Cast<byte, ushort>(bytes[..(values.Length * 2)]), values);
            return;
        }

        for (int i = 0; i < values.Length; i++)
        {
            values[i] = HalfFloats.Float16ToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(i * 2)..]));
        }
    }
}
