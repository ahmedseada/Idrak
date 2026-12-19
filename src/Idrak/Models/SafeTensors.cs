// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Types;

namespace Idrak.Models;

/// <summary>A tensor's entry in a safetensors file: its shape, byte range and type (its dtype's, <see cref="SafeTensorsReader.TypeOfDtype"/>).</summary>
public sealed record SafeTensorInfo(string Name, int[] Shape, long Offset, long Length, string File, IElementType Type)
{
    /// <summary>Number of elements.</summary>
    public long Count => Shape.Aggregate(1L, (a, b) => a * b);
}

/// <summary>
/// Reads safetensors weights: one file, or a sharded checkpoint (<c>model.safetensors.index.json</c> naming the file of
/// each tensor). Each tensor is read one at a time, straight from disk, as the type its dtype names (the format's own
/// table, <see cref="TypeOfDtype"/>): its stored bytes as they lie (<see cref="ReadStored"/>, never widened), or its values
/// read through its type as float32 (<see cref="Read"/>). A tensor of a dtype the table does not hold is left out
/// (<see cref="LeftOut"/>) and refused when read.
/// </summary>
public sealed class SafeTensorsReader : IDisposable, ITensorStore
{
    IEnumerable<string> ITensorStore.Names => _tensors.Keys;

    int[] ITensorStore.ShapeOf(string name) => _tensors[name].Shape;

    private readonly Dictionary<string, SafeTensorInfo> _tensors = [];
    private readonly Dictionary<string, string> _leftOut = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FileStream> _files = [];
    private long _readTicks;                                            // Stopwatch ticks spent reading tensor bytes
    private long _bytesRead;                                            // bytes of tensor values read

    private SafeTensorsReader()
    {
    }

    /// <summary>The tensors, by name.</summary>
    public IReadOnlyDictionary<string, SafeTensorInfo> Tensors => _tensors;

    /// <summary>
    /// The tensors of a dtype the format's table does not hold, by name with their dtype: not among <see cref="Tensors"/>, and
    /// refused when read.
    /// </summary>
    public IReadOnlyDictionary<string, string> LeftOut => _leftOut;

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

            return reader;
        }
        catch
        {
            reader.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The type safetensors' dtype <paramref name="dtype"/> names (the format's own table: F64, F32, F16, BF16, F8_E4M3,
    /// F8_E5M2, F8_E8M0, I64, I32, I16, I8, U64, U32, U16, U8, BOOL), or null for a dtype it does not hold.
    /// </summary>
    public static IElementType? TypeOfDtype(string dtype) => dtype switch
    {
        "F64" => F64.Type,
        "F32" => F32.Type,
        "F16" => F16.Type,
        "BF16" => BF16.Type,
        "F8_E4M3" => F8E4M3.Type,
        "F8_E5M2" => F8E5M2.Type,
        "F8_E8M0" => F8E8M0.Type,
        "I64" => I64.Type,
        "I32" => I32.Type,
        "I16" => I16.Type,
        "I8" => I8.Type,
        "U64" => U64.Type,
        "U32" => U32.Type,
        "U16" => U16.Type,
        "U8" => U8.Type,
        "BOOL" => Bool.Type,
        _ => null,
    };

    /// <summary>
    /// The dtype safetensors names <paramref name="type"/> by (the inverse of <see cref="TypeOfDtype"/>: the type of that
    /// name whose layout is the table's), or null for a type the format does not hold (a type of blocks, a scaled type).
    /// </summary>
    public static string? DtypeOf(IElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        string? dtype = type.Name switch
        {
            "float64" => "F64",
            "float32" => "F32",
            "float16" => "F16",
            "bfloat16" => "BF16",
            "float8_e4m3" => "F8_E4M3",
            "float8_e5m2" => "F8_E5M2",
            "float8_e8m0" => "F8_E8M0",
            "int64" => "I64",
            "int32" => "I32",
            "int16" => "I16",
            "int8" => "I8",
            "uint64" => "U64",
            "uint32" => "U32",
            "uint16" => "U16",
            "uint8" => "U8",
            "bool" => "BOOL",
            _ => null,
        };
        return dtype is not null && TypeOfDtype(dtype) is { } table && Equals(table.Description, type.Description) ? dtype : null;
    }

    /// <inheritdoc cref="ITensorStore.TypeOf"/>
    public IElementType TypeOf(string name) => (_tensors.TryGetValue(name, out var t) ? t : throw Missing(name)).Type;

    /// <inheritdoc cref="ITensorStore.ReadStored"/>
    public byte[] ReadStored(string name)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        var bytes = GC.AllocateUninitializedArray<byte>(checked((int)info.Length));
        ReadBytes(_files[info.File].SafeFileHandle, bytes, info.Offset);
        return bytes;
    }

    /// <inheritdoc cref="ITensorStore.ReadStoredRows"/>
    /// <remarks>The rows' byte range alone is read (one positional read), straight into the destination.</remarks>
    public bool ReadStoredRows(string name, int first, int count, Span<byte> destination)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        if (info.Shape.Length == 0 || info.Shape[0] == 0)
        {
            return false;
        }

        long rowValues = info.Count / info.Shape[0], rowBytes = info.Type.ByteCount(rowValues);
        if (info.Type.ByteCount(2 * rowValues) != 2 * rowBytes)
        {
            return false;                                                   // rows inside a block: read whole
        }

        if (first < 0 || count < 0 || (long)first + count > info.Shape[0] || destination.Length < rowBytes * count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' [{string.Join(", ", info.Shape)}] into {destination.Length} bytes.");
        }

        ReadBytes(_files[info.File].SafeFileHandle, destination[..(int)(rowBytes * count)], info.Offset + first * rowBytes);
        return true;
    }

    // Whether a tensor is stored as float32 values (read straight into floats).
    private static bool Floats(SafeTensorInfo info) => info.Type.Native == NativeKind.Float32;

    /// <summary>Whether a tensor named <paramref name="name"/> exists.</summary>
    public bool Contains(string name) => _tensors.ContainsKey(name);

    /// <summary>The tensor <paramref name="name"/> as float32 values (row-major, as stored; another type read through its type).</summary>
    public float[] Read(string name)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw Missing(name);
        // A positional read (no shared stream position, so tensors can be read concurrently) straight into the result.
        var values = GC.AllocateUninitializedArray<float>(checked((int)info.Count));
        if (Floats(info))
        {
            ReadFloats(_files[info.File].SafeFileHandle, values, info.Offset);
        }
        else
        {
            info.Type.Read(ReadStored(name), values);
        }

        return values;
    }

    /// <inheritdoc cref="ITensorStore.ReadRows"/>
    /// <remarks>The rows' byte range alone is read (one positional read).</remarks>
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
        if (Floats(info))
        {
            ReadFloats(_files[info.File].SafeFileHandle, destination[..values], info.Offset + first * rowValues * sizeof(float));
            return true;
        }

        // Rows of another type: their bytes, where each row is whole groups of the type's blocks.
        long rowBytes = info.Type.ByteCount(rowValues);
        if (info.Type.ByteCount(2 * rowValues) != 2 * rowBytes)
        {
            return false;
        }

        var bytes = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(rowBytes * count)));
        try
        {
            var span = bytes.AsSpan(0, (int)(rowBytes * count));
            ReadBytes(_files[info.File].SafeFileHandle, span, info.Offset + first * rowBytes);
            info.Type.Read(span, destination[..values]);
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytes);
        }

        return true;
    }

    /// <inheritdoc cref="ITensorStore.IdentityOf"/>
    /// <remarks>The file's full path, its size and time of last change (UTC ticks), and the tensor's byte range in it.</remarks>
    public string? IdentityOf(string name)
    {
        if (!_tensors.TryGetValue(name, out var info))
        {
            return null;
        }

        var file = new FileInfo(info.File);
        return string.Create(CultureInfo.InvariantCulture, $"safetensors|{file.FullName}|{file.Length}|{file.LastWriteTimeUtc.Ticks}|{info.Offset}|{info.Length}|{info.Type.Name}");
    }

    /// <inheritdoc cref="ITensorStore.SameValues"/>
    /// <remarks>
    /// Both tensors are read a chunk at a time (1M values each, through pooled buffers) and compared chunk by chunk: the
    /// memory is a few chunks whatever the tensors' size, and the reading stops at the first chunk that differs.
    /// </remarks>
    public bool SameValues(string first, string second)
    {
        var a = _tensors.TryGetValue(first, out var t1) ? t1 : throw Missing(first);
        var b = _tensors.TryGetValue(second, out var t2) ? t2 : throw Missing(second);
        if (!a.Shape.AsSpan().SequenceEqual(b.Shape))
        {
            return false;
        }

        if (!Floats(a) || !Floats(b))
        {
            return a.Type == b.Type ? ReadStored(first).AsSpan().SequenceEqual(ReadStored(second)) : Read(first).AsSpan().SequenceEqual(Read(second));
        }

        const int ChunkValues = 1 << 20;
        long count = a.Count;
        int chunk = (int)Math.Min(count, ChunkValues);
        float[] valuesA = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        float[] valuesB = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, chunk));
        try
        {
            var handleA = _files[a.File].SafeFileHandle;
            var handleB = _files[b.File].SafeFileHandle;
            for (long start = 0; start < count; start += ChunkValues)
            {
                int n = (int)Math.Min(ChunkValues, count - start);
                ReadFloats(handleA, valuesA.AsSpan(0, n), a.Offset + start * sizeof(float));
                ReadFloats(handleB, valuesB.AsSpan(0, n), b.Offset + start * sizeof(float));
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

        int rows = info.Shape[0], columns = info.Shape[1];
        if (!Floats(info))
        {
            return HostParallel.Transpose(Read(name), rows, columns);   // another type: its values read through it, then transposed
        }

        // Chunks of stored rows are read through one pooled buffer and scattered into the transposed result.
        var handle = _files[info.File].SafeFileHandle;
        var values = GC.AllocateUninitializedArray<float>(checked(rows * columns));
        int chunkRows = Math.Max(1, (1 << 22) / Math.Max(1, columns));
        float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(Math.Max(1, (int)Math.Min(info.Count, (long)chunkRows * columns)));
        try
        {
            for (int r0 = 0; r0 < rows; r0 += chunkRows)
            {
                int n = Math.Min(chunkRows, rows - r0), first = r0;
                ReadFloats(handle, buffer.AsSpan(0, n * columns), info.Offset + (long)r0 * columns * sizeof(float));
                Idrak.Abstraction.Devices.HostParallel.For(columns, Math.Max(1, (1 << 14) / n), (c0, c1) =>
                {
                    const int Tile = 64;
                    for (int t0 = 0; t0 < n; t0 += Tile)
                    {
                        int t1 = Math.Min(n, t0 + Tile);
                        for (int c = c0; c < c1; c++)
                        {
                            var column = values.AsSpan(c * rows + first, n);
                            for (int r = t0; r < t1; r++)
                            {
                                column[r] = buffer[r * columns + c];
                            }
                        }
                    }
                });
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(buffer);
        }

        return values;
    }

    /// <summary>The time spent reading tensor bytes from the files so far (all threads together).</summary>
    public TimeSpan ReadTime => Stopwatch.GetElapsedTime(0, Interlocked.Read(ref _readTicks));

    TimeSpan? ITensorStore.ReadTime => ReadTime;

    // Little-endian float32 values at offset into values (read in place, then their bytes turned on a big-endian
    // machine), the time added to ReadTime (tensors may be read on several threads at once).
    private void ReadFloats(Microsoft.Win32.SafeHandles.SafeFileHandle handle, Span<float> values, long offset)
    {
        long start = Stopwatch.GetTimestamp();
        var destination = MemoryMarshal.AsBytes(values);
        ReadAt(handle, destination, offset);
        Interlocked.Add(ref _readTicks, Stopwatch.GetTimestamp() - start);
        Interlocked.Add(ref _bytesRead, destination.Length);
        if (!BitConverter.IsLittleEndian)
        {
            var bits = MemoryMarshal.Cast<float, uint>(values);
            BinaryPrimitives.ReverseEndianness(bits, bits);
        }
    }

    /// <summary>The bytes of tensor values read from the files so far (each tensor's own byte range only).</summary>
    public long BytesRead => Interlocked.Read(ref _bytesRead);

    long? ITensorStore.BytesRead => BytesRead;

    // Bytes at offset, the time and the bytes counted as ReadFloats counts them.
    private void ReadBytes(Microsoft.Win32.SafeHandles.SafeFileHandle handle, Span<byte> destination, long offset)
    {
        long start = Stopwatch.GetTimestamp();
        ReadAt(handle, destination, offset);
        Interlocked.Add(ref _readTicks, Stopwatch.GetTimestamp() - start);
        Interlocked.Add(ref _bytesRead, destination.Length);
    }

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
            if (TypeOfDtype(dtype) is not { } type)
            {
                _leftOut[name] = dtype;                                     // a dtype the table does not hold: refused when read
                continue;
            }

            int[] shape = [.. node["shape"]!.AsArray().Select(d => (int)d!)];
            var offsets = node["data_offsets"]!.AsArray();
            long begin = (long)offsets[0]!, end = (long)offsets[1]!;
            long count = shape.Aggregate(1L, (a, b) => a * b);
            if (end - begin != type.ByteCount(count))
            {
                throw new InvalidDataException($"{file}: '{name}' [{string.Join(", ", shape)}] of {dtype} takes {type.ByteCount(count)} bytes; its entry holds {end - begin}.");
            }

            _tensors[name] = new SafeTensorInfo(name, shape, dataStart + begin, end - begin, file, type);
        }
    }

    private Exception Missing(string name) => _leftOut.TryGetValue(name, out string? type)
        ? new NotSupportedException($"The tensor '{name}' is stored as {type}, a dtype safetensors' table here does not hold.")
        : new KeyNotFoundException($"No tensor named '{name}'.");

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
/// One tensor a safetensors file is written with (<see cref="SafeTensorsWriter.Write(string, IReadOnlyList{SafeTensorsEntry}, IReadOnlyDictionary{string, string}?)"/>):
/// its name, its shape and the type it is written in (one of the format's dtypes, <see cref="SafeTensorsReader.DtypeOf"/>),
/// and its contents, produced as it is written: <paramref name="Stored"/>, its bytes as the type stores them, else
/// <paramref name="Values"/>, float32 values written in the type (rounded as the type rounds; as they are in float32).
/// </summary>
/// <param name="Name">The tensor's name.</param>
/// <param name="Shape">Its shape.</param>
/// <param name="Type">The type it is written in.</param>
/// <param name="Values">Its values, asked for as it is written.</param>
/// <param name="Stored">Its bytes as <paramref name="Type"/> stores them, asked for as it is written.</param>
public readonly record struct SafeTensorsEntry(string Name, int[] Shape, IElementType Type, Func<float[]>? Values = null, Func<byte[]>? Stored = null)
{
    /// <summary>A tensor of float32 values written as float32.</summary>
    public static SafeTensorsEntry Float32(string name, int[] shape, Func<float[]> values) => new(name, shape, F32.Type, values);
}

/// <summary>
/// Writes safetensors files: tensors of float32 values (for example fine-tuned weights, for other tools), or each tensor in
/// a type of the format's own (<see cref="SafeTensorsEntry"/>: a checkpoint's bfloat16 or float16 weights kept as stored).
/// </summary>
public static class SafeTensorsWriter
{
    /// <summary>Writes <paramref name="tensors"/> (name, shape, values) to <paramref name="path"/>.</summary>
    public static void Write(string path, IEnumerable<(string Name, int[] Shape, float[] Values)> tensors, IReadOnlyDictionary<string, string>? metadata = null)
    {
        var list = tensors.ToList();
        foreach (var (name, shape, values) in list)
        {
            Check(name, shape, values);
        }

        Write(path, [.. list.Select(t => (t.Name, t.Shape, (Func<float[]>)(() => t.Values)))], metadata);
    }

    /// <summary>
    /// Writes tensors whose values are produced one at a time by <c>Values</c>, as each is written: the header comes from
    /// the shapes, so only one tensor's values (and one chunk of its bytes) exist at once (a model's weights are never all
    /// on the host together).
    /// </summary>
    public static void Write(string path, IReadOnlyList<(string Name, int[] Shape, Func<float[]> Values)> tensors, IReadOnlyDictionary<string, string>? metadata = null) =>
        Write(path, [.. tensors.Select(t => SafeTensorsEntry.Float32(t.Name, t.Shape, t.Values))], metadata);

    /// <summary>
    /// Writes <paramref name="tensors"/>, each in its own type, its contents produced as it is written (one tensor's, and
    /// one chunk of its bytes, at once): stored bytes as they are, float32 values in chunks, written in the tensor's type.
    /// </summary>
    /// <exception cref="NotSupportedException">A tensor's type is not one of the format's dtypes.</exception>
    /// <exception cref="ArgumentException">A tensor has neither contents, or they do not fill its shape.</exception>
    public static void Write(string path, IReadOnlyList<SafeTensorsEntry> tensors, IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(tensors);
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

        long offset = 0;
        foreach (var entry in tensors)
        {
            string dtype = SafeTensorsReader.DtypeOf(entry.Type)
                ?? throw new NotSupportedException($"'{entry.Name}' is {entry.Type.Name}, which safetensors does not hold (its dtypes: float64, float32, float16, bfloat16, float8, integers and bool).");
            if (entry.Values is null && entry.Stored is null)
            {
                throw new ArgumentException($"'{entry.Name}' has neither values nor stored bytes to write.", nameof(tensors));
            }

            long bytes = entry.Type.ByteCount(entry.Shape.Aggregate(1L, (a, b) => a * b));
            header[entry.Name] = new JsonObject
            {
                ["dtype"] = dtype,
                ["shape"] = new JsonArray([.. entry.Shape.Select(d => (JsonNode)d)]),
                ["data_offsets"] = new JsonArray(offset, offset + bytes),
            };
            offset += bytes;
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
        const int ChunkValues = 1 << 22;
        byte[] bytesBuffer = System.Buffers.ArrayPool<byte>.Shared.Rent(ChunkValues * sizeof(double));
        try
        {
            foreach (var entry in tensors)
            {
                long count = entry.Shape.Aggregate(1L, (a, b) => a * b);
                if (entry.Stored is { } produceStored)
                {
                    var stored = produceStored();
                    if (stored.LongLength != entry.Type.ByteCount(count))
                    {
                        throw new ArgumentException($"'{entry.Name}': {stored.LongLength} bytes of {entry.Type.Name} do not fill [{string.Join(", ", entry.Shape)}] ({entry.Type.ByteCount(count)} bytes).", nameof(tensors));
                    }

                    stream.Write(stored);
                    continue;
                }

                var values = entry.Values!();
                Check(entry.Name, entry.Shape, values);
                bool float32 = entry.Type.Native == NativeKind.Float32;
                for (int first = 0; first < values.Length; first += ChunkValues)
                {
                    int n = Math.Min(ChunkValues, values.Length - first), start = first;
                    if (float32)
                    {
                        Idrak.Abstraction.Devices.HostParallel.For(n, 1 << 16, (lo, hi) =>
                        {
                            for (int i = lo; i < hi; i++)
                            {
                                BinaryPrimitives.WriteSingleLittleEndian(bytesBuffer.AsSpan(i * sizeof(float)), values[start + i]);
                            }
                        });
                        stream.Write(bytesBuffer, 0, n * sizeof(float));
                        continue;
                    }

                    int chunkBytes = checked((int)entry.Type.ByteCount(n));             // one value a unit: a chunk is whole units
                    entry.Type.Write(values.AsSpan(start, n), bytesBuffer.AsSpan(0, chunkBytes));
                    stream.Write(bytesBuffer, 0, chunkBytes);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(bytesBuffer);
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
