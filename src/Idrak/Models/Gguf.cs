// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Models;

/// <summary>A tensor's entry in a GGUF file.</summary>
/// <param name="Name">Its name (llama.cpp's naming, e.g. blk.0.attn_q.weight).</param>
/// <param name="Type">The ggml type id the file stores it in (GGUF's own table, <see cref="GgufFile.TypeOfId"/>, says which type it is).</param>
/// <param name="Dimensions">Sizes, innermost first (ggml's ne: [columns, rows, …]).</param>
/// <param name="Offset">Byte offset of its data in the file (a split model's: in its part, <see cref="Part"/>).</param>
public sealed record GgufTensorInfo(string Name, int Type, long[] Dimensions, long Offset)
{
    /// <summary>The part of a split model that holds it (0, the first, for a file of its own; <see cref="GgufFile.Parts"/>).</summary>
    public int Part { get; init; }

    /// <summary>Number of elements.</summary>
    public long Count => Dimensions.Aggregate(1L, (a, b) => a * b);

    /// <summary>The shape outermost first, as PyTorch / safetensors write it ([rows, columns]).</summary>
    public int[] Shape => [.. Dimensions.Reverse().Select(d => checked((int)d))];

    /// <summary>The type its ggml type id names (<see cref="GgufFile.TypeOfId"/>), or null for an id GGUF's table here does not hold.</summary>
    public IElementType? ElementType => GgufFile.TypeOfId(Type);
}

/// <summary>
/// Reads GGUF files (the format of llama.cpp and of the local model store): metadata, the tensor index, and the tensors,
/// each as the type its ggml type id names (GGUF's own table, <see cref="TypeOfId"/>): its stored bytes as they lie
/// (<see cref="ReadStored"/>, never widened), or its values read through its type as float32 (<see cref="Read"/>). An id
/// the table does not hold is refused when read.
/// <para>
/// A split model (llama.cpp's gguf-split: parts named <c>NAME-00001-of-0000N.gguf</c>, each a GGUF file of its own
/// holding its own tensors at offsets in it, the first one the model's metadata, every one its <c>split.no</c> and
/// <c>split.count</c>, the first its <c>split.tensors.count</c>) is read as one: opening any part opens every part
/// (<see cref="Parts"/>), each checked against the others, and its tensors are read from the part that holds them.
/// </para>
/// </summary>
public sealed class GgufFile : IDisposable
{
    private readonly FileStream _file;
    private readonly Dictionary<string, GgufTensorInfo> _tensors = new(StringComparer.Ordinal);

    private GgufFile(string path)
    {
        Path = System.IO.Path.GetFullPath(path);
        _file = new FileStream(Path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.RandomAccess);
    }

    /// <summary>The file (a split model's first part).</summary>
    public string Path { get; }

    // A split model's parts after the first, in order (each a GgufFile of its own, holding its tensors); none for a file of
    // its own.
    private GgufFile[] _others = [];

    /// <summary>The files the model is read from, in order: this one alone, or a split model's every part (the first holds its metadata).</summary>
    public IReadOnlyList<string> Parts => [Path, .. _others.Select(o => o.Path)];

    /// <summary>The GGUF version (2 or 3).</summary>
    public int Version { get; private set; }

    /// <summary>
    /// Metadata by key: numbers as long / ulong / double, strings, booleans, and arrays: uint8 as byte[], int8 as sbyte[],
    /// float32 as float[], float64 as double[], the other integers as long[], and string[], bool[] or object[] (arrays of
    /// arrays). Numeric arrays are read in one block (a tokenizer's 250,000 scores, or its charsmap, take one read, at
    /// their own width). <see cref="Get{T}"/> converts byte[] and sbyte[] to long[] and float[] to double[] for callers that
    /// ask for those.
    /// </summary>
    public Dictionary<string, object> Metadata { get; } = new(StringComparer.Ordinal);

    /// <summary>The tensors by name, in file order.</summary>
    public IReadOnlyDictionary<string, GgufTensorInfo> Tensors => _tensors;

    /// <summary>The value of <paramref name="key"/> converted to T, or <paramref name="fallback"/>.</summary>
    public T Get<T>(string key, T fallback)
    {
        if (!Metadata.TryGetValue(key, out var value))
        {
            return fallback;
        }

        // The CLR lets a byte[] pass for an sbyte[] (and back), so those two are told apart by their exact type.
        bool bytes = value.GetType() == typeof(byte[]), signedBytes = value.GetType() == typeof(sbyte[]);
        return value switch
        {
            T t when !(bytes || signedBytes) || value.GetType() == typeof(T) || !typeof(T).IsArray => t,
            long l when typeof(T) == typeof(int) => (T)(object)checked((int)l),
            ulong u when typeof(T) == typeof(int) => (T)(object)checked((int)u),
            ulong u when typeof(T) == typeof(long) => (T)(object)checked((long)u),
            long l when typeof(T) == typeof(double) => (T)(object)(double)l,
            double d when typeof(T) == typeof(float) => (T)(object)(float)d,
            long[] a when typeof(T) == typeof(int) && a.Length > 0 => (T)(object)checked((int)a[0]),   // per-layer values: the first
            byte[] a when bytes && typeof(T) == typeof(int) && a.Length > 0 => (T)(object)(int)a[0],
            sbyte[] a when signedBytes && typeof(T) == typeof(int) && a.Length > 0 => (T)(object)(int)a[0],
            byte[] a when bytes && typeof(T) == typeof(long[]) => (T)(object)Array.ConvertAll(a, x => (long)x),
            sbyte[] a when signedBytes && typeof(T) == typeof(long[]) => (T)(object)Array.ConvertAll(a, x => (long)x),
            float[] a when typeof(T) == typeof(double[]) => (T)(object)Array.ConvertAll(a, x => (double)x),
            _ => fallback,
        };
    }

    /// <summary>
    /// Opens <paramref name="path"/> and reads its header, metadata and tensor index; a split model's part opens every part
    /// (found by gguf-split's naming beside it), checked against each other, read as one model.
    /// </summary>
    /// <exception cref="FileNotFoundException">A split model's part is missing (named in the message).</exception>
    /// <exception cref="InvalidDataException">A split model's parts disagree, or a part is not named as gguf-split names them.</exception>
    public static GgufFile Open(string path)
    {
        var file = OpenOne(path);
        try
        {
            return file.Get(SplitCount, 0L) > 1 ? Joined(file) : file;
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    // gguf-split's keys: the parts in all (every part), this part's number from 0 (every part), the tensors in all (the first).
    internal const string SplitCount = "split.count", SplitNo = "split.no", SplitTensors = "split.tensors.count";

    // One file's header, metadata and tensor index.
    private static GgufFile OpenOne(string path)
    {
        var file = new GgufFile(path);
        try
        {
            file.ReadHeader();
            return file;
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    // The split model `opened` is a part of, read as one: the first part with every other part's tensors (each its part).
    private static GgufFile Joined(GgufFile opened)
    {
        long count = opened.Get(SplitCount, 0L), no = opened.Get(SplitNo, -1L);
        if (!GgufSplits.TryName(opened.Path, out string prefix, out int named, out int namedCount) || namedCount != count || named != no + 1)
        {
            throw new InvalidDataException($"{opened.Path} is part {no + 1} of a split model of {count} parts ({SplitNo} {no}, {SplitCount} {count}), "
                                           + $"but its name is not gguf-split's NAME-{no + 1:D5}-of-{count:D5}.gguf: its other parts cannot be found.");
        }

        var parts = new GgufFile?[count];
        try
        {
            for (int i = 0; i < count; i++)
            {
                string part = GgufSplits.PartPath(prefix, i + 1, (int)count);
                if (string.Equals(System.IO.Path.GetFullPath(part), opened.Path, StringComparison.OrdinalIgnoreCase))
                {
                    parts[i] = opened;
                }
                else if (!File.Exists(part))
                {
                    throw new FileNotFoundException($"{part} is missing: {opened.Path} is part {no + 1} of a split model of {count} parts, and every part is needed "
                                                    + $"({GgufSplits.PartPath(prefix, 1, (int)count)} to {GgufSplits.PartPath(prefix, (int)count, (int)count)}).", part);
                }
                else
                {
                    parts[i] = OpenOne(part);
                }

                var p = parts[i]!;
                if (p.Get(SplitCount, 0L) != count || p.Get(SplitNo, -1L) != i)
                {
                    throw new InvalidDataException($"{p.Path} says it is part {p.Get(SplitNo, -1L) + 1} of {p.Get(SplitCount, 0L)} ({SplitNo}, {SplitCount}); "
                                                   + $"its name makes it part {i + 1} of {count}.");
                }
            }

            var first = parts[0]!;
            for (int k = 1; k < count; k++)
            {
                foreach (var info in parts[k]!._tensors.Values)
                {
                    if (!first._tensors.TryAdd(info.Name, info with { Part = k }))
                    {
                        throw new InvalidDataException($"{parts[k]!.Path}: the tensor '{info.Name}' is also in an earlier part (a split model holds each tensor once).");
                    }
                }
            }

            long listed = first.Get(SplitTensors, -1L);
            if (listed >= 0 && listed != first._tensors.Count)
            {
                throw new InvalidDataException($"{first.Path}: its {count} parts hold {first._tensors.Count} tensors; its {SplitTensors} says {listed}.");
            }

            first._others = [.. parts.Skip(1).Select(p => p!)];
            return first;
        }
        catch
        {
            foreach (var part in parts)
            {
                if (part is not null && !ReferenceEquals(part, opened))
                {
                    part.Dispose();
                }
            }

            throw;
        }
    }

    // The file that holds the tensor `info`'s data: this one, or a split model's part.
    private GgufFile Holder(GgufTensorInfo info) => info.Part == 0 ? this : _others[info.Part - 1];

    /// <summary>
    /// The model's identity, for keys of what is made from it: each file's full path, size, time of change and a hash of its
    /// header and tensor index, every part of a split model in order (a file of its own: its own alone).
    /// </summary>
    internal string Identity()
    {
        var identity = new StringBuilder();
        foreach (var file in (GgufFile[])[this, .. _others])
        {
            var info = new FileInfo(file.Path);
            var header = new byte[checked((int)file.HeaderBytes)];
            file.ReadAt(header, 0);
            identity.Append(identity.Length == 0 ? "" : "|").Append(System.Globalization.CultureInfo.InvariantCulture,
                $"{info.FullName}|{info.Length}|{info.LastWriteTimeUtc.Ticks}|{Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(header))}");
        }

        return identity.ToString();
    }

    /// <summary>
    /// The type ggml's type id <paramref name="id"/> names (GGUF's own table: 0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1,
    /// 8 Q8_0, 9 Q8_1, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 15 Q8_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL, 21 IQ3_S,
    /// 22 IQ2_S, 23 IQ4_XS, 24 I8, 25 I16, 26 I32, 27 I64, 28 F64, 29 IQ1_M, 30 BF16, 34 TQ1_0, 35 TQ2_0, 39 MXFP4), or null.
    /// </summary>
    public static IElementType? TypeOfId(int id) => id switch
    {
        0 => Abstraction.Types.F32.Type,
        1 => Abstraction.Types.F16.Type,
        2 => Types.Q4_0.Type,
        3 => Types.Q4_1.Type,
        6 => Types.Q5_0.Type,
        7 => Types.Q5_1.Type,
        8 => Types.Q8_0.Type,
        9 => Types.Q8_1.Type,
        10 => Types.Q2_K.Type,
        11 => Types.Q3_K.Type,
        12 => Types.Q4_K.Type,
        13 => Types.Q5_K.Type,
        14 => Types.Q6_K.Type,
        15 => Types.Q8_K.Type,
        16 => Types.IQ2_XXS.Type,
        17 => Types.IQ2_XS.Type,
        18 => Types.IQ3_XXS.Type,
        19 => Types.IQ1_S.Type,
        20 => Types.IQ4_NL.Type,
        21 => Types.IQ3_S.Type,
        22 => Types.IQ2_S.Type,
        23 => Types.IQ4_XS.Type,
        24 => Abstraction.Types.I8.Type,
        25 => Abstraction.Types.I16.Type,
        26 => Abstraction.Types.I32.Type,
        27 => Abstraction.Types.I64.Type,
        28 => Abstraction.Types.F64.Type,
        29 => Types.IQ1_M.Type,
        30 => Abstraction.Types.BF16.Type,
        34 => Types.TQ1_0.Type,
        35 => Types.TQ2_0.Type,
        39 => Types.MXFP4.Type,
        _ => null,
    };

    /// <summary>The type the tensor <paramref name="name"/> is stored in (<see cref="TypeOfId"/> of its id).</summary>
    public IElementType TypeOf(string name) => Typed(name).Type;

    /// <summary>The tensor <paramref name="name"/>'s values as its type stores them: its bytes as they lie, never widened.</summary>
    public byte[] ReadStored(string name)
    {
        var (info, type) = Typed(name);
        var bytes = GC.AllocateUninitializedArray<byte>(checked((int)type.ByteCount(info.Count)));
        Holder(info).ReadAt(bytes, info.Offset);
        return bytes;
    }

    /// <summary>
    /// Rows [<paramref name="first"/>, + <paramref name="count"/>) of the tensor <paramref name="name"/> (its outermost
    /// dimension, ggml's last) as its type stores them into <paramref name="destination"/>: their bytes as they lie, one
    /// positional read. False where its rows are not whole groups of its type's blocks (read whole then).
    /// </summary>
    public bool ReadStoredRows(string name, int first, int count, Span<byte> destination)
    {
        var (info, type) = Typed(name);
        long rows = info.Dimensions.Length > 0 ? info.Dimensions[^1] : 1;
        if (rows == 0)
        {
            return false;
        }

        long rowValues = info.Count / rows, rowBytes = type.ByteCount(rowValues);
        if (type.ByteCount(2 * rowValues) != 2 * rowBytes)
        {
            return false;
        }

        if (first < 0 || count < 0 || first + count > rows || destination.Length < rowBytes * count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' ({rows} rows) into {destination.Length} bytes.");
        }

        Holder(info).ReadAt(destination[..(int)(rowBytes * count)], info.Offset + first * rowBytes);
        return true;
    }

    /// <summary>
    /// Rows [<paramref name="first"/>, + <paramref name="count"/>) of the tensor <paramref name="name"/> counted in its
    /// innermost dimension's rows (ggml's first dimension's values a row, every outer dimension flattened: an expert's rows
    /// of a tensor of all the experts begin at the expert times its rows) as its type stores them into
    /// <paramref name="destination"/>: their bytes as they lie, one positional read. False where such a row is not whole
    /// groups of its type's blocks.
    /// </summary>
    internal bool ReadStoredInnerRows(string name, long first, int count, Span<byte> destination)
    {
        var (info, type) = Typed(name);
        long columns = info.Dimensions.Length > 0 ? info.Dimensions[0] : 1;
        if (columns == 0)
        {
            return false;
        }

        long rows = info.Count / columns, rowBytes = type.ByteCount(columns);
        if (type.ByteCount(2 * columns) != 2 * rowBytes)
        {
            return false;
        }

        if (first < 0 || count < 0 || first + count > rows || destination.Length < rowBytes * count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' ({rows} rows of {columns}) into {destination.Length} bytes.");
        }

        Holder(info).ReadAt(destination[..checked((int)(rowBytes * count))], info.Offset + first * rowBytes);
        return true;
    }

    /// <summary>The tensor <paramref name="name"/> as float32 values (row-major, as stored; another type read through its type).</summary>
    /// <exception cref="NotSupportedException">The tensor's ggml type id is not one GGUF's table here holds.</exception>
    public float[] Read(string name)
    {
        var (info, type) = Typed(name);
        var values = GC.AllocateUninitializedArray<float>(checked((int)info.Count));
        if (info.Type == 0)
        {
            Holder(info).ReadFloats(values, info.Offset);
            return values;
        }

        long columns = info.Dimensions.Length > 0 ? info.Dimensions[0] : 1, rowBytes = type.ByteCount(columns);
        if (columns == 0 || info.Count == 0 || type.ByteCount(2 * columns) != 2 * rowBytes)
        {
            type.Read(ReadStored(name), values);                            // rows that are not whole blocks: read whole
            return values;
        }

        // A piece of rows at a time through one pooled buffer of their bytes (each block's values from its own bytes: the
        // same values as the bytes read whole), so no copy of the tensor's bytes is made whole beside its values.
        long rows = info.Count / columns;
        int step = (int)Math.Clamp(PieceBytes / Math.Max(1, rowBytes), 1, rows);
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(step * rowBytes)));
        try
        {
            for (long first = 0; first < rows; first += step)
            {
                long count = Math.Min(step, rows - first);
                DecodeRows(info, type, first, values.AsSpan(checked((int)(first * columns)), checked((int)(count * columns))), buffer);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }

        return values;
    }

    // The most bytes of stored rows one piece of a whole read decodes at a time (GgufFile.Read).
    private const long PieceBytes = 1L << 22;

    /// <summary>
    /// Rows [<paramref name="firstRow"/>, + n) of the tensor <paramref name="name"/> counted in its innermost dimension's
    /// rows (ggml's first dimension's values a row, every outer dimension flattened) as float32 values into
    /// <paramref name="values"/> (n whole rows): their bytes alone read, through a pooled buffer.
    /// </summary>
    internal void ReadRows(string name, long firstRow, Span<float> values)
    {
        var (info, type) = Typed(name);
        long columns = info.Dimensions[0];
        if (columns == 0 || values.Length % columns != 0)
        {
            throw new InvalidDataException($"{name}: {values.Length} values are not whole rows of {columns}.");
        }

        if (info.Type == 0)
        {
            Holder(info).ReadFloats(values, info.Offset + firstRow * columns * sizeof(float));
            return;
        }

        // Rows of another type: their bytes (each row whole groups of the type's blocks, as ggml stores rows).
        byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(type.ByteCount(columns) * (values.Length / columns))));
        try
        {
            DecodeRows(info, type, firstRow, values, buffer);
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Rows [firstRow, + n) of a tensor of a type other than float32 (rows of ggml's first dimension, each whole groups of the
    // type's blocks) read into `buffer` (at least their bytes) and through the type into `values` (n whole rows).
    private void DecodeRows(GgufTensorInfo info, IElementType type, long firstRow, Span<float> values, byte[] buffer)
    {
        long columns = info.Dimensions[0], rowBytes = type.ByteCount(columns);
        var bytes = buffer.AsSpan(0, checked((int)(rowBytes * (values.Length / columns))));
        Holder(info).ReadAt(bytes, info.Offset + firstRow * rowBytes);
        type.Read(bytes, values);
    }

    // The entry of the tensor name and its type; an id GGUF's table here does not hold is refused.
    private (GgufTensorInfo Info, IElementType Type) Typed(string name)
    {
        var info = _tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"No tensor named '{name}' in {Path}.");
        return info.ElementType is { } type ? (info, type)
            : throw new NotSupportedException($"{name} in {Path} is stored as ggml type #{info.Type}, an id GGUF's table here does not hold.");
    }

    // Little-endian float32 values from the file at offset into values.
    private void ReadFloats(Span<float> values, long offset)
    {
        ReadAt(MemoryMarshal.AsBytes(values), offset);
        if (!BitConverter.IsLittleEndian)
        {
            var bits = MemoryMarshal.Cast<float, uint>(values);
            BinaryPrimitives.ReverseEndianness(bits, bits);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _file.Dispose();
        Interlocked.Exchange(ref _mapping, null)?.Dispose();               // its ranges keep the file mapped until they are disposed
        foreach (var part in _others)
        {
            part.Dispose();
        }
    }

    // The file mapped for its tensors' ranges (MapStoredInnerRows), made the first time one is asked.
    private Idrak.Abstraction.Devices.MappedFileReader? _mapping;

    // Whether MapStoredInnerRows maps rows of the tensor `name`: its rows whole groups of its type's blocks.
    internal bool MapsInnerRows(string name)
    {
        var (info, type) = Typed(name);
        long columns = info.Dimensions.Length > 0 ? info.Dimensions[0] : 1;
        return columns > 0 && type.ByteCount(2 * columns) == 2 * type.ByteCount(columns);
    }

    /// <summary>
    /// Rows [<paramref name="first"/>, + <paramref name="count"/>) of the tensor <paramref name="name"/> counted as
    /// <see cref="ReadStoredInnerRows"/> counts them, as its type stores them, mapped from the file where they lie
    /// (read-only: the system's page cache holds them once, nothing copied): a device whose kernels read system memory
    /// in place holds them so. Null where such a row is not whole groups of its type's blocks, or the range is empty.
    /// </summary>
    internal Idrak.Abstraction.Devices.FileMapping? MapStoredInnerRows(string name, long first, long count)
    {
        var (info, type) = Typed(name);
        long columns = info.Dimensions.Length > 0 ? info.Dimensions[0] : 1;
        if (columns == 0 || count <= 0)
        {
            return null;
        }

        long rows = info.Count / columns, rowBytes = type.ByteCount(columns);
        if (type.ByteCount(2 * columns) != 2 * rowBytes)
        {
            return null;
        }

        if (first < 0 || first + count > rows)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' ({rows} rows of {columns}).");
        }

        return Holder(info).Mapping().Map(info.Offset + first * rowBytes, rowBytes * count);
    }

    // This file mapped (read-only), made the first time it is asked.
    private Idrak.Abstraction.Devices.MappedFileReader Mapping()
    {
        var mapping = Volatile.Read(ref _mapping);
        if (mapping is null)
        {
            var made = Idrak.Abstraction.Devices.FileMapping.Open(Path);
            mapping = Interlocked.CompareExchange(ref _mapping, made, null) ?? made;
            if (!ReferenceEquals(mapping, made))
            {
                made.Dispose();                                            // another thread mapped it first
            }
        }

        return mapping;
    }

    // ------------------------------------------------------------------ header

    private long _position;

    // Each metadata entry's key and where its value lies (its type id, then the value) in the file, in file order.
    private readonly List<(string Key, long At, long Bytes)> _entries = [];

    /// <summary>The bytes of the file's header, its metadata and its tensor index (what comes before the data's alignment; a split model's first part's).</summary>
    public long HeaderBytes { get; private set; }

    /// <summary>
    /// The file's metadata entries in file order, each as GGUF stores it (its value's type id, then the value, unchanged):
    /// what a writer copies to keep a file's metadata whole, every key's type as the file gave it (GgufWriter). A split
    /// model's are its first part's, its <c>split.*</c> keys among them (a writer of one file leaves them out).
    /// </summary>
    public IReadOnlyList<GgufMetadataEntry> Entries()
    {
        var entries = new List<GgufMetadataEntry>(_entries.Count);
        foreach (var (key, at, bytes) in _entries)
        {
            var value = new byte[checked((int)bytes)];
            ReadAt(value, at);
            entries.Add(new GgufMetadataEntry(key, value));
        }

        return entries;
    }

    /// <summary>The bytes [<paramref name="offset"/>, + <paramref name="destination"/>'s length) of the file (a split model's part <paramref name="part"/>), as they lie.</summary>
    internal void ReadRange(Span<byte> destination, long offset, int part = 0) => (part == 0 ? this : _others[part - 1]).ReadAt(destination, offset);

    /// <summary>The GGUF type id that names <paramref name="type"/> (<see cref="TypeOfId"/>'s inverse, by description), or null for a type GGUF has no id for.</summary>
    public static int? IdOfType(IElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        for (int id = 0; id < 64; id++)
        {
            if (TypeOfId(id) is { } named && named.Description == type.Description)
            {
                return id;
            }
        }

        return null;
    }

    private void ReadHeader()
    {
        Span<byte> magic = stackalloc byte[4];
        ReadAt(magic, 0);
        _position = 4;
        if (!magic.SequenceEqual("GGUF"u8))
        {
            throw new InvalidDataException($"{Path} is not a GGUF file.");
        }

        Version = (int)U32();
        if (Version is < 2 or > 3)
        {
            throw new NotSupportedException($"{Path}: GGUF version {Version} is not supported (2 and 3 are).");
        }

        long tensors = checked((long)U64()), keys = checked((long)U64());
        // Each count bounded by the bytes left before anything is sized by it: a key has at least its name's length,
        // a type and one byte; a tensor at least its name's length, a dimension count, a type and an offset.
        CheckEntries(keys, 13, "metadata keys");
        CheckEntries(tensors, 24, "tensors");
        for (long i = 0; i < keys; i++)
        {
            string key = Str();
            long valueAt = _position;
            Metadata[key] = Value((int)U32(), 0);
            _entries.Add((key, valueAt, _position - valueAt));
        }

        var infos = new List<(string Name, int Type, long[] Dims, long Offset)>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        for (long i = 0; i < tensors; i++)
        {
            string name = Str();
            if (!names.Add(name))
            {
                throw new InvalidDataException($"{Path}: the tensor '{name}' is listed twice (a GGUF names each tensor once).");
            }

            uint dims = U32();
            if (dims > MaxDimensions)
            {
                throw new InvalidDataException($"{Path}: the tensor '{name}' has {dims} dimensions; GGUF tensors have at most {MaxDimensions}.");
            }

            var shape = new long[dims];
            for (int d = 0; d < shape.Length; d++)
            {
                ulong size = U64();
                shape[d] = size <= long.MaxValue ? (long)size
                    : throw new InvalidDataException($"{Path}: the tensor '{name}' has a dimension of {size} elements.");
            }

            int type = (int)U32();
            long offset = checked((long)U64());
            infos.Add((name, type, shape, offset));
        }

        long alignment = Get("general.alignment", 32L);
        alignment = alignment > 0 ? alignment : 32;
        HeaderBytes = _position;
        long dataStart = (_position + alignment - 1) / alignment * alignment;
        foreach (var (name, type, dims, offset) in infos)
        {
            _tensors[name] = new GgufTensorInfo(name, type, dims, dataStart + offset);
        }
    }

    private object Value(int type, int depth)
    {
        switch (type)
        {
            case 0: return (long)Bytes(1)[0];
            case 1: return (long)(sbyte)Bytes(1)[0];
            case 2: return (long)BinaryPrimitives.ReadUInt16LittleEndian(Bytes(2));
            case 3: return (long)BinaryPrimitives.ReadInt16LittleEndian(Bytes(2));
            case 4: return (long)U32();
            case 5: return (long)BinaryPrimitives.ReadInt32LittleEndian(Bytes(4));
            case 6: return (double)BinaryPrimitives.ReadSingleLittleEndian(Bytes(4));
            case 7: return Bytes(1)[0] != 0;
            case 8: return Str();
            case 10: return U64() is var u && u <= long.MaxValue ? (long)u : (object)u;
            case 11: return BinaryPrimitives.ReadInt64LittleEndian(Bytes(8));
            case 12: return BinaryPrimitives.ReadDoubleLittleEndian(Bytes(8));
            case 9:
                if (depth > 8)
                {
                    throw new InvalidDataException($"{Path}: metadata nests too deeply.");
                }

                int itemType = (int)U32();
                long count = checked((long)U64());
                switch (itemType)
                {
                    case 0: return ReadArray<byte>(count);
                    case 1: return ReadArray<sbyte>(count);
                    case 2: return Array.ConvertAll(ReadArray<ushort>(count), x => (long)x);
                    case 3: return Array.ConvertAll(ReadArray<short>(count), x => (long)x);
                    case 4: return Array.ConvertAll(ReadArray<uint>(count), x => (long)x);
                    case 5: return Array.ConvertAll(ReadArray<int>(count), x => (long)x);
                    case 6: return ReadArray<float>(count);
                    case 7: return Array.ConvertAll(ReadArray<byte>(count), x => x != 0);
                    case 10: return Array.ConvertAll(ReadArray<ulong>(count), x => unchecked((long)x));
                    case 11: return ReadArray<long>(count);
                    case 12: return ReadArray<double>(count);
                    case 8:
                        CheckCount(count, 8);                      // each string has at least its 8-byte length
                        var strings = new string[count];
                        for (long i = 0; i < count; i++)
                        {
                            strings[i] = Str();
                        }

                        return strings;
                    case 9:
                        CheckCount(count, 12);                     // each array has at least its type and count
                        var items = new object[count];
                        for (long i = 0; i < count; i++)
                        {
                            items[i] = Value(itemType, depth + 1);
                        }

                        return items;
                    default:
                        throw new InvalidDataException($"{Path}: unknown metadata array item type {itemType}.");
                }

            default:
                throw new InvalidDataException($"{Path}: unknown metadata type {type}.");
        }
    }

    private readonly byte[] _scratch = new byte[8];

    // A metadata array of fixed-width items, read in one block straight into the array (GGUF is little-endian).
    private T[] ReadArray<T>(long count) where T : unmanaged
    {
        int size = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        CheckCount(count, size);
        var array = new T[count];
        var bytes = MemoryMarshal.AsBytes(array.AsSpan());
        ReadAt(bytes, _position);
        _position += bytes.Length;
        if (!BitConverter.IsLittleEndian && size > 1)
        {
            switch (size)
            {
                case 2: BinaryPrimitives.ReverseEndianness(MemoryMarshal.Cast<byte, ushort>(bytes), MemoryMarshal.Cast<byte, ushort>(bytes)); break;
                case 4: BinaryPrimitives.ReverseEndianness(MemoryMarshal.Cast<byte, uint>(bytes), MemoryMarshal.Cast<byte, uint>(bytes)); break;
                default: BinaryPrimitives.ReverseEndianness(MemoryMarshal.Cast<byte, ulong>(bytes), MemoryMarshal.Cast<byte, ulong>(bytes)); break;
            }
        }

        return array;
    }

    // The most dimensions a GGUF tensor has (ggml's GGML_MAX_DIMS).
    private const int MaxDimensions = 4;

    // A header count of entries of at least itemBytes bytes each must fit in the rest of the file.
    private void CheckEntries(long count, int itemBytes, string what)
    {
        long left = _file.Length - _position;
        if (count < 0 || count > left / itemBytes)
        {
            throw new InvalidDataException($"{Path}: the header lists {count} {what}, which do not fit in the {left} bytes left.");
        }
    }

    // An array of count items of at least itemBytes bytes each must fit in the rest of the file.
    private void CheckCount(long count, int itemBytes)
    {
        long left = _file.Length - _position;
        if (count < 0 || count > left / itemBytes || count > Array.MaxLength)
        {
            throw new InvalidDataException($"{Path}: a metadata array of {count} items at byte {_position} does not fit in the {left} bytes left.");
        }
    }

    private ReadOnlySpan<byte> Bytes(int count)
    {
        var span = _scratch.AsSpan(0, count);
        ReadAt(span, _position);
        _position += count;
        return span;
    }

    private uint U32() => BinaryPrimitives.ReadUInt32LittleEndian(Bytes(4));

    private ulong U64() => BinaryPrimitives.ReadUInt64LittleEndian(Bytes(8));

    private string Str()
    {
        ulong length = U64();
        if (length > 1 << 28 || length > (ulong)(_file.Length - _position))
        {
            throw new InvalidDataException($"{Path}: a string of {length} bytes at byte {_position} (the file has {_file.Length - _position} bytes left).");
        }

        // Read into the stack or a pooled buffer: only the string is kept.
        int count = (int)length;
        byte[]? rented = null;
        Span<byte> bytes = count <= 256 ? stackalloc byte[256] : (rented = System.Buffers.ArrayPool<byte>.Shared.Rent(count));
        try
        {
            ReadAt(bytes[..count], _position);
            _position += count;
            return Encoding.UTF8.GetString(bytes[..count]);
        }
        finally
        {
            if (rented is not null)
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(rented);
            }
        }
    }

    private void ReadAt(Span<byte> destination, long offset)
    {
        while (!destination.IsEmpty)
        {
            int read = RandomAccess.Read(_file.SafeFileHandle, destination, offset);
            if (read <= 0)
            {
                throw new EndOfStreamException($"{Path} ends early.");
            }

            destination = destination[read..];
            offset += read;
        }
    }
}

/// <summary>
/// llama.cpp's gguf-split naming: a split model's part <c>i</c> of <c>n</c> is <c>PREFIX-iiiii-of-nnnnn.gguf</c> (five
/// digits each, from 1).
/// </summary>
internal static class GgufSplits
{
    private const string Suffix = ".gguf";

    // `path`'s prefix, part number (from 1) and count where it is named as a split model's part.
    internal static bool TryName(string path, out string prefix, out int no, out int count)
    {
        (prefix, no, count) = ("", 0, 0);
        // "-00001-of-00003.gguf": a dash, five digits, "-of-", five digits, ".gguf".
        const int Tail = 1 + 5 + 4 + 5;
        if (path.Length < Tail + Suffix.Length + 1 || !path.EndsWith(Suffix, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        var tail = path.AsSpan(path.Length - Suffix.Length - Tail, Tail);
        if (tail[0] != '-' || !tail.Slice(6, 4).Equals("-of-", StringComparison.OrdinalIgnoreCase)
            || !int.TryParse(tail.Slice(1, 5), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out no)
            || !int.TryParse(tail.Slice(10, 5), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out count)
            || no < 1 || count < 1 || no > count)
        {
            (no, count) = (0, 0);
            return false;
        }

        prefix = path[..(path.Length - Suffix.Length - Tail)];
        return true;
    }

    // Part `no` (from 1) of `count` of the split model `prefix`.
    internal static string PartPath(string prefix, int no, int count) =>
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{prefix}-{no:D5}-of-{count:D5}{Suffix}");

    // Every part of the split model `path` is named a part of (those on disk, in order), else `path` alone.
    internal static IReadOnlyList<string> PartsOf(string path)
    {
        if (!TryName(path, out string prefix, out _, out int count))
        {
            return [path];
        }

        var parts = new List<string>(count);
        for (int i = 1; i <= count; i++)
        {
            if (File.Exists(PartPath(prefix, i, count)))
            {
                parts.Add(PartPath(prefix, i, count));
            }
        }

        return parts;
    }

    // A split model's first part where `path` is named as one of its parts, else `path`.
    internal static string FirstPartOf(string path) => TryName(path, out string prefix, out int no, out int count) && no != 1 ? PartPath(prefix, 1, count) : path;

    // The model a folder holds where its .gguf files (at its top) are one model: one file, or every part of one split model
    // (its first part); else null.
    internal static string? ModelIn(string folder)
    {
        if (!Directory.Exists(folder) || File.Exists(System.IO.Path.Combine(folder, "config.json")))
        {
            return null;
        }

        var files = Directory.GetFiles(folder, "*" + Suffix);
        if (files.Length == 1)
        {
            return files[0];
        }

        if (files.Length == 0 || !TryName(files[0], out string prefix, out _, out int count) || files.Length != count)
        {
            return null;
        }

        for (int i = 1; i <= count; i++)
        {
            if (!files.Any(f => string.Equals(System.IO.Path.GetFullPath(f), System.IO.Path.GetFullPath(PartPath(prefix, i, count)), StringComparison.OrdinalIgnoreCase)))
            {
                return null;
            }
        }

        return PartPath(prefix, 1, count);
    }
}
