// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Types;
using Idrak.Layers;

namespace Idrak;

/// <summary>
/// Weights files of modules (.ikw): <see cref="Save(Module, string)"/> writes every parameter and buffer in its own type
/// (a layer's weight kept as stored as its stored bytes, never widened; float32 as its values), the type named beside it;
/// <see cref="Load(Module, string)"/> reads them back into a module of the same architecture, each tensor's bytes into the
/// module's tensor of that type. Older files load too: float32 files (IKW2), files with float16 or bfloat16 values (IKW3
/// to IKW5), and files holding the packed layers Idrak once had (int8 bytes with a scale for each output, 4-bit codes
/// with a scale for each 32 inputs of an output, bfloat16 weights and tables), each made the stored type that holds the
/// same values bit for bit (int8's rows with their scale, int4's rows with their group scales, bfloat16).
/// </summary>
public static class ModuleFiles
{
    private const uint FileMagic = 0x3257_4B49; // "IKW2": parameters followed by buffers (float32)
    private const uint FileMagic3 = 0x3357_4B49; // "IKW3": int8 layers, then tensors each with an old weight format
    private const uint FileMagic4 = 0x3457_4B49; // "IKW4": int8 layers, bfloat16 layers, then tensors as in IKW3
    private const uint FileMagic5 = 0x3557_4B49; // "IKW5": int8, bfloat16, int4 layers, bfloat16 embeddings, then tensors as in IKW3
    private const uint FileMagic6 = 0x3657_4B49; // "IKW6": tensors each in its own type, by the type's name

    // The old files' per-tensor formats (the old WeightFormat): their values as stored.
    private const byte OldFloat32 = 0, OldFloat16 = 1, OldBFloat16 = 2;

    // The old packed layers' 4-bit scale groups: a scale for each 32 inputs of an output.
    private const int OldInt4Group = 32;

    // What an old file says a layer holds (by its position among the module's Linear layers, or Embedding layers).
    private enum OldPacked : byte { None, Int8, BFloat16, Int4 }

    /// <summary>Writes every parameter and buffer to a binary file, each in its own type.</summary>
    public static void Save(this Module module, string path)
    {
        using var stream = File.Create(path);
        module.Save(stream);
    }

    /// <summary>Writes every parameter and buffer to <paramref name="stream"/> (the same format as <see cref="Save(Module, string)"/>); the stream stays open.</summary>
    public static void Save(this Module module, Stream stream)
    {
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        var parameters = module.Parameters().Concat(module.Buffers()).ToList();
        writer.Write(FileMagic6);
        writer.Write(parameters.Count);
        foreach (var p in parameters)
        {
            writer.Write(p.Rank);
            foreach (int d in p.Shape)
            {
                writer.Write(d);
            }

            if (Floats(p))
            {
                writer.Write(F32.Type.Name);
                var values = p.ToArray();
                writer.Write((long)values.Length * sizeof(float));
                if (!BitConverter.IsLittleEndian)
                {
                    var bits = MemoryMarshal.Cast<float, uint>(values.AsSpan());
                    BinaryPrimitives.ReverseEndianness(bits, bits);
                }

                writer.Write(MemoryMarshal.AsBytes(values.AsSpan()));                  // the values are the stored bytes
                continue;
            }

            var stored = p.ToBytes();                                                   // as its type stores them
            writer.Write(p.Type.Name);
            writer.Write(stored.LongLength);
            writer.Write(stored);
        }
    }

    /// <summary>Reads parameter values written by <see cref="Save(Module, string)"/> into this module. The architecture must match.</summary>
    public static void Load(this Module module, string path)
    {
        using var stream = File.OpenRead(path);
        Load(module, stream, path);
    }

    /// <summary>Reads parameter values written by <see cref="Idrak.ModuleFiles.Save(Module, Stream)"/> from <paramref name="stream"/>; the stream stays open.</summary>
    public static void Load(this Module module, Stream stream) => Load(module, stream, "The stream");

    private static void Load(Module module, Stream stream, string source)
    {
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        uint magic = reader.ReadUInt32();
        switch (magic)
        {
            case FileMagic:
                LoadOld(module, reader, source, typed: false);
                break;
            case FileMagic3 or FileMagic4 or FileMagic5:
                LoadOld(module, reader, source, typed: true, magic);
                break;
            case FileMagic6:
                LoadTyped(module, reader, source);
                break;
            default:
                throw new InvalidDataException($"{source} is not a Idrak weights file.");
        }
    }

    // Whether a tensor's stored words are float32's own (written and read as its values).
    private static bool Floats(Tensor p) => !p.Storage.Typed || p.Type.Native == NativeKind.Float32 && p.Type.Description.Values == 1;

    // IKW6: each tensor's type by name: the module's own tensor of that type takes the bytes as they are; a float32 tensor
    // takes another type's values read through it (the library's types, BuiltInTypes, and their rows).
    private static void LoadTyped(Module module, BinaryReader reader, string source)
    {
        var parameters = module.Parameters().Concat(module.Buffers()).ToList();
        int count = reader.ReadInt32();
        if (count != parameters.Count)
        {
            throw new InvalidDataException($"The file has {count} parameter tensors but the model has {parameters.Count}.");
        }

        byte[] buffer = [];
        foreach (var p in parameters)
        {
            ReadShape(reader, p);
            string name = reader.ReadString();
            long length = reader.ReadInt64();
            if (length < 0 || length > Array.MaxLength)
            {
                throw new InvalidDataException($"{source}: a tensor of {Tensor.FormatShape(p.Shape)} claims {length} bytes.");
            }

            if (buffer.Length < length)
            {
                buffer = GC.AllocateUninitializedArray<byte>((int)length);
            }

            var bytes = buffer.AsSpan(0, (int)length);
            reader.BaseStream.ReadExactly(bytes);
            bool floats = Floats(p);
            string own = floats ? F32.Type.Name : p.Type.Name;
            if (name == own)
            {
                if (floats)
                {
                    LoadFloats(p, bytes);
                }
                else
                {
                    p.LoadStored(bytes);
                }

                continue;
            }

            if (!floats)
            {
                throw new InvalidDataException($"{source} stores a tensor of {Tensor.FormatShape(p.Shape)} as {name}; the model holds it as {own}.");
            }

            var type = TypeNamed(name, p.Shape.Length > 0 ? p.Shape[^1] : 1)
                ?? throw new NotSupportedException($"{source} stores a tensor of {Tensor.FormatShape(p.Shape)} as {name}, which is not one of the library's types.");
            var values = GC.AllocateUninitializedArray<float>(p.Size);
            type.Read(bytes, values);
            p.Load(values);
        }
    }

    // The library's type of `name`, or one of its rows of `row` values (int8's rows, ...), or null.
    private static IElementType? TypeNamed(string name, int row)
    {
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (type.Name == name)
            {
                return type;
            }

            if (type.ForRow(row) is { } rows && rows.Name == name)
            {
                return rows;
            }
        }

        return null;
    }

    // IKW2 (float32 values) and IKW3 to IKW5 (the old packed layers first, then each tensor with its old format).
    private static void LoadOld(Module module, BinaryReader reader, string source, bool typed, uint magic = FileMagic)
    {
        var linears = module.Descendants().OfType<Linear>().ToList();
        var embeddings = module.Descendants().OfType<Embedding>().ToList();
        var packed = new OldPacked[linears.Count];
        var tables = new bool[embeddings.Count];
        if (typed)
        {
            void Layers(OldPacked kind, string what)
            {
                int listed = reader.ReadInt32();
                for (int i = 0; i < listed; i++)
                {
                    int index = reader.ReadInt32();
                    if ((uint)index >= (uint)linears.Count)
                    {
                        throw new InvalidDataException($"{source} stores Linear layer {index} as {what}, but the model has {linears.Count}.");
                    }

                    packed[index] = kind;
                }
            }

            Layers(OldPacked.Int8, "int8");
            if (magic is FileMagic4 or FileMagic5)
            {
                Layers(OldPacked.BFloat16, "bfloat16");
            }

            if (magic == FileMagic5)
            {
                Layers(OldPacked.Int4, "int4");
                int listed = reader.ReadInt32();
                for (int i = 0; i < listed; i++)
                {
                    int index = reader.ReadInt32();
                    if ((uint)index >= (uint)embeddings.Count)
                    {
                        throw new InvalidDataException($"{source} stores Embedding {index} as bfloat16, but the model has {embeddings.Count}.");
                    }

                    tables[index] = true;
                }
            }
        }

        // The packed layers get their stored type first (zeros, replaced as their tensors are read): each then lists its
        // bias as a parameter and its stored weight as a buffer, where the old layer listed its packed words (and scales).
        var placeholders = new Tensor?[linears.Count];
        int extra = 0;
        for (int i = 0; i < linears.Count; i++)
        {
            if (packed[i] == OldPacked.None)
            {
                continue;
            }

            var linear = linears[i];
            var type = StoredTypeOf(packed[i], linear.InFeatures);
            var placeholder = Tensor.Stored(type, new byte[type.ByteCount((long)linear.OutFeatures * linear.InFeatures)], [linear.OutFeatures, linear.InFeatures], linear.Device);
            linear.HoldStored(placeholder);
            placeholders[i] = placeholder;
            extra += packed[i] is OldPacked.Int8 or OldPacked.Int4 ? 1 : 0;          // packed words and scales: two tensors for one
        }

        var tablePlaceholders = new Tensor?[embeddings.Count];
        for (int i = 0; i < embeddings.Count; i++)
        {
            if (tables[i])
            {
                var embedding = embeddings[i];
                var table = Tensor.Stored(BF16.Type, new byte[BF16.Type.ByteCount((long)embedding.Vocabulary * embedding.Dim)], [embedding.Vocabulary, embedding.Dim],
                    embedding.Device);
                embedding.HoldStored(table);
                tablePlaceholders[i] = table;
            }
        }

        var parameters = module.Parameters().Concat(module.Buffers()).ToList();
        int count = reader.ReadInt32();
        if (count != parameters.Count + extra)
        {
            throw new InvalidDataException($"The file has {count} parameter tensors but the model has {parameters.Count + extra}.");
        }

        foreach (var p in parameters)
        {
            int layer = Array.FindIndex(placeholders, t => ReferenceEquals(t, p));
            if (layer >= 0)
            {
                var linear = linears[layer];
                int k = linear.InFeatures, n = linear.OutFeatures;
                float[] words = ReadOldValues(reader, source, typed);
                float[]? scales = packed[layer] is OldPacked.Int8 or OldPacked.Int4 ? ReadOldValues(reader, source, typed) : null;
                var type = StoredTypeOf(packed[layer], k);
                byte[] bytes = packed[layer] switch
                {
                    OldPacked.Int8 => Int8Rows(words, scales!, k, n, source),
                    OldPacked.Int4 => Int4Rows(words, scales!, k, n, source),
                    _ => BFloat16Transposed(words, k, n, source),
                };
                linear.HoldStored(Tensor.Stored(type, bytes, [n, k], linear.Device));
                continue;
            }

            int table = Array.FindIndex(tablePlaceholders, t => ReferenceEquals(t, p));
            if (table >= 0)
            {
                var embedding = embeddings[table];
                float[] words = ReadOldValues(reader, source, typed);
                embedding.HoldStored(Tensor.Stored(BF16.Type, BFloat16Rows(words, embedding.Vocabulary, embedding.Dim, source), [embedding.Vocabulary, embedding.Dim],
                    embedding.Device));
                continue;
            }

            ReadShape(reader, p);
            p.Load(ReadOldTensor(reader, source, typed, p.Size));
        }
    }

    // The stored type an old packed layer of `inputs` inputs becomes: int8's rows with their scale, int4's rows with a scale
    // for each 32, or bfloat16.
    private static IElementType StoredTypeOf(OldPacked kind, int inputs) => kind switch
    {
        OldPacked.Int8 => I8.Type.ForRow(inputs),
        OldPacked.Int4 => GroupScale.Of(I4.Type, inputs, Int4Unit(inputs)),
        _ => BF16.Type,
    };

    // The values each scale of an old 4-bit layer's row covers here: 32, or a divisor of 32 the row is a whole number of
    // (each old scale then written for each of its 32 inputs' units: the same products).
    internal static int Int4Unit(int inputs)
    {
        int a = inputs, b = OldInt4Group;
        while (b != 0)
        {
            (a, b) = (b, a % b);
        }

        return a;
    }

    // An old packed tensor (stored exactly as float32 words): its shape read and not checked against the module's (the old
    // layer's words have their own), its values.
    private static float[] ReadOldValues(BinaryReader reader, string source, bool typed)
    {
        var shape = new int[reader.ReadInt32()];
        long size = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            shape[i] = reader.ReadInt32();
            size *= shape[i];
        }

        if (size > Array.MaxLength)
        {
            throw new InvalidDataException($"{source}: a packed tensor of {Tensor.FormatShape(shape)} passes what one array holds.");
        }

        return ReadOldTensor(reader, source, typed, (int)size);
    }

    // A tensor's values after its shape: float32 in IKW2; in IKW3 to IKW5 its old format's byte, then its values in it.
    private static float[] ReadOldTensor(BinaryReader reader, string source, bool typed, int size)
    {
        byte format = typed ? reader.ReadByte() : OldFloat32;
        var type = format switch
        {
            OldFloat32 => F32.Type,
            OldFloat16 => F16.Type,
            OldBFloat16 => BF16.Type,
            _ => throw new InvalidDataException($"{source} stores a tensor in the old weight format #{format}, which old files never wrote (float32 0, float16 1, bfloat16 2)."),
        };
        var bytes = GC.AllocateUninitializedArray<byte>(checked((int)type.ByteCount(size)));
        reader.BaseStream.ReadExactly(bytes);
        var values = GC.AllocateUninitializedArray<float>(size);
        if (format == OldFloat32)
        {
            LoadInto(bytes, values);
        }
        else
        {
            type.Read(bytes, values);
        }

        return values;
    }

    private static void ReadShape(BinaryReader reader, Tensor p)
    {
        var shape = new int[reader.ReadInt32()];
        for (int i = 0; i < shape.Length; i++)
        {
            shape[i] = reader.ReadInt32();
        }

        if (!shape.AsSpan().SequenceEqual(p.Shape))
        {
            throw new InvalidDataException($"Shape mismatch: file has {Tensor.FormatShape(shape)}, model has {Tensor.FormatShape(p.Shape)}.");
        }
    }

    // Little-endian float32 bytes into a float32 tensor.
    private static void LoadFloats(Tensor p, ReadOnlySpan<byte> bytes)
    {
        var values = GC.AllocateUninitializedArray<float>(p.Size);
        LoadInto(bytes, values);
        p.Load(values);
    }

    private static void LoadInto(ReadOnlySpan<byte> bytes, Span<float> values)
    {
        MemoryMarshal.Cast<byte, float>(bytes[..(values.Length * sizeof(float))]).CopyTo(values);
        if (!BitConverter.IsLittleEndian)
        {
            var bits = MemoryMarshal.Cast<float, uint>(values);
            BinaryPrimitives.ReverseEndianness(bits, bits);
        }
    }

    /// <summary>
    /// An old int8 layer's values as int8's rows (<see cref="IElementType.ForRow"/> of <see cref="I8"/>): the old packing
    /// held W [inputs, outputs] (k by n) as signed bytes, each input's row padded to a multiple of 4, with a scale for each
    /// output; a value was its byte times its output's scale. Output j's row here is that scale, then its k bytes: the
    /// same products, bit for bit.
    /// </summary>
    internal static byte[] Int8Rows(ReadOnlySpan<float> words, ReadOnlySpan<float> scales, int k, int n, string source = "The file")
    {
        int stride = (n + 3) / 4 * 4;
        if ((long)words.Length * sizeof(float) < (long)k * stride || scales.Length != n)
        {
            throw new InvalidDataException($"{source}: an int8 layer of [{k}, {n}] needs {(long)k * stride / 4} words and {n} scales, not {words.Length} and {scales.Length}.");
        }

        var codes = MemoryMarshal.AsBytes(words);
        int row = 4 + k;
        var bytes = new byte[(long)n * row];
        for (int j = 0; j < n; j++)
        {
            var into = bytes.AsSpan(j * row, row);
            BinaryPrimitives.WriteSingleLittleEndian(into, scales[j]);
            for (int kk = 0; kk < k; kk++)
            {
                into[4 + kk] = codes[kk * stride + j];
            }
        }

        return bytes;
    }

    /// <summary>
    /// An old 4-bit layer's values as int4's rows with their group scales (<see cref="GroupScale"/>): the old packing held
    /// W [inputs, outputs] (k by n) as signed 4-bit codes, eight outputs to a 32-bit word (output c at bits 4 · (c mod 8)),
    /// each input's row ⌈n / 8⌉ words, with a scale for each 32 inputs of each output (row block g's scales ⌈n / 8⌉ · 8
    /// apart, the last block as long as k leaves it); a value was its code times its scale. Output j's row here is a scale
    /// for each <see cref="Int4Unit"/> inputs (32 where k is a whole number of 32s; each old scale repeated over its
    /// units otherwise), then its k codes, two to a byte (the lower first): the same products, bit for bit.
    /// </summary>
    internal static byte[] Int4Rows(ReadOnlySpan<float> words, ReadOnlySpan<float> scales, int k, int n, string source = "The file")
    {
        int perRow = (n + 7) / 8, groups = (k + OldInt4Group - 1) / OldInt4Group, unit = Int4Unit(k), units = k / unit;
        if (words.Length < (long)k * perRow || scales.Length < (long)groups * perRow * 8)
        {
            throw new InvalidDataException($"{source}: an int4 layer of [{k}, {n}] needs {(long)k * perRow} words and {(long)groups * perRow * 8} scales, not {words.Length} and {scales.Length}.");
        }

        var packed = MemoryMarshal.Cast<float, uint>(words);
        int row = 4 * units + (k + 1) / 2;
        var bytes = new byte[(long)n * row];
        for (int j = 0; j < n; j++)
        {
            var into = bytes.AsSpan(j * row, row);
            for (int u = 0; u < units; u++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(into[(4 * u)..], scales[u * unit / OldInt4Group * perRow * 8 + j]);
            }

            for (int kk = 0; kk < k; kk++)
            {
                uint word = BitConverter.IsLittleEndian ? packed[kk * perRow + (j >> 3)] : BinaryPrimitives.ReverseEndianness(packed[kk * perRow + (j >> 3)]);
                int code = (int)(word >> (4 * (j & 7))) & 0xF;                          // the nibble as stored (its sign in bit 3)
                into[4 * units + kk / 2] |= (byte)(code << (4 * (kk & 1)));
            }
        }

        return bytes;
    }

    /// <summary>
    /// An old bfloat16 layer's weight as bfloat16 [outputs, inputs]: the old packing held W [inputs, outputs] (k by n) as
    /// bfloat16 bits, each input's row padded to an even count, two to a 32-bit word.
    /// </summary>
    internal static byte[] BFloat16Transposed(ReadOnlySpan<float> words, int k, int n, string source = "The file")
    {
        int stride = (n + 1) / 2 * 2;
        var halves = MemoryMarshal.Cast<float, ushort>(words);
        if (halves.Length < (long)k * stride)
        {
            throw new InvalidDataException($"{source}: a bfloat16 layer of [{k}, {n}] needs {(long)k * stride / 2} words, not {words.Length}.");
        }

        var bytes = new byte[(long)n * k * 2];
        for (int j = 0; j < n; j++)
        {
            for (int kk = 0; kk < k; kk++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * (j * k + kk)), Bits(halves[kk * stride + j]));
            }
        }

        return bytes;
    }

    /// <summary>An old bfloat16 table as bfloat16 [vocabulary, dim]: the old packing held its rows as bfloat16 bits, each padded to an even count.</summary>
    internal static byte[] BFloat16Rows(ReadOnlySpan<float> words, int rows, int columns, string source = "The file")
    {
        int stride = (columns + 1) / 2 * 2;
        var halves = MemoryMarshal.Cast<float, ushort>(words);
        if (halves.Length < (long)rows * stride)
        {
            throw new InvalidDataException($"{source}: a bfloat16 table of [{rows}, {columns}] needs {(long)rows * stride / 2} words, not {words.Length}.");
        }

        var bytes = new byte[(long)rows * columns * 2];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * (r * columns + c)), Bits(halves[r * stride + c]));
            }
        }

        return bytes;
    }

    // A bfloat16's bits as the old words held them in this machine's order.
    private static ushort Bits(ushort half) => BitConverter.IsLittleEndian ? half : BinaryPrimitives.ReverseEndianness(half);
}
