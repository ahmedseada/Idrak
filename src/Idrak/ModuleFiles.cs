// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak;

/// <summary>
/// Weights files of modules (.ikw): <see cref="Save(Module, string)"/> writes every parameter and buffer, with the packed
/// weights of linear layers (<see cref="IPackableLinear"/>: <see cref="Linear"/>) and <see cref="Embedding"/> layers as they are; <see cref="Load(Module, string)"/> reads
/// them back into a module of the same architecture.
/// </summary>
public static class ModuleFiles
{
    private const uint FileMagic = 0x3257_4B49; // "IKW2": parameters followed by buffers (float32)
    private const uint FileMagic3 = 0x3357_4B49; // "IKW3": int8 layers, then tensors each with an element type
    private const uint FileMagic4 = 0x3457_4B49; // "IKW4": int8 layers, bfloat16 layers, then tensors as in IKW3
    private const byte RegisteredType = 255; // a tensor's type byte: a registered element type follows (WriteRegistered)
    private const uint FileMagic5 = 0x3557_4B49; // "IKW5": int8, bfloat16, int4 layers, bfloat16 embeddings, then tensors as in IKW3

    /// <summary>Writes all parameter values to a binary file (float32).</summary>
    public static void Save(this Module module, string path) => Save(module, path, WeightFormat.Float32);

    /// <summary>
    /// Writes all parameter values to a binary file in <paramref name="format"/>: Float16 and BFloat16 halve the file
    /// (values are rounded; they are float32 again after loading). Packed weights (int8, 4-bit, bfloat16 and formats of
    /// one's own) are always stored as they are.
    /// </summary>
    public static void Save(this Module module, string path, WeightFormat format)
    {
        using var stream = File.Create(path);
        module.Save(stream, format);
    }

    /// <summary>Writes all parameter values to <paramref name="stream"/> (the same format as <see cref="Save(Module, string)"/>); the stream stays open.</summary>
    public static void Save(this Module module, Stream stream) => Save(module, stream, WeightFormat.Float32);

    /// <summary>Writes all parameter values to <paramref name="stream"/> in <paramref name="format"/>; the stream stays open.</summary>
    public static void Save(this Module module, Stream stream, WeightFormat format) => Write(module, stream, null, format);

    /// <summary>
    /// Writes the module's matrices to a binary file in <paramref name="type"/>, any registered element type with an
    /// encoder (<see cref="ElementTypes"/>, <see cref="ElementType.FromFloat32"/>), and every other tensor in
    /// <paramref name="rest"/>: those that are no matrix (biases, norm gains, convolution weights) and matrices whose rows
    /// are not whole blocks of the type on byte boundaries. A signed integer type's matrices are stored with a scale per
    /// row. float32, float16 and bfloat16 hold every tensor, as <see cref="Save(Module, string, WeightFormat)"/> writes
    /// them. Values are rounded to the type; they are float32 again after <see cref="Load(Module, string)"/>, which needs
    /// the type registered under its name. Packed weights are always stored as they are.
    /// </summary>
    /// <exception cref="NotSupportedException">Nothing writes the type, or it holds no weights.</exception>
    /// <exception cref="NotRegisteredException">The type is not registered in <see cref="ElementTypes"/>: its file could not be loaded.</exception>
    public static void Save(this Module module, string path, ElementType type, WeightFormat rest = WeightFormat.Float32)
    {
        CheckSaves(type);
        using var stream = File.Create(path);
        module.Save(stream, type, rest);
    }

    /// <summary>Writes the module to <paramref name="stream"/> as <see cref="Save(Module, string, ElementType, WeightFormat)"/> writes a file; the stream stays open.</summary>
    /// <exception cref="NotSupportedException">Nothing writes the type, or it holds no weights.</exception>
    /// <exception cref="NotRegisteredException">The type is not registered in <see cref="ElementTypes"/>: its file could not be loaded.</exception>
    public static void Save(this Module module, Stream stream, ElementType type, WeightFormat rest = WeightFormat.Float32)
    {
        CheckSaves(type);
        if (WeightEncoding.PlainFormat(type) is { } plain)
        {
            Write(module, stream, null, plain);
            return;
        }

        Write(module, stream, type, rest);
    }

    private static void CheckSaves(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        WeightEncoding.CheckSaves(type);
        var registered = ElementTypes.Get(type.Name);                          // a file names its type: Load finds it by the name
        if (registered.BlockSize != type.BlockSize || registered.BlockBits != type.BlockBits)
        {
            throw new ArgumentException($"The element type registered as {type.Name} is {registered.Describe()}, not this one, {type.Describe()}: a file saved in it could not be loaded.", nameof(type));
        }
    }

    // `matrices`: the registered type matrices are stored in, or null; every other tensor in `format`.
    private static void Write(Module module, Stream stream, ElementType? matrices, WeightFormat format)
    {
        // IKW3: the int8 layers (by position among the packable linear layers), then each tensor with its element type.
        var linears = module.Descendants().OfType<IPackableLinear>().ToList();
        var int8 = Holding(linears, PackedFormat.Int8);
        var half = Holding(linears, PackedFormat.BFloat16);
        var int4 = Holding(linears, PackedFormat.Int4);
        var tables = module.Descendants().OfType<Embedding>().Select((e, i) => (e, i)).Where(p => p.e.BFloat16 is not null).ToList();
        var exact = int8.SelectMany(p => new[] { p.Weight.PackedValues, p.Weight.ScaleValues! }).Concat(half.Select(p => p.Weight.PackedValues))
            .Concat(int4.SelectMany(p => new[] { p.Weight.PackedValues, p.Weight.ScaleValues! }))
            .Concat(tables.Select(p => p.e.BFloat16!.Packed))
            .Concat(linears.Where(l => l.PackedWeight is { } packed && packed is not IKernelPackedWeight).SelectMany(l => l.PackedWeight!.Buffers()))   // formats of one's own
            .Concat(module.Descendants().OfType<Embedding>().Where(e => e.Stored is not null).SelectMany(e => e.Stored!.Buffers()))                    // tables stored in an element type
            .ToHashSet(ReferenceEqualityComparer.Instance);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        var parameters = module.Parameters().Concat(module.Buffers()).ToList();
        bool five = int4.Count > 0 || tables.Count > 0;
        writer.Write(five ? FileMagic5 : half.Count > 0 ? FileMagic4 : FileMagic3);
        writer.Write(int8.Count);
        foreach (var (_, index) in int8)
        {
            writer.Write(index);
        }

        if (half.Count > 0 || five)
        {
            writer.Write(half.Count);
            foreach (var (_, index) in half)
            {
                writer.Write(index);
            }
        }

        if (five)
        {
            writer.Write(int4.Count);
            foreach (var (_, index) in int4)
            {
                writer.Write(index);
            }

            writer.Write(tables.Count);
            foreach (var (_, index) in tables)
            {
                writer.Write(index);
            }
        }

        writer.Write(parameters.Count);
        foreach (var p in parameters)
        {
            writer.Write(p.Rank);
            foreach (int d in p.Shape)
            {
                writer.Write(d);
            }

            var values = p.ToArray();
            if (matrices is not null && !exact.Contains(p) && WeightEncoding.Stores(matrices, p.Shape))
            {
                WriteRegistered(writer, values, p.Shape[1], matrices);
                continue;
            }

            var type = exact.Contains(p) ? WeightFormat.Float32 : format;
            writer.Write((byte)type);
            writer.Flush();
            WeightEncoding.Write(stream, values, Plain(type));
        }
    }

    // A matrix in a registered type: 255, the type's name and block (what a load checks its registration against), whether
    // a scale per row follows, those scales as float32, then the rows' stored bytes.
    private static void WriteRegistered(BinaryWriter writer, float[] values, int columns, ElementType type)
    {
        var scales = WeightEncoding.TakesRowScales(type) ? WeightEncoding.RowScales(values, columns, type) : null;
        writer.Write(RegisteredType);
        writer.Write(type.Name);
        writer.Write(type.BlockSize);
        writer.Write(type.BlockBits);
        writer.Write(scales is not null);
        writer.Flush();
        if (scales is not null)
        {
            WeightEncoding.Write(writer.BaseStream, scales, ElementType.Float32);
        }

        WeightEncoding.Write(writer.BaseStream, values, type, scales is null ? 0 : columns, scales);
    }

    // The rows of a matrix WriteRegistered wrote (its type byte read already), as float32.
    private static void ReadRegistered(BinaryReader reader, Span<float> values, int[] shape, string source, ref byte[] buffer)
    {
        string name = reader.ReadString();
        int blockSize = reader.ReadInt32(), blockBits = reader.ReadInt32();
        bool scaled = reader.ReadBoolean();
        var type = ElementTypes.Get(name);
        if (type.BlockSize != blockSize || type.BlockBits != blockBits)
        {
            throw new InvalidDataException($"{source} stores weights as {name} in blocks of {blockSize} values and {blockBits} bits; the element type registered under that name has blocks of {type.BlockSize} values and {type.BlockBits} bits.");
        }

        if (shape.Length != 2 || !WeightEncoding.WholeRows(type, shape[1]))
        {
            throw new InvalidDataException($"{source} stores a tensor of {Tensor.FormatShape(shape)} as {name}, whose blocks do not fill its rows.");
        }

        int rows = shape[0], columns = shape[1];
        float[]? scales = null;
        if (scaled)
        {
            scales = new float[rows];
            var bytes = Room(ref buffer, rows * 4L);
            reader.BaseStream.ReadExactly(bytes);
            WeightCodec.For(WeightFormat.Float32).Decode(bytes, scales);
        }

        // Whole rows are whole blocks: read a chunk of them at a time.
        long rowBytes = type.ByteCount(columns);
        int chunk = (int)Math.Clamp((8 << 20) / rowBytes, 1, rows);
        for (int first = 0; first < rows; first += chunk)
        {
            int n = Math.Min(chunk, rows - first);
            var bytes = Room(ref buffer, n * rowBytes);
            reader.BaseStream.ReadExactly(bytes);
            var part = values.Slice(first * columns, n * columns);
            WeightEncoding.Decode(type, bytes, part);
            for (int r = 0; scales is not null && r < n; r++)
            {
                WeightEncoding.Scale(part.Slice(r * columns, columns), scales[first + r]);
            }
        }
    }

    // `length` bytes of a buffer grown to the largest asked for.
    private static Span<byte> Room(ref byte[] buffer, long length)
    {
        if (buffer.Length < length)
        {
            buffer = GC.AllocateUninitializedArray<byte>(checked((int)length));
        }

        return buffer.AsSpan(0, (int)length);
    }

    private static ElementType Plain(WeightFormat format) => format switch
    {
        WeightFormat.Float32 => ElementType.Float32,
        WeightFormat.Float16 => ElementType.Float16,
        WeightFormat.BFloat16 => ElementType.BFloat16,
        _ => throw new ArgumentOutOfRangeException(nameof(format), format, "Weights are stored as Float32, Float16 or BFloat16; another type is given as its ElementType."),
    };

    // The layers holding weights in the built-in `format`, each with its position among `linears` (what the file records).
    private static List<(IKernelPackedWeight Weight, int Index)> Holding(List<IPackableLinear> linears, PackedFormat format)
    {
        var holding = new List<(IKernelPackedWeight, int)>();
        for (int i = 0; i < linears.Count; i++)
        {
            if (linears[i].PackedWeight is IKernelPackedWeight weight && weight.Format == format)
            {
                holding.Add((weight, i));
            }
        }

        return holding;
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
        if (magic is not (FileMagic or FileMagic3 or FileMagic4 or FileMagic5))
        {
            throw new InvalidDataException($"{source} is not a Idrak weights file.");
        }

        if (magic is FileMagic3 or FileMagic4 or FileMagic5)
        {
            // Layers stored as int8, int4 or bfloat16 get room for their packed weights first (allocated, not computed: the
            // file's values replace them).
            var linears = module.Descendants().OfType<IPackableLinear>().ToList();
            int quantized = reader.ReadInt32();
            for (int i = 0; i < quantized; i++)
            {
                int index = reader.ReadInt32();
                if (index >= linears.Count)
                {
                    throw new InvalidDataException($"The file quantizes Linear layer {index}, but the model has {linears.Count}.");
                }

                linears[index].Reserve(PackedFormat.Int8);
            }

            int halves = magic is FileMagic4 or FileMagic5 ? reader.ReadInt32() : 0;
            for (int i = 0; i < halves; i++)
            {
                int index = reader.ReadInt32();
                if (index >= linears.Count)
                {
                    throw new InvalidDataException($"The file stores Linear layer {index} as bfloat16, but the model has {linears.Count}.");
                }

                linears[index].Reserve(PackedFormat.BFloat16);
            }

            int nibbles = magic == FileMagic5 ? reader.ReadInt32() : 0;
            for (int i = 0; i < nibbles; i++)
            {
                int index = reader.ReadInt32();
                if (index >= linears.Count)
                {
                    throw new InvalidDataException($"The file stores Linear layer {index} as int4, but the model has {linears.Count}.");
                }

                linears[index].Reserve(PackedFormat.Int4);
            }

            var embeddings = module.Descendants().OfType<Embedding>().ToList();
            int tables = magic == FileMagic5 ? reader.ReadInt32() : 0;
            for (int i = 0; i < tables; i++)
            {
                int index = reader.ReadInt32();
                if (index >= embeddings.Count)
                {
                    throw new InvalidDataException($"The file stores Embedding {index} as bfloat16, but the model has {embeddings.Count}.");
                }

                embeddings[index].LoadAsBFloat16();
            }
        }

        var parameters = module.Parameters().Concat(module.Buffers()).ToList();
        int count = reader.ReadInt32();
        if (count != parameters.Count)
        {
            throw new InvalidDataException($"The file has {count} parameter tensors but the model has {parameters.Count}.");
        }

        // One buffer for the stored bytes and one for decoded values, grown to the largest tensor, instead of new arrays
        // for every tensor.
        byte[] buffer = [];
        float[] decoded = [];
        foreach (var p in parameters)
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

            var type = magic is FileMagic3 or FileMagic4 or FileMagic5 ? (WeightFormat)reader.ReadByte() : WeightFormat.Float32;
            if ((byte)type == RegisteredType)
            {
                if (decoded.Length < p.Size)
                {
                    decoded = GC.AllocateUninitializedArray<float>(p.Size);
                }

                ReadRegistered(reader, decoded.AsSpan(0, p.Size), shape, source, ref buffer);
                p.Load(decoded.AsSpan(0, p.Size));
                continue;
            }

            var codec = WeightCodec.For(type);
            int length = p.Size * codec.BytesPerValue;
            var bytes = Room(ref buffer, length);
            reader.BaseStream.ReadExactly(bytes);
            if (type == WeightFormat.Float32 && BitConverter.IsLittleEndian)
            {
                p.Load(MemoryMarshal.Cast<byte, float>(bytes));                       // the stored bytes are the values
            }
            else
            {
                if (decoded.Length < p.Size)
                {
                    decoded = GC.AllocateUninitializedArray<float>(p.Size);
                }

                var values = decoded.AsSpan(0, p.Size);
                codec.Decode(bytes, values);
                p.Load(values);
            }
        }
    }
}
