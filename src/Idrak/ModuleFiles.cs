// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak;

/// <summary>
/// Weights files of modules (.ikw): <see cref="Save(Module, string)"/> writes every parameter and buffer, with the packed
/// weights of linear layers (<see cref="IPackableLinear"/>: <see cref="Linear"/>), those kept in a checkpoint's format among
/// them (<see cref="StoredWeight"/>), and of <see cref="Embedding"/> layers as they are; <see cref="Load(Module, string)"/>
/// reads them back into a module of the same architecture. Tensors are written and read a piece at a time
/// (<see cref="ComputeResources.WeightPieceBytes"/>), so neither needs a second copy of a large one.
/// </summary>
public static class ModuleFiles
{
    private const uint FileMagic = 0x3257_4B49; // "IKW2": parameters followed by buffers (float32)
    private const uint FileMagic3 = 0x3357_4B49; // "IKW3": int8 layers, then tensors each with an element type
    private const uint FileMagic4 = 0x3457_4B49; // "IKW4": int8 layers, bfloat16 layers, then tensors as in IKW3
    private const byte RegisteredType = 255; // a tensor's type byte: a registered element type follows (WriteRegistered)
    private const uint FileMagic5 = 0x3557_4B49; // "IKW5": int8, bfloat16, int4 layers, bfloat16 embeddings, then tensors as in IKW3
    private const uint FileMagic6 = 0x3657_4B49; // "IKW6": the lists of IKW5, the linear layers whose weights are in a registered type (WriteLayer), then the other tensors

    /// <summary>Writes all parameter values to a binary file (float32).</summary>
    public static void Save(this Module module, string path) => Save(module, path, WeightFormat.Float32);

    /// <summary>
    /// Writes all parameter values to a binary file in <paramref name="format"/>: Float16 and BFloat16 halve the file
    /// (values are rounded; they are float32 again after loading). Packed weights (int8, 4-bit, bfloat16, those kept in a
    /// checkpoint's format and formats of one's own) are always stored as they are.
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
    /// are not whole blocks of the type on byte boundaries. A linear layer's rows are its outputs, as checkpoints store them.
    /// A signed integer type's matrices are stored with a scale per row. float32, float16 and bfloat16 hold every tensor, as
    /// <see cref="Save(Module, string, WeightFormat)"/> writes them. Values are rounded to the type; they are float32 again
    /// after <see cref="Load(Module, string)"/>, which needs the type registered under its name, or stay stored in it when it
    /// is asked to keep them (<see cref="Load(Module, string, bool?)"/>). Packed weights are always stored as they are.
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
        CheckNamed(type);
    }

    // A file names its type: Load finds it by the name.
    private static void CheckNamed(ElementType type)
    {
        var registered = ElementTypes.Get(type.Name);
        if (!WeightEncoding.ReadsAs(type, registered))
        {
            throw new ArgumentException($"The element type registered as {type.Name} is {registered.Describe()}, not this one, {type.Describe()}{(registered.BlockSize == type.BlockSize && registered.BlockBits == type.BlockBits ? " (their decoders differ)" : "")}: a file saved in it could not be loaded.", nameof(type));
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
        var layers = Layers(linears, matrices);
        var elsewhere = layers.SelectMany(l => l.Tensors).ToHashSet(ReferenceEqualityComparer.Instance);
        var exact = int8.SelectMany(p => new[] { p.Weight.PackedValues, p.Weight.ScaleValues! }).Concat(half.Select(p => p.Weight.PackedValues))
            .Concat(int4.SelectMany(p => new[] { p.Weight.PackedValues, p.Weight.ScaleValues! }))
            .Concat(tables.Select(p => p.e.BFloat16!.Packed))
            .Concat(linears.Where(l => l.PackedWeight is { } packed && packed is not IKernelPackedWeight).SelectMany(l => l.PackedWeight!.Buffers()))   // formats of one's own
            .Concat(module.Descendants().OfType<Embedding>().Where(e => e.Stored is not null).SelectMany(e => e.Stored!.Buffers()))                    // tables stored in an element type
            .ToHashSet(ReferenceEqualityComparer.Instance);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        var parameters = module.Parameters().Concat(module.Buffers()).Where(p => !elsewhere.Contains(p)).ToList();
        bool six = layers.Count > 0, five = six || int4.Count > 0 || tables.Count > 0;
        writer.Write(six ? FileMagic6 : five ? FileMagic5 : half.Count > 0 ? FileMagic4 : FileMagic3);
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

        using var file = new PieceWriter(stream);
        if (six)
        {
            writer.Write(layers.Count);
            foreach (var layer in layers)
            {
                WriteLayer(writer, file, layer);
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

            var saved = SavedTensor.From("", p);
            if (matrices is not null && !exact.Contains(p) && WeightEncoding.Stores(matrices, p.Shape))
            {
                // 255, the type, whether a scale per row follows, those scales as float32, then the rows' stored bytes.
                var scales = WeightEncoding.TakesRowScales(matrices) ? WeightEncoding.RowScales(saved, matrices) : null;
                writer.Write(RegisteredType);
                WriteType(writer, matrices);
                writer.Write(scales is not null);
                WriteFloats(writer, scales);
                writer.Flush();
                WeightEncoding.Write(file, saved, matrices, scales);
            }
            else
            {
                var type = exact.Contains(p) ? WeightFormat.Float32 : format;
                writer.Write((byte)type);
                writer.Flush();
                WeightEncoding.Write(file, saved, Plain(type));
            }

            saved.Release();
            file.Finish();
        }
    }

    // A linear layer whose weight the file holds in a registered type: its position among the packable ones, the weight as it
    // is kept, or as the module's float matrix read by its outputs and encoded; and the module's tensors holding it.
    private sealed record Layer(int Index, SavedTensor Weight, ElementType Type, bool Kept, IReadOnlyList<Tensor> Tensors);

    private static List<Layer> Layers(List<IPackableLinear> linears, ElementType? matrices)
    {
        var layers = new List<Layer>();
        for (int i = 0; i < linears.Count; i++)
        {
            var linear = linears[i];
            if (linear.PackedWeight is StoredWeight kept)
            {
                CheckNamed(kept.Type);
                layers.Add(new Layer(i, SavedTensor.From("", kept), kept.Type, true, [.. kept.Buffers()]));
            }
            else if (matrices is not null && Matrix(linear) is { } weight && WeightEncoding.Stores(matrices, [weight.Shape[1], weight.Shape[0]]))
            {
                layers.Add(new Layer(i, SavedTensor.From("", weight, transposed: true), matrices, false, [weight]));
            }
        }

        return layers;
    }

    // The layer's own float matrix [in, out], or null: packed, a tied head's, or a layer that does not name its weights.
    private static Tensor? Matrix(IPackableLinear linear) => linear.PackedWeight is null && linear is INamedWeights named
        ? named.NamedWeights().Where(w => w.Name == "weight" && w.Tensor.Rank == 2 && w.Tensor.Shape[0] == linear.InFeatures && w.Tensor.Shape[1] == linear.OutFeatures)
            .Select(w => w.Tensor).FirstOrDefault()
        : null;

    // A layer's weight: its position, outputs, inputs, type, whether the module kept it so, its scales (0 none, 1 scales, 2
    // with zero points; the layout and how many), then the outputs' rows of stored bytes.
    private static void WriteLayer(BinaryWriter writer, PieceWriter file, Layer layer)
    {
        var (index, weight, type, kept, _) = layer;
        var scaling = kept ? weight.ReadScaling()
            : WeightEncoding.TakesRowScales(type) ? new StoredScaling(WeightEncoding.RowScales(weight, type), null, new StoredScales(1, weight.Columns, 1)) : null;
        writer.Write(index);
        writer.Write(weight.Rows);
        writer.Write(weight.Columns);
        WriteType(writer, type);
        writer.Write(kept);
        writer.Write((byte)(scaling is null ? 0 : scaling.Zeros is null ? 1 : 2));
        if (scaling is not null)
        {
            writer.Write(scaling.Layout.BlockRows);
            writer.Write(scaling.Layout.BlockColumns);
            writer.Write(scaling.Layout.ScaleColumns);
            writer.Write(scaling.Scales.Length);
            WriteFloats(writer, scaling.Scales);
            WriteFloats(writer, scaling.Zeros);
        }

        writer.Flush();
        if (kept)
        {
            WeightEncoding.Copy(file, weight);
        }
        else
        {
            WeightEncoding.Write(file, weight, type, scaling?.Scales);
        }

        weight.Release();
        file.Finish();
    }

    // A type's name and block: what a load checks its registration against.
    private static void WriteType(BinaryWriter writer, ElementType type)
    {
        writer.Write(type.Name);
        writer.Write(type.BlockSize);
        writer.Write(type.BlockBits);
    }

    private static void WriteFloats(BinaryWriter writer, float[]? values)
    {
        foreach (float value in values ?? [])
        {
            writer.Write(value);
        }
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
    public static void Load(this Module module, string path) => Load(module, path, null);

    /// <summary>
    /// <see cref="Load(Module, string)"/>, saying what becomes of the linear layers' weights the file holds in a registered
    /// element type: kept as stored where the device multiplies them (true; frozen), or widened to float32 (false). Null:
    /// kept when the module saved kept them so (a model loaded from a checkpoint in its format) unless
    /// <see cref="WeightStorage.DefaultKeep"/> is off, and widened when they were float32 rounded to the type on saving.
    /// </summary>
    /// <exception cref="NotRegisteredException">A type the file names is not registered in <see cref="ElementTypes"/>.</exception>
    /// <exception cref="InvalidDataException">The file is not one of the module's, or a type it names is registered with another block.</exception>
    public static void Load(this Module module, string path, bool? keepStored)
    {
        using var stream = File.OpenRead(path);
        Load(module, stream, path, keepStored);
    }

    /// <summary>Reads parameter values written by <see cref="Idrak.ModuleFiles.Save(Module, Stream)"/> from <paramref name="stream"/>; the stream stays open.</summary>
    public static void Load(this Module module, Stream stream) => Load(module, stream, "The stream", null);

    /// <summary><see cref="Load(Module, string, bool?)"/> from <paramref name="stream"/>, which stays open.</summary>
    /// <exception cref="NotRegisteredException">A type the file names is not registered in <see cref="ElementTypes"/>.</exception>
    /// <exception cref="InvalidDataException">The file is not one of the module's, or a type it names is registered with another block.</exception>
    public static void Load(this Module module, Stream stream, bool? keepStored) => Load(module, stream, "The stream", keepStored);

    private static void Load(Module module, Stream stream, string source, bool? keepStored)
    {
        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
        uint magic = reader.ReadUInt32();
        if (magic is not (FileMagic or FileMagic3 or FileMagic4 or FileMagic5 or FileMagic6))
        {
            throw new InvalidDataException($"{source} is not a Idrak weights file.");
        }

        var elsewhere = new HashSet<object>(ReferenceEqualityComparer.Instance);   // the weights WriteLayer wrote: not among the tensors
        if (magic is FileMagic3 or FileMagic4 or FileMagic5 or FileMagic6)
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

            int halves = magic is FileMagic4 or FileMagic5 or FileMagic6 ? reader.ReadInt32() : 0;
            for (int i = 0; i < halves; i++)
            {
                int index = reader.ReadInt32();
                if (index >= linears.Count)
                {
                    throw new InvalidDataException($"The file stores Linear layer {index} as bfloat16, but the model has {linears.Count}.");
                }

                linears[index].Reserve(PackedFormat.BFloat16);
            }

            int nibbles = magic is FileMagic5 or FileMagic6 ? reader.ReadInt32() : 0;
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
            int tables = magic is FileMagic5 or FileMagic6 ? reader.ReadInt32() : 0;
            for (int i = 0; i < tables; i++)
            {
                int index = reader.ReadInt32();
                if (index >= embeddings.Count)
                {
                    throw new InvalidDataException($"The file stores Embedding {index} as bfloat16, but the model has {embeddings.Count}.");
                }

                embeddings[index].LoadAsBFloat16();
            }

            var read = new HashSet<int>();
            int stored = magic == FileMagic6 ? reader.ReadInt32() : 0;
            for (int i = 0; i < stored; i++)
            {
                int index = reader.ReadInt32();
                if (index >= linears.Count || !read.Add(index))
                {
                    throw new InvalidDataException($"The file stores the weights of Linear layer {index}, but the model has {linears.Count}.");
                }

                elsewhere.UnionWith(ReadLayer(reader, linears[index], source, keepStored));
            }

            // A layer the module keeps in a checkpoint's format and the file holds as float32 takes float32 weights.
            for (int i = 0; i < linears.Count; i++)
            {
                if (linears[i].PackedWeight is StoredWeight && !read.Contains(i))
                {
                    linears[i].Unpack(trainable: false);
                }
            }
        }

        var parameters = module.Parameters().Concat(module.Buffers()).Where(p => !elsewhere.Contains(p)).ToList();
        int count = reader.ReadInt32();
        if (count != parameters.Count)
        {
            throw new InvalidDataException($"The file has {count} parameter tensors but the model has {parameters.Count}.");
        }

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

            var type = magic != FileMagic ? (WeightFormat)reader.ReadByte() : WeightFormat.Float32;
            if ((byte)type == RegisteredType)
            {
                var stored = ReadType(reader, source);
                bool scaled = reader.ReadBoolean();
                if (shape.Length != 2 || !WeightEncoding.WholeRows(stored, shape[1]))
                {
                    throw new InvalidDataException($"{source} stores a tensor of {Tensor.FormatShape(shape)} as {stored.Name}, whose blocks do not fill its rows.");
                }

                Fill(stream, p, stored, shape[1], scaled ? ReadFloats(stream, shape[0]) : null);
                continue;
            }

            Fill(stream, p, Plain(type), 1, null);
        }
    }

    // The type WriteType wrote, registered under its name with the same block.
    private static ElementType ReadType(BinaryReader reader, string source)
    {
        string name = reader.ReadString();
        int blockSize = reader.ReadInt32(), blockBits = reader.ReadInt32();
        var type = ElementTypes.Get(name);
        return type.BlockSize == blockSize && type.BlockBits == blockBits ? type
            : throw new InvalidDataException($"{source} stores weights as {name} in blocks of {blockSize} values and {blockBits} bits; the element type registered under that name has blocks of {type.BlockSize} values and {type.BlockBits} bits.");
    }

    // The weight WriteLayer wrote (its layer's position read already) into its layer, kept as stored or widened into the
    // float weight the layer holds; the module's tensors that hold it.
    private static IEnumerable<Tensor> ReadLayer(BinaryReader reader, IPackableLinear linear, string source, bool? keepStored)
    {
        int outputs = reader.ReadInt32(), inputs = reader.ReadInt32();
        if (outputs != linear.OutFeatures || inputs != linear.InFeatures)
        {
            throw new InvalidDataException($"Shape mismatch: file has {Tensor.FormatShape([outputs, inputs])} outputs and inputs, the model's layer has {Tensor.FormatShape([linear.OutFeatures, linear.InFeatures])}.");
        }

        var type = ReadType(reader, source);
        bool kept = reader.ReadBoolean();
        int scales = reader.ReadByte();
        StoredScaling? scaling = null;
        if (scales > 0)
        {
            var layout = new StoredScales(reader.ReadInt32(), reader.ReadInt32(), reader.ReadInt32());
            int count = reader.ReadInt32();
            float[] values = ReadFloats(reader.BaseStream, count);
            scaling = new StoredScaling(values, scales > 1 ? ReadFloats(reader.BaseStream, count) : null, layout);
        }

        var weight = Matrix(linear);
        var device = (linear as IAdaptableLinear)?.Device ?? weight?.Device ?? linear.PackedWeight?.Device ?? Device.Default;
        var stored = StoredWeight.FromRows(type, inputs, outputs, scaling, device, (_, _, destination) =>
        {
            reader.BaseStream.ReadExactly(destination);
            return true;
        })!;
        if ((keepStored ?? kept && WeightStorage.DefaultKeep) && WeightStorage.Multiplies(device.Backend, type))
        {
            Hold(linear, stored);
            return stored.Buffers();
        }

        if (weight is null)                                                 // a layer that holds a format of its own now
        {
            Hold(linear, stored);
            linear.Unpack(trainable: false);
            return Matrix(linear) is { } widened ? [widened] : [];
        }

        using (stored)
        {
            stored.DequantizeInto(weight.Storage);                          // the layer's own tensor stays (an optimizer may hold it)
        }

        return [weight];
    }

    private static void Hold(IPackableLinear linear, StoredWeight weight)
    {
        try
        {
            linear.Hold(weight);
        }
        catch
        {
            weight.Dispose();
            throw;
        }
    }

    private static float[] ReadFloats(Stream stream, int count)
    {
        var values = new float[count];
        stream.ReadExactly(MemoryMarshal.AsBytes(values.AsSpan()));
        if (!BitConverter.IsLittleEndian)
        {
            WeightCodec.For(WeightFormat.Float32).Decode(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), values);
        }

        return values;
    }

    // A tensor's values from the stream, rows of `columns` stored in `type` (with a scale per row, or none), a piece of rows
    // at a time: decoded in place in host memory, else through one pooled buffer.
    private static void Fill(Stream stream, Tensor tensor, ElementType type, int columns, float[]? rowScales)
    {
        int rows = tensor.Size / Math.Max(1, columns), piece = ComputeResources.WeightPieceRows((long)columns * sizeof(float), rows);
        if (rows == 0 || columns == 0)
        {
            return;
        }

        long rowBytes = type.ByteCount(columns);
        bool same = WeightEncoding.PlainFormat(type) == WeightFormat.Float32 && BitConverter.IsLittleEndian;   // the stored bytes are the values
        var storage = tensor.Storage;
        var host = storage.Evicted ? null : storage as IHostStorage;
        float[]? values = host is null ? ArrayPool<float>.Shared.Rent(checked(Math.Min(piece, rows) * columns)) : null;
        byte[]? bytes = same ? null : ArrayPool<byte>.Shared.Rent(checked((int)(Math.Min(piece, rows) * rowBytes)));
        try
        {
            for (int first = 0; first < rows; first += piece)
            {
                int n = Math.Min(piece, rows - first);
                var part = values is null ? host!.HostMemory.Slice(first * columns, n * columns) : values.AsSpan(0, n * columns);
                if (same)
                {
                    stream.ReadExactly(MemoryMarshal.AsBytes(part));
                }
                else
                {
                    var stored = bytes.AsSpan(0, checked((int)(n * rowBytes)));
                    stream.ReadExactly(stored);
                    WeightEncoding.Decode(type, stored, part);
                    for (int r = 0; rowScales is not null && r < n; r++)
                    {
                        StoredScales.Scale(part.Slice(r * columns, columns), rowScales[first + r]);
                    }
                }

                if (values is not null)
                {
                    tensor.Backend.UploadRange(part, storage, first * columns);
                }
            }
        }
        finally
        {
            if (values is not null)
            {
                ArrayPool<float>.Shared.Return(values);
            }

            if (bytes is not null)
            {
                ArrayPool<byte>.Shared.Return(bytes);
            }
        }
    }
}
