// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Gpu.Vulkan;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// Weights that go through host memory a piece at a time (ComputeResources.WeightPieceBytes): the norms and merges of
// adapters, tensors loaded to a device, PyTorch checkpoints read into place; each against the whole matrix's result, bit for
// bit, and held to the memory of a few pieces.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] WeightPiecesGroup =
    [
        ("weight pieces: DoRA reads the norms of its layer a piece of outputs at a time, whatever the layer holds (float32, a tied table, int8, int4, bfloat16, float16, q8_0, q4_k, an app's type, codes with scales and zero points by blocks): the bits of the sum over the whole matrix, and a training step with the same outputs, gradients and updated parameters in pieces of any size; the layer is never expanded on the host", DoraByPieces),
        ("weight pieces: LoRA and DoRA merge into a float32 layer in place, a piece of outputs at a time, with the bits of the whole merge", OneKernel(MergesByPieces)),
        ("weight pieces: a PyTorch checkpoint's tensors of every type and any view (transposed, stepped, permuted, repeated, backwards, overlapping, one value, none), stored or deflated, read into place, transposed and by rows, in pieces of any size, are the elements PyTorch's strides name, bit for bit; every float16 pattern widens as (float)Half", d => { CpuOnly(d); TorchViews(); }),
        ("weight pieces: a tensor loads to the device, as stored or transposed, in pieces of any size, with the values its store's arrays hold, from safetensors (float32, bfloat16, an app's type) and PyTorch; a large one never exists in host memory besides", LoadsByPieces),
        ("weight pieces: bfloat16 weights rounded on their way to the device, as read or transposed, in pieces of any size, have the packed words of the whole matrix rounded at once, every one of the 65,536 patterns among them; a large one is never held on the host", BFloat16ByPieces),
        ("weight pieces: a weight norm folds, projections join and an adapter merges as a checkpoint loads, a piece at a time, with the bits of the whole weights", OneKernel(FoldsByPieces)),
        ("weight pieces: the FP8 copy of a packed layer, made from a few of its outputs at a time, is the one made from the whole layer, on a device with FP8 products", Float8ByPieces),
        ("weight pieces: a step over an int8, int4, bfloat16 or float16 layer (alone, with LoRA, with DoRA) gives the float32 layer's outputs and gradients within 1e-5, on the CPU the gradients bit for bit, in pieces of any size, and never takes half the layer's float32 size on the device", PackedTraining),
        ("weight pieces: rows of a packed layer's inputs expand alone to the whole expansion's", PackedRowsExpand),
        ("weight pieces: packed formats, built in or an app's own, pack a matrix from blocks of its columns with the bits of the whole one, as a model loads and as projections join; a format that takes matrices whole is given them as before", FormatsPackByColumns),
        ("weight pieces: an ONNX file of a layer of every kind, with LoRA or DoRA folded in, has the same bytes in pieces of any size and on any stream, holds the layer's weights, and a large one is never held on the host", OneKernel(OnnxByPieces)),
        ("weight pieces: a transpose is saved as each piece of the matrix is read, with the bytes of the transpose written whole", d => { CpuOnly(d); TurnedSaves(); }),
        ("weight pieces: weights a checkpoint keeps by their inputs, kept as stored, not read, written over or loaded, save with adapters folded in as those kept by their outputs do", d => { CpuOnly(d); InputsFirstSaves(); }),
        ("weight pieces: a permuted PyTorch view of three or four dimensions loads to the device along the dimension that lies outermost in the file, with the values of the whole and a few pieces of host memory", PermutedViews),
        ("weight pieces: a layer from outside the library gives its weights by outputs, or whole without a second copy, for an adapter's norms and for a file", d => { CpuOnly(d); OutsideLayers(); }),
        ("weight pieces: a merge into a type without an encoder names each layer it writes as float32 and the type, in the text and in the JSON; the untouched layers keep their bytes", d => { CpuOnly(d); NamesWidened(); }),
    ];

    // A test of what pieces change and nothing else: Vulkan measures which of its kernels runs a product of each shape, and
    // they add a sum's terms in different orders, so a piece and the whole matrix take the same one here.
    private static Action<Device> OneKernel(Action<Device> test) => device =>
    {
        int? before = VulkanBackend.MatMulKernel;
        VulkanBackend.MatMulKernel = 0;                                       // the one that fits every shape; read on Vulkan alone
        try
        {
            test(device);
        }
        finally
        {
            VulkanBackend.MatMulKernel = before;
        }
    };

    private static long HostAllocated(Action action)
    {
        long before = GC.GetTotalAllocatedBytes(precise: true);
        action();
        return GC.GetTotalAllocatedBytes(precise: true) - before;
    }

    // The same for `action` done up to three times (`fresh` before each) until it takes less than `limit`; the least of them.
    // The first use of a kernel builds it, which takes megabytes once and has nothing to do with the weights, and which kernels
    // are built already depends on the tests before; what holds a whole matrix takes its bytes every time.
    private static long HostAllocated(long limit, Action action, Action? fresh = null)
    {
        long least = long.MaxValue;
        for (int turn = 0; turn < 3 && least >= limit; turn++)
        {
            fresh?.Invoke();
            least = Math.Min(least, HostAllocated(action));
        }

        return least;
    }

    // A linear layer [inputs, outputs] of each kind of weight one can hold on the device.
    private static IEnumerable<(string Kind, Linear Layer)> LayersOfEveryKind(int inputs, int outputs, ElementType made, Device device)
    {
        var random = new Random(53);
        float[] values = Noise(random, inputs * outputs);
        yield return ("float32", Linear.FromWeights(Tensor.Persistent(values, [inputs, outputs], device, requiresGrad: false)));
        yield return ("a tied table", Linear.Tied(Embedding.FromWeights(Tensor.Persistent(Transposed(values, inputs, outputs), [outputs, inputs], device))));
        foreach (string format in new[] { "int8", "int4", "bfloat16" })
        {
            yield return (format, Linear.FromPacked(PackedWeightFormats.Pack(format, values, inputs, outputs, device)));
        }

        yield return ("float16", Linear.FromPacked(Float16Weight.FromValues(values, inputs, outputs, device)));

        foreach (var type in new[] { ElementTypes.Get("q8_0"), ElementTypes.Get("q4_k"), made })
        {
            yield return (type.Name, Linear.FromPacked(StoredWeight.FromStored(type, RandomBlocks(type, inputs * outputs, random).Bytes, inputs, outputs, null, device)));
        }

        // int8 codes, a scale and a zero point for every 2 outputs by 16 inputs.
        var codes = new byte[inputs * outputs];
        random.NextBytes(codes);
        var layout = new StoredScales(2, 16, (inputs + 15) / 16);
        int blocks = (outputs + 1) / 2 * layout.ScaleColumns;
        var scaling = new StoredScaling([.. Enumerable.Range(0, blocks).Select(_ => 0.01f + random.NextSingle() * 0.02f)], [.. Enumerable.Range(0, blocks).Select(_ => (float)random.Next(-9, 9))], layout);
        yield return ("int8 with zero points by blocks", Linear.FromPacked(StoredWeight.FromStored(ElementType.Int8, codes, inputs, outputs, scaling, device)));
    }

    // Each output's sum of squares over its inputs, in their order, in double precision: from the whole matrix.
    private static float[] SquaresOfWhole(Linear layer)
    {
        int inputs = layer.InFeatures, outputs = layer.OutFeatures;
        float[] w = ((ILinearLayer)layer).WeightValues();
        var sums = new double[outputs];
        for (int i = 0; i < inputs; i++)
        {
            for (int o = 0; o < outputs; o++)
            {
                double v = w[i * outputs + o];
                sums[o] += v * v;
            }
        }

        return [.. sums.Select(s => (float)s)];
    }

    private static void DoraByPieces(Device device)
    {
        const int In = 768, Out = 45, Rank = 3, Rows = 5;                    // whole blocks of every type; a part of a group of outputs left over
        var made = SharedExponent();
        ElementTypes.Register(made);
        int? parts = Idrak.Gpu.Vulkan.VulkanBackend.StoredParts;
        Idrak.Gpu.Vulkan.VulkanBackend.StoredParts = 1;                      // a gradient's sums in one order, whatever is measured fastest meanwhile
        try
        {
            var random = new Random(59);
            float[] a = Noise(random, In * Rank), b = Noise(random, Rank * Out), x = Noise(random, Rows * In), c = Noise(random, Rows * Out);
            foreach (var (kind, layer) in LayersOfEveryKind(In, Out, made, device))
            {
                using var owned = layer;
                float[] expected = SquaresOfWhole(layer);
                List<float[]>? first = null;
                foreach (long piece in new[] { 1L << 30, 1L, 5 * In * sizeof(float) })
                {
                    WithPieces(piece, () =>
                    {
                        string what = $"{kind} in pieces of {piece:N0} bytes";
                        float[] squares = DoraAdapter.SquaredNorms(layer);
                        AssertSameBits(squares, expected, $"‖W‖², {what}");

                        // A step of training from the same parameters.
                        using var scope = new TensorScope();
                        using var dora = new DoraAdapter(Tensor.Persistent(a, [In, Rank], device, requiresGrad: true), Tensor.Persistent(b, [Rank, Out], device, requiresGrad: true),
                            Tensor.Persistent([.. squares.Select(MathF.Sqrt)], [Out], device, requiresGrad: true), Rank, 0.7f);
                        layer.Adapter = dora;
                        var input = Tensor.Persistent(x, [Rows, In], device, requiresGrad: true);
                        var y = layer.Forward(input);
                        (y * Tensor.From(c, [Rows, Out], device)).Sum().Backward();
                        var step = new List<float[]> { y.ToArray(), input.Grad!.ToArray() };
                        step.AddRange(dora.Parameters.Select(p => p.Grad!.ToArray()));
                        using (Autograd.NoGrad())
                        {
                            foreach (var p in dora.Parameters)
                            {
                                p.AddScaled(p.Grad!, -0.01f);
                                step.Add(p.ToArray());
                            }

                            step.Add(layer.Forward(input).ToArray());
                        }

                        layer.Adapter = null;
                        input.Dispose();
                        Check(step.All(values => values.Any(v => v != 0)) && step.All(values => values.All(float.IsFinite)), $"a step that changes something, {what}");
                        if (first is null)
                        {
                            first = step;
                            return;
                        }

                        string[] names = ["the output", "the input's gradient", "A's gradient", "B's gradient", "the magnitude's gradient", "A", "B", "the magnitude", "the output after the step"];
                        for (int i = 0; i < names.Length; i++)
                        {
                            AssertSameBits(step[i], first[i], $"{names[i]}, {what}");
                        }
                    });
                }
            }
        }
        finally
        {
            Idrak.Gpu.Vulkan.VulkanBackend.StoredParts = parts;
            ElementTypes.Unregister(made.Name);
        }

        // 24 MB as float32; pieces of 256 KB.
        const int Outputs = 2048, Inputs = 3072;
        long whole = (long)Outputs * Inputs * sizeof(float);
        var q8 = ElementTypes.Get("q8_0");
        Sequential Stored() => new(Linear.FromPacked(StoredWeight.FromStored(q8, RandomBlocks(q8, Inputs * Outputs, new Random(61)).Bytes, Inputs, Outputs, null, device)));
        Sequential Floats() => new(new Linear(Inputs, Outputs, bias: false, device: device, random: new Random(1)));
        WithPieces(256 << 10, () =>
        {
            foreach (var (kind, make) in new (string, Func<Sequential>)[] { ("a layer kept as q8_0", Stored), ("a float32 layer", Floats) })
            {
                Sequential? model = null;
                long allocated = HostAllocated(whole / 4, () => Check(model!.AddDora(4, 8, _ => true, freezeBase: true, new Random(2)) == 1, "a DoRA adapter added"), fresh: () =>
                {
                    model?.Dispose();
                    model = make();
                });
                model!.Dispose();
                Check(allocated < whole / 4, $"adding DoRA to {kind} allocated {allocated:N0} bytes on the host for a matrix of {whole:N0}");
            }
        });
    }

    private static void Float8ByPieces(Device device)
    {
        if (device.Backend is not IFloat8Backend backend || backend.PaddedK(768) == 0)
        {
            Skip($"{device} has no FP8 products");
            return;
        }

        var made = SharedExponent();
        ElementTypes.Register(made);
        try
        {
            foreach (var (kind, layer) in LayersOfEveryKind(768, 45, made, device))
            {
                using var owned = layer;
                if (((IPackableLinear)layer).PackedWeight is not { } packed)
                {
                    continue;                                                // float32: quantized where it lies
                }

                using var dense = packed.Dequantize();
                using var whole = Float8Weight.Create(dense)!;
                foreach (long piece in new[] { 1L, 7L * 768 * sizeof(float), 1L << 24 })
                {
                    WithPieces(piece, () =>
                    {
                        using var parts = Float8Weight.Create(packed)!;
                        AssertSameBits(parts.Values.ToArray(), whole.Values.ToArray(), $"the codes of {kind} in pieces of {piece:N0} bytes");
                        AssertSameBits(parts.Scales.ToArray(), whole.Scales.ToArray(), $"the scales of {kind} in pieces of {piece:N0} bytes");
                    });
                }
            }
        }
        finally
        {
            ElementTypes.Unregister(made.Name);
        }
    }

    private static void MergesByPieces(Device device)
    {
        foreach (var (inputs, outputs) in new[] { (96, 45), (1536, 1030) })
        {
            var random = new Random(67);
            float[] w = Noise(random, inputs * outputs), a = Noise(random, inputs * 4), b = Noise(random, 4 * outputs), m = [.. Enumerable.Range(0, outputs).Select(_ => 0.5f + random.NextSingle())];
            foreach (bool dora in new[] { false, true })
            {
                float[]? whole = null;
                foreach (long piece in new[] { 1L << 30, 7L * inputs * sizeof(float), 512L * inputs * sizeof(float) })
                {
                    WithPieces(piece, () =>
                    {
                        using var layer = Linear.FromWeights(Tensor.Persistent(w, [inputs, outputs], device, requiresGrad: true));
                        Tensor down = Tensor.Persistent(a, [inputs, 4], device, requiresGrad: true), up = Tensor.Persistent(b, [4, outputs], device, requiresGrad: true);
                        layer.Adapter = dora ? new DoraAdapter(down, up, Tensor.Persistent(m, [outputs], device, requiresGrad: true), 4, 0.5f) : new LoraAdapter(down, up, 4, 0.5f);
                        layer.MergeAdapter();
                        Check(layer.Adapter is null, "merged: no adapter left");
                        float[] merged = layer.Weight.ToArray();
                        Check(!merged.AsSpan().SequenceEqual(w), "the merge changed the weight");
                        whole ??= merged;
                        AssertSameBits(merged, whole, $"{(dora ? "DoRA" : "LoRA")} merged into [{inputs}, {outputs}] in pieces of {piece:N0} bytes");
                    });
                }

                if (device.Type == DeviceType.Vulkan)
                {
                    int? one = VulkanBackend.MatMulKernel;                    // with the kernels the device measured: the same but for a sum's order
                    VulkanBackend.MatMulKernel = null;
                    try
                    {
                        WithPieces(7L * inputs * sizeof(float), () =>
                        {
                            using var layer = Linear.FromWeights(Tensor.Persistent(w, [inputs, outputs], device, requiresGrad: true));
                            Tensor down = Tensor.Persistent(a, [inputs, 4], device, requiresGrad: true), up = Tensor.Persistent(b, [4, outputs], device, requiresGrad: true);
                            layer.Adapter = dora ? new DoraAdapter(down, up, Tensor.Persistent(m, [outputs], device, requiresGrad: true), 4, 0.5f) : new LoraAdapter(down, up, 4, 0.5f);
                            layer.MergeAdapter();
                            double apart = Apart(layer.Weight.ToArray(), whole!);
                            Check(apart <= 1e-6, $"{(dora ? "DoRA" : "LoRA")} merged into [{inputs}, {outputs}] with the device's own kernels: {apart:E2} from the whole merge");
                        });
                    }
                    finally
                    {
                        VulkanBackend.MatMulKernel = one;
                    }
                }
            }
        }
    }

    // A checkpoint as torch.save writes one (protocol 2): a dictionary of views, each of one of the storages.
    private static void WriteTorch(string path, IEnumerable<(string Key, string Type, byte[] Bytes, int Elements)> storages, IEnumerable<(string Name, string Key, long Offset, int[] Shape, long[] Stride)> views,
        CompressionLevel level = CompressionLevel.NoCompression)
    {
        var all = storages.ToDictionary(s => s.Key);
        var pickle = new MemoryStream();
        void Op(char op) => pickle.WriteByte((byte)op);
        void Text(string text)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            Op('X');
            pickle.Write(BitConverter.GetBytes(bytes.Length));
            pickle.Write(bytes);
        }

        void Number(long value)
        {
            pickle.Write([0x8a, 8]);                                         // LONG1
            pickle.Write(BitConverter.GetBytes(value));
        }

        void Global(string module, string name) => pickle.Write(Encoding.UTF8.GetBytes($"c{module}\n{name}\n"));
        void Tuple(IEnumerable<long> values)
        {
            Op('(');
            foreach (long v in values)
            {
                Number(v);
            }

            Op('t');
        }

        pickle.Write([0x80, 2]);
        Op('}');
        Op('(');
        foreach (var (name, key, offset, shape, stride) in views)
        {
            Text(name);
            Global("torch._utils", "_rebuild_tensor_v2");
            Op('(');
            Op('(');
            Text("storage");
            Global("torch", all[key].Type + "Storage");
            Text(key);
            Text("cpu");
            Number(all[key].Elements);
            Op('t');
            Op('Q');
            Number(offset);
            Tuple(shape.Select(d => (long)d));
            Tuple(stride);
            pickle.WriteByte(0x89);                                          // requires_grad: False
            Op('}');
            Op('t');
            Op('R');
        }

        Op('u');
        Op('.');
        using var zip = new ZipArchive(File.Create(path), ZipArchiveMode.Create);
        void Entry(string name, byte[] bytes)
        {
            using var stream = zip.CreateEntry("archive/" + name, level).Open();
            stream.Write(bytes);
        }

        Entry("data.pkl", pickle.ToArray());
        Entry("byteorder", "little"u8.ToArray());
        foreach (var (key, _, bytes, _) in all.Values)
        {
            Entry("data/" + key, bytes);
        }
    }

    private static void TorchViews()
    {
        const int Elements = 1 << 16;
        var random = new Random(73);
        byte[] Bytes(int size)
        {
            var bytes = new byte[Elements * size];
            random.NextBytes(bytes);
            return bytes;
        }

        byte[] patterns = [.. Enumerable.Range(0, Elements).SelectMany(i => BitConverter.GetBytes((ushort)i))];           // every half and bfloat16 there is
        var storages = new (string Key, string Type, byte[] Bytes, int Size, Func<byte[], int, float> At)[]
        {
            ("0", "Float", Bytes(4), 4, (s, i) => BitConverter.ToSingle(s, 4 * i)),
            ("1", "Half", patterns, 2, (s, i) => (float)BitConverter.ToHalf(s, 2 * i)),
            ("2", "BFloat16", patterns, 2, (s, i) => BitConverter.Int32BitsToSingle(BitConverter.ToUInt16(s, 2 * i) << 16)),
            ("3", "Double", Bytes(8), 8, (s, i) => (float)BitConverter.ToDouble(s, 8 * i)),
            ("4", "Long", Bytes(8), 8, (s, i) => BitConverter.ToInt64(s, 8 * i)),
            ("5", "Int", Bytes(4), 4, (s, i) => BitConverter.ToInt32(s, 4 * i)),
            ("6", "Short", Bytes(2), 2, (s, i) => BitConverter.ToInt16(s, 2 * i)),
            ("7", "Char", Bytes(1), 1, (s, i) => (sbyte)s[i]),
            ("8", "Byte", Bytes(1), 1, (s, i) => s[i]),
        };
        var views = new (string Name, long Offset, int[] Shape, long[] Stride)[]
        {
            ("all", 0, [256, 256], [256, 1]),
            ("transposed", 0, [256, 256], [1, 256]),
            ("rows", 512, [3, 200], [200, 1]),
            ("columns", 7, [30, 5], [40, 1]),
            ("stepped", 1, [40, 60], [900, 3]),
            ("stepped transposed", 1, [60, 40], [3, 900]),
            ("permuted", 0, [12, 4, 50], [1, 600, 12]),
            ("inner transposed", 40, [6, 9, 11], [99, 1, 9]),
            ("repeated", 3, [6, 50], [0, 1]),
            ("repeated inside", 3, [50, 6], [20, 0]),
            ("backwards", 100, [30], [-3]),
            ("rows backwards", 1000, [8, 50], [-60, 1]),
            ("columns backwards", 1000, [8, 50], [60, -1]),
            ("windows", 5, [100, 80], [2, 1]),
            ("windows transposed", 5, [80, 100], [1, 2]),
            ("one row", 9, [1, 20], [777, 1]),
            ("one column", 9, [20, 1], [1, 777]),
            ("one value", 11, [], []),
            ("none", 0, [0, 5], [5, 1]),
        };
        string folder = TempFolder();
        try
        {
            foreach (var level in new[] { CompressionLevel.NoCompression, CompressionLevel.Fastest })
            {
                string path = Path.Combine(folder, level + ".pt");
                WriteTorch(path, storages.Select(s => (s.Key, s.Type, s.Bytes, Elements)), storages.SelectMany(s => views.Select(v => ($"{s.Type}.{v.Name}", s.Key, v.Offset, v.Shape, v.Stride))), level);
                using var reader = PyTorchCheckpointReader.Open(path);
                foreach (var storage in storages)
                {
                    foreach (var (view, offset, shape, stride) in views)
                    {
                        // Each element where its indices put it.
                        var expected = new float[shape.Aggregate(1, (n, d) => n * d)];
                        for (int i = 0; i < expected.Length; i++)
                        {
                            long at = offset;
                            for (int d = shape.Length - 1, rest = i; d >= 0; rest /= shape[d], d--)
                            {
                                at += rest % shape[d] * stride[d];
                            }

                            expected[i] = storage.At(storage.Bytes, (int)at);
                        }

                        string name = $"{storage.Type}.{view}", what = $"{level}, {name}";
                        Check(reader.ShapeOf(name).SequenceEqual(shape), $"{what}: its shape");
                        foreach (long piece in level == CompressionLevel.NoCompression ? new[] { 1L << 24, 1L, 1000L } : [1L << 24, 1000L])
                        {
                            if (piece == 1 && expected.Length > 5000 && storage.Key is not "0")
                            {
                                continue;                                    // an element at a time: once is enough for the large ones
                            }

                            WithPieces(piece, () => ReadsAsPlaced(reader, name, shape, expected, $"{what} in pieces of {piece:N0} bytes"));
                        }
                    }
                }

                Check(reader.SameValues("Float.all", "Float.all") && !reader.SameValues("Float.all", "Float.transposed") && !reader.SameValues("Float.all", "Int.all")
                    && reader.SameValues("Half.windows", "Half.windows") && !reader.SameValues("Float.rows", "Float.columns"), $"{level}: the same values");
                ThrowsNaming<ArgumentException>(() => reader.ReadInto("Float.all", transposed: false, new float[3]), "a destination of another size", "'Float.all'");
                ThrowsNaming<InvalidDataException>(() => reader.ReadTransposed("Float.permuted"), "three dimensions transposed", "'Float.permuted'");
                ThrowsNaming<ArgumentOutOfRangeException>(() => reader.ReadRows("Float.rows", 2, 2, new float[400]), "rows past the last", "'Float.rows'");
            }

            string beyond = Path.Combine(folder, "beyond.pt");
            WriteTorch(beyond, [("0", "Float", new byte[40], 10)], [("w", "0", 3, [2, 4], [4, 1])]);
            using var short1 = PyTorchCheckpointReader.Open(beyond);
            ThrowsNaming<InvalidDataException>(() => short1.Read("w"), "a view past its storage", "'w'", "10");
            ThrowsNaming<InvalidDataException>(() => short1.ReadRows("w", 0, 1, new float[4]), "a row of a view past its storage", "'w'", "10");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A tensor read whole, into place, transposed and by rows of both orders: the expected values.
    private static void ReadsAsPlaced(ITensorStore store, string name, int[] shape, float[] expected, string what)
    {
        AssertSameBits(store.Read(name), expected, what);
        var into = new float[expected.Length];
        store.ReadInto(name, transposed: false, into);
        AssertSameBits(into, expected, what + ", into place");
        bool byRows = false, byColumns = false;
        if (shape.Length > 0 && shape[0] > 0)
        {
            byRows = Rows(transposed: false, shape[0], expected, ", by rows");
        }

        if (shape.Length != 2)
        {
            Check(!store.ReadRows(name, transposed: true, 0, 1, new float[Math.Max(1, expected.Length)]), $"{what}: no matrix gives columns");
            return;
        }

        if (expected.Length == 0)
        {
            return;
        }

        float[] turned = Transposed(expected, shape[0], shape[1]);
        AssertSameBits(store.ReadTransposed(name), turned, what + ", transposed");
        store.ReadInto(name, transposed: true, into);
        AssertSameBits(into, turned, what + ", transposed into place");
        byColumns = Rows(transposed: true, shape[1], turned, ", by columns");
        Check(byRows || byColumns, $"{what} is read by its rows or by its columns");

        bool Rows(bool transposed, int rows, float[] all, string how)
        {
            int width = all.Length / rows;
            bool any = false;
            foreach (var (first, count) in new[] { (0, 1), (rows / 3, rows - rows / 3), (0, rows) })
            {
                var part = new float[count * width];
                bool read = store.ReadRows(name, transposed, first, count, part);
                any |= read;
                AssertSameBits(part, read ? all.AsSpan(first * width, count * width).ToArray() : new float[part.Length], what + how);
            }

            return any;
        }
    }

    private static byte[] Raw<T>(T[] values) where T : unmanaged => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    private static void LoadsByPieces(Device device)
    {
        string folder = TempFolder();
        var made = SharedExponent();
        ElementTypes.Register(made);
        try
        {
            var random = new Random(79);
            const int Rows = 45, Columns = 66;
            float[] matrix = Noise(random, Rows * Columns), stacked = Noise(random, 7 * 5 * 3);
            var files = new List<(string What, ITensorStore Store)>();
            try
            {
                foreach (var type in new[] { ElementType.Float32, ElementType.BFloat16, made })
                {
                    string path = Path.Combine(folder, type.Name + ".safetensors");
                    SafeTensorsWriter.Write(path, [("matrix", [Rows, Columns], matrix), ("stacked", [7, 5, 3], stacked), ("vector", [Columns], matrix[..Columns])], type);
                    files.Add((type.Name, SafeTensorsReader.Open(path)));
                }

                string torch = Path.Combine(folder, "weights.pt");
                WriteTorch(torch, [("0", "Float", Raw(matrix), matrix.Length), ("1", "Float", Raw(stacked), stacked.Length)],
                [
                    ("matrix", "0", 0, [Rows, Columns], [Columns, 1]), ("turned", "0", 0, [Columns, Rows], [1, Columns]), ("stacked", "1", 0, [7, 5, 3], [15, 3, 1]),
                    ("permuted", "1", 0, [3, 7, 5], [1, 15, 3]), ("value", "0", 5, [], []),
                ]);
                files.Add(("PyTorch", PyTorchCheckpointReader.Open(torch)));
                foreach (var (what, store) in files)
                {
                    foreach (string name in store.Names)
                    {
                        foreach (long piece in new[] { 1L, 5L * Columns * sizeof(float), 1L << 24 })
                        {
                            WithPieces(piece, () =>
                            {
                                string how = $"{what}, '{name}' loaded in pieces of {piece:N0} bytes";
                                using (var loaded = StoredWeights.Load(store, name, device, requiresGrad: true))
                                {
                                    Check(loaded.Device == device && loaded.RequiresGrad && loaded.Shape.SequenceEqual(store.ShapeOf(name)), $"{how}: {loaded}");
                                    AssertSameBits(loaded.ToArray(), store.Read(name), how);
                                }

                                if (store.ShapeOf(name).Length == 2)
                                {
                                    using var turned = StoredWeights.Load(store, name, device, transposed: true);
                                    Check(turned.Shape.SequenceEqual([.. store.ShapeOf(name).AsEnumerable().Reverse()]), $"{how}, transposed: {turned}");
                                    AssertSameBits(turned.ToArray(), store.ReadTransposed(name), $"{how}, transposed");
                                }
                            });
                        }
                    }
                }
            }
            finally
            {
                foreach (var (_, store) in files)
                {
                    store.Dispose();
                }
            }

            // 24 MB of float32 in pieces of 256 KB: on a device with memory of its own the host holds pieces alone, and on the CPU the tensor alone.
            const int Tall = 2048, Wide = 3072;
            long whole = (long)Tall * Wide * sizeof(float);
            float[] large = [.. Enumerable.Range(0, Tall * Wide).Select(i => i * 0.25f)];
            string plain = Path.Combine(folder, "large.safetensors"), pickled = Path.Combine(folder, "large.pt");
            SafeTensorsWriter.Write(plain, [("w", [Tall, Wide], large)], SafeTensorType.F32);
            WriteTorch(pickled, [("0", "Float", Raw(large), large.Length)], [("w", "0", 0, [Tall, Wide], [Wide, 1])]);
            bool host = device.Type == DeviceType.Cpu;
            WithPieces(256 << 10, () =>
            {
                foreach (var (what, open) in new (string, Func<ITensorStore>)[] { ("safetensors", () => SafeTensorsReader.Open(plain)), ("PyTorch", () => PyTorchCheckpointReader.Open(pickled)) })
                {
                    foreach (bool transposed in new[] { false, true })
                    {
                        using var store = open();
                        Tensor? loaded = null;
                        long limit = host ? whole + whole / 4 : whole / 4;
                        long allocated = HostAllocated(limit, () => loaded = StoredWeights.Load(store, "w", device, transposed: transposed), fresh: () => loaded?.Dispose());
                        Check(allocated < limit, $"{what}{(transposed ? ", transposed" : "")}: loading allocated {allocated:N0} bytes on the host for a matrix of {whole:N0}");
                        AssertSameBits(loaded!.ToArray(), transposed ? Transposed(large, Tall, Wide) : large, $"the large matrix from {what}{(transposed ? ", transposed" : "")}");
                        loaded.Dispose();
                    }
                }
            });
        }
        finally
        {
            ElementTypes.Unregister(made.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    private static float BFloat16Value(ushort bits) => BitConverter.Int32BitsToSingle(bits << 16);

    private static void BFloat16ByPieces(Device device)
    {
        // Every pattern as float32, in rows of an odd and of an even length; two of them make each word the device copies.
        float[] patterns = [.. Enumerable.Range(0, 1 << 16).Select(i => BitConverter.Int32BitsToSingle((i * 40503 & 0xFFFF) << 16))];
        foreach (var (rows, columns) in new[] { (256, 256), (257, 255), (3, 21845), (21845, 3), (1, 7), (7, 1) })
        {
            float[] values = patterns[..(rows * columns)], turned = Transposed(values, rows, columns);
            foreach (bool transposed in new[] { false, true })
            {
                using var whole = transposed ? BFloat16Weight.FromValues(turned, columns, rows, device) : BFloat16Weight.FromValues(values, rows, columns, device);
                float[] expected = whole.Packed.ToArray();
                foreach (long piece in new[] { 1L, 3L * columns * sizeof(float), 1L << 24 })
                {
                    WithPieces(piece, () =>
                    {
                        using var weight = BFloat16Weight.FromRows(rows, columns, device, (first, count, into) =>
                        {
                            values.AsSpan(first * columns, count * columns).CopyTo(into);
                            return true;
                        }, transposed)!;
                        string what = $"[{rows}, {columns}]{(transposed ? " transposed" : "")} in pieces of {piece:N0} bytes";
                        Check(weight.Rows == whole.Rows && weight.Columns == whole.Columns, $"{what}: [{weight.Rows}, {weight.Columns}]");
                        AssertSameBits(weight.Packed.ToArray(), expected, $"the words of {what}");
                        using var copied = BFloat16Weight.FromStoredRows(rows, columns, device, (first, count, into) =>
                        {
                            BFloat16Bits.Round(values.AsSpan(first * columns, count * columns), into);
                            return true;
                        }, transposed)!;
                        AssertSameBits(copied.Packed.ToArray(), expected, $"the words of stored {what}");
                    });
                }
            }
        }

        // Whole vectors round as one value does: each high half with the low halves at and around a tie.
        uint[] low = [0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF];
        float[] near = [.. Enumerable.Range(0, (1 << 16) * low.Length).Select(i => BitConverter.UInt32BitsToSingle((uint)(i / low.Length) << 16 | low[i % low.Length]))];
        var rounded = new ushort[near.Length];
        BFloat16Bits.Round(near, rounded);
        for (int i = 0; i < near.Length; i++)
        {
            Check(rounded[i] == BFloat16Bits.Round(near[i]), $"0x{BitConverter.SingleToUInt32Bits(near[i]):X8} rounded to 0x{rounded[i]:X4} in a vector, 0x{BFloat16Bits.Round(near[i]):X4} alone");
        }

        Check(BFloat16Weight.FromRows(4, 4, device, (_, _, _) => false) is null && BFloat16Weight.FromStoredRows(4, 4, device, (_, _, _) => false) is null, "a source that gives no rows");
        ThrowsNaming<InvalidDataException>(() => WithPieces(1, () => BFloat16Weight.FromRows(4, 4, device, (first, _, _) => first == 0)?.Dispose()), "a source that stops", "could not be read");
        string folder = TempFolder();
        try
        {
            const int Tall = 2048, Wide = 3072;
            long whole = (long)Tall * Wide * sizeof(ushort);
            string path = Path.Combine(folder, "large.safetensors");
            SafeTensorsWriter.Write(path, [("w.weight", [Tall, Wide], [.. Enumerable.Range(0, Tall * Wide).Select(i => i * 0.25f)])], SafeTensorType.BF16);
            using var store = SafeTensorsReader.Open(path);
            WithPieces(256 << 10, () =>
            {
                Linear? layer = null;
                long limit = device.Type == DeviceType.Cpu ? whole + whole / 4 : whole / 4;
                long allocated = HostAllocated(limit, () => layer = StoredWeights.Linear(store, "w", EncoderWeights.AsStored, device), fresh: () => layer?.Dispose());
                using var made = layer!;
                using var expected = BFloat16Weight.FromValues(store.ReadTransposed("w.weight"), Wide, Tall, device);
                var some = new ushort[3 * Wide];
                Check(store.ReadBFloat16Rows("w.weight", 5, 3, some), "rows of a bfloat16 tensor");
                AssertSameBits([.. some.Select(BFloat16Value)], store.Read("w.weight").AsSpan(5 * Wide, 3 * Wide).ToArray(), "rows 5 to 7");
                Check(((IPackableLinear)made).PackedWeight is BFloat16Weight, $"kept as bfloat16: {made}");
                AssertSameBits(((BFloat16Weight)((IPackableLinear)made).PackedWeight!).Packed.ToArray(), expected.Packed.ToArray(), "a large bfloat16 layer");
                Check(allocated < limit, $"loading a bfloat16 layer allocated {allocated:N0} bytes on the host for weights of {whole:N0}");
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void FoldsByPieces(Device device)
    {
        string folder = TempFolder();
        try
        {
            var random = new Random(83);
            const int Rows = 30, Columns = 44, Parts = 3;
            string path = Path.Combine(folder, "parts.safetensors");
            float[] gains = Noise(random, Rows), directions = Noise(random, Rows * Columns);
            float[][] parts = [.. Enumerable.Range(0, Parts).Select(_ => Noise(random, Rows * Columns))];
            SafeTensorsWriter.Write(path, [("n.weight_g", [Rows, 1], gains), ("n.weight_v", [Rows, Columns], directions), .. parts.Select((p, i) => ($"p{i}.weight", new[] { Rows, Columns }, p))], SafeTensorType.F32);
            float[] folded = StoredWeights.FoldWeightNorm(gains, directions, [Rows, Columns]);
            float[] joined = Transposed([.. parts.SelectMany(p => p)], Parts * Rows, Columns);                  // [inputs, outputs of all]
            using var plain = SafeTensorsReader.Open(path);
            using var renamed = new RenamedTensorStore(plain, new Dictionary<string, string> { ["n.weight"] = "n.weight" }, foldWeightNorm: true, ownsInner: false);
            foreach (long piece in new[] { 1L, 7L * Columns * sizeof(float), 1L << 24 })
            {
                WithPieces(piece, () =>
                {
                    string how = $" in pieces of {piece:N0} bytes";
                    using (var weight = StoredWeights.LoadFolded(plain, "n.weight_g", "n.weight_v", device))
                    {
                        AssertSameBits(weight.ToArray(), folded, "a weight norm folded" + how);
                    }

                    ReadsAsPlaced(renamed, "n.weight", [Rows, Columns], folded, "a weight norm read folded" + how);
                    using (var weight = StoredWeights.Load(renamed, "n.weight", device, transposed: true))
                    {
                        AssertSameBits(weight.ToArray(), Transposed(folded, Rows, Columns), "a weight norm folded and transposed" + how);
                    }

                    using (var layer = StoredWeights.Joined(plain, [.. parts.Select((_, i) => $"p{i}.weight")], Columns, null, WeightFormat.Float32, device))
                    {
                        AssertSameBits(layer.Weight.ToArray(), joined, "projections joined" + how);
                    }

                    using (var layer = StoredWeights.Joined(plain, [.. parts.Select((_, i) => $"p{i}.weight")], Columns, null, WeightFormat.BFloat16, device))
                    {
                        using var reference = PackedWeightFormats.Pack("bfloat16", joined, Columns, Parts * Rows, device).Dequantize();
                        AssertSameBits(((ILinearLayer)layer).WeightValues(), reference.ToArray(), "projections joined as bfloat16" + how);
                    }
                });
            }

            // An adapter merged as the model loads.
            string model = TestData("gguf/tiny-llama-hf"), adapter = Path.Combine(folder, "adapter");
            foreach (bool dora in new[] { false, true })
            {
                using (var made = PretrainedModel.Load(model, new PretrainedOptions { Device = Device.Cpu }))
                {
                    made.AddAdapters(2, 4, ["q", "down"], seed: 1, dora: dora);
                    foreach (var tensor in made.Network.Descendants().OfType<Linear>().Where(l => l.Adapter is not null).SelectMany(l => l.Adapter!.Parameters))
                    {
                        tensor.CopyFrom([.. tensor.ToArray().Select(v => v * 1.25f + (random.NextSingle() - 0.5f) * 0.1f)]);
                    }

                    made.SaveAdapter(adapter);
                }

                List<float[]>? whole = null;
                foreach (long piece in new[] { 1L << 24, 1L, 700L })
                {
                    WithPieces(piece, () =>
                    {
                        using var merged = PretrainedModel.Load(model, new PretrainedOptions { Device = device, MergeAdapter = adapter });
                        List<float[]> tensors = [.. merged.StoredTensors().Select(t => t.Tensor.ToArray())];
                        whole ??= tensors;
                        for (int i = 0; i < tensors.Count; i++)
                        {
                            AssertSameBits(tensors[i], whole[i], $"{(dora ? "DoRA" : "LoRA")}, {merged.StoredTensors()[i].Name} merged while loading in pieces of {piece:N0} bytes");
                        }
                    });
                }
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void NamesWidened()
    {
        string folder = TempFolder();
        var type = SharedExponent();
        try
        {
            ElementTypes.Register(type);
            string spec = Path.Combine(folder, "spec.json"), typed = Path.Combine(folder, "typed"), adapter = Path.Combine(folder, "adapter");
            File.WriteAllText(spec, "{\"format\": \"idrak-create/1\", \"tokenizer\": " + JsonValue.Create(PretrainData("tokenizer/tokenizer.json")).ToJsonString()
                + ", \"spec\": {\"dim\": 24, \"layers\": 2, \"heads\": 4, \"ffDim\": 48, \"maxPositions\": 64}}");
            ModelsJson("create", spec, "-o", typed, "--seed", "5", "--dtype", type.Name);
            using (var model = PretrainedModel.Load(typed, new PretrainedOptions { Device = Device.Cpu }))
            {
                Check(model.AddAdapters(2, 4, ["q"], seed: 1) == 2, "an adapter on each layer's q");
                foreach (var linear in model.Network.Descendants().OfType<Linear>().Where(l => l.Adapter is not null))
                {
                    linear.Adapter!.Parameters[1].Fill(0.25f);
                }

                model.SaveAdapter(adapter);
            }

            // The same type, now only read.
            ElementTypes.Unregister(type.Name);
            ElementTypes.Register(SharedExponent(encodes: false));
            BlockWriters.Choice = $"{type.Name}=none";                       // and the general method leaves it alone
            string[] names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.q_proj.weight"];
            var (code, text, error) = ModelsCli("merge", typed, adapter, "-o", Path.Combine(folder, "merged"), "--type", type.Name);
            Check(code == 0, $"idrak merge exited with {code}: {error}{text}");
            string? note = text.Split('\n').FirstOrDefault(line => line.StartsWith("Note: ", StringComparison.Ordinal));
            Check(note is not null && names.All(note.Contains) && note.Contains(type.Name, StringComparison.Ordinal) && note.Contains("2 weights", StringComparison.Ordinal)
                && note.Contains("F32", StringComparison.Ordinal) && note.Contains("no encoder", StringComparison.Ordinal), $"the merge says what it widened: {text}");
            var json = ModelsJson("merge", typed, adapter, "-o", Path.Combine(folder, "again"), "--type", type.Name);
            string[] notes = [.. json["notes"]!.AsArray().Select(n => (string)n!).Where(n => n.Contains("no encoder", StringComparison.Ordinal))];
            Check(notes.Length == 2 && names.All(name => notes.Any(n => n.StartsWith(name + " ", StringComparison.Ordinal) && n.Contains(type.Name, StringComparison.Ordinal))), $"the notes: {json}");
            using (var before = SafeTensorsReader.Open(Path.Combine(typed, "model.safetensors")))
            using (var after = SafeTensorsReader.Open(Path.Combine(folder, "merged", "model.safetensors")))
            {
                foreach (string name in before.Tensors.Keys.Where(n => ((IStoredWeightStore)before).StoredTypeOf(n) is not null))
                {
                    int[] shape = before.Tensors[name].Shape;
                    bool changed = names.Contains(name);
                    Check((((IStoredWeightStore)after).StoredTypeOf(name) is null) == changed, $"{name} is stored as {after.Tensors[name].DType}");
                    Check(changed || StoredBytes(before, name, shape).AsSpan().SequenceEqual(StoredBytes(after, name, shape)), $"{name} keeps its bytes");
                }
            }

            // Nothing changed, nothing to say; and the default type says nothing either.
            (code, text, error) = ModelsCli("convert", typed, "-o", Path.Combine(folder, "copy"), "--type", type.Name);
            Check(code == 0 && !text.Contains("Note: ", StringComparison.Ordinal), $"a copy: {code} {error}{text}");
            (code, text, error) = ModelsCli("merge", typed, adapter, "-o", Path.Combine(folder, "plain"));
            Check(code == 0 && !text.Contains("Note: ", StringComparison.Ordinal), $"a merge as bfloat16: {code} {error}{text}");
        }
        finally
        {
            BlockWriters.Choice = null;
            ElementTypes.Unregister(type.Name);
            Directory.Delete(folder, recursive: true);
        }
    }
}
