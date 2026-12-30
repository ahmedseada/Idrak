// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Modules;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Onnx;

// Layers whose weights are packed, trained without being expanded, and what writes or packs a layer's weights a piece at a
// time: ONNX files, saves of weights a checkpoint keeps by their inputs, formats of an app's own, permuted PyTorch views.
internal abstract partial class DesktopTests : Tests
{
    private static readonly string[] PackedKinds = ["int8", "int4", "bfloat16", "float16"];

    private static IPackedWeight PackedAs(string kind, float[] values, int inputs, int outputs, Device device) =>
        kind == "float16" ? Float16Weight.FromValues(values, inputs, outputs, device) : PackedWeightFormats.Pack(kind, values, inputs, outputs, device);

    // ‖a − b‖ / ‖b‖.
    private static double Apart(float[] a, float[] b)
    {
        double difference = 0, size = 0;
        for (int i = 0; i < b.Length; i++)
        {
            difference += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            size += (double)b[i] * b[i];
        }

        return Math.Sqrt(difference / Math.Max(size, double.Epsilon));
    }

    // A step over a packed layer, with each adapter, in pieces of any size, against the float32 layer of the same values: within
    // float32's rounding (the format's own product of the forward pass adds in another order), and on the CPU the gradients that
    // take the transposed product alone have the same bits. A device that multiplies in bfloat16 (MixedPrecision) is held to that
    // type's rounding there.
    private static void PackedTraining(Device device)
    {
        const double Bound = 1e-5, BFloat16Bound = 1e-2;
        MatMulPrecision[] precisions = device.Type == DeviceType.Cpu ? [MatMulPrecision.Float32] : [MatMulPrecision.Float32, MatMulPrecision.BFloat16];
        foreach (var (rows, inputs, outputs) in new[] { (3, 96, 45), (12, 768, 45), (70, 131, 67), (96, 520, 264) })
        {
            var random = new Random(97);
            float[] w = Noise(random, inputs * outputs), x = Noise(random, rows * inputs), c = Noise(random, rows * outputs), a = Noise(random, inputs * 3), b = Noise(random, 3 * outputs);
            foreach (string kind in PackedKinds)
            {
                using var layer = Linear.FromPacked(PackedAs(kind, w, inputs, outputs, device));
                using var expanded = layer.PackedWeight!.Dequantize();
                using var plain = Linear.FromWeights(Tensor.Persistent(expanded.ToArray(), [inputs, outputs], device, requiresGrad: false));
                foreach (string adapter in new[] { "none", "LoRA", "DoRA" })
                {
                    List<float[]> Step(Linear linear)
                    {
                        using var scope = new TensorScope();
                        Tensor down = Tensor.Persistent(a, [inputs, 3], device, requiresGrad: true), up = Tensor.Persistent(b, [3, outputs], device, requiresGrad: true);
                        linear.Adapter = adapter switch
                        {
                            "none" => null,
                            "LoRA" => new LoraAdapter(down, up, 3, 0.6f),
                            _ => new DoraAdapter(down, up, Tensor.Persistent([.. DoraAdapter.SquaredNorms(linear).Select(MathF.Sqrt)], [outputs], device, requiresGrad: true), 3, 0.6f),
                        };
                        using var input = Tensor.Persistent(x, [rows, inputs], device, requiresGrad: true);
                        var y = linear.Forward(input);
                        (y * Tensor.From(c, [rows, outputs], device)).Sum().Backward();
                        List<float[]> step = [y.ToArray(), input.Grad!.ToArray(), .. linear.Adapter?.Parameters.Select(p => p.Grad!.ToArray()) ?? []];
                        (linear.Adapter as IDisposable)?.Dispose();
                        linear.Adapter = null;
                        if (adapter == "none")
                        {
                            down.Dispose();
                            up.Dispose();
                        }

                        return step;
                    }

                    List<float[]> expected;
                    using (MixedPrecision.Use(MatMulPrecision.Float32))
                    {
                        expected = Step(plain);
                    }

                    Check(expected.All(v => v.Any(e => e != 0)), $"a step that changes something, {kind}, {adapter}");
                    foreach (var (precision, piece) in precisions.SelectMany(p => new[] { 1L << 24, 1L, 40L * outputs * sizeof(float) }.Select(bytes => (p, bytes))))
                    {
                        WithPieces(piece, () =>
                        {
                            List<float[]> step;
                            using (MixedPrecision.Use(precision))
                            {
                                step = Step(layer);
                            }

                            double most = precision == MatMulPrecision.Float32 ? Bound : BFloat16Bound;
                            string[] names = ["the output", "the input's gradient", "A's gradient", "B's gradient", "the magnitude's gradient"];
                            for (int i = 0; i < expected.Count; i++)
                            {
                                string what = $"{names[i]} of [{rows}, {inputs}] through {kind} [{inputs}, {outputs}], {adapter}, in {precision}, in pieces of {piece:N0} bytes";
                                if (i > 0 && adapter != "DoRA" && device.Type == DeviceType.Cpu)     // DoRA's norms take the layer's own product
                                {
                                    AssertSameBits(step[i], expected[i], what);
                                }

                                double apart = Apart(step[i], expected[i]);
                                Check(apart <= most, $"{what}: {apart:E2} from the float32 layer's, more than {most:E0}");
                            }
                        });
                    }
                }
            }
        }

        // A large layer's backward pass takes less than half its float32 size on the device.
        const int Side = 2048;
        long whole = (long)Side * Side * sizeof(float);
        float[] large = Noise(new Random(101), Side * Side), some = Noise(new Random(103), 32 * Side);
        foreach (string kind in PackedKinds)
        {
            using var layer = Linear.FromPacked(PackedAs(kind, large, Side, Side, device));
            using var input = Tensor.Persistent(some, [32, Side], device, requiresGrad: true);
            WithPieces(1 << 20, () =>
            {
                layer.Forward(input).Sum().Backward();                       // what the first pass keeps for later ones
                input.ZeroGrad();
                GC.Collect();
                GC.WaitForPendingFinalizers();
                device.Backend.ResetPeakMemoryUsage();
                long before = device.Backend.GetMemoryUsage().InUse;
                layer.Forward(input).Sum().Backward();
                long above = device.Backend.GetMemoryUsage().Peak - before;
                Check(above < whole / 2, $"training over {kind} took {above:N0} bytes of {device} above the weights; the layer as float32 takes {whole:N0}");
            });
        }
    }

    // Rows of inputs expanded alone: the whole expansion's, wherever they begin.
    private static void PackedRowsExpand(Device device)
    {
        foreach (var (inputs, outputs) in new[] { (75, 45), (96, 64), (1, 7), (33, 1) })
        {
            float[] w = Noise(new Random(107), inputs * outputs);
            foreach (string kind in PackedKinds)
            {
                using var weight = PackedAs(kind, w, inputs, outputs, device);
                using var whole = weight.Dequantize();
                float[] expected = whole.ToArray();
                foreach (var (first, count) in new[] { (0, inputs), (inputs - 1, 1), (inputs / 3, inputs - inputs / 3), (inputs / 2, (inputs + 3) / 4) })
                {
                    int n = Math.Min(count, inputs - first);
                    using var rows = Tensor.Empty([n, outputs], device, track: false);
                    Check(weight.ExpandRows(first, n, rows.Storage), $"{kind} expands rows");
                    AssertSameBits(rows.ToArray(), expected.AsSpan(first * outputs, n * outputs).ToArray(), $"rows [{first}, {first + n}) of {kind} [{inputs}, {outputs}]");
                }
            }
        }
    }

    // A format that packs a matrix it is given whole, and with `byColumns` from blocks of columns too; it counts both.
    private sealed class CountedFormat(string name, bool byColumns, int extraRows = 0) : IPackedFormat
    {
        public int Wholes, Blocks;

        public string Name => name;

        public string Summary => name;

        public IReadOnlySet<string> Keys => OptionKeys.None;

        public IPackedWeight Create(PackRequest request)
        {
            Wholes++;
            return Float16Weight.FromValues(request.Values, request.Rows, request.Columns, request.Device);
        }

        public IPackedWeight? CreateByColumns(int rows, int columns, Device device, ColumnBlockReader read)
        {
            if (!byColumns)
            {
                return null;
            }

            Blocks++;
            return Float16Weight.FromRows(columns, rows + extraRows, device, (first, count, values) =>
            {
                read(first, count, values);
                return true;
            }, transposed: true);
        }
    }

    // A format that packs whole matrices alone, as one written before CreateByColumns does.
    private sealed class WholeFormat(CountedFormat inner) : IPackedFormat
    {
        public string Name => inner.Name;

        public string Summary => inner.Summary;

        public IReadOnlySet<string> Keys => inner.Keys;

        public IPackedWeight Create(PackRequest request) => inner.Create(request);
    }

    private static void FormatsPackByColumns(Device device)
    {
        const int Inputs = 75, Outputs = 46;
        float[] values = Noise(new Random(109), Inputs * Outputs), turned = Transposed(values, Inputs, Outputs);
        void Read(int first, int count, Span<float> into) => turned.AsSpan(first * Inputs, count * Inputs).CopyTo(into);
        float[] Packed(IPackedWeight weight)
        {
            using (weight)
            {
                using var expanded = weight.Dequantize();
                return expanded.ToArray();
            }
        }

        foreach (long piece in new[] { 1L, 7L * Inputs * sizeof(float), 1L << 24 })
        {
            WithPieces(piece, () =>
            {
                string how = $" in pieces of {piece:N0} bytes";
                foreach (string name in new[] { "int8", "int4", "bfloat16" })
                {
                    var format = PackedWeightFormats.Get(name);
                    AssertSameBits(Packed(format.CreateByColumns(Inputs, Outputs, device, Read)!), Packed(PackedWeightFormats.Pack(name, values, Inputs, Outputs, device)), $"{name} packed by columns{how}");
                }

                foreach (bool transposed in new[] { false, true })
                {
                    using var whole = transposed ? Float16Weight.FromValues(values, Inputs, Outputs, device) : Float16Weight.FromValues(turned, Outputs, Inputs, device);
                    using var parts = Float16Weight.FromRows(Outputs, Inputs, device, (first, count, into) =>
                    {
                        Read(first, count, into);
                        return true;
                    }, transposed)!;
                    AssertSameBits(parts.Packed.ToArray(), whole.Packed.ToArray(), $"the words of float16{(transposed ? ", transposed" : "")}{how}");
                }

                CountedFormat pieces = new("test-by-columns", byColumns: true), wholes = new("test-whole", byColumns: true);
                var expected = Packed(Float16Weight.FromValues(values, Inputs, Outputs, device));
                AssertSameBits(Packed(PackedWeightFormats.Pack(pieces, Inputs, Outputs, device, Read, () => throw new InvalidOperationException("not needed whole"))), expected, "a format of one's own by columns" + how);
                Check(pieces is { Blocks: 1, Wholes: 0 }, $"it packed {pieces.Blocks} by columns and {pieces.Wholes} whole");
                AssertSameBits(Packed(PackedWeightFormats.Pack(new WholeFormat(wholes), Inputs, Outputs, device, Read, () => values)), expected, "a format of one's own given the matrix" + how);
                AssertSameBits(Packed(PackedWeightFormats.Pack(new WholeFormat(wholes), Inputs, Outputs, device, Read)), expected, "a format of one's own given the matrix put together" + how);
                Check(wholes is { Blocks: 0, Wholes: 2 }, $"it packed {wholes.Blocks} by columns and {wholes.Wholes} whole");
            });
        }

        ThrowsNaming<InvalidOperationException>(() => PackedWeightFormats.Pack(new CountedFormat("test-wrong-by-columns", byColumns: true, extraRows: 1), Inputs, Outputs, device,
            (first, count, into) => into.Clear()).Dispose(), "weights of another shape", "test-wrong-by-columns", "[76, 46]");

        // A model packed in a format of one's own as it loads: the same weights either way, and by columns nothing is packed whole.
        string folder = TestData("gguf/tiny-llama-hf");
        List<float[]>? first = null;
        foreach (bool byColumns in new[] { false, true })
        {
            var counted = new CountedFormat("test-load", byColumns);
            PackedWeightFormats.Register(byColumns ? counted : new WholeFormat(counted));
            try
            {
                using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, PackedFormatName = "test-load" });
                var layers = model.Network.Descendants().OfType<Linear>().Where(l => l.PackedWeight is Float16Weight).ToList();
                int probes = device.Type == DeviceType.Cpu ? 0 : 1;            // a load that places its layers packs one small sample first, to know a weight's bytes
                Check(layers.Count > 0 && counted.Blocks == (byColumns ? layers.Count : 0) && counted.Wholes - (byColumns ? 0 : layers.Count) is int more && more >= 0 && more <= probes,
                    $"{layers.Count} layers, {counted.Blocks} packed by columns and {counted.Wholes} whole");
                List<float[]> weights = [.. layers.Select(l => ((ILinearLayer)l).WeightValues())];
                first ??= weights;
                Check(first.Count == weights.Count, "as many layers");
                for (int i = 0; i < weights.Count; i++)
                {
                    AssertSameBits(weights[i], first[i], $"layer {i} of the model packed {(byColumns ? "by columns" : "whole")}");
                }
            }
            finally
            {
                PackedWeightFormats.Unregister("test-load");
            }
        }

        // Projections joined into a packed layer, and a layer quantized where it lies.
        string file = Path.Combine(TempFolder(), "parts.safetensors");
        try
        {
            float[][] parts = [turned, Noise(new Random(113), turned.Length)];
            float[] joined = Transposed([.. parts.SelectMany(p => p)], 2 * Outputs, Inputs);
            SafeTensorsWriter.Write(file, [.. parts.Select((p, i) => ($"p{i}.weight", new[] { Outputs, Inputs }, p))], SafeTensorType.F32);
            using var store = SafeTensorsReader.Open(file);
            foreach (long piece in new[] { 1L, 7L * Inputs * sizeof(float), 1L << 24 })
            {
                WithPieces(piece, () =>
                {
                    foreach (string name in new[] { "int8", "int4", "bfloat16" })
                    {
                        using var layer = StoredWeights.Joined(store, ["p0.weight", "p1.weight"], Inputs, null, PackedWeightFormats.Get(name), device);
                        Check(layer.PackedWeight?.Name == name, $"joined as {name}: {layer}");
                        AssertSameBits(((ILinearLayer)layer).WeightValues(), Packed(PackedWeightFormats.Pack(name, joined, Inputs, 2 * Outputs, device)), $"projections joined as {name} in pieces of {piece:N0} bytes");
                    }

                    using (var layer = StoredWeights.Joined(store, ["p0.weight", "p1.weight"], Inputs, null, WeightFormat.Float16, device))
                    {
                        Check(layer.PackedWeight is Float16Weight, $"joined as float16: {layer}");
                        AssertSameBits(((ILinearLayer)layer).WeightValues(), Packed(Float16Weight.FromValues(joined, Inputs, 2 * Outputs, device)), $"projections joined as float16 in pieces of {piece:N0} bytes");
                    }

                    using var where = Tensor.Persistent(values, [Inputs, Outputs], device);
                    AssertSameBits(Packed(Int8Weight.Quantize(where)), Packed(Int8Weight.Quantize(values, Inputs, Outputs, device)), $"int8 of a tensor in pieces of {piece:N0} bytes");
                    AssertSameBits(Packed(Int4Weight.Quantize(where)), Packed(Int4Weight.Quantize(values, Inputs, Outputs, device)), $"int4 of a tensor in pieces of {piece:N0} bytes");
                });
            }
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }
    }

    // An ONNX file has the same bytes whatever the pieces and wherever it is written, its weights are the layers' (with their
    // adapters folded in), and a large matrix is never held on the host.
    // An adapter that has no part of its own: a weight is merged whole for it.
    private sealed class WholeOnly(ILinearAdapter inner) : ILinearAdapter
    {
        public IReadOnlyList<Tensor> Parameters => inner.Parameters;

        public Tensor Forward(ILinearLayer layer, Tensor input, Tensor product) => inner.Forward(layer, input, product);

        public Tensor Merge(ILinearLayer layer, Tensor weight) => inner.Merge(layer, weight);

        public ILinearAdapter MoveTo(Func<Tensor, Tensor> move) => new WholeOnly(inner.MoveTo(move));
    }

    private static void OnnxByPieces(Device device)
    {
        string folder = TempFolder();
        const int In = 768, Out = 45;
        var made = SharedExponent();
        ElementTypes.Register(made);
        try
        {
            var random = new Random(127);
            float[] a = Noise(random, In * 3), b = Noise(random, 3 * Out), m = [.. Enumerable.Range(0, Out).Select(_ => 0.5f + random.NextSingle())];
            foreach (var (kind, layer) in LayersOfEveryKind(In, Out, made, device))
            {
                foreach (string adapter in new[] { "none", "LoRA", "DoRA", "LoRA merged whole" })
                {
                    Tensor down = Tensor.Persistent(a, [In, 3], device, requiresGrad: true), up = Tensor.Persistent(b, [3, Out], device, requiresGrad: true);
                    layer.Adapter = adapter switch
                    {
                        "none" => null,
                        "LoRA" => new LoraAdapter(down, up, 3, 0.6f),
                        "LoRA merged whole" => new WholeOnly(new LoraAdapter(down, up, 3, 0.6f)),
                        _ => new DoraAdapter(down, up, Tensor.Persistent(m, [Out], device, requiresGrad: true), 3, 0.6f),
                    };
                    float[] expected;
                    using (Autograd.NoGrad())
                    using (new TensorScope())
                    {
                        float[] own = ((ILinearLayer)layer).WeightValues();
                        expected = layer.Adapter is { } merged ? merged.Merge(layer, Tensor.From(own, [In, Out], device)).ToArray() : own;
                    }

                    byte[]? first = null;
                    foreach (long piece in new[] { 1L << 30, 1L, 5L * In * sizeof(float) })
                    {
                        WithPieces(piece, () =>
                        {
                            string what = $"{kind}, {adapter}, in pieces of {piece:N0} bytes";
                            var exporter = OnnxExport.For(layer).Input(In);
                            byte[] bytes = exporter.ToBytes();
                            first ??= bytes;
                            Check(bytes.AsSpan().SequenceEqual(first), $"{what}: the bytes of the whole weight's file");
                            if (piece == 1)
                            {
                                return;                                      // a stream that only goes forwards reads a turned weight again for each of its rows
                            }

                            using var forwards = new MemoryStream();
                            exporter.Save(new OneWay(forwards));
                            Check(forwards.ToArray().AsSpan().SequenceEqual(first), $"{what}: a stream that only goes forwards");
                            using var after = new MemoryStream();
                            after.WriteByte(7);
                            exporter.Save(after);
                            Check(after.Length == first.Length + 1 && after.Position == after.Length && after.ToArray().AsSpan(1).SequenceEqual(first), $"{what}: a stream written from where it stands");
                            string file = Path.Combine(folder, "small.onnx");
                            exporter.Save(file);
                            Check(File.ReadAllBytes(file).AsSpan().SequenceEqual(first), $"{what}: a file");
                        });
                    }

                    using var network = OnnxImport.Load(first!, Device.Cpu);
                    float[] read = network.Model.Parameters().Single(p => p.Rank == 2).ToArray();
                    double apart = Apart(read, expected);
                    Check(adapter == "none" ? read.AsSpan().SequenceEqual(expected) : apart < 1e-6, $"{kind}, {adapter}: the file's weight is {apart:E2} from the layer's");
                    (layer.Adapter as IDisposable)?.Dispose();
                    layer.Adapter = null;
                    if (adapter is "none" or "LoRA merged whole")
                    {
                        down.Dispose();
                        up.Dispose();
                    }
                }

                layer.Dispose();
            }
        }
        finally
        {
            ElementTypes.Unregister(made.Name);
        }

        const int Side = 2048;
        long whole = (long)Side * Side * sizeof(float);
        float[] large = Noise(new Random(131), Side * Side);
        try
        {
            WithPieces(256 << 10, () =>
            {
                string[] kinds = ["float32", .. PackedKinds, "float32 with LoRA", "int4 with LoRA"];
                foreach (string kind in kinds)
                {
                    string format = kind.Split(' ')[0];
                    using var layer = format == "float32" ? Linear.FromWeights(Tensor.Persistent(large, [Side, Side], device, requiresGrad: false)) : Linear.FromPacked(PackedAs(format, large, Side, Side, device));
                    if (kind != format)
                    {
                        new Sequential(layer).AddLora(4, 8, _ => true, freezeBase: true, new Random(2));
                    }

                    string path = Path.Combine(folder, "large.onnx");
                    long allocated = HostAllocated(whole / 4, () => OnnxExport.For(layer).Input(Side).Save(path));
                    Check(new FileInfo(path).Length > whole, "the file holds the weight");
                    Check(allocated < whole / 4, $"exporting {kind} allocated {allocated:N0} bytes on the host for a matrix of {whole:N0}");
                }
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // The transpose of a matrix in a file, written a piece of the matrix's rows at a time: the bytes of the transpose written whole.
    private static void TurnedSaves()
    {
        string folder = TempFolder();
        try
        {
            const int Rows = 61, Columns = 46;
            float[] values = Noise(new Random(137), Rows * Columns), turned = Transposed(values, Rows, Columns);
            foreach (var type in new[] { SafeTensorType.F32, SafeTensorType.F16, SafeTensorType.BF16 })
            {
                string whole = Path.Combine(folder, "whole.safetensors"), pieces = Path.Combine(folder, "pieces.safetensors");
                SafeTensorsWriter.Write(whole, [("before", [3], [1f, 2f, 3f]), ("w", [Columns, Rows], turned), ("z", [2], [4f, 5f])], type);
                foreach (long piece in new[] { 1L, 5L * Columns * sizeof(float), 1L << 24 })
                {
                    WithPieces(piece, () => SafeTensorsWriter.Write(pieces, [SavedTensor.From("before", [3], () => [1f, 2f, 3f]), SavedTensor.Turned(SavedTensor.From("w", [Rows, Columns], () => values)), SavedTensor.From("z", [2], () => [4f, 5f])], type));
                    Check(File.ReadAllBytes(pieces).AsSpan().SequenceEqual(File.ReadAllBytes(whole)), $"a transpose saved as {type} in pieces of {piece:N0} bytes");
                    WithPieces(piece, () => AssertSameBits(SavedTensor.Turned(SavedTensor.From("w", [Rows, Columns], () => values)).ToArray(), turned, $"a transpose read in pieces of {piece:N0} bytes"));
                }
            }

            ThrowsNaming<ArgumentException>(() => SavedTensor.Turned(SavedTensor.From("cube", [2, 3, 4], () => new float[24])), "three dimensions", "'cube'");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A family whose checkpoints keep each projection by its inputs, [in, out]; `kept` builds its layers with their weights kept as float16.
    private class InputsFirst(IPretrainedArchitecture inner) : PretrainedArchitecture
    {
        public override DecoderSpec Spec(JsonObject config, List<string> notes) => inner.Spec(config, notes);

        public override string? TensorName(string name) => inner.TensorName(name);

        public override bool Transposed(string name) => false;
    }

    private sealed class KeptInputsFirst(IPretrainedArchitecture inner) : InputsFirst(inner), INetworkBuildingArchitecture
    {
        public IEnumerable<Module> Build(PretrainedBuildContext context) => context.Spec.Build(new KeptAsHalves(context.Weights), context.Options);
    }

    private sealed class KeptOutputsFirst(IPretrainedArchitecture inner) : PretrainedArchitecture, INetworkBuildingArchitecture
    {
        public override DecoderSpec Spec(JsonObject config, List<string> notes) => inner.Spec(config, notes);

        public override string? TensorName(string name) => inner.TensorName(name);

        public IEnumerable<Module> Build(PretrainedBuildContext context) => context.Spec.Build(new KeptAsHalves(context.Weights), context.Options);
    }

    // Projections kept as the float16 values a file would store by their outputs.
    private sealed class KeptAsHalves(IWeightSource inner) : IWeightSource
    {
        public float[]? Read(string name, IReadOnlyList<int> shape) => inner.Read(name, shape);

        public IPackedWeight? ReadStored(string name, IReadOnlyList<int> shape, Device device, bool keep)
        {
            var rows = Transposed(inner.Read(name, shape)!, shape[0], shape[1]);
            return StoredWeight.FromStored(ElementType.Float16, MemoryMarshal.AsBytes(rows.Select(v => (Half)v).ToArray().AsSpan()), shape[0], shape[1], null, device);
        }
    }

    // Weights a checkpoint keeps [in, out], kept as stored, not read, or written over since, save with adapters folded in as
    // those of a checkpoint that keeps them [out, in] do, the other way round.
    private static void InputsFirstSaves()
    {
        string source = TestData("gguf/tiny-llama-hf"), root = TempFolder(), outputs = Path.Combine(root, "outputs"), inputs = Path.Combine(root, "inputs");
        const string Name = "IdrakTestInputsFirst";
        var llama = PretrainedArchitectures.Get("LlamaForCausalLM");
        bool Projection(string name) => name.Contains("_proj.", StringComparison.Ordinal) || name == "lm_head.weight";
        try
        {
            foreach (string folder in new[] { outputs, inputs })
            {
                Directory.CreateDirectory(folder);
                foreach (string file in Directory.GetFiles(source).Where(f => !f.EndsWith(".safetensors", StringComparison.Ordinal)))
                {
                    File.Copy(file, Path.Combine(folder, Path.GetFileName(file)));
                }

                using var reader = SafeTensorsReader.Open(source);
                SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), [.. reader.Tensors.Values.Select(t => folder == inputs && Projection(t.Name)
                    ? (t.Name, new[] { t.Shape[1], t.Shape[0] }, reader.ReadTransposed(t.Name)) : (t.Name, t.Shape, reader.Read(t.Name)))], SafeTensorType.F32);
                var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
                config["architectures"] = new JsonArray(Name);
                File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
            }

            string Saved(string folder, IPretrainedArchitecture architecture, bool deferred, bool writtenOver, string adapter, long piece)
            {
                string into = Path.Combine(root, "saved-" + Path.GetFileName(folder));
                PretrainedArchitectures.Register(Name, architecture);
                try
                {
                    using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = Device.Cpu, Deferred = deferred });
                    if (writtenOver)
                    {
                        foreach (var stored in model.StoredTensors().Where(t => t.Name.Contains("q_proj", StringComparison.Ordinal)))
                        {
                            stored.Tensor.CopyFrom(Noise(new Random(149), stored.Tensor.Size));
                        }
                    }

                    if (adapter != "none")
                    {
                        Check(adapter == "LoRA" ? model.AddAdapters(2, 4, ["q", "down"], seed: 1) > 0 : model.Network.AddDora(2, 4, l => l.Name is "q" or "down", freezeBase: true, new Random(1)) > 0, "adapters added");
                        var random = new Random(151);
                        foreach (var layer in model.Network.Descendants().OfType<Linear>().Where(l => l.Adapter is not null))
                        {
                            foreach (var part in layer.Adapter!.Parameters)
                            {
                                part.CopyFrom([.. part.ToArray().Select(v => v * 1.25f + (random.NextSingle() - 0.5f) * 0.1f)]);
                            }
                        }
                    }

                    int kept = model.StoredTensors().Count(t => t.Kept is not null);
                    Check(kept > 0 == architecture is INetworkBuildingArchitecture, $"{kept} weights kept as stored");
                    WithPieces(piece, () => model.SaveHuggingFace(into, SafeTensorType.F32));
                    return into;
                }
                finally
                {
                    PretrainedArchitectures.Unregister(Name);
                }
            }

            foreach (string how in new[] { "kept", "not read", "written over", "loaded" })
            {
                foreach (string adapter in new[] { "none", "LoRA", "DoRA" })
                {
                    using ITensorStore expected = SafeTensorsReader.Open(Saved(outputs, how == "kept" ? new KeptOutputsFirst(llama) : llama, how is "not read" or "written over", how == "written over", adapter, 1L << 24));
                    foreach (long piece in new[] { 1L, 700L, 1L << 24 })
                    {
                        using ITensorStore actual = SafeTensorsReader.Open(Saved(inputs, how == "kept" ? new KeptInputsFirst(llama) : new InputsFirst(llama), how is "not read" or "written over", how == "written over", adapter, piece));
                        Check(actual.Names.Order(StringComparer.Ordinal).SequenceEqual(expected.Names.Order(StringComparer.Ordinal)), "the tensors' names");
                        foreach (string name in expected.Names)
                        {
                            AssertSameBits(Projection(name) ? actual.ReadTransposed(name) : actual.Read(name), expected.Read(name), $"{name} {how}, {adapter}, saved by its inputs in pieces of {piece:N0} bytes");
                        }
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // A PyTorch view whose rows are not one stretch of the file: read to a device along the dimension that is, and never whole.
    private static void PermutedViews(Device device)
    {
        string folder = TempFolder();
        try
        {
            const int A = 128, B = 96, C = 256;
            float[] values = [.. Enumerable.Range(0, A * B * C).Select(i => i * 0.5f)];
            var views = new (string Name, int[] Shape, long[] Stride)[]
            {
                ("last first", [C, A, B], [1, B * C, C]), ("middle first", [B, A, C], [C, B * C, 1]), ("reversed", [C, B, A], [1, C, B * C]), ("swapped inside", [A, C, B], [B * C, 1, C]),
                ("four", [C, 4, A, 24], [1, 24 * C, B * C, C]),
            };
            string path = Path.Combine(folder, "views.pt");
            WriteTorch(path, [("0", "Float", Raw(values), values.Length)], views.Select(v => (v.Name, "0", 0L, v.Shape, v.Stride)));
            long whole = values.Length * (long)sizeof(float);
            foreach (var (name, shape, stride) in views)
            {
                float[] expected;
                using (var store = PyTorchCheckpointReader.Open(path))
                {
                    expected = store.Read(name);
                    int axis = Array.IndexOf(stride, stride.Max());
                    int before = shape[..axis].Aggregate(1, (x, y) => x * y), after = shape[(axis + 1)..].Aggregate(1, (x, y) => x * y), first = shape[axis] / 3, count = shape[axis] / 2;
                    var part = new float[before * count * after];
                    Check(((ITensorStore)store).ReadPart(name, axis, first, count, part), $"{name}: part of dimension {axis}");
                    for (int i = 0; i < before; i++)
                    {
                        AssertSameBits(part.AsSpan(i * count * after, count * after).ToArray(), expected.AsSpan((i * shape[axis] + first) * after, count * after).ToArray(), $"{name}: [{first}, {first + count}) of dimension {axis}");
                    }

                    Check(!((ITensorStore)store).ReadPart(name, (axis + 1) % shape.Length, 0, 1, new float[values.Length]), $"{name}: another dimension is not read in part");
                    Check(((ITensorStore)store).ReadPart(name, axis, 0, 0, default) && !((ITensorStore)store).ReadPart(name, (axis + 1) % shape.Length, 0, 0, default), $"{name}: a part of no length tells which dimension is read");
                    ThrowsNaming<ArgumentOutOfRangeException>(() => ((ITensorStore)store).ReadPart(name, axis, shape[axis], 1, new float[values.Length]), "a part past the end", name);
                }

                foreach (long piece in new[] { 1L << 24, 256L << 10 })
                {
                    WithPieces(piece, () =>
                    {
                        using var store = PyTorchCheckpointReader.Open(path);
                        Tensor? loaded = null;
                        long limit = device.Type == DeviceType.Cpu ? whole + whole / 4 : whole / 4;
                        long allocated = HostAllocated(limit, () => loaded = StoredWeights.Load(store, name, device), fresh: () => loaded?.Dispose());
                        using var owned = loaded!;
                        AssertSameBits(owned.ToArray(), expected, $"{name} loaded in pieces of {piece:N0} bytes");
                        Check(piece > whole / 8 || allocated < limit, $"{name}: loading allocated {allocated:N0} bytes on the host for a tensor of {whole:N0}");
                    });
                }
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A layer from outside that gives its weights whole, and with `outputs` by outputs too, counting each.
    private sealed class OutsideLayer(float[] weights, int inputs, int outputs, bool byOutputs) : ILinearLayer
    {
        public int Wholes, Parts;

        public int InFeatures => inputs;

        public int OutFeatures => outputs;

        public float[] WeightValues()
        {
            Wholes++;
            return weights;
        }

        bool ILinearLayer.ReadOutputs(int first, int count, Span<float> destination)
        {
            if (!byOutputs)
            {
                return false;
            }

            Parts++;
            for (int o = 0; o < count; o++)
            {
                for (int i = 0; i < inputs; i++)
                {
                    destination[o * inputs + i] = weights[i * outputs + first + o];
                }
            }

            return true;
        }

        public Tensor BaseProduct(Tensor input) => throw new NotSupportedException();
    }

    private static void OutsideLayers()
    {
        foreach (var (inputs, outputs) in new[] { (96, 45), (1, 9), (513, 1), (1100, 1030) })
        {
            float[] w = Noise(new Random(139), inputs * outputs);
            using var layer = Linear.FromWeights(Tensor.Persistent(w, [inputs, outputs], Device.Cpu, requiresGrad: false));
            float[] expected = SquaresOfWhole(layer);
            foreach (bool byOutputs in new[] { false, true })
            {
                var outside = new OutsideLayer(w, inputs, outputs, byOutputs);
                WithPieces(16L * inputs * sizeof(float), () =>
                {
                    float[] squares = [];
                    long limit = (long)inputs * outputs * sizeof(float) / 4;
                    long allocated = HostAllocated(inputs * outputs < 1 << 20 ? long.MaxValue : limit, () => squares = DoraAdapter.SquaredNorms(outside),
                        fresh: () => outside = new OutsideLayer(w, inputs, outputs, byOutputs));
                    AssertSameBits(squares, expected, $"‖W‖² of a layer from outside [{inputs}, {outputs}], {(byOutputs ? "by outputs" : "whole")}");
                    Check(byOutputs ? outside is { Wholes: 0, Parts: > 0 } : outside is { Wholes: 1, Parts: 0 }, $"its weights were asked whole {outside.Wholes} times and by outputs {outside.Parts}");
                    Check(inputs * outputs < 1 << 20 || allocated < limit, $"its norms allocated {allocated:N0} bytes for a matrix of {(long)inputs * outputs * sizeof(float):N0}");
                    var saved = SavedTensor.From("w", outside);
                    AssertSameBits(saved.ToArray(), Transposed(w, inputs, outputs), "its weights as a file holds them");
                });
            }
        }
    }
}
