// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Inference;
using Idrak.Layers;
using Idrak.Onnx;
using Idrak.Onnx.Abstractions;
using Idrak.Onnx.Runtime;

// ONNX export: every supported layer is exported, run by ONNX Runtime and compared with Idrak's own output.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] Onnx =
    [
        ("onnx: MLP with BatchNorm, GELU, Tanh, Sigmoid, Dropout, Softmax matches ONNX Runtime", OnnxMlp),
        ("onnx: CNN (Conv2d with stride and padding, BatchNorm, MaxPool2d, GlobalAveragePool2d, Flatten) matches", OnnxCnn),
        ("onnx: LSTM and GRU (sequences and last state), LastStep, FirstStep, Reshape match", OnnxRecurrent),
        ("onnx: transformer classifier and causal GPT (Embedding, PositionalEncoding, attention) match", OnnxTransformer),
        ("onnx: a TransformerEncoderLayer with its own activation (ExactGELU, QuickGELU, ReLU; pre- and post-norm) matches; one without a translator is refused naming it, and exports with the exporter's", OnnxEncoderActivation),
        ("onnx: LoRA merged on export, custom lambda translator, metadata, names, errors, predictor", OnnxExtras),
        ("onnx: a model whose input is int64 or int32 (token ids) runs in OnnxModule, Idrak's values given as whole numbers (ids past 2^16 too, on batch shapes); another input type (double) is refused naming the three it takes", OnnxIntegerInputs),
        ("onnx import: MLP, CNN, LSTM/GRU, transformer, GPT round-trip into Idrak layers on the device", OnnxImportRoundTrip),
        ("onnx import: an operator the importer has no layer for is refused naming it and how to hand a translator over; handed over (OnnxImport.Load's operators), the chain takes it, its step written as the network's own", OnnxImportOperators),
        ("onnx: weights kept as stored (float16, bfloat16, float64) export as their ONNX types and import kept as stored, never widened: a MatMul's weight and bias, a LayerNorm's gain and shift, a Conv's filters and bias, a Gather's table; the imported model's outputs are the original's bit for bit; float16 given in int32_data reads the same", OnnxStoredTypes),
        ("onnx: a model's float16 initializers kept as stored for a GRU's and an LSTM's gates (regrouped as stored bytes, the candidate's recurrent bias apart), a group norm's scale and shift: their outputs as the float32 model's of the same values within 1e-5; a BatchNorm's float16 statistics are refused naming the type", OnnxStoredRecurrentAndNorms),
        ("onnx import: PyTorch-style Gemm and erf GELU; .ikm package; unsupported ops are named", OnnxImportForeign),
        ("onnx import: ResNet blocks, concat branches and shape-arithmetic flatten become a GraphModule (weights, gradients, .ikm)", OnnxImportGraph),
        ("onnx graphs: an imported ResNet graph exports again (ONNX Runtime and a second import match), also rebuilt from JSON", OnnxGraphRoundTrip),
        ("onnx graphs: Clip, Pow, Sqrt, Neg, LeakyRelu, Elu, HardSigmoid, HardSwish, Max, Min import and export, matching ONNX Runtime", OnnxGraphCommonOps),
    ];

    // A residual block as PyTorch writes it: relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x)), where the shortcut is
    // x itself or a 1×1 convolution with the same stride when the shape changes.
    private sealed class Residual : Module
    {
        public Residual(int inChannels, int outChannels, int stride, Device device, Random random)
        {
            Conv1 = new Conv2d(inChannels, outChannels, 3, stride, 1, bias: false, device, random);
            Norm1 = new BatchNorm(outChannels, device: device);
            Conv2 = new Conv2d(outChannels, outChannels, 3, 1, 1, bias: false, device, random);
            Norm2 = new BatchNorm(outChannels, device: device);
            Shortcut = stride != 1 || inChannels != outChannels ? new Conv2d(inChannels, outChannels, 1, stride, 0, bias: true, device, random) : null;
        }

        public Conv2d Conv1 { get; }

        public BatchNorm Norm1 { get; }

        public Conv2d Conv2 { get; }

        public BatchNorm Norm2 { get; }

        public Conv2d? Shortcut { get; }

        public override IEnumerable<Module> Children() => Shortcut is null ? [Conv1, Norm1, Conv2, Norm2] : [Conv1, Norm1, Conv2, Norm2, Shortcut];

        protected override Tensor ForwardCore(Tensor input)
        {
            var y = Norm2.Forward(Conv2.Forward(Norm1.Forward(Conv1.Forward(input)).Relu()));
            return (y + (Shortcut?.Forward(input) ?? input)).Relu();
        }
    }

    // Two convolutions of the same input, concatenated along the channels (an Inception-style branch).
    private sealed class Branches(Conv2d left, Conv2d right) : Module
    {
        public Conv2d Left { get; } = left;

        public Conv2d Right { get; } = right;

        public override IEnumerable<Module> Children() => [Left, Right];

        protected override Tensor ForwardCore(Tensor input) => Tensor.Concat([Left.Forward(input), Right.Forward(input)], 1);
    }

    private static OnnxValue ConvNode(OnnxGraph g, Conv2d c, OnnxValue x) => g.Node("Conv",
        [x, g.Constant("w", c.Weight.ToArray(), c.OutChannels, c.InChannels, c.KernelSize, c.KernelSize), c.Bias is null ? null : g.Constant("b", c.Bias.ToArray(), c.OutChannels)],
        null, OnnxAttribute.Of("kernel_shape", [(long)c.KernelSize, c.KernelSize]), OnnxAttribute.Of("strides", [(long)c.Stride, c.Stride]),
        OnnxAttribute.Of("pads", [(long)c.Padding, c.Padding, c.Padding, c.Padding]));

    private static OnnxValue NormNode(OnnxGraph g, BatchNorm n, OnnxValue x) => g.Node("BatchNormalization",
        [x, g.Constant("gamma", n.Gamma.ToArray(), n.Channels), g.Constant("beta", n.Beta.ToArray(), n.Channels),
            g.Constant("mean", n.RunningMean.ToArray(), n.Channels), g.Constant("var", n.RunningVariance.ToArray(), n.Channels)],
        null, OnnxAttribute.Of("epsilon", n.Epsilon));

    private static OnnxExporter PyTorchStyle(OnnxExporter exporter) => exporter
        .Module<Residual>((g, r, x, shape) =>
        {
            var y = NormNode(g, r.Norm2, ConvNode(g, r.Conv2, g.Node("Relu", [NormNode(g, r.Norm1, ConvNode(g, r.Conv1, x))])));
            return g.Node("Relu", [g.Node("Add", [y, r.Shortcut is null ? x : ConvNode(g, r.Shortcut, x)])], shape);
        })
        .Module<Branches>((g, b, x, shape) => g.Node("Concat", [ConvNode(g, b.Left, x), ConvNode(g, b.Right, x)], shape, OnnxAttribute.Of("axis", 1L)))
        // torch.flatten(x, 1) as the torch.export exporter writes it: reshape to [x.shape[0], -1] computed from the shape.
        .Module<Flatten>((g, _, x, shape) =>
        {
            var batch = g.Node("Unsqueeze", [g.Node("Gather", [g.Node("Shape", [x]), g.Constant("zero", [0L])], null, OnnxAttribute.Of("axis", 0L)), g.Ints("axes", 0)]);
            return g.Node("Reshape", [x, g.Node("Concat", [batch, g.Ints("rest", -1)], null, OnnxAttribute.Of("axis", 0L))], shape);
        });

    private static void OnnxImportGraph(Device device)
    {
        var r = new Random(30);
        using var model = new Sequential
        {
            new Conv2d(3, 8, 3, 1, 1, device: device, random: r), new BatchNorm(8, device: device), new ReLU(),
            new Residual(8, 8, 1, device, r),
            new Residual(8, 12, 2, device, r),
            new Branches(new Conv2d(12, 4, 1, device: device, random: r), new Conv2d(12, 4, 3, 1, 1, device: device, random: r)),
            new MaxPool2d(2), new Flatten(), new Linear(8 * 2 * 2, 5, device: device, random: r), new Softmax(),
        };
        WarmBatchNorm(model, RandomInput(device, r, 16, 3, 8, 8));

        using var imported = OnnxImport.Load(PyTorchStyle(OnnxExport.For(model).Input(3, 8, 8)).ToBytes(), device);
        Check(imported.IsGraph && imported.Network is null, "a model with skip connections is imported as a graph");
        var graph = (GraphModule)imported.Model;
        var layerTypes = graph.Nodes.Where(n => n.Layer is not null).Select(n => n.Layer!.GetType().Name).ToList();
        Check(layerTypes.Count(t => t == "Conv2d") == 8 && layerTypes.Count(t => t == "BatchNorm") == 5 && layerTypes.Contains("Linear") && layerTypes.Contains("MaxPool2d"),
            string.Join(", ", layerTypes));
        Check(graph.Nodes.Any(n => n.Op == "add") && graph.Nodes.Any(n => n.Op == "concat") && graph.Nodes.Any(n => n.Op == "shape"), "skip additions, concat and shape ops");

        foreach (int batch in new[] { 1, 3 })
        {
            var x = RandomInput(device, r, batch, 3, 8, 8);
            using var expected = model.Predict(x);
            using var actual = imported.Model.Predict(x);
            Check(actual.Shape.SequenceEqual(expected.Shape), $"batch {batch}: shape {Tensor.FormatShape(actual.Shape)}");
            float worst = actual.ToArray().Zip(expected.ToArray(), (a, b) => MathF.Abs(a - b)).Max();
            Check(worst < 1e-4f, $"batch {batch}: largest difference {worst}");
        }

        string path = Path.Combine(Path.GetTempPath(), $"ns-{Guid.NewGuid():N}.ikm");
        try
        {
            imported.SavePackage(path);
            using var predictor = Predictor.Load(path, device).Build();
            var sample = Enumerable.Range(0, 3 * 8 * 8).Select(i => MathF.Sin(i * 0.37f)).ToArray();
            var p = predictor.Predict(sample);
            using var single = Tensor.From(sample, [1, 3, 8, 8], device);
            using var reference = model.Predict(single);
            Check(p.Zip(reference.ToArray(), (a, b) => MathF.Abs(a - b)).Max() < 1e-4f, "the reloaded .ikm graph predicts the same");
        }
        finally
        {
            File.Delete(path);
        }

        // Fine-tuning works on an imported graph: gradients reach the first convolution through the skip connections.
        imported.Model.Train();
        foreach (var p in imported.Model.Parameters())
        {
            p.ZeroGrad();
        }

        using (var scope = new TensorScope())
        {
            imported.Model.Forward(RandomInput(device, r, 2, 3, 8, 8)).Square().Sum().Backward();
        }

        var firstConv = graph.Nodes.First(n => n.Layer is Conv2d).Layer!;
        Check(firstConv.Parameters().First().Grad!.ToArray().Any(v => v != 0f), "gradients reach the first layer");
    }

    // Export → import into Idrak layers (on `device`) → the same outputs as the original.
    private static void CheckImport(Module model, int[] sampleShape, Tensor input, string what, Func<OnnxExporter, OnnxExporter>? configure = null)
    {
        model.Eval();
        var exporter = OnnxExport.For(model).Input(sampleShape);
        using var imported = OnnxImport.Load((configure?.Invoke(exporter) ?? exporter).ToBytes(), input.Device);
        using var expected = model.Predict(input);
        using var actual = imported.Model.Predict(input);
        Check(actual.Shape.SequenceEqual(expected.Shape), $"{what}: shape {Tensor.FormatShape(actual.Shape)} vs {Tensor.FormatShape(expected.Shape)}");
        float worst = actual.ToArray().Zip(expected.ToArray(), (x, y) => MathF.Abs(x - y)).Max();
        Check(worst < 1e-4f, $"{what}: largest difference {worst}");
    }

    private static void OnnxImportRoundTrip(Device device)
    {
        var r = new Random(20);
        using var mlp = Network.Input(6).OnDevice(device).Seed(2).Linear(16).BatchNorm().GELU().Dropout(0.3f).Linear(12).Tanh()
            .Linear(8).Sigmoid().Linear(8).ReLU().Linear(5, bias: false).Softmax().Build();
        WarmBatchNorm(mlp, RandomInput(device, r, 32, 6) * 3f);
        CheckImport(mlp, [6], RandomInput(device, r, 4, 6), "mlp");

        using var cnn = Network.Image(2, 12, 12).OnDevice(device).Seed(4).Conv2d(4, 3, padding: 1).BatchNorm().ReLU().MaxPool2d(2)
            .Conv2d(6, 3, stride: 2, padding: 1).ReLU().GlobalAveragePool2d().Linear(3).Build();
        WarmBatchNorm(cnn, RandomInput(device, r, 16, 2, 12, 12));
        CheckImport(cnn, [2, 12, 12], RandomInput(device, r, 3, 2, 12, 12), "cnn");
        using var flat = Network.Image(1, 8, 8).OnDevice(device).Seed(5).Conv2d(3, 3, bias: false).Flatten().Linear(4).Build();
        CheckImport(flat, [1, 8, 8], RandomInput(device, r, 2, 1, 8, 8), "cnn with flatten");

        using var rnn = Network.Sequence(7, 4).OnDevice(device).Seed(7).LSTM(6, returnSequences: true).GRU(5, returnSequences: true).LastStep().Linear(2).Build();
        CheckImport(rnn, [7, 4], RandomInput(device, r, 3, 7, 4), "lstm → gru → last step");
        using var last = Network.Sequence(5, 3).OnDevice(device).Seed(9).LSTM(4).Reshape(2, 2).Build();
        CheckImport(last, [5, 3], RandomInput(device, r, 2, 5, 3), "lstm last state → reshape");
        using var first = Network.Sequence(5, 3).OnDevice(device).Seed(10).GRU(4).Build();
        CheckImport(first, [5, 3], RandomInput(device, r, 2, 5, 3), "gru last state");

        using var classifier = Architectures.TransformerClassifier(vocabulary: 20, length: 10, dim: 16, heads: 4, layers: 2, ffDim: 32, dropout: 0.1f, outputs: 3)
            .OnDevice(device).Seed(12).Build();
        CheckImport(classifier, [10], RandomIds(device, r, 20, 3, 10), "transformer classifier");
        using var gpt = Architectures.Gpt(vocabulary: 24, context: 12, dim: 16, heads: 2, layers: 2, ffDim: 32, dropout: 0.1f).OnDevice(device).Seed(13).Build();
        CheckImport(gpt, [12], RandomIds(device, r, 24, 2, 12), "causal gpt");
        using var attention = Network.Sequence(6, 8).OnDevice(device).Seed(14).MultiHeadAttention(heads: 2).LayerNorm().Build();
        CheckImport(attention, [6, 8], RandomInput(device, r, 2, 6, 8), "attention alone");
        using var cls = Network.Sequence(5, 3).OnDevice(device).Seed(21).GRU(4, returnSequences: true).FirstStep().Build();
        CheckImport(cls, [5, 3], RandomInput(device, r, 2, 5, 3), "first step");
    }

    // A module the exporter writes as ONNX's Softplus, which the importer has no layer of its own for.
    private sealed class SoftplusLike : Module
    {
        protected override Tensor ForwardCore(Tensor input) => input.Relu();
    }

    private static void OnnxStoredTypes(Device device)
    {
        var random = new Random(53);
        Tensor Typed(Idrak.Abstraction.IElementType type, params int[] shape)
        {
            int count = shape.Aggregate(1, (a, c) => a * c);
            var values = Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
            var bytes = new byte[type.ByteCount(count)];
            type.Write(values, bytes);
            return Tensor.Stored(type, bytes, shape, device);
        }

        var f16 = Idrak.Abstraction.Types.F16.Type;
        var bf16 = Idrak.Abstraction.Types.BF16.Type;
        var f64 = Idrak.Abstraction.Types.F64.Type;

        // A dense model: projections of float16, bfloat16 and float64 (a float16 bias), a bfloat16 norm between them.
        using (var dense = new Sequential
        {
            Linear.FromStored(Typed(f16, 8, 6), Typed(f16, 8)), new ReLU(), LayerNorm.FromWeights(Typed(bf16, 8), Typed(bf16, 8), 1e-5f),
            Linear.FromStored(Typed(bf16, 5, 8)), new ReLU(), Linear.FromStored(Typed(f64, 3, 5)),
        })
        {
            dense.Eval();
            var bytes = OnnxExport.For(dense).Input(6).ToBytes();
            using var imported = OnnxImport.Load(bytes, device);
            var linears = imported.Model.Descendants().OfType<Linear>().ToList();
            var norm = imported.Model.Descendants().OfType<LayerNorm>().Single();
            string[] types = [.. linears.Select(l => l.Stored?.Type.Name ?? "float32")];
            Check(types.SequenceEqual([f16.Name, bf16.Name, f64.Name]) && linears[0].Bias!.Type.Name == f16.Name
                  && norm.Gamma.Type.Name == bf16.Name && norm.Beta.Type.Name == bf16.Name,
                $"the dense model's weights kept as stored: [{string.Join(", ", types)}], bias {linears[0].Bias!.Type.Name}, norm {norm.Gamma.Type.Name}");
            var original = dense.Descendants().OfType<Linear>().ToList();
            Check(original.Zip(linears).All(p => p.First.Stored!.ToBytes().AsSpan().SequenceEqual(p.Second.Stored!.ToBytes())), "every projection's bytes as stored");
            using var input = Tensor.From([.. Enumerable.Range(0, 12).Select(_ => random.NextSingle() * 2 - 1)], [2, 6], device);
            using var expected = dense.Predict(input);
            using var got = imported.Model.Predict(input);
            Check(got.ToArray().SequenceEqual(expected.ToArray()), "the imported dense model's outputs are the original's bit for bit");
        }

        // A convolution of float16 filters and bias.
        using (var conv = new Sequential { new Conv2d(2, 3, 3, padding: 1, device: device) })
        {
            var layer = (Conv2d)conv[0];
            layer.HoldStored(Typed(f16, [.. layer.Weight.Shape]), Typed(f16, layer.Bias!.Size));
            conv.Eval();
            var bytes = OnnxExport.For(conv).Input(2, 5, 5).ToBytes();
            using var imported = OnnxImport.Load(bytes, device);
            var got = imported.Model.Descendants().OfType<Conv2d>().Single();
            Check(got.Weight.Type.Name == f16.Name && got.Bias!.Type.Name == f16.Name && got.Weight.ToBytes().AsSpan().SequenceEqual(layer.Weight.ToBytes()),
                $"the convolution's filters and bias kept as stored: {got.Weight.Type.Name}, {got.Bias!.Type.Name}");
            using var input = Tensor.From([.. Enumerable.Range(0, 50).Select(_ => random.NextSingle())], [1, 2, 5, 5], device);
            using var expected = conv.Predict(input);
            using var output = imported.Model.Predict(input);
            Check(output.ToArray().SequenceEqual(expected.ToArray()), "the imported convolution's outputs are the original's bit for bit");
        }

        // A table of bfloat16 rows (Gather).
        using (var table = new Sequential { Embedding.FromWeights(Typed(bf16, 11, 4)) })
        {
            var bytes = OnnxExport.For(table).Input(3).ToBytes();
            using var imported = OnnxImport.Load(bytes, device);
            var got = imported.Model.Descendants().OfType<Embedding>().Single();
            using var ids = Tensor.From([4f, 0f, 10f], [1, 3], device);
            using var expected = table.Predict(ids);
            using var output = imported.Model.Predict(ids);
            Check(got.Weight.Type.Name == bf16.Name && output.ToArray().SequenceEqual(expected.ToArray()), $"the table kept as stored ({got.Weight.Type.Name}), its lookups the original's");
        }

        // float16 given in int32_data (each value's 16 bits in the low bits of an int32), as some exporters write it.
        var halves = new ushort[] { 0x3C00, 0xC000, 0x3800, 0x0000 };                 // 1, -2, 0.5, 0
        var proto = new ProtoWriter().PackedInts(1, [2L, 2L]).Int(2, 10).PackedInts(5, halves.Select(h => (long)h)).String(8, "w");
        var read = OnnxTensor.Read(proto.ToArray());
        Check(read.Type?.Name == f16.Name && read.AsFloats().SequenceEqual([1f, -2f, 0.5f, 0f]), $"float16 in int32_data: {string.Join(", ", read.AsFloats())}");
    }

    // An ONNX model with its float32 initializers made float16 (raw_data, data type 10), everything else as it was.
    private static byte[] Float16Initializers(byte[] model)
    {
        static void Copy(ref ProtoReader r, ProtoWriter into, int field, int wire)
        {
            switch (wire)
            {
                case 0: into.Int(field, (long)r.Varint()); break;
                case 2: into.Bytes(field, r.Bytes()); break;
                case 5: into.Float(field, r.Fixed32()); break;
                default: throw new InvalidDataException($"field {field} of wire type {wire}");
            }
        }

        static byte[] Graph(ReadOnlySpan<byte> graph)
        {
            var into = new ProtoWriter();
            var r = new ProtoReader(graph);
            var f16 = Idrak.Abstraction.Types.F16.Type;
            while (r.Next(out int field, out int wire))
            {
                if (field == 5 && wire == 2)
                {
                    var bytes = r.Bytes();
                    var tensor = OnnxTensor.Read(bytes);
                    if (tensor.Floats is { } floats)
                    {
                        var stored = new byte[f16.ByteCount(floats.Length)];
                        f16.Write(floats, stored);
                        into.Bytes(5, new ProtoWriter().PackedInts(1, tensor.Dims.Select(d => (long)d)).Int(2, 10).String(8, tensor.Name).Bytes(9, stored).ToArray());
                    }
                    else
                    {
                        into.Bytes(5, bytes);
                    }

                    continue;
                }

                Copy(ref r, into, field, wire);
            }

            return into.ToArray();
        }

        var writer = new ProtoWriter();
        var reader = new ProtoReader(model);
        while (reader.Next(out int field, out int wire))
        {
            if (field == 7 && wire == 2)
            {
                writer.Bytes(7, Graph(reader.Bytes()));
                continue;
            }

            Copy(ref reader, writer, field, wire);
        }

        return writer.ToArray();
    }

    private static void OnnxStoredRecurrentAndNorms(Device device)
    {
        var random = new Random(59);
        var f16 = Idrak.Abstraction.Types.F16.Type;
        // Every parameter and buffer made float16's values, so the float32 model and the float16 file hold the same ones.
        void Float16Values(Module model)
        {
            foreach (var t in model.Parameters().Concat(model.Buffers()))
            {
                var values = t.ToArray();
                var bytes = new byte[f16.ByteCount(values.Length)];
                f16.Write(values, bytes);
                f16.Read(bytes, values);
                t.Load(values);
            }
        }

        void Compare(Module model, Tensor input, string what, Func<Module, bool> kept)
        {
            model.Eval();
            Float16Values(model);
            var bytes = Float16Initializers(OnnxExport.For(model).Input([.. input.Shape[1..]]).ToBytes());
            using var imported = OnnxImport.Load(bytes, device);
            Check(kept(imported.Model), $"{what}: the weights kept as stored float16");
            using var expected = model.Predict(input);
            using var got = imported.Model.Predict(input);
            float[] e = expected.ToArray(), g = got.ToArray();
            double worst = e.Zip(g, (a, b) => Math.Abs(a - b) / Math.Max(1, Math.Abs(a))).Max();
            Check(e.Length == g.Length && worst < 1e-5, $"{what}: the float16 model's outputs within 1e-5 of the float32 model's ({worst:G3})");
        }

        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        using (var gru = new Sequential { new GRU(4, 6, returnSequences: true, device: device, random: random) })
        using (var input = Tensor.From(Values(2 * 5 * 4), [2, 5, 4], device))
        {
            Compare(gru, input, "GRU", m => m.Descendants().OfType<Idrak.Layers.Abstractions.RecurrentModule>().Single().Weights
                .All(w => w.InputWeight.Type.Name == f16.Name && w.HiddenWeight.Type.Name == f16.Name));
        }

        using (var lstm = new Sequential { new LSTM(4, 5, returnSequences: true, device: device, random: random) })
        using (var input = Tensor.From(Values(2 * 5 * 4), [2, 5, 4], device))
        {
            Compare(lstm, input, "LSTM", m => m.Descendants().OfType<Idrak.Layers.Abstractions.RecurrentModule>().Single().Weights
                .All(w => w.InputWeight.Type.Name == f16.Name && w.HiddenWeight.Type.Name == f16.Name));
        }

        using (var normed = new Sequential { new Conv2d(2, 4, 3, padding: 1, device: device, random: random), new GroupNorm(2, 4, device: device) })
        using (var input = Tensor.From(Values(1 * 2 * 5 * 5), [1, 2, 5, 5], device))
        {
            var norm = (GroupNorm)normed[1];
            norm.Gamma!.Load(Values(4));
            norm.Beta!.Load(Values(4));
            Compare(normed, input, "a group norm", m => m.Descendants().OfType<GroupNorm>().Single() is { Gamma: { } gamma, Beta: { } beta }
                && gamma.Type.Name == f16.Name && beta.Type.Name == f16.Name);
        }

        using (var batch = new Sequential { new Conv2d(2, 4, 3, padding: 1, device: device, random: random), new BatchNorm(4, device: device) })
        {
            batch.Eval();
            var bytes = Float16Initializers(OnnxExport.For(batch).Input(2, 5, 5).ToBytes());
            try
            {
                using var refused = OnnxImport.Load(bytes, device);
                Check(false, "a BatchNorm's float16 statistics must be refused");
            }
            catch (NotSupportedException e)
            {
                Check(e.Message.Contains("float16", StringComparison.Ordinal) && e.Message.Contains("BatchNormalization", StringComparison.Ordinal), e.Message);
            }
        }
    }

    private static void OnnxImportOperators(Device device)
    {
        using var model = new Sequential { new Linear(4, 3, device: device, random: new Random(31)), new SoftplusLike() };
        model.Eval();
        var bytes = OnnxExport.For(model).Input(4).Module<SoftplusLike>((g, _, x, shape) => g.Node("Softplus", [x], shape)).ToBytes();
        try
        {
            using var refused = OnnxImport.Load(bytes, device);
            Check(false, "an operator without a layer must be refused");
        }
        catch (NotSupportedException e)
        {
            Check(e.Message.Contains("Softplus", StringComparison.Ordinal) && e.Message.Contains("not registered", StringComparison.Ordinal)
                  && e.Message.Contains("OnnxImportOperator", StringComparison.Ordinal), e.Message);
        }

        // Handed over: the node becomes a ReLU step of the chain (the module's own forward), the network's description says so.
        using var imported = OnnxImport.Load(bytes, device, operators: [new OnnxImportOperator("Softplus", c => c.Add("relu"))]);
        var input = Tensor.From([0.5f, -1f, 2f, 0.25f, -0.75f, 1.5f, 0f, -2f], [2, 4], device);
        using var expected = model.Predict(input);
        using var actual = imported.Model.Predict(input);
        Check(actual.ToArray().Zip(expected.ToArray(), (a, b) => MathF.Abs(a - b)).Max() < 1e-5f, "the handed-over translator's step computes the module's output");
        Check(imported.Network is { } network && network.ToJson().ToJsonString().Contains("\"relu\"", StringComparison.Ordinal), "the step is written as the network's own");
    }

    private static void OnnxImportForeign(Device device)
    {
        var r = new Random(22);
        using var mlp = Network.Input(5).OnDevice(device).Seed(23).Linear(8).GELU().Linear(3).Softmax().Build();
        mlp.Eval();
        // Written the way PyTorch exports nn.Linear (Gemm with a transposed [out, in] weight) and exact GELU (erf).
        var bytes = OnnxExport.For(mlp).Input(5)
            .Module<Linear>((g, linear, x, shape) => g.Node("Gemm",
                [x, g.Constant("w", TransposeRows(linear.Weight.ToArray(), linear.InFeatures, linear.OutFeatures), linear.OutFeatures, linear.InFeatures),
                    g.Constant("b", linear.Bias!.ToArray(), linear.OutFeatures)], shape, OnnxAttribute.Of("transB", 1L)))
            .Module<GELU>((g, _, x, shape) => g.Node("Mul", [g.Node("Mul", [x, g.Node("Add", [g.Node("Erf", [g.Node("Div", [x, g.Scalar("sqrt2", MathF.Sqrt(2f))])]),
                g.Scalar("one", 1f)])]), g.Scalar("half", 0.5f)], shape))
            .Metadata("source", "pytorch-style").ToBytes();
        using var imported = OnnxImport.Load(bytes, device);
        var layers = (Sequential)imported.Model;
        Check(layers.Select(m => m.GetType().Name).SequenceEqual(["Linear", "GELU", "Linear", "Softmax"]), string.Join(", ", layers.Select(m => m.ToString())));
        Check(imported.Notes.Count == 1 && imported.Notes[0].Contains("erf"), "the erf → tanh approximation is reported");
        Check(imported.Metadata["source"] == "pytorch-style", "metadata");
        var x = RandomInput(device, r, 4, 5);
        using var expected = mlp.Predict(x);
        using var actual = imported.Model.Predict(x);
        Check(actual.ToArray().Zip(expected.ToArray(), (a, b) => MathF.Abs(a - b)).Max() < 1e-5f, "gemm with transposed weights");

        string path = Path.Combine(Path.GetTempPath(), $"ns-{Guid.NewGuid():N}.ikm");
        try
        {
            imported.SavePackage(path);
            using var predictor = Predictor.Load(path, device).Build();
            var p = predictor.Predict([0.1f, -0.2f, 0.3f, 0.4f, -0.5f]);
            using var single = Tensor.From([0.1f, -0.2f, 0.3f, 0.4f, -0.5f], [1, 5], device);
            using var reference = mlp.Predict(single);
            Check(p.Zip(reference.ToArray(), (a, b) => MathF.Abs(a - b)).Max() < 1e-5f, "the .ikm package predicts the same");
        }
        finally
        {
            File.Delete(path);
        }

        // Arithmetic without a layer (x · 2 + 1) is imported as graph operations and computes the same.
        using var custom = new Sequential { new Linear(4, 4, device: device, random: new Random(24)), new Lambda(x => x * 2f + 1f, "Affine") };
        custom.Eval();
        var affine = OnnxExport.For(custom).Input(4)
            .Lambda("Affine", (g, _, v, shape) => g.Node("Add", [g.Node("Mul", [v, g.Scalar("two", 2f)]), g.Scalar("one", 1f)], shape)).ToBytes();
        using (var arithmetic = OnnxImport.Load(affine, device))
        {
            Check(arithmetic.IsGraph, "arithmetic becomes a graph");
            var input = RandomInput(device, r, 3, 4);
            using var want = custom.Predict(input);
            using var got = arithmetic.Model.Predict(input);
            Check(got.ToArray().Zip(want.ToArray(), (a, b) => MathF.Abs(a - b)).Max() < 1e-5f, "graph arithmetic");
        }

        // An operator with no Idrak equivalent is rejected by name.
        var unsupported = OnnxExport.For(custom).Input(4).Lambda("Affine", (g, _, v, shape) => g.Node("Sin", [v], shape)).ToBytes();
        try
        {
            OnnxImport.Load(unsupported, device).Dispose();
            Check(false, "an unsupported operator must be rejected");
        }
        catch (NotSupportedException ex)
        {
            Check(ex.Message.Contains("Sin"), ex.Message);
        }
    }

    private static void CheckOnnx(Module model, int[] sampleShape, Tensor input, string what, Func<OnnxExporter, OnnxExporter>? configure = null)
    {
        model.Eval();
        var exporter = OnnxExport.For(model).Input(sampleShape);
        using var onnx = OnnxModule.Load((configure?.Invoke(exporter) ?? exporter).ToBytes());
        using var expected = model.Predict(input);
        using var actual = onnx.Predict(input);
        Check(actual.Shape.SequenceEqual(expected.Shape), $"{what}: shape {Tensor.FormatShape(actual.Shape)} vs {Tensor.FormatShape(expected.Shape)}");
        var (a, e) = (actual.ToArray(), expected.ToArray());
        float worst = a.Zip(e, (x, y) => MathF.Abs(x - y)).Max();
        Check(worst < 1e-4f, $"{what}: largest difference {worst}");
    }

    // Runs a few training-mode batches so BatchNorm's running statistics are not the initial 0 / 1.
    private static void WarmBatchNorm(Module model, Tensor input)
    {
        model.Train();
        using (Autograd.NoGrad())
        {
            for (int i = 0; i < 3; i++)
            {
                model.Forward(input).Dispose();
            }
        }

        model.Eval();
    }

    private static void OnnxMlp(Device device)
    {
        var r = new Random(1);
        using var mlp = Network.Input(6).OnDevice(device).Seed(2).Linear(16).BatchNorm().GELU().Dropout(0.3f).Linear(12).Tanh()
            .Linear(8).Sigmoid().Linear(8).ReLU().Linear(5, bias: false).Softmax().Build();
        var x = RandomInput(device, r, 4, 6);
        WarmBatchNorm(mlp, RandomInput(device, r, 32, 6) * 3f);
        CheckOnnx(mlp, [6], x, "mlp");
    }

    private static void OnnxCnn(Device device)
    {
        var r = new Random(3);
        using var cnn = Network.Image(2, 12, 12).OnDevice(device).Seed(4)
            .Conv2d(4, 3, padding: 1).BatchNorm().ReLU().MaxPool2d(2)
            .Conv2d(6, 3, stride: 2, padding: 1).ReLU().MaxPool2d(2, stride: 1, padding: 1)
            .GlobalAveragePool2d().Linear(3).Build();
        WarmBatchNorm(cnn, RandomInput(device, r, 16, 2, 12, 12));
        CheckOnnx(cnn, [2, 12, 12], RandomInput(device, r, 3, 2, 12, 12), "cnn with global pooling");
        using var flat = Network.Image(1, 8, 8).OnDevice(device).Seed(5).Conv2d(3, 3, bias: false).Flatten().Linear(4).Build();
        CheckOnnx(flat, [1, 8, 8], RandomInput(device, r, 2, 1, 8, 8), "cnn with flatten");
    }

    private static void OnnxRecurrent(Device device)
    {
        var r = new Random(6);
        using var lstm = Network.Sequence(7, 4).OnDevice(device).Seed(7).LSTM(6, returnSequences: true).GRU(5, returnSequences: true).LastStep().Linear(2).Build();
        CheckOnnx(lstm, [7, 4], RandomInput(device, r, 3, 7, 4), "lstm → gru → last step");
        using var last = Network.Sequence(5, 3).OnDevice(device).Seed(8).GRU(4).Linear(2).Build();
        CheckOnnx(last, [5, 3], RandomInput(device, r, 2, 5, 3), "gru last state");
        using var lstmLast = Network.Sequence(5, 3).OnDevice(device).Seed(9).LSTM(4).Reshape(2, 2).Build();
        CheckOnnx(lstmLast, [5, 3], RandomInput(device, r, 2, 5, 3), "lstm last state → reshape");
        using var first = Network.Sequence(5, 3).OnDevice(device).Seed(10).GRU(4, returnSequences: true).FirstStep().Build();
        CheckOnnx(first, [5, 3], RandomInput(device, r, 2, 5, 3), "first step");
    }

    private static void OnnxTransformer(Device device)
    {
        var r = new Random(11);
        using var classifier = Architectures.TransformerClassifier(vocabulary: 20, length: 10, dim: 16, heads: 4, layers: 2, ffDim: 32, dropout: 0.1f, outputs: 3)
            .OnDevice(device).Seed(12).Build();
        CheckOnnx(classifier, [10], RandomIds(device, r, 20, 3, 10), "transformer classifier");
        using var gpt = Architectures.Gpt(vocabulary: 24, context: 12, dim: 16, heads: 2, layers: 2, ffDim: 32, dropout: 0.1f).OnDevice(device).Seed(13).Build();
        CheckOnnx(gpt, [12], RandomIds(device, r, 24, 2, 12), "causal gpt");
        using var attention = Network.Sequence(6, 8).OnDevice(device).Seed(14).MultiHeadAttention(heads: 2).LayerNorm().Build();
        CheckOnnx(attention, [6, 8], RandomInput(device, r, 2, 6, 8), "attention alone");
    }

    // A TransformerEncoderLayer built with its own activation exports that activation through its translator (it was read
    // as the second projection before, an invalid cast), pre- and post-norm; one with no translator is refused naming it,
    // and exports once the exporter is given one.
    private static void OnnxEncoderActivation(Device device)
    {
        var r = new Random(21);
        TransformerEncoderLayer Layer(Module activation, NormPlacement placement, int seed)
        {
            var random = new Random(seed);
            return TransformerEncoderLayer.FromLayers(new LayerNorm(8, device: device), new MultiHeadAttention(8, 2, false, 0f, device, random), new LayerNorm(8, device: device),
                new Linear(8, 16, device: device, random: random), new Linear(16, 8, device: device, random: random), activation, placement);
        }

        foreach (var (make, name) in new (Func<Module> Make, string Name)[] { (() => new ExactGELU(), "ExactGELU"), (() => new QuickGELU(), "QuickGELU"), (() => new ReLU(), "ReLU") })
        {
            foreach (var placement in new[] { NormPlacement.Before, NormPlacement.After })
            {
                using var model = new Sequential { Layer(make(), placement, 22) };
                CheckOnnx(model, [5, 8], RandomInput(device, r, 2, 5, 8), $"an encoder layer with {name}, {placement}");
            }
        }

        using var custom = new Sequential { Layer(new Times(3f), NormPlacement.Before, 23) };
        try
        {
            OnnxExport.For(custom).Input(5, 8).ToBytes();
            Check(false, "an activation without a translator must be refused");
        }
        catch (NotSupportedException ex)
        {
            Check(ex.Message.Contains("Times") && ex.Message.Contains("Module<Times>"), ex.Message);
        }

        CheckOnnx(custom, [5, 8], RandomInput(device, r, 2, 5, 8), "an encoder layer with an activation the exporter is given a translator for",
            e => e.Module<Times>((g, m, v, shape) => g.Node("Mul", [v, g.Scalar("factor", m.Factor)], shape)));
    }

    private static void OnnxExtras(Device device)
    {
        var r = new Random(15);
        using var tuned = Network.Input(5).OnDevice(device).Seed(16).Linear(8).ReLU().Linear(3).Build();
        tuned.AddLora(rank: 2, alpha: 4, targets: _ => true, freezeBase: true, random: new Random(17));
        foreach (var linear in tuned.OfType<Linear>())
        {
            linear.Lora!.B.Load([.. Enumerable.Range(0, linear.Lora.B.Size).Select(i => MathF.Sin(i))]);   // a non-zero update
        }

        CheckOnnx(tuned, [5], RandomInput(device, r, 3, 5), "lora");

        using var custom = new Sequential { new Linear(4, 4, device: device, random: new Random(18)), new Lambda(x => x * 2f + 1f, "Affine") };
        CheckOnnx(custom, [4], RandomInput(device, r, 2, 4), "custom lambda", e => e.Lambda("Affine",
            (g, _, x, shape) => g.Node("Add", [g.Node("Mul", [x, g.Scalar("two", 2f)]), g.Scalar("one", 1f)], shape)));
        try
        {
            OnnxExport.For(custom).Input(4).ToBytes();
            Check(false, "an unknown lambda must be rejected");
        }
        catch (NotSupportedException ex)
        {
            Check(ex.Message.Contains("Affine"), ex.Message);
        }

        using var small = Network.Input(3).OnDevice(device).Seed(19).Linear(2).Softmax().Build();
        using var onnx = OnnxModule.Load(OnnxExport.For(small).Input(3).Names("features", "probabilities").Metadata("classes", "cat,dog").ToBytes());
        Check(onnx.InputName == "features" && onnx.OutputName == "probabilities", $"{onnx.InputName} {onnx.OutputName}");
        Check(onnx.InputShape.SequenceEqual([-1, 3]) && onnx.OutputShape.SequenceEqual([-1, 2]), onnx.ToString());
        Check(onnx.Metadata.TryGetValue("classes", out var classes) && classes == "cat,dog", "metadata");

        using var predictor = Predictor.For(onnx).Classes(["cat", "dog"]).Build();
        using var reference = Predictor.For(small).Classes(["cat", "dog"]).Build();
        var p = predictor.Predict([0.5f, -1f, 2f]);
        var q = reference.Predict([0.5f, -1f, 2f]);
        Check(p.Class == q.Class && MathF.Abs(p.Probability - q.Probability) < 1e-5f, "predictor over an ONNX model");

        string path = Path.Combine(Path.GetTempPath(), $"ns-{Guid.NewGuid():N}.onnx");
        try
        {
            small.ExportOnnx(path, 3);
            using var fromFile = OnnxModule.Load(path);
            Check(fromFile.InputName == "input" && fromFile.OutputName == "output", "default names");
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void OnnxIntegerInputs(Device device)
    {
        CpuOnly(device);
        float[] ids = [0f, 1f, 7f, 255f, 1000f, 70000f];
        foreach (var (type, name) in ((int, string)[])[(7, "int64"), (6, "int32")])
        {
            using var onnx = OnnxModule.Load(CastModel(type));
            using var input = Tensor.From(ids, [2, 3], device);
            using var output = onnx.Predict(input);
            Check(onnx.InputName == "ids" && onnx.Session.InputMetadata["ids"].ElementType == (type == 7 ? typeof(long) : typeof(int)),
                $"{name}: the model's input {onnx.InputName} of {onnx.Session.InputMetadata["ids"].ElementType.Name}");
            Check(output.Shape.SequenceEqual([2, 3]) && output.ToArray().SequenceEqual(ids), $"{name}: the ids cast back {string.Join(", ", output.ToArray())}");
        }

        ThrowsNaming<NotSupportedException>(() => OnnxModule.Load(CastModel(11)), "a double input", "Double", "float32, int64 and int32");
    }

    // An ONNX model of one Cast node: input "ids" of the ONNX element type given, shape [2, 3], cast to float32 as "out".
    private static byte[] CastModel(int inputType)
    {
        var dims = new ProtoWriter().Message(1, new ProtoWriter().Int(1, 2)).Message(1, new ProtoWriter().Int(1, 3));
        ProtoWriter Info(string name, int type) => new ProtoWriter().String(1, name).Message(2, new ProtoWriter().Message(1, new ProtoWriter().Int(1, type).Message(2, dims)));
        var node = new ProtoWriter().String(1, "ids").String(2, "out").String(4, "Cast").Message(5, new ProtoWriter().String(1, "to").Int(3, 1).Int(20, 2));
        var graph = new ProtoWriter().Message(1, node).String(2, "cast").Message(11, Info("ids", inputType)).Message(12, Info("out", 1));
        return new ProtoWriter().Int(1, 8).Message(7, graph).Message(8, new ProtoWriter().String(1, "").Int(2, 13)).ToArray();
    }
}
