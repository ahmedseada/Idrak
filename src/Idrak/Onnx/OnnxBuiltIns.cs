// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;
using Idrak.Onnx.Abstractions;

namespace Idrak.Onnx;

/// <summary>
/// The built-in translators, registered like translators of your own by <see cref="LibraryRegistrations"/>: the export
/// translators in <see cref="OnnxExportOps"/> (layers, the builder's lambdas, graph operations) and the import
/// translators in <see cref="OnnxImportOps"/> (<see cref="Importer.BuiltInOps"/>).
/// </summary>
internal static class OnnxBuiltIns
{
    public static void RegisterImports()
    {
        foreach (var (op, translate) in Importer.BuiltInOps)
        {
            OnnxImportOps.Register(op, translate);
        }
    }

    public static void RegisterExports()
    {
        OnnxExportOps.Register<Layers.Linear>((g, linear, x, shape) => Linear(g, linear, x, shape));
        OnnxExportOps.Register<ReLU>((g, _, x, shape) => g.Node("Relu", [x], shape));
        OnnxExportOps.Register<Tanh>((g, _, x, shape) => g.Node("Tanh", [x], shape));
        OnnxExportOps.Register<Sigmoid>((g, _, x, shape) => g.Node("Sigmoid", [x], shape));
        OnnxExportOps.Register<GELU>((g, _, x, shape) => Gelu(g, x, shape));
        OnnxExportOps.Register<ExactGELU>((g, _, x, shape) => ExactGelu(g, x, shape));
        OnnxExportOps.Register<QuickGELU>((g, _, x, shape) => g.Node("Mul", [x, g.Node("Sigmoid", [g.Node("Mul", [x, g.Scalar("quick_gelu", 1.702f)])])], shape));
        OnnxExportOps.Register<Softmax>((g, _, x, shape) => g.Node("Softmax", [x], shape, OnnxAttribute.Of("axis", -1L)));
        OnnxExportOps.Register<Dropout>((_, _, x, _) => x);
        OnnxExportOps.Register<BatchNorm>((g, bn, x, shape) => g.Node("BatchNormalization",
            [x, Weights(g, "gamma", bn.Gamma), Weights(g, "beta", bn.Beta), Weights(g, "mean", bn.RunningMean), Weights(g, "var", bn.RunningVariance)],
            shape, OnnxAttribute.Of("epsilon", bn.Epsilon)));
        OnnxExportOps.Register<LayerNorm>((g, ln, x, shape) => LayerNorm(g, ln, x, shape));
        OnnxExportOps.Register<Conv2d>(Conv);
        OnnxExportOps.Register<MaxPool2d>((g, pool, x, shape) => g.Node("MaxPool", [x], shape,
            Window(pool.KernelHeight, pool.KernelWidth, pool.StrideHeight, pool.StrideWidth, pool.PaddingHeight, pool.PaddingWidth, pool.PaddingBottom, pool.PaddingRight, pool.CeilMode)));
        OnnxExportOps.Register<AvgPool2d>((g, pool, x, shape) => g.Node("AveragePool", [x], shape,
            [.. Window(pool.KernelHeight, pool.KernelWidth, pool.StrideHeight, pool.StrideWidth, pool.PaddingHeight, pool.PaddingWidth, pool.PaddingBottom, pool.PaddingRight,
                pool.CeilMode), OnnxAttribute.Of("count_include_pad", pool.CountIncludePad ? 1L : 0L)]));
        OnnxExportOps.Register<AdaptiveAvgPool2d>((g, pool, x, shape) => Adaptive(g, x, shape, (pool.OutputHeight, pool.OutputWidth), max: false));
        OnnxExportOps.Register<AdaptiveMaxPool2d>((g, pool, x, shape) => Adaptive(g, x, shape, (pool.OutputHeight, pool.OutputWidth), max: true));
        OnnxExportOps.Register<ConvTranspose2d>(ConvTranspose);
        OnnxExportOps.Register<Upsample>(Resize);
        OnnxExportOps.Register<GroupNorm>(GroupNorm);
        OnnxExportOps.Register<GlobalAveragePool2d>((g, _, x, shape) => g.Node("Flatten", [g.Node("GlobalAveragePool", [x])], shape, OnnxAttribute.Of("axis", 1L)));
        OnnxExportOps.Register<Layers.Flatten>((g, _, x, shape) => g.Node("Flatten", [x], shape, OnnxAttribute.Of("axis", 1L)));
        OnnxExportOps.Register<Embedding>((g, e, x, shape) => g.Node("Gather",
            [g.Constant("embedding", new RowsOf("embedding", e.Vocabulary, e.Dim, e.ReadRows)), g.Node("Cast", [x], null, OnnxAttribute.Of("to", 7L))], shape, OnnxAttribute.Of("axis", 0L)));
        OnnxExportOps.Register<PositionalEncoding>((g, pe, x, shape) =>
            g.Node("Add", [x, g.Constant("positions", PositionTable(x.Shape![^2], pe.Dim), x.Shape[^2], pe.Dim)], shape));
        OnnxExportOps.Register<MultiHeadAttention>((g, mha, x, shape) => Attention(g, mha, x, shape));
        OnnxExportOps.Register<TransformerEncoderLayer>((g, layer, x, shape) => EncoderLayer(g, layer, x, shape));
        OnnxExportOps.Register<LSTM>((g, lstm, x, shape) => Recurrent(g, "LSTM", lstm, [0, 3, 1, 2], x, shape));    // ONNX gate order i, o, f, c; ours i, f, c, o
        OnnxExportOps.Register<GRU>((g, gru, x, shape) => Recurrent(g, "GRU", gru, [1, 0, 2], x, shape));            // ONNX z, r, h; ours r, z, h
        OnnxExportOps.Register<Sequential>((g, sequential, x, _) => sequential.Aggregate(x, (value, child) => g.Module(child, value)));
        OnnxExportOps.Register<GraphModule>(Graph);
        OnnxExportOps.Register<Layers.Lambda>((g, lambda, x, shape) => (OnnxExportOps.FindLambda(((INamedLambda)lambda).Name)
            ?? throw new NotRegisteredException("OnnxExportOps.Lambdas", ((INamedLambda)lambda).Name, OnnxExportOps.LambdaNames,
                $"The lambda '{lambda}' cannot be exported (registered: {string.Join(", ", OnnxExportOps.LambdaNames)}): "
                + $"register a translator with OnnxExportOps.RegisterLambda(\"{lambda}\", ...) or the exporter's Lambda(\"{lambda}\", ...).")).Export(g, lambda, x, shape));

        OnnxExportOps.RegisterLambda("MeanOverTime", OnnxExport.MeanOverTime);
        OnnxExportOps.RegisterLambda("FirstStep", OnnxExport.FirstStep);
        OnnxExportOps.RegisterLambda("LastStep", OnnxExport.LastStep);
        OnnxExportOps.RegisterLambda("Reshape", OnnxExport.Reshape);
        OnnxExportOps.RegisterLambda("ColumnsToSequence", OnnxExport.ColumnsToSequence);

        RegisterGraphOps();
    }

    // ------------------------------------------------------------------ graphs

    // A GraphModule node by node: its constants become initializers, its layers are translated like any module and its
    // operations by their registered translators. Shapes come from running the graph on a zero sample.
    private static OnnxValue Graph(OnnxGraph g, GraphModule graph, OnnxValue x, IReadOnlyList<int> outputShape)
    {
        var exporter = (g as OnnxGraphWriter)?.Exporter ?? throw new InvalidOperationException("A graph is exported through an OnnxExporter.");
        var device = graph.Parameters().Concat(graph.Buffers()).FirstOrDefault()?.Device ?? Device.Default;
        var trace = graph.Trace(Tensor.Zeros([1, .. x.Shape!.Skip(1)], device));
        var values = new Dictionary<string, OnnxValue>(StringComparer.Ordinal) { [graph.Input] = x };
        var floats = graph.Constants.ToDictionary(c => c.Name, c => c.Value);
        var integers = graph.IntegerConstants.ToDictionary(c => c.Name, c => (c.Values, c.Dims));
        OnnxValue? Value(string name)
        {
            if (name.Length == 0)
            {
                return null;
            }

            if (!values.TryGetValue(name, out var value))
            {
                value = floats.TryGetValue(name, out var tensor) ? Weights(g, name, tensor)
                    : integers.TryGetValue(name, out var ints) ? g.Constant(name, ints.Values, ints.Dims)
                    : throw new InvalidOperationException($"Value '{name}' is not available.");
                values[name] = value;
            }

            return value;
        }

        long[]? Integers(string name) =>
            integers.TryGetValue(name, out var ints) ? ints.Values
            : trace.TryGetValue(name, out var traced) && traced is not Tensor ? GraphModule.AsIntegers(traced)
            : floats.TryGetValue(name, out var constant) ? GraphModule.AsIntegers(constant)
            : null;

        foreach (var node in graph.Nodes)
        {
            var inputs = node.Inputs.Select(Value).ToList();
            OnnxValue output;
            if (node.Op == "layer")
            {
                output = g.Module(node.Layer!, inputs[0]!);
            }
            else
            {
                var shape = trace[node.Output] is Tensor t ? (IReadOnlyList<int>)[-1, .. t.Shape[1..].ToArray()] : null;
                var translate = exporter.FindGraphOp(node.Op) ?? throw new NotRegisteredException("OnnxExportOps.GraphOps", node.Op, OnnxExportOps.GraphOpNames,
                    $"The graph operation '{node.Op}' cannot be exported (registered: {string.Join(", ", OnnxExportOps.GraphOpNames)}): "
                    + $"register a translator with OnnxExportOps.RegisterGraphOp(\"{node.Op}\", ...) or the exporter's GraphOp(\"{node.Op}\", ...).");
                output = translate(new OnnxGraphOpContext(g, node, inputs, shape, i => i < node.Inputs.Count && node.Inputs[i].Length > 0 ? Integers(node.Inputs[i]) : null));
            }

            values[node.Output] = output;
        }

        return values[graph.Output];
    }

    // The graph operations as the ONNX operators of the same names (opset 17).
    private static void RegisterGraphOps()
    {
        foreach (var (op, onnx) in new[]
        {
            ("add", "Add"), ("sub", "Sub"), ("mul", "Mul"), ("div", "Div"), ("matmul", "MatMul"), ("relu", "Relu"), ("tanh", "Tanh"),
            ("sigmoid", "Sigmoid"), ("exp", "Exp"), ("log", "Log"), ("abs", "Abs"), ("neg", "Neg"), ("sqrt", "Sqrt"), ("pow", "Pow"),
            ("max", "Max"), ("min", "Min"), ("slice", "Slice"), ("hard_swish", "HardSwish"), ("global_average_pool", "GlobalAveragePool"),
            ("identity", "Identity"),
        })
        {
            OnnxExportOps.RegisterGraphOp(op, c => c.Operator(onnx));
        }

        OnnxExportOps.RegisterGraphOp("cast", c => c.Int("to") is { } to ? c.Operator("Cast", OnnxAttribute.Of("to", to)) : c.Operator("Identity"));
        OnnxExportOps.RegisterGraphOp("softmax", c => c.Operator("Softmax", OnnxAttribute.Of("axis", c.Int("axis") ?? -1)));
        OnnxExportOps.RegisterGraphOp("flatten", c => c.Operator("Flatten", OnnxAttribute.Of("axis", c.Int("axis") ?? 1)));
        OnnxExportOps.RegisterGraphOp("concat", c => c.Operator("Concat", OnnxAttribute.Of("axis", c.Int("axis") ?? 0)));
        OnnxExportOps.RegisterGraphOp("gather", c => c.Operator("Gather", OnnxAttribute.Of("axis", c.Int("axis") ?? 0)));
        OnnxExportOps.RegisterGraphOp("reshape", c => c.Operator("Reshape", OnnxAttribute.Of("allowzero", c.Int("allowzero") ?? 0)));
        OnnxExportOps.RegisterGraphOp("transpose", c => c.Ints("perm") is { } perm ? c.Operator("Transpose", OnnxAttribute.Of("perm", perm)) : c.Operator("Transpose"));
        OnnxExportOps.RegisterGraphOp("shape", c =>
        {
            List<OnnxAttribute> attributes = [];
            if (c.Int("start") is { } start)
            {
                attributes.Add(OnnxAttribute.Of("start", start));
            }

            if (c.Int("end") is { } end)
            {
                attributes.Add(OnnxAttribute.Of("end", end));
            }

            return c.Operator("Shape", [.. attributes]);
        });
        OnnxExportOps.RegisterGraphOp("unsqueeze", c => Axes(c, "Unsqueeze"));
        OnnxExportOps.RegisterGraphOp("squeeze", c => Axes(c, "Squeeze"));
        OnnxExportOps.RegisterGraphOp("reduce_mean", c =>
        {
            var axes = c.Ints("axes") ?? c.Integers(1);
            List<OnnxAttribute> attributes = [OnnxAttribute.Of("keepdims", c.Int("keepdims") ?? 1)];
            if (axes is not null)
            {
                attributes.Add(OnnxAttribute.Of("axes", axes));
            }

            return c.Graph.Node("ReduceMean", [c.Inputs[0]], c.OutputShape, [.. attributes]);         // opset 17: axes is an attribute
        });
        OnnxExportOps.RegisterGraphOp("clip", c =>
        {
            // Opset 11 and later: the bounds are inputs (older files had them as attributes).
            var g = c.Graph;
            OnnxValue? Bound(int index, string attribute) =>
                index < c.Inputs.Count && c.Inputs[index] is { } given ? given : c.Float(attribute) is { } value ? g.Scalar(attribute, value) : null;
            return g.Node("Clip", [c.Inputs[0], Bound(1, "min"), Bound(2, "max")], c.OutputShape);
        });
        OnnxExportOps.RegisterGraphOp("leaky_relu", c => c.Graph.Node("LeakyRelu", [c.Inputs[0]], c.OutputShape, OnnxAttribute.Of("alpha", c.Float("alpha") ?? 0.01f)));
        OnnxExportOps.RegisterGraphOp("elu", c => c.Graph.Node("Elu", [c.Inputs[0]], c.OutputShape, OnnxAttribute.Of("alpha", c.Float("alpha") ?? 1f)));
        OnnxExportOps.RegisterGraphOp("hard_sigmoid", c => c.Graph.Node("HardSigmoid", [c.Inputs[0]], c.OutputShape,
            OnnxAttribute.Of("alpha", c.Float("alpha") ?? 0.2f), OnnxAttribute.Of("beta", c.Float("beta") ?? 0.5f)));
    }

    // Squeeze and Unsqueeze take their axes as an input since opset 13.
    private static OnnxValue Axes(OnnxGraphOpContext c, string op) => c.Ints("axes") is { } axes
        ? c.Graph.Node(op, [c.Inputs[0], c.Graph.Ints("axes", axes)], c.OutputShape)
        : c.Operator(op);

    // ------------------------------------------------------------------ layers

    private static OnnxValue Weights(OnnxGraph g, string hint, Tensor tensor) => g.Constant(hint, SavedTensor.From(hint, tensor));

    // Rows of a matrix a piece at a time, from what gives them.
    private delegate void RowReader(int first, int count, Span<float> destination);

    private sealed class RowsOf(string name, int rows, int columns, RowReader read, IPackedWeight? packed = null) : SavedTensor(name, [rows, columns])
    {
        public override void ReadRows(int first, int count, Span<float> destination) => read(first, count, destination);

        internal override bool GatherRows(int first, int count, Storage destination) =>
            packed is not null && ReferenceEquals(packed.Device.Backend, destination.Backend) && packed.ExpandRows(first, count, destination);
    }

    private static OnnxValue Linear(OnnxGraph g, Layers.Linear linear, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var product = g.Node("MatMul", [x, g.Constant("weight", WeightOf(linear))]);
        return linear.Bias is null ? product with { Shape = shape } : g.Node("Add", [product, Weights(g, "bias", linear.Bias)], shape);
    }

    // A layer's weight as the file holds it, [inputs, outputs] in float32 (packed ones widened), read a piece at a time, with its
    // adapter folded in as MergeLora does, on the adapter's device: by inputs, as the file lies, where the adapter has such a
    // part, else by outputs, turned.
    private static SavedTensor WeightOf(Layers.Linear linear)
    {
        const string Name = "weight";
        var weight = OwnWeight(Name, linear);
        if (linear.Adapter is not { } adapter)
        {
            return weight;
        }

        var device = adapter.Parameters.Count == 0 ? null : adapter.Parameters[0].Device;
        return adapter.ForInputs(0, linear.InFeatures) is not null ? SavedTensor.MergedByInputs(weight, linear, adapter, device)
            : SavedTensor.Turned(SavedTensor.Merged(SavedTensor.From(Name, (ILinearLayer)linear), linear, adapter, device));
    }

    // The same without the adapter: by inputs where the layer has those rows, else by outputs, turned.
    private static SavedTensor OwnWeight(string name, Layers.Linear linear) =>
        linear.PackedWeight is { } packed && ReadsInputs(packed)
            ? new RowsOf(name, linear.InFeatures, linear.OutFeatures, (first, count, destination) => ReadInputs(packed, first, count, destination), packed)
            : linear.PackedWeight is null && linear.TiedTo is null ? SavedTensor.From(name, linear.Weight)
            : SavedTensor.Turned(SavedTensor.From(name, (ILinearLayer)linear));

    private static bool ReadsInputs(IPackedWeight packed)
    {
        if (packed.Rows == 0 || packed.Columns == 0)
        {
            return false;
        }

        var row = packed.Device.Backend.Allocate(packed.Columns, zeroed: false);
        try
        {
            return packed.ExpandRows(0, 1, row);
        }
        finally
        {
            row.Release();
        }
    }

    private static void ReadInputs(IPackedWeight packed, int first, int count, Span<float> destination)
    {
        var backend = packed.Device.Backend;
        var rows = backend.Allocate(destination.Length, zeroed: false);
        try
        {
            if (!packed.ExpandRows(first, count, rows))
            {
                throw new InvalidOperationException($"{packed.Name} weights gave their first row but not rows [{first}, {first + count}).");
            }

            backend.DownloadRange(rows, 0, destination);
        }
        finally
        {
            rows.Release();
        }
    }

    // GELU, tanh approximation (as Idrak computes it): 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³))).
    private static OnnxValue Gelu(OnnxGraph g, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var cube = g.Node("Mul", [g.Node("Mul", [x, x]), x]);
        var inner = g.Node("Mul", [g.Node("Add", [x, g.Node("Mul", [cube, g.Scalar("gelu_c", 0.044715f)])]), g.Scalar("gelu_k", 0.7978845608f)]);
        var gate = g.Node("Add", [g.Node("Tanh", [inner]), g.Scalar("one", 1f)]);
        return g.Node("Mul", [g.Node("Mul", [x, gate]), g.Scalar("half", 0.5f)], shape);
    }

    private static OnnxValue LayerNorm(OnnxGraph g, LayerNorm ln, OnnxValue x, IReadOnlyList<int>? shape) =>
        g.Node("LayerNormalization", [x, Weights(g, "ln_gamma", ln.Gamma), Weights(g, "ln_beta", ln.Beta)], shape,
            OnnxAttribute.Of("axis", -1L), OnnxAttribute.Of("epsilon", ln.Epsilon));

    private static float[] PositionTable(int length, int dim)
    {
        var values = new float[length * dim];
        for (int pos = 0; pos < length; pos++)
        {
            for (int i = 0; i < dim; i++)
            {
                double angle = pos / PortableMath.Pow(10000, 2 * (i / 2) / (double)dim);
                values[pos * dim + i] = (float)(i % 2 == 0 ? PortableMath.Sin(angle) : PortableMath.Cos(angle));
            }
        }

        return values;
    }

    private static OnnxValue Attention(OnnxGraph g, MultiHeadAttention mha, OnnxValue x, IReadOnlyList<int>? shape)
    {
        if (mha.PositionBias is not null)
        {
            throw new NotSupportedException("A MultiHeadAttention with a position bias has no ONNX export (its bias is computed by position).");
        }

        var children = mha.Children().ToList();
        var (qkvProjection, outputProjection) = ((Layers.Linear)children[0], (Layers.Linear)children[1]);
        int t = x.Shape![1], d = mha.Inner, h = mha.Heads, dh = d / h;
        var qkv = Linear(g, qkvProjection, x, null);                                            // [N, T, 3D]
        var split = g.Node("Transpose", [g.Node("Reshape", [qkv, g.Ints("shape", -1, t, 3, h, dh)])], null,
            OnnxAttribute.Of("perm", [2L, 0, 3, 1, 4]));                                        // [3, N, H, T, dh]
        OnnxValue Part(long i) => g.Node("Gather", [split, g.Constant("part", [i])], null, OnnxAttribute.Of("axis", 0L));
        var (q, k, v) = (Part(0), Part(1), Part(2));
        var scores = g.Node("Mul", [g.Node("MatMul", [q, g.Node("Transpose", [k], null, OnnxAttribute.Of("perm", [0L, 1, 3, 2]))]),
            g.Scalar("scale", mha.ScoreScale)]);
        if (mha.Causal)
        {
            var mask = new float[t * t];
            for (int i = 0; i < t; i++)
            {
                for (int j = i + 1; j < t; j++)
                {
                    mask[i * t + j] = -1e9f;
                }
            }

            scores = g.Node("Add", [scores, g.Constant("causal_mask", mask, t, t)]);
        }

        var weights = g.Node("Softmax", [scores], null, OnnxAttribute.Of("axis", -1L));
        var context = g.Node("Reshape", [g.Node("Transpose", [g.Node("MatMul", [weights, v])], null, OnnxAttribute.Of("perm", [0L, 2, 1, 3])),
            g.Ints("shape", -1, t, d)]);                                                        // [N, T, D]
        return Linear(g, outputProjection, context, shape);
    }

    private static OnnxValue EncoderLayer(OnnxGraph g, TransformerEncoderLayer layer, OnnxValue x, IReadOnlyList<int>? shape)
    {
        if (layer.Normalization != BlockNormalization.LayerNorm || layer.FeedForwardBlock is not null)
        {
            throw new NotSupportedException("A TransformerEncoderLayer of RMS norms (Normalization) or with a feed-forward block of its own has no ONNX export.");
        }

        var c = layer.Children().ToList();
        var (norm1, attention, norm2) = ((LayerNorm)c[0], (MultiHeadAttention)c[1], (LayerNorm)c[2]);
        var (ff1, ff2) = (layer.FeedForwardIn!, layer.FeedForwardOut!);

        // The feed-forward: GELU (the tanh form) between the projections, or the block's own activation through its
        // translator (the exporter's or OnnxExportOps'), on the hidden width; one without a translator is refused naming it.
        OnnxValue FeedForward(OnnxValue input)
        {
            var projected = Linear(g, ff1, input, null);
            if (layer.Activation is not { } activation)
            {
                return Linear(g, ff2, Gelu(g, projected, null), null);
            }

            var known = input.Shape ?? throw new InvalidOperationException("The shape of a TransformerEncoderLayer's input is unknown.");
            int[] hidden = [.. known.Take(known.Count - 1), ff1.OutFeatures];
            return Linear(g, ff2, g.Module(activation, projected with { Shape = hidden }), null);
        }

        if (layer.Placement == NormPlacement.After)
        {
            // Post-norm: x = LayerNorm1(x + Attention(x)), then LayerNorm2(x + FeedForward(x)).
            var normed = LayerNorm(g, norm1, g.Node("Add", [x, Attention(g, attention, x, x.Shape)], x.Shape), x.Shape);
            return LayerNorm(g, norm2, g.Node("Add", [normed, FeedForward(normed)], x.Shape), shape);
        }

        var attended = g.Node("Add", [x, Attention(g, attention, LayerNorm(g, norm1, x, x.Shape), x.Shape)], x.Shape);
        return g.Node("Add", [attended, FeedForward(LayerNorm(g, norm2, attended, x.Shape))], shape);
    }

    // 0.5 · x · (1 + erf(x / √2)): ONNX's Erf (opset 9 on), as the exact GELU computes it.
    private static OnnxValue ExactGelu(OnnxGraph g, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var erf = g.Node("Erf", [g.Node("Mul", [x, g.Scalar("inv_sqrt2", 0.70710678f)])]);
        return g.Node("Mul", [g.Node("Mul", [x, g.Node("Add", [erf, g.Scalar("one", 1f)])]), g.Scalar("half", 0.5f)], shape);
    }

    // ONNX LSTM/GRU with the time-major layout: X [T, N, I] → Y [T, D, N, H], Y_h [D, N, H] for D directions, one node per
    // layer. Weights are regrouped from Idrak's [I, G·H] (gate blocks in our order) to ONNX's [D, G·H, I] (gate blocks in
    // ONNX's order); the bias goes into the input bias and a GRU's candidate bias kept apart into the recurrent one (the
    // reset gate scales it, linear_before_reset = 1). Two directions are read as PyTorch writes them: Y transposed to
    // [T, N, D, H] and reshaped to [T, N, D·H]; the last states Y_h to [N, D·H].
    private static OnnxValue Recurrent(OnnxGraph g, string op, RecurrentModule rnn, int[] order, OnnxValue x, IReadOnlyList<int>? shape)
    {
        int h = rnn.HiddenSize, gates = order.Length, directions = rnn.Directions;
        float[] Regroup(Func<RecurrentWeights, Tensor> weight, int layer, int rows)
        {
            var result = new float[directions * gates * h * rows];                              // [D, G·H, rows]
            for (int d = 0; d < directions; d++)
            {
                var source = weight(rnn.Weights[layer * directions + d]).ToArray();           // [rows, G·H]
                for (int gate = 0; gate < gates; gate++)
                {
                    for (int j = 0; j < h; j++)
                    {
                        for (int r = 0; r < rows; r++)
                        {
                            result[((d * gates + gate) * h + j) * rows + r] = source[r * gates * h + order[gate] * h + j];
                        }
                    }
                }
            }

            return result;
        }

        List<OnnxAttribute> attributes = [OnnxAttribute.Of("hidden_size", (long)h)];
        if (directions == 2)
        {
            attributes.Add(OnnxAttribute.Of("direction", "bidirectional"));
        }

        if (op == "GRU")
        {
            attributes.Add(OnnxAttribute.Of("linear_before_reset", 1L));
        }

        var value = g.Node("Transpose", [x], null, OnnxAttribute.Of("perm", [1L, 0, 2]));
        IReadOnlyList<OnnxValue> outputs = [];
        for (int layer = 0; layer < rnn.Layers; layer++)
        {
            var b = new float[directions * 2 * gates * h];
            for (int d = 0; d < directions; d++)
            {
                var weights = rnn.Weights[layer * directions + d];
                var bias = weights.Bias.ToArray();
                for (int gate = 0; gate < gates; gate++)
                {
                    Array.Copy(bias, order[gate] * h, b, (d * 2 * gates + gate) * h, h);
                }

                if (weights.HiddenBias is { } apart)
                {
                    apart.ToArray().CopyTo(b, (d * 2 * gates + gates + Array.IndexOf(order, gates - 1)) * h);      // the last of our gates, in ONNX's order
                }
            }

            int inputs = layer == 0 ? rnn.InputSize : rnn.OutputSize;
            outputs = g.Nodes(op, [value, g.Constant("rnn_w", Regroup(w => w.InputWeight, layer, inputs), directions, gates * h, inputs),
                g.Constant("rnn_r", Regroup(w => w.HiddenWeight, layer, h), directions, gates * h, h), g.Constant("rnn_b", b, directions, 2 * gates * h)], 2, [.. attributes]);
            if (rnn.ReturnSequences || layer < rnn.Layers - 1)
            {
                value = directions == 1
                    ? g.Node("Squeeze", [outputs[0], g.Ints("axes", 1)])
                    : g.Node("Reshape", [g.Node("Transpose", [outputs[0]], null, OnnxAttribute.Of("perm", [0L, 2, 1, 3])), g.Ints("shape", 0, 0, -1)]);
            }
        }

        if (rnn.ReturnSequences)
        {
            return g.Node("Transpose", [value], shape, OnnxAttribute.Of("perm", [1L, 0, 2]));
        }

        return directions == 1
            ? g.Node("Squeeze", [outputs[1], g.Ints("axes", 0)], shape)
            : g.Node("Reshape", [g.Node("Transpose", [outputs[1]], null, OnnxAttribute.Of("perm", [1L, 0, 2])), g.Ints("shape", 0, -1)], shape);
    }

    private static OnnxValue Conv(OnnxGraph g, Conv2d conv, OnnxValue x, IReadOnlyList<int>? shape)
    {
        List<OnnxAttribute> attributes =
        [
            OnnxAttribute.Of("kernel_shape", [conv.KernelHeight, conv.KernelWidth]), OnnxAttribute.Of("strides", [conv.StrideHeight, conv.StrideWidth]),
            OnnxAttribute.Of("pads", [conv.PaddingHeight, conv.PaddingWidth, conv.PaddingHeight, conv.PaddingWidth]),
        ];
        if (conv.DilationHeight != 1 || conv.DilationWidth != 1)
        {
            attributes.Add(OnnxAttribute.Of("dilations", [conv.DilationHeight, conv.DilationWidth]));
        }

        if (conv.Groups != 1)
        {
            attributes.Add(OnnxAttribute.Of("group", (long)conv.Groups));
        }

        return g.Node("Conv", [x, g.Constant("conv_w", SavedTensor.From("conv_w", conv.Weight, [conv.OutChannels, conv.InChannels / conv.Groups, conv.KernelHeight, conv.KernelWidth])),
            conv.Bias is null ? null : Weights(g, "conv_b", conv.Bias)], shape, [.. attributes]);
    }

    private static OnnxAttribute[] Window(int kh, int kw, int sh, int sw, int ph, int pw, int pb, int pr, bool ceilMode) =>
    [
        OnnxAttribute.Of("kernel_shape", [kh, kw]), OnnxAttribute.Of("strides", [sh, sw]), OnnxAttribute.Of("pads", [ph, pw, pb, pr]),
        .. ceilMode ? [OnnxAttribute.Of("ceil_mode", 1L)] : Array.Empty<OnnxAttribute>(),
    ];

    private static OnnxValue ConvTranspose(OnnxGraph g, ConvTranspose2d conv, OnnxValue x, IReadOnlyList<int>? shape)
    {
        List<OnnxAttribute> attributes =
        [
            OnnxAttribute.Of("kernel_shape", [conv.KernelHeight, conv.KernelWidth]), OnnxAttribute.Of("strides", [conv.StrideHeight, conv.StrideWidth]),
            OnnxAttribute.Of("pads", [conv.PaddingHeight, conv.PaddingWidth, conv.PaddingHeight, conv.PaddingWidth]),
        ];
        if (conv.OutputPaddingHeight != 0 || conv.OutputPaddingWidth != 0)
        {
            attributes.Add(OnnxAttribute.Of("output_padding", [conv.OutputPaddingHeight, conv.OutputPaddingWidth]));
        }

        if (conv.DilationHeight != 1 || conv.DilationWidth != 1)
        {
            attributes.Add(OnnxAttribute.Of("dilations", [conv.DilationHeight, conv.DilationWidth]));
        }

        if (conv.Groups != 1)
        {
            attributes.Add(OnnxAttribute.Of("group", (long)conv.Groups));
        }

        return g.Node("ConvTranspose", [x, g.Constant("convt_w", SavedTensor.From("convt_w", conv.Weight, [conv.InChannels, conv.OutChannels / conv.Groups, conv.KernelHeight, conv.KernelWidth])),
            conv.Bias is null ? null : Weights(g, "convt_b", conv.Bias)], shape, [.. attributes]);
    }

    // Resize (opset 13 and later): scales [1, 1, h, w] for a scale factor; for a fixed size, the sizes [N, C, h, w] with N
    // and C read from the input's shape (the batch stays dynamic), as PyTorch exports it.
    private static OnnxValue Resize(OnnxGraph g, Upsample up, OnnxValue x, IReadOnlyList<int>? shape)
    {
        List<OnnxAttribute> attributes = up.Mode == InterpolationMode.Nearest
            ? [OnnxAttribute.Of("mode", "nearest"), OnnxAttribute.Of("coordinate_transformation_mode", "asymmetric"), OnnxAttribute.Of("nearest_mode", "floor")]
            : [OnnxAttribute.Of("mode", "linear"), OnnxAttribute.Of("coordinate_transformation_mode", up.AlignCorners ? "align_corners" : "half_pixel")];
        if (up.Size is { } size)
        {
            var leading = g.Node("Slice", [g.Node("Shape", [x]), g.Ints("starts", 0), g.Ints("ends", 2), g.Ints("axes", 0)]);
            var sizes = g.Node("Concat", [leading, g.Ints("size", size.Height, size.Width)], null, OnnxAttribute.Of("axis", 0L));
            return g.Node("Resize", [x, null, null, sizes], shape, [.. attributes]);
        }

        var (fh, fw) = up.ScaleFactor!.Value;
        return g.Node("Resize", [x, null, g.Constant("scales", [1f, 1f, fh, fw], 4)], shape, [.. attributes]);
    }

    // Global pooling for one output position, ordinary windows (k = s = input / output) when the output divides the input;
    // ONNX has no adaptive pooling with uneven windows (nor does PyTorch's exporter).
    private static OnnxValue Adaptive(OnnxGraph g, OnnxValue x, IReadOnlyList<int>? shape, (int Height, int Width) size, bool max)
    {
        if (size == (1, 1))
        {
            return g.Node(max ? "GlobalMaxPool" : "GlobalAveragePool", [x], shape);
        }

        if (x.Shape is not [.., var h, var w] || h <= 0 || w <= 0 || h % size.Height != 0 || w % size.Width != 0)
        {
            throw new NotSupportedException($"Adaptive pooling to {size.Height}x{size.Width} exports to ONNX only when it divides the input's height and width "
                + $"(ONNX has no uneven windows); the input is {(x.Shape is null ? "of unknown shape" : $"[{string.Join(", ", x.Shape)}]")}.");
        }

        int kh = h / size.Height, kw = w / size.Width;
        return g.Node(max ? "MaxPool" : "AveragePool", [x], shape, Window(kh, kw, kh, kw, 0, 0, 0, 0, false));
    }

    // Opset 17 has no GroupNormalization: [N, C, ...] reshaped to [N, groups, -1], instance-normalized (unit scale, zero
    // shift), reshaped back and scaled and shifted per channel, as PyTorch exports it.
    private static OnnxValue GroupNorm(OnnxGraph g, GroupNorm norm, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var dims = x.Shape ?? throw new NotSupportedException("GroupNorm exports for an input of known shape.");
        var grouped = g.Node("Reshape", [x, g.Ints("groups_shape", 0, norm.Groups, -1)]);
        var normalized = g.Node("InstanceNormalization", [grouped, g.Constant("ones", Enumerable.Repeat(1f, norm.Groups).ToArray(), norm.Groups),
            g.Constant("zeros", new float[norm.Groups], norm.Groups)], null, OnnxAttribute.Of("epsilon", norm.Epsilon));
        var restored = g.Node("Reshape", [normalized, g.Ints("shape", [0, .. dims.Skip(1).Select(d => (long)d)])], norm.Affine ? null : shape);
        if (!norm.Affine)
        {
            return restored;
        }

        int[] perChannel = [norm.Channels, .. Enumerable.Repeat(1, dims.Count - 2)];
        var scaled = g.Node("Mul", [restored, g.Constant("gamma", norm.Gamma!.ToArray(), perChannel)]);
        return g.Node("Add", [scaled, g.Constant("beta", norm.Beta!.ToArray(), perChannel)], shape);
    }
}
