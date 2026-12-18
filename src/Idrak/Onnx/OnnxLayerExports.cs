// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Onnx.Abstractions;

namespace Idrak.Onnx;

/// <summary>
/// The built-in layers' ONNX nodes (opset 17), each layer's own: a layer writes itself through
/// <see cref="IOnnxExportable"/>, whose member calls its translator here. No table: the layer is the one asked.
/// </summary>
internal static class OnnxLayerExports
{
    // ------------------------------------------------------------------ one node, or none

    public static OnnxValue Relu(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Relu", [x], shape);

    public static OnnxValue Tanh(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Tanh", [x], shape);

    public static OnnxValue Sigmoid(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Sigmoid", [x], shape);

    // x · sigmoid(1.702 x).
    public static OnnxValue QuickGelu(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) =>
        g.Node("Mul", [x, g.Node("Sigmoid", [g.Node("Mul", [x, g.Scalar("quick_gelu", 1.702f)])])], shape);

    public static OnnxValue Softmax(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Softmax", [x], shape, OnnxAttribute.Of("axis", -1L));

    // Inference: dropout passes its input on.
    public static OnnxValue Dropout(OnnxValue x) => x;

    public static OnnxValue BatchNorm(OnnxGraph g, BatchNorm bn, OnnxValue x, IReadOnlyList<int> shape) => g.Node("BatchNormalization",
        [x, Weights(g, "gamma", bn.Gamma), Weights(g, "beta", bn.Beta), Weights(g, "mean", bn.RunningMean), Weights(g, "var", bn.RunningVariance)],
        shape, OnnxAttribute.Of("epsilon", bn.Epsilon));

    public static OnnxValue MaxPool(OnnxGraph g, MaxPool2d pool, OnnxValue x, IReadOnlyList<int> shape) => g.Node("MaxPool", [x], shape,
        Window(pool.KernelHeight, pool.KernelWidth, pool.StrideHeight, pool.StrideWidth, pool.PaddingHeight, pool.PaddingWidth, pool.PaddingBottom, pool.PaddingRight, pool.CeilMode));

    public static OnnxValue AvgPool(OnnxGraph g, AvgPool2d pool, OnnxValue x, IReadOnlyList<int> shape) => g.Node("AveragePool", [x], shape,
        [.. Window(pool.KernelHeight, pool.KernelWidth, pool.StrideHeight, pool.StrideWidth, pool.PaddingHeight, pool.PaddingWidth, pool.PaddingBottom, pool.PaddingRight,
            pool.CeilMode), OnnxAttribute.Of("count_include_pad", pool.CountIncludePad ? 1L : 0L)]);

    public static OnnxValue GlobalAveragePool(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) =>
        g.Node("Flatten", [g.Node("GlobalAveragePool", [x])], shape, OnnxAttribute.Of("axis", 1L));

    public static OnnxValue Flatten(OnnxGraph g, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Flatten", [x], shape, OnnxAttribute.Of("axis", 1L));

    // The table's rows at the ids (cast to int64, as ONNX's Gather takes them).
    public static OnnxValue Embedding(OnnxGraph g, Embedding e, OnnxValue x, IReadOnlyList<int> shape) => g.Node("Gather",
        [g.Constant("embedding", e.WeightValues(), e.Vocabulary, e.Dim), g.Node("Cast", [x], null, OnnxAttribute.Of("to", 7L))], shape, OnnxAttribute.Of("axis", 0L));

    // The sine/cosine table for the sequence length, added.
    public static OnnxValue PositionalEncoding(OnnxGraph g, PositionalEncoding pe, OnnxValue x, IReadOnlyList<int> shape) =>
        g.Node("Add", [x, g.Constant("positions", PositionTable(x.Shape![^2], pe.Dim), x.Shape[^2], pe.Dim)], shape);

    // Each child in turn, translated as the export translates every module.
    public static OnnxValue Sequential(OnnxGraph g, Sequential sequential, OnnxValue x) => sequential.Aggregate(x, (value, child) => g.Module(child, value));

    // ONNX's gate order i, o, f, c; ours i, f, c, o.
    public static OnnxValue Lstm(OnnxGraph g, LSTM lstm, OnnxValue x, IReadOnlyList<int> shape) => Recurrent(g, "LSTM", lstm, [0, 3, 1, 2], 1, x, shape);

    // ONNX's z, r, h; ours r, z, h.
    public static OnnxValue Gru(OnnxGraph g, GRU gru, OnnxValue x, IReadOnlyList<int> shape) => Recurrent(g, "GRU", gru, [1, 0, 2], 2, x, shape);

    public static OnnxValue AdaptiveAvgPool(OnnxGraph g, AdaptiveAvgPool2d pool, OnnxValue x, IReadOnlyList<int> shape) =>
        Adaptive(g, x, shape, (pool.OutputHeight, pool.OutputWidth), max: false);

    public static OnnxValue AdaptiveMaxPool(OnnxGraph g, AdaptiveMaxPool2d pool, OnnxValue x, IReadOnlyList<int> shape) =>
        Adaptive(g, x, shape, (pool.OutputHeight, pool.OutputWidth), max: true);

    // ------------------------------------------------------------------ several nodes

    private static OnnxValue Weights(OnnxGraph g, string hint, Tensor tensor) => g.Constant(hint, tensor.ToArray(), tensor.Shape.ToArray());

    public static OnnxValue Linear(OnnxGraph g, Layers.Linear linear, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var weight = linear.WeightValues();
        if (linear.Adapter is { } a)
        {
            // The adapter folded in, as MergeLora does.
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            weight = a.Merge(linear, Tensor.From(weight, [linear.InFeatures, linear.OutFeatures], a.Parameters[0].Device)).ToArray();
        }

        var product = g.Node("MatMul", [x, g.Constant("weight", weight, linear.InFeatures, linear.OutFeatures)]);
        return linear.Bias is null ? product with { Shape = shape } : g.Node("Add", [product, Weights(g, "bias", linear.Bias)], shape);
    }

    // GELU, tanh approximation (as Idrak computes it): 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³))).
    public static OnnxValue Gelu(OnnxGraph g, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var cube = g.Node("Mul", [g.Node("Mul", [x, x]), x]);
        var inner = g.Node("Mul", [g.Node("Add", [x, g.Node("Mul", [cube, g.Scalar("gelu_c", 0.044715f)])]), g.Scalar("gelu_k", 0.7978845608f)]);
        var gate = g.Node("Add", [g.Node("Tanh", [inner]), g.Scalar("one", 1f)]);
        return g.Node("Mul", [g.Node("Mul", [x, gate]), g.Scalar("half", 0.5f)], shape);
    }

    public static OnnxValue LayerNorm(OnnxGraph g, LayerNorm ln, OnnxValue x, IReadOnlyList<int>? shape) =>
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

    public static OnnxValue Attention(OnnxGraph g, MultiHeadAttention mha, OnnxValue x, IReadOnlyList<int>? shape)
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

    public static OnnxValue EncoderLayer(OnnxGraph g, TransformerEncoderLayer layer, OnnxValue x, IReadOnlyList<int>? shape)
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
    public static OnnxValue ExactGelu(OnnxGraph g, OnnxValue x, IReadOnlyList<int>? shape)
    {
        var erf = g.Node("Erf", [g.Node("Mul", [x, g.Scalar("inv_sqrt2", 0.70710678f)])]);
        return g.Node("Mul", [g.Node("Mul", [x, g.Node("Add", [erf, g.Scalar("one", 1f)])]), g.Scalar("half", 0.5f)], shape);
    }

    // ONNX LSTM/GRU with the time-major layout: X [T, N, I] → Y [T, D, N, H], Y_h [D, N, H] for D directions, one node per
    // layer. Weights are regrouped from Idrak's [I, G·H] (gate blocks in our order) to ONNX's [D, G·H, I] (gate blocks in
    // ONNX's order); the bias goes into the input bias and a GRU's candidate bias kept apart into the recurrent one (the
    // reset gate scales it, linear_before_reset = 1). Two directions are read as PyTorch writes them: Y transposed to
    // [T, N, D, H] and reshaped to [T, N, D·H]; the last states Y_h to [N, D·H].
    // `lastGateAt` is where our last gate (the candidate) stands in ONNX's order: the recurrent bias kept apart goes there.
    private static OnnxValue Recurrent(OnnxGraph g, string op, RecurrentModule rnn, int[] order, int lastGateAt, OnnxValue x, IReadOnlyList<int>? shape)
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
                    apart.ToArray().CopyTo(b, (d * 2 * gates + gates + lastGateAt) * h);                          // the last of our gates, in ONNX's order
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

    public static OnnxValue Conv(OnnxGraph g, Conv2d conv, OnnxValue x, IReadOnlyList<int>? shape)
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

        return g.Node("Conv", [x, g.Constant("conv_w", conv.Weight.ToArray(), conv.OutChannels, conv.InChannels / conv.Groups, conv.KernelHeight, conv.KernelWidth),
            conv.Bias is null ? null : Weights(g, "conv_b", conv.Bias)], shape, [.. attributes]);
    }

    private static OnnxAttribute[] Window(int kh, int kw, int sh, int sw, int ph, int pw, int pb, int pr, bool ceilMode) =>
    [
        OnnxAttribute.Of("kernel_shape", [kh, kw]), OnnxAttribute.Of("strides", [sh, sw]), OnnxAttribute.Of("pads", [ph, pw, pb, pr]),
        .. ceilMode ? [OnnxAttribute.Of("ceil_mode", 1L)] : Array.Empty<OnnxAttribute>(),
    ];

    public static OnnxValue ConvTranspose(OnnxGraph g, ConvTranspose2d conv, OnnxValue x, IReadOnlyList<int>? shape)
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

        return g.Node("ConvTranspose", [x, g.Constant("convt_w", conv.Weight.ToArray(), conv.InChannels, conv.OutChannels / conv.Groups, conv.KernelHeight, conv.KernelWidth),
            conv.Bias is null ? null : Weights(g, "convt_b", conv.Bias)], shape, [.. attributes]);
    }

    // Resize (opset 13 and later): scales [1, 1, h, w] for a scale factor; for a fixed size, the sizes [N, C, h, w] with N
    // and C read from the input's shape (the batch stays dynamic), as PyTorch exports it.
    public static OnnxValue Resize(OnnxGraph g, Upsample up, OnnxValue x, IReadOnlyList<int>? shape)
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
    public static OnnxValue GroupNorm(OnnxGraph g, GroupNorm norm, OnnxValue x, IReadOnlyList<int>? shape)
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

    // ------------------------------------------------------------------ the builder's lambdas

    // The builder's lambdas by the name the builder gives them: a fixed switch over its own names. Another name is not
    // registered: the export's own translator for it (OnnxExporter.Lambda) is asked before this.
    public static OnnxValue Lambda(OnnxGraph g, Layers.Lambda lambda, OnnxValue x, IReadOnlyList<int> shape)
    {
        string name = ((INamedLambda)lambda).Name;
        OnnxTranslator<Module>? translate = name switch
        {
            "MeanOverTime" => OnnxExport.MeanOverTime,
            "FirstStep" => OnnxExport.FirstStep,
            "LastStep" => OnnxExport.LastStep,
            "Reshape" => OnnxExport.Reshape,
            "ColumnsToSequence" => OnnxExport.ColumnsToSequence,
            _ => null,
        };
        return translate is not null ? translate(g, lambda, x, shape)
            : throw new NotSupportedException($"The lambda '{name}' is not registered for ONNX (the builder's are MeanOverTime, FirstStep, LastStep, Reshape and "
                + $"ColumnsToSequence): give the export a translator for it with Lambda(\"{name}\", ...).");
    }
}
