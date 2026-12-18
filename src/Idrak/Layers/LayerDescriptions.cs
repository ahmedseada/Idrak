// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// The built-in layers' descriptions (<see cref="IDescribedLayer"/>): each layer's writer here, called by the layer's own
/// member, and the reader, a fixed switch over the library's type names, that makes a layer again from its description.
/// </summary>
internal static class LayerDescriptions
{
    /// <summary>The module's description, when it describes itself.</summary>
    /// <exception cref="NotSupportedException">It does not (not an <see cref="IDescribedLayer"/>).</exception>
    public static JsonObject Describe(Module module) => module is IDescribedLayer described ? described.Describe()
        : throw new NotSupportedException($"{module.GetType().Name} ({module.DisplayName}) cannot be described: it does not describe itself (IDescribedLayer).");

    /// <summary>A new layer from a description written by <see cref="Describe"/>, on <paramref name="device"/>.</summary>
    /// <exception cref="InvalidDataException">The description has no "type", or one that is not registered (the message names the library's).</exception>
    public static Module Create(JsonObject d, Device device)
    {
        string type = (string?)d["type"] ?? throw new InvalidDataException("The layer description has no \"type\".");
        return type switch
        {
            "linear" => new Linear(I(d, "in"), I(d, "out"), B(d, "bias"), device),
            "conv2d" => new Conv2d(I(d, "in"), I(d, "out"), P(d, "kernel"), P(d, "stride"), P(d, "padding"), d["dilation"] is null ? null : P(d, "dilation"),
                d["groups"] is null ? 1 : I(d, "groups"), B(d, "bias"), device),
            "batchnorm" => new BatchNorm(I(d, "channels"), F(d, "momentum"), F(d, "epsilon"), device),
            "layernorm" => new LayerNorm(I(d, "features"), F(d, "epsilon"), device),
            "embedding" => new Embedding(I(d, "vocabulary"), I(d, "dim"), device),
            "positional" => new PositionalEncoding(I(d, "maxLength"), I(d, "dim"), device),
            "attention" => new MultiHeadAttention(I(d, "dim"), I(d, "heads"), B(d, "causal"), 0f, device),
            "transformer" => new TransformerEncoderLayer(I(d, "dim"), I(d, "heads"), I(d, "ffDim"), 0f, B(d, "causal"), device)
            {
                Placement = NormsOf(d), Normalization = NormOf(d),
            },
            "lstm" => new LSTM(I(d, "in"), I(d, "hidden"), B(d, "sequences"), d["bidirectional"] is not null && B(d, "bidirectional"), d["layers"] is null ? 1 : I(d, "layers"), device),
            "gru" => new GRU(I(d, "in"), I(d, "hidden"), B(d, "sequences"), d["bidirectional"] is not null && B(d, "bidirectional"), d["layers"] is null ? 1 : I(d, "layers"),
                d["candidateBias"] is not null && B(d, "candidateBias"), device),
            "maxpool2d" => new MaxPool2d(P(d, "kernel"), P(d, "stride"), P(d, "padding"), d["ceilMode"] is not null && B(d, "ceilMode"), d["paddingEnd"] is null ? null : P(d, "paddingEnd")),
            "avgpool2d" => new AvgPool2d(P(d, "kernel"), P(d, "stride"), P(d, "padding"), B(d, "countIncludePad"), d["ceilMode"] is not null && B(d, "ceilMode"),
                d["paddingEnd"] is null ? null : P(d, "paddingEnd")),
            "adaptiveavgpool2d" => new AdaptiveAvgPool2d(P(d, "size")),
            "adaptivemaxpool2d" => new AdaptiveMaxPool2d(P(d, "size")),
            "convtranspose2d" => new ConvTranspose2d(I(d, "in"), I(d, "out"), P(d, "kernel"), P(d, "stride"), P(d, "padding"), P(d, "outputPadding"), P(d, "dilation"),
                I(d, "groups"), B(d, "bias"), device),
            "upsample" => UpsampleOf(d),
            "groupnorm" => new GroupNorm(I(d, "groups"), I(d, "channels"), F(d, "epsilon"), B(d, "affine"), device),
            "globalavgpool2d" => new GlobalAveragePool2d(),
            "flatten" => new Flatten(),
            "relu" => new ReLU(),
            "tanh" => new Tanh(),
            "sigmoid" => new Sigmoid(),
            "gelu" => new GELU(),
            "gelu_exact" => new ExactGELU(),
            "quick_gelu" => new QuickGELU(),
            "softmax" => new Softmax(),
            "dropout" => new Dropout(F(d, "p")),
            "sequential" => d["network"] is JsonObject network
                ? Network.FromJson(network).OnDevice(device).Build()
                : new Sequential([.. d["layers"]!.AsArray().Select(l => Create(l!.AsObject(), device))]),
            _ => throw new InvalidDataException($"The layer type '{type}' is not registered (the library's: {Types})."),
        };
    }

    private const string Types = "linear, conv2d, batchnorm, layernorm, embedding, positional, attention, transformer, lstm, gru, maxpool2d, avgpool2d, "
        + "adaptiveavgpool2d, adaptivemaxpool2d, convtranspose2d, upsample, groupnorm, globalavgpool2d, flatten, relu, tanh, sigmoid, gelu, gelu_exact, "
        + "quick_gelu, softmax, dropout, sequential";

    // ------------------------------------------------------------------ each layer's description

    public static JsonObject DescribeLinear(Linear l) => new() { ["type"] = "linear", ["in"] = l.InFeatures, ["out"] = l.OutFeatures, ["bias"] = l.Bias is not null };

    // A square layer is described with one number each; any other with (height, width) pairs, dilation and groups.
    public static JsonObject DescribeConv2d(Conv2d c)
    {
        var d = new JsonObject
        {
            ["type"] = "conv2d", ["in"] = c.InChannels, ["out"] = c.OutChannels, ["kernel"] = Pair(c.KernelHeight, c.KernelWidth),
            ["stride"] = Pair(c.StrideHeight, c.StrideWidth), ["padding"] = Pair(c.PaddingHeight, c.PaddingWidth), ["bias"] = c.Bias is not null,
        };
        if (c.DilationHeight != 1 || c.DilationWidth != 1)
        {
            d["dilation"] = Pair(c.DilationHeight, c.DilationWidth);
        }

        if (c.Groups != 1)
        {
            d["groups"] = c.Groups;
        }

        return d;
    }

    public static JsonObject DescribeBatchNorm(BatchNorm b) => new() { ["type"] = "batchnorm", ["channels"] = b.Channels, ["momentum"] = b.Momentum, ["epsilon"] = b.Epsilon };

    public static JsonObject DescribeLayerNorm(LayerNorm n) => new() { ["type"] = "layernorm", ["features"] = n.Features, ["epsilon"] = n.Epsilon };

    public static JsonObject DescribeEmbedding(Embedding e) => new() { ["type"] = "embedding", ["vocabulary"] = e.Vocabulary, ["dim"] = e.Dim };

    public static JsonObject DescribePositionalEncoding(PositionalEncoding p) => new() { ["type"] = "positional", ["maxLength"] = p.MaxLength, ["dim"] = p.Dim };

    public static JsonObject DescribeAttention(MultiHeadAttention a) => Plain(a)
        ? new() { ["type"] = "attention", ["dim"] = a.Dim, ["heads"] = a.Heads, ["causal"] = a.Causal }
        : throw new NotSupportedException("An attention layer with a score scale, a position bias or an inner width of its own cannot be described.");

    public static JsonObject DescribeTransformer(TransformerEncoderLayer t) => t.Children().ToList() is [_, MultiHeadAttention a, _, Linear ff, ..] && Plain(a)
        ? Normalized(Placed(new() { ["type"] = "transformer", ["dim"] = t.Dim, ["heads"] = a.Heads, ["ffDim"] = ff.OutFeatures, ["causal"] = a.Causal }, t.Placement), t.Normalization)
        : throw new NotSupportedException("A transformer layer without its standard sublayers cannot be described.");

    public static JsonObject DescribeLstm(LSTM r) => Recurrent("lstm", r, false);

    public static JsonObject DescribeGru(GRU r) => Recurrent("gru", r, r.CandidateBias);

    public static JsonObject DescribeMaxPool(MaxPool2d m) => Pooling(new()
    {
        ["type"] = "maxpool2d", ["kernel"] = Pair(m.KernelHeight, m.KernelWidth), ["stride"] = Pair(m.StrideHeight, m.StrideWidth),
        ["padding"] = Pair(m.PaddingHeight, m.PaddingWidth),
    }, m.PaddingHeight, m.PaddingWidth, m.PaddingBottom, m.PaddingRight, m.CeilMode);

    public static JsonObject DescribeAvgPool(AvgPool2d m) => Pooling(new()
    {
        ["type"] = "avgpool2d", ["kernel"] = Pair(m.KernelHeight, m.KernelWidth), ["stride"] = Pair(m.StrideHeight, m.StrideWidth),
        ["padding"] = Pair(m.PaddingHeight, m.PaddingWidth), ["countIncludePad"] = m.CountIncludePad,
    }, m.PaddingHeight, m.PaddingWidth, m.PaddingBottom, m.PaddingRight, m.CeilMode);

    public static JsonObject DescribeAdaptiveAvgPool(AdaptiveAvgPool2d m) => new() { ["type"] = "adaptiveavgpool2d", ["size"] = Pair(m.OutputHeight, m.OutputWidth) };

    public static JsonObject DescribeAdaptiveMaxPool(AdaptiveMaxPool2d m) => new() { ["type"] = "adaptivemaxpool2d", ["size"] = Pair(m.OutputHeight, m.OutputWidth) };

    public static JsonObject DescribeConvTranspose(ConvTranspose2d c) => new()
    {
        ["type"] = "convtranspose2d", ["in"] = c.InChannels, ["out"] = c.OutChannels, ["kernel"] = Pair(c.KernelHeight, c.KernelWidth),
        ["stride"] = Pair(c.StrideHeight, c.StrideWidth), ["padding"] = Pair(c.PaddingHeight, c.PaddingWidth),
        ["outputPadding"] = Pair(c.OutputPaddingHeight, c.OutputPaddingWidth), ["dilation"] = Pair(c.DilationHeight, c.DilationWidth), ["groups"] = c.Groups,
        ["bias"] = c.Bias is not null,
    };

    public static JsonObject DescribeUpsample(Upsample u)
    {
        var d = u.Size is { } size ? new JsonObject { ["type"] = "upsample", ["size"] = Pair(size.Height, size.Width) }
            : new JsonObject { ["type"] = "upsample", ["scale"] = new JsonArray(u.ScaleFactor!.Value.Height, u.ScaleFactor.Value.Width) };
        d["mode"] = u.Mode == InterpolationMode.Nearest ? "nearest" : "bilinear";
        d["alignCorners"] = u.AlignCorners;
        return d;
    }

    public static JsonObject DescribeGroupNorm(GroupNorm g) => new() { ["type"] = "groupnorm", ["groups"] = g.Groups, ["channels"] = g.Channels, ["epsilon"] = g.Epsilon, ["affine"] = g.Affine };

    public static JsonObject DescribePlain(string type) => new() { ["type"] = type };

    public static JsonObject DescribeDropout(Dropout d) => new() { ["type"] = "dropout", ["p"] = d.Probability };

    // A block: the network builder's description when it built the block (so its steps, lambdas included, survive),
    // otherwise each layer's own description.
    public static JsonObject DescribeSequential(Sequential s) => Network.ArchitectureOf(s) is { } network
        ? new() { ["type"] = "sequential", ["network"] = network }
        : new() { ["type"] = "sequential", ["layers"] = new JsonArray([.. s.Select(m => (JsonNode)Describe(m))]) };

    // ------------------------------------------------------------------ helpers

    private static Upsample UpsampleOf(JsonObject d)
    {
        var mode = (string)d["mode"]! == "bilinear" ? InterpolationMode.Bilinear : InterpolationMode.Nearest;
        return d["size"] is not null ? Upsample.ToSize(P(d, "size"), mode, B(d, "alignCorners"))
            : new Upsample(((float)d["scale"]![0]!, (float)d["scale"]![1]!), mode, B(d, "alignCorners"));
    }

    private static int I(JsonObject d, string key) => (int)d[key]!;

    private static float F(JsonObject d, string key) => (float)d[key]!;

    private static bool B(JsonObject d, string key) => (bool)d[key]!;

    private static (int Height, int Width) P(JsonObject d, string key) => d[key] is JsonArray pair ? ((int)pair[0]!, (int)pair[1]!) : (I(d, key), I(d, key));

    // A (height, width) pair: one number when both are equal (as square layers were always described), else [height, width].
    private static JsonNode Pair(int height, int width) => height == width ? JsonValue.Create(height) : new JsonArray(height, width);

    // A pooling layer's ceil mode and padding below and right, described only when they are not the defaults (so every
    // other pooling layer is described as before).
    private static JsonObject Pooling(JsonObject d, int top, int left, int bottom, int right, bool ceilMode)
    {
        if (bottom != top || right != left)
        {
            d["paddingEnd"] = Pair(bottom, right);
        }

        if (ceilMode)
        {
            d["ceilMode"] = true;
        }

        return d;
    }

    // A post-norm block says so ("norms": "after"); a pre-norm one is described as before.
    private static JsonObject Placed(JsonObject d, NormPlacement placement)
    {
        if (placement == NormPlacement.After)
        {
            d["norms"] = "after";
        }

        return d;
    }

    private static NormPlacement NormsOf(JsonObject d) => (string?)d["norms"] switch
    {
        null or "before" => NormPlacement.Before,
        "after" => NormPlacement.After,
        var other => throw new InvalidDataException($"A transformer layer's norms are \"before\" or \"after\"; got \"{other}\"."),
    };

    // A block of RMS norms says so ("norm": "rms"); one of LayerNorms is described as before.
    private static JsonObject Normalized(JsonObject d, BlockNormalization normalization)
    {
        if (normalization == BlockNormalization.RmsNorm)
        {
            d["norm"] = "rms";
        }

        return d;
    }

    private static BlockNormalization NormOf(JsonObject d) => (string?)d["norm"] switch
    {
        null or "layer" => BlockNormalization.LayerNorm,
        "rms" => BlockNormalization.RmsNorm,
        var other => throw new InvalidDataException($"A transformer layer's norm is \"layer\" or \"rms\"; got \"{other}\"."),
    };

    // An attention layer a description ("dim", "heads", "causal") rebuilds: the default score scale, no position bias, the
    // heads as wide as the model.
    private static bool Plain(MultiHeadAttention a) =>
        a.PositionBias is null && a.Inner == a.Dim && BitConverter.SingleToInt32Bits(a.ScoreScale) == BitConverter.SingleToInt32Bits(1f / MathF.Sqrt(a.HeadDim));

    // One direction and one layer are described as before; more with "bidirectional" and "layers".
    private static JsonObject Recurrent(string type, RecurrentModule r, bool candidateBias)
    {
        var d = new JsonObject { ["type"] = type, ["in"] = r.InputSize, ["hidden"] = r.HiddenSize, ["sequences"] = r.ReturnSequences };
        if (r.Bidirectional || r.Layers > 1 || candidateBias)
        {
            d["bidirectional"] = r.Bidirectional;
            d["layers"] = r.Layers;
        }

        if (candidateBias)
        {
            d["candidateBias"] = true;
        }

        return d;
    }
}
