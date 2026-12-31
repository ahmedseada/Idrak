// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>What a <see cref="StyleNorm"/> normalizes over.</summary>
public enum StyleNormForm
{
    /// <summary>Each step's features (a layer normalization): [batch, steps, features].</summary>
    Layer,

    /// <summary>Each channel over its sequence's steps (an instance normalization): [batch, channels, steps].</summary>
    Instance,
}

/// <summary>
/// A normalization whose scale and shift come from a style vector and not from weights of its own (adaptive layer and
/// instance normalization): a projection of the style gives each sequence a scale γ and a shift β for each feature, and the
/// output is (1 + γ) · normalized(x) + β. With a padded batch the instance form's statistics are over each sequence's own
/// steps, so a sequence gives the same alone and in the batch; the padding's output is zero there.
/// </summary>
public sealed class StyleNorm : Module
{
    private readonly Linear _style;
    private readonly Tensor? _one, _zero;                                         // the layer form's normalization has no weights of its own

    /// <summary>A normalization of <paramref name="features"/> by styles of <paramref name="style"/> values, its projection ("fc") from <paramref name="parts"/>.</summary>
    /// <param name="parts">Where the projection comes from.</param>
    /// <param name="form">What is normalized over.</param>
    /// <param name="features">The features (or channels).</param>
    /// <param name="style">The style vector's values.</param>
    /// <param name="epsilon">Added to the variance.</param>
    /// <param name="name">The projection's role.</param>
    public StyleNorm(ILayerParts parts, StyleNormForm form, int features, int style, float epsilon = 1e-5f, string name = "fc")
    {
        ArgumentNullException.ThrowIfNull(parts);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(features);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(style);
        (Form, Features, Style, Epsilon) = (form, features, style, epsilon);
        _style = parts.Linear(name, style, 2 * features, true);
        if (form == StyleNormForm.Layer)
        {
            var ones = new float[features];
            ones.AsSpan().Fill(1f);
            _one = CreateBuffer(ones, [features], parts.Device);
            _zero = CreateBuffer(new float[features], [features], parts.Device);
        }
    }

    /// <summary>What it normalizes over.</summary>
    public StyleNormForm Form { get; }

    /// <summary>The features (or channels).</summary>
    public int Features { get; }

    /// <summary>The style vector's values.</summary>
    public int Style { get; }

    /// <summary>Added to the variance.</summary>
    public float Epsilon { get; }

    /// <summary>
    /// <paramref name="x"/> normalized and scaled and shifted by <paramref name="style"/> [batch, <see cref="Style"/>]:
    /// [batch, steps, features] in the layer form, [batch, channels, steps] in the instance form, whose statistics are over the
    /// steps <paramref name="batch"/> gives each sequence (null: every step).
    /// </summary>
    public Tensor Forward(Tensor x, Tensor style, SequenceBatch? batch = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(style);
        int n = x.Shape[0], features = Form == StyleNormForm.Layer ? 2 : 1;
        if (x.Rank != 3 || x.Shape[features] != Features || style.Rank != 2 || style.Shape[0] != n || style.Shape[1] != Style)
        {
            throw new ArgumentException($"The {(Form == StyleNormForm.Layer ? $"layer form takes [batch, steps, {Features}]" : $"instance form takes [batch, {Features}, steps]")} "
                + $"and styles [batch, {Style}]; got {Tensor.FormatShape(x.Shape)} and {Tensor.FormatShape(style.Shape)}.");
        }

        int t = x.Shape[3 - features], c = Features;
        if (batch is not null && !batch.Matches(n, t))
        {
            throw new ArgumentException($"The batch describes [{batch.Batch}, {batch.Steps}] steps; the input has [{n}, {t}].", nameof(batch));
        }

        var made = _style.Forward(style);                                        // [n, 2c]: γ, then β
        var scale = made.Narrow(1, 0, c) + 1f;
        var shift = made.Narrow(1, c, c);
        if (Form == StyleNormForm.Layer)
        {
            var normalized = Autograd.IsEnabled ? x.LayerNormTrain(_one!, _zero!, Epsilon) : x.LayerNormFused(_one!, _zero!, Epsilon);
            return n == 1 ? normalized.GroupAffine(scale.Reshape(c), shift.Reshape(c), c, 1)
                : normalized * scale.Reshape(n, 1, c).Expand(n, t, c) + shift.Reshape(n, 1, c).Expand(n, t, c);
        }

        if (batch is null || batch.Full)
        {
            // Each channel of each sequence is one run of steps: the batch normalization's kernels, one group a run.
            var normalized = x.Normalize(1, n * c, t, Epsilon, out var mean, out var variance);
            mean.Dispose();
            variance.Dispose();
            return normalized.GroupAffine(scale.Reshape(n * c), shift.Reshape(n * c), n * c, t);
        }

        // The statistics of each sequence's own steps: sums over the kept steps by their count.
        var counts = new float[n];
        for (int i = 0; i < n; i++)
        {
            counts[i] = 1f / Math.Max(1, batch.Lengths[i]);
        }

        var share = Tensor.From(counts, [n], x.Device);
        var steps = batch.Rows!.Reshape(n, 1, t).Expand(n, c, t).Contiguous();
        var average = (x * steps).Sum(2).GroupAffine(share, null, n, c);          // [n, c]
        var centred = x.GroupAffine(null, average.Reshape(n * c) * -1f, n * c, t) * steps;
        var spread = (centred.Square().Sum(2).GroupAffine(share, null, n, c) + Epsilon).Pow(-0.5f);
        return centred.GroupAffine((spread * scale).Reshape(n * c), shift.Reshape(n * c), n * c, t) * steps;
    }

    /// <inheritdoc />
    /// <remarks>Not callable without a style (<see cref="Forward(Tensor, Tensor, SequenceBatch?)"/>).</remarks>
    protected override Tensor ForwardCore(Tensor input) => throw new NotSupportedException("A style normalization needs the style vector: Forward(x, style).");

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [_style];

    /// <inheritdoc />
    public override void Dispose()
    {
        _one?.Dispose();
        _zero?.Dispose();
        base.Dispose();
    }

    /// <inheritdoc />
    protected override void MoveTo(Device device) => throw new NotSupportedException("The normalization is built on its device.");

    /// <inheritdoc />
    public override string ToString() => $"StyleNorm({(Form == StyleNormForm.Layer ? "layer" : "instance")}, {Features} by {Style})";
}
