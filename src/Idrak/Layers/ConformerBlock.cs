// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>The choices of a <see cref="ConformerBlock"/>. The defaults are the block of the paper (Gulati et al. 2020).</summary>
public sealed record ConformerSettings
{
    /// <summary>"batch": the convolution module's normalization is a batch normalization (the paper's).</summary>
    public const string BatchNormalization = "batch";

    /// <summary>"layer": the convolution module's normalization is a layer normalization (independent of the batch).</summary>
    public const string LayerNormalization = "layer";

    /// <summary>The features of each step.</summary>
    public required int Width { get; init; }

    /// <summary>The attention's heads.</summary>
    public required int Heads { get; init; }

    /// <summary>The feed-forward modules' inner width.</summary>
    public required int FeedForward { get; init; }

    /// <summary>The feed-forward modules: 2 (one before the attention and one at the end) or 1 (at the end).</summary>
    public int FeedForwards { get; init; } = 2;

    /// <summary>What a feed-forward module's output is scaled by: null for ½ with two of them and 1 with one.</summary>
    public float? FeedForwardScale { get; init; }

    /// <summary>The feed-forward modules' activation, one of <see cref="ConvolutionalFeedForward.Activations"/>.</summary>
    public string Activation { get; init; } = "silu";

    /// <summary>The kind of attention, by its name in <see cref="SequenceAttentions"/>.</summary>
    public string Attention { get; init; } = SequenceAttentions.Relative;

    /// <summary>The attention's queries, keys and values from one projection (<see cref="SequenceAttentionRequest.Joined"/>).</summary>
    public bool JoinedProjections { get; init; }

    /// <summary>The steps before its own a step attends to, or null for all.</summary>
    public int? LeftContext { get; init; }

    /// <summary>The steps after its own a step attends to, or null for all.</summary>
    public int? RightContext { get; init; }

    /// <summary>The queries scored at once (<see cref="SequenceAttentionRequest.RowsAtOnce"/>; 0: as many as fit).</summary>
    public int RowsAtOnce { get; init; }

    /// <summary>The convolution module's taps over time; 0 leaves the module out.</summary>
    public int Kernel { get; init; } = 31;

    /// <summary>The convolution reads the step and those before it only (its padding all in front).</summary>
    public bool CausalConvolution { get; init; }

    /// <summary>The convolution module's normalization after its taps: <see cref="BatchNormalization"/> or <see cref="LayerNormalization"/>.</summary>
    public string ConvolutionNorm { get; init; } = BatchNormalization;

    /// <summary>The convolution module's activation, one of <see cref="ConvolutionalFeedForward.Activations"/>.</summary>
    public string ConvolutionActivation { get; init; } = "silu";

    /// <summary>Whether the feed-forward modules' layers have a bias.</summary>
    public bool Bias { get; init; } = true;

    /// <summary>Whether the attention's projections have a bias.</summary>
    public bool AttentionBias { get; init; } = true;

    /// <summary>Whether the convolution module's layers have a bias.</summary>
    public bool ConvolutionBias { get; init; } = true;

    /// <summary>Whether the block's output is normalized.</summary>
    public bool OutputNorm { get; init; } = true;

    /// <summary>Added to the variance in every normalization.</summary>
    public float NormEpsilon { get; init; } = 1e-5f;

    /// <summary>The share of a new batch in a batch normalization's running statistics.</summary>
    public float NormMomentum { get; init; } = 0.1f;

    /// <summary>Dropout on each module's output in training.</summary>
    public float Dropout { get; init; }

    /// <summary>Dropout after the feed-forward modules' activation in training.</summary>
    public float ActivationDropout { get; init; }

    /// <summary>Dropout on the attention weights in training.</summary>
    public float AttentionDropout { get; init; }

    /// <summary>Checks the choices against each other.</summary>
    /// <exception cref="ArgumentException">One does not fit; the message names it.</exception>
    public void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(Heads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(FeedForward);
        ArgumentOutOfRangeException.ThrowIfNegative(Kernel);
        if (FeedForwards is not (1 or 2))
        {
            throw new ArgumentException($"A Conformer block has 1 or 2 feed-forward modules, not {FeedForwards}.", nameof(FeedForwards));
        }

        if (ConvolutionNorm is not (BatchNormalization or LayerNormalization))
        {
            throw new ArgumentException($"A Conformer block's convolution normalization is '{BatchNormalization}' or '{LayerNormalization}', not '{ConvolutionNorm}'.", nameof(ConvolutionNorm));
        }
    }
}

/// <summary>
/// A Conformer block (Gulati et al. 2020) over [batch, steps, width], each module reading a layer normalization of what it is
/// added to: x + ½ FeedForward(x) (with two feed-forward modules), x + Attention(x), x + Convolution(x) (pointwise to twice
/// the width, GLU, the padding set to zero, a depthwise convolution over time, a normalization, the activation, pointwise),
/// x + ½ FeedForward(x) (whole with one), and a layer normalization of the result. Every choice is in
/// <see cref="ConformerSettings"/>; the attention is of the kind it names (<see cref="SequenceAttentions"/>).
/// <para>
/// The parts' roles, in the order they are asked for (<see cref="ILayerParts"/>): "norm_feed_forward1",
/// "feed_forward1.linear1", "feed_forward1.linear2", "norm_self_att", "self_attn.…", "norm_conv", "conv.pointwise_conv1",
/// "conv.depthwise_conv", "conv.norm", "conv.pointwise_conv2", "norm_feed_forward2", "feed_forward2.linear1",
/// "feed_forward2.linear2", "norm_out".
/// </para>
/// </summary>
public sealed class ConformerBlock : Module
{
    private readonly FeedForwardModule? _first;
    private readonly FeedForwardModule _last;
    private readonly LayerNorm _attentionNorm;
    private readonly LayerNorm? _convolutionNorm, _outputNorm;
    private readonly Linear? _pointwise1, _pointwise2;
    private readonly Conv2d? _depthwise;
    private readonly Module? _depthwiseNorm;
    private readonly Func<Tensor, Tensor> _convolutionActivation;
    private readonly Dropout? _dropout;
    private readonly int _padBefore, _padAfter;

    /// <summary>The block of <paramref name="settings"/>, its parts from <paramref name="parts"/>.</summary>
    /// <param name="parts">Where the parts come from: <see cref="NewLayerParts"/> or <see cref="StoredLayerParts"/>.</param>
    /// <param name="settings">The choices.</param>
    /// <param name="offsets">The encoded distances the blocks of an encoder share (null: this block's own). Not owned.</param>
    /// <exception cref="ArgumentException">A setting does not fit.</exception>
    /// <exception cref="NotRegisteredException">The attention is not registered.</exception>
    public ConformerBlock(ILayerParts parts, ConformerSettings settings, RelativeOffsets? offsets = null)
    {
        ArgumentNullException.ThrowIfNull(parts);
        ArgumentNullException.ThrowIfNull(settings);
        settings.Validate();
        Settings = settings;
        int d = settings.Width, k = settings.Kernel;
        float scale = settings.FeedForwardScale ?? (settings.FeedForwards == 2 ? 0.5f : 1f);
        _first = settings.FeedForwards == 2 ? new FeedForwardModule(parts, settings, "1", scale) : null;
        _attentionNorm = parts.Norm("norm_self_att", d, settings.NormEpsilon);
        Attention = SequenceAttentions.Get(settings.Attention).Create(new SequenceAttentionRequest
        {
            Parts = parts,
            Name = "self_attn",
            Width = d,
            Heads = settings.Heads,
            Bias = settings.AttentionBias,
            Joined = settings.JoinedProjections,
            Dropout = settings.AttentionDropout,
            LeftContext = settings.LeftContext,
            RightContext = settings.RightContext,
            RowsAtOnce = settings.RowsAtOnce,
            Offsets = offsets,
        });
        _convolutionActivation = ConvolutionalFeedForward.Activation(settings.ConvolutionActivation);
        if (k > 0)
        {
            // An odd kernel is padded by the convolution, evenly; an even or a causal one here, more in front.
            bool even = k % 2 == 1 && !settings.CausalConvolution;
            (_padBefore, _padAfter) = even ? (0, 0) : settings.CausalConvolution ? (k - 1, 0) : (k / 2, (k - 1) / 2);
            _convolutionNorm = parts.Norm("norm_conv", d, settings.NormEpsilon);
            _pointwise1 = parts.Pointwise("conv.pointwise_conv1", d, 2 * d, settings.ConvolutionBias);
            _depthwise = parts.Depthwise("conv.depthwise_conv", d, k, even ? k / 2 : 0, settings.ConvolutionBias);
            _depthwiseNorm = settings.ConvolutionNorm == ConformerSettings.BatchNormalization
                ? parts.BatchNorm("conv.norm", d, settings.NormMomentum, settings.NormEpsilon) : parts.Norm("conv.norm", d, settings.NormEpsilon);
            _pointwise2 = parts.Pointwise("conv.pointwise_conv2", d, d, settings.ConvolutionBias);
        }

        _last = new FeedForwardModule(parts, settings, "2", scale);
        _outputNorm = settings.OutputNorm ? parts.Norm("norm_out", d, settings.NormEpsilon) : null;
        _dropout = settings.Dropout > 0 ? new Dropout(settings.Dropout) : null;
    }

    /// <summary>The choices it was built from.</summary>
    public ConformerSettings Settings { get; }

    /// <summary>The block's attention.</summary>
    public SequenceAttention Attention { get; }

    /// <summary>
    /// The block's output for <paramref name="x"/> [batch, steps, width], the sequences <paramref name="batch"/> describes: a
    /// sequence gives what it gives alone, but for a batch normalization in training, whose statistics are the batch's.
    /// </summary>
    public Tensor Forward(Tensor x, SequenceBatch batch)
    {
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(batch);
        if (x.Rank != 3 || x.Shape[2] != Settings.Width || !batch.Matches(x.Shape[0], x.Shape[1]))
        {
            throw new ArgumentException($"The Conformer block takes [{batch.Batch}, {batch.Steps}, {Settings.Width}], got {Tensor.FormatShape(x.Shape)}.", nameof(x));
        }

        if (_first is not null)
        {
            x = _first.AddTo(x, _dropout);
        }

        x = x + Drop(Attention.Forward(_attentionNorm.Forward(x), batch));
        if (_depthwise is not null)
        {
            x = x + Drop(Convolution(x, batch));
        }

        x = _last.AddTo(x, _dropout);
        return _outputNorm?.Forward(x) ?? x;
    }

    /// <summary>
    /// <see cref="Forward(Tensor, SequenceBatch)"/>, keeping only its output for the backward pass, which runs the block again
    /// (<see cref="Checkpointing.Checkpoint"/>): <paramref name="batch"/> stays undisposed until then.
    /// </summary>
    public Tensor ForwardCheckpointed(Tensor x, SequenceBatch batch) => Checkpointing.Checkpoint(input => Forward(input, batch), x);

    private Tensor Convolution(Tensor x, SequenceBatch batch)
    {
        int n = x.Shape[0], t = x.Shape[1], d = Settings.Width;
        var h = _pointwise1!.Forward(_convolutionNorm!.Forward(x));              // [n, t, 2d]
        h = h.Narrow(2, 0, d) * h.Narrow(2, d, d).Sigmoid();                    // GLU
        var columns = batch.Keep(h).Permute(0, 2, 1).Reshape(n, d, 1, t);        // the taps read no other sequence's padding
        if (_padBefore + _padAfter > 0)
        {
            columns = columns.Pad(-1, _padBefore, _padAfter);
        }

        h = _depthwise!.Forward(columns);
        h = _depthwiseNorm is BatchNorm
            ? _convolutionActivation(_depthwiseNorm.Forward(h)).Reshape(n, d, t).Permute(0, 2, 1)
            : _convolutionActivation(_depthwiseNorm!.Forward(h.Reshape(n, d, t).Permute(0, 2, 1)));
        return _pointwise2!.Forward(h);
    }

    private Tensor Drop(Tensor x) => _dropout is null ? x : _dropout.Forward(x);

    /// <inheritdoc />
    /// <remarks>Every step of every sequence taken as its own (nothing padded).</remarks>
    protected override Tensor ForwardCore(Tensor input)
    {
        if (input.Rank != 3)
        {
            throw new ArgumentException($"The Conformer block takes [batch, steps, {Settings.Width}], got {Tensor.FormatShape(input.Shape)}.", nameof(input));
        }

        using var batch = new SequenceBatch(input.Shape[0], input.Shape[1], null, input.Device);
        return Forward(input, batch);
    }

    /// <inheritdoc />
    /// <remarks>In the order they run.</remarks>
    public override IEnumerable<Module> Children()
    {
        var children = new List<Module>();
        if (_first is not null)
        {
            children.AddRange(_first.Layers);
        }

        children.Add(_attentionNorm);
        children.Add(Attention);
        if (_depthwise is not null)
        {
            children.AddRange([_convolutionNorm!, _pointwise1!, _depthwise, _depthwiseNorm!, _pointwise2!]);
        }

        children.AddRange(_last.Layers);
        if (_outputNorm is not null)
        {
            children.Add(_outputNorm);
        }

        if (_dropout is not null)
        {
            children.Add(_dropout);
        }

        return children;
    }

    /// <inheritdoc />
    public override string ToString() => $"ConformerBlock({Settings.Width}, {Settings.Attention} attention of {Settings.Heads} heads"
        + $"{(_depthwise is null ? "" : $", k{Settings.Kernel}")}, {Settings.FeedForwards} feed-forward)";

    // One feed-forward module: the normalization, the two layers and what its output is scaled by.
    private sealed class FeedForwardModule
    {
        private readonly LayerNorm _norm;
        private readonly Linear _expand, _project;
        private readonly Func<Tensor, Tensor> _activation;
        private readonly Dropout? _inner;
        private readonly float _scale;

        public FeedForwardModule(ILayerParts parts, ConformerSettings settings, string number, float scale)
        {
            _norm = parts.Norm("norm_feed_forward" + number, settings.Width, settings.NormEpsilon);
            _expand = parts.Linear($"feed_forward{number}.linear1", settings.Width, settings.FeedForward, settings.Bias);
            _project = parts.Linear($"feed_forward{number}.linear2", settings.FeedForward, settings.Width, settings.Bias);
            _activation = ConvolutionalFeedForward.Activation(settings.Activation);
            _inner = settings.ActivationDropout > 0 ? new Dropout(settings.ActivationDropout) : null;
            _scale = scale;
        }

        public IEnumerable<Module> Layers => _inner is null ? [_norm, _expand, _project] : [_norm, _expand, _inner, _project];

        public Tensor AddTo(Tensor x, Dropout? dropout)
        {
            var hidden = _activation(_expand.Forward(_norm.Forward(x)));
            var output = _project.Forward(_inner?.Forward(hidden) ?? hidden);
            output = dropout?.Forward(output) ?? output;
            return x + (_scale == 1f ? output : output * _scale);
        }
    }
}
