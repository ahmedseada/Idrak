// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Layers.Abstractions;

namespace Idrak.Audio.Plugins.IdrakAudio;

/// <summary>
/// The IdrakAudio encoder and CTC head: log-mel features [batch, frames, mels] through <see cref="IdrakAudioConfig.SubsampleLayers"/>
/// convolutions of (1, k) stride (1, 2) over time with the mels as channels (each output past an utterance's frames set
/// to zero, so a batch gives each utterance what it gives alone), sinusoidal positions, pre-norm blocks whose attention
/// sees each utterance's own steps (one key range per utterance, through the library's span attention), a final layer
/// normalization and a linear head to the classes: [batch, steps, classes] logits.
/// </summary>
public sealed class IdrakAudioEncoder : Module
{
    // The batch the blocks are running on (its key ranges and its padding), set per pass on the calling thread; a block
    // recomputed in the backward pass (activation checkpointing) reads the same, since the backward runs on that thread
    // before the next pass sets another.
    [ThreadStatic]
    private static SequenceBatch? t_layout;

    private readonly Conv2d[] _subsample;
    private readonly IdrakAudioBlock[] _blocks;
    private readonly LayerNorm _norm;
    private readonly Linear? _head;
    private readonly Lock _gate = new();
    private readonly List<Tensor> _tables = [];
    private Tensor? _positions;

    internal IdrakAudioEncoder(IdrakAudioConfig config, IdrakAudioWeights weights)
    {
        Config = config;
        int d = config.Dim, k = config.SubsampleKernel;
        _subsample = new Conv2d[config.SubsampleLayers];
        for (int i = 0; i < _subsample.Length; i++)
        {
            int inputs = i == 0 ? config.Mels : d;
            _subsample[i] = Conv2d.FromWeights(weights.Convolution($"subsample.{i}.weight", d, inputs, k), weights.Bias($"subsample.{i}.bias", d),
                (1, k), (1, 2), (0, k / 2));
            _subsample[i].Name = $"subsample.{i}";
        }

        _blocks = new IdrakAudioBlock[config.Layers];
        for (int i = 0; i < _blocks.Length; i++)
        {
            _blocks[i] = new IdrakAudioBlock(config, weights, $"layers.{i}.");
        }

        int width = config.SubsampleLayers == 0 ? config.Mels : d;
        if (width != d)
        {
            throw new InvalidDataException($"Without a subsampler the features ({config.Mels} mels) are the blocks' input; give dim {config.Mels} or a subsampler.");
        }

        _norm = weights.Norm("norm", d, config.NormEpsilon);
        _norm.Name = "norm";
        if (config.Task == IdrakAudioFamily.CtcTask)
        {
            _head = weights.Linear("head", d, config.Classes);                // the other tasks read the normed states
            _head.Name = "head";
        }
    }

    /// <summary>The settings it was built for.</summary>
    public IdrakAudioConfig Config { get; }

    internal static SequenceBatch Layout => t_layout ?? throw new InvalidOperationException("An IdrakAudio block runs inside its encoder's pass.");

    // Sets the layout the blocks read (another stack of blocks, the synthesizer's): left set after its pass, as Run leaves it.
    internal static void Use(SequenceBatch layout) => t_layout = layout;

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _head is null ? [.. _subsample, .. _blocks, _norm] : [.. _subsample, .. _blocks, _norm, _head];

    /// <summary>Every utterance of <paramref name="input"/> [batch, frames, mels] taken as all frames.</summary>
    protected override Tensor ForwardCore(Tensor input) => Run(input, null, checkpointing: false);

    /// <summary>
    /// The logits of features [batch, frames, mels] whose utterance n has <paramref name="frames"/>[n] frames (all when
    /// null), zeros after them: [batch, steps, classes]; a "seq2seq" encoder's normed states [batch, steps, dim].
    /// </summary>
    public Tensor Run(Tensor features, IReadOnlyList<int>? frames, bool checkpointing)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (features.Rank != 3 || features.Shape[2] != Config.Mels)
        {
            throw new ArgumentException($"The IdrakAudio encoder takes features [batch, frames, {Config.Mels}], got {Tensor.FormatShape(features.Shape)}.");
        }

        int n = features.Shape[0], t = features.Shape[1], d = Config.Dim, k = Config.SubsampleKernel;
        var steps = new int[n];
        for (int i = 0; i < n; i++)
        {
            steps[i] = frames is null ? t : frames[i];
            if ((uint)steps[i] > (uint)t)
            {
                throw new ArgumentException($"Utterance {i} has {steps[i]} frames; the batch holds {t}.");
            }
        }

        Tensor x;
        if (_subsample.Length == 0)
        {
            x = features;
        }
        else
        {
            x = features.Permute(0, 2, 1).Reshape(n, Config.Mels, 1, t);       // [n, mels, 1, t]: the mels as channels
            for (int s = 0; s < _subsample.Length; s++)
            {
                x = Activate(_subsample[s].Forward(x));                       // [n, d, 1, t']
                t = x.Shape[3];
                for (int i = 0; i < n; i++)
                {
                    steps[i] = (steps[i] + 2 * (k / 2) - k) / 2 + 1;
                }

                var rows = x.Reshape(n, d, t).Permute(0, 2, 1);                 // [n, t', d]
                if (steps.Any(v => v < t))
                {
                    rows = rows.GroupAffine(SequenceBatch.RowMask(steps, t, x.Device), null, n * t, d);    // padding zeroed: the next convolution reads zeros there
                }

                x = s + 1 < _subsample.Length ? rows.Permute(0, 2, 1).Reshape(n, d, 1, t) : rows;
            }
        }

        if (Config.Positions == "sinusoidal")
        {
            x = x + Positions(t, x.Device);
        }

        // Left set after the pass: a checkpointed block runs again in the backward pass, after this returns.
        t_layout = new SequenceBatch(n, t, steps, x.Device);
        foreach (var block in _blocks)
        {
            x = checkpointing && IsTraining ? block.ForwardCheckpointed(x) : block.Forward(x);
        }

        var normed = _norm.Forward(x);
        return _head is null ? normed : _head.Forward(normed);
    }

    internal Tensor Activate(Tensor x) => Config.Activation == "gelu" ? ExactGELU.Apply(x) : x.Gelu();

    // sin(p / 10000^(2⌊i/2⌋/d)) at even i, cos at odd, [t, d]: built for twice the longest length asked so far and narrowed;
    // a table outgrown stays alive until Dispose (another thread may be reading it), so tables are made a few times at most.
    private Tensor Positions(int t, Device device)
    {
        Tensor table;
        lock (_gate)
        {
            if (_positions is null || _positions.Shape[0] < t || _positions.Device != device)
            {
                int d = Config.Dim, rows = Math.Max(t, 2 * (_positions?.Shape[0] ?? 0));
                var values = new float[rows * d];
                for (int p = 0; p < rows; p++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        double angle = p / PortableMath.Pow(10000, 2 * (i / 2) / (double)d);
                        values[p * d + i] = (float)(i % 2 == 0 ? PortableMath.Sin(angle) : PortableMath.Cos(angle));
                    }
                }

                _positions = CreateBuffer(values, [rows, d], device);
                _tables.Add(_positions);
            }

            table = _positions;
        }

        return table.Shape[0] == t ? table : table.Narrow(0, 0, t);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers() => _positions is null ? base.Buffers() : [_positions, .. base.Buffers()];

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        Release();
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        Release();
        base.Dispose();
    }

    private void Release()
    {
        lock (_gate)
        {
            _tables.ForEach(t => t.Dispose());
            _tables.Clear();
            _positions = null;
        }
    }

    /// <inheritdoc />
    public override string ToString() => $"IdrakAudioEncoder(dim {Config.Dim}, {Config.Layers} blocks{(_head is null ? "" : $", {Config.Classes} classes")})";
}

/// <summary>
/// One pre-norm IdrakAudio block over [batch, steps, dim]: the library's <see cref="ConformerBlock"/> with one whole
/// feed-forward and no output normalization. x + Attention(LayerNorm(x)) with each utterance's queries seeing its own steps
/// only ("plain" attention, one joined projection); then, with <see cref="IdrakAudioConfig.ConvolutionModule"/>,
/// x + Convolution(LayerNorm(x)) (pointwise to 2 · dim, GLU, padding zeroed, a depthwise (1, k) convolution over time,
/// LayerNorm, SiLU, pointwise); then x + FeedForward(LayerNorm(x)). It holds the block under the checkpoint's own names.
/// </summary>
public sealed class IdrakAudioBlock : Module
{
    private readonly ConformerBlock _block;
    private readonly Module[] _children;

    internal IdrakAudioBlock(IdrakAudioConfig config, IdrakAudioWeights weights, string prefix)
    {
        _block = new ConformerBlock(new Parts(weights, prefix), new ConformerSettings
        {
            Width = config.Dim,
            Heads = config.Heads,
            FeedForward = config.FfnDim,
            FeedForwards = 1,
            Activation = config.Activation == "gelu" ? "gelu" : "gelu_new",      // exact, else the tanh form
            Attention = SequenceAttentions.Plain,
            JoinedProjections = true,
            Kernel = config.ConvolutionModule ? config.ConvolutionKernel : 0,
            ConvolutionNorm = ConformerSettings.LayerNormalization,
            OutputNorm = false,
            NormEpsilon = config.NormEpsilon,
            Dropout = config.Dropout,
        });
        _children = [.. _block.Children().SelectMany(c => c is SequenceAttention ? c.Children() : [c])];
        Name = prefix.TrimEnd('.');
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _children;

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => _block.Forward(input, IdrakAudioEncoder.Layout);

    /// <inheritdoc />
    public override string ToString() => $"IdrakAudioBlock(dim {_block.Settings.Width}{(_block.Settings.Kernel == 0 ? "" : ", convolution module")})";

    // The shared block's parts under this model's checkpoint names.
    private sealed class Parts(IdrakAudioWeights weights, string prefix) : ILayerParts
    {
        public Device Device => weights.Device;

        private string Name(string role) => prefix + role switch
        {
            "norm_self_att" => "norm1",
            "self_attn.qkv_proj" => "self_attn.in_proj",
            "self_attn.o_proj" => "self_attn.out_proj",
            "norm_conv" => "conv_norm",
            "conv.pointwise_conv1" => "conv.pointwise1",
            "conv.depthwise_conv" => "conv.depthwise",
            "conv.norm" => "conv.depthwise_norm",
            "conv.pointwise_conv2" => "conv.pointwise2",
            "norm_feed_forward2" => "norm2",
            "feed_forward2.linear1" => "linear1",
            "feed_forward2.linear2" => "linear2",
            _ => throw new NotSupportedException($"An IdrakAudio block has no part '{role}'."),
        };

        public Linear Linear(string name, int inputs, int outputs, bool bias)
        {
            string stored = Name(name);
            return name == "self_attn.qkv_proj" ? weights.Linear(stored, inputs, outputs, weightName: stored + "_weight", biasName: stored + "_bias") : weights.Linear(stored, inputs, outputs);
        }

        public Conv2d Depthwise(string name, int channels, int kernel, int padding, bool bias)
        {
            string stored = Name(name);
            return Conv2d.FromWeights(weights.Convolution(stored + ".weight", channels, 1, kernel), weights.Bias(stored + ".bias", channels), (1, kernel), (1, 1), (0, padding), groups: channels);
        }

        public LayerNorm Norm(string name, int features, float epsilon) => weights.Norm(Name(name), features, epsilon);

        public BatchNorm BatchNorm(string name, int channels, float momentum, float epsilon) => throw new NotSupportedException("An IdrakAudio block normalizes its layers, not its batch.");

        public Tensor Parameter(string name, int[] shape, Func<float[]> initial) => throw new NotSupportedException($"An IdrakAudio block has no parameter '{name}'.");
    }
}
