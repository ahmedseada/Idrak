// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// The prediction and joint networks of a transducer in their usual form, for the decoders of
/// <see cref="TransducerDecoders"/>: each label embedded and read by a recurrent layer from its kept states
/// (<see cref="RecurrentModule.Continue"/>), optionally projected; the joint network adds that to a step of the encoder's
/// output, applies an activation and gives the scores of the classes and the durations through one linear layer.
/// </summary>
public sealed class RecurrentTransducer : Module, ITransducerModel
{
    private readonly Func<Tensor, Tensor> _activation;
    private readonly int[] _durations;

    /// <summary>Over its layers; the module takes ownership.</summary>
    /// <param name="labels">The labels' embedding, the blank among them.</param>
    /// <param name="recurrent">The recurrent layer, one direction, reading the embedding's width.</param>
    /// <param name="projection">What the recurrent layer's output goes through, or null.</param>
    /// <param name="joint">The scores: from the joint width to the classes and, after them, the durations.</param>
    /// <param name="blank">The class that writes nothing.</param>
    /// <param name="durations">How many steps each duration class goes on; null for a transducer without durations.</param>
    /// <param name="activation">The joint network's activation, one of <see cref="ConvolutionalFeedForward.Activations"/> or "tanh".</param>
    /// <exception cref="ArgumentException">The layers do not fit together.</exception>
    public RecurrentTransducer(Embedding labels, RecurrentModule recurrent, Linear? projection, Linear joint, int blank, IReadOnlyList<int>? durations = null,
        string activation = "relu")
    {
        ArgumentNullException.ThrowIfNull(labels);
        ArgumentNullException.ThrowIfNull(recurrent);
        ArgumentNullException.ThrowIfNull(joint);
        _durations = [.. durations ?? []];
        int width = projection?.OutFeatures ?? recurrent.HiddenSize;
        if (recurrent.Bidirectional || recurrent.InputSize != labels.Dim || projection is not null && projection.InFeatures != recurrent.HiddenSize || joint.InFeatures != width
            || joint.OutFeatures <= _durations.Length || (uint)blank >= (uint)(joint.OutFeatures - _durations.Length))
        {
            throw new ArgumentException($"A transducer's networks fit together: an embedding of {labels.Dim} values read by a one-direction recurrent layer ({recurrent}), "
                + $"a projection of its {recurrent.HiddenSize} (here {projection?.ToString() ?? "none"}), and scores of {width} values for the blank {blank}, the classes and {_durations.Length} durations (here {joint}).");
        }

        (Labels, Recurrent, Projection, JointLayer, Blank) = (labels, recurrent, projection, joint, blank);
        _activation = activation == "tanh" ? x => x.Tanh() : ConvolutionalFeedForward.Activation(activation);
    }

    /// <summary>The labels' embedding.</summary>
    public Embedding Labels { get; }

    /// <summary>The recurrent layer.</summary>
    public RecurrentModule Recurrent { get; }

    /// <summary>What its output goes through, or null.</summary>
    public Linear? Projection { get; }

    /// <summary>The layer that gives the scores.</summary>
    public Linear JointLayer { get; }

    /// <inheritdoc />
    public int Classes => JointLayer.OutFeatures - _durations.Length;

    /// <inheritdoc />
    public int Blank { get; }

    /// <inheritdoc />
    public IReadOnlyList<int> Durations => _durations;

    /// <inheritdoc />
    public IReadOnlyList<Tensor> Start(int rows) => Recurrent.ZeroStates(rows);

    /// <inheritdoc />
    public TransducerPrediction Predict(ReadOnlySpan<int> labels, IReadOnlyList<Tensor> states)
    {
        var (output, after) = Recurrent.Continue(Labels.Forward(Tensor.Ids(labels, [labels.Length, 1], device: Labels.Weight.Device)), states);
        output = output.Reshape(labels.Length, Recurrent.HiddenSize);
        return new TransducerPrediction(Projection?.Forward(output) ?? output, after);
    }

    /// <inheritdoc />
    public Tensor Join(Tensor encoded, Tensor predicted)
    {
        ArgumentNullException.ThrowIfNull(encoded);
        ArgumentNullException.ThrowIfNull(predicted);
        int rows = encoded.Shape[0], steps = encoded.Shape[1], width = JointLayer.InFeatures;
        var sum = steps == 1 ? encoded.Reshape(rows, width) + predicted : encoded + predicted.Reshape(rows, 1, width).Expand(rows, steps, width);
        return JointLayer.Forward(_activation(sum)).Reshape(rows, steps, JointLayer.OutFeatures);
    }

    /// <inheritdoc />
    /// <remarks>Label ids [batch, labels] in, the prediction network's outputs [batch, labels, width] out, from its start.</remarks>
    protected override Tensor ForwardCore(Tensor input)
    {
        var output = Recurrent.Continue(Labels.Forward(input)).Output;
        return Projection?.Forward(output) ?? output;
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => Projection is null ? [Labels, Recurrent, JointLayer] : [Labels, Recurrent, Projection, JointLayer];

    /// <inheritdoc />
    public override string ToString() => $"RecurrentTransducer({Classes} classes{(_durations.Length == 0 ? "" : $", durations {string.Join("/", _durations)}")})";
}
