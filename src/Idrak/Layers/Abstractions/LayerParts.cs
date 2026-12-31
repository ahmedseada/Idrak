// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// Where a layer made of smaller ones takes them from: drawn new (<see cref="NewLayerParts"/>), or read from a checkpoint
/// under its names (<see cref="StoredLayerParts"/>). The layer asks for each part once, by its role ("self_attn.q_proj"),
/// in the order it runs them; whoever implements this decides what the role is called in a file, and keeps what it needs to
/// write the parts back.
/// </summary>
public interface ILayerParts
{
    /// <summary>Where the parts live.</summary>
    Device Device { get; }

    /// <summary>A linear layer, <paramref name="inputs"/> → <paramref name="outputs"/>.</summary>
    Linear Linear(string name, int inputs, int outputs, bool bias);

    /// <summary>A convolution of one tap (every step on its own) as a linear layer over the steps' features; a linear layer unless the parts are stored as filters.</summary>
    Linear Pointwise(string name, int inputs, int outputs, bool bias) => Linear(name, inputs, outputs, bias);

    /// <summary>A convolution over time of <paramref name="kernel"/> taps, each channel on its own, with <paramref name="padding"/> zeros a side: a (1, k) filter.</summary>
    Conv2d Depthwise(string name, int channels, int kernel, int padding, bool bias);

    /// <summary>A layer normalization over <paramref name="features"/>.</summary>
    LayerNorm Norm(string name, int features, float epsilon);

    /// <summary>A batch normalization over <paramref name="channels"/>.</summary>
    BatchNorm BatchNorm(string name, int channels, float momentum, float epsilon);

    /// <summary>A parameter of <paramref name="shape"/>; <paramref name="initial"/> gives a new one's values.</summary>
    Tensor Parameter(string name, int[] shape, Func<float[]> initial);
}

/// <summary>Parts drawn new, as each layer draws its own weights.</summary>
/// <param name="device">Where they live (<see cref="Device.Default"/> when null).</param>
/// <param name="random">Seed source for the weights.</param>
public sealed class NewLayerParts(Device? device = null, Random? random = null) : ILayerParts
{
    private readonly Random _random = random ?? Random.Shared;

    /// <inheritdoc />
    public Device Device { get; } = device ?? Device.Default;

    /// <inheritdoc />
    public Linear Linear(string name, int inputs, int outputs, bool bias) => new(inputs, outputs, bias, Device, _random);

    /// <inheritdoc />
    public Conv2d Depthwise(string name, int channels, int kernel, int padding, bool bias) =>
        new(channels, channels, (1, kernel), (1, 1), (0, padding), null, channels, bias, Device, _random);

    /// <inheritdoc />
    public LayerNorm Norm(string name, int features, float epsilon) => new(features, epsilon, Device);

    /// <inheritdoc />
    public BatchNorm BatchNorm(string name, int channels, float momentum, float epsilon) => new(channels, momentum, epsilon, Device);

    /// <inheritdoc />
    public Tensor Parameter(string name, int[] shape, Func<float[]> initial)
    {
        ArgumentNullException.ThrowIfNull(initial);
        return Tensor.Persistent(initial(), shape, Device, requiresGrad: true);
    }
}

/// <summary>
/// Parts read from a checkpoint (<see cref="StoredLayers"/>), each role under <paramref name="prefix"/> and, where the file
/// has another name for it, under what <paramref name="names"/> gives. The roles are the names the transformers library
/// stores ("self_attn.q_proj", "conv.pointwise_conv1", "norm_out"), so a checkpoint of its layout needs no names. Read to be
/// trained, the parts are listed in <see cref="StoredLayers.Trained"/>, a batch normalization's in <see cref="Normalizations"/>.
/// </summary>
/// <param name="stored">The checkpoint's layers.</param>
/// <param name="prefix">What every name starts with ("encoder.layers.0"), or empty.</param>
/// <param name="names">The file's name of a role (without the prefix), when it is not the role.</param>
public sealed class StoredLayerParts(StoredLayers stored, string prefix = "", Func<string, string>? names = null) : ILayerParts
{
    private readonly StoredLayers _stored = stored ?? throw new ArgumentNullException(nameof(stored));
    private readonly List<StoredParameter> _normalizations = [];

    /// <inheritdoc />
    public Device Device => _stored.Device;

    /// <summary>
    /// The batch normalizations read, with their names: scale, shift, running mean and running variance of each. A model
    /// read to be trained saves them beside <see cref="StoredLayers.Trained"/>.
    /// </summary>
    public IReadOnlyList<StoredParameter> Normalizations => _normalizations;

    private string Name(string role) => StoredLayers.Join(prefix, names?.Invoke(role) ?? role);

    /// <inheritdoc />
    public Linear Linear(string name, int inputs, int outputs, bool bias) => _stored.Linear(Name(name), inputs, outputs);

    /// <inheritdoc />
    /// <remarks>Stored as filters [out, in, 1] or as a matrix [out, in].</remarks>
    public Linear Pointwise(string name, int inputs, int outputs, bool bias)
    {
        string full = Name(name);
        return _stored.Shape(full + ".weight").Length == 3 ? _stored.ProjectionLinear(full, inputs, outputs) : _stored.Linear(full, inputs, outputs);
    }

    /// <inheritdoc />
    public Conv2d Depthwise(string name, int channels, int kernel, int padding, bool bias)
    {
        string full = Name(name);
        if (_stored.Trainable && _stored.WeightNormNames(full) is not null)
        {
            throw new NotSupportedException($"'{full}' is weight-normed: this layer trains plain filters; fold the weight norm into them first.");
        }

        return _stored.Conv(full, channels, channels, kernel, padding, groups: channels).Convolution;
    }

    /// <inheritdoc />
    public LayerNorm Norm(string name, int features, float epsilon) => _stored.Norm(Name(name), features, epsilon);

    /// <inheritdoc />
    public BatchNorm BatchNorm(string name, int channels, float momentum, float epsilon)
    {
        string full = Name(name);
        var norm = new BatchNorm(channels, momentum, epsilon, Device);
        Load("weight", norm.Gamma);
        Load("bias", norm.Beta);
        Load("running_mean", norm.RunningMean);
        Load("running_var", norm.RunningVariance);
        if (!_stored.Trainable)
        {
            norm.Gamma.RequiresGrad = false;
            norm.Beta.RequiresGrad = false;
        }

        return norm;

        void Load(string part, Tensor into)
        {
            string tensor = $"{full}.{part}";
            var values = _stored.Read(tensor);
            if (values.Length != channels)
            {
                throw new InvalidDataException($"'{tensor}' holds {values.Length} values, the configuration says {channels} channels.");
            }

            into.Load(values);
            _normalizations.Add(new StoredParameter(tensor, into, [channels], false));
        }
    }

    /// <inheritdoc />
    /// <remarks>Stored in any shape of as many values.</remarks>
    public Tensor Parameter(string name, int[] shape, Func<float[]> initial)
    {
        string full = Name(name);
        var values = _stored.Read(full);
        long size = 1;
        foreach (int s in shape)
        {
            size *= s;
        }

        if (values.Length != size)
        {
            throw new InvalidDataException($"'{full}' is {Tensor.FormatShape(_stored.Shape(full))}, the configuration says {Tensor.FormatShape(shape)}.");
        }

        return _stored.Parameter(full, values, shape, _stored.Shape(full));
    }
}
