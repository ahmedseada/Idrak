// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>The plain residual connection: the branch reads the normalized flow and its output is added to it.</summary>
public sealed class AddedConnection : ResidualConnection
{
    /// <summary>Creates the connection around the branch's normalization, which it takes ownership of.</summary>
    public AddedConnection(Module norm)
    {
        ArgumentNullException.ThrowIfNull(norm);
        Norm = norm;
    }

    /// <summary>The normalization before the branch.</summary>
    public Module Norm { get; }

    /// <inheritdoc />
    public override Tensor Read(Tensor flow, out Tensor? gates)
    {
        gates = null;
        return Norm.Forward(flow);
    }

    /// <inheritdoc />
    public override Tensor Add(Tensor flow, Tensor branch, Tensor? gates) => flow + branch;

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [Norm];

    /// <inheritdoc />
    public override string ToString() => "AddedConnection";
}

/// <summary>
/// A connection of a decoder whose layers pass several streams on, side by side ([batch, steps, streams · dim]). The branch
/// reads a mix of them: each stream normalized and scaled, value by value, by a gate a low-rank map of all of them gives, then
/// their mean. Its output is added to every stream by a share of its own, between 0 and 2, another map of the streams gives.
/// Without those shares (the last connection of a decoder) it only mixes the streams into one.
/// </summary>
public sealed class HyperConnection : ResidualConnection, INamedWeights
{
    private readonly Module _up;
    private readonly Module? _inject;
    private readonly SharedInput _read;
    private readonly int _streams;
    private readonly float _epsilon, _offset;
    private Tensor _gain;

    /// <summary>Creates the connection from its parts, which it takes ownership of.</summary>
    /// <param name="gain">"norm" [streams · dim]: the gain of each stream's RMS normalization.</param>
    /// <param name="down">"down": [streams · dim] → [rank].</param>
    /// <param name="up">"up": [rank] → [streams · dim], the sigmoid of which scales the streams' values.</param>
    /// <param name="inject">"inject": [streams · dim] → [streams], the shares of the branch's output; null for a connection that only mixes.</param>
    /// <param name="streams">Streams side by side.</param>
    /// <param name="epsilon">Added to the mean square the normalization divides by the root of.</param>
    /// <param name="offset">Added to <paramref name="gain"/>.</param>
    /// <exception cref="ArgumentException">A gain that is not whole streams.</exception>
    public HyperConnection(Tensor gain, Module down, Module up, Module? inject, int streams, float epsilon, float offset)
    {
        ArgumentNullException.ThrowIfNull(gain);
        ArgumentNullException.ThrowIfNull(down);
        ArgumentNullException.ThrowIfNull(up);
        if (streams < 1 || gain.Size % streams != 0)
        {
            throw new ArgumentException($"A gain of {gain.Size} values is not {streams} streams of one size.", nameof(streams));
        }

        (_gain, Down, _up, _inject, _streams, _epsilon, _offset) = (gain, down, up, inject, streams, epsilon, offset);
        (down.Name, up.Name) = ("down", "up");
        _read = inject is null ? new(down) : new(down, inject);
        if (inject is not null)
        {
            inject.Name = "inject";
        }
    }

    /// <summary>Streams side by side.</summary>
    public int StreamCount => _streams;

    private Module Down { get; }

    /// <inheritdoc />
    public override Tensor Read(Tensor flow, out Tensor? gates)
    {
        ArgumentNullException.ThrowIfNull(flow);
        int n = flow.Shape[0], t = flow.Shape[1], width = flow.Shape[2];
        if (width != _gain.Size)
        {
            throw new ArgumentException($"A connection of {_streams} streams reads [batch, steps, {_gain.Size}], got {Tensor.FormatShape(flow.Shape)}.", nameof(flow));
        }

        float share = 1f / _streams;
        var normed = Streams.Normalize(flow, _gain, _streams, _epsilon, _offset);
        var read = _read.Forward(normed);
        gates = _inject is null ? null : (read[1] * share).Sigmoid() * 2f;
        var scales = _up.Forward((read[0] * share).Silu()).Sigmoid();
        return (scales * normed).Reshape(n, t, _streams, width / _streams).Mean(2);
    }

    /// <inheritdoc />
    /// <exception cref="InvalidOperationException">A connection that only mixes the streams.</exception>
    public override Tensor Add(Tensor flow, Tensor branch, Tensor? gates) =>
        flow + Streams.Spread(branch, gates ?? throw new InvalidOperationException("A connection without shares mixes the streams into one; nothing is added through it."));

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _inject is null ? [Down, _up] : [Down, _up, _inject];

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => base.Parameters().Append(_gain);

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        _gain = MoveTensor(_gain, device);
    }

    /// <inheritdoc />
    /// <remarks>"norm", the streams' gain (the maps name their own).</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("norm", _gain)];

    /// <inheritdoc />
    public override string ToString() => $"HyperConnection({_streams} streams of {_gain.Size / _streams}{(_inject is null ? ", mixed into one" : "")})";
}

/// <summary>Repeats its input's last dimension: what starts a decoder's streams, each a copy of the embeddings.</summary>
/// <param name="count">Copies side by side.</param>
public sealed class RepeatedStreams(int count) : Module
{
    /// <summary>Copies side by side.</summary>
    public int Count { get; } = count;

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        int size = input.Shape[^1], rows = input.Size / Math.Max(1, size);
        return input.Reshape(rows, 1, size).Expand(rows, Count, size).Reshape([.. input.Shape[..^1], Count * size]);
    }

    /// <inheritdoc />
    public override string ToString() => $"RepeatedStreams({Count})";
}
