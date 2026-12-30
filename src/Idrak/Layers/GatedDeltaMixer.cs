// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// A gated linear attention (gated delta networks): each head carries a memory of fixed size along the sequence instead of
/// every earlier key and value, so a step costs the same however long the sequence is. The queries, keys and values are
/// projected together, mixed over the last few positions by a causal convolution per channel and SiLU, the queries and keys
/// scaled to unit length; at each step a head's memory forgets by a learned decay and moves the value its key reads towards
/// the step's (<see cref="Tensor.GatedDelta"/>); what the query reads is normalized per head, scaled by a gate and projected.
/// <para>
/// A plain pass starts from an empty memory. A cached one keeps the memories and the convolution's last inputs in the context
/// (<see cref="DecodingContext.StateFor"/>) and gives the same values. Rows padded on the left
/// (<see cref="DecodingContext.RowStarts"/>) start at their own first position; packed sequences are refused.
/// </para>
/// </summary>
public sealed class GatedDeltaMixer : SequenceMixer, INamedWeights
{
    // Added to the sum of squares a query or key is divided by the root of.
    private const float LengthEpsilon = 1e-6f;

    private readonly SharedInput _wide, _small;
    private readonly Module[] _children;
    private readonly bool _silu;
    private readonly float _epsilon;
    private Tensor _taps, _logDecay, _decayBias, _gain;
    private Tensor? _none;

    /// <summary>Creates the layer from its parts, which it takes ownership of.</summary>
    /// <param name="queriesKeysValues">"qkv": [dim] → [key heads · key size · 2 + heads · value size], the queries', keys' and values' in that order.</param>
    /// <param name="gate">"z": [dim] → [heads · value size], what the output gate is a function of.</param>
    /// <param name="rate">"b": [dim] → [heads], the sigmoid of which is how much of a step's correction is written.</param>
    /// <param name="decay">"a": [dim] → [heads], what each head forgets by.</param>
    /// <param name="output">"o": [heads · value size] → [dim].</param>
    /// <param name="taps">"taps": the convolution's [kernel, channels], the oldest position's first.</param>
    /// <param name="logDecay">"a_log" [heads]: the logarithm of each head's rate of forgetting.</param>
    /// <param name="decayBias">"dt" [heads]: added to <paramref name="decay"/>'s output.</param>
    /// <param name="gain">"norm" [value size]: the gain of the normalization of what each head reads.</param>
    /// <param name="shape">The heads and their sizes.</param>
    /// <param name="siluGate">Whether the output gate is SiLU of <paramref name="gate"/>'s output, not its sigmoid.</param>
    /// <param name="epsilon">Added to the mean square the normalization divides by the root of.</param>
    /// <exception cref="ArgumentException">Weights whose sizes do not agree with <paramref name="shape"/>.</exception>
    public GatedDeltaMixer(Module queriesKeysValues, Module gate, Module rate, Module decay, Module output, Tensor taps, Tensor logDecay, Tensor decayBias,
        Tensor gain, GatedDeltaShape shape, bool siluGate, float epsilon)
    {
        ArgumentNullException.ThrowIfNull(shape);
        if (shape.KeyHeads < 1 || shape.KeyRun < 1 || shape.Heads % ((long)shape.KeyRun * shape.KeyHeads) != 0 || taps.Rank != 2 || taps.Shape[1] != shape.Channels || logDecay.Size != shape.Heads
            || decayBias.Size != shape.Heads || gain.Size != shape.ValueDim)
        {
            throw new ArgumentException($"A gated linear attention of {shape} takes taps [kernel, {shape.Channels}], {shape.Heads} decays and biases and a gain of {shape.ValueDim}; got "
                + $"{Tensor.FormatShape(taps.Shape)}, {logDecay.Size}, {decayBias.Size} and {gain.Size}.", nameof(shape));
        }

        (Shape, _silu, _epsilon) = (shape, siluGate, epsilon);
        (_taps, _logDecay, _decayBias, _gain) = (taps, logDecay, decayBias, gain);
        (queriesKeysValues.Name, gate.Name, rate.Name, decay.Name, output.Name) = ("qkv", "z", "b", "a", "o");
        (_wide, _small, _children) = (new(queriesKeysValues, gate), new(rate, decay), [queriesKeysValues, gate, rate, decay, output]);
    }

    /// <summary>The heads and their sizes.</summary>
    public GatedDeltaShape Shape { get; }

    /// <summary>Positions the convolution reads: a step's own and those before it.</summary>
    public int Kernel => _taps.Shape[0];

    /// <inheritdoc />
    public override Tensor Mix(Tensor input, DecodingContext? context)
    {
        ArgumentNullException.ThrowIfNull(input);
        int n = input.Shape[0], t = input.Shape[1];
        if (PackedSequences.Current is { } packing && packing.Matches(n, t))
        {
            throw new NotSupportedException("A gated linear attention carries its memory along a row: sequences packed in one row would read each other's. Give each a row of its own.");
        }

        var (keyHeads, keyDim, heads, valueDim) = (Shape.KeyHeads, Shape.KeyDim, Shape.Heads, Shape.ValueDim);
        var x = RowPadding.Zeroed(input, context);                         // nothing of a row's padding is remembered
        var wide = _wide.Forward(x);
        var small = _small.Forward(x);

        int before = Kernel - 1, keys = keyHeads * keyDim, channels = Shape.Channels;
        int memoryValues = heads * keyDim * valueDim;
        Tensor history, memory;
        if (context is not null)
        {
            (history, memory) = (before == 0 ? Tensor.Empty([n, 0], input.Device) : context.StateFor(this, "history", before * channels), context.StateFor(this, "memory", memoryValues));
        }
        else
        {
            (history, memory) = (Tensor.Empty([n, before * channels], input.Device, zeroed: true, track: false),
                Tensor.Empty([n, memoryValues], input.Device, zeroed: true, track: false));
        }

        try
        {
            var mixed = wide[0].CausalDepthwise(_taps, history, silu: true);
            var q = UnitLength(mixed.Narrow(2, 0, keys).Reshape(n, t, keyHeads, keyDim));
            var k = UnitLength(mixed.Narrow(2, keys, keys).Reshape(n, t, keyHeads, keyDim));
            var v = mixed.Narrow(2, 2 * keys, heads * valueDim).Reshape(n, t, heads, valueDim);
            var read = Tensor.GatedDelta(q, k, v, Decay(small[1], heads), small[0].Sigmoid(), memory, Shape.KeyRun);

            // The queries are 1/√(key size) of unit length by definition; what they read is normalized next, so the factor
            // is the epsilon's instead of a pass over the queries.
            var normed = Normalized(read, _epsilon * keyDim).Reshape(n, t, heads * valueDim);
            return _children[^1].Forward(_silu ? Tensor.GatedActivation(wide[1], normed, FeedForwardActivation.Silu) : normed * wide[1].Sigmoid());
        }
        finally
        {
            if (context is null)
            {
                history.Dispose();
                memory.Dispose();
            }
        }
    }

    // exp(-exp(a_log) · softplus(a + dt)): what each head keeps of its memory. softplus(x) as max(x, 0) - log sigmoid(|x|),
    // which no x overflows.
    private Tensor Decay(Tensor a, int heads)
    {
        var x = a.GroupAffine(null, _decayBias, heads, 1);
        var softplus = x.Relu() - x.Abs().Sigmoid().Log();
        return softplus.GroupAffine(-_logDecay.Exp(), null, heads, 1).Exp();
    }

    // x / sqrt(sum(x²) + epsilon) over the last dimension.
    private Tensor UnitLength(Tensor x)
    {
        int size = x.Shape[^1];
        float gain = 1f / MathF.Sqrt(size), epsilon = LengthEpsilon / size;
        if (Tensor.WillRecord(x))
        {
            return x.RmsNormalize(epsilon) * gain;
        }

        if (_none is null || _none.Size != size || _none.Device != x.Device)
        {
            _none?.Dispose();
            _none = Tensor.PersistentZeros([size], x.Device);
        }

        return x.RmsNormAffine(_none, epsilon, gain);                      // one pass: the gain is the offset alone
    }

    private Tensor Normalized(Tensor x, float epsilon) =>
        Tensor.WillRecord(x, _gain) ? x.RmsNormalize(epsilon).GroupAffine(_gain, null, Shape.ValueDim, 1) : x.RmsNormAffine(_gain, epsilon, 0f);

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _children;

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => base.Parameters().Concat([_taps, _logDecay, _decayBias, _gain]);

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        (_taps, _logDecay, _decayBias, _gain) = (MoveTensor(_taps, device), MoveTensor(_logDecay, device), MoveTensor(_decayBias, device), MoveTensor(_gain, device));
        _none?.Dispose();
        _none = null;
    }

    /// <inheritdoc />
    /// <remarks>"taps", "a_log", "dt" and "norm" (the projections name their own).</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("taps", _taps), ("a_log", _logDecay), ("dt", _decayBias), ("norm", _gain)];

    /// <inheritdoc />
    public override void Dispose()
    {
        _none?.Dispose();
        _none = null;
        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() => $"GatedDeltaMixer({Shape}, kernel {Kernel}, {(_silu ? "silu" : "sigmoid")} gate)";
}

/// <summary>The heads of a <see cref="GatedDeltaMixer"/> and their sizes; several heads share a key head's query and key (<see cref="KeyRun"/>).</summary>
/// <param name="KeyHeads">Heads the queries and keys have.</param>
/// <param name="KeyDim">Values of a query and of a key.</param>
/// <param name="Heads">Heads the values have, each with a memory of its own: a multiple of <paramref name="KeyHeads"/>.</param>
/// <param name="ValueDim">Values of a head's value.</param>
public sealed record GatedDeltaShape(int KeyHeads, int KeyDim, int Heads, int ValueDim)
{
    /// <summary>
    /// Heads one after another that share a key head, the next ones the next key head's, and round again: all of a key head's
    /// together (<see cref="Heads"/> / <see cref="KeyHeads"/>) unless said otherwise, 1 for weights stored with the heads in
    /// turns.
    /// </summary>
    public int KeyRun { get; init; } = KeyHeads > 0 ? Heads / KeyHeads : 0;

    /// <summary>Values the queries, keys and values of a position take together.</summary>
    public int Channels => 2 * KeyHeads * KeyDim + Heads * ValueDim;

    /// <inheritdoc />
    public override string ToString() => $"{Heads} heads of {ValueDim} over {KeyHeads} key heads of {KeyDim}";
}
