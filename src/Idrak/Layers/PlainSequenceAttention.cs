// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Whole-sequence self-attention without positions of its own (<see cref="SequenceAttentions.Plain"/>): each step sees its own
/// sequence's steps through one range of keys a sequence (<see cref="Tensor.AttentionFastest"/>), so the scores of a long sound
/// are never stored. The projections are three ("q_proj", "k_proj", "v_proj") or one side by side ("qkv_proj"), and "o_proj".
/// </summary>
public sealed class PlainSequenceAttention : SequenceAttention
{
    private readonly Linear? _joined, _q, _k, _v;
    private readonly Linear _output;
    private readonly int _heads, _headDim;
    private readonly float _scale;

    /// <summary>Creates the layer from <paramref name="request"/>.</summary>
    /// <exception cref="NotSupportedException">The request limits what a step sees, or asks for dropout on the weights: the scores this layer never stores.</exception>
    public PlainSequenceAttention(SequenceAttentionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        _headDim = RelativeSelfAttention.HeadDim(request);
        (_heads, Width) = (request.Heads, request.Width);
        if (request.LeftContext is not null || request.RightContext is not null)
        {
            throw new NotSupportedException($"The attention '{SequenceAttentions.Plain}' sees its whole sequence; a left or right context is '{SequenceAttentions.Relative}''s.");
        }

        if (request.Dropout > 0f)
        {
            throw new NotSupportedException($"The attention '{SequenceAttentions.Plain}' never stores its weights, so it drops none of them; use dropout after the attention, or '{SequenceAttentions.Relative}'.");
        }

        _scale = 1f / MathF.Sqrt(_headDim);
        if (request.Joined)
        {
            _joined = request.Parts.Linear(request.Part("qkv_proj"), Width, 3 * Width, request.Bias);
        }
        else
        {
            _q = request.Parts.Linear(request.Part("q_proj"), Width, Width, request.Bias);
            _k = request.Parts.Linear(request.Part("k_proj"), Width, Width, request.Bias);
            _v = request.Parts.Linear(request.Part("v_proj"), Width, Width, request.Bias);
        }

        _output = request.Parts.Linear(request.Part("o_proj"), Width, Width, request.Bias);
    }

    /// <inheritdoc />
    public override int Width { get; }

    /// <inheritdoc />
    public override int Heads => _heads;

    /// <inheritdoc />
    public override Tensor Forward(Tensor x, SequenceBatch batch)
    {
        int n = x.Shape[0], t = x.Shape[1];
        Tensor q, k, v;
        if (_joined is not null)
        {
            var packed = _joined.Forward(x);                                    // [n, t, 3 · width]
            if (Tensor.AttentionFastestPacked(packed, _heads, _heads, _headDim, batch.Starts, batch.Ends, _scale, everyKey: batch.Full) is { } attended)
            {
                return _output.Forward(attended);                               // the heads read in place
            }

            (q, k, v) = (Split(packed.Narrow(2, 0, Width)), Split(packed.Narrow(2, Width, Width)), Split(packed.Narrow(2, 2 * Width, Width)));
        }
        else
        {
            (q, k, v) = (Split(_q!.Forward(x)), Split(_k!.Forward(x)), Split(_v!.Forward(x)));
        }

        var context = Tensor.AttentionFastest(q, k, v, batch.Starts, batch.Ends, _scale, everyKey: batch.Full);
        return _output.Forward(context.Reshape(n, _heads, t, _headDim).Permute(0, 2, 1, 3).Reshape(n, t, Width));

        Tensor Split(Tensor rows) => rows.Reshape(n, t, _heads, _headDim).Permute(0, 2, 1, 3).Reshape(n * _heads, t, _headDim);
    }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => _joined is null ? [_q!, _k!, _v!, _output] : [_joined, _output];

    /// <inheritdoc />
    public override string ToString() => $"PlainSequenceAttention({Width}, {_heads} heads)";
}
