// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices;

/// <summary>How a linear-attention operation normalizes its queries and keys before it uses them (each head's row alone).</summary>
public enum LinearQueryKeyNorm
{
    /// <summary>As given.</summary>
    None,

    /// <summary>Each row divided by its L2 norm (sqrt of its sum of squares plus <see cref="LinearAttentionShape.NormEps"/>).</summary>
    L2,
}

/// <summary>
/// What a linear-attention operation computes (<see cref="Tensor.LinearAttention"/>), as data: per sequence and
/// state head h, a matrix S of [<see cref="KeyDim"/>, <see cref="ValueDim"/>] carried from token to token, which the
/// <see cref="Gate"/> form decays and the <see cref="Rule"/> form writes and reads (<see cref="LinearAttentionRules"/>,
/// <see cref="LinearAttentionGates"/>: the library's, or a plug-in's). Head h reads query/key head h · KeyHeads / Heads
/// (or h mod KeyHeads where <see cref="KeySharing"/> is <see cref="LinearHeadSharing.Tiled"/>) and value head
/// h · ValueHeads / Heads, so either may be shared (both divide <see cref="Heads"/>).
/// </summary>
/// <param name="Heads">State heads (the output's heads).</param>
/// <param name="KeyHeads">Query and key heads.</param>
/// <param name="ValueHeads">Value heads.</param>
/// <param name="KeyDim">Values a query or key head holds.</param>
/// <param name="ValueDim">Values a value head holds.</param>
/// <param name="Rule">The write-and-read form's name.</param>
/// <param name="Gate">The decay form's name.</param>
/// <param name="QueryKeyNorm">How queries and keys are normalized first.</param>
/// <param name="NormEps">The L2 norm's epsilon.</param>
/// <param name="Scale">What the (normalized) queries are multiplied by.</param>
public readonly record struct LinearAttentionShape(int Heads, int KeyHeads, int ValueHeads, int KeyDim, int ValueDim, string Rule, string Gate,
    LinearQueryKeyNorm QueryKeyNorm = LinearQueryKeyNorm.None, float NormEps = 1e-6f, float Scale = 1f)
{
    /// <summary>
    /// How the state heads share fewer query/key heads: <see cref="LinearHeadSharing.Grouped"/> (head h reads h · KeyHeads /
    /// Heads, the default) or <see cref="LinearHeadSharing.Tiled"/> (h mod KeyHeads: the key heads repeated in turn), so
    /// q and k are read as given either way, never repeated to the state heads first.
    /// </summary>
    public LinearHeadSharing KeySharing { get; init; }

    /// <summary>The query/key head state head <paramref name="head"/> reads (<see cref="KeySharing"/>).</summary>
    public int KeyHeadOf(int head) => KeySharing == LinearHeadSharing.Tiled ? head % KeyHeads : (int)((long)head * KeyHeads / Heads);

    /// <summary>The value head state head <paramref name="head"/> reads.</summary>
    public int ValueHeadOf(int head) => (int)((long)head * ValueHeads / Heads);

    /// <summary>The state one sequence carries: [Heads, KeyDim, ValueDim] float32 of the "recurrent" kind.</summary>
    public SequenceStateSpec StateSpec(string name = "linear") => new(name, [Heads, KeyDim, ValueDim]);

    /// <summary>Throws where the sizes do not fit together.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or KeyHeads or ValueHeads does not divide Heads.</exception>
    public void Check()
    {
        if (Heads <= 0 || KeyHeads <= 0 || ValueHeads <= 0 || KeyDim <= 0 || ValueDim <= 0)
        {
            throw new ArgumentException($"A linear attention's heads and dims are positive (heads {Heads}, key heads {KeyHeads}, value heads {ValueHeads}, key dim {KeyDim}, value dim {ValueDim}).");
        }

        if (Heads % KeyHeads != 0 || Heads % ValueHeads != 0)
        {
            throw new ArgumentException($"A linear attention's key heads ({KeyHeads}) and value heads ({ValueHeads}) each divide its heads ({Heads}).");
        }

        ArgumentException.ThrowIfNullOrWhiteSpace(Rule);
        ArgumentException.ThrowIfNullOrWhiteSpace(Gate);
    }
}
