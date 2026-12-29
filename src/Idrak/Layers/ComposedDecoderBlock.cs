// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// A decoder layer made of registered parts: a <see cref="TokenMemory"/> that first adds to what flows in, attention or a
/// <see cref="SequenceMixer"/> in its place, and a feed-forward block, each of these two read and added through a
/// <see cref="ResidualConnection"/>. What the kinds decide (how wide the flow is, what a branch reads of it, what is kept
/// between steps) is theirs; the block only runs them in order.
/// </summary>
public sealed class ComposedDecoderBlock : DecoderLayer
{
    /// <summary>Creates the block from its parts, which it takes ownership of.</summary>
    /// <param name="mixing">The connection of the attention or the mixer: named "attn_norm" when plain (<see cref="AddedConnection"/>), else "attn_mix".</param>
    /// <param name="attention">The attention ("attn"), or null when <paramref name="mixer"/> is given.</param>
    /// <param name="mixer">The sequence mixer in its place ("mixer"), or null.</param>
    /// <param name="feeding">The connection of the feed-forward block: "mlp_norm" when plain, else "mlp_mix".</param>
    /// <param name="feedForward">The feed-forward block ("mlp").</param>
    /// <param name="width">Values per position that flow in and out.</param>
    /// <param name="memory">The memory of the tokens ("memory"), or null.</param>
    /// <exception cref="ArgumentException">Both or neither of attention and mixer.</exception>
    public ComposedDecoderBlock(ResidualConnection mixing, CausalSelfAttention? attention, SequenceMixer? mixer, ResidualConnection feeding, Module feedForward, int width,
        TokenMemory? memory = null)
    {
        ArgumentNullException.ThrowIfNull(mixing);
        ArgumentNullException.ThrowIfNull(feeding);
        ArgumentNullException.ThrowIfNull(feedForward);
        if (attention is null == mixer is null)
        {
            throw new ArgumentException("A decoder layer has attention or a sequence mixer, one of them.", nameof(attention));
        }

        (Mixing, Attention, Mixer, Feeding, FeedForward, Width, Memory) = (mixing, attention, mixer, feeding, feedForward, width, memory);
        Label(mixing, "attn");
        Label(feeding, "mlp");
        feedForward.Name = "mlp";
        if (attention is not null)
        {
            attention.Name = "attn";
        }

        if (mixer is not null)
        {
            mixer.Name = "mixer";
        }

        if (memory is not null)
        {
            memory.Name = "memory";
        }

        // A plain connection's one weight has the name it has in a block without parts; the connection itself has none.
        static void Label(ResidualConnection connection, string branch)
        {
            if (connection is AddedConnection plain)
            {
                plain.Norm.Name = branch + "_norm";
            }
            else
            {
                connection.Name = branch + "_mix";
            }
        }
    }

    /// <summary>The connection of the attention or the mixer.</summary>
    public ResidualConnection Mixing { get; }

    /// <summary>The attention, or null for a layer with a <see cref="Mixer"/>.</summary>
    public CausalSelfAttention? Attention { get; }

    /// <summary>What the layer has in the place of attention, or null.</summary>
    public SequenceMixer? Mixer { get; }

    /// <summary>The connection of the feed-forward block.</summary>
    public ResidualConnection Feeding { get; }

    /// <summary>The feed-forward block.</summary>
    public Module FeedForward { get; }

    /// <summary>The memory of the tokens, or null.</summary>
    public TokenMemory? Memory { get; }

    /// <inheritdoc />
    public override int Width { get; }

    // The block before may run this norm with its last addition: only when nothing comes between them.
    internal override Module? FirstNorm => Memory is null && Mixing is AddedConnection plain ? plain.Norm : null;

    /// <inheritdoc />
    /// <remarks>A plain connection stands for its norm, which is the block's own ("attn_norm", "mlp_norm").</remarks>
    public override IEnumerable<Module> Children() =>
        new Module?[] { Memory, Part(Mixing), (Module?)Attention ?? Mixer, Part(Feeding), FeedForward }.OfType<Module>();

    private static Module Part(ResidualConnection connection) => connection is AddedConnection plain ? plain.Norm : connection;

    private protected override Tensor Run(Tensor input, DecodingContext? context)
    {
        var flow = input;
        if (Memory is not null)
        {
            if (ComputeGraph.IsCapturing && Memory is not IStepInput)
            {
                throw new NotSupportedException($"{Memory} reads the token ids of every step and does not say what a replay of a recorded one needs of them (IStepInput): run the steps as they are.");
            }

            flow += Memory.Recall(flow, TokenFeed.Tokens(input.Shape[0], input.Shape[1]), context);
        }

        var read = Mixing.Read(flow, out var gates);
        var mixed = Mixer is not null ? Mixer.Mix(read, context) : context is null ? Attention!.Forward(read) : Attention!.ForwardCached(read, context);
        flow = Mixing.Add(flow, mixed, gates);
        var fed = FeedForward.Forward(Feeding.Read(flow, out gates));
        if (NextNorm is { } next && Feeding is AddedConnection && !Autograd.IsEnabled)
        {
            var (sum, normalized) = Tensor.AddRmsNormAffine(flow, fed, next.Gain, next.Epsilon, next.Offset);
            RMSNorm.HandOff(next, sum, normalized);
            return sum;
        }

        return Feeding.Add(flow, fed, gates);
    }

    /// <inheritdoc />
    public override string ToString() => $"ComposedDecoderBlock({(Memory is null ? "" : "memory, ")}{(Mixer is null ? "attention" : "mixer")})";
}
