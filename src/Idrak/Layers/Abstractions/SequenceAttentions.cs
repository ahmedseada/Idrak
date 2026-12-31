// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// Self-attention over whole sequences, [batch, steps, width] in and out: every step sees its own sequence's steps, never
/// another's padding, so a sequence gives the same result alone and in a padded batch. What the blocks of an encoder hold
/// (<see cref="ConformerBlock"/>); its kinds are registered in <see cref="SequenceAttentions"/>.
/// </summary>
public abstract class SequenceAttention : Module
{
    /// <summary>The features of each step.</summary>
    public abstract int Width { get; }

    /// <summary>The heads.</summary>
    public abstract int Heads { get; }

    /// <summary>The attention's output for <paramref name="x"/> [batch, steps, <see cref="Width"/>], the sequences <paramref name="batch"/> describes.</summary>
    public abstract Tensor Forward(Tensor x, SequenceBatch batch);

    /// <inheritdoc />
    /// <remarks>Every step of every sequence taken as its own (nothing padded).</remarks>
    protected override Tensor ForwardCore(Tensor input)
    {
        if (input.Rank != 3 || input.Shape[2] != Width)
        {
            throw new ArgumentException($"{GetType().Name} takes [batch, steps, {Width}], got {Tensor.FormatShape(input.Shape)}.");
        }

        using var batch = new SequenceBatch(input.Shape[0], input.Shape[1], null, input.Device);
        return Forward(input, batch);
    }
}

/// <summary>What a kind of attention is built from (<see cref="ISequenceAttentionKind.Create"/>).</summary>
public sealed record SequenceAttentionRequest
{
    /// <summary>Where the projections come from.</summary>
    public required ILayerParts Parts { get; init; }

    /// <summary>What the parts' names start with ("self_attn"), or empty.</summary>
    public string Name { get; init; } = "";

    /// <summary>The features of each step.</summary>
    public required int Width { get; init; }

    /// <summary>The heads, a divisor of <see cref="Width"/>.</summary>
    public required int Heads { get; init; }

    /// <summary>Whether the projections have a bias.</summary>
    public bool Bias { get; init; } = true;

    /// <summary>One projection holding queries, keys and values side by side ("qkv_proj") in the place of three ("q_proj", "k_proj", "v_proj").</summary>
    public bool Joined { get; init; }

    /// <summary>Dropout on the attention weights in training.</summary>
    public float Dropout { get; init; }

    /// <summary>The steps before its own a step sees, or null for all of them.</summary>
    public int? LeftContext { get; init; }

    /// <summary>The steps after its own a step sees, or null for all of them.</summary>
    public int? RightContext { get; init; }

    /// <summary>The queries scored at once by an attention that composes its scores (0: as many as fit; the results are the same).</summary>
    public int RowsAtOnce { get; init; }

    /// <summary>The encoded distances, shared by the blocks of an encoder so they are made once; null for a layer of its own. The layer does not own them.</summary>
    public RelativeOffsets? Offsets { get; init; }

    /// <summary>The name of <paramref name="part"/> under <see cref="Name"/>.</summary>
    public string Part(string part) => Name.Length == 0 ? part : Name + "." + part;
}

/// <summary>A kind of whole-sequence self-attention, registered by its <see cref="IKind.Name"/> in <see cref="SequenceAttentions"/>.</summary>
public interface ISequenceAttentionKind : IKind
{
    /// <summary>The layer, its parts taken from <see cref="SequenceAttentionRequest.Parts"/>.</summary>
    /// <exception cref="NotSupportedException">The request asks for something this kind does not do (the message names it).</exception>
    SequenceAttention Create(SequenceAttentionRequest request);
}

/// <summary>
/// The kinds of whole-sequence self-attention, by name: "relative" (relative positions as Transformer-XL and the Conformer
/// have them: a projection of the encoded distance and two learned biases a head, <see cref="RelativeSelfAttention"/>) and
/// "plain" (no positions of its own, <see cref="PlainSequenceAttention"/>). An app registers its own (rotary positions, a bias
/// by distance) and names it in <see cref="ConformerSettings.Attention"/>.
/// </summary>
public static class SequenceAttentions
{
    /// <summary>"relative": relative positions, as Transformer-XL and the Conformer have them.</summary>
    public const string Relative = "relative";

    /// <summary>"plain": no positions of its own.</summary>
    public const string Plain = "plain";

    private static readonly KindTable<ISequenceAttentionKind> Registry = BuiltIn();

    private static KindTable<ISequenceAttentionKind> BuiltIn()
    {
        var table = new KindTable<ISequenceAttentionKind>(nameof(SequenceAttentions), "Sequence attention", "add it with SequenceAttentions.Register",
            comparer: StringComparer.Ordinal, unguarded: "an attention's weights are its own: another kind cannot stand in for one that fails");
        table.RegisterDefault(new Kind(Relative, "relative positions as Transformer-XL and the Conformer have them: the distance encoded and projected, two learned biases a head",
            r => new RelativeSelfAttention(r)));
        table.RegisterDefault(new Kind(Plain, "no positions of its own: the caller adds them to its input, or a convolution beside it tells the order", r => new PlainSequenceAttention(r)));
        return table;
    }

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISequenceAttentionKind kind) => Registry.Register(kind, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Names;

    /// <summary>The kind registered as <paramref name="name"/>, or null.</summary>
    public static ISequenceAttentionKind? Find(ReadOnlySpan<char> name) => Registry.Find(name);

    /// <summary>The kind registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones.</exception>
    public static ISequenceAttentionKind Get(ReadOnlySpan<char> name) => Registry.Get(name);

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISequenceAttentionKind? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => Registry.Describe();

    private sealed class Kind(string name, string summary, Func<SequenceAttentionRequest, SequenceAttention> create) : ISequenceAttentionKind
    {
        public string Name => name;

        public string Summary => summary;

        public SequenceAttention Create(SequenceAttentionRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            return create(request);
        }
    }
}
