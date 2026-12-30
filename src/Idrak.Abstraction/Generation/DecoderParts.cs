// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A part of a decoder built by a registered kind: the kind's name and its settings, as data (a <see cref="DecoderSpec"/>
/// holds it, a package stores it). What each kind reads from <paramref name="Parameters"/> is the kind's own; a name
/// nobody registered fails loudly when the model is built. Two parts are equal when their types and settings are.
/// </summary>
/// <param name="Type">The kind's name in its registry (<see cref="SequenceMixers"/>, <see cref="ResidualConnections"/>, <see cref="TokenMemories"/>, <see cref="KeySelectors"/>).</param>
/// <param name="Parameters">The kind's settings.</param>
public sealed record DecoderPart(string Type, JsonObject Parameters)
{
    /// <summary>The whole number <paramref name="key"/>.</summary>
    /// <exception cref="InvalidDataException">The part does not give it, or not as a whole number.</exception>
    public int Int(string key) => Find(key) is { } value ? Whole(key, value) : throw new InvalidDataException($"The decoder part '{Type}' does not give '{key}'.");

    /// <summary>The whole number <paramref name="key"/>, or <paramref name="otherwise"/> when the part does not give it.</summary>
    /// <exception cref="InvalidDataException">It is not a whole number.</exception>
    public int Int(string key, int otherwise) => Find(key) is { } value ? Whole(key, value) : otherwise;

    /// <summary>The text <paramref name="key"/>, or <paramref name="otherwise"/> when the part does not give it.</summary>
    public string Text(string key, string otherwise) => Find(key) is { } value ? value.ToString() : otherwise;

    /// <summary>The whole numbers <paramref name="key"/>, or null when the part does not give them.</summary>
    /// <exception cref="InvalidDataException">It is not a list of whole numbers.</exception>
    public long[]? Longs(string key)
    {
        if (Find(key) is not { } value)
        {
            return null;
        }

        var numbers = value is JsonArray list ? new long[list.Count] : throw NotNumbers();
        for (int i = 0; i < numbers.Length; i++)
        {
            numbers[i] = long.TryParse(list[i]?.ToString(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long number) ? number : throw NotNumbers();
        }

        return numbers;

        InvalidDataException NotNumbers() => new($"The decoder part '{Type}' gives '{key}' as {value.ToJsonString()}, not a list of whole numbers.");
    }

    private JsonNode? Find(string key) => Parameters[key];

    private int Whole(string key, JsonNode value) =>
        int.TryParse(value.ToString(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int number) ? number
            : throw new InvalidDataException($"The decoder part '{Type}' gives '{key}' as {value.ToJsonString()}, not a whole number.");

    /// <inheritdoc />
    public bool Equals(DecoderPart? other) => other is not null && Type == other.Type && JsonNode.DeepEquals(Parameters, other.Parameters);

    /// <inheritdoc />
    public override int GetHashCode() => Type.GetHashCode(StringComparison.Ordinal);

    internal JsonObject ToJson() => new() { ["type"] = Type, ["parameters"] = Parameters.DeepClone() };

    internal static DecoderPart? FromJson(JsonNode? json) =>
        json is JsonObject part ? new DecoderPart((string)part["type"]!, part["parameters"] is JsonObject parameters ? (JsonObject)parameters.DeepClone() : []) : null;
}

/// <summary>
/// What a registered kind of decoder part builds its layers with: the weights by name under the part's own prefix, in the
/// format the build keeps projections in (float32, a packed format, any element type), on the device the part is made on.
/// </summary>
public interface IDecoderPartBuilder
{
    /// <summary>The decoder being built.</summary>
    DecoderSpec Spec { get; }

    /// <summary>The part being built, with its settings.</summary>
    DecoderPart Part { get; }

    /// <summary>The layer the part belongs to, or -1 for a part outside the layers.</summary>
    int Layer { get; }

    /// <summary>Where the part is made.</summary>
    Device Device { get; }

    /// <summary>The longest sequence the model is built for.</summary>
    int MaxPositions { get; }

    /// <summary>A linear map [.., <paramref name="inputs"/>] → [.., <paramref name="outputs"/>] ("{prefix}.{name}.weight"), its weights kept as the build keeps projections.</summary>
    /// <param name="name">The map's name in the part.</param>
    /// <param name="inputs">Values in.</param>
    /// <param name="outputs">Values out.</param>
    /// <param name="exact">Keep the weights in float32 whatever the build's format: for a small map whose rounding would be felt everywhere (a gate, a router).</param>
    Module Projection(string name, int inputs, int outputs, bool exact = false);

    /// <summary>The float32 weight "{prefix}.{name}" [<paramref name="shape"/>], a parameter of the layer that takes it; <paramref name="initial"/> gives a new model's values.</summary>
    Tensor Parameter(string name, int[] shape, Func<float[]> initial);

    /// <summary>The model's kind of normalization over <paramref name="features"/> values ("{prefix}.{name}.weight", or "{prefix}.weight" for an empty name).</summary>
    Module Normalization(string name, int features);

    /// <summary>
    /// A table read by rows ("{prefix}.{name}.{i}.weight" [rows of part i, <paramref name="width"/>]), which never has to be held
    /// whole: the build decides where its rows are read from (its file, or memory).
    /// </summary>
    /// <param name="name">The table's name in the part.</param>
    /// <param name="partRows">The rows of each part the table is stored in, in order.</param>
    /// <param name="width">Values per row.</param>
    IRowTable Table(string name, IReadOnlyList<int> partRows, int width);

    /// <summary><paramref name="count"/> starting values drawn from the build's random initialization, uniform within <paramref name="bound"/> of zero.</summary>
    float[] Uniform(int count, float bound);
}

/// <summary>A table of vectors read by rows, held wherever its reader keeps it: in memory, or in the file it was stored in.</summary>
public interface IRowTable : IDisposable
{
    /// <summary>Rows.</summary>
    long Rows { get; }

    /// <summary>Values per row.</summary>
    int Width { get; }

    /// <summary>What the values are stored as (an element type's name) and where they are read from, for messages.</summary>
    string Format { get; }

    /// <summary>Host memory the table takes, in bytes (0 when it is read from its file).</summary>
    long HeldBytes { get; }

    /// <summary>The rows <paramref name="rows"/> names, one after another, as float32 values into <paramref name="destination"/> (<paramref name="rows"/>.Length · <see cref="Width"/> values).</summary>
    /// <exception cref="ArgumentOutOfRangeException">A row outside the table.</exception>
    void Read(ReadOnlySpan<long> rows, Span<float> destination);
}

// ------------------------------------------------------------------------------------------------ sequence mixers

/// <summary>
/// The layer of a decoder block that lets a position read earlier ones without attending over them: it carries a state along
/// the sequence. A plain pass starts from an empty state; a cached pass keeps it in the context
/// (<see cref="DecodingContext.StateFor"/>) and gives the same values.
/// </summary>
public abstract class SequenceMixer : Module, IStatefulLayer
{
    /// <summary>The positions of <paramref name="input"/> [batch, steps, dim] mixed with those before them, the same shape.</summary>
    /// <param name="input">The new positions.</param>
    /// <param name="context">The context of a cached pass, or null for a whole sequence.</param>
    public abstract Tensor Mix(Tensor input, DecodingContext? context);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Mix(input, null);
}

/// <summary>A kind of <see cref="SequenceMixer"/> (<see cref="SequenceMixers"/>).</summary>
public interface ISequenceMixerKind : IKind
{
    /// <summary>Weights in each layer that has the part.</summary>
    long ParameterCount(DecoderSpec spec, DecoderPart part);

    /// <summary>Values the state of one sequence takes in each layer that has the part.</summary>
    long StateValues(DecoderSpec spec, DecoderPart part);

    /// <summary>The layer, built with <paramref name="build"/>.</summary>
    SequenceMixer Build(IDecoderPartBuilder build);
}

/// <summary>
/// The kinds of sequence mixers, by name (ignoring case): what a decoder's layer has in the place of attention
/// (<see cref="DecoderSpec.SequenceMixer"/>). Idrak registers "gated-delta", a gated linear attention whose memory of fixed size
/// forgets and corrects itself; an app registers its own or replaces one.
/// </summary>
public static class SequenceMixers
{
    private static readonly SlotTable<string, ISequenceMixerKind> Table = new(nameof(SequenceMixers), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a mixer builds a layer whose weights are its own: another kind cannot stand in for one that fails");

    static SequenceMixers() => LibraryDefaults.Ensure(typeof(SequenceMixers));

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISequenceMixerKind kind)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind.Name);
        Table.Register(kind.Name, kind, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The kind registered as <paramref name="name"/>, or null.</summary>
    public static ISequenceMixerKind? Find(string name) => Table.Find(name);

    /// <summary>The kind registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static ISequenceMixerKind Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(SequenceMixers), name, Table.Keys,
            $"Sequence mixer '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with SequenceMixers.Register.");

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISequenceMixerKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(k => $"{k.Name}: {k.Summary}"));
}

// ------------------------------------------------------------------------------------------------ residual connections

/// <summary>
/// How one branch of a decoder block (its attention or mixer, its feed-forward part) reads what flows between the layers and
/// adds its output to it.
/// </summary>
public abstract class ResidualConnection : Module
{
    /// <summary>The branch's input [batch, steps, dim] from <paramref name="flow"/>, and what <see cref="Add"/> needs of it (null for nothing).</summary>
    public abstract Tensor Read(Tensor flow, out Tensor? gates);

    /// <summary>The flow with <paramref name="branch"/>, the branch's output, added.</summary>
    public abstract Tensor Add(Tensor flow, Tensor branch, Tensor? gates);

    /// <inheritdoc />
    /// <remarks>The branch's input alone.</remarks>
    protected override Tensor ForwardCore(Tensor input) => Read(input, out _);
}

/// <summary>A kind of residual connections of a whole decoder (<see cref="ResidualConnections"/>): what flows between its layers and how each branch uses it.</summary>
public interface IResidualConnectionKind : IKind
{
    /// <summary>Values per position that flow between the layers.</summary>
    int Width(DecoderSpec spec, DecoderPart part);

    /// <summary>Weights of the whole decoder's connections, its closing normalization included.</summary>
    long ParameterCount(DecoderSpec spec, DecoderPart part);

    /// <summary>What turns the embeddings [batch, steps, dim] into the first layer's flow, or null when they are it.</summary>
    Module? Enter(IDecoderPartBuilder build);

    /// <summary>One branch's connection, built with <paramref name="build"/> (its weights are named after the branch).</summary>
    ResidualConnection Connect(IDecoderPartBuilder build);

    /// <summary>What turns the last layer's flow into the head's input [batch, steps, dim], the closing normalization included.</summary>
    Module Leave(IDecoderPartBuilder build);
}

/// <summary>
/// The kinds of residual connections, by name (ignoring case): what flows between a decoder's layers
/// (<see cref="DecoderSpec.Residual"/>). Idrak registers "add" (one stream: each branch reads its normalization and is added,
/// what a decoder without the setting has) and "hyper" (several streams: each branch reads a gated mix of them and is added to
/// each by a learned share); an app registers its own or replaces one.
/// </summary>
public static class ResidualConnections
{
    /// <summary>The plain connection: "add".</summary>
    public const string Plain = "add";

    private static readonly SlotTable<string, IResidualConnectionKind> Table = new(nameof(ResidualConnections), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a connection's weights are its own: another kind cannot stand in for one that fails");

    static ResidualConnections() => LibraryDefaults.Ensure(typeof(ResidualConnections));

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IResidualConnectionKind kind)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind.Name);
        Table.Register(kind.Name, kind, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The kind registered as <paramref name="name"/>, or null.</summary>
    public static IResidualConnectionKind? Find(string name) => Table.Find(name);

    /// <summary>The kind registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static IResidualConnectionKind Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(ResidualConnections), name, Table.Keys,
            $"Residual connection '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with ResidualConnections.Register.");

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IResidualConnectionKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(k => $"{k.Name}: {k.Summary}"));
}

// ------------------------------------------------------------------------------------------------ token memories

/// <summary>
/// A layer's memory of what the tokens themselves say: it reads vectors by the ids of the last tokens (not by what the layers
/// before made of them) and adds what they give to the flow.
/// </summary>
public abstract class TokenMemory : Module, IStatefulLayer
{
    /// <summary>What to add to <paramref name="flow"/> [batch, steps, width], the same shape.</summary>
    /// <param name="flow">What flows into the layer.</param>
    /// <param name="tokens">
    /// The pass's token ids, [batch, steps], row by row. None while the step is recorded (<see cref="ComputeGraph.IsCapturing"/>),
    /// which only a memory that is an <see cref="IStepInput"/> is asked for: what it reads by them on the host is then
    /// <see cref="DecodingContext.InputFor"/>'s.
    /// </param>
    /// <param name="context">The context of a cached pass, which keeps what the next steps need of these tokens, or null for a whole sequence.</param>
    public abstract Tensor Recall(Tensor flow, ReadOnlySpan<int> tokens, DecodingContext? context);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => throw new NotSupportedException($"{Name} reads the pass's token ids besides what flows into its layer (call Recall).");
}

/// <summary>A kind of <see cref="TokenMemory"/> (<see cref="TokenMemories"/>).</summary>
public interface ITokenMemoryKind : IKind
{
    /// <summary>Weights in the layer <paramref name="layer"/>, its table's not counted.</summary>
    long ParameterCount(DecoderSpec spec, DecoderPart part, int layer);

    /// <summary>Values of the table of the layer <paramref name="layer"/>, which is read by rows and need not be in memory.</summary>
    long TableValues(DecoderSpec spec, DecoderPart part, int layer);

    /// <summary>The layer, built with <paramref name="build"/>.</summary>
    TokenMemory Build(IDecoderPartBuilder build);
}

/// <summary>
/// The kinds of token memories, by name (ignoring case): what the layers of <see cref="DecoderSpec.TokenMemoryLayers"/> add from
/// the token ids themselves. Idrak registers "hashed-ngrams" (each run of the last tokens names rows of a large table by its
/// hash); an app registers its own or replaces one.
/// </summary>
public static class TokenMemories
{
    private static readonly SlotTable<string, ITokenMemoryKind> Table = new(nameof(TokenMemories), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a memory's table and weights are its own: another kind cannot stand in for one that fails");

    static TokenMemories() => LibraryDefaults.Ensure(typeof(TokenMemories));

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ITokenMemoryKind kind)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind.Name);
        Table.Register(kind.Name, kind, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The kind registered as <paramref name="name"/>, or null.</summary>
    public static ITokenMemoryKind? Find(string name) => Table.Find(name);

    /// <summary>The kind registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static ITokenMemoryKind Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(TokenMemories), name, Table.Keys,
            $"Token memory '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with TokenMemories.Register.");

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ITokenMemoryKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(k => $"{k.Name}: {k.Summary}"));
}

// ------------------------------------------------------------------------------------------------ key selectors

/// <summary>
/// The positions each new query of an attention layer reads (<see cref="KeySelector.Select"/>), as masks made for some of the
/// queries at a time: a long pass attends a block of queries after another, so the masks of all of them are never held at once.
/// </summary>
public abstract class KeyChoice : IDisposable
{
    /// <summary>
    /// The mask added to the scores of the pass's queries [<paramref name="first"/>, <paramref name="first"/> +
    /// <paramref name="count"/>) before the softmax over <paramref name="keys"/> slots (the sequence's positions so far and,
    /// in a cache, the free slots after them): 0 where a query reads, -1e9 elsewhere, later positions and free slots
    /// included; [1 or batch, <paramref name="count"/>, <paramref name="keys"/>].
    /// </summary>
    public abstract Tensor Mask(int first, int count, int keys);

    /// <summary>Frees what the choice holds.</summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>Frees what the choice holds.</summary>
    /// <param name="disposing">Always true.</param>
    protected virtual void Dispose(bool disposing)
    {
    }
}

/// <summary>
/// Chooses which earlier positions each query of an attention layer reads, from the layer's input: a layer over a long sequence
/// then attends to a bounded number of them.
/// </summary>
public abstract class KeySelector : Module, IStatefulLayer
{
    /// <summary>Sequences of at most this many positions are read whole: the layer then attends as one without a selector.</summary>
    public abstract int Budget { get; }

    /// <summary>
    /// The positions each new query reads, or null when every query reads every earlier position. Called once a pass, for every
    /// pass of the sequence: a selector may keep what it needs of earlier positions in the context. The caller disposes the choice.
    /// </summary>
    /// <param name="input">The new positions, [batch, steps, dim].</param>
    /// <param name="context">The context of a cached pass, or null for a whole sequence.</param>
    public abstract KeyChoice? Select(Tensor input, DecodingContext? context);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => throw new NotSupportedException($"{Name} chooses the positions an attention layer reads; it maps no tensor of its own (call Select).");
}

/// <summary>A kind of <see cref="KeySelector"/> (<see cref="KeySelectors"/>).</summary>
public interface IKeySelectorKind : IKind
{
    /// <summary>Weights in each attention layer.</summary>
    long ParameterCount(DecoderSpec spec, DecoderPart part);

    /// <summary>The selector of one attention layer, built with <paramref name="build"/>.</summary>
    KeySelector Build(IDecoderPartBuilder build);
}

/// <summary>
/// The kinds of key selectors, by name (ignoring case): how a decoder's attention layers choose the positions a query reads
/// (<see cref="DecoderSpec.KeySelector"/>). Idrak registers "compressed-top-k" (runs of consecutive keys scored by their
/// mean, the best ones read within a budget of positions); an app registers its own or replaces one.
/// </summary>
public static class KeySelectors
{
    private static readonly SlotTable<string, IKeySelectorKind> Table = new(nameof(KeySelectors), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a selector's weights are its own, and another choice of positions gives another model: none can stand in for one that fails");

    static KeySelectors() => LibraryDefaults.Ensure(typeof(KeySelectors));

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IKeySelectorKind kind)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind.Name);
        Table.Register(kind.Name, kind, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The kind registered as <paramref name="name"/>, or null.</summary>
    public static IKeySelectorKind? Find(string name) => Table.Find(name);

    /// <summary>The kind registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static IKeySelectorKind Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(KeySelectors), name, Table.Keys,
            $"Key selector '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with KeySelectors.Register.");

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IKeySelectorKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(k => $"{k.Name}: {k.Summary}"));
}
