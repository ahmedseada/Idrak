// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Training;

/// <summary>
/// What an optimizer is made with, by name (<see cref="OptimizerKinds"/>): for command lines, settings files and trainers
/// that name their optimizer. A kind reads what it uses and leaves the rest.
/// </summary>
/// <param name="LearningRate">The step size the optimizer starts with (the peak a schedule works from).</param>
/// <param name="WeightDecay">Weight decay: decoupled for AdamW and 8-bit AdamW, an L2 term on the gradients for Adam and SGD.</param>
/// <param name="Momentum">SGD's momentum.</param>
public sealed record OptimizerSettings(float LearningRate, float WeightDecay = 0f, float Momentum = 0.9f)
{
    /// <summary>The first moment's decay (the Adam kinds); null for the kind's own (Adam's 0.9).</summary>
    public float? Beta1 { get; init; }

    /// <summary>The second moment's decay (the Adam kinds); null for the kind's own (Adam's 0.999).</summary>
    public float? Beta2 { get; init; }

    /// <summary>The term added to the second moment's root (the Adam kinds); null for the kind's own (Adam's 1e-8).</summary>
    public float? Epsilon { get; init; }

    /// <summary>
    /// The element type the moments are stored in between steps, for a kind that takes one
    /// (<see cref="IOptimizerKind.StoresState"/>): any registered type that can be read and written; null for the kind's own
    /// (Adam's and SGD's float32). A name says it too: "adamw/fp8", "sgd/bfloat16" (<see cref="OptimizerKinds.Find"/>).
    /// </summary>
    public ElementType? StateType { get; init; }
}

/// <summary>What an optimizer is made with (<see cref="IOptimizerKind.Create"/>): the tensors it updates and its settings.</summary>
/// <param name="Parameters">The tensors it updates, in the order its state is saved.</param>
/// <param name="Settings">The rate, decay and the kind's own settings.</param>
public sealed record OptimizerRequest(IReadOnlyList<Tensor> Parameters, OptimizerSettings Settings);

/// <summary>
/// A kind of optimizer, made by name from an <see cref="OptimizerRequest"/>: the parameters it updates and its
/// <see cref="OptimizerSettings"/>. Registered in <see cref="OptimizerKinds"/> under its <see cref="IKind.Name"/> ("adamw",
/// "sgd"). Thread-safe: one kind makes the optimizers of several runs.
/// </summary>
public interface IOptimizerKind : IKind
{
    /// <summary>A new optimizer over the request's parameters, starting at its <see cref="OptimizerSettings.LearningRate"/>.</summary>
    /// <param name="request">The tensors it updates and its settings.</param>
    /// <exception cref="ArgumentException">A setting the kind cannot use (a negative rate, say).</exception>
    Optimizer Create(OptimizerRequest request);

    /// <summary>Whether the kind stores its moments as <see cref="OptimizerSettings.StateType"/> asks (the library's "adam", "adamw" and "sgd"); false (the default): it keeps them its own way, and a type named for it is refused.</summary>
    bool StoresState => false;
}

/// <summary>
/// The optimizers trainers make by name (ignoring case): fine-tuning, pretraining, the speech trainers, the command-line
/// tools, and any trainer that takes an optimizer's name. The library's:
/// <list type="bullet">
/// <item>"adamw": <see cref="AdamW"/>, decoupled weight decay;</item>
/// <item>"adam": <see cref="Adam"/>, weight decay as an L2 term;</item>
/// <item>"adamw8bit": AdamW with its moments in 8 bits (Idrak's <c>AdamW8Bit</c>, registered by the Idrak package);</item>
/// <item>"sgd": <see cref="Sgd"/>, with <see cref="OptimizerSettings.Momentum"/> and an L2 term.</item>
/// </list>
/// A kind that stores its state as asked (<see cref="IOptimizerKind.StoresState"/>) is also found with an element type after a
/// slash, any registered one that can be read and written: "adamw/fp8", "adam/bfloat16", "adamw/int4_x32"
/// (<see cref="StoredAdam"/>), "sgd/bfloat16" (<see cref="StoredSgd"/>), so whatever names an optimizer can say what its
/// moments take. The moments then have the type's steps: a type of fewer than 8 bits (int4, a 3-bit type of one's own)
/// rounds a small change of a moment away, so its training is coarser than float32's or bfloat16's.
/// Register another with <see cref="Register"/>; one under a library name takes the library's place, which
/// <see cref="Unregister"/> brings back. An optimizer holds its moments from the first step to the last and a checkpoint
/// saves them under its own names, so another kind cannot take over a run: the registry has no fallback.
/// </summary>
public static class OptimizerKinds
{
    // In the order adamw, adam, adamw8bit, sgd: core registers its 8-bit AdamW, as a library default, between the two it
    // builds on and SGD (Idrak.Abstraction cannot name it).
    private static readonly KindTable<IOptimizerKind> Table = new(nameof(OptimizerKinds), "Optimizer", "add it with OptimizerKinds.Register",
        comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "an optimizer holds its moments from the first step to the last and a checkpoint saves them under its own names, so another kind cannot take over a run");

    static OptimizerKinds()
    {
        Table.RegisterDefault(new BuiltInKind("adamw", "AdamW: Adam with decoupled weight decay (beta1, beta2, epsilon); adamw/TYPE stores its moments in that element type "
            + "(one under 8 bits rounds small changes away: coarser)",
            (ps, s) => Stored(ps, s, decoupled: true) ?? new AdamW(ps, s.LearningRate, s.Beta1 ?? 0.9f, s.Beta2 ?? 0.999f, s.Epsilon ?? 1e-8f, s.WeightDecay), storesState: true));
        Table.RegisterDefault(new BuiltInKind("adam", "Adam: weight decay as an L2 term on the gradients (beta1, beta2, epsilon); adam/TYPE stores its moments in that element type "
            + "(one under 8 bits rounds small changes away: coarser)",
            (ps, s) => Stored(ps, s, decoupled: false) ?? new Adam(ps, s.LearningRate, s.Beta1 ?? 0.9f, s.Beta2 ?? 0.999f, s.Epsilon ?? 1e-8f, s.WeightDecay), storesState: true));
        LibraryDefaults.Ensure(typeof(OptimizerKinds));
        Table.RegisterDefault(new BuiltInKind("sgd", "SGD with momentum and weight decay as an L2 term; sgd/TYPE stores its momentum in that element type "
            + "(one under 8 bits rounds small changes away: coarser)",
            (ps, s) => s.StateType is { } type && !ReferenceEquals(type, ElementType.Float32) && s.Momentum != 0f
                ? new StoredSgd(ps, type, s.LearningRate, s.Momentum, s.WeightDecay) : new Sgd(ps, s.LearningRate, s.Momentum, s.WeightDecay), storesState: true));
    }

    // The Adam kinds with their moments in another type than float32, or null for float32's own.
    private static Optimizer? Stored(IReadOnlyList<Tensor> parameters, OptimizerSettings s, bool decoupled) =>
        s.StateType is { } type && !ReferenceEquals(type, ElementType.Float32)
            ? new StoredAdam(parameters, type, s.LearningRate, s.Beta1 ?? 0.9f, s.Beta2 ?? 0.999f, s.Epsilon ?? 1e-8f, s.WeightDecay, decoupled) : null;

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IOptimizerKind kind) => Table.Register(kind, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's kind <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in order.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>
    /// The kind registered as <paramref name="name"/>, or "kind/type" (<c>adamw/fp8</c>): the kind with its moments stored in
    /// that element type; null when there is none, or it stores its state its own way.
    /// </summary>
    /// <exception cref="NotSupportedException">The element type named cannot be read or written: the message names the missing part.</exception>
    public static IOptimizerKind? Find(ReadOnlySpan<char> name)
    {
        if (Table.Find(name) is { } kind)
        {
            return kind;
        }

        int slash = name.IndexOf('/');
        return slash > 0 && Table.Find(name[..slash].Trim()) is { StoresState: true } of && ElementTypes.Find(name[(slash + 1)..].Trim()) is { } type
            ? new StoredKind(of, TypeUses.For(type, "an optimizer's moments")) : null;
    }

    /// <summary>The kind <see cref="Find"/> finds.</summary>
    /// <exception cref="NotSupportedException">None is registered under that name, it takes no state type, or the type named cannot be read or written: the message says which.</exception>
    public static IOptimizerKind Get(ReadOnlySpan<char> name)
    {
        if (Find(name) is { } kind)
        {
            return kind;
        }

        int slash = name.IndexOf('/');
        if (slash > 0 && Table.Find(name[..slash].Trim()) is { } of)
        {
            throw new NotSupportedException(of.StoresState
                ? $"The optimizer '{name}' names the element type '{name[(slash + 1)..]}', which is not registered (registered: {string.Join(", ", ElementTypes.Names)}); add one with ElementTypes.Register."
                : $"The optimizer '{of.Name}' stores its state its own way, not in a type named for it ('{name}'); those that take one: "
                  + $"{string.Join(", ", Table.Names.Where(n => Table.Find(n) is { StoresState: true }))}.");
        }

        return Table.Get(name);
    }

    /// <summary>The library's kind <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IOptimizerKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the kind <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered kind as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>
    /// What makes the optimizer <paramref name="name"/> with <paramref name="settings"/> from a list of parameters (the
    /// form <c>FineTuningOptions.Optimizer</c> and a host optimizer take). The kind is looked up now, so an unknown name
    /// fails here, not when training starts.
    /// </summary>
    /// <exception cref="NotSupportedException">The kind is not registered.</exception>
    public static Func<IReadOnlyList<Tensor>, Optimizer> Factory(ReadOnlySpan<char> name, OptimizerSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        var kind = Get(name);
        return parameters => kind.Create(new OptimizerRequest(parameters, settings)) ?? throw new InvalidOperationException($"The optimizer kind '{kind.Name}' made no optimizer.");
    }

    // "adamw/fp8": the kind with its moments in the type named, whatever the settings say.
    private sealed class StoredKind(IOptimizerKind of, ElementType type) : IOptimizerKind
    {
        public string Name { get; } = $"{of.Name}/{type.Name}";

        public string Summary => $"{of.Summary}, with its moments stored as {type.Name}";

        public bool StoresState => true;

        public Optimizer Create(OptimizerRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            return of.Create(request with { Settings = request.Settings with { StateType = type } });
        }

        public override string ToString() => Name;
    }

    private sealed class BuiltInKind(string name, string summary, Func<IReadOnlyList<Tensor>, OptimizerSettings, Optimizer> create, bool storesState = false) : IOptimizerKind
    {
        public bool StoresState => storesState;

        public string Name => name;

        public string Summary => summary;

        public Optimizer Create(OptimizerRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            ArgumentNullException.ThrowIfNull(request.Parameters);
            ArgumentNullException.ThrowIfNull(request.Settings);
            return create(request.Parameters, request.Settings);
        }

        public override string ToString() => name;
    }
}
