// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Training;

/// <summary>A kind reads what it uses and leaves the rest.
/// </summary>
/// <param name="LearningRate">The step size the optimizer starts with (the peak a schedule works from).</param>
/// <param name="WeightDecay">Weight decay: decoupled for AdamW, an L2 term on the gradients for Adam and SGD.</param>
/// <param name="Momentum">SGD's momentum.</param>
public sealed record OptimizerSettings(float LearningRate, float WeightDecay = 0f, float Momentum = 0.9f)
{
    /// <summary>The first moment's decay (the Adam kinds); null for the kind's own (Adam's 0.9).</summary>
    public float? Beta1 { get; init; }

    /// <summary>The second moment's decay (the Adam kinds); null for the kind's own (Adam's 0.999).</summary>
    public float? Beta2 { get; init; }

    /// <summary>The term added to the second moment's root (the Adam kinds); null for the kind's own (Adam's 1e-8).</summary>
    public float? Epsilon { get; init; }
}

/// <summary>What an optimizer is made with (<see cref="IOptimizerKind.Create"/>): the tensors it updates and its settings.</summary>
/// <param name="Parameters">The tensors it updates, in the order its state is saved.</param>
/// <param name="Settings">The rate, decay and the kind's own settings.</param>
public sealed record OptimizerRequest(IReadOnlyList<Tensor> Parameters, OptimizerSettings Settings);

/// <summary>
/// A kind of optimizer, made by name from an <see cref="OptimizerRequest"/>: the parameters it updates and its <see cref="OptimizerSettings"/>. Thread-safe: one kind makes the optimizers of several runs.
/// </summary>
public interface IOptimizerKind
{
    /// <summary>A new optimizer over the request's parameters, starting at its <see cref="OptimizerSettings.LearningRate"/>.</summary>
    /// <param name="request">The tensors it updates and its settings.</param>
    /// <exception cref="ArgumentException">A setting the kind cannot use (a negative rate, say).</exception>
    Optimizer Create(OptimizerRequest request);
}

/// <summary>
/// The library's optimizer kinds, chosen where a name comes in (an option, a setting, a command line): "adamw" (AdamW:
/// Adam with decoupled weight decay), "adam" (Adam: weight decay as an L2 term on the gradients) and "sgd" (SGD with
/// momentum and weight decay as an L2 term), case ignored. A name is a choice among these three, made by a switch; an app's
/// own kind is given as an <see cref="IOptimizerKind"/> (or a factory), not by a name.
/// </summary>
public static class OptimizerKinds
{
    /// <summary>The library's names, in order: adamw, adam, sgd.</summary>
    public static IReadOnlyList<string> Names { get; } = Array.AsReadOnly(["adamw", "adam", "sgd"]);

    private static readonly IOptimizerKind AdamWKind = new BuiltInKind(
        (ps, s) => new AdamW(ps, s.LearningRate, s.Beta1 ?? 0.9f, s.Beta2 ?? 0.999f, s.Epsilon ?? 1e-8f, s.WeightDecay));

    private static readonly IOptimizerKind AdamKind = new BuiltInKind(
        (ps, s) => new Adam(ps, s.LearningRate, s.Beta1 ?? 0.9f, s.Beta2 ?? 0.999f, s.Epsilon ?? 1e-8f, s.WeightDecay));

    private static readonly IOptimizerKind SgdKind = new BuiltInKind((ps, s) => new Sgd(ps, s.LearningRate, s.Momentum, s.WeightDecay));

    /// <summary>The library's kind <paramref name="name"/> (adamw, adam or sgd, case ignored).</summary>
    /// <exception cref="ArgumentException">Another name: the message names the three.</exception>
    public static IOptimizerKind Of(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return string.Equals(name, "adamw", StringComparison.OrdinalIgnoreCase) ? AdamWKind
            : string.Equals(name, "adam", StringComparison.OrdinalIgnoreCase) ? AdamKind
            : string.Equals(name, "sgd", StringComparison.OrdinalIgnoreCase) ? SgdKind
            : throw new ArgumentException($"The optimizer '{name}' is not one of the library's: {string.Join(", ", Names)}.", nameof(name));
    }

    /// <summary>
    /// What makes the optimizer <paramref name="name"/> with <paramref name="settings"/> from a list of parameters (the
    /// form <c>FineTuningOptions.Optimizer</c> and a host optimizer take). The name is chosen now, so an unknown one fails
    /// here, not when training starts.
    /// </summary>
    /// <exception cref="ArgumentException">A name that is not one of the library's.</exception>
    public static Func<IReadOnlyList<Tensor>, Optimizer> Factory(string name, OptimizerSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        var kind = Of(name);
        return parameters => kind.Create(new OptimizerRequest(parameters, settings));
    }

    private sealed class BuiltInKind(Func<IReadOnlyList<Tensor>, OptimizerSettings, Optimizer> create) : IOptimizerKind
    {
        public Optimizer Create(OptimizerRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            ArgumentNullException.ThrowIfNull(request.Parameters);
            ArgumentNullException.ThrowIfNull(request.Settings);
            return create(request.Parameters, request.Settings);
        }
    }
}
