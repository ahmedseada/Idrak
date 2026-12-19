// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Reinforcement;

namespace Idrak.Reinforcement.Plugins.Classic;

/// <summary>
/// The classic control environments as a plug-in: <c>bandit</c> (<see cref="BanditEnvironment"/>), <c>cartpole</c>
/// (<see cref="CartPoleEnvironment"/>, Gymnasium's CartPole-v1), <c>pendulum</c> (<see cref="PendulumEnvironment"/>,
/// Pendulum-v1, a box action) and <c>mountain-car</c> (<see cref="MountainCarEnvironment"/>, MountainCar-v0), each kind
/// reached directly here and each environment made directly (<c>new CartPoleEnvironment()</c>). They observe float
/// arrays, so <c>ModulePolicy</c> (Idrak.Reinforcement) trains in them on-policy, and <c>OffPolicyTrainer</c> (DQN) in
/// the discrete ones. <see cref="Kinds"/> lists the four for a caller that picks one by its name (the idrak tool's
/// <c>--env</c>, ReinforcementTrainer.Kind), each reading its options by key (<see cref="BanditOptions.FromOptions"/>, ...).
/// </summary>
public static class ClassicControlPlugin
{
    /// <summary>The <c>bandit</c> kind (its options by key: its FromOptions).</summary>
    public static IEnvironmentKind BanditKind { get; } = new ClassicKind(BanditEnvironment.KindName, typeof(int), o => new BanditEnvironment(BanditOptions.FromOptions(o)));

    /// <summary>The <c>cartpole</c> kind (Gymnasium's CartPole-v1) (its options by key: its FromOptions).</summary>
    public static IEnvironmentKind CartPoleKind { get; } = new ClassicKind(CartPoleEnvironment.KindName, typeof(int), o => new CartPoleEnvironment(CartPoleOptions.FromOptions(o)));

    /// <summary>The <c>pendulum</c> kind (Gymnasium's Pendulum-v1, a box action) (its options by key: its FromOptions).</summary>
    public static IEnvironmentKind PendulumKind { get; } = new ClassicKind(PendulumEnvironment.KindName, typeof(float[]), o => new PendulumEnvironment(PendulumOptions.FromOptions(o)));

    /// <summary>The <c>mountain-car</c> kind (Gymnasium's MountainCar-v0) (its options by key: its FromOptions).</summary>
    public static IEnvironmentKind MountainCarKind { get; } = new ClassicKind(MountainCarEnvironment.KindName, typeof(int), o => new MountainCarEnvironment(MountainCarOptions.FromOptions(o)));

    /// <summary>The four kinds.</summary>
    public static IReadOnlyList<IEnvironmentKind> Kinds { get; } = [BanditKind, CartPoleKind, PendulumKind, MountainCarKind];

    // A classic kind: its environments observe float arrays, draw nothing when they are made (every one of a kind with the
    // same options is the same environment) and keep no shared state, so creating one costs its arrays.
    private sealed class ClassicKind(string name, Type actionType, Func<IReadOnlyDictionary<string, string>?, IEnvironment> create) : IEnvironmentKind
    {
        public string Name => name;

        public Type ObservationType => typeof(float[]);

        public Type ActionType => actionType;

        // The kind's options by key, read by its own FromOptions (an option it does not take is refused, naming its own).
        public IEnvironment Create(EnvironmentRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            return create(request.Options);
        }
    }
}
