// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Reinforcement;
using Idrak.Reinforcement.Abstractions;

namespace Idrak.Reinforcement;

/// <summary>
/// This package's policy losses, advantage estimators and Q-learning loss by name: a switch over its own names (case
/// ignored), each made with the run's settings and then the run's extra options by key (<see cref="ReinforcementOptions.LossOptions"/>,
/// <see cref="ReinforcementOptions.EstimatorOptions"/>, <see cref="OffPolicyOptions.LossOptions"/>), each key one the
/// loss or estimator takes. Any other name fails with "not registered", naming the library's; an app's own is handed over
/// as itself (<see cref="ReinforcementTrainer{TObservation, TAction}.Loss"/>, <see cref="ReinforcementTrainer{TObservation, TAction}.Estimator"/>,
/// <see cref="OffPolicyTrainer.Loss"/>).
/// </summary>
public static class ReinforcementChoices
{
    /// <summary>The policy loss <paramref name="options"/>' algorithm names (reinforce, ppo, grpo), made with its settings.</summary>
    /// <exception cref="NotSupportedException">The algorithm is not the library's.</exception>
    /// <exception cref="ArgumentException">An option the loss does not take, or a value out of its range.</exception>
    public static IPolicyLoss PolicyLoss(ReinforcementOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string name = options.Algorithm;
        bool reinforce = Is(name, ReinforcementNames.Reinforce), ppo = Is(name, ReinforcementNames.Ppo), grpo = Is(name, ReinforcementNames.Grpo);
        if (!reinforce && !ppo && !grpo)
        {
            throw NotRegistered("policy loss", name, ReinforcementNames.Algorithms, "ReinforcementTrainer.Loss");
        }

        // The run's settings first (the normalization each loss's own unless set), then the extra options by key.
        float clip = options.Clip, kl = options.KlWeight, entropy = options.EntropyWeight, value = grpo ? 0f : options.ValueWeight, constant = 0f;
        float? clipHigh = null;
        string klEstimator = options.KlEstimator, normalize = options.Normalization ?? (grpo ? "sequence" : "token");
        string what = $"policy loss {name}";
        foreach (var (key, text) in Each(options.LossOptions))
        {
            switch (key)
            {
                case ReinforcementNames.EntropyKey:
                    entropy = Number(what, key, text);
                    break;
                case ReinforcementNames.NormalizeKey:
                    normalize = text;
                    break;
                case ReinforcementNames.ConstantKey:
                    constant = Number(what, key, text);
                    break;
                case ReinforcementNames.ValueKey when !grpo:
                    value = Number(what, key, text);
                    break;
                case ReinforcementNames.ClipKey when !reinforce:
                    clip = Number(what, key, text);
                    break;
                case ReinforcementNames.ClipHighKey when !reinforce:
                    clipHigh = Number(what, key, text);
                    break;
                case ReinforcementNames.KlKey when !reinforce:
                    kl = Number(what, key, text);
                    break;
                case ReinforcementNames.KlEstimatorKey when !reinforce:
                    klEstimator = text;
                    break;
                default:
                    throw Unknown(what, key, reinforce
                        ? [ReinforcementNames.EntropyKey, ReinforcementNames.ValueKey, ReinforcementNames.NormalizeKey, ReinforcementNames.ConstantKey]
                        : grpo
                            ? [ReinforcementNames.ClipKey, ReinforcementNames.ClipHighKey, ReinforcementNames.KlKey, ReinforcementNames.KlEstimatorKey, ReinforcementNames.EntropyKey,
                                ReinforcementNames.NormalizeKey, ReinforcementNames.ConstantKey]
                            : [ReinforcementNames.ClipKey, ReinforcementNames.ClipHighKey, ReinforcementNames.ValueKey, ReinforcementNames.EntropyKey, ReinforcementNames.KlKey,
                                ReinforcementNames.KlEstimatorKey, ReinforcementNames.NormalizeKey, ReinforcementNames.ConstantKey]);
            }
        }

        return reinforce
            ? new ReinforceLoss(entropy, value, normalize, constant)
            : new ClippedRatioLoss(ppo ? ReinforcementNames.Ppo : ReinforcementNames.Grpo, normalize, clip, clipHigh, kl, klEstimator, entropy, value, constant);
    }

    /// <summary>The advantage estimator <paramref name="name"/> names (gae, group, leave-one-out, returns), made with <paramref name="options"/>' settings.</summary>
    /// <exception cref="NotSupportedException">The name is not the library's.</exception>
    /// <exception cref="ArgumentException">An option the estimator does not take, or a value out of its range.</exception>
    public static IAdvantageEstimator Estimator(string name, ReinforcementOptions options)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(options);
        bool gae = Is(name, ReinforcementNames.Gae), group = Is(name, ReinforcementNames.Group), leaveOneOut = Is(name, ReinforcementNames.LeaveOneOut),
            returns = Is(name, ReinforcementNames.Returns);
        if (!gae && !group && !leaveOneOut && !returns)
        {
            throw NotRegistered("advantage estimator", name, ReinforcementNames.Estimators, "ReinforcementTrainer.Estimator");
        }

        float gamma = options.Gamma, lambda = options.Lambda, epsilon = 1e-4f;
        bool normalize = options.NormalizeAdvantages ?? false, scale = options.GroupScale ?? true;
        string baseline = "none", what = $"advantage estimator {name}";
        foreach (var (key, text) in Each(options.EstimatorOptions))
        {
            switch (key)
            {
                case ReinforcementNames.GammaKey when gae || returns:
                    gamma = Number(what, key, text);
                    break;
                case ReinforcementNames.LambdaKey when gae:
                    lambda = Number(what, key, text);
                    break;
                case ReinforcementNames.NormalizeAdvantagesKey when gae || returns:
                    normalize = Flag(what, key, text);
                    break;
                case ReinforcementNames.BaselineKey when returns:
                    baseline = text;
                    break;
                case ReinforcementNames.ScaleKey when group:
                    scale = Flag(what, key, text);
                    break;
                case ReinforcementNames.EpsilonKey when group:
                    epsilon = Number(what, key, text);
                    break;
                default:
                    throw Unknown(what, key, gae ? [ReinforcementNames.GammaKey, ReinforcementNames.LambdaKey, ReinforcementNames.NormalizeAdvantagesKey]
                        : group ? [ReinforcementNames.ScaleKey, ReinforcementNames.EpsilonKey]
                        : returns ? [ReinforcementNames.GammaKey, ReinforcementNames.BaselineKey, ReinforcementNames.NormalizeAdvantagesKey]
                        : []);
            }
        }

        return gae ? new GeneralizedAdvantageEstimator(gamma, lambda, normalize)
            : group ? new GroupAdvantageEstimator(scale, epsilon)
            : leaveOneOut ? new LeaveOneOutEstimator()
            : new ReturnsEstimator(gamma, baseline, normalize);
    }

    /// <summary>The Q-learning loss <paramref name="options"/>' algorithm names (dqn), made with its settings.</summary>
    /// <exception cref="NotSupportedException">The algorithm is not the library's.</exception>
    /// <exception cref="ArgumentException">An option the loss does not take, or a value out of its range.</exception>
    public static IQLoss QLoss(OffPolicyOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!Is(options.Algorithm, QLosses.Dqn))
        {
            throw NotRegistered("Q-learning loss", options.Algorithm, [QLosses.Dqn], "OffPolicyTrainer.Loss");
        }

        float huber = options.Huber ?? 1f;
        bool doubleQ = options.DoubleQ ?? false;
        string what = $"Q-learning loss {options.Algorithm}";
        foreach (var (key, text) in Each(options.LossOptions))
        {
            switch (key)
            {
                case QLosses.HuberKey:
                    huber = Number(what, key, text);
                    break;
                case QLosses.DoubleKey:
                    doubleQ = Flag(what, key, text);
                    break;
                default:
                    throw Unknown(what, key, [QLosses.HuberKey, QLosses.DoubleKey]);
            }
        }

        return new DqnLoss(huber, doubleQ);
    }

    /// <summary>Whether <paramref name="algorithm"/> is one of the library's Q-learning losses (an off-policy run's) rather than a policy loss.</summary>
    public static bool IsQLoss(string algorithm) => Is(algorithm, QLosses.Dqn);

    // The extra options by key, in the order given (none when null).
    private static IEnumerable<KeyValuePair<string, string>> Each(IReadOnlyDictionary<string, string>? options) => options ?? (IEnumerable<KeyValuePair<string, string>>)[];

    private static bool Is(string name, string library) => string.Equals(name?.Trim(), library, StringComparison.OrdinalIgnoreCase);

    private static NotSupportedException NotRegistered(string what, string name, IReadOnlyList<string> library, string handOver) =>
        new($"The {what} '{name}' is not registered (the library's: {string.Join(", ", library)}); an app's own is handed over as itself ({handOver}).");

    private static ArgumentException Unknown(string what, string key, IReadOnlyList<string> keys) =>
        new(keys.Count == 0 ? $"The {what} takes no option (given '{key}')." : $"The {what} takes no option '{key}' (its options: {string.Join(", ", keys)}).");

    private static float Number(string what, string key, string text) =>
        float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value)
            ? value
            : throw new ArgumentException($"The {what}'s option {key}={text} is not a number.");

    private static bool Flag(string what, string key, string text) =>
        bool.TryParse(text, out bool value) ? value
        : text is "1" ? true
        : text is "0" ? false
        : throw new ArgumentException($"The {what}'s option {key}={text} is not true or false.");
}
