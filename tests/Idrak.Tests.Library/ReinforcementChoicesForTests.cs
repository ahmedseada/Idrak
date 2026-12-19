// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Reinforcement;
using Idrak.Reinforcement;
using Idrak.Reinforcement.Plugins.Classic;
using Idrak.Reinforcement.Plugins.Coding;
using Idrak.Reinforcement.Plugins.CSharp;
using Idrak.Text.Abstractions;
using Idrak.Text.Reinforcement;

// What the reinforcement tests hand over where the registries were: the environment kinds a name is looked for among (as
// the idrak tool composes them), the coding languages and sandboxes, and the stop agreement a run picks.
internal abstract partial class Tests
{
    // The coding languages Idrak.Text.Plugins brings (C#, TypeScript, Angular, Python), as the tool hands them over.
    internal static IReadOnlyList<ICodingLanguage> TestCodingLanguages { get; } =
    [
        Idrak.Text.Plugins.CSharp.CSharpLanguagePlugin.Language, Idrak.Text.Plugins.TypeScript.TypeScriptLanguagePlugin.TypeScript,
        Idrak.Text.Plugins.TypeScript.TypeScriptLanguagePlugin.Angular, Idrak.Text.Plugins.Python.PythonLanguagePlugin.Language,
    ];

    // The kinds a name is looked for among: Idrak.Text's prompts, the classic control kinds, the coding kind and the C# variant.
    internal static IReadOnlyList<IEnvironmentKind> TestKinds { get; } =
    [
        new PromptsEnvironmentKind { Families = Idrak.Text.Plugins.BuiltInFamilies.All, DeviceKinds = Idrak.Gpu.BuiltInDevices.All },
        .. ClassicControlPlugin.Kinds,
        new CodingEnvironmentKind { AvailableLanguages = TestCodingLanguages, Families = Idrak.Text.Plugins.BuiltInFamilies.All, DeviceKinds = Idrak.Gpu.BuiltInDevices.All },
        new CodingEnvironmentKind(new CSharpEnvironmentVariant()) { AvailableLanguages = TestCodingLanguages, Rewards = [.. CodingRewards.All, .. CSharpRewards.All] },
    ];

    // The library's estimator and policy loss by name (ReinforcementChoices), made with a run's defaults and `options`.
    internal static IAdvantageEstimator LibraryEstimator(string name, IReadOnlyDictionary<string, string>? options = null) =>
        ReinforcementChoices.Estimator(name, new ReinforcementOptions { EstimatorOptions = options });

    internal static IPolicyLoss LibraryLoss(string name, IReadOnlyDictionary<string, string>? options = null) =>
        ReinforcementChoices.PolicyLoss(new ReinforcementOptions { Algorithm = name, LossOptions = options });

    // The library's reward of a name with its options, as one function: scored through Idrak.Text's reward expression (the
    // options written term.key), so it is the reward a run's expression of that name makes; an option by key at a call is
    // refused (the options are the reward's own, given here).
    internal sealed class LibraryReward(string name, IReadOnlyDictionary<string, string>? given = null) : IRewardFunction
    {
        public string Name => name;

        public ValueTask<float[]> ScoreAsync(IReadOnlyList<RewardInput> inputs, IReadOnlyDictionary<string, string>? options = null, CancellationToken cancellationToken = default)
        {
            if (options is { Count: > 0 })
            {
                throw new ArgumentException($"The reward {name} takes its options when it is made (given '{string.Join("', '", options.Keys)}').", nameof(options));
            }

            // The library's sum is its terms' expression (a reward expression's terms are never sum itself), the terms'
            // options as they are (term.key); any other reward is one term, its options prefixed with its name.
            if (string.Equals(name, TextRewards.Sum, StringComparison.OrdinalIgnoreCase))
            {
                string terms = given is not null && given.TryGetValue("terms", out var t) ? t : throw new ArgumentException($"The reward {name} needs its terms.");
                var rest = given.Where(p => p.Key != "terms").ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
                return TextRewards.ScoreAsync(terms, inputs, rest, families: Idrak.Text.Plugins.BuiltInFamilies.All, cancellationToken: cancellationToken);
            }

            var prefixed = given?.ToDictionary(p => $"{name}.{p.Key}", p => p.Value, StringComparer.Ordinal);
            return TextRewards.ScoreAsync(name, inputs, prefixed, families: Idrak.Text.Plugins.BuiltInFamilies.All, cancellationToken: cancellationToken);
        }
    }

    // A reward by name as a run's expression finds it among those the coding kinds hand over (the coding and C# plug-ins'),
    // else the library's.
    internal static IRewardFunction TestReward(string name) =>
        CodingRewards.All.Concat(CSharpRewards.All).FirstOrDefault(r => string.Equals(r.Name, name, StringComparison.OrdinalIgnoreCase)) ?? new LibraryReward(name);

    // Sequences of random ids (12 to 59 each, the second half trained), drawn from `seed` (the reinforcement text tests' data).
    internal static List<TrainingSequence> RandomSequences(int count, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ =>
        {
            int n = random.Next(12, 60);
            return new TrainingSequence([.. Enumerable.Range(0, n).Select(_ => random.Next(256))], [.. Enumerable.Range(0, n).Select(i => i >= n / 2)]);
        })];
    }

    // The kind of `name` among TestKinds.
    internal static IEnvironmentKind KindOf(string name) => ReinforcementTrainer.Kind(name, TestKinds);

    // The stop agreement a trainer takes over `collectives`, as it picks it among the providers handed over (the options' name, or auto).
    internal static IStopAgreement StopOf(ICollectives collectives, ClusterOptions? options = null)
    {
        var o = options ?? collectives.Context?.Options ?? new ClusterOptions { Providers = ClusterBuiltInProviders, DeviceKinds = Idrak.Gpu.BuiltInDevices.All };
        return ClusterProviders.StopAgreement(o.Providers, collectives, o.StopAgreement).Create(collectives, o);
    }
}
