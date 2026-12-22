// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Reinforcement;
using Idrak.Reinforcement.Plugins.Classic;
using Idrak.Reinforcement.Plugins.Coding;
using Idrak.Reinforcement.Plugins.CSharp;
using Idrak.Text.Reinforcement;

namespace Idrak.Cli.Shared;

/// <summary>
/// The environment kinds the tool's <c>idrak reinforce --env NAME</c> picks one of by its name (ReinforcementTrainer.Kind):
/// Idrak.Text's prompts, Idrak.Reinforcement.Plugins' classic control kinds (bandit, cartpole, pendulum, mountain-car),
/// its coding kind and the C# coding variant, the coding kinds with the tool's coding languages and sandboxes
/// (<see cref="CodingChoices"/>) and the C# variant with the C# rewards beside the coding ones; a judge reward term reads its
/// model with the plug-ins' text families, then Idrak.Text.Plugins' (<see cref="ToolFamilies.Of"/>), and finds its device in
/// Idrak.Gpu's kinds. The plug-ins' own kinds come before these (<see cref="ToolFamilies.EnvironmentKinds"/>).
/// </summary>
internal static class EnvironmentChoices
{
    /// <summary>The tool's kinds, in the order a name is looked for, their judges reading models through <paramref name="context"/>'s families.</summary>
    public static IReadOnlyList<IEnvironmentKind> Kinds(CommandContext? context)
    {
        var families = ToolFamilies.Of(context, ToolFamilies.Text);
        return
        [
            new PromptsEnvironmentKind { Families = families, DeviceKinds = Idrak.Gpu.BuiltInDevices.All },
            .. ClassicControlPlugin.Kinds,
            new CodingEnvironmentKind
            {
                AvailableLanguages = CodingChoices.Languages, AvailableSandboxes = CodingChoices.Sandboxes, Families = families, DeviceKinds = Idrak.Gpu.BuiltInDevices.All,
            },
            new CodingEnvironmentKind(new CSharpEnvironmentVariant())
            {
                AvailableLanguages = CodingChoices.Languages, AvailableSandboxes = CodingChoices.Sandboxes, Rewards = [.. CodingRewards.All, .. CSharpRewards.All],
                Families = families, DeviceKinds = Idrak.Gpu.BuiltInDevices.All,
            },
        ];
    }
}
