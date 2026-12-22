// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Reinforcement;
using Idrak.Audio.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Cli.Shared;

/// <summary>
/// The families a command reads models with: what the plug-ins (<c>-P</c>, <see cref="CommandContext.Plugins"/>) provide,
/// in their order, then the tool's own packages'. Each is a list walked in order where a checkpoint comes in (its name
/// compared with each family's own names), so an outside package's family is found before the tool's, and a name none
/// states fails with "not registered". With no plug-in providing any, the tool's lists themselves.
/// </summary>
internal static class ToolFamilies
{
    /// <summary>The tool's text families (Idrak.Text.Plugins'), for the commands that read text models only.</summary>
    public static IFamilyProvider Text => Idrak.Text.Plugins.BuiltInFamilies.All;

    /// <summary>
    /// The tool's model families: Idrak.Text.Plugins' text families, Idrak.Vision.Plugins' vision-language ones (with
    /// their vision parts) and Idrak.Audio.Plugins' audio-language decoders.
    /// </summary>
    public static IFamilyProvider Models { get; } = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Vision.Plugins.BuiltInVisionFamilies.All);

    /// <summary>
    /// The family providers the plug-ins provide (<paramref name="context"/> null: none), in their order, then
    /// <paramref name="own"/> (the tool's <see cref="Models"/> when null), joined (<see cref="FamilyProviders.Join"/>).
    /// </summary>
    public static IFamilyProvider Of(CommandContext? context, IFamilyProvider? own = null)
    {
        own ??= Models;
        if (context is null)
        {
            return own;
        }

        List<IFamilyProvider>? providers = null;
        foreach (var provided in context.Plugins)
        {
            if (provided is IFamilyProvider provider)
            {
                (providers ??= []).Add(provider);
            }
        }

        return providers is null ? own : FamilyProviders.Join([.. providers, own]);
    }

    /// <summary>The vision family of <see cref="Of"/> (the plug-ins' first) that states <paramref name="architecture"/>, or null.</summary>
    public static IVisionFamily? VisionFamilyOf(CommandContext? context, string architecture)
    {
        ArgumentNullException.ThrowIfNull(architecture);
        foreach (var family in Of(context).VisionFamilies)
        {
            if (family.Names.Contains(architecture, StringComparer.Ordinal))
            {
                return family;
            }
        }

        return null;
    }

    /// <summary>The speech recognition families: the plug-ins', then Idrak.Audio.Plugins' (Whisper, IdrakAudio).</summary>
    public static IReadOnlyList<ISpeechFamily> Speech(CommandContext? context) => Joined(context, Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech);

    /// <summary>The speech synthesis families: the plug-ins', then Idrak.Audio.Plugins' (IdrakAudio, VITS).</summary>
    public static IReadOnlyList<ISpeechSynthesisFamily> Synthesis(CommandContext? context) => Joined(context, Idrak.Audio.Plugins.BuiltInAudioFamilies.Synthesis);

    /// <summary>The voice converter families: the plug-ins', then Idrak.Audio.Plugins' (OpenVoice).</summary>
    public static IReadOnlyList<IVoiceConverterFamily> VoiceConverters(CommandContext? context) => Joined(context, Idrak.Audio.Plugins.BuiltInAudioFamilies.VoiceConverters);

    /// <summary>The environment kinds <c>idrak reinforce --env NAME</c> looks for a name among: the plug-ins', then the tool's (<see cref="EnvironmentChoices"/>).</summary>
    public static IReadOnlyList<IEnvironmentKind> EnvironmentKinds(CommandContext? context) => Joined(context, EnvironmentChoices.Kinds(context));

    // What the plug-ins provide of T, in their order, then `own`; `own` itself where they provide none.
    private static IReadOnlyList<T> Joined<T>(CommandContext? context, IReadOnlyList<T> own)
    {
        if (context is null)
        {
            return own;
        }

        List<T>? joined = null;
        foreach (var provided in context.Plugins)
        {
            if (provided is T item)
            {
                (joined ??= []).Add(item);
            }
        }

        return joined is null ? own : [.. joined, .. own];
    }
}
