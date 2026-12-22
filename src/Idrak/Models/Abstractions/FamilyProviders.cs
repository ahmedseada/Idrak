// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models.Abstractions;

/// <summary>
/// Family lists made from others (<see cref="IFamilyProvider"/>). <see cref="Join"/> puts several providers one after
/// another, so a checkpoint's name is matched against the first provider's families before the next one's (an outside
/// package's before a tool's own). <see cref="Of"/> makes a provider of loose families. Each list is made once, when the
/// provider is made, as the providers' lists one after another; nothing is added later, and nothing is looked up by a key:
/// a name is found by walking the lists where the checkpoint comes in, as with any provider.
/// </summary>
public static class FamilyProviders
{
    /// <summary>
    /// The providers' lists joined in order: each list (<see cref="IFamilyProvider.Families"/>,
    /// <see cref="IFamilyProvider.GgufArchitectures"/>, ..., <see cref="IFamilyProvider.Seq2SeqFamilies"/>) is the first
    /// provider's, then the second's, and so on. One provider is returned as it is.
    /// </summary>
    /// <exception cref="ArgumentNullException">The list or one of its providers is null.</exception>
    public static IFamilyProvider Join(IReadOnlyList<IFamilyProvider> providers)
    {
        ArgumentNullException.ThrowIfNull(providers);
        foreach (var provider in providers)
        {
            ArgumentNullException.ThrowIfNull(provider, nameof(providers));
        }

        return providers.Count == 1 ? providers[0] : new Joined(providers);
    }

    /// <summary>A provider of <paramref name="families"/> alone (its other lists empty), for a package that hands over a few families.</summary>
    /// <exception cref="ArgumentNullException">The list or one of its families is null.</exception>
    public static IFamilyProvider Of(IReadOnlyList<IPretrainedArchitecture> families)
    {
        ArgumentNullException.ThrowIfNull(families);
        foreach (var family in families)
        {
            ArgumentNullException.ThrowIfNull(family, nameof(families));
        }

        return new Loose(Array.AsReadOnly([.. families]));
    }

    private sealed class Loose(IReadOnlyList<IPretrainedArchitecture> families) : IFamilyProvider
    {
        public IReadOnlyList<IPretrainedArchitecture> Families { get; } = families;
    }

    private sealed class Joined(IReadOnlyList<IFamilyProvider> providers) : IFamilyProvider
    {
        public IReadOnlyList<IPretrainedArchitecture> Families { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.Families)]);

        public IReadOnlyList<IGgufArchitecture> GgufArchitectures { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.GgufArchitectures)]);

        public IReadOnlyList<IGgufPreTokenizer> GgufPreTokenizers { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.GgufPreTokenizers)]);

        public IReadOnlyList<IGgufChatTemplate> GgufChatTemplates { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.GgufChatTemplates)]);

        public IReadOnlyList<IToolCallFormat> ToolCallFormats { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.ToolCallFormats)]);

        public IReadOnlyList<IVisionFamily> VisionFamilies { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.VisionFamilies)]);

        public IReadOnlyList<IPretrainedEncoderFamily> EncoderFamilies { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.EncoderFamilies)]);

        public IReadOnlyList<IPretrainedSeq2SeqFamily> Seq2SeqFamilies { get; } = Array.AsReadOnly([.. providers.SelectMany(p => p.Seq2SeqFamilies)]);
    }
}
