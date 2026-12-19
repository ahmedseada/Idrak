// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Audio.Abstractions;

/// <summary>
/// Turns a spectrogram a model produced into sound. The frames are rows (<c>[frames, mels]</c> log-mel as
/// the "log-mel" extractor lays them out, with the <see cref="AudioFeatureOptions"/> the vocoder
/// was made with saying the rate, window, hop, mel count and normalisation).
/// </summary>
public interface IVocoder
{
    /// <summary>The vocoder's name, e.g. "griffin-lim".</summary>
    string Name { get; }

    /// <summary>The rate of the sound it makes.</summary>
    int SampleRate { get; }

    /// <summary>The mel bands a frame holds.</summary>
    int Mels { get; }

    /// <summary>The sound of <paramref name="logMel"/> (<c>[frames, mels]</c>): one channel at <see cref="SampleRate"/>, frames × hop samples.</summary>
    AudioData Synthesize(Tensor logMel, Device device);
}

/// <summary>
/// The vocoders' names. Built in (Idrak.Audio): "griffin-lim" (<see cref="GriffinLimVocoder"/>: no weights, the phases
/// recovered by iteration, made for any mel layout), by its name (<see cref="Of"/>); a vocoder of its own weights (HiFi-GAN's)
/// is loaded from its folder.
/// </summary>
public static class Vocoders
{
    /// <summary>The library's default vocoder, "griffin-lim".</summary>
    public static string DefaultName => GriffinLimVocoder.DefaultName;

    /// <summary>The library's names, in order: griffin-lim.</summary>
    public static IReadOnlyList<string> Names { get; } = Array.AsReadOnly([GriffinLimVocoder.DefaultName]);

    /// <summary>
    /// The library's vocoder <paramref name="name"/> (griffin-lim, case ignored) for the mel layout of
    /// <paramref name="options"/>. A vocoder of its own weights (HiFi-GAN's) is loaded from its folder, not by a name.
    /// </summary>
    /// <exception cref="ArgumentException">Another name: not registered, the message naming the library's.</exception>
    public static IVocoder Of(string name, AudioFeatureOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        return string.Equals(name, GriffinLimVocoder.DefaultName, StringComparison.OrdinalIgnoreCase) ? new GriffinLimVocoder(options)
            : throw new ArgumentException($"The vocoder '{name}' is not registered (the library's: {GriffinLimVocoder.DefaultName}; HiFi-GAN loads from its folder).", nameof(name));
    }
}
