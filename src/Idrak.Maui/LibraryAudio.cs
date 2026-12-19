// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Audio.Abstractions;

namespace Idrak.Maui;

/// <summary>
/// The library's audio parts as the labs name them: its captures, playbacks, encoders and codecs' extensions, and its
/// processors after the app's own (<see cref="IdrakMauiOptions.AudioProcessors"/>). A name is found by walking the list,
/// each part's own name compared (ignoring case); another is refused as not registered, naming the parts there are.
/// </summary>
internal static class LibraryAudio
{
    /// <summary>The library's captures' names, in order (<see cref="AudioCaptures.Library"/>).</summary>
    public static IReadOnlyList<string> CaptureNames { get; } = [.. AudioCaptures.Library.Select(c => c.Name)];

    /// <summary>The library's playbacks' names, in order (<see cref="AudioPlaybacks.Library"/>).</summary>
    public static IReadOnlyList<string> PlaybackNames { get; } = [.. AudioPlaybacks.Library.Select(p => p.Name)];

    /// <summary>The library's encoders' names, in order (<see cref="AudioEncoders.Library"/>: wav, mp3).</summary>
    public static IReadOnlyList<string> EncoderNames { get; } = [.. AudioEncoders.Library.Select(e => e.Name)];

    /// <summary>The extensions the library's codecs read, with the dot (".wav"), in the codecs' order.</summary>
    public static IReadOnlyList<string> Extensions { get; } =
        [.. AudioCodecs.Library.SelectMany(c => c.Extensions).Select(e => e.StartsWith('.') ? e : "." + e)];

    /// <summary>The library's encoder named <paramref name="name"/> (wav, mp3).</summary>
    /// <exception cref="NotSupportedException">None of the library's has that name: not registered.</exception>
    public static IAudioEncoder Encoder(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (var encoder in AudioEncoders.Library)
        {
            if (encoder.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return encoder;
            }
        }

        throw new NotSupportedException($"The audio encoder '{name}' is not registered (the library's: {string.Join(", ", EncoderNames)}).");
    }

    /// <summary>
    /// The capture a lab records with: the one <paramref name="name"/> names (the first of <paramref name="own"/> of that
    /// name, else the library's, <see cref="AudioCaptures.Of"/>); with no name, the first of <paramref name="own"/> that can
    /// record here, else the library's first that can (<see cref="AudioCaptures.ForThisMachine"/>).
    /// </summary>
    /// <exception cref="ArgumentException">A name none of them has: not registered.</exception>
    public static IAudioCapture Capture(string? name, IReadOnlyList<IAudioCapture> own)
    {
        ArgumentNullException.ThrowIfNull(own);
        foreach (var capture in own)
        {
            if (name is { Length: > 0 } ? capture.Name.Equals(name, StringComparison.OrdinalIgnoreCase) : capture.IsAvailable(out _))
            {
                return capture;
            }
        }

        return name is { Length: > 0 } ? AudioCaptures.Of(name) : AudioCaptures.ForThisMachine();
    }

    /// <summary>
    /// The playback a lab plays on: the one <paramref name="name"/> names (the first of <paramref name="own"/> of that name,
    /// else the library's, <see cref="AudioPlaybacks.Of"/>); with no name, the first of <paramref name="own"/> that can play
    /// here, else the library's first that can (<see cref="AudioPlaybacks.ForThisMachine"/>).
    /// </summary>
    /// <exception cref="ArgumentException">A name none of them has: not registered.</exception>
    public static IAudioPlayback Playback(string? name, IReadOnlyList<IAudioPlayback> own)
    {
        ArgumentNullException.ThrowIfNull(own);
        foreach (var playback in own)
        {
            if (name is { Length: > 0 } ? playback.Name.Equals(name, StringComparison.OrdinalIgnoreCase) : playback.IsAvailable(out _))
            {
                return playback;
            }
        }

        return name is { Length: > 0 } ? AudioPlaybacks.Of(name) : AudioPlaybacks.ForThisMachine();
    }

    /// <summary>The processors a pipeline may name: <paramref name="own"/> in order, then the library's of a name none of them has.</summary>
    public static IReadOnlyList<IAudioProcessor> Processors(IReadOnlyList<IAudioProcessor> own)
    {
        ArgumentNullException.ThrowIfNull(own);
        var all = new List<IAudioProcessor>(own.Count + AudioProcessors.Library.Count);
        all.AddRange(own);
        foreach (var processor in AudioProcessors.Library)
        {
            if (Named(own, processor.Name) is null)
            {
                all.Add(processor);
            }
        }

        return all;
    }

    /// <summary>The processor named <paramref name="name"/>: the first of <paramref name="own"/> of that name, else the library's; null when none is.</summary>
    public static IAudioProcessor? Processor(string name, IReadOnlyList<IAudioProcessor> own)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(own);
        return Named(own, name) ?? Named(AudioProcessors.Library, name);
    }

    private static IAudioProcessor? Named(IReadOnlyList<IAudioProcessor> processors, string name)
    {
        foreach (var processor in processors)
        {
            if (processor.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return processor;
            }
        }

        return null;
    }
}
