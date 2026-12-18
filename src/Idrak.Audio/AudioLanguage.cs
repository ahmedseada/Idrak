// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models;

namespace Idrak.Audio;

/// <summary>
/// The audio side of a loaded audio-language model, read beside it: core's <see cref="PretrainedModel"/> knows no audio
/// part, so this package reads it from the model's folder through the family of the model's architecture, opening the
/// checkpoint again as a vision family's checkpoint is opened. The family is the first of those handed over whose name the
/// architecture is.
/// </summary>
public static class AudioLanguage
{
    // The family of the architecture among `families`; refused, not registered, where none states it.
    private static IAudioFamily FindFamily(string architecture, IReadOnlyList<IAudioFamily> families)
    {
        foreach (var family in families)
        {
            if (string.Equals(family.Name, architecture, StringComparison.Ordinal))
            {
                return family;
            }
        }

        throw new NotSupportedException(families.Count == 0
            ? $"The audio family '{architecture}' is not registered: no family was handed over (give the families, such as Idrak.Audio.Plugins' BuiltInAudioFamilies.AudioLanguage)."
            : $"The audio family '{architecture}' is not registered: none of the families handed over states it ({string.Join(", ", families.Select(f => f.Name))}).");
    }

    // The library's checkpoint format that opens the path, each asked in turn (PretrainedModel.FormatOf: a .gguf file, else a
    // model folder of safetensors).
    private static ICheckpointFormat FormatFor(string path) => Idrak.Models.PretrainedModel.FormatOf(path, null);

    /// <summary>
    /// The audio part of <paramref name="model"/> as its family reads it: null for a model whose config.json has no
    /// <c>audio_config</c> (a text-only or vision-language checkpoint), else the family's reading of the checkpoint
    /// (null again when that checkpoint holds no audio weights).
    /// </summary>
    /// <param name="model">A loaded model (its folder holds config.json and the checkpoint).</param>
    /// <param name="architecture">The architecture name to match the family by; config.json's first "architectures" entry when null.</param>
    /// <param name="notes">Where the family appends what it approximated; a new list when null.</param>
    /// <param name="families">The audio-language families, walked in order, each one's name compared; none: an audio part is refused as not registered.</param>
    /// <exception cref="NotSupportedException">The checkpoint has an audio part and none of <paramref name="families"/> states its architecture (not registered).</exception>
    /// <exception cref="InvalidDataException">The family found a tensor missing or of the wrong shape.</exception>
    public static IPretrainedAudio? Attach(PretrainedModel model, string? architecture = null, List<string>? notes = null, IReadOnlyList<IAudioFamily>? families = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        string name = architecture ?? (string?)model.Config["architectures"]?[0]
            ?? throw new InvalidDataException($"{model.Folder}: config.json names no architecture; pass the architecture name.");
        var family = AudioFamilies.HasAudio(model.Config) ? FindFamily(name, families ?? []) : null;
        if (family is null)
        {
            return null;
        }

        var format = FormatFor(model.Folder);
        using var tensors = format.Open(model.Folder);
        return family.Read(new AudioCheckpoint(name, model.Config, tensors, model.Folder, () => format.Open(model.Folder), notes ?? []));
    }
}
