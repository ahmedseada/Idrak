// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;

namespace Idrak.Audio;

/// <summary>
/// The "audio" model part: an audio-language model's audio side, stored beside its decoder under an <c>audio_config</c>,
/// read, made and opened through the family of the model's architecture among those handed over (<see cref="AudioParts.Of"/>).
/// Its source is a <see cref="ChatAudioParts"/> that trains when the family's part does (<see cref="IAudioTuningPart"/>).
/// </summary>
internal sealed class AudioModelPart(IReadOnlyList<IAudioFamily> families) : IModelPart
{
    // The family whose name the architecture is, among those handed over; null when none is.
    private IAudioFamily? FindFamily(string architecture)
    {
        foreach (var family in families)
        {
            if (string.Equals(family.Name, architecture, StringComparison.Ordinal))
            {
                return family;
            }
        }

        return null;
    }

    public string Kind => ChatParts.Audio;

    public bool In(JsonObject config) => AudioFamilies.HasAudio(config);

    // A checkpoint whose family is not found loads as its decoder alone (a note says why); its audio tensors stay unused
    // until the part is opened.
    public IReadOnlySet<string> StoredTensors(ModelPartCheckpoint checkpoint)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        if (FindFamily(checkpoint.Architecture) is null)
        {
            checkpoint.Notes.Add($"the audio part is not read: no audio family reads '{checkpoint.Architecture}'.");
            return new HashSet<string>();
        }

        return Read(checkpoint)?.StoredTensors ?? new HashSet<string>();
    }

    public CreatedModelPart Create(ModelPartRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var family = FindFamily(request.Architecture) as ICreatableAudioFamily
            ?? throw new NotSupportedException($"Audio family '{request.Architecture}' cannot make an audio part from a description (it reads checkpoints only).");
        var made = family.Create(request.Description, request.TextDim, request.Tokenizer, request.Seed);
        return new CreatedModelPart(made.Config, made.Tensors, made.Files);
    }

    public ITrainableSoftParts Open(ModelPartCheckpoint checkpoint, ModelPartOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var audio = Read(checkpoint) ?? throw new InvalidDataException($"The {checkpoint.Architecture} checkpoint holds no audio weights.");
        return new ChatAudioParts(audio, new AudioEncoderOptions { Device = options.Device, Trained = options.Trained }, options.Cache, ownsCache: true);
    }

    private IPretrainedAudio? Read(ModelPartCheckpoint checkpoint)
    {
        if (!AudioFamilies.HasAudio(checkpoint.Config))
        {
            throw new InvalidDataException($"The {checkpoint.Architecture} config.json has no audio_config.");
        }

        var family = FindFamily(checkpoint.Architecture)
            ?? throw new NotSupportedException($"The audio family '{checkpoint.Architecture}' is not registered: none of the families handed over states it ({string.Join(", ", families.Select(f => f.Name))}).");
        return family.Read(new AudioCheckpoint(checkpoint.Architecture, checkpoint.Config, checkpoint.Tensors, checkpoint.Folder, checkpoint.Open, checkpoint.Notes));
    }
}

/// <summary>
/// The audio model part, for the parts a model's load or creation is handed (<c>PretrainedOptions.ModelParts</c>,
/// <c>CreateOptions.ModelParts</c>): its "audio" kind read, made and opened through the family of the model's architecture
/// among the families handed over (Idrak.Audio.Plugins' <c>BuiltInAudioFamilies.AudioLanguage</c>, say).
/// </summary>
public static class AudioParts
{
    /// <summary>The "audio" model part over <paramref name="families"/>, walked in order, each one's name compared.</summary>
    public static IModelPart Of(IReadOnlyList<IAudioFamily> families)
    {
        ArgumentNullException.ThrowIfNull(families);
        return new AudioModelPart(families);
    }
}
