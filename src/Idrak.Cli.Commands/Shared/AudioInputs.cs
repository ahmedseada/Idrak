// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Models;

namespace Idrak.Cli.Shared;

/// <summary>
/// Sounds given to an audio-language model on the command line (<c>run --audio</c>, <c>chat --audio</c>), beside
/// <see cref="ImageInputs"/>: the files as chat audio parts (<see cref="ChatAudio"/>, the bytes as they are: the model's
/// audio family decodes them), and how a chat generator reads them: the model's audio part
/// (<see cref="PretrainedModel.OpenPart"/>, with the trained tensors an adapter or a fine-tune brought), or, for a model
/// that loaded without it, <see cref="ChatAudioParts"/> over <see cref="AudioLanguage.Attach"/> (a plug-in given with <c>-P</c>, or the tool's own).
/// </summary>
internal static class AudioInputs
{
    /// <summary>The files as chat audio parts; a usage error names a file that does not exist.</summary>
    public static IReadOnlyList<ChatAudio> Read(IEnumerable<string> paths)
    {
        var sounds = new List<ChatAudio>();
        foreach (string path in paths)
        {
            sounds.Add(File.Exists(path) ? ChatAudio.FromFile(path) : throw new UsageException($"Sound file not found: {path}"));
        }

        return sounds;
    }

    /// <summary>
    /// How a chat generator reads <paramref name="model"/>'s sounds (a source for <c>ChatGenerator.Parts</c>, disposed by
    /// the caller), or null with the reason when it reads none: a model without <c>audio_config</c> (no reason), or one
    /// whose audio family is neither a plug-in's (<paramref name="plugins"/>: what the <c>-P</c> assemblies provide, asked
    /// first) nor the tool's (Idrak.Audio.Plugins' <c>BuiltInAudioFamilies.AudioLanguage</c>; its message names them).
    /// </summary>
    public static ISoftPartSource? For(PretrainedModel model, IReadOnlyList<object> plugins, out string? reason)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(plugins);
        reason = null;
        try
        {
            if (model.Parts.Contains(ChatParts.Audio))
            {
                return model.OpenPart(ChatParts.Audio, model.Device);
            }

            IReadOnlyList<IAudioFamily> families = [.. plugins.OfType<IAudioFamily>(), .. Idrak.Audio.Plugins.BuiltInAudioFamilies.AudioLanguage];
            return AudioLanguage.Attach(model, families: families) is { } audio ? new ChatAudioParts(audio) : null;
        }
        catch (NotSupportedException e)
        {
            reason = Messages.T("{0} Load its plug-in with -P (--plugin).", e.Message);
            return null;
        }
    }
}
