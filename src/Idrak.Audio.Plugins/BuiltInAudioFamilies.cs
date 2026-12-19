// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Audio.Plugins.IdrakAudio;
using Idrak.Audio.Plugins.OpenVoice;
using Idrak.Audio.Plugins.Vits;
using Idrak.Audio.Plugins.Whisper;

namespace Idrak.Audio.Plugins;

/// <summary>
/// The families this package brings, as the lists Idrak.Audio's loaders take from their caller (each walked in order,
/// each family's name compared with the checkpoint's architecture): <c>SpeechModelOptions.Families</c>,
/// <c>SpeechSynthesisLoadOptions.Families</c>, <c>VoiceConverterLoadOptions.Families</c> and the families
/// <c>AudioLanguage.Attach</c> takes. An app hands over these, its own, or both.
/// </summary>
public static class BuiltInAudioFamilies
{
    /// <summary>The speech recognition families: Whisper, then IdrakAudio's.</summary>
    public static IReadOnlyList<ISpeechFamily> Speech { get; } = Array.AsReadOnly<ISpeechFamily>([new WhisperFamily(), new IdrakAudioFamily()]);

    /// <summary>The speech synthesis families: IdrakAudio's, then VITS.</summary>
    public static IReadOnlyList<ISpeechSynthesisFamily> Synthesis { get; } = Array.AsReadOnly<ISpeechSynthesisFamily>([new IdrakAudioSynthesisFamily(), new VitsSpeechFamily()]);

    /// <summary>The voice converter families: OpenVoice.</summary>
    public static IReadOnlyList<IVoiceConverterFamily> VoiceConverters { get; } = Array.AsReadOnly<IVoiceConverterFamily>([new OpenVoiceFamily()]);

    /// <summary>The audio-language families (an audio part beside a text decoder): IdrakAudio's.</summary>
    public static IReadOnlyList<IAudioFamily> AudioLanguage { get; } = Array.AsReadOnly<IAudioFamily>([new IdrakAudioLanguageFamily()]);

    /// <summary>
    /// The "audio" model part over <see cref="AudioLanguage"/> (Idrak.Audio's <c>AudioParts.Of</c>), for the parts a model's
    /// load or creation is handed (<c>PretrainedOptions.ModelParts</c>, <c>CreateOptions.ModelParts</c>).
    /// </summary>
    public static IModelPart ModelPart { get; } = AudioParts.Of(AudioLanguage);
}
