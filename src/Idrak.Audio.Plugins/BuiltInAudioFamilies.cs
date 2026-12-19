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

    /// <summary>
    /// The text decoders of this package's audio-language models, for the families a model's load is handed
    /// (<c>PretrainedOptions.Families</c>): IdrakAudio's (its architecture's text side, Llama's under language_model.).
    /// </summary>
    public static IReadOnlyList<Idrak.Models.Abstractions.IPretrainedArchitecture> Decoders { get; } =
        Array.AsReadOnly([IdrakAudioLanguageFamily.TextDecoder()]);

    /// <summary>
    /// <paramref name="families"/> with <see cref="Decoders"/> after its own families, every other list of it as it is
    /// (for example Idrak.Vision.Plugins' <c>BuiltInVisionFamilies.All</c>, whose text families come with it).
    /// </summary>
    public static Idrak.Models.Abstractions.IFamilyProvider With(Idrak.Models.Abstractions.IFamilyProvider families)
    {
        ArgumentNullException.ThrowIfNull(families);
        return new WithDecoders(families);
    }

    private sealed class WithDecoders(Idrak.Models.Abstractions.IFamilyProvider inner) : Idrak.Models.Abstractions.IFamilyProvider
    {
        public IReadOnlyList<Idrak.Models.Abstractions.IPretrainedArchitecture> Families { get; } = Array.AsReadOnly([.. inner.Families, .. Decoders]);

        public IReadOnlyList<Idrak.Models.Abstractions.IGgufArchitecture> GgufArchitectures => inner.GgufArchitectures;

        public IReadOnlyList<Idrak.Models.Abstractions.IGgufPreTokenizer> GgufPreTokenizers => inner.GgufPreTokenizers;

        public IReadOnlyList<Idrak.Models.Abstractions.IGgufChatTemplate> GgufChatTemplates => inner.GgufChatTemplates;

        public IReadOnlyList<Idrak.Models.Abstractions.IVisionFamily> VisionFamilies => inner.VisionFamilies;

        public IReadOnlyList<Idrak.Models.Abstractions.IPretrainedEncoderFamily> EncoderFamilies => inner.EncoderFamilies;
    }
}
