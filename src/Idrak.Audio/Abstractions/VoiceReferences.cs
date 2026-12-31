// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Audio.Abstractions;

/// <summary>The kinds of voice a synthesizer takes while it speaks (<see cref="ISpeechSynthesizer.References"/>).</summary>
[Flags]
public enum VoiceReferences
{
    /// <summary>None: it speaks in its own voices.</summary>
    None = 0,

    /// <summary>A clip of the person, alone.</summary>
    Clip = 1,

    /// <summary>A clip of the person with what is said in it.</summary>
    ClipWithTranscript = 2,

    /// <summary>An embedding of the person's voice, made by the encoder family <see cref="ISpeechSynthesizer.ReferenceEncoder"/> names.</summary>
    Embedding = 4,
}

/// <summary>A clip of a person speaking, for a synthesizer to speak as them.</summary>
/// <param name="Audio">The sound (any rate and channels: the synthesizer brings it to its own).</param>
/// <param name="Transcript">What is said in it, or null when that is not known.</param>
public sealed record VoiceReferenceClip(AudioData Audio, string? Transcript = null);

/// <summary>
/// A person's voice as it is handed to a synthesizer that speaks in it (<see cref="SpeechSynthesisOptions.Reference"/>): clips,
/// each with or without its transcript, an embedding, or both. A synthesizer takes what it can use of it. Speech in a
/// person's voice needs their agreement: an installed voice (<see cref="VoiceKinds.Reference"/>) carries it; an app that makes
/// a reference of its own answers for it.
/// </summary>
public sealed record VoiceReference
{
    /// <summary>The voice's name, for messages; null when it has none.</summary>
    public string? Name { get; init; }

    /// <summary>The clips, the best first (a synthesizer that takes one takes the first).</summary>
    public IReadOnlyList<VoiceReferenceClip> Clips { get; init; } = [];

    /// <summary>The voice's embedding, or null.</summary>
    public float[]? Embedding { get; init; }

    /// <summary>The encoder family the embedding is of (<see cref="ISpeakerEncoder.Name"/>), or null when there is none.</summary>
    public string? Encoder { get; init; }

    /// <summary>What <paramref name="synthesizer"/> can use of this voice: the kinds both have.</summary>
    public VoiceReferences Usable(ISpeechSynthesizer synthesizer)
    {
        ArgumentNullException.ThrowIfNull(synthesizer);
        var has = VoiceReferences.None;
        if (Clips.Count > 0)
        {
            has |= VoiceReferences.Clip;
        }

        if (Clips.Any(c => !string.IsNullOrWhiteSpace(c.Transcript)))
        {
            has |= VoiceReferences.ClipWithTranscript;
        }

        if (Embedding is { Length: > 0 } && string.Equals(Encoder, synthesizer.ReferenceEncoder, StringComparison.Ordinal))
        {
            has |= VoiceReferences.Embedding;
        }

        return has & synthesizer.References;
    }

    /// <summary>Why <paramref name="synthesizer"/> cannot speak in this voice, naming what is missing; null when it can.</summary>
    public string? WhyNot(ISpeechSynthesizer synthesizer)
    {
        if (Usable(synthesizer) != VoiceReferences.None)
        {
            return null;
        }

        string voice = Name is null ? "The reference voice" : $"Voice '{Name}'";
        if (synthesizer.References == VoiceReferences.None)
        {
            return $"{voice} is handed to a synthesizer while it speaks, and speech synthesis family '{synthesizer.Family}' does not take one: "
                + "speak with a family that does, or install the voice with a voice converter (a voice of kind embedding).";
        }

        var takes = new List<string>(3);
        if ((synthesizer.References & VoiceReferences.Clip) != 0)
        {
            takes.Add("a clip");
        }

        if ((synthesizer.References & VoiceReferences.ClipWithTranscript) != 0)
        {
            takes.Add("a clip with its transcript");
        }

        if ((synthesizer.References & VoiceReferences.Embedding) != 0)
        {
            takes.Add($"an embedding of the encoder '{synthesizer.ReferenceEncoder ?? "?"}'");
        }

        var has = new List<string>(2);
        if (Clips.Count > 0)
        {
            has.Add(Clips.Any(c => !string.IsNullOrWhiteSpace(c.Transcript)) ? "a clip with its transcript" : "a clip without a transcript");
        }

        if (Embedding is { Length: > 0 })
        {
            has.Add($"an embedding of the encoder '{Encoder ?? "?"}'");
        }

        return $"{voice} holds {(has.Count == 0 ? "no clip and no embedding" : string.Join(" and ", has))}; speech synthesis family '{synthesizer.Family}' takes {string.Join(" or ", takes)}.";
    }
}

/// <summary>A voice store that keeps voices of kind <see cref="VoiceKinds.Reference"/>: handed to the synthesizer while it speaks.</summary>
public interface IReferenceVoiceStore : IVoiceStore
{
    /// <summary>
    /// Installs the voice <paramref name="name"/> of kind <see cref="VoiceKinds.Reference"/> from the sound files
    /// <paramref name="clips"/>: checked and trimmed as <see cref="IVoiceStore.Add"/> does, with their
    /// <see cref="VoiceAddOptions.Transcripts"/>, embedded when <paramref name="encoder"/> is given. The clips themselves are
    /// kept only when <see cref="VoiceAddOptions.KeepClips"/> asks for it; without an encoder the voice is its clips, so they
    /// have to be.
    /// </summary>
    /// <exception cref="ArgumentException">The name is not a plain name, there is no consent, a clip is too short or disagrees, or nothing of the voice would be kept (no encoder and <see cref="VoiceAddOptions.KeepClips"/> off).</exception>
    /// <exception cref="IOException">A voice of that name exists and <see cref="VoiceAddOptions.Overwrite"/> is off.</exception>
    VoiceProfile AddReference(string name, IReadOnlyList<string> clips, ISpeakerEncoder? encoder, VoiceAddOptions options, CancellationToken cancellationToken = default);

    /// <summary>The voice as a synthesizer takes it: its kept clips (trimmed as they were when it was installed) with their transcripts, and its embedding.</summary>
    /// <exception cref="InvalidDataException">The voice is of another kind, or a file it names is missing.</exception>
    VoiceReference ReadReference(VoiceProfile voice);
}
