// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;

namespace Idrak.Audio.Abstractions;

/// <summary>
/// How text is spoken. Every value is a setting; a null one means "the family's configured value" (a
/// VITS checkpoint's <c>noise_scale</c>, say), so a family's defaults are never the only way. What only some families can
/// do (<see cref="Language"/>, <see cref="Style"/>, <see cref="Sampling"/>, <see cref="MaxSeconds"/>, <see cref="Reference"/>)
/// a family that cannot do it refuses with a message naming it (<see cref="RequireSupported"/>); it is never passed over.
/// </summary>
public sealed record SpeechSynthesisOptions
{
    /// <summary>
    /// A speaker id or name when the family has several; null: the family's first. Through a
    /// <see cref="VoicedSynthesizer"/> it can also name an installed voice (<see cref="IVoiceStore"/>): a checkpoint's
    /// speaker is looked for first, then the store's voices.
    /// </summary>
    public string? Voice { get; init; }

    /// <summary>
    /// How an installed embedding voice is used (<see cref="VoicedSynthesizer"/>): "auto" converts the speech with the
    /// converter family the voice was made with; "off" speaks in the synthesizer's own voice, unconverted (to compare);
    /// a <see cref="VoiceConverters"/> name requires that family (a voice made by another is refused).
    /// </summary>
    public string VoiceConversion { get; init; } = "auto";

    /// <summary>The conversion's own settings (tau, seed, pieces); null: <see cref="VoiceConversionOptions"/>' defaults with <see cref="Seed"/>.</summary>
    public VoiceConversionOptions? Conversion { get; init; }

    /// <summary>The <see cref="VoiceStores"/> name installed voices are looked up in when the <see cref="VoicedSynthesizer"/> was given no store; null: "folder".</summary>
    public string? VoiceStore { get; init; }

    /// <summary>The speaking rate: 2 speaks twice as fast (half the frames per token), 0.5 half as fast; 1 / the length scale.</summary>
    public float Rate { get; init; } = 1f;

    /// <summary>The scale of the noise added to the acoustic latents; 0 gives a deterministic output; null: the family's configured value.</summary>
    public float? NoiseScale { get; init; }

    /// <summary>The scale of the noise the duration predictor draws; 0 gives deterministic durations; null: the family's configured value.</summary>
    public float? DurationNoiseScale { get; init; }

    /// <summary>The seed the noise is drawn from: the same text and seed give the same samples.</summary>
    public int Seed { get; init; }

    /// <summary>A <see cref="Vocoders"/> name for a family that produces a spectrogram; null: the family's own vocoder or the library's default.</summary>
    public string? Vocoder { get; init; }

    /// <summary>Resample the output to this rate when set; null: the family's rate.</summary>
    public int? SampleRate { get; init; }

    /// <summary>0: the text is spoken in one pass; otherwise it is split at sentence ends into pieces of at most this many characters, spoken one by one and joined.</summary>
    public int MaxCharacters { get; init; }

    /// <summary>
    /// The seconds of sound a family's decoder makes in one piece (each piece with its context, so the samples are a
    /// whole pass's): the device's memory follows the piece, not the text's length. 0: one pass; null: the model's own setting.
    /// </summary>
    public double? DecoderSeconds { get; init; }

    /// <summary>
    /// The language to speak in, by its code ("en", "ar") or as the family names it (<see cref="ISpeechSynthesizer.Languages"/>),
    /// for a family that is told (<see cref="SpeakingSettings.Language"/>); null: the family's own choice, from the text or the voice.
    /// </summary>
    public string? Language { get; init; }

    /// <summary>How to speak, in words ("calm and slow, as to a friend"), for a family that follows an instruction (<see cref="SpeakingSettings.Style"/>); null: none.</summary>
    public string? Style { get; init; }

    /// <summary>
    /// How a family that writes sound step by step chooses each step (<see cref="SpeakingSettings.Sampling"/>): values not
    /// given are the ones the model recommends (<see cref="SamplingSettings.Resolve"/>). Null: all of them. The draws come from
    /// <see cref="Seed"/>.
    /// </summary>
    public SamplingSettings? Sampling { get; init; }

    /// <summary>
    /// The longest sound, in seconds, a family that writes sound step by step makes of one piece of text before it stops
    /// (<see cref="SpeakingSettings.Length"/>); null: the family's own limit.
    /// </summary>
    public double? MaxSeconds { get; init; }

    /// <summary>
    /// The voice to speak in, handed to a synthesizer that takes one while it speaks (<see cref="ISpeechSynthesizer.References"/>):
    /// a clip, with or without what is said in it, or an embedding. A <see cref="VoicedSynthesizer"/> fills it for an
    /// installed voice of kind <see cref="VoiceKinds.Reference"/>.
    /// </summary>
    public VoiceReference? Reference { get; init; }

    /// <summary>The settings given here that not every family can follow.</summary>
    public SpeakingSettings Asked => (Language is null ? SpeakingSettings.None : SpeakingSettings.Language) | (Style is null ? SpeakingSettings.None : SpeakingSettings.Style)
        | (Sampling is null || Sampling.IsEmpty ? SpeakingSettings.None : SpeakingSettings.Sampling) | (MaxSeconds is null ? SpeakingSettings.None : SpeakingSettings.Length);

    /// <summary>
    /// Refuses what <paramref name="synthesizer"/> does not do of what is asked here: a setting outside
    /// <see cref="ISpeechSynthesizer.Settings"/>, a language outside <see cref="ISpeechSynthesizer.Languages"/>, a
    /// <see cref="Reference"/> it does not take. A synthesizer calls it before it speaks.
    /// </summary>
    /// <exception cref="NotSupportedException">The family does not do what a setting asks; the message names both.</exception>
    /// <exception cref="ArgumentException">A setting's value is not one (an empty language, no time at all).</exception>
    public void RequireSupported(ISpeechSynthesizer synthesizer)
    {
        ArgumentNullException.ThrowIfNull(synthesizer);
        if (Asked is not SpeakingSettings.None and var asked)
        {
            foreach (var (setting, name, what) in SettingNames)
            {
                if ((asked & setting) != 0 && (synthesizer.Settings & setting) == 0)
                {
                    throw new NotSupportedException($"Speech synthesis family '{synthesizer.Family}' does not {what}: leave out SpeechSynthesisOptions.{name}, or speak with a family that does.");
                }
            }

            if (Language is { } language)
            {
                ArgumentException.ThrowIfNullOrWhiteSpace(language, nameof(Language));
                if (synthesizer.Languages is { Count: > 0 } known && !known.Contains(language, StringComparer.OrdinalIgnoreCase))
                {
                    throw new NotSupportedException($"Speech synthesis family '{synthesizer.Family}' does not speak '{language}' here (it speaks {string.Join(", ", known)}).");
                }
            }

            if (MaxSeconds is { } seconds && !(seconds > 0 && double.IsFinite(seconds)))
            {
                throw new ArgumentOutOfRangeException(nameof(MaxSeconds), seconds, "The longest sound is some seconds above 0.");
            }
        }

        if (Reference is { } reference && reference.WhyNot(synthesizer) is { } why)
        {
            throw new NotSupportedException(why);
        }
    }

    private static readonly (SpeakingSettings Setting, string Name, string What)[] SettingNames =
    [
        (SpeakingSettings.Language, nameof(Language), "take a language to speak in"),
        (SpeakingSettings.Style, nameof(Style), "follow an instruction on how to speak"),
        (SpeakingSettings.Sampling, nameof(Sampling), "choose its sound step by step, so it has nothing to sample"),
        (SpeakingSettings.Length, nameof(MaxSeconds), "write its sound step by step, so its length has no limit to set"),
    ];
}

/// <summary>What of <see cref="SpeechSynthesisOptions"/> only some families can follow; a synthesizer says which it does (<see cref="ISpeechSynthesizer.Settings"/>).</summary>
[Flags]
public enum SpeakingSettings
{
    /// <summary>None of them.</summary>
    None = 0,

    /// <summary><see cref="SpeechSynthesisOptions.Language"/>.</summary>
    Language = 1,

    /// <summary><see cref="SpeechSynthesisOptions.Style"/>.</summary>
    Style = 2,

    /// <summary><see cref="SpeechSynthesisOptions.Sampling"/>.</summary>
    Sampling = 4,

    /// <summary><see cref="SpeechSynthesisOptions.MaxSeconds"/>.</summary>
    Length = 8,
}

/// <summary>What a synthesis took.</summary>
/// <param name="Text">Tokenising the text.</param>
/// <param name="Model">The model's pass (the text encoder, durations, the flow).</param>
/// <param name="Vocoder">The samples from the model's output (the decoder or a vocoder).</param>
/// <param name="PeakDeviceBytes">The device's peak memory over the call (0 when the device does not report it).</param>
/// <param name="RealTimeFactor">The time taken over the sound's duration: below 1 is faster than real time.</param>
/// <param name="Conversion">Converting the speech to an installed voice (<see cref="VoicedSynthesizer"/>; zero when it was not converted).</param>
public sealed record SynthesisStats(TimeSpan Text, TimeSpan Model, TimeSpan Vocoder, long PeakDeviceBytes, double RealTimeFactor, TimeSpan Conversion = default);

/// <summary>A loaded text-to-speech model.</summary>
public interface ISpeechSynthesizer : IDisposable
{
    /// <summary>The device the model runs on.</summary>
    Device Device { get; }

    /// <summary>The rate of the sound it makes (the family's configured one).</summary>
    int SampleRate { get; }

    /// <summary>The voices it can speak with (empty for a single-speaker model).</summary>
    IReadOnlyList<string> Voices { get; }

    /// <summary>The family's name, as a refusal gives it; the type's name unless the family says its own.</summary>
    string Family => GetType().Name;

    /// <summary>
    /// The settings of <see cref="SpeechSynthesisOptions"/> that only some families follow and this one does. None by
    /// default: a family that says nothing refuses them (<see cref="SpeechSynthesisOptions.RequireSupported"/>).
    /// </summary>
    SpeakingSettings Settings => SpeakingSettings.None;

    /// <summary>The languages it can be told to speak (<see cref="SpeechSynthesisOptions.Language"/>), as it names them; empty when it takes none or does not say.</summary>
    IReadOnlyCollection<string> Languages => [];

    /// <summary>The kinds of voice it takes while it speaks (<see cref="SpeechSynthesisOptions.Reference"/>); none by default.</summary>
    VoiceReferences References => VoiceReferences.None;

    /// <summary>The encoder family whose embeddings it takes as a voice (<see cref="SpeakerEncoders"/>), when <see cref="References"/> has <see cref="VoiceReferences.Embedding"/>; else null.</summary>
    string? ReferenceEncoder => null;

    /// <summary>Speaks <paramref name="text"/>: one channel at <see cref="SampleRate"/> (or the options' rate), with what it took.</summary>
    (AudioData Audio, SynthesisStats Stats) Speak(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>Speaks <paramref name="text"/> piece by piece (sentences, bounded by <see cref="SpeechSynthesisOptions.MaxCharacters"/>), each piece as soon as it is made.</summary>
    IAsyncEnumerable<AudioData> SpeakStream(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default);
}

/// <summary>What a family reads a synthesis checkpoint from (<see cref="ISpeechSynthesisFamily.Read"/>).</summary>
/// <param name="Architecture">The architecture name the checkpoint was matched by (config.json's "architectures").</param>
/// <param name="Config">The model's config.json.</param>
/// <param name="Tensors">The checkpoint's tensors by their stored names, open while reading (do not keep it).</param>
/// <param name="Folder">The model folder (where vocab.json and the like are), or null.</param>
/// <param name="Open">Opens the checkpoint again (the caller disposes what it returns).</param>
/// <param name="Notes">Append anything approximated (shown in the loaded model's notes).</param>
public sealed record SpeechSynthesisCheckpoint(string Architecture, JsonObject Config, ITensorStore Tensors, string? Folder, Func<ITensorStore> Open, List<string> Notes);

/// <summary>What of <see cref="SpeechSynthesisLoadOptions"/> only some families can follow; a family says which it does (<see cref="ISpeechSynthesisFamily.LoadSettings"/>).</summary>
[Flags]
public enum SynthesisLoadSettings
{
    /// <summary>None of them.</summary>
    None = 0,

    /// <summary><see cref="SpeechSynthesisLoadOptions.Weights"/> and <see cref="SpeechSynthesisLoadOptions.WeightType"/>.</summary>
    Weights = 1,

    /// <summary><see cref="SpeechSynthesisLoadOptions.Cache"/> and <see cref="SpeechSynthesisLoadOptions.CacheLayout"/>.</summary>
    Cache = 2,
}

/// <summary>
/// How a synthesis model is loaded. Unset, a family reads its checkpoint as it always does; a way of holding the weights or
/// the cache that the family does not have is refused, naming both (<see cref="SpeechSynthesisModels.Load"/>).
/// </summary>
public sealed record SpeechSynthesisLoadOptions
{
    /// <summary>The device the model runs on; null: <see cref="Device.Default"/>.</summary>
    public Device? Device { get; init; }

    /// <summary>
    /// Load the model to be trained: its weights as parameters that take gradients, kept in the form training updates (a
    /// weight norm's gains and directions, not folded once as for speaking), read by the family's
    /// <see cref="ITrainableSpeechSynthesisFamily.ReadForTraining"/> into a model the trainers take (an
    /// <see cref="IAdversarialSpeechSynthesizer"/>; see <see cref="SpeechSynthesisModels.LoadForTraining"/>). A family that
    /// does not train refuses it.
    /// </summary>
    public bool Training { get; init; }

    /// <summary>How the projection weights are held (as stored, float32, bfloat16), as <see cref="SpeechModelOptions.Weights"/>; as stored: the family's own way.</summary>
    public EncoderWeights Weights { get; init; } = EncoderWeights.AsStored;

    /// <summary>
    /// The registered packed format or element type (<see cref="PackedWeightFormats.Get"/>: int8, fp8, an app's own) the
    /// projection weights are stored in once read, over <see cref="Weights"/>; null keeps <see cref="Weights"/>. They are
    /// fixed then: leave it out to train the model.
    /// </summary>
    public string? WeightType { get; init; }

    /// <summary>The key/value cache format of a family that writes sound step by step.</summary>
    public KeyValueFormat Cache { get; init; } = KeyValueFormat.Float32;

    /// <summary>
    /// The cache stored by a layout, over <see cref="Cache"/>: any registered format or element type
    /// (<see cref="KeyValueLayouts.Get"/>, <see cref="KeyValueLayouts.For(ElementType)"/>), or one of your own. Null takes <see cref="Cache"/>.
    /// </summary>
    public IKeyValueLayout? CacheLayout { get; init; }

    /// <summary>The layout the cache is stored by: <see cref="CacheLayout"/>, else <see cref="Cache"/>'s.</summary>
    public IKeyValueLayout Layout => CacheLayout ?? KeyValueLayouts.For(Cache);

    /// <summary>The settings given here that not every family can follow.</summary>
    public SynthesisLoadSettings Asked => (Weights == EncoderWeights.AsStored && WeightType is null ? SynthesisLoadSettings.None : SynthesisLoadSettings.Weights)
        | (Cache == KeyValueFormat.Float32 && CacheLayout is null ? SynthesisLoadSettings.None : SynthesisLoadSettings.Cache);

    /// <summary>Refuses what <paramref name="family"/> does not do of what is asked here (<see cref="ISpeechSynthesisFamily.LoadSettings"/>).</summary>
    /// <exception cref="NotSupportedException">The family does not hold its weights or a cache as asked, or the options ask to train weights that are fixed; the message names both.</exception>
    public void RequireSupported(ISpeechSynthesisFamily family)
    {
        ArgumentNullException.ThrowIfNull(family);
        var missing = Asked & ~family.LoadSettings;
        if ((missing & SynthesisLoadSettings.Weights) != 0)
        {
            throw new NotSupportedException($"Speech synthesis family '{family.Name}' holds its weights in one way only: leave out "
                + (WeightType is { } type ? $"SpeechSynthesisLoadOptions.WeightType ('{type}')." : $"SpeechSynthesisLoadOptions.Weights ({Weights})."));
        }

        if ((missing & SynthesisLoadSettings.Cache) != 0)
        {
            throw new NotSupportedException($"Speech synthesis family '{family.Name}' has no key/value cache to choose a format for: leave out SpeechSynthesisLoadOptions.{(CacheLayout is null ? nameof(Cache) : nameof(CacheLayout))}.");
        }

        if (Training && WeightType is { } packed)
        {
            throw new NotSupportedException($"Weights stored as '{packed}' are fixed: leave out SpeechSynthesisLoadOptions.WeightType to train.");
        }
    }
}

/// <summary>
/// A text-to-speech family: how its checkpoints are read into an <see cref="ISpeechSynthesizer"/>. Registered in
/// <see cref="SpeechSynthesisFamilies"/> under the architecture name its checkpoints give (config.json's "architectures").
/// </summary>
public interface ISpeechSynthesisFamily
{
    /// <summary>The architecture name it is registered under.</summary>
    string Name { get; }

    /// <summary>
    /// The settings of <see cref="SpeechSynthesisLoadOptions"/> that only some families follow and this one does. None by
    /// default: a family that says nothing is not asked for them (<see cref="SpeechSynthesisModels.Load"/> refuses).
    /// </summary>
    SynthesisLoadSettings LoadSettings => SynthesisLoadSettings.None;

    /// <summary>Reads the checkpoint (configuration, tokenizer, tensors) into a synthesizer on the options' device, to speak.</summary>
    /// <exception cref="InvalidDataException">A tensor or file is missing or disagrees with the configuration.</exception>
    ISpeechSynthesizer Read(SpeechSynthesisCheckpoint checkpoint, SpeechSynthesisLoadOptions options);
}

/// <summary>
/// A text-to-speech family that makes models that did not exist from its own description of them
/// (<see cref="SpeechSynthesisModels.Create"/>); a family read from checkpoints only does not implement it.
/// </summary>
public interface ICreatableSynthesisFamily : ISpeechSynthesisFamily
{
    /// <summary>
    /// A model that did not exist, from the family's own description of it (<paramref name="spec"/>): its tensors drawn from
    /// <paramref name="seed"/>, its config.json and other files (<see cref="SpeechSynthesisModels.Create"/> writes them).
    /// </summary>
    CreatedSpeechModel Create(JsonObject spec, ITokenizer tokenizer, int seed);
}

/// <summary>
/// A text-to-speech family whose models train against discriminators: it reads a checkpoint to be trained
/// (<see cref="ReadForTraining"/>, <see cref="SpeechSynthesisLoadOptions.Training"/>) into a model the adversarial
/// trainer takes; a family that does not implement it is not trained.
/// </summary>
public interface ITrainableSpeechSynthesisFamily : ISpeechSynthesisFamily
{
    /// <summary>Reads the checkpoint to be trained: its weights as parameters, in the form training updates.</summary>
    /// <exception cref="InvalidDataException">A tensor or file is missing or disagrees with the configuration.</exception>
    /// <exception cref="NotSupportedException">The checkpoint is one the family does not train (a multi-speaker one, say).</exception>
    IAdversarialSpeechSynthesizer ReadForTraining(SpeechSynthesisCheckpoint checkpoint, SpeechSynthesisLoadOptions options);
}

/// <summary>
/// What a synthesis checkpoint's text front end needs before its model can read text (<see cref="SpeechSynthesisModels.TextNeeds"/>):
/// phonemes from a <see cref="TextPhonemizers"/> entry (a VITS checkpoint that sets <c>phonemize</c>), romanised text from a
/// <see cref="TextRomanizers"/> entry (one that sets <c>is_uroman</c>), or neither. Read from the checkpoint's files
/// without loading its weights; <see cref="Missing"/> says, family-neutrally, what of it is not registered here.
/// </summary>
public sealed record SpeechTextNeeds
{
    /// <summary>A checkpoint that reads text as it is.</summary>
    public static SpeechTextNeeds None { get; } = new();

    /// <summary>The checkpoint reads phonemes: its text goes through a phonemizer first.</summary>
    public bool Phonemes { get; init; }

    /// <summary>The language the phonemizer is asked for ("en-us"), or null when the checkpoint reads no phonemes.</summary>
    public string? PhonemeLanguage { get; init; }

    /// <summary>The phonemizer the checkpoint names (a <see cref="TextPhonemizers"/> name), or null for the most recently registered.</summary>
    public string? Phonemizer { get; init; }

    /// <summary>The checkpoint reads romanised text: text of another script is romanised first (by the <see cref="TextRomanizers"/> entry that covers it).</summary>
    public bool Romanized { get; init; }

    /// <summary>
    /// What is missing for the checkpoint to read <paramref name="text"/> here, or null when nothing is: for a phonemes
    /// checkpoint, a phonemizer registered in <see cref="TextPhonemizers"/> (the one it names, or any); for a romanised one
    /// and a <paramref name="text"/> holding letters of another script, a romanizer that covers them. Without a text, a
    /// romanizer is not asked for (Latin text needs none).
    /// </summary>
    public string? Missing(string? text = null)
    {
        if (Phonemes)
        {
            var registered = TextPhonemizers.Names;
            if (Phonemizer is { } name && !registered.Contains(name, StringComparer.Ordinal))
            {
                return $"it reads phonemes{Language()} from the phonemizer '{name}', which is not registered here "
                    + $"(registered: {(registered.Count == 0 ? "none" : string.Join(", ", registered))}; TextPhonemizers.Register adds one)";
            }

            if (registered.Count == 0)
            {
                return $"it reads phonemes{Language()} from a phonemizer, and none is registered here (TextPhonemizers.Register adds one; "
                    + "Idrak.Audio.Plugins' espeak-ng phonemizer runs the espeak-ng program)";
            }
        }

        if (Romanized && text is not null && HasOtherScript(text) && TextRomanizers.For(text) is null)
        {
            return "it reads romanised text, and no registered romanizer covers this text's script "
                + $"(registered: {(TextRomanizers.Names.Count == 0 ? "none" : string.Join(", ", TextRomanizers.Names))}; TextRomanizers.Register adds one)";
        }

        return null;
    }

    private string Language() => PhonemeLanguage is { Length: > 0 } language ? $" ({language})" : "";

    private static bool HasOtherScript(string text)
    {
        foreach (var rune in text.EnumerateRunes())
        {
            if (TextRomanizers.IsNonLatinLetter(rune))
            {
                return true;
            }
        }

        return false;
    }
}

/// <summary>
/// A text-to-speech family that tells what a checkpoint's text front end needs (<see cref="SpeechTextNeeds"/>: a
/// phonemizer, a romanizer) from its files alone, before its weights are loaded; read through
/// <see cref="SpeechSynthesisModels.TextNeeds"/>. A family that does not implement it reads text as it is.
/// </summary>
public interface ITextFrontEndSynthesisFamily : ISpeechSynthesisFamily
{
    /// <summary>What the checkpoint in <paramref name="folder"/> (its <paramref name="config"/>, config.json) needs to read text.</summary>
    /// <exception cref="InvalidDataException">A file the family reads (its tokenizer's) is missing or not what it should be.</exception>
    SpeechTextNeeds TextNeeds(JsonObject config, string folder);
}

/// <summary>
/// The text-to-speech families, by architecture name (config.json's "architectures"). The library registers none: a
/// family (its configuration, tokenizer, layers and decoder) is an application of these contracts, registered by the
/// app or plug-in that brings it (Idrak.Audio.Plugins' VITS family is one). A checkpoint whose name has no family is refused
/// naming this registry: nothing falls back to another family, since families are not interchangeable.
/// </summary>
public static class SpeechSynthesisFamilies
{
    private static readonly SlotTable<string, ISpeechSynthesisFamily> Registry = new(nameof(SpeechSynthesisFamilies), comparer: StringComparer.Ordinal,
        unguarded: "a family's tokenizer, layers and decoder must agree with one another, so two registrations cannot be mixed");

    /// <summary>Registers <paramref name="family"/> under its <see cref="ISpeechSynthesisFamily.Name"/>; under a library name it takes that family's place until <see cref="Unregister"/>.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISpeechSynthesisFamily family)
    {
        ArgumentNullException.ThrowIfNull(family);
        ArgumentException.ThrowIfNullOrEmpty(family.Name);
        Registry.Register(family.Name, family, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's family <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered architecture names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The family registered as <paramref name="name"/>, or null.</summary>
    public static ISpeechSynthesisFamily? Find(string name) => Registry.Find(name);

    /// <summary>The family registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is; the message names <see cref="Register"/>.</exception>
    public static ISpeechSynthesisFamily Get(string name) => Registry.Find(name) ?? throw NotRegistered(name);

    /// <summary>The library's family <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISpeechSynthesisFamily? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the family <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>The family that reads a checkpoint of architecture <paramref name="architecture"/>: the one registered under that exact name.</summary>
    /// <exception cref="NotSupportedException">No family is registered under the name; the message names this registry.</exception>
    public static ISpeechSynthesisFamily For(string architecture)
    {
        ArgumentException.ThrowIfNullOrEmpty(architecture);
        return Registry.Find(architecture) ?? throw NotRegistered(architecture);
    }

    internal static NotRegisteredException NotRegistered(string name) =>
        new(nameof(SpeechSynthesisFamilies), name, Registry.Keys,
            $"Speech synthesis family '{name}' is not registered (registered: {(Registry.Keys.Count == 0 ? "none" : string.Join(", ", Registry.Keys))}); "
            + "register it with SpeechSynthesisFamilies.Register (a plug-in or the app that brings the family; the library registers none), "
            + "or reference Idrak.Audio.Plugins and call AudioPlugins.RegisterAll().");
}

/// <summary>Loads a text-to-speech model from a folder: its config.json names the family, the checkpoint format reads its tensors.</summary>
public static class SpeechSynthesisModels
{
    /// <summary>
    /// Loads the model at <paramref name="path"/> (a folder with config.json and a checkpoint any registered
    /// <see cref="CheckpointFormats"/> format opens) through the family config.json's "architectures" names. A folder whose
    /// config.json names none is read when a registered format's <see cref="ICheckpointFormat.Prepare"/> gives a folder that does.
    /// </summary>
    /// <exception cref="FileNotFoundException">There is no config.json.</exception>
    /// <exception cref="InvalidDataException">config.json names no architecture.</exception>
    /// <exception cref="NotSupportedException">The architecture has no registered family, the options ask to train and its family does not train, or they ask to hold the weights or the cache as the family does not.</exception>
    public static ISpeechSynthesizer Load(string path, SpeechSynthesisLoadOptions? options = null)
    {
        options ??= new SpeechSynthesisLoadOptions();
        return options.Training ? LoadForTraining(path, options) : Read(path, options, (family, checkpoint) => family.Read(checkpoint, options));
    }

    /// <summary>
    /// Loads the model at <paramref name="path"/> to be trained against discriminators: its family's
    /// <see cref="ITrainableSpeechSynthesisFamily.ReadForTraining"/> (the options' <see cref="SpeechSynthesisLoadOptions.Training"/> set).
    /// </summary>
    /// <exception cref="FileNotFoundException">There is no config.json.</exception>
    /// <exception cref="InvalidDataException">config.json names no architecture.</exception>
    /// <exception cref="NotSupportedException">The architecture has no registered family, or its family does not train (it is no <see cref="ITrainableSpeechSynthesisFamily"/>).</exception>
    public static IAdversarialSpeechSynthesizer LoadForTraining(string path, SpeechSynthesisLoadOptions? options = null)
    {
        var training = (options ?? new SpeechSynthesisLoadOptions()) with { Training = true };
        return Read(path, training, (family, checkpoint) => family is ITrainableSpeechSynthesisFamily trainable ? trainable.ReadForTraining(checkpoint, training)
            : throw new NotSupportedException($"Speech synthesis family '{family.Name}' does not train against discriminators (it is no ITrainableSpeechSynthesisFamily): "
                + "its models speak but are not trained here."));
    }

    /// <summary>
    /// What the model at <paramref name="path"/> needs to read text (a phonemizer, a romanizer), from its files alone: its
    /// weights are not loaded. The family config.json names answers when it is an <see cref="ITextFrontEndSynthesisFamily"/>;
    /// another reads text as it is (<see cref="SpeechTextNeeds.None"/>). <see cref="SpeechTextNeeds.Missing"/> then says
    /// what of it is not registered here, so a model that cannot speak is listed with its reason before it is loaded.
    /// </summary>
    /// <exception cref="FileNotFoundException">There is no config.json.</exception>
    /// <exception cref="InvalidDataException">config.json names no architecture, or a file the family reads is not what it should be.</exception>
    /// <exception cref="NotSupportedException">The architecture has no registered family.</exception>
    public static SpeechTextNeeds TextNeeds(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        string folder = Prepared(path);
        var (config, architecture) = Config(folder);
        return SpeechSynthesisFamilies.For(architecture) is ITextFrontEndSynthesisFamily family ? family.TextNeeds(config, folder) : SpeechTextNeeds.None;
    }

    // The checkpoint at `path` read by the family its config.json names.
    private static T Read<T>(string path, SpeechSynthesisLoadOptions options, Func<ISpeechSynthesisFamily, SpeechSynthesisCheckpoint, T> read)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var format = CheckpointFormats.For(path);
        string folder = format.Prepare(path);
        var (config, architecture) = Config(folder);
        var family = SpeechSynthesisFamilies.For(architecture);
        options.RequireSupported(family);
        using var tensors = format.Open(folder);
        return read(family, new SpeechSynthesisCheckpoint(architecture, config, tensors, folder, () => format.Open(folder), []));
    }

    /// <summary>
    /// The architecture the model at <paramref name="path"/> names, from its files alone: its config.json's ("architectures",
    /// else "model_type"), or the one a registered <see cref="CheckpointFormats"/> format's <see cref="ICheckpointFormat.Prepare"/>
    /// supplies when config.json leaves it out; null when neither names one.
    /// </summary>
    /// <exception cref="NotSupportedException">config.json names none and no registered format reads the path.</exception>
    public static string? Architecture(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        string folder = Prepared(path);
        return File.Exists(Path.Combine(folder, "config.json")) ? ModelFolder.Architecture(ModelFolder.Config(folder)) : null;
    }

    // The folder whose config.json names the architecture: the path itself when it does, else the one its checkpoint format prepares.
    private static string Prepared(string path) => Directory.Exists(path) && Named(path) ? path : CheckpointFormats.For(path).Prepare(path);

    // Whether the folder's config.json names an architecture.
    private static bool Named(string folder) => File.Exists(Path.Combine(folder, "config.json")) && ModelFolder.Architecture(ModelFolder.Config(folder)) is not null;

    // config.json of `folder` and the architecture it names ("architectures", else "model_type").
    private static (JsonObject Config, string Architecture) Config(string folder)
    {
        var config = ModelFolder.Config(folder);
        return (config, ModelFolder.Architecture(config) ?? throw new InvalidDataException($"{Path.Combine(folder, "config.json")} names no architecture (\"architectures\" or \"model_type\"): "
            + "a plug-in whose models leave it out registers a CheckpointFormats format whose Prepare gives a folder that names it."));
    }

    /// <summary>
    /// A text-to-speech model that did not exist: the family registered under the spec's architecture makes it from
    /// <paramref name="spec"/> (<see cref="ICreatableSynthesisFamily.Create"/>: its tensors drawn from the seed, its config.json
    /// and other files), which is written into <paramref name="folder"/> (config.json with "architectures",
    /// model.safetensors in <see cref="SpeechCreateOptions.WeightType"/>, the tokenizer as tokenizer.json when it is an <c>IPretrainedTokenizer</c> and the family wrote
    /// none, the family's files) and loaded from there, so it is a model like any other: it speaks, trains and saves.
    /// </summary>
    /// <exception cref="NotSupportedException">No family is registered under the architecture, or it makes no models from a description.</exception>
    /// <exception cref="InvalidDataException">The spec names no architecture.</exception>
    /// <exception cref="IOException">The folder holds files and <see cref="SpeechCreateOptions.Overwrite"/> is off.</exception>
    public static ISpeechSynthesizer Create(string folder, JsonObject spec, ITokenizer tokenizer, SpeechCreateOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tokenizer);
        options ??= new SpeechCreateOptions();
        string architecture = SpeechModels.Architecture(spec, options);
        var family = SpeechSynthesisFamilies.Get(architecture) as ICreatableSynthesisFamily
            ?? throw new NotSupportedException($"Speech synthesis family '{architecture}' cannot make a model from a description (it reads checkpoints only).");
        SpeechModels.CheckFolder(folder, options);
        SpeechModels.Write(folder, architecture, family.Create(spec, tokenizer, options.Seed), tokenizer, options.WeightType);
        return Load(folder, new SpeechSynthesisLoadOptions { Device = options.Device });
    }
}
