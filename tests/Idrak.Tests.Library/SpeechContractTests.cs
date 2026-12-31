// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Audio.Plugins.IdrakAudio;
using Idrak.Audio.Plugins.OpenVoice;
using Idrak.Audio.Plugins.Vits;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// The contracts newer voice families come through: speaking and loading settings a family says it follows, voices handed to
// a synthesizer while it speaks, speaker encoders of their own, sound codes to sound, word times, and a model folder that
// names no architecture. The families here are made for the test; the shipped ones are asked for what they do not do.
internal abstract partial class Tests
{
    internal static (string Name, Action<Device> Run)[] SpeechContractGroup =>
    [
        ("voice contracts: a language, a style, sampling, a longest sound and a reference voice reach a family that takes them as given; VITS and IdrakAudio refuse each by name, speaking and streaming, and speak unchanged when none is given", SpeakingSettingsFollowed),
        ("voice contracts: compressed weights and a cache layout reach a synthesis family that takes them; VITS and IdrakAudio refuse them by name before reading, and packed weights are not trained", SynthesisLoadSettingsFollowed),
        ("voice contracts: a folder whose config.json names no architecture loads, tells its text needs and its architecture through a plug-in's checkpoint format that supplies the name; without one the refusal says so", NoArchitectureFolder),
        ("voice contracts: a CTC model's word times join to its text, lie in their segment in order and follow the path of its labels; the text without them is the same; Whisper and a sequence model refuse by name", CtcWordTimes),
        ("voice contracts: word times written from steps and from a CTC path: words split across labels, labels of several words, spaces, punctuation, the end of the sound", d => { CpuOnly(d); WordTimesFromLabels(); }),
        ("voice contracts: subtitles cut between words by count, characters and seconds, timed by their words, as SRT and VTT; without limits as before, without word times refused", d => { CpuOnly(d); SubtitlesByWords(); }),
        ("voice contracts: a reference voice keeps its clips only when asked (consent always required), its transcripts and its embedding, read back trimmed, exported and imported whole; a missing clip, too few transcripts and nothing to keep are refused", ReferenceVoiceStore),
        ("voice contracts: VoicedSynthesizer hands a reference voice to a synthesizer that takes one, once decoded; one that takes none, or not what the voice holds, refuses naming what is missing", ReferenceVoiceSpoken),
        ("voice contracts: SpeakerEncoders loads a family by name, by config.json and by what it recognizes, reads a voice converter as an encoder, and is empty until one is registered", SpeakerEncoderRegistry),
        ("voice contracts: sound codes decoded in pieces, streamed as they are written and halved when the device is short give the whole pass's samples bit for bit; the registry is empty until a family is registered; wrong codes refused", d => { CpuOnly(d); SoundCodePieces(); }),
        ("voice contracts: a sound code decoder built of the library's tables, activation and convolutions decodes in pieces and streamed what it decodes whole within 1e-5", SoundCodeNetwork),
    ];

    // A speaking family that does all a contract can ask, and tells what it was asked.
    internal sealed class StepSpeechFamily(string name = "StepSpeechTest", SynthesisLoadSettings load = SynthesisLoadSettings.Weights | SynthesisLoadSettings.Cache) : ITextFrontEndSynthesisFamily
    {
        public string Name => name;

        public SynthesisLoadSettings LoadSettings => load;

        public StepSynthesizer? Last { get; private set; }

        public VoiceReferences References { get; init; } = VoiceReferences.ClipWithTranscript | VoiceReferences.Embedding;

        public ISpeechSynthesizer Read(SpeechSynthesisCheckpoint checkpoint, SpeechSynthesisLoadOptions options) =>
            Last = new StepSynthesizer(name, options, checkpoint.Tensors.Read("voice.weight")[0]) { References = References };

        public SpeechTextNeeds TextNeeds(JsonObject config, string folder) => SpeechTextNeeds.None;
    }

    internal sealed class StepSynthesizer(string family, SpeechSynthesisLoadOptions loaded, float level) : ISpeechSynthesizer
    {
        public Device Device => loaded.Device ?? Device.Default;

        public int SampleRate => 16000;

        public IReadOnlyList<string> Voices => ["narrator"];

        public string Family => family;

        public SpeakingSettings Settings => SpeakingSettings.Language | SpeakingSettings.Style | SpeakingSettings.Sampling | SpeakingSettings.Length;

        public IReadOnlyCollection<string> Languages => ["en", "ar"];

        public VoiceReferences References { get; init; }

        public string? ReferenceEncoder => "step-encoder";

        public SpeechSynthesisLoadOptions Loaded => loaded;

        public List<SpeechSynthesisOptions> Asked { get; } = [];

        // Ten samples a character: the weight, plus the first sample or value of the voice it is given.
        public (AudioData Audio, SynthesisStats Stats) Speak(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
        {
            options ??= new();
            options.RequireSupported(this);
            Asked.Add(options);
            float voice = options.Reference is { } r ? r.Embedding?[0] ?? r.Clips[0].Audio.Samples[0] : 0;
            return (new AudioData([.. Enumerable.Repeat(level + voice, text.Length * 10)], 1, SampleRate), new SynthesisStats(default, default, default, 0, 0));
        }

        public async IAsyncEnumerable<AudioData> SpeakStream(string text, SpeechSynthesisOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return Speak(text, options, cancellationToken).Audio;
        }

        public void Dispose()
        {
        }
    }

    // A model folder of the family: config.json and one weight.
    internal static string StepModel(string folder, string? architecture = "StepSpeechTest", float level = 0.25f)
    {
        Directory.CreateDirectory(folder);
        var config = new JsonObject { ["style_width"] = 5 };
        if (architecture is not null)
        {
            config["architectures"] = new JsonArray(architecture);
        }

        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
        SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), [("voice.weight", [1], new[] { level })], SafeTensorType.F32);
        return folder;
    }

    // What each family that takes none of them says of a setting.
    private static IEnumerable<(SpeechSynthesisOptions Options, string Setting)> UnsupportedSettings(SpeechSynthesisOptions plain) =>
    [
        (plain with { Language = "en" }, "SpeechSynthesisOptions.Language"),
        (plain with { Style = "calm and slow" }, "SpeechSynthesisOptions.Style"),
        (plain with { Sampling = new SamplingSettings { Temperature = 0.7f } }, "SpeechSynthesisOptions.Sampling"),
        (plain with { MaxSeconds = 4 }, "SpeechSynthesisOptions.MaxSeconds"),
        (plain with { Reference = new VoiceReference { Name = "omar", Clips = [new VoiceReferenceClip(new AudioData(new float[16000], 1, 16000), "Good morning.")] } }, "'omar'"),
    ];

    private static AudioData Streamed(ISpeechSynthesizer synthesizer, string text, SpeechSynthesisOptions options)
    {
        var pieces = new List<AudioData>();
        var enumerator = synthesizer.SpeakStream(text, options).GetAsyncEnumerator();
        while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult())
        {
            pieces.Add(enumerator.Current);
        }

        return new AudioData([.. pieces.SelectMany(p => p.Samples)], 1, pieces[0].SampleRate);
    }

    internal static void SpeakingSettingsFollowed(Device device)
    {
        VitsPlugin.Register();
        IdrakAudioPlugin.Register();
        string root = TempFolder("speaking");
        var family = new StepSpeechFamily();
        SpeechSynthesisFamilies.Register(family);
        try
        {
            using (var step = SpeechSynthesisModels.Load(StepModel(Path.Combine(root, "step")), new SpeechSynthesisLoadOptions { Device = device }))
            using (var voiced = new VoicedSynthesizer(step, new FolderVoiceStore(Path.Combine(root, "store")), ownsSynthesizer: false))
            {
                var asked = new SpeechSynthesisOptions
                {
                    Language = "EN", Style = "calm and slow", Sampling = new SamplingSettings { Temperature = 0.7f, TopK = 40 }, MaxSeconds = 12, Seed = 5,
                    Reference = new VoiceReference { Clips = [new VoiceReferenceClip(new AudioData([0.5f, 0.5f], 1, 16000), "Good morning.")] },
                };
                Check(asked.Asked == (SpeakingSettings.Language | SpeakingSettings.Style | SpeakingSettings.Sampling | SpeakingSettings.Length) && new SpeechSynthesisOptions().Asked == SpeakingSettings.None,
                    $"what is asked: {asked.Asked}");
                foreach (var speaker in new[] { step, voiced })
                {
                    var (audio, _) = speaker.Speak("Hello there", asked);
                    Check(family.Last!.Asked[^1] == asked && audio.Samples.All(s => s == 0.75f), "the family got the options as they were given");
                    Check(speaker.Family == family.Name && speaker.Settings == step.Settings && speaker.Languages.SequenceEqual(["en", "ar"]) && speaker.References == step.References
                        && speaker.ReferenceEncoder == "step-encoder", "what it says of itself, also through VoicedSynthesizer");
                    ThrowsNaming<NotSupportedException>(() => speaker.Speak("Hello", new() { Language = "fr" }), "a language it does not speak", "'StepSpeechTest'", "'fr'", "en, ar");
                    ThrowsNaming<ArgumentException>(() => speaker.Speak("Hello", new() { Language = " " }), "an empty language", "Language");
                    ThrowsNaming<ArgumentOutOfRangeException>(() => speaker.Speak("Hello", new() { MaxSeconds = 0 }), "no time at all", "above 0");
                }
            }

            // The shipped families: every setting refused by name, nothing changed without them.
            string text = (string)JsonNode.Parse(File.ReadAllText(Path.Combine(TinyVits, "reference", "input.json")))!["text"]!;
            foreach (var (folder, name, words) in new[] { (TinyVits, VitsSpeechFamily.Architecture, text), (TtsData("model"), "IdrakAudio", "ab") })
            {
                using var model = SpeechSynthesisModels.Load(folder, new SpeechSynthesisLoadOptions { Device = device });
                using var voiced = new VoicedSynthesizer(model, new FolderVoiceStore(Path.Combine(root, "store")), ownsSynthesizer: false);
                var plain = new SpeechSynthesisOptions { NoiseScale = 0, DurationNoiseScale = 0, Seed = 2 };
                Check(model.Family == name && model.Settings == SpeakingSettings.None && model.Languages.Count == 0 && model.References == VoiceReferences.None && model.ReferenceEncoder is null,
                    $"{name} says it takes none of them");
                foreach (var (options, setting) in UnsupportedSettings(plain))
                {
                    ThrowsNaming<NotSupportedException>(() => model.Speak(words, options), $"{name}: {setting}", $"'{name}'", setting);
                    ThrowsNaming<NotSupportedException>(() => Streamed(model, words, options), $"{name} streaming: {setting}", $"'{name}'", setting);
                    ThrowsNaming<NotSupportedException>(() => voiced.Speak(words, options), $"{name} through VoicedSynthesizer: {setting}", $"'{name}'", setting);
                }

                var (spoken, _) = model.Speak(words, plain);
                Check(model.Speak(words, plain with { Sampling = new SamplingSettings() }).Audio.Samples.AsSpan().SequenceEqual(spoken.Samples)
                    && voiced.Speak(words, plain).Audio.Samples.AsSpan().SequenceEqual(spoken.Samples), $"{name}: settings that ask nothing change nothing");
            }

            // A family that says nothing of the contract's newer members takes none of them.
            using var silent = new PlainSynthesizer(device);
            ISpeechSynthesizer plainFamily = silent;
            Check(plainFamily is { Family: nameof(PlainSynthesizer), Settings: SpeakingSettings.None, References: VoiceReferences.None }, "the defaults");
            using (var voiced = new VoicedSynthesizer(silent, new FolderVoiceStore(Path.Combine(root, "store")), ownsSynthesizer: false))
            {
                ThrowsNaming<NotSupportedException>(() => voiced.Speak("Hello", new() { Style = "calm" }), "a family that would pass over it", nameof(PlainSynthesizer), "SpeechSynthesisOptions.Style");
                Check(voiced.Speak("Hello").Audio.Length == 5, "it speaks without them");
            }
        }
        finally
        {
            SpeechSynthesisFamilies.Unregister(family.Name);
            Directory.Delete(root, recursive: true);
        }
    }

    // A synthesizer written before the settings: it reads none of them.
    private sealed class PlainSynthesizer(Device device) : ISpeechSynthesizer
    {
        public Device Device => device;

        public int SampleRate => 16000;

        public IReadOnlyList<string> Voices => [];

        public (AudioData Audio, SynthesisStats Stats) Speak(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default) =>
            (new AudioData(new float[text.Length], 1, SampleRate), new SynthesisStats(default, default, default, 0, 0));

        public IAsyncEnumerable<AudioData> SpeakStream(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default) => throw new NotSupportedException();

        public void Dispose()
        {
        }
    }

    internal static void SynthesisLoadSettingsFollowed(Device device)
    {
        VitsPlugin.Register();
        IdrakAudioPlugin.Register();
        string root = TempFolder("synthesis-load");
        var family = new StepSpeechFamily();
        SpeechSynthesisFamilies.Register(family);
        SpeechSynthesisFamilies.Register(new StepSpeechFamily("CachelessTest", SynthesisLoadSettings.Weights));
        try
        {
            var layout = KeyValueLayouts.For(KeyValueFormat.Int8);
            var options = new SpeechSynthesisLoadOptions { Device = device, WeightType = "int8", CacheLayout = layout };
            using (var step = (StepSynthesizer)SpeechSynthesisModels.Load(StepModel(Path.Combine(root, "step")), options))
            {
                Check(step.Loaded == options && step.Loaded.Layout == layout && options.Asked == (SynthesisLoadSettings.Weights | SynthesisLoadSettings.Cache), "the family got the load options as given");
            }

            Check(new SpeechSynthesisLoadOptions().Asked == SynthesisLoadSettings.None && new SpeechSynthesisLoadOptions { Cache = KeyValueFormat.Int8 }.Asked == SynthesisLoadSettings.Cache
                && new SpeechSynthesisLoadOptions().Layout == KeyValueLayouts.For(KeyValueFormat.Float32), "unset asks nothing");
            string cacheless = StepModel(Path.Combine(root, "cacheless"), "CachelessTest");
            SpeechSynthesisModels.Load(cacheless, options with { CacheLayout = null }).Dispose();
            ThrowsNaming<NotSupportedException>(() => SpeechSynthesisModels.Load(cacheless, options).Dispose(), "a cache for a family without one", "'CachelessTest'", "SpeechSynthesisLoadOptions.CacheLayout");
            foreach (var (folder, name) in new[] { (TinyVits, VitsSpeechFamily.Architecture), (TtsData("model"), "IdrakAudio") })
            {
                ThrowsNaming<NotSupportedException>(() => SpeechSynthesisModels.Load(folder, new() { Device = device, WeightType = "int8" }).Dispose(), $"{name}: int8", $"'{name}'", "WeightType ('int8')");
                ThrowsNaming<NotSupportedException>(() => SpeechSynthesisModels.Load(folder, new() { Device = device, Weights = EncoderWeights.BFloat16 }).Dispose(), $"{name}: bf16", $"'{name}'", "SpeechSynthesisLoadOptions.Weights");
                ThrowsNaming<NotSupportedException>(() => SpeechSynthesisModels.Load(folder, new() { Device = device, Cache = KeyValueFormat.Int8 }).Dispose(), $"{name}: a cache", $"'{name}'", "SpeechSynthesisLoadOptions.Cache");
            }

            ThrowsNaming<NotSupportedException>(() => (options with { Training = true }).RequireSupported(family), "training packed weights", "'int8'", "WeightType");
        }
        finally
        {
            SpeechSynthesisFamilies.Unregister(family.Name);
            SpeechSynthesisFamilies.Unregister("CachelessTest");
            Directory.Delete(root, recursive: true);
        }
    }

    // What a plug-in registers for model folders whose config.json names no architecture: it knows them by their own
    // settings and prepares a folder that names it, beside the weights read from the original.
    private sealed class UnnamedFolderFormat(string prepared) : ICheckpointFormat
    {
        public string Name => "unnamed-step-folder";

        public bool CanOpen(string path) => File.Exists(Path.Combine(path, "source.txt")) || Config(path)?["style_width"] is not null && Config(path)!["architectures"] is null;

        public string Prepare(string path)
        {
            if (File.Exists(Path.Combine(path, "source.txt")))
            {
                return path;                                                     // one it prepared
            }

            Directory.CreateDirectory(prepared);
            var config = Config(path)!;
            config["architectures"] = new JsonArray("StepSpeechTest");
            File.WriteAllText(Path.Combine(prepared, "config.json"), config.ToJsonString());
            File.WriteAllText(Path.Combine(prepared, "source.txt"), Path.GetFullPath(path));
            return prepared;
        }

        public ITensorStore Open(string folder) => SafeTensorsReader.Open(Path.Combine(File.ReadAllText(Path.Combine(folder, "source.txt")), "model.safetensors"));

        public IEnumerable<string> Notes(string folder) => [];

        private static JsonObject? Config(string path) => File.Exists(Path.Combine(path, "config.json")) ? JsonNode.Parse(File.ReadAllText(Path.Combine(path, "config.json")))!.AsObject() : null;
    }

    internal static void NoArchitectureFolder(Device device)
    {
        string root = TempFolder("unnamed");
        var family = new StepSpeechFamily();
        SpeechSynthesisFamilies.Register(family);
        try
        {
            string folder = StepModel(Path.Combine(root, "model"), architecture: null, level: 0.5f), before = File.ReadAllText(Path.Combine(folder, "config.json"));
            ThrowsNaming<InvalidDataException>(() => SpeechSynthesisModels.Load(folder, new() { Device = device }).Dispose(), "a folder that names no architecture", "names no architecture", "CheckpointFormats", "Prepare");
            Check(SpeechSynthesisModels.Architecture(folder) is null, "its architecture is not known");
            CheckpointFormats.Register(new UnnamedFolderFormat(Path.Combine(root, "prepared")));
            try
            {
                using (var model = SpeechSynthesisModels.Load(folder, new() { Device = device }))
                {
                    Check(model.Family == "StepSpeechTest" && model.Speak("Hello").Audio.Samples is [0.5f, ..], "the family its format names reads the folder's own weights");
                }

                Check(SpeechSynthesisModels.Architecture(folder) == "StepSpeechTest" && SpeechSynthesisModels.TextNeeds(folder) == SpeechTextNeeds.None, "its architecture and text needs, before loading");
                Check(File.ReadAllText(Path.Combine(folder, "config.json")) == before, "the model's folder stays as it was");
                string named = StepModel(Path.Combine(root, "named"));
                Check(SpeechSynthesisModels.Architecture(named) == "StepSpeechTest", "a folder that names its architecture is read as before");
            }
            finally
            {
                CheckpointFormats.Unregister("unnamed-step-folder");
            }
        }
        finally
        {
            SpeechSynthesisFamilies.Unregister(family.Name);
            Directory.Delete(root, recursive: true);
        }
    }

    internal static void CtcWordTimes(Device device)
    {
        IdrakAudioPlugin.Register();
        string root = TempFolder("word-times");
        try
        {
            var (transcripts, texts) = ToneSpeech(Path.Combine(root, "data"), 2, 11);
            var tokenizer = ToneTokenizer(root, texts);
            using var model = CreateTone(Path.Combine(root, "model"), tokenizer, device);
            ISpeechRecognizer recognizer = model;
            Check(recognizer.GivesWordTimes && recognizer.Family == "IdrakAudio", "a CTC model tells when each word was said");
            using var reader = SpeechSources.Open(new SpeechSource(SpeechSources.Transcripts, [transcripts]));
            var audio = AudioCodecs.Decode(reader.ReadBytes(0));
            foreach (var options in new[] { new TranscriptionOptions(), new() { ChunkSeconds = 0.4 }, new() { Beams = 4 } })
            {
                var plain = model.Transcribe(audio, options);
                var timed = model.Transcribe(audio, options with { WordTimes = true });
                Check(plain.Text == timed.Text && plain.Segments.Zip(timed.Segments).All(p => p.First.Tokens.SequenceEqual(p.Second.Tokens) && p.First.AverageLogProb == p.Second.AverageLogProb
                    && p.First.Words is null && p.Second.Words is not null), "the reading is the same with and without the words' times");
                double step = model.Features.Options.HopSize * (double)(1 << model.Config.SubsampleLayers) / model.Features.Options.SampleRate;
                foreach (var segment in timed.Segments)
                {
                    Check(string.Join(' ', segment.Words!.Select(w => w.Text)) == string.Join(' ', segment.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)),
                        $"the words '{string.Join('|', segment.Words!.Select(w => w.Text))}' write '{segment.Text}'");
                    Check(segment.Words!.All(w => w.Start >= segment.Start && w.End <= segment.End && w.End >= w.Start && w.AverageLogProb <= 0)
                        && segment.Words!.Zip(segment.Words!.Skip(1)).All(p => p.Second.Start >= p.First.Start && p.Second.Start >= p.First.End - 1e-9), $"the words lie in {segment.Start}-{segment.End} in order: {string.Join(" ", segment.Words!)}");
                    Check(segment.Words!.All(w => Math.Abs((w.Start - segment.Start) / step - Math.Round((w.Start - segment.Start) / step)) < 1e-6 || w.Start == segment.End), "a word starts at a step of the encoder");
                }
            }

            var streamed = new List<TranscriptSegment>();
            var enumerator = model.TranscribeStream(OneChunk(audio), new TranscriptionOptions { WordTimes = true }).GetAsyncEnumerator();
            while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                streamed.Add(enumerator.Current);
            }

            Check(streamed.Count > 0 && streamed.All(s => s.Words is not null), "a stream's segments have their words too");

            using ISpeechRecognizer whisper = TinyWhisper(device);
            Check(!whisper.GivesWordTimes, "Whisper's decoding does not tell");
            ThrowsNaming<NotSupportedException>(() => whisper.Transcribe(audio, new() { WordTimes = true }), "Whisper's words", $"'{whisper.Family}'", "TranscriptionOptions.WordTimes");
            using var sequence = SpeechModels.Load(AudioData("seq2seq/model"), new SpeechModelOptions { Device = device });
            ThrowsNaming<NotSupportedException>(() => sequence.Transcribe(audio, new() { WordTimes = true }), "a sequence model's words", $"'{sequence.Family}'", "TranscriptionOptions.WordTimes");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }

        static async IAsyncEnumerable<AudioData> OneChunk(AudioData audio)
        {
            await Task.Yield();
            yield return audio;
        }
    }

    internal static void WordTimesFromLabels()
    {
        // A tokenizer that marks a word by the space before it, as most do; its decoding drops the text's first space.
        string[] pieces = ["", " good", " mor", "ning", ",", " it", "'s", " a new day", " ", "é"];
        string Text(int[] labels) => string.Concat(labels.Select(l => pieces[l])).TrimStart(' ');
        int[] labels = [1, 2, 3, 4, 8, 5, 6, 7];
        int[] starts = [0, 2, 3, 5, 6, 8, 9, 10], lengths = [2, 1, 1, 1, 1, 1, 1, 2];
        float[] logs = [-1, -2, -4, -3, -9, -1, -3, -5];
        var words = WordTimes.FromSteps(labels, starts, lengths, logs, 0.1, 10, 11.15, Text);
        Check(words.Select(w => w.Text).SequenceEqual(["good", "morning,", "it's", "a", "new", "day"]), string.Join("|", words.Select(w => w.Text)));
        AssertClose([10f, 10.2f, 10.8f, 11f, 11f, 11f], [.. words.Select(w => (float)w.Start)], 1e-5f, "where each word starts");
        AssertClose([10.2f, 10.6f, 11f, 11.15f, 11.15f, 11.15f], [.. words.Select(w => (float)w.End)], 1e-5f, "where each word ends, none after the sound");
        AssertClose([-1f, -3f, -2f, -5f, -5f, -5f], [.. words.Select(w => w.AverageLogProb)], 1e-6f, "the mean log-probability of the labels that write it");
        Check(WordTimes.FromSteps([8, 0], [0, 1], [1, 1], [0, 0], 0.1, 0, 1, Text).Count == 0 && WordTimes.FromSteps([], [], [], [], 0.1, 0, 1, Text).Count == 0, "spaces and nothing write no word");
        ThrowsNaming<ArgumentException>(() => WordTimes.FromSteps([1, 2], [0], [1, 1], [0, 0], 0.1, 0, 1, Text), "a start missing", "2 labels");

        // What a transducer decoded: labels 0 and 1 write one word (the second goes on two steps), 3 and 4 one each.
        var reading = new TransducerHypothesis([0, 1, 3, 4], [0, 1, 3, 4], [1, 2, 1, 1], [0, 0, 0, 0], 0);
        string[] parts = ["on", "e", "", " two", " three"];
        words = WordTimes.FromSteps(reading.Labels, reading.Steps, reading.Durations, reading.LabelLogProbabilities, 0.08, 1, 1.38, ids => string.Concat(ids.Select(i => parts[i])).TrimStart());
        Check(words.Select(w => w.Text).SequenceEqual(["one", "two", "three"]), string.Join("|", words.Select(w => w.Text)));
        Check(Math.Abs(words[0].Start - 1) < 1e-9 && Math.Abs(words[0].End - 1.24) < 1e-9 && Math.Abs(words[1].Start - 1.24) < 1e-9 && Math.Abs(words[2].End - 1.38) < 1e-9,
            $"the words' times follow the steps and end with the sound: {string.Join(" ", words.Select(w => $"{w.Start}-{w.End}"))}");

        // The CTC path: three labels over nine steps, the blank between.
        const int classes = 10, blank = 0, steps = 9;
        int[] path = [0, 1, 1, 0, 0, 2, 3, 3, 0];
        var logProbs = new float[steps * classes];
        for (int t = 0; t < steps; t++)
        {
            for (int c = 0; c < classes; c++)
            {
                logProbs[t * classes + c] = c == path[t] ? -0.1f : -6f;
            }
        }

        words = WordTimes.FromCtc(logProbs, steps, classes, [1, 2, 3], blank, 0.5, 0, 10, Text);
        Check(words.Count == 2 && words[0] is { Start: 0.5, End: 1.5, Text: "good" } && words[1] is { Start: 2.5, End: 4, Text: "morning" }, string.Join(" ", words));
        Check(WordTimes.FromCtc(logProbs, steps, classes, [], blank, 0.5, 0, 10, Text).Count == 0, "no labels, no words");
    }

    internal static void SubtitlesByWords()
    {
        TranscriptWord Word(double start, double end, string text) => new(start, end, text, -0.1f);
        var segment = new TranscriptSegment(0, 6, " The morning train leaves at nine. ", -0.2f, [])
        {
            Words = [Word(0, 0.4, "The"), Word(0.5, 1, "morning"), Word(1, 1.5, "train"), Word(2, 2.5, "leaves"), Word(2.5, 2.7, "at"), Word(5, 5.5, "nine.")],
        };
        var transcription = new Transcription("The morning train leaves at nine.", "en", [segment, new TranscriptSegment(6, 7, "  ", 0, [])], new TranscriptionStats(default, default, default, default, default, 0, 1, 1));
        Check(Subtitles.Render(transcription, false, new()) == Subtitles.Srt(transcription) && Subtitles.Srt(transcription) == "1\n00:00:00,000 --> 00:00:06,000\nThe morning train leaves at nine.\n\n", "no limit: a cue a segment, as before");
        Check(Subtitles.Render(transcription, false, new() { MaxWords = 4 })
            == "1\n00:00:00,000 --> 00:00:02,500\nThe morning train leaves\n\n2\n00:00:02,500 --> 00:00:05,500\nat nine.\n\n", "four words a cue");
        Check(Subtitles.Render(transcription, true, new() { MaxSeconds = 1.6 })
            == "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nThe morning train\n\n00:00:02.000 --> 00:00:02.700\nleaves at\n\n00:00:05.000 --> 00:00:05.500\nnine.\n\n", "1.6 seconds a cue");
        var narrow = Subtitles.Render(transcription, false, new() { MaxCharacters = 11 });
        Check(narrow.Split('\n').Where(l => l.Length > 0 && char.IsLetter(l[0])).SequenceEqual(["The morning", "train", "leaves at", "nine."]), $"eleven characters a cue: {narrow}");
        Check(Subtitles.Render(transcription, false, new() { MaxCharacters = 2 }).Split("-->").Length == 7, "a longer word is a cue alone");
        var untimed = transcription with { Segments = [segment with { Words = null }] };
        ThrowsNaming<ArgumentException>(() => Subtitles.Render(untimed, false, new() { MaxWords = 3 }), "no word times", "TranscriptionOptions.WordTimes");
    }

    // A speaker encoder that is no converter: the clips' mean and loudest sample.
    private sealed class LevelEncoder(string name, Device device, string? folder = null) : ISpeakerEncoder
    {
        public string Name => name;

        public int SampleRate => 8000;

        public int EmbeddingSize => 2;

        public Device Device => device;

        public string? Folder => folder;

        public float[] Embed(IReadOnlyList<AudioData> clips, CancellationToken cancellationToken = default) =>
            [clips.Average(c => c.Samples.Average(MathF.Abs)), clips.Max(c => c.Samples.Max(MathF.Abs))];

        public void Dispose()
        {
        }
    }

    internal static void ReferenceVoiceStore(Device device)
    {
        CpuOnly(device);
        string root = TempFolder("references");
        try
        {
            IReferenceVoiceStore store = new FolderVoiceStore(Path.Combine(root, "store"));
            string[] clips = [AudioData("wav/pcm16.wav"), AudioData("wav/stereo16.wav")];
            var consenting = Consenting() with { Transcripts = ["Good morning, the train leaves at nine.", null] };
            ThrowsNaming<ArgumentException>(() => store.AddReference("omar", clips, null, consenting with { Consent = null, KeepClips = true }), "no consent", "consent");
            ThrowsNaming<ArgumentException>(() => store.AddReference("omar", clips, null, consenting), "clips not kept and no embedding", "VoiceAddOptions.KeepClips", "encoder");
            ThrowsNaming<ArgumentException>(() => store.AddReference("omar", clips, null, consenting with { KeepClips = true, Transcripts = ["Good morning."] }), "a transcript missing", "2 clip(s)", "1 transcript");
            Check(store.List().Count == 0, "a refused voice leaves nothing");

            // The clips and what is said in them.
            var voice = store.AddReference("omar", clips, null, consenting with { KeepClips = true });
            Check(voice.Kind == VoiceKinds.Reference && voice.ClipsKept && voice.EmbeddingSize == 0 && voice.Encoder is null && voice.Consent is not null
                && voice.Clips.Select(c => c.Transcript).SequenceEqual(["Good morning, the train leaves at nine.", null]), $"the voice: {voice.Manifest}");
            var read = store.ReadReference(voice);
            Check(read.Name == "omar" && read.Embedding is null && read.Clips.Count == 2 && read.Clips[0].Transcript == "Good morning, the train leaves at nine." && read.Clips[1].Transcript is null, "read back");
            for (int i = 0; i < 2; i++)
            {
                var source = AudioCodecs.Decode(clips[i]);
                var expected = FolderVoiceStore.Prepare(source, source.SampleRate, consenting);
                Check(read.Clips[i].Audio.SampleRate == source.SampleRate && read.Clips[i].Audio.Samples.AsSpan().SequenceEqual(expected.Samples), $"clip {i}: one channel, trimmed, at its own rate");
            }

            // An embedding alone: the clips stay with the person.
            using var encoder = new LevelEncoder("step-encoder", device);
            var embedded = store.AddReference("mona", clips, encoder, consenting);
            Check(!embedded.ClipsKept && !Directory.Exists(Path.Combine(embedded.Folder, FolderVoiceStore.ClipsFolder)) && embedded.Encoder == "step-encoder" && embedded.EmbeddingSize == 2, "the clips are not kept unless asked");
            var values = store.ReadReference(embedded);
            var prepared = clips.Select(c => FolderVoiceStore.Prepare(AudioCodecs.Decode(c), 8000, consenting)).ToArray();
            Check(values.Clips.Count == 0 && values.Encoder == "step-encoder" && values.Embedding!.AsSpan().SequenceEqual(encoder.Embed(prepared)), "the embedding of the trimmed clips");

            // An embedding voice keeps its transcripts too, and is no reference voice.
            var converted = store.Add("sara", clips, encoder, consenting);
            Check(converted.Kind == VoiceKinds.Embedding && converted.Clips[0].Transcript is not null, "a transcript with a voice that is converted to");
            ThrowsNaming<InvalidDataException>(() => store.ReadReference(converted), "a voice of another kind", "'embedding'", VoiceKinds.Reference);

            // Out and in again.
            string zip = Path.Combine(root, "omar.zip");
            store.Export("omar", zip);
            IReferenceVoiceStore other = new FolderVoiceStore(Path.Combine(root, "other"));
            var imported = other.ReadReference(other.Import(zip));
            Check(imported.Clips.Count == 2 && imported.Clips.Zip(read.Clips).All(p => p.First.Transcript == p.Second.Transcript && p.First.Audio.Samples.AsSpan().SequenceEqual(p.Second.Audio.Samples)), "imported as it was exported");

            File.Delete(Path.Combine(voice.Folder, FolderVoiceStore.ClipsFolder, "pcm16.wav"));
            ThrowsNaming<InvalidDataException>(() => store.ReadReference(voice), "a clip taken away", "'omar'", "pcm16.wav");
            ThrowsNaming<InvalidDataException>(() => new FolderVoiceStore(Path.Combine(root, "third")).Import(voice.Folder), "importing it so", "pcm16.wav");
            var escaping = voice.Manifest;
            escaping["clips"]![0]!["file"] = "../../secret.wav";
            string folder = Path.Combine(root, "escaping");
            Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder, FolderVoiceStore.ManifestFile), escaping.ToJsonString());
            ThrowsNaming<InvalidDataException>(() => new FolderVoiceStore(Path.Combine(root, "third")).Import(folder), "a clip outside the voice's folder", "secret.wav");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    internal static void ReferenceVoiceSpoken(Device device)
    {
        VitsPlugin.Register();
        string root = TempFolder("reference-spoken");
        var family = new StepSpeechFamily();
        var clipless = new StepSpeechFamily("EmbeddingOnlyTest") { References = VoiceReferences.Embedding };
        SpeechSynthesisFamilies.Register(family);
        SpeechSynthesisFamilies.Register(clipless);
        try
        {
            var store = new FolderVoiceStore(Path.Combine(root, "store"));
            string[] clip = [AudioData("wav/pcm16.wav")];
            using var encoder = new LevelEncoder("step-encoder", device);
            using var foreign = new LevelEncoder("other-encoder", device);
            store.AddReference("omar", clip, null, Consenting(keepClips: true) with { Transcripts = ["Good morning."] });
            store.AddReference("silent", clip, null, Consenting(keepClips: true));
            store.AddReference("mona", clip, encoder, Consenting());
            store.AddReference("away", clip, foreign, Consenting());
            var load = new SpeechSynthesisLoadOptions { Device = device };
            using (var step = SpeechSynthesisModels.Load(StepModel(Path.Combine(root, "step")), load))
            using (var voiced = new VoicedSynthesizer(step, store, ownsSynthesizer: false))
            {
                var said = family.Last!;
                var omar = store.ReadReference(store.Find("omar")!);
                var (audio, _) = voiced.Speak("Hello", new() { Voice = "omar", Style = "calm", Seed = 3 });
                var asked = said.Asked[^1];
                Check(asked.Voice is null && asked.Style == "calm" && asked.Seed == 3 && asked.Reference is { Name: "omar", Clips.Count: 1 } && audio.Samples[0] == 0.25f + omar.Clips[0].Audio.Samples[0],
                    "the voice reaches the synthesizer with the rest of the options");
                voiced.Speak("Hello again", new() { Voice = "OMAR" });
                Check(ReferenceEquals(said.Asked[^1].Reference, asked.Reference), "its clips are decoded once");
                Check(voiced.Speak("Hello", new() { Voice = "mona" }).Audio.Samples[0] == 0.25f + store.ReadReference(store.Find("mona")!).Embedding![0], "an embedding of the encoder it names");
                ThrowsNaming<NotSupportedException>(() => voiced.Speak("Hello", new() { Voice = "silent" }), "a clip without its transcript", "'silent'", "a clip without a transcript", "a clip with its transcript", "'step-encoder'");
                ThrowsNaming<NotSupportedException>(() => voiced.Speak("Hello", new() { Voice = "away" }), "another encoder's embedding", "'other-encoder'", "'step-encoder'");
                Check(voiced.Speak("Hello", new() { Voice = "narrator" }).Audio.Samples[0] == 0.25f, "the model's own speaker first");

                // Installed again under the name: read again.
                store.AddReference("omar", [AudioData("wav/stereo16.wav")], null, Consenting(keepClips: true) with { Transcripts = ["Good evening."], Overwrite = true });
                voiced.Speak("Hello", new() { Voice = "omar" });
                Check(said.Asked[^1].Reference!.Clips[0].Transcript == "Good evening.", "a voice installed again is read again");
            }

            using (var only = SpeechSynthesisModels.Load(StepModel(Path.Combine(root, "only"), "EmbeddingOnlyTest"), load))
            using (var voiced = new VoicedSynthesizer(only, store, ownsSynthesizer: false))
            {
                ThrowsNaming<NotSupportedException>(() => voiced.Speak("Hello", new() { Voice = "omar" }), "clips to a family that takes an embedding", "'EmbeddingOnlyTest'", "a clip with its transcript", "an embedding");
                voiced.Speak("Hello", new() { Voice = "mona" });
            }

            using (var vits = SpeechSynthesisModels.Load(TinyVits, load))
            using (var voiced = new VoicedSynthesizer(vits, store, ownsSynthesizer: false))
            {
                ThrowsNaming<NotSupportedException>(() => voiced.Speak("abc", new() { Voice = "omar" }), "a family that takes none", "'omar'", $"'{VitsSpeechFamily.Architecture}'", "voice converter");
            }
        }
        finally
        {
            SpeechSynthesisFamilies.Unregister(family.Name);
            SpeechSynthesisFamilies.Unregister(clipless.Name);
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class LevelEncoderFamily(string name, string key) : ISpeakerEncoderFamily
    {
        public string Name => name;

        public bool Recognizes(JsonObject config) => config[key] is not null;

        public ISpeakerEncoder Read(SpeakerEncoderCheckpoint checkpoint, SpeakerEncoderLoadOptions options)
        {
            Check(checkpoint.Tensors.Read("voice.weight").Length == 1, "the checkpoint is open while it is read");
            return new LevelEncoder(name, options.Device ?? Device.Default, checkpoint.Folder);
        }
    }

    internal static void SpeakerEncoderRegistry(Device device)
    {
        OpenVoicePlugin.Register();
        string root = TempFolder("speaker-encoders");
        try
        {
            string named = StepModel(Path.Combine(root, "named"), "LevelEncoderTest"), plain = StepModel(Path.Combine(root, "plain"), null);
            var options = new SpeakerEncoderLoadOptions { Device = device };
            Check(SpeakerEncoders.Names.Count == 0, $"the library registers none: {string.Join(", ", SpeakerEncoders.Names)}");
            ThrowsNaming<NotSupportedException>(() => SpeakerEncoders.Load(named, options).Dispose(), "none registered", "'LevelEncoderTest' is not registered", "SpeakerEncoders.Register", OpenVoiceFamily.FamilyName);
            ThrowsNaming<NotSupportedException>(() => SpeakerEncoders.Get("no-such"), "a family by name", "'no-such' is not registered");
            SpeakerEncoders.Register(new LevelEncoderFamily("LevelEncoderTest", "no_such_key"));
            SpeakerEncoders.Register(new LevelEncoderFamily("StyleWidthTest", "style_width"));
            try
            {
                using (var byName = SpeakerEncoders.Load(named, options))
                using (var byConfig = SpeakerEncoders.Load(plain, options))
                using (var asked = SpeakerEncoders.Load(plain, options with { Family = "LevelEncoderTest" }))
                {
                    Check(byName.Name == "LevelEncoderTest" && byConfig.Name == "StyleWidthTest" && asked.Name == "LevelEncoderTest" && byName.Folder == Path.GetFullPath(named) && byName.Device == device,
                        "by config.json's name, by what a family recognizes, and by the options");
                }

                // A voice converter is an encoder too.
                using var converter = SpeakerEncoders.Load(TinyOpenVoice, options);
                using var direct = LoadOpenVoice(TinyOpenVoice, device);
                var clip = OpenVoiceInputs().Clips[0];
                Check(converter.Name == OpenVoiceFamily.FamilyName && converter.Embed([clip]).AsSpan().SequenceEqual(direct.Embed([clip])), "a converter's embedding through SpeakerEncoders");
                ThrowsNaming<NotSupportedException>(() => SpeakerEncoders.Load(plain, options with { Family = "no-such" }).Dispose(), "an unknown family asked for", "'no-such' is not registered", "LevelEncoderTest");
            }
            finally
            {
                SpeakerEncoders.Unregister("LevelEncoderTest");
                SpeakerEncoders.Unregister("StyleWidthTest");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // A decoder whose samples are a plain sum over the frames around each: what a network's context is, exactly.
    private sealed class SummedCodes(int left, int right, int most = int.MaxValue) : ISoundCodeDecoder
    {
        public string Name => "summed";

        public Device Device => Device.Cpu;

        public int SampleRate => 800;

        public IReadOnlyList<int> CodebookSizes => [16, 8, 8];

        public int SamplesPerFrame => 10;

        public int LeftContextFrames => left;

        public int RightContextFrames => right;

        public int Longest { get; private set; }

        public int Calls { get; private set; }

        public AudioData Decode(ReadOnlySpan<int> codes, CancellationToken cancellationToken = default)
        {
            int frames = codes.Length / 3;
            Calls++;
            if (frames > most)
            {
                throw new ResourceLimitExceededException($"{frames} frames do not fit");
            }

            Longest = Math.Max(Longest, frames);
            var samples = new float[frames * 10];
            for (int t = 0; t < frames; t++)
            {
                for (int s = 0; s < 10; s++)
                {
                    int sum = 0;
                    for (int at = Math.Max(0, t - left); at <= Math.Min(frames - 1, t + right); at++)
                    {
                        sum += (codes[at * 3] + 17 * codes[at * 3 + 1] + 141 * codes[at * 3 + 2]) * (3 + at - t) * (s + 1);
                    }

                    samples[t * 10 + s] = sum;
                }
            }

            return new AudioData(samples, 1, SampleRate);
        }

        public void Dispose()
        {
        }
    }

    private sealed class SummedCodesFamily : ISoundCodeFamily
    {
        public string Name => "SummedCodesTest";

        public bool Recognizes(JsonObject config) => config["style_width"] is not null;

        public ISoundCodeDecoder Read(SoundCodeCheckpoint checkpoint, SoundCodeLoadOptions options) => new SummedCodes((int)checkpoint.Config["style_width"]!, 0);
    }

    private static int[] RandomCodes(int seed, int frames, IReadOnlyList<int> sizes)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, frames * sizes.Count).Select(i => random.Next(sizes[i % sizes.Count]))];
    }

    // The samples of codes appended some frames at a time.
    private static float[] StreamedCodes(ISoundCodeDecoder decoder, SoundCodeStream stream, int[] codes, int[] pieces)
    {
        var samples = new List<float>();
        int at = 0, k = decoder.Codebooks;
        for (int i = 0; at < codes.Length; i++)
        {
            int count = Math.Min(pieces[i % pieces.Length] * k, codes.Length - at);
            samples.AddRange(stream.Append(codes.AsSpan(at, count))?.Samples ?? []);
            at += count;
        }

        samples.AddRange(stream.Finish()?.Samples ?? []);
        return [.. samples];
    }

    internal static void SoundCodePieces()
    {
        foreach (var (left, right) in new[] { (0, 0), (3, 0), (2, 2), (0, 4), (25, 1) })
        {
            using var decoder = new SummedCodes(left, right);
            Check(((ISoundCodeDecoder)decoder).Codebooks == 3 && ((ISoundCodeDecoder)decoder).FrameRate == 80, "three codes a frame, 80 frames a second");
            var codes = RandomCodes(left * 10 + right, 97, decoder.CodebookSizes);
            var whole = decoder.Decode(codes).Samples;
            foreach (double seconds in new[] { 0, 0.05, 0.1, 0.5, 5 })
            {
                using var pieced = new SummedCodes(left, right);
                var audio = SoundCodeDecoders.Decode(pieced, codes, seconds);
                Check(audio.SampleRate == 800 && audio.Samples.AsSpan().SequenceEqual(whole), $"context {left}/{right}, pieces of {seconds} s");
                Check(seconds is 0 or 5 || pieced.Longest <= Math.Max(1, (int)(seconds * 80)) + left + right, $"a piece of {seconds} s holds {pieced.Longest} frames");
            }

            foreach (int[] pieces in new[] { new[] { 1 }, [7, 1, 3], [97], [40] })
            {
                foreach (var (size, first) in new (int, int?)[] { (1, null), (6, 2), (20, null), (200, null) })
                {
                    using var streaming = new SummedCodes(left, right);
                    var stream = new SoundCodeStream(streaming, size, first);
                    for (int again = 0; again < 2; again++)
                    {
                        Check(StreamedCodes(streaming, stream, codes, pieces).AsSpan().SequenceEqual(whole), $"context {left}/{right}, written {string.Join("/", pieces)} at a time, decoded {size} (first {first}), sound {again}");
                    }

                    Check(size == 200 || streaming.Longest <= size + left + right, $"no more than a piece with its context is decoded at once: {streaming.Longest}");
                }
            }

            // Short of memory: smaller pieces, the same samples.
            using var tight = new SummedCodes(left, right, most: 12 + left + right);
            Check(SoundCodeDecoders.Decode(tight, codes, 1).Samples.AsSpan().SequenceEqual(whole), $"context {left}/{right}: a device that holds 12 frames and their context");
            Check(SoundCodeDecoders.Decode(tight, codes, 5).Samples.AsSpan().SequenceEqual(whole), $"context {left}/{right}: a piece longer than the sound is halved too");
            ThrowsNaming<ResourceLimitExceededException>(() => SoundCodeDecoders.Decode(tight, codes, 0), "one pass asked for, more than the device holds", "do not fit");
        }

        using var summed = new SummedCodes(1, 0);
        Check(SoundCodeDecoders.Decode(summed, [], 1).Length == 0 && new SoundCodeStream(summed, 4).Finish() is null, "no codes, no sound");
        ThrowsNaming<ArgumentException>(() => SoundCodeDecoders.Decode(summed, [0, 0], 1), "half a frame", "whole frames of 3", "'summed'");
        ThrowsNaming<ArgumentException>(() => SoundCodeDecoders.Decode(summed, [0, 0, 0, 0, 8, 0], 1), "a code outside its table", "Code 8", "frame 1", "table 1", "0 to 7");
        ThrowsNaming<ArgumentException>(() => new SoundCodeStream(summed, 4).Append([16, 0, 0]), "a streamed code outside its table", "Code 16");

        string root = TempFolder("sound-codes");
        try
        {
            string named = StepModel(Path.Combine(root, "named"), "SummedCodesTest"), plain = StepModel(Path.Combine(root, "plain"), null);
            Check(SoundCodeDecoders.Names.Count == 0, "the library registers none");
            ThrowsNaming<NotSupportedException>(() => SoundCodeDecoders.Load(named).Dispose(), "none registered", "'SummedCodesTest' is not registered", "SoundCodeDecoders.Register");
            SoundCodeDecoders.Register(new SummedCodesFamily());
            try
            {
                using var byName = SoundCodeDecoders.Load(named);
                using var byConfig = SoundCodeDecoders.Load(plain);
                Check(byName.LeftContextFrames == 5 && byConfig.LeftContextFrames == 5 && SoundCodeDecoders.Origin("SummedCodesTest") != Overrides.Library, "by config.json's name and by what the family recognizes");
                ThrowsNaming<NotSupportedException>(() => SoundCodeDecoders.Load(plain, new() { Family = "no-such" }).Dispose(), "an unknown family asked for", "'no-such' is not registered", "SummedCodesTest");
            }
            finally
            {
                SoundCodeDecoders.Unregister("SummedCodesTest");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // A small network of the library's parts, as a plug-in builds one: tables, a convolution over the past, Snake and a
    // transposed convolution of eight samples a frame.
    private sealed class SmallSoundDecoder : ISoundCodeDecoder
    {
        private readonly SplitResidualCodebooks _tables;
        private readonly Conv1d _in, _out;
        private readonly ConvTranspose1d _up;
        private readonly Snake _snake;

        public SmallSoundDecoder(Device device)
        {
            var random = new Random(91);
            ResidualCodebooks Group(params int[] sizes) => ResidualCodebooks.FromTables([.. sizes.Select(s => (ReadOnlyMemory<float>)RandomArray(random, s * 4))], 4, device,
                new Linear(4, 6, false, device, random));
            _tables = new SplitResidualCodebooks(Group(16), Group(8, 8));
            _in = new Conv1d(new Conv2d(6, 5, (1, 3), (1, 1), (0, 0), null, 1, true, device, random));
            _snake = new Snake(5, amounts: true, logScale: true, initial: 1f, device: device);
            _up = new ConvTranspose1d(new ConvTranspose2d(5, 4, (1, 8), (1, 8), (0, 0), null, null, 1, true, device, random));
            _out = new Conv1d(new Conv2d(4, 1, (1, 7), (1, 1), (0, 0), null, 1, true, device, random));
            Device = device;
        }

        public string Name => "small";

        public Device Device { get; }

        public int SampleRate => 8000;

        public IReadOnlyList<int> CodebookSizes => _tables.Sizes;

        public int SamplesPerFrame => 8;

        public int LeftContextFrames => 3;                                       // two of the first convolution, one of the last's six samples

        public int RightContextFrames => 0;

        public AudioData Decode(ReadOnlySpan<int> codes, CancellationToken cancellationToken = default)
        {
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            var x = _tables.Decode(codes, 1);                                    // [1, 6, frames]
            x = _snake.Forward(_in.Forward(x.Pad(2, 2, 0)));
            x = _out.Forward(_up.Forward(x).Pad(2, 6, 0)).Tanh();
            return new AudioData(x.ToArray(), 1, SampleRate);
        }

        public void Dispose()
        {
            foreach (var layer in new Module[] { _tables, _in, _snake, _up, _out })
            {
                layer.Dispose();
            }
        }
    }

    internal static void SoundCodeNetwork(Device device)
    {
        using var decoder = new SmallSoundDecoder(device);
        var codes = RandomCodes(92, 60, decoder.CodebookSizes);
        var whole = decoder.Decode(codes).Samples;
        Check(whole.Length == 60 * 8 && whole.Distinct().Count() > 100, $"{whole.Length} samples");
        CloseRelative(whole, SoundCodeDecoders.Decode(decoder, codes, 0.011).Samples, 1e-5f, "eleven frames at a time");
        CloseRelative(whole, StreamedCodes(decoder, new SoundCodeStream(decoder, 5, 1), codes, [2]), 1e-5f, "streamed as the codes are written");
    }
}
