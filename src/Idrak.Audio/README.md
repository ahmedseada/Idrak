# Idrak.Audio

Sound for Idrak: the general machinery every audio application needs and no model family, with the families
as plug-ins (`samples/`), as `Idrak.Vision` and `Idrak.Imaging` are built.

Built so far:

- `AudioData`: planar float32 samples `[channels, samples]` in [-1, 1] at a sample rate; a 16-bit file's samples stay
  as bytes until the floats are read (`TryGetSamples16`), `ToMono`, `Channel`, `Pad`, `Slice`.
- `AudioCodecs` and `AudioEncoders`: registries of sound formats by name (`Register`, `Unregister`, `Names`, `Get`,
  `Default`, `Origin`, `SetPolicy`), `AudioCodecs.ReadInfo` / `Decode` / `Load`, `AudioEncoders.Save`.
- "wav": RIFF/WAVE, PCM 8 to 32 bits, float 32 and 64, WAVE_FORMAT_EXTENSIBLE, chunks before `data` skipped, a data
  chunk larger than the file cut to the file; RF64 and compressed variants refused by name. The encoder writes PCM 8 to
  32 bits and float 32, extensible past two channels or 16 bits.
- "flac" (decode only): 4 to 32 bits, every subframe kind (constant, verbatim, fixed, LPC), wasted bits, the stereo
  pairs; an ID3v2 tag before the stream skipped; frames found by their sync code and decoded in parallel, every CRC
  checked (a damaged frame refused by number). `FlacOptions`: `KeepCutEnd` (a file cut inside its last frame keeps its
  whole frames, as a WAV cut short does), `CheckCrc`, `FramesPerTask`. MP3 and MP2 decoding (`Mp3Codec`, a port of minimp3) and MP3 encoding (`Mp3Encoder`, written from the ISO specifications; `Mp3EncodeOptions`, the IDRAK_MP3_* variables) are built in too. Ogg and AAC would be plug-ins (`AudioCodecs.Register`).

Live sound: `AudioCaptures`, a registry of `IAudioCapture`s that record from the system's input devices,
"winmm" (Windows' waveIn), "alsa" (Linux's libasound) and "aaudio" (Android's libaaudio, API 26 and later) built in,
each loading the system's own audio library at run time (`ForThisMachine` picks the first that can run, `Devices` lists
the inputs); `AudioPlaybacks`, its mirror for sound out: `IAudioPlayback`s ("winmm" through waveOut, "alsa", "aaudio")
open an `IAudioOutput` whose `WriteAsync` queues blocks in order (waiting while `AudioPlaybackOptions.BufferSeconds` is
queued) and whose `DrainAsync` waits until everything written has played, sound at another rate or channel count
converted once per block (the library's `Resampler`, as one stream across blocks); `PcmStreamInput` reads a stream as it
arrives (a WAV header, or raw `s16le`/`f32le`); and `LiveTranscriber`, which transcribes any `IAudioInput` with any
recognizer as the sound comes: the open segment read again every `StepSeconds`, its words made final by a commit policy
(`LiveCommitPolicies`, "agreement" built in), a segment ended by a pause, by `WindowSeconds` or by the end, quiet never
transcribed. `LiveTranscriptionOptions` holds every setting.

Voices: `VoiceConverters` (a registry of converter families, none in the library; OpenVoice is
the plug-in `Idrak.Audio.Plugins.OpenVoice`), `VoiceStores` with the built-in "folder" store (`FolderVoiceStore`: one folder per
voice under `IDRAK_VOICES`, else voices/ under `IDRAK_CACHE` or `~/.cache/idrak`, with voice.json holding the consent,
the clips' SHA-256s, seconds and agreements, and embedding.safetensors), and `VoicedSynthesizer`, which speaks
`SpeechSynthesisOptions.Voice` as a checkpoint's speaker first, else as an installed voice (converted, a checkpoint of
its own, or a named speaker).

Splitting: `AudioSplitters`, a registry of `IAudioSplitter`s with "silence" (the pieces between pauses: each
frame's energy against the loudest frame's, in one pass over each channel; pauses shorter than `MinSilenceSeconds` stay
inside a piece, `PadSeconds` of silence kept on both sides, a piece over `MaxSeconds` cut again at its quietest frame)
and "seconds" (pieces of a fixed length) built in; `AudioSplitOptions` holds every setting. `SpeechSynthesisOptions` and
`VoiceConversionOptions` gained `DecoderSeconds` (the decoder's piece for one call; null: the model's own setting).

Speech text: the front end a synthesizer's tokenizer runs before it looks symbols up, in `Idrak.Audio.Abstractions`:
`ITextRomanizer` and `TextRomanizers` (a script's text to the Latin letters a checkpoint was trained on; none built in:
Idrak.Audio.Plugins' VITS family registers "uroman-arabic"; `For` picks the one covering a text's script),
`ITextPhonemizer` and `TextPhonemizers` (text to the phonemes a checkpoint reads; none built in, as the library starts no
outside program: Idrak.Audio.Plugins' "espeak-ng" runs the espeak-ng program the user installs; `KeepingPunctuation`
phonemizes between the marks). What a checkpoint's text front end needs is read before it is loaded:
`SpeechSynthesisModels.TextNeeds` (from a family that implements `ITextFrontEndSynthesisFamily`, VITS's tokenizer_config.json)
gives `SpeechTextNeeds` (phonemes and their language, romanised text), and `SpeechTextNeeds.Missing` says, family-neutrally,
what of it is not registered here, so an app lists such a model with its reason. `Subtitles` writes a transcription's segments as
SubRip or WebVTT.

Layers (`Idrak.Audio.Layers`): the generative speech layers the VITS and OpenVoice plug-ins used to carry,
each built from a checkpoint by a `FromStored` factory over `StoredLayers` (transformers' tensor names, a prefix per
part) or from the library's layers directly: `WaveNet` (gated residual layers with global conditioning, the tanh ·
sigmoid gate one kernel), `ResidualCouplingLayer` and `ResidualCouplingBlock` (mean-only affine coupling flows, `Forward`
and `Reverse`), `PosteriorEncoder` (a spectrogram's latents' means and log-stddevs), `HifiGanResidualBlock` and
`HifiGanGenerator` (`Samples` decodes long latents in pieces with `ContextFrames` of context, so device memory follows the
piece), `HifiGanDiscriminators` with `HifiGanDiscriminatorConfig` (VITS's multi-period and HiFi-GAN's multi-scale
discriminators, created from a seed or read from `discriminator.safetensors` or a release's `D_*.pth`, saved back),
`HifiGanVocoder` (HiFi-GAN as an `IVocoder` read from a checkpoint folder under transformers' names, SpeechT5's and
FastSpeech 2's vocoders among them, the log-mel standardized with the checkpoint's mean and scale; an app registers one
by name with `HifiGanVocoder.RegisterFolder`, so any synthesizer that speaks through a vocoder can use it). With
them `AdversarialLosses` (the least-squares GAN losses and feature matching), `MonotonicAlignment` (the search and its
durations, on the host in float as VITS adds) and `DifferentiableLogMel` (the log-mel of sound as tensor operations, so a
mel loss reaches the generator). A padded batch goes through them with `PaddedSequences` masks; each block the trainer
may checkpoint runs through `Checkpointing.RunBlock`, so `ActivationMemory.CheckpointBlocks()` reaches it.

Cleaning: `AudioCleaners`, a registry of `IAudioCleaner` stages a recording goes through before it is used, with
"highpass" (a second-order Butterworth high-pass: DC and rumble out), "denoise" (spectral gating: each frequency's noise
floor read from its quietest frames and gated off through the STFT and back, at most `DenoiseFloorDecibels`), "trim"
(the silence at both ends cut, a pad kept) and "normalize" (the speech level brought to `TargetDecibels`, the peak under
`PeakCeiling`) built in; `AudioCleaningOptions` holds every setting, and `Settings` for a plug-in's stage (a model that
isolates the voice registers under the same contract). The speech trainers run `SpeechTrainingOptions.Cleaning` over
every utterance before its features (cached under the cleaning), and `idrak data audio --clean` writes cleaned files.

Processing: `AudioProcessors`, a registry of `IAudioProcessor`s, and `AudioPipeline`, a chain of them written
as text the way images have `ImageTransformPipeline`: `highpass=80, denoise=1.5 quantile=0.2, trim, normalize=-20 peak=0.9`
(steps comma-separated, each a name, an optional value and space-separated `key=value` options; JSON as a string or an
array of strings and `{"name", "value", ...}` objects). A processor declares its inputs (`AudioProcessorParameter`: kind,
range, unit, default), from which its keys and checks follow, and whether it is **live**: a live one opens an
`IAudioStage` that takes blocks in order, keeping its state between them (implement `Open`); a whole-recording one
implements `Apply` and its stage gives the result when flushed. `Apply` runs a recording (consecutive live steps over one
copy, written in place), `Open` gives one stage for blocks, and `Wrap(IAudioInput)` cleans live sound as it comes,
refusing a step that needs the whole recording. Built in: "highpass" (live), "denoise", "trim" and "normalize" (whole
recording), which the cleaning stages above run through with the same samples as before; the filters "gain", "dc",
"lowpass", "bandpass", "notch", "dehum" (mains hum and its harmonics), "eq", "lowshelf", "highshelf", "presence" (the
clarity of speech: a wide boost of the consonants' band), "preemphasis", "mono" and "resample" (live, Butterworth orders
on highpass, lowpass and bandpass); the dynamics "gate",
"compress", "limit" (look-ahead, never over its ceiling), "agc" and "loudness-live" (live), "loudness" (BS.1770 / R128
integrated, to a target LUFS under a true-peak ceiling) and "peaknorm" (whole recording); noise and repair,
"denoise-live" (spectral gating against a running noise floor), "declick" (least-squares AR fill), "declip" (clipped
runs rebuilt above the clip level), "deess" (a split-band compressor on the sibilance band) and "dereverb" (late-reverb
spectral suppression) live, "spectral-gate" (a per-bin gate over a noise profile) whole recording. After a comma a registered
name starts a new step, so an option is best written after a space (`normalize=-20 peak=0.9`). Anyone adds one with
`AudioProcessors.Register`:

```csharp
sealed class Gain : ILiveAudioProcessor          // live: block by block (IRecordingAudioProcessor needs the whole recording)
{
    public string Name => "gain";
    public string Summary => "a gain in dB";
    public IReadOnlyList<AudioProcessorParameter> Parameters { get; } =
        [new("", "Gain", AudioProcessorInput.Number) { Min = -60, Max = 24, Unit = "dB" }];

    public IAudioStage Open(AudioProcessorStep step, int sampleRate, int channels) =>
        new Stage((float)Math.Pow(10, step.Number() / 20), sampleRate, channels);

    sealed class Stage(float gain, int sampleRate, int channels) : IAudioStage
    {
        public int SampleRate => sampleRate;
        public int Channels => channels;
        public AudioData Process(AudioData block) { foreach (ref float x in block.Samples.AsSpan()) x *= gain; return block; }
        public AudioData Flush() => new([], channels, sampleRate);
    }
}

AudioProcessors.Register(new Gain());
var clean = AudioPipeline.Parse("highpass=80, gain=6").Apply(recording);
```

`SpeechTrainingOptions.Processing` runs a pipeline over every utterance after the cleaning stages (its text in the
options' JSON as `"processing"`, in the checkpoints and in the feature cache key, so processed rows stay apart).

The command line (`idrak help audio`): `idrak transcribe` (`--audio-clean PIPELINE` on files and `--live`),
`idrak speak` (`--audio-clean`), `idrak voice add|list|show|remove|export|import`, `idrak data audio`, `idrak data mel`,
`idrak audio process IN -o OUT --pipeline P` and `idrak audio processors`, `--clean` taking a pipeline on `pretrain`,
`voice train` and `data audio`, and `--audio` on `idrak run` and `idrak chat`.

```csharp
var audio = AudioCodecs.Load("clip.wav", channels: 1);   // mono, as the file's rate
AudioEncoders.Save("copy.wav", audio, new AudioEncodeOptions { BitsPerSample = 24 });
```

## What a voice family brings, and what it finds here

A family (a plug-in) registers itself and says what it can do; what it cannot do the library refuses by its name, so
nothing asked for is passed over. A family written before a setting existed takes none of them and needs no change.

**Settings while speaking.** `SpeechSynthesisOptions.Language`, `Style` (how to speak, in words), `Sampling` (the
library's `SamplingSettings`, for a model that writes its sound step by step), `MaxSeconds` and `Reference` reach a
synthesizer that names them in `Settings`, `Languages` and `References`; `SpeechSynthesisLoadOptions.Weights`,
`WeightType`, `Cache` and `CacheLayout` reach a family that names them in `LoadSettings`:

```csharp
sealed class MySpeechFamily : ISpeechSynthesisFamily
{
    public string Name => "MySpeechModel";                                    // config.json's architecture
    public SynthesisLoadSettings LoadSettings => SynthesisLoadSettings.Weights | SynthesisLoadSettings.Cache;
    public ISpeechSynthesizer Read(SpeechSynthesisCheckpoint checkpoint, SpeechSynthesisLoadOptions options) => new MySpeech(checkpoint, options);
}

sealed class MySpeech(SpeechSynthesisCheckpoint checkpoint, SpeechSynthesisLoadOptions load) : ISpeechSynthesizer
{
    public string Family => "MySpeechModel";
    public SpeakingSettings Settings => SpeakingSettings.Language | SpeakingSettings.Style | SpeakingSettings.Sampling | SpeakingSettings.Length;
    public IReadOnlyCollection<string> Languages => ["en", "ar"];
    public VoiceReferences References => VoiceReferences.ClipWithTranscript;  // it speaks in a voice it is given

    public (AudioData Audio, SynthesisStats Stats) Speak(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= new();
        options.RequireSupported(this);                                       // refuses what this model does not do, by name
        var sampling = SamplingSettings.Resolve(null, options.Sampling, SamplingSettings.Read(checkpoint.Folder!));   // what is asked, else what the model recommends
        // ... options.Language, options.Style, options.Reference?.Clips[0], load.Layout
    }
    // Device, SampleRate, Voices, SpeakStream, Dispose
}
```

**A model folder that names no architecture** needs no contract of its own: the plug-in registers a checkpoint format
that knows such a folder and whose `Prepare` gives one that names it. Loading, `SpeechSynthesisModels.Architecture` and
`TextNeeds` then read it as any other:

```csharp
sealed class MyFolderFormat : ICheckpointFormat
{
    public string Name => "my-speech-folder";
    public bool CanOpen(string path) => File.Exists(Path.Combine(path, "my-weights.pth"));        // the original, and the prepared folder (a link to it, or its path in a file)
    public string Prepare(string path)
    {
        string folder = Path.Combine(ComputeResources.CacheFolder, "my-speech", Path.GetFileName(path));
        Directory.CreateDirectory(folder);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(path, "config.json")))!.AsObject();
        config["architectures"] = new JsonArray("MySpeechModel");
        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());            // the model's own folder stays as it is
        return folder;
    }
    public ITensorStore Open(string folder) => /* the original's weights */;
    public IEnumerable<string> Notes(string folder) => [];
}

CheckpointFormats.Register(new MyFolderFormat());                             // asked before the built-in formats
```

**Voices handed to the synthesizer.** An installed voice of kind "reference" (`VoiceKinds.Reference`) is not converted to
afterwards: `VoicedSynthesizer` puts it in `SpeechSynthesisOptions.Reference` (its clips with what is said in them, its
embedding, or both), and refuses it by name for a synthesizer that takes none, or not what the voice holds. Consent is
required for every kind, and the clips are kept only when asked, so a voice without an embedding is refused until they
are:

```csharp
var store = (IReferenceVoiceStore)VoiceStores.Get(VoiceStores.FolderName);
store.AddReference("sara", ["sara.wav"], encoder: null, new VoiceAddOptions
{
    Consent = new VoiceConsent("Sara", "I agree that my voice is installed.", DateTimeOffset.UtcNow),
    Transcripts = ["Good morning, the train leaves at nine."],
    KeepClips = true,                                                         // the voice is its clips
});
using var speaker = new VoicedSynthesizer(SpeechSynthesisModels.Load("my-speech-model"), store);
var (audio, _) = speaker.Speak("See you tomorrow.", new() { Voice = "sara" });
```

**Speaker encoders.** `SpeakerEncoders` holds the families that make a voice's embedding and convert no speech
(`ISpeakerEncoderFamily`); a voice converter is an encoder too, and `SpeakerEncoders.Load` reads both. A synthesizer names
the family whose embeddings it takes in `ReferenceEncoder`.

**Sound codes to sound.** `SoundCodeDecoders` stands beside `Vocoders` for the networks that turn rows of code indices,
one for each code table a frame, into samples. The library has no trained one, so the registry starts empty and says so.
A decoder tells its rate, tables, samples a frame and how many frames around one its samples are made from; the library
decodes a long sound in pieces with that context, or as the codes are written, with memory that follows the piece. The
parts are the library's (`Idrak.Layers`): `ResidualCodebooks` and `SplitResidualCodebooks` (the tables), `Snake`:

```csharp
sealed class MyCodeDecoder(SplitResidualCodebooks tables, Conv1d first, Snake snake, ConvTranspose1d up, Conv1d last, Device device) : ISoundCodeDecoder
{
    public string Name => "my-codes";
    public Device Device => device;
    public int SampleRate => 24000;
    public IReadOnlyList<int> CodebookSizes => tables.Sizes;
    public int SamplesPerFrame => 1920;
    public int LeftContextFrames => 25;
    public int RightContextFrames => 0;                                       // it reads only the past: it speaks as codes come
    public AudioData Decode(ReadOnlySpan<int> codes, CancellationToken cancellationToken = default)
    {
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        var x = first.Forward(tables.Decode(codes, batch: 1).Pad(2, 2, 0));   // [1, features, frames]
        return new AudioData(last.Forward(up.Forward(snake.Forward(x)).Pad(2, 6, 0)).Tanh().ToArray(), 1, SampleRate);
    }
    public void Dispose() { /* its layers */ }
}

SoundCodeDecoders.Register(new MyCodeFamily());                               // an ISoundCodeFamily whose Read builds it from a checkpoint
var sound = SoundCodeDecoders.Decode(decoder, codes, pieceSeconds: 4);
var stream = new SoundCodeStream(decoder, pieceFrames: 25, firstPieceFrames: 5);   // stream.Append(frame) gives sound when it is ready
```

**When each word was said.** `TranscriptionOptions.WordTimes` fills `TranscriptSegment.Words` from a recognizer that can
tell (`ISpeechRecognizer.GivesWordTimes`) and is refused by name by one that cannot: times are never made up. `WordTimes`
makes them for any tokenizer, from a CTC model's log-probabilities (`FromCtc`) or from the step a decoder wrote each
label at (`FromSteps`, a transducer's). `Subtitles.Render` cuts cues between words with `SubtitleOptions`:

```csharp
var timed = recognizer.Transcribe(audio, new() { WordTimes = true });
File.WriteAllText("talk.srt", Subtitles.Render(timed, vtt: false, new SubtitleOptions { MaxWords = 6, MaxSeconds = 3 }));
```
