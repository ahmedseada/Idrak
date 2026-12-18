// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Testing;
using Idrak.Audio;
using Idrak.Audio.Abstractions;

// Plan 21, phase S1: AudioData and the sound codecs. The files come from tools/audio/make_tiny_audio.py (wav/).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] AudioCodecGroup =
    [
        ("audio codecs: every WAV of the fixture (PCM 8 to 32 bits, float 32 and 64, stereo, extensible, a LIST chunk before the data, 8 and 44.1 kHz) decodes to its reference samples, its header is read from the first bytes, a data chunk larger than the file is cut to it, and damaged files are refused", AudioWavDecodes),
        ("audio codecs: the WAV encoder round-trips every bit depth and float within the depth's step, writes a 16-bit file's samples through unchanged, and extensible past two channels or 16 bits", AudioWavEncodes),
        ("audio codecs: ten minutes of 16-bit WAV decode into one block (no allocation per call beyond the samples), and the codec's contract suite passes on the fixture", AudioWavSuite),
        ("audio codecs: the library's own: a file goes to the codec its first bytes name, whatever its extension (the extension's codec asked first); CanDecode by extension; bytes of no format refused naming wav, flac and mp3; the encoder of an extension by AudioEncoders.For (another not registered), Save read back; the captures and playbacks by name, case ignored (another not registered), ForThisMachine the first that runs or each one's reason", AudioLibraryChoices),
        ("audio data: the vectorised 16-bit conversion equals the scalar one for mono and stereo, the 16-bit view ends on the first float read, ToMono is the channels' mean, Pad fills with silence and Slice cuts every channel", AudioDataConversions),
    ];

    internal static string AudioData(string relative) => TestData(Path.Combine("audio", relative));

    internal static void AudioLibraryChoices(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // host only: once
        }

        // Codecs: in the library's order, each by its first bytes; a file named for another format still reads as its own.
        Check(AudioCodecs.Library.Select(c => c.Name).SequenceEqual(["wav", "flac", "mp3"]), $"the codecs: {string.Join(", ", AudioCodecs.Library.Select(c => c.Name))}");
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-audio-choices-{Environment.ProcessId}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            foreach (var (file, format) in new[] { ("wav/pcm16.wav", "wav"), ("flac/fixed16.flac", "flac"), ("mp3/lame-11k.mp3", "mp3") })
            {
                byte[] bytes = File.ReadAllBytes(AudioData(file));
                var own = AudioCodecs.Library.Single(c => c.Name == format).Decode(bytes);
                string renamed = Path.Combine(folder, format == "mp3" ? "sound.wav" : "sound.mp3");
                File.WriteAllBytes(renamed, bytes);
                foreach (string path in new[] { AudioData(file), renamed })
                {
                    var read = AudioCodecs.Decode(path);
                    Check(read.SampleRate == own.SampleRate && read.Channels == own.Channels && read.Samples.AsSpan().SequenceEqual(own.Samples)
                          && AudioCodecs.ReadInfo(path) is { } info && info.Format == format, $"{path}: read as {format}");
                }

                Check(AudioCodecs.ReadInfo(bytes.AsSpan()) is { } inMemory && inMemory.Format == format && AudioCodecs.Decode(bytes.AsSpan()).Length == own.Length, $"{file} in memory");
            }

            Check(AudioCodecs.CanDecode("a.WAV") && AudioCodecs.CanDecode("b.flac") && AudioCodecs.CanDecode("c.mp2") && !AudioCodecs.CanDecode("d.ogg") && !AudioCodecs.CanDecode("e"),
                "CanDecode by the extension");
            string junk = Path.Combine(folder, "junk.wav");
            File.WriteAllBytes(junk, [.. Enumerable.Range(0, 4096).Select(i => (byte)(i * 7 + 3))]);
            Check(AudioCodecs.ReadInfo(junk) is null, "bytes of no format: no header");
            try
            {
                AudioCodecs.Decode(junk);
                Check(false, "bytes of no format decoded");
            }
            catch (InvalidDataException e)
            {
                Check(e.Message.Contains("wav, flac, mp3", StringComparison.Ordinal), $"bytes of no format: {e.Message}");
            }

            // Encoders by the extension, case ignored; Save writes a file the codecs read back.
            Check(AudioEncoders.For("out.WAV") is WavEncoder && AudioEncoders.For("out.mp3") is Mp3Encoder
                  && AudioEncoders.Library.Select(e => e.Extension).SequenceEqual([".wav", ".mp3"]), "the encoder of an extension");
            try
            {
                AudioEncoders.For("out.ogg");
                Check(false, "an .ogg encoder found");
            }
            catch (NotSupportedException e)
            {
                Check(e.Message.Contains("not registered", StringComparison.Ordinal), $".ogg: {e.Message}");
            }

            var tone = new AudioData([.. Enumerable.Range(0, 1600).Select(i => MathF.Sin(i * 0.05f) * 0.5f)], 1, 16000);
            string saved = Path.Combine(folder, "sub", "tone.wav");
            AudioEncoders.Save(saved, tone);
            var back = AudioCodecs.Decode(saved);
            Check(back.Length == tone.Length && back.SampleRate == 16000 && back.Samples.Zip(tone.Samples).All(p => MathF.Abs(p.First - p.Second) <= 1f / 32768f + 1e-6f),
                "Save to .wav (its folder made), read back within 16 bits");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        // Captures and playbacks: the library's three by name, case ignored; ForThisMachine the first that runs.
        Check(AudioCaptures.Library.Select(c => c.Name).SequenceEqual([AudioCaptures.Winmm, AudioCaptures.Alsa, AudioCaptures.Aaudio])
              && AudioCaptures.Of("ALSA") is AlsaCapture && AudioCaptures.Of("winmm") is WinmmCapture && AudioCaptures.Of("AAudio") is AAudioCapture, "the captures by name");
        Check(AudioPlaybacks.Library.Select(c => c.Name).SequenceEqual([AudioPlaybacks.Winmm, AudioPlaybacks.Alsa, AudioPlaybacks.Aaudio])
              && AudioPlaybacks.Of("Alsa") is AlsaPlayback && AudioPlaybacks.Of("WINMM") is WinmmPlayback && AudioPlaybacks.Of("aaudio") is AAudioPlayback, "the playbacks by name");
        foreach (Action refused in new Action[] { () => AudioCaptures.Of("pulse"), () => AudioPlaybacks.Of("pulse") })
        {
            try
            {
                refused();
                Check(false, "pulse found");
            }
            catch (ArgumentException e)
            {
                Check(e.Message.Contains("not registered", StringComparison.Ordinal) && e.Message.Contains("winmm, alsa, aaudio", StringComparison.Ordinal), $"pulse: {e.Message}");
            }
        }

        string Runs(Func<string> first, IEnumerable<string> names)
        {
            try
            {
                return first();
            }
            catch (NotSupportedException e)
            {
                Check(names.All(n => e.Message.Contains(n + ":", StringComparison.Ordinal)), $"each one's reason: {e.Message}");
                return "none";
            }
        }

        string capture = Runs(() => AudioCaptures.ForThisMachine().Name, AudioCaptures.Library.Select(c => c.Name));
        string playback = Runs(() => AudioPlaybacks.ForThisMachine().Name, AudioPlaybacks.Library.Select(c => c.Name));
        Check(capture == "none" ? AudioCaptures.Library.All(c => !c.IsAvailable(out _)) : AudioCaptures.Library.First(c => c.IsAvailable(out _)).Name == capture,
            $"ForThisMachine's capture: {capture}");
        Check(playback == "none" ? AudioPlaybacks.Library.All(c => !c.IsAvailable(out _)) : AudioPlaybacks.Library.First(c => c.IsAvailable(out _)).Name == playback,
            $"ForThisMachine's playback: {playback}");
    }

    internal static (string Name, JsonObject Entry)[] WavFixtureFiles()
    {
        var files = JsonNode.Parse(File.ReadAllText(AudioData("wav/files.json")))!.AsObject();
        return [.. files.Select(p => (p.Key, p.Value!.AsObject()))];
    }

    internal static void AudioWavDecodes(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // host only: once
        }

        var wav = new WavCodec();
        foreach (var (name, entry) in WavFixtureFiles())
        {
            string path = AudioData($"wav/{name}.wav");
            int rate = (int)entry["rate"]!, channels = (int)entry["channels"]!, samples = (int)entry["samples"]!;
            var info = wav.ReadInfo(File.ReadAllBytes(path));
            long claimed = name == "oversized16" ? 2L * samples : samples;        // its header claims twice what the file holds
            Check(info is { } i && i.SampleRate == rate && i.Channels == channels && i.Samples == claimed && i.Format == "wav",
                $"{name}: the header from the first bytes says {info}, the fixture {channels} x {claimed} at {rate} Hz");
            var audio = wav.Decode(File.ReadAllBytes(path));
            Check(audio.SampleRate == rate && audio.Channels == channels && audio.Length == samples, $"{name}: decoded {audio.Channels} x {audio.Length} at {audio.SampleRate} Hz");
            var expected = ReadNpyFloat32(AudioData($"wav/{name}.npy"));
            bool isFloat = name.StartsWith("float", StringComparison.Ordinal);
            if (isFloat)
            {
                AssertClose(expected, audio.Samples, 1e-6f, $"{name}: the samples");
            }
            else
            {
                Check(expected.AsSpan().SequenceEqual(audio.Samples), $"{name}: PCM samples decode exactly (first difference at {expected.AsSpan().CommonPrefixLength(audio.Samples)})");
            }
        }

        var oversized = wav.ReadInfo(File.ReadAllBytes(AudioData("wav/oversized16.wav")));
        Check(oversized is { Samples: 48000 } && wav.Decode(File.ReadAllBytes(AudioData("wav/oversized16.wav"))).Length == 24000,
            $"a data chunk claiming twice the file: the header says so ({oversized}), the decoder reads what is there");

        foreach (var (file, text) in new[] { ("bad-truncated.wav", "fmt"), ("bad-no-fmt.wav", "fmt") })
        {
            string path = AudioData("wav/" + file);
            try
            {
                wav.Decode(File.ReadAllBytes(path));
                Check(false, $"{file} was decoded");
            }
            catch (InvalidDataException e)
            {
                Check(e.Message.Contains(text, StringComparison.Ordinal), $"{file}: {e.Message}");
            }
        }

        Check(wav.ReadInfo("RIFF"u8) is null, "a file shorter than a header is not a wav");
    }

    internal static void AudioWavEncodes(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(21);
        const int Length = 1001;
        var planar = new float[2 * Length];
        for (int i = 0; i < planar.Length; i++)
        {
            planar[i] = (float)(random.NextDouble() * 2 - 1);
        }

        planar[0] = 1f;
        planar[1] = -1f;
        var audio = new AudioData(planar, 2, 22050);
        var encoder = new WavEncoder();
        var wav = new WavCodec();
        foreach (var (bits, isFloat) in new[] { (8, false), (16, false), (24, false), (32, false), (32, true) })
        {
            var bytes = encoder.Encode(audio, new AudioEncodeOptions { BitsPerSample = bits, Float = isFloat });
            var back = wav.Decode(bytes);
            Check(back.SampleRate == 22050 && back.Channels == 2 && back.Length == Length, $"{bits}-bit{(isFloat ? " float" : "")}: {back.Channels} x {back.Length} at {back.SampleRate} Hz");
            float step = isFloat ? 0f : 1f / (1L << (bits - 1));
            float worst = 0f;
            for (int i = 0; i < planar.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(planar[i] - back.Samples[i]));
            }

            Check(worst <= step, $"{bits}-bit{(isFloat ? " float" : "")}: the round trip is within the step {step} (worst {worst})");
            ushort tag = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(20));
            Check(tag == (bits > 16 ? 0xFFFE : isFloat ? 3 : 1), $"{bits}-bit{(isFloat ? " float" : "")}: format tag {tag:X}");
        }

        var three = new AudioData(new float[3 * 10], 3, 8000);
        Check(BinaryPrimitives.ReadUInt16LittleEndian(encoder.Encode(three).AsSpan(20)) == 0xFFFE, "three channels are written extensible");

        // A 16-bit file's samples go through the encoder as they are: the data chunk of the copy is the original's.
        string source = AudioData("wav/stereo16.wav");
        var held = wav.Decode(File.ReadAllBytes(source));
        Check(held.TryGetSamples16(out var raw, out bool bigEndian) && !bigEndian && raw.Length == 2 * 2 * held.Length, "a 16-bit file is held as its 16-bit samples");
        var copy = encoder.Encode(held);
        var original = File.ReadAllBytes(source);
        Check(copy.AsSpan(copy.Length - raw.Length).SequenceEqual(original.AsSpan(original.Length - raw.Length)), "the copy's data chunk is the original's bytes");
        Check(wav.Decode(copy).Samples.AsSpan().SequenceEqual(held.Samples), "and decodes to the same samples");
        Throws<ArgumentException>(() => encoder.Encode(audio, new AudioEncodeOptions { BitsPerSample = 12 }), "12 bits are refused");
    }

    internal static void AudioWavSuite(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        // Ten minutes of 16-bit mono: decoded as one block of its bytes.
        const int Rate = 16000, Minutes = 10;
        int frames = Rate * 60 * Minutes;
        var codec = new WavCodec();
        var pcm = new byte[frames * 2];
        var random = new Random(3);
        random.NextBytes(pcm);
        byte[] file = new WavEncoder().Encode(new AudioData(pcm, 1, Rate));
        codec.Decode(file);                                                      // warm
        long before = GC.GetTotalAllocatedBytes(precise: true);
        var audio = codec.Decode(file);
        long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
        Check(audio.Length == frames && audio.TryGetSamples16(out var held, out _) && held.Span.SequenceEqual(pcm), "the long file decodes to its bytes");
        Check(allocated < pcm.Length + (1 << 16), $"decoding allocated {allocated:N0} bytes for {pcm.Length:N0} bytes of samples");
        Console.WriteLine($"    ten minutes of 16-bit mono: {allocated:N0} bytes allocated for {pcm.Length:N0} bytes of samples");

        var samples = new List<AudioSample>();
        foreach (var (name, entry) in WavFixtureFiles())
        {
            var expected = new DecodedAudio((int)entry["rate"]!, (int)entry["channels"]!, ReadNpyFloat32(AudioData($"wav/{name}.npy")));
            samples.Add(new AudioSample(AudioData($"wav/{name}.wav"), expected, name.StartsWith("float", StringComparison.Ordinal) ? 1e-6f : 0f));
        }

        samples.Add(new AudioSample(AudioData("wav/bad-truncated.wav"), Error: "fmt"));
        samples.Add(new AudioSample(AudioData("wav/bad-no-fmt.wav"), Error: "fmt"));
        var under = new AudioCodecUnderTest(
            bytes => codec.ReadInfo(bytes.Span) is { } info ? new AudioHeader(info.SampleRate, info.Channels, info.Samples) : null,
            bytes => { var a = codec.Decode(bytes.Span); return new DecodedAudio(a.SampleRate, a.Channels, a.Samples); });
        var report = Conformance.CheckAudioCodec(under, samples);
        Check(report.Passed, $"the audio codec suite on wav: {report}");
    }

    internal static void AudioDataConversions(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(9);
        foreach (int channels in new[] { 1, 2 })
        {
            const int Length = 2039;                                           // not a multiple of any vector width
            var pcm = new byte[Length * channels * 2];
            random.NextBytes(pcm);
            var expected = new float[channels * Length];
            for (int c = 0; c < channels; c++)
            {
                for (int i = 0; i < Length; i++)
                {
                    expected[c * Length + i] = BinaryPrimitives.ReadInt16LittleEndian(pcm.AsSpan((i * channels + c) * 2)) / 32768f;
                }
            }

            var audio = new AudioData(pcm, channels, 16000);
            Check(audio.TryGetSamples16(out _, out _) && audio.Length == Length && audio.Duration.TotalSeconds > 0.12, $"{channels} channel(s): held as 16-bit before the floats are read");
            Check(audio.Samples.AsSpan().SequenceEqual(expected), $"{channels} channel(s): the vectorised conversion equals the scalar one");
            Check(!audio.TryGetSamples16(out _, out _), $"{channels} channel(s): the 16-bit view ends on the first float read");

            var mono = new float[Length];
            audio.ToMono(mono);
            for (int i = 0; i < Length; i++)
            {
                float mean = 0f;
                for (int c = 0; c < channels; c++)
                {
                    mean += expected[c * Length + i];
                }

                mean *= 1f / channels;
                if (mean != mono[i])
                {
                    Check(false, $"{channels} channel(s): ToMono at {i}: {mono[i]}, expected {mean}");
                    break;
                }
            }

            var padded = new float[Length + 100];
            audio.Pad(channels - 1, padded);
            Check(padded.AsSpan(0, Length).SequenceEqual(audio.Channel(channels - 1)) && padded.AsSpan(Length).IndexOfAnyExcept(0f) < 0, $"{channels} channel(s): Pad copies the channel and fills with silence");
            var cut = audio.Slice(100, 50);
            Check(cut.Channels == channels && cut.Length == 50 && cut.Channel(0).SequenceEqual(audio.Channel(0).Slice(100, 50)) && cut.Channel(channels - 1).SequenceEqual(audio.Channel(channels - 1).Slice(100, 50)),
                $"{channels} channel(s): Slice cuts every channel");
        }

        var big = new AudioData([0x12, 0x34, 0x56, 0x78], 1, 8000, bigEndian: true);
        Check(big.Samples.SequenceEqual([0x1234 / 32768f, 0x5678 / 32768f]), "big-endian 16-bit samples read in their order");
        Throws<ArgumentException>(() => new AudioData(new byte[3], 1, 8000), "odd bytes are not 16-bit frames");
        Throws<ArgumentException>(() => new AudioData(new float[5], 2, 8000), "five samples are not stereo frames");
    }
}
