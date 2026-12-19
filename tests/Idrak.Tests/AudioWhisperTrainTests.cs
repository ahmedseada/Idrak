// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Audio.Plugins.Whisper;
using Idrak.Layers;
using Idrak.Models;

// Plan 29: fine-tuning Whisper. The plug-in's recognizer as an ISequenceSpeechModel on the fixture
// tests/Idrak.Tests/data/audio/tiny-whisper, its loss and gradients against transformers' (tools/audio/make_tiny_audio.py,
// section whisper-train), its labels, its saved folder, a short SpeechTrainer run and the command line.
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] AudioWhisperTrainGroup =
    [
        ("audio whisper train: a bfloat16 copy of tiny-whisper saves every tensor back as bfloat16 with its bytes, loaded kept as stored and loaded for training (its float32 masters rounded back, SavedTypes.AsStored; config.json's dtype bfloat16), and loads back to the same encoder output; AsHeld writes the masters as float32", WhisperSavedTypes),
        ("audio whisper train: the seq2seq loss of a two-utterance batch and every trained parameter's gradient under transformers' names within 1e-4 of transformers' (tiny-whisper; the labels the prompt after <|startoftranscript|> then the text's tokens, as transformers'; the encoder's fixed positions get none, as OpenAI's Whisper keeps them)", WhisperTrainReference),
        ("audio whisper train: Save writes every stored tensor under its name bit for bit (float32), config.json, generation_config.json with the language and task, the tokenizer and preprocessor; the folder loads back with its language and the same encoder output", WhisperTrainSave),
        ("audio whisper train: a short SpeechTrainer run on tone speech lowers the loss, a clip longer than the 30 s segment is left out with a note, the checkpoint loads as Whisper in its language and transcribes", WhisperTrainRun),
        ("audio whisper train: idrak pretrain on a Whisper folder refuses without --language naming it; with --language ar two steps write a checkpoint under transformers' names", WhisperTrainCli),
        ("audio whisper train: a bfloat16 copy of tiny-whisper loads kept as stored (every projection, table, norm and filter in bfloat16, none widened, the missing key bias as zeros), holds less device memory than the same values in float32, and transcribes as they do (encoder output and first-step logits within rounding, the same tokens); read for training (SpeechModelOptions.Trainable) it is float32 masters of the stored values that SpeechTrainer trains, and the kept copy is refused by the trainer naming the option", WhisperKeptAsStored),
    ];

    private static void WhisperSavedTypes(Device device)
    {
        foreach (bool trainable in new[] { false, true })
        {
            SavedRoundTrip(trainable ? "whisper read for training" : "whisper kept as stored", AudioData("tiny-whisper"), ["model.safetensors"],
                copy => (WhisperRecognizer)SpeechModels.Load(copy, new SpeechModelOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech, Device = device, Language = "ar", Trainable = trainable }),
                (model, folder, types) =>
                {
                    model.Save(folder, types);
                    var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
                    string expected = types == SavedTypes.AsStored || !trainable ? "bfloat16" : "float32";
                    Check((string?)config["dtype"] == expected, $"saved {types}: config.json's dtype {config["dtype"]}, {expected} expected");
                    if (types == SavedTypes.AsStored)
                    {
                        using var mel = FixtureMel(device);
                        using var before = model.Encode(mel);
                        using var loaded = (WhisperRecognizer)SpeechModels.Load(folder, new SpeechModelOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech, Device = device, Trainable = trainable });
                        using var after = loaded.Encode(mel);
                        AssertClose(before.ToArray(), after.ToArray(), 0f, $"the saved folder's encoder output ({(trainable ? "read for training" : "kept as stored")})");
                    }
                });
        }
    }

    private static WhisperRecognizer TrainableWhisper(Device device, string? language = "ar", string? task = null, string? folder = null)
    {
        return (WhisperRecognizer)SpeechModels.Load(folder ?? AudioData("tiny-whisper"),
            new SpeechModelOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech, Device = device, Language = language, Task = task });
    }

    private static void WhisperTrainReference(Device device)
    {
        var reference = JsonNode.Parse(File.ReadAllText(AudioData("tiny-whisper/reference/train.json")))!.AsObject();
        string[] texts = [.. reference["texts"]!.AsArray().Select(t => (string)t!)];
        int[][] labels = [.. reference["labels"]!.AsArray().Select(row => row!.AsArray().Select(v => (int)v!).ToArray())];
        using var model = TrainableWhisper(device);
        for (int i = 0; i < texts.Length; i++)
        {
            Check(model.Labels(texts[i]).SequenceEqual(labels[i]), $"the labels of '{texts[i]}': [{string.Join(", ", model.Labels(texts[i]))}], transformers' [{string.Join(", ", labels[i])}]");
        }

        // The fixture's log-mel [80, 3000] as the trainer lays utterances out ([frames, mels]), and the same reversed in time.
        var mel = ReadNpyFloat32(AudioData("features/log-mel.npy"));
        const int Frames = 3000, Mels = 80;
        var features = new float[2 * Frames * Mels];
        for (int t = 0; t < Frames; t++)
        {
            for (int m = 0; m < Mels; m++)
            {
                features[t * Mels + m] = mel[m * Frames + t];
                features[Frames * Mels + t * Mels + m] = mel[m * Frames + Frames - 1 - t];
            }
        }

        model.Network.Train();
        using var input = Tensor.From(features, [2, Frames, Mels], device);
        var loss = Seq2SeqObjective.Loss(model, input, [Frames, Frames], labels);
        float expected = (float)reference["loss"]!;
        Check(MathF.Abs(loss.Item() - expected) <= 1e-4f * Math.Max(1f, MathF.Abs(expected)), $"the loss {loss.Item()} on {device}, transformers' {expected}");
        loss.Backward();

        using var grads = SafeTensorsReader.Open(AudioData("tiny-whisper/reference/train-grads.safetensors"));
        var ours = model.Gradients().ToDictionary(g => g.Name);
        int compared = 0;
        // The encoder's sinusoidal positions stay fixed here, as in OpenAI's Whisper (a buffer) and transformers 4 (frozen);
        // transformers 5.19 records a gradient for them, the one tensor not compared.
        const string Positions = "model.encoder.embed_positions.weight";
        foreach (string name in grads.Tensors.Keys.Where(n => n != Positions))
        {
            Check(ours.TryGetValue(name, out var mine) && mine.Gradient is not null, $"transformers' gradient '{name}' has no counterpart with a gradient here");
            var theirs = grads.Read(name);
            AssertClose(theirs, mine.Gradient!, 1e-4f * Largest(theirs), $"the gradient of {name} on {device}");
            compared++;
        }

        var extra = ours.Values.Where(g => g.Gradient is not null && !grads.Contains(g.Name)).Select(g => g.Name).ToList();
        Check(extra.Count == 0, $"gradients transformers has none of: {string.Join(", ", extra)}");
        Check(ours[Positions].Gradient is null, "the encoder's fixed positions got a gradient");
        Console.WriteLine($"    loss {loss.Item():F5} (transformers' {expected:F5}); {compared} gradients compared");
    }

    private static void WhisperTrainSave(Device device)
    {
        string root = TempFolder("whisper-save");
        try
        {
            string saved = Path.Combine(root, "saved");
            float[] before;
            using (var model = TrainableWhisper(device, task: "transcribe"))
            {
                using var mel = FixtureMel(device);
                using var encoded = model.Encode(mel);
                before = encoded.ToArray();
                model.Save(saved);
            }

            foreach (string file in new[] { "config.json", "generation_config.json", "tokenizer.json", "preprocessor_config.json", "special_tokens.json", "model.safetensors" })
            {
                Check(File.Exists(Path.Combine(saved, file)), $"{file} was not written");
            }

            Check(!Directory.Exists(Path.Combine(saved, "reference")), "a subfolder of the checkpoint was copied");
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(saved, "config.json")))!.AsObject();
            var generation = JsonNode.Parse(File.ReadAllText(Path.Combine(saved, "generation_config.json")))!.AsObject();
            Check((string?)config["dtype"] == "float32" && (string?)generation["language"] == "ar" && (string?)generation["task"] == "transcribe"
                  && generation["lang_to_id"] is JsonObject, $"config dtype {config["dtype"]}; generation_config {generation.ToJsonString()}");

            using (var original = SafeTensorsReader.Open(AudioData("tiny-whisper/model.safetensors")))
            using (var written = SafeTensorsReader.Open(Path.Combine(saved, "model.safetensors")))
            {
                Check(original.Tensors.Keys.Order().SequenceEqual(written.Tensors.Keys.Order()),
                    $"names: missing {string.Join(", ", original.Tensors.Keys.Except(written.Tensors.Keys))}; extra {string.Join(", ", written.Tensors.Keys.Except(original.Tensors.Keys))}");
                foreach (string name in original.Tensors.Keys)
                {
                    Check(original.Tensors[name].Shape.SequenceEqual(written.Tensors[name].Shape) && original.Read(name).SequenceEqual(written.Read(name)), $"{name} changed in the round trip");
                }

                Console.WriteLine($"    {original.Tensors.Count} tensors written back bit for bit");
            }

            using var loaded = TrainableWhisper(device, language: null, folder: saved);
            Check(loaded.Language == "ar" && loaded.Task == "transcribe", $"the saved folder loads in {loaded.Language}, {loaded.Task}");
            using var mel2 = FixtureMel(device);
            using var again = loaded.Encode(mel2);
            AssertClose(before, again.ToArray(), 0f, "the encoder output of the saved folder");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static void WhisperTrainRun(Device device)
    {
        string root = TempFolder("whisper-run");
        try
        {
            var (transcripts, texts) = ToneSpeech(Path.Combine(root, "data"), 8, 51);
            AudioEncoders.Save(Path.Combine(root, "data", "long.wav"), new AudioData(new float[31 * 16000], 1, 16000));   // past the 30 s segment
            File.AppendAllText(transcripts, "{\"audio\": \"long.wav\", \"text\": \"aaa\"}\n");
            var train = new SpeechSource(SpeechSources.Transcripts, [transcripts]);
            var options = new SpeechTrainingOptions { Steps = 12, BatchSeconds = 4, LearningRate = 1e-3f, WarmupFraction = 0f, Seed = 3, FeatureCache = FeatureCaches.Memory };
            SpeechTrainingResult result;
            using (var model = TrainableWhisper(device))
            {
                result = SpeechTrainer.Train(model, train, null, options, Path.Combine(root, "run"));
            }

            float first = result.Losses.Take(3).Average(), last = result.Losses.TakeLast(3).Average();
            Console.WriteLine(FormattableString.Invariant($"    12 steps in {result.Elapsed.TotalSeconds:F1} s; loss {first:F3} over the first 3, {last:F3} over the last 3"));
            Check(last < first, FormattableString.Invariant($"the loss went from {first:F3} to {last:F3}"));
            Check(result.Dropped == 1 && result.Notes.Any(n => n.Contains("longer than the features' 30 s segment", StringComparison.Ordinal)),
                $"dropped {result.Dropped}; notes: {string.Join(" | ", result.Notes)}");
            using var trained = SpeechModels.Load(result.Checkpoint!, new SpeechModelOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech, Device = device });
            Check(trained is WhisperRecognizer { Language: "ar" }, $"the checkpoint loads as {trained.GetType().Name} in {(trained as WhisperRecognizer)?.Language}");
            var text = trained.Transcribe(AudioCodecs.Decode(Path.Combine(root, "data", "u000.wav")), new TranscriptionOptions { MaxTokens = 8 }).Text;
            Console.WriteLine($"    u000 '{texts[0]}' reads as '{text}'");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // A copy of tiny-whisper whose model.safetensors holds bfloat16 (`asValues`: the same bfloat16 values written as float32).
    private static string BFloat16Whisper(string root, string name, bool asValues)
    {
        string folder = Path.Combine(root, name);
        Directory.CreateDirectory(folder);
        foreach (string file in Directory.EnumerateFiles(AudioData("tiny-whisper")))
        {
            File.Copy(file, Path.Combine(folder, Path.GetFileName(file)));
        }

        RewriteSafetensors(Path.Combine(folder, "model.safetensors"), "BF16", Idrak.Abstraction.Types.BF16.Type, asValues ? (_, _) => true : null);
        return folder;
    }

    private static void WhisperKeptAsStored(Device device)
    {
        string root = TempFolder("whisper-bf16");
        try
        {
            string kept = BFloat16Whisper(root, "bf16", asValues: false), values = BFloat16Whisper(root, "values", asValues: true);
            var bf16 = Idrak.Abstraction.Types.BF16.Type;

            // Each load measured alone: the device bytes it holds once loaded and the peak while it loads.
            (WhisperRecognizer Model, long Held, long Peak) Load(string folder, bool training = false)
            {
                device.Backend.ResetPeakMemoryUsage();
                long before = device.Backend.GetMemoryUsage().InUse;
                var model = (WhisperRecognizer)SpeechModels.Load(folder, new SpeechModelOptions
                {
                    Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.Speech, Device = device, Language = "ar", Trainable = training,
                });
                var usage = device.Backend.GetMemoryUsage();
                return (model, usage.InUse - before, usage.Peak - before);
            }

            var audio = AudioCodecs.Decode(AudioData("wav/pcm16.wav"));
            var (prompt, greedy) = WhisperReference("greedy-ids");
            float[] encoderValues, logitsValues;
            int[] tokensValues;
            long heldValues, peakValues;
            {
                var (reference, held, peak) = Load(values);
                using var model = reference;
                (heldValues, peakValues) = (held, peak);
                using var mel = FixtureMel(device);
                using var encoded = model.Encode(mel);
                encoderValues = encoded.ToArray();
                logitsValues = model.Logits(encoded, prompt);
                tokensValues = [.. model.Transcribe(audio, new TranscriptionOptions { MaxTokens = greedy.Length }).Segments.SelectMany(s => s.Tokens)];
            }

            var (stored, heldKept, peakKept) = Load(kept);
            using (stored)
            {
                // Nothing widened: every linear layer's weight, and every tensor the layers hold, in bfloat16.
                var linears = stored.Network.Descendants().OfType<Linear>().ToList();
                var notKept = linears.Where(l => l.TiedTo is null && l.Stored?.Type.Name != bf16.Name).Select(l => l.ToString()).ToList();
                var widened = stored.Network.Parameters().Concat(stored.Network.Buffers()).Where(t => t.Type.Name != bf16.Name).Select(t => Tensor.FormatShape(t.Shape)).ToList();
                Check(linears.Count > 0 && notKept.Count == 0 && widened.Count == 0,
                    $"kept as stored: {linears.Count} linear layers, not bfloat16: {string.Join(", ", notKept)}; tensors not bfloat16: {string.Join(", ", widened)}");
                Console.WriteLine($"    device bytes held once loaded: {heldKept} kept as bfloat16, {heldValues} as float32 ({(double)heldKept / heldValues:P0}); peak while loading {peakKept} and {peakValues}");
                Check(heldKept < heldValues, $"the bfloat16 copy holds {heldKept} device bytes, the float32 one {heldValues}");

                using var mel = FixtureMel(device);
                using var encoded = stored.Encode(mel);
                AssertClose(encoderValues, encoded.ToArray(), 1e-4f * Largest(encoderValues), $"the encoder output kept as bfloat16 on {device} against the same values in float32");
                AssertClose(logitsValues, stored.Logits(encoded, prompt), 1e-4f * Largest(logitsValues), $"the first step's logits kept as bfloat16 on {device} against the same values in float32");
                int[] tokens = [.. stored.Transcribe(audio, new TranscriptionOptions { MaxTokens = greedy.Length }).Segments.SelectMany(s => s.Tokens)];
                Check(tokens.SequenceEqual(tokensValues), $"the transcription kept as bfloat16 [{string.Join(" ", tokens)}], in float32 [{string.Join(" ", tokensValues)}]");

                var (transcripts, _) = ToneSpeech(Path.Combine(root, "data"), 4, 71);
                var train = new SpeechSource(SpeechSources.Transcripts, [transcripts]);
                var options = new SpeechTrainingOptions { Steps = 2, BatchSeconds = 4, LearningRate = 1e-3f, WarmupFraction = 0f, Seed = 3, FeatureCache = FeatureCaches.Memory };
                ThrowsNaming<ArgumentException>(() => SpeechTrainer.Train(stored, train, null, options, Path.Combine(root, "refused")),
                    "the kept copy trained", "as its checkpoint stores them", "SpeechModelOptions.Trainable");

                // Read for training: float32 masters of the stored values (the float32 copy's output bit for bit), which train.
                var (trainable, _, _) = Load(kept, training: true);
                using (trainable)
                {
                    Check(!StoredWeights.HoldsStored(trainable.Network) && trainable.Network.Parameters().All(t => t.Type.Name == Idrak.Abstraction.Types.F32.Type.Name),
                        "read for training, a tensor is still kept as stored");
                    using var mel2 = FixtureMel(device);
                    using var again = trainable.Encode(mel2);
                    AssertClose(encoderValues, again.ToArray(), 0f, "the encoder output of the float32 masters against the float32 copy's");
                    var result = SpeechTrainer.Train(trainable, train, null, options, Path.Combine(root, "run"));
                    Check(result.Steps == 2 && result.Losses.All(float.IsFinite), $"the run from the bfloat16 copy: {result.Steps} steps, losses {string.Join(", ", result.Losses)}");
                }
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static void WhisperTrainCli(Device device)
    {
        string root = TempFolder("whisper-cli");
        try
        {
            var (transcripts, _) = ToneSpeech(Path.Combine(root, "data"), 4, 61);
            string model = AudioData("tiny-whisper"), d = device.ToString();
            var refused = TrainCli(["pretrain", model, "--data", transcripts, "-o", Path.Combine(root, "refused"), "-d", d, .. CliToneTrainingArgs(2)]);
            Check(refused.Code != 0 && refused.Err.Contains("--language", StringComparison.Ordinal), $"without --language: exit {refused.Code}\n{refused.Err}");

            string run = Path.Combine(root, "run");
            var result = TrainCliJson(["pretrain", model, "--data", transcripts, "--language", "ar", "-o", run, "-d", d, .. CliToneTrainingArgs(2)]);
            Check((int)result["steps"]! == 2 && result["checkpoint"] is not null, $"pretrain: {result}");
            string checkpoint = (string)result["checkpoint"]!;
            using var written = SafeTensorsReader.Open(Path.Combine(checkpoint, "model.safetensors"));
            Check(written.Contains("model.encoder.layers.0.self_attn.k_proj.weight") && !written.Contains("model.encoder.layers.0.self_attn.k_proj.bias")
                  && written.Contains("model.decoder.embed_tokens.weight"), $"the checkpoint's names: {string.Join(", ", written.Tensors.Keys.Take(8))}");
            var generation = JsonNode.Parse(File.ReadAllText(Path.Combine(checkpoint, "generation_config.json")))!.AsObject();
            Check((string?)generation["language"] == "ar", $"generation_config.json: {generation.ToJsonString()}");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
