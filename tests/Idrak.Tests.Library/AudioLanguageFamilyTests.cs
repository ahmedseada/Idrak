// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Testing;
using Idrak.Abstraction.Generation;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Audio.Plugins.IdrakAudio;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Abstractions;
using Idrak.Text.Generation;

// Plan 21, phase S6: the IdrakAudio plug-in's audio-language model, against tools/audio/make_tiny_audio.py --sections
// audio-language (audio-language/: a Llama decoder with the IdrakAudio encoder and projector in torch, three
// conversations with sounds, the features, ids and soft-token blocks, joint and align steps' losses, gradients and weights).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] AudioLanguageFamilyGroup =
    [
        ("audio language: the IdrakAudio plug-in reads audio-language/model (its audio part claimed, nothing unused): each sound's log-mel within 1e-4 of torch's, its soft tokens and the records' ids and blocks the fixture's; joint pretraining (every parameter) gives PyTorch's step-1 loss and gradients and its losses and weights after three steps", AudioLanguageJoint),
        ("audio language: align pretraining (audio-encoder and audio-projector; the decoder stays) gives PyTorch's losses, gradients and weights; the decoder's tensors are as they were", AudioLanguageAlign),
        ("audio language: the \"transcripts\" tuning format reads the fixture's train.jsonl as conversations of the sound and the prompt answered by the text (NeMo's keys too, the prompt a setting, an empty one the sound alone; a row without text refused naming it) and passes the kit's CheckTuningDataFormat; FineTuner trains the audio-language model's projector on them through FineTuningOptions.Parts", AudioLanguageTranscripts),
        ("audio language: distillation: an audio-language teacher scores a student's sequences (other soft-token counts per sound) as it scores its own encoding of the same records; pretraining with it, alpha 0 is the plain loss and alpha 0.5 another; a text teacher is refused naming the part", AudioLanguageDistill),
        ("audio language: PretrainedModel.Create with CreateOptions.Parts[\"audio\"] gives the fixture's tensor names and shapes and reads back with its part; align then joint stages stopped between them and resumed give the uninterrupted losses; the trained model answers about a sound through ChatGenerator with its part", AudioLanguageStages),
    ];

    internal static string AudioLanguageData(string relative) => AudioData(Path.Combine("audio-language", relative));

    internal static PretrainingOptions AudioLanguageStage(string name, IReadOnlyList<string> trained, int steps) => new()
    {
        Stages = [new PretrainingStage(name)
        {
            Trained = trained, Steps = steps, LearningRate = 0.05f, Schedule = "constant", WarmupFraction = 0,
            Sources = [new PretrainingSource(PretrainingSources.Records, [AudioLanguageData("records.jsonl")]) { PartKinds = [new AudioPartKind()], Format = "messages" }],
        }],
        MaxLength = 128, BatchTokens = 384, SequencesPerStep = 3, Optimizer = "sgd", Momentum = 0, WeightDecay = 0, MaxGradientNorm = 0,
        CudaGraphs = false, KeepCheckpoints = 0,
    };

    internal static void CheckAudioLanguageRun(Device device, string kind, IReadOnlyList<string> trained, string folder)
    {
        var expected = JsonNode.Parse(File.ReadAllText(AudioLanguageData("steps.json")))![kind]!["losses"]!.AsArray().Select(l => (float)l!).ToArray();
        var initial = ReadTensors(AudioLanguageData("model/model.safetensors"));
        using (var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
        {
            var one = Pretrainer.Train(model, AudioLanguageStage(kind, trained, 1), Path.Combine(folder, $"{kind}-one"));
            Check(MathF.Abs(one.Losses[0] - expected[0]) < 1e-4f, $"{kind}: step 1's loss {one.Losses[0]:F6}, PyTorch's {expected[0]:F6}");
            var after = ReadTensors(Path.Combine(one.LastCheckpoint!, "model.safetensors"));
            var grads = ReadTensors(AudioLanguageData($"{kind}/grads-step1.safetensors"));
            float largest = grads.Values.Max(g => g.Values.Max(MathF.Abs));
            foreach (var (name, (_, g)) in grads)
            {
                var moved = initial[name].Values.Zip(after[name].Values, (a, b) => (a - b) / 0.05f).ToArray();
                AssertClose(g, moved, 1e-4f * largest, $"{kind}: the gradient of {name}");
            }

            foreach (var name in initial.Keys.Where(n => !grads.ContainsKey(n)))
            {
                Check(after[name].Values.AsSpan().SequenceEqual(initial[name].Values), $"{kind}: {name} is frozen and stays");
            }
        }

        using (var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
        {
            var three = Pretrainer.Train(model, AudioLanguageStage(kind, trained, 3), Path.Combine(folder, $"{kind}-three"));
            AssertClose(expected, [.. three.Losses], 1e-4f, $"{kind}: three steps' losses");
            var after = ReadTensors(Path.Combine(three.LastCheckpoint!, "model.safetensors"));
            foreach (var (name, (_, w)) in ReadTensors(AudioLanguageData($"{kind}/weights-step3.safetensors")))
            {
                AssertClose(w, after[name].Values, 5e-5f, $"{kind}: {name} after three steps");
            }
        }
    }

    internal static void AudioLanguageJoint(Device device)
    {
        string folder = TempFolder("audio-language-joint");
        try
        {
            using (var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                Check(model.Parts.SequenceEqual([ChatParts.Audio]) && !model.Notes.Any(n => n.Contains("not used", StringComparison.Ordinal)),
                    $"the audio part is claimed: [{string.Join(", ", model.Parts)}]; {string.Join("; ", model.Notes)}");
                var tuning = JsonNode.Parse(File.ReadAllText(AudioLanguageData("tuning.json")))!.AsObject();
                using var source = model.OpenPart(ChatParts.Audio, device);
                var part = (IdrakAudioLanguagePart)((ChatAudioParts)source).Audio;
                foreach (var (path, tokens) in tuning["tokens_per_audio"]!.AsObject())
                {
                    string name = Path.GetFileNameWithoutExtension(path);
                    var audio = AudioCodecs.Decode(AudioLanguageData(path));
                    using var scope = new TensorScope();
                    var mel = part.Features.Extract(audio, device).ToArray();
                    AssertClose(ReadNpyFloat32(AudioLanguageData($"features-{name}.npy")), mel, 1e-4f, $"{name}'s log-mel against torch's");
                    Check(source.Blocks(ChatAudio.FromFile(AudioLanguageData(path))).Single().Tokens == (int)tokens!, $"{name}: {(int)tokens!} soft tokens");
                }

                var encoder = new ChatTranscriptEncoder(model.JinjaTemplate!, model.Tokenizer!) { Parts = [source] };
                using var records = new MessagesDataFormat().ReadPending(AudioLanguageData("records.jsonl"), new TuningDataOptions { PartKinds = [new AudioPartKind()] });
                var expected = tuning["records"]!.AsArray();
                for (int i = 0; i < expected.Count; i++)
                {
                    var sequence = encoder.Encode(records.Read(i), 128)!;
                    int[] ids = [.. expected[i]!["input_ids"]!.AsArray().Select(v => (int)v!)];
                    Check(sequence.Tokens.SequenceEqual(ids), $"record {i}: ids [{string.Join(" ", sequence.Tokens)}] against [{string.Join(" ", ids)}]");
                    var blocks = expected[i]!["blocks"]!.AsArray().Select(b => ((int)b![0]!, (int)b[1]!)).ToList();
                    Check(sequence.Parts.SelectMany(p => p.Blocks).SequenceEqual(blocks), $"record {i}: blocks [{string.Join(", ", sequence.Parts.SelectMany(p => p.Blocks))}]");
                }
            }

            CheckAudioLanguageRun(device, "joint", ["all"], folder);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void AudioLanguageAlign(Device device)
    {
        string folder = TempFolder("audio-language-align");
        try
        {
            CheckAudioLanguageRun(device, "align", [IdrakAudioLanguageFamily.EncoderPart, IdrakAudioLanguageFamily.ProjectorPart], folder);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void AudioLanguageTranscripts(Device device)
    {
        string folder = TempFolder("audio-language-transcripts");
        try
        {
            var format = new TranscriptsDataFormat();
            string fixture = AudioData("transcripts/train.jsonl");
            var rows = File.ReadAllLines(fixture).Where(l => l.Length > 0).Select(l => JsonNode.Parse(l)!.AsObject()).ToList();
            var read = format.Read(fixture, new TuningDataOptions { PartKinds = [new AudioPartKind()], Audios = AudioData("") }).ToList();
            Check(read.Count == rows.Count && read.Zip(rows).All(p => p.First.Messages is [{ Role: "user", Parts: [ChatAudio a, ChatText { Text: "Transcribe." }] }, { Role: "assistant" } answer]
                    && a.Data.Span.SequenceEqual(File.ReadAllBytes(AudioData((string)p.Second["audio"]!))) && answer.Content == (string)p.Second["text"]!),
                $"each row is the sound and the prompt answered by the text ({read.Count} of {rows.Count})");
            Check(format.Recognizes(rows[0]) && !format.Recognizes(new JsonObject { ["messages"] = new JsonArray() }), "it recognizes transcript rows only");

            string nemo = Path.Combine(folder, "nemo.jsonl");
            var row = new JsonObject { ["audio_filepath"] = AudioData("wav/pcm16.wav"), ["duration"] = 1.5, ["text"] = "the quick brown fox" };
            File.WriteAllLines(nemo, [row.ToJsonString()]);
            var bare = format.Read(nemo, new TuningDataOptions { PartKinds = [new AudioPartKind()], Prompt = "" }).Single();
            Check(bare.Messages[0].Parts is [ChatAudio] && bare.Messages[1].Content == "the quick brown fox", "NeMo's audio_filepath; an empty prompt gives the sound alone");
            string bad = Path.Combine(folder, "bad.jsonl");
            File.WriteAllLines(bad, [new JsonObject { ["audio"] = "wav/pcm16.wav" }.ToJsonString()]);
            ThrowsNaming<InvalidDataException>(() => format.Read(bad).ToList(), "a row without text", "bad.jsonl", "needs a sound");
            Conformance.CheckTuningDataFormat(path => format.Read(path, new TuningDataOptions { PartKinds = [new AudioPartKind()], Audios = AudioData("") }).Select(t => t.Messages), [new TuningDataSample(fixture)]).ThrowIfFailed();

            // Tuning the audio-language model's projector on transcripts.
            string english = Path.Combine(folder, "train.jsonl");
            File.WriteAllLines(english, [.. new[] { ("wav/pcm16.wav", "the quick brown fox"), ("wav/pcm8.wav", "hello there"), ("wav/list-chunk16.wav", "a short tone") }
                .Select(r => new JsonObject { ["audio"] = r.Item1, ["text"] = r.Item2 }.ToJsonString())]);
            using var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device });
            using var source = model.OpenPart(ChatParts.Audio, device);
            source.Train([IdrakAudioLanguageFamily.ProjectorPart]);
            var encoder = new ChatTranscriptEncoder(model.JinjaTemplate!, model.Tokenizer!) { Parts = [source] };
            var sequences = format.Read(english, new TuningDataOptions { PartKinds = [new AudioPartKind()], Audios = AudioData("") }).Select(t => encoder.Encode(t, 128)!).ToList();
            var before = source.Export([IdrakAudioLanguageFamily.ProjectorPart]).ToDictionary(t => t.Name, t => t.Values);
            float initial = FineTuner.Evaluate(model, sequences, 384, 512, parts: [source]);
            FineTuner.Train(model, sequences, null, new FineTuningOptions { Epochs = 3, BatchTokens = 384, MaxLength = 128, LearningRate = 1e-2f, Parts = [source] }, Path.Combine(folder, "tuned"));
            float after = FineTuner.Evaluate(model, sequences, 384, 512, parts: [source]);
            var moved = source.Export([IdrakAudioLanguageFamily.ProjectorPart]);
            Check(moved.Any(t => !t.Values.AsSpan().SequenceEqual(before[t.Name])) && after < initial, $"the projector trained on transcripts: loss {initial} then {after}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A student made from the fixture's spec with another projector stack (twice as many soft tokens per sound).
    internal static PretrainedModel AudioLanguageStudent(string folder, Device device, int stack)
    {
        var config = JsonNode.Parse(File.ReadAllText(AudioLanguageData("model/config.json")))!.AsObject();
        var spec = IdrakAudioLanguageFamily.TextDecoder().Spec(config, []);
        var template = JsonNode.Parse(File.ReadAllText(AudioLanguageData("model/tokenizer_config.json")))!["chat_template"]!.GetValue<string>();
        var description = new JsonObject
        {
            ["audio_config"] = config["audio_config"]!.DeepClone(), ["audio_projector"] = new JsonObject { ["stack"] = stack, ["type"] = "mlp" },
            ["audio_token"] = "<image>", ["begin_audio"] = "<start_of_image>", ["end_audio"] = "<end_of_image>",
        };
        return PretrainedModel.Create(folder, spec, IdrakAudioLanguageFamily.Architecture,
            new ModelFiles { Tokenizer = BpeTokenizer.Load(PretrainData("tokenizer")), ChatTemplate = template, BosToken = "<s>", PadToken = "<pad>", StopTokens = ["</s>"] },
            new CreateOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device, Seed = 9, Parts = new Dictionary<string, JsonObject> { [ChatParts.Audio] = description } });
    }

    internal static List<TrainingSequence> AudioLanguageSequences(PretrainedModel model, ISoftPartSource source)
    {
        var encoder = new ChatTranscriptEncoder(model.JinjaTemplate!, model.Tokenizer!) { Parts = [source] };
        using var records = new MessagesDataFormat().ReadPending(AudioLanguageData("records.jsonl"), new TuningDataOptions { PartKinds = [new AudioPartKind()] });
        return [.. Enumerable.Range(0, (int)records.Count).Select(i => encoder.Encode(records.Read(i), 128)!)];
    }

    internal static void AudioLanguageDistill(Device device)
    {
        string folder = TempFolder("audio-language-distill");
        try
        {
            using var teacherModel = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device });
            using var student = AudioLanguageStudent(Path.Combine(folder, "student"), device, stack: 2);
            using var studentSource = student.OpenPart(ChatParts.Audio, device);
            var studentSequences = AudioLanguageSequences(student, studentSource);
            Check(studentSequences.All(s => s.Parts.All(p => p.Blocks.All(b => b.Tokens == 19))), $"the student's sounds are 19 tokens: {string.Join(", ", studentSequences.SelectMany(s => s.Parts).SelectMany(p => p.Blocks))}");

            // The teacher's own reading of the same records: its sounds' 10 soft tokens, softmax of its logits at its trained positions.
            using var teacherSource = teacherModel.OpenPart(ChatParts.Audio, device);
            var own = AudioLanguageSequences(teacherModel, teacherSource);
            var expected = new List<float>();
            int vocabulary = teacherModel.Spec.Vocabulary;
            foreach (var sequence in own)
            {
                using var scope = new TensorScope();
                var features = teacherSource.Encode([.. sequence.Parts.Select(p => p.Part)]);
                var prompt = sequence.Parts.Select((p, k) => new PromptImage(p.Blocks[0].Position, features[k].Features)).ToList();
                var ids = Tensor.From(sequence.Tokens[..^1].Select(t => (float)t).ToArray(), [1, sequence.Tokens.Length - 1], device);
                var logits = teacherModel.Network.Forward(ids, prompt, teacherSource.Attention).ToArray();
                for (int t = 0; t + 1 < sequence.Tokens.Length; t++)
                {
                    if (sequence.Trained[t + 1])
                    {
                        var row = logits.AsSpan(t * vocabulary, vocabulary);
                        float max = float.MinValue, sum = 0;
                        foreach (float v in row) { max = Math.Max(max, v); }
                        foreach (float v in row) { sum += MathF.Exp(v - max); }
                        foreach (float v in row) { expected.Add(MathF.Exp(v - max) / sum); }
                    }
                }
            }

            using (var teacher = DistillationTeachers.FromModel(teacherModel, 0, 4096))
            {
                teacher.Check(student.Tokenizer!);
                using var distributions = teacher.Distributions(studentSequences);
                int trained = studentSequences.Sum(s => s.TrainedTokens);
                Check(trained * vocabulary == expected.Count, $"{trained} trained positions of the student, {expected.Count / vocabulary} of the teacher's own");
                using var probabilities = distributions.Probabilities(0, trained, 1f, vocabulary, device);
                AssertClose([.. expected], probabilities.ToArray(), 1e-5f, "the teacher's distributions on the student's sequences against its own reading");
            }

            // Pretraining with the teacher: alpha 0 is the plain loss, alpha 0.5 another.
            float plain, none, half;
            using (var model = PretrainedModel.Load(Path.Combine(folder, "student"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                plain = Pretrainer.Train(model, AudioLanguageStage("plain", ["all"], 1), Path.Combine(folder, "plain")).Losses[0];
            }

            using (var teacher = DistillationTeachers.FromModel(teacherModel, 0, 4096))
            using (var model = PretrainedModel.Load(Path.Combine(folder, "student"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                none = Pretrainer.Train(model, AudioLanguageStage("none", ["all"], 1) with { Teacher = teacher, DistillationAlpha = 0 }, Path.Combine(folder, "none")).Losses[0];
            }

            using (var teacher = DistillationTeachers.FromModel(teacherModel, 0, 4096))
            using (var model = PretrainedModel.Load(Path.Combine(folder, "student"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                half = Pretrainer.Train(model, AudioLanguageStage("half", ["all"], 1) with { Teacher = teacher, DistillationAlpha = 0.5f }, Path.Combine(folder, "half")).Losses[0];
            }

            Check(MathF.Abs(none - plain) <= 1e-5f * MathF.Max(1, plain) && float.IsFinite(half) && MathF.Abs(half - plain) > 1e-4f,
                $"alpha 0 gives the plain loss ({none} against {plain}); alpha 0.5 another ({half})");

            using (var text = PretrainedModel.Load(PretrainData("tiny-llama"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            using (var teacher = DistillationTeachers.FromModel(text, 0, 4096))
            {
                ThrowsNaming<NotSupportedException>(() => teacher.Distributions(studentSequences).Dispose(), "a text teacher", "'audio' parts", "the teacher reads none");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void AudioLanguageStages(Device device)
    {
        string folder = TempFolder("audio-language-stages");
        try
        {
            // A model made from a spec has the fixture's tensors (names and shapes) and reads back with its part.
            var config = JsonNode.Parse(File.ReadAllText(AudioLanguageData("model/config.json")))!.AsObject();
            var spec = IdrakAudioLanguageFamily.TextDecoder().Spec(config, []);
            var description = new JsonObject
            {
                ["audio_config"] = config["audio_config"]!.DeepClone(),
                ["audio_projector"] = new JsonObject { ["stack"] = 4, ["type"] = "mlp" },
                ["audio_token"] = "<image>", ["begin_audio"] = "<start_of_image>", ["end_audio"] = "<end_of_image>",
            };
            string made = Path.Combine(folder, "made");
            var template = JsonNode.Parse(File.ReadAllText(AudioLanguageData("model/tokenizer_config.json")))!["chat_template"]!.GetValue<string>();
            using (var model = PretrainedModel.Create(made, spec, IdrakAudioLanguageFamily.Architecture,
                new ModelFiles { Tokenizer = BpeTokenizer.Load(PretrainData("tokenizer")), ChatTemplate = template, BosToken = "<s>", PadToken = "<pad>", StopTokens = ["</s>"] },
                new CreateOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device, Seed = 4, Parts = new Dictionary<string, JsonObject> { [ChatParts.Audio] = description } }))
            {
                var expected = ReadTensors(AudioLanguageData("model/model.safetensors"));
                var created = ReadTensors(Path.Combine(made, "model.safetensors"));
                Check(created.Keys.Order(StringComparer.Ordinal).SequenceEqual(expected.Keys.Order(StringComparer.Ordinal)),
                    $"the family's tensor names: {string.Join(", ", created.Keys.Except(expected.Keys).Take(5))} | {string.Join(", ", expected.Keys.Except(created.Keys).Take(5))}");
                Check(created.All(t => t.Value.Shape.SequenceEqual(expected[t.Key].Shape)), "and shapes");
                Check(model.Parts.SequenceEqual([ChatParts.Audio]) && !model.Notes.Any(n => n.Contains("not used", StringComparison.Ordinal)), "the made model reads back with its audio part");
                var madeConfig = JsonNode.Parse(File.ReadAllText(Path.Combine(made, "config.json")))!.AsObject();
                foreach (string key in new[] { "audio_token_index", "boa_token_index", "eoa_token_index", "audio_attention" })
                {
                    Check(JsonNode.DeepEquals(madeConfig[key], config[key]), $"config.json's {key}: {madeConfig[key]} against {config[key]}");
                }
            }

            // Align then joint, stopped between them and resumed.
            var align = AudioLanguageStage("align", [IdrakAudioLanguageFamily.EncoderPart, IdrakAudioLanguageFamily.ProjectorPart], 2).Stages[0];
            var joint = AudioLanguageStage("joint", ["all"], 2).Stages[0];
            var options = AudioLanguageStage("x", ["all"], 1) with { Stages = [align, joint], SequencesPerStep = 3, Optimizer = "adamw", Seed = 3 };
            IReadOnlyList<float> whole;
            using (var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                whole = Pretrainer.Train(model, options, Path.Combine(folder, "whole")).Losses;
            }

            Check(whole.Count == 4 && whole.All(float.IsFinite), $"two stages of two steps: {string.Join(", ", whole)}");
            string run = Path.Combine(folder, "stopped");
            using (var model = PretrainedModel.Load(AudioLanguageData("model"), new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                using var stop = new CancellationTokenSource();
                Throws<OperationCanceledException>(() => Pretrainer.Train(model, options, run, null,
                    new SynchronousProgress<PretrainingProgress>(p => { if (p.Step == 2) { stop.Cancel(); } }), stop.Token), "stopped after the align stage");
            }

            var checkpoint = Pretrainer.ReadCheckpoint(Pretrainer.LatestCheckpoint(run)!);
            var aligned = ReadTensors(Path.Combine(checkpoint.Folder, "model.safetensors"));
            var initial = ReadTensors(AudioLanguageData("model/model.safetensors"));
            Check(!aligned["audio_tower.norm.weight"].Values.SequenceEqual(initial["audio_tower.norm.weight"].Values)
                  && aligned["language_model.model.norm.weight"].Values.SequenceEqual(initial["language_model.model.norm.weight"].Values),
                "the checkpoint holds the trained audio part and the untouched decoder");
            using (var model = PretrainedModel.Load(checkpoint.Folder, new PretrainedOptions { Families = Idrak.Audio.Plugins.BuiltInAudioFamilies.With(Idrak.Text.Plugins.BuiltInFamilies.All), ChatTemplateReader = Idrak.Text.JinjaChatTemplate.Reader, ModelParts = [Idrak.Audio.Plugins.BuiltInAudioFamilies.ModelPart], Device = device }))
            {
                var kinds = checkpoint.Options with                       // a checkpoint's options keep no part kinds: handed over again
                {
                    Stages = [.. checkpoint.Options.Stages.Select(st => st with { Sources = [.. st.Sources.Select(src => src with { PartKinds = [new AudioPartKind()] })] })],
                };
                var resumed = Pretrainer.Train(model, kinds, run, checkpoint with { Options = kinds });
                Check(resumed.Losses.SequenceEqual(whole), $"resumed [{string.Join(", ", resumed.Losses)}] against [{string.Join(", ", whole)}]");
                using var source = model.OpenPart(ChatParts.Audio, device);
                var chat = new ChatGenerator(model.CreateChat(KeyValueFormat.Float32, 128).Generator, model.ChatTemplate) { Parts = [source] };
                var answer = chat.Chat(new ChatRequest([new ChatMessage("user", [ChatAudio.FromFile(AudioLanguageData("wav/pcm16.wav")), new ChatText("Transcribe.")])],
                    Options: new GenerationOptions { Temperature = 0, NumPredict = 4 }));
                Check(answer.Done, "the trained model answers about a sound");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
