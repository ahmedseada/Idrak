// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Abstractions;
using Idrak.Text.Plugins.Gemma;
using Idrak.Text.Plugins.Llama;
using Idrak.Text.Plugins.Mistral;
using Idrak.Text.Plugins.Qwen;

// Plan 19: language models made from scratch (phase A1: a model from a spec, saved as a folder; A3: the pretraining loop).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PretrainGroup =
    [
        ("pretrain: a loaded checkpoint's weights kept as stored (float32 rows on the CPU, float16 on every device) get float32 masters where a stage trains them: every projection's weight changes, the masters are parameters and the checkpoint reloads; a stage that trains the embeddings alone (the head tied to them) leaves the decoder's layers as stored, written as their checkpoint holds them, the gradient passing through them", PretrainStoredMasters),
        ("pretrain: every Llama-style family writes a spec as config.json and reads the same spec back; a spec a family cannot say, and a family that reads checkpoints only, are refused", PretrainConfigRoundTrip),
    ];

    internal sealed class StepCounter : ITelemetryHook
    {
        public int Batches;
        public int Started;

        public TelemetryLevel Levels => TelemetryLevel.Training | TelemetryLevel.Batches;

        public void OnTrainingStarted(in TrainingStarted e) => Started++;

        public void OnBatchCompleted(in BatchCompleted e) => Batches++;
    }

    internal static string TinyLlama => PretrainData("tiny-llama");

    // The tiny Llama's files: its tokenizer and special tokens (what a created model is given).
    internal static ModelFiles TinyFiles() => new()
    {
        Tokenizer = BpeTokenizer.Load(PretrainData("tokenizer")),
        BosToken = "<s>",
        PadToken = "<pad>",
        StopTokens = ["</s>"],
    };

    internal static DecoderSpec TinyLlamaSpec()
    {
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(TinyLlama, "config.json")))!.AsObject();
        return LlamaArchitectures.Llama().Spec(config, []);
    }

    // A safetensors file's tensors: name → (shape, values).
    // A copy of a safetensors model folder whose matrices are float16 (its vectors float32), written as safetensors lays a file out.
    internal static string Float16Copy(string folder)
    {
        string copy = TempFolder("float16-copy");
        foreach (string file in Directory.GetFiles(folder).Where(f => !f.EndsWith(".safetensors", StringComparison.Ordinal)))
        {
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        }

        var tensors = ReadTensors(Path.Combine(folder, "model.safetensors")).OrderBy(t => t.Key, StringComparer.Ordinal).ToList();
        var header = new JsonObject();
        var data = new List<byte[]>();
        long offset = 0;
        foreach (var (name, (shape, values)) in tensors)
        {
            var type = shape.Length == 2 ? Idrak.Abstraction.Types.F16.Type : Idrak.Abstraction.Types.F32.Type;
            var bytes = new byte[type.ByteCount(values.Length)];
            type.Write(values, bytes);
            header[name] = new JsonObject
            {
                ["dtype"] = shape.Length == 2 ? "F16" : "F32", ["shape"] = new JsonArray([.. shape.Select(d => (JsonNode)d)]),
                ["data_offsets"] = new JsonArray(offset, offset + bytes.Length),
            };
            data.Add(bytes);
            offset += bytes.Length;
        }

        var text = System.Text.Encoding.UTF8.GetBytes(header.ToJsonString());
        int padded = (text.Length + 7) / 8 * 8;
        using var stream = File.Create(Path.Combine(copy, "model.safetensors"));
        stream.Write(BitConverter.GetBytes((ulong)padded));
        stream.Write(text);
        stream.Write(Enumerable.Repeat((byte)' ', padded - text.Length).ToArray());
        foreach (var bytes in data)
        {
            stream.Write(bytes);
        }

        return copy;
    }

    internal static void PretrainStoredMasters(Device device)
    {
        string half = Float16Copy(TinyLlama);
        string folder = TempFolder("pretrain-stored-masters");
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            foreach (var (name, source) in new[] { ("float32", TinyLlama), ("float16", half) })
            {
                var original = ReadTensors(Path.Combine(source, "model.safetensors"));
                var options = DpPretraining(PretrainData("tokens.bin"), 2, null, null);
                string run = Path.Combine(folder, name);
                using (var model = PretrainedModel.Load(source, new PretrainedOptions { Device = device, Families = families }))
                {
                    var linears = model.Network.Descendants().OfType<Linear>().Where(l => l.TiedTo is null).ToList();
                    int keptBefore = linears.Count(l => l.Stored is not null);
                    bool expected = name == "float16" || device.Backend.StoredFloat32;
                    Check(expected ? keptBefore == linears.Count : keptBefore == 0, $"{name} on {device}: {keptBefore} of {linears.Count} projections kept as stored before training");
                    var result = Pretrainer.Train(model, options, run);
                    Check(linears.All(l => l.Stored is null && l.Weight.RequiresGrad && model.Network.Parameters().Contains(l.Weight)),
                        $"{name}: every trained projection holds its float32 master, a parameter ({linears.Count(l => l.Stored is not null)} still stored)");
                    var saved = ReadTensors(Path.Combine(result.LastCheckpoint!, "model.safetensors"));
                    var projections = original.Keys.Where(k => k.EndsWith("_proj.weight", StringComparison.Ordinal)).ToList();
                    var unchanged = projections.Where(k => saved[k].Values.AsSpan().SequenceEqual(original[k].Values)).ToList();
                    Check(projections.Count > 0 && unchanged.Count == 0 && projections.All(k => saved[k].Shape.SequenceEqual(original[k].Shape)),
                        $"{name}: every projection's weight changed, in the checkpoint's layout ({unchanged.Count} of {projections.Count} unchanged: {string.Join(", ", unchanged.Take(3))})");
                    using var reloaded = PretrainedModel.Load(result.LastCheckpoint!, new PretrainedOptions { Device = device, Families = families });
                    Check(reloaded.Network.Descendants().OfType<Linear>().Count() == model.Network.Descendants().OfType<Linear>().Count(), $"{name}: the checkpoint reloads");
                }
            }

            // A stage that trains the embeddings alone (the head is tied to them): the decoder's projections stay as stored, and are written as their
            // checkpoint holds them (float16's values, read back exactly).
            var original16 = ReadTensors(Path.Combine(half, "model.safetensors"));
            var headOnly = DpPretraining(PretrainData("tokens.bin"), 1, null, null);
            headOnly = headOnly with { Stages = [headOnly.Stages[0] with { Trained = ["embeddings"] }] };
            using (var model = PretrainedModel.Load(half, new PretrainedOptions { Device = device, Families = families }))
            {
                var result = Pretrainer.Train(model, headOnly, Path.Combine(folder, "embeddings"));
                var decoder = model.Network.Descendants().OfType<DecoderBlock>().SelectMany(b => b.Descendants().OfType<Linear>()).ToList();
                Check(decoder.Count > 0 && decoder.All(l => l.Stored is { } kept && kept.Type.Name == Idrak.Abstraction.Types.F16.Type.Name), "the frozen decoder keeps its float16 projections as stored");
                var saved = ReadTensors(Path.Combine(result.LastCheckpoint!, "model.safetensors"));
                var differing = original16.Keys.Where(k => k.Contains(".layers.", StringComparison.Ordinal) && k.EndsWith("_proj.weight", StringComparison.Ordinal)
                    && !saved[k].Values.AsSpan().SequenceEqual(original16[k].Values)).ToList();
                Check(differing.Count == 0, $"the frozen projections are written as stored ({string.Join(", ", differing.Take(3))} differ)");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(half, recursive: true);
        }
    }

    internal static Dictionary<string, (int[] Shape, float[] Values)> ReadTensors(string path)
    {
        using var opened = SafeTensorsReader.Open(path);
        ITensorStore reader = opened;
        return reader.Names.ToDictionary(n => n, n => (reader.ShapeOf(n), reader.Read(n)), StringComparer.Ordinal);
    }

    internal static void PretrainConfigRoundTrip(Device device)
    {
        if (!FirstRun(nameof(PretrainConfigRoundTrip)))
        {
            return;
        }

        var llama = TinyLlamaSpec();
        var specs = new (string Architecture, IPretrainedArchitecture Family, DecoderSpec Spec)[]
        {
            ("LlamaForCausalLM", LlamaArchitectures.Llama(), llama),
            ("LlamaForCausalLM", LlamaArchitectures.Llama(), llama with { TieEmbeddings = false, QkvBias = true, OutputBias = true, Rope = new RopeSettings(500000f, 4) }),
            ("MistralForCausalLM", MistralArchitectures.Mistral(), llama with { SlidingWindow = 16 }),
            ("Qwen2ForCausalLM", QwenArchitectures.Qwen2(), llama with { QkvBias = true, SlidingWindow = 16, SlidingWindowLayers = [false, true] }),
            ("Qwen3ForCausalLM", QwenArchitectures.Qwen3(), llama with { QkNorm = true }),
            ("GemmaForCausalLM", GemmaArchitectures.Gemma(), llama with { NormOffset = 1f, EmbeddingScale = MathF.Sqrt(llama.Dim), TieEmbeddings = true, Activation = FeedForwardActivation.Gelu }),
        };
        foreach (var (name, family, spec) in specs)
        {
            Check(family is IConfigWritingArchitecture, $"{name} writes configurations");
            var config = ((IConfigWritingArchitecture)family).Config(spec);
            var back = family.Spec(config, []);
            Check(JsonNode.DeepEquals(back.ToJson(), spec.ToJson()), $"{name}: the spec reads back the same\n{spec.ToJson()}\n{back.ToJson()}");
        }

        foreach (var (family, spec, what) in new (IPretrainedArchitecture, DecoderSpec, string)[]
        {
            (LlamaArchitectures.Llama(), llama with { Norm = DecoderNorm.Layer }, "layer normalization"),
            (LlamaArchitectures.Llama(), llama with { QkNorm = true }, "q/k norms in Llama"),
            (LlamaArchitectures.Llama(), llama with { QkvBias = true, OutputBias = false }, "biases Llama's one key cannot say"),
            (QwenArchitectures.Qwen2(), llama, "Qwen2 without its q/k/v biases"),
        })
        {
            Throws<NotSupportedException>(() => ((IConfigWritingArchitecture)family).Config(spec), what);
        }

        Check(GemmaArchitectures.Gemma3() is not IConfigWritingArchitecture && MistralArchitectures.Mixtral() is not IConfigWritingArchitecture,
            "families read from checkpoints only write no configuration");
        var template = JsonNode.Parse(File.ReadAllText(Path.Combine(TinyLlama, "tokenizer_config.json")))!["chat_template"]!.GetValue<string>();
        Check(template == ModelFiles.ChatMLWithParts, "the created models' template is the reference's");
    }
}
