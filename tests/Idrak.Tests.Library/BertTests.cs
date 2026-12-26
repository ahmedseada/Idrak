// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Testing;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text.Plugins.Bert;
using Idrak.Text.Retrieval;

// Plan 26, phase P9: the post-norm encoder block (generic, in the library) and the BERT plug-in (Idrak.Text.Plugins.Bert)
// against transformers' outputs for a tiny random BERT (tools/bert/make_tiny_bert.py, tests/Idrak.Tests/data/plugins/bert).
//
// The tolerance against transformers is 1e-4, absolute up to 1 and relative above (AssertClose): both sides compute in
// float32, so they differ only by summation order (blocked products, the softmax, LayerNorm's mean and variance) and by
// the erf of exact GELU (the library's within 1.5e-7), carried through two layers and three LayerNorms whose epsilon
// (1e-12) divides by the spread itself. That is some hundred float32 steps at values near 1, while the mistakes the test
// is for are far larger: a LayerNorm epsilon of 1e-5 instead of 1e-12, tanh GELU instead of erf, a pre-norm block, a
// transposed projection or a missing bias each move the outputs by 1e-3 or more.
internal abstract partial class Tests
{

    // transformers and the library both compute in float32: they differ by summation order (see the remarks above).
    internal const float BertTolerance = 1e-4f;

    // The owner's real models: more layers and width, so more rounding (see BertReal).
    internal const float BertRealTolerance = 2e-3f;

    internal static readonly (string Name, Action<Device> Run)[] BertGroup =
    [
        ("placement: an encoder short of the device's room borrows it from the models there with ComputeResources.LendDeviceMemory on (the lenders asked cheapest first, only until the room is met, each loan said to the telemetry, the encoder on the device and the loan in its notes); off (the default), it goes to the CPU and nobody is asked", EncoderBorrowsRoom),
        ("placement: an encoder whose weights do not fit the device's room is built on the CPU, said in its notes, its hidden states the CPU's (HostWhenShort false: built on the device and failing as before); one on the device under a limit its whole batch does not fit encodes in halves, the vectors the unlimited encoding's within float rounding", EncoderPlacedWhereItFits),
        ("engine: post-norm block: TransformerEncoderLayer with NormPlacement.After equals its own sublayers composed as LayerNorm(x + Attention(x)), then LayerNorm(x + FeedForward(x)) (tanh GELU fused, and an exact GELU), in inference and with the gradient recorded (every parameter gets a gradient); cached steps equal the whole causal sequence; Before stays the default and the earlier overloads' bits; the layer description and the network builder carry \"norms\": \"after\" both ways; an undefined placement and unknown norms are refused naming the setting", PostNormBlock),
        ("plugins: bert: the tiny checkpoint read as BertForMaskedLM, BertModel and BertForSequenceClassification (each by its own name, through the families handed over) gives transformers' hidden states, pooled output, masked-LM logits and classification logits within 1e-4 for three single texts and a padded batch of pairs with token types, in inference and with the gradient recorded; the folder's WordPiece tokenizer gives transformers' ids and type ids", BertMatchesTransformers),
        ("bert real: (the owner's: make_tiny_bert.py --real first) google-bert/bert-base-uncased and aubmindlab/bert-base-arabertv02 from the cache give transformers' ids, hidden states and pooled output within 2e-3 and the masked-LM logits of each [MASK] at transformers' 32 best tokens, the best the same", BertReal),
    ];

    internal static readonly string[] BertCases = ["single0", "single1", "single2", "batch"];

    // A lender of a test's: holds `bytes` of the device in a tensor (or nothing), gives it back when asked.
    private sealed class HeldLender(Device device, string name, long bytes, double cost, bool holds) : Idrak.Abstraction.Devices.IDeviceMemoryLender
    {
        private Tensor? _held = holds ? Tensor.Zeros([(int)(bytes / sizeof(float))], device) : null;
        private bool _lent;

        public int Asked { get; private set; }

        public Device Device => device;

        public string Name => name;

        public long Lendable => _lent ? 0 : bytes;

        public double CostPerByte => cost;

        public (long Bytes, string Done) Lend(long asked, string forWhom)
        {
            Asked++;
            _lent = true;
            _held?.Dispose();
            _held = null;
            device.Backend.ReleaseCachedMemory();
            return (bytes, $"{name} gave back {bytes} bytes for {forWhom}");
        }

        public void Free()
        {
            _held?.Dispose();
            _held = null;
        }
    }

    internal static void EncoderBorrowsRoom(Device device)
    {
        var target = PlacementDevice(device);
        string folder = BertFolder();
        long? limit = ComputeResources.GpuMemoryLimit;
        bool lending = ComputeResources.LendDeviceMemory;
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        var cheap = new HeldLender(target, "the cheap lender", 1000, 1e-9, holds: false);
        var dear = new HeldLender(target, "the dear lender", 1000, 1e-3, holds: false);
        HeldLender? holder = null;
        try
        {
            // The lenders asked cheapest first, and only until the room asked is met; nothing asked with lending off.
            ComputeResources.LendDeviceMemory = false;
            using (Idrak.Abstraction.Devices.DeviceMemoryLenders.Register(dear))
            using (Idrak.Abstraction.Devices.DeviceMemoryLenders.Register(cheap))
            {
                long none = Idrak.Abstraction.Devices.DeviceMemoryLenders.MakeRoom(target, 500, "a test");
                ComputeResources.LendDeviceMemory = true;
                var seen = new Recoveries();
                long given;
                using (Idrak.Abstraction.Diagnostics.Telemetry.Subscribe(seen))
                {
                    given = Idrak.Abstraction.Devices.DeviceMemoryLenders.MakeRoom(target, 500, "a test");
                }

                Check(none == 0 && given == 1000 && cheap.Asked == 1 && dear.Asked == 0
                      && seen.Seen.Any(e => e.Policy == "lend" && e.Action.Contains("the cheap lender", StringComparison.Ordinal)),
                    $"off: nothing asked ({none}); on: the cheap lender alone ({given} bytes; asked {cheap.Asked}, {dear.Asked})");
            }

            // An encoder short of room: off, the CPU and nobody asked; on, a lender holding the room gives it back and the
            // encoder is built on the device.
            holder = new HeldLender(target, "the model on the device", 16L << 20, double.NaN, holds: true);
            using var registration = Idrak.Abstraction.Devices.DeviceMemoryLenders.Register(holder);
            target.Backend.ReleaseCachedMemory();
            ComputeResources.GpuMemoryLimit = target.Backend.GetMemoryUsage().InUse + 1024;
            ComputeResources.LendDeviceMemory = false;
            using (var off = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = target, Families = families }))
            {
                Check(off.Device == Device.Cpu && holder.Asked == 0, $"lending off: on {off.Device}, the lender asked {holder.Asked} times");
            }

            ComputeResources.LendDeviceMemory = true;
            using (var on = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = target, Families = families }))
            {
                Check(on.Device == target && holder.Asked == 1 && on.Notes.Any(n => n.Contains("the models on it lent", StringComparison.Ordinal)),
                    $"lending on: on {on.Device}, the lender asked {holder.Asked} times; {string.Join(" | ", on.Notes)}");
            }
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            ComputeResources.LendDeviceMemory = lending;
            holder?.Free();
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void EncoderPlacedWhereItFits(Device device)
    {
        var target = PlacementDevice(device);
        string folder = BertFolder();
        long? limit = ComputeResources.GpuMemoryLimit;
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        string[] texts = ["the quarterly report", "a letter about the delivery dates", "the network upgrade this weekend", "minutes of the meeting",
            "the newsletter's awards", "thank you for your letter", "the office opening", "revenue growth in services"];
        float[] Hidden(PretrainedEncoderModel model)
        {
            using var noGrad = Autograd.NoGrad();
            using var ids = Tensor.From([2f, 7f, 11f, 3f], [1, 4], model.Device);
            using var hidden = model.Hidden(ids);
            return hidden.ToArray();
        }

        try
        {
            float[] onCpu;
            float[][] unlimited;
            using (var cpu = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = Device.Cpu, Families = families }))
            {
                onCpu = Hidden(cpu);
            }

            using (var whole = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = target, Families = families }))
            {
                Check(whole.Device == target && !whole.Notes.Any(n => n.StartsWith("placement:", StringComparison.Ordinal)), $"with room, the encoder on {whole.Device}");
                unlimited = new TextEncoder(whole.Encoder, whole.Tokenizer!, 32, padId: 0).Encode(texts, 8);

                // Under a limit its weights fit but a batch of eight does not: halves, then single texts; the same vectors.
                target.Backend.ReleaseCachedMemory();
                ComputeResources.ResetPeakMemoryUsage(target);
                long weights = target.Backend.GetMemoryUsage().InUse;
                _ = new TextEncoder(whole.Encoder, whole.Tokenizer!, 32, padId: 0).Encode([texts[0]], 1);
                long one = Math.Max(1, target.Backend.GetMemoryUsage().Peak - weights);
                target.Backend.ReleaseCachedMemory();
                ComputeResources.GpuMemoryLimit = weights + one * 2;
                var halved = new TextEncoder(whole.Encoder, whole.Tokenizer!, 32, padId: 0).Encode(texts, 8);
                ComputeResources.GpuMemoryLimit = limit;
                Check(halved.Length == unlimited.Length, "every text encoded in halves");
                AssertClose([.. unlimited.SelectMany(v => v)], [.. halved.SelectMany(v => v)], 1e-5f,
                    $"encoded in halves under a limit {one} bytes a text past its weights: the unlimited vectors (other batches pad otherwise)");
            }

            // A device with no room: the encoder on the CPU, said, its hidden states the CPU's; asked to stay, it fails.
            ComputeResources.GpuMemoryLimit = 1024;
            using (var placed = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = target, Families = families }))
            {
                Check(placed.Device == Device.Cpu && placed.Notes.Any(n => n.StartsWith("placement: the encoder on the CPU", StringComparison.Ordinal))
                      && Hidden(placed).AsSpan().SequenceEqual(onCpu),
                    $"no room: on {placed.Device}; {string.Join(" | ", placed.Notes)}");
            }

            bool refused = false;
            try
            {
                using var stays = PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = target, Families = families, HostWhenShort = false });
            }
            catch (ResourceLimitExceededException)
            {
                refused = true;
            }

            Check(refused, "HostWhenShort false: the encoder built on the device, failing for want of room");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static string BertData(string relative) => TestData(Path.Combine("plugins", "bert", relative));

    // The encoder families a checkpoint's own name is matched against (Idrak.Text.Plugins').
    internal static PretrainedEncoderModel LoadBert(string folder, Device device, string? architecture = null) =>
        PretrainedEncoderModel.Load(folder, new PretrainedEncoderOptions { Device = device, Architecture = architecture, Families = Idrak.Text.Plugins.BuiltInFamilies.All });

    // The tiny model in a folder of its own, with the committed WordPiece tokenizer beside it; `edit` changes its config.json.
    internal static string BertFolder(Action<JsonObject>? edit = null)
    {
        string folder = TempFolder();
        File.Copy(BertData("tiny-bert/model.safetensors"), Path.Combine(folder, "model.safetensors"));
        var config = JsonNode.Parse(File.ReadAllText(BertData("tiny-bert/config.json")))!.AsObject();
        edit?.Invoke(config);
        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
        foreach (string name in new[] { "tokenizer.json", "tokenizer_config.json", "vocab.txt" })
        {
            File.Copy(TestData($"tokenizers/wordpiece-uncased/{name}"), Path.Combine(folder, name));
        }

        return folder;
    }

    internal static BertCase ReadBertCase(SafeTensorsReader references, string name)
    {
        int[] shape = references.Tensors[$"{name}.ids"].Shape;
        return new BertCase(name, references.Read($"{name}.ids"), references.Read($"{name}.types"),
            [.. references.Read($"{name}.lengths").Select(l => (int)l)], shape[1]);
    }

    // A case of reference.safetensors: its padded ids, type ids, lengths and shape.
    internal sealed record BertCase(string Name, float[] Ids, float[] Types, int[] Lengths, int Time);

    // The largest difference, after AssertClose checked every element.
    internal static float Compared(float[] expected, float[] actual, float tolerance, string what)
    {
        AssertClose(expected, actual, tolerance, what);
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]));
        }

        return worst;
    }

    // The outputs of the model for a case: states, the pooler head's, the masked-LM logits at the case's positions and the class logits.
    internal static (float[] Hidden, float[] Pooled, float[] Words, float[] Classes) BertOutputs(PretrainedEncoderModel model, BertCase c, float[] positions, Device device)
    {
        int n = c.Lengths.Length;
        Tensor Ids() => Tensor.From(c.Ids, [n, c.Time], device);
        Tensor Types() => Tensor.From(c.Types, [n, c.Time], device);
        float[] hidden = model.Hidden(Ids(), c.Lengths, Types()).ToArray();
        float[] pooled = model.Logits(EncoderHeads.Pooler, Ids(), c.Lengths, Types()).ToArray();
        float[] all = model.Logits(EncoderHeads.MaskedLanguageModel, Ids(), c.Lengths, Types()).ToArray();
        int vocabulary = model.Encoder.Vocabulary, per = positions.Length / n;
        var words = new float[positions.Length * vocabulary];
        for (int b = 0; b < n; b++)
        {
            for (int k = 0; k < per; k++)
            {
                int at = (int)positions[b * per + k];
                all.AsSpan((b * c.Time + at) * vocabulary, vocabulary).CopyTo(words.AsSpan((b * per + k) * vocabulary));
            }
        }

        float[] classes = model.Logits(EncoderHeads.SequenceClassification, Ids(), c.Lengths, Types()).ToArray();
        return (hidden, pooled, words, classes);
    }

    // ---------------------------------------------------------------- BERT against transformers

    internal static void BertMatchesTransformers(Device device)
    {
        string folder = BertFolder();
        try
        {
            using var references = SafeTensorsReader.Open(BertData("reference.safetensors"));
            var cases = JsonNode.Parse(File.ReadAllText(BertData("reference.json")))!["cases"]!.AsObject();
            using var model = LoadBert(folder, device);
            Check(model.Architecture == BertPlugin.BertForMaskedLM && model.Pooler == SequencePoolers.First
                && model.Heads.Keys.Order(StringComparer.Ordinal).SequenceEqual([EncoderHeads.MaskedLanguageModel, EncoderHeads.Pooler, EncoderHeads.SequenceClassification]),
                $"BertForMaskedLM with the pooler, the masked-LM head and the classifier the checkpoint holds ({model.Pooler}; {string.Join(", ", model.Heads.Keys)})");
            Check(model.Encoder is SequenceEncoder { Blocks.Count: 2, TypeVocabulary: 2, MaxPositions: 64, Width: 32, Vocabulary: 1862 } encoder
                && encoder.Blocks.All(b => b is TransformerEncoderLayer { Placement: NormPlacement.After }), $"two post-norm blocks: {model.Encoder}");
            var tokenizer = model.Tokenizer ?? throw new InvalidOperationException("the folder's tokenizer was not read");
            int width = model.Encoder.Width, vocabulary = model.Encoder.Vocabulary;
            float worstHidden = 0f, worstPooled = 0f, worstWords = 0f, worstClasses = 0f;
            foreach (string name in BertCases)
            {
                var c = ReadBertCase(references, name);
                int n = c.Lengths.Length;

                // The tokenizer gives transformers' ids and type ids (special tokens and pairs included).
                var record = cases[name]!.AsObject();
                for (int b = 0; b < n; b++)
                {
                    var encoding = record["pairs"] is JsonArray pairs
                        ? tokenizer.Encode((string)pairs[b]![0]!, (string)pairs[b]![1]!, new TokenizerEncodeOptions())
                        : tokenizer.Encode((string)record["text"]!, null, new TokenizerEncodeOptions());
                    int length = c.Lengths[b];
                    Check(encoding.Ids.SequenceEqual(c.Ids.AsSpan(b * c.Time, length).ToArray().Select(v => (int)v))
                        && encoding.TypeIds.SequenceEqual(c.Types.AsSpan(b * c.Time, length).ToArray().Select(v => (int)v)),
                        $"{name}[{b}]: the tokenizer's ids {string.Join(" ", encoding.Ids)} and types {string.Join(" ", encoding.TypeIds)}");
                }

                float[] positions = references.Read($"{name}.mlm_positions");
                float[] hidden = RealPositions(references.Read($"{name}.hidden"), c.Lengths, c.Time, width);
                (float[] Hidden, float[] Pooled, float[] Words, float[] Classes) inference;
                using (new TensorScope())
                using (Autograd.NoGrad())
                {
                    inference = BertOutputs(model, c, positions, device);
                }

                worstHidden = MathF.Max(worstHidden, Compared(hidden, RealPositions(inference.Hidden, c.Lengths, c.Time, width), BertTolerance, $"{name}: hidden states"));
                worstPooled = MathF.Max(worstPooled, Compared(references.Read($"{name}.pooled"), inference.Pooled, BertTolerance, $"{name}: pooled output"));
                worstWords = MathF.Max(worstWords, Compared(references.Read($"{name}.mlm"), inference.Words, BertTolerance, $"{name}: masked-LM logits"));
                worstClasses = MathF.Max(worstClasses, Compared(references.Read($"{name}.classes"), inference.Classes, BertTolerance, $"{name}: classification logits"));
                Check(inference.Words.Length == positions.Length * vocabulary, $"{name}: logits over the whole vocabulary");

                // With the gradient recorded (the blocks' unfused path).
                using (new TensorScope())
                {
                    var recorded = BertOutputs(model, c, positions, device);
                    worstHidden = MathF.Max(worstHidden, Compared(hidden, RealPositions(recorded.Hidden, c.Lengths, c.Time, width), BertTolerance, $"{name}: hidden states, gradient recorded"));
                    Compared(references.Read($"{name}.mlm"), recorded.Words, BertTolerance, $"{name}: masked-LM logits, gradient recorded");
                }
            }

            Console.WriteLine($"    largest difference from transformers: hidden {worstHidden:E1}, pooled {worstPooled:E1}, masked-LM {worstWords:E1}, classes {worstClasses:E1}");

            // The same checkpoint read as the other two architectures: the same states and heads.
            var batch = ReadBertCase(references, "batch");
            float[] batchPositions = references.Read("batch.mlm_positions");
            foreach (string architecture in new[] { BertPlugin.BertModel, BertPlugin.BertForSequenceClassification })
            {
                using var other = LoadBert(folder, device, architecture);
                Check(other.Architecture == architecture && other.Heads.Count == 3, $"{architecture}: read with the heads the checkpoint holds ({string.Join(", ", other.Heads.Keys)})");
                using var scope = new TensorScope();
                using var noGrad = Autograd.NoGrad();
                var mine = BertOutputs(model, batch, batchPositions, device);
                var theirs = BertOutputs(other, batch, batchPositions, device);
                BitsEqual(mine.Hidden, theirs.Hidden, $"{architecture}: the states");
                BitsEqual(mine.Classes, theirs.Classes, $"{architecture}: the class logits");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // ---------------------------------------------------------------- the post-norm block (library)

    internal static void PostNormBlock(Device device)
    {
        var random = new Random(26);
        const int n = 2, t = 6, d = 16, heads = 4, ff = 24;
        float[] g1 = [.. RandomArray(random, d, 0.1f).Select(v => 1f + v)], b1 = RandomArray(random, d, 0.1f), g2 = [.. RandomArray(random, d, 0.1f).Select(v => 1f + v)],
            b2 = RandomArray(random, d, 0.1f), wqkv = RandomArray(random, d * 3 * d, 0.4f), bqkv = RandomArray(random, 3 * d, 0.1f), wo = RandomArray(random, d * d, 0.4f),
            bo = RandomArray(random, d, 0.1f), w1 = RandomArray(random, d * ff, 0.4f), c1 = RandomArray(random, ff, 0.1f), w2 = RandomArray(random, ff * d, 0.4f),
            c2 = RandomArray(random, d, 0.1f), x = RandomArray(random, n * t * d);
        LayerNorm Norm(float[] gain, float[] shift) =>
            LayerNorm.FromWeights(Tensor.Persistent(gain, [d], device, requiresGrad: true), Tensor.Persistent(shift, [d], device, requiresGrad: true), 1e-12f);
        MultiHeadAttention Attention(bool causal) => new(Projection(wqkv, bqkv, d, 3 * d, device), Projection(wo, bo, d, d, device), heads, causal);
        TransformerEncoderLayer Block(NormPlacement? placement, Module? activation, bool causal = false) => placement is { } p
            ? TransformerEncoderLayer.FromLayers(Norm(g1, b1), Attention(causal), Norm(g2, b2), Projection(w1, c1, d, ff, device), Projection(w2, c2, ff, d, device), activation, p)
            : activation is null
                ? TransformerEncoderLayer.FromLayers(Norm(g1, b1), Attention(causal), Norm(g2, b2), Projection(w1, c1, d, ff, device), Projection(w2, c2, ff, d, device))
                : TransformerEncoderLayer.FromLayers(Norm(g1, b1), Attention(causal), Norm(g2, b2), Projection(w1, c1, d, ff, device), Projection(w2, c2, ff, d, device), activation);

        foreach (Module? activation in new Module?[] { null, new ExactGELU() })
        {
            string name = activation is null ? "tanh GELU" : "exact GELU";
            using var block = Block(NormPlacement.After, activation);
            Check(block.Placement == NormPlacement.After && block.ToString().Contains("post-norm", StringComparison.Ordinal), $"{name}: the block says it is post-norm: {block}");
            var parts = block.Children().ToList();
            var (norm1, attention, norm2, ff1, ff2) = ((LayerNorm)parts[0], (MultiHeadAttention)parts[1], (LayerNorm)parts[2], (Linear)parts[3], (Linear)parts[^1]);
            float[] expected, inference, recorded;
            using (new TensorScope())
            using (Autograd.NoGrad())
            {
                var input = Tensor.From(x, [n, t, d], device);
                var y = norm1.Forward(input + attention.Forward(input));
                var hidden = activation is null ? ff1.Forward(y).Gelu() : activation.Forward(ff1.Forward(y));
                expected = norm2.Forward(y + ff2.Forward(hidden)).ToArray();
                inference = block.Forward(input).ToArray();
            }

            AssertClose(expected, inference, 1e-6f, $"{name}: the post-norm block in inference against its sublayers composed");
            using (new TensorScope())
            {
                var input = Tensor.From(x, [n, t, d], device);
                var output = block.Forward(input);
                recorded = output.ToArray();
                output.Square().Sum().Backward();
                Check(block.Parameters().All(p => p.Grad?.ToArray().Any(v => v != 0f) == true), $"{name}: every parameter of the post-norm block gets a gradient");
            }

            AssertClose(expected, recorded, 1e-5f, $"{name}: the post-norm block with the gradient recorded");

            // Pre-norm stays the default, and the explicit placement gives the earlier overloads' bits.
            using var before = Block(NormPlacement.Before, activation);
            using var earlier = Block(null, activation);
            using (new TensorScope())
            using (Autograd.NoGrad())
            {
                var input = Tensor.From(x, [n, t, d], device);
                Check(earlier.Placement == NormPlacement.Before && new TransformerEncoderLayer(d, heads, ff, 0f, device: device).Placement == NormPlacement.Before,
                    "pre-norm is the default");
                BitsEqual(earlier.Forward(input).ToArray(), before.Forward(input).ToArray(), $"{name}: NormPlacement.Before against the earlier overload");
                Check(!expected.SequenceEqual(before.Forward(input).ToArray()), $"{name}: pre-norm and post-norm differ");
            }
        }

        // Cached steps of a causal post-norm block equal the whole sequence.
        using (var causal = Block(NormPlacement.After, new ExactGELU(), causal: true))
        {
            float[] whole;
            using (new TensorScope())
            using (Autograd.NoGrad())
            {
                whole = causal.Forward(Tensor.From(x.AsSpan(0, t * d), [1, t, d], device)).ToArray();
            }

            var steps = new List<float>();
            using var context = new DecodingContext(device, 1, t);
            for (int at = 0; at < t;)
            {
                int count = at == 0 ? 2 : 1;
                using var scope = new TensorScope();
                using var noGrad = Autograd.NoGrad();
                context.BeginStep(count);
                steps.AddRange(causal.ForwardCached(Tensor.From(x.AsSpan(at * d, count * d), [1, count, d], device), context).ToArray());
                context.EndStep(count);
                at += count;
            }

            AssertClose(whole, [.. steps], 1e-4f, "a causal post-norm block: cached steps after a prefill of 2 against the whole sequence");
        }

        // The network builder carries the placement.
        var builder = Network.Tokens(5).Seed(45).Embedding(11, 8).TransformerEncoderLayer(2, ffDim: 12, dropout: 0f, placement: NormPlacement.After).MeanOverTime();
        var json = builder.ToJson();
        Check(json.ToJsonString().Contains("\"norms\":\"after\"", StringComparison.Ordinal), $"the builder writes the placement: {json.ToJsonString()}");
        var replayed = Network.FromJson(json);
        Check(JsonNode.DeepEquals(replayed.ToJson(), json), "the builder's JSON replays");
        using (var built = builder.OnDevice(device).Build())
        using (var again = replayed.OnDevice(device).Build())
        {
            Check(built.Descendants().OfType<TransformerEncoderLayer>().Single().Placement == NormPlacement.After
                && again.Descendants().OfType<TransformerEncoderLayer>().Single().Placement == NormPlacement.After, "the builder's layer is post-norm, replayed too");
            built.Eval();
            again.Eval();
            using var ids = Tensor.From([1f, 4f, 2f, 9f, 3f, 0f, 7f, 5f, 6f, 10f], [2, 5], device);
            BitsEqual(built.Predict(ids).ToArray(), again.Predict(ids).ToArray(), "the replayed post-norm network");
        }

        ThrowsNaming<ArgumentOutOfRangeException>(() => Block((NormPlacement)7, null).Dispose(), "an undefined placement", "Placement");
        ThrowsNaming<ArgumentOutOfRangeException>(() => new TransformerEncoderLayer(d, heads, ff, 0f, device: device) { Placement = (NormPlacement)7 }.Dispose(),
            "an undefined placement set on a new layer", "Placement");
    }

    // ---------------------------------------------------------------- BERT against transformers

    // ---------------------------------------------------------------- the owner's real models

    // Each real/<name>.json written by make_tiny_bert.py --real: the model from the cache (IDRAK_CACHE, else ~/.cache/idrak)
    // against transformers' references. 2e-3 (absolute up to 1, relative above): twelve layers of width 768 and products
    // of 3,072 terms sum in float32 in other orders than PyTorch's; a wrong layer still moves the states by far more.
    internal static void BertReal(Device device)
    {
        string real = Path.Combine(Path.GetDirectoryName(BertData("manifest.json"))!, "real");
        string[] records = Directory.Exists(real) ? Directory.GetFiles(real, "*.json") : [];
        if (records.Length == 0)
        {
            Skip($"no real references in {real}: run tools/bert/make_tiny_bert.py --real first (the owner's run; it downloads the models)");
        }

        string cache = Environment.GetEnvironmentVariable("IDRAK_CACHE") is { Length: > 0 } root ? root
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "idrak");
        foreach (string file in records.Order(StringComparer.Ordinal))
        {
            var record = JsonNode.Parse(File.ReadAllText(file))!.AsObject();
            string repo = (string)record["repo"]!, folder = Path.Combine(cache, (string)record["folder"]!);
            Check(Directory.Exists(folder), $"{repo}: no model in {folder}: run tools/bert/make_tiny_bert.py --real (with the same IDRAK_CACHE)");
            using var references = SafeTensorsReader.Open(Path.ChangeExtension(file, ".safetensors"));
            using var model = LoadBert(folder, device, (string)record["architecture"]!);
            var tokenizer = model.Tokenizer ?? throw new InvalidOperationException($"{repo}: the folder's tokenizer was not read");
            bool pooler = (bool)record["has_pooler"]!;
            Check(!pooler || model.Heads.ContainsKey(EncoderHeads.Pooler), $"{repo}: the checkpoint's pooler is read");
            var cases = record["cases"]!.AsArray();
            float worst = 0f;
            for (int i = 0; i < cases.Count; i++)
            {
                var c = cases[i]!.AsObject();
                int[] ids = [.. c["ids"]!.AsArray().Select(v => (int)v!)];
                var encoding = tokenizer.Encode((string)c["text"]!, null, new TokenizerEncodeOptions());
                Check(encoding.Ids.SequenceEqual(ids), $"{repo}: text {i}: the tokenizer gives {string.Join(" ", encoding.Ids)}, transformers {string.Join(" ", ids)}");
                using var scope = new TensorScope();
                using var noGrad = Autograd.NoGrad();
                var input = Tensor.From([.. ids.Select(v => (float)v)], [1, ids.Length], device);
                worst = MathF.Max(worst, Compared(references.Read($"text{i}.hidden"), model.Hidden(input).ToArray(), BertRealTolerance, $"{repo}: text {i}: hidden states"));
                if (pooler)
                {
                    Compared(references.Read($"text{i}.pooled"), model.Logits(EncoderHeads.Pooler, input).ToArray(), BertRealTolerance, $"{repo}: text {i}: pooled output");
                }

                float[] logits = model.Logits(EncoderHeads.MaskedLanguageModel, input).ToArray();
                int vocabulary = model.Encoder.Vocabulary;
                float[] values = references.Read($"text{i}.mlm_top_values"), best = references.Read($"text{i}.mlm_top_ids");
                int[] masks = [.. c["mask_positions"]!.AsArray().Select(v => (int)v!)];
                int top = values.Length / masks.Length;
                for (int m = 0; m < masks.Length; m++)
                {
                    int rowStart = masks[m] * vocabulary;
                    float[] mine = [.. Enumerable.Range(0, top).Select(k => logits[rowStart + (int)best[m * top + k]])];
                    var row = logits.AsSpan(rowStart, vocabulary);
                    Compared(values.AsSpan(m * top, top).ToArray(), mine, BertRealTolerance, $"{repo}: text {i}: the masked-LM logits of [MASK] {m} at transformers' best tokens");
                    int argmax = 0;
                    for (int v = 1; v < vocabulary; v++)
                    {
                        argmax = row[v] > row[argmax] ? v : argmax;
                    }

                    Check(argmax == (int)best[m * top], $"{repo}: text {i}: [MASK] {m}'s best token is {argmax}, transformers' {(int)best[m * top]}");
                }
            }

            Console.WriteLine($"    {repo}: largest difference of the hidden states from transformers {worst:E1}");
        }
    }
}
