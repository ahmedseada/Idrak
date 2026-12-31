// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Audio.Plugins.IdrakAudio;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models;

// The layers new speech families share: relative attention, the Conformer block, normalizations by a style, the Snake
// activations, the code tables and recurrent layers that go on from a kept state. The reference is
// data/audio/speech-layers (tools/audio/make_speech_layers.py: torch and transformers with small random weights); what it
// does not cover is checked against plain loops written here.
internal abstract partial class Tests
{
    internal static (string Name, Action<Device> Run)[] SpeechLayerGroup =>
    [
        ("speech layers: relative self-attention gives transformers' values for each sequence within 1e-5, alone and in a padded batch, its queries scored at once or a few at a time", RelativeAttentionReference),
        ("speech layers: relative self-attention equals its definition written out as loops within 1e-5: both orders of sines and cosines, joined projections, limited contexts, shared distances; the plain attention equals it without positions", RelativeAttentionLoops),
        ("speech layers: relative self-attention's gradients against finite differences (weights and biases, padded, with a context, recorded in pieces)", RelativeAttentionGradients),
        ("speech layers: the Conformer block gives transformers' output for each sequence within 1e-5, alone and in a padded batch; one training step's output, running statistics and every gradient within 1e-4", ConformerReference),
        ("speech layers: every choice of the Conformer block (one or two feed-forwards, batch or layer normalization, causal and even kernels, no convolution, no biases, the attention kinds, contexts) gives a sequence the same alone and in a padded batch, checkpointed the same gradients; a kind an app registers is used, an unknown one refused", ConformerChoices),
        ("speech layers: the IdrakAudio block on the shared Conformer block gives, bit for bit, the output and gradients of the composition it replaced (with and without the convolution module, padded, the two activations)", IdrakAudioBlockUnchanged),
        ("speech layers: StyleNorm in its layer and instance forms gives torch's normalization scaled and shifted by the style within 1e-5 and its gradients within 1e-4; a padded batch gives each sequence what it gives alone", StyleNormReference),
        ("speech layers: Snake with one value a channel and with two on a log scale gives DAC's and Qwen3-Omni's values within 1e-5 and gradients within 1e-4, the same folded for inference, over [C, T], [B, C, T] and [B, C, 1, T], from a checkpoint's names", SnakeReference),
        ("speech layers: the split residual code tables decode transformers' features within 1e-5 (every table, and the first three) and write its codes exactly; tables with projections of their own equal the sum written out; wrong codes and shapes refused by name", CodeTablesReference),
        ("speech layers: LSTM and GRU layers go on from a kept state: a sequence in pieces or a step at a time gives what it gives whole within 1e-5 (one and two layers, long and short pieces, the states given left as they were), recorded or not, with the same gradients", RecurrentContinues),
        ("speech layers: the new layers run on the device without falling back to the host", SpeechLayersOnTheDevice),
    ];

    internal static string SpeechLayerData(string name) => AudioData(Path.Combine("speech-layers", name));

    internal static JsonObject SpeechLayerCases(string name) => JsonNode.Parse(File.ReadAllText(SpeechLayerData("cases.json")))!.AsObject()[name]!.AsObject();

    // Steps [from, from + count) of row n of values [batch, steps, width].
    private static float[] RowSteps(float[] values, int n, int steps, int width, int count) => values.AsSpan(n * steps * width, count * width).ToArray();

    internal static void RelativeAttentionReference(Device device)
    {
        using var file = SafeTensorsReader.Open(SpeechLayerData("conformer.safetensors"));
        ITensorStore store = file;
        var lengths = Ints(SpeechLayerCases("conformer")["lengths"]);
        var x = store.Read("x");
        int steps = lengths.Max(), width = 16;
        using var noGrad = Autograd.NoGrad();
        foreach (int rows in new[] { 0, 1, 2, 3, 7, 11 })
        {
            using var scope = new TensorScope();
            using var attention = new RelativeSelfAttention(new SequenceAttentionRequest
            {
                Parts = new StoredLayerParts(new StoredLayers(store, device), "block"), Name = "self_attn", Width = width, Heads = 4, RowsAtOnce = rows,
            });
            using var batch = new SequenceBatch(lengths.Length, steps, lengths, device);
            var padded = attention.Forward(Tensor.From(x, [lengths.Length, steps, width], device), batch).ToArray();
            for (int n = 0; n < lengths.Length; n++)
            {
                var expected = store.Read($"attention.{n}");
                var alone = attention.Forward(Tensor.From(RowSteps(x, n, steps, width, lengths[n]), [1, lengths[n], width], device)).ToArray();
                CloseRelative(expected, alone, 1e-5f, $"sequence {n} alone, {rows} queries at once");
                CloseRelative(expected, RowSteps(padded, n, steps, width, lengths[n]), 1e-5f, $"sequence {n} in the padded batch, {rows} queries at once");
            }
        }
    }

    // What relative attention is, written out: every query against every key it sees, from the layer's own projections.
    private static float[] AttentionLoops(Func<string, float[]> weight, float[] x, int steps, int width, int heads, int? left, int? right, bool interleaved, bool positions)
    {
        int d = width / heads;
        double[] Project(string name, double[] values, int inputs, int outputs)
        {
            var w = weight(name + ".weight");                                     // [outputs, inputs]
            var b = weight(name + ".bias");
            var y = new double[outputs];
            for (int o = 0; o < outputs; o++)
            {
                y[o] = b.Length > 0 ? b[o] : 0;
                for (int i = 0; i < inputs; i++)
                {
                    y[o] += (double)w[o * inputs + i] * values[i];
                }
            }

            return y;
        }

        double[] Encoded(int distance)
        {
            var row = new double[width];
            for (int i = 0; i < width / 2; i++)
            {
                double angle = distance / Math.Pow(10000, 2.0 * i / width);
                row[interleaved ? 2 * i : i] = Math.Sin(angle);
                row[interleaved ? 2 * i + 1 : width / 2 + i] = Math.Cos(angle);
            }

            return row;
        }

        var rows = Enumerable.Range(0, steps).Select(t => x.AsSpan(t * width, width).ToArray().Select(v => (double)v).ToArray()).ToArray();
        var (q, k, v) = (rows.Select(r => Project("q_proj", r, width, width)).ToArray(), rows.Select(r => Project("k_proj", r, width, width)).ToArray(),
            rows.Select(r => Project("v_proj", r, width, width)).ToArray());
        var (biasU, biasV) = positions ? (weight("bias_u"), weight("bias_v")) : (new float[width], new float[width]);
        var output = new float[steps * width];
        for (int i = 0; i < steps; i++)
        {
            var mixed = new double[width];
            for (int h = 0; h < heads; h++)
            {
                var scores = new double[steps];
                for (int j = 0; j < steps; j++)
                {
                    bool seen = (left is null || i - j <= left) && (right is null || j - i <= right);
                    var r = positions ? Project("relative_k_proj", Encoded(i - j), width, width) : new double[width];
                    double score = 0;
                    for (int e = h * d; e < (h + 1) * d; e++)
                    {
                        score += (q[i][e] + biasU[e]) * k[j][e] + (q[i][e] + biasV[e]) * r[e];
                    }

                    scores[j] = seen ? score / Math.Sqrt(d) : double.NegativeInfinity;
                }

                double most = scores.Max(), sum = scores.Sum(s => Math.Exp(s - most));
                for (int j = 0; j < steps; j++)
                {
                    for (int e = h * d; e < (h + 1) * d; e++)
                    {
                        mixed[e] += Math.Exp(scores[j] - most) / sum * v[j][e];
                    }
                }
            }

            var y = Project("o_proj", mixed, width, width);
            for (int e = 0; e < width; e++)
            {
                output[i * width + e] = (float)y[e];
            }
        }

        return output;
    }

    // New parts that also keep every tensor under its role, as a checkpoint would hold it ([out, in]).
    private sealed class RecordedParts(Device device, int seed) : ILayerParts
    {
        private readonly NewLayerParts _new = new(device, new Random(seed));

        public Dictionary<string, Tensor> Tensors { get; } = [];

        public Device Device => _new.Device;

        public Linear Linear(string name, int inputs, int outputs, bool bias)
        {
            var layer = _new.Linear(name, inputs, outputs, bias);
            Tensors[name + ".weight"] = layer.Weight;
            if (layer.Bias is not null)
            {
                layer.Bias.Load(RandomArray(new Random(Tensors.Count), outputs, 0.3f));
                Tensors[name + ".bias"] = layer.Bias;
            }

            return layer;
        }

        public Conv2d Depthwise(string name, int channels, int kernel, int padding, bool bias) => _new.Depthwise(name, channels, kernel, padding, bias);

        public LayerNorm Norm(string name, int features, float epsilon) => _new.Norm(name, features, epsilon);

        public BatchNorm BatchNorm(string name, int channels, float momentum, float epsilon) => _new.BatchNorm(name, channels, momentum, epsilon);

        public Tensor Parameter(string name, int[] shape, Func<float[]> initial)
        {
            var tensor = _new.Parameter(name, shape, () => RandomArray(new Random(name.Length + seed), initial().Length, 0.5f));
            Tensors[name] = tensor;
            return tensor;
        }

        // Stored as checkpoints store them; empty where there is none.
        public float[] Read(string name)
        {
            if (!Tensors.TryGetValue(name, out var tensor))
            {
                return [];
            }

            var values = tensor.ToArray();
            if (tensor.Rank != 2 || !name.EndsWith(".weight", StringComparison.Ordinal))
            {
                return values;
            }

            int inputs = tensor.Shape[0], outputs = tensor.Shape[1];
            var turned = new float[values.Length];
            for (int i = 0; i < inputs; i++)
            {
                for (int o = 0; o < outputs; o++)
                {
                    turned[o * inputs + i] = values[i * outputs + o];
                }
            }

            return turned;
        }
    }

    internal static void RelativeAttentionLoops(Device device)
    {
        const int steps = 9, width = 12, heads = 3;
        var x = RandomArray(new Random(21), steps * width);
        using var noGrad = Autograd.NoGrad();
        foreach (var (joined, interleaved, bias, left, right, rows) in new (bool, bool, bool, int?, int?, int)[]
                 {
                     (false, true, true, null, null, 0), (true, true, true, null, null, 4), (false, false, false, null, null, 0), (false, true, true, 2, 1, 0),
                     (true, false, true, 3, 0, 2), (false, true, false, null, 2, 1), (false, true, true, 0, 0, 5), (false, true, true, 100, 100, 3),
                 })
        {
            using var scope = new TensorScope();
            using var offsets = new RelativeOffsets(width, device, interleaved: interleaved);
            var parts = new RecordedParts(device, 5);
            using var attention = SequenceAttentions.Get(SequenceAttentions.Relative).Create(new SequenceAttentionRequest
            {
                Parts = parts, Width = width, Heads = heads, Joined = joined, Bias = bias, LeftContext = left, RightContext = right, RowsAtOnce = rows, Offsets = offsets,
            });
            var actual = attention.Forward(Tensor.From(x, [1, steps, width], device)).ToArray();
            CloseRelative(AttentionLoops(Weight(parts), x, steps, width, heads, left, right, interleaved, positions: true), actual, 1e-5f,
                $"joined {joined}, interleaved {interleaved}, bias {bias}, context {left}/{right}, {rows} queries at once");
        }

        foreach (bool joined in new[] { false, true })
        {
            using var scope = new TensorScope();
            var parts = new RecordedParts(device, 6);
            using var plain = SequenceAttentions.Get(SequenceAttentions.Plain).Create(new SequenceAttentionRequest { Parts = parts, Width = width, Heads = heads, Joined = joined });
            CloseRelative(AttentionLoops(Weight(parts), x, steps, width, heads, null, null, true, positions: false),
                plain.Forward(Tensor.From(x, [1, steps, width], device)).ToArray(), 1e-5f, $"plain, joined {joined}");
        }

        // The distances of a layer grow with what is asked, the values staying as they are.
        using (var offsets = new RelativeOffsets(8, device))
        {
            var few = offsets.Rows(3, -2).ToArray();
            var many = offsets.Rows(90, -90).ToArray();
            Check(few.AsSpan().SequenceEqual(many.AsSpan((90 - 3) * 8, few.Length)), "a longer table holds the same rows");
        }

        ThrowsNaming<ArgumentException>(() => _ = new RelativeOffsets(7, device), "an odd width", "even");
        ThrowsNaming<NotSupportedException>(() => _ = new PlainSequenceAttention(new SequenceAttentionRequest { Parts = new NewLayerParts(device), Width = 8, Heads = 2, LeftContext = 3 }),
            "a context of the plain attention", "relative");
        ThrowsNaming<NotSupportedException>(() => _ = SequenceAttentions.Get("no-such"), "an unknown kind", "'no-such'", "SequenceAttentions.Register", "relative");

        // The projections by name; joined ones cut out of the one they share.
        static Func<string, float[]> Weight(RecordedParts parts) => name =>
        {
            if (!parts.Tensors.ContainsKey("qkv_proj.weight") || name[..1] is not ("q" or "k" or "v"))
            {
                return parts.Read(name);
            }

            var all = parts.Read("qkv_proj" + name[name.IndexOf('.')..]);
            int part = "qkv".IndexOf(name[0]), size = all.Length / 3;
            return all[(part * size)..((part + 1) * size)];
        };
    }

    internal static void RelativeAttentionGradients(Device device)
    {
        const int width = 8;
        var random = new Random(31);
        var input = RandomArray(random, 2 * 5 * width);
        var weights = RandomArray(random, 2 * 5 * width);
        foreach (var (left, rows) in new (int?, int)[] { (null, 0), (2, 2) })
        {
            var parts = new RecordedParts(device, 8);
            using var attention = new RelativeSelfAttention(new SequenceAttentionRequest { Parts = parts, Width = width, Heads = 2, LeftContext = left, RowsAtOnce = rows });
            using var batch = new SequenceBatch(2, 5, [5, 3], device);
            using var keep = SequenceBatch.RowMask([5, 3], 5, device);
            using var scale = Tensor.From(weights, [2, 5, width], device);
            using var x = Tensor.From(input, [2, 5, width], device);
            using var forward = new Forwarded(attention, t => attention.Forward(t, batch));
            // Only the sequences' own steps are read, as a loss reads them.
            ParameterGradCheck(forward, x, y => (y.GroupAffine(keep, null, 10, width) * scale).Sum());
            GradCheck(device, [2, 5, width], t => (attention.Forward(t, batch).GroupAffine(keep, null, 10, width) * scale).Sum());
        }
    }

    // A module's parameters with another way to run it.
    private sealed class Forwarded(Module inner, Func<Tensor, Tensor> run) : Module
    {
        protected override Tensor ForwardCore(Tensor input) => run(input);

        public override IEnumerable<Module> Children() => [inner];

        public override string ToString() => inner.ToString()!;
    }

    private static readonly ConformerSettings ConformerFixture = new() { Width = 16, Heads = 4, FeedForward = 24, Kernel = 5 };

    internal static void ConformerReference(Device device)
    {
        using var file = SafeTensorsReader.Open(SpeechLayerData("conformer.safetensors"));
        ITensorStore store = file;
        var lengths = Ints(SpeechLayerCases("conformer")["lengths"]);
        var x = store.Read("x");
        int steps = lengths.Max(), width = 16;
        using (var block = new ConformerBlock(new StoredLayerParts(new StoredLayers(store, device), "block"), ConformerFixture))
        using (Autograd.NoGrad())
        using (new TensorScope())
        {
            block.Eval();
            using var batch = new SequenceBatch(lengths.Length, steps, lengths, device);
            var padded = block.Forward(Tensor.From(x, [lengths.Length, steps, width], device), batch).ToArray();
            for (int n = 0; n < lengths.Length; n++)
            {
                var expected = store.Read($"output.{n}");
                CloseRelative(expected, block.Forward(Tensor.From(RowSteps(x, n, steps, width, lengths[n]), [1, lengths[n], width], device)).ToArray(), 1e-5f, $"sequence {n} alone");
                CloseRelative(expected, RowSteps(padded, n, steps, width, lengths[n]), 1e-5f, $"sequence {n} in the padded batch");
            }
        }

        // One training step: the batch normalization reads and updates the batch's statistics.
        var stored = new StoredLayers(store, device, trainable: true);
        var parts = new StoredLayerParts(stored, "block");
        using var trained = new ConformerBlock(parts, ConformerFixture);
        using (new TensorScope())
        {
            trained.Train();
            var input = Tensor.From(store.Read("train.x"), [2, 7, width], device, requiresGrad: true);
            var output = trained.Forward(input);
            CloseRelative(store.Read("train.output"), output.ToArray(), 1e-5f, "the training step's output");
            (output * Tensor.From(store.Read("train.weights"), [2, 7, width], device)).Sum().Backward();
            CloseRelative(store.Read("train.grad.x"), input.Grad!.ToArray(), 1e-4f, "the input's gradient");
            var parameters = stored.Trained.Concat(parts.Normalizations.Where(p => p.Tensor.RequiresGrad)).ToList();
            Check(parameters.Count == store.Names.Count(n => n.StartsWith("train.grad.", StringComparison.Ordinal)) - 1, $"{parameters.Count} parameters");
            Check(parameters.Count == trained.Parameters().Count(), "every parameter of the block is a stored one");
            foreach (var p in parameters)
            {
                var expected = store.Read("train.grad." + p.Name["block.".Length..]);
                var gradient = p.Values(p.Tensor.Grad ?? throw new Exception($"{p.Name} has no gradient"));
                if (p.Name.EndsWith("k_proj.bias", StringComparison.Ordinal) || p.Name.EndsWith("depthwise_conv.bias", StringComparison.Ordinal))
                {
                    AssertClose(expected, gradient, 1e-5f, p.Name);             // nothing but rounding: the softmax, and the batch normalization, take out what is added to every step
                    continue;
                }

                CloseRelative(expected, gradient, 1e-4f, p.Name);
            }

            foreach (var p in parts.Normalizations.Where(p => !p.Tensor.RequiresGrad))
            {
                CloseRelative(store.Read("train." + p.Name["block.conv.norm.".Length..]), p.Tensor.ToArray(), 1e-5f, p.Name);
            }
        }
    }

    internal static void ConformerChoices(Device device)
    {
        var plain = new ConformerSettings { Width = 12, Heads = 3, FeedForward = 20, Kernel = 5 };
        var random = new Random(41);
        var x = RandomArray(random, 3 * 9 * 12);
        int[] lengths = [9, 4, 1];
        foreach (var settings in new[]
                 {
                     plain, plain with { FeedForwards = 1, ConvolutionNorm = ConformerSettings.LayerNormalization, Activation = "gelu" },
                     plain with { CausalConvolution = true, LeftContext = 3, RightContext = 0 }, plain with { Kernel = 4, OutputNorm = false }, plain with { Kernel = 0 },
                     plain with { Bias = false, AttentionBias = false, ConvolutionBias = false }, plain with { Attention = SequenceAttentions.Plain, JoinedProjections = true },
                     plain with { FeedForwards = 1, FeedForwardScale = 0.25f, RowsAtOnce = 2, ConvolutionActivation = "relu" },
                 })
        {
            using var offsets = new RelativeOffsets(12, device);
            using var block = new ConformerBlock(new NewLayerParts(device, new Random(7)), settings, offsets);
            block.Eval();
            using (Autograd.NoGrad())
            using (new TensorScope())
            {
                using var batch = new SequenceBatch(3, 9, lengths, device);
                var padded = block.Forward(Tensor.From(x, [3, 9, 12], device), batch).ToArray();
                for (int n = 0; n < 3; n++)
                {
                    var alone = block.Forward(Tensor.From(RowSteps(x, n, 9, 12, lengths[n]), [1, lengths[n], 12], device)).ToArray();
                    CloseRelative(alone, RowSteps(padded, n, 9, 12, lengths[n]), 1e-5f, $"{settings}: sequence {n} alone and in the batch");
                }

                if (settings.CausalConvolution)
                {
                    // Nothing ahead is read: the first steps are what they are without the rest.
                    var first = block.Forward(Tensor.From(RowSteps(x, 0, 9, 12, 5), [1, 5, 12], device)).ToArray();
                    CloseRelative(first, RowSteps(padded, 0, 9, 12, 5), 1e-5f, "a causal block's first five steps");
                }
            }

            // The layers' parameters are all there, and a checkpointed pass gives their gradients.
            var kept = Gradient(checkpointed: false);
            var again = Gradient(checkpointed: true);
            Check(kept.Length == block.Parameters().Count(), "a gradient a parameter");
            for (int p = 0; p < kept.Length; p++)
            {
                CloseRelative(kept[p], again[p], 1e-5f, $"{settings}: parameter {p}'s gradient, checkpointed");
            }

            float[][] Gradient(bool checkpointed)
            {
                using var scope = new TensorScope();
                using var batch = new SequenceBatch(3, 9, lengths, device);
                foreach (var p in block.Parameters())
                {
                    p.ZeroGrad();
                }

                var input = Tensor.From(x, [3, 9, 12], device, requiresGrad: true);
                var output = checkpointed ? block.ForwardCheckpointed(input, batch) : block.Forward(input, batch);
                batch.Keep(output).Square().Sum().Backward();
                return [.. block.Parameters().Select(p => p.Grad?.ToArray() ?? throw new Exception($"{settings}: a parameter without a gradient"))];
            }
        }

        // An app's own kind, by its name.
        SequenceAttentions.Register(new MeanAttentionKind());
        try
        {
            using var block = new ConformerBlock(new NewLayerParts(device, new Random(7)), plain with { Attention = "mean" });
            Check(block.Attention is MeanAttention && SequenceAttentions.Origin("mean") != Overrides.Library && SequenceAttentions.Origin("plain") == Overrides.Library, "the app's attention");
        }
        finally
        {
            SequenceAttentions.Unregister("mean");
        }

        ThrowsNaming<NotRegisteredException>(() => _ = new ConformerBlock(new NewLayerParts(device), plain with { Attention = "mean" }), "an unregistered attention", "'mean'", "SequenceAttentions.Register");
        ThrowsNaming<ArgumentException>(() => _ = new ConformerBlock(new NewLayerParts(device), plain with { FeedForwards = 3 }), "three feed-forwards", "1 or 2");
        ThrowsNaming<ArgumentException>(() => _ = new ConformerBlock(new NewLayerParts(device), plain with { ConvolutionNorm = "group" }), "a group normalization", "'batch'", "'layer'", "'group'");
    }

    // Every step the mean of its sequence: an attention an app writes.
    private sealed class MeanAttention(int width) : SequenceAttention
    {
        public override int Width => width;

        public override int Heads => 1;

        public override Tensor Forward(Tensor x, SequenceBatch batch) => x.Mean(1, keepDim: true).Expand(x.Shape[0], x.Shape[1], width);
    }

    private sealed class MeanAttentionKind : ISequenceAttentionKind
    {
        public string Name => "mean";

        public string Summary => "every step the mean of its sequence";

        public SequenceAttention Create(SequenceAttentionRequest request) => new MeanAttention(request.Width);
    }

    internal static void IdrakAudioBlockUnchanged(Device device)
    {
        IdrakAudioPlugin.Register();
        var random = new Random(51);
        foreach (string folder in new[] { "model", "model-conv" })
        {
            foreach (string activation in new[] { "gelu", "gelu_tanh" })
            {
                using var model = (IdrakAudioCtcModel)SpeechModels.Load(CtcData(folder), new SpeechModelOptions { Device = device });
                var config = model.Config with { Activation = activation };
                using var encoder = Rebuilt(model, config);
                int d = config.Dim, steps = 13;
                foreach (int[] lengths in new[] { new[] { 13, 13 }, [13, 6] })
                {
                    var x = RandomArray(random, 2 * steps * d);
                    var weights = RandomArray(random, 2 * steps * d);
                    foreach (bool train in new[] { false, true })
                    {
                        using var scope = new TensorScope();
                        IdrakAudioEncoder.Use(new SequenceBatch(2, steps, lengths, device));
                        foreach (var block in encoder.Children().OfType<IdrakAudioBlock>())
                        {
                            var (now, nowGrads) = Pass(block, input => block.Forward(input));
                            var (before, beforeGrads) = Pass(block, input => BlockBefore(config, [.. block.Children()], input));
                            Check(now.AsSpan().SequenceEqual(before), $"{folder}, {activation}, lengths {string.Join("/", lengths)}, training {train}: the block's output changed");
                            for (int p = 0; p < beforeGrads.Length; p++)
                            {
                                Check(nowGrads[p].AsSpan().SequenceEqual(beforeGrads[p]), $"{folder}, {activation}, lengths {string.Join("/", lengths)}: gradient {p} of the block changed");
                            }
                        }

                        (float[] Output, float[][] Grads) Pass(IdrakAudioBlock block, Func<Tensor, Tensor> run)
                        {
                            if (!train)
                            {
                                using var noGrad = Autograd.NoGrad();
                                return (run(Tensor.From(x, [2, steps, d], device)).ToArray(), []);
                            }

                            foreach (var p in block.Parameters())
                            {
                                p.ZeroGrad();
                            }

                            var input = Tensor.From(x, [2, steps, d], device, requiresGrad: true);
                            var output = run(input);
                            (output * Tensor.From(weights, [2, steps, d], device)).Sum().Backward();
                            return (output.ToArray(), [input.Grad!.ToArray(), .. block.Parameters().Select(p => p.Grad!.ToArray())]);
                        }
                    }
                }
            }
        }

        // The model's own weights under another configuration.
        static IdrakAudioEncoder Rebuilt(IdrakAudioCtcModel model, IdrakAudioConfig config)
        {
            var store = new TensorDictionary();
            foreach (var (name, shape, values) in model.Export())
            {
                store.Add(name, shape, values);
            }

            return new IdrakAudioEncoder(config, IdrakAudioWeights.Read(store, model.Device));
        }
    }

    // The block as the plug-in composed it before it held the library's, over the block's own layers in their order.
    private static Tensor BlockBefore(IdrakAudioConfig config, Module[] layers, Tensor input)
    {
        var layout = IdrakAudioEncoder.Layout;
        int next = 0;
        T Next<T>() where T : Module => (T)layers[next++];
        int n = input.Shape[0], t = input.Shape[1], d = config.Dim, heads = config.Heads, dh = d / heads;
        var normed = Next<LayerNorm>().Forward(input);
        var qkv = Next<Linear>().Forward(normed);
        Tensor Heads(int part) => qkv.Narrow(2, part * d, d).Reshape(n, t, heads, dh).Permute(0, 2, 1, 3).Reshape(n * heads, t, dh);
        var context = Tensor.AttentionFastest(Heads(0), Heads(1), Heads(2), layout.Starts, layout.Ends, 1f / MathF.Sqrt(dh), everyKey: layout.Full)
            .Reshape(n, heads, t, dh).Permute(0, 2, 1, 3).Reshape(n, t, d);
        var x = input + Next<Linear>().Forward(context);
        if (config.ConvolutionModule)
        {
            var (norm, pointwise1, depthwise, depthwiseNorm, pointwise2) = (Next<LayerNorm>(), Next<Linear>(), Next<Conv2d>(), Next<LayerNorm>(), Next<Linear>());
            var h = pointwise1.Forward(norm.Forward(x));
            h = h.Narrow(2, 0, d) * h.Narrow(2, d, d).Sigmoid();
            if (layout.Rows is { } keep)
            {
                h = h.GroupAffine(keep, null, n * t, d);
            }

            h = depthwise.Forward(h.Permute(0, 2, 1).Reshape(n, d, 1, t)).Reshape(n, d, t).Permute(0, 2, 1);
            x = x + pointwise2.Forward(depthwiseNorm.Forward(h).Silu());
        }

        var (norm2, feedForward1, feedForward2) = (Next<LayerNorm>(), Next<Linear>(), Next<Linear>());
        var hidden = feedForward1.Forward(norm2.Forward(x));
        hidden = config.Activation == "gelu" ? ExactGELU.Apply(hidden) : hidden.Gelu();
        return x + feedForward2.Forward(hidden);
    }

    internal static void StyleNormReference(Device device)
    {
        using var file = SafeTensorsReader.Open(SpeechLayerData("activations.safetensors"));
        ITensorStore store = file;
        const int c = 6, t = 13;
        var x = store.Read("x");                                                  // [2, 6, 13]
        var weights = store.Read("weights");
        foreach (var form in new[] { StyleNormForm.Layer, StyleNormForm.Instance })
        {
            string name = form == StyleNormForm.Layer ? "layer" : "instance";
            var stored = new StoredLayers(store, device, trainable: true);
            using var norm = new StyleNorm(new StoredLayerParts(stored), form, c, 5);
            using (new TensorScope())
            {
                var input = Tensor.From(x, [2, c, t], device, requiresGrad: true);
                var style = Tensor.From(store.Read("style"), [2, 5], device, requiresGrad: true);
                var scale = Tensor.From(weights, [2, c, t], device);
                var output = form == StyleNormForm.Layer ? norm.Forward(input.Permute(0, 2, 1), style) : norm.Forward(input, style);
                CloseRelative(store.Read(name + ".output"), output.ToArray(), 1e-5f, $"{name} form");
                (output * (form == StyleNormForm.Layer ? scale.Permute(0, 2, 1) : scale)).Sum().Backward();
                CloseRelative(store.Read(name + ".grad.x"), input.Grad!.ToArray(), 1e-4f, $"{name} form: the input's gradient");
                CloseRelative(store.Read(name + ".grad.style"), style.Grad!.ToArray(), 1e-4f, $"{name} form: the style's gradient");
                var weight = stored.Trained.Single(p => p.Name == "fc.weight");
                CloseRelative(store.Read(name + ".grad.weight"), weight.Values(weight.Tensor.Grad), 1e-4f, $"{name} form: the projection's gradient");
            }

            // Not recorded, a sequence alone and in a padded batch.
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            var both = Tensor.From(store.Read("style"), [2, 5], device);
            int[] lengths = [t, 7];
            using var batch = new SequenceBatch(2, t, lengths, device);
            var whole = Tensor.From(x, [2, c, t], device);
            var padded = (form == StyleNormForm.Layer ? norm.Forward(whole.Permute(0, 2, 1), both, batch).Permute(0, 2, 1) : norm.Forward(whole, both, batch)).Contiguous();
            for (int n = 0; n < 2; n++)
            {
                var own = whole.Narrow(0, n, 1).Narrow(2, 0, lengths[n]).Contiguous();
                var one = both.Narrow(0, n, 1).Contiguous();
                var alone = form == StyleNormForm.Layer ? norm.Forward(own.Permute(0, 2, 1), one).Permute(0, 2, 1) : norm.Forward(own, one);
                CloseRelative(alone.Contiguous().ToArray(), padded.Narrow(0, n, 1).Narrow(2, 0, lengths[n]).Contiguous().ToArray(), 1e-5f, $"{name} form: sequence {n} alone and in the batch");
            }

            ThrowsNaming<ArgumentException>(() => norm.Forward(whole, whole), "a style of the wrong shape", "styles [batch, 5]");
        }
    }

    internal static void SnakeReference(Device device)
    {
        using var file = SafeTensorsReader.Open(SpeechLayerData("activations.safetensors"));
        ITensorStore store = file;
        var x = store.Read("x");
        foreach (var (name, log) in new[] { ("one", false), ("two", true) })
        {
            var stored = new StoredLayers(store, device, trainable: true);
            using var snake = Snake.FromStored(stored, name, 6, log);
            using var folded = Snake.FromStored(new StoredLayers(store, device), name, 6, log);
            Check(snake.Beta is null == (name == "one") && snake.LogScale == log && snake.Channels == 6, snake.ToString());
            using var scope = new TensorScope();
            var input = Tensor.From(x, [2, 6, 13], device, requiresGrad: true);
            var output = snake.Forward(input);
            CloseRelative(store.Read(name + ".output"), output.ToArray(), 1e-5f, name);
            (output * Tensor.From(store.Read("weights"), [2, 6, 13], device)).Sum().Backward();
            CloseRelative(store.Read(name + ".grad.x"), input.Grad!.ToArray(), 1e-4f, $"{name}: the input's gradient");
            foreach (var p in stored.Trained)
            {
                CloseRelative(store.Read($"{name}.grad.{p.Name[(name.Length + 1)..]}"), p.Values(p.Tensor.Grad), 1e-4f, $"{p.Name}'s gradient");
            }

            using var noGrad = Autograd.NoGrad();
            var values = Tensor.From(x, [2, 6, 13], device);
            CloseRelative(output.ToArray(), folded.Forward(values).ToArray(), 1e-6f, $"{name}: folded for inference");
            Check(folded.Forward(values.Reshape(2, 6, 1, 13)).ToArray().AsSpan().SequenceEqual(folded.Forward(values).ToArray()), $"{name}: over [B, C, 1, T]");
            Check(folded.Forward(values.Narrow(0, 0, 1).Reshape(6, 13)).ToArray().AsSpan().SequenceEqual(folded.Forward(values).ToArray().AsSpan(0, 6 * 13)), $"{name}: over [C, T]");
        }

        using var fresh = new Snake(4, amounts: true, logScale: true, initial: 2f, device: device);
        Check(MathF.Abs(fresh.Alpha.ToArray()[0] - MathF.Log(2f)) < 1e-6f && fresh.Parameters().Count() == 2, "a new activation starts at the given frequency");
        ThrowsNaming<ArgumentException>(() => fresh.Forward(Tensor.Zeros([2, 3, 5], device)), "three channels", "[batch, 4, steps]");
    }

    internal static void CodeTablesReference(Device device)
    {
        using var file = SafeTensorsReader.Open(SpeechLayerData("tables.safetensors"));
        ITensorStore store = file;
        var cases = SpeechLayerCases("tables");
        int[] codes = Ints(cases["codes"]), written = Ints(cases["written"]);
        var stored = new StoredLayers(store, device);
        ResidualCodebooks Group(string name, int count) => ResidualCodebooks.FromTables([.. Enumerable.Range(0, count).Select(i => (ReadOnlyMemory<float>)store.Read($"{name}.tables.{i}"))], 6,
            device, stored.ProjectionLinear($"{name}.output", 6, 10), stored.ProjectionLinear($"{name}.input", 10, 6));
        using var tables = new SplitResidualCodebooks(Group("first", 2), Group("rest", 3));
        Check(tables.Codebooks == 5 && tables.Features == 10 && tables.Sizes.All(s => s == 16), tables.ToString());
        using var noGrad = Autograd.NoGrad();
        using var scope = new TensorScope();
        CloseRelative(store.Read("decoded"), tables.Decode(codes, 2).ToArray(), 1e-5f, "every table");
        int[] three = [.. codes.Where((_, i) => i % 5 < 3)];
        CloseRelative(store.Read("decoded3"), tables.Decode(three, 2, 3).ToArray(), 1e-5f, "the first three tables");
        var features = Tensor.From(store.Read("features"), [2, 10, 9], device);
        Check(tables.Encode(features).AsSpan().SequenceEqual(written), "the codes written");
        Check(tables.Encode(features, 3).AsSpan().SequenceEqual(written.Where((_, i) => i % 5 < 3).ToArray()), "the first three tables' codes written");
        Check(tables.Forward(Tensor.Ids(codes, [2, 9, 5], device: device)).ToArray().AsSpan().SequenceEqual(tables.Decode(codes, 2).ToArray()), "codes as a tensor");

        // Tables of different sizes, each with its own projection: the sum written out.
        var random = new Random(61);
        int[] sizes = [7, 4, 5];
        var rows = sizes.Select(s => RandomArray(random, s * 3)).ToArray();
        var projections = sizes.Select((_, i) => new Linear(3, 8, true, device, new Random(70 + i))).ToArray();
        using var projected = ResidualCodebooks.FromTables([.. rows.Select(r => (ReadOnlyMemory<float>)r)], 3, device, projections: projections);
        int[] own = [6, 0, 4, 2, 3, 1];                                           // two steps
        var expected = new float[8 * 2];
        for (int step = 0; step < 2; step++)
        {
            for (int k = 0; k < 3; k++)
            {
                var y = projections[k].Forward(Tensor.From(rows[k].AsSpan(own[step * 3 + k] * 3, 3), [1, 3], device)).ToArray();
                for (int f = 0; f < 8; f++)
                {
                    expected[f * 2 + step] += y[f];
                }
            }
        }

        CloseRelative(expected, projected.Decode(own, 1).ToArray(), 1e-5f, "projected tables");
        ThrowsNaming<ArgumentException>(() => projected.Decode([0, 4, 0], 1), "a code outside its table", "Code 4", "table 1", "0 to 3");
        ThrowsNaming<ArgumentException>(() => projected.Decode([0, 1], 1), "half a step", "whole steps of 3");
        ThrowsNaming<NotSupportedException>(() => projected.Encode(Tensor.Zeros([1, 3, 2], device)), "writing through projected tables", "project their rows");
        ThrowsNaming<ArgumentException>(() => _ = new ResidualCodebooks(Tensor.Zeros([5, 3], device), [2, 2]), "tables of another size", "[4, width]");
    }

    internal static void RecurrentContinues(Device device)
    {
        const int batch = 3, steps = 23, inputs = 5, hidden = 9;
        var x = RandomArray(new Random(81), batch * steps * inputs);
        foreach (bool gru in new[] { false, true })
        {
            foreach (int layers in new[] { 1, 2 })
            {
                using var layer = RecurrentLayer(gru, inputs, hidden, sequences: true, bidirectional: false, layers, device, 83);
                using var scope = new TensorScope();
                using (Autograd.NoGrad())
                {
                    var input = Tensor.From(x, [batch, steps, inputs], device);
                    var whole = layer.Forward(input).ToArray();
                    foreach (int[] pieces in new[] { [steps], [1, 22], [9, 1, 13], [4, 4, 4, 4, 4, 3], Enumerable.Repeat(1, steps).ToArray() })
                    {
                        CloseRelative(whole, Pieces(input, pieces, untouched: true).ToArray(), 1e-5f, $"{(gru ? "GRU" : "LSTM")}, {layers} layer(s), pieces of {string.Join("/", pieces)}");
                    }
                }

                // Recorded: the gradients reach the pieces before through the states.
                var expected = Grads(i => layer.Forward(i));
                foreach (int[] pieces in new[] { new[] { 9, 1, 13 }, [steps] })
                {
                    var actual = Grads(i => Pieces(i, pieces, untouched: false));
                    for (int p = 0; p < expected.Length; p++)
                    {
                        CloseRelative(expected[p], actual[p], 1e-4f, $"{(gru ? "GRU" : "LSTM")}, {layers} layer(s), pieces of {string.Join("/", pieces)}: gradient {p}");
                    }
                }

                Tensor Pieces(Tensor input, int[] pieces, bool untouched)
                {
                    var outputs = new List<Tensor>();
                    IReadOnlyList<Tensor>? states = null;
                    int at = 0;
                    foreach (int piece in pieces)
                    {
                        var before = untouched ? states?.Select(s => s.ToArray()).ToArray() : null;
                        var (output, after) = layer.Continue(input.Narrow(1, at, piece), states);
                        for (int s = 0; s < (before?.Length ?? 0); s++)
                        {
                            Check(states![s].ToArray().AsSpan().SequenceEqual(before![s]), "the states given are not written to");
                        }

                        Check(after.Length == layers * (gru ? 1 : 2) && output.Shape.SequenceEqual([batch, piece, hidden]), $"{after.Length} states, output {Tensor.FormatShape(output.Shape)}");
                        outputs.Add(output);
                        states = after;
                        at += piece;
                    }

                    return Tensor.Concat(outputs, 1);
                }

                float[][] Grads(Func<Tensor, Tensor> run)
                {
                    foreach (var p in layer.Parameters())
                    {
                        p.ZeroGrad();
                    }

                    var input = Tensor.From(x, [batch, steps, inputs], device, requiresGrad: true);
                    (run(input) * Tensor.From(RandomArray(new Random(85), batch * steps * hidden), [batch, steps, hidden], device)).Sum().Backward();
                    return [input.Grad!.ToArray(), .. layer.Parameters().Select(p => p.Grad!.ToArray())];
                }
            }
        }

        using var both = new LSTM(inputs, hidden, true, bidirectional: true, device: device);
        ThrowsNaming<NotSupportedException>(() => both.Continue(Tensor.Zeros([1, 1, inputs], device)), "a layer that reads backwards", "backwards");
        using var one = new GRU(inputs, hidden, device: device);
        ThrowsNaming<ArgumentException>(() => one.Continue(Tensor.Zeros([2, 1, inputs], device), one.ZeroStates(3)), "three rows of states for two", "[2, 9]", "[3, 9]");
    }

    internal static void SpeechLayersOnTheDevice(Device device)
    {
        if (device == Device.Cpu)
        {
            return;                                                              // the CPU is the host
        }

        var fallbacks = new HostFallbacks(device.Backend.Kind);
        using (Telemetry.Subscribe(fallbacks))
        {
            RelativeAttentionReference(device);
            ConformerReference(device);
            StyleNormReference(device);
            SnakeReference(device);
            CodeTablesReference(device);
        }

        Check(fallbacks.Events.Count == 0, $"on the host: {string.Join(", ", fallbacks.Events.Select(e => e.Operation))}");
    }
}
