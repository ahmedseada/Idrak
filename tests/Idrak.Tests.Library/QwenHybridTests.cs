// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Abstraction.Generation;
using Idrak.Models;

// The Qwen plug-in's hybrid decoder read from a GGUF file in llama.cpp's names and layouts (Idrak.Text.Plugins'
// "qwen35"): a tiny file of random weights, its logits against a float64 reference written from llama.cpp's graph of the
// family (its linear layers' convolution, L2 norms, decay, delta rule with key heads shared in turn, gated output norm;
// its attention layers' query with each head's gate, q/k norms, partial rotary embedding; its norms' gains as stored).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] QwenHybridGroup =
    [
        ("linear attention: a qwen35 GGUF file (fewer key heads than value heads, three linear layers then an attention layer, tied embeddings) read through the Qwen plug-in: its spec (the linear layers, the mixer's shape and steps, the key heads tiled, the gate in the query, the partial rotary embedding, the norms' offset), and its logits from the plain pass, the cached prompt and token-by-token steps against a float64 reference of llama.cpp's graph", QwenHybridGguf),
    ];

    // The tiny file's sizes: vocabulary, width, layers, attention heads, key/value heads, head dim, rotary dims, the linear
    // layers' key heads, value (state) heads, key and value dims, convolution width, feed-forward width.
    private const int QhV = 24, QhD = 32, QhL = 4, QhH = 4, QhKv = 2, QhHd = 16, QhRot = 8, QhNk = 2, QhNv = 4, QhDk = 8, QhDv = 8, QhConv = 4, QhFf = 48;

    private const double QhEps = 1e-6, QhTheta = 10000;

    internal static void QwenHybridGguf(Device device)
    {
        var random = new Random(35);
        var w = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var tensors = new List<(string Name, int Type, long[] Dimensions, byte[] Data)>();
        void Add(string name, float[] values, params int[] shape)
        {
            w[name] = values;
            tensors.Add((name, 0, [.. shape.Reverse().Select(d => (long)d)], MemoryMarshal.AsBytes(values.AsSpan()).ToArray()));
        }

        float[] Uniform(int count, double lo, double hi) => [.. Enumerable.Range(0, count).Select(_ => (float)(lo + (hi - lo) * random.NextDouble()))];
        float[] Matrix(int rows, int columns) => Uniform(rows * columns, -1 / Math.Sqrt(columns), 1 / Math.Sqrt(columns));
        float[] Gain(int count) => Uniform(count, 0.5, 1.5);

        int channels = 2 * QhNk * QhDk + QhNv * QhDv;
        Add("token_embd.weight", Uniform(QhV * QhD, -1, 1), QhV, QhD);
        Add("output_norm.weight", Gain(QhD), QhD);
        for (int l = 0; l < QhL; l++)
        {
            string b = $"blk.{l}";
            Add($"{b}.attn_norm.weight", Gain(QhD), QhD);
            Add($"{b}.post_attention_norm.weight", Gain(QhD), QhD);
            Add($"{b}.ffn_gate.weight", Matrix(QhFf, QhD), QhFf, QhD);
            Add($"{b}.ffn_up.weight", Matrix(QhFf, QhD), QhFf, QhD);
            Add($"{b}.ffn_down.weight", Matrix(QhD, QhFf), QhD, QhFf);
            if ((l + 1) % 4 != 0)
            {
                Add($"{b}.attn_qkv.weight", Matrix(channels, QhD), channels, QhD);
                Add($"{b}.attn_gate.weight", Matrix(QhNv * QhDv, QhD), QhNv * QhDv, QhD);
                Add($"{b}.ssm_alpha.weight", Matrix(QhNv, QhD), QhNv, QhD);
                Add($"{b}.ssm_beta.weight", Matrix(QhNv, QhD), QhNv, QhD);
                Add($"{b}.ssm_conv1d.weight", Uniform(channels * QhConv, -0.6, 0.6), channels, QhConv);
                Add($"{b}.ssm_dt.bias", Uniform(QhNv, -1, 1), QhNv);
                Add($"{b}.ssm_a", Uniform(QhNv, -1.5, -0.05), QhNv);
                Add($"{b}.ssm_norm.weight", Gain(QhDv), QhDv);
                Add($"{b}.ssm_out.weight", Matrix(QhD, QhNv * QhDv), QhD, QhNv * QhDv);
            }
            else
            {
                Add($"{b}.attn_q.weight", Matrix(2 * QhH * QhHd, QhD), 2 * QhH * QhHd, QhD);
                Add($"{b}.attn_k.weight", Matrix(QhKv * QhHd, QhD), QhKv * QhHd, QhD);
                Add($"{b}.attn_v.weight", Matrix(QhKv * QhHd, QhD), QhKv * QhHd, QhD);
                Add($"{b}.attn_q_norm.weight", Gain(QhHd), QhHd);
                Add($"{b}.attn_k_norm.weight", Gain(QhHd), QhHd);
                Add($"{b}.attn_output.weight", Matrix(QhD, QhH * QhHd), QhD, QhH * QhHd);
            }
        }

        const string arch = "qwen35";
        var metadata = new List<KeyValuePair<string, object>>
        {
            new("general.architecture", arch),
            new($"{arch}.embedding_length", (long)QhD), new($"{arch}.block_count", (long)QhL), new($"{arch}.feed_forward_length", (long)QhFf),
            new($"{arch}.attention.head_count", (long)QhH), new($"{arch}.attention.head_count_kv", (long)QhKv),
            new($"{arch}.attention.key_length", (long)QhHd), new($"{arch}.attention.value_length", (long)QhHd), new($"{arch}.context_length", 64L),
            new($"{arch}.attention.layer_norm_rms_epsilon", QhEps), new($"{arch}.rope.freq_base", QhTheta), new($"{arch}.rope.dimension_count", (long)QhRot),
            new($"{arch}.rope.dimension_sections", new long[] { 2, 1, 1, 0 }),
            new($"{arch}.ssm.conv_kernel", (long)QhConv), new($"{arch}.ssm.state_size", (long)QhDk), new($"{arch}.ssm.group_count", (long)QhNk),
            new($"{arch}.ssm.time_step_rank", (long)QhNv), new($"{arch}.ssm.inner_size", (long)(QhNv * QhDv)), new($"{arch}.full_attention_interval", 4L),
            new("tokenizer.ggml.model", "gpt2"),
            new("tokenizer.ggml.tokens", Enumerable.Range(0, QhV).Select(i => ((char)('a' + i)).ToString()).ToArray()),
            new("tokenizer.ggml.merges", Array.Empty<string>()),
        };

        string folder = Path.Combine(Path.GetTempPath(), "idrak-qwen35-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            string gguf = Path.Combine(folder, "model.gguf");
            WriteGguf(gguf, metadata, tensors);
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            using var model = PretrainedModel.Load(GgufModel.Prepare(gguf, Path.Combine(folder, "cache"), families), new PretrainedOptions { Device = device, Families = families });
            model.Network.Eval();

            // The spec the plug-in read from the file's keys.
            var spec = model.Spec;
            var m = spec.LinearMixer;
            Check((string?)model.Config["architectures"]?[0] == Idrak.Text.Plugins.Qwen.QwenPlugin.Qwen3_5ForCausalLM, "the file reads as Qwen3_5ForCausalLM");
            Check(m is not null && spec.LinearLayers is { } layers && layers.SequenceEqual([true, true, true, false]), "layers 0 to 2 are linear, layer 3 attention (every fourth)");
            Check(m!.Shape is { Heads: QhNv, KeyHeads: QhNk, ValueHeads: QhNv, KeyDim: QhDk, ValueDim: QhDv, Rule: "delta", Gate: "per-head", QueryKeyNorm: LinearQueryKeyNorm.L2 }
                  && m.ConvWidth == QhConv && m.KeyHeadSharing == LinearHeadSharing.Tiled && m.OutputNorm == LinearOutputNorm.GatedRms && m.Beta
                  && m.GateSteps.Select(s => s.Step).SequenceEqual(["add-bias", "softplus", "mul"]) && m.GateSteps[2].Tensor == "A",
                $"the mixer from the ssm keys: {m.ToJson().ToJsonString()}");
            Check(spec is { AttentionOutputGate: true, AttentionGateInQuery: true, QkNorm: true, NormOffset: 1f, TieEmbeddings: true } && spec.Rope?.RotaryDim == QhRot,
                $"the attention layer's gate in its query, q/k norms, the norms' offset, rotary dims {spec.Rope?.RotaryDim}, tied embeddings");
            var again = DecoderSpec.FromJson(spec.ToJson());
            Check(again.AttentionGateInQuery && again.LinearMixer?.KeyHeadSharing == LinearHeadSharing.Tiled && again.ToJson().ToJsonString() == spec.ToJson().ToJsonString(),
                "the spec round-trips JSON (the gate in the query, the key heads tiled)");

            int[] ids = [3, 17, 0, 9, 22, 5, 11, 2];
            var reference = QwenHybridReference(w, ids);
            using (Autograd.NoGrad())
            using (var scope = new TensorScope())
            {
                using var input = Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], device);
                var logits = model.Network.Forward(input).ToArray();
                QwenHybridCompare(logits, reference, 0, ids.Length, "the plain pass");
            }

            foreach (var (what, split) in new[] { ("the cached prompt", 0), ("a prompt of 3 then token by token", 3), ("token by token", 1) })
            {
                using var context = new DecodingContext(device, 1, 64);
                using var noGrad = Autograd.NoGrad();
                int done = 0;
                while (done < ids.Length)
                {
                    int count = split == 0 ? ids.Length : done == 0 ? split : 1;
                    using var scope = new TensorScope();
                    using var input = Tensor.From([.. ids[done..(done + count)].Select(i => (float)i)], [1, count], device);
                    QwenHybridCompare(model.Network.ForwardCached(input, context).ToArray(), reference, done, count, what);
                    done += count;
                }
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Positions [from, from + count) of Idrak's logits ([count, vocabulary]) against the reference's.
    private static void QwenHybridCompare(float[] logits, double[][] reference, int from, int count, string what)
    {
        Check(logits.Length == count * QhV, $"{what}: {logits.Length} logits for {count} positions of {QhV}");
        for (int t = 0; t < count; t++)
        {
            for (int v = 0; v < QhV; v++)
            {
                double expected = reference[from + t][v], got = logits[t * QhV + v];
                Check(Math.Abs(got - expected) <= 2e-3 * (1 + Math.Abs(expected)), $"{what}: position {from + t}, token {v}: {got}, the reference {expected:R}");
            }
        }
    }

    // llama.cpp's graph of a qwen35 file in float64, every position's logits: each layer's input RMS-normed by its stored
    // gain; a linear layer's qkv through the causal convolution (zeros before the first token) and SiLU, q and k L2-normed a
    // key head, β = sigmoid(b), g = softplus(a + dt) · ssm_a, state head h reading key head h mod the key heads (the state
    // decayed by e^g, then S += k ⊗ β(v − Sᵀk), out = Sᵀq / √dv), the output RMS-normed by ssm_norm and gated by SiLU(z);
    // an attention layer's query and gate side by side a head, q and k RMS-normed, the first rotary dims rotated in halves,
    // causal grouped attention scaled by 1/√headDim, gated by sigmoid; SiLU-gated feed-forward; tied head.
    private static double[][] QwenHybridReference(Dictionary<string, float[]> w, int[] ids)
    {
        int n = ids.Length, channels = 2 * QhNk * QhDk + QhNv * QhDv;
        double[] MatVec(string name, double[] x, int rows)
        {
            var m = w[name];
            int columns = x.Length;
            var y = new double[rows];
            for (int r = 0; r < rows; r++)
            {
                double sum = 0;
                for (int c = 0; c < columns; c++)
                {
                    sum += m[r * columns + c] * x[c];
                }

                y[r] = sum;
            }

            return y;
        }

        double[] Rms(ReadOnlySpan<double> x, float[] gain)
        {
            double mean = 0;
            foreach (double v in x)
            {
                mean += v * v;
            }

            double f = 1 / Math.Sqrt(mean / x.Length + QhEps);
            var y = new double[x.Length];
            for (int i = 0; i < x.Length; i++)
            {
                y[i] = x[i] * f * gain[i];
            }

            return y;
        }

        static double Silu(double x) => x / (1 + Math.Exp(-x));
        static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

        var hidden = new double[n][];
        for (int t = 0; t < n; t++)
        {
            hidden[t] = [.. w["token_embd.weight"].AsSpan(ids[t] * QhD, QhD).ToArray().Select(v => (double)v)];
        }

        for (int l = 0; l < QhL; l++)
        {
            string b = $"blk.{l}";
            var mixed = new double[n][];
            if ((l + 1) % 4 != 0)
            {
                var state = new double[QhNv, QhDk, QhDv];
                var window = new List<double[]>();
                for (int r = 0; r < QhConv - 1; r++)
                {
                    window.Add(new double[channels]);
                }

                for (int t = 0; t < n; t++)
                {
                    var a = Rms(hidden[t], w[$"{b}.attn_norm.weight"]);
                    window.Add(MatVec($"{b}.attn_qkv.weight", a, channels));
                    var conv = w[$"{b}.ssm_conv1d.weight"];
                    var c = new double[channels];
                    for (int ch = 0; ch < channels; ch++)
                    {
                        double sum = 0;
                        for (int j = 0; j < QhConv; j++)
                        {
                            sum += conv[ch * QhConv + j] * window[window.Count - QhConv + j][ch];
                        }

                        c[ch] = Silu(sum);
                    }

                    var z = MatVec($"{b}.attn_gate.weight", a, QhNv * QhDv);
                    var beta = MatVec($"{b}.ssm_beta.weight", a, QhNv);
                    var alpha = MatVec($"{b}.ssm_alpha.weight", a, QhNv);
                    double[] Normed(int at)
                    {
                        double sum = 0;
                        for (int i = 0; i < QhDk; i++)
                        {
                            sum += c[at + i] * c[at + i];
                        }

                        double f = 1 / Math.Sqrt(sum + QhEps);
                        return [.. Enumerable.Range(0, QhDk).Select(i => c[at + i] * f)];
                    }

                    var output = new double[QhNv * QhDv];
                    for (int h = 0; h < QhNv; h++)
                    {
                        int kh = h % QhNk;
                        var q = Normed(kh * QhDk);
                        var k = Normed(QhNk * QhDk + kh * QhDk);
                        double x = alpha[h] + w[$"{b}.ssm_dt.bias"][h];
                        double g = (Math.Max(x, 0) + Math.Log(1 + Math.Exp(-Math.Abs(x)))) * w[$"{b}.ssm_a"][h];
                        double decay = Math.Exp(g), strength = Sigmoid(beta[h]);
                        var o = new double[QhDv];
                        for (int v = 0; v < QhDv; v++)
                        {
                            double memory = 0;
                            for (int i = 0; i < QhDk; i++)
                            {
                                state[h, i, v] *= decay;
                                memory += state[h, i, v] * k[i];
                            }

                            double delta = (c[2 * QhNk * QhDk + h * QhDv + v] - memory) * strength;
                            double read = 0;
                            for (int i = 0; i < QhDk; i++)
                            {
                                state[h, i, v] += k[i] * delta;
                                read += state[h, i, v] * q[i];
                            }

                            o[v] = read / Math.Sqrt(QhDv);
                        }

                        var normed = Rms(o, w[$"{b}.ssm_norm.weight"]);
                        for (int v = 0; v < QhDv; v++)
                        {
                            output[h * QhDv + v] = normed[v] * Silu(z[h * QhDv + v]);
                        }
                    }

                    mixed[t] = MatVec($"{b}.ssm_out.weight", output, QhD);
                }
            }
            else
            {
                var keys = new double[n][][];
                var values = new double[n][];
                var queries = new double[n][][];
                var gates = new double[n][];
                for (int t = 0; t < n; t++)
                {
                    var a = Rms(hidden[t], w[$"{b}.attn_norm.weight"]);
                    var qg = MatVec($"{b}.attn_q.weight", a, 2 * QhH * QhHd);
                    var k = MatVec($"{b}.attn_k.weight", a, QhKv * QhHd);
                    values[t] = MatVec($"{b}.attn_v.weight", a, QhKv * QhHd);
                    double[] Rotated(double[] x)
                    {
                        var y = (double[])x.Clone();
                        for (int i = 0; i < QhRot / 2; i++)
                        {
                            double angle = t * Math.Pow(QhTheta, -2.0 * i / QhRot), cos = Math.Cos(angle), sin = Math.Sin(angle);
                            y[i] = x[i] * cos - x[i + QhRot / 2] * sin;
                            y[i + QhRot / 2] = x[i] * sin + x[i + QhRot / 2] * cos;
                        }

                        return y;
                    }

                    queries[t] = [.. Enumerable.Range(0, QhH).Select(h => Rotated(Rms(qg.AsSpan(h * 2 * QhHd, QhHd), w[$"{b}.attn_q_norm.weight"])))];
                    gates[t] = [.. Enumerable.Range(0, QhH).SelectMany(h => qg.AsSpan(h * 2 * QhHd + QhHd, QhHd).ToArray())];
                    keys[t] = [.. Enumerable.Range(0, QhKv).Select(j => Rotated(Rms(k.AsSpan(j * QhHd, QhHd), w[$"{b}.attn_k_norm.weight"])))];
                }

                for (int t = 0; t < n; t++)
                {
                    var heads = new double[QhH * QhHd];
                    for (int h = 0; h < QhH; h++)
                    {
                        int kv = h / (QhH / QhKv);
                        var scores = new double[t + 1];
                        for (int s = 0; s <= t; s++)
                        {
                            scores[s] = queries[t][h].Zip(keys[s][kv], (x, y) => x * y).Sum() / Math.Sqrt(QhHd);
                        }

                        double top = scores.Max(), total = scores.Sum(s => Math.Exp(s - top));
                        for (int d = 0; d < QhHd; d++)
                        {
                            double sum = 0;
                            for (int s = 0; s <= t; s++)
                            {
                                sum += Math.Exp(scores[s] - top) / total * values[s][kv * QhHd + d];
                            }

                            heads[h * QhHd + d] = sum * Sigmoid(gates[t][h * QhHd + d]);
                        }
                    }

                    mixed[t] = MatVec($"{b}.attn_output.weight", heads, QhD);
                }
            }

            for (int t = 0; t < n; t++)
            {
                var residual = hidden[t].Zip(mixed[t], (x, y) => x + y).ToArray();
                var f = Rms(residual, w[$"{b}.post_attention_norm.weight"]);
                var gate = MatVec($"{b}.ffn_gate.weight", f, QhFf);
                var up = MatVec($"{b}.ffn_up.weight", f, QhFf);
                var down = MatVec($"{b}.ffn_down.weight", [.. gate.Zip(up, (g, u) => Silu(g) * u)], QhD);
                hidden[t] = residual.Zip(down, (x, y) => x + y).ToArray();
            }
        }

        var logits = new double[n][];
        for (int t = 0; t < n; t++)
        {
            var final = Rms(hidden[t], w["output_norm.weight"]);
            logits[t] = MatVec("token_embd.weight", final, QhV);
        }

        return logits;
    }
}
