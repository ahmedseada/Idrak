// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;

// A decoder of registered parts written out with loops over one sequence, in double: what DecoderPartTests.cs checks the
// library's layers against.
internal abstract partial class Tests
{
    private static double SigmoidOf(double x) => 1 / (1 + Math.Exp(-x));

    private static double SiluOf(double x) => x * SigmoidOf(x);

    private static float[] PartsReference(DecoderSpec s, PartWeights w, int[] ids)
    {
        int length = ids.Length, dim = s.Dim, hd = s.HeadDim;
        bool hyper = s.Residual?.Type == "hyper";
        int streams = hyper ? s.Residual!.Int("streams") : 1, width = streams * dim;
        double[] Map(double[] x, string name, int outputs)
        {
            float[] m = w.Values[name];
            var y = new double[outputs];
            for (int i = 0; i < x.Length; i++)
            {
                for (int j = 0; j < outputs; j++)
                {
                    y[j] += x[i] * m[i * outputs + j];
                }
            }

            return y;
        }

        // Each run of `size` values over its root mean square, times the gain of its values.
        double[] Norm(double[] x, string name, int size, double? offset = null)
        {
            float[] gain = w.Values[name];
            var y = new double[x.Length];
            for (int g = 0; g < x.Length; g += size)
            {
                double mean = x.AsSpan(g, size).ToArray().Average(v => v * v);
                for (int i = 0; i < size; i++)
                {
                    y[g + i] = x[g + i] / Math.Sqrt(mean + s.NormEpsilon) * (gain[(g + i) % gain.Length] + (offset ?? s.NormOffset));
                }
            }

            return y;
        }

        double[] Read(double[] flow, string name, out double[]? shares)
        {
            shares = null;
            return hyper ? Mixed(flow, $"{name}_mix", out shares, inject: true) : Norm(flow, $"{name}_norm.weight", dim);
        }

        double[] Mixed(double[] flow, string name, out double[]? shares, bool inject)
        {
            var normed = Norm(flow, $"{name}.norm", dim);
            var down = Map(normed, $"{name}.down.weight", s.Residual!.Int("rank")).Select(v => SiluOf(v / streams)).ToArray();
            var up = Map(down, $"{name}.up.weight", width);
            shares = inject ? [.. Map(normed, $"{name}.inject.weight", streams).Select(v => 2 * SigmoidOf(v / streams))] : null;
            var mixed = new double[dim];
            for (int i = 0; i < width; i++)
            {
                mixed[i % dim] += SigmoidOf(up[i]) * normed[i] / streams;
            }

            return mixed;
        }

        double[] Add(double[] flow, double[] branch, double[]? shares) => [.. flow.Select((v, i) => v + branch[i % dim] * (shares?[i / dim] ?? 1))];

        void Rotate(double[] x, int offset, int position)
        {
            var freq = s.Rope!.Scaled(hd).Frequencies;
            int half = freq.Length;
            for (int i = 0; i < half; i++)
            {
                double c = Math.Cos(position * freq[i]), sn = Math.Sin(position * freq[i]), a = x[offset + i], b = x[offset + i + half];
                (x[offset + i], x[offset + i + half]) = (a * c - b * sn, b * c + a * sn);
            }
        }

        // x convolved over time channel by channel, zeros before the first position, through SiLU.
        double[][] Convolved(double[][] x, string name, int dilation)
        {
            float[] taps = w.Values[name];
            int channels = x[0].Length, kernel = taps.Length / channels;
            return [.. x.Select((_, t) => Enumerable.Range(0, channels).Select(c =>
            {
                double sum = 0;
                for (int j = 0; j < kernel; j++)
                {
                    int at = t - (kernel - 1 - j) * dilation;
                    sum += at >= 0 ? taps[j * channels + c] * x[at][c] : 0;
                }

                return SiluOf(sum);
            }).ToArray())];
        }

        double[][] Mix(double[][] x, string p)
        {
            var part = s.SequenceMixer!;
            int heads = part.Int("heads"), keyHeads = part.Int("keyHeads"), keyDim = part.Int("keyDim"), valueDim = part.Int("valueDim"), keys = keyHeads * keyDim;
            bool silu = part.Text("gate", "silu") == "silu";
            var mixed = Convolved([.. x.Select(r => Map(r, $"{p}.qkv.weight", 2 * keys + heads * valueDim))], $"{p}.taps", 1);
            double[] Unit(double[] row, int from)
            {
                var v = row.AsSpan(from, keyDim).ToArray();
                double size = Math.Sqrt(v.Sum(a => a * a) + 1e-6);
                return [.. v.Select(a => a / size)];
            }

            var memory = new double[heads, keyDim, valueDim];
            var outputs = new double[length][];
            for (int t = 0; t < length; t++)
            {
                double[] rate = Map(x[t], $"{p}.b.weight", heads), decay = Map(x[t], $"{p}.a.weight", heads), gate = Map(x[t], $"{p}.z.weight", heads * valueDim);
                var read = new double[heads * valueDim];
                for (int h = 0; h < heads; h++)
                {
                    int shared = h / (heads / keyHeads);
                    var q = Unit(mixed[t], shared * keyDim).Select(v => v / Math.Sqrt(keyDim)).ToArray();
                    var k = Unit(mixed[t], keys + shared * keyDim);
                    double a = Math.Exp(-Math.Exp(w.Values[$"{p}.a_log"][h]) * Math.Log(1 + Math.Exp(decay[h] + w.Values[$"{p}.dt"][h]))), b = SigmoidOf(rate[h]);
                    for (int j = 0; j < valueDim; j++)
                    {
                        double held = 0;
                        for (int i = 0; i < keyDim; i++)
                        {
                            memory[h, i, j] *= a;
                            held += k[i] * memory[h, i, j];
                        }

                        for (int i = 0; i < keyDim; i++)
                        {
                            memory[h, i, j] += k[i] * b * (mixed[t][2 * keys + h * valueDim + j] - held);
                            read[h * valueDim + j] += q[i] * memory[h, i, j];
                        }
                    }
                }

                read = Norm(read, $"{p}.norm", valueDim, offset: 0);
                outputs[t] = Map([.. read.Select((v, i) => v * (silu ? SiluOf(gate[i]) : SigmoidOf(gate[i])))], $"{p}.o.weight", dim);
            }

            return outputs;
        }

        // Whether query t reads position c: the runs its selector's heads score best, and the unfinished one.
        bool[][] Choices(double[][] x, string p)
        {
            var part = s.KeySelector!;
            int heads = part.Int("heads"), size = part.Int("dim"), ratio = part.Int("ratio"), runs = part.Int("budget") / ratio;
            var projected = x.Select(r => Map(r, $"{p}.qk.weight", (heads + 1) * size)).ToArray();
            var keys = Enumerable.Range(0, length / ratio).Select(r =>
            {
                var mean = Enumerable.Range(0, size).Select(d => Enumerable.Range(0, ratio).Average(i => projected[r * ratio + i][heads * size + d])).ToArray();
                mean = Norm(mean, $"{p}.k_norm.weight", size);
                Rotate(mean, 0, r * ratio);
                return mean;
            }).ToArray();
            return [.. Enumerable.Range(0, length).Select(t =>
            {
                var q = Norm(projected[t][..(heads * size)], $"{p}.q_norm.weight", size);
                for (int h = 0; h < heads; h++)
                {
                    Rotate(q, h * size, t);
                }

                int complete = (t + 1) / ratio;
                var best = Enumerable.Range(0, complete)
                    .OrderByDescending(r => (float)Enumerable.Range(0, heads).Sum(h => Math.Max(0, Enumerable.Range(0, size).Sum(d => q[h * size + d] * keys[r][d])))).Take(runs).ToHashSet();
                return Enumerable.Range(0, length).Select(c => c <= t && (c / ratio >= complete || best.Contains(c / ratio))).ToArray();
            })];
        }

        double[][] Attend(double[][] x, string p)
        {
            int heads = s.Heads, kv = s.KvHeads;
            double[][] Heads(string name, int count, bool rotated) => [.. x.Select((r, t) =>
            {
                var y = Map(r, $"{p}.{name}.weight", count * hd);
                if (rotated)
                {
                    y = s.QkNorm ? Norm(y, $"{p}.{name}_norm.weight", hd) : y;
                    for (int h = 0; h < count; h++)
                    {
                        Rotate(y, h * hd, t);
                    }
                }

                return y;
            })];
            var (q, k, v) = (Heads("q", heads, true), Heads("k", kv, true), Heads("v", kv, false));
            var reads = s.KeySelector is null ? null : Choices(x, $"{p}.select");
            return [.. x.Select((r, t) =>
            {
                var context = new double[heads * hd];
                for (int h = 0; h < heads; h++)
                {
                    int shared = h / (heads / kv);
                    var seen = Enumerable.Range(0, t + 1).Where(c => reads is null || reads[t][c]).ToArray();
                    var scores = seen.Select(c => Enumerable.Range(0, hd).Sum(d => q[t][h * hd + d] * k[c][shared * hd + d]) / Math.Sqrt(hd)).ToArray();
                    double most = scores.Max(), total = scores.Sum(a => Math.Exp(a - most));
                    for (int i = 0; i < seen.Length; i++)
                    {
                        for (int d = 0; d < hd; d++)
                        {
                            context[h * hd + d] += Math.Exp(scores[i] - most) / total * v[seen[i]][shared * hd + d];
                        }
                    }
                }

                if (s.AttentionGate)
                {
                    var gate = Map(r, $"{p}.g.weight", heads * hd);
                    context = [.. context.Select((c, i) => c * SigmoidOf(gate[i]))];
                }

                return Map(context, $"{p}.o.weight", dim);
            })];
        }

        double[][] Recall(double[][] flow, string p, int layer)
        {
            var part = s.TokenMemory!;
            int size = part.Int("width"), longest = part.Int("longest"), parts = part.Int("parts");
            var ngrams = new HashedNgrams(s.Vocabulary, longest, part.Int("headsPerRun"), part.Int("rows"), part.Int("multiple"), part.Int("seed"),
                Enumerable.Range(0, layer).Count(s.HasTokenMemory), part.Int("end"));
            int heads = ngrams.Heads, columns = size / heads, partRows = (int)(ngrams.Rows / parts);
            var rows = new long[length * heads];
            ngrams.RowsOf([.. Enumerable.Repeat(ngrams.End, longest - 1), .. ids], rows);
            var taken = flow.Select((r, t) =>
            {
                double[] vector = [.. Enumerable.Range(0, size).Select(i =>
                {
                    long row = rows[t * heads + i / columns];
                    return (double)w.Values[$"{p}.table.{row / partRows}.weight"][row % partRows * columns + i % columns];
                })];
                double[] key = Norm(Map(vector, $"{p}.key.weight", width), $"{p}.key_norm", dim), value = Map(vector, $"{p}.value.weight", dim), query = Norm(r, $"{p}.flow_norm", dim);
                return Enumerable.Range(0, width).Select(i =>
                {
                    double agreement = Enumerable.Range(0, dim).Sum(d => key[i / dim * dim + d] * query[i / dim * dim + d]) / Math.Sqrt(dim);
                    return SigmoidOf(Math.Sign(agreement) * Math.Sqrt(Math.Max(Math.Abs(agreement), 1e-6))) * value[i % dim];
                }).ToArray();
            }).ToArray();
            var earlier = Convolved([.. taken.Select(r => Norm(r, $"{p}.taps_norm", dim))], $"{p}.taps", longest);
            return [.. taken.Select((r, t) => r.Select((v, i) => v + earlier[t][i]).ToArray())];
        }

        var flow = ids.Select(id => Enumerable.Range(0, width).Select(i => (double)w.Values["embed.weight"][id * dim + i % dim]).ToArray()).ToArray();
        for (int layer = 0; layer < s.Layers; layer++)
        {
            string p = $"layers.{layer}";
            if (s.HasTokenMemory(layer))
            {
                var recalled = Recall(flow, $"{p}.memory", layer);
                flow = [.. flow.Select((r, t) => r.Select((v, i) => v + recalled[t][i]).ToArray())];
            }

            var shares = new double[]?[length];
            var read = flow.Select((r, t) => Read(r, $"{p}.attn", out shares[t])).ToArray();
            var mixed = s.IsMixerLayer(layer) ? Mix(read, $"{p}.mixer") : Attend(read, $"{p}.attn");
            flow = [.. flow.Select((r, t) => Add(r, mixed[t], shares[t]))];
            flow = [.. flow.Select(r =>
            {
                var x = Read(r, $"{p}.mlp", out var share);
                double[] gate = Map(x, $"{p}.mlp.gate.weight", s.FfDim), up = Map(x, $"{p}.mlp.up.weight", s.FfDim);
                return Add(r, Map([.. up.Select((v, i) => v * SiluOf(gate[i]))], $"{p}.mlp.down.weight", dim), share);
            })];
        }

        return [.. flow.SelectMany(r => Map(hyper ? Mixed(r, "leave", out _, inject: false) : Norm(r, "norm.weight", dim), "head.weight", s.Vocabulary)).Select(v => (float)v)];
    }
}
