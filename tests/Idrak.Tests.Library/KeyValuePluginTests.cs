// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// Key/value cache formats defined outside the library: written with public operations, and attended over as they store
// them (masked products over the stored rows and their scales, no rescaled copy) by decoder and multi-head attention layers.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] KeyValuePluginGroup =
    [
        ("kv plugins: a decoder and a multi-head attention model decode token by token through a format of one's own like the float32 cache; a prompt at once too", KeyValuePluginDecoding),
        ("kv float16: every decoding and prompt lane over a float32 and a float16 cache, forced in turn, against the float64 reference (float32 arithmetic over the float32 cache; the float16 cache within its rounding's bound)", KeyValueHalfLanes),
        ("kv float16: the cache's writes round each key and value to nearest even as the CPU's conversion does, bit for bit (the write and the fused norm/rope pass): ties, subnormals, the largest float16 and the overflow past it, infinities, signed zeros, NaNs kept NaNs", KeyValueHalfWrites),
        ("kv float16: a cache the device would not hold (past the binding a Vulkan device's kernels take) is never chosen: auto takes float32, float16 asked for is refused when the layout is chosen, a batch past it decodes in float32; the float32 cache past one binding runs through the host", KeyValueHalfBinding),
        ("kv float16: every path besides the lanes reads the cache as stored (the span kernels, tiled and generic): causal ranges with a window, a cap and a position bias, image spans (two tables, grouped heads, a cap, an empty range), decoding at head sizes the lanes do not take (80 to 600), against the float64 reference", KeyValueHalfSpans),
        ("kv float16: the layers attend over a float16 cache as stored, token by token and a prompt at once, as over a float32 cache within its rounding: the multi-head attention layer, a decoder (windows and caps through the kernels and, with them off, the composed path; an image block in the prompt), and a position bias in both", KeyValueHalfLayers),
        ("kv cache: the CPU's decoding over runs of 64 positions (a key/value head's paired rows reading the keys once, the runs merged in order by their log-sum-exps) against the float64 reference within float32 arithmetic (1e-6 of the rms): positions on and around the runs' edges, one row a head and paired rows, two steps, a window with a soft-cap; the same bits run again and on one thread", CpuDecodeRuns),
    ];

    // The CPU's decoding attention over runs of positions (CpuBackend.DecodeRuns) against the float64 reference
    // (KeyValueHalfTests' Reference): positions on and around the runs' edges (a run's worth and fewer take the row path),
    // heads of one row and of 2, 3 and 6 rows (pairs, and a pair's odd row alone), two
    // steps, a window with a soft-cap; the same bits run again and with the CPU limited to one thread.
    internal static void CpuDecodeRuns(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            Skip($"the CPU's own attention (not on {device})");
            return;
        }

        const int Run = 64;
        var random = new Random(97);
        int cases = 0;
        double most = 0;
        foreach (var (dim, heads, rowsPerHead, steps, capacity, window, cap) in new[]
        {
            (64, 4, 1, 1, 5 * Run + 9, 0, 0f),
            (128, 2, 2, 1, 4 * Run, 0, 0f),
            (128, 3, 3, 1, 3 * Run + 5, 0, 0f),
            (128, 2, 6, 2, 3 * Run + 3, 0, 0f),
            (128, 8, 2, 1, 9 * Run, 3 * Run, 5f),
        })
        {
            int rows = heads * rowsPerHead;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap);
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, heads * capacity * dim, 1f), v = Spread(random, heads * capacity * dim, 2f);
            int[] edges = window > 0
                ? [Run, window - 1, window, window + Run, 2 * window + 1, capacity - 1]
                : [Run - 2, Run - 1, Run, Run + 1, 2 * Run - 1, 2 * Run, capacity - steps];
            using var noGrad = Autograd.NoGrad();
            using var tq = Tensor.From(q, [rows * dim], device);
            using var tk = Tensor.From(k, [heads * capacity * dim], device);
            using var tv = Tensor.From(v, [heads * capacity * dim], device);
            foreach (int position in edges.Where(p => p >= 0 && p + steps - 1 < capacity).Distinct().Order())
            {
                using var at = Tensor.From([(float)position], [1], device);
                float[] Attend()
                {
                    using var y = Tensor.Zeros([rows * dim], device);
                    backend.AttentionDecode(tq.Storage, tk.Storage, tv.Storage, at.Storage, y.Storage, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                    return y.ToArray();
                }

                string what = $"head size {dim}, {heads} heads × {rowsPerHead} rows, {steps} step(s), capacity {capacity}, position {position}"
                              + (window > 0 ? $", window {window}, soft-cap {cap}" : "");
                float[] got = Attend(), again = Attend();
                int threads = ComputeResources.MaxCpuThreads;
                float[] alone;
                ComputeResources.MaxCpuThreads = 1;
                try
                {
                    alone = Attend();
                }
                finally
                {
                    ComputeResources.MaxCpuThreads = threads;
                }

                Check(got.AsSpan().SequenceEqual(again), $"{what}: the same bits run again");
                Check(got.AsSpan().SequenceEqual(alone), $"{what}: the same bits on one thread");
                double own = RelativeRms(got, Reference(q, k, v, heads, rowsPerHead, steps, position, dim, scale, window, cap));
                Check(own <= 1e-6, $"{what}: {own:E2} from the float64 reference");
                most = Math.Max(most, own);
                cases++;
            }
        }

        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"  {cases} decoding cases over runs: at most {most:E2} of the rms from the float64 reference (bound 1e-6)"));
    }

    internal const string KeyValuePluginName = "test-kv-scaled";

    // Each cached row divided by its mean magnitude, the magnitude kept as the row's scale: device work only, from
    // public operations; attended over as stored, each scale applied to the scores and weights of its slot.
    internal sealed class ScaledLayout : KeyValueLayout, IScaledLayout
    {
        public int Writes { get; private set; }

        public int Attends { get; private set; }

        public override string Name => KeyValuePluginName;

        public override int RowWidth(int headDim) => headDim;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Writes++;
            WriteScaled(keys, cache.Keys, cache.KeyScales!, position);
            WriteScaled(values, cache.Values, cache.ValueScales!, position);
        }

        private static void WriteScaled(Tensor source, Tensor rows, Tensor scales, Tensor position)
        {
            int n = source.Shape[0], steps = source.Shape[1], dim = source.Shape[2];
            var scale = source.Abs().Mean(2, keepDim: true) + 1e-6f;              // [n, steps, 1]
            var inverse = (scale.Log() * -1f).Exp().Reshape(n * steps, 1);
            WriteRows(source * Widen(inverse, dim).Reshape(n, steps, dim), rows, position);
            WriteRows(scale, scales.Reshape(n, scales.Shape[1], 1), position);
        }

        // [r, 1] → [r, dim], each row's value repeated along it (a product with a row of ones).
        private static Tensor Widen(Tensor column, int dim)
        {
            using var ones = Tensor.Ones([1, dim], column.Device);
            return column.MatMul(ones);
        }

        // softmax(scale · (q · r_c) · k_c + mask) over the stored rows r_c and their scales, then Σ_c w_c · v_c · r_c: each
        // score times its key's scale, each weight times its value's scale before the product with the stored rows.
        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            Attends++;
            int n = cache.Keys.Shape[0], capacity = cache.Keys.Shape[1], queries = q.Shape[1];
            var scores = q.MatMul(cache.Keys, transposeB: true) * Slots(cache.KeyScales!, n, queries, capacity);
            var weights = scores.ScaleMaskSoftmax(scale, context.MaskOf(cache)) * Slots(cache.ValueScales!, n, queries, capacity);
            return weights.MatMul(cache.Values);
        }

        // Scales [n, capacity] over [n, queries, capacity]: each slot's scale down its column (a broadcast view).
        private static Tensor Slots(Tensor scales, int n, int queries, int capacity) => scales.Reshape(n, 1, capacity).Expand(n, queries, capacity);
    }

    internal static void KeyValuePluginDecoding(Device device)
    {
        var layout = new ScaledLayout();
        float[][] Decode(Sequential model, IKeyValueLayout cacheLayout, int[] ids, int vocabulary, bool prompt)
        {
            using var context = new DecodingContext(device, 1, 16, cacheLayout);
            var steps = new List<float[]>();
            using (Autograd.NoGrad())
            {
                if (prompt)
                {
                    using var scope = new TensorScope();
                    var all = model.ForwardCached(Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], device), context).ToArray();
                    for (int i = 0; i < ids.Length; i++)
                    {
                        steps.Add(all[(i * vocabulary)..((i + 1) * vocabulary)]);
                    }
                }
                else
                {
                    foreach (int id in ids)
                    {
                        using var scope = new TensorScope();
                        steps.Add(model.ForwardCached(Tensor.From([id], [1, 1], device), context).ToArray()[^vocabulary..]);
                    }
                }
            }

            return [.. steps];
        }

        var float32 = KeyValueLayouts.For(KeyValueFormat.Float32);
        int[] ids = [1, 5, 3, 7, 2, 9, 4, 8, 6, 10];
        using var decoder = SmallSpec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device });
        var (attentionModel, tokenizer) = TinyLanguageModel(device);
        foreach (var (name, model, vocabulary) in new[] { ("decoder", decoder, SmallSpec.Vocabulary), ("multi-head attention", attentionModel, tokenizer.VocabularySize) })
        {
            foreach (bool prompt in new[] { false, true })
            {
                int writes = layout.Writes, attends = layout.Attends;
                var reference = Decode(model, float32, ids, vocabulary, prompt);
                var actual = Decode(model, layout, ids, vocabulary, prompt);
                Check(layout.Writes > writes && layout.Attends > attends, $"{name}: written and attended through the layout");
                for (int i = 0; i < ids.Length; i++)
                {
                    AssertClose(reference[i], actual[i], 1e-3f, $"{name}, {(prompt ? "prompt" : "token by token")}, position {i}");
                }
            }
        }
    }

}
