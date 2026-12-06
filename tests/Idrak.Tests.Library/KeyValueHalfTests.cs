// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Generation;
using Idrak.Gpu.Cuda;

// The float16 key/value cache and the attention lanes, each lane forced in turn against a float64 reference: over a
// float32 cache within float32 arithmetic, over a float16 cache within the kernel's own arithmetic of the cache as stored
// and within the float16 rounding's bound of the keys and values as given.
internal abstract partial class Tests
{
    // Decoding lanes (lane · 128 + splits): 0 attention_decode_f32; 1 the tensor cores in one kernel (one block or a
    // cluster); 2 the tensor cores' parts and the combine; 3 SIMT.
    private static readonly int[] FloatDecodeLanes = [0, 384 + 1, 384 + 3, 384 + 8];
    private static readonly int[] HalfDecodeLanes = [128 + 1, 128 + 2, 128 + 4, 128 + 8, 256 + 2, 256 + 3, 256 + 16, 384 + 1, 384 + 4];

    internal static void KeyValueHalfLanes(Device device)
    {
        Check(KeyValueLayouts.Chosen(KeyValueLayouts.For(KeyValueFormat.Auto), []) == KeyValueLayouts.For(KeyValueFormat.Float32),
            "auto with no layers to judge caches float32");
        Check(KeyValueLayouts.FormatOf(KeyValueLayouts.For(KeyValueFormat.Float16)) == KeyValueFormat.Float16, "the float16 layout's format");
        if (!device.Backend.SupportsHalfKeyValues(128))
        {
            Skip($"{device} holds no float16 key/value cache");
        }

        var random = new Random(11);
        var lines = new List<string>();
        foreach (int dim in new[] { 64, 128 })
        {
            foreach (var (rowsPerHead, steps) in new[] { (2, 1), (9, 1), (6, 3) })
            {
                const int heads = 2, filled = 700, capacity = 1024;
                float scale = 1f / MathF.Sqrt(dim);
                float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([filled - steps + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, filled - steps, dim, scale);
                    double[] given = Reference(q, k, v, heads, rowsPerHead, steps, filled - steps, dim, scale);
                    foreach (int lane in half ? HalfDecodeLanes : FloatDecodeLanes)
                    {
                        CudaBackend.ForcedDecodeLane = lane;
                        try
                        {
                            if (!Offers(qt, cache, position, steps, scale, half))
                            {
                                lines.Add($"decode {format} dim {dim} rows {rowsPerHead} steps {steps} lane {lane}: not offered here");
                                continue;
                            }

                            using var y = half ? Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale) : Tensor.AttentionDecode(qt, cache, position, steps, scale);
                            float[] got = y.ToArray();
                            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
                            lines.Add($"decode {format} dim {dim} rows {rowsPerHead} steps {steps} lane {lane}: {own:E2} (stored), {total:E2} (given)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"decoding lane {lane} over a {format} cache (dim {dim}, {rowsPerHead} rows a head, {steps} steps): {own:E2} from the float64 reference over the cache as stored");
                            Check(!half || total <= 6e-4, $"decoding lane {lane} over a float16 cache: {total:E2} from the float64 reference over the keys and values as given");
                        }
                        finally
                        {
                            CudaBackend.ForcedDecodeLane = null;
                        }
                    }
                }
            }

            // A window of 100 positions and capped scores (cap 3): the SIMT lanes and attention_decode_f32.
            {
                const int heads = 2, rowsPerHead = 4, steps = 2, filled = 300, capacity = 512, window = 100;
                const float cap = 3f;
                float scale = 1f / MathF.Sqrt(dim);
                var variant = new AttentionVariant(window, cap);
                float[] q = Spread(random, heads * rowsPerHead * dim, 2f), k = Spread(random, heads * filled * dim, 2f), v = Spread(random, heads * filled * dim, 1f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([filled - steps + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, filled - steps, dim, scale, window, cap);
                    foreach (int lane in half ? new[] { 384 + 1, 384 + 4 } : new[] { 0, 384 + 1, 384 + 4 })
                    {
                        CudaBackend.ForcedDecodeLane = lane;
                        try
                        {
                            using var y = half ? Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale, variant) : Tensor.AttentionDecode(qt, cache, position, steps, scale, variant);
                            double own = RelativeRms(y.ToArray(), stored);
                            lines.Add($"decode {format} dim {dim} window {window} cap {cap} lane {lane}: {own:E2} (stored)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"decoding lane {lane} over a {format} cache with a window and capped scores (dim {dim}): {own:E2} from the float64 reference");
                        }
                        finally
                        {
                            CudaBackend.ForcedDecodeLane = null;
                        }
                    }
                }
            }

            // Prompts: 40 steps after 17 positions, two query heads a cache head.
            {
                const int heads = 2, before = 17, steps = 40, group = 2, capacity = 64;
                int rowsPerHead = group * steps, filled = before + steps;
                float scale = 1f / MathF.Sqrt(dim);
                float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([before + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, before, dim, scale);
                    double[] given = Reference(q, k, v, heads, rowsPerHead, steps, before, dim, scale);
                    foreach (int lane in half ? new[] { 1 } : new[] { 0, 1 })
                    {
                        CudaBackend.ForcedPromptLane = lane;
                        try
                        {
                            using var y = half ? Tensor.AttentionTiledHalf(qt, cache, position, steps, scale) : Tensor.AttentionTiled(qt, cache.Keys, cache.Values, position, steps, scale);
                            if (y is null)
                            {
                                lines.Add($"prompt {format} dim {dim} lane {lane}: no tiled pass here (the cache expanded to float32 instead)");
                                continue;
                            }

                            float[] got = y.ToArray();
                            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
                            lines.Add($"prompt {format} dim {dim} lane {lane}: {own:E2} (stored), {total:E2} (given)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"prompt lane {lane} over a {format} cache (dim {dim}): {own:E2} from the float64 reference over the cache as stored");
                            Check(!half || total <= 6e-4, $"prompt lane {lane} over a float16 cache: {total:E2} from the float64 reference over the keys and values as given");
                        }
                        finally
                        {
                            CudaBackend.ForcedPromptLane = null;
                        }
                    }
                }
            }
        }

        // The lanes' writers that round x for the product after them (the proof's XRounding writers 6 to 11), each type's
        // digits: the codes, block scales and chunk sums of the product's own rounding of the writer's outputs, bit for bit.
        int ran = 0;
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (device.Backend.XRoundingWriters(type.Description) < 12)
            {
                continue;
            }

            for (int writer = 6; writer < 12; writer++)
            {
                var run = device.Backend.XRoundingWriter(writer, type.Description, new Random(writer));
                if (run is null)
                {
                    lines.Add($"x rounding {type.Name} writer {writer}: no such lane here");
                    continue;
                }

                bool same = run.Codes.AsSpan().SequenceEqual(run.OwnCodes) && run.Scales.AsSpan().SequenceEqual(run.OwnScales) && run.Sums.AsSpan().SequenceEqual(run.OwnSums);
                lines.Add($"x rounding {type.Name} writer {writer} ({run.Name}, {run.Digits} digit(s)): {(same ? "bit for bit" : "DIFFERS")}");
                Check(same, $"{run.Name} ({type.Name}, {run.Digits} digit(s)) rounds x as the product does");
                ran++;
            }
        }

        lines.Add($"x rounding: {ran} writer runs");

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.WriteAllLines(path, lines);
        }
    }

    // Whether the forced decoding lane is offered for this shape (a cluster the device runs, a split count the capacity takes).
    private static bool Offers(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, bool half)
    {
        try
        {
            using var y = half ? Tensor.AttentionDecodeHalf(q, cache, position, steps, scale) : Tensor.AttentionDecode(q, cache, position, steps, scale);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private static float[] Spread(Random random, int length, float spread)
    {
        var values = new float[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = (float)((random.NextDouble() * 2 - 1) * spread);
        }

        return values;
    }

    // The values as a float16 cache holds them.
    private static float[] Halved(float[] values) => [.. values.Select(x => (float)(Half)x)];

    // Attention in float64: row r of head h (step r % steps) over positions [0, before + r % steps], with a window from
    // its last position back, scores capped to cap · tanh(s / cap).
    private static double[] Reference(float[] q, float[] k, float[] v, int heads, int rowsPerHead, int steps, int before, int dim, float scale,
        int window = 0, float cap = 0f)
    {
        int filled = k.Length / (heads * dim);
        var y = new double[heads * rowsPerHead * dim];
        var weights = new double[filled];
        for (int h = 0; h < heads; h++)
        {
            for (int r = 0; r < rowsPerHead; r++)
            {
                int limit = before + r % steps + 1, row = h * rowsPerHead + r, first = window > 0 && limit > window ? limit - window : 0;
                double top = double.NegativeInfinity;
                for (int p = first; p < limit; p++)
                {
                    double s = 0;
                    for (int d = 0; d < dim; d++)
                    {
                        s += (double)q[row * dim + d] * k[(h * filled + p) * dim + d];
                    }

                    weights[p] = cap > 0 ? cap * Math.Tanh(s * scale / cap) : s * scale;
                    top = Math.Max(top, weights[p]);
                }

                double sum = 0;
                for (int p = first; p < limit; p++)
                {
                    weights[p] = Math.Exp(weights[p] - top);
                    sum += weights[p];
                }

                for (int p = first; p < limit; p++)
                {
                    double w = weights[p] / sum;
                    for (int d = 0; d < dim; d++)
                    {
                        y[row * dim + d] += w * v[(h * filled + p) * dim + d];
                    }
                }
            }
        }

        return y;
    }

    private static double RelativeRms(float[] got, double[] expected)
    {
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += (got[i] - expected[i]) * (got[i] - expected[i]);
            norm += expected[i] * expected[i];
        }

        return Math.Sqrt(error / Math.Max(norm, double.Epsilon));
    }
}
