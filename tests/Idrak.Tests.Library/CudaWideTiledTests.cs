// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Gpu.Cuda;

// CUDA's tiled prompt attention past the flash kernel's head sizes (CudaBackend.Inference.cs TiledSpans, the float16
// cache's AttentionTiledHalf): over float32 and float16 caches, on the span kernels with each row's causal range from the
// position, against the float64 reference of KeyValueHalfTests.cs.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CudaWideTiledGroup =
    [
        ("cuda tiled attention: heads past 128 (136, 160, 200 and 256, those this device's span kernels hold) over float32 and float16 caches (prompt pieces after 0 and 21 positions in a cache with room to spare, one and two query heads a cache head, plain and with a window of 20 and a cap of 3) run on CUDA's own kernels, no host call, within float32's rounding of the float64 reference over the cache as stored (1e-6 of the relative RMS, 1e-5 over a float16 cache); a float32 pass's log-sum-exp the reference's", CudaWideTiled),
    ];

    internal static void CudaWideTiled(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"CUDA's own kernels (not on {device})");
            return;
        }

        var random = new Random(71);
        int most = cuda.Capabilities.TiledAttentionHeadDim, runs = 0;
        double worst = 0;
        var lines = new List<string>();
        long before = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda);
        foreach (int dim in (int[])[136, 160, 200, 256])
        {
            if (dim > most)
            {
                lines.Add($"head {dim}: past this device's span kernels ({most})");
                continue;
            }

            foreach (var (offset, steps, group) in new[] { (0, 37, 1), (21, 40, 2) })
            {
                const int heads = 2;
                int rowsPerHead = group * steps, filled = offset + steps, capacity = filled + 23;
                float scale = 1f / MathF.Sqrt(dim);
                float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([offset + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    float[] ks = half ? Halved(k) : k, vs = half ? Halved(v) : v;
                    foreach (var variant in new[] { default(AttentionVariant), new AttentionVariant(20, 3f) })
                    {
                        double[] reference = Reference(q, ks, vs, heads, rowsPerHead, steps, offset, dim, scale, variant.Window, variant.Softcap);
                        using var y = half ? Tensor.AttentionTiledHalf(qt, cache, position, steps, scale, variant) : Tensor.AttentionTiled(qt, cache.Keys, cache.Values, position, steps, scale, variant);
                        string what = $"head {dim}, {format} cache, {steps} steps after {offset}, {group} query heads a cache head{(variant.Window > 0 ? ", a window of 20 and a cap of 3" : "")}";
                        Check(y is not null, $"{what}: CUDA's tiled pass takes it");
                        if (y is null)
                        {
                            continue;
                        }

                        double error = RelativeRms(y.ToArray(), reference);
                        worst = Math.Max(worst, error / (half ? 1e-5 : 1e-6));
                        Check(error <= (half ? 1e-5 : 1e-6), $"{what}: {error:E2} from the float64 reference over the cache as stored");
                        runs++;
                    }
                }

                // The float32 pass's log-sum-exp (a training pass's): each row's natural log of Σ exp(scaled score).
                using var keys = Tensor.From([.. Enumerable.Range(0, heads).SelectMany(h => k.AsSpan(h * filled * dim, filled * dim).ToArray().Concat(new float[(capacity - filled) * dim]))],
                    [heads, capacity, dim], device);
                using var values = Tensor.From([.. Enumerable.Range(0, heads).SelectMany(h => v.AsSpan(h * filled * dim, filled * dim).ToArray().Concat(new float[(capacity - filled) * dim]))],
                    [heads, capacity, dim], device);
                using var output = Tensor.Empty([heads, rowsPerHead, dim], device);
                using var lse = Tensor.Empty([heads, rowsPerHead], device);
                cuda.AttentionTiled(qt.Storage, keys.Storage, values.Storage, position.Storage, output.Storage, lse.Storage, heads, rowsPerHead, steps, capacity, dim, scale);
                double[] expected = ReferenceLogSumExp(q, k, heads, rowsPerHead, steps, offset, dim, scale);
                float[] got = lse.ToArray();
                double off = Enumerable.Range(0, got.Length).Max(i => Math.Abs(got[i] - expected[i]) / Math.Max(1, Math.Abs(expected[i])));
                Check(off <= 1e-5, $"head {dim}, {steps} steps after {offset}: the log-sum-exp {off:E2} from the reference's");
                runs++;
            }
        }

        long hosted = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda) - before;
        Check(hosted == 0, $"{device}: CUDA's own kernels ran ({hosted} operations taken by the host)");
        Console.WriteLine($"    {device}: {runs} tiled passes past 128 within their bounds (the largest error {worst:P1} of its bound){(lines.Count > 0 ? "; " + string.Join("; ", lines) : "")}");
    }

    // Each row's log-sum-exp in float64: row r of head h (step r % steps) over positions [0, before + r % steps].
    private static double[] ReferenceLogSumExp(float[] q, float[] k, int heads, int rowsPerHead, int steps, int before, int dim, float scale)
    {
        int filled = k.Length / (heads * dim);
        var lse = new double[heads * rowsPerHead];
        for (int h = 0; h < heads; h++)
        {
            for (int r = 0; r < rowsPerHead; r++)
            {
                int limit = before + r % steps + 1, row = h * rowsPerHead + r;
                var scores = new double[limit];
                for (int p = 0; p < limit; p++)
                {
                    double s = 0;
                    for (int d = 0; d < dim; d++)
                    {
                        s += (double)q[row * dim + d] * k[(h * filled + p) * dim + d];
                    }

                    scores[p] = s * scale;
                }

                double top = scores.Max();
                lse[row] = top + Math.Log(scores.Sum(s => Math.Exp(s - top)));
            }
        }

        return lse;
    }
}
