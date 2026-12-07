// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak;
using Idrak.Abstraction.Types;

// The term lanes of the stored product against float64 (VulkanKernels.DescribedCoop.cs: the KHR term lane of 16-bit codes,
// W as stored; VulkanKernels.Coop2Terms.cs: the cooperative_matrix2 term lane of float32 codes, W staged as stored and its
// three exact bfloat16 terms made in registers): every prompt lane of a plain float weight (float32, float16, bfloat16),
// x with an outlier row (every 70th value times 1000) and a tiny row (times 1e-6), each output's error over the sum of its
// terms' magnitudes against the float64 product of x as given and the values as stored. The lanes on the matrix units
// within 1e-6 of it, the exact lanes (x as it is, float32 sums) within 1e-5.
internal abstract partial class Tests
{
    internal static void VulkanTermLanes(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        const int M = 67, N = 131, K = 1024;
        var backend = device.Backend;
        var random = new Random(23);
        var lines = new List<string>();
        foreach (var type in new IElementType[] { F32.Type, F16.Type, BF16.Type })
        {
            var xs = new float[M * K];
            for (int i = 0; i < xs.Length; i++)
            {
                int row = i / K;
                xs[i] = (float)(random.NextDouble() * 2 - 1) * (row == 1 && i % K % 70 == 7 ? 1000f : row == 2 ? 1e-6f : 1f);
            }

            var values = new float[N * K];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (float)(random.NextDouble() * 2 - 1);
            }

            using var weight = Tensor.Stored(type, values, [N, K], device);
            var stored = weight.ToArray();
            var (exact, magnitude) = (new double[M * N], new double[M * N]);
            for (int r = 0; r < M; r++)
            {
                for (int c = 0; c < N; c++)
                {
                    double sum = 0, size = 0;
                    for (int j = 0; j < K; j++)
                    {
                        double term = (double)xs[r * K + j] * stored[c * K + j];
                        (sum, size) = (sum + term, size + Math.Abs(term));
                    }

                    (exact[r * N + c], magnitude[r * N + c]) = (sum, size);
                }
            }

            using var x = Tensor.From(xs, [M, K], device);
            using var y = Tensor.Zeros([M, N], device);
            int ways = backend.StoredProductWays(type.Description, M, K);
            Check(ways > 0, $"{type.Name} on {device}: no prompt lane");
            for (int way = 0; way < ways; way++)
            {
                string? name = backend.StoredProductWay(way, x.Storage, weight.Storage, y.Storage, M, N, K);
                Check(name is not null, $"{type.Name} on {device}: prompt lane {way} of {ways} did not run");
                var got = y.ToArray();
                double worst = 0;
                for (int i = 0; i < got.Length; i++)
                {
                    worst = Math.Max(worst, float.IsFinite(got[i]) ? Math.Abs(got[i] - exact[i]) / magnitude[i] : double.PositiveInfinity);
                }

                bool units = name!.Contains("matrices", StringComparison.Ordinal);
                lines.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} lane {way}: {worst:E2} of the terms' magnitudes ({name})"));
                Check(worst <= (units ? 1e-6 : 1e-5), $"{type.Name} on {device}, {name}: {worst:E2} of the terms' magnitudes off the float64 product");
            }
        }

        Console.WriteLine($"    ({device}, {M}x{K}->{N} against float64:\n      {string.Join("\n      ", lines)})");
    }
}
