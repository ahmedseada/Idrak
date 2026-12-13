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
            float[]? termBits = null;
            var stagedBits = new List<(string Name, float[] Values)>();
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

                // The way's form from its lane (on the matrix units, a staged term lane, a cooperative_matrix2 lane), not its name.
                var wayForm = ((Idrak.Gpu.Vulkan.VulkanBackend)backend).PromptWayFormForTests(way, type.Description, K);
                Check(wayForm is not null, $"{type.Name} on {device}: prompt lane {way} has no form");
                bool units = wayForm?.Matrices == true;
                lines.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} lane {way}: {worst:E2} of the terms' magnitudes ({name})"));
                Check(worst <= (units ? 1e-6 : 1e-5), $"{type.Name} on {device}, {name}: {worst:E2} of the terms' magnitudes off the float64 product");
                if (wayForm?.Staged == true)
                {
                    stagedBits.Add((name!, got));
                }
                else if (units && wayForm?.Coop2 != true)
                {
                    termBits = got;
                }
            }

            // The KHR term lane staged ahead makes the term lane's products into the same block sums of 32 values: the same
            // bits, where the term lane stages 32 values a step (its workgroup memory the device's).
            if (termBits is not null && stagedBits.Count > 0 && Idrak.Gpu.Cuda.DescribedPlan.Of(type.Description, out _) is { } plan
                && Idrak.Gpu.Vulkan.VulkanKernels.TermFormOf(plan) is { } form && device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan
                && Idrak.Gpu.Vulkan.VulkanKernels.TermSharedBytes(form, Idrak.Gpu.Vulkan.VulkanKernels.TermsStagedBlock) <= vulkan.Limits.SharedBytes)
            {
                foreach (var (stagedName, stagedValues) in stagedBits)
                {
                    int differ = 0;
                    for (int i = 0; i < termBits.Length; i++)
                    {
                        differ += BitConverter.SingleToInt32Bits(termBits[i]) != BitConverter.SingleToInt32Bits(stagedValues[i]) ? 1 : 0;
                    }

                    Check(differ == 0, $"{type.Name} on {device}: {stagedName} differs from the term lane in {differ} of {termBits.Length} outputs");
                }

                lines.Add($"{type.Name}: the staged term lane gives the term lane's bits in each of its {stagedBits.Count} tiles");
            }

            // A prompt's group of products of one x (the queries', keys' and values': x's terms made once for all of them):
            // each output the bits of its own product.
            backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, K);
            var alone = y.ToArray();
            using var y1 = Tensor.Zeros([M, N], device);
            using var y2 = Tensor.Zeros([M, N], device);
            using var y3 = Tensor.Zeros([M, N], device);
            if (backend.StoredMatMulManyAvailable(M) && backend.StoredMatMulMany(x.Storage, M, K, [(weight.Storage, y1.Storage, N), (weight.Storage, y2.Storage, N), (weight.Storage, y3.Storage, N)]))
            {
                foreach (var (output, at) in new[] { (y1, 1), (y2, 2), (y3, 3) })
                {
                    var grouped = output.ToArray();
                    int differ = Enumerable.Range(0, alone.Length).Count(i => BitConverter.SingleToInt32Bits(alone[i]) != BitConverter.SingleToInt32Bits(grouped[i]));
                    Check(differ == 0, $"{type.Name} on {device}: product {at} of a prompt's group differs from its own product in {differ} of {alone.Length} outputs");
                }

                lines.Add($"{type.Name}: a prompt's group of 3 products of one x gives each product's own bits");
            }
        }

        Console.WriteLine($"    ({device}, {M}x{K}->{N} against float64:\n      {string.Join("\n      ", lines)})");
    }

    // The float32 product's staged cooperative_matrix2 lane (VulkanKernels.Coop2Staged.cs) against the lane it stages and
    // against float64: x [67, 1024] (an outlier row and a tiny row) by b [1024, 132] or transposed, beta 0 and 0.5.
    internal static void VulkanCoop2StagedLanes(Device device)
    {
        if (device.Type != DeviceType.Vulkan || device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend backend)
        {
            return;
        }

        if (!backend.MatrixProductOffered)
        {
            Skip($"no cooperative_matrix2 float32 product on {device}");
        }

        const int M = 67, N = 132, K = 1024;
        var random = new Random(31);
        var xs = new float[M * K];
        for (int i = 0; i < xs.Length; i++)
        {
            int row = i / K;
            xs[i] = (float)(random.NextDouble() * 2 - 1) * (row == 1 && i % K % 70 == 7 ? 1000f : row == 2 ? 1e-6f : 1f);
        }

        var bs = new float[K * N];
        var c0 = new float[M * N];
        for (int i = 0; i < bs.Length; i++)
        {
            bs[i] = (float)(random.NextDouble() * 2 - 1);
        }

        for (int i = 0; i < c0.Length; i++)
        {
            c0[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var lines = new List<string>();
        int staged = 0;
        foreach (bool transB in new[] { false, true })
        {
            foreach (float beta in new[] { 0f, 0.5f })
            {
                // op(b)[kk, j] = bs[kk * N + j], stored transposed as [N, K] where transB.
                var stored = transB ? Enumerable.Range(0, K * N).Select(i => bs[i % K * N + i / K]).ToArray() : bs;
                var (exact, magnitude) = (new double[M * N], new double[M * N]);
                for (int r = 0; r < M; r++)
                {
                    for (int j = 0; j < N; j++)
                    {
                        double sum = beta * (double)c0[r * N + j], size = Math.Abs(sum);
                        for (int kk = 0; kk < K; kk++)
                        {
                            double term = (double)xs[r * K + kk] * bs[kk * N + j];
                            (sum, size) = (sum + term, size + Math.Abs(term));
                        }

                        (exact[r * N + j], magnitude[r * N + j]) = (sum, size);
                    }
                }

                float[] Run(int kernel)
                {
                    var (a, b, c) = (backend.Allocate(M * K, false), backend.Allocate(K * N, false), backend.Allocate(M * N, false));
                    try
                    {
                        backend.Upload(xs, a);
                        backend.Upload(stored, b);
                        backend.Upload(c0, c);
                        Idrak.Gpu.Vulkan.VulkanBackend.MatMulKernel = kernel;
                        try
                        {
                            backend.BatchedMatMulKernel(a, b, c, 1, M, N, K, false, transB, beta);
                        }
                        finally
                        {
                            Idrak.Gpu.Vulkan.VulkanBackend.MatMulKernel = null;
                        }

                        var values = new float[M * N];
                        backend.Download(c, values);
                        return values;
                    }
                    finally
                    {
                        a.Release();
                        b.Release();
                        c.Release();
                    }
                }

                var lane = Run(4);
                for (int tile = 0; tile < Idrak.Gpu.Vulkan.VulkanKernels.Coop2StagedTiles.Length; tile++)
                {
                    if (!backend.MatMulKernelRuns(5 + 16 * tile, 1, M, N, K, false, transB))
                    {
                        continue;                                          // a tile past the device's workgroup memory
                    }

                    var got = Run(5 + 16 * tile);
                    double worst = 0;
                    int differ = 0;
                    for (int i = 0; i < got.Length; i++)
                    {
                        worst = Math.Max(worst, float.IsFinite(got[i]) ? Math.Abs(got[i] - exact[i]) / magnitude[i] : double.PositiveInfinity);
                        differ += BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(lane[i]) ? 1 : 0;
                    }

                    var (rows, depth) = Idrak.Gpu.Vulkan.VulkanKernels.Coop2StagedTiles[tile];
                    string name = $"{rows} x 64 tiles, steps of {depth}{(transB ? ", b transposed" : "")}, beta {beta}";
                    Check(worst <= 1e-6, $"{device}: the staged cooperative_matrix2 lane ({name}): {worst:E2} of the terms' magnitudes off the float64 product");
                    Check(differ == 0, $"{device}: the staged cooperative_matrix2 lane ({name}) differs from the lane it stages in {differ} of {got.Length} outputs");
                    lines.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{name}: {worst:E2} of the terms' magnitudes, the lane's bits"));
                    staged++;
                }
            }
        }

        Check(staged > 0, $"{device}: no tile of the staged cooperative_matrix2 lane runs");
        Console.WriteLine($"    ({device}, {M}x{K}->{N}, {staged} staged runs:\n      {string.Join("\n      ", lines)})");
    }
}
