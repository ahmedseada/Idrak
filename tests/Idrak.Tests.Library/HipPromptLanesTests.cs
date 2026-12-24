// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Layers;

// HIP's stored products at a prompt's rows on the device itself (the interpreter's tests prove the kernels' text; this runs
// them on hip:N): q4_k's, q8_0's and int8's rows under a float32 scale, 70 and 129 rows of x over 150 rows of W of 2,048
// values (blocks and tails both ways for every tile). Each lane the device offers at the shape (Backend.StoredProductWays,
// run by Backend.StoredProductWay: the tiles, their pipelined, staged and wide forms, and the few-row kernels of 8 rows)
// and its measured choice: every output within 1e-5 of its terms' magnitudes of the float64 product of x and the decoded
// weights (DeviceProof's StoredReference); every tiled lane's outputs described_tile's bit for bit (each sums every output
// over k in order). The gate/up pair through Linear.StoredGatedPair (the measured lane) and each of its candidates forced
// (HipBackend.PromptGatedLaneForTests: the composition, the fused tile, its narrow form) for each activation: hidden within
// the float64 products' bound carried through act(gate) · up; each fused tile's hidden GatedActivation's of the gate and
// up that described_tile gives, bit for bit. The CPU's product and composition, the reference's sanity, are held to what
// its own lanes promise, as the device proof holds them: the float64 bound of x as it is or of x rounded to int8 a block
// of 32 (its integer lanes' arithmetic). A failure names the lane, the type, the shape and the activation. Off a HIP device the
// test does nothing.
internal abstract partial class Tests
{
    internal static void HipProductsOnDevice(Device device)
    {
        if (device.Type != DeviceType.Hip)
        {
            return;
        }

        var hip = (HipBackend)device.Backend;
        var cpu = CpuBackend.Instance;
        if (((IKernelAvailability)hip).KernelsUnavailable() is { } why)
        {
            Skip($"{device}: the kernels are unavailable ({why}): no lane to run");
        }

        const int K = 2048, N = 150;
        int[] shapes = [70, 129];
        var random = new Random(97);
        IElementType[] types = [Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type, Idrak.Abstraction.Types.I8.Type.ForRow(K)];
        var owned = new List<Storage>();
        var ran = new List<string>();
        Storage Keep(Storage s)
        {
            owned.Add(s);
            return s;
        }

        float[] Values(int count, float bound) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * bound)];
        Storage Floats(Backend backend, float[] values)
        {
            var s = Keep(backend.Allocate(values.Length, zeroed: false));
            backend.Upload(values, s);
            return s;
        }

        float[] Read(Backend backend, Storage s, int count)
        {
            var values = new float[count];
            backend.Download(s, values);
            return values;
        }

        // Each output's float64 product of x and the decoded weights, and its terms' magnitude.
        static (double[] Sums, double[] Magnitudes) Exact(double[] xs, double[] w, int m, int n, int k)
        {
            var (sums, magnitudes) = (new double[m * n], new double[m * n]);
            for (int r = 0; r < m; r++)
            {
                for (int c = 0; c < n; c++)
                {
                    double sum = 0, magnitude = 0;
                    for (int j = 0; j < k; j++)
                    {
                        double term = xs[r * k + j] * w[(long)c * k + j];
                        sum += term;
                        magnitude += Math.Abs(term);
                    }

                    (sums[r * n + c], magnitudes[r * n + c]) = (sum, Math.Max(magnitude, double.Epsilon));
                }
            }

            return (sums, magnitudes);
        }

        // The first output past `bound` of its terms' magnitudes from `expected` (null where none is).
        static string? Within(float[] got, double[] expected, double[] magnitudes, double bound, int n)
        {
            for (int i = 0; i < got.Length; i++)
            {
                double error = float.IsFinite(got[i]) ? Math.Abs(got[i] - expected[i]) / magnitudes[i] : double.PositiveInfinity;
                if (error > bound)
                {
                    return string.Create(CultureInfo.InvariantCulture, $"y[{i / n}, {i % n}] is {got[i]:R}, {expected[i]:R} expected (off by {error:E2} of its terms' magnitudes {magnitudes[i]:E3})");
                }
            }

            return null;
        }

        static bool SameBits(float[] a, float[] b) => MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));

        // x as the CPU's integer lanes take it (DeviceProof's): each block of 32 values of a row rounded to int8 at its largest
        // magnitude / 127, to even, within ±127.
        static double[] Int8Blocks(float[] xs, int m, int k)
        {
            var rounded = new double[xs.Length];
            for (int r = 0; r < m; r++)
            {
                for (int b = 0; b < k; b += 32)
                {
                    int end = Math.Min(k, b + 32);
                    float most = 0f;
                    for (int j = b; j < end; j++)
                    {
                        most = MathF.Max(most, MathF.Abs(xs[r * k + j]));
                    }

                    float scale = most / 127f, inverse = most == 0f ? 0f : 127f / most;
                    for (int j = b; j < end; j++)
                    {
                        rounded[r * k + j] = Math.Clamp(MathF.Round(xs[r * k + j] * inverse, MidpointRounding.ToEven), -127f, 127f) * (double)scale;
                    }
                }
            }

            return rounded;
        }

        try
        {
            using var noGrad = Autograd.NoGrad();
            foreach (var type in types)
            {
                var plan = HipTypePlan.Of(type.Description).For(K);
                Check(plan is { Readable: true }, $"{type.Name}: HIP's plan does not read rows of {K} ({plan?.Reason})");
                string tileName = GcnKernels.DescribedTileName(plan!);
                float[] gateValues = Values(N * K, 0.3f), upValues = Values(N * K, 0.3f);
                byte[] Bytes(float[] values)
                {
                    var bytes = new byte[type.ByteCount((long)N * K)];
                    type.Write(values, bytes);
                    return bytes;
                }

                byte[] gateBytes = Bytes(gateValues), upBytes = Bytes(upValues);
                double[] Decoded(byte[] bytes)
                {
                    var w = new double[(long)N * K];
                    type.Read(bytes, w);
                    return w;
                }

                double[] gate64 = Decoded(gateBytes), up64 = Decoded(upBytes);
                using var hipGate = Tensor.Stored(type, gateBytes, [N, K], device);
                using var hipUp = Tensor.Stored(type, upBytes, [N, K], device);
                using var cpuGate = Tensor.Stored(type, gateBytes, [N, K], Device.Cpu);
                using var cpuUp = Tensor.Stored(type, upBytes, [N, K], Device.Cpu);
                foreach (int m in shapes)
                {
                    float[] xs = Values(m * K, 1f);
                    var hx = Floats(hip, xs);
                    var cx = Floats(cpu, xs);
                    var hy = Keep(hip.Allocate(m * N, zeroed: true));
                    var cy = Keep(cpu.Allocate(m * N, zeroed: true));
                    double[] x64 = [.. xs.Select(v => (double)v)], x8 = Int8Blocks(xs, m, K);
                    var (sums, magnitudes) = Exact(x64, gate64, m, N, K);
                    var (sums8, magnitudes8) = Exact(x8, gate64, m, N, K);
                    string shape = string.Create(CultureInfo.InvariantCulture, $"{type.Name}, {m}x{N}x{K}");

                    // The CPU's product, then each lane the device offers and its measured choice.
                    cpu.StoredMatMul(cx, cpuGate.Storage, cy, m, N, K);
                    float[] cpuY = Read(cpu, cy, m * N);
                    Check(Within(cpuY, sums, magnitudes, 1e-5, N) is null || Within(cpuY, sums8, magnitudes8, 1e-5, N) is null,
                        $"{shape}: the CPU's product, x as it is: {Within(cpuY, sums, magnitudes, 1e-5, N)}; x as int8 a block of 32: {Within(cpuY, sums8, magnitudes8, 1e-5, N)}");
                    int ways = hip.StoredProductWays(type.Description, m, K);
                    Check(ways > 0, $"{shape}: the device offers no lane");
                    float[]? tile = null;
                    var tiled = new List<(string Name, float[] Y)>();
                    var lanes = new List<string>();
                    for (int way = 0; way < ways; way++)
                    {
                        hip.Fill(hy, m * N, float.NaN);
                        string? name = hip.StoredProductWay(way, hx, hipGate.Storage, hy, m, N, K);
                        Check(name is not null, $"{shape}: lane {way} of {ways} did not run (kernel failures: {string.Join("; ", hip.KernelFailures)})");
                        string lane = $"{name} (lane {way})";
                        Check(hip.StoredProductRounding(way, type.Description, m, N, K) is not { } rounding || rounding == XRounding.Exact,
                            $"{shape}: {lane} rounds x at a prompt's rows");
                        float[] y = Read(hip, hy, m * N);
                        Check(Within(y, sums, magnitudes, 1e-5, N) is null, $"{shape}: {lane}, against the float64 product: {Within(y, sums, magnitudes, 1e-5, N)}");
                        if (name!.StartsWith("described_tile", StringComparison.Ordinal))
                        {
                            tiled.Add((lane, y));
                            tile = name == tileName ? y : tile;
                        }

                        lanes.Add(name);
                    }

                    Check(tile is not null || tiled.Count == 0, $"{shape}: the tiled lanes {string.Join(", ", tiled.Select(t => t.Name))} offered without described_tile");
                    foreach (var (lane, y) in tiled)
                    {
                        Check(SameBits(y, tile!), $"{shape}: {lane}'s outputs are not described_tile's bits");
                    }

                    hip.Fill(hy, m * N, float.NaN);
                    hip.StoredMatMul(hx, hipGate.Storage, hy, m, N, K);
                    float[] chosen = Read(hip, hy, m * N);
                    Check(Within(chosen, sums, magnitudes, 1e-5, N) is null, $"{shape}: the measured choice, against the float64 product: {Within(chosen, sums, magnitudes, 1e-5, N)}");
                    ran.Add(string.Create(CultureInfo.InvariantCulture, $"{shape}: {ways} lanes ({string.Join(", ", lanes)})"));

                    // The gate/up pair: through Linear.StoredGatedPair (the measured lane), then each candidate forced, for each
                    // activation, against act(gate) · up of the float64 products carried through the activation.
                    var (upSums, upMagnitudes) = Exact(x64, up64, m, N, K);
                    var (upSums8, upMagnitudes8) = Exact(x8, up64, m, N, K);
                    var hipUpY = Keep(hip.Allocate(m * N, zeroed: true));
                    var cpuUpY = Keep(cpu.Allocate(m * N, zeroed: true));
                    cpu.StoredMatMul(cx, cpuUp.Storage, cpuUpY, m, N, K);
                    int[] candidates = HipBackend.PromptGatedCandidates(plan!, K);
                    for (int activation = 0; activation < 4; activation++)
                    {
                        string pair = string.Create(CultureInfo.InvariantCulture, $"{shape}, the gate/up pair of activation {activation}");
                        var (expected, bounds) = PairBounds(sums, magnitudes, upSums, upMagnitudes, activation);
                        var (expected8, bounds8) = PairBounds(sums8, magnitudes8, upSums8, upMagnitudes8, activation);
                        var cpuHidden = Keep(cpu.Allocate(m * N, zeroed: true));
                        cpu.GatedActivation(cy, cpuUpY, cpuHidden, m * N, activation);
                        float[] cpuPair = Read(cpu, cpuHidden, m * N);
                        string? Off(float[] got, double[] reference, double[] bound)
                        {
                            for (int i = 0; i < got.Length; i++)
                            {
                                double error = float.IsFinite(got[i]) ? Math.Abs(got[i] - reference[i]) : double.PositiveInfinity;
                                if (error > bound[i])
                                {
                                    return string.Create(CultureInfo.InvariantCulture,
                                        $"hidden[{i / N}, {i % N}] is {got[i]:R}, {reference[i]:R} expected (off by {error:E2}, the bound {bound[i]:E2})");
                                }
                            }

                            return null;
                        }

                        Check(Off(cpuPair, expected, bounds) is null || Off(cpuPair, expected8, bounds8) is null,
                            $"{pair}: the CPU's composition, x as it is: {Off(cpuPair, expected, bounds)}; x as int8 a block of 32: {Off(cpuPair, expected8, bounds8)}");

                        // The library's path (its measured lane, or null where the device does not take the pass: then composed).
                        using (var input = Tensor.From(xs, [1, m, K], device))
                        using (var gateLayer = Linear.FromStored(Tensor.Stored(type, gateBytes, [N, K], device)))
                        using (var upLayer = Linear.FromStored(Tensor.Stored(type, upBytes, [N, K], device)))
                        {
                            if (Linear.StoredGatedPair(input, [gateLayer, upLayer], (FeedForwardActivation)activation) is { } hidden)
                            {
                                using (hidden)
                                {
                                    float[] got = hidden.ToArray();
                                    Check(Off(got, expected, bounds) is null, $"{pair}, Linear.StoredGatedPair: {Off(got, expected, bounds)}");
                                }
                            }
                        }

                        // Each candidate forced; the fused tiles against GatedActivation of described_tile's gate and up, bit for bit.
                        float[]? tilePair = null;
                        if (tile is not null)
                        {
                            int tileWay = lanes.IndexOf(tileName);
                            var tileGate = Keep(hip.Allocate(m * N, zeroed: true));
                            var tileUp = Keep(hip.Allocate(m * N, zeroed: true));
                            var tileHidden = Keep(hip.Allocate(m * N, zeroed: true));
                            Check(hip.StoredProductWay(tileWay, hx, hipGate.Storage, tileGate, m, N, K) == tileName
                                  && hip.StoredProductWay(tileWay, hx, hipUp.Storage, tileUp, m, N, K) == tileName, $"{pair}: described_tile did not run");
                            hip.GatedActivation(tileGate, tileUp, tileHidden, m * N, activation);
                            tilePair = Read(hip, tileHidden, m * N);
                        }

                        var gateOut = Keep(hip.Allocate(m * N, zeroed: true));
                        var upOut = Keep(hip.Allocate(m * N, zeroed: true));
                        var forced = Keep(hip.Allocate(m * N, zeroed: true));
                        foreach (int candidate in candidates)
                        {
                            string lane = candidate switch { 0 => "the composition", HipBackend.TileGatedWide => "described_tile_g", _ => "described_tile_gn" };
                            hip.Fill(forced, m * N, float.NaN);
                            bool done = hip.PromptGatedLaneForTests(candidate, activation, hx, m, K, [(hipGate.Storage, gateOut, N), (hipUp.Storage, upOut, N)], forced);
                            Check(done, $"{pair}: {lane} did not run (kernel failures: {string.Join("; ", hip.KernelFailures)})");
                            float[] got = Read(hip, forced, m * N);
                            Check(Off(got, expected, bounds) is null, $"{pair}, {lane}: {Off(got, expected, bounds)}");
                            if (candidate != 0)
                            {
                                Check(tilePair is not null, $"{pair}: {lane} offered where described_tile is not");
                                Check(SameBits(got, tilePair!), $"{pair}: {lane}'s hidden is not GatedActivation's of described_tile's gate and up, bit for bit");
                            }
                        }

                        ran.Add(string.Create(CultureInfo.InvariantCulture, $"{pair}: {candidates.Length} candidates"));
                    }
                }
            }
        }
        finally
        {
            foreach (var s in owned)
            {
                s.Release();
            }
        }

        Console.WriteLine($"    {device}: {string.Join("; ", ran)}");
    }

    // act(gate) · up (activation 0 SiLU, 1 tanh GELU, 2 ReLU; 3 tanh(gate) · sigmoid(up)) of the float64 products, and each
    // output's bound: the products' own (1e-5 of their terms' magnitudes) carried through it by its steepest one-sided slope
    // over that bound, and float32's evaluation of it (4e-6 of its size, and of each factor's).
    private static (double[] Values, double[] Bounds) PairBounds(double[] gate, double[] gateMagnitudes, double[] up, double[] upMagnitudes, int activation)
    {
        static double Act(int activation, double g, double u) => activation switch
        {
            0 => g / (1 + Math.Exp(-g)) * u,
            1 => 0.5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (g + 0.044715 * g * g * g))) * u,
            2 => Math.Max(0, g) * u,
            _ => Math.Tanh(g) / (1 + Math.Exp(-u)),
        };

        var (values, bounds) = (new double[gate.Length], new double[gate.Length]);
        for (int i = 0; i < gate.Length; i++)
        {
            double g = gate[i], u = up[i], dg = 1e-5 * gateMagnitudes[i], du = 1e-5 * upMagnitudes[i], f = Act(activation, g, u);
            double hg = Math.Max(dg, 1e-9), hu = Math.Max(du, 1e-9);
            double slopeG = Math.Max(Math.Abs(Act(activation, g + hg, u) - f), Math.Abs(f - Act(activation, g - hg, u))) / hg;
            double slopeU = Math.Max(Math.Abs(Act(activation, g, u + hu) - f), Math.Abs(f - Act(activation, g, u - hu))) / hu;
            values[i] = f;
            bounds[i] = slopeG * dg + slopeU * du + 4e-6 * (Math.Abs(f) + Math.Abs(Act(activation, Math.Abs(g), 1)) * Math.Abs(u)) + 1e-12;
        }

        return (values, bounds);
    }
}
