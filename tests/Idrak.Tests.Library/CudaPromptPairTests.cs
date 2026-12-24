// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Cuda;

// CUDA's prompt gate/up pair (CudaBackend.PromptGated.cs): the fused tile of the products' narrow lane on the device
// itself, bit for bit against that lane's two products and GatedActivation; the pair through StoredMatMulGatedPair at its
// measured choice; the hide name that leaves the tile out.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CudaPromptPairGroup =
    [
        ("cuda gated tile: IDRAK_CUDA_HIDE's tile.gated takes the prompt pair's fused tile away (CudaFeatures.GatedTile), read by its name alone in any case, no other feature with it; every device's features have it (FeaturesOf), and the tuning file's identity leaves it out as it leaves out the writers", CudaGatedTileHide),
        ("cuda gated tile: on the device: a prompt's gate/up pair (q4_k, q8_0 and q5_0; 70 and 129 rows of x over 150 rows of W of 2,048) by the fused tile of each narrow lane of a pair form (the prompt tiles whose warps hold the gate's and the up's rows of their outputs, unsplit, with and without the mma_throughput pragma) and each activation (SiLU, GELU, ReLU, tanh · sigmoid): hidden act(gate) · up as that lane's two products and GatedActivation give it, bit for bit; through StoredMatMulGatedPair, the products pinned to each such lane and the pair measured, the composition's bits; with IDRAK_CUDA_HIDE's tile.gated the composition alone (StoredEpilogueFused false past 8 rows); each failure naming the lane, the type, the shape and the activation; on CUDA devices", CudaPromptPairOnDevice),
        ("cuda stream-k: on the device: a prompt's product by each stream-k narrow lane (q4_k and q8_0; 64, 300 and 1,000 rows of x over 2,048 rows of W of 4,096) within float32's rounding of its unsplit sibling, its bits printed, the kept partials a slot of the cut tiles' alone", CudaStreamPartials),
        ("cuda rows words: IDRAK_CUDA_HIDE's rows.words takes the few rows' words lanes away (CudaFeatures.RowsWords) rows.wide the wide lanes (CudaFeatures.RowsWide) and rows.xshared the x-staged wide lanes (CudaFeatures.RowsXShared), each read by its name alone in any case, no other feature with it; every device's features have them", CudaRowsWordsHide),
        ("cuda rows words: on the device: a few rows' products over the integer lane's int8s a word at a time against x as it is (q4_k, q8_0, q5_0, q4_1, iq4_nl, q6_k where the integer lane reads them; 4 rows), staged and direct by split among the ways, the wide lanes (8 contiguous values a thread, the weights where they lie) and their x-staged lanes (x in shared memory a block) direct by split where the wide reading holds, and each type's StoredReference, every way judged, within float32's rounding of the float64 product", CudaRowsWordsOnDevice),
        ("cuda rows words: on the device: a decoding step's measured route (q4_k and q8_0, one row of x over 512 rows of W of 2,048) measures its other lanes first, then their winner and tie against the wide form at the winner's split at the words direct lane's sizes (CudaBackend.MeasureRouted: two route measurements, the second of 2 to one more than the first's lanes), agrees with the CPU, and measures nothing asked again", CudaRowsWideRoute),
    ];

    // CUDA's stream-k narrow lanes (a persistent grid, the tiles cut between blocks summed through partials): for each such
    // lane among a prompt's product's candidates (q4_k and q8_0; 64, 300 and 1,000 rows of x over 2,048 rows of W of 4,096),
    // its outputs within float32's rounding of its unsplit sibling's, their bits' FNV-1a printed (the same before and after
    // a change of how the partials are laid out), and the kept partials no larger than one plane of the largest output's
    // floats a slot of the cut tiles: the tiles' partials alone, not planes of the whole output.
    internal static void CudaStreamPartials(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"{device}: CUDA's stream-k narrow lanes");
            return;
        }

        const int K = 4096, N = 2048;
        int[] rows = [64, 300, 1000];
        IElementType[] types = [Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type];
        int ran = 0;
        long largest = 0;
        int smaller = 0;
        using var noGrad = Autograd.NoGrad();
        foreach (var type in types)
        {
            var random = new Random(LaneBitsSeed("stream-k " + type.Name));
            using var w = Tensor.Stored(type, LaneBitsBytes(type.Description, K, N, random), [N, K], device);
            foreach (int m in rows)
            {
                using var x = Tensor.From(LaneBitsValues(random, (long)m * K), [m, K], device);
                using var streamed = Tensor.Empty([m * N], device);
                using var unsplit = Tensor.Empty([m * N], device);
                foreach (var (lane, sibling) in cuda.StreamLanesForTests(type.Description, m, K))
                {
                    string shape = string.Create(CultureInfo.InvariantCulture, $"{type.Name}, {m}x{N}x{K}, lane {lane}");
                    Check(cuda.StoredRoutedLane(lane, x.Storage, w.Storage, streamed.Storage, m, N, K) && cuda.StoredRoutedLane(sibling, x.Storage, w.Storage, unsplit.Storage, m, N, K),
                        $"{shape}: the lane or its unsplit sibling {sibling} did not run");
                    float[] got = streamed.ToArray(), want = unsplit.ToArray();
                    float scale = want.Max(MathF.Abs);
                    float worst = got.Zip(want).Max(p => MathF.Abs(p.First - p.Second));
                    uint hash = 2166136261;
                    foreach (byte b in MemoryMarshal.AsBytes(got.AsSpan()))
                    {
                        hash = (hash ^ b) * 16777619;
                    }

                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    stream-k bits {shape}: fnv {hash:x8}"));
                    var (grid, planes, tiles, floats) = cuda.LastStreamPartials;
                    largest = Math.Max(largest, floats);
                    Check(floats <= (long)planes * m * N, $"{shape}: the partials {floats:N0} floats, at most the whole output's planes {(long)planes * m * N:N0} ({Math.Min(grid, tiles)} slots of {planes} tile planes or those)");
                    smaller += floats < (long)planes * m * N ? 1 : 0;
                    Check(worst <= 1e-5f * Math.Max(1f, scale) * MathF.Sqrt(K), $"{shape}: within float32's rounding of the unsplit lane (worst {worst:G4} of {scale:G4})");
                    ran++;
                }
            }
        }

        long kept = cuda.KeptPartialsForTests;
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    stream-k partials kept: {kept:N0} floats (the largest output {1000L * N:N0})"));
        Check(ran > 0 && kept <= Math.Max(largest, 1L << 20), $"{ran} stream-k runs ({smaller} of them on the cut tiles' partials alone); the kept partials {kept:N0} floats, at most the largest run's {largest:N0} (or the other products' block)");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    stream-k runs on the cut tiles' partials alone: {smaller} of {ran}"));
    }

    internal static void CudaGatedTileHide(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(CudaGatedTileHide)))
        {
            return;
        }

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        Check((limits.Features & CudaFeatures.GatedTile) != 0, "every device's features hold the fused tile");
        var hidden = limits.Lower("Tile.Gated");
        Check((hidden.Features & CudaFeatures.GatedTile) == 0 && hidden.Features == (limits.Features & ~CudaFeatures.GatedTile) && hidden.Lowered == "no tile.gated",
            $"tile.gated hides the fused tile alone: {hidden.Lowered} ({CudaDeviceLimits.NamesOf(hidden.Features)})");
        Check(CudaDeviceLimits.FeatureNames.Count(f => f.Name == "tile.gated") == 1, "tile.gated is one of IDRAK_CUDA_HIDE's names");
    }

    internal static void CudaPromptPairOnDevice(Device device)
    {
        if (device.Type != DeviceType.Cuda)
        {
            return;
        }

        var cuda = (CudaBackend)device.Backend;
        const int K = 2048, N = 150;
        int[] shapes = [70, 129];
        IElementType[] types = [Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type, Idrak.Types.Q5_0.Type];
        bool tileHidden = (Environment.GetEnvironmentVariable(CudaDeviceLimits.HideVariable) ?? "").Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries)
            .Any(s => s.Equals("tile.gated", StringComparison.OrdinalIgnoreCase));
        static bool SameBits(float[] a, float[] b) => MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));
        static string FirstDiffer(float[] expected, float[] got, int n)
        {
            int differ = 0, first = -1;
            for (int i = 0; i < expected.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(got[i]))
                {
                    differ++;
                    first = first < 0 ? i : first;
                }
            }

            return differ == 0 ? "none"
                : string.Create(CultureInfo.InvariantCulture, $"{differ} of {expected.Length} values differ, the first hidden[{first / n}, {first % n}] {got[first]:R}, {expected[first]:R} expected");
        }

        int? pinnedBefore = CudaBackend.PinnedRouteForTests;
        int fused = 0, measured = 0, chosenFused = 0;
        var lanesRun = new SortedSet<string>(StringComparer.Ordinal);
        try
        {
            using var noGrad = Autograd.NoGrad();
            foreach (var type in types)
            {
                var random = new Random(LaneBitsSeed("cuda pair " + type.Name));
                using var gate = Tensor.Stored(type, LaneBitsBytes(type.Description, K, N, random), [N, K], device);
                using var up = Tensor.Stored(type, LaneBitsBytes(type.Description, K, N, random), [N, K], device);
                foreach (int m in shapes)
                {
                    string shape = string.Create(CultureInfo.InvariantCulture, $"{type.Name}, {m}x{N}x{K}");
                    using var x = Tensor.From(LaneBitsValues(random, (long)m * K), [m, K], device);
                    using var g = Tensor.Empty([m * N], device);
                    using var u = Tensor.Empty([m * N], device);
                    using var expected = Tensor.Empty([m * N], device);
                    using var paired = Tensor.Empty([m * N], device);
                    using var gateOut = Tensor.Empty([m * N], device);
                    using var upOut = Tensor.Empty([m * N], device);
                    (Storage Values, Storage Output, int Columns)[] products = [(gate.Storage, gateOut.Storage, N), (up.Storage, upOut.Storage, N)];
                    int[] lanes = cuda.PairLanesForTests(type.Description, m, K);
                    Check(lanes.Length > 0 || type.Name == "q5_0", $"{shape}: no narrow lane of a pair form among the product's candidates");
                    foreach (int lane in lanes)
                    {
                        // The lane's two products, then each activation: the composition the fused tile must give bit for bit.
                        Check(cuda.StoredRoutedLane(lane, x.Storage, gate.Storage, g.Storage, m, N, K) && cuda.StoredRoutedLane(lane, x.Storage, up.Storage, u.Storage, m, N, K),
                            $"{shape}: lane {lane}'s products did not run");
                        string name = string.Create(CultureInfo.InvariantCulture, $"lane {lane}");
                        for (int activation = 0; activation < 4; activation++)
                        {
                            cuda.GatedActivation(g.Storage, u.Storage, expected.Storage, m * N, activation);
                            cuda.Fill(paired.Storage, m * N, float.NaN);
                            Check(cuda.PromptPairFusedForTests(lane, activation, x.Storage, m, K, products, paired.Storage),
                                $"{shape}, {name}, activation {activation}: the fused tile did not run (kernel failures: {string.Join("; ", cuda.KernelFailures)})");
                            float[] want = expected.ToArray(), got = paired.ToArray();
                            Check(SameBits(want, got), $"{shape}, {name}, activation {activation}: the fused tile against the lane's products and GatedActivation: {FirstDiffer(want, got, N)}");
                            fused++;
                        }

                        lanesRun.Add(string.Create(CultureInfo.InvariantCulture, $"{lane}"));

                        // The pair as the library asks it, the products pinned to this lane: offered, measured, the composition's bits.
                        int position = cuda.RoutePositionForTests(type.Description, m, K, lane);
                        Check(position >= 0, $"{shape}, {name}: not among the product's candidates");
                        CudaBackend.PinnedRouteForTests = position;
                        try
                        {
                            for (int activation = 0; activation < 4; activation += 3)
                            {
                                cuda.StoredMatMul(x.Storage, gate.Storage, g.Storage, m, N, K);
                                cuda.StoredMatMul(x.Storage, up.Storage, u.Storage, m, N, K);
                                cuda.GatedActivation(g.Storage, u.Storage, expected.Storage, m * N, activation);
                                bool? offered = cuda.StoredEpilogueFused(0, activation, type.Description, m, N, K);
                                if (tileHidden)
                                {
                                    Check(offered == false && cuda.PromptPairLaneForTests(type.Description, activation, m, N, K) is null,
                                        $"{shape}, {name}: tile.gated hidden, the pair still offers its fused tile ({offered})");
                                    continue;
                                }

                                Check(cuda.PromptPairLaneForTests(type.Description, activation, m, N, K) is int offer && (offer & ~4096) == lane,
                                    $"{shape}, {name}, activation {activation}: the pair offers no fused tile for the products' lane ({cuda.PromptPairLaneForTests(type.Description, activation, m, N, K)})");
                                cuda.Fill(paired.Storage, m * N, float.NaN);
                                Check(cuda.StoredMatMulGatedPair(activation, x.Storage, m, K, products, paired.Storage), $"{shape}, {name}, activation {activation}: the pair did not run");
                                float[] want = expected.ToArray(), got = paired.ToArray();
                                Check(SameBits(want, got), $"{shape}, {name}, activation {activation}: the pair at its measured choice against the products and GatedActivation: {FirstDiffer(want, got, N)}");
                                measured++;
                                chosenFused += cuda.PromptPairChoiceForTests(type.Description, activation, m, N, K) == 1 ? 1 : 0;
                            }
                        }
                        finally
                        {
                            CudaBackend.PinnedRouteForTests = pinnedBefore;
                        }
                    }
                }
            }
        }
        finally
        {
            CudaBackend.PinnedRouteForTests = pinnedBefore;
        }

        Console.WriteLine($"    {fused} fused tiles bit for bit (lanes {string.Join(", ", lanesRun)}); {measured} pairs through StoredMatMulGatedPair the composition's bits, {chosenFused} of them settled on the fused tile{(tileHidden ? "; tile.gated hidden: the composition alone" : "")}");
    }
}
