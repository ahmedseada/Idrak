// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Vulkan;

// Vulkan's prompt gate/up pair (VulkanBackend.PromptGated.cs): the fused tile of the products' prompt lane on the device
// itself, bit for bit against that lane's two products and GatedActivation; the pair through StoredMatMulGatedPair at its
// measured choice; the hide name that leaves the tile out.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanPromptPairGroup =
    [
        ("vulkan gated tile: IDRAK_VULKAN_HIDE's tile.gated leaves a prompt's fused gate/up tiles out (VulkanHide.PairTilesHidden), read by its name alone in any case, no feature hidden with it, and said so", VulkanGatedTileHide),
        ("vulkan gated tile: on the device: a prompt's gate/up pair (q4_k, q8_0 and q5_0; 70 and 129 rows of x over 150 rows of W of 2,048) by the fused tile of each prompt lane it pairs where the pair's kernel is made here (the decode tile in each shape; the cooperative_matrix2 int8 lane staged ahead over one and two tiles of x and its float16 lane staged ahead, where the device takes them), each activation (SiLU, GELU, ReLU, tanh · sigmoid): hidden act(gate) · up as that lane's two products and GatedActivation give it, bit for bit; through StoredMatMulGatedPair, the products pinned to each such lane and the pair measured, the composition's bits; the tiles hidden, the composition alone (StoredEpilogueFused false past 8 rows); each failure naming the lane, the type, the shape and the activation; on Vulkan devices", VulkanPromptPairOnDevice),
    ];

    internal static void VulkanGatedTileHide(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(VulkanGatedTileHide)))
        {
            return;
        }

        var hidden = VulkanHide.Parse("Tile.Gated");
        Check(hidden.PairTilesHidden && hidden.Hidden == VulkanFeatures.None && hidden.Said == "no tile.gated", $"tile.gated read by its name alone: {hidden.Said}");
        Check(!VulkanHide.Parse("coop2piped").PairTilesHidden && !VulkanHide.None.PairTilesHidden, "no tile.gated: the fused tiles offered");
        var both = VulkanHide.Parse("tile.gated, retime.passes");
        Check(both.PairTilesHidden && both.PassTiesInSegments && both.Hidden == VulkanFeatures.None, "tile.gated beside another of the tuner's ways");
    }

    internal static void VulkanPromptPairOnDevice(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var vulkan = (VulkanBackend)device.Backend;
        const int K = 2048, N = 150;
        int[] shapes = [70, 129];
        IElementType[] types = [Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type, Idrak.Types.Q5_0.Type];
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

        int? pinnedBefore = VulkanBackend.PinnedRouteForTests;
        bool? hiddenBefore = VulkanBackend.PairTilesHiddenForTests;
        int fused = 0, measured = 0, chosenFused = 0;
        var lanesRun = new SortedSet<int>();
        try
        {
            using var noGrad = Autograd.NoGrad();
            foreach (var type in types)
            {
                var random = new Random(LaneBitsSeed("vulkan pair " + type.Name));
                using var gate = Tensor.Stored(type, LaneBitsBytes(type.Description, K, N, random), [N, K], device);
                using var up = Tensor.Stored(type, LaneBitsBytes(type.Description, K, N, random), [N, K], device);
                int[] lanes = vulkan.PairLanesForTests(type.Description, K);
                Check(lanes.Length > 0, $"{type.Name}: no prompt lane a fused tile pairs among the product's candidates");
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
                    foreach (int lane in lanes)
                    {
                        string name = string.Create(CultureInfo.InvariantCulture, $"lane {lane}");
                        int position = vulkan.PromptPositionForTests(type.Description, K, lane);
                        Check(position >= 0, $"{shape}, {name}: not among the product's candidates");
                        VulkanBackend.PinnedRouteForTests = position;
                        try
                        {
                            // The lane's two products, then each activation: the composition the fused tile must give bit for bit.
                            vulkan.StoredMatMul(x.Storage, gate.Storage, g.Storage, m, N, K);
                            vulkan.StoredMatMul(x.Storage, up.Storage, u.Storage, m, N, K);
                            for (int activation = 0; activation < 4; activation++)
                            {
                                vulkan.GatedActivation(g.Storage, u.Storage, expected.Storage, m * N, activation);
                                vulkan.Fill(paired.Storage, m * N, float.NaN);
                                Check(vulkan.PromptPairFusedForTests(lane, activation, x.Storage, m, K, products, paired.Storage),
                                    $"{shape}, {name}, activation {activation}: the fused tile did not run ({vulkan.KernelFailures.Count} kernel failures: {string.Join("; ", vulkan.KernelFailures)})");
                                float[] want = expected.ToArray(), got = paired.ToArray();
                                Check(SameBits(want, got), $"{shape}, {name}, activation {activation}: the fused tile against the lane's products and GatedActivation: {FirstDiffer(want, got, N)}");
                                fused++;
                            }

                            lanesRun.Add(lane);

                            // The pair as the library asks it, the products pinned to this lane: offered, measured, the composition's bits.
                            VulkanBackend.PairTilesHiddenForTests = false;
                            for (int activation = 0; activation < 4; activation += 3)
                            {
                                vulkan.GatedActivation(g.Storage, u.Storage, expected.Storage, m * N, activation);
                                Check(vulkan.PromptPairLaneForTests(type.Description, activation, m, N, K) == lane,
                                    $"{shape}, {name}, activation {activation}: the pair offers no fused tile for the products' lane ({vulkan.PromptPairLaneForTests(type.Description, activation, m, N, K)})");
                                Check(vulkan.StoredEpilogueFused(0, activation, type.Description, m, N, K) != false, $"{shape}, {name}, activation {activation}: StoredEpilogueFused says no pair pass");
                                vulkan.Fill(paired.Storage, m * N, float.NaN);
                                Check(vulkan.StoredMatMulGatedPair(activation, x.Storage, m, K, products, paired.Storage), $"{shape}, {name}, activation {activation}: the pair did not run");
                                float[] want = expected.ToArray(), got = paired.ToArray();
                                Check(SameBits(want, got), $"{shape}, {name}, activation {activation}: the pair at its measured choice against the products and GatedActivation: {FirstDiffer(want, got, N)}");
                                measured++;
                                chosenFused += vulkan.PromptPairChoiceForTests(type.Description, activation, m, N, K) == 1 ? 1 : 0;
                            }

                            // Hidden: the composition alone, StoredEpilogueFused false past 8 rows.
                            VulkanBackend.PairTilesHiddenForTests = true;
                            Check(vulkan.StoredEpilogueFused(0, 0, type.Description, m, N, K) == false && vulkan.PromptPairLaneForTests(type.Description, 0, m, N, K) is null,
                                $"{shape}, {name}: the tiles hidden, the pair still offers its fused tile");
                            VulkanBackend.PairTilesHiddenForTests = hiddenBefore;
                        }
                        finally
                        {
                            VulkanBackend.PinnedRouteForTests = pinnedBefore;
                            VulkanBackend.PairTilesHiddenForTests = hiddenBefore;
                        }
                    }
                }
            }
        }
        finally
        {
            VulkanBackend.PinnedRouteForTests = pinnedBefore;
            VulkanBackend.PairTilesHiddenForTests = hiddenBefore;
        }

        Console.WriteLine($"    {fused} fused tiles bit for bit (lanes {string.Join(", ", lanesRun)}); {measured} pairs through StoredMatMulGatedPair the composition's bits, {chosenFused} of them settled on the fused tile");
    }
}
