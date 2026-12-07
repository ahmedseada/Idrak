// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Gpu.Vulkan;

// Vulkan's operands, norms and fused passes (VulkanBackend.Fused.cs): each lane against the CPU's results, on the Vulkan
// device itself.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanOperandGroup =
    [
        ("vulkan fused heads: every lane of the queries' and keys' norms with the rotation (a workgroup a head at each width and reduction, a team of a subgroup's lanes a head at each width) gives the CPU's heads (norms or none, every pair or some, interleaved or not, values copied, a cache at a position with padded rows) within the sums' rounding, the same bits on every run", VulkanHeadRowLanes),
    ];

    // NormRopeHeads by each candidate the device measures (VulkanBackend.HeadRowCandidates, forced by HeadRowsLane) against
    // the CPU's pass on the same operands.
    internal static void VulkanHeadRowLanes(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(53);
        const int Batch = 2, Steps = 3, Heads = 4, KvHeads = 2, Positions = 16;
        int[] candidates = backend.HeadRowCandidates;
        int teams = candidates.Count(c => (c & (1 << 22)) != 0), cases = 0;
        float[] Draw(int count, double low, double span) => [.. Enumerable.Range(0, count).Select(_ => (float)(low + random.NextDouble() * span))];
        try
        {
            foreach (int cols in new[] { 128, 80 })
            {
                foreach (int half in new[] { cols / 2, 16, 0 })
                {
                    foreach (bool interleaved in new[] { false, true })
                    {
                        foreach (bool norms in new[] { true, false })
                        {
                            foreach (bool cache in new[] { false, true })
                            {
                                int rows1 = Batch * Steps * Heads, rows2 = Batch * Steps * KvHeads;
                                int capacity = cache ? 8 : Steps, stride = cache ? cols + 4 : cols;
                                var data = new[]
                                {
                                    Draw(rows1 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(cols, -0.5, 2), Draw(cols, -0.5, 2),
                                    Draw(Positions * Math.Max(half, 1), -1, 2), Draw(Positions * Math.Max(half, 1), -1, 2), [3f, 5f, 9f], [2f],
                                };

                                // The pass on `on` by the lane in force: queries, keys and values as written.
                                float[][] Run(Device on)
                                {
                                    var t = data.Select((values, i) => Tensor.From(values, [values.Length], on)).ToArray();
                                    using var yq = Tensor.Zeros([rows1 * cols], on);
                                    using var yk = Tensor.Zeros([Batch * KvHeads * capacity * stride], on);
                                    using var yv = Tensor.Zeros([Batch * KvHeads * capacity * stride], on);
                                    try
                                    {
                                        bool ran = on.Backend.NormRopeHeads(t[0].Storage, t[1].Storage, t[2].Storage, Batch, Steps, Heads, KvHeads, cols,
                                            norms ? t[3].Storage : null, 1e-6f, 0.5f, norms ? t[4].Storage : null, 1e-5f, 0f,
                                            half > 0 ? t[5].Storage : null, half > 0 ? t[6].Storage : null, half > 0 ? t[7].Storage : null, half, interleaved,
                                            yq.Storage, yk.Storage, yv.Storage, cache ? t[8].Storage : null, capacity, stride);
                                        Check(ran, $"NormRopeHeads did not run on {on}");
                                        return [yq.ToArray(), yk.ToArray(), yv.ToArray()];
                                    }
                                    finally
                                    {
                                        foreach (var tensor in t)
                                        {
                                            tensor.Dispose();
                                        }
                                    }
                                }

                                VulkanBackend.HeadRowsLane = null;
                                var expected = Run(Device.Cpu);
                                foreach (int lane in candidates)
                                {
                                    VulkanBackend.HeadRowsLane = lane;
                                    var first = Run(device);
                                    var second = Run(device);
                                    string what = $"lane {lane:x}, cols {cols}, {half} pairs{(interleaved ? " interleaved" : "")}, {(norms ? "norms" : "no norm")}{(cache ? ", a cache" : "")}";
                                    for (int i = 0; i < 3; i++)
                                    {
                                        AssertClose(expected[i], first[i], 2e-5f, $"{what}: {(i == 0 ? "queries" : i == 1 ? "keys" : "values")}");
                                        Check(first[i].AsSpan().SequenceEqual(second[i]), $"{what}: two runs differ");
                                    }

                                    cases++;
                                }
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            VulkanBackend.HeadRowsLane = null;
        }

        Check(teams > 0 || !backend.Limits.SubgroupReductions, "the device has subgroup shuffles, yet no team lane is a candidate");
        Console.WriteLine($"  {candidates.Length} lanes ({teams} a team a head), {cases} lane and shape cases: the CPU's heads");
    }
}
