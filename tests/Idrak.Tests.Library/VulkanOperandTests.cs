// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Gpu.Vulkan;

// Vulkan's operands, norms and fused passes (VulkanBackend.Fused.cs, VulkanBackend.Strided.cs): each lane against the
// CPU's results, on the Vulkan device itself.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanOperandGroup =
    [
        ("vulkan fused heads: every lane of the queries' and keys' norms with the rotation (a workgroup a head at each width and reduction, a team of a subgroup's lanes a head at each width) gives the CPU's heads (norms or none, every pair or some, interleaved or not, values copied, a cache at a position with padded rows) within the sums' rounding, the same bits on every run", VulkanHeadRowLanes),
        ("vulkan strided copy: views of floats and of a type's codes of 1, 2, 4 and 8 bytes (permutations, slices at an offset, broadcasts, steps, one element) are copied on the device as the CPU copies them, bit for bit, with no host copy", VulkanStridedCopy),
        ("vulkan fused passes: a group of 2 or 3 stored weights sharing x (types of blocks starting on words and not, a float of 2 bytes) in one dispatch at each group gives each output the bits of the rows lane's own dispatch at that group (1 to 8 rows, rows not filling a workgroup), and the measured group gives the bits of one of its lanes", VulkanStoredGroups),
    ];

    // StoredMatMulManyKernel's lanes (VulkanBackend.Many.cs): each one dispatch at a group against the rows lane's own
    // dispatches at that group, the split lane against each product's measured lane, and the measured group against both.
    internal static void VulkanStoredGroups(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(59);
        int cases = 0;
        const int K = 512;
        foreach (var type in new[] { "q4_k", "q8_0", "q4_0", "iq4_nl", "float16" }.Select(name => BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase))))
        {
            if (type is null || !backend.Reads(type.Description))
            {
                continue;
            }

            foreach (int[] widths in new[] { new[] { 96, 40 }, new[] { 64, 24, 136 } })
            {
                foreach (int m in new[] { 1, 3, 8 })
                {
                    using var noGrad = Autograd.NoGrad();
                    using var x = Tensor.From([.. Enumerable.Range(0, m * K).Select(_ => (float)(random.NextDouble() * 2 - 1))], [m, K], device);
                    var weights = widths.Select(n => Tensor.Stored(type, [.. Enumerable.Range(0, n * K).Select(_ => (float)(random.NextDouble() - 0.5))], [n, K], device)).ToArray();
                    var outputs = widths.Select(n => Tensor.Zeros([m, n], device)).ToArray();
                    var own = widths.Select(n => Tensor.Zeros([m, n], device)).ToArray();
                    try
                    {
                        var group = widths.Select((n, p) => (weights[p].Storage, outputs[p].Storage, n)).ToArray();
                        string what = $"{type.Name}, {widths.Length} weights, {m} rows";
                        for (int g = 0; g < VulkanKernels.DescribedGroups.Length; g++)
                        {
                            Check(backend.StoredManyLane(1 + g, x.Storage, m, K, group), $"{what}: the one dispatch at group {VulkanKernels.DescribedGroups[g]} runs");
                            for (int p = 0; p < widths.Length; p++)
                            {
                                Check(backend.StoredRowsLane(g, x.Storage, weights[p].Storage, own[p].Storage, m, widths[p], K), $"{what}: the rows lane at group {VulkanKernels.DescribedGroups[g]} runs");
                                Check(outputs[p].ToArray().AsSpan().SequenceEqual(own[p].ToArray()), $"{what}, group {VulkanKernels.DescribedGroups[g]}: weight {p}'s output has the bits of its own dispatch");
                            }

                            cases++;
                        }

                        // The measured group: each output the bits of the split lane's or of its one dispatch's.
                        Check(backend.StoredManyLane(0, x.Storage, m, K, group), $"{what}: the split lane runs");
                        var split = outputs.Select(o => o.ToArray()).ToArray();
                        Check(device.Backend.StoredMatMulMany(x.Storage, m, K, group), $"{what}: the measured group runs");
                        bool asSplit = outputs.Select((o, p) => o.ToArray().AsSpan().SequenceEqual(split[p])).All(same => same);
                        bool asOne = Enumerable.Range(0, VulkanKernels.DescribedGroups.Length).Any(g =>
                        {
                            for (int p = 0; p < widths.Length; p++)
                            {
                                backend.StoredRowsLane(g, x.Storage, weights[p].Storage, own[p].Storage, m, widths[p], K);
                            }

                            return outputs.Select((o, p) => o.ToArray().AsSpan().SequenceEqual(own[p].ToArray())).All(same => same);
                        });
                        Check(asSplit || asOne, $"{what}: the measured group gives the bits of one of its lanes");
                    }
                    finally
                    {
                        foreach (var t in weights.Concat(outputs).Concat(own))
                        {
                            t.Dispose();
                        }
                    }
                }
            }
        }

        Check(cases >= 4 * 3 * 2 * 3, $"only {cases} groups checked");
        Console.WriteLine($"  {cases} groups: each output the bits of its own rows dispatch at the group");
    }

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

    // StridedCopy of views on the device against the CPU's copy of the same view of the same bytes.
    internal static void VulkanStridedCopy(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own kernel (not on {device})");
            return;
        }

        var random = new Random(59);
        IElementType?[] types = [null, Idrak.Abstraction.Types.I8.Type, Idrak.Abstraction.Types.F16.Type, Idrak.Abstraction.Types.U32.Type, Idrak.Abstraction.Types.F64.Type];
        (int[] Shape, long[] Strides, long Offset)[] views =
        [
            ([4, 5, 6], [30, 6, 1], 0),                                          // as stored
            ([6, 5, 4], [1, 6, 30], 0),                                          // a permutation
            ([2, 3, 4], [30, 6, 1], 37),                                         // a slice at an offset
            ([3, 4, 6], [0, 6, 1], 2),                                           // a broadcast
            ([7, 2], [3, 50], 1),                                                // steps
            ([2, 3, 2, 2, 2, 2], [60, 20, 10, 5, 2, 1], 0),                     // six dimensions
            ([], [], 41),                                                        // one element
            ([13], [9], 3),
        ];
        long before = Idrak.Abstraction.Operations.Kernels.HostCalls(backend);
        int copies = 0;
        foreach (var type in types)
        {
            int size = type is null ? 4 : (int)type.ByteCount(1);
            const int Elements = 120;
            var bytes = new byte[Elements * size];
            random.NextBytes(bytes);
            var words = new float[(bytes.Length + 3) / 4];
            Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
            foreach (var (shape, strides, offset) in views)
            {
                int total = shape.Aggregate(1, (a, b) => a * b);

                // y's bytes after the copy on `on` (y's words past the view's set beforehand, so a kept tail shows).
                byte[] Copied(Device on)
                {
                    var b = on.Backend;
                    var x = type is null ? b.Allocate(words.Length, zeroed: true) : b.Allocate(type, Elements, zeroed: true);
                    var y = type is null ? b.Allocate(total, zeroed: true) : b.Allocate(type, total, zeroed: true);
                    try
                    {
                        b.Upload(words.AsSpan(0, x.Length), x);
                        var tail = Enumerable.Repeat(BitConverter.Int32BitsToSingle(0x5A5A5A5A), y.Length).ToArray();
                        b.Upload(tail, y);
                        b.StridedCopy(x, offset, shape, strides, y);
                        var back = new float[y.Length];
                        b.Download(y, back);
                        var result = new byte[4 * back.Length];
                        Buffer.BlockCopy(back, 0, result, 0, result.Length);
                        return result;
                    }
                    finally
                    {
                        x.Release();
                        y.Release();
                    }
                }

                var host = Copied(Device.Cpu);
                var vulkan = Copied(device);
                Check(host.AsSpan(0, total * size).SequenceEqual(vulkan.AsSpan(0, total * size)),
                    $"{type?.Name ?? "floats"}: the view [{string.Join(", ", shape)}] by [{string.Join(", ", strides)}] at {offset} differs from the CPU's copy");
                copies++;
            }
        }

        long hostCalls = Idrak.Abstraction.Operations.Kernels.HostCalls(backend) - before;
        Check(hostCalls == 0, $"{hostCalls} strided copies took the host's path");
        Console.WriteLine($"  {copies} views copied as the CPU copies them, no host copy");
    }
}
