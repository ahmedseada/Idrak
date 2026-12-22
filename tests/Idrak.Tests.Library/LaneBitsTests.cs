// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices.Cpu;

// Proof 1: the CPU's lanes give the same bits on any CPU. The described lane over stored weights (the bits recorded by
// commit 3f1c53e2's lane-bits test for each type's description and the types made of a description alone, the fallbacks'
// types' by commit d7adc2d3's lanes; the written lanes are gone) and the operations of the new design by every width that runs here (each width forced in turn): one
// list of hashes holds on every CPU and instruction set.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] LaneBitsGroup =
    [
        ("lane bits: the CPU's described lane over stored weights (q4_k, q4_0, mxfp4, q6_k, bfloat16, float64, int2 and int64 from their types' descriptions, the codebooks with sign vectors iq2_xxs, iq2_xs, iq2_s, iq3_xxs and iq3_s, a row of x alone by the deposit lanes too, and float8_e4m3 and float8_e5m2, one-byte codes read through their table by the float32 lane's kernels; the types made of a description alone, int8 groups under a shared float32 level among them, and the fallbacks' types, each taking the reading no built-in type takes (codes one value at a time, through the byte table, a codebook's entries of 2 and 1 values, factors a lane at a time), by 128 rows too; 1, 3, 4, 5, 9 and 70 rows of fixed operands) gives commit 3f1c53e2's recorded bits (the shared levels' and the fallbacks' recorded since) by every instruction set that runs here, and the new design's operations (element-wise, rows, products, attention, sums) give one hash each by every width (512, 256, 128 bits, one float): the same list on any CPU", LaneBits),
        ("lane bits: the gate/up pair's one pass over stored weights (StoredMatMulGatedPair: q4_k, q8_0, tq1_0, iq1_s, q5_0, int8 rows under a float32 scale, float16, bfloat16 and float32; 1, 3, 70 and 128 rows; SiLU, GELU, ReLU and tanh · sigmoid) gives act(gate) · up as the two products alone and GatedActivation give it, bit for bit, and the grouped products (StoredMatMulMany: the two, and three of 75, 75 and 29 rows as a block's queries, keys and values are) each product's own bits", GatedPairBits),
        ("x digits: a group of products of one x (queries, keys and values of 256, 128 and 128 rows; q4_k, q8_0, iq1_s and mxfp4; 3, 19, 70 and 128 rows) gives each product's own bits, by the group's split runs (x rounded once for all of them: a prompt's grouped pass, a few rows' split launches) and, where the device writes x's digits for them (Backend.StoredXLayout), by the residual norm writing x with its digits then the products over those digits (StoredMatMulOnDigits), the norm's x its plain pass's; the gated activation writing its digits for the down projection likewise; on CUDA some of them read digits a writer wrote (their lanes taking x as digits; unless IDRAK_CUDA_HIDE=writers); on HIP, which writes no digits (its lanes read x as float32), a few rows' split by each product's own lane; every route of each shape pinned in turn (one lane of each), the tuner off: nothing measured", GroupDigitsBits),
        ("lane bits: float16 rows holding infinities, NaNs (in some spans of 1024 values, so a span's plain read and one with its specials both run), subnormals and signed zeros, by every lane that reads them at 1, 8 and 37 rows of x: each output the float64 sum of the stored values times x within float32's rounding, an infinity or a NaN where that sum is one", HalfSpecialsRead),
    ];

    internal static void HalfSpecialsRead(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(HalfSpecialsRead)))
        {
            return;
        }

        // Rows of float16 codes: random values (subnormals among them), one with +inf in its second span of 1024, one with a
        // NaN in its first, one with -inf and +inf (a NaN sum), one of subnormals alone, one of zeros of both signs.
        const int K = 2048, N = 6;
        var random = new Random(LaneBitsSeed("float16 specials"));
        var codes = new ushort[N * K];
        for (int p = 0; p < K; p++)
        {
            double v = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()) * 0.02;
            codes[p] = p % 97 == 3 ? (ushort)(random.Next(1, 0x400) | (random.Next(2) << 15)) : BitConverter.HalfToUInt16Bits((Half)v);
            codes[4 * K + p] = (ushort)(random.Next(1, 0x400) | (random.Next(2) << 15));
            codes[5 * K + p] = (ushort)(random.Next(2) << 15);
        }

        Array.Copy(codes, 0, codes, K, K);
        Array.Copy(codes, 0, codes, 2 * K, K);
        Array.Copy(codes, 0, codes, 3 * K, K);
        codes[K + 1500] = 0x7C00;
        codes[2 * K + 100] = 0x7E01;
        codes[3 * K + 5] = 0xFC00;
        codes[3 * K + 1800] = 0x7C00;
        var words = new float[N * K / 2];
        Buffer.BlockCopy(codes, 0, words, 0, codes.Length * 2);
        var d = Idrak.Abstraction.Types.F16.Type.Description;
        var lanes = CpuBackend.DescribedLanesOf(d, K);
        int checkedOutputs = 0;
        foreach (int m in (int[])[1, 8, 37])
        {
            var x = LaneBitsValues(random, (long)m * K);
            for (int lane = 0; lane < lanes.Count; lane++)
            {
                var y = new float[m * N];
                Check(CpuBackend.DescribedRowLane(lane, d, words, words.Length, x, y, m, N, K), $"float16, {m} rows: its {lanes[lane]} does not run here");
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < N; j++)
                    {
                        double sum = 0, size = 0;
                        for (int p = 0; p < K; p++)
                        {
                            double t = (double)BitConverter.UInt16BitsToHalf(codes[j * K + p]) * x[i * K + p];
                            sum += t;
                            size += Math.Abs(t);
                        }

                        float got = y[i * N + j];
                        bool right = double.IsNaN(sum) ? float.IsNaN(got) : double.IsInfinity(sum) ? got == (float)sum : Math.Abs(got - sum) <= 1e-5 * size + 1e-30;
                        Check(right, $"float16 by its {lanes[lane]}, {m} rows: output ({i}, {j}) is {got:R}, the float64 sum {sum:R} (terms' size {size:R})");
                        checkedOutputs++;
                    }
                }
            }
        }

        Console.WriteLine($"    {checkedOutputs} outputs over float16 rows with infinities, NaNs, subnormals and signed zeros, each the float64 sum's (within float32's rounding) or its special");
    }

    // A group of products of one x against each product alone (the grouped pass, and the products over the digits a norm
    // wrote for them where the device writes them), and the down projection over the gated activation's digits, on CUDA, Vulkan or HIP.
    internal static void GroupDigitsBits(Device device)
    {
        if (device.Backend is CpuBackend)
        {
            return;                                                              // (the CPU's group is LaneBits' and GatedPairBits')
        }

        // Each route of each shape pinned in turn (the products' lanes: one of each family, RouteCoverForTests), the tuner
        // off so nothing is measured: every lane a group may take is proven, not only the one a measurement would pick.
        bool cudaTunes = Idrak.Gpu.Cuda.CudaBackend.Autotune, vulkanTunes = Idrak.Gpu.Vulkan.VulkanBackend.Autotune, hipTunes = Idrak.Gpu.Hip.HipBackend.Autotune;
        Idrak.Gpu.Cuda.CudaBackend.Autotune = false;
        Idrak.Gpu.Vulkan.VulkanBackend.Autotune = false;
        Idrak.Gpu.Hip.HipBackend.Autotune = false;
        var counts = new int[4];
        try
        {
            foreach (string name in (string[])["q4_k", "q8_0", "iq1_s", "mxfp4"])
            {
                GroupDigitsBitsOf(device, name, counts);
            }
        }
        finally
        {
            Idrak.Gpu.Cuda.CudaBackend.Autotune = cudaTunes;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = vulkanTunes;
            Idrak.Gpu.Hip.HipBackend.Autotune = hipTunes;
            Idrak.Gpu.Cuda.CudaBackend.PinnedRouteForTests = Idrak.Gpu.Vulkan.VulkanBackend.PinnedRouteForTests = null;
        }

        var (routes, grouped, written, gatedWritten) = (counts[0], counts[1], counts[2], counts[3]);
        Console.WriteLine($"    {routes} routes pinned: {grouped} groups' split runs, {written} groups and {gatedWritten} down projections over digits their writer wrote: each product's own bits");
        bool cudaWriters = device.Backend is Idrak.Gpu.Cuda.CudaBackend
                           && !(Environment.GetEnvironmentVariable("IDRAK_CUDA_HIDE") ?? "").Split(',').Any(s => s.Trim() == "writers");
        if (cudaWriters)
        {
            Check(written + gatedWritten > 0, $"CUDA wrote x's digits for {written} groups and {gatedWritten} down projections: none");
        }

        Check(grouped > 0, $"no group's split runs on {device}");
    }

    // GroupDigitsBits for type `name`: each shape, each route pinned in turn; counts: routes, groups' split runs, groups and
    // down projections over a writer's digits.
    private static void GroupDigitsBitsOf(Device device, string name, int[] counts)
    {
        var backend = device.Backend;
        const int K = 512, H = 256;
        const float Eps = 1e-6f;
        int[] columns = [256, 128, 128];
        static bool Same(float[] a, float[] b) => a.AsSpan().SequenceEqual(b);
        if (Idrak.BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase)) is not { } type || !backend.Reads(type.Description))
        {
            return;
        }

        var random = new Random(LaneBitsSeed("group digits " + name));
        using var noGrad = Autograd.NoGrad();
        var weights = columns.Select(n => Tensor.Stored(type, LaneBitsBytes(type.Description, K, n, random), [n, K], device)).ToArray();
        using var down = Tensor.Stored(type, LaneBitsBytes(type.Description, H, 64, random), [64, H], device);
        using var gain = Tensor.From([.. Enumerable.Range(0, K).Select(_ => random.NextSingle() + 0.5f)], [K], device);
        try
        {
            foreach (int m in (int[])[3, 19, 70, 128])
            {
                using var a = Tensor.From(LaneBitsValues(random, (long)m * K), [m, K], device);
                using var b = Tensor.From(LaneBitsValues(random, (long)m * K), [m, K], device);
                using var sum = Tensor.Empty([m, K], device);
                using var y = Tensor.Empty([m, K], device);
                backend.AddRmsNormAffine(a.Storage, b.Storage, sum.Storage, gain.Storage, y.Storage, m, K, Eps, 0f);
                using var gateIn = Tensor.From(LaneBitsValues(random, (long)m * H), [m, H], device);
                using var upIn = Tensor.From(LaneBitsValues(random, (long)m * H), [m, H], device);
                var outputs = columns.Select(n => Tensor.Empty([m, n], device)).ToArray();
                try
                {
                    int[] cover = backend switch
                    {
                        Idrak.Gpu.Cuda.CudaBackend cuda => cuda.RouteCoverForTests(weights[0].Storage, m, K),
                        Idrak.Gpu.Vulkan.VulkanBackend vulkan => vulkan.RouteCoverForTests(y.Storage, weights[0].Storage, outputs[0].Storage, m, columns[0], K),
                        _ => [0],
                    };
                    foreach (int route in cover)
                    {
                        Idrak.Gpu.Cuda.CudaBackend.PinnedRouteForTests = Idrak.Gpu.Vulkan.VulkanBackend.PinnedRouteForTests = route;
                        counts[0]++;
                        GroupDigitsRoute(backend, $"{name}, {m} rows, route {route}", m, K, H, Eps, columns, weights, down, gain, a, b, sum, y, gateIn, upIn, outputs, counts);
                    }
                }
                finally
                {
                    Idrak.Gpu.Cuda.CudaBackend.PinnedRouteForTests = Idrak.Gpu.Vulkan.VulkanBackend.PinnedRouteForTests = null;
                    foreach (var output in outputs)
                    {
                        output.Dispose();
                    }
                }
            }
        }
        finally
        {
            foreach (var weight in weights)
            {
                weight.Dispose();
            }
        }

        // One route's checks: each product alone, the group's split runs, the products over the norm's digits, the down
        // projection over the gated activation's digits.
        static void GroupDigitsRoute(Backend backend, string what, int m, int k, int h, float eps, int[] columns, Tensor[] weights, Tensor down, Tensor gain,
            Tensor a, Tensor b, Tensor sum, Tensor y, Tensor gateIn, Tensor upIn, Tensor[] outputs, int[] counts)
        {
            var device = y.Device;
            var own = new float[3][];
            for (int j = 0; j < 3; j++)
            {
                backend.StoredMatMul(y.Storage, weights[j].Storage, outputs[j].Storage, m, columns[j], k);
                own[j] = outputs[j].ToArray();
            }

            // The group's split runs: a prompt's grouped pass (each product by its own lane), a few rows' split launches.
            (Storage Values, Storage Output, int Columns)[] group = [.. Enumerable.Range(0, 3).Select(j => (weights[j].Storage, outputs[j].Storage, columns[j]))];
            foreach (var output in outputs)
            {
                backend.Fill(output.Storage, output.Size, float.NaN);
            }

            bool? split = m > 8 ? (bool?)(backend.StoredMatMulManyAvailable(m) && backend.StoredMatMulMany(y.Storage, m, k, group))
                : backend switch
                {
                    Idrak.Gpu.Cuda.CudaBackend cuda => cuda.StoredGroupSplitForTests(y.Storage, m, k, group),
                    Idrak.Gpu.Vulkan.VulkanBackend vulkan => vulkan.StoredGroupSplitForTests(y.Storage, m, k, group),
                    Idrak.Gpu.Hip.HipBackend hip => hip.StoredGroupSplitForTests(y.Storage, m, k, group),
                    _ => null,
                };
            if (split == true)
            {
                Check(Enumerable.Range(0, 3).All(j => Same(outputs[j].ToArray(), own[j])), $"{what}: the group's split runs give each product's own bits");
                counts[1]++;
            }

            // The norm writing x's digits in the layout the group takes, then the group over them.
            if (backend.StoredXLayout(m, k, [(weights[0].Storage, columns[0]), (weights[1].Storage, columns[1]), (weights[2].Storage, columns[2])]) is { } layout)
            {
                using var sum2 = Tensor.Empty([m, k], device);
                using var y2 = Tensor.Empty([m, k], device);
                using var digits = backend.AddRmsNormAffineDigits(a.Storage, b.Storage, sum2.Storage, gain.Storage, y2.Storage, m, k, eps, 0f, layout);
                if (digits is not null)
                {
                    Check(Same(y2.ToArray(), y.ToArray()) && Same(sum2.ToArray(), sum.ToArray()), $"{what}: the norm writing digits gives its plain pass's x and sum");
                    foreach (var output in outputs)
                    {
                        backend.Fill(output.Storage, output.Size, float.NaN);
                    }

                    Check(backend.StoredMatMulOnDigits(y2.Storage, digits, m, k, group), $"{what}: the products over the norm's digits run");
                    Check(Enumerable.Range(0, 3).All(j => Same(outputs[j].ToArray(), own[j])), $"{what}: the products over the norm's digits give each product's own bits");
                    counts[2]++;
                }
            }

            // The gated activation writing its digits for the down projection, then the down projection over them.
            using var hidden = Tensor.Empty([m, h], device);
            using var downOwn = Tensor.Empty([m, 64], device);
            backend.GatedActivation(gateIn.Storage, upIn.Storage, hidden.Storage, m * h, 0);
            backend.StoredMatMul(hidden.Storage, down.Storage, downOwn.Storage, m, 64, h);
            if (backend.StoredXLayout(m, h, [(down.Storage, 64)]) is { } downLayout)
            {
                using var hidden2 = Tensor.Empty([m, h], device);
                using var downOut = Tensor.Empty([m, 64], device);
                using var digits = backend.GatedActivationDigits(gateIn.Storage, upIn.Storage, hidden2.Storage, m * h, 0, downLayout);
                if (digits is not null)
                {
                    Check(Same(hidden2.ToArray(), hidden.ToArray()), $"{what}: the gated activation writing digits gives its plain pass's outputs");
                    Check(backend.StoredMatMulOnDigits(hidden2.Storage, digits, m, h, [(down.Storage, downOut.Storage, 64)]), $"{what}: the down projection over the activation's digits runs");
                    Check(Same(downOut.ToArray(), downOwn.ToArray()), $"{what}: the down projection over the activation's digits gives its own bits");
                    counts[3]++;
                }
            }
        }
    }

    internal static void GatedPairBits(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(GatedPairBits)))
        {
            return;
        }

        // The pair pass against the products it fuses, by the same lanes: the CPU's ties held to their head to head's
        // winners. Re-timed in the pass (CpuRetimes.GroupPoint), a tie may run its other lane on the pair's first call
        // while the reference products took the first (float32's widths sum in other orders): allowed in use, not what
        // this compares.
        using var held = new HeldChoices(device);
        var backend = device.Backend;
        var types = new (string Name, IElementType Type, int K, int N)[]
        {
            ("q4_k", Idrak.Types.Q4_K.Type, 512, 75), ("q8_0", Idrak.Types.Q8_0.Type, 320, 75), ("tq1_0", Idrak.Types.TQ1_0.Type, 512, 75),
            ("iq1_s", Idrak.Types.IQ1_S.Type, 512, 75), ("q5_0", Idrak.Types.Q5_0.Type, 320, 75), ("int8 rows", Idrak.Abstraction.Types.I8.Type.ForRow(320), 320, 75),
            ("float16", Idrak.Abstraction.Types.F16.Type, 520, 75), ("bfloat16", Idrak.Abstraction.Types.BF16.Type, 520, 75), ("float32", Idrak.Abstraction.Types.F32.Type, 520, 75),
        };
        int checkedPairs = 0;
        foreach (var (name, type, k, n) in types)
        {
            var random = new Random(LaneBitsSeed("pair " + name));
            using var gate = Tensor.Stored(type, LaneBitsBytes(type.Description, k, n, random), [n, k], device);
            using var up = Tensor.Stored(type, LaneBitsBytes(type.Description, k, n, random), [n, k], device);
            using var third = Tensor.Stored(type, LaneBitsBytes(type.Description, k, 29, random), [29, k], device);
            foreach (int m in (int[])[1, 3, 70, 128])
            {
                using var x = Tensor.From(LaneBitsValues(random, (long)m * k), [m, k], device);
                using var g = Tensor.Empty([m * n], device);
                using var u = Tensor.Empty([m * n], device);
                using var hidden = Tensor.Empty([m * n], device);
                using var gate2 = Tensor.Empty([m * n], device);
                using var up2 = Tensor.Empty([m * n], device);
                using var paired = Tensor.Empty([m * n], device);
                backend.StoredMatMul(x.Storage, gate.Storage, g.Storage, m, n, k);
                backend.StoredMatMul(x.Storage, up.Storage, u.Storage, m, n, k);
                float[] gateValues = g.ToArray(), upValues = u.ToArray();
                Check(backend.StoredMatMulMany(x.Storage, m, k, [(gate.Storage, gate2.Storage, n), (up.Storage, up2.Storage, n)]), $"{name}, {m} rows: no grouped pass");
                Check(gate2.ToArray().AsSpan().SequenceEqual(gateValues) && up2.ToArray().AsSpan().SequenceEqual(upValues), $"{name}, {m} rows: the grouped products differ from each one's own");
                using var t1 = Tensor.Empty([m * 29], device);
                using var t2 = Tensor.Empty([m * 29], device);
                backend.StoredMatMul(x.Storage, third.Storage, t1.Storage, m, 29, k);
                Check(backend.StoredMatMulMany(x.Storage, m, k, [(gate.Storage, gate2.Storage, n), (up.Storage, up2.Storage, n), (third.Storage, t2.Storage, 29)]), $"{name}, {m} rows: no grouped pass of three");
                Check(gate2.ToArray().AsSpan().SequenceEqual(gateValues) && up2.ToArray().AsSpan().SequenceEqual(upValues) && t2.ToArray().AsSpan().SequenceEqual(t1.ToArray()),
                    $"{name}, {m} rows: the grouped products of three differ from each one's own");
                for (int activation = 0; activation < 4; activation++)
                {
                    backend.GatedActivation(g.Storage, u.Storage, hidden.Storage, m * n, activation);
                    Check(backend.StoredEpilogueFused(0, activation, type.Description, m, n, k) == true, $"{name}, {m} rows: the CPU says it has no pair pass for activation {activation}");
                    Check(backend.StoredMatMulGatedPair(activation, x.Storage, m, k, [(gate.Storage, gate2.Storage, n), (up.Storage, up2.Storage, n)], paired.Storage),
                        $"{name}, {m} rows, activation {activation}: no pair pass");
                    float[] expected = hidden.ToArray(), made = paired.ToArray();
                    int differ = Enumerable.Range(0, expected.Length).Count(i => BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(made[i]));
                    Check(differ == 0, $"{name}, {m} rows, activation {activation}: {differ} of {expected.Length} values differ from the products' and GatedActivation's");
                    checkedPairs++;
                }
            }
        }

        Console.WriteLine($"    {checkedPairs} pair passes, each act(gate) · up bit for bit as the products and GatedActivation make it");
    }

    private static float[] LaneBitsValues(Random random, long count) => [.. Enumerable.Range(0, (int)count).Select(_ => random.NextSingle() * 2 - 1)];

    // An operand set's seed from its name (FNV-1a over its characters: the same on every run and every machine).
    private static int LaneBitsSeed(string name)
    {
        uint hash = 2166136261;
        foreach (char c in name)
        {
            hash = (hash ^ c) * 16777619;
        }

        return (int)(hash & int.MaxValue);
    }

    // Types made of a description alone (registered nowhere, no conversion and no kernel of their own): a 3-bit code in a
    // 2-bit and a 1-bit plane with an E8M0 scale; a table of 16 fractions with a bfloat16 scale a 64 values; a 6-bit fp E2M3
    // in a 4-bit and a 2-bit plane with an E8M0 scale; 16-bit integers with a code offset of 0.5 and without; 32-bit
    // integers. Each with the row length it is multiplied with.
    private static (string Name, TypeDescription D, int K)[] LaneBitsDescribedOnly()
    {
        var e8m0 = Idrak.Abstraction.Types.F8E8M0.Type.Description.Code;
        double[] fractions = [-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1];
        var made = new (string Name, TypeDescription D, int K)[]
        {
            ("3-bit codes in two planes, offset -4, an E8M0 scale a 32 values",
                new TypeDescription(32, 13, NumberType.Integer(3, false), [new CodePlane(1, 2, 4), new CodePlane(9, 1, 8)], -4, [new BlockScale(e8m0, 32, 0)]), 96),
            ("a table of 16 fractions, two a byte, a bfloat16 scale a 64 values",
                new TypeDescription(64, 34, NumberType.Entries(4, fractions), [new CodePlane(2, 4, 2)], Scales: [new BlockScale(NumberType.Floating(8, 7), 64, 0)]), 192),
            ("fp6 E2M3 in a 4-bit and a 2-bit plane, an E8M0 scale a 32 values",
                new TypeDescription(32, 25, NumberType.Floating(2, 3, bias: 1, specials: FloatSpecials.None), [new CodePlane(1, 4, 32), new CodePlane(17, 2, 32)],
                    Scales: [new BlockScale(e8m0, 32, 0)]), 320),
            ("16-bit integers plus 0.5", new TypeDescription(1, 2, NumberType.Integer(16, true), [new CodePlane(0, 16, 1)], 0.5), 100),
            ("16-bit integers", new TypeDescription(1, 2, NumberType.Integer(16, true), [new CodePlane(0, 16, 1)]), 100),
            ("32-bit integers", new TypeDescription(1, 4, NumberType.Integer(32, true), [new CodePlane(0, 32, 1)]), 100),

            // A float32 level shared over a group of one-value blocks, after the group's codes, rows ending inside a period
            // (its tail's levels read as stored).
            ("int8 groups of 128, a float32 scale after them",
                new TypeDescription(1, 1, NumberType.Integer(8, true), [new CodePlane(0, 8, 1)], Scales: [new BlockScale(NumberType.Floating(8, 23), 128, 128)], Group: 128,
                    GroupBytes: 132), 384),
            ("int8 groups of 96, a float32 scale after them",
                new TypeDescription(1, 1, NumberType.Integer(8, true), [new CodePlane(0, 8, 1)], Scales: [new BlockScale(NumberType.Floating(8, 23), 96, 96)], Group: 96,
                    GroupBytes: 100), 480),
        };

        return made;
    }

    // Types made of a description alone that no built-in type is like, each forcing one of the described lane's ways of
    // reading what its kernels' usual ways do not take (no built-in type reaches them): codes one value at a time (6-bit
    // fields listed out of order, some across bytes, by the integer lane and by the float32 lane); codes through the
    // 256-byte table (6-bit numbers that are neither their bits nor their bits with the top one flipped); a codebook's
    // entries of 2 values and of 1, which the codebook's fast reading does not take; and scales and minimums read one lane at
    // a time (a 32-bit integer with a bias, a 16-bit float whose only special is a NaN, a 10-bit table's entry from two
    // pieces, a float64). Each with the row length it is multiplied with (a period and a short one) and the reading it forces
    // (CpuBackend.DescribedFallbacks).
    private static (string Name, TypeDescription D, int K, string Forces)[] LaneBitsFallbacks()
    {
        var e8m0 = Idrak.Abstraction.Types.F8E8M0.Type.Description.Code;
        // Value v's 6-bit field at bit 6 · ((13v + 5) mod 32) of the bytes from byte 1: listed, out of order, some across bytes.
        var scattered = Enumerable.Range(0, 32).Select(v => 6 * ((13 * v + 5) % 32)).Select(bit => new FieldPlace(1 + bit / 8, bit % 8)).ToArray();
        double[] fractions = [.. Enumerable.Range(0, 64).Select(c => Math.Round(Math.Tanh((c - 31.5) / 13), 5))];
        double[] shuffled = [.. Enumerable.Range(0, 64).Select(c => (double)((37 * c + 11) % 64 - 32))];
        double[] pairs = [.. Enumerable.Range(0, 32).Select(i => (double)((7 * i + 3) % 16 - 8))];
        double[] fours = [.. Enumerable.Range(0, 64).Select(i => (i / 4 >> i % 4 & 1) != 0 ? -1d : 1d)];
        double[] eights = [.. Enumerable.Range(0, 256 * 8).Select(i => (i / 8 >> i % 8 & 1) != 0 ? -1d : 1d)];
        double[] singles = [.. Enumerable.Range(0, 16).Select(i => (double)((5 * i + 2) % 16 - 8))];
        double[] tenBits = [.. Enumerable.Range(0, 1024).Select(c => Math.Round(Math.Sin(0.37 * c) / 2, 6))];
        return
        [
            ("6-bit codes listed out of order, some across bytes, offset -32, an E8M0 scale a 32 values",
                new TypeDescription(32, 25, NumberType.Integer(6, false), [new CodePlane(0, 6, 1, Places: scattered)], -32, [new BlockScale(e8m0, 32, 0)]), 288, "one by one"),
            ("a table of 64 fractions in 6-bit codes listed out of order, an E8M0 scale a 32 values",
                new TypeDescription(32, 25, NumberType.Entries(6, fractions), [new CodePlane(0, 6, 1, Places: scattered)], Scales: [new BlockScale(e8m0, 32, 0)]), 288, "one by one"),
            ("6-bit codes in a stream standing for a shuffle of -32 to 31, an E8M0 scale a 32 values",
                new TypeDescription(32, 25, NumberType.Entries(6, shuffled), [new CodePlane(1, 6, 1, Stream: true)], Scales: [new BlockScale(e8m0, 32, 0)]), 288, "table"),
            ("a codebook of 16 pairs, 4-bit indices, a sign vector a 4 values, a float16 scale a 32 values",
                new TypeDescription(32, 14, NumberType.Codebook(4, 2, pairs), [new CodePlane(2, 4, 16)],
                    Scales: [new BlockScale(NumberType.Floating(5, 10), 32, 0), new BlockScale(NumberType.Codebook(4, 4, fours), 4, 10)]), 288, "codebook"),
            ("a codebook of 16 single values, 4-bit indices, a sign vector an 8 values, an E8M0 scale a 32 values",
                new TypeDescription(32, 21, NumberType.Entries(4, singles), [new CodePlane(5, 4, 32)],
                    Scales: [new BlockScale(e8m0, 32, 0), new BlockScale(NumberType.Codebook(8, 8, eights), 8, 1)]), 288, "codebook"),
            ("4-bit codes, offset -8, a 32-bit integer scale plus 0.5 and a 16-bit float scale whose only special is a NaN, a 10-bit table's minimum from two pieces and a float64 minimum, each a 32 values",
                new TypeDescription(32, 32, NumberType.Integer(4, false), [new CodePlane(8, 4, 32)], -8,
                    [new BlockScale(NumberType.Integer(32, true), 32, 0, Bias: 0.5), new BlockScale(NumberType.Floating(5, 10, specials: FloatSpecials.AllOnesNaN), 32, 4)],
                    [new BlockScale(NumberType.Entries(10, tenBits), 32, 6, Pieces: [[new ScalePiece(6, 0, 8), new ScalePiece(7, 0, 2)]]), new BlockScale(NumberType.Floating(11, 52), 32, 24)]),
                288, "scalar"),
        ];
    }

    // n rows of k values of description d as stored, made from the description alone (never bytes an encoder wrote):
    // random bytes, then every float field whose type has codes that are not finite values (a value's code, a scale, a
    // minimum: IEEE's floats, E4M3's, E8M0's; at its planes' places, its offset or its pieces) set to a finite value of
    // either sign (an unsigned type's: positive), magnitude in [2^-4, 1): its exponent from its bias − 4 to its bias − 1, a
    // random mantissa. Every other field (integers, tables, codebook indices, floats with every code finite) stays random.
    private static byte[] LaneBitsBytes(TypeDescription d, int k, int n, Random random)
    {
        var bytes = new byte[n * (k / d.UnitValues) * d.UnitBytes];
        random.NextBytes(bytes);
        var factors = (d.Scales ?? []).Concat(d.Mins ?? []).Where(s => Bounded(s.Type)).ToArray();
        for (int at = 0; at < bytes.Length; at += d.UnitBytes)
        {
            var unit = bytes.AsSpan(at, d.UnitBytes);
            for (int v = 0; v < d.UnitValues && Bounded(d.Code); v += d.Code.Width)
            {
                ulong bits = FiniteBits(d.Code, random);
                int start = d.BlockStart(v), entry = v % d.Values / d.Code.Width;
                foreach (var plane in d.Planes)
                {
                    var (b, s) = plane.Place(entry);
                    Put(unit, 8L * (start + b) + s, plane.Bits, bits);
                    bits >>= plane.Bits;
                }
            }

            foreach (var scale in factors)
            {
                for (int v = 0; v < d.UnitValues; v += scale.Values)
                {
                    ulong bits = FiniteBits(scale.Type, random);
                    int origin = d.ScaleBase(scale, v), index = d.ScaleIndex(scale, v);
                    if (scale.Pieces is null)
                    {
                        Put(unit, 8L * (origin + scale.Offset) + (long)index * scale.Type.Bits, scale.Type.Bits, bits);
                        continue;
                    }

                    foreach (var piece in scale.Pieces[index])
                    {
                        Put(unit, 8L * (origin + piece.Offset) + piece.Shift, piece.Bits, bits);
                        bits >>= piece.Bits;
                    }
                }
            }
        }

        return bytes;

        static bool Bounded(NumberType t) => t is { Kind: NumberKind.Float, Width: 1 } && t.Specials != FloatSpecials.None;

        static ulong FiniteBits(NumberType t, Random random)
        {
            int low = Math.Max(t.Subnormals ? 1 : 0, t.ExponentBias - 4), high = Math.Max(low, t.ExponentBias - 1);
            ulong bits = (ulong)random.Next(low, high + 1) << t.Mantissa | (ulong)random.NextInt64() & ((1UL << t.Mantissa) - 1);
            return t.Signed && random.Next(2) == 1 ? bits | 1UL << (t.Exponent + t.Mantissa) : bits;
        }

        // `count` low bits of `value` at bit `bit` of `into` (little-endian), the other bits kept.
        static void Put(Span<byte> into, long bit, int count, ulong value)
        {
            for (int i = 0; i < count; i++, bit++)
            {
                int mask = 1 << (int)(bit & 7);
                into[(int)(bit >> 3)] = (byte)((value >> i & 1) != 0 ? into[(int)(bit >> 3)] | mask : into[(int)(bit >> 3)] & ~mask);
            }
        }
    }

    internal static void LaneBits(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(LaneBits)))
        {
            return;
        }

        var hashes = new Dictionary<string, System.Security.Cryptography.IncrementalHash>(StringComparer.Ordinal);
        var lanesOf = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        var order = new List<(string Key, string Lane)>();
        void Add(string key, string lane, ReadOnlySpan<byte> bytes)
        {
            string id = key + "\0" + lane;
            if (!hashes.TryGetValue(id, out var hash))
            {
                hashes[id] = hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
                order.Add((key, lane));
            }

            hash.AppendData(bytes);
        }

        int[] rows = [1, 3, 4, 5, 9, 70];
        var formats = new (string Name, IElementType Type, int K, int N)[]
        {
            ("q4_k", Idrak.Types.Q4_K.Type, 512, 37), ("q4_0", Idrak.Types.Q4_0.Type, 320, 37), ("mxfp4", Idrak.Types.MXFP4.Type, 320, 37),
            ("q6_k", Idrak.Types.Q6_K.Type, 768, 37), ("bfloat16", Idrak.Abstraction.Types.BF16.Type, 520, 37), ("bfloat16", Idrak.Abstraction.Types.BF16.Type, 4200, 9),
            ("int64 (no row scales)", Idrak.Abstraction.Types.I64.Type, 544, 37), ("float64", Idrak.Abstraction.Types.F64.Type, 2600, 9), ("int2", Idrak.Types.Int2.Type, 320, 37),
            ("iq2_xxs", Idrak.Types.IQ2_XXS.Type, 512, 37), ("iq2_xs", Idrak.Types.IQ2_XS.Type, 512, 37), ("iq2_s", Idrak.Types.IQ2_S.Type, 512, 37),
            ("iq3_xxs", Idrak.Types.IQ3_XXS.Type, 512, 37), ("iq3_s", Idrak.Types.IQ3_S.Type, 512, 37),
            ("float8_e4m3", Idrak.Abstraction.Types.F8E4M3.Type, 2060, 9), ("float8_e5m2", Idrak.Abstraction.Types.F8E5M2.Type, 520, 37),
        };
        // The fallbacks' types also by 128 rows of x (a tile of several blocks of rows), each checked to take its reading.
        int[] fallbackRows = [.. rows, 128];
        var fallbacks = LaneBitsFallbacks();
        foreach (var (name, d, k, forces) in fallbacks)
        {
            var taken = CpuBackend.DescribedFallbacks(d, k);
            Check(taken is not null && taken.Contains(forces), $"{name} [{k}]: its plan does not read it {forces} (it reads it {(taken is null ? "not at all" : string.Join(", ", taken))})");
        }

        var described = formats.Select(f => (f.Name, f.Type.Description, f.K, f.N, Seed: $"{f.Name} [{f.K}, {f.N}]", Rows: rows))
            .Concat(LaneBitsDescribedOnly().Select(t => (t.Name, t.D, t.K, N: 37, Seed: t.Name, Rows: rows)))
            .Concat(fallbacks.Select(t => (t.Name, t.D, t.K, N: 37, Seed: t.Name, Rows: fallbackRows)));
        foreach (var (name, d, k, n, seed, rowsOf) in described)
        {
            var random = new Random(LaneBitsSeed(seed));
            var bytes = LaneBitsBytes(d, k, n, random);
            var words = new float[(bytes.Length + 3) / 4];
            Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
            Add($"{name} stored", "", bytes);
            var lanes = CpuBackend.DescribedLanesOf(d, k);
            Check(lanes.Count >= 1, $"{name} [{k}]: no described lane runs here");
            foreach (int m in rowsOf)
            {
                var x = LaneBitsValues(random, (long)m * k);
                for (int lane = 0; lane < lanes.Count; lane++)
                {
                    var y = new float[m * n];
                    Check(CpuBackend.DescribedRowLane(lane, d, words, words.Length, x, y, m, n, k), $"{name} [{k}, {n}], {m} rows: its {lanes[lane]} does not run here");
                    // (A 16-bit integer's float32 twin's lanes, FloatLaneId's: their own bits, the float32 lane's.)
                    string twin = lanes[lane].EndsWith(", 16-bit integers by the float32 lane", StringComparison.Ordinal) ? " by its float32 twin" : "";
                    Add($"{name} described{twin}", lanes[lane], System.Runtime.InteropServices.MemoryMarshal.AsBytes(y.AsSpan()));
                }
            }
        }

        // The new design's operations, each by every width that runs here (forced in turn).
        var operations = LaneBitsOperations(device);
        foreach (var lanes in Enum.GetValues<CpuBackend.Lanes>().Where(CpuBackend.LanesRun))
        {
            CpuBackend.ForcedLanes = lanes;
            try
            {
                foreach (var (name, run) in operations)
                {
                    Add(name, CpuBackend.LanesName(lanes), System.Runtime.InteropServices.MemoryMarshal.AsBytes(run().AsSpan()));
                }
            }
            finally
            {
                CpuBackend.ForcedLanes = null;
            }
        }

        var made = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var differ = new List<string>();
        foreach (var (key, lane) in order)
        {
            using var hash = hashes[key + "\0" + lane];
            string hex = Convert.ToHexString(hash.GetHashAndReset())[..16];
            made.TryAdd(key, hex);
            if (!LaneBitsRecorded.TryGetValue(key, out var recorded) || recorded != hex)
            {
                differ.Add($"{key}{(lane.Length > 0 ? $" by the {lane}" : "")}: the bits hash to {hex}, recorded {recorded ?? "nothing"}");
            }
        }

        differ.AddRange(LaneBitsRecorded.Keys.Where(key => !made.ContainsKey(key)).Select(key => $"{key}: recorded, not hashed here"));
        Check(differ.Count == 0, $"{differ.Count} of {order.Count} lanes differ from the recorded bits: {string.Join("; ", differ)}"
            + $"{Environment.NewLine}the hashes made here:{Environment.NewLine}{string.Join(Environment.NewLine, made.Select(e => $"        [\"{e.Key}\"] = \"{e.Value}\","))}");
        Console.WriteLine($"    {order.Count} lanes hashed (each by every instruction set and width that runs here), every one the recorded bits of its kind");
    }

    // The operations hashed by every width: fixed operands (seeded), each a function giving its output.
    private static (string Name, Func<float[]> Run)[] LaneBitsOperations(Device device)
    {
        var random = new Random(LaneBitsSeed("operations"));
        const int Rows = 3, Cols = 1037;
        float[] xs = LaneBitsValues(random, Rows * Cols), gs = LaneBitsValues(random, Rows * Cols), gain = LaneBitsValues(random, Cols), bias = LaneBitsValues(random, Cols);
        float[] a = LaneBitsValues(random, 9 * 1037), b = LaneBitsValues(random, 1037 * 37);
        const int Heads = 2, Steps = 5, Capacity = 16, Dim = 72;
        float[] q = LaneBitsValues(random, Heads * Steps * Dim), keys = LaneBitsValues(random, Heads * Capacity * Dim), values = LaneBitsValues(random, Heads * Capacity * Dim);
        var backend = device.Backend;
        float[] Run(Func<Tensor> make)
        {
            using var scope = new TensorScope();
            return make().ToArray();
        }

        Tensor X() => Tensor.From(xs, [Rows, Cols], device);
        Tensor G() => Tensor.From(gs, [Rows, Cols], device);
        float[] Unary(UnaryOp op, float[] input)
        {
            using var x = Tensor.From(input, [input.Length], device);
            using var y = Tensor.Zeros([input.Length], device);
            backend.Unary(op, x.Storage, y.Storage, input.Length);
            return y.ToArray();
        }

        float[] squares = [.. xs.Select(v => v * v + 1e-3f)];
        return
        [
            ("operation: exp", () => Unary(UnaryOp.Exp, xs)),
            ("operation: log", () => Unary(UnaryOp.Log, squares)),
            ("operation: tanh", () => Unary(UnaryOp.Tanh, xs)),
            ("operation: sigmoid", () => Unary(UnaryOp.Sigmoid, xs)),
            ("operation: silu", () => Unary(UnaryOp.Silu, xs)),
            ("operation: gelu", () => Unary(UnaryOp.Gelu, xs)),
            ("operation: exact gelu", () => Unary(UnaryOp.GeluErf, xs)),
            ("operation: sqrt", () => Unary(UnaryOp.Sqrt, squares)),
            ("operation: binary", () => Run(() => X() * G() + X())),
            ("operation: softmax", () => Run(() => X().Softmax())),
            ("operation: log-softmax", () => Run(() => X().LogSoftmax())),
            ("operation: rms norm with a gain", () => Run(() =>
            {
                var y = Tensor.Zeros([Rows, Cols], device);
                using var g = Tensor.From(gain, [Cols], device);
                backend.RmsNormAffine(X().Storage, g.Storage, y.Storage, Rows, Cols, 1e-6f, 1f);
                return y;
            })),
            ("operation: layer norm", () => Run(() =>
            {
                var y = Tensor.Zeros([Rows, Cols], device);
                using var g = Tensor.From(gain, [Cols], device);
                using var c = Tensor.From(bias, [Cols], device);
                backend.LayerNormFused(X().Storage, g.Storage, c.Storage, y.Storage, Rows, Cols, 1e-5f);
                return y;
            })),
            ("operation: gated silu", () => Run(() => Tensor.GatedActivation(X(), G(), Idrak.Abstraction.Generation.FeedForwardActivation.Silu))),
            ("operation: float32 product", () => Run(() => Tensor.From(a, [9, 1037], device).MatMul(Tensor.From(b, [1037, 37], device)))),
            ("operation: sum", () => Run(() => Tensor.From(LaneBitsValues(new Random(5), 70_001), [70_001], device).Sum())),
            ("operation: cached attention", () => Run(() =>
            {
                var y = Tensor.Zeros([Heads * Steps, Dim], device);
                using var tq = Tensor.From(q, [Heads * Steps * Dim], device);
                using var tk = Tensor.From(keys, [Heads * Capacity * Dim], device);
                using var tv = Tensor.From(values, [Heads * Capacity * Dim], device);
                using var position = Tensor.From([7f], [1], device);
                backend.AttentionDecode(tq.Storage, tk.Storage, tv.Storage, position.Storage, y.Storage, Heads, Steps, Steps, Capacity, Dim, 0.125f);
                return y;
            })),
        ];
    }

    // The hashes LaneBits makes, recorded (the CPU's lanes give these bits on any CPU): the described lane's from commit
    // 3f1c53e2 (each type's described and stored bits), the operations' from the new design; the float32 lane's 16-bit
    // reads by 8 rows of x or more (bfloat16, 16-bit integers plus 0.5) recorded again when it took eight rows a pass, its
    // sums one a row; 32- and 64-bit integers' recorded again when they took the float64 lane, not their byte planes; a
    // 16-bit integer's float32 twin's lanes (FloatLaneId) recorded when they were made, under a key of their own.
    private static readonly Dictionary<string, string> LaneBitsRecorded = new(StringComparer.Ordinal)
    {
        ["16-bit integers described"] = "0AD092E40E7B6807",
        ["16-bit integers described by its float32 twin"] = "FB221ABBC329DDF0",
        ["16-bit integers plus 0.5 described"] = "10A2EFDF5D679CB4",
        ["16-bit integers plus 0.5 stored"] = "DDFA6AEA60DCB501",
        ["16-bit integers stored"] = "31418B4D8B89086B",
        ["3-bit codes in two planes, offset -4, an E8M0 scale a 32 values described"] = "C5324487544045EC",
        ["3-bit codes in two planes, offset -4, an E8M0 scale a 32 values stored"] = "29A6BA49DF85CA69",
        ["32-bit integers described"] = "DA09BF3B475D17EE",
        ["32-bit integers stored"] = "63B5B7D922004311",
        ["int8 groups of 128, a float32 scale after them described"] = "D8D3076262B3A5FC",
        ["int8 groups of 128, a float32 scale after them stored"] = "3E92BA4EA2B77000",
        ["int8 groups of 96, a float32 scale after them described"] = "AEE27C1297DC1117",
        ["int8 groups of 96, a float32 scale after them stored"] = "0DEF560A171440DC",
        ["a table of 16 fractions, two a byte, a bfloat16 scale a 64 values described"] = "BE2AA77B3342A1D3",
        ["a table of 16 fractions, two a byte, a bfloat16 scale a 64 values stored"] = "592ACEBFC8208E4C",
        ["bfloat16 described"] = "FD7EE094DD643945",
        ["bfloat16 stored"] = "12F3BE79F0791B5E",
        ["float64 described"] = "EA0FB746D0C4EF70",
        ["float64 stored"] = "93B42CD81DA75319",
        ["fp6 E2M3 in a 4-bit and a 2-bit plane, an E8M0 scale a 32 values described"] = "0FFE8FC7F31DA651",
        ["fp6 E2M3 in a 4-bit and a 2-bit plane, an E8M0 scale a 32 values stored"] = "11D168686B5532DA",
        ["int2 described"] = "C97696BC06D308F5",
        ["int2 stored"] = "B9A90C0EB7780762",
        ["mxfp4 described"] = "1595EB830B310EBE",
        ["mxfp4 stored"] = "049001E9829624B5",
        ["q4_0 described"] = "F9E0B7D12B7D7562",
        ["q4_0 stored"] = "2E9C5934D1D6F910",
        ["q4_k described"] = "F842F6266EE5BA9A",
        ["q4_k stored"] = "882CDABBE2B2BC5E",
        ["q6_k described"] = "71B0B16E2747CB5B",
        ["q6_k stored"] = "00ED6D2AADE10493",
        ["int64 (no row scales) described"] = "6B129AD54A3B69CB",
        ["int64 (no row scales) stored"] = "59711973EE997480",

        // The codebooks with sign vectors, recorded from commit 1fa81bba's lanes (before their deposit lanes).
        ["iq2_s described"] = "964E07462ADE7AD2",
        ["iq2_s stored"] = "794DC390DED403D2",
        ["iq2_xs described"] = "3447C2F9CABCD8FD",
        ["iq2_xs stored"] = "5180AE6827CACD49",
        ["iq2_xxs described"] = "F924DD6B4F6C9286",
        ["iq2_xxs stored"] = "8F0DB5E5B58335B7",
        ["iq3_s described"] = "26BB5BEDFE7D64D8",
        ["iq3_s stored"] = "9B00ADFCFE537FD6",
        ["iq3_xxs described"] = "5B029B1654AFBE5A",
        ["iq3_xxs stored"] = "3BEB9E8C36BC6D95",

        // One-byte float codes, recorded when the float32 lane's own kernels took them (their numbers through the table).
        ["float8_e4m3 described"] = "79B9095866B23BBA",
        ["float8_e4m3 stored"] = "7757C577511D46DC",
        ["float8_e5m2 described"] = "677A155D9F473B9D",
        ["float8_e5m2 stored"] = "6E0D406BCD6E6E5E",

        // The fallbacks' types (LaneBitsFallbacks), recorded from commit d7adc2d3's lanes.
        ["4-bit codes, offset -8, a 32-bit integer scale plus 0.5 and a 16-bit float scale whose only special is a NaN, a 10-bit table's minimum from two pieces and a float64 minimum, each a 32 values described"] = "BFFFA58958DA347E",
        ["4-bit codes, offset -8, a 32-bit integer scale plus 0.5 and a 16-bit float scale whose only special is a NaN, a 10-bit table's minimum from two pieces and a float64 minimum, each a 32 values stored"] = "C67FC3DE57E087D6",
        ["6-bit codes in a stream standing for a shuffle of -32 to 31, an E8M0 scale a 32 values described"] = "3B3BAB0893FD17F5",
        ["6-bit codes in a stream standing for a shuffle of -32 to 31, an E8M0 scale a 32 values stored"] = "9D7297ED09AF60D2",
        ["6-bit codes listed out of order, some across bytes, offset -32, an E8M0 scale a 32 values described"] = "9D1E3B8095259EBE",
        ["6-bit codes listed out of order, some across bytes, offset -32, an E8M0 scale a 32 values stored"] = "628F5A2F3FD44A2B",
        ["a codebook of 16 pairs, 4-bit indices, a sign vector a 4 values, a float16 scale a 32 values described"] = "D21B043F85C087B5",
        ["a codebook of 16 pairs, 4-bit indices, a sign vector a 4 values, a float16 scale a 32 values stored"] = "930FB902D7454FDE",
        ["a codebook of 16 single values, 4-bit indices, a sign vector an 8 values, an E8M0 scale a 32 values described"] = "0E7836B6501243B6",
        ["a codebook of 16 single values, 4-bit indices, a sign vector an 8 values, an E8M0 scale a 32 values stored"] = "FE5EB0365191B1CD",
        ["a table of 64 fractions in 6-bit codes listed out of order, an E8M0 scale a 32 values described"] = "E1FF87992D0B3E6D",
        ["a table of 64 fractions in 6-bit codes listed out of order, an E8M0 scale a 32 values stored"] = "D623973B473FA92D",
        ["operation: binary"] = "2ED7FE9F02A4A134",
        ["operation: cached attention"] = "4BC9EF71A6784112",
        ["operation: exact gelu"] = "AE1AEC36118F23EE",
        ["operation: exp"] = "ADEFBC94B1A9ABAE",
        ["operation: float32 product"] = "21D838DA18B4A7CF",
        ["operation: gated silu"] = "239A5EBA398FF9A6",
        ["operation: gelu"] = "1DC2E478C1A8C069",
        ["operation: layer norm"] = "E2D2BFBD9AD34656",
        ["operation: log"] = "190097B39CB5F2A2",
        ["operation: log-softmax"] = "D5FBAE77E87BA55A",
        ["operation: rms norm with a gain"] = "D6610F7CE0F4CED4",
        ["operation: sigmoid"] = "4B041F24277EA2E1",
        ["operation: silu"] = "0A07F04247DC563F",
        ["operation: softmax"] = "3F4DDA1D5F99B998",
        ["operation: sqrt"] = "B1318596A21FC3B1",
        ["operation: sum"] = "F4A6E7DCBB9D711F",
        ["operation: tanh"] = "E574758ED5F50E6D",
    };
}
