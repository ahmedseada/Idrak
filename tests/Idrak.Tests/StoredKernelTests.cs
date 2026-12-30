// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Gpu;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Vulkan;

// The stored operations where a device's own kernels take over: products large enough for the few-row and tiled kernels,
// rows that end in part of a stretch or start within a word, blocks of odd sizes, scales in every layout, the rows widened.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] StoredKernelsGroup =
    [
        ("stored kernels: few rows (1, 3, 8 and 13) through large stored weights give the float32 weights' products on the device bit for bit, for block formats, tables, sub-byte codes and made-up blocks, whatever a row's length", OnTheDevice(StoredFewRowProducts)),
        ("stored kernels: many rows through stored weights, and the input's gradient, give the float32 weights' within rounding or bit for bit, tiles of every size alike", OnTheDevice(StoredTileProducts)),
        ("stored kernels: many rows through stored weights in bfloat16, float16 and fp8 (MixedPrecision) give the float32 weights' products in that precision bit for bit, and the input's gradient within rounding of that precision's or, where the device adds it faster in float32, of float32's", OnTheDevice(StoredReducedProducts)),
        ("stored kernels: CUDA's tensor-core tiles of 64, 128 and 256 rows over stored weights, the input rounded once or by every tile, with and without scales and zero points, give the float32 weights' products in bfloat16 and float16 bit for bit, and one gradient", OnTheDevice(StoredTensorTiles)),
        ("stored kernels: many rows through packed int8, int4 and bfloat16 weights in float16 and fp8 give the expanded weights' products in that precision bit for bit, none of them in float32", PackedReducedProducts),
        ("stored kernels: scales and zero points of any layout (a value, a part of a step, more than a step, a whole row; blocks of rows) in every stored operation", OnTheDevice(StoredScaleLayouts)),
        ("stored kernels: scales and zero points at the ends of the float range (zeros, subnormals, just enough to give none, huge) keep every bit: expanded, gathered and in products", OnTheDevice(StoredScaleEnds)),
        ("stored kernels: every registered type's rows widen on the device to the CPU's values bit for bit, NaNs and subnormals among them: expanded, gathered and a cache's", OnTheDevice(StoredRowsWiden)),
        ("stored kernels: experts' products over stored weights (more of them than a launch takes, some without rows, with scales, zero points and biases) are the float32 experts', the same bits however the device walks a weight's row", OnTheDevice(StoredExpertProducts)),
        ("stored kernels: experts' gated pairs over float32 weights (more of them than a launch takes, some without rows, some with biases) are the two products and the device's gated activation bit for bit, the CPU's bit for bit for ReLU and within 1e-6 (1 + |gate|) (1 + |up|) for SiLU, GELU and tanh", ExpertGatedPairs),
        ("stored kernels: hundreds of experts together, most without rows, over a run of x's rows that starts past the first and ends before the last, give each expert's own bits (stored and float32, products and gated pairs), other rows untouched, with few address tables kept", OnTheDevice(ExpertsTogether)),
        ("stored kernels: attention over a cache of any type, few rows and tiled, with a window and a soft cap, for head sizes that fill a warp's lanes and that do not, is the widened cache's", OnTheDevice(StoredCacheAttention)),
        ("stored kernels: attention with heads of any width (up to past what shared memory holds) over float32, int8, bfloat16 and an element type's caches, one step and many, rows of different lengths, windows and caps, is the plain sum's", OnTheDevice(WideHeads)),
        ("stored kernels: every stored operation replays inside a recorded graph, its kernels compiled as it records, the position read on the device", OnTheDevice(StoredOperationsRecord)),
        ("stored kernels: a cache's rows encoded on the device are the CPU's bytes where the encoder does not divide, padding zero", StoredCacheBytes),
    ];

    // A device that makes kernels from any type's program (StoresDecodedFormats) runs all of them itself: no stored operation of
    // the test through the host fallback, which would give the right values too.
    private static Action<Device> OnTheDevice(Action<Device> run) => device =>
    {
        using var trace = Kernels.Trace(device.Backend);
        int wait = VulkanBackend.BuildWait;
        VulkanBackend.BuildWait = -1;                                      // the kernel's own rows, however long the driver takes to build it
        try
        {
            run(device);
        }
        finally
        {
            VulkanBackend.BuildWait = wait;
        }

        var host = trace.HostCallsByOperation.Where(o => o.Key.Contains("Stored", StringComparison.Ordinal)).Select(o => $"{o.Key} {o.Value}").ToArray();
        Check(!device.Backend.Capabilities.StoresDecodedFormats || host.Length == 0, $"{device} took the host fallback for {string.Join(", ", host)}");
    };

    // Blocks no kernel has a layout for: 17 bytes, and a block of a prime number of values.
    private static IEnumerable<ElementType> OddBlocks()
    {
        yield return new ElementType
        {
            Name = "made_up_17byte", Summary = "16 bytes and an exponent", BlockSize = 16, BlockBits = 136, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(16, 17, (b, i) => b.SByte(i + 1).ToFloat() * (((b.Byte(0) & 15) + 115) << 23).AsFloat()),
        };
        yield return new ElementType
        {
            Name = "made_up_prime", Summary = "1021 bytes and a float32 scale", BlockSize = 1021, BlockBits = 1025 * 8, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(1021, 1025, (b, i) => b.SByte(i + 4).ToFloat() * ((b.UInt32(0) & 0x007FFFFF) | 0x3C000000).AsFloat()),
        };
        yield return new ElementType
        {
            Name = "made_up_long", Summary = "8192 signed bytes, four decoded together", BlockSize = 8192, BlockBits = 8192 * 8, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(8192, 8192, (b, i) => b.SByte(i).ToFloat() * 0.03125f),
            LaneDecoder = BlockProgram.CreateLanes(8192, 8192, 4, (b, i) => [.. Enumerable.Range(0, 4).Select(l => ((b.UInt32(i) >> (8 * l)) & 0xFF).SignExtend(8).ToFloat() * 0.03125f)]),
        };
    }

    private static List<ElementType> StoredKernelTypes(Device device)
    {
        string[] names = ["q4_0", "q4_k", "q8_0", "iq2_xxs", "q3_k"];
        return [.. ElementTypes.All.Where(t => names.Contains(t.Name)), ElementType.Int8, ElementType.Int4, ElementType.BFloat16, .. MadeUpTypes(), .. OddBlocks()];
    }

    private static float[] RandomFloats(Random random, int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];

    private static void StoredFewRowProducts(Device device)
    {
        var random = new Random(101);
        foreach (var type in StoredKernelTypes(device).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            // Whole stretches of 256 values, then a row a block or two longer (its bytes no whole words for some).
            const int n = 70;
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize;
            foreach (int k in new[] { (1024 + unit - 1) / unit * unit, ((1000 + unit - 1) / unit | 1) * unit }.Distinct())
            {
                var (bytes, values) = RandomBlocks(type, n * k, random);
                using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
                using var plain = Tensor.Persistent(Transposed(values, n, k), [k, n], device);
                foreach (int m in new[] { 1, 3, 8, 13 })
                {
                    using var scope = new TensorScope();
                    using var none = Autograd.NoGrad();
                    var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                    SameProduct(device, x.MatMul(plain).ToArray(), () => stored.MatMul(x).ToArray(), m, $"{type} on {device}, {m} rows of {k}");
                }
            }
        }
    }

    private static void StoredTileProducts(Device device)
    {
        var random = new Random(103);
        foreach (var type in StoredKernelTypes(device).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize;
            // Rows that end within a stretch, then rows of whole ones (read without a check of their end).
            foreach (var (m, n, length, odd) in new[] { (70, 130, 700, 1), (200, 300, 512, 1), (100, 90, 1024, 0) })
            {
                int k = ((length + unit - 1) / unit | odd) * unit;
                var (bytes, values) = RandomBlocks(type, n * k, random);
                using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
                using var plain = Tensor.Persistent(Transposed(values, n, k), [k, n], device);
                using var scope = new TensorScope();
                using var none = Autograd.NoGrad();
                var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                float[] a = x.MatMul(plain).ToArray(), b = stored.MatMul(x).ToArray();
                Check(SameFloats(a, b, out int at), $"{type} on {device}, [{m}, {k}] x [{k}, {n}]: output {at} is {b[Math.Min(at, b.Length - 1)]}, not {a[Math.Min(at, a.Length - 1)]}");

                var g = Tensor.From(RandomFloats(random, m * n), [m, n], device);
                var start = RandomFloats(random, m * k);
                Tensor da = Tensor.From(start, [m, k], device), db = Tensor.From(start, [m, k], device);
                device.Backend.BatchedMatMul(g.Storage, plain.Storage, da.Storage, 1, m, k, n, false, true, 1f);
                device.Backend.StoredMatMulTransposed(g.Storage, stored.StoredValues.Storage, null, null, db.Storage, m, n, k, default);
                Close(da.ToArray(), db.ToArray(), $"{type} on {device}, gradient [{m}, {n}] x [{n}, {k}]");
            }
        }
    }

    // The products the tensor cores take, and the small ones they do not: the float32 weights' under the same precision.
    private static void StoredReducedProducts(Device device)
    {
        var random = new Random(127);
        foreach (var type in StoredKernelTypes(device).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize;
            foreach (var (m, n, length, odd) in new[] { (70, 130, 700, 1), (200, 300, 512, 1), (40, 50, 200, 1), (100, 90, 1024, 0) })
            {
                int k = ((length + unit - 1) / unit | odd) * unit;
                var (bytes, values) = RandomBlocks(type, n * k, random);
                using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
                using var plain = Tensor.Persistent(Transposed(values, n, k), [k, n], device);
                using var scope = new TensorScope();
                using var none = Autograd.NoGrad();
                var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                var g = Tensor.From(RandomFloats(random, m * n), [m, n], device);
                var start = RandomFloats(random, m * k);
                foreach (var precision in new[] { MatMulPrecision.BFloat16, MatMulPrecision.Float16, MatMulPrecision.Float8 })
                {
                    using var mode = MixedPrecision.Use(precision);
                    long InFloat32(Action run)
                    {
                        long before = ElementTypes.Conversions;
                        run();
                        return ElementTypes.Conversions - before;
                    }

                    float[] a = [], b = [];
                    long plainly = InFloat32(() => a = x.MatMul(plain).ToArray()), storedly = InFloat32(() => b = stored.MatMul(x).ToArray());
                    string what = $"{type} on {device} in {precision}";
                    Check(SameFloats(a, b, out int at), $"{what}, [{m}, {k}] x [{k}, {n}]: output {at} is {b[Math.Min(at, b.Length - 1)]}, not {a[Math.Min(at, a.Length - 1)]}");
                    Tensor da = Tensor.From(start, [m, k], device), db = Tensor.From(start, [m, k], device);
                    plainly += InFloat32(() => device.Backend.BatchedMatMul(g.Storage, plain.Storage, da.Storage, 1, m, k, n, false, true, 1f));
                    storedly += InFloat32(() => device.Backend.StoredMatMulTransposed(g.Storage, stored.StoredValues.Storage, null, null, db.Storage, m, n, k, default));
                    CloseInEither(da.ToArray(), InFloat32Mode, db.ToArray(), $"{what}, gradient [{m}, {n}] x [{n}, {k}]");
                    float[] InFloat32Mode()
                    {
                        using var full = MixedPrecision.Use(MatMulPrecision.Float32);
                        var dc = Tensor.From(start, [m, k], device);
                        device.Backend.BatchedMatMul(g.Storage, plain.Storage, dc.Storage, 1, m, k, n, false, true, 1f);
                        return dc.ToArray();
                    }

                    Check(!device.Backend.Capabilities.StoresDecodedFormats || storedly <= plainly, $"{what}: {storedly} stored products ran in float32, {plainly} of the float32 weights'");
                }
            }
        }
    }

    // Every height of the tensor cores' tile over stored rows, and the measured one: rows that fill part of a tile, exactly one tall
    // tile and more than one, inner sizes that end within a step and that do not.
    private static void StoredTensorTiles(Device device)
    {
        if (device.Backend is not CudaBackend)
        {
            return;
        }

        var random = new Random(131);
        string[] names = ["q4_k", "q6_k", "q3_k"];
        foreach (var type in ElementTypes.All.Where(t => names.Contains(t.Name)).Concat([ElementType.Int8, ElementType.Int4]).Concat(MadeUpTypes()).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize;
            foreach (var (m, n, length, odd) in new[] { (60, 130, 700, 1), (150, 90, 512, 0), (256, 200, 300, 1), (530, 140, 1024, 0) })
            {
                int k = ((length + unit - 1) / unit | odd) * unit;
                var (bytes, values) = RandomBlocks(type, n * k, random);
                StoredScaling? scaling = null;
                if (type == ElementType.Int8 || type == ElementType.Int4)
                {
                    // A scale and a zero point for 32 values of 4 rows.
                    int across = (k + 31) / 32, count = (n + 3) / 4 * across;
                    var layout = new StoredScales(4, 32, across);
                    float[] s = [.. Enumerable.Range(0, count).Select(_ => 0.01f + random.NextSingle())], z = [.. Enumerable.Range(0, count).Select(_ => (float)random.Next(-3, 4))];
                    for (int i = 0; i < values.Length; i++)
                    {
                        int at = layout.IndexOf(i / k, i % k);
                        values[i] = (values[i] - z[at]) * s[at];
                    }

                    scaling = new StoredScaling(s, z, layout);
                }

                using var stored = StoredWeight.FromStored(type, bytes, k, n, scaling, device);
                using var plain = Tensor.Persistent(Transposed(values, n, k), [k, n], device);
                using var scope = new TensorScope();
                using var none = Autograd.NoGrad();
                var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                var g = Tensor.From(RandomFloats(random, m * n), [m, n], device);
                var start = RandomFloats(random, m * k);
                foreach (var precision in new[] { MatMulPrecision.BFloat16, MatMulPrecision.Float16 })
                {
                    using var mode = MixedPrecision.Use(precision);
                    float[] want = x.MatMul(plain).ToArray(), gradient = [];
                    foreach (var cut in new (int Rows, int Once)?[] { (128, 0), (64, 0), (256, 0), (128, 1), (64, 1), (256, 1), null })
                    {
                        try
                        {
                            CudaBackend.StoredTensorCut = cut;
                            string what = $"{type} on {device} in {precision}, {(cut is { } c ? $"tiles of {c.Rows} rows, the input rounded {(c.Once > 0 ? "once" : "by each")}" : "the measured tiles")}";
                            float[] have = stored.MatMul(x).ToArray();
                            Check(SameFloats(want, have, out int at), $"{what}, [{m}, {k}] x [{k}, {n}]: output {at} is {have[Math.Min(at, have.Length - 1)]}, not {want[Math.Min(at, want.Length - 1)]}");
                            using (device.Backend.ReuseQuantizedOperands())
                            {
                                // Two products of one input, the second from what the first kept of it.
                                foreach (int time in new[] { 1, 2 })
                                {
                                    float[] again = stored.MatMul(x).ToArray();
                                    Check(SameFloats(want, again, out at), $"{what}, product {time} of one input: output {at} is {again[Math.Min(at, again.Length - 1)]}, not {want[Math.Min(at, want.Length - 1)]}");
                                }
                            }

                            var dx = Tensor.From(start, [m, k], device);
                            device.Backend.StoredMatMulTransposed(g.Storage, stored.StoredValues.Storage, stored.Scales?.Storage, stored.Zeros?.Storage, dx.Storage, m, n, k, scaling?.Layout ?? default);
                            float[] added = dx.ToArray();
                            gradient = gradient.Length == 0 ? added : gradient;
                            Check(SameFloats(gradient, added, out at), $"{what}, gradient [{m}, {n}] x [{n}, {k}]: value {at} is {added[Math.Min(at, added.Length - 1)]}, not {gradient[Math.Min(at, gradient.Length - 1)]}");
                        }
                        finally
                        {
                            CudaBackend.StoredTensorCut = null;
                        }
                    }
                }
            }
        }
    }

    // Packed weights are read as element types with a scale a column, one for 32 rows of a column, or none.
    private static void PackedReducedProducts(Device device)
    {
        if (!device.Backend.Capabilities.StoresDecodedFormats || device.Backend is CpuBackend)
        {
            return;
        }

        var random = new Random(151);
        // Rows that end within a word, a last group of 28 rows, an output side past one tile, and a product whose float32 weights
        // take no tensor core (it runs in float32, so the two agree only as far as the precision goes).
        foreach (var (m, n, k) in new[] { (70, 131, 700), (200, 300, 512), (40, 50, 200), (100, 90, 1024), (20, 2050, 1100), (600, 513, 96) })
        {
            float[] values = RandomFloats(random, k * n);
            foreach (var format in new[] { PackedFormat.Int8, PackedFormat.Int4, PackedFormat.BFloat16 })
            {
                using var weight = PackedWeightFormats.Pack(format, values, k, n, device);
                using var plain = weight.Dequantize();
                using var scope = new TensorScope();
                using var none = Autograd.NoGrad();
                var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                foreach (var precision in device.Backend is IFloat8Backend fp8 && fp8.PaddedK(k) > 0 ? new[] { MatMulPrecision.Float16, MatMulPrecision.Float8 } : [MatMulPrecision.Float16])
                {
                    using var mode = MixedPrecision.Use(precision);
                    long start = ElementTypes.Conversions;
                    float[] a = x.MatMul(plain).ToArray();
                    long plainly = ElementTypes.Conversions - start;
                    float[] b = weight.MatMul(x).ToArray();
                    long packedly = ElementTypes.Conversions - start - plainly;
                    string what = $"packed {format} on {device} in {precision}, [{m}, {k}] x [{k}, {n}]";
                    if (Math.Min(m, n) < 64 || device.Type != DeviceType.Cuda)       // only CUDA's products widen packed weights as they are staged
                    {
                        float largest = a.Max(MathF.Abs), apart = a.Zip(b, (p, q) => MathF.Abs(p - q)).Max(), allowed = precision == MatMulPrecision.Float16 ? 2e-3f : 0.1f;
                        Check(apart <= allowed * largest, $"{what}: an output is {apart} off (largest {largest})");
                    }
                    else
                    {
                        Check(SameFloats(a, b, out int at), $"{what}: output {at} is {b[Math.Min(at, b.Length - 1)]}, not {a[Math.Min(at, a.Length - 1)]}");
                    }

                    Check(packedly == 0 || device.Type != DeviceType.Cuda, $"{what}: {packedly} packed values were taken to float32 ({plainly} of the float32 weights')");
                }
            }
        }
    }

    // A product asked for in a reduced precision runs in it only where the device measures it faster than float32, each kernel
    // for itself: the result is one precision's or the other's, never something between.
    private static void CloseInEither(float[] asked, Func<float[]> inFloat32, float[] b, string what)
    {
        float scale = asked.Max(MathF.Abs);
        if (!asked.Zip(b).All(p => MathF.Abs(p.First - p.Second) <= 2e-5f * scale + 1e-30f))
        {
            Close(inFloat32(), b, $"{what}, in neither precision: in float32");
        }
    }

    // Sums in the device's own order: within a rounding of the largest.
    private static void Close(float[] a, float[] b, string what)
    {
        float scale = a.Max(MathF.Abs);
        int bad = Enumerable.Range(0, a.Length).FirstOrDefault(i => !(MathF.Abs(a[i] - b[i]) <= 2e-5f * scale + 1e-30f), -1);
        Check(bad < 0, $"{what}: value {bad} is {b[Math.Max(bad, 0)]}, not {a[Math.Max(bad, 0)]} (largest {scale})");
    }

    private static void StoredScaleLayouts(Device device)
    {
        var random = new Random(107);
        const int n = 72, k = 960;
        foreach (var type in new[] { ElementType.Int8, ElementType.Int4 }.Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            foreach (var (blockRows, blockColumns) in new[] { (1, k), (n, k), (1, 1), (4, 8), (1, 32), (3, 48), (1, 192), (2, 320), (1, 160) })
            {
                int across = (k + blockColumns - 1) / blockColumns, count = (n + blockRows - 1) / blockRows * across;
                var layout = new StoredScales(blockRows, blockColumns, across);
                foreach (bool withZeros in new[] { false, true })
                {
                    float[] s = [.. Enumerable.Range(0, count).Select(_ => 0.01f + random.NextSingle())], z = [.. Enumerable.Range(0, count).Select(_ => (float)random.Next(-3, 4))];
                    var (bytes, decoded) = RandomBlocks(type, n * k, random);
                    for (int i = 0; i < decoded.Length; i++)
                    {
                        int at = layout.IndexOf(i / k, i % k);
                        decoded[i] = withZeros ? (decoded[i] - z[at]) * s[at] : decoded[i] * s[at];
                    }

                    string what = $"{type} on {device}, a scale for {blockRows} x {blockColumns}{(withZeros ? " with zero points" : "")}";
                    using var stored = StoredWeight.FromStored(type, bytes, k, n, new StoredScaling(s, withZeros ? z : null, layout), device);
                    using var plain = Tensor.Persistent(Transposed(decoded, n, k), [k, n], device);
                    using var scope = new TensorScope();
                    using var none = Autograd.NoGrad();
                    using (var expanded = stored.Dequantize())
                    {
                        Check(SameFloats(plain.ToArray(), expanded.ToArray(), out int at), $"{what}: expanded value {at}");
                    }

                    int[] picks = [n - 1, 0, 5];
                    var found = Tensor.Empty([picks.Length, k], device);
                    device.Backend.StoredGather(stored.StoredValues.Storage, stored.Scales!.Storage, stored.Zeros?.Storage, Tensor.Indices(picks, device).Storage, found.Storage, picks.Length, k, n, layout);
                    Check(SameFloats([.. picks.SelectMany(p => decoded.Skip(p * k).Take(k))], found.ToArray(), out int miss), $"{what}: gathered value {miss}");
                    foreach (int m in new[] { 1, 6, 40 })
                    {
                        var x = Tensor.From(RandomFloats(random, m * k), [m, k], device);
                        SameProduct(device, x.MatMul(plain).ToArray(), () => stored.MatMul(x).ToArray(), m, $"{what}, {m} rows");
                    }

                    var g = Tensor.From(RandomFloats(random, 40 * n), [40, n], device);
                    Tensor da = Tensor.Zeros([40, k], device), db = Tensor.Zeros([40, k], device);
                    device.Backend.BatchedMatMul(g.Storage, plain.Storage, da.Storage, 1, 40, k, n, false, true, 1f);
                    device.Backend.StoredMatMulTransposed(g.Storage, stored.StoredValues.Storage, stored.Scales!.Storage, stored.Zeros?.Storage, db.Storage, 40, n, k, layout);
                    Close(da.ToArray(), db.ToArray(), $"{what}: gradient");
                }
            }
        }
    }

    // A scale and a zero point for every row, each pair of the ends of the float range and of what the kernels test for: the
    // expansion, a gathered row and the products of few and many rows, against the CPU's two operations a value.
    private static void StoredScaleEnds(Device device)
    {
        float[] scales = [float.Epsilon, 1e-41f, MathF.ScaleB(1f, -126), MathF.ScaleB(1.5f, -120), MathF.ScaleB(1f, -64), MathF.ScaleB(1f, -63), 0.013f, 1e30f, -0.5f];
        float[] zeros = [0f, -0f, float.Epsilon, -1e-40f, MathF.ScaleB(1f, -101), MathF.ScaleB(1.25f, -60), MathF.ScaleB(1f, -40), 3f, -7.3f];
        int n = scales.Length * zeros.Length;
        const int k = 1024;
        var random = new Random(109);
        foreach (var type in new[] { ElementType.Int8, ElementType.Int4, OddBlocks().First() }.Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            foreach (bool withZeros in new[] { false, true })
            {
                float[] s = [.. Enumerable.Range(0, n).Select(r => scales[r % scales.Length])], z = [.. Enumerable.Range(0, n).Select(r => zeros[r / scales.Length])];
                var (bytes, decoded) = RandomBlocks(type, n * k, random);
                for (int i = 0; i < decoded.Length; i++)
                {
                    decoded[i] = withZeros ? (decoded[i] - z[i / k]) * s[i / k] : decoded[i] * s[i / k];
                }

                string what = $"{type} on {device}, scales{(withZeros ? " and zero points" : "")} at the ends of the range";
                string Of(int at) => $"value {at} (scale {s[at / k]:G9}{(withZeros ? $", zero point {z[at / k]:G9}" : "")})";
                var layout = new StoredScales(1, k, 1);
                using var stored = StoredWeight.FromStored(type, bytes, k, n, new StoredScaling(s, withZeros ? z : null, layout), device);
                using var scope = new TensorScope();
                using var none = Autograd.NoGrad();
                using (var expanded = stored.Dequantize())
                {
                    float[] got = expanded.ToArray(), wanted = Transposed(decoded, n, k);
                    if (!SameFloats(wanted, got, out int at))
                    {
                        Check(false, $"{what}: expanded {Of(at % n * k + at / n)} is {got[at]:G9}, not {wanted[at]:G9}");
                    }
                }

                int[] picks = [.. Enumerable.Range(0, n)];
                var found = Tensor.Empty([n, k], device);
                device.Backend.StoredGather(stored.StoredValues.Storage, stored.Scales!.Storage, stored.Zeros?.Storage, Tensor.Indices(picks, device).Storage, found.Storage, n, k, n, layout);
                if (!SameFloats(decoded, found.ToArray(), out int miss))
                {
                    Check(false, $"{what}: gathered {Of(miss)}");
                }

                // Each output has its row's magnitude, so its tolerance is its own too: a share of its terms', and for each what a
                // device loses that flushes subnormal sums. (Its float32 product may where the stored one's kernels keep them, so
                // the bits are compared where the scale leaves no term subnormal that could change a sum.)
                using var plain = Tensor.Persistent(Transposed(decoded, n, k), [k, n], device);
                foreach (int m in new[] { 1, 40 })
                {
                    float[] rows = RandomFloats(random, m * k);
                    var x = Tensor.From(rows, [m, k], device);
                    int? parts = VulkanBackend.StoredParts;
                    VulkanBackend.StoredParts = 1;                         // in the float32 product's order, to the bit
                    try
                    {
                        float[] Normal(Tensor y) => [.. y.ToArray().Select((v, i) => MathF.Abs(s[i % n]) >= MathF.ScaleB(1f, -64) ? v : 0f)];
                        Check(SameFloats(Normal(x.MatMul(plain)), Normal(stored.MatMul(x)), out int at), $"{what}, {m} rows: output {at}, of scale {s[at % n]:G9}");
                    }
                    finally
                    {
                        VulkanBackend.StoredParts = parts;
                    }

                    float[] a = x.MatMul(plain).ToArray(), b = stored.MatMul(x).ToArray();
                    double Terms(int i) => Enumerable.Range(0, k).Sum(p => Math.Abs((double)rows[i / n * k + p] * decoded[i % n * k + p]));
                    int far = Enumerable.Range(0, a.Length).FirstOrDefault(i => !(Math.Abs((double)a[i] - b[i]) <= 1e-5 * Terms(i) + k * Math.ScaleB(1, -126)), -1);
                    Check(far < 0, $"{what}, {m} rows by default: output {far} is {b[Math.Max(far, 0)]:G9}, not {a[Math.Max(far, 0)]:G9}");
                }
            }
        }
    }

    private static void StoredRowsWiden(Device device)
    {
        var random = new Random(109);
        foreach (var type in ElementTypes.All.Where(t => t.Decoder is not null).Concat(MadeUpTypes()).Concat(OddBlocks()).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize, n = 35, k = ((300 + unit - 1) / unit | 1) * unit;
            var bytes = new byte[type.ByteCount((long)n * k)];
            random.NextBytes(bytes);
            var values = new float[n * k];
            type.Decode(bytes, values);
            using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
            using var scope = new TensorScope();
            using (var expanded = stored.Dequantize())
            {
                float[] given = expanded.ToArray(), wanted = Transposed(values, n, k);
                Check(SameFloats(wanted, given, out int at), $"{type} on {device}: expanded value {at} is {given[Math.Min(at, given.Length - 1)]}, not {wanted[Math.Min(at, given.Length - 1)]}");
            }

            int[] picks = [34, 0, 17, 17, 1];
            var found = Tensor.Empty([picks.Length, k], device);
            device.Backend.StoredGather(stored.StoredValues.Storage, null, null, Tensor.Indices(picks, device).Storage, found.Storage, picks.Length, k, n, default);
            Check(SameFloats([.. picks.SelectMany(p => values.Skip(p * k).Take(k))], found.ToArray(), out int miss), $"{type} on {device}: gathered value {miss}");

            // A cache's rows: whole blocks from a whole word, fewer values read than stored.
            int dim = Math.Max(1, k - unit / 2), words = type.RowWords(dim), padded = type.RowValues(dim), rowBytes = (int)type.ByteCount(padded);
            var cache = new float[n * words];
            var cacheBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(cache.AsSpan());
            var rows = new float[n * dim];
            var row = new float[padded];
            for (int r = 0; r < n; r++)
            {
                random.NextBytes(cacheBytes.Slice(r * words * 4, rowBytes));
                type.Decode(cacheBytes.Slice(r * words * 4, rowBytes), row);
                row.AsSpan(0, dim).CopyTo(rows.AsSpan(r * dim));
            }

            var y = Tensor.Empty([n, dim], device);
            device.Backend.KeyValueExpandStored(Tensor.From(cache, [n, words], device).Storage, y.Storage, n, dim, type);
            Check(SameFloats(rows, y.ToArray(), out int cached), $"{type} on {device}: cached value {cached}");
        }
    }

    private static void StoredCacheBytes(Device device)
    {
        ElementType[] types = [.. ElementTypes.All.Where(t => t.Encoder is not null && t.Decoder is not null), TinyScaled()];
        if (device.Backend is VulkanBackend vulkan)
        {
            // Every type's kernel begun at once: some drivers take up to a minute for one, and the checks below wait for each.
            int wait = VulkanBackend.BuildWait;
            VulkanBackend.BuildWait = 0;
            foreach (var type in types)
            {
                using var scope = new TensorScope();
                int dim = type.RowValues(64);
                vulkan.KeyValueWriteStored(Tensor.Zeros([1, dim], device).Storage, Tensor.Zeros([1, 1, type.RowWords(dim)], device).Storage, Tensor.Zeros([1], device).Storage, 1, 1, 1, dim, type);
            }

            while (vulkan.Building > 0)
            {
                Thread.Sleep(20);
            }

            VulkanBackend.BuildWait = wait;
        }

        OnTheDevice(d => StoredCacheBytes(d, types))(device);
    }

    private static void StoredCacheBytes(Device device, ElementType[] types)
    {
        var random = new Random(113);
        foreach (var type in types)
        {
            foreach (int dim in new[] { 64, 20 })
            {
                int heads = 3, steps = 5, capacity = 9, at = 2, words = type.RowWords(dim);
                float[] source = RandomFloats(random, heads * steps * dim), start = [.. Enumerable.Repeat(1.5f, heads * capacity * words)];
                using var scope = new TensorScope();
                float[] Written(Device on)
                {
                    var cache = Tensor.From(start, [heads, capacity, words], on);
                    on.Backend.KeyValueWriteStored(Tensor.From(source, [heads * steps, dim], on).Storage, cache.Storage, Tensor.From([(float)at], [1], on).Storage, heads, steps, capacity, dim, type);
                    return cache.ToArray();
                }

                float[] a = Written(Device.Cpu), b = Written(device);
                bool divides = type.Encoder!.Instructions.ToArray().Any(i => i.Op == BlockOp.FloatDivide);
                byte[] Bytes(float[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
                byte[] wanted = Bytes(a), given = Bytes(b);
                int bad = Enumerable.Range(0, wanted.Length).FirstOrDefault(i => wanted[i] != given[i], -1);
                Check(bad < 0 || divides, $"{type} on {device}, dim {dim}: cached byte {bad} is {given[Math.Max(bad, 0)]}, not {wanted[Math.Max(bad, 0)]}");
                if (divides)
                {
                    // A unit in the last place of a quotient may move a scale's last bit or a code by one: the values stay within a step.
                    float[] av = new float[type.RowValues(dim)], bv = new float[av.Length];
                    for (int r = 0; r < heads * capacity; r++)
                    {
                        if (r % capacity is < 2 or >= 7)
                        {
                            Check(wanted.AsSpan(r * words * 4, words * 4).SequenceEqual(given.AsSpan(r * words * 4, words * 4)), $"{type} on {device}: row {r} was not to be written");
                            continue;
                        }

                        int rowBytes = (int)type.ByteCount(av.Length);
                        type.Decode(wanted.AsSpan(r * words * 4, rowBytes), av);
                        type.Decode(given.AsSpan(r * words * 4, rowBytes), bv);
                        Check(av.Zip(bv).All(p => MathF.Abs(p.First - p.Second) <= 0.7f), $"{type} on {device}, dim {dim}: row {r} differs");
                        Check(given.AsSpan(r * words * 4 + rowBytes, words * 4 - rowBytes).IndexOfAnyExcept((byte)0) < 0, $"{type} on {device}, dim {dim}: row {r}'s padding is not zero");
                    }
                }
            }
        }
    }

    // Runs `run` once for each way the device has to walk a stored weight's row in the experts' product.
    private static void EveryExpertWalk(Backend backend, Action<string> run)
    {
        if (backend is CudaBackend)
        {
            bool? usual = CudaBackend.StoredExpertStretches;
            try
            {
                foreach (bool stretches in new[] { true, false })
                {
                    CudaBackend.StoredExpertStretches = stretches;
                    run(stretches ? "a stretch at a time" : "a unit at a time");
                }
            }
            finally
            {
                CudaBackend.StoredExpertStretches = usual;
            }
        }
        else if (backend is VulkanBackend)
        {
            int? usual = VulkanBackend.StoredSteps;
            try
            {
                foreach (int steps in new[] { 1, 2, 4, 8 })
                {
                    VulkanBackend.StoredSteps = steps;
                    run($"{steps} times the lanes at a time");
                }
            }
            finally
            {
                VulkanBackend.StoredSteps = usual;
            }
        }
    }

    private static void StoredExpertProducts(Device device)
    {
        var random = new Random(131);
        var backend = device.Backend;
        foreach (var type in StoredKernelTypes(device).Where(t => WeightStorage.Multiplies(backend, t)))
        {
            int unit = type.BlockSize == 1 && type.BlockBits < 8 ? 8 / type.BlockBits : type.BlockSize;
            foreach (var (experts, rows, n, length, odd) in new[] { (3, 2, 70, 90, 1), (19, 60, 40, 128, 0), (2, 40, 40, 1024, 0) })
            {
                using var scope = new TensorScope();
                int k = ((length + unit - 1) / unit | odd) * unit;
                int[] cuts = [0, .. Enumerable.Range(0, experts - 1).Select(_ => random.Next(rows + 1)).Order(), rows];
                bool scaled = type.BlockSize == 1;
                var layout = scaled ? new StoredScales(2, 32, (k + 31) / 32) : default;
                int count = (n + 1) / 2 * ((k + 31) / 32);
                var stored = new List<(Storage, Storage?, Storage?, Storage?)>();
                var plain = new List<(Storage, Storage?)>();
                var hosted = new List<(Storage, Storage?)>();
                var owners = new List<StoredWeight>();
                Tensor Hold(float[] data) => Tensor.From(data, [data.Length], device);
                try
                {
                    for (int e = 0; e < experts; e++)
                    {
                        var (bytes, values) = RandomBlocks(type, n * k, random);
                        // Zero points in some experts only: the experts of a launch are stored alike, so these take turns.
                        float[]? s = scaled ? RandomFloats(random, count) : null, z = scaled && e % 5 < 2 ? RandomFloats(random, count) : null;
                        for (int i = 0; s is not null && i < values.Length; i++)
                        {
                            int at = layout.IndexOf(i / k, i % k);
                            values[i] = z is null ? values[i] * s[at] : (values[i] - z[at]) * s[at];
                        }

                        float[]? added = e % 3 == 1 ? null : RandomFloats(random, n);
                        var bias = added is null ? null : Hold(added).Storage;
                        var weight = StoredWeight.FromStored(type, bytes, k, n, null, device);
                        owners.Add(weight);
                        stored.Add((weight.StoredValues.Storage, s is null ? null : Hold(s).Storage, z is null ? null : Hold(z).Storage, bias));
                        float[] across = Transposed(values, n, k);
                        plain.Add((Tensor.From(across, [k, n], device).Storage, bias));
                        hosted.Add((Tensor.From(across, [k, n], Device.Cpu).Storage, added is null ? null : Tensor.From(added, [n], Device.Cpu).Storage));
                    }

                    var x = Tensor.From(RandomFloats(random, rows * k), [rows, k], device);
                    var offsets = Tensor.Indices(cuts, device);
                    Tensor a = Tensor.Zeros([rows, n], device), b = Tensor.Zeros([rows, n], device);
                    backend.ExpertMatMul(x.Storage, offsets.Storage, [.. plain], a.Storage, rows, k, n);
                    backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [.. stored], b.Storage, rows, k, n, layout);
                    // The float32 experts themselves: the CPU's chain over k in order, bias last, bit for bit.
                    var c = Tensor.Zeros([rows, n], Device.Cpu);
                    Device.Cpu.Backend.ExpertMatMul(Tensor.From(x.ToArray(), [rows, k], Device.Cpu).Storage, Tensor.Indices(cuts, Device.Cpu).Storage,
                        [.. hosted], c.Storage, rows, k, n);
                    Check(SameFloats(c.ToArray(), a.ToArray(), out int miss), $"float32 on {device}, {experts} experts of {rows} rows of {k} into {n}: output {miss} is not the CPU's");

                    float[] given = b.ToArray();
                    Close(a.ToArray(), given, $"{type} on {device}, {experts} experts of {rows} rows");
                    EveryExpertWalk(backend, walk =>
                    {
                        var other = Tensor.Zeros([rows, n], device);
                        backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [.. stored], other.Storage, rows, k, n, layout);
                        Check(SameFloats(given, other.ToArray(), out int apart), $"{type} on {device}, {experts} experts of {rows} rows of {k} into {n}, {walk}: output {apart} is not the usual walk's");
                    });
                }
                finally
                {
                    foreach (var owner in owners)
                    {
                        owner.Dispose();
                    }
                }
            }
        }
    }

    private static void ExpertGatedPairs(Device device)
    {
        if (device.Backend is not CudaBackend backend)
        {
            return;
        }

        var random = new Random(157);
        // As many rows an expert as a warp takes at once, fewer and more; inputs that end within a pass.
        foreach (var (experts, rows, n, k) in new[] { (3, 2, 70, 90), (19, 60, 40, 128), (4, 200, 33, 131), (2, 40, 300, 1024), (1, 5, 1, 1) })
        {
            using var scope = new TensorScope();
            int[] cuts = [0, .. Enumerable.Range(0, experts - 1).Select(_ => random.Next(rows + 1)).Order(), rows];
            var held = new List<(float[] Gate, float[]? GateBias, float[] Up, float[]? UpBias)>();
            for (int e = 0; e < experts; e++)
            {
                held.Add((RandomFloats(random, k * n), e % 3 == 1 ? null : RandomFloats(random, n), RandomFloats(random, k * n), e % 2 == 1 ? null : RandomFloats(random, n)));
            }

            float[] input = RandomFloats(random, rows * k);
            Storage On(Device where, float[] values) => Tensor.From(values, [values.Length], where).Storage;
            float[] Run(Device where, Action<Storage, Storage, Storage> run)
            {
                var y = Tensor.Zeros([rows, n], where);
                run(On(where, input), Tensor.Indices(cuts, where).Storage, y.Storage);
                return y.ToArray();
            }

            float[] Product(Device where, bool gate) => Run(where, (x, offsets, y) => where.Backend.ExpertMatMul(x, offsets,
                [.. held.Select(h => (On(where, gate ? h.Gate : h.Up), (gate ? h.GateBias : h.UpBias) is { } b ? On(where, b) : null))], y, rows, k, n));
            float[] Gated(Device where, int kind) => Run(where, (x, offsets, y) => where.Backend.ExpertGatedPair(x, offsets,
                [.. held.Select(h => (On(where, h.Gate), h.GateBias is { } a ? On(where, a) : null, On(where, h.Up), h.UpBias is { } b ? On(where, b) : null))], y, rows, k, n, kind));

            float[] gates = Product(device, gate: true), ups = Product(device, gate: false);
            Check(SameFloats(Product(Device.Cpu, gate: true), gates, out int off) && SameFloats(Product(Device.Cpu, gate: false), ups, out off), $"{experts} experts, {rows} rows: sum {off} is not the CPU's");
            foreach (int kind in new[] { 0, 1, 2, 3 })
            {
                string what = $"gated pairs on {device}, activation {kind}, {experts} experts of {rows} rows of {k} into {n}";
                float[] given = Gated(device, kind), host = Gated(Device.Cpu, kind);
                var composed = Tensor.Zeros([rows, n], device);
                backend.GatedActivation(On(device, gates), On(device, ups), composed.Storage, rows * n, kind);
                Check(SameFloats(composed.ToArray(), given, out int at), $"{what}: output {at} is not the two products' through the device's activation");
                if (kind == 2)
                {
                    Check(SameFloats(host, given, out at), $"{what}: output {at} is {given[Math.Min(at, given.Length - 1)]}, the CPU's {host[Math.Min(at, given.Length - 1)]}");
                    continue;
                }

                float most = Enumerable.Range(0, given.Length).Max(i => MathF.Abs(given[i] - host[i]) / ((1 + MathF.Abs(gates[i])) * (1 + MathF.Abs(ups[i]))));
                Check(most <= 1e-6f, $"{what}: an output is {most} (1 + |gate|) (1 + |up|) from the CPU's");
            }
        }
    }

    // Experts that share an operation give what each gives alone: the operation finds a row's expert among all of them.
    private static void ExpertsTogether(Device device)
    {
        const int Experts = 300, Rows = 90, First = 5, End = 83, N = 40;
        const float Untouched = 1234.5f;
        var random = new Random(181);
        var backend = device.Backend;
        int most = AddressTables.MostTables;
        AddressTables.MostTables = 3;                                      // each expert alone takes a table: they leave and come back
        try
        {
            // The rows of a few experts, the ends of the mixture among them; every other expert's rows are none.
            int[] picked = [0, 1, 17, 18, 130, 255, 256, 299], counts = [1, 9, 2, 30, 1, 17, 15, 3], cuts = new int[Experts + 1];
            for (int e = 0, row = First; e <= Experts; e++)
            {
                cuts[e] = row;
                row += Array.IndexOf(picked, e) is >= 0 and var at ? counts[at] : 0;
            }

            Check(cuts[^1] == End, $"the experts' rows end at {cuts[^1]}, not {End}");
            string[] names = ["q4_0", "q4_k", "iq2_xxs", "made_up_17byte"];
            ElementType?[] types = [null, .. StoredKernelTypes(device).Where(t => names.Contains(t.Name) && WeightStorage.Multiplies(backend, t)), ElementType.Int8];
            foreach (var type in types)
            {
                using var scope = new TensorScope();
                string what = $"{type?.Name ?? "float32"} on {device}";
                int k = 256;
                bool scaled = type is { BlockSize: 1 };
                var layout = scaled ? new StoredScales(1, 32, k / 32) : default;
                Storage Hold(float[] data) => Tensor.From(data, [data.Length], device).Storage;
                var x = Tensor.From(RandomFloats(random, Rows * k), [Rows, k], device);
                var owners = new List<StoredWeight>();
                try
                {
                    // A few weights in turns, as many as tell the experts apart.
                    var weights = Enumerable.Range(0, 7).Select((Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias) (int i) =>
                    {
                        var bias = i % 3 == 1 ? null : Hold(RandomFloats(random, N));
                        if (type is null)
                        {
                            return (Hold(RandomFloats(random, k * N)), null, null, bias);
                        }

                        owners.Add(StoredWeight.FromStored(type, RandomBlocks(type, N * k, random).Bytes, k, N, null, device));
                        return (owners[^1].StoredValues.Storage, scaled ? Hold(RandomFloats(random, N * k / 32)) : null, scaled ? Hold(RandomFloats(random, N * k / 32)) : null, bias);
                    }).ToArray();
                    Tensor Output() => Tensor.From(Enumerable.Repeat(Untouched, Rows * N).ToArray(), [Rows, N], device);
                    float[] Run(int[] offsets, int from, int count, int activation)
                    {
                        var y = Output();
                        Into(y, Tensor.Indices(offsets, device).Storage, from, count, activation);
                        return y.ToArray();
                    }

                    void Into(Tensor y, Storage starts, int from, int count, int activation)
                    {
                        var chosen = Enumerable.Range(from, count).Select(e => weights[e % weights.Length]);
                        if (activation >= 0)
                        {
                            backend.ExpertGatedPair(x.Storage, starts, [.. Enumerable.Range(from, count).Select(e => (weights[e % 7].Weight, weights[e % 7].Bias, weights[(e + 1) % 7].Weight, weights[(e + 1) % 7].Bias))],
                                y.Storage, Rows, k, N, activation);
                        }
                        else if (type is null)
                        {
                            backend.ExpertMatMul(x.Storage, starts, [.. chosen.Select(w => (w.Weight, w.Bias))], y.Storage, Rows, k, N);
                        }
                        else
                        {
                            backend.ExpertStoredMatMul(x.Storage, starts, [.. chosen.Select(w => (w.Weight, w.Scales, w.Zeros, w.Bias))], y.Storage, Rows, k, N, layout);
                        }
                    }

                    foreach (int activation in type is null ? new[] { -1, 0, 1, 2, 3 } : [-1])
                    {
                        string kind = activation < 0 ? $"{what}: products" : $"{what}: gated pairs, activation {activation}";
                        float[] together = Run(cuts, 0, Experts, activation), again = Run(cuts, 0, Experts, activation);
                        Check(SameFloats(together, again, out int off), $"{kind}: output {off} differs a second time");
                        Check(together.AsSpan(0, First * N).IndexOfAnyExcept(Untouched) < 0 && together.AsSpan(End * N).IndexOfAnyExcept(Untouched) < 0, $"{kind}: rows of no expert were written");
                        foreach (int e in picked)
                        {
                            float[] alone = Run([cuts[e], cuts[e + 1]], e, 1, activation);
                            Check(SameFloats(alone[(cuts[e] * N)..(cuts[e + 1] * N)], together[(cuts[e] * N)..(cuts[e + 1] * N)], out off),
                                $"{kind}: expert {e}, output {off} of its {cuts[e + 1] - cuts[e]} rows is not the one it gives alone");
                        }

                        // A recording is the first to ask for these experts' addresses, and others' take their tables' places before it is replayed.
                        var recorded = Output();
                        var starts = Tensor.Indices(cuts, device).Storage;
                        using var graph = ComputeGraph.Capture(device, () => Into(recorded, starts, 2, Experts, activation));
                        Check(graph.IsRecorded == backend.SupportsGraphs, $"{kind}: not recorded ({graph.FailureReason})");
                        for (int i = 3; i < 7; i++)
                        {
                            Run(cuts, i, Experts, activation);
                        }

                        graph.Replay();
                        Check(SameFloats(recorded.ToArray(), Run(cuts, 2, Experts, activation), out off), $"{kind}: output {off} of a recorded operation is not the direct one's");
                    }
                }
                finally
                {
                    owners.ForEach(w => w.Dispose());
                }
            }
        }
        finally
        {
            AddressTables.MostTables = most;
        }
    }

    // Cached rows of random blocks, each from a whole word, and the values they hold.
    private static (float[] Words, float[] Values) CachedRows(ElementType type, int rows, int dim, Random random)
    {
        int words = type.RowWords(dim), padded = type.RowValues(dim), rowBytes = (int)type.ByteCount(padded);
        var (blocks, decoded) = RandomBlocks(type, rows * padded, random);
        var cache = new float[rows * words];
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(cache.AsSpan());
        var values = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            blocks.AsSpan(r * rowBytes, rowBytes).CopyTo(bytes[(r * words * 4)..]);
            decoded.AsSpan(r * padded, dim).CopyTo(values.AsSpan(r * dim));
        }

        return (cache, values);
    }

    private static void StoredCacheAttention(Device device)
    {
        var random = new Random(137);
        StoredCacheAttention(device, random);
        if (device.Backend is CudaBackend)
        {
            // Heads the kernel of wide heads takes by default, on the others too.
            int? usual = CudaBackend.WideAttentionFrom;
            try
            {
                CudaBackend.WideAttentionFrom = PtxKernels.DecodeMaxDim + 1;
                StoredCacheAttention(device, random);
            }
            finally
            {
                CudaBackend.WideAttentionFrom = usual;
            }
        }
    }

    private static void StoredCacheAttention(Device device, Random random)
    {
        var backend = device.Backend;
        foreach (var type in StoredKernelTypes(device).Where(t => WeightStorage.Multiplies(backend, t)))
        {
            foreach (var (dim, tiled) in new[] { (64, false), (64, true), (40, false), (40, true), (96, false), (128, true), (160, false), (200, true) })
            {
                // Queries of `steps` new positions in each head, over a cache part full.
                int heads = 2, group = 2, steps = tiled ? 20 : 1, capacity = 200, at = tiled ? 150 : 171, words = type.RowWords(dim);
                using var scope = new TensorScope();
                var (keys, keyValues) = CachedRows(type, heads * capacity, dim, random);
                var (values, valueValues) = CachedRows(type, heads * capacity, dim, random);
                float scale = 4f / (dim * Math.Max(1e-20f, keyValues.Max(MathF.Abs)));
                var position = Tensor.From([(float)at], [1], device);
                var q = Tensor.From(RandomFloats(random, heads * group * steps * dim), [heads, group * steps, dim], device);
                Tensor k = Tensor.From(keys, [heads, capacity, words], device), v = Tensor.From(values, [heads, capacity, words], device);
                Tensor fk = Tensor.From(keyValues, [heads, capacity, dim], device), fv = Tensor.From(valueValues, [heads, capacity, dim], device);
                foreach (var variant in new[] { default, new AttentionVariant(50, 0f), new AttentionVariant(0, 2f), new AttentionVariant(70, 1.5f) })
                {
                    Tensor a = Tensor.Empty([heads, group * steps, dim], device), b = Tensor.Empty([heads, group * steps, dim], device);
                    backend.AttentionDecode(q.Storage, fk.Storage, fv.Storage, position.Storage, a.Storage, heads, group * steps, steps, capacity, dim, scale, variant);
                    backend.AttentionStored(q.Storage, k.Storage, v.Storage, position.Storage, b.Storage, heads, group * steps, steps, capacity, dim, scale, tiled, type, variant);
                    Close(a.ToArray(), b.ToArray(), $"{type} on {device}, heads of {dim}{(tiled ? ", tiled" : "")}, window {variant.Window}, soft cap {variant.Softcap}");
                }
            }
        }
    }

    // Softmax attention of each row over its positions, in float64: what every kernel rounds.
    private static float[] PlainAttention(float[] q, float[] k, float[] v, int position, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant, int[]? starts = null, int headsPerRow = 1)
    {
        var y = new float[heads * rowsPerHead * dim];
        Parallel.For(0, heads * rowsPerHead, row =>
        {
            int head = row / rowsPerHead, step = row % rowsPerHead % steps, end = Math.Min(position + step, capacity - 1) + 1;
            int start = Math.Max(variant.Window > 0 ? Math.Max(0, end - variant.Window) : 0, starts?[head / headsPerRow * steps + step] ?? 0);
            if (start >= end)
            {
                return;
            }

            var scores = new double[end - start];
            for (int p = start; p < end; p++)
            {
                double sum = 0;
                for (int d = 0; d < dim; d++)
                {
                    sum += (double)q[row * dim + d] * k[(head * capacity + p) * dim + d];
                }

                sum *= scale;
                scores[p - start] = variant.Softcap > 0 ? variant.Softcap * Math.Tanh(sum / variant.Softcap) : sum;
            }

            double most = scores.Max(), total = scores.Sum(s => Math.Exp(s - most));
            var added = new double[dim];
            for (int p = start; p < end; p++)
            {
                double weight = Math.Exp(scores[p - start] - most) / total;
                for (int d = 0; d < dim; d++)
                {
                    added[d] += weight * v[(head * capacity + p) * dim + d];
                }
            }

            for (int d = 0; d < dim; d++)
            {
                y[row * dim + d] = (float)added[d];
            }
        });
        return y;
    }

    private static void WideHeads(Device device)
    {
        // The generated kernels' own test: other devices' take widths as their capabilities say.
        if (!device.Backend.Capabilities.StoresDecodedFormats || device.Backend.Capabilities.DecodeAttentionHeadDim != int.MaxValue)
        {
            return;
        }

        var random = new Random(149);
        var types = StoredKernelTypes(device).Where(t => t.Name is "q4_0" or "iq2_xxs" or "made_up_17byte" or "made_up_prime").ToArray();
        int? usual = CudaBackend.WideAttentionFrom;
        try
        {
            // 13000: a single row of sums past 48 KiB of shared memory. 40 and 200: the setting below the other kernels' end.
            foreach (var (dim, heads, capacity) in new[] { (257, 2, 150), (300, 2, 90), (512, 2, 300), (1000, 1, 70), (2048, 1, 200), (13000, 1, 40), (40, 2, 90), (200, 2, 150) })
            {
                CudaBackend.WideAttentionFrom = Math.Min(dim, usual ?? dim);
                WideHeads(device, random, types, dim, heads, capacity);
            }
        }
        finally
        {
            CudaBackend.WideAttentionFrom = usual;
        }
    }

    private static void WideHeads(Device device, Random random, ElementType[] types, int dim, int heads, int capacity)
    {
        var backend = device.Backend;
        using var scope = new TensorScope();
        using var none = Autograd.NoGrad();
        float[] k = RandomFloats(random, heads * capacity * dim), v = RandomFloats(random, heads * capacity * dim);
        Tensor fk = Tensor.From(k, [heads, capacity, dim], device), fv = Tensor.From(v, [heads, capacity, dim], device);
        Tensor zero = Tensor.From([0f], [1], device);
        int half = (dim + 1) / 2, bytes = (dim + 3) / 4;
        Tensor hk = Tensor.Zeros([heads, capacity, half], device), hv = Tensor.Zeros([heads, capacity, half], device);
        Tensor bk = Tensor.Zeros([heads, capacity, bytes], device), bv = Tensor.Zeros([heads, capacity, bytes], device), sk = Tensor.Zeros([heads, capacity], device), sv = Tensor.Zeros([heads, capacity], device);
        backend.KeyValueWriteBFloat16(fk.Storage, hk.Storage, zero.Storage, heads, capacity, capacity, dim);
        backend.KeyValueWriteBFloat16(fv.Storage, hv.Storage, zero.Storage, heads, capacity, capacity, dim);
        backend.KeyValueWriteInt8(fk.Storage, bk.Storage, sk.Storage, zero.Storage, heads, capacity, capacity, dim);
        backend.KeyValueWriteInt8(fv.Storage, bv.Storage, sv.Storage, zero.Storage, heads, capacity, capacity, dim);
        float[] Halves(Tensor packed)
        {
            var y = Tensor.Zeros([heads * capacity, dim], device);
            backend.BFloat16Dequantize(packed.Storage, y.Storage, heads * capacity, dim);
            return y.ToArray();
        }

        float[] Bytes(Tensor packed, Tensor scales)
        {
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<float, sbyte>(packed.ToArray());
            var rowScales = scales.ToArray();
            var y = new float[heads * capacity * dim];
            for (int i = 0; i < y.Length; i++)
            {
                y[i] = words[i / dim * bytes * 4 + i % dim] * rowScales[i / dim];
            }

            return y;
        }

        float[] hkv = Halves(hk), hvv = Halves(hv), bkv = Bytes(bk, sk), bvv = Bytes(bv, sv);
        foreach (int steps in new[] { 1, 20 })
        {
            int group = steps == 1 ? 2 : 1, rows = group * steps, at = capacity - steps - 7;
            float scale = 8f / dim;
            float[] queries = RandomFloats(random, heads * rows * dim);
            var q = Tensor.From(queries, [heads, rows, dim], device);
            var position = Tensor.From([(float)at], [1], device);
            // The second head's rows are its own sequence's; its first step (when there are several) sees nothing.
            int[] starts = [.. Enumerable.Range(0, heads * steps).Select(i => i / steps == 0 ? 3 : i % steps == 0 && steps > 1 ? capacity : 20)];
            var startsOf = Tensor.From([.. starts.Select(i => (float)i)], [starts.Length], device);
            foreach (var variant in new[] { default, new AttentionVariant(33, 1.5f) })
            {
                void Same(string cache, float[] kv, float[] vv, Action<Storage> run, int[]? from = null)
                {
                    var y = Tensor.Empty([heads, rows, dim], device);
                    run(y.Storage);
                    Close(PlainAttention(queries, kv, vv, at, heads, rows, steps, capacity, dim, scale, variant, from), y.ToArray(),
                        $"{cache} on {device}, heads of {dim}, {steps} steps, window {variant.Window}, soft cap {variant.Softcap}{(from is null ? "" : ", rows of different lengths")}");
                }

                Same("a float32 cache", k, v, y => backend.AttentionDecode(q.Storage, fk.Storage, fv.Storage, position.Storage, y, heads, rows, steps, capacity, dim, scale, variant));
                Same("a bfloat16 cache", hkv, hvv, y => backend.AttentionBFloat16(q.Storage, hk.Storage, hv.Storage, position.Storage, y, heads, rows, steps, capacity, dim, scale, steps >= 8, variant));
                Same("an int8 cache", bkv, bvv, y => backend.AttentionInt8(q.Storage, bk.Storage, bv.Storage, sk.Storage, sv.Storage, position.Storage, y, heads, rows, steps, capacity, dim, scale, steps >= 8, variant));
                if (backend is IRowAttentionBackend sequences)
                {
                    Same("a float32 cache", k, v, y => sequences.AttentionRows(q.Storage, fk.Storage, fv.Storage, position.Storage, y, startsOf.Storage, heads, 1, rows, steps, capacity, dim, scale, variant), starts);
                    Same("a bfloat16 cache", hkv, hvv, y => sequences.AttentionRowsBFloat16(q.Storage, hk.Storage, hv.Storage, position.Storage, y, startsOf.Storage, heads, 1, rows, steps, capacity, dim, scale, variant), starts);
                }

                foreach (var type in types)
                {
                    if (dim > 2048 && type.Name != "q4_0")
                    {
                        continue;
                    }

                    var (keys, keyValues) = CachedRows(type, heads * capacity, dim, random);
                    var (values, valueValues) = CachedRows(type, heads * capacity, dim, random);
                    float typeScale = 8f / (dim * Math.Max(1e-20f, keyValues.Max(MathF.Abs)));
                    var tk = Tensor.From(keys, [heads, capacity, type.RowWords(dim)], device);
                    var tv = Tensor.From(values, [heads, capacity, type.RowWords(dim)], device);
                    var y = Tensor.Empty([heads, rows, dim], device);
                    backend.AttentionStored(q.Storage, tk.Storage, tv.Storage, position.Storage, y.Storage, heads, rows, steps, capacity, dim, typeScale, steps >= 8, type, variant);
                    Close(PlainAttention(queries, keyValues, valueValues, at, heads, rows, steps, capacity, dim, typeScale, variant), y.ToArray(),
                        $"a {type} cache on {device}, heads of {dim}, {steps} steps, window {variant.Window}, soft cap {variant.Softcap}");
                }
            }
        }
    }

    private static void StoredOperationsRecord(Device device)
    {
        var random = new Random(139);
        var backend = device.Backend;
        // A type no other test uses, so its kernels are compiled while the graph records.
        var type = new ElementType
        {
            Name = "made_up_recorded", Summary = "32 signed bytes and a float32 scale", BlockSize = 32, BlockBits = 288, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(32, 36, (b, i) => b.SByte(i + 4).ToFloat() * (b.Single(0) * 2f)),
            Encoder = BlockProgram.CreateEncoder(32, 36, b =>
            {
                var words = new BlockValue[9];
                words[0] = b.Int(BitConverter.SingleToInt32Bits(1f / 64f));
                for (int w = 0; w < 8; w++)
                {
                    var word = b.Int(0);
                    for (int i = 0; i < 4; i++)
                    {
                        word |= (b.Min(b.Max((b.Value(4 * w + i) * 32f).Round(), b.Int(-127)), b.Int(127)) & 0xFF) << (8 * i);
                    }

                    words[w + 1] = word;
                }

                return words;
            }),
        };
        if (!WeightStorage.Multiplies(backend, type))
        {
            return;
        }

        const int n = 80, k = 1024, heads = 2, capacity = 40, dim = 64;
        var (bytes, _) = RandomBlocks(type, n * k, random);
        using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
        using var scope = new TensorScope();
        int words = type.RowWords(dim);
        Tensor x = Tensor.From(RandomFloats(random, 100 * k), [100, k], device), ids = Tensor.Indices([3, 79, 0], device), position = Tensor.From([4f], [1], device);
        Tensor q = Tensor.From(RandomFloats(random, heads * dim), [heads, dim], device), offsets = Tensor.Indices([0, 60, 100], device);
        // Heads wider than a warp's registers hold: a step's kernel and a prompt's.
        const int prompt = 8;
        int wideDim = Math.Min(320, device.Backend.Capabilities.DecodeAttentionHeadDim);          // past the narrow kernels where the device takes wider heads
        Tensor wideCache = Tensor.From(CachedRows(type, heads * capacity, wideDim, random).Words, [heads, capacity, type.RowWords(wideDim)], device);
        Tensor wideQueries = Tensor.From(RandomFloats(random, heads * prompt * wideDim), [heads, prompt, wideDim], device);
        var w = stored.StoredValues.Storage;
        // The reduced gradients' own input: a product's result would be rounded to 16 or 8 bits again, where two sums added in
        // another order, a float32 rounding apart, may round to different values.
        Tensor arriving = Tensor.From(RandomFloats(random, 100 * n), [100, n], device);
        Tensor[] Run(bool recorded)
        {
            Tensor few = Tensor.Zeros([2, n], device), many = Tensor.Zeros([100, n], device), back = Tensor.Zeros([100, k], device), rows = Tensor.Zeros([3, k], device);
            Tensor cache = Tensor.Zeros([heads, capacity, words], device), wide = Tensor.Zeros([heads * capacity, dim], device), attended = Tensor.Zeros([heads, dim], device);
            Tensor tiled = Tensor.Zeros([heads, dim], device), experts = Tensor.Zeros([100, n], device), whole = Tensor.Zeros([k, n], device);
            Tensor wideStep = Tensor.Zeros([heads, wideDim], device), widePrompt = Tensor.Zeros([heads, prompt, wideDim], device);
            var reduced = new[] { MatMulPrecision.BFloat16, MatMulPrecision.Float16, MatMulPrecision.Float8 }
                .Select(p => (Precision: p, Product: Tensor.Zeros([100, n], device), Gradient: Tensor.Zeros([100, k], device))).ToArray();
            Tensor full = Tensor.Zeros([100, k], device);
            void Step()
            {
                backend.Fill(full.Storage, 100 * k, 0f);
                backend.StoredMatMulTransposed(arriving.Storage, w, null, null, full.Storage, 100, n, k, default);
                backend.StoredMatMul(x.Storage, w, null, null, few.Storage, 2, n, k, default);
                backend.StoredMatMul(x.Storage, w, null, null, many.Storage, 100, n, k, default);
                backend.Fill(back.Storage, 100 * k, 0f);
                backend.StoredMatMulTransposed(many.Storage, w, null, null, back.Storage, 100, n, k, default);
                backend.StoredGather(w, null, null, ids.Storage, rows.Storage, 3, k, n, default);
                backend.ExpandStored(w, null, null, whole.Storage, n, k, default);
                backend.KeyValueWriteStored(q.Storage, cache.Storage, position.Storage, heads, 1, capacity, dim, type);
                backend.KeyValueExpandStored(cache.Storage, wide.Storage, heads * capacity, dim, type);
                backend.AttentionStored(q.Storage, cache.Storage, cache.Storage, position.Storage, attended.Storage, heads, 1, 1, capacity, dim, 0.1f, false, type);
                backend.AttentionStored(q.Storage, cache.Storage, cache.Storage, position.Storage, tiled.Storage, heads, 1, 1, capacity, dim, 0.1f, true, type);
                backend.AttentionStored(wideQueries.Storage, wideCache.Storage, wideCache.Storage, position.Storage, wideStep.Storage, heads, 1, 1, capacity, wideDim, 0.05f, false, type);
                backend.AttentionStored(wideQueries.Storage, wideCache.Storage, wideCache.Storage, position.Storage, widePrompt.Storage, heads, prompt, prompt, capacity, wideDim, 0.05f, true, type);
                backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [(w, null, null, null), (w, null, null, null)], experts.Storage, 100, k, n, default);
                foreach (var (precision, product, gradient) in reduced)
                {
                    using var mode = MixedPrecision.Use(precision);
                    backend.StoredMatMul(x.Storage, w, null, null, product.Storage, 100, n, k, default);
                    backend.Fill(gradient.Storage, 100 * k, 0f);
                    backend.StoredMatMulTransposed(arriving.Storage, w, null, null, gradient.Storage, 100, n, k, default);
                }
            }

            // Two tokens, one position after the other.
            if (recorded)
            {
                using var graph = ComputeGraph.Capture(device, Step);
                position.CopyFrom([4f]);
                graph.Replay();
                position.CopyFrom([5f]);
                graph.Replay();
                device.Synchronize();
            }
            else
            {
                position.CopyFrom([4f]);
                Step();
                position.CopyFrom([5f]);
                Step();
            }

            return [few, many, back, rows, cache, wide, attended, tiled, experts, whole, wideStep, widePrompt, .. reduced.SelectMany(r => new[] { r.Product, r.Gradient }), full];
        }

        // Recorded first, before any of these kernels exists.
        var replayed = Run(recorded: true);
        var called = Run(recorded: false);
        string[] names = ["few rows", "many rows", "the input's gradient", "gathered rows", "the cache", "the widened cache", "attention", "tiled attention", "experts", "the expanded weights", "a wide head's attention", "a prompt's wide heads",
            "the bfloat16 product", "the bfloat16 gradient", "the float16 product", "the float16 gradient", "the fp8 product", "the fp8 gradient"];
        for (int i = 0; i < names.Length; i++)
        {
            // The reduced products are the last six: nothing is measured while recording, so those run in float32 there.
            float[] InFloat32() => called[(names.Length - i) % 2 == 0 ? 1 : ^1].ToArray();
            CloseInEither(called[i].ToArray(), i < names.Length - 6 ? called[i].ToArray : InFloat32, replayed[i].ToArray(), $"{device}: {names[i]} of a recorded graph");
        }
    }
}
