// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Gpu.Vulkan;
using Idrak.Layers;

// Matrix units on Vulkan (cooperative matrices, VulkanBackend.Matrix.cs): the shape is chosen from what a device reports
// (bfloat16 operands, float32 sums), a device without them runs exactly the kernels it ran before, and the
// cooperative-matrix products (each float32 operand as three exact bfloat16 terms) match the CPU within float32 error,
// element by element relative to the sum of the magnitudes it adds (so rows and columns of very different sizes are each
// checked). On a device with bfloat16 cooperative matrices the products run on them; on one without (a CPU driver), they
// run emulated (everything but the matrix operations as on such a device) in several shapes and subgroup counts.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanMatrixGroup =
    [
        ("vulkan matrix units: the cooperative-matrix shape comes from what the device reports (bfloat16 operands, float32 sums, subgroup scope, a shape the kernels tile; the most multiply-adds per operation)", VulkanMatrixShapeChoice),
        ("vulkan matrix units: without cooperative matrices nothing changes (no matrix kernel is a candidate or runs; asking for one runs the float32 kernels, matching the CPU)", VulkanMatrixAbsent),
        ("vulkan matrix units: the cooperative-matrix products match the CPU within float32 error (float32 every transpose, batches, beta; partial blocks; rows and columns from 1e-12 to 1e12 and past 65504; the device's matrices, or emulated in several shapes and subgroup counts)", VulkanMatrixProducts),
        ("vulkan matrix units: NV cooperative_matrix2 through the builder (workgroup-scope float16 matrices of a reported flexible shape: a per-element function of row and column, row and column reductions, an accumulator made an A operand and transposed into a B one) gives the CPU's numbers exactly", VulkanCoop2Operations),
        ("vulkan matrix units: every prompt lane of a plain float weight's stored product (float32, float16, bfloat16; the term lanes: cooperative_matrix2's of float32 codes, W as stored split in registers, KHR's of 16-bit codes, W as stored) against float64, an outlier row and a tiny row: the matrix units within 1e-6 of the terms' magnitudes, the exact lanes 1e-5", VulkanTermLanes),
    ];

    internal static VkCooperativeMatrixProperties MatrixProperties(uint m, uint n, uint k, uint a = VulkanDriver.ComponentBFloat16, uint b = VulkanDriver.ComponentBFloat16,
        uint c = 1, uint result = 1, uint scope = 3) =>
        new() { MSize = m, NSize = n, KSize = k, AType = a, BType = b, CType = c, ResultType = result, Scope = scope };

    internal static void VulkanMatrixShapeChoice(Device device)
    {
        _ = device;
        // A list of the kind one device reports (16-bit and 8-bit types, several shapes): the bfloat16 → float32 shape with the
        // most work (a float16 one with more takes no part: float16 does not hold every float32 value).
        var chosen = VulkanBackend.ChooseMatrixShape([MatrixProperties(16, 8, 8), MatrixProperties(16, 8, 16), MatrixProperties(16, 16, 16, a: 3, b: 3, c: 5, result: 5),
            MatrixProperties(16, 16, 16), MatrixProperties(16, 16, 16, c: 0, result: 0), MatrixProperties(16, 16, 32, a: 0, b: 0)]);
        Check(chosen == new VulkanKernels.CoopShape(16, 16, 16), $"chose {chosen}");
        // Another kind (one narrow shape): taken as reported.
        Check(VulkanBackend.ChooseMatrixShape([MatrixProperties(8, 16, 16)]) == new VulkanKernels.CoopShape(8, 16, 16), "8 × 16 × 16");
        // Ties go to the first reported.
        Check(VulkanBackend.ChooseMatrixShape([MatrixProperties(16, 8, 16), MatrixProperties(8, 16, 16)]) == new VulkanKernels.CoopShape(16, 8, 16), "tie");
        // Nothing usable: other scopes, 16-bit sums only, float16 operands, integers only, shapes the kernels do not tile.
        Check(VulkanBackend.ChooseMatrixShape([MatrixProperties(16, 16, 16, scope: 2), MatrixProperties(16, 16, 16, c: 0, result: 0), MatrixProperties(16, 16, 16, a: 0, b: 0),
            MatrixProperties(16, 16, 32, a: 3, b: 3, c: 5, result: 5), MatrixProperties(16, 16, 4), MatrixProperties(64, 64, 16)]) is null, "nothing usable");
        Check(VulkanBackend.ChooseMatrixShape([]) is null, "empty list");
    }

    internal static void VulkanMatrixAbsent(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var own = (VulkanBackend)device.Backend;
        Console.WriteLine($"    ({device}: {own.DescribeMatrixUnits()})");
        var saved = VulkanBackend.MatrixUnitsOverride;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-matrix-absent-{Environment.ProcessId}.tsv");
        string? savedCache = VulkanBackend.TuningCacheFile;
        (VulkanBackend.MatrixUnitsOverride, VulkanBackend.TuningCacheFile) = (false, cache);
        try
        {
            WithBackend(device.Ordinal, mapped: true, backend =>
            {
                Check(backend.MatrixShape is null && backend.DescribeMatrixUnits() == "no cooperative matrices", backend.DescribeMatrixUnits());
                foreach (int? kernel in new int?[] { 3, null })
                {
                    VulkanBackend.MatMulKernel = kernel;
                    MatrixProductCases(backend, $"without cooperative matrices, kernel {kernel?.ToString() ?? "measured"}", full: false, expectMatrix: false);
                }
            });
        }
        finally
        {
            (VulkanBackend.MatrixUnitsOverride, VulkanBackend.TuningCacheFile) = (saved, savedCache);
            File.Delete(cache);
            VulkanBackend.MatMulKernel = null;
        }
    }

    internal static void VulkanMatrixProducts(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        if (Environment.GetEnvironmentVariable("IDRAK_VULKAN_KERNELS") is "0" or "false")
        {
            Skip("IDRAK_VULKAN_KERNELS=0: kernels off");
        }

        string cache = Path.Combine(Path.GetTempPath(), $"idrak-matrix-tuning-{Environment.ProcessId}.tsv");
        string? savedCache = VulkanBackend.TuningCacheFile;
        VulkanBackend.TuningCacheFile = cache;
        try
        {
            var own = (VulkanBackend)device.Backend;
            if (own.MatrixShape is { } native && !own.MatrixUnitsEmulated)
            {
                // The device's own cooperative matrices: forced, then measured (any choice must match).
                WithBackend(device.Ordinal, mapped: true, backend =>
                {
                    Console.WriteLine($"    ({backend.DescribeMatrixUnits()})");
                    Check(backend.MatrixShape == native, $"shape {backend.MatrixShape} on a second backend, {native} on the first");
                    VulkanBackend.MatMulKernel = 3;
                    MatrixProductCases(backend, $"{device} {native}", full: true, expectMatrix: true);
                    VulkanBackend.MatMulKernel = null;
                    MatrixProductCases(backend, $"{device} {native}, measured", full: false, expectMatrix: false);
                });
                return;
            }

            // Emulated: shapes with one, two and four tiles per side of a subgroup block, at the default width (four
            // subgroups: one round), half of it (two rounds) and twice it (half the subgroups idle in the products).
            int subgroup = (int)own.Facts.SubgroupSize;
            var cases = new (VulkanKernels.CoopShape Shape, int? Width)[]
            {
                (new(16, 16, 16), null), (new(16, 16, 16), 2 * subgroup), (new(8, 8, 8), 8 * subgroup), (new(16, 8, 16), null), (new(8, 32, 8), null), (new(32, 16, 16), 4 * subgroup), (new(16, 16, 32), null),
            };
            bool ran = false;
            foreach (var (shape, width) in cases)
            {
                VulkanBackend.EmulatedMatrixUnits = shape;
                VulkanBackend.CoopWidthOverride = width is int w && w >= 16 && w <= VulkanKernels.MaxWidth ? w : null;
                WithBackend(device.Ordinal, mapped: true, backend =>
                {
                    if (backend.MatrixShape is null || !backend.MatrixUnitsEmulated)
                    {
                        return;                                                // the subgroup size does not divide the shape
                    }

                    ran = true;
                    VulkanBackend.MatMulKernel = 3;
                    // A depth of 32 needs 45,568 bytes of workgroup memory, 16 (K at most 16) 32,512: on a device with
                    // less, the float32 kernels run instead (checked too).
                    bool fits = backend.Limits.SharedBytes >= (shape.K <= 16 ? 32512 : 45568);
                    MatrixProductCases(backend, $"emulated {shape}, width {backend.CoopWidth}, subgroup {subgroup}{(fits ? "" : ", no room: float32 kernels")}",
                        full: width is null && shape.M == 16 && shape.N == 16, expectMatrix: fits);
                });
            }

            if (!ran)
            {
                Console.WriteLine($"    ({device}: subgroups of {subgroup}: the emulation cannot run; the kernels are validated by spirv-val only)");
            }
        }
        finally
        {
            VulkanBackend.EmulatedMatrixUnits = null;
            VulkanBackend.CoopWidthOverride = null;
            VulkanBackend.MatMulKernel = null;
            VulkanBackend.TuningCacheFile = savedCache;
            File.Delete(cache);
        }
    }

    // The products through `backend` against the CPU: float32 (every transpose, batches, beta), on partial blocks and on
    // rows and columns of very different magnitudes. With
    // `expectMatrix`, a cooperative-matrix kernel must have run each of them; without it, none may run when the backend
    // has no cooperative matrices.
    internal static void MatrixProductCases(VulkanBackend backend, string label, bool full, bool expectMatrix)
    {
        var random = new Random(41);
        float[] R(int n, float lo = -1f, float hi = 1f) => [.. Enumerable.Range(0, n).Select(_ => lo + (hi - lo) * random.NextSingle())];
        // Values whose rows (or columns, every `stride` values) span 1e-12 to 1e12 and some past 65504, some all zero.
        float[] Spread(int lines, int length, bool alongRows)
        {
            float[] factors = [1e-12f, 1f, 3e-5f, 0f, 1e12f, 7e4f, 1e-3f, 250f];
            var values = R(lines * length);
            for (int i = 0; i < values.Length; i++)
            {
                int line = alongRows ? i / length : i % lines;
                values[i] *= factors[line % factors.Length];
            }

            return values;
        }

        // float32 products.
        var matShapes = full
            ? new[] { (1, 64, 64, 64), (2, 70, 130, 33), (3, 129, 65, 200), (1, 5, 7, 3), (1, 100, 1, 40), (1, 1, 90, 77), (2, 64, 64, 0) }
            : [(2, 70, 130, 33), (1, 5, 7, 3)];
        foreach (var (batch, m, n, k) in matShapes)
        {
            foreach (var (ta, tb) in new[] { (false, false), (true, false), (false, true), (true, true) })
            {
                foreach (float beta in new[] { 0f, 0.5f })
                {
                    float[] a = R(batch * m * k), b = R(batch * k * n), c = R(batch * m * n);
                    MatrixCase(backend, $"{label}: float32 {batch}×{m}×{n}×{k}, transA {ta}, transB {tb}, beta {beta}", [a, b, c], 2,
                        (be, s) => be.BatchedMatMul(s[0], s[1], s[2], batch, m, n, k, ta, tb, beta), AbsProduct(a, b, batch, m, n, k, ta, tb, beta, c), expectMatrix);
                }
            }
        }

        // Rows of a and columns of b of very different magnitudes (each output checked against its own terms).
        foreach (var (ta, tb) in new[] { (false, false), (true, true) })
        {
            const int M = 72, N = 80, K = 70;
            float[] a = ta ? Spread(M, K, alongRows: false) : Spread(M, K, alongRows: true);
            float[] b = tb ? Spread(N, K, alongRows: true) : Spread(N, K, alongRows: false);
            MatrixCase(backend, $"{label}: float32 spread magnitudes, transA {ta}, transB {tb}", [a, b, new float[M * N]], 2,
                (be, s) => be.BatchedMatMul(s[0], s[1], s[2], 1, M, N, K, ta, tb, 0f), AbsProduct(a, b, 1, M, N, K, ta, tb, 0f, null), expectMatrix);
        }
    }

    // Σ_k |op(a)[i, kk]| · |op(b)[kk, j]| (+ |beta · c|) per output, in double: what each output's float32 error is relative to.
    internal static double[] AbsProduct(float[] a, float[] b, int batch, int m, int n, int k, bool ta, bool tb, float beta, float[]? c)
    {
        var bound = new double[batch * m * n];
        for (int bi = 0; bi < batch; bi++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double sum = 0;
                    for (int kk = 0; kk < k; kk++)
                    {
                        float av = a[bi * m * k + (ta ? kk * m + i : i * k + kk)], bv = b[bi * k * n + (tb ? j * k + kk : kk * n + j)];
                        sum += Math.Abs((double)av * bv);
                    }

                    int o = bi * m * n + i * n + j;
                    bound[o] = sum + (c is null ? 0 : Math.Abs((double)beta * c[o]));
                }
            }
        }

        return bound;
    }

    // Runs `op` on the CPU and on `backend` (no host fallback) over copies of `inputs`, and checks storage `output`: every
    // element within 1e-4 of its bound (the sum of the magnitudes it adds) of the CPU's. With `expectMatrix` a
    // cooperative-matrix kernel must have run; without cooperative matrices on the backend, none may.
    internal static void MatrixCase(VulkanBackend backend, string what, float[][] inputs, int output, Action<Backend, Storage[]> op, double[] bound, bool expectMatrix)
    {
        var expected = RunMatrixOn(CpuBackend.Instance, inputs, output, op);
        var operations = new ConcurrentDictionary<string, long>();
        var kernels = new ConcurrentDictionary<string, long>();
        CountHostCalls(backend, operations);
        backend.DispatchesByKernel = kernels;
        float[] actual;
        try
        {
            actual = RunMatrixOn(backend, inputs, output, op);
        }
        finally
        {
            CountHostCalls(backend, null);
            backend.DispatchesByKernel = null;
        }

        bool matrixRan = kernels.Keys.Any(name => name.StartsWith("coop_", StringComparison.Ordinal));
        Check(operations.IsEmpty, $"{what}: host fallback for {string.Join(", ", operations.Keys)}");
        Check(!expectMatrix || matrixRan, $"{what}: no cooperative-matrix kernel ran (ran {string.Join(", ", kernels.Keys)})");
        Check(backend.MatrixShape is not null || !matrixRan, $"{what}: a cooperative-matrix kernel ran without cooperative matrices");
        for (int i = 0; i < expected.Length; i++)
        {
            double error = Math.Abs((double)expected[i] - actual[i]);
            if (!(error <= 1e-4 * bound[i] + 1e-37))
            {
                throw new Exception($"{what}: element {i} is {actual[i]}, expected {expected[i]} (bound {bound[i]:G3})");
            }
        }

        static float[] RunMatrixOn(Backend b, float[][] inputs, int output, Action<Backend, Storage[]> op)
        {
            var storages = inputs.Select(d => { var s = b.Allocate(d.Length, false); b.Upload(d, s); return s; }).ToArray();
            try
            {
                op(b, storages);
                var result = new float[inputs[output].Length];
                b.Download(storages[output], result);
                return result;
            }
            finally
            {
                foreach (var s in storages)
                {
                    s.Release();
                }
            }
        }
    }

    // NV cooperative_matrix2's operations through the builder (SpirV\KernelBuilder.Coop2.cs), on a device that enables them
    // with its per-element operations, reductions and conversions: workgroup-scope float16 matrices of a flexible shape the
    // device reports (twice its row and column granularity, its k granularity), A · B into float32 sums, each element made
    // e · (row + 1) + column by a per-element function, the rows' largest and the columns' sums by reductions, the result
    // rounded to float16 and made an A operand (times an identity: the same numbers) and transposed into a B operand (an
    // identity times it: the transpose). Small integers throughout, so every number is exact and the CPU's are the same bits.
    internal static void VulkanCoop2Operations(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var own = (VulkanBackend)device.Backend;
        var features = own.Features;
        const uint Parts = 0b11100;                                        // reductions, conversions, per-element operations
        var flexible = features.FlexibleShapes.Where(f => f.AType == VulkanDriver.ComponentFloat16 && f.BType == VulkanDriver.ComponentFloat16
            && f.CType == VulkanDriver.ComponentFloat32 && f.ResultType == VulkanDriver.ComponentFloat32 && f.Scope == VulkanDriver.ScopeWorkgroup
            && f.WorkgroupInvocations is > 0 and <= 1024).ToArray();
        if (!features.Has(VulkanFeatures.Coop2) || (features.Coop2Parts & Parts) != Parts || flexible.Length == 0 || !features.Has(VulkanFeatures.Float16))
        {
            Console.WriteLine($"    ({device}: no NV cooperative_matrix2 with per-element operations, reductions and conversions at workgroup scope: nothing to check)");
            return;
        }

        var shape = flexible[0];
        int m = 2 * (int)shape.MGranularity, n = 2 * (int)shape.NGranularity, depth = (int)shape.KGranularity, threads = (int)shape.WorkgroupInvocations;
        var k = new KernelBuilder("coop2_operations", threads);
        var (a, b, y, rows, columns, back, turned) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("y"), k.Buffer("rows"), k.Buffer("columns"), k.Buffer("back"), k.Buffer("turned"));
        var aS = k.SharedHalf("aS", m * depth);
        var bS = k.SharedHalf("bS", depth * n);
        var identityN = k.SharedHalf("identityN", n * n);
        var stage = k.Shared("stage", m * n);
        var tid = k.LocalX;
        k.For(tid, k.Int(m * depth), threads, i => aS[i] = a[i]);
        k.For(tid, k.Int(depth * n), threads, i => bS[i] = b[i]);
        k.For(tid, k.Int(n * n), threads, i => identityN[i] = k.Select((i / n).Eq(i % n), k.Float(1f), k.Float(0f)));
        k.Barrier();
        var scope = MatrixScope.Workgroup;
        uint aType = k.MatrixType(m, depth, MatrixUse.A, MatrixComponent.Half, scope), bType = k.MatrixType(depth, n, MatrixUse.B, MatrixComponent.Half, scope);
        uint sums = k.MatrixType(m, n, MatrixUse.Accumulator, MatrixComponent.Float, scope), halves = k.MatrixType(m, n, MatrixUse.Accumulator, MatrixComponent.Half, scope);
        uint asA = k.MatrixType(m, n, MatrixUse.A, MatrixComponent.Half, scope), identityB = k.MatrixType(n, n, MatrixUse.B, MatrixComponent.Half, scope);
        uint identityA = k.MatrixType(n, n, MatrixUse.A, MatrixComponent.Half, scope), turnedB = k.MatrixType(n, m, MatrixUse.B, MatrixComponent.Half, scope);
        uint turnedSums = k.MatrixType(n, m, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint product = k.MatrixProduct(sums, k.MatrixLoad(aType, aS, k.Int(0), depth), k.MatrixLoad(bType, bS, k.Int(0), n), k.MatrixFilled(sums, k.Float(0f)));
        uint made = k.MatrixPerElement(sums, ScalarKind.Float, product, (row, column, e, _) => e * (row.ToFloat() + 1f) + column.ToFloat());

        void Out(uint value, Buf target, int stride, int count)
        {
            k.MatrixStoreValue(value, stage, k.Int(0), stride);
            k.Barrier();
            k.For(tid, k.Int(count), threads, i => target[i] = stage[i]);
            k.Barrier();
        }

        Out(made, y, n, m * n);
        Out(k.MatrixReduce(sums, ScalarKind.Float, made, MatrixReduction.Row, (p, q) => k.Max(p, q)), rows, n, m * n);
        Out(k.MatrixReduce(sums, ScalarKind.Float, made, MatrixReduction.Column, (p, q) => p + q), columns, n, m * n);
        uint half = k.MatrixConvert(halves, made, ScalarKind.Float, ScalarKind.Half);
        Out(k.MatrixProduct(sums, k.MatrixUseOf(asA, half), k.MatrixLoad(identityB, identityN, k.Int(0), n), k.MatrixFilled(sums, k.Float(0f))), back, n, m * n);
        Out(k.MatrixProduct(turnedSums, k.MatrixLoad(identityA, identityN, k.Int(0), n), k.MatrixTranspose(turnedB, half), k.MatrixFilled(turnedSums, k.Float(0f))), turned, m, n * m);
        var built = k.Build();
        var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };

        var random = new Random(5);
        float[] av = [.. Enumerable.Range(0, m * depth).Select(_ => (float)random.Next(-1, 2))], bv = [.. Enumerable.Range(0, depth * n).Select(_ => (float)random.Next(-1, 2))];
        var expected = new float[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float e = 0;
                for (int q = 0; q < depth; q++)
                {
                    e += av[i * depth + q] * bv[q * n + j];
                }

                expected[i * n + j] = e * (i + 1) + j;
            }
        }

        var storages = new[] { av, bv, new float[m * n], new float[m * n], new float[m * n], new float[m * n], new float[n * m] }
            .Select(d => { var s = own.Allocate(d.Length, false); own.Upload(d, s); return s; }).ToArray();
        try
        {
            kernel.Dispatch(own, 1, 1, 1, storages, []);
            float[] Read(int at, int length)
            {
                var values = new float[length];
                own.Download(storages[at], values);
                return values;
            }

            var (made2, rowMost, columnSum, again, transposed) = (Read(2, m * n), Read(3, m * n), Read(4, m * n), Read(5, m * n), Read(6, n * m));
            Check(made2.SequenceEqual(expected), $"per-element e · (row + 1) + column: {string.Join(", ", made2.Take(8))} against {string.Join(", ", expected.Take(8))}");
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    float most = Enumerable.Range(0, n).Max(c => expected[i * n + c]), sum = Enumerable.Range(0, m).Sum(r => expected[r * n + j]);
                    Check(rowMost[i * n + j] == most, $"row {i}'s largest at column {j}: {rowMost[i * n + j]}, expected {most}");
                    Check(columnSum[i * n + j] == sum, $"column {j}'s sum at row {i}: {columnSum[i * n + j]}, expected {sum}");
                    Check(again[i * n + j] == expected[i * n + j], $"the result as an A operand times an identity at ({i}, {j}): {again[i * n + j]}, expected {expected[i * n + j]}");
                    Check(transposed[j * m + i] == expected[i * n + j], $"the transposed result at ({j}, {i}): {transposed[j * m + i]}, expected {expected[i * n + j]}");
                }
            }

            Console.WriteLine($"    ({device}: workgroup-scope float16 {m} x {n} x {depth}, {threads} invocations: per-element, row and column reductions, use conversion and transpose exact)");
        }
        finally
        {
            foreach (var s in storages)
            {
                s.Release();
            }
        }
    }
}
