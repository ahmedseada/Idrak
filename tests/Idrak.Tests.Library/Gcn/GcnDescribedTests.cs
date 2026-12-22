// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's described lane (GcnKernels.Described.cs, HipTypePlan) on the GCN interpreter: every built-in type the plan reads,
// its weights' bytes as the type writes them (random bytes where it writes none), multiplied by the few-row kernels and the
// tiled kernel, each output within 1e-5 of its terms' magnitudes of the float64 product of x and the decoded weights (the
// rule every lane is held to: DeviceProof's StoredReference), the same bits under two wave orders.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GcnDescribedGroup =
    [
        ("gcn kernels: described: every built-in type HIP's plan reads, by the few-row kernels (1, 3 and 8 rows of x in launches of 1, 4 and 8; 8, 16, 32 and 64 lanes a row of W) and the tiled kernel (70 rows), on gfx90c, gfx1030 and gfx1100: each output within 1e-5 of its terms' magnitudes of the float64 product of x and the type's decoded weights, the same bits under two wave orders; the described gather of its rows (int32 ids; ids outside the table rows of zeros) each value within 1e-6 of its row's largest magnitude of the decoded value; int8's and int16's rows under a float32 scale (rows of 256, and of 1,024 decoded 32 values at a time) too; the kernels' printed text reading back to their bytes; the types it does not read named, with why", GcnDescribedProducts),
    ];

    // The interpreter's targets of the described kernels: gfx9's, ISA 10.3's and ISA 11's families.
    private static readonly string[] DescribedTargets = ["gfx90c", "gfx1030", "gfx1100"];

    internal static void GcnDescribedProducts(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedProducts)))
        {
            return;
        }

        _ = device;
        var random = new Random(41);
        var read = new List<string>();
        var unread = new List<string>();
        int target = 0;
        // Every built-in type, and int8's and int16's rows under a float32 scale (rows of 256: a unit decoded at once; of 1,024:
        // a periodic plan, decoded 32 values at a time).
        IElementType[] types = [.. BuiltInTypes.All.Types, Idrak.Abstraction.Types.I8.Type.ForRow(256), Idrak.Abstraction.Types.I8.Type.ForRow(1024),
            Idrak.Abstraction.Types.I16.Type.ForRow(1024)];
        foreach (var type in types)
        {
            if (type.Native == NativeKind.Float32)
            {
                continue;
            }

            var plan = HipTypePlan.Of(type.Description);
            if (!plan.Readable)
            {
                unread.Add($"{type.Name} ({plan.Reason})");
                continue;
            }

            // Three patterns a row (and whole steps of the tile; a periodic plan's row its unit), 37 rows of W.
            int k = plan.Periodic ? plan.UnitValues : plan.PatternValues * 3;
            while (k % GcnKernels.DescribedDepth != 0 && !plan.Periodic)
            {
                k += plan.PatternValues;
            }

            const int N = 37;
            long bytes = type.ByteCount((long)N * k);
            var stored = new byte[(bytes + 3) / 4 * 4];
            if (type.Unwritable is null)
            {
                var values = new float[N * k];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = (float)(random.NextDouble() * 2 - 1);
                }

                type.Write(values, stored.AsSpan(0, (int)bytes));
            }
            else
            {
                random.NextBytes(stored.AsSpan(0, (int)bytes));
            }

            var weights = new double[(long)N * k];
            type.Read(stored.AsSpan(0, (int)bytes), weights);
            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            int[] lanes = [.. GcnKernels.DescribedLanes];
            // Every number of lanes a row, each with one of the launches' row counts in turn.
            (int M, int Rows)[] launches = [(1, 1), (3, 4), (8, 8)];
            double worst = 0;
            for (int l = 0; l < lanes.Length; l++)
            {
                var (m, rows) = launches[(l + target) % launches.Length];
                var source = GcnKernels.DescribedRowsKernel(plan, rows, lanes[l]);
                int perBlock = GcnKernels.DescribedRowsPerBlock(lanes[l]);
                worst = Math.Max(worst, DescribedCase(type.Name, plan, source, isa, stored, weights, random, m, N, k, ((N + perBlock - 1) / perBlock, (m + rows - 1) / rows)));
            }

            if (GcnKernels.DescribedTiles(plan))
            {
                const int M = 70;
                int tiles = GcnKernels.DescribedTile;
                worst = Math.Max(worst, DescribedCase(type.Name, plan, GcnKernels.DescribedTileKernel(plan), isa, stored, weights, random, M, N, k,
                    ((N + tiles - 1) / tiles, (M + tiles - 1) / tiles)));
            }

            DescribedGatherCase(type.Name, plan, isa, stored, weights, random, N, k);
            read.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name}{(plan.Periodic ? $" of {k}, periodic" : "")} ({isa}, up to {worst:E1})"));
        }

        Check(read.Count >= 10, $"HIP's plan reads only {read.Count} built-in types: {string.Join(", ", read)}; not: {string.Join("; ", unread)}");
        Console.WriteLine($"    read: {string.Join(", ", read)}");
        Console.WriteLine($"    not read: {(unread.Count == 0 ? "none" : string.Join("; ", unread))}");
    }

    // The described gather of 9 rows of the stored table (ids in it, one past its last and one below 0: rows of zeros, the
    // CPU's) on the interpreter, its ids int32 words: each value within 1e-6 of its row's largest magnitude of the type's
    // decoded value, the same bits under two wave orders.
    private static void DescribedGatherCase(string type, HipTypePlan plan, GcnIsaVersion isa, byte[] stored, double[] weights, Random random, int rows, int dim)
    {
        int[] ids = [.. Enumerable.Range(0, 7).Select(_ => random.Next(rows)), rows + 3, -2];
        var source = GcnKernels.DescribedGatherKernel(plan);
        var target = KernelTarget(isa);
        GcnKernelCode code;
        using (var asm = new GcnAssembler(target, isa))
        {
            code = asm.AssembleKernel(source.Text);
        }

        var image = GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), source.Name);
        int patterns = dim / plan.PatternValues, items = ids.Length * patterns;
        float[] Run(ulong seed)
        {
            var memory = new GcnMemory();
            float[] idWords = MemoryMarshal.Cast<int, float>(ids.AsSpan()).ToArray();
            ulong table = memory.Map<byte>("table", stored), indices = memory.Map<float>("indices", idWords), y = memory.Map<float>("y", new float[ids.Length * dim]);
            ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
            var arguments = new byte[GcnCodeObject.KernargBytes(code)];
            GcnKernels.PackArguments(code.Arguments, arguments, table, indices, y, tables, (uint)ids.Length, (uint)patterns, (uint)plan.RowBytes(dim),
                (uint)(rows - 1), (uint)items);
            GcnInterpreter.Run(image, memory, new GcnDispatch
            {
                Workgroups = ((items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads, 1, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1),
                Arguments = arguments, Seed = seed,
            });
            return memory.Read<float>(y, ids.Length * dim);
        }

        float[] first = Run(1), second = Run(7);
        string what = $"{type}: {source.Name} ({isa}), {ids.Length} rows of {dim}";
        Check(MemoryMarshal.AsBytes(first.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(second.AsSpan())), $"{what}: two wave orders, other bits");
        for (int i = 0; i < ids.Length; i++)
        {
            if (ids[i] < 0 || ids[i] >= rows)
            {
                Check(first.AsSpan(i * dim, dim).ToArray().All(v => BitConverter.SingleToUInt32Bits(v) == 0), $"{what}: row {i} (id {ids[i]}, outside the table) is not zeros");
                continue;
            }

            int row = ids[i];
            double most = 0;
            for (int j = 0; j < dim; j++)
            {
                double e = weights[(long)row * dim + j];
                most = double.IsFinite(e) ? Math.Max(most, Math.Abs(e)) : most;
            }

            for (int j = 0; j < dim; j++)
            {
                double expected = weights[(long)row * dim + j];
                float got = first[i * dim + j];
                if (!double.IsFinite(expected))
                {
                    Check(double.IsNaN(expected) ? float.IsNaN(got) : got == (float)expected, $"{what}: row {i} (id {ids[i]}) value {j} is {got:R}, the type's {expected:R}");
                    continue;
                }

                Check(Math.Abs(got - expected) <= 1e-6 * Math.Max(most, double.Epsilon), $"{what}: row {i} (id {ids[i]}) value {j} is {got:R}, the type's {expected:R}");
            }
        }
    }

    // One described kernel over x [m, k] and W [n, k] (as stored) on the interpreter under two wave orders: the same bits,
    // each output within 1e-5 of its terms' magnitudes of the float64 product of x and the decoded weights; the worst.
    private static double DescribedCase(string type, HipTypePlan plan, GcnKernelSource source, GcnIsaVersion isa, byte[] stored, double[] weights, Random random,
        int m, int n, int k, (int X, int Y) grid)
    {
        var xs = new float[m * k];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var target = KernelTarget(isa);
        GcnKernelCode code;
        using (var asm = new GcnAssembler(target, isa))
        {
            code = asm.AssembleKernel(source.Text);
            string printed = asm.PrintedText;
            byte[] again = AssembleGcn(target, isa, printed);
            Check(again.AsSpan().SequenceEqual(code.Code.Span), $"{source.Name} ({isa}): its printed text reads back to other bytes");
        }

        var image = GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), source.Name);
        int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
        float[] Run(ulong seed)
        {
            var memory = new GcnMemory();
            ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[m * n]);
            ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
            var arguments = new byte[GcnCodeObject.KernargBytes(code)];
            GcnKernels.PackArguments(code.Arguments, arguments, x, w, y, tables, (uint)m, (uint)n, (uint)k, (uint)units, (uint)rowBytes);
            GcnInterpreter.Run(image, memory, new GcnDispatch
            {
                Workgroups = (grid.X, grid.Y, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1), Arguments = arguments, Seed = seed,
            });
            return memory.Read<float>(y, m * n);
        }

        float[] first = Run(1), second = Run(7);
        string what = $"{type}: {source.Name} ({isa}), {m}x{n}x{k}";
        Check(MemoryMarshal.AsBytes(first.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(second.AsSpan())), $"{what}: the outputs differ between two wave orders");
        double worst = 0;
        for (int r = 0; r < m; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double sum = 0, magnitude = 0;
                for (int j = 0; j < k; j++)
                {
                    double term = xs[r * k + j] * weights[(long)c * k + j];
                    sum += term;
                    magnitude += Math.Abs(term);
                }

                if (!double.IsFinite(magnitude) || magnitude > 1e30)
                {
                    continue;
                }

                float got = first[r * n + c];
                double error = float.IsFinite(got) ? Math.Abs(got - sum) / Math.Max(magnitude, double.Epsilon) : double.PositiveInfinity;
                Check(error <= 1e-5, $"{what}: y[{r}, {c}] is {got:R}, the float64 product {sum:R} (off by {error:E2} of its terms' magnitudes {magnitude:E3})");
                worst = Math.Max(worst, error);
            }
        }

        return worst;
    }
}
