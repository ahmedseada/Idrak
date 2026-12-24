// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's few-row forms reading a periodic plan 16 bytes at a time (GcnKernels.RowsQuads.cs: `quads`, named _q) on the GCN
// interpreter: int8's and int16's rows of 1,024 and 2,048 under a float32 scale, every RowsProduct form (the plain kernel,
// the groups of 2 and 3 weights, the gate/up pair of SiLU and tanh · sigmoid, the residual and norm pass over a float32
// and a bfloat16 gain, the experts' product and pair) at 1 row of x and at 3 rows in a launch of 4, against the same form
// as needed: every output the same bits, under two wave orders (DescribedRun's), a type's forms on one of gfx90c, gfx1030,
// gfx1100, gfx1151 and gfx1201 in turn and its plain kernel on all five; the plans it is offered for; the counts on gfx90c
// a value of W, as needed and with quads (instructions, vector memory, the round trips a wave waited on, waits) and VGPRs.
internal abstract partial class Tests
{
    internal static void GcnDescribedQuads(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedQuads)))
        {
            return;
        }

        _ = device;
        var random = new Random(61);
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Name is "q4_k" or "q8_0" or "bfloat16" or "int8").Append(Idrak.Abstraction.Types.I8.Type.ForRow(256)))
        {
            var plan = HipTypePlan.Of(type.Description);
            Check(!GcnKernels.DescribedQuadsOffered(plan), $"{type.Name}: offered the fields 16 bytes at a time, not a periodic plan");
        }

        IElementType[] types = [Idrak.Abstraction.Types.I8.Type.ForRow(1024), Idrak.Abstraction.Types.I8.Type.ForRow(2048), Idrak.Abstraction.Types.I16.Type.ForRow(1024),
            Idrak.Abstraction.Types.I16.Type.ForRow(2048)];
        int[] widths = [37, 19, 5];
        var done = new List<string>();
        int target = 0, laneTurn = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            var (first, runs) = GcnKernels.FieldRunsForTests(plan);
            Check(plan.Periodic && GcnKernels.DescribedQuadsOffered(plan), $"{type.Name}: not offered the fields 16 bytes at a time ({plan.Reason ?? (plan.Periodic ? "periodic" : "not periodic")})");
            int k = plan.UnitValues, units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
            byte[][] weights = [DescribedWeights(type, widths[0], k, random).Stored, DescribedWeights(type, widths[1], k, random).Stored,
                DescribedWeights(type, widths[2], k, random).Stored, DescribedWeights(type, widths[0], k, random).Stored];
            foreach (var (rows, m) in new[] { (1, 1), (4, 3) })
            {
                int lanes = GcnKernels.DescribedLanes[laneTurn++ % GcnKernels.DescribedLanes.Length], perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
                var xs = new float[m * k];
                for (int i = 0; i < xs.Length; i++)
                {
                    xs[i] = (float)(random.NextDouble() * 2 - 1);
                }

                var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
                string where = string.Create(CultureInfo.InvariantCulture, $"{type.Name} ({isa}, {m} rows of x in launches of {rows}, {lanes} lanes)");
                float[][] Rows(bool quads, GcnIsaVersion on) => DescribedRun(DescribedImage(GcnKernels.DescribedRowsKernel(plan, rows, lanes, quads: quads), on), plan, (memory, tables) =>
                {
                    int n = widths[0];
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[0]), y = memory.Map<float>("y", new float[m * n]);
                    return ([x, w, y, tables, (ulong)m, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [m * n], ((n + perBlock - 1) / perBlock, (m + rows - 1) / rows));
                });

                float[][] Many(bool quads, int products)
                {
                    int b1 = (widths[0] + perBlock - 1) / perBlock, b2 = b1 + (widths[1] + perBlock - 1) / perBlock;
                    int blocks = products == 3 ? b2 + (widths[2] + perBlock - 1) / perBlock : b2;
                    return DescribedRun(DescribedImage(GcnKernels.DescribedManyKernel(plan, rows, lanes, products, quads: quads), isa), plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs);
                        ulong[] w = [.. Enumerable.Range(0, 3).Select(j => memory.Map<byte>($"w{j}", weights[j]))];
                        ulong[] y = [.. Enumerable.Range(0, 3).Select(j => memory.Map<float>($"y{j}", new float[m * widths[j]]))];
                        return ([x, w[0], w[1], w[2], y[0], y[1], y[2], y[0], tables, (ulong)m, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)widths[0], (ulong)widths[1],
                            (ulong)widths[2], (ulong)b1, (ulong)b2], y, [.. widths.Select(n => m * n)], (blocks, (m + rows - 1) / rows));
                    });
                }

                float[][] Gated(bool quads, int activation)
                {
                    int n = widths[0];
                    return DescribedRun(DescribedImage(GcnKernels.DescribedGatedKernel(plan, rows, lanes, activation, quads: quads), isa), plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), gate = memory.Map<byte>("gate", weights[0]), up = memory.Map<byte>("up", weights[3]);
                        ulong yg = memory.Map<float>("yg", new float[m * n]), yu = memory.Map<float>("yu", new float[m * n]), hidden = memory.Map<float>("hidden", new float[m * n]);
                        return ([x, gate, up, up, yg, yu, yu, hidden, tables, (ulong)m, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)n, (ulong)n, (ulong)n, 0, 0], [yg, yu, hidden],
                            [m * n, m * n, m * n], ((n + perBlock - 1) / perBlock, (m + rows - 1) / rows));
                    });
                }

                // The residual and norm pass over a float32 gain and over a bfloat16 gain (read in registers).
                int normN = widths[0], normBlocks = (normN + perBlock - 1) / perBlock;
                var residual = new float[m * normN];
                var gain = new float[normN];
                for (int i = 0; i < residual.Length; i++)
                {
                    residual[i] = (float)(random.NextDouble() * 4 - 2);
                }

                for (int i = 0; i < gain.Length; i++)
                {
                    gain[i] = (float)(random.NextDouble() + 0.25);
                }

                var gainType = BuiltInTypes.All.Types.Single(t => t.Name == "bfloat16");
                var gainPlan = HipTypePlan.Of(gainType.Description);
                var gainRead = GcnKernels.ElementRead.Of(gainPlan);
                var storedGain = new byte[(gainType.ByteCount(normN) + 3) / 4 * 4];
                gainType.Write(gain, storedGain.AsSpan(0, (int)gainType.ByteCount(normN)));
                float[][] AddNorm(bool quads, bool typed) => DescribedRun(DescribedImage(typed
                    ? GcnKernels.DescribedAddNormKernel(plan, rows, lanes, gainRead, gainPlan.KeyNumber, quads: quads)
                    : GcnKernels.DescribedAddNormKernel(plan, rows, lanes, quads: quads), isa), plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[0]), y = memory.Map<float>("y", new float[m * normN]);
                    ulong r = memory.Map<float>("residual", residual), sum = memory.Map<float>("sum", new float[m * normN]);
                    ulong g = typed ? memory.Map<byte>("gain", storedGain) : memory.Map<float>("gain", gain);
                    ulong normalized = memory.Map<float>("normalized", new float[m * normN]), counters = memory.Map<uint>("counters", [0u]);
                    ulong gainTables = typed ? memory.Map<float>("gaintables", gainPlan.Tables.Length == 0 ? [0f] : gainPlan.Tables) : 0;
                    return ([x, w, y, tables, r, sum, g, normalized, counters, gainTables, (ulong)m, (ulong)normN, (ulong)k, (ulong)units, (ulong)rowBytes,
                        BitConverter.SingleToUInt32Bits(1e-6f), BitConverter.SingleToUInt32Bits(0.5f), 0, (ulong)normBlocks], [y, sum, normalized], [m * normN, m * normN, m * normN],
                        (normBlocks, 1));
                });

                static bool Same(float[][] a, float[][] b) =>
                    a.Length == b.Length && a.Zip(b).All(p => MemoryMarshal.AsBytes(p.First.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(p.Second.AsSpan())));

                Check(Same(Rows(true, isa), Rows(false, isa)), $"{where}: the few-row kernel's outputs are not the bits as needed");
                Check(Same(Many(true, 2), Many(false, 2)), $"{where}: the group of 2's outputs are not the bits as needed");
                Check(Same(Many(true, 3), Many(false, 3)), $"{where}: the group of 3's outputs are not the bits as needed");
                Check(Same(Gated(true, 0), Gated(false, 0)) && Same(Gated(true, 3), Gated(false, 3)), $"{where}: the gate/up pair's gate, up and act(gate) · up are not the bits as needed");
                Check(Same(AddNorm(true, false), AddNorm(false, false)), $"{where}: the residual and norm pass's y, sum and normalized are not the bits as needed");
                Check(Same(AddNorm(true, true), AddNorm(false, true)), $"{where}: the residual and norm pass over a bfloat16 gain is not the bits as needed");
                if (rows == 1)
                {
                    foreach (string name in DescribedTargets)
                    {
                        var on = GcnIsaVersion.Parse(name);
                        Check(Same(Rows(true, on), Rows(false, on)), $"{type.Name} ({on}, {lanes} lanes): the few-row kernel's outputs are not the bits as needed");
                    }
                }

                done.Add(where);
            }

            // The experts' product and gate/up pair (3 experts of 5, 0 and 3 rows, launches of 8 rows).
            {
                int[] counts = [5, 0, 3], starts = [0, 5, 5, 8];
                const int Rows = 8, N = 37, Total = 8;
                int lanes = GcnKernels.DescribedLanes[laneTurn++ % GcnKernels.DescribedLanes.Length], perBlock = GcnKernels.DescribedRowsPerBlock(lanes), blocks = (N + perBlock - 1) / perBlock;
                var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
                var xs = new float[Total * k];
                for (int i = 0; i < xs.Length; i++)
                {
                    xs[i] = (float)(random.NextDouble() * 2 - 1);
                }

                byte[][] gates = [.. Enumerable.Range(0, 3).Select(_ => DescribedWeights(type, N, k, random).Stored)];
                byte[][] ups = [.. Enumerable.Range(0, 3).Select(_ => DescribedWeights(type, N, k, random).Stored)];
                float[][] Experts(bool quads, int activation) => DescribedRun(DescribedImage(GcnKernels.DescribedExpertsKernel(plan, Rows, lanes, activation, quads: quads), isa), plan,
                    (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), offsets = memory.Map<int>("offsets", starts), y = memory.Map<float>("y", new float[Total * N]);
                        var values = new List<ulong> { x, offsets, y, tables, 0, 3, (ulong)k, N, (ulong)units, (ulong)rowBytes };
                        ulong[] g = [.. gates.Select((b, e) => memory.Map<byte>($"gate{e}", b))], u = [.. ups.Select((b, e) => memory.Map<byte>($"up{e}", b))];
                        for (int j = 0; j < GcnKernels.ExpertsPerLaunch; j++)
                        {
                            values.Add(g[Math.Min(j, 2)]);
                            if (activation >= 0)
                            {
                                values.Add(u[Math.Min(j, 2)]);
                            }
                        }

                        return ([.. values], [y], [Total * N], (blocks, (5 + Rows - 1) / Rows));
                    }, depth: 3);

                string where = string.Create(CultureInfo.InvariantCulture, $"{type.Name} ({isa}, the experts' kernels, {lanes} lanes)");
                Check(Experts(true, -1).Zip(Experts(false, -1)).All(p => MemoryMarshal.AsBytes(p.First.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(p.Second.AsSpan()))),
                    $"{where}: the experts' product is not the bits as needed");
                Check(Experts(true, 0).Zip(Experts(false, 0)).All(p => MemoryMarshal.AsBytes(p.First.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(p.Second.AsSpan()))),
                    $"{where}: the experts' gate/up pair is not the bits as needed");
                done.Add(where);
            }

            done.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name}: fields from word {first} in {runs} runs of four"));
        }

        Console.WriteLine($"    the same bits: {string.Join("; ", done)}");

        // The counts on gfx90c (int8's rows of 2,048 under a float32 scale, one row of x, 32 lanes a row: a decoding step's
        // gate/up pair's launch), a value of W, as needed and with quads, and each kernel's VGPRs.
        var counted = HipTypePlan.Of(Idrak.Abstraction.Types.I8.Type.ForRow(2048).Description);
        const int CountK = 2048, CountN = 64, CountLanes = 32;
        int countUnits = CountK / counted.PatternValues, countRowBytes = (int)counted.RowBytes(CountK), countBlocks = CountN / GcnKernels.DescribedRowsPerBlock(CountLanes);
        var countType = Idrak.Abstraction.Types.I8.Type.ForRow(2048);
        byte[] gateW = DescribedWeights(countType, CountN, CountK, random).Stored, upW = DescribedWeights(countType, CountN, CountK, random).Stored;
        var countX = new float[CountK];
        for (int i = 0; i < countX.Length; i++)
        {
            countX[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var gfx90c = GcnIsaVersion.Parse("gfx90c");
        string Line(GcnKernelSource source, bool pair)
        {
            var kernel = DescribedImage(source, gfx90c);
            var memory = new GcnMemory();
            ulong tables = memory.Map<float>("tables", counted.Tables.Length == 0 ? [0f] : counted.Tables);
            ulong x = memory.Map<float>("x", countX), gate = memory.Map<byte>("gate", gateW), up = memory.Map<byte>("up", upW);
            ulong y0 = memory.Map<float>("y0", new float[CountN]), y1 = memory.Map<float>("y1", new float[CountN]), hidden = memory.Map<float>("hidden", new float[CountN]);
            var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
            if (pair)
            {
                GcnKernels.PackArguments(kernel.Code.Arguments, arguments, x, gate, up, up, y0, y1, y1, hidden, tables, 1UL, (ulong)CountK, (ulong)countUnits, (ulong)countRowBytes,
                    (ulong)CountN, (ulong)CountN, (ulong)CountN, 0UL, 0UL);
            }
            else
            {
                GcnKernels.PackArguments(kernel.Code.Arguments, arguments, x, gate, y0, tables, 1UL, (ulong)CountN, (ulong)CountK, (ulong)countUnits, (ulong)countRowBytes);
            }

            var run = GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch { Workgroups = (countBlocks, 1, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1), Arguments = arguments });
            double values = (pair ? 2.0 : 1.0) * CountN * CountK / 64;          // a wave's lane-values: the counts are a wave's
            int vgprs = kernel.Code.Vgprs;
            return string.Create(CultureInfo.InvariantCulture,
                $"{run.Instructions / values:F3} instructions, {run.Counts.VectorMemory / values:F3} vector memory, {run.Counts.VectorWaits / values:F3} round trips, {run.Counts.Waits / values:F3} waits a value; {vgprs} VGPRs ({Math.Min(10, 256 / ((vgprs + 3) / 4 * 4))} waves a SIMD)");
        }

        Console.WriteLine($"    gfx90c, int8 rows of 2,048, 1 row of x, {CountLanes} lanes a row, a value of W in a lane:");
        foreach (bool pair in (bool[])[false, true])
        {
            foreach (bool quads in (bool[])[false, true])
            {
                var source = pair ? GcnKernels.DescribedGatedKernel(counted, 1, CountLanes, 0, quads: quads) : GcnKernels.DescribedRowsKernel(counted, 1, CountLanes, quads: quads);
                Console.WriteLine($"      {source.Name}: {Line(source, pair)}");
            }
        }
    }

    internal static void HipQuadsOffered(Device device)
    {
        if (!FirstRun(nameof(HipQuadsOffered)))
        {
            return;
        }

        _ = device;
        string? setting = Environment.GetEnvironmentVariable(HipBackend.HideVariable);
        bool hidden = HipBackend.RowsQuadsHidden;
        Check(hidden == HipBackend.HideNames(setting, "rows.quads"), $"rows.quads follows IDRAK_HIP_HIDE ('{setting}'): {hidden}");
        Check(HipBackend.HideNames("rows.quads", "rows.quads") && !HipBackend.HideNames("tile.piped", "rows.quads"), "IDRAK_HIP_HIDE names rows.quads");
        Console.WriteLine($"    IDRAK_HIP_HIDE '{setting}': the few-row forms reading 16 bytes at a time {(hidden ? "hidden" : "offered")}");
        var int8 = HipTypePlan.Of(Idrak.Abstraction.Types.I8.Type.ForRow(2048).Description);
        var q4k = HipTypePlan.Of(BuiltInTypes.All.Types.Single(t => t.Name == "q4_k").Description);
        int lanes = GcnKernels.DescribedLanes.Length;
        try
        {
            foreach (bool hide in (bool[])[false, true])
            {
                HipBackend.RowsQuadsHidden = hide;
                foreach (int m in (int[])[1, 3, 8])
                {
                    var (plain, group) = HipBackend.QuadLanesForTests(int8, m, 2048 / int8.PatternValues);
                    Check(plain == (hide ? 0 : lanes) && group == (hide ? 0 : lanes),
                        $"int8 rows of 2,048 at {m} rows, rows.quads {(hide ? "hidden" : "not hidden")}: {plain} of the product's lanes and {group} of a group's candidates read 16 bytes at a time");
                }

                var (q4Plain, q4Group) = HipBackend.QuadLanesForTests(q4k, 1, 8);
                Check(q4Plain == 0 && q4Group == 0, $"q4_k: {q4Plain} lanes and {q4Group} group candidates read 16 bytes at a time (not a periodic plan)");
            }
        }
        finally
        {
            HipBackend.RowsQuadsHidden = hidden;
        }
    }
}
