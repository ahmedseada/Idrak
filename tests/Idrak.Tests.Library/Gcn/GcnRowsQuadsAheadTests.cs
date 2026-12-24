// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's few-row forms reading a periodic plan 16 bytes at a time with their loads issued ahead (quads and ahead together,
// named _q_a and _q_p) on the GCN interpreter: int8's and int16's rows of 1,024 and 2,048 under a float32 scale, one row of
// x (a decoding step's), the plain kernel, the groups of 2 and 3 weights and the gate/up pair of SiLU and tanh · sigmoid,
// a block ahead and a round's at once, against the same form as needed: every output the same bits, under two wave orders
// (DescribedRun's), a type's forms on one of gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201 in turn and its plain kernel on
// all five; the counts on gfx90c a value of W for int8's rows of 2,048 (as needed, quads, ahead, both: the memory rounds a
// wave sits through in turn, GcnCounts.MemoryRounds, beside the waits that retired a load in flight, VectorWaits, which
// counts a wait on loads issued together with one already waited for too); the lanes offered.
internal abstract partial class Tests
{
    internal static void GcnDescribedQuadsAhead(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedQuadsAhead)))
        {
            return;
        }

        _ = device;
        var random = new Random(67);
        IElementType[] types = [Idrak.Abstraction.Types.I8.Type.ForRow(1024), Idrak.Abstraction.Types.I8.Type.ForRow(2048), Idrak.Abstraction.Types.I16.Type.ForRow(1024),
            Idrak.Abstraction.Types.I16.Type.ForRow(2048)];
        int[] widths = [37, 19, 5];
        int[] kinds = [GcnKernels.RowsAheadBlock, GcnKernels.RowsAheadRound];
        var done = new List<string>();
        int target = 0, laneTurn = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            Check(plan.Periodic && GcnKernels.DescribedQuadsOffered(plan) && kinds.All(a => GcnKernels.DescribedRowsAheadOffered(plan, 1, 1, a)),
                $"{type.Name}: not offered the fields 16 bytes at a time with each way of issuing its loads ahead");
            int k = plan.UnitValues, units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
            byte[][] weights = [DescribedWeights(type, widths[0], k, random).Stored, DescribedWeights(type, widths[1], k, random).Stored,
                DescribedWeights(type, widths[2], k, random).Stored, DescribedWeights(type, widths[0], k, random).Stored];
            int lanes = GcnKernels.DescribedLanes[laneTurn++ % GcnKernels.DescribedLanes.Length], perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
            var xs = new float[k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            string where = string.Create(CultureInfo.InvariantCulture, $"{type.Name} ({isa}, 1 row of x, {lanes} lanes)");
            float[][] Rows(bool quads, int ahead, GcnIsaVersion on) => DescribedRun(DescribedImage(GcnKernels.DescribedRowsKernel(plan, 1, lanes, quads: quads, ahead: ahead), on), plan,
                (memory, tables) =>
                {
                    int n = widths[0];
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[0]), y = memory.Map<float>("y", new float[n]);
                    return ([x, w, y, tables, 1UL, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [n], ((n + perBlock - 1) / perBlock, 1));
                });

            float[][] Many(bool quads, int ahead, int products)
            {
                int b1 = (widths[0] + perBlock - 1) / perBlock, b2 = b1 + (widths[1] + perBlock - 1) / perBlock;
                int blocks = products == 3 ? b2 + (widths[2] + perBlock - 1) / perBlock : b2;
                return DescribedRun(DescribedImage(GcnKernels.DescribedManyKernel(plan, 1, lanes, products, quads: quads, ahead: ahead), isa), plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs);
                    ulong[] w = [.. Enumerable.Range(0, 3).Select(j => memory.Map<byte>($"w{j}", weights[j]))];
                    ulong[] y = [.. Enumerable.Range(0, 3).Select(j => memory.Map<float>($"y{j}", new float[widths[j]]))];
                    return ([x, w[0], w[1], w[2], y[0], y[1], y[2], y[0], tables, 1UL, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)widths[0], (ulong)widths[1],
                        (ulong)widths[2], (ulong)b1, (ulong)b2], y, [.. widths], (blocks, 1));
                });
            }

            float[][] Gated(bool quads, int ahead, int activation)
            {
                int n = widths[0];
                return DescribedRun(DescribedImage(GcnKernels.DescribedGatedKernel(plan, 1, lanes, activation, quads: quads, ahead: ahead), isa), plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs), gate = memory.Map<byte>("gate", weights[0]), up = memory.Map<byte>("up", weights[3]);
                    ulong yg = memory.Map<float>("yg", new float[n]), yu = memory.Map<float>("yu", new float[n]), hidden = memory.Map<float>("hidden", new float[n]);
                    return ([x, gate, up, up, yg, yu, yu, hidden, tables, 1UL, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)n, (ulong)n, (ulong)n, 0, 0], [yg, yu, hidden],
                        [n, n, n], ((n + perBlock - 1) / perBlock, 1));
                });
            }

            static bool Same(float[][] a, float[][] b) =>
                a.Length == b.Length && a.Zip(b).All(p => MemoryMarshal.AsBytes(p.First.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(p.Second.AsSpan())));

            float[][] rows = Rows(false, 0, isa), many2 = Many(false, 0, 2), many3 = Many(false, 0, 3), silu = Gated(false, 0, 0), tanh = Gated(false, 0, 3);
            foreach (int ahead in kinds)
            {
                string how = ahead == GcnKernels.RowsAheadRound ? "a round's loads at once" : "a block ahead";
                Check(Same(Rows(true, ahead, isa), rows), $"{where}, quads and {how}: the few-row kernel's outputs are not the bits as needed");
                Check(Same(Many(true, ahead, 2), many2) && Same(Many(true, ahead, 3), many3), $"{where}, quads and {how}: a group's outputs are not the bits as needed");
                Check(Same(Gated(true, ahead, 0), silu) && Same(Gated(true, ahead, 3), tanh), $"{where}, quads and {how}: the gate/up pair's gate, up and act(gate) · up are not the bits as needed");
                foreach (string name in DescribedTargets)
                {
                    var on = GcnIsaVersion.Parse(name);
                    Check(Same(Rows(true, ahead, on), Rows(false, 0, on)), $"{type.Name} ({on}, {lanes} lanes), quads and {how}: the few-row kernel's outputs are not the bits as needed");
                }
            }

            done.Add(where);
        }

        Console.WriteLine($"    the same bits: {string.Join("; ", done)}");

        // The counts on gfx90c (int8's rows of 2,048 under a float32 scale, one row of x, 32 lanes a row: a decoding step's),
        // a value of W in a lane, for the plain kernel and the gate/up pair: as needed, quads, ahead (each kind), both.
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
        (double RoundTrips, string Text) Line(GcnKernelSource source, bool pair)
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
            return (run.Counts.MemoryRounds / values, string.Create(CultureInfo.InvariantCulture,
                $"{run.Counts.MemoryRounds / values:F4} memory rounds, {run.Counts.VectorWaits / values:F4} waits retiring a load, {run.Counts.VectorMemory / values:F4} vector memory, {run.Instructions / values:F3} instructions, {run.Counts.Waits / values:F3} waits a value; {vgprs} VGPRs ({Math.Min(10, 256 / ((vgprs + 3) / 4 * 4))} waves a SIMD)"));
        }

        Console.WriteLine($"    gfx90c, int8 rows of 2,048, 1 row of x, {CountLanes} lanes a row, a value of W in a lane:");
        foreach (bool pair in (bool[])[false, true])
        {
            GcnKernelSource Of(bool quads, int ahead) => pair ? GcnKernels.DescribedGatedKernel(counted, 1, CountLanes, 0, quads: quads, ahead: ahead)
                : GcnKernels.DescribedRowsKernel(counted, 1, CountLanes, quads: quads, ahead: ahead);
            var trips = new Dictionary<(bool Quads, int Ahead), double>();
            foreach (var (quads, ahead) in ((bool, int)[])[(false, 0), (true, 0), (false, GcnKernels.RowsAheadBlock), (false, GcnKernels.RowsAheadRound), (true, GcnKernels.RowsAheadBlock),
                (true, GcnKernels.RowsAheadRound)])
            {
                var source = Of(quads, ahead);
                var (roundTrips, text) = Line(source, pair);
                trips[(quads, ahead)] = roundTrips;
                Console.WriteLine($"      {source.Name}: {text}");
            }

            foreach (int ahead in kinds)
            {
                Check(trips[(true, ahead)] < trips[(true, 0)] && trips[(true, ahead)] <= trips[(false, ahead)] + 1e-6,
                    $"{(pair ? "the gate/up pair" : "the few-row kernel")}, quads and {(ahead == GcnKernels.RowsAheadRound ? "a round's loads at once" : "a block ahead")}: {trips[(true, ahead)]:F4} memory rounds a value, not under quads' {trips[(true, 0)]:F4} and at most the loads ahead's {trips[(false, ahead)]:F4}");
            }
        }
    }

    internal static void HipQuadsAheadOffered(Device device)
    {
        if (!FirstRun(nameof(HipQuadsAheadOffered)))
        {
            return;
        }

        _ = device;
        string? setting = Environment.GetEnvironmentVariable(HipBackend.HideVariable);
        Check(HipBackend.RowsQuadsAheadHidden == HipBackend.HideNames(setting, "rows.quads.ahead"), $"rows.quads.ahead follows IDRAK_HIP_HIDE ('{setting}')");
        Check(HipBackend.HideNames("rows.quads.ahead", "rows.quads.ahead") && !HipBackend.HideNames("rows.quads", "rows.quads.ahead"), "IDRAK_HIP_HIDE names rows.quads.ahead");
        var int8 = HipTypePlan.Of(Idrak.Abstraction.Types.I8.Type.ForRow(2048).Description);
        var q8 = HipTypePlan.Of(BuiltInTypes.All.Types.Single(t => t.Name == "q8_0").Description);
        int units = 2048 / int8.PatternValues, lanes = GcnKernels.DescribedLanes.Length;
        var saved = (HipBackend.RowsQuadsAheadHidden, HipBackend.RowsQuadsHidden, HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden);
        try
        {
            // Each setting: the names hidden (rows.quads.ahead, rows.quads, rows.preload, rows.ahead) and the kinds expected.
            (string Hidden, bool Both, bool Quads, bool Preload, bool Ahead)[] settings =
            [
                ("nothing", false, false, false, false), ("rows.quads.ahead", true, false, false, false), ("rows.quads", false, true, false, false),
                ("rows.preload", false, false, true, false), ("rows.ahead", false, false, false, true),
            ];
            foreach (var (hidden, both, quads, preload, ahead) in settings)
            {
                (HipBackend.RowsQuadsAheadHidden, HipBackend.RowsQuadsHidden, HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden) = (both, quads, preload, ahead);
                int round = both || quads || preload ? 0 : lanes, block = both || quads || ahead ? 0 : lanes;
                var at1 = HipBackend.QuadStagedLanesForTests(int8, 1, units);
                Check(at1 == (round, block, round, block),
                    $"int8 rows of 2,048 at 1 row, {hidden} hidden: {at1.Round} and {at1.Block} of the product's lanes, {at1.GroupRound} and {at1.GroupBlock} of a group's, the round's and a block ahead (expected {round}, {block})");
                var at3 = HipBackend.QuadStagedLanesForTests(int8, 3, units);
                Check(at3 == (0, 0, 0, 0), $"int8 rows of 2,048 at 3 rows, {hidden} hidden: {at3} (none past one row of x)");
                var notPeriodic = HipBackend.QuadStagedLanesForTests(q8, 1, 8);
                Check(notPeriodic == (0, 0, 0, 0), $"q8_0 at 1 row: {notPeriodic} (not a periodic plan)");
            }
        }
        finally
        {
            (HipBackend.RowsQuadsAheadHidden, HipBackend.RowsQuadsHidden, HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden) = saved;
        }
    }
}
