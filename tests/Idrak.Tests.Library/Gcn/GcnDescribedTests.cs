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
        ("gcn kernels: described: the few-row forms with their loads issued ahead, one row of x (a decoding step's): the plain kernel, the groups of 2 and 3 weights and the gate/up pair (SiLU and tanh · sigmoid), each with its W words and x a block ahead and with a round's at once (where its blocks of four values are at most 8), at 16 and 64 lanes a row, a lane a pattern and every split the type allows, for q4_k, q8_0, q4_0, q6_k, iq2_xs, bfloat16 and int8's rows of 1,024 under a float32 scale: every output the bits of the same form without, the same bits under two wave orders, on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201; gfx90c's VGPRs and waves a SIMD of each form printed", GcnDescribedAhead),
        ("gcn kernels: described: the few-row forms reading a periodic plan 16 bytes at a time (rows.quads: its fields in runs of four words, the row's factors once a weight before its rounds) for int8's and int16's rows of 1,024 and 2,048 under a float32 scale, every form (the plain kernel, the groups of 2 and 3 weights, the gate/up pair of SiLU and tanh · sigmoid, the residual and norm pass over a float32 and a bfloat16 gain, the experts' product and pair) at 1 row of x and 3 rows in a launch of 4: the bits of the same form as needed under two wave orders, a type's forms on one of gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201 in turn and its plain kernel on all five; no other plan offered it; gfx90c's counts a value (instructions, vector memory, round trips, waits) and VGPRs, as needed and with quads, printed", GcnDescribedQuads),
        ("gcn kernels: described: the pipelined tiled kernels (described_tile_p: x loaded 16 bytes at a time by all 256 work-items before any LDS write, W decoded by the four waves with each value set's loads issued first, a pattern not on whole words its physical words, the next step fetched into registers while the step's products run; described_tile_p2 the same with the LDS read two k a batch, within 64 VGPRs) for every built-in type the tiled kernel reads (70 rows, three steps or more): within 1e-5 of its terms' magnitudes of the float64 product and the same bits under two wave orders (the types in turn on gfx90c, gfx1030, gfx1100 and gfx1201), described_tile's outputs bit for bit on each of the four, and in their text no W load past a decode in a wave's fetch for every type whose numbers read no table", GcnDescribedTilePiped),
        ("gcn kernels: described: the fused gate/up tiles (described_tile_g, 64 output columns of each weight a block, and described_tile_gn, 32: x read once for both weights, act(gate) · up in the epilogue, neither product written) give the composition's hidden bit for bit (described_tile of the gate and of the up, then gated_*_f32), the same bits under two wave orders, for every built-in type the tile reads, each activation and gfx90c, gfx906, gfx1030, gfx1100 and gfx1201 in turn; no W load past a decode in a wave's fetch", GcnDescribedTileGated),
        ("gcn kernels: described: the few-row forms reading a periodic plan 16 bytes at a time with their loads issued ahead (rows.quads.ahead: a block ahead and a round's at once, one row of x) for int8's and int16's rows of 1,024 and 2,048: the plain kernel, the groups of 2 and 3 weights and the gate/up pair (SiLU, tanh · sigmoid) the same bits as needed under two wave orders, the forms on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201 in turn and the plain kernel on all five; the counts on gfx90c for int8's rows of 2,048 (as needed, quads, ahead, both: round trips, vector memory, instructions and waits a value, VGPRs and waves), both forms' memory rounds (GcnCounts.MemoryRounds) under quads' and at most the loads ahead's alone", GcnDescribedQuadsAhead),
        ("gcn kernels: described: the wide tiled kernels (described_tile_pw: 8 x 8 outputs a work-item over blocks of 128 rows of x by 128 of W; described_tile_pw4: 8 x 4 over 128 by 64; described_tile_p's pipelined fetch for two rows of x a lane, W decoded 8 values a wave of a row (pw4) or 16 (pw), the LDS read a k ahead of its products; and their late forms described_tile_pwl and described_tile_pwl4, W's loads issued before the step's products and decoded after them, for every type whose patterns are whole words) for every built-in type the pipelined tiles read (70 rows by 37, three steps or more; q4_k 140 rows by 150, blocks and tails both ways, on all five targets): within 1e-5 of its terms' magnitudes of the float64 product, the same bits under two wave orders and described_tile's outputs bit for bit on two of gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201 a type in turn; their counts on gfx90c beside described_tile_p's and described_tile_p2's (FMAs' share of the instructions, LDS instructions a product); every type's forms assembled on all five, their most VGPRs and bytes of code printed", GcnDescribedTileWide),
        ("gcn kernels: described: counts: the tiles over q8_0's and q4_k's rows of 2048 and 6144 values (described_tile_p, its two-read form, described_tile_pw, described_tile_pw4 and their late forms described_tile_pwl and described_tile_pwl4; one block of each on gfx90c): each plan's pattern (its values and bytes, whether whole 16-byte runs) and a wave's instructions, vector memory instructions (W's), LDS and waits a step of 32 values, printed", GcnTileWideCounts),
        ("gcn kernels: digits: which built-in types the digits lane's plan reads (HipTypePlan.DigitsReason: integer codes within int8 with the code offset, factors of one number over chunks of 16 or 32, patterns of whole blocks of 32, one or two x digits by the type's gate: q4_0, q8_0, q4_k and q6_k among them), the others named with why", GcnDigitsPlans),
        ("gcn kernels: digits: x_digits rounds x to int8 digits a block of 32 (1 and 2 digits; chunk sums of 16, of 32 and none) as XForm.Int8Blocks takes it, bit for bit against the rounding computed here: each block's scale its largest magnitude / 127 (0 for a block of zeros, NaN for one holding a NaN), the digits ties to even within ±127, the chunk sums joined d1 + d2 / 254, on gfx906, gfx1030, gfx1100 and gfx1201", GcnXDigits),
        ("gcn kernels: digits: the digits lane (x rounded by x_digits, each chunk's codes as int8s against its digits by v_dot4_i32_i8, scaled once a chunk, the minimums by x's chunk sums) for q4_0, q4_1, q5_0, q8_0 and the K-quants it reads, 1, 3 and 8 rows of x in launches of 1, 4 and 8 with 8, 64 and 16 lanes a row (every row class and lanes assembling for q4_k and q8_0 on each family): each output within 1e-5 of its terms' magnitudes of the float64 product of the rounded x and the decoded weights, the same bits under two wave orders, on gfx906, gfx1030, gfx1100 and gfx1201; its kernel refused on gfx90c and gfx1010, which have no dot products", GcnDigitsProducts),
        ("gcn kernels: described: every built-in type HIP's plan reads, by the few-row kernels (1, 3 and 8 rows of x in launches of 1, 4 and 8; 8, 16, 32 and 64 lanes a row of W) and the tiled kernel (70 rows), on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201: each output within 1e-5 of its terms' magnitudes of the float64 product of x and the type's decoded weights, the same bits under two wave orders; the described gather of its rows (int32 ids; ids outside the table rows of zeros) each value within 1e-6 of its row's largest magnitude of the decoded value; int8's and int16's rows under a float32 scale (rows of 256, and of 1,024 decoded 32 values at a time) too; the kernels' printed text reading back to their bytes; the types it does not read named, with why", GcnDescribedProducts),
        ("gcn kernels: described: the grouped few-row kernels (2 and 3 weights of one type over one x, the blocks partitioned among them) give each output the few-row kernel's bits at the same rows and lanes, and the gate/up pair's kernel its gate's and up's, its act(gate) · up HIP's GatedActivation of them bit for bit (SiLU, tanh GELU, ReLU and tanh · sigmoid), the residual and norm pass y, sum and normalized as the few-row kernel then add_rms_norm_affine_f32 give them, bit for bit (its last block normalizing, after a completion counter), and over a gain kept as bfloat16 and as float8_e4m3 the bits over the gain's float32 values; each with a lane a pattern and, where the type allows it at the lanes, with a pattern shared among 4, 8 or 16 of them (one in turn) against the few-row kernel of that split; for q4_k, q8_0, iq2_xs, tq1_0, mxfp4, bfloat16 and int8's rows of 1,024 under a float32 scale, on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201; q4_k's and q8_0's few-row kernel over x holding an infinity and a NaN where the lanes past a row's patterns read: the float64 product's NaNs and infinities, its finite outputs within 1e-5 of their terms' magnitudes", GcnDescribedGroups),
        ("gcn kernels: described: a mixture's experts kept as stored (3 experts of 5, 0 and 3 rows, the launch's experts in grid z and their groups of rows in grid y, each expert's weights from the arguments' table, its rows from int32 offsets): each expert's rows of the product the few-row kernel's over just those rows, and of the gate/up pair (SiLU, tanh GELU, ReLU, tanh · sigmoid) HIP's GatedActivation of those, bit for bit, with a lane a pattern and, where the type allows it at the lanes, a pattern shared among 4, 8 or 16 of them (one in turn) against the few-row kernel of that split, for q4_k, q8_0, iq2_xs and bfloat16 on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201", GcnDescribedExperts),
        ("gcn kernels: described: the input's gradient through a stored weight (dx += dy · W, W as stored: a lane a chunk of a pattern of W's columns, W's rows in order, one fused multiply-add a term; 3 rows of dy in a launch of 4, 11 in launches of 8) within 1e-5 of the float64 sum's terms' magnitudes (dx's start among them), the same bits under two wave orders, for q4_k, q8_0, iq2_xs, tq1_0, the types read a value at a time (bfloat16, float16, float8 e4m3 and e5m2) and int8's rows of 1,024 under a float32 scale, on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201", GcnDescribedGradient),
        ("gcn kernels: described: rows of whole units but not whole patterns (q8_0's 34-byte units an odd number of them, mxfp4's 17-byte ones not a multiple of 4, every built-in type whose pattern is doubled to whole words: a pattern and a half, and a pattern and a quarter; the one-value types' rows of 8, 16 and 24 values, whole words below their pattern of 32, and of 40, five patterns of 8, the rows a frozen layer's gradient on HIP reads) are read by the type's plan of fewer units a pattern (the one-value types' of 8 and 16 units; a row not of whole words by none), made once, whose patterns need not start on whole words: by the few-row kernels (3 rows in launches of 4 with 8 lanes a row, 8 in launches of 8 with 64), the tiled kernel (70 rows, where a row is whole steps of 32 values), the gather and the gradient, each within the bounds of the tests above, on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201", GcnDescribedOddUnits),
        ("gcn kernels: described: the few-row kernels whose row's lanes share each pattern among 4, 8 or 16 of them (lane t of a pattern its runs of four values, its code fields that many steps further on: whole words as they are, else joined at the lane's bit; the factors at lane 0's places), for every built-in type whose patterns lie so (q4_k's, q8_0's, q5_0's and q5_1's, and the sub-word types' int4, uint2, int2 and float4_e2m1 among them; rows of five patterns, 1, 3 and 8 rows of x in launches of 1, 4 and 8, the fewest lanes a row that hold the split and 64): each output within 1e-5 of its terms' magnitudes of the float64 product, the same bits under two wave orders; q4_k's and q8_0's over x holding an infinity and a NaN where the lanes past a row's patterns read (16 lanes a row, 4 a pattern): the float64 product's NaNs and infinities, its finite outputs within 1e-5; on gfx90c, gfx1030, gfx1100, gfx1151 and gfx1201; the types that do not split named", GcnDescribedSplit),
    ];

    // The interpreter's targets of the described kernels: gfx9's, ISA 10.3's, ISA 11's and ISA 12's families, ISA 11.5 among gfx11's.
    private static readonly string[] DescribedTargets = ["gfx90c", "gfx1030", "gfx1100", "gfx1151", "gfx1201"];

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

    internal static void GcnDescribedSplit(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedSplit)))
        {
            return;
        }

        _ = device;
        var random = new Random(47);
        var shared = new List<string>();
        var single = new List<string>();
        int target = 0;
        int[] lanes = [.. GcnKernels.DescribedLanes];
        (int M, int Rows)[] launches = [(1, 1), (3, 4), (8, 8)];
        foreach (var type in BuiltInTypes.All.Types)
        {
            var plan = HipTypePlan.Of(type.Description);
            if (type.Native == NativeKind.Float32 || !plan.Readable)
            {
                continue;
            }

            int[] splits = [.. GcnKernels.DescribedSplits.ToArray().Where(split => plan.SplitSteps(split) is not null)];
            if (splits.Length == 0)
            {
                single.Add(type.Name);
                continue;
            }

            // Five patterns a row: rounds past the first, and a last one with lanes past the row's patterns.
            const int N = 37;
            int k = plan.PatternValues * 5;
            var (stored, weights) = DescribedWeights(type, N, k, random);
            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            double worst = 0;
            int launch = target;
            foreach (int split in splits)
            {
                // The fewest lanes a row that hold the split, and 64.
                int fewest = lanes.First(l => l >= split);
                int[] counts = fewest == 64 ? [64] : [fewest, 64];
                foreach (int l in counts)
                {
                    Check(GcnKernels.DescribedSplitOffered(plan, l, split), $"{type.Name}: {l} lanes a row not offered a pattern among {split} of them");
                    var (m, rows) = launches[launch++ % launches.Length];
                    int perBlock = GcnKernels.DescribedRowsPerBlock(l);
                    worst = Math.Max(worst, DescribedCase(type.Name, plan, GcnKernels.DescribedRowsKernel(plan, rows, l, split), isa, stored, weights, random, m, N, k,
                        ((N + perBlock - 1) / perBlock, (m + rows - 1) / rows)));
                }
            }

            if (type.Name is "q4_k" or "q8_0")
            {
                // Two patterns a row (three for q8_0's): of a row's 4 patterns a round, the last ones past it.
                int specialsK = plan.PatternValues * (type.Name == "q4_k" ? 2 : 3);
                DescribedSpecials(type, plan, isa, DescribedWeights(type, N, specialsK, random).Stored, N, specialsK, random, lanes: 16, split: 4);
            }

            shared.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} among {string.Join("/", splits)} ({isa}, up to {worst:E1})"));
        }

        string[] required = ["q4_k", "q8_0", "q5_0", "q5_1", "int4", "uint2", "int2", "float4_e2m1"];
        Check(required.All(name => shared.Any(t => t.StartsWith(name + " ", StringComparison.Ordinal))),
            $"not every one of {string.Join(", ", required)} has its patterns shared: {string.Join(", ", shared)}; not: {string.Join(", ", single)}");
        Console.WriteLine($"    shared: {string.Join(", ", shared)}");
        Console.WriteLine($"    a lane a pattern only: {(single.Count == 0 ? "none" : string.Join(", ", single))}");
    }

    // n rows of k values of `type`, as the type writes random values (random bytes where it writes none), and their decoded values.
    private static (byte[] Stored, double[] Weights) DescribedWeights(IElementType type, int n, int k, Random random)
    {
        long bytes = type.ByteCount((long)n * k);
        var stored = new byte[(bytes + 3) / 4 * 4];
        if (type.Unwritable is null)
        {
            var values = new float[n * k];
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

        var weights = new double[(long)n * k];
        type.Read(stored.AsSpan(0, (int)bytes), weights);
        return (stored, weights);
    }

    internal static void GcnDescribedGroups(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedGroups)))
        {
            return;
        }

        _ = device;
        var random = new Random(43);
        string[] names = ["q4_k", "q8_0", "iq2_xs", "tq1_0", "mxfp4", "bfloat16"];
        IElementType[] types = [.. BuiltInTypes.All.Types.Where(t => names.Contains(t.Name)), Idrak.Abstraction.Types.I8.Type.ForRow(1024)];
        Check(types.Length == names.Length + 1, $"only {types.Length - 1} of the types {string.Join(", ", names)}");
        int[] widths = [37, 19, 5];
        var shared = new List<string>();
        int target = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            Check(plan.Readable, $"{type.Name}: {plan.Reason}");
            int k = plan.Periodic ? plan.UnitValues : plan.PatternValues * 2;
            while (k % GcnKernels.DescribedDepth != 0 && !plan.Periodic)
            {
                k += plan.PatternValues;
            }

            byte[] Weights(int n)
            {
                long bytes = type.ByteCount((long)n * k);
                var stored = new byte[(bytes + 3) / 4 * 4];
                var values = new float[n * k];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = (float)(random.NextDouble() * 2 - 1);
                }

                type.Write(values, stored.AsSpan(0, (int)bytes));
                return stored;
            }

            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            const int M = 3, Rows = 4;
            int lanes = GcnKernels.DescribedLanes[random.Next(GcnKernels.DescribedLanes.Length)], perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
            int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
            var xs = new float[M * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            byte[][] weights = [Weights(widths[0]), Weights(widths[1]), Weights(widths[2]), Weights(widths[0])];
            // A lane a pattern, then a split the type's patterns allow at these lanes (one of them, in turn): each form
            // against the plain few-row kernel of the same split.
            int[] offered = [.. GcnKernels.DescribedSplits.ToArray().Where(split => GcnKernels.DescribedSplitOffered(plan, lanes, split))];
            int[] splits = offered.Length == 0 ? [1] : [1, offered[random.Next(offered.Length)]];
            Check(offered.Length > 0 || type.Name is not ("q4_k" or "q8_0"), $"{type.Name}: no split at {lanes} lanes a row");
            shared.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} at {lanes} lanes{(splits.Length > 1 ? $" among {splits[1]}" : ", a lane a pattern only")} ({isa})"));
            foreach (int split in splits)
            {
                string what = $"{type.Name} ({isa}, {lanes} lanes, a pattern among {split})";

                // Each weight alone by the few-row kernel.
                var single = DescribedImage(GcnKernels.DescribedRowsKernel(plan, Rows, lanes, split), isa);
                float[] Alone(int j, int n) => DescribedRun(single, plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[j]), y = memory.Map<float>("y", new float[M * n]);
                    return ([x, w, y, tables, M, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [M * n], ((n + perBlock - 1) / perBlock, 1));
                })[0];
                float[][] alone = [Alone(0, widths[0]), Alone(1, widths[1]), Alone(2, widths[2]), Alone(3, widths[0])];
                if (split == 1 && type.Name is "q4_k" or "q8_0")
                {
                    DescribedSpecials(type, plan, isa, weights[0], widths[0], k, random);
                }

                // The residual and norm pass: y the few-row kernel's bits, sum = residual + y, normalized add_rms_norm_affine_f32's
                // of residual and y, bit for bit.
                {
                    int n = widths[0], blocks = (n + perBlock - 1) / perBlock;
                    const float Eps = 1e-6f, Offset = 0.5f;
                    var residual = new float[M * n];
                    var gain = new float[n];
                    for (int i = 0; i < residual.Length; i++)
                    {
                        residual[i] = (float)(random.NextDouble() * 4 - 2);
                    }

                    for (int i = 0; i < gain.Length; i++)
                    {
                        gain[i] = (float)(random.NextDouble() + 0.25);
                    }

                    var fused = DescribedRun(DescribedImage(GcnKernels.DescribedAddNormKernel(plan, Rows, lanes, split: split), isa), plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[0]), y = memory.Map<float>("y", new float[M * n]);
                        ulong r = memory.Map<float>("residual", residual), sum = memory.Map<float>("sum", new float[M * n]), g = memory.Map<float>("gain", gain);
                        ulong normalized = memory.Map<float>("normalized", new float[M * n]), counters = memory.Map<uint>("counters", [0u]);
                        return ([x, w, y, tables, r, sum, g, normalized, counters, 0, M, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes,
                            BitConverter.SingleToUInt32Bits(Eps), BitConverter.SingleToUInt32Bits(Offset), 0, (ulong)blocks], [y, sum, normalized], [M * n, M * n, M * n],
                            (blocks, 1));
                    });
                    var composed = DescribedRun(DescribedImage(GcnKernels.All.Single(kernel => kernel.Name == "add_rms_norm_affine_f32"), isa), plan, (memory, _) =>
                    {
                        ulong ra = memory.Map<float>("a", residual), b = memory.Map<float>("b", alone[0]), sum = memory.Map<float>("sum", new float[M * n]);
                        ulong g = memory.Map<float>("gain", gain), y = memory.Map<float>("y", new float[M * n]);
                        return ([ra, b, sum, g, y, (ulong)n, BitConverter.SingleToUInt32Bits(Eps), BitConverter.SingleToUInt32Bits(Offset), M], [sum, y], [M * n, M * n], (M, 1));
                    });
                    Check(MemoryMarshal.AsBytes(fused[0].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(alone[0].AsSpan())), $"{what}: the residual and norm pass's y is not the few-row kernel's bits");
                    Check(MemoryMarshal.AsBytes(fused[1].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(composed[0].AsSpan())), $"{what}: the residual and norm pass's sum is not residual + y");
                    Check(MemoryMarshal.AsBytes(fused[2].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(composed[1].AsSpan())),
                        $"{what}: the residual and norm pass's normalized is not add_rms_norm_affine_f32's bits");

                    // A gain kept as bfloat16 and as float8_e4m3 (through its table): read in registers, the bits of the pass over
                    // the gain's own float32 values.
                    foreach (var gainType in BuiltInTypes.All.Types.Where(t => t.Name is "bfloat16" or "float8_e4m3"))
                    {
                        var gainPlan = HipTypePlan.Of(gainType.Description);
                        var read = GcnKernels.ElementRead.Of(gainPlan);
                        Check(read is not null, $"{gainType.Name}: no element read");
                        long gainBytes = gainType.ByteCount(n);
                        var storedGain = new byte[(gainBytes + 3) / 4 * 4];
                        gainType.Write(gain, storedGain.AsSpan(0, (int)gainBytes));
                        var decoded = new float[n];
                        gainType.Read(storedGain.AsSpan(0, (int)gainBytes), decoded);
                        var typed = DescribedRun(DescribedImage(GcnKernels.DescribedAddNormKernel(plan, Rows, lanes, read, gainPlan.KeyNumber, split), isa), plan, (memory, tables) =>
                        {
                            ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[0]), y = memory.Map<float>("y", new float[M * n]);
                            ulong r = memory.Map<float>("residual", residual), sum = memory.Map<float>("sum", new float[M * n]), g = memory.Map<byte>("gain", storedGain);
                            ulong normalized = memory.Map<float>("normalized", new float[M * n]), counters = memory.Map<uint>("counters", [0u]);
                            ulong gainTables = memory.Map<float>("gaintables", gainPlan.Tables.Length == 0 ? [0f] : gainPlan.Tables);
                            return ([x, w, y, tables, r, sum, g, normalized, counters, gainTables, M, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes,
                                BitConverter.SingleToUInt32Bits(Eps), BitConverter.SingleToUInt32Bits(Offset), 0, (ulong)blocks], [normalized], [M * n], (blocks, 1));
                        })[0];
                        var expected = DescribedRun(DescribedImage(GcnKernels.All.Single(kernel => kernel.Name == "add_rms_norm_affine_f32"), isa), plan, (memory, _) =>
                        {
                            ulong ra = memory.Map<float>("a", residual), b = memory.Map<float>("b", alone[0]), sum = memory.Map<float>("sum", new float[M * n]);
                            ulong g = memory.Map<float>("gain", decoded), y = memory.Map<float>("y", new float[M * n]);
                            return ([ra, b, sum, g, y, (ulong)n, BitConverter.SingleToUInt32Bits(Eps), BitConverter.SingleToUInt32Bits(Offset), M], [y], [M * n], (M, 1));
                        })[0];
                        Check(MemoryMarshal.AsBytes(typed.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                            $"{what}: the residual and norm pass over a {gainType.Name} gain is not add_rms_norm_affine_f32's bits over its values");
                    }
                }

                // The groups of 2 and of 3, and the gate/up pair of each activation.
                foreach (int products in (int[])[2, 3])
                {
                    var image = DescribedImage(GcnKernels.DescribedManyKernel(plan, Rows, lanes, products, split), isa);
                    int b1 = (widths[0] + perBlock - 1) / perBlock, b2 = b1 + (widths[1] + perBlock - 1) / perBlock;
                    int blocks = products == 3 ? b2 + (widths[2] + perBlock - 1) / perBlock : b2;
                    var got = DescribedRun(image, plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs);
                        ulong[] w = [.. Enumerable.Range(0, 3).Select(j => memory.Map<byte>($"w{j}", weights[j]))];
                        ulong[] y = [.. Enumerable.Range(0, 3).Select(j => memory.Map<float>($"y{j}", new float[M * widths[j]]))];
                        return ([x, w[0], w[1], w[2], y[0], y[1], y[2], y[0], tables, M, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)widths[0], (ulong)widths[1],
                            (ulong)widths[2], (ulong)b1, (ulong)b2], y, [.. widths.Select(n => M * n)], (blocks, 1));
                    });
                    for (int j = 0; j < products; j++)
                    {
                        Check(MemoryMarshal.AsBytes(got[j].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(alone[j].AsSpan())),
                            $"{what}: the group of {products}'s output {j} is not the few-row kernel's bits");
                    }
                }

                for (int activation = 0; activation < 4; activation++)
                {
                    var image = DescribedImage(GcnKernels.DescribedGatedKernel(plan, Rows, lanes, activation, split), isa);
                    int n = widths[0];
                    var got = DescribedRun(image, plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), gate = memory.Map<byte>("gate", weights[0]), up = memory.Map<byte>("up", weights[3]);
                        ulong yg = memory.Map<float>("yg", new float[M * n]), yu = memory.Map<float>("yu", new float[M * n]), hidden = memory.Map<float>("hidden", new float[M * n]);
                        return ([x, gate, up, up, yg, yu, yu, hidden, tables, M, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)n, (ulong)n, (ulong)n, 0, 0], [yg, yu, hidden],
                            [M * n, M * n, M * n], ((n + perBlock - 1) / perBlock, 1));
                    });
                    Check(MemoryMarshal.AsBytes(got[0].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(alone[0].AsSpan())), $"{what}: the pair's gate is not the few-row kernel's bits");
                    Check(MemoryMarshal.AsBytes(got[1].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(alone[3].AsSpan())), $"{what}: the pair's up is not the few-row kernel's bits");
                    // hidden: GatedActivation's of the pair's gate and up, as HIP's own pointwise kernel computes it (the
                    // composed path's), bit for bit.
                    var pointwise = DescribedImage(GcnKernels.Pointwise.Single(kernel => kernel.Name == GcnKernels.GatedKinds[activation]), isa);
                    var expected = DescribedRun(pointwise, plan, (memory, _) =>
                    {
                        ulong gate = memory.Map<float>("gate", got[0]), up = memory.Map<float>("up", got[1]), y = memory.Map<float>("y", new float[M * n]);
                        return ([gate, up, y, (ulong)(M * n)], [y], [M * n], ((M * n + GcnKernels.PointwiseBlock - 1) / GcnKernels.PointwiseBlock, 1));
                    })[0];
                    Check(MemoryMarshal.AsBytes(got[2].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                        $"{what}: activation {activation}'s act(gate) · up is not GatedActivation's bits of the pair's gate and up");
                }
            }
        }

        Console.WriteLine($"    split: {string.Join(", ", shared)}");
    }

    internal static void GcnDescribedExperts(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedExperts)))
        {
            return;
        }

        _ = device;
        var random = new Random(47);
        string[] names = ["q4_k", "q8_0", "iq2_xs", "bfloat16"];
        var types = BuiltInTypes.All.Types.Where(t => names.Contains(t.Name)).ToArray();
        Check(types.Length == names.Length, $"only {types.Length} of the types {string.Join(", ", names)}");
        int[] counts = [5, 0, 3], starts = [0, 5, 5, 8];
        const int Rows = 8, N = 37, Total = 8;
        var shared = new List<string>();
        int target = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            int k = plan.PatternValues * 2;
            while (k % GcnKernels.DescribedDepth != 0)
            {
                k += plan.PatternValues;
            }

            byte[] Weights()
            {
                long bytes = type.ByteCount((long)N * k);
                var stored = new byte[(bytes + 3) / 4 * 4];
                var values = new float[N * k];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = (float)(random.NextDouble() * 2 - 1);
                }

                type.Write(values, stored.AsSpan(0, (int)bytes));
                return stored;
            }

            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            int lanes = GcnKernels.DescribedLanes[random.Next(GcnKernels.DescribedLanes.Length)], perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
            int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k), blocks = (N + perBlock - 1) / perBlock;
            var xs = new float[Total * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            byte[][] gates = [Weights(), Weights(), Weights()], ups = [Weights(), Weights(), Weights()];
            // A lane a pattern, then a split the type's patterns allow at these lanes (one of them, in turn): each form
            // against the plain few-row kernel of the same split.
            int[] offered = [.. GcnKernels.DescribedSplits.ToArray().Where(split => GcnKernels.DescribedSplitOffered(plan, lanes, split))];
            int[] splits = offered.Length == 0 ? [1] : [1, offered[random.Next(offered.Length)]];
            Check(offered.Length > 0 || type.Name is not ("q4_k" or "q8_0"), $"{type.Name}: no split at {lanes} lanes a row");
            shared.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} at {lanes} lanes{(splits.Length > 1 ? $" among {splits[1]}" : ", a lane a pattern only")} ({isa})"));
            foreach (int split in splits)
            {
                string what = $"{type.Name} ({isa}, {lanes} lanes, a pattern among {split})";
                var single = DescribedImage(GcnKernels.DescribedRowsKernel(plan, Rows, lanes, split), isa);

                // Each expert's rows alone by the few-row kernel.
                float[] Alone(byte[] weight, int expert)
                {
                    int m = counts[expert];
                    if (m == 0)
                    {
                        return [];
                    }

                    return DescribedRun(single, plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs.AsSpan(starts[expert] * k, m * k)), w = memory.Map<byte>("w", weight), y = memory.Map<float>("y", new float[m * N]);
                        return ([x, w, y, tables, (ulong)m, N, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [m * N], (blocks, (m + Rows - 1) / Rows));
                    })[0];
                }

                float[][] Run(int activation)
                {
                    var image = DescribedImage(GcnKernels.DescribedExpertsKernel(plan, Rows, lanes, activation, split), isa);
                    return DescribedRun(image, plan, (memory, tables) =>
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
                }

                var product = Run(-1)[0];
                for (int e = 0; e < 3; e++)
                {
                    var expected = Alone(gates[e], e);
                    Check(MemoryMarshal.AsBytes(product.AsSpan(starts[e] * N, counts[e] * N)).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                        $"{what}: expert {e}'s rows of the product are not the few-row kernel's bits");
                }

                for (int activation = 0; activation < 4; activation++)
                {
                    var hidden = Run(activation)[0];
                    var pointwise = DescribedImage(GcnKernels.Pointwise.Single(kernel => kernel.Name == GcnKernels.GatedKinds[activation]), isa);
                    for (int e = 0; e < 3; e++)
                    {
                        if (counts[e] == 0)
                        {
                            continue;
                        }

                        float[] gate = Alone(gates[e], e), up = Alone(ups[e], e);
                        var expected = DescribedRun(pointwise, plan, (memory, _) =>
                        {
                            ulong ga = memory.Map<float>("gate", gate), ua = memory.Map<float>("up", up), y = memory.Map<float>("y", new float[gate.Length]);
                            return ([ga, ua, y, (ulong)gate.Length], [y], [gate.Length], ((gate.Length + GcnKernels.PointwiseBlock - 1) / GcnKernels.PointwiseBlock, 1));
                        })[0];
                        Check(MemoryMarshal.AsBytes(hidden.AsSpan(starts[e] * N, counts[e] * N)).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                            $"{what}: expert {e}'s rows of the pair (activation {activation}) are not GatedActivation's bits of its own products");
                    }
                }
            }
        }

        Console.WriteLine($"    split: {string.Join(", ", shared)}");
    }

    internal static void GcnDescribedGradient(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedGradient)))
        {
            return;
        }

        _ = device;
        var random = new Random(53);
        string[] names = ["q4_k", "q8_0", "iq2_xs", "tq1_0", "bfloat16", "float16", "float8_e4m3", "float8_e5m2"];
        IElementType[] types = [.. BuiltInTypes.All.Types.Where(t => names.Contains(t.Name)), Idrak.Abstraction.Types.I8.Type.ForRow(1024)];
        Check(types.Length == names.Length + 1, $"only {types.Length - 1} of the types {string.Join(", ", names)}");
        const int N = 37;
        int target = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            int k = plan.Periodic ? plan.UnitValues : plan.PatternValues * 3;
            long bytes = type.ByteCount((long)N * k);
            var stored = new byte[(bytes + 3) / 4 * 4];
            var written = new float[N * k];
            for (int i = 0; i < written.Length; i++)
            {
                written[i] = (float)(random.NextDouble() * 2 - 1);
            }

            type.Write(written, stored.AsSpan(0, (int)bytes));
            var weights = new double[(long)N * k];
            type.Read(stored.AsSpan(0, (int)bytes), weights);
            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            DescribedGradientCase(type.Name, plan, isa, stored, weights, random, N, k);
        }
    }

    // Rows of whole units but not whole patterns (q8_0's 34-byte units an odd number of them; mxfp4's 17-byte ones not a
    // multiple of 4 of them): read by the description's plan of fewer units a pattern (HipTypePlan.For: half its pattern's
    // units, or a quarter), whose patterns need not start on whole words, by the few-row kernels, the tiled kernel, the
    // gather and the gradient, within the bounds the other tests hold the lane to.
    internal static void GcnDescribedOddUnits(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedOddUnits)))
        {
            return;
        }

        _ = device;
        var random = new Random(59);
        var read = new List<string>();
        const int N = 37;
        int target = 0;
        // Rows of k values by `plan`: the few-row kernels, the tile where a row is whole steps, the gather and the gradient.
        void Case(IElementType type, HipTypePlan plan, int k)
        {
            var (stored, weights) = DescribedWeights(type, N, k, random);
            var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
            double worst = 0;
            foreach (var (lanes, m, rows) in ((int, int, int)[])[(8, 3, 4), (64, 8, 8)])
            {
                int perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
                worst = Math.Max(worst, DescribedCase(type.Name, plan, GcnKernels.DescribedRowsKernel(plan, rows, lanes), isa, stored, weights, random, m, N, k,
                    ((N + perBlock - 1) / perBlock, (m + rows - 1) / rows)));
            }

            if (GcnKernels.DescribedTiles(plan) && k % GcnKernels.DescribedDepth == 0)
            {
                const int M = 70;
                int tiles = GcnKernels.DescribedTile;
                worst = Math.Max(worst, DescribedCase(type.Name, plan, GcnKernels.DescribedTileKernel(plan), isa, stored, weights, random, M, N, k,
                    ((N + tiles - 1) / tiles, (M + tiles - 1) / tiles)));
            }

            DescribedGatherCase(type.Name, plan, isa, stored, weights, random, N, k);
            DescribedGradientCase(type.Name, plan, isa, stored, weights, random, N, k);
            read.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} of {k} by {plan.Pattern} unit{(plan.Pattern == 1 ? "" : "s")}{(plan.WordPatterns ? "" : ", not words")} ({isa}, up to {worst:E1})"));
        }

        foreach (var type in BuiltInTypes.All.Types)
        {
            var main = HipTypePlan.Of(type.Description);
            if (type.Native != NativeKind.Float32 && main.Readable && !main.Periodic && main.UnitValues == 1)
            {
                // One-value units: rows of whole words below 32 values (8, 16 and 24 values) and of 40 by the plans of 8 and 16
                // units a pattern; a row of fewer bytes than a word's multiple read by none.
                foreach (int k in (int[])[8, 16, 24, 40])
                {
                    var plan = main.For(k);
                    int pattern = k == 16 ? 16 : 8;
                    Check(plan is not null && ReferenceEquals(plan.Main, main) && ReferenceEquals(main.For(k), plan) && plan.Pattern == pattern && plan.Holds(k) && plan.Readable,
                        $"{type.Name}: rows of {k} values read by the plan of {pattern} units a pattern, made once ({plan?.Pattern})");
                    if (plan is not null)
                    {
                        Case(type, plan, k);
                    }
                }

                int unitsAWord = main.UnitBytes % 4 == 0 ? 1 : main.UnitBytes % 2 == 0 ? 2 : 4;
                Check(unitsAWord == 1 || main.For(unitsAWord / 2) is null, $"{type.Name}: a row of {unitsAWord / 2} values (not whole words) read by a plan");
            }

            int smallest = main.UnitValues < 32 && 32 % main.UnitValues == 0 ? 32 / main.UnitValues : 1;
            if (type.Native == NativeKind.Float32 || !main.Readable || main.Periodic || main.Pattern == smallest)
            {
                continue;                                                       // every row of whole units is whole patterns
            }

            // A pattern and a half; and a pattern and a quarter where a quarter is a pattern.
            foreach (int fraction in (int[])[2, 4])
            {
                if (main.Pattern / fraction < smallest || main.Pattern % fraction != 0)
                {
                    continue;
                }

                int k = (main.Pattern + main.Pattern / fraction) * main.UnitValues;
                var plan = main.For(k);
                Check(!main.Holds(k) && plan is not null && !ReferenceEquals(plan, main) && ReferenceEquals(plan.Main, main) && ReferenceEquals(main.For(k), plan)
                    && plan.Pattern == main.Pattern / fraction && plan.Holds(k) && plan.Readable && plan.NamePart != main.NamePart && plan.Number != main.Number,
                    $"{type.Name}: rows of {k} values ({k / main.UnitValues} units, patterns of {main.Pattern}) read by the plan of {main.Pattern / fraction} units a pattern, made once ({plan?.Pattern})");
                if (plan is not null)
                {
                    Case(type, plan, k);
                }
            }
        }

        Check(read.Any(r => r.StartsWith("q8_0 of 96 by 1 unit", StringComparison.Ordinal)) && read.Any(r => r.StartsWith("mxfp4 of", StringComparison.Ordinal))
            && read.Any(r => r.StartsWith("bfloat16 of 16 by 16 units", StringComparison.Ordinal)),
            $"q8_0's rows of 3 units, mxfp4's and bfloat16's of 16 values among the rows read: {string.Join(", ", read)}");
        Console.WriteLine($"    read: {string.Join(", ", read)}");
    }

    // The described gradient of `plan` over W [n, k] as stored (`weights` its decoded values) on `isa`: 3 rows of dy in a launch
    // of 4, 11 in launches of 8, each dx within 1e-5 of the float64 sum's terms' magnitudes (dx's start among them).
    private static void DescribedGradientCase(string name, HipTypePlan plan, GcnIsaVersion isa, byte[] stored, double[] weights, Random random, int n, int k)
    {
        int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k), chunks = plan.PatternValues / GcnKernels.DescribedGradientChunk(plan);
        foreach (var (m, rows) in ((int, int)[])[(3, 4), (11, 8)])
        {
            var dy = new float[m * n];
            var dx = new float[m * k];
            for (int i = 0; i < dy.Length; i++)
            {
                dy[i] = (float)(random.NextDouble() * 2 - 1);
            }

            for (int i = 0; i < dx.Length; i++)
            {
                dx[i] = (float)(random.NextDouble() * 2 - 1);
            }

            var image = DescribedImage(GcnKernels.DescribedGradientKernel(plan, rows), isa);
            var got = DescribedRun(image, plan, (memory, tables) =>
            {
                ulong dya = memory.Map<float>("dy", dy), wa = memory.Map<byte>("w", stored), dxa = memory.Map<float>("dx", dx);
                return ([dya, wa, dxa, tables, (ulong)m, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [dxa], [m * k],
                    ((units + GcnKernels.DescribedGradientLanes - 1) / GcnKernels.DescribedGradientLanes, chunks));
            }, depth: (m + rows - 1) / rows, block: GcnKernels.DescribedGradientLanes)[0];
            for (int i = 0; i < m; i++)
            {
                for (int c = 0; c < k; c++)
                {
                    double sum = dx[i * k + c], magnitude = Math.Abs(sum);
                    for (int j = 0; j < n; j++)
                    {
                        double term = dy[i * n + j] * weights[(long)j * k + c];
                        sum += term;
                        magnitude += Math.Abs(term);
                    }

                    float a = got[i * k + c];
                    Check(float.IsFinite(a) && Math.Abs(a - sum) <= 1e-5 * Math.Max(magnitude, double.Epsilon),
                        $"{name} ({isa}): dx[{i}, {c}] is {a:R}, the float64 sum {sum:R} (its terms' magnitudes {magnitude:E3}), {m} rows in launches of {rows}");
                }
            }
        }
    }

    // The few-row kernel over x holding an infinity and a NaN in its rows' last pattern (the one a lane past the row's
    // patterns reads, adding nothing) against the float64 product of x as it is and the decoded weights (the CPU's integer
    // lanes round x to int8 digits, an infinite x making its block's scale infinite: NaN where x as it is gives ±∞): each
    // output NaN where it is NaN, its infinity where it is infinite, else within 1e-5 of its terms' magnitudes; 8 lanes a
    // row of 2 or 3 patterns, so most of a row's lanes are past its patterns (`lanes` and `split`: the kernel's lanes a row
    // and the lanes a pattern among them).
    private static void DescribedSpecials(IElementType type, HipTypePlan plan, GcnIsaVersion isa, byte[] stored, int n, int k, Random random, int lanes = 8, int split = 1)
    {
        const int M = 3, Rows = 4;
        var xs = new float[M * k];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (float)(random.NextDouble() * 2 - 1);
        }

        (xs[k - 3], xs[2 * k - 2]) = (float.PositiveInfinity, float.NaN);       // row 0's last pattern an infinity, row 1's a NaN
        var weights = new double[(long)n * k];
        type.Read(stored.AsSpan(0, (int)type.ByteCount((long)n * k)), weights);
        int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k), perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
        var kernel = DescribedImage(GcnKernels.DescribedRowsKernel(plan, Rows, lanes, split), isa);
        var got = DescribedRun(kernel, plan, (memory, tables) =>
        {
            ulong xa = memory.Map<float>("x", xs), wa = memory.Map<byte>("w", stored), ya = memory.Map<float>("y", new float[M * n]);
            return ([xa, wa, ya, tables, M, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [ya], [M * n], ((n + perBlock - 1) / perBlock, 1));
        })[0];
        for (int r = 0; r < M; r++)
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

                float a = got[r * n + c];
                bool same = double.IsNaN(sum) ? float.IsNaN(a) : double.IsInfinity(sum) ? a == (float)sum
                    : float.IsFinite(a) && Math.Abs(a - sum) <= 1e-5 * Math.Max(magnitude, double.Epsilon);
                Check(same, $"{type.Name} ({isa}, {kernel.Name}): y[{r}, {c}] is {a:R} over x with an infinity and a NaN, the float64 product {sum:R}");
            }
        }
    }

    // A described kernel assembled for `isa`, its printed text reading back to its bytes, written into a code object and read back.
    private static (GcnKernelCode Code, GcnKernelImage Image, string Name) DescribedImage(GcnKernelSource source, GcnIsaVersion isa)
    {
        var target = KernelTarget(isa);
        using var asm = new GcnAssembler(target, isa);
        // IDRAK_GCN_DESCRIBED_SIZES=folder: each kernel's text and code sizes printed, its printed text written there.
        if (Environment.GetEnvironmentVariable("IDRAK_GCN_DESCRIBED_SIZES") is { Length: > 0 })
        {
            int lines = System.Text.Encoding.UTF8.GetString(source.Text).Count(c => c == '\n');
            Console.WriteLine($"    {source.Name} ({isa}): {lines} lines of text");
        }

        var code = asm.AssembleKernel(source.Text);
        if (Environment.GetEnvironmentVariable("IDRAK_GCN_DESCRIBED_SIZES") is { Length: > 0 })
        {
            Console.WriteLine($"    {source.Name} ({isa}): {code.Code.Length} bytes; printed lines {asm.PrintedText.Count(c => c == '\n')}");
            File.WriteAllText(Path.Combine(Environment.GetEnvironmentVariable("IDRAK_GCN_DESCRIBED_SIZES")!, $"{source.Name}.{isa}.s"), asm.PrintedText);
        }

        Check(AssembleGcn(target, isa, asm.PrintedText).AsSpan().SequenceEqual(code.Code.Span), $"{source.Name} ({isa}): its printed text reads back to other bytes");
        return (code, GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), source.Name), source.Name);
    }

    // One run of a described kernel on the interpreter: `map` maps its buffers (given the memory and the type's tables'
    // address) and gives its arguments, the outputs to read back with their lengths, and the grid; two wave orders must
    // give the same bits; the first run's outputs.
    private static float[][] DescribedRun((GcnKernelCode Code, GcnKernelImage Image, string Name) kernel, HipTypePlan plan,
        Func<GcnMemory, ulong, (ulong[] Arguments, ulong[] Outputs, int[] Lengths, (int X, int Y) Grid)> map, int depth = 1, int block = GcnKernels.DescribedThreads)
    {
        float[][] Run(ulong seed)
        {
            var memory = new GcnMemory();
            ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
            var (values, outputs, lengths, grid) = map(memory, tables);
            var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
            GcnKernels.PackArguments(kernel.Code.Arguments, arguments, values);
            GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch
            {
                Workgroups = (grid.X, grid.Y, depth), WorkgroupSize = (block, 1, 1), Arguments = arguments, Seed = seed,
            });
            return [.. outputs.Select((o, i) => memory.Read<float>(o, lengths[i]))];
        }

        float[][] first = Run(1), second = Run(7);
        for (int i = 0; i < first.Length; i++)
        {
            Check(MemoryMarshal.AsBytes(first[i].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(second[i].AsSpan())), $"{kernel.Name}: output {i} differs between two wave orders");
        }

        return first;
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
