// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Gpu.Hip;

// HIP's float32 product measures which kernel takes a shape (HipBackend.Products.cs: TuneOp.FloatTile, the tie rule); its
// candidates at a shape, and the formula's while nothing can be measured, follow the shape alone.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] HipProductChoiceGroup =
    [
        ("hip products: the float32 product's candidates at a shape: the tiled kernel always, the few-row kernel where it takes the product (no bias, a not transposed, at most two groups of 8 rows), CUDA's formula first while nothing is measured (the few-row kernel over n·k of 65,536 or more)", HipFloatCandidates),
        ("hip products: a decoding step's stored product (one row of x), its groups of 2 and 3 weights and its gate/up pair offer each few-row way with its loads issued ahead too: a block ahead for every way, a round's at once where its blocks of four values are at most 8 (q4_k's splits among 8 and 16, q8_0's every split); rows.preload hides the round's, rows.ahead the block's; none at 2 rows of x", HipStagedLanes),
        ("hip products: the described lane's lists a product's choice reads on every call (the plain product's lanes, the few-row forms' ways, a group's candidates), kept once a class in a plan's state: the lists made afresh at every m from 1 to 70 over rows of 1 to 200 patterns, for q4_k, q8_0, bfloat16 and q6_k (whose patterns split, by 4 and 8 or by 4 alone) and iq2_xs (a lane a pattern only), then 0 bytes allocated over 1,000 rounds of reading them again (on the test's thread, the least of up to three batches of them: a read's allocation would be in every batch, the runtime's own work on the thread now and then in one)", HipDescribedLists),
        ("hip products: the few-row forms reading a periodic plan 16 bytes at a time are a stored product's and a group's candidates beside each few-row way for int8's rows of 2,048 at 1, 3 and 8 rows, never for q4_k; IDRAK_HIP_HIDE's rows.quads leaves them out, as the process is set and set here", HipQuadsOffered),
        ("hip products: a decoding step's stored product over a periodic plan (int8's rows of 2,048) and its groups offer the forms reading 16 bytes at a time with their loads issued ahead (the round's and a block ahead), one per few-row lane, where both parts are offered: none with rows.quads.ahead or rows.quads hidden, the round's none with rows.preload, a block ahead's none with rows.ahead; none past one row of x, none for q8_0; IDRAK_HIP_HIDE names rows.quads.ahead", HipQuadsAheadOffered),
        ("hip products: the wide tiles (described_tile_pw, 8 x 8 outputs a work-item; described_tile_pw4, 8 x 4) are a stored product's candidates beside the pipelined tiles at a prompt's rows (past 8) for q4_k's rows, never at 8 rows or fewer nor for a periodic plan (int8's rows of 2,048 under a float32 scale); IDRAK_HIP_HIDE's tile.wide and tile.wide4 leave each out alone, as the process is set and set here; their late forms (described_tile_pwl, described_tile_pwl4: W decoded after the step's products) are candidates beside them for q4_k's and q8_0's rows, never at few rows nor for a periodic plan, tile.late leaving both out and tile.wide its own with it", HipTileWideOffered),
        ("hip products: on the device: a prompt's stored products (q4_k, q8_0 and int8's rows under a float32 scale; 70 and 129 rows of x over 150 rows of W of 2,048) by each lane the device offers (StoredProductWay: the tiles and their forms, the few-row kernels) and by its measured choice within 1e-5 of its terms' magnitudes of the float64 product, every tiled lane described_tile's bits; the gate/up pair of each activation through Linear.StoredGatedPair and by each candidate forced (the composition, described_tile_g, described_tile_gn) within the float64 bound carried through act(gate) · up, each fused tile GatedActivation's of described_tile's gate and up bit for bit; the CPU's product and composition held to their own lanes' bound (x as it is or rounded to int8 a block of 32); each failure naming the lane, the type and the shape; on HIP devices", HipProductsOnDevice),
    ];

    internal static void HipDescribedLists(Device device)
    {
        if (!FirstRun(nameof(HipDescribedLists)))
        {
            return;
        }

        _ = device;
        int[] rows = [.. Enumerable.Range(1, 70)], units = [.. Enumerable.Range(1, 200)];
        int[] repeatedRows = [1, 3, 8, 9, 70], repeatedUnits = [1, 7, 16, 64, 96];
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Name is "q4_k" or "q8_0" or "bfloat16" or "q6_k" or "iq2_xs"))
        {
            var plan = HipTypePlan.Of(type.Description);
            var (difference, _) = HipBackend.DescribedListsForTests(plan, rows, units, 0);
            Check(difference is null, $"{type.Name}: {difference}");
            var (where, bytes) = HipBackend.DescribedListsForTests(plan, repeatedRows, repeatedUnits, 1000);
            Check(bytes == 0, $"{type.Name}: reading the kept lists again allocated {bytes} bytes over 1,000 rounds ({where})");
        }
    }

    internal static void HipStagedLanes(Device device)
    {
        if (!FirstRun(nameof(HipStagedLanes)))
        {
            return;
        }

        _ = device;
        var saved = (HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden);
        try
        {
            foreach (var type in BuiltInTypes.All.Types.Where(t => t.Name is "q4_k" or "q8_0"))
            {
                var plan = HipTypePlan.Of(type.Description).For(2048)!;
                int units = 2048 / plan.PatternValues;

                // The few-row ways at one row of x: a lane a pattern at each number of lanes, then each split offered.
                int ways = GcnKernels.DescribedLanes.Length, roundWays = 0;
                foreach (int lanes in GcnKernels.DescribedLanes)
                {
                    foreach (int split in GcnKernels.DescribedSplits)
                    {
                        ways += GcnKernels.DescribedSplitOffered(plan, lanes, split) ? 1 : 0;
                        roundWays += GcnKernels.DescribedSplitOffered(plan, lanes, split) && GcnKernels.DescribedRowsAheadOffered(plan, 1, split, GcnKernels.RowsAheadRound) ? 1 : 0;
                    }

                    roundWays += GcnKernels.DescribedRowsAheadOffered(plan, 1, 1, GcnKernels.RowsAheadRound) ? 1 : 0;
                }

                foreach (var (preload, ahead) in new[] { (false, false), (true, false), (false, true), (true, true) })
                {
                    (HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden) = (preload, ahead);
                    var got = HipBackend.StagedLanesForTests(plan, 1, units);
                    var expected = (Round: preload ? 0 : roundWays, Block: ahead ? 0 : ways);
                    Check(got.Round == expected.Round && got.Block == expected.Block && got.GroupRound == expected.Round && got.GroupBlock == expected.Block,
                        $"{type.Name}, rows.preload {(preload ? "hidden" : "offered")}, rows.ahead {(ahead ? "hidden" : "offered")}: {got}, expected {expected.Round} a round at once and {expected.Block} a block ahead, for the product and the groups alike");
                    var two = HipBackend.StagedLanesForTests(plan, 2, units);
                    Check(two == (0, 0, 0, 0), $"{type.Name} at 2 rows of x: {two}");
                }

                Check(roundWays > 0 && roundWays < ways, $"{type.Name}: {roundWays} of {ways} ways take a round's loads at once");
            }
        }
        finally
        {
            (HipBackend.RowsPreloadHidden, HipBackend.RowsAheadHidden) = saved;
        }
    }

    internal static void HipFloatCandidates(Device device)
    {
        if (!FirstRun(nameof(HipFloatCandidates)))
        {
            return;
        }

        _ = device;
        (int M, int N, int K, bool TransA, bool Bias, int[] Candidates, int Formula)[] cases =
        [
            (1, 4096, 4096, false, false, [HipBackend.FloatTiled, HipBackend.FloatFewRows], 1),
            (16, 2048, 32, false, false, [HipBackend.FloatTiled, HipBackend.FloatFewRows], 1),
            (3, 64, 64, false, false, [HipBackend.FloatTiled, HipBackend.FloatFewRows], 0),
            (17, 4096, 4096, false, false, [HipBackend.FloatTiled], 0),
            (1, 4096, 4096, true, false, [HipBackend.FloatTiled], 0),
            (1, 4096, 4096, false, true, [HipBackend.FloatTiled], 0),
        ];
        foreach (var (m, n, k, transA, bias, expected, formula) in cases)
        {
            int[] got = HipBackend.FloatCandidates(m, n, k, transA, bias, out int at);
            string what = $"{m}x{n}x{k}{(transA ? ", a transposed" : "")}{(bias ? ", a bias" : "")}";
            Check(got.SequenceEqual(expected), $"{what}: candidates [{string.Join(", ", got)}], expected [{string.Join(", ", expected)}]");
            Check(at == formula, $"{what}: the formula's at {at}, expected {formula}");
        }
    }
}
