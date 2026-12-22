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
        ("hip products: the described lane's lists a product's choice reads on every call (the plain product's lanes, the few-row forms' ways, a group's candidates), kept once a class in a plan's state: the lists made afresh at every m from 1 to 70 over rows of 1 to 200 patterns, for q4_k, q8_0, bfloat16 and q6_k (whose patterns split, by 4 and 8 or by 4 alone) and iq2_xs (a lane a pattern only), then 0 bytes allocated over 1,000 rounds of reading them again (on the test's thread, the least of up to three batches of them: a read's allocation would be in every batch, the runtime's own work on the thread now and then in one)", HipDescribedLists),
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
