// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Hip;

// HIP's float32 product measures which kernel takes a shape (HipBackend.Products.cs: TuneOp.FloatTile, the tie rule); its
// candidates at a shape, and the formula's while nothing can be measured, follow the shape alone.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] HipProductChoiceGroup =
    [
        ("hip products: the float32 product's candidates at a shape: the tiled kernel always, the few-row kernel where it takes the product (no bias, a not transposed, at most two groups of 8 rows), CUDA's formula first while nothing is measured (the few-row kernel over n·k of 65,536 or more)", HipFloatCandidates),
    ];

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
