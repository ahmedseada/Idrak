// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's pipelined tiled kernel (GcnKernels.TilePiped.cs) on the GCN interpreter: every built-in type the tiled kernel
// reads, within the bounds the described lanes are held to and the same bits under two wave orders, and its outputs
// described_tile's bit for bit (the same sums in the same order: only its loads moved).
internal abstract partial class Tests
{
    // The processors the pipelined tile is proven on: one of each family.
    private static readonly string[] TilePipedTargets = ["gfx90c", "gfx1030", "gfx1100", "gfx1201"];

    internal static void GcnDescribedTilePiped(Device device)
    {
        _ = device;
        var random = new Random(53);
        var done = new List<string>();
        int target = 0;
        const int M = 70, N = 37;
        IElementType[] types = [.. BuiltInTypes.All.Types, Idrak.Abstraction.Types.I8.Type.ForRow(256)];
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            if (type.Native == NativeKind.Float32 || !plan.Readable || plan.Periodic || !GcnKernels.DescribedTiles(plan))
            {
                continue;
            }

            // Three patterns a row and whole steps of the tile (at least three steps: the pipeline's first, middle and last).
            int k = plan.PatternValues * 3;
            while (k % GcnKernels.DescribedDepth != 0 || k < 3 * GcnKernels.DescribedDepth)
            {
                k += plan.PatternValues;
            }

            var (stored, weights) = DescribedWeights(type, N, k, random);
            var isa = GcnIsaVersion.Parse(TilePipedTargets[target++ % TilePipedTargets.Length]);
            int tiles = GcnKernels.DescribedTile;
            var grid = ((N + tiles - 1) / tiles, (M + tiles - 1) / tiles);
            double worst = DescribedCase(type.Name, plan, GcnKernels.DescribedTilePipedKernel(plan), isa, stored, weights, random, M, N, k, grid);

            // The same x through both kernels: the same bits.
            var xs = new float[M * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            float[] Outputs(GcnKernelSource source)
            {
                var kernel = DescribedImage(source, isa);
                return DescribedRun(kernel, plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[M * N]);
                    return ([x, w, y, tables, M, N, (ulong)k, (ulong)(k / plan.PatternValues), (ulong)plan.RowBytes(k)], [y], [M * N], grid);
                })[0];
            }

            float[] plain = Outputs(GcnKernels.DescribedTileKernel(plan)), piped = Outputs(GcnKernels.DescribedTilePipedKernel(plan));
            int differ = 0;
            for (int i = 0; i < plain.Length; i++)
            {
                differ += BitConverter.SingleToInt32Bits(plain[i]) == BitConverter.SingleToInt32Bits(piped[i]) ? 0 : 1;
            }

            Check(differ == 0, $"{type.Name} ({isa}): {differ} of {plain.Length} outputs of described_tile_p differ from described_tile's bits");
            done.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} ({isa}, up to {worst:E1})"));
        }

        Check(done.Count >= 10, $"the pipelined tile ran only {done.Count} types: {string.Join(", ", done)}");
        Console.WriteLine($"    read: {string.Join(", ", done)}");
    }
}
