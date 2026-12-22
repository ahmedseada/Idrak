// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's pipelined tiled kernels (GcnKernels.TilePiped.cs: described_tile_p, and described_tile_p2 within 64 VGPRs) on the
// GCN interpreter: every built-in type the tiled kernel reads, within the bounds the described lanes are held to and the
// same bits under two wave orders, their outputs described_tile's bit for bit on each family's processor (the same sums in
// the same order: only their loads and LDS reads moved), and every W word a wave's fetch reads loaded before the first is
// decoded (UnitReader.Preload, a pattern not on whole words too), each kernel's VGPRs printed.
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
            var pipedSource = GcnKernels.DescribedTilePipedKernel(plan);
            var piped2Source = GcnKernels.DescribedTilePipedKernel(plan, GcnKernels.TilePiped2Reads);
            double worst = Math.Max(DescribedCase(type.Name, plan, pipedSource, isa, stored, weights, random, M, N, k, grid),
                DescribedCase(type.Name, plan, piped2Source, isa, stored, weights, random, M, N, k, grid));

            // Every word a wave's values read loaded before the first is decoded (a type whose numbers read no table: a
            // table's entries are read once the codes are).
            bool tableFree = plan.Code.Read != HipRead.Table && plan.Scales.Concat(plan.Mins).All(f => f.Number.Read != HipRead.Table);
            if (tableFree)
            {
                foreach (var source in new[] { pipedSource, piped2Source })
                {
                    string? late = LoadAfterDecode(source);
                    Check(late is null, $"{type.Name}: {source.Name} loads W past a decode in a wave's fetch ({late})");
                }
            }

            // The same x through the three kernels on each family: the same bits; described_tile_p2 within 64 VGPRs (a gfx9
            // SIMD's fourth wave).
            var xs = new float[M * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            var registers = new List<string>();
            foreach (string name in TilePipedTargets)
            {
                var on = GcnIsaVersion.Parse(name);
                float[] Outputs(GcnKernelSource source, out int vgprs)
                {
                    var kernel = DescribedImage(source, on);
                    vgprs = kernel.Code.Vgprs;
                    return DescribedRun(kernel, plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[M * N]);
                        return ([x, w, y, tables, M, N, (ulong)k, (ulong)(k / plan.PatternValues), (ulong)plan.RowBytes(k)], [y], [M * N], grid);
                    })[0];
                }

                float[] plain = Outputs(GcnKernels.DescribedTileKernel(plan), out int plainVgprs), piped = Outputs(pipedSource, out int pipedVgprs),
                    piped2 = Outputs(piped2Source, out int piped2Vgprs);
                foreach (var (other, kernel) in new[] { (piped, pipedSource.Name), (piped2, piped2Source.Name) })
                {
                    int differ = 0;
                    for (int i = 0; i < plain.Length; i++)
                    {
                        differ += BitConverter.SingleToInt32Bits(plain[i]) == BitConverter.SingleToInt32Bits(other[i]) ? 0 : 1;
                    }

                    Check(differ == 0, $"{type.Name} ({on}): {differ} of {plain.Length} outputs of {kernel} differ from described_tile's bits");
                }

                Check(piped2Vgprs <= 64, $"{type.Name} ({on}): {piped2Source.Name} takes {piped2Vgprs} VGPRs, past 64");
                registers.Add(string.Create(CultureInfo.InvariantCulture, $"{name} {plainVgprs}/{pipedVgprs}/{piped2Vgprs}"));
            }

            done.Add(string.Create(CultureInfo.InvariantCulture,
                $"{type.Name} ({(plan.WordPatterns ? "" : "not on words, ")}{(tableFree ? "" : "tables, ")}up to {worst:E1} on {isa}; VGPRs tile/piped/piped2 {string.Join(", ", registers)})"));
        }

        Check(done.Count >= 10, $"the pipelined tile ran only {done.Count} types: {string.Join(", ", done)}");
        Console.WriteLine($"    read: {string.Join("; ", done)}");
    }

    // The first W load past a decode in one of the pipelined tile's wave fetches (between .Lfetch and .Lcompute, each wave's
    // branch ending at its s_branch): a load after the first join, field or number read in its branch; null where none is.
    private static string? LoadAfterDecode(GcnKernelSource source)
    {
        var lines = System.Text.Encoding.UTF8.GetString(source.Text).Split('\n');
        int from = Array.FindIndex(lines, l => l.TrimStart().StartsWith(".Lfetch:", StringComparison.Ordinal));
        int to = Array.FindIndex(lines, l => l.TrimStart().StartsWith(".Lcompute:", StringComparison.Ordinal));
        if (from < 0 || to < from)
        {
            return "no .Lfetch and .Lcompute";
        }

        bool decoded = false;
        for (int i = from + 1; i < to; i++)
        {
            string line = lines[i].TrimStart();
            if (line.StartsWith("s_branch", StringComparison.Ordinal))
            {
                decoded = false;                                           // the next wave's branch
            }
            else if (line.StartsWith("v_alignbit_b32", StringComparison.Ordinal) || line.StartsWith("v_bfe_", StringComparison.Ordinal)
                     || line.StartsWith("v_cvt_f32", StringComparison.Ordinal))
            {
                decoded = true;
            }
            else if (decoded && line.StartsWith("global_load", StringComparison.Ordinal))
            {
                return $"line {i + 1}: {line}";
            }
        }

        return null;
    }
}
