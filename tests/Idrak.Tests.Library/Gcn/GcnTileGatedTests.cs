// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// A prompt's fused gate/up tiles (GcnKernels.TileGated.cs: described_tile_g{A} and its narrow form described_tile_gn{A})
// on the GCN interpreter: for every built-in type the tiles read, over x of 70 rows and two weights of 37 rows (neither a
// multiple of a block's), each form's hidden is the composition's bit for bit (described_tile of the gate, of the up, then
// gated_*_f32 of the activation), the same bits under two wave orders, with each of the four activations and each of the
// five processors (gfx90c, gfx906, gfx1030, gfx1100, gfx1201) taken in turn; every W word a wave's fetch reads loaded
// before the first is decoded (a type whose numbers read no table); each form's VGPRs and LDS printed. The interpreter
// reports no missing wait, race or access out of range (a report fails the run).
internal abstract partial class Tests
{
    // The processors the fused tiles are proven on (two a type, in turn).
    private static readonly string[] TileGatedTargets = ["gfx90c", "gfx906", "gfx1030", "gfx1100", "gfx1201"];

    internal static void GcnDescribedTileGated(Device device)
    {
        _ = device;
        var random = new Random(57);
        var done = new List<string>();
        var registers = new SortedDictionary<string, (int Vgprs, int Lds)>(StringComparer.Ordinal);
        const int M = 70, N = 37;
        IElementType[] types = [.. BuiltInTypes.All.Types, Idrak.Abstraction.Types.I8.Type.ForRow(256)];
        int index = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            if (type.Native == NativeKind.Float32 || !GcnKernels.DescribedTileGates(plan))
            {
                continue;
            }

            // Three patterns a row and whole steps of the tile (at least three steps: the pipeline's first, middle and last).
            int k = plan.PatternValues * 3;
            while (k % GcnKernels.DescribedDepth != 0 || k < 3 * GcnKernels.DescribedDepth)
            {
                k += plan.PatternValues;
            }

            var (gateStored, _) = DescribedWeights(type, N, k, random);
            var (upStored, _) = DescribedWeights(type, N, k, random);
            var xs = new float[M * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k), rows = (M + GcnKernels.DescribedTile - 1) / GcnKernels.DescribedTile;
            bool tableFree = plan.Code.Read != HipRead.Table && plan.Scales.Concat(plan.Mins).All(f => f.Number.Read != HipRead.Table);
            var seen = new List<string>();
            foreach (int target in (int[])[index % TileGatedTargets.Length, (index + 2) % TileGatedTargets.Length])
            {
                var isa = GcnIsaVersion.Parse(TileGatedTargets[target]);
                int activation = (index + target) % GcnKernels.GatedKinds.Length;

                // The composition: each product by described_tile, then the activation's gated kernel over them.
                var tile = DescribedImage(GcnKernels.DescribedTileKernel(plan), isa);
                float[] Product(byte[] stored) => DescribedRun(tile, plan, (memory, tables) =>
                {
                    ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[M * N]);
                    return ([x, w, y, tables, M, N, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [M * N], ((N + GcnKernels.DescribedTile - 1) / GcnKernels.DescribedTile, rows));
                })[0];

                float[] gates = Product(gateStored), ups = Product(upStored);
                float[] composed = GatedOnGcn(GcnKernels.GatedKinds[activation], isa, gates, ups);
                foreach (bool narrow in (bool[])[false, true])
                {
                    var source = GcnKernels.DescribedTileGatedKernel(plan, activation, narrow);
                    var fused = DescribedImage(source, isa);
                    int columns = GcnKernels.DescribedTileGatedColumns(narrow);
                    float[] hidden = DescribedRun(fused, plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), g = memory.Map<byte>("gate", gateStored), u = memory.Map<byte>("up", upStored);
                        ulong h = memory.Map<float>("hidden", new float[M * N]);
                        return ([x, g, u, h, tables, M, N, (ulong)k, (ulong)units, (ulong)rowBytes], [h], [M * N], ((N + columns - 1) / columns, rows));
                    })[0];
                    int differ = 0, first = -1;
                    for (int i = 0; i < hidden.Length; i++)
                    {
                        bool same = BitConverter.SingleToInt32Bits(hidden[i]) == BitConverter.SingleToInt32Bits(composed[i]);
                        differ += same ? 0 : 1;
                        first = same || first >= 0 ? first : i;
                    }

                    Check(differ == 0, $"{type.Name} ({isa}): {differ} of {hidden.Length} outputs of {source.Name} differ from the composition's bits"
                                       + (first >= 0 ? $" (the first, [{first / N}, {first % N}]: {hidden[first]:R}, the composition's {composed[first]:R})" : ""));
                    Check(fused.Code.LdsBytes == GcnKernels.DescribedTileGatedLdsBytes(narrow), $"{source.Name} ({isa}): {fused.Code.LdsBytes} bytes of LDS declared");
                    if (tableFree)
                    {
                        string? late = LoadAfterDecode(source);
                        Check(late is null, $"{type.Name}: {source.Name} loads W past a decode in a wave's fetch ({late})");
                    }

                    string form = string.Create(CultureInfo.InvariantCulture, $"{(narrow ? "described_tile_gn" : "described_tile_g")} {isa}");
                    int most = registers.TryGetValue(form, out var held) ? Math.Max(held.Vgprs, fused.Code.Vgprs) : fused.Code.Vgprs;
                    registers[form] = (most, fused.Code.LdsBytes);
                    seen.Add(string.Create(CultureInfo.InvariantCulture, $"{(narrow ? "gn" : "g")}{activation} {isa} {fused.Code.Vgprs}"));
                }
            }

            done.Add($"{type.Name} ({string.Join(", ", seen)})");
            index++;
        }

        Check(done.Count >= 10, $"the fused gate/up tiles ran only {done.Count} types: {string.Join(", ", done)}");
        Console.WriteLine($"    read: {string.Join("; ", done)}");
        foreach (var (form, (vgprs, lds)) in registers)
        {
            Console.WriteLine($"    {form}: at most {vgprs} VGPRs over the types, {lds} bytes of LDS");
        }
    }

    // gated_*_f32 (`kernel`) over gate and up on the interpreter, its output under two wave orders the same bits.
    private static float[] GatedOnGcn(string kernel, GcnIsaVersion isa, float[] gate, float[] up)
    {
        int n = gate.Length;
        float[] Run(ulong seed)
        {
            var memory = new GcnMemory();
            ulong g = memory.Map<float>("gate", gate), u = memory.Map<float>("up", up), y = memory.Map<float>("y", new float[n]);
            DecodingDispatch(kernel, isa, memory, ((n + 255) / 256, 1, 1), seed, g, u, y, (ulong)n);
            return memory.Read<float>(y, n);
        }

        float[] first = Run(1), second = Run(7);
        Check(MemoryMarshal.AsBytes(first.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(second.AsSpan())), $"{kernel} ({isa}): two wave orders, other bits");
        return first;
    }
}
