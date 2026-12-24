// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;

// HIP's few-row forms with their loads issued ahead (GcnKernels.Described.cs: RowsProduct's `ahead`, one row of x: a
// decoding step's) on the GCN interpreter: the plain kernel, the groups of 2 and 3 weights and the gate/up pair, each with
// its W words and x issued a block ahead and with a round's issued at once, against the same form without (the same rows,
// lanes and split): every output the same bits, under two wave orders (DescribedRun's), on each family's processor; each
// form's VGPRs and gfx90c's waves a SIMD printed.
internal abstract partial class Tests
{
    internal static void GcnDescribedAhead(Device device)
    {
        if (!FirstRun(nameof(GcnDescribedAhead)))
        {
            return;
        }

        _ = device;
        var random = new Random(59);
        string[] names = ["q4_k", "q8_0", "q4_0", "q6_k", "iq2_xs", "bfloat16"];
        IElementType[] types = [.. BuiltInTypes.All.Types.Where(t => names.Contains(t.Name)), Idrak.Abstraction.Types.I8.Type.ForRow(1024)];
        Check(types.Length == names.Length + 1, $"only {types.Length - 1} of the types {string.Join(", ", names)}");
        int[] widths = [37, 19, 5];
        var done = new List<string>();
        var registers = new List<string>();
        int target = 0, rounds = 0;
        foreach (var type in types)
        {
            var plan = HipTypePlan.Of(type.Description);
            Check(plan.Readable, $"{type.Name}: {plan.Reason}");

            // Five patterns a row (rounds past the first, a last one with lanes past the row's patterns); a periodic plan its row.
            int k = plan.Periodic ? plan.UnitValues : plan.PatternValues * 5, units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k);
            byte[][] weights = [DescribedWeights(type, widths[0], k, random).Stored, DescribedWeights(type, widths[1], k, random).Stored,
                DescribedWeights(type, widths[2], k, random).Stored, DescribedWeights(type, widths[0], k, random).Stored];
            var xs = new float[k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            // 16 and 64 lanes a row; a lane a pattern and every split the type allows at them.
            foreach (int lanes in (int[])[16, 64])
            {
                int perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
                int[] splits = [1, .. GcnKernels.DescribedSplits.ToArray().Where(split => GcnKernels.DescribedSplitOffered(plan, lanes, split))];
                foreach (int split in splits)
                {
                    var isa = GcnIsaVersion.Parse(DescribedTargets[target++ % DescribedTargets.Length]);
                    string where = $"{type.Name} ({isa}, {lanes} lanes, a pattern among {split})";
                    float[][] Rows(int ahead, int j, int n) => DescribedRun(DescribedImage(GcnKernels.DescribedRowsKernel(plan, 1, lanes, split, ahead), isa), plan, (memory, tables) =>
                    {
                        ulong x = memory.Map<float>("x", xs), w = memory.Map<byte>("w", weights[j]), y = memory.Map<float>("y", new float[n]);
                        return ([x, w, y, tables, 1, (ulong)n, (ulong)k, (ulong)units, (ulong)rowBytes], [y], [n], ((n + perBlock - 1) / perBlock, 1));
                    });

                    float[][] Many(int ahead, int products)
                    {
                        int b1 = (widths[0] + perBlock - 1) / perBlock, b2 = b1 + (widths[1] + perBlock - 1) / perBlock;
                        int blocks = products == 3 ? b2 + (widths[2] + perBlock - 1) / perBlock : b2;
                        return DescribedRun(DescribedImage(GcnKernels.DescribedManyKernel(plan, 1, lanes, products, split, ahead), isa), plan, (memory, tables) =>
                        {
                            ulong x = memory.Map<float>("x", xs);
                            ulong[] w = [.. Enumerable.Range(0, 3).Select(j => memory.Map<byte>($"w{j}", weights[j]))];
                            ulong[] y = [.. Enumerable.Range(0, 3).Select(j => memory.Map<float>($"y{j}", new float[widths[j]]))];
                            return ([x, w[0], w[1], w[2], y[0], y[1], y[2], y[0], tables, 1, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)widths[0], (ulong)widths[1],
                                (ulong)widths[2], (ulong)b1, (ulong)b2], y, [.. widths], (blocks, 1));
                        });
                    }

                    float[][] Gated(int ahead, int activation)
                    {
                        int n = widths[0];
                        return DescribedRun(DescribedImage(GcnKernels.DescribedGatedKernel(plan, 1, lanes, activation, split, ahead), isa), plan, (memory, tables) =>
                        {
                            ulong x = memory.Map<float>("x", xs), gate = memory.Map<byte>("gate", weights[0]), up = memory.Map<byte>("up", weights[3]);
                            ulong yg = memory.Map<float>("yg", new float[n]), yu = memory.Map<float>("yu", new float[n]), hidden = memory.Map<float>("hidden", new float[n]);
                            return ([x, gate, up, up, yg, yu, yu, hidden, tables, 1, (ulong)k, (ulong)units, (ulong)rowBytes, (ulong)n, (ulong)n, (ulong)n, 0, 0], [yg, yu, hidden],
                                [n, n, n], ((n + perBlock - 1) / perBlock, 1));
                        });
                    }

                    static bool Same(float[][] a, float[][] b) =>
                        a.Length == b.Length && a.Zip(b).All(p => MemoryMarshal.AsBytes(p.First.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(p.Second.AsSpan())));

                    float[][] rows = Rows(0, 0, widths[0]), many2 = Many(0, 2), many3 = Many(0, 3), gated = Gated(0, 0), gated3 = Gated(0, 3);
                    foreach (int ahead in (int[])[GcnKernels.RowsAheadBlock, GcnKernels.RowsAheadRound])
                    {
                        string form = ahead == GcnKernels.RowsAheadRound ? "a round's loads at once" : "a block ahead";
                        if (!GcnKernels.DescribedRowsAheadOffered(plan, 1, split, ahead))
                        {
                            Check(ahead == GcnKernels.RowsAheadRound, $"{where}: {form} not offered");
                            continue;
                        }

                        rounds += ahead == GcnKernels.RowsAheadRound ? 1 : 0;
                        Check(Same(Rows(ahead, 0, widths[0]), rows), $"{where}, {form}: the few-row kernel's outputs are not the bits without");
                        Check(Same(Many(ahead, 2), many2), $"{where}, {form}: the group of 2's outputs are not the bits without");
                        Check(Same(Many(ahead, 3), many3), $"{where}, {form}: the group of 3's outputs are not the bits without");
                        Check(Same(Gated(ahead, 0), gated) && Same(Gated(ahead, 3), gated3), $"{where}, {form}: the gate/up pair's gate, up and act(gate) · up are not the bits without");
                    }

                    done.Add(where);
                    if (type.Name is "q4_k" or "q8_0" && lanes == 64)
                    {
                        // gfx90c's VGPRs and waves a SIMD of each form (256 VGPRs a lane of a SIMD, at most 10 waves).
                        var gfx90c = GcnIsaVersion.Parse("gfx90c");
                        string Waves(GcnKernelSource source)
                        {
                            int vgprs = DescribedImage(source, gfx90c).Code.Vgprs;
                            return string.Create(CultureInfo.InvariantCulture, $"{vgprs}/{Math.Min(10, 256 / ((vgprs + 3) / 4 * 4))}");
                        }

                        string Forms(Func<int, GcnKernelSource> make) => string.Join(" ", new[] { 0, GcnKernels.RowsAheadBlock, GcnKernels.RowsAheadRound }
                            .Where(a => a == 0 || GcnKernels.DescribedRowsAheadOffered(plan, 1, split, a)).Select(a => Waves(make(a))));
                        registers.Add(string.Create(CultureInfo.InvariantCulture,
                            $"{type.Name} l{lanes} s{split}: rows {Forms(a => GcnKernels.DescribedRowsKernel(plan, 1, lanes, split, a))}, many3 {Forms(a => GcnKernels.DescribedManyKernel(plan, 1, lanes, 3, split, a))}, gated0 {Forms(a => GcnKernels.DescribedGatedKernel(plan, 1, lanes, 0, split, a))}"));
                    }
                }
            }
        }

        Check(rounds >= 5, $"a round's loads at once was offered only {rounds} times");
        Console.WriteLine($"    the same bits: {string.Join("; ", done)}");
        Console.WriteLine($"    gfx90c VGPRs/waves a SIMD, as needed / a block ahead / a round at once: {string.Join("; ", registers)}");
    }
}
