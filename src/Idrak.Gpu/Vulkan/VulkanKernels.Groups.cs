// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// SPIR-V for the operations over groups of values side by side in a row (Backend.Groups.cs), as CUDA's
// (PtxKernels.Groups.cs): one dispatch each, every product and sum rounded as the element-wise kernels round it and in
// their order.
internal static partial class VulkanKernels
{
    // Groups an invocation of gated_group_sum loads together, before any of them is added (rule 80).
    private const int GroupLoads = 4;

    private static IEnumerable<(string Name, Func<SpirvKernel> Build)> GroupKernels()
    {
        // y = x · inv · (gain[row % groups] + offset) per row, inv = 1 / sqrt(mean(x²) + eps): rms_norm, then the gain.
        foreach (bool narrow in new[] { false, true })
        {
            string name = narrow ? "rms_norm_groups_narrow" : "rms_norm_groups";
            yield return (name, () =>
            {
                var k = new KernelBuilder(name, Block);
                var (x, gain, y) = (k.Buffer("x"), k.Buffer("gain"), k.Buffer("y"));
                var (rows, groups, cols, eps, offset) = (k.PushInt("rows"), k.PushInt("groups"), k.PushInt("cols"), k.PushFloat("eps"), k.PushFloat("offset"));
                var w = new RowWork(k, narrow);
                w.Each(rows, r =>
                {
                    var o = r * cols;
                    var own = r % groups * cols;
                    var sum = w.RowSumOfSquares(cols, j => x[o + j]);
                    var scale = 1f / k.Sqrt(k.DivRounded(sum, cols.ToFloat()) + eps);
                    w.Columns(cols, j => y[o + j] = k.Fma(k.MulRounded(x[o + j], scale), k.AddRounded(gain[own + j], offset), k.Float(0f)));
                });
                return k.Build();
            });
        }

        // y = v · sigmoid(v), v = scale · x as affine rounds it.
        yield return ("silu_scaled", () =>
        {
            var k = new KernelBuilder("silu_scaled", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var (n, scale) = (k.PushInt("n"), k.PushFloat("scale"));
            Grid(k, n, i =>
            {
                var v = k.Fma(x[i], scale, k.Float(0f));
                y[i] = k.MulRounded(v, Sigmoid(k, v));
            });
            return k.Build();
        });

        // One invocation per output value. A pass reads the gates and values of GroupLoads groups; past the last group it
        // reads the last again and adds zero, which changes no sum.
        yield return ("gated_group_sum", () =>
        {
            var k = new KernelBuilder("gated_group_sum", Block);
            var (x, gates, y) = (k.Buffer("x"), k.Buffer("gates"), k.Buffer("y"));
            var (n, groups, inner, scale) = (k.PushInt("n"), k.PushInt("groups"), k.PushInt("inner"), k.PushFloat("scale"));
            Grid(k, n, idx =>
            {
                var (first, i) = (idx / inner * groups, idx % inner);
                var sum = k.Local(0f);
                k.For(k.Int(0), groups, GroupLoads, from =>
                {
                    var loaded = new (Val Value, Val Gate)[GroupLoads];
                    for (int g = 0; g < GroupLoads; g++)
                    {
                        var at = (first + k.Min(from + g, groups - 1)) * inner + i;
                        loaded[g] = (x[at], gates[at]);
                    }

                    for (int g = 0; g < GroupLoads; g++)
                    {
                        var part = k.MulRounded(Sigmoid(k, loaded[g].Gate), loaded[g].Value);
                        sum.V = k.AddRounded(sum.V, k.Select(from + g < groups, part, k.Float(0f)));
                    }
                });
                y[idx] = k.MulRounded(scale, sum.V);
            });
            return k.Build();
        });

        // One invocation per output value: x + added · share, share = gain · sigmoid(scale · gate).
        yield return ("add_gated_groups", () =>
        {
            var k = new KernelBuilder("add_gated_groups", Block);
            var (x, added, gates, y) = (k.Buffer("x"), k.Buffer("added"), k.Buffer("gates"), k.Buffer("y"));
            var (n, groups, inner, scale, gain) = (k.PushInt("n"), k.PushInt("groups"), k.PushInt("inner"), k.PushFloat("scale"), k.PushFloat("gain"));
            Grid(k, n, idx =>
            {
                var (group, i) = (idx / inner, idx % inner);
                var (held, more, gate) = (x[idx], added[group / groups * inner + i], gates[group]);
                var share = k.Fma(Sigmoid(k, k.Fma(gate, scale, k.Float(0f))), gain, k.Float(0f));
                y[idx] = k.AddRounded(held, k.Fma(more, share, k.Float(0f)));
            });
            return k.Build();
        });
    }
}
