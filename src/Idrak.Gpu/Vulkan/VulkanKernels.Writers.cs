// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The writers of x that round it as they write it for the stored product after them (VulkanBackend.Writers.cs): the
// gated activation's and the decoding attention's combine. Each computes and writes its outputs as its own kernel does,
// a block of 32 at a time in registers, and rounds each block as x's digits (XBlockOf: the standalone kernel's rounding).
// The norms' are their own kernels' with a format (VulkanKernels.Rows.cs).
internal static partial class VulkanKernels
{
    /// <summary>
    /// gated_activation (y = act(gate) · up) with each block of 32 outputs rounded in <paramref name="format"/>: an
    /// invocation a block over the grid in strides, its gate and up read and its outputs written 16 bytes at a time, the
    /// block's 32 outputs kept in registers and rounded there (XBlock: the standalone kernel's rounding, the same code);
    /// x's rows are <c>cols</c> values (a whole number of blocks). Bindings gate, up, y, then the digits' (XDigitBindings);
    /// push constants n, kind (as gated_activation's), cols.
    /// </summary>
    internal static SpirvKernel GatedActivationDigits(XDigitFormat format)
    {
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"gated_activation_xd{format.Digits}_c{format.Chunk}"), Block);
        var (gate, up, y) = (k.Buffer("gate"), k.Buffer("up"), k.Buffer("y"));
        var to = XDigitBindings.Declare(k, format);
        var (n, kind, cols) = (k.PushInt("n"), k.PushInt("kind"), k.PushInt("cols"));
        Grid(k, n / XDigitFormat.Block, block =>
        {
            var i0 = block * XDigitFormat.Block;
            var values = new Val[XDigitFormat.Block];
            for (int q = 0; q < XDigitFormat.Block / 4; q++)
            {
                var quad = (i0 >> 2) + q;
                var (g0, g1, g2, g3) = gate.UInt4(quad);
                var (u0, u1, u2, u3) = up.UInt4(quad);
                Val[] gates = [g0, g1, g2, g3], ups = [u0, u1, u2, u3];
                for (int e = 0; e < 4; e++)
                {
                    var (value, _) = Activation(k, gates[e].AsFloat(), kind, slope: false);
                    var (upValue, _) = UpSide(k, ups[e].AsFloat(), kind, slope: false);
                    values[4 * q + e] = value.V * upValue.V;
                }

                y.SetUInt4(quad, values[4 * q], values[4 * q + 1], values[4 * q + 2], values[4 * q + 3]);
            }

            XBlock(k, format, values, to.Digits, to.Scales, to.Sums, i0 / cols, n / cols, cols, i0 % cols, block);
        });
        return k.Build();
    }

    /// <summary>
    /// attention_combine with each block of 32 outputs rounded in <paramref name="format"/>: an invocation a block of 32
    /// outputs (dim a whole number of blocks, so a block lies in one row of the attention's outputs), each output merged
    /// as attention_combine merges it; x's rows are <c>cols</c> values. Bindings part, y, then the digits'; push constants
    /// rows, splits, dim (as attention_combine's), cols.
    /// </summary>
    internal static SpirvKernel AttentionCombineDigits(XDigitFormat format)
    {
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"attention_combine_xd{format.Digits}_c{format.Chunk}"), Block);
        var (part, y) = (k.Buffer("part"), k.Buffer("y"));
        var to = XDigitBindings.Declare(k, format);
        var (rows, splits, dim, cols) = (k.PushInt("rows"), k.PushInt("splits"), k.PushInt("dim"), k.PushInt("cols"));
        var stack = new PairwiseStack(k, 3, SplitStackEntries, (l, r) => AttentionMerge(k, l, r));
        var bits = k.FindMsb(k.Max(splits, k.Int(1)));
        var local = k.LocalArray(XDigitFormat.Block);
        var n = rows * dim;
        Grid(k, n / XDigitFormat.Block, block =>
        {
            var i0 = block * XDigitFormat.Block;
            k.For(k.Int(0), k.Int(XDigitFormat.Block), 1, q =>
            {
                var i = i0 + q;
                var (row, d) = (i / dim, i % dim);
                var stride = dim + 2;
                stack.Reset();
                k.For(k.Int(0), splits, 1, j =>
                {
                    var s = BitReversed(k, j, bits);
                    var at = (row * splits + s) * stride;
                    stack.Push(j, [part[at + dim], part[at + dim + 1], part[at + d]]);
                });
                var state = stack.Total([k.Float(0f), k.Float(0f), k.Float(0f)]);
                var v = k.Select(state[1].Eq(k.Float(0f)), k.Float(0f), state[2] / state[1]);
                y[i] = v;
                local[q] = v;
            });
            XBlockOf(k, format, local, 0, to, i0 / cols, n / cols, cols, i0 % cols);
        });
        return k.Build();
    }
}
