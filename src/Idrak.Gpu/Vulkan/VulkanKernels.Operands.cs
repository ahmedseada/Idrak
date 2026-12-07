// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The element-wise kernels whose second operand may be kept as stored (a bias, a group's scale and shift, a recurrent
// product's B): one generator each, the operand's read its parameter (GainRead: float32 words for the catalog's kernels,
// else the type's reader in registers, never a wider copy). Each output is the float32 kernel's own expression on the
// operand's value, so a stored operand gives its float32 values' bits.
internal static partial class VulkanKernels
{
    /// <summary>c[r, j] = a[r, j] + v[j] over n = rows · cols elements; v float32 words (<paramref name="reader"/> null) or the reader's type.</summary>
    internal static SpirvKernel AddRowVector(string name, VulkanReader? reader)
    {
        var k = new KernelBuilder(name, Block);
        var (a, v, c) = (k.Buffer("a"), k.Buffer("v"), k.Buffer("c"));
        var (n, cols) = (k.PushInt("n"), k.PushInt("cols"));
        GainRead.Of(k, reader).RowVector(v, n, cols, (count, body) => Grid(k, count, body), (i, value) => c[i] = a[i] + value());
        return k.Build();
    }

    /// <summary>y[i] = gelu(x[i] + bias[i % cols]); the bias as <see cref="AddRowVector"/>'s v.</summary>
    internal static SpirvKernel BiasGelu(string name, VulkanReader? reader)
    {
        var k = new KernelBuilder(name, Block);
        var (x, bias, y) = (k.Buffer("x"), k.Buffer("bias"), k.Buffer("y"));
        var (n, cols) = (k.PushInt("n"), k.PushInt("cols"));
        GainRead.Of(k, reader).RowVector(bias, n, cols, (count, body) => Grid(k, count, body), (i, value) => y[i] = Gelu(k, x[i] + value()));
        return k.Build();
    }

    /// <summary>
    /// y (+)= x · scale[g] + shift[g]; flags bit 0: a scale (else 1), bit 1: a shift (else 0), bit 2: accumulate. The scale
    /// and the shift float32 words, or (<paramref name="stored"/> bit 0: the scale, bit 1: the shift) the reader's type of one
    /// value a unit, read a value at a time.
    /// </summary>
    internal static SpirvKernel GroupScaleShift(string name, VulkanReader? reader, int stored)
    {
        var k = new KernelBuilder(name, Block);
        var (x, scale, shift, y) = (k.Buffer("x"), k.Buffer("scale"), k.Buffer("shift"), k.Buffer("y"));
        var (n, groups, inner, flags) = (k.PushInt("n"), k.PushInt("groups"), k.PushInt("inner"), k.PushInt("flags"));
        var read = GainRead.Of(k, reader);
        var (scaled, shifted, accumulate) = ((flags & 1).Ne(0), (flags & 2).Ne(0), (flags & 4).Ne(0));
        Grid(k, n, i =>
        {
            var g = i / inner % groups;
            var sc = k.Local(1f);
            var sh = k.Local(0f);
            k.If(scaled, () => sc.V = (stored & 1) != 0 ? read.Element(scale, g) : scale[g]);
            k.If(shifted, () => sh.V = (stored & 2) != 0 ? read.Element(shift, g) : shift[g]);
            var v = k.Fma(x[i], sc.V, sh.V);
            k.If(accumulate, () => y[i] = y[i] + v, () => y[i] = v);
        });
        return k.Build();
    }

    /// <summary>
    /// c = a · op(B) (beta 0) or + beta · c, a [m, k] untransposed, B [k, n] (transB: [n, k]) kept as the reader's type of
    /// one value a unit, read a value at a time: an invocation an output (batch · m · n over the grid), its k terms added in
    /// order by fused multiply-adds from +0, as every float32 product's lane but the cooperative one adds them.
    /// </summary>
    internal static SpirvKernel StoredBatchedMatMul(string name, VulkanReader reader)
    {
        var k = new KernelBuilder(name, Block);
        var (a, b, c) = (k.Buffer("a"), k.Buffer("b"), k.Buffer("c"));
        var (batch, m, n, depth) = (k.PushInt("batch"), k.PushInt("m"), k.PushInt("n"), k.PushInt("k"));
        var (transB, beta) = (k.PushInt("transB"), k.PushFloat("beta"));
        var read = GainRead.Of(k, reader);
        var tb = transB.Ne(0);
        Grid(k, batch * m * n, o =>
        {
            var col = o % n;
            var bi = o / (m * n);
            var row = o / n - bi * m;
            var aBase = (bi * m + row) * depth;
            var bBase = bi * depth * n;
            var acc = k.Local(0f);
            k.For(k.Int(0), depth, 1, kk => acc.V = k.Fma(a[aBase + kk], read.Element(b, bBase + k.Select(tb, col * depth + kk, kk * n + col)), acc.V));
            k.If(beta.Eq(0), () => c[o] = acc.V, () => c[o] = k.Fma(beta, c[o], acc.V));
        });
        return k.Build();
    }
}
