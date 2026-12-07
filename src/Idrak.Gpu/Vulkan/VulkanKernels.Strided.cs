// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The copy that makes a strided view contiguous (Backend.StridedCopy, VulkanBackend.Strided.cs).
internal static partial class VulkanKernels
{
    /// <summary>Dimensions <see cref="StridedCopy"/> takes: shapes are padded at the front with 1 (stride 0) to this rank.</summary>
    public const int StridedRank = 6;

    /// <summary>
    /// y[i] = x[offset + Σ_d coordinate_d · stride_d] for every index i of the shape (<see cref="StridedRank"/> dimensions,
    /// padded in front with size 1 and stride 0) in row-major order, each element <c>bytes</c> long (1, 2, 4 or 8: a
    /// storage of floats, or one type's codes of whole bytes a value) and copied as it is. An invocation a word of y (an
    /// element of 8 bytes: an invocation an element), so no two invocations write one word; a partial last word keeps
    /// its bytes past the elements.
    /// </summary>
    internal static SpirvKernel StridedCopy(int width)
    {
        var k = new KernelBuilder("strided_copy", width);
        var (x, y) = (k.Buffer("x"), k.Buffer("y"));
        var shape = new Val[StridedRank];
        var strides = new Val[StridedRank];
        for (int d = 0; d < StridedRank; d++)
        {
            shape[d] = k.PushInt($"shape{d}");
        }

        for (int d = 0; d < StridedRank; d++)
        {
            strides[d] = k.PushInt($"stride{d}");
        }

        var (offset, bytes, n) = (k.PushInt("offset"), k.PushInt("bytes"), k.PushInt("n"));
        var u0 = k.UInt(0);

        // Element i's source element.
        Val Source(Val i)
        {
            var rest = i;
            var at = offset;
            for (int d = StridedRank - 1; d >= 0; d--)
            {
                at = at + rest % shape[d] * strides[d];
                rest = rest / shape[d];
            }

            return at;
        }

        var per = k.Select(bytes < 8, k.Int(4) / bytes, k.Int(1));
        var units = k.Select(bytes.Eq(8), n, (n * bytes + 3) / 4);
        Grid(k, units, unit =>
        {
            k.If(bytes.Eq(4), () => y[unit] = x[Source(unit)], () => k.If(bytes.Eq(8), () =>
            {
                var from = 2 * Source(unit);
                y[2 * unit] = x[from];
                y[2 * unit + 1] = x[from + 1];
            }, () =>
            {
                var word = k.Local(u0);
                var first = unit * per;
                k.If(first + per > n, () => word.V = y.UInt(unit));
                k.For(k.Int(0), per, 1, q =>
                {
                    var i = first + q;
                    k.If(i < n, () =>
                    {
                        var at = Source(i).AsUInt() * bytes.AsUInt();
                        var value = k.BitFieldUExtract(x.UInt((at >> 2).AsInt()), ((at & 3) << 3).AsInt(), bytes * 8);
                        word.V = k.BitFieldInsert(word.V, value, q * bytes * 8, bytes * 8);
                    });
                });
                y[unit] = word.V;
            }));
        });
        return k.Build();
    }
}
