// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction.Devices.Cpu;

// The inner loops of the stored products: rows of stored weights turned into the columns a product reads.
internal sealed partial class CpuBackend
{
    private const int PartOutputs = 16;                                     // outputs MultiplyAsWidened sums at once: two vectors, their sums in flight together

    // The widened values of a row MultiplyAsWidened holds at a time: with every output's, half of a core's first cache.
    private static int PartColumns(int unit)
    {
        int fit = Math.Max(256, (int)(Math.Max(16 << 10, CpuInfo.Current.L1) / 2 / sizeof(float) / PartOutputs));
        return Math.Max(unit, fit / unit * unit);
    }

    // The rows of x multiplied by a part while it is held: their inputs for it within a sixteenth of a core's second cache.
    // The next rows widen the part again, which costs less than reading them from further away.
    private static int RowsAtOnce(int part) => (int)Math.Clamp(CpuInfo.Current.L2 / 16L / (part * sizeof(float)), 8, 1 << 10);

    // Whether the stored rows are multiplied as they are widened; else a tile's panel goes to CpuMatMul.
    private static bool MultipliesAsWidened => Fma.IsSupported && Avx2.IsSupported;

    // Columns [j0, j0 + columns) of y = x · W: a part of 16 stored rows widened at a time and multiplied while it is in the
    // first cache, never written out as a panel. Each output is one FMA chain over k from zero, as every product of
    // CpuMatMul, so the same bits.
    private static void MultiplyAsWidened(StoredRows rows, float[] x, float[] y, int m, int n, int k, int j0, int columns)
    {
        int part = PartColumns(rows.ColumnUnit), several = Math.Min(m, RowsAtOnce(part));
        float[] widened = ArrayPool<float>.Shared.Rent(PartOutputs * part), held = ArrayPool<float>.Shared.Rent(several * PartOutputs);
        try
        {
            for (int first = 0; first < m; first += several)
            {
                int count = Math.Min(several, m - first);
                for (int j = 0; j < columns; j += PartOutputs)
                {
                    MultiplyOutputs(rows, x, y, first, count, n, k, j0 + j, Math.Min(PartOutputs, columns - j), part, widened, held.AsSpan(0, count * PartOutputs));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(widened);
            ArrayPool<float>.Shared.Return(held);
        }
    }

    // Outputs j .. j + outputs (at most 16) of rows first .. first + m.
    private static void MultiplyOutputs(StoredRows rows, float[] x, float[] y, int first, int m, int n, int k, int j, int outputs, int part, float[] widened, Span<float> sums)
    {
        int lanes = Vector256<float>.Count;
        widened.AsSpan(outputs * part, (PartOutputs - outputs) * part).Clear();
        sums.Clear();
        _ = x[checked((first + m) * k - 1)];                               // the rows are inside x
        for (int p0 = 0; p0 < k; p0 += part)
        {
            int count = Math.Min(part, k - p0);
            for (int r = 0; r < outputs; r++)
            {
                rows.WidenPart(j + r, p0, widened.AsSpan(r * part, count));
            }

            ref float w = ref MemoryMarshal.GetArrayDataReference(widened);
            ref float inputs = ref x[first * k + p0];
            ref float sum = ref MemoryMarshal.GetReference(sums);
            int p = 0;
            for (; p <= count - lanes; p += lanes)
            {
                AddColumns(ref Unsafe.Add(ref w, p), part, ref Unsafe.Add(ref inputs, p), k, ref sum, m);
                AddColumns(ref Unsafe.Add(ref w, lanes * part + p), part, ref Unsafe.Add(ref inputs, p), k, ref Unsafe.Add(ref sum, lanes), m);
            }

            for (; p < count; p++)
            {
                for (int i = 0; i < m; i++)
                {
                    float value = Unsafe.Add(ref inputs, (nint)i * k + p);
                    for (int r = 0; r < outputs; r++)
                    {
                        ref float at = ref sums[i * PartOutputs + r];
                        at = MathF.FusedMultiplyAdd(value, widened[r * part + p], at);
                    }
                }
            }
        }

        for (int i = 0; i < m; i++)
        {
            sums.Slice(i * PartOutputs, outputs).CopyTo(y.AsSpan((first + i) * n + j, outputs));
        }
    }

    // sums[i, 0..8) += x[i, 0..8) · the 8 × 8 values of 8 rows `stride` apart, one input after another.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddColumns(ref float rows, int stride, ref float x, int k, ref float sums, int m)
    {
        Transpose8(ref rows, stride, out var c0, out var c1, out var c2, out var c3, out var c4, out var c5, out var c6, out var c7);
        for (int i = 0; i < m; i++)
        {
            ref float to = ref Unsafe.Add(ref sums, i * PartOutputs);
            ref float from = ref Unsafe.Add(ref x, (nint)i * k);
            var sum = Vector256.LoadUnsafe(ref to);
            sum = Fma.MultiplyAdd(Vector256.Create(from), c0, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 1)), c1, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 2)), c2, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 3)), c3, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 4)), c4, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 5)), c5, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 6)), c6, sum);
            sum = Fma.MultiplyAdd(Vector256.Create(Unsafe.Add(ref from, 7)), c7, sum);
            sum.StoreUnsafe(ref to);
        }
    }

    // 8 rows of 8 values, `stride` apart, as their 8 columns.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose8(ref float rows, int stride, out Vector256<float> c0, out Vector256<float> c1, out Vector256<float> c2, out Vector256<float> c3,
        out Vector256<float> c4, out Vector256<float> c5, out Vector256<float> c6, out Vector256<float> c7)
    {
        // Rows r and r + 4 loaded as halves of one vector, so only in-half shuffles are left.
        Vector256<float> a0 = Halves(ref rows, 0, 4, stride, 0), a1 = Halves(ref rows, 1, 5, stride, 0), a2 = Halves(ref rows, 2, 6, stride, 0), a3 = Halves(ref rows, 3, 7, stride, 0);
        Vector256<float> b0 = Halves(ref rows, 0, 4, stride, 4), b1 = Halves(ref rows, 1, 5, stride, 4), b2 = Halves(ref rows, 2, 6, stride, 4), b3 = Halves(ref rows, 3, 7, stride, 4);
        Quarter(a0, a1, a2, a3, out c0, out c1, out c2, out c3);
        Quarter(b0, b1, b2, b3, out c4, out c5, out c6, out c7);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Halves(ref float rows, int low, int high, int stride, int at) =>
            Vector256.Create(Vector128.LoadUnsafe(ref rows, (nuint)(low * stride + at)), Vector128.LoadUnsafe(ref rows, (nuint)(high * stride + at)));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Quarter(Vector256<float> r0, Vector256<float> r1, Vector256<float> r2, Vector256<float> r3,
            out Vector256<float> c0, out Vector256<float> c1, out Vector256<float> c2, out Vector256<float> c3)
        {
            Vector256<double> l01 = Avx.UnpackLow(r0, r1).AsDouble(), h01 = Avx.UnpackHigh(r0, r1).AsDouble();
            Vector256<double> l23 = Avx.UnpackLow(r2, r3).AsDouble(), h23 = Avx.UnpackHigh(r2, r3).AsDouble();
            c0 = Avx.UnpackLow(l01, l23).AsSingle();
            c1 = Avx.UnpackHigh(l01, l23).AsSingle();
            c2 = Avx.UnpackLow(h01, h23).AsSingle();
            c3 = Avx.UnpackHigh(h01, h23).AsSingle();
        }
    }

    // to[c · toStride + r] = from[r · fromStride + c]: 8 rows at a time, each 8 × 8 values in registers.
    private static void TransposeRows(ReadOnlySpan<float> from, int fromStride, Span<float> to, int toStride, int rows, int columns)
    {
        int r = 0;
        if (Avx.IsSupported && rows >= 8 && columns >= 8)
        {
            _ = from[(rows - 1) * fromStride + columns - 1];               // the whole matrices are inside the spans
            _ = to[(columns - 1) * toStride + rows - 1];
            ref float source = ref MemoryMarshal.GetReference(from), target = ref MemoryMarshal.GetReference(to);
            for (; r <= rows - 8; r += 8)
            {
                int c = 0;
                for (; c <= columns - 8; c += 8)
                {
                    Transpose8(ref Unsafe.Add(ref source, (nint)r * fromStride + c), fromStride, out var c0, out var c1, out var c2, out var c3, out var c4, out var c5, out var c6, out var c7);
                    ref float at = ref Unsafe.Add(ref target, (nint)c * toStride + r);
                    c0.StoreUnsafe(ref at);
                    c1.StoreUnsafe(ref at, (nuint)toStride);
                    c2.StoreUnsafe(ref at, (nuint)(2 * toStride));
                    c3.StoreUnsafe(ref at, (nuint)(3 * toStride));
                    c4.StoreUnsafe(ref at, (nuint)(4 * toStride));
                    c5.StoreUnsafe(ref at, (nuint)(5 * toStride));
                    c6.StoreUnsafe(ref at, (nuint)(6 * toStride));
                    c7.StoreUnsafe(ref at, (nuint)(7 * toStride));
                }

                for (; c < columns; c++)
                {
                    for (int q = r; q < r + 8; q++)
                    {
                        to[c * toStride + q] = from[q * fromStride + c];
                    }
                }
            }
        }

        for (; r < rows; r++)
        {
            for (int c = 0; c < columns; c++)
            {
                to[c * toStride + r] = from[r * fromStride + c];
            }
        }
    }
}
