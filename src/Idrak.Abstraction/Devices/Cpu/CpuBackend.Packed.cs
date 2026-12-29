// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices.Cpu;

// Packed weights (int8, int4, bfloat16, float16: [k rows, n columns], each row's columns packed into words) by any number of
// rows, and g · Wᵀ, on the CPU without a float32 copy of them: the scheme of the weights kept in their file's format
// (CpuBackend.Stored.cs). A tile of outputs (of inputs, for the gradient) is widened into a pooled panel and multiplied by
// CpuMatMul, whose every path computes each element as one FMA chain over the summed side, so every element is the float32
// product's over the expanded weights, bit for bit, and each thread holds only its tile.
internal sealed partial class CpuBackend : IPackedProducts
{
    bool IPackedProducts.PackedMatMul(IPackedWeight weight, Storage x, Storage y, int m)
    {
        if (PackedWords.Of(weight) is not { } words)
        {
            return false;
        }

        PackedProduct(words, D(x), D(y), m, weight.Columns, weight.Rows);
        return true;
    }

    bool IPackedProducts.PackedMatMulTransposed(IPackedWeight weight, Storage g, Storage dx, int m, float beta, Storage? dt, Storage? a, int rank)
    {
        if (dt is not null || PackedWords.Of(weight) is not { } words)
        {
            return false;
        }

        PackedProductTransposed(words, D(g), D(dx), m, weight.Columns, weight.Rows, beta);
        return true;
    }

    public override void Float16MatMulKernel(Storage x, Storage packed, Storage y, int m, int n, int k) =>
        PackedProduct(new PackedWords(PackedKind.Float16, D(packed), null, n), D(x), D(y), m, n, k);

    // y [m, n] = x [m, k] · W a tile of outputs at a time.
    private static void PackedProduct(PackedWords words, float[] xv, float[] yv, int m, int n, int k)
    {
        if (m == 0 || n == 0)
        {
            return;
        }

        if (k == 0)
        {
            yv.AsSpan(0, m * n).Clear();
            return;
        }

        // By tiles each thread reads all of x, as one product all of W: from about four outputs a row on, tiles are the faster.
        if (4L * m >= n && OneTileAThread(n, k, out _))
        {
            WidenedProduct(words, xv, yv, m, n, k);
            return;
        }

        // Whole words of every format, and whole pairs of vectors, in every tile but the last.
        int unit = Math.Max(8, 2 * Vector<float>.Count), tile = (TileOf(n, k) + unit - 1) / unit * unit, tiles = (n + tile - 1) / tile;
        bool split = CpuMatMul.SplitsK(m, n, k);                            // decided on the whole product, never a tile's
        if (tiles == 1 || split)
        {
            var how = split ? TileProduct.SplitK : TileProduct.Together;
            for (int t = 0; t < tiles; t++)
            {
                PackedTile(words, xv, yv, m, n, k, t * tile, Math.Min(tile, n - t * tile), how);
            }

            return;
        }

        Parallel.For(0, tiles, ComputeResources.ParallelOptions, t => PackedTile(words, xv, yv, m, n, k, t * tile, Math.Min(tile, n - t * tile), TileProduct.OneThread));
    }

    // The outputs (inputs, for the gradient) a tile covers, of n, each of k values. A tile reads the other operand whole, so
    // the fewest that occupy every thread are the fastest while one's panel stays in a core's L2 (a narrow layer's). A wider
    // one takes the tiles of the weights kept in their file's format.
    private static int TileOf(int n, int k) => OneTileAThread(n, k, out int each) ? Math.Max(each, Math.Min(n, 2 * Vector<float>.Count)) : StoredTile(n, k);

    // Whether every thread can take one tile of n within its L2 (measured, CpuInfo), and the lines of such a tile. Together
    // they hold the whole weight, so only one that is no more than a piece (ComputeResources.WeightPieceBytes) is cut so.
    private static bool OneTileAThread(int n, int k, out int each)
    {
        int threads = ComputeResources.MaxCpuThreads;
        each = (int)(((long)n + threads - 1) / threads);
        return 8L * each * k <= CpuInfo.Current.L2 && (long)n * k * sizeof(float) <= ComputeResources.WeightPieceBytes;
    }

    // The narrow layer's product with many rows for its outputs: the weight widened once, on every thread, and multiplied as
    // one float32 product, which shares the rows out too. It holds what the threads' tiles hold together, no more.
    private static void WidenedProduct(PackedWords words, float[] xv, float[] yv, int m, int n, int k)
    {
        float[] panel = ArrayPool<float>.Shared.Rent(checked(k * n));
        try
        {
            HostParallel.For(k, Math.Max(1, CpuTuning.ParallelElements / n), (first, last) =>
            {
                for (int p = first; p < last; p++)
                {
                    words.Widen(p, 0, panel.AsSpan(p * n, n));
                }
            });
            CpuMatMul.Multiply(xv, 0, panel, 0, yv, 0, m, n, k, false, false, 0f);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
        }
    }

    // Columns [j0, j0 + columns) of y = x · W: the [k, columns] panel widened row by row, as the product reads it.
    private static void PackedTile(PackedWords words, float[] x, float[] y, int m, int n, int k, int j0, int columns, TileProduct how)
    {
        float[] panel = ArrayPool<float>.Shared.Rent(checked(k * columns));
        float[] c = ArrayPool<float>.Shared.Rent(checked(m * columns));
        try
        {
            for (int p = 0; p < k; p++)
            {
                words.Widen(p, j0, panel.AsSpan(p * columns, columns));
            }

            Multiply(x, panel, c, m, columns, k, transposed: false, 0f, how);
            for (int i = 0; i < m; i++)
            {
                c.AsSpan(i * columns, columns).CopyTo(y.AsSpan(i * n + j0, columns));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
            ArrayPool<float>.Shared.Return(c);
        }
    }

    // dx [m, k] = beta · dx + g [m, n] · Wᵀ a tile of inputs at a time: whole rows of W, summed over all their columns.
    private static void PackedProductTransposed(PackedWords words, float[] gv, float[] dv, int m, int n, int k, float beta)
    {
        if (m == 0 || k == 0)
        {
            return;
        }

        if (n == 0)
        {
            Scale(dv.AsSpan(0, m * k), beta);
            return;
        }

        int unit = 2 * Vector<float>.Count, tile = (TileOf(k, n) + unit - 1) / unit * unit, tiles = (k + tile - 1) / tile;
        bool split = CpuMatMul.SplitsK(m, k, n);
        if (tiles == 1 || split)
        {
            var how = split ? TileProduct.SplitK : TileProduct.Together;
            for (int t = 0; t < tiles; t++)
            {
                PackedTileTransposed(words, gv, dv, m, n, k, t * tile, Math.Min(tile, k - t * tile), beta, how);
            }

            return;
        }

        Parallel.For(0, tiles, ComputeResources.ParallelOptions, t => PackedTileTransposed(words, gv, dv, m, n, k, t * tile, Math.Min(tile, k - t * tile), beta, TileProduct.OneThread));

        static void Scale(Span<float> values, float beta)
        {
            for (int i = 0; i < values.Length && beta != 1f; i++)
            {
                values[i] = beta == 0f ? 0f : values[i] * beta;
            }
        }
    }

    // Columns [p0, p0 + columns) of dx: the tile's rows widened into [columns, n], the operand as the float32 product's
    // transposed B lies, which it reads in place for few rows and turns once for more.
    private static void PackedTileTransposed(PackedWords words, float[] g, float[] dx, int m, int n, int k, int p0, int columns, float beta, TileProduct how)
    {
        float[] panel = ArrayPool<float>.Shared.Rent(checked(columns * n));
        float[] c = ArrayPool<float>.Shared.Rent(checked(m * columns));
        try
        {
            for (int p = 0; p < columns; p++)
            {
                words.Widen(p0 + p, 0, panel.AsSpan(p * n, n));
            }

            for (int i = 0; i < m && beta != 0f; i++)
            {
                dx.AsSpan(i * k + p0, columns).CopyTo(c.AsSpan(i * columns, columns));
            }

            Multiply(g, panel, c, m, columns, n, transposed: true, beta, how);
            for (int i = 0; i < m; i++)
            {
                c.AsSpan(i * columns, columns).CopyTo(dx.AsSpan(i * k + p0, columns));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(panel);
            ArrayPool<float>.Shared.Return(c);
        }
    }

    // A tile's product as `how` says: c [m, n] = beta · c + a [m, k] · b, b [k, n] or, transposed, [n, k].
    private static void Multiply(float[] a, float[] b, float[] c, int m, int n, int k, bool transposed, float beta, TileProduct how)
    {
        switch (how)
        {
            case TileProduct.SplitK:
                CpuMatMul.SplitK(a, 0, b, 0, c, 0, m, n, k, false, transposed, beta, ComputeResources.CpuProductKChunk);
                break;
            case TileProduct.Together:
                CpuMatMul.Unsplit(a, 0, b, 0, c, 0, m, n, k, false, transposed, beta);
                break;
            default:
                CpuMatMul.Multiply(a, 0, b, 0, c, 0, m, n, k, false, transposed, beta, long.MaxValue, OneThread);
                break;
        }
    }

    private enum PackedKind : byte
    {
        Int8,
        Int4,
        BFloat16,
        Float16,
    }

    // A packed weight's words and how a part of a row is widened to float32: the values the format's Dequantize gives.
    private readonly struct PackedWords(PackedKind kind, float[] packed, float[]? scales, int columns)
    {
        // The weight's words, or null for a format that is not one of the library's.
        public static PackedWords? Of(IPackedWeight weight) => weight switch
        {
            IKernelPackedWeight { Format: PackedFormat.Int8, ScaleValues: { } scales } w => new PackedWords(PackedKind.Int8, D(w.PackedValues.Storage), D(scales.Storage), w.Columns),
            IKernelPackedWeight { Format: PackedFormat.Int4, ScaleValues: { } scales } w => new PackedWords(PackedKind.Int4, D(w.PackedValues.Storage), D(scales.Storage), w.Columns),
            IKernelPackedWeight { Format: PackedFormat.BFloat16 } w => new PackedWords(PackedKind.BFloat16, D(w.PackedValues.Storage), null, w.Columns),
            Float16Weight w => new PackedWords(PackedKind.Float16, D(w.Packed.Storage), null, w.Columns),
            _ => null,
        };

        // Columns [first, first + values.Length) of a row (int4's `first` on a word).
        public void Widen(int row, int first, Span<float> values)
        {
            switch (kind)
            {
                case PackedKind.Int8:
                {
                    int stride = (columns + 3) / 4 * 4;
                    WidenInt8(MemoryMarshal.Cast<float, sbyte>(packed.AsSpan()).Slice(checked(row * stride + first), values.Length), scales.AsSpan(first, values.Length), values);
                    break;
                }

                case PackedKind.Int4:
                {
                    int words = (columns + 7) / 8;
                    WidenInt4(MemoryMarshal.Cast<float, uint>(packed.AsSpan()).Slice(checked(row * words + first / 8), (values.Length + 7) / 8),
                        scales.AsSpan(checked(row / Int4Weight.GroupSize * words * 8 + first), values.Length), values);
                    break;
                }

                default:
                {
                    int stride = (columns + 1) / 2 * 2;
                    var halves = MemoryMarshal.Cast<float, ushort>(packed.AsSpan()).Slice(checked(row * stride + first), values.Length);
                    if (kind == PackedKind.BFloat16)
                    {
                        HalfFloats.WidenBFloat16(halves, values);
                    }
                    else
                    {
                        HalfFloats.WidenFloat16(halves, values);
                    }

                    break;
                }
            }
        }
    }

    // values[j] = bytes[j] · scales[j].
    private static void WidenInt8(ReadOnlySpan<sbyte> bytes, ReadOnlySpan<float> scales, Span<float> values)
    {
        int j = 0, w = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && ComputeResources.CpuVectors != CpuVectorPaths.Scalar)
        {
            ref sbyte b = ref MemoryMarshal.GetReference(bytes);
            ref float s = ref MemoryMarshal.GetReference(scales), v = ref MemoryMarshal.GetReference(values);
            for (; j <= values.Length - w; j += w)
            {
                (CpuMath.WidenSBytes(ref System.Runtime.CompilerServices.Unsafe.Add(ref b, j)) * Vector.LoadUnsafe(ref s, (nuint)j)).StoreUnsafe(ref v, (nuint)j);
            }
        }

        for (; j < values.Length; j++)
        {
            values[j] = bytes[j] * scales[j];
        }
    }

    // values[j] = nibble j of the words · scales[j].
    private static void WidenInt4(ReadOnlySpan<uint> words, ReadOnlySpan<float> scales, Span<float> values)
    {
        int j = 0, two = 2 * Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && ComputeResources.CpuVectors != CpuVectorPaths.Scalar && Int4PanelsFit)
        {
            Vector<int> first = Int4Lanes.First, second = Int4Lanes.Second, lowWord = Int4Lanes.LowWord;
            ref uint p = ref MemoryMarshal.GetReference(words);
            ref float s = ref MemoryMarshal.GetReference(scales), v = ref MemoryMarshal.GetReference(values);
            for (; j <= values.Length - two; j += two)
            {
                Int4Weights(ref System.Runtime.CompilerServices.Unsafe.Add(ref p, j >> 3), first, second, lowWord, Vector.LoadUnsafe(ref s, (nuint)j),
                    Vector.LoadUnsafe(ref s, (nuint)(j + Vector<float>.Count)), out var low, out var high);
                low.StoreUnsafe(ref v, (nuint)j);
                high.StoreUnsafe(ref v, (nuint)(j + Vector<float>.Count));
            }
        }

        for (; j < values.Length; j++)
        {
            values[j] = ((int)(words[j >> 3] << (28 - 4 * (j & 7))) >> 28) * scales[j];
        }
    }
}
