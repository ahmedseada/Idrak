// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A packed product of fewer outputs, run by <see cref="PackedProducts.ByOutputs"/>: y [m, <paramref name="n"/>] = x · W with
/// W [k, <paramref name="n"/>] packed as the whole weight is.
/// </summary>
/// <param name="packed">The piece's words, each row starting on one.</param>
/// <param name="scales">Its scales as the format lays them out; null for a format without any.</param>
/// <param name="y">Where the product goes, m rows of <paramref name="n"/>.</param>
/// <param name="n">The piece's outputs.</param>
/// <returns>False when the device cannot run it.</returns>
public delegate bool PackedPieceProduct(Storage packed, Storage? scales, Storage y, int n);

/// <summary>
/// The products of a packed weight W [inputs, outputs] that never hold it as float32 whole, in both directions: x · W, and
/// the input's gradient g · Wᵀ. A device that reads the packed weight itself runs them (<see cref="IPackedProducts"/>, a
/// format's own kernels); on any other, W is expanded a piece at a time (<see cref="ComputeResources.WeightPieceBytes"/>):
/// x · W by pieces of outputs and g · Wᵀ by pieces of inputs, so every element's sum stays whole. A weight that fits in one
/// piece is expanded at once.
/// </summary>
public static class PackedProducts
{
    // The columns or rows a piece starts at a multiple of: whole words and whole scale groups of every built-in format.
    private const int Together = Int4Weight.GroupSize;

    /// <summary>
    /// <paramref name="y"/> [m, outputs] = <paramref name="x"/> [m, inputs] · W. A format that gives no part of itself
    /// (<see cref="IPackedWeight.ExpandColumns"/>) is expanded whole.
    /// </summary>
    /// <param name="weight">W, on the storages' device.</param>
    /// <param name="x">The input, float32.</param>
    /// <param name="y">The product.</param>
    /// <param name="m">Rows of the input.</param>
    public static void MatMul(IPackedWeight weight, Storage x, Storage y, int m)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(y);
        var backend = x.Backend;
        int k = weight.Rows, n = weight.Columns;
        if (backend.PackedMatMul(weight, x, y, m))
        {
            return;
        }

        int piece = Piece(Math.Max(k, m), n);
        if (InPieces(k, n) && piece < n)
        {
            Storage? part = null, product = null;
            try
            {
                part = backend.Allocate(checked(k * piece), zeroed: false);
                for (int first = 0; first < n; first += piece)
                {
                    int count = Math.Min(piece, n - first);
                    if (!weight.ExpandColumns(first, count, part))
                    {
                        Refused(weight, first, "columns");
                        break;
                    }

                    product ??= backend.Allocate(checked(m * piece), zeroed: false);
                    backend.MatMul(x, part, product, m, count, k, false, false, 0f);
                    backend.Copy2D(product, 0, count, y, first, n, m, count, accumulate: false);
                }

                if (product is not null)
                {
                    return;
                }
            }
            finally
            {
                part?.Release();
                product?.Release();
            }
        }

        using var w = Expanded(weight, backend);
        backend.MatMul(x, w.Storage, y, m, n, k, false, false, 0f);
    }

    /// <summary>
    /// <paramref name="dx"/> [m, inputs] = <paramref name="beta"/> · dx + <paramref name="g"/> [m, outputs] · Wᵀ (+ dt · Aᵀ
    /// when <paramref name="dt"/> is given): the input's gradient through a frozen packed weight. A format that expands parts
    /// of its rows (<see cref="IPackedWeight.ExpandRows"/>) keeps every sum whole; one that expands columns only has its sums
    /// added up over the pieces (float32 rounding may differ from the product over the whole matrix); one that gives
    /// neither is expanded whole.
    /// </summary>
    /// <param name="weight">W, on the storages' device.</param>
    /// <param name="g">The output's gradient.</param>
    /// <param name="dx">The input's gradient.</param>
    /// <param name="m">Their rows.</param>
    /// <param name="beta">0 to overwrite <paramref name="dx"/>, 1 to add to it.</param>
    /// <param name="dt">A low-rank term's gradient [m, rank], or null.</param>
    /// <param name="a">The adapter's down projection [inputs, rank], with <paramref name="dt"/>.</param>
    /// <param name="rank">The adapter's rank.</param>
    public static void MatMulTransposed(IPackedWeight weight, Storage g, Storage dx, int m, float beta = 1f, Storage? dt = null, Storage? a = null, int rank = 0)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(g);
        ArgumentNullException.ThrowIfNull(dx);
        var backend = g.Backend;
        int k = weight.Rows, n = weight.Columns;
        if (backend.PackedMatMulTransposed(weight, g, dx, m, beta, dt, a, rank))
        {
            return;
        }

        if (!(dt is not null && backend.PackedMatMulTransposed(weight, g, dx, m, beta))
            && !(InPieces(k, n) && (ByInputs(backend, weight, g, dx, m, k, n, beta) || AddedByOutputs(backend, weight, g, dx, m, k, n, beta))))
        {
            using var w = Expanded(weight, backend);
            if (dt is not null && backend.MatMulLowRank(g, w.Storage, dx, m, k, n, true, beta, dt, a!, rank))
            {
                return;
            }

            backend.BatchedMatMul(g, w.Storage, dx, 1, m, k, n, false, true, beta);
        }

        if (dt is not null)
        {
            backend.BatchedMatMul(dt, a!, dx, 1, m, k, rank, false, true, 1f);
        }
    }

    // MatMulTransposed as a format's TransposedProduct: always done.
    internal static bool Transposed(IPackedWeight weight, Tensor g, Storage dx, int m, float beta, Storage? dt, Storage? a, int rank)
    {
        MatMulTransposed(weight, g.Storage, dx, m, beta, dt, a, rank);
        return true;
    }

    /// <summary>
    /// <paramref name="y"/> [m, n] = x · W for a device kernel that expands the weight it is given: W's words and scales
    /// (as <see cref="IKernelPackedWeight.PackedValues"/> and <see cref="IKernelPackedWeight.ScaleValues"/> hold them) are cut
    /// by outputs into weights whose float32 values fit a piece (<see cref="ComputeResources.WeightPieceBytes"/>), and
    /// <paramref name="product"/> runs each. False, with nothing cut, when the first could not run; a weight that fits one
    /// piece is run as it is.
    /// </summary>
    /// <param name="backend">The device.</param>
    /// <param name="format">How W is packed.</param>
    /// <param name="packed">W's words.</param>
    /// <param name="scales">W's scales; null for a format without any.</param>
    /// <param name="y">The product.</param>
    /// <param name="m">Rows of x.</param>
    /// <param name="n">Outputs.</param>
    /// <param name="k">Inputs.</param>
    /// <param name="product">The product of one piece.</param>
    /// <exception cref="InvalidOperationException">A piece after the first could not run.</exception>
    public static bool ByOutputs(Backend backend, PackedFormat format, Storage packed, Storage? scales, Storage y, int m, int n, int k, PackedPieceProduct product)
    {
        int perWord = format.ValuesPerWord();
        return ByOutputWords(backend, perWord, format == PackedFormat.Int4 ? (k + Int4Weight.GroupSize - 1) / Int4Weight.GroupSize : 1,
            format == PackedFormat.Int8 ? n : (n + perWord - 1) / perWord * perWord, packed, scales, y, m, n, k, product);
    }

    // The same of words holding `perWord` values and scales [scaleRows, scaleStride]: a scale a column, padded as the words are or not.
    internal static bool ByOutputWords(Backend backend, int perWord, int scaleRows, int scaleStride, Storage packed, Storage? scales, Storage y, int m, int n, int k,
        PackedPieceProduct product)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(product);
        int piece = Piece(Math.Max(k, m), n);
        if (!InPieces(k, n) || piece >= n)
        {
            return product(packed, scales, y, n);
        }

        int stride = (n + perWord - 1) / perWord, most = piece / perWord;
        Storage? words = null, part = null, output = null;
        try
        {
            words = backend.Allocate(checked(k * most), zeroed: false);
            part = scales is null ? null : backend.Allocate(checked(scaleRows * piece), zeroed: false);
            output = backend.Allocate(checked(m * piece), zeroed: false);
            for (int first = 0; first < n; first += piece)
            {
                int count = Math.Min(piece, n - first), wide = (count + perWord - 1) / perWord, held = scaleStride == n ? count : wide * perWord;
                backend.Copy2D(packed, first / perWord, stride, words, 0, wide, k, wide, accumulate: false);
                if (part is not null)
                {
                    backend.Copy2D(scales!, first, scaleStride, part, 0, held, scaleRows, held, accumulate: false);
                }

                if (!product(words, part, output, count))
                {
                    return first == 0 ? false : throw new InvalidOperationException($"Outputs [{first}, {first + count}) of a packed [{k}, {n}] product could not run after those before them.");
                }

                backend.Copy2D(output, 0, count, y, first, n, m, count, accumulate: false);
            }

            return true;
        }
        finally
        {
            words?.Release();
            part?.Release();
            output?.Release();
        }
    }

    // Whether W is more than a piece as float32.
    private static bool InPieces(int rows, int columns) => (long)rows * columns * sizeof(float) > ComputeResources.WeightPieceBytes;

    // The lines of a piece of `lines` lines of `length` values: as many as a piece holds, no piece much shorter than the
    // others (a device runs a sliver of a product at a fraction of its speed).
    private static int Piece(int length, int lines)
    {
        int most = ComputeResources.WeightPieceRows((long)length * sizeof(float), lines, Together), pieces = (lines + most - 1) / most;
        return Math.Min(most, (int)(((long)lines + (long)pieces * Together - 1) / ((long)pieces * Together)) * Together);
    }

    // dx = beta · dx + g · Wᵀ by pieces of inputs: each piece's columns of dx, whole sums over the outputs.
    private static bool ByInputs(Backend backend, IPackedWeight weight, Storage g, Storage dx, int m, int k, int n, float beta)
    {
        int piece = Piece(Math.Max(n, m), k);

        // Matrix units write a piece's columns where they belong; elsewhere (and for the few rows they are not used for) the
        // piece's product goes through a scratch output.
        bool strided = backend.MatrixUnits && MixedPrecision.UsesTensorCores && m >= 64;
        Storage? part = null, product = null;
        try
        {
            part = backend.Allocate(checked(Math.Min(piece, k) * n), zeroed: false);
            for (int first = 0; first < k; first += piece)
            {
                int count = Math.Min(piece, k - first);
                if (!weight.ExpandRows(first, count, part))
                {
                    Refused(weight, first, "rows");
                    return false;
                }

                if (count == k)
                {
                    backend.BatchedMatMul(g, part, dx, 1, m, k, n, false, true, beta);
                    break;
                }

                strided = strided && backend.GemmStrided(g, 0, n, false, part, 0, n, true, dx, first, k, m, count, n, beta);
                if (strided)
                {
                    continue;
                }

                product ??= backend.Allocate(checked(m * piece), zeroed: false);
                backend.BatchedMatMul(g, part, product, 1, m, count, n, false, true, 0f);
                if (first == 0 && beta is not (0f or 1f))                        // (strided pieces hold beta themselves: all are, or none)
                {
                    backend.Affine(dx, dx, checked(m * k), beta, 0f);
                }

                backend.Copy2D(product, 0, count, dx, first, k, m, count, accumulate: beta != 0f);
            }

            return true;
        }
        finally
        {
            part?.Release();
            product?.Release();
        }
    }

    // The same by pieces of outputs, for a format that expands columns only: dx adds up g's columns times each piece.
    private static bool AddedByOutputs(Backend backend, IPackedWeight weight, Storage g, Storage dx, int m, int k, int n, float beta)
    {
        int piece = Math.Min(n, Piece(Math.Max(k, m), n));
        Storage? part = null, columns = null;
        try
        {
            part = backend.Allocate(checked(k * piece), zeroed: false);
            for (int first = 0; first < n; first += piece)
            {
                int count = Math.Min(piece, n - first);
                if (!weight.ExpandColumns(first, count, part))
                {
                    Refused(weight, first, "columns");
                    return false;
                }

                columns ??= backend.Allocate(checked(m * piece), zeroed: false);
                backend.Copy2D(g, first, n, columns, 0, count, m, count, accumulate: false);
                backend.BatchedMatMul(columns, part, dx, 1, m, k, count, false, true, first == 0 ? beta : 1f);
            }

            return true;
        }
        finally
        {
            part?.Release();
            columns?.Release();
        }
    }

    // A format that gave the first piece gives them all (the products before are written by then).
    private static void Refused(IPackedWeight weight, int first, string what)
    {
        if (first > 0)
        {
            throw new InvalidOperationException($"{weight.Name} weights gave their first {first} {what} but not those after them.");
        }
    }

    // The weights as float32 [rows, columns], checked: on the product's device, the shape the format reports.
    private static Tensor Expanded(IPackedWeight weight, Backend backend)
    {
        var w = weight.Dequantize();
        if (!ReferenceEquals(w.Backend, backend) || w.Rank != 2 || w.Shape[0] != weight.Rows || w.Shape[1] != weight.Columns)
        {
            w.Dispose();
            throw new InvalidOperationException(
                $"{weight.Name}.Dequantize gave {Tensor.FormatShape(w.Shape)} on {w.Device}; a [{weight.Rows}, {weight.Columns}] product on {weight.Device} needs that shape there.");
        }

        return w;
    }
}
