// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Layers;

/// <summary>
/// An FP8 (e4m3) copy of a frozen layer's weight [rows = in, columns = out] for fast forward products on tensor cores
/// (compute capability 8.9 and newer): quantized once, per output column, k-major. The layer keeps its own weights for
/// everything else (the backward pass, merging, saving); see <see cref="Linear.AttachFloat8"/>.
/// </summary>
internal sealed class Float8Weight : IDisposable
{
    private Float8Weight(Tensor values, Tensor scales, int rows, int columns)
    {
        Values = values;
        Scales = scales;
        Rows = rows;
        Columns = columns;
    }

    /// <summary>The quantized values: [columns, padded rows] bytes.</summary>
    public Tensor Values { get; }

    /// <summary>One scale per column.</summary>
    public Tensor Scales { get; }

    public int Rows { get; }

    public int Columns { get; }

    /// <summary>The quantized copy of <paramref name="weight"/> [rows, columns] (float32), or null when its device has no FP8 products.</summary>
    public static Float8Weight? Create(Tensor weight)
    {
        int rows = weight.Shape[0], columns = weight.Shape[1];
        var backend = weight.Device.Backend;
        int padded = backend is IFloat8Backend float8 ? float8.PaddedK(rows) : 0;
        if (padded == 0)
        {
            return null;
        }

        var values = Tensor.PersistentZeros([Math.Max(1, columns * padded / 4)], weight.Device);
        var scales = Tensor.PersistentZeros([columns], weight.Device);
        if (!backend.Float8QuantizeWeight(weight.Storage, rows, columns, values.Storage, scales.Storage))
        {
            values.Dispose();
            scales.Dispose();
            return null;
        }

        return new Float8Weight(values, scales, rows, columns);
    }

    /// <summary>
    /// The quantized copy of <paramref name="weight"/> as <see cref="Create(Tensor)"/> makes it from its float32 values, which
    /// are expanded a piece of columns at a time (each column has a scale of its own), never whole; null when its device has
    /// no FP8 products.
    /// </summary>
    public static Float8Weight? Create(IPackedWeight weight)
    {
        int rows = weight.Rows, columns = weight.Columns;
        var backend = weight.Device.Backend;
        int padded = backend is IFloat8Backend float8 ? float8.PaddedK(rows) : 0;
        if (padded == 0)
        {
            return null;
        }

        int words = padded / sizeof(float), piece = Math.Min(columns, ComputeResources.WeightPieceRows((long)rows * sizeof(float), columns));
        if (padded % sizeof(float) != 0)
        {
            return Whole(weight);
        }

        Tensor? values = null, scales = null;
        Storage? dense = null, partValues = null, partScales = null;
        bool made = false;
        try
        {
            dense = backend.Allocate(checked(rows * piece), zeroed: false);
            for (int first = 0; first < columns; first += piece)
            {
                int count = Math.Min(piece, columns - first);
                if (!weight.ExpandColumns(first, count, dense))
                {
                    return Whole(weight);                                   // a format that expands whole only
                }

                values ??= Tensor.PersistentZeros([Math.Max(1, checked(columns * words))], weight.Device);
                scales ??= Tensor.PersistentZeros([columns], weight.Device);
                partValues ??= backend.Allocate(checked(piece * words), zeroed: true);
                partScales ??= backend.Allocate(piece, zeroed: true);
                if (!backend.Float8QuantizeWeight(dense, rows, count, partValues, partScales))
                {
                    return null;
                }

                backend.Copy2D(partValues, 0, words, values.Storage, checked(first * words), words, count, words, accumulate: false);
                backend.Copy2D(partScales, 0, count, scales.Storage, first, count, 1, count, accumulate: false);
            }

            made = true;
            return new Float8Weight(values!, scales!, rows, columns);
        }
        finally
        {
            dense?.Release();
            partValues?.Release();
            partScales?.Release();
            if (!made)
            {
                values?.Dispose();
                scales?.Dispose();
            }
        }
    }

    private static Float8Weight? Whole(IPackedWeight weight)
    {
        using var dense = weight.Dequantize();
        return Create(dense);
    }

    public void Dispose()
    {
        Values.Dispose();
        Scales.Dispose();
    }
}
