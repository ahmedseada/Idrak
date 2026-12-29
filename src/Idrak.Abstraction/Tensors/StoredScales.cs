// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction;

/// <summary>
/// Which scale each value of a weight stored with scales takes: over the stored [rows, columns] matrix (rows
/// the outputs), value (r, c) takes scale (r / <see cref="BlockRows"/>) · <see cref="ScaleColumns"/> + c /
/// <see cref="BlockColumns"/>. One scale for the tensor is one block of every row and column; one per row a block of one
/// row and every column. The default (all 0) is a weight with no scales.
/// </summary>
/// <param name="BlockRows">Rows a scale covers.</param>
/// <param name="BlockColumns">Columns a scale covers.</param>
/// <param name="ScaleColumns">Scales along a row of blocks.</param>
public readonly record struct StoredScales(int BlockRows, int BlockColumns, int ScaleColumns)
{
    /// <summary>Whether the weight has scales.</summary>
    public bool HasScales => BlockRows > 0;

    /// <summary>The index of the scale of stored value (<paramref name="row"/>, <paramref name="column"/>).</summary>
    public int IndexOf(int row, int column) => row / BlockRows * ScaleColumns + column / BlockColumns;

    /// <summary>
    /// Scales widened stored values in place, <paramref name="values"/> = (value − zero) · scale: whole stored rows of
    /// <paramref name="columns"/> values from row <paramref name="firstRow"/>, each run of values with one scale at a time.
    /// </summary>
    /// <param name="values">The rows' values.</param>
    /// <param name="columns">The values of a row.</param>
    /// <param name="firstRow">The stored row <paramref name="values"/> starts with.</param>
    /// <param name="scales">The scales from index <paramref name="firstScale"/> (<see cref="IndexOf"/>) on.</param>
    /// <param name="zeros">The zero points beside them, or none.</param>
    /// <param name="firstScale">The index of the first scale given: 0 for all of them.</param>
    public unsafe void Apply(Span<float> values, int columns, int firstRow, ReadOnlySpan<float> scales, ReadOnlySpan<float> zeros = default, int firstScale = 0)
    {
        if (values.IsEmpty)
        {
            return;
        }

        int rows = values.Length / columns, needed = IndexOf(firstRow + rows - 1, columns - 1) + 1 - firstScale;
        if (rows * columns != values.Length || firstScale > IndexOf(firstRow, 0) || scales.Length < needed || !zeros.IsEmpty && zeros.Length < needed)
        {
            throw new ArgumentException($"{values.Length} values from row {firstRow} in rows of {columns} take {needed} scales from {firstScale}; {scales.Length} given.", nameof(scales));
        }

        var layout = this;
        bool shifted = !zeros.IsEmpty;
        fixed (float* pinnedValues = values, pinnedScales = scales, pinnedZeros = zeros)
        {
            nint at = (nint)pinnedValues, by = (nint)pinnedScales, from = (nint)pinnedZeros;
            Devices.HostParallel.For(rows, Math.Max(1, Devices.Cpu.CpuTuning.ParallelElements / columns), (r0, r1) =>
            {
                for (int r = r0; r < r1; r++)
                {
                    var row = new Span<float>((float*)at + (long)r * columns, columns);
                    for (int c = 0, n; c < columns; c += n)
                    {
                        int i = layout.IndexOf(firstRow + r, c) - firstScale;
                        n = Math.Min(layout.BlockColumns, columns - c);
                        Scale(row.Slice(c, n), ((float*)by)[i], shifted ? ((float*)from)[i] : null);
                    }
                }
            });
        }
    }

    /// <summary><paramref name="values"/> · <paramref name="scale"/>, or (<paramref name="values"/> − <paramref name="zero"/>) · <paramref name="scale"/>, in place.</summary>
    public static void Scale(Span<float> values, float scale, float? zero = null)
    {
        int i = 0;
        var by = new Vector<float>(scale);
        if (zero is { } z)
        {
            var from = new Vector<float>(z);
            for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                ((new Vector<float>(values[i..]) - from) * by).CopyTo(values[i..]);
            }

            for (; i < values.Length; i++)
            {
                values[i] = (values[i] - z) * scale;
            }

            return;
        }

        for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            (new Vector<float>(values[i..]) * by).CopyTo(values[i..]);
        }

        for (; i < values.Length; i++)
        {
            values[i] *= scale;
        }
    }
}
