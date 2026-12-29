// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu;

/// <summary>
/// The shape of a strided copy (Backend.StridedCopy) as the devices' permute kernels take it: dimensions of one element left
/// out, and neighbours that lie one after another in the source made one (a view of many dimensions often has two or three).
/// </summary>
internal static class StridedShapes
{
    /// <summary>
    /// Fills <paramref name="sizes"/> and <paramref name="steps"/>, both of the most dimensions the kernel takes, and returns how
    /// many it needs, or -1 when it cannot run the copy: more dimensions than that, a negative stride, or indices past 32 bits.
    /// <paramref name="count"/>: the elements copied.
    /// </summary>
    public static int Merge(ReadOnlySpan<int> shape, ReadOnlySpan<long> strides, long offset, Span<int> sizes, Span<int> steps, out int count)
    {
        long elements = 1, last = offset;
        count = 0;
        foreach (int size in shape)
        {
            elements = Math.Min(elements * size, (long)int.MaxValue + 1);
        }

        if (elements <= 0)
        {
            return 0;                                                       // nothing to copy
        }

        if (elements > int.MaxValue || offset < 0)
        {
            return -1;
        }

        // From the last dimension on: one whose stride is the span of the one after it goes on where that one ends.
        int rank = 0;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            if (shape[d] == 1)
            {
                continue;
            }

            last += (shape[d] - 1) * strides[d];
            if (strides[d] < 0 || last > int.MaxValue)
            {
                return -1;
            }

            if (rank > 0 && strides[d] == (long)steps[rank - 1] * sizes[rank - 1])
            {
                sizes[rank - 1] *= shape[d];
                continue;
            }

            if (rank == sizes.Length)
            {
                return -1;
            }

            (sizes[rank], steps[rank]) = (shape[d], (int)strides[d]);
            rank++;
        }

        sizes[..rank].Reverse();
        steps[..rank].Reverse();
        count = (int)elements;
        return rank;
    }
}
