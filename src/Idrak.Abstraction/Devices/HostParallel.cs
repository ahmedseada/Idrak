// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>Parallel loops over host arrays for model loading and weight conversion (large arrays, on all cores).</summary>
public static class HostParallel
{
    /// <summary>Runs <paramref name="body"/>(first, last) over [0, <paramref name="count"/>) in chunks of at least <paramref name="grain"/>.</summary>
    public static void For(int count, int grain, Action<int, int> body)
    {
        int chunks = Math.Max(1, Math.Min(ComputeResources.MaxCpuThreads * 4, count / Math.Max(1, grain)));
        if (chunks == 1)
        {
            body(0, count);
            return;
        }

        Parallel.For(0, chunks, ComputeResources.ParallelOptions, c => body((int)((long)count * c / chunks), (int)((long)count * (c + 1) / chunks)));
    }

    /// <summary>
    /// Stored values of <paramref name="type"/> (whole blocks from the start of <paramref name="bytes"/>) widened to float32
    /// into <paramref name="values"/>, a large tensor's parts on every thread: each part whole blocks from a byte boundary,
    /// widened by <see cref="ElementType.Decode"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The bytes hold fewer values.</exception>
    /// <exception cref="NotSupportedException">The type has no conversion to float32.</exception>
    public static unsafe void Decode(ElementType type, ReadOnlySpan<byte> bytes, Span<float> values)
    {
        ArgumentNullException.ThrowIfNull(type);
        const int Grain = 1 << 16;                                          // the fewest values worth a thread of their own
        int count = values.Length, unit = type.RowValues(1), units = count / unit;
        if (count < 2 * Grain || units < 2 || bytes.Length < type.ByteCount(count))
        {
            type.Decode(bytes, values);
            return;
        }

        int unitBytes = checked((int)type.ByteCount(unit)), length = bytes.Length;
        // The workers cannot capture spans: they read and write the pinned memory through pointers.
        fixed (byte* input = bytes)
        fixed (float* output = values)
        {
            nint source = (nint)input, target = (nint)output;
            For(units, Math.Max(1, Grain / unit), (lo, hi) =>
            {
                long from = (long)lo * unitBytes;
                int start = lo * unit, end = hi == units ? count : hi * unit;   // the last part takes the blocks past the last unit
                type.Decode(new ReadOnlySpan<byte>((byte*)source + from, (int)(length - from)), new Span<float>((float*)target + start, end - start));
            });
        }
    }

    /// <summary>The transpose of a row-major [rows, columns] matrix, in L1-sized tiles (Cpu.CpuTuning.TransposeTile) on all cores.</summary>
    public static float[] Transpose(float[] values, int rows, int columns)
    {
        int Tile = Cpu.CpuTuning.TransposeSide;
        var result = new float[values.Length];
        int tileRows = (rows + Tile - 1) / Tile;
        For(tileRows, 1, (first, last) =>
        {
            for (int tr = first; tr < last; tr++)
            {
                int r0 = tr * Tile, r1 = Math.Min(rows, r0 + Tile);
                for (int c0 = 0; c0 < columns; c0 += Tile)
                {
                    int c1 = Math.Min(columns, c0 + Tile);
                    for (int r = r0; r < r1; r++)
                    {
                        for (int c = c0; c < c1; c++)
                        {
                            result[c * rows + r] = values[r * columns + c];
                        }
                    }
                }
            }
        });
        return result;
    }
}
