// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Imaging;

/// <summary>The wavelet undone over a tile's component, level by level, its rows and then its columns (in strips a few cache lines wide), spread over the cores.</summary>
internal static class Jpeg2000Synthesis
{
    private const int Strip = 32;                 // the columns worked on together
    private const int Grain = 1 << 15;            // the fewest samples worth a thread of their own

    /// <summary>
    /// One level of the reversible wavelet: the <paramref name="width"/> by <paramref name="height"/> samples at the start of
    /// <paramref name="samples"/> (rows <paramref name="stride"/> apart), whose first <paramref name="lowWidth"/> columns and
    /// <paramref name="lowHeight"/> rows are the low ones, made the samples of the next larger resolution.
    /// <paramref name="oddX"/> and <paramref name="oddY"/>: whether its first column, or row, is a high one.
    /// </summary>
    public static void Level(int[] samples, int stride, int width, int height, int lowWidth, int lowHeight, bool oddX, bool oddY) =>
        Level<int, Reversible>(samples, stride, width, height, lowWidth, lowHeight, oddX, oddY);

    /// <summary>One level of the irreversible wavelet, as <see cref="Level(int[], int, int, int, int, int, bool, bool)"/>.</summary>
    public static void Level(float[] samples, int stride, int width, int height, int lowWidth, int lowHeight, bool oddX, bool oddY) =>
        Level<float, Irreversible>(samples, stride, width, height, lowWidth, lowHeight, oddX, oddY);

    private static void Level<T, TWavelet>(T[] samples, int stride, int width, int height, int lowWidth, int lowHeight, bool oddX, bool oddY)
        where T : unmanaged
        where TWavelet : struct, IWavelet<T>
    {
        if (width == 0 || height == 0)
        {
            return;
        }

        HostParallel.For(height, Math.Max(1, Grain / width), (first, last) =>
        {
            T[] line = ArrayPool<T>.Shared.Rent(width);
            try
            {
                for (int y = first; y < last; y++)
                {
                    Row<T, TWavelet>(samples.AsSpan(y * stride, width), line, lowWidth, oddX);
                }
            }
            finally
            {
                ArrayPool<T>.Shared.Return(line);
            }
        });

        int strips = (width + Strip - 1) / Strip;
        HostParallel.For(strips, Math.Max(1, Grain / (Strip * height)), (first, last) =>
        {
            T[] lines = ArrayPool<T>.Shared.Rent(Strip * height);
            try
            {
                for (int s = first; s < last; s++)
                {
                    Columns<T, TWavelet>(samples, s * Strip, stride, Math.Min(Strip, width - s * Strip), height, lines, lowHeight, oddY);
                }
            }
            finally
            {
                ArrayPool<T>.Shared.Return(lines);
            }
        });
    }

    private static void Row<T, TWavelet>(Span<T> row, Span<T> line, int lows, bool odd)
        where T : unmanaged
        where TWavelet : struct, IWavelet<T>
    {
        Span<T> low = row[..lows], high = row[lows..];
        if (row.Length == 1)
        {
            row[0] = odd ? TWavelet.Alone(row[0]) : row[0];
            return;
        }

        TWavelet.Scale(low, high: false);
        TWavelet.Scale(high, high: true);
        for (int step = 0; step < TWavelet.Steps; step++)
        {
            // Sample n's neighbours are the other kind's n + from and n + from + 1, the edge ones standing for those past it.
            bool onLow = (step & 1) == 0;
            Span<T> samples = onLow ? low : high, others = onLow ? high : low;
            int from = onLow == odd ? 0 : -1, last = others.Length - 1;
            int start = from < 0 ? 1 : 0, end = Math.Max(start, Math.Min(samples.Length, last - from));
            if (start == 1)
            {
                TWavelet.Step(step, samples[..1], others[..1], others[..1]);
            }

            if (end > start)
            {
                TWavelet.Step(step, samples[start..end], others[(start + from)..], others[(start + from + 1)..]);
            }

            for (int n = end; n < samples.Length; n++)
            {
                TWavelet.Step(step, samples.Slice(n, 1), others.Slice(Math.Min(last, n + from), 1), others.Slice(last, 1));
            }
        }

        // Low and high in turn again.
        line = line[..row.Length];
        ReadOnlySpan<T> even = odd ? high : low, uneven = odd ? low : high;
        for (int n = 0; n < uneven.Length; n++)
        {
            line[2 * n] = even[n];
            line[2 * n + 1] = uneven[n];
        }

        if (even.Length > uneven.Length)
        {
            line[^1] = even[^1];
        }

        line.CopyTo(row);
    }

    private static void Columns<T, TWavelet>(T[] samples, int column, int stride, int count, int height, T[] lines, int lows, bool odd)
        where T : unmanaged
        where TWavelet : struct, IWavelet<T>
    {
        if (height == 1)
        {
            for (int x = 0; odd && x < count; x++)
            {
                samples[column + x] = TWavelet.Alone(samples[column + x]);
            }

            return;
        }

        int firstLow = odd ? 1 : 0, highs = height - lows;
        for (int n = 0; n < lows; n++)
        {
            var target = Line(2 * n + firstLow);
            samples.AsSpan(n * stride + column, count).CopyTo(target);
            TWavelet.Scale(target, high: false);
        }

        for (int n = 0; n < highs; n++)
        {
            var target = Line(2 * n + 1 - firstLow);
            samples.AsSpan((lows + n) * stride + column, count).CopyTo(target);
            TWavelet.Scale(target, high: true);
        }

        for (int step = 0; step < TWavelet.Steps; step++)
        {
            for (int y = (step & 1) == 0 ? firstLow : 1 - firstLow; y < height; y += 2)
            {
                // Past an edge the line on the other side stands in.
                TWavelet.Step(step, Line(y), Line(y == 0 ? 1 : y - 1), Line(y == height - 1 ? y - 1 : y + 1));
            }
        }

        for (int y = 0; y < height; y++)
        {
            Line(y).CopyTo(samples.AsSpan(y * stride + column, count));
        }

        Span<T> Line(int y) => lines.AsSpan(y * Strip, count);
    }

    // ---------------------------------------------------------------- the two wavelets

    /// <summary>
    /// A wavelet of JPEG 2000 (ITU-T T.800, Annex F) as its lifting steps, undone in the order given here: the even steps
    /// change the low samples by the high ones around them, the odd ones the high by the low.
    /// </summary>
    private interface IWavelet<T>
        where T : unmanaged
    {
        static abstract int Steps { get; }

        /// <summary>The scaling before the steps (none for the reversible one).</summary>
        static abstract void Scale(Span<T> samples, bool high);

        /// <summary>One step on samples whose neighbours are <paramref name="before"/> and <paramref name="after"/>.</summary>
        static abstract void Step(int step, Span<T> samples, ReadOnlySpan<T> before, ReadOnlySpan<T> after);

        /// <summary>What a high sample alone in its line becomes (F.3.6).</summary>
        static abstract T Alone(T high);
    }

    /// <summary>The reversible 5/3 wavelet, on whole numbers.</summary>
    private readonly struct Reversible : IWavelet<int>
    {
        public static int Steps => 2;

        public static void Scale(Span<int> samples, bool high)
        {
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Step(int step, Span<int> samples, ReadOnlySpan<int> before, ReadOnlySpan<int> after)
        {
            before = before[..samples.Length];
            after = after[..samples.Length];
            int i = 0, count = Vector<int>.Count;
            if (step == 0)
            {
                var two = new Vector<int>(2);
                for (; i <= samples.Length - count; i += count)
                {
                    (new Vector<int>(samples[i..]) - ((new Vector<int>(before[i..]) + new Vector<int>(after[i..]) + two) >> 2)).CopyTo(samples[i..]);
                }

                for (; i < samples.Length; i++)
                {
                    samples[i] -= before[i] + after[i] + 2 >> 2;
                }

                return;
            }

            for (; i <= samples.Length - count; i += count)
            {
                (new Vector<int>(samples[i..]) + ((new Vector<int>(before[i..]) + new Vector<int>(after[i..])) >> 1)).CopyTo(samples[i..]);
            }

            for (; i < samples.Length; i++)
            {
                samples[i] += before[i] + after[i] >> 1;
            }
        }

        public static int Alone(int high) => high >> 1;
    }

    /// <summary>The irreversible 9/7 wavelet, in float32.</summary>
    private readonly struct Irreversible : IWavelet<float>
    {
        private const float K = 1.230174104914001f;

        // The four steps' factors (Table F.4), in the order they are undone.
        private static ReadOnlySpan<float> Factors => [0.443506852043971f, 0.882911075530934f, -0.052980118572961f, -1.586134342059924f];

        public static int Steps => 4;

        public static void Scale(Span<float> samples, bool high)
        {
            float factor = high ? 1 / K : K;
            var factors = new Vector<float>(factor);
            int i = 0;
            for (; i <= samples.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                (new Vector<float>(samples[i..]) * factors).CopyTo(samples[i..]);
            }

            for (; i < samples.Length; i++)
            {
                samples[i] *= factor;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Step(int step, Span<float> samples, ReadOnlySpan<float> before, ReadOnlySpan<float> after)
        {
            before = before[..samples.Length];
            after = after[..samples.Length];
            float factor = Factors[step];
            var factors = new Vector<float>(factor);
            int i = 0;
            for (; i <= samples.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                (new Vector<float>(samples[i..]) - (new Vector<float>(before[i..]) + new Vector<float>(after[i..])) * factors).CopyTo(samples[i..]);
            }

            for (; i < samples.Length; i++)
            {
                samples[i] -= (before[i] + after[i]) * factor;
            }
        }

        public static float Alone(float high) => high / 2;
    }
}
