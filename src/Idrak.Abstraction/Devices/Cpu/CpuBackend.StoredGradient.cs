// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Abstraction.Devices.Cpu;

// The input's gradient through a weight kept as stored (Backend.StoredGradient): dx [m, k] += dy [m, n] · W, W [n, k] of any
// described type (blocks, rows with their scales, a per-element type). A thread takes a run of k's columns (whole units of
// the type, a chunk the parallel cut-over's), reads its run of a few rows of W at a time through the type into a pooled
// buffer of that run (returned in finally: never a copy of W), and adds each row's terms to dx's run of every row of dy,
// the rows of W in order, one fused multiply-add a term: each output's sum the same whatever the threads.
internal sealed unsafe partial class CpuBackend
{
    // Rows of W a thread reads through the type at once before adding their terms (dx's run stays in the cache across them).
    private const int GradientRows = 8;

    // Columns of a thread's run: whole units of the type, about this many values.
    private const int GradientColumns = 512;

    public override void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (m <= 0 || n <= 0 || k <= 0)
        {
            return;
        }

        if (NativeFloats(weight))
        {
            BatchedMatMul(dy, weight, dx, 1, m, k, n, false, false, 1f);
            return;
        }

        var type = weight.Type;
        if (WideValues(type))
        {
            throw new NotSupportedException($"The CPU's input gradient through a weight kept as stored reads float32 values; {type.Name}'s values need float64 (native kind {type.Native}), which it never narrows: its float64 lane is not built.");
        }

        int unit = Math.Max(1, type.Description.UnitValues);
        if (k % unit != 0)
        {
            throw new ArgumentException($"A weight kept as stored {type.Name} has rows of whole units of {unit} values; its rows are {k}.", nameof(k));
        }

        int run = Math.Max(1, GradientColumns / unit) * unit, runs = (k + run - 1) / run;
        long rowBytes = type.ByteCount(k);
        fixed (float* pdy = V(dy), pdx = V(dx))
        {
            if (weight is MappedStorage mapped)
            {
                var kernel = new GradientRuns(type, null, mapped.Mapping, rowBytes, pdy, pdx, m, n, k, run);
                Rows(CpuLaneSites.StoredGradient, kernel, runs, n * run, m);
                return;
            }

            fixed (float* words = D(weight))
            {
                var kernel = new GradientRuns(type, (byte*)words, null, rowBytes, pdy, pdx, m, n, k, run);
                Rows(CpuLaneSites.StoredGradient, kernel, runs, n * run, m);
            }
        }
    }

    // One run of k's columns a row: its values of a few rows of W at a time read through the type, then their terms added to
    // dx's run of each row of dy (W's rows in order).
    private struct GradientRuns(IElementType type, byte* words, FileMapping? mapping, long rowBytes, float* dy, float* dx, int m, int n, int k, int run) : IRowKernel
    {
        private float* _dx = dx;

        public void Row<TV, TF>(int r, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int c0 = r * run, width = Math.Min(run, k - c0), w = TF.Count;
            long first = type.ByteCount(c0), bytes = type.ByteCount(width);
            var rented = ArrayPool<float>.Shared.Rent(GradientRows * width);
            try
            {
                fixed (float* values = rented)
                {
                    for (int j0 = 0; j0 < n; j0 += GradientRows)
                    {
                        int rows = Math.Min(GradientRows, n - j0);
                        for (int j = 0; j < rows; j++)
                        {
                            long at = (j0 + j) * rowBytes + first;
                            var stored = mapping is null ? new ReadOnlySpan<byte>(words + at, (int)bytes) : mapping.Bytes(at, (int)bytes);
                            ReadValues(type, stored, new Span<float>(values + (long)j * width, width));
                        }

                        for (int i = 0; i < m; i++)
                        {
                            float* to = _dx + (long)i * k + c0, scales = dy + (long)i * n + j0;
                            for (int j = 0; j < rows; j++)
                            {
                                float s = scales[j];
                                float* from = values + (long)j * width;
                                var sv = TF.All(s);
                                int c = 0;
                                for (; c + w <= width; c += w)
                                {
                                    TF.Store(to + c, TF.Fma(sv, TF.Load(from + c), TF.Load(to + c)));
                                }

                                for (; c < width; c++)
                                {
                                    to[c] = MathF.FusedMultiplyAdd(s, from[c], to[c]);
                                }
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rented);
            }
        }

        public void Redirect(ref Scratch scratch) => _dx = scratch.Take((long)m * k);
    }
}
