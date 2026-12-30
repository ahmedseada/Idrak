// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Devices.Cpu;

// The operations over a state carried along a sequence (Backend.Sequences.cs) on the CPU. A head's memory is walked in
// its order (rule 72), row by row, once a step: the pass that writes step t's memory also adds up step t's output and what
// step t + 1 reads from it, so a run of steps loads the memory once a step, not three times. Heads are independent and
// split across cores.
internal sealed partial class CpuBackend
{
    public override void GatedDeltaKernel(Storage queries, Storage keys, Storage values, Storage decay, Storage rate, Storage state, Storage output, int batch,
        int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        if (batch > 0 && steps > 0)
        {
            RunRows(new GatedDeltaHeads(D(queries), D(keys), D(values), D(decay), D(rate), D(state), D(output), steps, keyHeads, heads, keyDim, valueDim, keyRun),
                batch * heads, 4L * batch * heads * steps * keyDim * valueDim);
        }
    }

    // Heads [start, end) of batch · heads.
    private readonly struct GatedDeltaHeads(float[] queries, float[] keys, float[] values, float[] decay, float[] rate, float[] state, float[] output, int steps,
        int keyHeads, int heads, int keyDim, int valueDim, int keyRun) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            // Locals: a struct's local function reads no parameter of its constructor.
            var (keyValues, queryValues, run, sharedHeads, width) = (keys, queries, steps, keyHeads, keyDim);
            float[] rented = ArrayPool<float>.Shared.Rent(2 * valueDim);
            try
            {
                Span<float> read = rented.AsSpan(0, valueDim), correction = rented.AsSpan(valueDim, valueDim);
                for (int u = start; u < end; u++)
                {
                    int b = u / heads, h = u % heads, keyHead = h / keyRun % keyHeads;
                    var memory = state.AsSpan(u * keyDim * valueDim, keyDim * valueDim);
                    ReadOnlySpan<float> Of(float[] vectors, int t) => vectors.AsSpan(((b * run + t) * sharedHeads + keyHead) * width, width);

                    // What the first step's key reads: Σ_i k_i S_i.
                    read.Clear();
                    var first = Of(keyValues, 0);
                    for (int i = 0; i < keyDim; i++)
                    {
                        AddScaled(first[i], memory.Slice(i * valueDim, valueDim), read);
                    }

                    for (int t = 0; t < steps; t++)
                    {
                        int at = (b * steps + t) * heads + h;
                        float a = decay[at], r = rate[at];
                        Correct(values.AsSpan(at * valueDim, valueDim), read, a, r, correction);
                        var o = output.AsSpan(at * valueDim, valueDim);
                        o.Clear();
                        read.Clear();
                        ReadOnlySpan<float> q = Of(queryValues, t), k = Of(keyValues, t);
                        if (t + 1 < steps)
                        {
                            var next = Of(keyValues, t + 1);
                            for (int i = 0; i < keyDim; i++)
                            {
                                Update(memory.Slice(i * valueDim, valueDim), correction, a, k[i], q[i], o, next[i], read);
                            }
                        }
                        else
                        {
                            for (int i = 0; i < keyDim; i++)
                            {
                                Update(memory.Slice(i * valueDim, valueDim), correction, a, k[i], q[i], o);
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

        // sum += x · row
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void AddScaled(float x, ReadOnlySpan<float> row, Span<float> sum)
        {
            int j = 0;
            var vx = new Vector<float>(x);
            for (; j <= row.Length - Vector<float>.Count; j += Vector<float>.Count)
            {
                Vector.FusedMultiplyAdd(vx, new Vector<float>(row[j..]), new Vector<float>(sum[j..])).CopyTo(sum[j..]);
            }

            for (; j < row.Length; j++)
            {
                sum[j] = MathF.FusedMultiplyAdd(x, row[j], sum[j]);
            }
        }

        // correction = rate · (value - decay · read)
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Correct(ReadOnlySpan<float> value, ReadOnlySpan<float> read, float decay, float rate, Span<float> correction)
        {
            int j = 0;
            var (va, vr) = (new Vector<float>(-decay), new Vector<float>(rate));
            for (; j <= value.Length - Vector<float>.Count; j += Vector<float>.Count)
            {
                (vr * Vector.FusedMultiplyAdd(va, new Vector<float>(read[j..]), new Vector<float>(value[j..]))).CopyTo(correction[j..]);
            }

            for (; j < value.Length; j++)
            {
                correction[j] = rate * MathF.FusedMultiplyAdd(-decay, read[j], value[j]);
            }
        }

        // row = decay · row + key · correction; output += query · row; read += next · row (the next step's key).
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Update(Span<float> row, ReadOnlySpan<float> correction, float decay, float key, float query, Span<float> output, float next, Span<float> read)
        {
            int j = 0;
            var (va, vk, vq, vn) = (new Vector<float>(decay), new Vector<float>(key), new Vector<float>(query), new Vector<float>(next));
            for (; j <= row.Length - Vector<float>.Count; j += Vector<float>.Count)
            {
                var s = Vector.FusedMultiplyAdd(vk, new Vector<float>(correction[j..]), va * new Vector<float>(row[j..]));
                s.CopyTo(row[j..]);
                Vector.FusedMultiplyAdd(vq, s, new Vector<float>(output[j..])).CopyTo(output[j..]);
                Vector.FusedMultiplyAdd(vn, s, new Vector<float>(read[j..])).CopyTo(read[j..]);
            }

            for (; j < row.Length; j++)
            {
                float s = MathF.FusedMultiplyAdd(key, correction[j], decay * row[j]);
                row[j] = s;
                output[j] = MathF.FusedMultiplyAdd(query, s, output[j]);
                read[j] = MathF.FusedMultiplyAdd(next, s, read[j]);
            }
        }

        // Update for the last step: no key reads after it.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Update(Span<float> row, ReadOnlySpan<float> correction, float decay, float key, float query, Span<float> output)
        {
            int j = 0;
            var (va, vk, vq) = (new Vector<float>(decay), new Vector<float>(key), new Vector<float>(query));
            for (; j <= row.Length - Vector<float>.Count; j += Vector<float>.Count)
            {
                var s = Vector.FusedMultiplyAdd(vk, new Vector<float>(correction[j..]), va * new Vector<float>(row[j..]));
                s.CopyTo(row[j..]);
                Vector.FusedMultiplyAdd(vq, s, new Vector<float>(output[j..])).CopyTo(output[j..]);
            }

            for (; j < row.Length; j++)
            {
                float s = MathF.FusedMultiplyAdd(key, correction[j], decay * row[j]);
                row[j] = s;
                output[j] = MathF.FusedMultiplyAdd(query, s, output[j]);
            }
        }
    }

    public override void SoftplusDecayKernel(Storage input, Storage shift, Storage logRate, Storage output, int rows, int columns)
    {
        if (rows <= 0 || columns <= 0)
        {
            return;
        }

        float[] rates = ArrayPool<float>.Shared.Rent(columns);
        try
        {
            // -exp(logRate), the same for every row: made once.
            new ExpLoop(D(logRate), rates).Execute(0, columns);
            for (int c = 0; c < columns; c++)
            {
                rates[c] = -rates[c];
            }

            RunRows(new SoftplusDecayRows(D(input), D(shift), rates, D(output), columns), rows, 24L * rows * columns);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rates);
        }
    }

    // Rows [start, end): the lanes and the tail the same operations, those of the element-wise loops (SigmoidLoop, LogLoop,
    // ExpLoop) in one walk over the row.
    private readonly struct SoftplusDecayRows(float[] input, float[] shift, float[] rates, float[] output, int columns) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            int w = Vector<float>.Count, lanes = columns - columns % w;
            var one = Vector<float>.One;
            ReadOnlySpan<float> moved = shift.AsSpan(0, columns), rate = rates.AsSpan(0, columns);
            for (int r = start; r < end; r++)
            {
                var x = input.AsSpan(r * columns, columns);
                var y = output.AsSpan(r * columns, columns);
                for (int c = 0; c < lanes; c += w)
                {
                    var v = new Vector<float>(x[c..]) + new Vector<float>(moved[c..]);
                    var share = one / (one + CpuMath.Exp(-Vector.Abs(v)));
                    var softplus = Vector.Max(v, Vector<float>.Zero) - CpuMath.Log(share);
                    CpuMath.Exp(softplus * new Vector<float>(rate[c..])).CopyTo(y[c..]);
                }

                for (int c = lanes; c < columns; c++)
                {
                    float v = x[c] + moved[c];
                    float share = 1f / (1f + CpuMath.Exp(-MathF.Abs(v)));
                    float softplus = MathF.Max(v, 0f) - CpuMath.Log(share);
                    y[c] = CpuMath.Exp(softplus * rate[c]);
                }
            }
        }
    }

    public override void CausalDepthwiseKernel(Storage input, Storage history, Storage taps, Storage output, int batch, int steps, int channels, int tapCount, int dilation,
        bool silu)
    {
        if (batch == 0 || steps == 0 || channels == 0)
        {
            return;
        }

        float[] x = D(input), past = D(history);
        int before = (tapCount - 1) * dilation;
        RunRows(new CausalDepthwiseRows(x, past, D(taps), D(output), steps, channels, tapCount, dilation, silu), batch * steps, 2L * batch * steps * channels * (tapCount + (silu ? 8 : 0)));

        // The last `before` positions of the history and the input together: the history's own that stay move to its front.
        for (int b = 0; before > 0 && b < batch; b++)
        {
            var kept = past.AsSpan(b * before * channels, before * channels);
            var row = x.AsSpan(b * steps * channels, steps * channels);
            if (steps >= before)
            {
                row[((steps - before) * channels)..].CopyTo(kept);
            }
            else
            {
                kept[(steps * channels)..].CopyTo(kept);                            // overlapping: CopyTo moves
                row.CopyTo(kept[((before - steps) * channels)..]);
            }
        }
    }

    // Rows [start, end) of batch · steps.
    private readonly struct CausalDepthwiseRows(float[] input, float[] history, float[] taps, float[] output, int steps, int channels, int tapCount, int dilation, bool silu)
        : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            int before = (tapCount - 1) * dilation;
            for (int row = start; row < end; row++)
            {
                int b = row / steps, t = row % steps;
                var y = output.AsSpan(row * channels, channels);
                y.Clear();
                for (int j = 0; j < tapCount; j++)
                {
                    int at = t - (tapCount - 1 - j) * dilation;
                    var x = at >= 0 ? input.AsSpan((b * steps + at) * channels, channels) : history.AsSpan((b * before + before + at) * channels, channels);
                    MultiplyAdd(taps.AsSpan(j * channels, channels), x, y);
                }

                if (silu)
                {
                    new MathLoop(UnaryOp.Silu, output, output).Execute(row * channels, (row + 1) * channels);
                }
            }
        }

        // y += tap · x
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void MultiplyAdd(ReadOnlySpan<float> tap, ReadOnlySpan<float> x, Span<float> y)
        {
            int c = 0;
            for (; c <= y.Length - Vector<float>.Count; c += Vector<float>.Count)
            {
                Vector.FusedMultiplyAdd(new Vector<float>(tap[c..]), new Vector<float>(x[c..]), new Vector<float>(y[c..])).CopyTo(y[c..]);
            }

            for (; c < y.Length; c++)
            {
                y[c] = MathF.FusedMultiplyAdd(tap[c], x[c], y[c]);
            }
        }
    }
}
