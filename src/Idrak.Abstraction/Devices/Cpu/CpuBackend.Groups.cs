// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Devices.Cpu;

// The operations over groups of values side by side in a row (Backend.Groups.cs) on the CPU: a row's groups are read and
// written in their order (rule 72), once, with no array between the steps. Rows are independent and split across cores. The
// lanes and the tails round alike, so a value does not depend on where a row is split.
internal sealed partial class CpuBackend
{
    public override void RmsNormGroupsKernel(Storage x, Storage gain, Storage y, int rows, int groups, int cols, float eps, float offset)
    {
        if (rows > 0 && cols > 0)
        {
            RunRows(new RmsNormGroupRows(D(x), D(gain), D(y), groups, cols, eps, offset), rows, 2L * rows * cols);
        }
    }

    private readonly struct RmsNormGroupRows(float[] x, float[] gain, float[] y, int groups, int cols, float eps, float offset) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            var moved = new Vector<float>(offset);
            for (int r = start; r < end; r++)
            {
                var row = x.AsSpan(r * cols, cols);
                float sum = 0f;
                foreach (float v in row)
                {
                    sum = MathF.FusedMultiplyAdd(v, v, sum);                  // RmsNorm's order
                }

                float scale = 1f / MathF.Sqrt(sum / cols + eps);
                var lanes = new Vector<float>(scale);
                var own = gain.AsSpan(r % groups * cols, cols);
                var output = y.AsSpan(r * cols, cols);
                int j = 0;
                for (; j <= cols - Vector<float>.Count; j += Vector<float>.Count)
                {
                    Vector.FusedMultiplyAdd(new Vector<float>(row[j..]) * lanes, new Vector<float>(own[j..]) + moved, Vector<float>.Zero).CopyTo(output[j..]);
                }

                for (; j < cols; j++)
                {
                    output[j] = MathF.FusedMultiplyAdd(row[j] * scale, own[j] + offset, 0f);
                }
            }
        }
    }

    public override void SiluScaledKernel(Storage x, Storage y, int n, float scale) => Run(new SiluScaledLoop(D(x), D(y), scale), n);

    private readonly struct SiluScaledLoop(float[] x, float[] y, float scale) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            var (from, to, lanes) = (start, end, new Vector<float>(scale));
            Span<float> xs = x.AsSpan(from, to - from), ys = y.AsSpan(from, to - from);
            int i = 0;
            for (; i <= xs.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                var v = Vector.FusedMultiplyAdd(new Vector<float>(xs[i..]), lanes, Vector<float>.Zero);
                (v * CpuMath.Sigmoid(v)).CopyTo(ys[i..]);
            }

            for (; i < xs.Length; i++)
            {
                float v = MathF.FusedMultiplyAdd(xs[i], scale, 0f);
                ys[i] = v * SigmoidOf(v);
            }
        }
    }

    public override void GatedGroupSumKernel(Storage x, Storage gates, Storage y, int outer, int groups, int inner, float scale)
    {
        if (outer > 0 && inner > 0)
        {
            RunRows(new GatedGroupSumRows(D(x), D(gates), D(y), groups, inner, scale), outer, 8L * outer * groups * inner);
        }
    }

    private readonly struct GatedGroupSumRows(float[] x, float[] gates, float[] y, int groups, int inner, float scale) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            for (int o = start; o < end; o++)
            {
                var sum = y.AsSpan(o * inner, inner);
                sum.Clear();
                for (int g = 0; g < groups; g++)
                {
                    int from = (o * groups + g) * inner;
                    ReadOnlySpan<float> values = x.AsSpan(from, inner), own = gates.AsSpan(from, inner);
                    int i = 0;
                    for (; i <= inner - Vector<float>.Count; i += Vector<float>.Count)
                    {
                        (new Vector<float>(sum[i..]) + CpuMath.Sigmoid(new Vector<float>(own[i..])) * new Vector<float>(values[i..])).CopyTo(sum[i..]);
                    }

                    for (; i < inner; i++)
                    {
                        sum[i] += SigmoidOf(own[i]) * values[i];
                    }
                }

                ScaleInto(sum, sum, scale);
            }
        }
    }

    public override void AddGatedGroupsKernel(Storage x, Storage added, Storage gates, Storage y, int outer, int groups, int inner, float scale, float gain)
    {
        if (outer > 0 && groups > 0 && inner > 0)
        {
            RunRows(new AddGatedGroupRows(D(x), D(added), D(gates), D(y), groups, inner, scale, gain), outer * groups, 2L * outer * groups * inner);
        }
    }

    // Rows [start, end) of outer · groups.
    private readonly struct AddGatedGroupRows(float[] x, float[] added, float[] gates, float[] y, int groups, int inner, float scale, float gain) : IRangeKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Execute(int start, int end)
        {
            for (int row = start; row < end; row++)
            {
                float share = MathF.FusedMultiplyAdd(SigmoidOf(MathF.FusedMultiplyAdd(gates[row], scale, 0f)), gain, 0f);
                var lanes = new Vector<float>(share);
                ReadOnlySpan<float> held = x.AsSpan(row * inner, inner), more = added.AsSpan(row / groups * inner, inner);
                var output = y.AsSpan(row * inner, inner);
                int i = 0;
                for (; i <= inner - Vector<float>.Count; i += Vector<float>.Count)
                {
                    (new Vector<float>(held[i..]) + Vector.FusedMultiplyAdd(new Vector<float>(more[i..]), lanes, Vector<float>.Zero)).CopyTo(output[i..]);
                }

                for (; i < inner; i++)
                {
                    output[i] = held[i] + MathF.FusedMultiplyAdd(more[i], share, 0f);
                }
            }
        }
    }
}
