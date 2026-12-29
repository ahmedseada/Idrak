// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Shape kernels (strided copies, permutations, sums and broadcasts along an axis, one-hot rows, embedding gradients),
// dropout and the gradient-clipping factor.
internal static partial class VulkanKernels
{
    /// <summary>Dimensions <c>permute</c> takes: shapes are padded at the front with 1 (stride 0) to this rank.</summary>
    public const int PermuteRank = 6;

    private static IEnumerable<(string, Func<SpirvKernel>)> ShapeKernels()
    {
        // dst[dstOffset + r·dstStride + c] (+)= src[srcOffset + r·srcStride + c] for r < rows, c < cols.
        yield return ("copy_2d", () =>
        {
            var k = new KernelBuilder("copy_2d", Block);
            var (src, dst) = (k.Buffer("src"), k.Buffer("dst"));
            var (srcOffset, srcStride, dstOffset, dstStride) = (k.PushInt("srcOffset"), k.PushInt("srcStride"), k.PushInt("dstOffset"), k.PushInt("dstStride"));
            var (rows, cols, accumulate) = (k.PushInt("rows"), k.PushInt("cols"), k.PushInt("accumulate"));
            Grid(k, rows * cols, i =>
            {
                var (r, c) = (i / cols, i % cols);
                var to = dstOffset + r * dstStride + c;
                var v = src[srcOffset + r * srcStride + c];
                k.If(accumulate.Ne(0), () => dst[to] = dst[to] + v, () => dst[to] = v);
            });
            return k.Build();
        });

        // y[flat output index] (+)= x[first + Σ_d coordinate_d · inStride_d] over the output shape (6 dimensions, padded in
        // front with size 1 and stride 0).
        yield return ("permute", () =>
        {
            var k = new KernelBuilder("permute", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var shape = new Val[PermuteRank];
            var strides = new Val[PermuteRank];
            for (int d = 0; d < PermuteRank; d++)
            {
                shape[d] = k.PushInt($"shape{d}");
            }

            for (int d = 0; d < PermuteRank; d++)
            {
                strides[d] = k.PushInt($"stride{d}");
            }

            var (accumulate, first) = (k.PushInt("accumulate"), k.PushInt("first"));
            var total = shape[0];
            for (int d = 1; d < PermuteRank; d++)
            {
                total = total * shape[d];
            }

            Grid(k, total, i =>
            {
                var rest = i;
                var offset = first;
                for (int d = PermuteRank - 1; d >= 0; d--)
                {
                    offset = offset + rest % shape[d] * strides[d];
                    rest = rest / shape[d];
                }

                var v = x[offset];
                k.If(accumulate.Ne(0), () => y[i] = y[i] + v, () => y[i] = v);
            });
            return k.Build();
        });

        // y[o, i] (+)= scale · Σ_d x[o, d, i] for a [outer, dim, inner] view with inner > 1: one invocation per output
        // (neighbouring invocations read neighbouring i: coalesced); inner 1 goes to the sum_axis_rows row kernel.
        yield return ("sum_axis", () =>
        {
            var k = new KernelBuilder("sum_axis", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var (outer, dim, inner, scale, accumulate) = (k.PushInt("outer"), k.PushInt("dim"), k.PushInt("inner"), k.PushFloat("scale"), k.PushInt("accumulate"));
            Grid(k, outer * inner, idx =>
            {
                var (o, i) = (idx / inner, idx % inner);
                var acc = k.Local(0f);
                k.For(k.Int(0), dim, 1, d => acc.V = acc.V + x[(o * dim + d) * inner + i]);
                var v = scale * acc.V;
                k.If(accumulate.Ne(0), () => y[idx] = y[idx] + v, () => y[idx] = v);
            });
            return k.Build();
        });

        // dx[o, d, i] += scale · dy[o, i].
        yield return ("broadcast_axis", () =>
        {
            var k = new KernelBuilder("broadcast_axis", Block);
            var (dy, dx) = (k.Buffer("dy"), k.Buffer("dx"));
            var (outer, dim, inner, scale) = (k.PushInt("outer"), k.PushInt("dim"), k.PushInt("inner"), k.PushFloat("scale"));
            Grid(k, outer * dim * inner, idx =>
            {
                var (o, i) = (idx / (dim * inner), idx % inner);
                dx[idx] = dx[idx] + scale * dy[o * inner + i];
            });
            return k.Build();
        });

        // y[i, :] = one-hot of indices[i] over classes columns (indices clamped into range; the CPU throws).
        yield return ("one_hot", () =>
        {
            var k = new KernelBuilder("one_hot", Block);
            var (indices, y) = (k.Buffer("indices"), k.Buffer("y"));
            var (count, classes) = (k.PushInt("count"), k.PushInt("classes"));
            Grid(k, count * classes, idx =>
            {
                var (i, j) = (idx / classes, idx % classes);
                var hot = k.Clamp(indices.Int(i), k.Int(0), classes - 1);
                y[idx] = k.Select(j.Eq(hot), k.Float(1f), k.Float(0f));
            });
            return k.Build();
        });

        // y[i] = x[i] converted between float32 and int32 (the dispatcher's index conversions): a float
        // truncated toward zero, an integer rounded to the nearest float. One invocation per element.
        yield return ("convert_f32_i32", () =>
        {
            var k = new KernelBuilder("convert_f32_i32", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var n = k.PushInt("n");
            Grid(k, n, i => y[i] = x[i].ToInt());
            return k.Build();
        });

        yield return ("convert_i32_f32", () =>
        {
            var k = new KernelBuilder("convert_i32_f32", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var n = k.PushInt("n");
            Grid(k, n, i => y[i] = x.Int(i).ToFloat());
            return k.Build();
        });

        // Float32 to and from the 16-bit floats (ConvertElements), bit for bit the CPU's, NaNs included, with
        // CUDA's and HIP's names (DeviceConversions; PtxKernels.Conversions.cs): two values a word, element 2i in the low
        // half. Narrowing runs an invocation per word, 0 past the last element (RoundBFloat16 with the conversions' NaN,
        // RoundFloat16: integer work only); widening one per element, exactly (BFloat16At, Float16At: NaNs kept as they are).
        foreach (bool bfloat16 in (bool[])[true, false])
        {
            string name = bfloat16 ? "convert_f32_bf16" : "convert_f32_f16";
            yield return (name, () =>
            {
                var k = new KernelBuilder(name, Block);
                var (x, packed) = (k.Buffer("x"), k.Buffer("packed"));
                var n = k.PushInt("n");
                Grid(k, (n + 1) / 2, i =>
                {
                    var low = bfloat16 ? RoundBFloat16(k, x[2 * i]) : RoundFloat16(k, x[2 * i]);
                    var high = k.Local(k.UInt(0));
                    k.If(2 * i + 1 < n, () => high.V = bfloat16 ? RoundBFloat16(k, x[2 * i + 1]) : RoundFloat16(k, x[2 * i + 1]));
                    packed[i] = (low | high.V << 16).AsFloat();
                });
                return k.Build();
            });
        }

        yield return ("convert_bf16_f32", () =>
        {
            var k = new KernelBuilder("convert_bf16_f32", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var n = k.PushInt("n");
            Grid(k, n, i => y[i] = BFloat16At(k, x, i >> 1, i));
            return k.Build();
        });

        yield return ("convert_f16_f32", () =>
        {
            var k = new KernelBuilder("convert_f16_f32", Block);
            var (x, y) = (k.Buffer("x"), k.Buffer("y"));
            var n = k.PushInt("n");
            Grid(k, n, i => y[i] = Float16At(k, x, i >> 1, i));
            return k.Build();
        });

        // dtable[indices[i], :] += dy[i, :]: one invocation per column, walking the indices in order (repeated indices
        // add up without atomics). TODO(tuning): parallel over the indices for narrow tables.
        yield return ("scatter_add", () =>
        {
            var k = new KernelBuilder("scatter_add", Block);
            // Repeated ids add into one row in turn, each add loading what the previous one stored: dtable is reread
            // (one driver kept the first load, so the second add to a repeated id was lost).
            var (dy, indices, dtable) = (k.Buffer("dy"), k.Buffer("indices"), k.Buffer("dtable", reread: true));
            var (count, dim, vocabulary) = (k.PushInt("count"), k.PushInt("dim"), k.PushInt("vocabulary"));
            Grid(k, dim, d => k.For(k.Int(0), count, 1, i =>
            {
                var at = k.Clamp(indices.Int(i), k.Int(0), vocabulary - 1) * dim + d;
                dtable[at] = dtable[at] + dy[i * dim + d];
            }));
            return k.Build();
        });

        // Inverted dropout with the shared counter-based mask (DropoutMask.Keep): y = keep(i) ? x / (1 - p) : 0.
        yield return ("dropout", () => Dropout("dropout", accumulate: false));

        // dx += keep(i) ? dy / (1 - p) : 0, regenerating the same mask from the seed.
        yield return ("dropout_backward", () => Dropout("dropout_backward", accumulate: true));

        // factor[0] = min(1, maxNorm / sqrt(sumSquares[0])) (1 when the sum is 0). One invocation.
        yield return ("clip_factor", () =>
        {
            var k = new KernelBuilder("clip_factor", Block);
            var (sumSquares, factor) = (k.Buffer("sumSquares"), k.Buffer("factor"));
            var maxNorm = k.PushFloat("maxNorm");
            k.If(k.GlobalX.Eq(0), () =>
            {
                var sum = sumSquares[k.Int(0)];
                factor[k.Int(0)] = k.Select(sum > 0f, k.Min(k.Float(1f), maxNorm / k.Sqrt(sum)), k.Float(1f));
            });
            return k.Build();
        });
    }

    private static SpirvKernel Dropout(string name, bool accumulate)
    {
        var k = new KernelBuilder(name, Block);
        var (x, y) = (k.Buffer(accumulate ? "dy" : "x"), k.Buffer(accumulate ? "dx" : "y"));
        // The scale 1 / (1 - p) comes from the host: a shader's division may be approximate (AMD's is), and the kept
        // values must equal the CPU's exactly.
        var (n, p, scale, seed) = (k.PushInt("n"), k.PushFloat("p"), k.PushFloat("scale"), k.PushUInt("seed"));
        Grid(k, n, i =>
        {
            // MurmurHash3 finalizer of (index · golden ratio) ^ seed; the top 24 bits as a uniform number in [0, 1).
            var h = i.ToUInt() * k.UInt(0x9E3779B9u) ^ seed;
            h = h ^ h >> 16;
            h = h * k.UInt(0x85EBCA6Bu);
            h = h ^ h >> 13;
            h = h * k.UInt(0xC2B2AE35u);
            h = h ^ h >> 16;
            var u = (h >> 8).ToFloat() * (1f / 16777216f);
            var v = k.Select(u >= p, x[i] * scale, k.Float(0f));
            y[i] = accumulate ? y[i] + v : v;
        });
        return k.Build();
    }
}
