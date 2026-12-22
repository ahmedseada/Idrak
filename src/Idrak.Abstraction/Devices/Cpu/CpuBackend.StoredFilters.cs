// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Devices.Cpu;

// A convolution's filters kept as their checkpoint stores them (a bfloat16 or float16 checkpoint's): the composed
// convolution's products by them (Backend.FilterProducts) read each filter value through its element read where the
// product's step uses it (WithVector), never packed or staged wider. Each output's sum takes its terms in the order of the
// sum, from 0, one fused multiply-add a term: the float32 product's order (CpuBackend.Products.cs), so the bits of its
// float32 filters. A filter of a type not read so goes to the float32 product's typed path.
internal sealed unsafe partial class CpuBackend
{
    // Outputs of the forward pass a row kernel's row takes: a block of positions, every filter of the group.
    private const int FilterBlock = 16;

    protected override void FilterProducts(Storage a, Storage weight, Storage c, int groups, int m, int n, int k, bool transposed) =>
        HostFilterProducts(a, weight, c, groups, m, n, k, transposed);

    /// <summary>
    /// The composed convolution's products by its filters (<see cref="Backend.FilterProducts"/>) on the CPU, where a
    /// device's products do not read the filters' type: filters of a type read a value at a time in registers by the
    /// stored products here, any other by the float32 product (BatchedMatMul, a typed B read through its type).
    /// </summary>
    internal void HostFilterProducts(Storage a, Storage weight, Storage c, int groups, int m, int n, int k, bool transposed)
    {
        if (NativeFloats(weight) || !NativeFloats(a) || !NativeFloats(c) || Wide64(a, weight, c) || groups <= 0 || m <= 0 || n <= 0 || !ElementReadable(weight))
        {
            BatchedMatMul(a, weight, c, groups, m, n, k, false, transposed, 0f);
            return;
        }

        if (k <= 0)
        {
            D(c).AsSpan(0, groups * m * n).Clear();
            return;
        }

        fixed (float* pa = D(a), ww = D(weight), pc = V(c))
        {
            if (!transposed)
            {
                var input = new FilterInput(pa, k, pc, groups, m, n, k);
                WithVector(weight, (byte*)ww, ref input);
                return;
            }

            // The patches a group at a time with their positions along the rows ([groups, k, m]), so a step reads a vector of
            // positions at one term of the sum (the patches are the run's own values, not the stored filters).
            long count = (long)groups * m * k;
            var rented = ArrayPool<float>.Shared.Rent(checked((int)count));
            try
            {
                fixed (float* pt = rented)
                {
                    var transpose = new PatchColumns(pa, pt, m, k);
                    Rows(CpuLaneSites.FilterPatches, transpose, groups * k, m, 1);
                    var forward = new FilterForward(pt, pc, groups, m, n, k);
                    WithVector(weight, (byte*)ww, ref forward);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rented);
            }
        }
    }

    // Row (g, p) of the transposed patches: column p of group g's patches [m, k].
    private readonly struct PatchColumns(float* a, float* t, int m, int k) : IRowKernel
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Row<TV, TF>(int r, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int g = r / k, p = r % k;
            float* source = a + (long)g * m * k + p, target = t + ((long)g * k + p) * m;
            for (int i = 0; i < m; i++)
            {
                target[i] = source[(long)i * k];
            }
        }

        public void Redirect(ref Scratch scratch)
        {
        }
    }

    // The forward pass's products: c [g, i, j] = Σ_p a [g, i, p] · W [g·n + j, p], the patches transposed ([g, p, i]).
    private readonly struct FilterForward(float* t, float* c, int groups, int m, int n, int k) : IVectorUser
    {
        public bool Run<TG>(TG filters) where TG : struct, IVectorRead
        {
            int blocks = (m + FilterBlock - 1) / FilterBlock;
            Rows(CpuLaneSites.FilterProducts, new FilterForwardRows<TG>(t, filters, c, groups, m, n, k, blocks), groups * blocks, n, FilterBlock * Math.Max(1, Math.Min(k, 1 << 16)));
            return true;
        }
    }

    // Row (g, block): positions [block·16, + 16) of group g against each of its n filters, four filters at a time; each
    // filter value made float32 by its read where the step multiplies by it.
    private struct FilterForwardRows<TG>(float* t, TG filters, float* c, int groups, int m, int n, int k, int blocks) : IRowKernel where TG : struct, IVectorRead
    {
        private float* _c = c;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int r, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int g = r / blocks, first = r % blocks * FilterBlock, last = Math.Min(m, first + FilterBlock);
            float* patches = t + (long)g * k * m, outputs = _c + (long)g * m * n;
            long row = (long)g * n * k;
            int i = first;
            if (TF.Count > 1)
            {
                for (; i + TF.Count <= last; i += TF.Count)
                {
                    Positions<TV, TF>(patches + i, outputs, i, row);
                }
            }

            for (; i < last; i++)
            {
                Positions<float, F1>(patches + i, outputs, i, row);
            }
        }

        // Outputs [i, i + TF.Count) of every filter of the group (filter j's row of the filters at element row + j·k).
        [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
        private readonly void Positions<TV, TF>(float* patches, float* outputs, int i, long row) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            float* lanes = stackalloc float[4 * 16];
            int j = 0;
            for (; j + 4 <= n; j += 4)
            {
                TV s0 = TF.All(0f), s1 = s0, s2 = s0, s3 = s0;
                long w0 = row + (long)j * k, w1 = w0 + k, w2 = w1 + k, w3 = w2 + k;
                for (int p = 0; p < k; p++)
                {
                    TV x = TF.Load(patches + (long)p * m);
                    s0 = TF.Fma(x, TF.All(filters.One((nint)(w0 + p))), s0);
                    s1 = TF.Fma(x, TF.All(filters.One((nint)(w1 + p))), s1);
                    s2 = TF.Fma(x, TF.All(filters.One((nint)(w2 + p))), s2);
                    s3 = TF.Fma(x, TF.All(filters.One((nint)(w3 + p))), s3);
                }

                TF.Store(lanes, s0);
                TF.Store(lanes + 16, s1);
                TF.Store(lanes + 32, s2);
                TF.Store(lanes + 48, s3);
                for (int l = 0; l < TF.Count; l++)
                {
                    float* at = outputs + (long)(i + l) * n + j;
                    at[0] = lanes[l];
                    at[1] = lanes[16 + l];
                    at[2] = lanes[32 + l];
                    at[3] = lanes[48 + l];
                }
            }

            for (; j < n; j++)
            {
                TV s = TF.All(0f);
                long w = row + (long)j * k;
                for (int p = 0; p < k; p++)
                {
                    s = TF.Fma(TF.Load(patches + (long)p * m), TF.All(filters.One((nint)(w + p))), s);
                }

                TF.Store(lanes, s);
                for (int l = 0; l < TF.Count; l++)
                {
                    outputs[(long)(i + l) * n + j] = lanes[l];
                }
            }
        }

        public void Redirect(ref Scratch scratch) => _c = scratch.Take((long)groups * m * n);
    }

    /// <summary>
    /// c [m, n] = a · W of a stored W [k, n] (a recurrent layer's weights), a's rows <paramref name="lda"/> floats apart:
    /// each W value made float32 by its element read where the step multiplies by it, each output's sum over the k terms
    /// in order from 0 (the float32 product's order: its bits). False where W's type is not read so.
    /// </summary>
    internal static bool StoredRowsProduct(IElementType type, float* words, float* a, long lda, float* c, int m, int n, int k)
    {
        if (m <= 0 || n <= 0)
        {
            return true;
        }

        var input = new FilterInput(a, lda, c, 1, m, n, k);
        return WithVector(type, (byte*)words, ref input);
    }

    // The input gradient's products: c [g, i, j] = Σ_f a [g, i, f] · W [g·k + f, j], a's rows `lda` floats apart.
    private readonly struct FilterInput(float* a, long lda, float* c, int groups, int m, int n, int k) : IVectorUser
    {
        public bool Run<TG>(TG filters) where TG : struct, IVectorRead
        {
            if (k <= 0)
            {
                new Span<float>(c, groups * m * n).Clear();
                return true;
            }

            Rows(CpuLaneSites.FilterProductsInput, new FilterInputRows<TG>(a, lda, filters, c, groups, m, n, k), groups * m, n, Math.Max(1, Math.Min(k, 1 << 16)));
            return true;
        }
    }

    // Row (g, i): its n outputs, a step's vector of them at a time, each term's filter values made float32 by their read.
    private struct FilterInputRows<TG>(float* a, long lda, TG filters, float* c, int groups, int m, int n, int k) : IRowKernel where TG : struct, IVectorRead
    {
        private float* _c = c;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int r, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int g = r / m;
            float* row = a + (long)r * lda, outputs = _c + (long)r * n;
            long first = (long)g * k * n;
            int j = 0;
            if (TF.Count > 1)
            {
                for (; j + TF.Count <= n; j += TF.Count)
                {
                    Outputs<TV, TF>(row, outputs, first, j);
                }
            }

            for (; j < n; j++)
            {
                Outputs<float, F1>(row, outputs, first, j);
            }
        }

        // Outputs [j, j + TF.Count): each a sum over the k terms in order, from 0.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private readonly void Outputs<TV, TF>(float* row, float* outputs, long first, int j) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            TV s = TF.All(0f);
            for (int f = 0; f < k; f++)
            {
                s = TF.Fma(TF.All(row[f]), filters.At<TV, TF>((nint)(first + (long)f * n + j)), s);
            }

            TF.Store(outputs + j, s);
        }

        public void Redirect(ref Scratch scratch) => _c = scratch.Take((long)groups * m * n);
    }
}
