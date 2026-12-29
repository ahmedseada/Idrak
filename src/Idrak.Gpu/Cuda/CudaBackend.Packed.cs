// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Gpu.Cuda;

// Products of a packed weight whose tiles widen its words as they are loaded, so nothing of the weight is written to memory:
// the input's gradient g · Wᵀ of every packed format, and x · W of float16 weights (the other formats' are
// PackedMatMulLarge's). In float32 (PtxKernels.Gemm, packed) every element adds its terms in the float32 kernels' order, so
// it is the product's over the expanded weights bit for bit; in bfloat16 (PtxKernels.TensorCoreGemm, storedB and packed 4)
// the tensor cores are given the values the expanded weights would be rounded to.
internal sealed unsafe partial class CudaBackend : IPackedProducts
{
    // [int8, int4, bfloat16, float16] × [64, 128], transposed.
    private static readonly string[] PackedTransposedKernels =
        ["gemm64_int8_nt_f32", "gemm128_int8_nt_f32", "gemm64_int4_nt_f32", "gemm128_int4_nt_f32", "gemm64_bf16_nt_f32", "gemm128_bf16_nt_f32", "gemm64_f16_nt_f32", "gemm128_f16_nt_f32"];

    // Their variants under TuneOp.PackedTile: after the formats' own of x · W (PackedMatMulLarge, 0 to 2).
    private const int Float16Tile = 3, TransposedTile = 4;

    // int8, int4, bfloat16, float16 on the tensor cores, transposed; their variants for the split of k (TensorSplits): after the
    // float operands' own.
    private static readonly string[] PackedTransposedTensorKernels = ["gemm_tc_nt_int8w_lr_f32", "gemm_tc_nt_int4w_lr_f32", "gemm_tc_nt_bf16w_lr_f32", "gemm_tc_nt_f16w_lr_f32"];
    private const int TransposedSplits = 20, Float16Splits = 24;

    bool IPackedProducts.PackedMatMul(IPackedWeight weight, Storage x, Storage y, int m) =>
        weight is Float16Weight { Packed: var packed } && Float16Tiles(x, packed.Storage, y, m, weight.Columns, weight.Rows);

    bool IPackedProducts.PackedMatMulTransposed(IPackedWeight weight, Storage g, Storage dx, int m, float beta, Storage? dt, Storage? a, int rank)
    {
        var (format, packed, scales) = weight switch
        {
            IKernelPackedWeight { Format: var kind } w => ((int)kind, w.PackedValues, w.ScaleValues),
            Float16Weight w => (3, w.Packed, null),
            _ => (-1, null, null),
        };
        int k = weight.Rows, n = weight.Columns;                                    // dx [m, k] = g [m, n] · Wᵀ
        int perWord = format switch { 0 => 4, 1 => 8, _ => 2 };
        if (format < 0 || m < 1 || k < 1 || n < 1 || format < 2 && scales is null)
        {
            return false;
        }

        if (TensorProduct(m, k, n) is { } tensorCore)
        {
            return (dt is null || rank is >= 1 and <= 32) && tensorCore.TryGetValue(PackedTransposedTensorKernels[format], out var function)
                && LaunchPackedTensor(function, PackedTransposedTensorKernels[format], TransposedSplits + format, P(g), P(packed!.Storage), scales is null ? 0UL : P(scales.Storage), P(dx),
                    m, k, n, (n + perWord - 1) / perWord, beta, dt is null ? 0UL : P(dt), a is null ? 0UL : P(a), dt is null ? 0 : rank, lowRank: true);
        }

        if (dt is not null || !FitsPackedTiles(m, k, n))
        {
            return false;
        }

        var p = new PackedTiles(PackedTransposedKernels[2 * format], PackedTransposedKernels[2 * format + 1], P(g), P(packed!.Storage), P((scales ?? packed).Storage), m, k, n, true, beta);
        LaunchPackedTiles(TransposedTile + format, p, P(dx));
        return true;
    }

    public override void Float16MatMulKernel(Storage x, Storage packed, Storage y, int m, int n, int k)
    {
        if (!Float16Tiles(x, packed, y, m, n, k))
        {
            base.Float16MatMulKernel(x, packed, y, m, n, k);
        }
    }

    private bool Float16Tiles(Storage x, Storage packed, Storage y, int m, int n, int k)
    {
        if (m < 1 || n < 1 || k < 1)
        {
            return false;
        }

        if (TensorProduct(m, n, k) is { } tensorCore)
        {
            return tensorCore.TryGetValue("gemm_tc_nn_f16w_f32", out var function)
                && LaunchPackedTensor(function, "gemm_tc_nn_f16w_f32", Float16Splits, P(x), P(packed), 0UL, P(y), m, n, k, (n + 1) / 2, 0f, 0UL, 0UL, 0, lowRank: false);
        }

        if (!FitsPackedTiles(m, n, k))
        {
            return false;
        }

        LaunchPackedTiles(Float16Tile, new PackedTiles("gemm64_f16_f32", "gemm128_f16_f32", P(x), P(packed), P(packed), m, n, k, false, 0f), P(y));
        return true;
    }

    // The bfloat16 kernels where a float product of the shape runs on them (BatchedMatMulKernel's own choice), else null.
    private Dictionary<string, IntPtr>? TensorProduct(int m, int n, int k) =>
        MixedPrecision.Current == MatMulPrecision.BFloat16 && OnTensorCores(1, m, n, k, transA: false) ? TensorCoreKernels() : null;

    // Products the tiled float32 kernels run: not the few rows that the row kernels take, whose sums are split otherwise, nor
    // another precision's; within the grid.
    private bool FitsPackedTiles(int m, int n, int k) => !RunsAsRows(m, n, k, transA: false)
        && (MixedPrecision.Current == MatMulPrecision.Float32 || !OnTensorCores(1, m, n, k, transA: false))
        && (m + 63L) / 64 <= (_limits.MaxGridY > 0 ? _limits.MaxGridY : 65535);

    // c [m, n] = beta · c + a [m, k] · op(W) (+ u · v): W's words given to a bfloat16 kernel, `words` a row of W's.
    private bool LaunchPackedTensor(IntPtr function, string name, int variant, ulong a, ulong packed, ulong scales, ulong c, int m, int n, int k, int words, float beta,
        ulong u, ulong v, int rank, bool lowRank)
    {
        if (_profile is not null)
        {
            _profileLabel = $"{name} {m}x{n}x{k}{(rank == 0 ? "" : $"+{rank}")}";
            _profileFlops = 2.0 * m * n * (k + rank);
        }

        void Run(int splits, ulong target)
        {
            const int T = PtxKernels.TensorTile;
            ReadOnlySpan<ulong> args = [a, packed, target, U(m), U(n), U(k), F(beta), 0UL, 0UL, 0UL, 0UL, U(k), U(words), U(n), scales, u, v, U(rank)];
            LaunchTensor(function, (n + T - 1) / T, (m + T - 1) / T, T, splits, (uint)splits, lowRank ? args : args[..^3]);
        }

        Run(TensorSplits(m, n, k, beta, c, n, variant, Run, rank), c);
        Interlocked.Increment(ref TensorCoreLaunches);
        return true;
    }

    // c [m, n] = beta · c + a [m, k] · op(W), W's words widened tile by tile.
    private readonly record struct PackedTiles(string Small, string Large, ulong A, ulong Packed, ulong Scales, int M, int N, int K, bool Transposed, float Beta);

    // The tile measured per shape as the other products' is, into `target` or, where that is added to, into scratch memory.
    private void LaunchPackedTiles(int variant, PackedTiles p, ulong target)
    {
        var key = new TuneKey(TuneOp.PackedTile, variant, p.M, p.N, p.K, p.Beta == 0f ? 0 : 1);
        int formula = (long)((p.M + 127) / 128) * ((p.N + 127) / 128) >= Math.Max(1, _multiprocessors) ? 128 : 64;
        if (!TryTuned(key, FloatTiles, formula, out int tile))
        {
            tile = formula;
            if (p.Beta == 0f)
            {
                tile = Tune(key, FloatTiles, formula, t => LaunchPackedTile(p, t, target));
            }
            else
            {
                WithScratch((long)p.M * p.N, scratch => tile = Tune(key, FloatTiles, formula, t => LaunchPackedTile(p, t, scratch)));
            }
        }

        LaunchPackedTile(p, tile, target);
    }

    private void LaunchPackedTile(in PackedTiles p, int tile, ulong target)
    {
        if (_profile is not null)
        {
            _profileLabel = $"{(tile == 128 ? p.Large : p.Small)} {p.M}x{p.N}x{p.K}";
            _profileFlops = 2.0 * p.M * p.N * p.K;
        }

        Launch(K(tile == 128 ? p.Large : p.Small), (uint)((p.N + tile - 1) / tile), (uint)((p.M + tile - 1) / tile), 1, PtxKernels.GemmThreads, 1,
            p.A, p.Packed, target, U(p.M), U(p.N), U(p.K), U(0), U(p.Transposed ? 1 : 0), F(p.Beta), 0UL, 0UL, 0UL, p.Scales);
    }
}
