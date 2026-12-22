// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// HIP's row operations on its own GCN kernels (GcnKernels.Rows.cs), where CUDA overrides them and with CUDA's argument
// rules: RMS norm with and without gain, layer norm fused, its training forward and its gradients, softmax and
// log-softmax, the scaled masked softmax and log-softmax top-k. Each launches blocks of the kernel's declared 256 over
// min(rows, the device's grid) blocks (the kernels walk the rows grid-stride, so any grid covers them; rule 84: the
// device's reported limit), labelled for --profile with its shape and floating-point operations (Cost, from the table at
// the top of GcnKernels.Rows.cs). Each takes the host fallback when the kernels are unavailable, as every operation
// without a kernel does, and for a row of no columns (the CPU's own answer).
internal sealed unsafe partial class HipBackend
{
    // Rows of a layer norm's gamma and beta gradients one block sums (CUDA's LayerNormBackwardKernel's 64): several
    // chunks' sums are added in chunk order by fold_chunks_f32 (rule 86), never by atomics.
    private const int ParameterChunk = 64;

    /// <summary>
    /// A kernel's floating-point operations and global-memory bytes per element, from the tables at the top of
    /// <c>GcnKernels.Rows.cs</c>, <c>.Pointwise.cs</c>, <c>.Attention.cs</c>, <c>.Shapes.cs</c> and <c>.Decoding.cs</c>
    /// (<paramref name="k"/>: the top-k's picks; masked softmax and
    /// log-softmax with their own byte counts, the adding permute and strided copy too; an attention kernel's per row, position
    /// and dimension); (0, 0) for a kernel the tables do not list (the products: <see cref="ProductCost"/>). The profile's
    /// labels and <c>--bench-hip</c>'s rates read them.
    /// </summary>
    internal static (double Flops, double Bytes) Cost(string kernel, int k = 0, bool variant = false) => kernel switch
    {
        "rms_norm_f32" => (3, 12),
        "rms_norm_affine_f32" => (5, 16),
        "layernorm_fused_f32" or "layernorm_train_f32" => (8, 24),
        "layernorm_bwd_f32" => (14, 32),
        "layernorm_bwd_params_f32" => (5, 8),
        "fold_chunks_f32" => (1, 4),
        "softmax_f32" => (6, variant ? 16 : 20),                                // variant: log-softmax
        "scale_mask_softmax_f32" => (8, variant ? 24 : 28),                      // variant: no mask
        "log_softmax_topk_f32" => (5 + 4.0 * k, 8 + 4.0 * k),
        "affine_f32" => (2, 8),
        "axpy_f32" or "muladd_f32" => (2, kernel == "axpy_f32" ? 12 : 16),
        "add_f32" or "sub_f32" or "mul_f32" or "add_rowvec_f32" => (1, 12),
        "max_f32" or "min_f32" => (2, 12),
        "relu_f32" or "square_f32" or "abs_f32" or "sign_f32" => (1, 8),
        "sigmoid_f32" => (28, 8),
        "tanh_f32" => (38, 8),
        "gelu_f32" => (46, 8),
        "gelu_erf_f32" => (45, 8),
        "silu_f32" => (29, 8),
        "exp_f32" => (10, 8),
        "log_f32" => (9, 8),
        "sqrt_f32" => (7, 8),
        "sin_f32" or "cos_f32" => (32, 8),
        "fill_f32" => (0, 4),
        "softmax_ce_rows_f32" => (8, 12),                                       // per logit (GcnKernels.Parity.cs)
        _ => AttentionShapeCost(kernel, variant) is { Bytes: > 0 } cost ? cost : RoutingCost(kernel) is { Bytes: > 0 } routing ? routing : DecodingCost(kernel, k),
    };

    // A row kernel for `rows` × `cols`, or null: the kernels unavailable, or rows of no columns.
    private GcnFunction? RowKernel(GcnKernelRef kernel, int cols) => cols > 0 ? Gcn(kernel) : null;

    // Launches a row kernel over min(rows, the device's grid) blocks, labelled for the profile with its shape and work.
    private void LaunchRows(GcnFunction function, int rows, int cols, double flopsPerElement, params ReadOnlySpan<ulong> values)
    {
        if (rows <= 0)
        {
            return;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {rows}x{cols}"), flopsPerElement * rows * cols);
        }

        LaunchKernel(function, (uint)Math.Min(rows, DeviceLimits.MaxGridDimX), 1, values);
    }

    public override void RmsNormKernel(Storage x, Storage y, Storage inv, int rows, int cols, float eps)
    {
        if (RowKernel(Kernel.RmsNormF32, cols) is not { } f)
        {
            base.RmsNormKernel(x, y, inv, rows, cols, eps);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name).Flops, P(x), P(y), P(inv), U(cols), F(eps), U(rows));
    }

    // rms_norm_affine_f32 reads the gain as float32 words: a gain stored as its type (bf16, f16, ...) takes its type's own
    // kernel (HipBackend.StoredOperands.cs, the gain read through its type in registers), else the host's path, which reads
    // it through its type, never its words as float bits.
    [ReadsStored(nameof(gain))]
    public override void RmsNormAffineKernel(Storage x, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        if (cols > 0 && StoredOperand(gain) && StoredOperandKernel(gain, GcnKernels.StoredRmsNormAffine) is ({ } typed, var tables))
        {
            LaunchRows(typed, rows, cols, Cost(typed.Name).Flops, WithTables([P(x), P(gain), P(y), U(cols), F(eps), F(offset), U(rows)], 3, tables));
            return;
        }

        if (StoredOperand(gain) || RowKernel(Kernel.RmsNormAffineF32, cols) is not { } f)
        {
            base.RmsNormAffineKernel(x, gain, y, rows, cols, eps, offset);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name).Flops, P(x), P(gain), P(y), U(cols), F(eps), F(offset), U(rows));
    }

    // Gamma and beta of one stored type: its own kernel (both read through it), as the gain's; any other pair the host's.
    private (GcnFunction Function, Storage? Tables)? StoredPair(Storage gamma, Storage beta, int which) =>
        StoredOperand(gamma) && StoredOperand(beta) && Equals(gamma.Description, beta.Description) ? StoredOperandKernel(gamma, which) : null;

    [ReadsStored(nameof(gamma), nameof(beta))]
    public override void LayerNormFusedKernel(Storage x, Storage gamma, Storage beta, Storage y, int rows, int cols, float eps)
    {
        if (cols > 0 && StoredPair(gamma, beta, GcnKernels.StoredLayerNorm) is ({ } typed, var tables))
        {
            LaunchRows(typed, rows, cols, Cost(typed.Name).Flops, WithTables([P(x), P(gamma), P(beta), P(y), U(cols), F(eps), U(rows)], 4, tables));
            return;
        }

        if (StoredOperand(gamma) || StoredOperand(beta) || RowKernel(Kernel.LayernormFusedF32, cols) is not { } f)
        {
            base.LayerNormFusedKernel(x, gamma, beta, y, rows, cols, eps);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name).Flops, P(x), P(gamma), P(beta), P(y), U(cols), F(eps), U(rows));
    }

    [ReadsStored(nameof(gamma), nameof(beta))]
    public override void LayerNormTrainKernel(Storage x, Storage gamma, Storage beta, Storage y, Storage stats, int rows, int cols, float eps)
    {
        if (cols > 0 && StoredPair(gamma, beta, GcnKernels.StoredLayerNormTrain) is ({ } typed, var tables))
        {
            LaunchRows(typed, rows, cols, Cost(typed.Name).Flops, WithTables([P(x), P(gamma), P(beta), P(y), P(stats), U(cols), F(eps), U(rows)], 5, tables));
            return;
        }

        if (StoredOperand(gamma) || StoredOperand(beta) || RowKernel(Kernel.LayernormTrainF32, cols) is not { } f)
        {
            base.LayerNormTrainKernel(x, gamma, beta, y, stats, rows, cols, eps);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name).Flops, P(x), P(gamma), P(beta), P(y), P(stats), U(cols), F(eps), U(rows));
    }

    [ReadsStored(nameof(gamma))]
    public override void LayerNormBackwardKernel(Storage x, Storage gamma, Storage dy, Storage stats, Storage? dx, Storage? dgamma, Storage? dbeta, int rows, int cols)
    {
        int chunks = (int)(((long)Math.Max(rows, 0) + ParameterChunk - 1) / ParameterChunk);
        // A gamma stored as its type: its type's own backward kernel (gamma read through it); the parameters' kernels read no gamma.
        var stored = StoredOperand(gamma) && cols > 0 ? StoredOperandKernel(gamma, GcnKernels.StoredLayerNormBackward) : null;
        var backward = stored is ({ } typedBackward, _) ? typedBackward : RowKernel(Kernel.LayernormBwdF32, cols);
        var parameters = RowKernel(Kernel.LayernormBwdParamsF32, cols);
        var fold = RowKernel(Kernel.FoldChunksF32, cols);
        if (StoredOperand(gamma) && stored is null || backward is null || parameters is null || fold is null || chunks > DeviceLimits.MaxGridDimY || 2L * chunks * cols > int.MaxValue)
        {
            // A gamma stored as its type (the kernels read float32 words), no kernels, rows of no columns, more chunks than
            // the device's grid holds in y (a larger chunk would change the order of the sums, rule 86) or partials past one
            // storage: the host's.
            base.LayerNormBackwardKernel(x, gamma, dy, stats, dx, dgamma, dbeta, rows, cols);
            return;
        }

        if (rows <= 0)
        {
            return;
        }

        if (dx is not null)
        {
            LaunchRows(backward, rows, cols, Cost(backward.Name).Flops, WithTables([P(x), P(gamma), P(dy), P(stats), P(dx), U(cols), U(rows)], 5, stored?.Tables));
        }

        if (dgamma is null && dbeta is null)
        {
            return;
        }

        // Chunks of rows in parallel (grid y); several chunks' sums are added in chunk order by fold_chunks_f32.
        var partials = chunks > 1 ? Allocate(2 * chunks * cols, zeroed: false) : null;
        try
        {
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{parameters.Name} {rows}x{cols}"), Cost(parameters.Name).Flops * rows * cols);
            }

            LaunchKernel(parameters, BlocksFor(cols, parameters.Block), (uint)chunks,
                P(x), P(dy), P(stats), dgamma is null ? 0UL : P(dgamma), dbeta is null ? 0UL : P(dbeta), partials is null ? P(x) : P(partials), U(rows), U(cols), U(ParameterChunk));
            if (partials is not null)
            {
                if (dgamma is not null)
                {
                    Fold(fold, P(partials), P(dgamma), cols, chunks);
                }

                if (dbeta is not null)
                {
                    Fold(fold, P(partials) + (ulong)chunks * (ulong)cols * sizeof(float), P(dbeta), cols, chunks);
                }
            }
        }
        finally
        {
            partials?.Release();                                                 // reused in stream order
        }
    }

    // y[i] += Σ over the chunks of partials[c · cols + i], in chunk order.
    private void Fold(GcnFunction fold, ulong partials, ulong y, int cols, int chunks)
    {
        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{fold.Name} {chunks}x{cols}"), Cost(fold.Name).Flops * chunks * cols);
        }

        LaunchKernel(fold, BlocksFor(cols, fold.Block), 1, partials, y, U(cols), U(chunks), U(cols));
    }

    public override void SoftmaxKernel(Storage x, Storage y, int rows, int cols, bool log)
    {
        if (RowKernel(Kernel.SoftmaxF32, cols) is not { } f)
        {
            base.SoftmaxKernel(x, y, rows, cols, log);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name, variant: log).Flops, P(x), P(y), U(cols), U(log ? 1 : 0), U(rows));
    }

    public override void ScaleMaskSoftmaxKernel(Storage x, Storage? mask, Storage y, int rows, int cols, int maskRows, float scale)
    {
        if (RowKernel(Kernel.ScaleMaskSoftmaxF32, cols) is not { } f)
        {
            base.ScaleMaskSoftmaxKernel(x, mask, y, rows, cols, maskRows, scale);
            return;
        }

        // No mask: x stands for the mask pointer, one mask row, hasmask 0 (G3b's rule, CUDA's arguments).
        LaunchRows(f, rows, cols, Cost(f.Name, variant: mask is null).Flops, P(x), mask is null ? P(x) : P(mask), P(y),
            U(cols), U(mask is null ? 1 : Math.Max(maskRows, 1)), F(scale), U(mask is null ? 0 : 1), U(rows));
    }

    [ReadsStored(nameof(indices))]
    public override void LogSoftmaxTopKKernel(Storage x, Storage values, Storage indices, int rows, int cols, int k)
    {
        if (RowKernel(Kernel.LogSoftmaxTopkF32, cols) is not { } f || k < 0 || !IndexWords(indices))
        {
            // The kernel writes int32 columns: float32 or 64-bit ones are the host's (Backend.IndexWords).
            base.LogSoftmaxTopKKernel(x, values, indices, rows, cols, k);
            return;
        }

        LaunchRows(f, rows, cols, Cost(f.Name, k).Flops, P(x), P(values), P(indices), U(cols), U(k), U(rows));
    }
}
