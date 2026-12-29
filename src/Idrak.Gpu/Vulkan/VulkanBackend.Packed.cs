// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Gpu.Vulkan;

// Products of a packed weight in float32 whose tiles widen its words as they are staged (VulkanKernels.PackedGemm): the
// input's gradient g · Wᵀ of every packed format, and x · W of float16 weights (the other formats' are
// PackedMatMulLarge's). Every output adds its terms in batched_matmul's order, so it is the product's over the expanded
// weights bit for bit, and nothing of the weight is written to memory.
internal sealed unsafe partial class VulkanBackend : IPackedProducts
{
    // int8, int4, bfloat16, float16.
    private static readonly string[] PackedTransposedKernels = ["int8_gemm_nt", "int4_gemm_nt", "bf16_gemm_nt", "f16_gemm_nt"];

    // Their variants under VulkanTuneOp.PackedPrompt: after the formats' own of x · W (0 to 2).
    private const int Float16Tile = 3, TransposedTile = 4;

    bool IPackedProducts.PackedMatMul(IPackedWeight weight, Storage x, Storage y, int m) =>
        weight is Float16Weight { Packed: var packed } && Float16Tiles(x, packed.Storage, y, m, weight.Columns, weight.Rows);

    bool IPackedProducts.PackedMatMulTransposed(IPackedWeight weight, Storage g, Storage dx, int m, float beta, Storage? dt, Storage? a, int rank)
    {
        var (format, packed, scales) = weight switch
        {
            IKernelPackedWeight { Format: var kind } w => ((int)kind, w.PackedValues.Storage, w.ScaleValues?.Storage),
            Float16Weight w => (3, w.Packed.Storage, null),
            _ => (-1, null!, null),
        };
        return format >= 0 && dt is null && PackedTiles(PackedTransposedKernels[format], TransposedTile + format, g, packed, scales, dx, m, weight.Rows, weight.Columns, beta);
    }

    public override void Float16MatMulKernel(Storage x, Storage packed, Storage y, int m, int n, int k)
    {
        if (!Float16Tiles(x, packed, y, m, n, k))
        {
            base.Float16MatMulKernel(x, packed, y, m, n, k);
        }
    }

    private bool Float16Tiles(Storage x, Storage packed, Storage y, int m, int n, int k) =>
        PackedTiles("f16_gemm", Float16Tile, x, packed, null, y, m, n, k, null);

    // c [m, n] = a [m, k] · op(W) (+ beta · c, transposed) at the width measured for the shape. False when the operands do not
    // fit the device's bindings or workgroup counts, or the products run in another precision (the cooperative matrices').
    private bool PackedTiles(string kernel, int variant, Storage a, Storage packed, Storage? scales, Storage c, int m, int n, int k, float? beta)
    {
        if (m < 1 || n < 1 || k < 1 || MixedPrecision.Current != MatMulPrecision.Float32 || !FitPacked(a, packed, scales, c))
        {
            return false;
        }

        Span<int> buffer = stackalloc int[3];                                  // CandidateWidths: at most three
        int count = 0;
        foreach (int width in CandidateWidths)
        {
            int edge = VulkanKernels.PackedGemmEdge(width);
            if ((n + edge - 1) / edge <= Limits.MaxGroupsX && (m + edge - 1) / edge <= Limits.MaxGroupsY)
            {
                buffer[count++] = width;
            }
        }

        if (count == 0)
        {
            return false;
        }

        ReadOnlySpan<int> widths = buffer[..count];
        var key = new VulkanTuneKey(VulkanTuneOp.PackedPrompt, variant, m, n, k, beta is null or 0f ? 0 : 1);
        if (!TryTuned(key, out int chosen) || widths.IndexOf(chosen) < 0)
        {
            chosen = CanTune && count > 1 ? MeasurePackedTiles(key, widths.ToArray(), kernel, a, packed, scales, m, n, k, beta) : widths[0];
        }

        RunPackedTiles(kernel, chosen, a, packed, scales, c, m, n, k, beta);
        return true;
    }

    // The fastest width, each writing a scratch output; apart from PackedTiles so its usual calls make no closure.
    private int MeasurePackedTiles(VulkanTuneKey key, int[] widths, string kernel, Storage a, Storage packed, Storage? scales, int m, int n, int k, float? beta)
    {
        int chosen = widths[0];
        WithScratch([checked(m * n)], scratch => chosen = Tune(key, widths, widths[0], width => RunPackedTiles(kernel, width, a, packed, scales, scratch[0], m, n, k, beta)));
        return chosen;
    }

    private void RunPackedTiles(string kernel, int width, Storage a, Storage packed, Storage? scales, Storage c, int m, int n, int k, float? beta)
    {
        int edge = VulkanKernels.PackedGemmEdge(width);
        Span<byte> bytes = stackalloc byte[16];
        var push = new Push(bytes).I(m).I(n).I(k);
        if (beta is { } kept)
        {
            push = push.F(kept);
        }

        uint groupsX = (uint)((n + edge - 1) / edge), groupsY = (uint)((m + edge - 1) / edge);
        if (scales is null)
        {
            RunAt(kernel, width, groupsX, groupsY, 1, [a, packed, c], push.Bytes);
        }
        else
        {
            RunAt(kernel, width, groupsX, groupsY, 1, [a, packed, scales, c], push.Bytes);
        }
    }
}
