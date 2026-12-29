// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The operations over groups of values side by side in a row (VulkanKernels.Groups.cs), one dispatch each. A storage past
// one binding takes the composed operations, which take their own fallbacks.
internal sealed partial class VulkanBackend
{
    public override void RmsNormGroupsKernel(Storage x, Storage gain, Storage y, int rows, int groups, int cols, float eps, float offset)
    {
        if (!Fit(x, gain, y))
        {
            base.RmsNormGroupsKernel(x, gain, y, rows, groups, cols, eps, offset);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Rows("rms_norm_groups", rows, cols, [x, gain, y], new Push(b).I(rows).I(groups).I(cols).F(eps).F(offset).Bytes);
    }

    public override void SiluScaledKernel(Storage x, Storage y, int n, float scale)
    {
        if (!Fit(x, y))
        {
            base.SiluScaledKernel(x, y, n, scale);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid("silu_scaled", n, [x, y], new Push(b).I(n).F(scale).Bytes);
    }

    public override void GatedGroupSumKernel(Storage x, Storage gates, Storage y, int outer, int groups, int inner, float scale)
    {
        if (!Fit(x, gates, y))
        {
            base.GatedGroupSumKernel(x, gates, y, outer, groups, inner, scale);
            return;
        }

        int n = outer * inner;
        Span<byte> b = stackalloc byte[16];
        Grid("gated_group_sum", n, [x, gates, y], new Push(b).I(n).I(groups).I(inner).F(scale).Bytes);
    }

    public override void AddGatedGroupsKernel(Storage x, Storage added, Storage gates, Storage y, int outer, int groups, int inner, float scale, float gain)
    {
        if (!Fit(x, added, gates, y))
        {
            base.AddGatedGroupsKernel(x, added, gates, y, outer, groups, inner, scale, gain);
            return;
        }

        int n = outer * groups * inner;
        Span<byte> b = stackalloc byte[20];
        Grid("add_gated_groups", n, [x, added, gates, y], new Push(b).I(n).I(groups).I(inner).F(scale).F(gain).Bytes);
    }
}
