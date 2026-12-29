// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The operations over groups of values side by side in a row (PtxKernels.Groups.cs), one launch each (their counts are the
// elements of a storage, so they fit the kernels' 32-bit indices).
internal sealed unsafe partial class CudaBackend
{
    public override void RmsNormGroupsKernel(Storage x, Storage gain, Storage y, int rows, int groups, int cols, float eps, float offset)
    {
        if (rows > 0 && cols > 0)
        {
            LaunchRows(K("rms_norm_groups_f32"), rows, P(x), P(gain), P(y), U(groups), U(cols), F(eps), F(offset), U(rows));
        }
    }

    public override void SiluScaledKernel(Storage x, Storage y, int n, float scale) => Launch1D(K("silu_scaled_f32"), n, P(x), P(y), F(scale), U(n));

    public override void GatedGroupSumKernel(Storage x, Storage gates, Storage y, int outer, int groups, int inner, float scale)
    {
        int n = outer * inner;
        Launch1D(K("gated_group_sum_f32"), n, P(x), P(gates), P(y), U(groups), U(inner), F(scale), U(n));
    }

    public override void AddGatedGroupsKernel(Storage x, Storage added, Storage gates, Storage y, int outer, int groups, int inner, float scale, float gain)
    {
        int n = outer * groups * inner;
        Launch1D(K("add_gated_groups_f32"), n, P(x), P(added), P(gates), P(y), U(groups), U(inner), F(scale), F(gain), U(n));
    }
}
