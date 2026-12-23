// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The bfloat16 term lanes on NV cooperative_matrix2 (VulkanKernels.Coop2Terms.cs): each stages a stored float32 operand as
// its words and makes its three exact bfloat16 terms in registers, where a KHR matrix (its operands only from memory) would
// need its terms staged in workgroup memory a step. Made where the device reports a workgroup-scope shape of bfloat16
// operands and float32 sums whose granularities divide the lanes' blocks of 16 values, and the parts the lanes use
// (workgroup scope, flexible dimensions, conversions, per-element operations); offered where this backend enables
// cooperative_matrix2 and bfloat16 matrices (IDRAK_VULKAN_HIDE coop2, coop.bf16 or coop hides them), each a measured
// candidate after its operation's default.
internal sealed partial class VulkanBackend
{
    // cooperative_matrix2's parts the term lanes use (VulkanFeatureSet.Coop2Parts): workgroup scope (bit 0), flexible
    // dimensions (1), conversions (3), per-element operations (4).
    private const uint Coop2TermParts = 0b11011;

    /// <summary>
    /// The workgroup of the cooperative_matrix2 bfloat16 term lanes on a device of <paramref name="device"/>'s features: of
    /// the workgroup-scope shapes of bfloat16 operands and float32 sums it reports whose granularities divide a block of
    /// <see cref="VulkanKernels.Coop2TermBlock"/> values, within the device's workgroup limits, the most invocations; null
    /// where none qualifies or a part the lanes use is missing.
    /// </summary>
    internal int? Coop2TermThreads(VulkanFeatureSet device)
    {
        if (!device.Has(VulkanFeatures.Coop2 | VulkanFeatures.CoopBF16) || (device.Coop2Parts & Coop2TermParts) != Coop2TermParts
            || VulkanKernels.CoopBlock > device.Coop2Limits.MaxDimension)
        {
            return null;
        }

        const int Block = VulkanKernels.Coop2TermBlock;
        int? best = null;
        foreach (var f in device.FlexibleShapes)
        {
            int threads = (int)f.WorkgroupInvocations;
            if (f.AType == ComponentBFloat16 && f.BType == ComponentBFloat16 && f.CType == ComponentFloat32 && f.ResultType == ComponentFloat32 && f.Scope == ScopeWorkgroup
                && threads > 0 && threads <= device.Coop2Limits.MaxWorkgroup && threads <= Limits.MaxInvocations && threads <= Limits.MaxSizeX
                && f.MGranularity > 0 && Block % f.MGranularity == 0 && f.NGranularity > 0 && Block % f.NGranularity == 0
                && f.KGranularity > 0 && Block % f.KGranularity == 0 && (best is not { } b || threads > b))
            {
                best = threads;
            }
        }

        return best;
    }

    // Whether this backend runs the cooperative_matrix2 term lanes: cooperative_matrix2 and bfloat16 matrices enabled
    // (IDRAK_VULKAN_HIDE coop2, coop.bf16 or coop hides them) with the parts the lanes use.
    private bool Coop2TermsEnabled => Has(VulkanFeatures.Coop2 | VulkanFeatures.CoopBF16) && (Features.Coop2Parts & Coop2TermParts) == Coop2TermParts;
}
