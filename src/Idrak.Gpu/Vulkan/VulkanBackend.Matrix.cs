// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Matrix units (tensor cores, XMX, WMMA) through cooperative matrices (VK_KHR_cooperative_matrix). Where the device
// reports bfloat16 cooperative matrices (VK_KHR_shader_bfloat16's shaderBFloat16CooperativeMatrix) for compute shaders and
// subgroups in compute, and among its matrix shapes one with bfloat16 operands, 32-bit float sums and subgroup scope that
// the kernels tile (VulkanKernels.CoopShapeUsable), the cooperative-matrix product (VulkanKernels.Coop.cs: each float32
// operand split exactly into three bfloat16 terms, as precise as the float32 kernels) joins the candidates of the float32
// product: measured on the device like every other candidate, used only where faster. Of several such shapes, the one with
// the most multiply-adds per operation (ties: the device's order). A kernel the driver rejects is dropped. float16
// cooperative matrices take no part: float16's exponent range does not hold every float32 value, so a float32 operand (a
// model's weights among them) would be rounded. Devices without bfloat16 cooperative matrices, and
// IDRAK_VULKAN_HIDE=coop.bf16 (or coop), keep every product on the float32 kernels.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>What a device offers of cooperative matrices, as the products use them.</summary>
    /// <param name="Shape">The matrix shape the kernels are built for.</param>
    /// <param name="Emulated">Tests: the subgroup size of an emulation on a device without cooperative matrices (0: the device's own).</param>
    internal readonly record struct MatrixUnitSupport(VulkanKernels.CoopShape Shape, int Emulated);

    /// <summary>Tests: false makes backends created afterwards leave cooperative matrices off (as IDRAK_VULKAN_HIDE=coop).</summary>
    internal static bool? MatrixUnitsOverride { get; set; }

    /// <summary>
    /// Tests only: backends created afterwards on a device without bfloat16 cooperative matrices run the
    /// cooperative-matrix products emulated in this shape (VulkanKernels.Coop.cs: everything but the matrix operations as
    /// on a device with them), so the kernels can be checked against the CPU there. Null: off.
    /// </summary>
    internal static VulkanKernels.CoopShape? EmulatedMatrixUnits { get; set; }

    /// <summary>Tests only: the cooperative-matrix products' workgroup width (a power of two from 16 to MaxWidth) instead of
    /// four default subgroups, so they run with fewer subgroups than blocks (several rounds) or more (some idle).</summary>
    internal static int? CoopWidthOverride { get; set; }

    private readonly MatrixUnitSupport? _matrix;

    // The product's kernel, null where unusable; and whether it was built (both guarded by _coopLock).
    private VulkanKernel? _coopKernel;
    private bool _coopChecked;
    private readonly Lock _coopLock = new();

    /// <summary>The cooperative-matrix shape the products use here, or null without cooperative matrices.</summary>
    internal VulkanKernels.CoopShape? MatrixShape => _matrix?.Shape;

    /// <summary>Whether the cooperative-matrix products are emulated (tests).</summary>
    internal bool MatrixUnitsEmulated => _matrix is { Emulated: > 0 };

    /// <summary>
    /// Invocations per workgroup of the cooperative-matrix products: four subgroups of the device's default size (one per
    /// subgroup block), within MaxWidth and the device's workgroup limits.
    /// </summary>
    internal int CoopWidth
    {
        get
        {
            if (CoopWidthOverride is int forced)
            {
                return forced;
            }

            int width = (int)Math.Clamp(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, 4 * Limits.SubgroupSize)), 16, VulkanKernels.MaxWidth);
            while (width > 16 && (width > Limits.MaxInvocations || width > Limits.MaxSizeX))
            {
                width /= 2;
            }

            return width;
        }
    }

    // What the device offers as this backend enables it (its features, VulkanBackend.Features.cs), before the device is
    // created: a bfloat16 shape with float32 sums where bfloat16 cooperative matrices are enabled, else (tests) an emulation
    // (its operands' bfloat16 bits read from words: no 16-bit type needed).
    private static MatrixUnitSupport? ProbeMatrixUnits(PhysicalDevice physical, VulkanFeatureSet features, SubgroupSizeSupport sizeControl)
    {
        if (MatrixUnitsOverride == false || !physical.Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic))
        {
            return null;
        }

        if (!features.Has(VulkanFeatures.CoopBF16))
        {
            // Tests: an emulation where the subgroup size divides the shape (else nothing). Its invocations keep elements
            // by subgroup lane, so its subgroups must have exactly that size: a device whose compute subgroups vary (8 to
            // 32, say) emulates only where its pipelines can require the size.
            int subgroup = (int)physical.Facts.SubgroupSize;
            return EmulatedMatrixUnits is { } shape && subgroup > 0 && shape.M * shape.N % subgroup == 0 && VulkanKernels.CoopShapeUsable(shape)
                && EmulationSubgroupFixed(physical.Facts, sizeControl, subgroup)
                ? new MatrixUnitSupport(shape, subgroup) : null;
        }

        return ChooseMatrixShape(features.Shapes) is { } chosen ? new MatrixUnitSupport(chosen, 0) : null;
    }

    // Whether an emulation's pipelines run in subgroups of exactly `subgroup` invocations: the device has one size, or
    // subgroup size control can require this one (whole subgroups too).
    private static bool EmulationSubgroupFixed(VulkanDeviceFacts facts, SubgroupSizeSupport sizeControl, int subgroup) =>
        facts.MinSubgroupSize == facts.MaxSubgroupSize
        || (sizeControl.Enabled && sizeControl.FullSubgroups && facts.MinSubgroupSize <= subgroup && subgroup <= facts.MaxSubgroupSize);

    /// <summary>
    /// The shape the products use among those a device reports: bfloat16 A and B, 32-bit float C and result, subgroup
    /// scope, one the kernels tile; of those the most multiply-adds per operation (M · N · K), ties to the first reported.
    /// Null when none qualifies.
    /// </summary>
    internal static VulkanKernels.CoopShape? ChooseMatrixShape(IReadOnlyList<VkCooperativeMatrixProperties> reported)
    {
        VulkanKernels.CoopShape? best = null;
        foreach (var p in reported)
        {
            var shape = new VulkanKernels.CoopShape((int)Math.Min(p.MSize, 1024), (int)Math.Min(p.NSize, 1024), (int)Math.Min(p.KSize, 1024));
            if (p.AType == ComponentBFloat16 && p.BType == ComponentBFloat16 && p.CType == ComponentFloat32 && p.ResultType == ComponentFloat32
                && p.Scope == ScopeSubgroup && VulkanKernels.CoopShapeUsable(shape)
                && (best is not { } b || shape.M * shape.N * shape.K > b.M * b.N * b.K))
            {
                best = shape;
            }
        }

        return best;
    }

    // The cooperative-matrix product for this device, built and its pipeline created on first use (at the deepest staging
    // step that fits); null without cooperative matrices, where its workgroup memory or width exceeds the device's, or
    // where the driver rejects it (it is then never a candidate).
    private VulkanKernel? CoopKernel()
    {
        if (_matrix is not { } support)
        {
            return null;
        }

        var shape = support.Shape;
        lock (_coopLock)
        {
            if (_coopChecked)
            {
                return _coopKernel;
            }

            _coopChecked = true;
            int width = CoopWidth;
            if (width % Math.Max(1, support.Emulated) != 0)
            {
                return null;
            }

            // The deepest staging step whose workgroup memory the device has.
            SpirvKernel? built = null;
            foreach (int depth in VulkanKernels.CoopDepths)
            {
                if (depth >= shape.K && VulkanKernels.Coop(new VulkanKernels.CoopSpec(shape, width, support.Emulated, depth)) is { } candidate
                    && candidate.SharedBytes <= Limits.SharedBytes)
                {
                    built = candidate;
                    break;
                }
            }

            if (built is null || width > Limits.MaxInvocations || width > Limits.MaxSizeX)
            {
                return null;
            }

            // Its subgroups take the four blocks in turns, whatever their size: the pipeline keeps the device's default size.
            // An emulation needs subgroups of the size it was built for, so it requires that size where the device varies.
            int required = support.Emulated > 0 && Facts.MinSubgroupSize != Facts.MaxSubgroupSize ? support.Emulated : 0;
            var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes)
            {
                DefaultSubgroupSize = true,
                RequiredSubgroupSize = required,
                SubgroupSizeFixed = required > 0,
            };
            try
            {
                using var quiet = DeviceException.Handled();
                _ = PipelineOf(kernel);
            }
            catch (DeviceException)
            {
                return null;                                                   // the driver rejects it (a VulkanException or a refusal): never a candidate
            }

            _coopKernel = kernel;
            return kernel;
        }
    }

    /// <summary>The cooperative matrices in one line, for benchmark headers.</summary>
    internal string DescribeMatrixUnits() => _matrix switch
    {
        null => "no cooperative matrices",
        { Emulated: > 0 } m => $"cooperative matrices emulated (tests), {m.Shape}",
        { } m => $"cooperative matrices {m.Shape} (bfloat16 operands: float32 as three exact terms, float32 sums), workgroups of {CoopWidth}",
    };
}
