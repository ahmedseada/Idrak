// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Matrix units (tensor cores, XMX, WMMA) through cooperative matrices. The shape the device reports for KHR bfloat16
// matrices (VK_KHR_shader_bfloat16's shaderBFloat16CooperativeMatrix, compute shaders, subgroups in compute: bfloat16
// operands, 32-bit float sums, subgroup scope, a shape the kernels tile) is read here (the KHR term lane's kind; the
// choices' records are kept by it). The float32 product (batched_matmul) has a matrix lane only on NV cooperative_matrix2
// (VulkanKernels.Coop.cs: each operand staged as its float32 words and split exactly in registers into three bfloat16
// terms, as precise as the float32 kernels): either operand may be a stored value (a model's float32 weights, the float32
// cache), and a KHR matrix, its operands only from memory, would need its terms staged, a wider copy. It joins the
// candidates of the float32 product where the device reports a workgroup-scope bfloat16 shape the kernel tiles and the
// parts it uses (VulkanBackend.Coop2Terms.cs), measured on the device like every other candidate, used only where faster.
// A kernel the driver rejects is dropped. Devices without them, and IDRAK_VULKAN_HIDE=coop2, coop.bf16 or coop, keep every
// product on the float32 kernels.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>What a device offers of KHR bfloat16 cooperative matrices.</summary>
    /// <param name="Shape">The matrix shape it reports.</param>
    internal readonly record struct MatrixUnitSupport(VulkanKernels.CoopShape Shape);

    /// <summary>Tests: false makes backends created afterwards leave cooperative matrices off (as IDRAK_VULKAN_HIDE=coop).</summary>
    internal static bool? MatrixUnitsOverride { get; set; }

    private readonly MatrixUnitSupport? _matrix;

    // The product's kernel, null where unusable; and whether it was built (both guarded by _coopLock).
    private VulkanKernel? _coopKernel;
    private bool _coopChecked;
    private readonly Lock _coopLock = new();

    /// <summary>The KHR bfloat16 cooperative-matrix shape the device reports here, or null without them.</summary>
    internal VulkanKernels.CoopShape? MatrixShape => _matrix?.Shape;

    /// <summary>Whether the float32 product's cooperative_matrix2 lane is a candidate here (its kernel made and accepted).</summary>
    internal bool MatrixProductOffered => CoopKernel() is not null;

    /// <summary>
    /// Invocations per workgroup of the KHR matrix lanes: four subgroups of the device's default size (one per subgroup
    /// block), within MaxWidth and the device's workgroup limits.
    /// </summary>
    internal int CoopWidth
    {
        get
        {
            int width = (int)Math.Clamp(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, 4 * Limits.SubgroupSize)), 16, VulkanKernels.MaxWidth);
            while (width > 16 && (width > Limits.MaxInvocations || width > Limits.MaxSizeX))
            {
                width /= 2;
            }

            return width;
        }
    }

    // The KHR bfloat16 shape the device reports, as this backend enables it (its features, VulkanBackend.Features.cs), before
    // the device is created: where bfloat16 cooperative matrices are enabled with subgroups in compute; else null.
    private static MatrixUnitSupport? ProbeMatrixUnits(PhysicalDevice physical, VulkanFeatureSet features)
    {
        if (MatrixUnitsOverride == false || !physical.Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic) || !features.Has(VulkanFeatures.CoopBF16))
        {
            return null;
        }

        return ChooseMatrixShape(features.Shapes) is { } chosen ? new MatrixUnitSupport(chosen) : null;
    }

    /// <summary>
    /// The KHR bfloat16 shape among those a device reports: bfloat16 A and B, 32-bit float C and result, subgroup scope, one
    /// the kernels tile; of those the most multiply-adds per operation (M · N · K), ties to the first reported. Null when
    /// none qualifies.
    /// </summary>
    internal static VulkanKernels.CoopShape? ChooseMatrixShape(IReadOnlyList<VkCooperativeMatrixProperties> reported) => ChooseMatrixShape(reported, ComponentBFloat16);

    // The float32 product's cooperative_matrix2 kernel for this device, built and its pipeline created on first use (at the
    // deepest staging step that fits); null where this backend does not run the cooperative_matrix2 term lanes
    // (VulkanBackend.Coop2Terms.cs), where its workgroup memory exceeds the device's, or where the driver rejects it (it is
    // then never a candidate).
    private VulkanKernel? CoopKernel()
    {
        lock (_coopLock)
        {
            if (_coopChecked)
            {
                return _coopKernel;
            }

            _coopChecked = true;
            if (!Coop2TermsEnabled || Coop2TermThreads(_features) is not int threads)
            {
                return null;
            }

            // The deepest staging step whose workgroup memory (with what the matrices keep) the device has.
            SpirvKernel? built = null;
            foreach (int depth in VulkanKernels.CoopDepths)
            {
                var candidate = VulkanKernels.Coop(new VulkanKernels.CoopSpec(threads, depth));
                if (candidate.SharedBytes + _features.Coop2Limits.ReservedShared <= Limits.SharedBytes)
                {
                    built = candidate;
                    break;
                }
            }

            if (built is null)
            {
                return null;
            }

            // A workgroup-scope matrix spans every subgroup: the pipeline keeps the device's default size.
            var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };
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
    internal string DescribeMatrixUnits()
    {
        string product = Coop2TermsEnabled && Coop2TermThreads(_features) is int threads
            ? $"the float32 product on cooperative_matrix2, workgroups of {threads} (each operand as given, split into three exact bfloat16 terms in registers, float32 sums)"
            : "";
        return _matrix switch
        {
            null when product.Length == 0 => "no cooperative matrices",
            null => product,
            { } m when product.Length == 0 => $"cooperative matrices {m.Shape} (bfloat16 operands, float32 sums)",
            { } m => $"cooperative matrices {m.Shape} (bfloat16 operands, float32 sums); {product}",
        };
    }
}
