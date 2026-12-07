// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// The optional features a device is probed for and asked for when it is created (VulkanBackend.Features.cs): their
// structures' types, the extensions that bring them where the device's Vulkan version does not, and the structures.
internal static unsafe partial class VulkanDriver
{
    public const uint StructurePhysicalDevice16BitStorageFeatures = 1000083000,
        StructurePhysicalDevice8BitStorageFeatures = 1000177000,
        StructurePhysicalDeviceShaderIntegerDotProductFeatures = 1000280000,
        StructurePhysicalDeviceShaderIntegerDotProductProperties = 1000280001,
        StructurePhysicalDeviceCooperativeMatrix2Features = 1000593000,
        StructureCooperativeMatrixFlexibleDimensionsProperties = 1000593001,
        StructurePhysicalDeviceCooperativeMatrix2Properties = 1000593002,
        StructurePhysicalDeviceShaderBFloat16Features = 1000141000,
        StructurePhysicalDeviceShaderFloat8Features = 1000567000,
        StructurePhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures = 1000336000,
        StructurePhysicalDeviceVulkanMemoryModelFeatures = 1000211000;

    // VkComponentTypeKHR values beyond those the float16 products use.
    public const uint ComponentFloat64 = 2, ComponentSInt8 = 3, ComponentSInt16 = 4, ComponentSInt32 = 5, ComponentSInt64 = 6,
        ComponentUInt8 = 7, ComponentUInt16 = 8, ComponentUInt32 = 9, ComponentUInt64 = 10, ComponentBFloat16 = 1000141000,
        ComponentFloat8E4M3 = 1000491002, ComponentFloat8E5M2 = 1000491003;

    // VkScopeKHR: a workgroup's matrices (NV cooperative_matrix2).
    public const uint ScopeWorkgroup = 2;

    /// <summary>VK_KHR_8bit_storage: 8-bit integers in storage buffers (core in Vulkan 1.2).</summary>
    public const string Storage8BitExtension = "VK_KHR_8bit_storage";

    /// <summary>VK_KHR_shader_integer_dot_product: OpSDot / OpUDot / OpSUDot (core in Vulkan 1.3).</summary>
    public const string IntegerDotProductExtension = "VK_KHR_shader_integer_dot_product";

    /// <summary>VK_KHR_shader_float_controls: rounding and denormal modes, SignedZeroInfNanPreserve (core in Vulkan 1.2).</summary>
    public const string FloatControlsExtension = "VK_KHR_shader_float_controls";

    /// <summary>VK_NV_cooperative_matrix2: workgroup-scope matrices, flexible shapes, reductions, conversions, per-element operations.</summary>
    public const string CooperativeMatrix2Extension = "VK_NV_cooperative_matrix2";

    /// <summary>VK_KHR_shader_bfloat16: the bfloat16 type in shaders and in cooperative matrices.</summary>
    public const string BFloat16Extension = "VK_KHR_shader_bfloat16";

    /// <summary>VK_EXT_shader_float8: the e4m3 and e5m2 types in shaders and in cooperative matrices.</summary>
    public const string Float8Extension = "VK_EXT_shader_float8";

    /// <summary>VK_KHR_workgroup_memory_explicit_layout: workgroup memory laid out as blocks (one array read as another type).</summary>
    public const string WorkgroupLayoutExtension = "VK_KHR_workgroup_memory_explicit_layout";

    /// <summary>VK_KHR_vulkan_memory_model: the Vulkan memory model in shaders (core in Vulkan 1.2).</summary>
    public const string MemoryModelExtension = "VK_KHR_vulkan_memory_model";
}

/// <summary>VkPhysicalDevice16BitStorageFeatures (Vulkan 1.1).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDevice16BitStorageFeatures
{
    public uint SType;
    public void* PNext;
    public uint StorageBuffer16BitAccess;
    public uint UniformAndStorageBuffer16BitAccess;
    public uint StoragePushConstant16;
    public uint StorageInputOutput16;
}

/// <summary>VkPhysicalDevice8BitStorageFeatures (Vulkan 1.2, or VK_KHR_8bit_storage).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDevice8BitStorageFeatures
{
    public uint SType;
    public void* PNext;
    public uint StorageBuffer8BitAccess;
    public uint UniformAndStorageBuffer8BitAccess;
    public uint StoragePushConstant8;
}

/// <summary>VkPhysicalDeviceShaderIntegerDotProductFeatures (Vulkan 1.3, or VK_KHR_shader_integer_dot_product).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceShaderIntegerDotProductFeatures
{
    public uint SType;
    public void* PNext;
    public uint ShaderIntegerDotProduct;
}

/// <summary>
/// VkPhysicalDeviceShaderIntegerDotProductProperties: which dot products run at least as fast as the instructions they
/// stand for (30 VkBool32: 8-bit, 4×8-bit packed, 16, 32 and 64-bit, each unsigned, signed and mixed; then the same
/// accumulating with saturation).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceShaderIntegerDotProductProperties
{
    public uint SType;
    public void* PNext;
    public fixed uint Accelerated[30];
}

/// <summary>VkPhysicalDeviceCooperativeMatrix2FeaturesNV.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceCooperativeMatrix2Features
{
    public uint SType;
    public void* PNext;
    public uint WorkgroupScope;
    public uint FlexibleDimensions;
    public uint Reductions;
    public uint Conversions;
    public uint PerElementOperations;
    public uint TensorAddressing;
    public uint BlockLoads;
}

/// <summary>VkPhysicalDeviceCooperativeMatrix2PropertiesNV.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceCooperativeMatrix2Properties
{
    public uint SType;
    public void* PNext;
    public uint WorkgroupScopeMaxWorkgroupSize;
    public uint FlexibleDimensionsMaxDimension;
    public uint WorkgroupScopeReservedSharedMemory;
}

/// <summary>VkCooperativeMatrixFlexibleDimensionsPropertiesNV: one kind of flexible shapes (granularities of M, N and K).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkCooperativeMatrixFlexibleDimensionsProperties
{
    public uint SType;
    public void* PNext;
    public uint MGranularity;
    public uint NGranularity;
    public uint KGranularity;
    public uint AType;
    public uint BType;
    public uint CType;
    public uint ResultType;
    public uint SaturatingAccumulation;
    public uint Scope;
    public uint WorkgroupInvocations;
}

/// <summary>VkPhysicalDeviceShaderBfloat16FeaturesKHR.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceShaderBFloat16Features
{
    public uint SType;
    public void* PNext;
    public uint ShaderBFloat16Type;
    public uint ShaderBFloat16DotProduct;
    public uint ShaderBFloat16CooperativeMatrix;
}

/// <summary>VkPhysicalDeviceShaderFloat8FeaturesEXT.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceShaderFloat8Features
{
    public uint SType;
    public void* PNext;
    public uint ShaderFloat8;
    public uint ShaderFloat8CooperativeMatrix;
}

/// <summary>VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures
{
    public uint SType;
    public void* PNext;
    public uint WorkgroupMemoryExplicitLayout;
    public uint ScalarBlockLayout;
    public uint Layout8BitAccess;
    public uint Layout16BitAccess;
}

/// <summary>VkPhysicalDeviceVulkanMemoryModelFeatures (Vulkan 1.2, or VK_KHR_vulkan_memory_model).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceVulkanMemoryModelFeatures
{
    public uint SType;
    public void* PNext;
    public uint VulkanMemoryModel;
    public uint VulkanMemoryModelDeviceScope;
    public uint VulkanMemoryModelAvailabilityVisibilityChains;
}
