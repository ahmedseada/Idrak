// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// VK_KHR_pipeline_executable_properties: a pipeline's executables (a compute pipeline: its shader) and each one's
// statistics as the driver reports them (registers, workgroup memory, scratch, occupancy: names and units are the
// driver's own). Read only for diagnostics (IDRAK_VULKAN_PIPELINE_STATS: VulkanBackend.PipelineStats.cs); the functions
// come through vkGetDeviceProcAddr.
internal static unsafe partial class VulkanDriver
{
    /// <summary>VK_KHR_pipeline_executable_properties: a pipeline's executables and their statistics.</summary>
    public const string PipelineExecutableExtension = "VK_KHR_pipeline_executable_properties";

    public const uint StructurePhysicalDevicePipelineExecutablePropertiesFeatures = 1000269000, StructurePipelineInfo = 1000269001,
        StructurePipelineExecutableProperties = 1000269002, StructurePipelineExecutableInfo = 1000269003,
        StructurePipelineExecutableStatistic = 1000269004;

    /// <summary>VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR: the driver keeps the pipeline's statistics.</summary>
    public const uint PipelineCreateCaptureStatistics = 0x40;

    /// <summary>A statistic's value as a bool32, an int64, a uint64 or a float64 (VkPipelineExecutableStatisticFormatKHR).</summary>
    public const int StatisticBool32 = 0, StatisticInt64 = 1, StatisticUInt64 = 2, StatisticFloat64 = 3;
}

internal unsafe struct VkPhysicalDevicePipelineExecutablePropertiesFeatures
{
    public uint SType;
    public void* PNext;
    public uint PipelineExecutableInfo;
}

internal unsafe struct VkPipelineInfo
{
    public uint SType;
    public void* PNext;
    public ulong Pipeline;
}

internal unsafe struct VkPipelineExecutableProperties
{
    public uint SType;
    public void* PNext;
    public uint Stages;
    public fixed byte Name[256];
    public fixed byte Description[256];
    public uint SubgroupSize;
}

internal unsafe struct VkPipelineExecutableInfo
{
    public uint SType;
    public void* PNext;
    public ulong Pipeline;
    public uint ExecutableIndex;
}

internal unsafe struct VkPipelineExecutableStatistic
{
    public uint SType;
    public void* PNext;
    public fixed byte Name[256];
    public fixed byte Description[256];
    public int Format;
    public ulong Value;                                                     // the union's 8 bytes (bool32, int64, uint64 or float64)
}
