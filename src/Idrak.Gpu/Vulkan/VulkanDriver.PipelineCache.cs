// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// The pipeline cache's data (vkGetPipelineCacheData: what Idrak keeps on disk, VulkanPipelineCacheFile) and a pipeline's
// creation feedback (core in Vulkan 1.3): whether its creation found it in the pipeline cache given, and how long it took.
internal static unsafe partial class VulkanDriver
{
    public const uint StructurePipelineCreationFeedbackCreateInfo = 1000192000;

    // VkPipelineCreationFeedbackFlagBits.
    public const uint PipelineCreationFeedbackValid = 0x1, PipelineCreationFeedbackApplicationCacheHit = 0x2;

    // VkPipelineCacheHeaderVersion: the one layout of a pipeline cache's header (VkPipelineCacheHeaderVersionOne).
    public const uint PipelineCacheHeaderVersionOne = 1;

    [LibraryImport(Library)]
    public static partial int vkGetPipelineCacheData(IntPtr device, ulong cache, nuint* dataSize, void* data);
}

/// <summary>VkPipelineCreationFeedback: its flags (<see cref="VulkanDriver.PipelineCreationFeedbackValid"/>, ...) and its duration in nanoseconds.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct VkPipelineCreationFeedback
{
    public uint Flags;
    public ulong Duration;
}

/// <summary>VkPipelineCreationFeedbackCreateInfo (Vulkan 1.3): where a pipeline's creation writes its feedback.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPipelineCreationFeedbackCreateInfo
{
    public uint SType;
    public void* PNext;
    public VkPipelineCreationFeedback* PipelineCreationFeedback;
    public uint PipelineStageCreationFeedbackCount;
    public VkPipelineCreationFeedback* PipelineStageCreationFeedbacks;
}
