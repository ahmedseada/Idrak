// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// Buffer device addresses (VK_KHR_buffer_device_address, core in Vulkan 1.2): the feature a device is asked for, the flags
// its buffers and memory take, and a buffer's address.
internal static unsafe partial class VulkanDriver
{
    /// <summary>The device extension that gives buffers addresses a kernel may read through (core in Vulkan 1.2).</summary>
    public const string BufferDeviceAddressExtension = "VK_KHR_buffer_device_address";

    public const uint StructureMemoryAllocateFlagsInfo = 1000060000,
        StructureBufferDeviceAddressInfo = 1000244001,
        StructurePhysicalDeviceBufferDeviceAddressFeatures = 1000257000;

    // VkBufferUsageFlagBits, VkMemoryAllocateFlagBits.
    public const uint BufferShaderDeviceAddress = 0x20000, MemoryAllocateDeviceAddress = 0x2;
}

/// <summary>VkPhysicalDeviceBufferDeviceAddressFeatures (Vulkan 1.2, or VK_KHR_buffer_device_address).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkPhysicalDeviceBufferDeviceAddressFeatures
{
    public uint SType;
    public void* PNext;
    public uint BufferDeviceAddress;
    public uint BufferDeviceAddressCaptureReplay;
    public uint BufferDeviceAddressMultiDevice;
}

/// <summary>VkMemoryAllocateFlagsInfo: what an allocation's buffers may be used for beyond their own flags.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkMemoryAllocateFlagsInfo
{
    public uint SType;
    public void* PNext;
    public uint Flags;
    public uint DeviceMask;
}

/// <summary>VkBufferDeviceAddressInfo: the buffer whose address is asked for.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VkBufferDeviceAddressInfo
{
    public uint SType;
    public void* PNext;
    public ulong Buffer;
}
