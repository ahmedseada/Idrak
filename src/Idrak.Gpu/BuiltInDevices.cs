// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;
using Idrak.Gpu.Vulkan;

namespace Idrak.Gpu;

/// <summary>
/// The device kinds that ship with the library, in the order they are walked: the CPU, CUDA, Vulkan, HIP. Idrak.Gpu is
/// the lowest assembly that sees every kind, so the edges that read a device's name (the CLI, the test runner, apps, the
/// options of a package that reads device text) walk this list, comparing each kind's own name; nothing is registered.
/// </summary>
public sealed class BuiltInDevices : IDeviceKinds
{
    private BuiltInDevices()
    {
    }

    /// <summary>The list: cpu, cuda, vulkan, hip.</summary>
    public static BuiltInDevices All { get; } = new();

    /// <inheritdoc />
    public IReadOnlyList<IDeviceKind> Kinds { get; } = [CpuDevices.Kind, CudaDevices.Kind, VulkanDevices.Kind, HipDevices.Kind];
}
