// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// Devices through Vulkan compute as a device kind ("vulkan:N"): listed unless CUDA drives the same card (the same deviceUUID)
/// or they are CPU-type devices (software drivers: reached by name, e.g. for tests). Only what the device reports
/// decides: its type and its UUID.
/// </summary>
public static class VulkanDevices
{
    // VK_PHYSICAL_DEVICE_TYPE_CPU: a software driver.
    private const uint DeviceTypeCpu = 4;

    // How many times the kind's devices were read (tests: a command that names its device reads no other kind's).
    private static long s_reads;

    /// <summary>How many times the kind's <see cref="IDeviceKind.Devices"/> were read in this process (tests).</summary>
    internal static long Reads => Interlocked.Read(ref s_reads);

    /// <summary>The Vulkan kind ("vulkan"): every device the loader reports, numbered by what they report.</summary>
    public static IDeviceKind Kind { get; } = new VulkanKind();

    /// <summary>
    /// The first device of <paramref name="others"/> whose UUID is <paramref name="uuid"/> (its kind's display name and its
    /// device name), or null: the same physical card, reached through another API. An empty or missing UUID matches none.
    /// </summary>
    public static (string Display, string Device)? DrivenBy(Guid? uuid, IEnumerable<IDeviceKind> others)
    {
        ArgumentNullException.ThrowIfNull(others);
        if (uuid is not Guid id || id == Guid.Empty)
        {
            return null;
        }

        foreach (var kind in others)
        {
            foreach (var device in kind.Devices)
            {
                if (device.Found.Uuid == id)
                {
                    return (kind.Display, device.ToString());
                }
            }
        }

        return null;
    }

    private sealed class VulkanKind : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "vulkan";

        public string Display => "Vulkan";

        public string Summary => "GPUs through Vulkan compute (SPIR-V kernels generated in C#)";

        public DeviceType Type => DeviceType.Vulkan;

        public IReadOnlyList<Device> Devices
        {
            get
            {
                Interlocked.Increment(ref s_reads);
                return _devices ??= Found();
            }
        }

        public string? UnavailableReason => VulkanBackend.DeviceCount == 0 ? VulkanBackend.UnavailableReason : null;

        public string? Fix => "install the Vulkan loader (libvulkan.so.1, vulkan-1.dll) and the GPU's Vulkan driver";

        public string Why => "Vulkan compute runs Idrak's generated kernels on most GPUs (and on phones); it needs the loader and a driver.";

        private Device[] Found()
        {
            var made = new Device[VulkanBackend.DeviceCount];
            for (int i = 0; i < made.Length; i++)
            {
                made[i] = new Device(this, new VulkanFound(i));
            }

            return Interlocked.CompareExchange(ref _devices, made, null) ?? made;
        }
    }

    private sealed class VulkanFound(int ordinal) : IFoundDevice
    {
        public int Ordinal => ordinal;

        public string Name => VulkanBackend.NameOf(ordinal).Name;

        public DeviceType Type => DeviceType.Vulkan;

        public Guid? Uuid => VulkanBackend.DeviceKind(ordinal).Uuid;

        public long? MemoryBytes => null;

        public string? Driver => VulkanBackend.NameOf(ordinal).Driver;

        public bool Listed => VulkanBackend.DeviceKind(ordinal).Type != DeviceTypeCpu && DrivenElsewhere is null;

        public string? Note
        {
            get
            {
                string? note = VulkanBackend.DeviceKind(ordinal).Type == DeviceTypeCpu ? "software driver: by name only"
                    : DrivenElsewhere is var (display, name) ? $"driven by {display} as {name}: by name only" : null;
                return VulkanBackend.SystemMemoryOf(ordinal) is int first
                    ? $"vulkan:{first}'s GPU with tensors in system memory (more room, slower reads){(note is null ? "" : "; " + note)}" : note;
            }
        }

        public bool IsOpen => VulkanBackend.IsInitialized(ordinal);

        public Backend Open() => VulkanBackend.Get(ordinal);

        public Backend? OpenSeparate(SeparateBackendOptions options) => VulkanBackend.CreateSeparate(ordinal, options);

        // The CUDA device that reaches the same card, or null: CUDA's kernels drive it, so this listing is by name only.
        private (string Display, string Device)? DrivenElsewhere => DrivenBy(Uuid, [CudaDevices.Kind]);
    }
}
