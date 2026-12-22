// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

/// <summary>AMD HIP devices through the HIP runtime as a device kind ("hip:N"), found by the runtime's probe alone, each listed.</summary>
public static class HipDevices
{
    // How many times the kind's devices were read (tests: a command that names its device reads no other kind's).
    private static long s_reads;

    /// <summary>How many times the kind's <see cref="IDeviceKind.Devices"/> were read in this process (tests).</summary>
    internal static long Reads => Interlocked.Read(ref s_reads);

    /// <summary>The HIP kind ("hip").</summary>
    public static IDeviceKind Kind { get; } = new HipKind();

    private sealed class HipKind : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "hip";

        public string Display => "HIP";

        public string Summary => "GPUs through the HIP runtime (the graphics driver's; Idrak's own GCN kernels)";

        public DeviceType Type => DeviceType.Hip;

        public IReadOnlyList<Device> Devices
        {
            get
            {
                Interlocked.Increment(ref s_reads);
                return _devices ??= Found();
            }
        }

        public string? UnavailableReason => HipBackend.DeviceCount == 0 ? HipBackend.UnavailableReason : null;

        public string? Fix => "install the GPU's graphics driver with its HIP runtime (Windows) or ROCm's runtime (Linux; ROCM_PATH finds it)";

        public string Why => "HIP drives GPUs through the graphics driver's runtime, with Idrak's own kernels (no SDK); without it those GPUs can still run through Vulkan.";

        private Device[] Found()
        {
            var made = new Device[HipBackend.DeviceCount];
            for (int i = 0; i < made.Length; i++)
            {
                made[i] = new Device(this, new HipFound(i));
            }

            return Interlocked.CompareExchange(ref _devices, made, null) ?? made;
        }
    }

    private sealed class HipFound(int ordinal) : IFoundDevice
    {
        public int Ordinal => ordinal;

        public string Name => HipBackend.Limits(ordinal).Name;

        public DeviceType Type => DeviceType.Hip;

        public Guid? Uuid => HipBackend.Limits(ordinal).Uuid;

        public long? MemoryBytes => HipBackend.Limits(ordinal).TotalMemory;

        public string? Driver => null;

        public bool Listed => true;

        public string? Note => null;

        public bool IsOpen => HipBackend.IsInitialized(ordinal);

        public Backend Open() => HipBackend.Get(ordinal);

        public Backend? OpenSeparate(SeparateBackendOptions options) => HipBackend.CreateSeparate(ordinal, options);
    }
}
