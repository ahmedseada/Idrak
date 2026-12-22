// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>NVIDIA CUDA devices through the CUDA driver as a device kind ("cuda:N"), found by the driver's probe alone.</summary>
public static class CudaDevices
{
    // How many times the kind's devices were read (tests: a command that names its device reads no other kind's).
    private static long s_reads;

    /// <summary>How many times the kind's <see cref="IDeviceKind.Devices"/> were read in this process (tests).</summary>
    internal static long Reads => Interlocked.Read(ref s_reads);

    /// <summary>The CUDA kind ("cuda"): every CUDA device the driver reports, each listed.</summary>
    public static IDeviceKind Kind { get; } = new CudaKind();

    private sealed class CudaKind : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "cuda";

        public string Display => "CUDA";

        public string Summary => "GPUs through the CUDA driver (PTX kernels generated in C#)";

        public DeviceType Type => DeviceType.Cuda;

        public IReadOnlyList<Device> Devices
        {
            get
            {
                Interlocked.Increment(ref s_reads);
                return _devices ??= Found();
            }
        }

        public string? UnavailableReason => CudaBackend.DeviceCount == 0 ? CudaBackend.UnavailableReason : null;

        public string? Fix => "install a GPU driver with CUDA support (only for GPUs that have it); the other backends work without it";

        public string Why => "CUDA drives GPUs through their CUDA driver; without it those GPUs can still run through Vulkan.";

        private Device[] Found()
        {
            var made = new Device[CudaBackend.DeviceCount];
            for (int i = 0; i < made.Length; i++)
            {
                made[i] = new Device(this, new CudaFound(i));
            }

            return Interlocked.CompareExchange(ref _devices, made, null) ?? made;
        }
    }

    private sealed class CudaFound(int ordinal) : IFoundDevice
    {
        private (string Name, long? MemoryBytes, string? Driver)? _probed;

        private (string Name, long? MemoryBytes, string? Driver) Probed => _probed ??= CudaBackend.Probed(ordinal);

        public int Ordinal => ordinal;

        public string Name => Probed.Name;

        public DeviceType Type => DeviceType.Cuda;

        public Guid? Uuid => CudaBackend.DeviceUuid(ordinal);

        public long? MemoryBytes => Probed.MemoryBytes;

        public string? Driver => Probed.Driver;

        public bool Listed => true;

        public string? Note => null;

        public bool IsOpen => CudaBackend.IsInitialized(ordinal);

        public Backend Open() => CudaBackend.Get(ordinal);

        public Backend? OpenSeparate(SeparateBackendOptions options) => CudaBackend.CreateSeparate(ordinal, options);
    }
}
