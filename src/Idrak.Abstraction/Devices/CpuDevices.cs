// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction.Devices;

/// <summary>The host CPU as a device kind: one device, cpu:0 (written "cpu"), always found.</summary>
public static class CpuDevices
{
    /// <summary>The CPU's kind ("cpu"), whose one device is <see cref="Device.Cpu"/>.</summary>
    public static IDeviceKind Kind { get; } = new CpuKind();

    private sealed class CpuKind : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "cpu";

        public string Display => "CPU";

        public string Summary => "the host CPU (SIMD on every core)";

        public DeviceType Type => DeviceType.Cpu;

        public IReadOnlyList<Device> Devices => _devices ??= MakeOnce();

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "The CPU runs every operation; it is the device the others are proven against.";

        private Device[] MakeOnce()
        {
            var made = new[] { new Device(this, new CpuFound()) };
            return Interlocked.CompareExchange(ref _devices, made, null) ?? made;
        }
    }

    private sealed class CpuFound : IFoundDevice
    {
        public int Ordinal => 0;

        public string Name => CpuBackend.Instance.Name;

        public DeviceType Type => DeviceType.Cpu;

        public Guid? Uuid => null;

        public long? MemoryBytes => GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;

        public string? Driver => null;

        public bool Listed => true;

        public string? Note => null;

        public bool IsOpen => true;

        public Backend Open() => CpuBackend.Instance;

        public Backend? OpenSeparate(SeparateBackendOptions options) => CpuBackend.CreateSeparate(options);
    }
}
