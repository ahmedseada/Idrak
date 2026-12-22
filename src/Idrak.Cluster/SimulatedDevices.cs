// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Cluster;

/// <summary>
/// Devices carved from a physical one (plan 23): <c>sim:N</c>, each a separate backend of the physical device
/// (<see cref="Device.CreateSeparateBackend"/>) with its own memory pool and a hard cap, so out-of-memory, sharding and
/// offloading are tested for real on one card. Several carved devices on one card share its compute, as ranks on one
/// card would. A carved device is the type of its physical one (a CUDA card's are CUDA devices) and runs its kernels.
/// </summary>
/// <remarks>
/// Carving the same physical device with the same cap and slot gives the same device back, so a process that runs
/// several simulated clusters reuses their devices (and their pools, rule 77) instead of carving new ones each time,
/// until one is released (<see cref="Release"/>): an in-process run releases its ranks' devices when it ends, and a
/// failed rank's when it leaves, unless <c>SimulationOptions.ReleaseDevices</c> is off.
/// </remarks>
public static class SimulatedDevices
{
    /// <summary>The device kind of carved devices ("sim:0").</summary>
    public const string Kind = "sim";

    /// <summary>
    /// The device kind of carved devices (<see cref="Kind"/>): its devices are those carved in this process and not released, never
    /// listed or chosen by default. Hand it over beside the machine's own kinds (<c>ClusterOptions.DeviceKinds</c>, an
    /// edge's device names) where a carved device's name ("sim:0") is read.
    /// </summary>
    public static IDeviceKind DeviceKind { get; } = new CarvedKind();

    private static readonly Lock Gate = new();

    // Every device carved so far, by ordinal: a released one's place is null, so nothing here keeps its device or its
    // disposed backend (walked in order to find one carved alike).
    private static readonly List<Carved?> Devices = [];

    // What each ordinal was carved from and its cap, kept after its release (PhysicalOf, CapOf).
    private static readonly List<(Device Physical, long? Cap)> Origins = [];

    /// <summary>The number of devices carved so far in this process.</summary>
    public static int Count
    {
        get
        {
            lock (Gate)
            {
                return Devices.Count;
            }
        }
    }

    /// <summary>
    /// The device carved from <paramref name="physical"/> with a cap of <paramref name="memoryBytes"/> (null: the physical
    /// device's own limit) in slot <paramref name="slot"/> (a rank's index, so two ranks on one card get two devices).
    /// </summary>
    /// <param name="physical">The device on this machine it is carved from ("cuda:0", "vulkan:0", the CPU).</param>
    /// <param name="memoryBytes">Its hard cap in bytes, or null.</param>
    /// <param name="slot">Which of the devices carved alike this is.</param>
    /// <param name="offload">Whether allocations past the cap go to pinned host memory where the kind can, or null for the process's setting.</param>
    /// <exception cref="ArgumentException">The physical device is itself a carved one, or the cap is not positive.</exception>
    public static Device Carve(Device physical, long? memoryBytes, int slot, bool? offload = null)
    {
        ArgumentNullException.ThrowIfNull(physical);
        ArgumentOutOfRangeException.ThrowIfNegative(slot);
        if (physical.Kind == Kind)
        {
            throw new ArgumentException($"{physical} is a carved device; carve from the physical device it came from ({PhysicalOf(physical)}).", nameof(physical));
        }

        if (memoryBytes is <= 0)
        {
            throw new ArgumentException($"A carved device's cap must be more than 0 bytes (got {memoryBytes}).", nameof(memoryBytes));
        }

        lock (Gate)
        {
            string name = physical.ToString();
            foreach (var carved in Devices)
            {
                if (carved is not null && carved.Slot == slot && carved.Cap == memoryBytes && carved.Offload == offload
                    && string.Equals(carved.PhysicalName, name, StringComparison.Ordinal))
                {
                    return carved.Device;
                }
            }

            var made = new Carved(physical, memoryBytes, offload, Devices.Count, slot);
            Devices.Add(made);
            Origins.Add((physical, memoryBytes));
            return made.Device;
        }
    }

    /// <summary>
    /// Gives a carved device back: its separate backend is disposed (its memory, kernels and streams returned to the physical
    /// device; tensors left on it can no longer be used, and the device's calls fail naming it), and the next
    /// <see cref="Carve"/> alike carves a new one. A device already released, or never started, is simply forgotten.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="device"/> is not a carved device.</exception>
    public static void Release(Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Kind != Kind)
        {
            throw new ArgumentException($"{device} is not a carved device; only carved ones are released (the physical device's own backend lives for the process).", nameof(device));
        }

        Carved? carved;
        lock (Gate)
        {
            _ = Origin(device.Ordinal);                            // a device of this process's carving
            carved = Devices[device.Ordinal];
            Devices[device.Ordinal] = null;                        // the next carving alike carves a new one
        }

        carved?.Release();
    }

    /// <summary>The physical device <paramref name="device"/> was carved from, or the device itself when it is not a carved one.</summary>
    public static Device PhysicalOf(Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return device.Kind == Kind ? Origin(device.Ordinal).Physical : device;
    }

    /// <summary>The cap of a carved device in bytes, or null (the physical device's own limit, or not a carved device).</summary>
    public static long? CapOf(Device device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return device.Kind == Kind ? Origin(device.Ordinal).Cap : null;
    }

    private static (Device Physical, long? Cap) Origin(int ordinal)
    {
        lock (Gate)
        {
            return (uint)ordinal < (uint)Origins.Count ? Origins[ordinal] : throw new ArgumentOutOfRangeException(nameof(ordinal), ordinal, $"{Devices.Count} devices have been carved.");
        }
    }

    // The "sim" kind: one device per carving, never listed or chosen by default.
    private sealed class CarvedKind : IDeviceKind
    {
        public string Name => Kind;

        public string Display => "Simulated";

        public string Summary => "devices carved out of a physical one, each with its own memory pool and cap (a simulated cluster)";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices
        {
            get
            {
                lock (Gate)
                {
                    return [.. SimulatedDevices.Devices.OfType<Carved>().Select(c => c.Device)];   // the ones not released
                }
            }
        }

        public string? UnavailableReason => Count == 0 ? "no device has been carved yet (SimulatedDevices.Carve, or a simulated cluster run)" : null;

        public string? Fix => null;

        public string Why => "a simulated cluster gives each rank a device of its own, carved out of a physical one with its own memory pool and cap";
    }

    // One carved device: its backend is made on first use; its Device made once, with it.
    private sealed class Carved : IFoundDevice
    {
        private readonly Lock _gate = new();
        private readonly bool? _offload;

        public Carved(Device physical, long? cap, bool? offload, int ordinal, int slot)
        {
            Physical = physical;
            PhysicalName = physical.ToString();
            Cap = cap;
            _offload = offload;
            Ordinal = ordinal;
            Slot = slot;
            Device = new Device(DeviceKind, this);
        }

        // What it was carved alike by: the physical device's name, the cap, the slot, the offload setting.
        public string PhysicalName { get; }

        public int Slot { get; }

        public bool? Offload => _offload;

        public Device Device { get; }

        public int Ordinal { get; }

        public DeviceType Type => Physical.Type;

        public Guid? Uuid => Physical.Found.Uuid;

        public long? MemoryBytes => Cap;

        public string? Driver => Physical.Found.Driver;

        public bool Listed => false;

        public string? Note => $"carved: {Name}";

        public bool IsOpen => Backend is not null;

        public Backend Open() => Start();

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;   // a carved device is one already

        public Device Physical { get; }

        public long? Cap { get; }

        public Backend? Backend { get; private set; }

        public string Name => string.Create(CultureInfo.InvariantCulture,
            $"{Kind}:{Ordinal} ({Physical}, {(Cap is { } c ? ClusterTopology.FormatMemory(c) + " cap" : "its own memory")})");

        // Set once released (Release): the device starts no new backend.
        private bool _released;

        public Backend Start()
        {
            lock (_gate)
            {
                return _released
                    ? throw new ObjectDisposedException(Name, $"{Name} was released (SimulatedDevices.Release, or its run ended); carve a device again.")
                    : Backend ??= Physical.CreateSeparateBackend(new SeparateBackendOptions(Name, Cap, _offload));
            }
        }

        // Disposes the backend (when one was started) and starts none again.
        public void Release()
        {
            lock (_gate)
            {
                _released = true;
                Backend?.Dispose();
            }
        }
    }
}
