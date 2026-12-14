// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Diagnostics;

/// <summary>One kind of device beyond the CPU (CUDA, Vulkan, HIP, a test's) and how many were found.</summary>
/// <param name="Kind">The name in device names ("vulkan" in "vulkan:0").</param>
/// <param name="Display">The name in messages ("Vulkan").</param>
/// <param name="Count">Devices found (0 when the driver or runtime is missing).</param>
/// <param name="UnavailableReason">Why none were found, when none were; otherwise null.</param>
/// <param name="Fix">What to install or change when none were found (<see cref="IDeviceKind.Fix"/>), or null.</param>
/// <param name="Why">Why the kind matters (<see cref="IDeviceKind.Why"/>), or null.</param>
public sealed record BackendInfo(string Kind, string Display, int Count, string? UnavailableReason, string? Fix = null, string? Why = null);

/// <summary>
/// What a device reports about itself, for device listings and diagnostics (read-only; nothing here changes what the
/// device does). Values a backend does not report are null.
/// </summary>
public sealed record DeviceInfo
{
    /// <summary>The device's name in options ("cpu", "vulkan:0").</summary>
    public required string Device { get; init; }

    /// <summary>The backend kind ("cpu", "cuda", "vulkan", "hip", ...).</summary>
    public required string Kind { get; init; }

    /// <summary>The backend's name in messages ("CPU", "Vulkan").</summary>
    public required string Backend { get; init; }

    /// <summary>The device's own name, with its driver where the backend adds it; "" when it could not start.</summary>
    public required string Name { get; init; }

    /// <summary>Whether a plain run lists it (<see cref="IFoundDevice.Listed"/>); false: reached by name only.</summary>
    public bool Listed { get; init; }

    /// <summary>Whether it is <see cref="Idrak.Abstraction.Device.Default"/>.</summary>
    public bool IsDefault { get; init; }

    /// <summary>Whether it is a CUDA, Vulkan or HIP device (<see cref="Idrak.Abstraction.Device.IsGpu"/>): a device with its own memory and kernels.</summary>
    public bool IsGpu { get; init; }

    /// <summary>Why it is not listed or not chosen by default, when the backend says.</summary>
    public string? Note { get; init; }

    /// <summary>Memory the device's tensors live in, in bytes (the CPU: what the process may use).</summary>
    public long? MemoryBytes { get; init; }

    /// <summary>Compute units (multiprocessors, compute units; the CPU: logical processors); null when not reported.</summary>
    public int? ComputeUnits { get; init; }

    /// <summary>Lanes that run in lockstep (subgroup, warp or wavefront; the CPU: float lanes of a SIMD vector).</summary>
    public int? SubgroupSize { get; init; }

    /// <summary>Threads per workgroup (block) of the device's kernels, as chosen from its limits; null when none.</summary>
    public int? KernelWidth { get; init; }

    /// <summary>What the device reports itself to be: "discrete", "integrated", "virtual", "cpu" (a CPU or a software driver), or null.</summary>
    public string? HardwareKind { get; init; }

    /// <summary>The driver or runtime version, when the backend reports it separately from <see cref="Name"/>.</summary>
    public string? Driver { get; init; }

    /// <summary>More of what the device reports, by name, in the backend's order (<see cref="Idrak.Abstraction.Devices.BackendHardware.Facts"/>), or null.</summary>
    public IReadOnlyList<KeyValuePair<string, string>>? Facts { get; init; }

    /// <summary>Why the device's backend could not start, or null.</summary>
    public string? Error { get; init; }

    /// <summary>
    /// Why the device's own kernels are unavailable as a whole (<see cref="Idrak.Abstraction.Devices.IKernelAvailability"/>:
    /// a missing run-time compiler, a setting), so every operation runs through the host; null while they run.
    /// </summary>
    public string? KernelsUnavailable { get; init; }

    /// <summary>What the device's proof found (<see cref="Device.Proof"/>), or null where none ran (the CPU, IDRAK_DEVICE_PROOF=off).</summary>
    public ProofReport? Proved { get; init; }

    /// <summary>
    /// <see cref="Proved"/>'s line (<see cref="ProofReport.Summary"/>: "15 agree", "1 differ: Gather → host", ", recorded"
    /// when read from its record), or null where none ran.
    /// </summary>
    public string? Proof => Proved?.Summary;

    /// <summary>What to install or change when the device's kind fails (<see cref="IDeviceKind.Fix"/>), or null.</summary>
    public string? KindFix { get; init; }

    /// <summary>Why the device's kind matters (<see cref="IDeviceKind.Why"/>).</summary>
    public string? KindWhy { get; init; }

    /// <summary>The library's operations the device has a kernel of its own for (<see cref="Backend.OwnKernels"/>), of <see cref="Operations"/>.</summary>
    public int? Kernels { get; init; }

    /// <summary>The library's operations (<see cref="Idrak.Abstraction.Operations.Ops.All"/>).</summary>
    public int Operations { get; init; }

    /// <summary>The types of those listed (<see cref="DeviceListing.Describe"/>'s) the device's own stored product reads where they live (<see cref="Backend.Reads"/>), of <see cref="Types"/>.</summary>
    public int? TypesRead { get; init; }

    /// <summary>The types listed.</summary>
    public int Types { get; init; }

    /// <summary>Whether the device keeps tensors in system memory when it is full (<see cref="Backend.Offload"/>).</summary>
    public bool Offloads { get; init; }

    /// <summary>Whether the device records work and replays it as a graph (<see cref="Backend.SupportsGraphs"/>).</summary>
    public bool Graphs { get; init; }
}

/// <summary>
/// Every device and backend as the library sees them, for tools that list devices (the test runner's
/// <c>--list-devices</c>, <c>idrak devices</c> and <c>idrak doctor</c>).
/// </summary>
public static class DeviceListing
{
    /// <summary>
    /// The kinds of <paramref name="kinds"/> beyond the CPU's, in their order, with how many devices each found (and why
    /// none, with the kind's fix and why).
    /// </summary>
    public static IReadOnlyList<BackendInfo> Backends(IEnumerable<IDeviceKind> kinds)
    {
        ArgumentNullException.ThrowIfNull(kinds);
        return [.. kinds.Where(k => !ReferenceEquals(k, CpuDevices.Kind)).Select(k => new BackendInfo(k.Name, k.Display, k.Devices.Count,
            k.Devices.Count == 0 ? k.UnavailableReason ?? "no device found" : null, k.Fix, k.Why))];
    }

    /// <summary>
    /// Every device of every kind of <paramref name="kinds"/>, listed or reached by name only, in the kinds' order,
    /// opening each one's backend (each proves itself as it opens); one that fails to open is returned with
    /// <see cref="DeviceInfo.Error"/> set. The types read are counted among <paramref name="types"/> (null: the library's,
    /// <see cref="BuiltInTypes.All"/>).
    /// </summary>
    public static IReadOnlyList<DeviceInfo> All(IEnumerable<IDeviceKind> kinds, ITypeProvider? types = null)
    {
        ArgumentNullException.ThrowIfNull(kinds);
        return [.. kinds.SelectMany(k => k.Devices).Select(d => Describe(d, types))];
    }

    /// <summary>
    /// What <paramref name="device"/> reports (opening its backend), the types read counted among <paramref name="types"/>
    /// (null: the library's, <see cref="BuiltInTypes.All"/>). Reported to telemetry (<see cref="DeviceListed"/>,
    /// <see cref="TelemetryLevel.Devices"/>): the time to open the backend and to read what it reports, a device whose
    /// backend was not open yet (cold) apart from one already open (warm).
    /// </summary>
    public static DeviceInfo Describe(Device device, ITypeProvider? types = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        var listed = (types ?? BuiltInTypes.All).Types;
        if (!Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            return DescribeTimed(device, listed, out _, out _);
        }

        bool cold = !device.Found.IsOpen;
        var info = DescribeTimed(device, listed, out var start, out var describe);
        Telemetry.DeviceListed(new DeviceListed(info.Device, start, describe, cold, info.Error));
        return info;
    }

    private static DeviceInfo DescribeTimed(Device device, IReadOnlyList<IElementType> types, out TimeSpan start, out TimeSpan describe)
    {
        long began = System.Diagnostics.Stopwatch.GetTimestamp();
        describe = TimeSpan.Zero;
        bool isDefault = device == Device.Default;
        var info = new DeviceInfo
        {
            Device = device.ToString(),
            Kind = device.Kind,
            Backend = device.DeviceKind.Display,
            Name = "",
            Listed = device.Found.Listed,
            IsDefault = isDefault,
            IsGpu = device.IsGpu,
            Note = isDefault ? null : device.Found.Note,
            Operations = Idrak.Abstraction.Operations.Ops.All.Count,
            Types = types.Count,
            KindFix = device.DeviceKind.Fix,
            KindWhy = device.DeviceKind.Why,
        };

        Backend backend;
        try
        {
            backend = device.Backend;
        }
        catch (Exception e)
        {
            start = System.Diagnostics.Stopwatch.GetElapsedTime(began);
            return info with { Error = e.Message, Proved = device.Proof };
        }

        start = System.Diagnostics.Stopwatch.GetElapsedTime(began);
        long described = System.Diagnostics.Stopwatch.GetTimestamp();
        var hardware = backend.Hardware;
        var result = info with
        {
            Name = backend.Name,
            MemoryBytes = hardware.MemoryBytes,
            ComputeUnits = hardware.ComputeUnits,
            SubgroupSize = hardware.SubgroupSize,
            KernelWidth = hardware.KernelWidth,
            HardwareKind = hardware.HardwareKind,
            Driver = hardware.Driver,
            Facts = hardware.Facts,
            KernelsUnavailable = (backend as Idrak.Abstraction.Devices.IKernelAvailability)?.KernelsUnavailable(),
            Proved = device.Proof,
            Kernels = backend.OwnKernels.Count,
            TypesRead = types.Count(t => backend.Reads(t.Description)),
            Offloads = backend.Offload is not null,
            Graphs = backend.SupportsGraphs,
        };
        describe = System.Diagnostics.Stopwatch.GetElapsedTime(described);
        return result;
    }
}
