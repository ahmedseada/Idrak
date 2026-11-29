// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction;

/// <summary>The kind of hardware a <see cref="Device"/> runs on.</summary>
public enum DeviceType
{
    /// <summary>The host CPU, using SIMD and multi-threading.</summary>
    Cpu,

    /// <summary>An NVIDIA GPU, driven through the CUDA driver API.</summary>
    Cuda,

    /// <summary>A GPU driven through Vulkan compute (Intel, AMD and others), with kernels generated as SPIR-V.</summary>
    Vulkan,

    /// <summary>Another kind of device (a test's, an app's own kind).</summary>
    Other,

    /// <summary>An AMD GPU driven through the HIP runtime (the graphics driver's on Windows, ROCm's on Linux), with Idrak's own GCN kernels; no SDK.</summary>
    Hip,
}

/// <summary>
/// A place where tensors live and where their math runs: one device of a kind (<see cref="IDeviceKind"/>), made once by its
/// kind. Use <see cref="Cpu"/>, a kind's <see cref="IDeviceKind.Devices"/>, or <see cref="Default"/> (the CPU unless set).
/// Two devices are equal when they are the same kind's same ordinal.
/// </summary>
public sealed class Device : IEquatable<Device>
{
    private readonly IDeviceKind _kind;
    private readonly IFoundDevice _found;
    private readonly Lock _opening = new();
    private string? _text;
    private Backend? _backend;

    /// <summary>A device of <paramref name="kind"/>, as its probe found it; a kind makes each of its devices once.</summary>
    public Device(IDeviceKind kind, IFoundDevice found)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentNullException.ThrowIfNull(found);
        _kind = kind;
        _found = found;
        Type = found.Type;
        Ordinal = found.Ordinal;
    }

    /// <summary>The host CPU (<see cref="CpuDevices.Kind"/>'s one device).</summary>
    public static Device Cpu { get; } = CpuDevices.Kind.Devices[0];

    // The default a host set, or null.
    private static Device? s_setDefault;

    /// <summary>The device new tensors and layers use when none is given: the CPU unless set. Set it to change the default for the process.</summary>
    public static Device Default
    {
        get => s_setDefault ?? Cpu;
        set => s_setDefault = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>The devices found: the CPU.</summary>
    public static IReadOnlyList<Device> Available => [Cpu];

    /// <summary>The device of a kind ("cpu") with the given ordinal.</summary>
    /// <exception cref="InvalidOperationException">No device of that kind, or the ordinal is out of range.</exception>
    public static Device Get(string kind, int ordinal = 0)
    {
        ArgumentNullException.ThrowIfNull(kind);
        if (kind.Equals(CpuDevices.Kind.Name, StringComparison.OrdinalIgnoreCase) && ordinal == 0)
        {
            return Cpu;
        }

        throw new InvalidOperationException(DeviceName.Unknown(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{kind}:{ordinal}"), [CpuDevices.Kind]));
    }

    /// <summary>The device a name such as "cpu" or "cpu:0" stands for (no ordinal: 0).</summary>
    public static Device Parse(string name)
    {
        var (kind, ordinal) = DeviceName.Split(name);
        return Get(kind, ordinal);
    }

    /// <summary>Whether this is the CPU or a GPU.</summary>
    public DeviceType Type { get; }

    /// <summary>The device's index among those of its kind; always 0 for the CPU.</summary>
    public int Ordinal { get; }

    /// <summary>The kind's name: "cpu", "cuda", "vulkan", ….</summary>
    public string Kind => _kind.Name;

    /// <summary>The kind of device this is.</summary>
    public IDeviceKind DeviceKind => _kind;

    /// <summary>What the kind's probe found: the device before it is opened.</summary>
    public IFoundDevice Found => _found;

    /// <summary>A human-readable name, such as the GPU model.</summary>
    public string Name => Backend.Name;

    /// <summary>
    /// True for a GPU (a device with its own memory and kernels), false for the CPU. For questions such as "does a model
    /// on this device use GPU memory"; which kernels a device has is the backend's to answer.
    /// </summary>
    public bool IsGpu => Type != DeviceType.Cpu;

    // The devices opened so far (their Backend made), in the order they were opened; never shrinks.
    private static Device[] s_opened = [];
    private static readonly Lock s_openedGate = new();

    /// <summary>The CPU and every device whose backend has been opened through <see cref="Backend"/>.</summary>
    internal static IEnumerable<Device> InUse()
    {
        yield return Cpu;
        foreach (var device in Volatile.Read(ref s_opened))
        {
            if (device != Cpu)
            {
                yield return device;
            }
        }
    }

    /// <summary>The device's backend (the device contract: memory, copies and kernels), opened on first use.</summary>
    public Backend Backend => Volatile.Read(ref _backend) ?? Open();

    private Backend Open()
    {
        lock (_opening)
        {
            if (_backend is { } open)
            {
                return open;
            }

            var backend = _found.Open();
            Volatile.Write(ref _backend, backend);
            lock (s_openedGate)
            {
                s_opened = [.. s_opened, this];
            }

            return backend;
        }
    }

    /// <summary>
    /// A new backend of this device, apart from <see cref="Backend"/>: its own memory pool, streams and memory cap, sharing
    /// the hardware (plan 23: a simulated cluster's devices are carved from a physical one this way).
    /// </summary>
    /// <remarks>
    /// The caller owns it and disposes it (<see cref="Backend.Dispose()"/>), which gives its memory, kernels and streams back
    /// to the device; its tensors cannot be used after that. <see cref="Backend"/>, the device's own, lives for the process
    /// and is never disposed.
    /// </remarks>
    /// <exception cref="NotSupportedException">The device cannot be divided into separate backends.</exception>
    public Backend CreateSeparateBackend(SeparateBackendOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return _found.OpenSeparate(options) ?? throw new NotSupportedException($"{_kind.Display} devices cannot be divided into separate backends.");
    }

    /// <summary>Waits until all queued work on this device has finished.</summary>
    public void Synchronize() => Backend.Synchronize();

    /// <summary>Whether <paramref name="other"/> is the same kind's same ordinal.</summary>
    public bool Equals(Device? other) =>
        ReferenceEquals(this, other) || (other is not null && ReferenceEquals(_kind, other._kind) && Ordinal == other.Ordinal);

    /// <inheritdoc />
    public override bool Equals(object? obj) => obj is Device other && Equals(other);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(_kind), Ordinal);

    /// <summary>Whether the two are the same device (the same kind's same ordinal).</summary>
    public static bool operator ==(Device? left, Device? right) => ReferenceEquals(left, right) || (left is not null && left.Equals(right));

    /// <summary>Whether the two are different devices.</summary>
    public static bool operator !=(Device? left, Device? right) => !(left == right);

    /// <inheritdoc />
    public override string ToString() =>
        _text ??= ReferenceEquals(_kind, CpuDevices.Kind) ? _kind.Name                 // made once: telemetry events name it each time
            : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{_kind.Name}:{Ordinal}");
}
