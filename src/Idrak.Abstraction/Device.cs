// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction;

/// <summary>The kind of hardware a <see cref="Device"/> runs on.</summary>
public enum DeviceType
{
    /// <summary>The host CPU, using SIMD and multi-threading.</summary>
    Cpu,

    /// <summary>An NVIDIA card, driven through the CUDA driver API.</summary>
    Cuda,

    /// <summary>A card driven through Vulkan compute (Intel, AMD and others), with kernels generated as SPIR-V.</summary>
    Vulkan,

    /// <summary>Another kind of device (a test's, an app's own kind).</summary>
    Other,

    /// <summary>An AMD card driven through the HIP runtime (the graphics driver's on Windows, ROCm's on Linux), with Idrak's own GCN kernels; no SDK.</summary>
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

    // While the device's proof runs as it opens: its backend, handed to the proof's own reads of the device (none
    // hands it out otherwise); a refusal of the whole device, kept for the process.
    private Backend? _proving;
    private DeviceException? _refusal;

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

    // A pick of the default waiting until something reads it (PickDefaultWhenRead), and the lock it runs under, once.
    private static Func<Device>? s_defaultPick;
    private static readonly Lock s_picking = new();

    /// <summary>
    /// The device new tensors and layers use when none is given: the CPU unless set. Set it to change the default for the
    /// process; an edge that lists the device kinds sets it from the devices' proof records
    /// (<see cref="DeviceProof.Fastest"/>: the device, or the CPU, that runs a model step's work fastest, each timed its own
    /// way, a tie within 3 % re-timed head to head), unless something set it first, the first time it is read
    /// (<see cref="PickDefaultWhenRead"/>).
    /// </summary>
    public static Device Default
    {
        get => Volatile.Read(ref s_setDefault) ?? PickedDefault();
        set => Volatile.Write(ref s_setDefault, value ?? throw new ArgumentNullException(nameof(value)));
    }

    /// <summary>
    /// Has <paramref name="pick"/> choose <see cref="Default"/> the first time it is read while nothing set it, rather than at
    /// once: a measured pick (<see cref="DeviceProof.Fastest"/>) probes every kind of device, and work that names its device
    /// never reads the default, so it probes no other kind. The same default as picking at once, only picked when needed.
    /// Disposing the returned scope drops a pick nothing needed (the latest pick given waits; one runs at most).
    /// </summary>
    public static IDisposable PickDefaultWhenRead(Func<Device> pick)
    {
        ArgumentNullException.ThrowIfNull(pick);
        Volatile.Write(ref s_defaultPick, pick);
        return new DefaultPick(pick);
    }

    // A waiting pick dropped when its scope ends, unless it ran or another took its place.
    private sealed class DefaultPick(Func<Device> pick) : IDisposable
    {
        public void Dispose() => Interlocked.CompareExchange(ref s_defaultPick, null, pick);
    }

    // The default nothing set: the waiting pick's, run once (a read during the pick itself gets the CPU), else the CPU.
    private static Device PickedDefault()
    {
        if (Volatile.Read(ref s_defaultPick) is null)
        {
            return Cpu;
        }

        lock (s_picking)
        {
            if (Volatile.Read(ref s_setDefault) is { } set)
            {
                return set;
            }

            if (Interlocked.Exchange(ref s_defaultPick, null) is not { } pick)
            {
                return Cpu;
            }

            Interlocked.CompareExchange(ref s_setDefault, pick(), null);
            return Volatile.Read(ref s_setDefault) ?? Cpu;
        }
    }

    /// <summary>Whether <see cref="Default"/> was set (by a host, a test runner, a measured pick), rather than the CPU by default.</summary>
    public static bool DefaultSet => Volatile.Read(ref s_setDefault) is not null;

    /// <summary>Makes <see cref="Default"/> the CPU by default again (a test runner restoring what it pinned).</summary>
    internal static void ClearDefault() => Volatile.Write(ref s_setDefault, null);

    /// <summary>Whether this is the CPU or a CUDA, Vulkan or HIP device.</summary>
    public DeviceType Type { get; }

    /// <summary>The device's index among those of its kind; always 0 for the CPU.</summary>
    public int Ordinal { get; }

    /// <summary>The kind's name: "cpu", "cuda", "vulkan", ….</summary>
    public string Kind => _kind.Name;

    /// <summary>The kind of device this is.</summary>
    public IDeviceKind DeviceKind => _kind;

    /// <summary>What the kind's probe found: the device before it is opened.</summary>
    public IFoundDevice Found => _found;

    /// <summary>What was measured on the device (its bus, the links timed from it), each once, kept on the device itself.</summary>
    public DeviceMeasurements Measured { get; } = new();

    /// <summary>A human-readable name, such as the card's model.</summary>
    public string Name => Backend.Name;

    /// <summary>
    /// What the device's proof found (<see cref="DeviceProof"/>): run as the device opened (IDRAK_DEVICE_PROOF, the open
    /// proof by default) or read from its record, or the last proof <see cref="DeviceProof.Run"/> ran; null before the
    /// device is opened, for the CPU, and with IDRAK_DEVICE_PROOF=off.
    /// </summary>
    public ProofReport? Proof { get; internal set; }

    /// <summary>
    /// True for a CUDA, Vulkan or HIP device (a device with its own memory and kernels), false for the CPU. For questions such as "does a model
    /// on this device use device memory"; which kernels a device has is the backend's to answer.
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

    /// <summary>
    /// The device's backend (the device contract: memory, copies and kernels), opened on first use: a device of any kind
    /// but the CPU's proves itself as it opens (<see cref="Proof"/>).
    /// </summary>
    /// <exception cref="DeviceException">The device's proof refused it (its basic copy or product differs from the CPU's).</exception>
    public Backend Backend => Volatile.Read(ref _backend) ?? Open();

    private Backend Open()
    {
        lock (_opening)
        {
            if (_backend is { } open)
            {
                return open;
            }

            if (_proving is { } proving)
            {
                return proving;                                    // the proof's own read of the device, on this thread
            }

            if (_refusal is { } refused)
            {
                throw refused;
            }

            var backend = _found.Open();
            _proving = backend;
            try
            {
                Proof = DeviceProof.Opened(this, backend);         // its record, or the proof IDRAK_DEVICE_PROOF asks for
            }
            catch (DeviceException e)
            {
                _refusal = e;
                throw;
            }
            finally
            {
                _proving = null;
            }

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
