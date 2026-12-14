// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// One kind of device (the CPU, CUDA, Vulkan, HIP, a test's): its names, the devices its driver probe finds, and what to
/// say when it finds none. Each kind is a class of its own implementing this, with no base class; a list of them
/// (<see cref="IDeviceKinds"/>) is what an edge that reads a device's name walks, comparing each kind's own
/// <see cref="Name"/>. Nothing is registered: a kind is found because it is in the list handed over.
/// </summary>
public interface IDeviceKind
{
    /// <summary>The kind's name in device names ("cuda" in "cuda:1"), compared ignoring case.</summary>
    string Name { get; }

    /// <summary>The name in messages ("CUDA").</summary>
    string Display { get; }

    /// <summary>One line about the kind, for listings and help ("cards through the CUDA driver").</summary>
    string Summary { get; }

    /// <summary>The <see cref="DeviceType"/> of its devices.</summary>
    DeviceType Type { get; }

    /// <summary>
    /// The devices found, in ordinal order: found on the first read by the driver's probe alone (no device is opened to
    /// list them), each <see cref="Device"/> made once, by its kind, so two reads give the same objects. Empty when the
    /// driver or runtime is missing (<see cref="UnavailableReason"/> says why).
    /// </summary>
    IReadOnlyList<Device> Devices { get; }

    /// <summary>Why <see cref="Devices"/> is empty, when it is; null when there is nothing to say.</summary>
    string? UnavailableReason { get; }

    /// <summary>What to install or change when none are found (doctor's fix); null when there is nothing to fix.</summary>
    string? Fix { get; }

    /// <summary>Why the kind matters (doctor's "why:" line).</summary>
    string Why { get; }
}

/// <summary>
/// One device a kind's probe found, before and after it is opened: what the driver reports without opening it, and how to
/// open it (<see cref="Open"/>, the device's own backend, once a process) or carve a separate backend out of it.
/// </summary>
public interface IFoundDevice
{
    /// <summary>The device's index among those of its kind ("1" in "cuda:1").</summary>
    int Ordinal { get; }

    /// <summary>The device's name as its driver reports it, read without opening it where the driver allows.</summary>
    string Name { get; }

    /// <summary>The <see cref="DeviceType"/> of the device.</summary>
    DeviceType Type { get; }

    /// <summary>
    /// The UUID the driver reports (the same for one card across APIs: CUDA's cuDeviceGetUuid, Vulkan's deviceUUID), so a card
    /// two kinds reach is recognized; null when unknown.
    /// </summary>
    Guid? Uuid { get; }

    /// <summary>The memory the device's tensors live in, in bytes, when the probe reports it; null otherwise.</summary>
    long? MemoryBytes { get; }

    /// <summary>The driver or runtime version, when the probe reports it; null otherwise.</summary>
    string? Driver { get; }

    /// <summary>
    /// Whether a plain run (the test runner, <c>idrak devices</c>' "In a plain run") includes the device; false for
    /// devices only worth using when named (a software rasterizer, a card another kind already drives, a test's).
    /// </summary>
    bool Listed { get; }

    /// <summary>Why the device is not listed or not chosen by default, for device listings; null when there is nothing to say.</summary>
    string? Note { get; }

    /// <summary>Whether the device's own backend has been opened (by <see cref="Open"/> or by its driver's code directly).</summary>
    bool IsOpen { get; }

    /// <summary>Opens (or returns) the device's own backend, which lives for the process.</summary>
    Backend Open();

    /// <summary>
    /// A new backend of the device, apart from the one <see cref="Open"/> returns: its own memory pool, streams and memory
    /// cap (<see cref="SeparateBackendOptions"/>), sharing the hardware; its caller disposes it. Null: the device cannot be
    /// divided.
    /// </summary>
    Backend? OpenSeparate(SeparateBackendOptions options);
}

/// <summary>
/// A fixed list of device kinds, in the order they are walked (as <c>ITypeProvider</c> is for types): the kinds an edge
/// that reads a device's name compares, the kinds a listing shows.
/// </summary>
public interface IDeviceKinds
{
    /// <summary>The kinds, in order.</summary>
    IReadOnlyList<IDeviceKind> Kinds { get; }
}

/// <summary>
/// A device's name as text ("cuda:1", "vulkan", "cpu"): its parts, and the refusal when no kind of a list has the device.
/// Nothing here looks a device up; an edge walks its own list of kinds, comparing each kind's own name.
/// </summary>
public static class DeviceName
{
    /// <summary>The kind's name and the ordinal in <paramref name="text"/> ("cuda:1": ("cuda", 1); "cuda": ("cuda", 0)), trimmed.</summary>
    /// <exception cref="FormatException">The ordinal is not a non-negative number.</exception>
    public static (string Kind, int Ordinal) Split(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        ReadOnlySpan<char> span = text.AsSpan().Trim();
        int colon = span.IndexOf(':');
        if (colon < 0)
        {
            return (span.ToString(), 0);
        }

        ReadOnlySpan<char> number = span[(colon + 1)..].Trim();
        return int.TryParse(number, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int ordinal)
            ? (span[..colon].Trim().ToString(), ordinal)
            : throw new FormatException($"'{text}' is not a device name: the part after ':' must be the device's number (\"cuda:1\").");
    }

    /// <summary>
    /// Why no kind of <paramref name="kinds"/> has the device <paramref name="text"/> names: no kind of that name (the
    /// kinds' names listed), none of that kind found (its reason), or no device of that number (how many were found).
    /// </summary>
    public static string Unknown(string text, IEnumerable<IDeviceKind> kinds)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(kinds);
        var (name, ordinal) = Split(text);
        foreach (var kind in kinds)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                int count = kind.Devices.Count;
                return count == 0
                    ? $"{kind.Display} is not available: {(kind.UnavailableReason ?? "no device found").TrimEnd('.')}."
                    : $"{kind.Display} device {ordinal} does not exist; {count} device(s) found ({kind.Name}:0{(count > 1 ? $" to {kind.Name}:{count - 1}" : "")}).";
            }
        }

        return $"No device kind '{name}' (known: {string.Join(", ", kinds.Select(k => k.Name))}).";
    }
}
