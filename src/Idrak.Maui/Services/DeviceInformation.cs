// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Diagnostics;
using Idrak.Maui.Abstractions;

namespace Idrak.Maui;

/// <summary>The devices as the library sees them in the app's process, over <see cref="DeviceListing"/> (<see cref="IDeviceInformation"/>).</summary>
public sealed class DeviceInformation : IDeviceInformation
{
    /// <summary>The device kinds the app knows, in the order it walks them: the library's (cpu, cuda, vulkan, hip).</summary>
    internal static IDeviceKinds Kinds => Gpu.BuiltInDevices.All;

    /// <summary>
    /// The device <paramref name="text"/> names ("cuda:1", "vulkan", "cpu"), found by walking <see cref="Kinds"/> and
    /// comparing each kind's own name, ignoring case: every setting of the app that names a device reads it here.
    /// </summary>
    internal static Device Named(string text)
    {
        var (name, ordinal) = DeviceName.Split(text);
        foreach (var kind in Kinds.Kinds)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase) && (uint)ordinal < (uint)kind.Devices.Count)
            {
                return kind.Devices[ordinal];
            }
        }

        throw new InvalidOperationException(DeviceName.Unknown(text, Kinds.Kinds));
    }

    /// <inheritdoc />
    public DeviceReport Read(IReadOnlyList<string>? devices = null)
    {
        long start = Stopwatch.GetTimestamp();
        var infos = devices is null ? DeviceListing.All(Kinds.Kinds) : [.. devices.Select(d => DeviceListing.Describe(Named(d)))];
        var details = new List<DeviceDetails>(infos.Count);
        foreach (var info in infos)
        {
            details.Add(info.Error is null ? Details(info) : new DeviceDetails(info, null, 0));
        }

        using var process = Process.GetCurrentProcess();
        var facts = new ProcessFacts(RuntimeInformation.OSDescription, RuntimeInformation.ProcessArchitecture.ToString(), RuntimeInformation.FrameworkDescription,
            Environment.ProcessorCount, Device.Cpu.Backend.Hardware.MemoryBytes ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes, process.WorkingSet64, GC.GetTotalMemory(forceFullCollection: false),
            ComputeResources.CacheFolder, ComputeResources.MaxCpuThreads);
        return new DeviceReport(details, DeviceListing.Backends(Kinds.Kinds), facts, Device.Default.ToString(), Stopwatch.GetElapsedTime(start));
    }

    private static DeviceDetails Details(DeviceInfo info)
    {
        var device = Named(info.Device);
        MemoryUsage? memory = null;
        int choices = 0;                                                        // none measured: the page shows no row for 0
        try
        {
            memory = ComputeResources.GetMemoryUsage(device);
            choices = device.Backend.ExportChoices()?.Count ?? 0;               // what it measured and keeps (its cache read again)
        }
        catch (Exception e) when (e is InvalidOperationException or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            // A device that reports no memory or no cache: the listing keeps what it has.
        }

        return new DeviceDetails(info, memory, choices);
    }
}
