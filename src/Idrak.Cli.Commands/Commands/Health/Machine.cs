// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Cli.Shared;
using Idrak.Diagnostics;

namespace Idrak.Cli.Commands.Health;

/// <summary>What the health commands report about the machine: versions, the runtime, devices and their drivers.</summary>
internal static class Machine
{
    /// <summary>An assembly's informational version (without the source-link suffix), or its version.</summary>
    public static string Version(Assembly assembly)
    {
        string text = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? assembly.GetName().Version?.ToString() ?? "?";
        int plus = text.IndexOf('+');
        return plus > 0 ? text[..plus] : text;
    }

    /// <summary>The tool's version.</summary>
    public static string ToolVersion => Version(typeof(Machine).Assembly);

    /// <summary>The Idrak libraries the tool runs with, by assembly name.</summary>
    public static IReadOnlyList<(string Name, string Version)> Libraries() =>
    [
        .. new[] { typeof(Idrak.Layers.Sequential).Assembly, typeof(Tensor).Assembly, typeof(Gpu.Vulkan.VulkanException).Assembly, typeof(Text.ChatTranscriptEncoder).Assembly, typeof(Idrak.Data.Downloader).Assembly }
            .Concat(AppDomain.CurrentDomain.GetAssemblies().Where(a => a.GetName().Name?.StartsWith("Idrak.", StringComparison.Ordinal) == true
                && a != typeof(Machine).Assembly && !a.IsDynamic))
            .DistinctBy(a => a.GetName().Name)
            .Select(a => (a.GetName().Name ?? "?", Version(a))),
    ];

    /// <summary>Memory the process may use (the machine's, or a container's limit).</summary>
    public static long Memory => GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;

    /// <summary>The machine as JSON: OS, architecture, processors, memory, runtime.</summary>
    public static JsonObject Json() => new()
    {
        ["os"] = RuntimeInformation.OSDescription,
        ["architecture"] = RuntimeInformation.ProcessArchitecture.ToString(),
        ["processors"] = Environment.ProcessorCount,
        ["memoryBytes"] = Memory,
        ["runtime"] = RuntimeInformation.FrameworkDescription,
    };

    /// <summary>One line: OS, architecture, processors, memory, runtime.</summary>
    public static string Describe() =>
        $"{RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture}), {Environment.ProcessorCount} logical processors, " +
        $"{Units.Bytes(Memory)} memory, {RuntimeInformation.FrameworkDescription}";

    /// <summary>A device as JSON.</summary>
    public static JsonObject Json(DeviceInfo d) => new()
    {
        ["device"] = d.Device,
        ["backend"] = d.Backend,
        ["name"] = d.Name,
        ["memoryBytes"] = d.MemoryBytes,
        ["computeUnits"] = d.ComputeUnits,
        ["subgroupSize"] = d.SubgroupSize,
        ["kernelWidth"] = d.KernelWidth,
        ["driver"] = d.Driver,
        ["kind"] = d.HardwareKind,
        ["listed"] = d.Listed,
        ["default"] = d.IsDefault,
        ["note"] = d.Note,
        ["error"] = d.Error,
        ["kernelsUnavailable"] = d.KernelsUnavailable,
        ["proof"] = d.Proof,
        ["kernels"] = d.Kernels,
        ["operations"] = d.Operations,
        ["typesRead"] = d.TypesRead,
        ["types"] = d.Types,
        ["offload"] = d.Offloads,
        ["graphs"] = d.Graphs,
        ["facts"] = d.Facts is { } facts ? new JsonObject([.. facts.Select(f => new KeyValuePair<string, JsonNode?>(f.Key, f.Value))]) : null,
    };

    /// <summary>"42 of 129", or "-" when unknown.</summary>
    public static string Of(int? count, int of) => count is int c ? Messages.T("{0} of {1}", c, of) : "-";

    /// <summary>A backend as JSON.</summary>
    public static JsonObject Json(BackendInfo b) => new()
    {
        ["kind"] = b.Kind,
        ["backend"] = b.Display,
        ["count"] = b.Count,
        ["unavailable"] = b.UnavailableReason,
        ["fix"] = b.Fix,
        ["why"] = b.Why,
    };

    /// <summary>"16.0 GB", or "-" when unknown.</summary>
    public static string Bytes(long? value) => value is long v ? Units.Bytes(v) : "-";

    /// <summary>A number, or "-" when unknown.</summary>
    public static string Number(int? value) => value is int v ? v.ToString(CultureInfo.InvariantCulture) : "-";

    /// <summary>The devices the command looks at: all of them, or only <c>--device</c> when given.</summary>
    public static IReadOnlyList<DeviceInfo> Devices(CommandContext context) =>
        context.Option("--device") is not null ? [DeviceListing.Describe(context.Device)] : DeviceListing.All(Kinds.Kinds);

    /// <summary>The device kinds the tool knows, in the order it walks them: the library's (cpu, cuda, vulkan, hip).</summary>
    public static IDeviceKinds Kinds => Gpu.BuiltInDevices.All;

    // Why Device.Default is the device it is, once the tool has looked (DefaultWhy).
    private static string? s_defaultWhy;

    /// <summary>
    /// Has <see cref="Device.Default"/> picked from the devices' saved proofs (<see cref="DeviceProof.Fastest"/>: the device
    /// that runs a model step's work fastest) the first time a command reads it, unless a host (an app, the test runner)
    /// set it first (<see cref="Device.PickDefaultWhenRead"/>): a command that names its device (--device, or the
    /// config's "device") never reads the default, so it probes no other kind of device. The reason says what the pick
    /// cost. The scope drops a pick its command did not need; null when a host set the default.
    /// </summary>
    public static IDisposable? PickDefaultWhenRead()
    {
        if (Device.DefaultSet)
        {
            Volatile.Write(ref s_defaultWhy, Volatile.Read(ref s_defaultWhy) ?? Messages.T("set by the host"));
            return null;
        }

        return Device.PickDefaultWhenRead(static () =>
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            var picked = DeviceProof.Fastest(Kinds.Kinds, out string why);
            Volatile.Write(ref s_defaultWhy, why + string.Create(CultureInfo.InvariantCulture, $"; picked in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:0.#} ms"));
            return picked;
        });
    }

    /// <summary>
    /// Why <see cref="Device.Default"/> is the device it is: the measured pick's reason, or that a host set it (the default
    /// read first, so a pick that waits for it runs).
    /// </summary>
    public static string DefaultWhy
    {
        get
        {
            _ = Device.Default;                                          // a pick waiting for the default runs first
            return Volatile.Read(ref s_defaultWhy) ?? (Device.DefaultSet ? Messages.T("set by the host") : Messages.T("the CPU"));
        }
    }

    /// <summary>
    /// The device <paramref name="text"/> names ("cuda:1", "vulkan", "cpu"), found by walking <see cref="Kinds"/> and
    /// comparing each kind's own name, ignoring case: every option and setting that names a device reads it here.
    /// </summary>
    /// <exception cref="InvalidOperationException">No kind has it: the refusal says why (no such kind, none found, no such number).</exception>
    /// <exception cref="FormatException">The text after ':' is not a number.</exception>
    public static Device Named(string text)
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

    /// <summary>The devices a plain run uses: every listed device of every kind, in the kinds' order (the CPU first).</summary>
    public static IReadOnlyList<Device> Listed() => [.. Kinds.Kinds.SelectMany(k => k.Devices).Where(d => d.Found.Listed)];
}
