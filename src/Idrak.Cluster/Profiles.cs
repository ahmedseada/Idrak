// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using Idrak.Cluster.Abstractions;

namespace Idrak.Cluster;

/// <summary>
/// The built-in link profiles (plan 23), none of which carries a figure of some hardware: a name that states its rate
/// carries exactly that rate ("ethernet-1g": 1 Gb/s; any name takes a rate suffix, "direct-link-10g"); a link
/// this machine can reach is measured on it at first use ("same-device": a copy inside one device's memory;
/// "shared-memory": a copy in host memory; "pcie": a device's copies to and from the host); every other link
/// ("infiniband", "roce", "nvlink", "thunderbolt", "usb4", "wifi", "ethernet", "direct-link") has no rate until the
/// topology gives one in its name or a bench measures it, and the simulator refuses to guess. Latency is zero unless
/// measured; a calibration against a real run corrects both.
/// </summary>
public static class BuiltInLinks
{
    /// <summary>The bytes a measurement copies, or null for 32 MiB (at most an eighth of what the device has free); <c>IDRAK_CLUSTER_PROBE_BYTES</c>.</summary>
    public static long? ProbeBytes { get; set; } = Environment.GetEnvironmentVariable("IDRAK_CLUSTER_PROBE_BYTES") is { Length: > 0 } text
        ? ClusterTopology.ParseMemory(text)
        : null;

    internal static IEnumerable<ILinkProfile> All()
    {
        foreach (string rate in (string[])["1g", "2.5g", "10g", "100g"])
        {
            LinkProfiles.TryParseRate(rate, out double bytesPerSecond);
            yield return new LinkProfile($"ethernet-{rate}", bytesPerSecond, TimeSpan.Zero) { Summary = $"Ethernet at {rate[..^1]} Gb/s" };
        }

        foreach (var (name, summary) in new[]
                 {
                     ("ethernet", "Ethernet: give the rate (ethernet-25g)"),
                     ("direct-link", "a cable between two machines, no switch (crossover Ethernet, Thunderbolt or USB4 networking): give the rate (direct-link-10g)"),
                     ("thunderbolt", "Thunderbolt networking: give the rate (thunderbolt-40g)"),
                     ("usb4", "USB4 networking: give the rate (usb4-40g)"),
                     ("infiniband", "InfiniBand: give the rate (infiniband-200g)"),
                     ("roce", "RDMA over Converged Ethernet: give the rate (roce-100g)"),
                     ("nvlink", "NVLink between two GPUs of one machine: give the rate (nvlink-900g)"),
                     ("wifi", "Wi-Fi: give the rate (wifi-300m)"),
                 })
        {
            yield return new LinkProfile(name, 0, TimeSpan.Zero) { Summary = summary };
        }

        yield return new MeasuredLink(ClusterTopology.SameDevice, "two ranks on one device: a copy inside its memory, measured on the device", MeasureSameDevice);
        yield return new MeasuredLink("shared-memory", "two processes on one machine: a copy in host memory, measured here", _ => MeasureHost());
        yield return new MeasuredLink("pcie", "two devices of one machine through the host: a device's copies to and from host memory, measured on the device", MeasureHostStaging);
    }

    private static long Probe(Device device)
    {
        long bytes = ProbeBytes ?? 32L << 20;
        if (device.Backend.AvailableMemory() is { } free && free > 0)
        {
            bytes = Math.Min(bytes, free / 8);
        }

        return Math.Max(4096, bytes / sizeof(float) * sizeof(float));
    }

    // The rounds a call is timed in (odd: a median), and the time each round fills, about (ms).
    private const int LinkRounds = 15;
    private const double LinkRoundMs = 5;

    // The time `call` takes (seconds), settled: it runs until its times settle (Settle: a link is measured at its first
    // use, early in a process, its code as first compiled; warmed once and timed as the median of three, a device's
    // round trip through the host came out several times its settled time), then LinkRounds rounds, each after an
    // untimed call and each timing as many calls back to back as fill about LinkRoundMs, the median of the rounds' time
    // a call.
    private static double Median(Action call)
    {
        double Once()
        {
            long start = Stopwatch.GetTimestamp();
            call();
            return Stopwatch.GetElapsedTime(start).TotalSeconds;
        }

        int calls = (int)Math.Clamp(Math.Ceiling(LinkRoundMs / 1e3 / Math.Max(Settle(Once), 1e-9)), 1, 1 << 20);
        Span<double> rounds = stackalloc double[LinkRounds];
        for (int i = 0; i < rounds.Length; i++)
        {
            call();                                                         // untimed
            long start = Stopwatch.GetTimestamp();
            for (int c = 0; c < calls; c++)
            {
                call();
            }

            rounds[i] = Stopwatch.GetElapsedTime(start).TotalSeconds / calls;
        }

        rounds.Sort();
        return Math.Max(rounds[LinkRounds / 2], 1e-9);
    }

    // Runs `once` (seconds a run) until its times settle: at least `minMs` of runs, then until two windows of about 25 ms
    // take the same time a run within 2 % and the runtime compiled nothing during the second (code still being
    // recompiled runs at its first compilation's speed until the new code is in), at most `maxMs` in all. Returns the last
    // window's time a run (seconds).
    private static double Settle(Func<double> once, double minMs = 300, double maxMs = 2000)
    {
        double total = 0, window = 0, previous = double.NaN;
        int runs = 0;
        long compiled = System.Runtime.JitInfo.GetCompiledMethodCount();
        while (total < maxMs)
        {
            double ms = once() * 1e3;
            (total, window, runs) = (total + ms, window + ms, runs + 1);
            if (window < 25)
            {
                continue;
            }

            double perRun = window / runs;
            long now = System.Runtime.JitInfo.GetCompiledMethodCount();
            if (total >= minMs && now == compiled && !double.IsNaN(previous) && Math.Abs(perRun - previous) <= 0.02 * previous)
            {
                return perRun / 1e3;
            }

            (previous, window, runs, compiled) = (perRun, 0, 0, now);
        }

        return (double.IsNaN(previous) ? total / Math.Max(runs, 1) : previous) / 1e3;
    }

    private static (double Bandwidth, TimeSpan Latency) MeasureSameDevice(Device device)
    {
        var backend = device.Backend;
        int count = (int)(Probe(device) / sizeof(float));
        var x = backend.Allocate(count, zeroed: true);
        var y = backend.Allocate(count, zeroed: false);
        try
        {
            double seconds = Median(() =>
            {
                backend.Copy(x, y, count);
                backend.Synchronize();
            });
            double latency = Median(() =>
            {
                backend.Copy(x, y, 1);
                backend.Synchronize();
            });
            return (count * (double)sizeof(float) / seconds, TimeSpan.FromSeconds(latency));
        }
        finally
        {
            x.Release();
            y.Release();
        }
    }

    private static (double Bandwidth, TimeSpan Latency) MeasureHost()
    {
        int bytes = (int)Math.Min(int.MaxValue, Probe(Device.Cpu));
        var source = GC.AllocateUninitializedArray<byte>(bytes);
        var target = GC.AllocateUninitializedArray<byte>(bytes);
        double seconds = Median(() => source.AsSpan().CopyTo(target));
        double latency = Median(() => source.AsSpan(0, sizeof(float)).CopyTo(target));
        return (bytes / seconds, TimeSpan.FromSeconds(latency));
    }

    private static (double Bandwidth, TimeSpan Latency) MeasureHostStaging(Device device)
    {
        if (device.Type == DeviceType.Cpu)
        {
            return MeasureHost();
        }

        var backend = device.Backend;
        int count = (int)(Probe(device) / sizeof(float));
        var host = new float[count];
        var storage = backend.Allocate(count, zeroed: false);
        try
        {
            double down = Median(() =>
            {
                backend.Download(storage, host);
                backend.Synchronize();
            });
            double up = Median(() =>
            {
                backend.Upload(host, storage);
                backend.Synchronize();
            });
            double latency = Median(() =>
            {
                backend.Download(storage, host.AsSpan(0, 1));
                backend.Upload(host.AsSpan(0, 1), storage);
                backend.Synchronize();
            });
            return (count * (double)sizeof(float) / (down + up), TimeSpan.FromSeconds(latency));
        }
        finally
        {
            storage.Release();
        }
    }
}

/// <summary>
/// A link measured on this machine at first use, once per physical device (the simulator asks for the device a rank is
/// carved from). Unmeasured it has no bandwidth, so predicting from it refuses rather than guesses.
/// </summary>
internal sealed class MeasuredLink(string name, string summary, Func<Device, (double Bandwidth, TimeSpan Latency)> measure) : IDeviceMeasuredLink
{
    public string Name { get; } = name;

    public string Summary { get; } = summary;

    public double BandwidthBytesPerSecond => 0;

    public TimeSpan Latency => TimeSpan.Zero;

    public TimeSpan Jitter => TimeSpan.Zero;

    public double LossRate => 0;

    public double FailureRate => 0;

    public TimeSpan Predict(long bytes, Random seeded) =>
        throw new InvalidOperationException($"Link '{Name}' is measured on a device: the simulator measures it for the device a rank is on.");

    public ILinkProfile With(double? bandwidthBytesPerSecond = null, TimeSpan? latency = null, TimeSpan? jitter = null, double? lossRate = null,
        double? failureRate = null, string? name = null) =>
        new LinkProfile(name ?? Name, bandwidthBytesPerSecond ?? 0, latency ?? TimeSpan.Zero) { Summary = Summary, Jitter = jitter ?? TimeSpan.Zero, LossRate = lossRate ?? 0, FailureRate = failureRate ?? 0 };

    // The profile as measured on `device`: measured once per device, on first use, and kept on the device itself
    // (Device.Measured), not in a table here.
    public ILinkProfile On(Device device) => device.Measured.Link(this, () =>
    {
        var (bandwidth, latency) = measure(device);
        return new LinkProfile(Name, bandwidth, latency) { Summary = $"{Summary} ({device})" };
    });

    // `link` for a rank on `device` (a name: "cuda:0", found in `kinds`, the CPU's kind alone when null): measured there
    // when it is a measured link.
    public static ILinkProfile Resolve(ILinkProfile link, string device, IDeviceKinds? kinds) =>
        link is IDeviceMeasuredLink measured ? measured.On(DeviceOf(device, kinds)) : link;

    /// <summary>
    /// The device <paramref name="text"/> names, found by walking <paramref name="kinds"/> (the CPU's kind alone when null),
    /// each kind's own name compared, ignoring case.
    /// </summary>
    internal static Device DeviceOf(string text, IDeviceKinds? kinds)
    {
        IReadOnlyList<IDeviceKind> walked = kinds?.Kinds ?? [CpuDevices.Kind];
        var (name, ordinal) = DeviceName.Split(text);
        foreach (var kind in walked)
        {
            if (kind.Name.Equals(name, StringComparison.OrdinalIgnoreCase) && (uint)ordinal < (uint)kind.Devices.Count)
            {
                return kind.Devices[ordinal];
            }
        }

        throw new InvalidOperationException(DeviceName.Unknown(text, walked));
    }
}
