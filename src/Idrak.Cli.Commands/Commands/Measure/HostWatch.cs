// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Operations;

namespace Idrak.Cli.Commands.Measure;

/// <summary>What a device ran on the host during a measurement: each such call copied its operands to the CPU and back.</summary>
/// <param name="Calls">The host fallbacks (<see cref="Kernels.HostCalls"/>); 0: the device ran everything itself.</param>
/// <param name="Operations">The calls by operation, the most first.</param>
internal sealed record HostWork(long Calls, IReadOnlyList<KeyValuePair<string, long>> Operations)
{
    /// <summary>The work of several measurements together.</summary>
    public static HostWork Sum(IEnumerable<HostWork> parts)
    {
        var list = parts.ToList();
        return new HostWork(list.Sum(p => p.Calls), Ordered(list.SelectMany(p => p.Operations).GroupBy(o => o.Key, StringComparer.Ordinal)
            .Select(g => KeyValuePair.Create(g.Key, g.Sum(o => o.Value)))));
    }

    /// <summary>The operations by calls, the most first (by name among equals).</summary>
    public static IReadOnlyList<KeyValuePair<string, long>> Ordered(IEnumerable<KeyValuePair<string, long>> operations) =>
        [.. operations.OrderByDescending(o => o.Value).ThenBy(o => o.Key, StringComparer.Ordinal)];
}

/// <summary>
/// Watches what a device runs on the host while a benchmark measures it, so its numbers are never the CPU's unsaid: why
/// the device's own kernels are unavailable as a whole (<see cref="Unavailable"/>, the reason <c>idrak devices</c> gives),
/// and the host fallbacks between two points (<see cref="Now"/>, <see cref="Since"/>). It listens at
/// <see cref="TelemetryLevel.Devices"/> only so the fallbacks are counted by operation; nothing is traced, so the calls measured
/// take the path they always take.
/// </summary>
internal sealed class HostWatch : ITelemetryHook, IDisposable
{
    private readonly Backend _backend;
    private readonly IDisposable _subscription;
    private bool _asked;

    /// <summary>Starts watching <paramref name="device"/> (starting its backend when nothing used it yet).</summary>
    public HostWatch(Device device)
    {
        _backend = device.Backend;
        _subscription = Telemetry.Subscribe(this);
    }

    /// <inheritdoc/>
    public TelemetryLevel Levels => TelemetryLevel.Devices;

    /// <summary>
    /// Why the device runs no kernel of its own (a missing run-time compiler, a setting), or null when it runs them. Asking
    /// may load the device's kernels, so ask after the first call of a measurement whose cold value counts that.
    /// </summary>
    public string? Unavailable => (_backend as IKernelAvailability)?.KernelsUnavailable();

    /// <summary><see cref="Unavailable"/> the first time it is asked, null from then on: for a warning said once.</summary>
    public string? FirstUnavailable()
    {
        string? reason = _asked ? null : Unavailable;
        _asked = true;
        return reason;
    }

    /// <summary>The device's counts so far, for <see cref="Since"/>.</summary>
    public HostWork Now() => new(Kernels.HostCalls(_backend), [.. Kernels.HostCallsByOperation(_backend)]);

    /// <summary>What ran on the host since <paramref name="start"/>.</summary>
    public HostWork Since(HostWork start)
    {
        var now = Now();
        var before = start.Operations.ToDictionary(StringComparer.Ordinal);
        return new HostWork(now.Calls - start.Calls, HostWork.Ordered(now.Operations
            .Select(o => KeyValuePair.Create(o.Key, o.Value - before.GetValueOrDefault(o.Key))).Where(o => o.Value > 0)));
    }

    /// <summary>Stops watching.</summary>
    public void Dispose() => _subscription.Dispose();
}
