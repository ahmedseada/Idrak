// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// A holder of a device's memory that can give some of it back to a load that needs it (a loaded model's layers moved to
/// the host), registered with <see cref="DeviceMemoryLenders"/> while it holds it.
/// </summary>
public interface IDeviceMemoryLender
{
    /// <summary>The device whose memory it holds.</summary>
    Device Device { get; }

    /// <summary>What it is, for people (a model's name).</summary>
    string Name { get; }

    /// <summary>The bytes it could give back now.</summary>
    long Lendable { get; }

    /// <summary>
    /// What a byte given back costs it: the seconds a step of its run loses per byte (from what it measured), or NaN where
    /// it measured nothing (counted as every other such lender). Lenders are asked cheapest first.
    /// </summary>
    double CostPerByte { get; }

    /// <summary>
    /// Gives back at least <paramref name="bytes"/> of the device's memory where it holds them (all it can where fewer),
    /// for <paramref name="forWhom"/>: the bytes given back, and what it did, for people.
    /// </summary>
    (long Bytes, string Done) Lend(long bytes, string forWhom);
}

/// <summary>
/// The device memory loaded models can lend (<see cref="IDeviceMemoryLender"/>): a load that does not fit a device asks the
/// lenders on it, cheapest first, until it fits (<see cref="ComputeResources.LendDeviceMemory"/>, off by default:
/// IDRAK_LEND_DEVICE_MEMORY), each loan said to the telemetry (<see cref="OutOfMemoryRecovered"/>, policy "lend").
/// </summary>
public static class DeviceMemoryLenders
{
    // The lenders registered now, in the order they came, held weakly: a registration keeps its lender alive, so a model an
    // app forgets without disposing it is still collected (its entry then dead, skipped and pruned).
    private static readonly List<WeakReference<IDeviceMemoryLender>> s_lenders = [];

    /// <summary>
    /// Registers <paramref name="lender"/> until the result is disposed (or the result is no longer reachable: the list
    /// holds the lender weakly, the result strongly).
    /// </summary>
    public static IDisposable Register(IDeviceMemoryLender lender)
    {
        ArgumentNullException.ThrowIfNull(lender);
        var entry = new WeakReference<IDeviceMemoryLender>(lender);
        lock (s_lenders)
        {
            s_lenders.RemoveAll(e => !e.TryGetTarget(out _));            // the forgotten ones' entries pruned
            s_lenders.Add(entry);
        }

        return new Registration(lender, entry);
    }

    /// <summary>The lenders on <paramref name="device"/> now, the living ones (tests and diagnostics).</summary>
    public static IReadOnlyList<IDeviceMemoryLender> On(Device device)
    {
        var lenders = new List<IDeviceMemoryLender>();
        lock (s_lenders)
        {
            foreach (var entry in s_lenders)
            {
                if (entry.TryGetTarget(out var lender) && lender.Device == device)
                {
                    lenders.Add(lender);
                }
            }
        }

        return lenders;
    }

    /// <summary>
    /// Asks the lenders on <paramref name="device"/>, cheapest first, to give back <paramref name="bytes"/> for
    /// <paramref name="forWhom"/> (a load that does not fit), each loan said to the telemetry: the bytes given back (0 with
    /// <see cref="ComputeResources.LendDeviceMemory"/> off, or none to ask).
    /// </summary>
    public static long MakeRoom(Device device, long bytes, string forWhom)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (!ComputeResources.LendDeviceMemory || bytes <= 0)
        {
            return 0;
        }

        long given = 0;
        int attempt = 0;
        foreach (var lender in On(device).OrderBy(l => double.IsFinite(l.CostPerByte) ? l.CostPerByte : 0d))
        {
            if (given >= bytes)
            {
                break;
            }

            if (lender.Lendable <= 0)
            {
                continue;
            }

            var (lent, done) = lender.Lend(bytes - given, forWhom);
            if (lent <= 0)
            {
                continue;
            }

            given += lent;
            Training.OutOfMemoryPolicies.Report(new OutOfMemoryRecovered(nameof(DeviceMemoryLenders), "lend",
                string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{forWhom} needs {bytes / 1e6:F0} MB more than {device} has free"),
                0, 0, ++attempt, device.ToString(), done));
        }

        return given;
    }

    // A lender's registration: it holds the lender (alive while the registration is), the list only its weak entry.
    private sealed class Registration(IDeviceMemoryLender lender, WeakReference<IDeviceMemoryLender> entry) : IDisposable
    {
        private IDeviceMemoryLender? _lender = lender;

        public void Dispose()
        {
            if (_lender is null)
            {
                return;
            }

            _lender = null;
            lock (s_lenders)
            {
                s_lenders.Remove(entry);
            }
        }
    }
}
