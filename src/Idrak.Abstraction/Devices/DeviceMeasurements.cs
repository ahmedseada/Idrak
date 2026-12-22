// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// What was measured on one device, kept on the device itself (<see cref="Device.Measured"/>): each value measured once a
/// process, by its measurement, the first time it is asked for, then read without measuring again. Nothing here is a
/// table keyed by a device or its name: the device holds its own.
/// </summary>
public sealed class DeviceMeasurements
{
    private readonly Lock _gate = new();
    private double _bus = double.NaN;

    // The profile each measured link (a cluster link timed on the device it starts from) measured here, in the order first
    // asked: few, each found by its link.
    private (Cluster.ILinkProfile Link, Cluster.ILinkProfile Profile)[] _links = [];

    /// <summary>The bytes a second the device takes from system memory, once measured (<see cref="Bus"/>); null before.</summary>
    public double? BusBytesPerSecond => Volatile.Read(ref _bus) is var bus && !double.IsNaN(bus) ? bus : null;

    /// <summary>The bytes a second the device takes from system memory: measured by <paramref name="measure"/> the first time, then kept.</summary>
    public double Bus(Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(measure);
        double known = Volatile.Read(ref _bus);
        if (!double.IsNaN(known))
        {
            return known;
        }

        lock (_gate)
        {
            if (double.IsNaN(_bus))
            {
                Volatile.Write(ref _bus, measure());
            }

            return _bus;
        }
    }

    /// <summary>
    /// The profile measured link <paramref name="link"/> measured on this device: made by
    /// <paramref name="measure"/> the first time, then kept here.
    /// </summary>
    public Cluster.ILinkProfile Link(Cluster.ILinkProfile link, Func<Cluster.ILinkProfile> measure)
    {
        ArgumentNullException.ThrowIfNull(link);
        ArgumentNullException.ThrowIfNull(measure);
        if (Find(Volatile.Read(ref _links), link) is { } known)
        {
            return known;
        }

        lock (_gate)
        {
            if (Find(_links, link) is { } again)
            {
                return again;
            }

            var made = measure();
            Volatile.Write(ref _links, [.. _links, (link, made)]);
            return made;
        }
    }

    // The stored readings measured here (ReadAt), by stored type, rows and place, in the order first asked (NaN: the device
    // cannot read the type so): few, each found by its type's description, its rows and its place.
    private (TypeDescription Type, int Rows, bool InPlace, double Rate)[] _readings = [];

    /// <summary>
    /// The bytes a second the device's own stored product reads a weight of <paramref name="description"/> in place where
    /// it lives in system memory (mapped into the device's address space, no copy to the device first), in a decoding
    /// step's product: <see cref="ReadAt"/> in place at one row.
    /// </summary>
    public double? InPlaceRead(TypeDescription description, Func<double?> measure) => ReadAt(description, 1, inPlace: true, measure);

    /// <summary>
    /// The bytes of a weight of <paramref name="description"/> a second the device's own stored product reads in a product of
    /// <paramref name="rows"/> rows, the weight in place in system memory (<paramref name="inPlace"/>) or in device memory:
    /// measured by <paramref name="measure"/> the first time (null: the device cannot read it so), then kept here.
    /// </summary>
    public double? ReadAt(TypeDescription description, int rows, bool inPlace, Func<double?> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        if (Find(Volatile.Read(ref _readings), description, rows, inPlace) is { } known)
        {
            return double.IsNaN(known) ? null : known;
        }

        lock (_gate)
        {
            if (Find(_readings, description, rows, inPlace) is { } again)
            {
                return double.IsNaN(again) ? null : again;
            }

            double? made = measure();
            Volatile.Write(ref _readings, [.. _readings, (description, rows, inPlace, made ?? double.NaN)]);
            return made;
        }
    }

    private static double? Find((TypeDescription Type, int Rows, bool InPlace, double Rate)[] readings, TypeDescription description, int rows, bool inPlace)
    {
        foreach (var (type, at, place, rate) in readings)
        {
            if (ReferenceEquals(type, description) && at == rows && place == inPlace)
            {
                return rate;
            }
        }

        return null;
    }

    private static Cluster.ILinkProfile? Find((Cluster.ILinkProfile Link, Cluster.ILinkProfile Profile)[] links, Cluster.ILinkProfile link)
    {
        foreach (var (l, profile) in links)
        {
            if (ReferenceEquals(l, link))
            {
                return profile;
            }
        }

        return null;
    }
}
