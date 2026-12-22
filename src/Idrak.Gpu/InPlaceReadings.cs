// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu;

/// <summary>
/// A stored type's in-place reading as a record of a device's tuning (TuneOp.InPlaceRead; CUDA's and HIP's
/// Backend.InPlaceReadRate): its key and the value it keeps, so the reading is measured once per machine, device, driver,
/// build, type and probe size, and later processes read it from the tuning file.
/// </summary>
internal static class InPlaceReadings
{
    /// <summary>
    /// The record's key: the kind of block it read from (<paramref name="kind"/>: HIP's host block kind, 0 where a device has
    /// one kind), the type's key number (the same in every process), and the probe's size class in MiB.
    /// </summary>
    public static TuneKey Key(int kind, TypeDescription description, long probeBytes)
    {
        ArgumentNullException.ThrowIfNull(description);
        return new(TuneOp.InPlaceRead, kind, description.KeyNumber, TuneSizes.Class((int)Math.Clamp(probeBytes >> 20, 1, int.MaxValue)), 0);
    }

    /// <summary>A reading as the record keeps it: megabytes a second, at least 1 and below HIP's lent mark (2³⁰).</summary>
    public static int Record(double bytesPerSecond) => (int)Math.Clamp(Math.Round(bytesPerSecond / 1e6), 1, (1 << 30) - 1);

    /// <summary>The bytes a second a record holds.</summary>
    public static double Rate(int record) => record * 1e6;
}
