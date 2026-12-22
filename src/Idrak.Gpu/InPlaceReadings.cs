// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu;

/// <summary>
/// A stored type's reading as a record of a device's tuning (CUDA's and HIP's Backend.StoredReadRate): in place
/// (TuneOp.InPlaceRead) or in device memory (TuneOp.StoredRead), its key and the value it keeps, so the reading is
/// measured once per machine, device, driver, build, type, probe size and rows' size class, and later processes read it
/// from the tuning file.
/// </summary>
internal static class InPlaceReadings
{
    /// <summary>
    /// The record's key: in place (TuneOp.InPlaceRead) or in device memory (TuneOp.StoredRead, <paramref name="inPlace"/>
    /// false), the kind of block it read from (<paramref name="kind"/>: HIP's host block kind, 0 where a device has one kind
    /// or the weight is in device memory), the type's key number (the same in every process), the probe's size class in
    /// MiB, and the rows' size class (0 for a decoding step's one row, as the first records were kept).
    /// </summary>
    public static TuneKey Key(int kind, TypeDescription description, long probeBytes, int rows = 1, bool inPlace = true)
    {
        ArgumentNullException.ThrowIfNull(description);
        return new(inPlace ? TuneOp.InPlaceRead : TuneOp.StoredRead, inPlace ? kind : 0, description.KeyNumber,
            TuneSizes.Class((int)Math.Clamp(probeBytes >> 20, 1, int.MaxValue)), rows <= 1 ? 0 : TuneSizes.Class(rows));
    }

    /// <summary>A reading as the record keeps it: megabytes a second, at least 1 and below HIP's lent mark (2³⁰).</summary>
    public static int Record(double bytesPerSecond) => (int)Math.Clamp(Math.Round(bytesPerSecond / 1e6), 1, (1 << 30) - 1);

    /// <summary>The bytes a second a record holds.</summary>
    public static double Rate(int record) => record * 1e6;
}
