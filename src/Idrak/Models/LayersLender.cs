// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// A loaded model's layers that follow the memory as a lender of their device's memory (<see cref="DeviceMemoryLenders"/>):
/// a loan gives back its last layers on the device to the host (<see cref="DecoderLayers.GiveBack"/>, their caches with the
/// run's decoding context), the bytes they free kept as the run's working memory so a step boundary does not bring them
/// back while the need stands.
/// </summary>
/// <param name="layers">The model's layers.</param>
/// <param name="name">The model's name, for people.</param>
/// <param name="layerBytes">One device layer's bytes with its cache, as the placement counted them.</param>
/// <param name="costPerByte">The seconds a step loses per byte of a layer given back, or NaN where nothing was measured.</param>
internal sealed class LayersLender(DecoderLayers layers, string name, long layerBytes, double costPerByte) : IDeviceMemoryLender
{
    /// <inheritdoc />
    public Device Device => layers.Device;

    /// <inheritdoc />
    public string Name => name;

    /// <inheritdoc />
    public long Lendable => layers.Device == layers.Host ? 0 : (long)layers.DeviceLayers * Math.Max(1, layerBytes);

    /// <inheritdoc />
    public double CostPerByte => costPerByte;

    /// <inheritdoc />
    public (long Bytes, string Done) Lend(long bytes, string forWhom)
    {
        int count = (int)Math.Min(layers.DeviceLayers, (bytes + Math.Max(1, layerBytes) - 1) / Math.Max(1, layerBytes));
        var (given, freed) = layers.GiveBack(count, layers.Watched);
        if (given == 0)
        {
            return (0, $"{name} lent nothing");
        }

        Device.Backend.ReleaseCachedMemory();                              // the freed blocks back to the driver, for the load that asked
        return (freed, string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"{given} layers of {name} given back to the host ({freed / 1e6:F0} MB, {layers.DeviceLayers} left on {Device}) for {forWhom}"));
    }

    /// <summary>
    /// The seconds a step loses per byte of a layer given back, from <paramref name="request"/>'s readings (each stored type's
    /// bytes read by the CPU against by the device, a decoding step's product), or NaN where they were not measured.
    /// </summary>
    public static double CostOf(WeightPlacementRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Stored is not { Count: > 0 } stored || stored.Any(s => s.DeviceRate is not > 0 || s.CpuRate is not > 0))
        {
            return double.NaN;
        }

        double seconds = stored.Sum(s => s.LayerBytes / s.CpuRate!.Value - s.LayerBytes / s.DeviceRate!.Value);
        return Math.Max(0, seconds) / Math.Max(1, request.LayerBytes);
    }
}
