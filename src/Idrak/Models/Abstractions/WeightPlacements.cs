// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;

namespace Idrak.Models.Abstractions;

/// <summary>
/// What a weight placement is asked (plan 37, W1): a decoder of <paramref name="Layers"/> layers to place on
/// <paramref name="Device"/>, each layer's weights taking <paramref name="LayerBytes"/>, the parts that stay on the device
/// whatever the split (token table, final norm, head) <paramref name="FixedBytes"/>, each device layer's key/value cache for
/// the run <paramref name="LayerCacheBytes"/>, the run's other working memory <paramref name="WorkingBytes"/>, and what the
/// device reports free now (<paramref name="AvailableBytes"/>: <see cref="Backend.AvailableMemory"/>, within the user's
/// limit, or null when it reports none). Every figure is measured or counted from the model, never a constant of a card.
/// </summary>
/// <param name="Device">The device the model runs on.</param>
/// <param name="Layers">The decoder's layers.</param>
/// <param name="LayerBytes">One layer's weights, in the format they are loaded in.</param>
/// <param name="FixedBytes">The weights that stay on the device in every placement.</param>
/// <param name="LayerCacheBytes">One device layer's key/value cache for the run's context.</param>
/// <param name="WorkingBytes">The run's other working memory on the device (a step's activations and scores, a headroom).</param>
/// <param name="AvailableBytes">The device's free memory now (or the user's budget), or null when it reports none.</param>
/// <param name="DeviceLayers">The layers the user put on the device (<c>IDRAK_DEVICE_LAYERS</c>, <c>--device-layers</c>), or null to size them.</param>
/// <param name="CanStream">Whether the device can keep weights in system memory and stage them (<see cref="IMemoryOffload"/>).</param>
/// <param name="Stored">
/// The stored types of a layer's matrices (counted from the checkpoint: each type's bytes in one layer, as stored) and
/// their readings on the device and the CPU (<see cref="WeightPlacements.Read"/>), or null when the checkpoint was not
/// counted (every figure then float32's).
/// </param>
/// <param name="Staging">
/// How layers kept in system memory are read when the placement streams (<see cref="WeightPlan.Staged"/>): true staged on
/// the device each pass, false read in place where they live, null whichever the readings measure faster
/// (<see cref="WeightPlacements.DefaultStaging"/>: IDRAK_WEIGHT_STAGING); a decoding step and a prompt's pass alike.
/// </param>
/// <param name="PromptRows">
/// The rows of a prompt's pass the readings of a pass longer than a decoding step's are measured at
/// (<see cref="WeightPlacements.DefaultPromptRows"/>: IDRAK_WEIGHT_PROMPT_ROWS); 0: none measured, such a pass staged.
/// </param>
public sealed record WeightPlacementRequest(Device Device, int Layers, long LayerBytes, long FixedBytes, long LayerCacheBytes, long WorkingBytes, long? AvailableBytes,
    int? DeviceLayers, bool CanStream, IReadOnlyList<StoredLayerWeights>? Stored = null, bool? Staging = null, int PromptRows = 0)
{
    /// <summary>
    /// The stored types of <see cref="Stored"/> the device's own product does not read where they live
    /// (<see cref="Backend.Reads"/>; float32's own values it computes on): their layers go to the CPU, as stored.
    /// </summary>
    public IReadOnlyList<IElementType> Unread => Device.Type == DeviceType.Cpu || Stored is null ? []
        : [.. Stored.Where(s => s.Type.Native != NativeKind.Float32 && !Device.Backend.Reads(s.Type.Description)).Select(s => s.Type)];

    /// <summary>
    /// The most layers the device holds beside the fixed weights and the working memory, each with its cache: every one when
    /// it reports no free memory.
    /// </summary>
    public int LayersThatFit
    {
        get
        {
            if (AvailableBytes is not { } free)
            {
                return Layers;
            }

            long room = free - FixedBytes - WorkingBytes;
            long each = Math.Max(1, LayerBytes + LayerCacheBytes);
            return room <= 0 ? 0 : (int)Math.Min(Layers, room / each);
        }
    }

    /// <summary>Whether the whole model fits the device.</summary>
    public bool Fits => LayersThatFit >= Layers;
}

/// <summary>
/// One stored type of a decoder layer's matrices (<see cref="WeightPlacementRequest.Stored"/>): the bytes it takes in one
/// layer, as stored, and how fast the device and the CPU read it in a product of one row (bytes a second, measured on
/// each: <see cref="WeightPlacements.MeasureRead(Device, IElementType, long)"/>; the device's also where the weight lives in system memory:
/// <see cref="WeightPlacements.MeasureInPlace(Device, IElementType, long)"/>), null before they are read.
/// </summary>
/// <param name="Type">The type.</param>
/// <param name="LayerBytes">Its bytes in one layer.</param>
/// <param name="DeviceRate">The device's reading of it, or null (not measured, or the device does not read it).</param>
/// <param name="CpuRate">The CPU's reading of it, or null.</param>
/// <param name="InPlaceRate">
/// The device's reading of it in place where it lives in system memory (no copy to the device first), or null (not
/// measured, or the device keeps no weights there).
/// </param>
/// <param name="PromptDeviceRate">
/// The device's reading of it in device memory in a product of a prompt's pass (<see cref="WeightPlacementRequest.PromptRows"/>
/// rows: <see cref="WeightPlacements.MeasureRead(Device, IElementType, long, int)"/>), or null.
/// </param>
/// <param name="PromptInPlaceRate">The device's reading of it in place in system memory in such a product, or null.</param>
public sealed record StoredLayerWeights(IElementType Type, long LayerBytes, double? DeviceRate = null, double? CpuRate = null, double? InPlaceRate = null,
    double? PromptDeviceRate = null, double? PromptInPlaceRate = null);

/// <summary>
/// Where a decoder's weights go (<see cref="IWeightPlacement.Place"/>): its first <paramref name="DeviceLayers"/> layers on
/// the device and the rest computed by the CPU from system memory, or (<paramref name="Stream"/>) every layer on the device
/// with what does not fit kept in system memory and staged per pass (<see cref="ComputeResources.OffloadToHostMemory"/>).
/// </summary>
/// <param name="Placement">The placement that chose it.</param>
/// <param name="DeviceLayers">The layers on the device (the rest on the CPU).</param>
/// <param name="Layers">The decoder's layers.</param>
/// <param name="Stream">Whether weights that do not fit are kept in system memory for the device (offload) instead of computed by the CPU.</param>
/// <param name="Reason">Why, for people: what was measured.</param>
/// <param name="Staged">
/// With <paramref name="Stream"/>: whether the weights kept in system memory are staged on the device before a layer
/// computes (copied in each pass), or read in place where they live by a pass of a few rows (a decoding step's, the
/// device's few-row products: <see cref="BackendCapabilities.FewRows"/>; a longer pass: <paramref name="PromptStaged"/>),
/// whichever the readings measured faster or the request asked (<see cref="WeightPlacementRequest.Staging"/>).
/// </param>
/// <param name="PromptStaged">
/// With <paramref name="Stream"/>: the same for a pass longer than a decoding step's (a prompt's): staged, or read in place
/// where the readings at <see cref="WeightPlacementRequest.PromptRows"/> rows measured that faster (or the request asked).
/// </param>
public sealed record WeightPlan(string Placement, int DeviceLayers, int Layers, bool Stream, string Reason, bool Staged = true, bool PromptStaged = true)
{
    /// <summary>Whether some layers are computed by the CPU.</summary>
    public bool Split => !Stream && DeviceLayers < Layers;

    /// <summary>
    /// What the placement was decided from (the free memory then, the device's reserve, the weights, the caches, the
    /// working memory with a prompt's pass), said after the reason; null where the load did not say.
    /// </summary>
    public string? Inputs { get; init; }

    /// <summary>"split: 20 of 32 layers on cuda:0, 12 on the CPU (…)".</summary>
    public override string ToString() => Inputs is null ? $"{Placement}: {Reason}" : $"{Placement}: {Reason} [from {Inputs}]";
}

/// <summary>A weight placement (<see cref="WeightPlacements"/>): how a decoder's layers are shared between the device and the CPU.</summary>
public interface IWeightPlacement
{
    /// <summary>The placement's own name ("device", "split", "stream", "auto"), what a person's or a variable's text is matched against.</summary>
    string Name { get; }

    /// <summary>The plan for <paramref name="request"/>.</summary>
    /// <exception cref="NotSupportedException">The placement cannot run on the request's device (stream without offload support).</exception>
    WeightPlan Place(WeightPlacementRequest request);

    /// <summary>
    /// At a step boundary of a run (plan 37, W2): the layers to keep on the device now, given <paramref name="current"/> of
    /// them there and <paramref name="request"/> measured now (<see cref="WeightPlacementRequest.AvailableBytes"/>: the
    /// device's free memory now; the layer and cache sizes as held). The first layers stay the device's: more of them when
    /// memory freed, fewer under pressure. By default the layers stay where they are.
    /// </summary>
    int Adjust(WeightPlacementRequest request, int current) => current;
}

/// <summary>
/// The weight placements: how a decoder whose weights may not fit its device is shared between the device and the CPU
/// (plan 37, W1). The library has <see cref="DevicePlacement"/> (<see cref="AllOnDevice"/>: every layer on the device; a
/// model that does not fit fails as before), <see cref="SplitPlacement"/> (<see cref="Split"/>, as Ollama and llama.cpp
/// do: the first layers on the device as far as its measured free memory allows, the rest computed by the CPU from system
/// memory, their key/value caches there too, so only the activations cross the bus, at each boundary),
/// <see cref="StreamPlacement"/> (<see cref="Stream"/>: every layer on the device, what does not fit kept in system memory
/// and staged per pass: <see cref="ComputeResources.OffloadToHostMemory"/>) and <see cref="AutoPlacement"/>
/// (<see cref="Auto"/>: the device when the model fits, else split or stream, whichever the bus and the CPU measured at
/// load make faster), each its own class stating its name, in one fixed list (<see cref="All"/>). A person's or a
/// variable's text (<see cref="PlacementVariable"/>) is matched against their names where it comes in (the load reading
/// the variable walks the list, each placement's own name compared); with none, auto is reached directly.
/// </summary>
public static class WeightPlacements
{
    /// <summary>Every layer on the device.</summary>
    public const string AllOnDevice = "device";

    /// <summary>The first layers on the device, the rest computed by the CPU from system memory.</summary>
    public const string Split = "split";

    /// <summary>Every layer on the device; what does not fit staged from system memory per pass (offload).</summary>
    public const string Stream = "stream";

    /// <summary>The device when the model fits, else split or stream by what the bus and the CPU measure.</summary>
    public const string Auto = "auto";

    /// <summary>The variable naming the placement a load takes when none is handed over: "IDRAK_WEIGHT_PLACEMENT".</summary>
    public const string PlacementVariable = "IDRAK_WEIGHT_PLACEMENT";

    /// <summary>The library's placements, one immutable list in source: device, split, stream, auto.</summary>
    public static IReadOnlyList<IWeightPlacement> All { get; } = Array.AsReadOnly<IWeightPlacement>([new DevicePlacement(), new SplitPlacement(), new StreamPlacement(), new AutoPlacement()]);


    /// <summary>The variable giving the layers on the device (a count, or "auto" to size them): "IDRAK_DEVICE_LAYERS".</summary>
    public const string DeviceLayersVariable = "IDRAK_DEVICE_LAYERS";


    /// <summary>The layers <see cref="DeviceLayersVariable"/> puts on the device, or null when it is not set or "auto".</summary>
    /// <exception cref="ArgumentException">Neither a count of 0 or more nor "auto".</exception>
    public static int? DefaultDeviceLayers => ParseDeviceLayers(Environment.GetEnvironmentVariable(DeviceLayersVariable), DeviceLayersVariable);

    /// <summary>The variable that turns off layers following the memory during a run when "0", "false", "off" or "no": "IDRAK_WEIGHT_GROW".</summary>
    public const string GrowVariable = "IDRAK_WEIGHT_GROW";

    /// <summary>The variable that builds each layer on its first use when "1", "true", "on" or "yes": "IDRAK_LAZY_LOAD".</summary>
    public const string LazyVariable = "IDRAK_LAZY_LOAD";

    /// <summary>
    /// Whether a split or auto placement moves layers between the device and the CPU at a run's step boundaries as the
    /// measured free memory changes (<see cref="IWeightPlacement.Adjust"/>): on unless <see cref="GrowVariable"/> turns it off.
    /// </summary>
    public static bool DefaultGrow => Environment.GetEnvironmentVariable(GrowVariable)?.Trim().ToLowerInvariant() is not ("0" or "false" or "off" or "no");

    /// <summary>Whether a load builds each decoder layer on its first use: off unless <see cref="LazyVariable"/> turns it on.</summary>
    public static bool DefaultLazy => Environment.GetEnvironmentVariable(LazyVariable)?.Trim().ToLowerInvariant() is "1" or "true" or "on" or "yes";

    /// <summary>A device-layers setting: a count of 0 or more, or null for "auto" (or nothing given); <paramref name="where"/> names it in the error.</summary>
    /// <exception cref="ArgumentException">Neither a count of 0 or more nor "auto".</exception>
    public static int? ParseDeviceLayers(string? value, string where)
    {
        if (string.IsNullOrWhiteSpace(value) || value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        return int.TryParse(value.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int layers)
            ? layers
            : throw new ArgumentException($"{where} '{value}': the layers on the device, a count of 0 or more, or auto.");
    }


    // A device's bus is kept on the device (Device.Measured), a type's reading in the type's plan of each device
    // (Backend.ReadRate): no table here.

    /// <summary>
    /// The bytes a second <paramref name="device"/> takes from system memory, measured once per device and process and kept
    /// on the device (<see cref="DeviceMeasurements.Bus"/>): a block of <paramref name="probeBytes"/> copied in once to warm
    /// the path, then timed (the fastest of three). The copy comes from a pinned slot of the device's
    /// (<see cref="Backend.CreateHostStaging"/>), as a staged weight's does from its pinned block, so the figure is the
    /// transfer's, not a pageable array's extra copy through the runtime's own buffer; from an array where the device has
    /// no pinned slots.
    /// </summary>
    public static double MeasureBus(Device device, long probeBytes)
    {
        ArgumentNullException.ThrowIfNull(device);
        return device.Measured.Bus(() =>
        {
            int count = Probe(probeBytes);
            var backend = device.Backend;
            var storage = backend.Allocate(count, zeroed: false);
            using var staging = backend.CreateHostStaging(1, count);
            float[]? values = staging is null ? new float[count] : null;
            if (staging is not null)
            {
                staging.Slot(0).Clear();
            }

            try
            {
                double best = double.MaxValue;
                for (int i = 0; i < 4; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    if (staging is not null)
                    {
                        staging.Upload(0, storage, 0, count);
                        staging.Wait(0);
                    }
                    else
                    {
                        backend.Upload(values!, storage);
                        backend.Synchronize();
                    }

                    double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
                    if (i > 0)
                    {
                        best = Math.Min(best, seconds);                         // the first warms the path (rule 76)
                    }
                }

                return count * (double)sizeof(float) / Math.Max(best, 1e-9);
            }
            finally
            {
                backend.Return(storage);
            }
        });
    }

    /// <summary>
    /// The bytes of a weight of <paramref name="type"/> a second the CPU reads while it computes a decoding step's product
    /// (<see cref="MeasureRead(Device, IElementType, long)"/> on the CPU): the model's own type, as stored, kept in the type's CPU slot.
    /// </summary>
    public static double MeasureCpu(IElementType type, long probeBytes) => MeasureRead(Device.Cpu, type, probeBytes);

    /// <summary>
    /// The bytes of a weight of <paramref name="type"/> a second <paramref name="device"/>'s own stored product reads in a
    /// decoding step's product (one row against n rows of the type, about <paramref name="probeBytes"/> of them, within a
    /// megabyte to 64 MB): the weight kept as stored on the device, the product run until its times settle (a process
    /// plans its placement early, the product's code as first compiled: warmed once and timed as the fastest of three, the
    /// readings of separate processes spread wider than settled ones, or all came out lower), then <see cref="ReadRounds"/> rounds, each after an untimed run and each timing as many runs as fill about
    /// <see cref="ReadRoundMs"/> (one run's time comes in two modes on a device, which a median of single runs picks
    /// between), the median of the rounds' time a run. Measured once per device and type, kept in the type's plan of the
    /// device (<see cref="Backend.ReadRate"/>).
    /// </summary>
    public static double MeasureRead(Device device, IElementType type, long probeBytes)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(type);
        var backend = device.Backend;
        return backend.ReadRate(type.Description, () => TimeRead(backend, type, probeBytes, inPlace: null)!.Value);
    }

    /// <summary>
    /// The bytes of a weight of <paramref name="type"/> a second <paramref name="device"/>'s own stored product reads in a
    /// product of <paramref name="rows"/> rows (a prompt's pass), the weight in device memory: <see cref="MeasureRead(Device, IElementType, long)"/>'s
    /// timing at that many rows (the weight's bytes over the time of one product). Kept with the device's measured choices
    /// where it keeps them in a file (<see cref="Backend.StoredReadRate"/>, by the rows' size class) and on the device for
    /// the rest of the process; one row is <see cref="MeasureRead(Device, IElementType, long)"/>. Null where the device does
    /// not read the type.
    /// </summary>
    public static double? MeasureRead(Device device, IElementType type, long probeBytes, int rows)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(type);
        if (rows <= 1)
        {
            return MeasureRead(device, type, probeBytes);
        }

        var backend = device.Backend;
        if (type.Native != NativeKind.Float32 && !backend.Reads(type.Description))
        {
            return null;
        }

        var (_, n, rowBytes) = ProbeShape(type, probeBytes);
        return device.Measured.ReadAt(type.Description, rows, inPlace: false,
            () => backend.StoredReadRate(type.Description, n * rowBytes, rows, inPlace: false, () => TimeRead(backend, type, probeBytes, inPlace: null, rows)));
    }

    /// <summary>
    /// The bytes of a weight of <paramref name="type"/> a second <paramref name="device"/>'s own stored product reads in a
    /// decoding step's product where the weight lives in system memory, in place (mapped into the device's address space,
    /// no copy to the device first): <see cref="MeasureRead(Device, IElementType, long)"/>'s timing with the weight moved to system memory first
    /// (<see cref="IMemoryOffload.MoveToHost"/>, kept there). Null where the device keeps no weights in system memory
    /// (no <see cref="Backend.Offload"/>), does not read the type, or cannot move the weight now. Kept with the device's
    /// measured choices where it keeps them in a file (<see cref="Backend.InPlaceReadRate"/>: CUDA's and HIP's tuning, so
    /// it is measured once per machine, device, type and probe size, and later processes read it), and on the device for
    /// the rest of the process (<see cref="DeviceMeasurements.InPlaceRead"/>).
    /// </summary>
    public static double? MeasureInPlace(Device device, IElementType type, long probeBytes) => MeasureInPlace(device, type, probeBytes, rows: 1);

    /// <summary>
    /// <see cref="MeasureInPlace(Device, IElementType, long)"/> in a product of <paramref name="rows"/> rows (a prompt's
    /// pass), kept by the rows' size class.
    /// </summary>
    public static double? MeasureInPlace(Device device, IElementType type, long probeBytes, int rows)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(type);
        var backend = device.Backend;
        if (device.Type == DeviceType.Cpu || backend.Offload is not { } offload
            || type.Native != NativeKind.Float32 && !backend.Reads(type.Description))
        {
            return null;
        }

        rows = Math.Max(1, rows);
        var (_, n, rowBytes) = ProbeShape(type, probeBytes);
        return device.Measured.ReadAt(type.Description, rows, inPlace: true,
            () => backend.StoredReadRate(type.Description, n * rowBytes, rows, inPlace: true, () => TimeRead(backend, type, probeBytes, offload, rows)));
    }

    // A reading's probe for about `probeBytes` of `type` (within a megabyte to 64 MB): k values a row (4096, whole units
    // of the type), n rows, each row's bytes as stored.
    private static (int K, int N, long RowBytes) ProbeShape(IElementType type, long probeBytes)
    {
        int unit = Math.Max(1, type.Description.UnitValues);
        int k = Math.Max(unit, 4096 / unit * unit);
        long rowBytes = Math.Max(1, type.ByteCount(k));
        int n = (int)Math.Clamp(Math.Clamp(probeBytes, 1L << 20, 64L << 20) / rowBytes, 1, int.MaxValue / k);
        return (k, n, rowBytes);
    }

    // MeasureRead's timing on `backend` in a product of `rows` rows: the weight on the device (`inPlace` null), or moved to
    // system memory by `inPlace` first (null where it does not move). The rate is the weight's bytes over one product's time.
    private static double? TimeRead(Backend backend, IElementType type, long probeBytes, IMemoryOffload? inPlace, int rows = 1)
    {
        var (k, n, rowBytes) = ProbeShape(type, probeBytes);
        rows = (int)Math.Clamp(rows, 1, int.MaxValue / Math.Max(k, n));
        var weight = backend.Allocate(type, (long)n * k, zeroed: true);
        var x = backend.Allocate(rows * k, zeroed: true);
        var y = backend.Allocate(rows * n, zeroed: false);
        try
        {
            if (inPlace is not null && !inPlace.MoveToHost(weight, keep: true))
            {
                return null;                                               // it cannot move now: no reading
            }

            double Once()
            {
                long start = Stopwatch.GetTimestamp();
                backend.StoredMatMul(x, weight, y, rows, n, k);
                backend.Synchronize();
                return Stopwatch.GetElapsedTime(start).TotalSeconds;
            }

            int calls = (int)Math.Clamp(Math.Ceiling(ReadRoundMs / 1e3 / Math.Max(Settle(Once), 1e-9)), 1, 1000);
            var rounds = new double[ReadRounds];
            for (int i = 0; i < rounds.Length; i++)
            {
                Once();                                                    // untimed
                double seconds = 0;
                for (int c = 0; c < calls; c++)
                {
                    seconds += Once();
                }

                rounds[i] = seconds / calls;
            }

            Array.Sort(rounds);
            return n * (double)rowBytes / Math.Max(rounds[rounds.Length / 2], 1e-9);
        }
        finally
        {
            weight.Release();
            x.Release();
            y.Release();
        }
    }

    /// <summary>
    /// <paramref name="request"/> with each stored type's readings (<see cref="StoredLayerWeights"/>): the CPU's of every
    /// type, the device's of each type it reads, and, where the device can keep weights in system memory
    /// (<see cref="WeightPlacementRequest.CanStream"/>) and the request does not fix them staged
    /// (<see cref="WeightPlacementRequest.Staging"/>), the device's reading of each in place there, and with
    /// <see cref="WeightPlacementRequest.PromptRows"/> its readings of each in a prompt's pass of that many rows, in device
    /// memory and in place; measured where the request does not give them (each once per device, type and rows, kept in the
    /// type's plans, the device's tuning and on the device), on a layer's bytes of the type. A reading in device memory
    /// comes before the in-place one, so a product's measured choices for the probe's shape are made with the weight in
    /// device memory, and the in-place timing takes them.
    /// </summary>
    public static WeightPlacementRequest Read(WeightPlacementRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Stored is not { } stored)
        {
            return request;
        }

        var unread = request.Unread;
        bool inPlace = request.CanStream && request.Staging != true && request.Device.Type != DeviceType.Cpu;
        return request with
        {
            Stored = [.. stored.Select(s =>
            {
                var read = s with
                {
                    CpuRate = s.CpuRate ?? MeasureCpu(s.Type, s.LayerBytes),
                    DeviceRate = s.DeviceRate ?? (unread.Contains(s.Type) ? null : MeasureRead(request.Device, s.Type, s.LayerBytes)),
                };

                if (!inPlace || unread.Contains(s.Type))
                {
                    return read;
                }

                // In place: the decoding step's reading, then a prompt's pass's (in device memory first, so the
                // product's measured choices for the probe's shape are made there).
                read = read.InPlaceRate is null ? read with { InPlaceRate = MeasureInPlace(request.Device, s.Type, s.LayerBytes) } : read;
                if (request.PromptRows > 1)
                {
                    read = read.PromptDeviceRate is null ? read with { PromptDeviceRate = MeasureRead(request.Device, s.Type, s.LayerBytes, request.PromptRows) } : read;
                    read = read.PromptInPlaceRate is null ? read with { PromptInPlaceRate = MeasureInPlace(request.Device, s.Type, s.LayerBytes, request.PromptRows) } : read;
                }

                return read;
            })],
        };
    }

    /// <summary>
    /// A token's time over one layer each way a weight can be read, from the request's readings (<see cref="Read"/>):
    /// on the device (its reading of each type), streamed (each type's bytes over the bus, then the device's reading), in
    /// place where it lives in system memory (the device's reading there), and computed by the CPU from system memory (the
    /// CPU's reading). Null where a reading is missing.
    /// </summary>
    public static (double? Device, double? Streamed, double? InPlace, double? Cpu) SecondsPerLayer(WeightPlacementRequest request, double bus)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Stored is not { Count: > 0 } stored)
        {
            return (null, null, null, null);
        }

        double? device = 0, inPlace = 0, cpu = 0;
        foreach (var s in stored)
        {
            device = s.DeviceRate is { } d && d > 0 ? device + s.LayerBytes / d : null;
            inPlace = s.InPlaceRate is { } p && p > 0 ? inPlace + s.LayerBytes / p : null;
            cpu = s.CpuRate is { } c && c > 0 ? cpu + s.LayerBytes / c : null;
        }

        double weights = stored.Sum(s => (double)s.LayerBytes);
        return (device, device + weights / Math.Max(bus, 1e-9), inPlace, cpu);
    }

    /// <summary>
    /// A prompt's pass over one layer each way a weight kept in system memory can be read, from the request's readings at
    /// <see cref="WeightPlacementRequest.PromptRows"/> rows (<see cref="Read"/>): staged (each type's bytes over the bus,
    /// then the device's reading in device memory) and in place (the device's reading there). Null where a reading is
    /// missing.
    /// </summary>
    public static (double? Staged, double? InPlace) PromptSecondsPerLayer(WeightPlacementRequest request, double bus)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Stored is not { Count: > 0 } stored)
        {
            return (null, null);
        }

        double? device = 0, inPlace = 0;
        foreach (var s in stored)
        {
            device = s.PromptDeviceRate is { } d && d > 0 ? device + s.LayerBytes / d : null;
            inPlace = s.PromptInPlaceRate is { } p && p > 0 ? inPlace + s.LayerBytes / p : null;
        }

        double weights = stored.Sum(s => (double)s.LayerBytes);
        return (device + weights / Math.Max(bus, 1e-9), inPlace);
    }

    /// <summary>
    /// How a streaming plan reads the layers it keeps in system memory, from <paramref name="request"/>'s readings
    /// (<see cref="Read"/>) and the bus: in a decoding step (Staged) and in a longer pass (PromptStaged, from the readings at
    /// <see cref="WeightPlacementRequest.PromptRows"/> rows), each staged (true) only where staging measured faster than
    /// reading in place, or where no in-place reading was made; the request's own <see cref="WeightPlacementRequest.Staging"/>
    /// for both where it gives one. Also the seconds a decoding step's layer kept there takes the chosen way (null where its
    /// readings are missing), and the measured figures for the plan's reason: a layer's time in device memory, staged, in
    /// place and on the CPU, a prompt's pass's staged and in place, and the bus.
    /// </summary>
    public static (bool Staged, bool PromptStaged, double? Seconds, string Measured) Offloaded(WeightPlacementRequest request, double bus)
    {
        ArgumentNullException.ThrowIfNull(request);
        var (device, streamed, inPlace, cpu) = SecondsPerLayer(request, bus);
        var (promptStreamed, promptInPlace) = PromptSecondsPerLayer(request, bus);
        bool staged = request.Staging ?? !(inPlace is { } p && (streamed is not { } s || p <= s));
        bool promptStaged = request.Staging ?? !(promptInPlace is { } pp && (promptStreamed is not { } ps || pp <= ps));
        string Ms(double seconds) => string.Create(CultureInfo.InvariantCulture, $"{seconds * 1e3:0.###} ms");
        var parts = new List<string>(4);
        if (device is { } d)
        {
            parts.Add($"{Ms(d)} in device memory");
        }

        if (streamed is { } st)
        {
            parts.Add($"{Ms(st)} staged");
        }

        if (inPlace is { } ip)
        {
            parts.Add($"{Ms(ip)} in place");
        }

        if (cpu is { } c)
        {
            parts.Add($"{Ms(c)} on the CPU");
        }

        string prompt = promptStreamed is { } pst && promptInPlace is { } pip
            ? string.Create(CultureInfo.InvariantCulture, $"; a prompt's pass of {request.PromptRows} rows {Ms(pst)} staged, {Ms(pip)} in place") : "";
        string how = request.Staging is { } asked ? $"; {(asked ? "staged" : "in place")} as asked" : "";
        string measured = parts.Count == 0 ? $"bus {Rate(bus)} measured{how}" : $"a layer {string.Join(", ", parts)}{prompt}; bus {Rate(bus)} measured{how}";
        return (staged, promptStaged, staged ? streamed : inPlace ?? streamed, measured);
    }

    /// <summary>
    /// The variable giving the rows of a prompt's pass a streaming placement measures its in-place and staged readings at:
    /// "IDRAK_WEIGHT_PROMPT_ROWS" (a count; 0: none measured, a longer pass staged; unset: <see cref="DefaultPromptRowsCount"/>).
    /// </summary>
    public const string PromptRowsVariable = "IDRAK_WEIGHT_PROMPT_ROWS";

    /// <summary>
    /// The rows a prompt's pass is priced at when nothing is given: the least piece a measured prompt's pass takes
    /// (<see cref="GenerationOptions.DefaultPrefillMinChunk"/>), the rows every longer pass takes at least.
    /// </summary>
    public const int DefaultPromptRowsCount = GenerationOptions.DefaultPrefillMinChunk;

    /// <summary>The rows <see cref="PromptRowsVariable"/> gives, else <see cref="DefaultPromptRowsCount"/>.</summary>
    /// <exception cref="ArgumentException">The variable is not a count of 0 or more.</exception>
    public static int DefaultPromptRows => Environment.GetEnvironmentVariable(PromptRowsVariable) is { Length: > 0 } text
        ? int.TryParse(text.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int rows) ? rows
            : throw new ArgumentException($"{PromptRowsVariable} '{text}': the rows of a prompt's pass the in-place readings are measured at, a count of 0 or more.")
        : DefaultPromptRowsCount;

    /// <summary>
    /// The variable fixing how a streaming placement reads the layers it keeps in system memory: "IDRAK_WEIGHT_STAGING"
    /// (on: staged on the device each pass; off: read in place by every pass; auto or unset: whichever measures faster, for a
    /// decoding step and for a prompt's pass apart).
    /// </summary>
    public const string StagingVariable = "IDRAK_WEIGHT_STAGING";

    /// <summary>
    /// How a streaming placement reads the layers it keeps in system memory when a load gives no choice: true staged, false
    /// in place, null measured (<see cref="StagingVariable"/>).
    /// </summary>
    /// <exception cref="ArgumentException">The variable is neither on, off nor auto.</exception>
    public static bool? DefaultStaging => ParseStaging(Environment.GetEnvironmentVariable(StagingVariable), StagingVariable);

    /// <summary>
    /// A staging setting: true for 1, true, on, yes or staged; false for 0, false, off, no or inplace; null for auto (or
    /// nothing given); <paramref name="where"/> names it in the error.
    /// </summary>
    /// <exception cref="ArgumentException">None of those.</exception>
    public static bool? ParseStaging(string? value, string where) => value?.Trim().ToLowerInvariant() switch
    {
        null or "" or "auto" => null,
        "1" or "true" or "on" or "yes" or "staged" => true,
        "0" or "false" or "off" or "no" or "inplace" or "in-place" => false,
        _ => throw new ArgumentException($"{where} '{value}': on (staged each pass), off (read in place) or auto (measured)."),
    };

    // A probe's floats: a layer's bytes, within what a quick measurement can move (a megabyte to 64 MB).
    private static int Probe(long bytes) => (int)(Math.Clamp(bytes, 1L << 20, 64L << 20) / sizeof(float));

    /// <summary>The timed rounds of a reading (<see cref="MeasureRead(Device, IElementType, long)"/>; odd: a median), after its runs settle.</summary>
    private const int ReadRounds = 15;

    /// <summary>The time a round of a reading's runs fills, about (ms).</summary>
    private const double ReadRoundMs = 5;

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

    /// <summary>
    /// What <paramref name="free"/> bytes on <paramref name="device"/> are, for a plan's reason: "left within the memory
    /// limit" where the user's limit binds there (its room, the limit less the bytes in use, at most the figure:
    /// <see cref="Backend.AvailableMemory"/> is already bounded by it, so a room equal to the figure is the limit binding),
    /// else "free".
    /// </summary>
    internal static string FreeWords(Device device, long free) =>
        device.Backend.GetMemoryUsage() is { Limit: { } max } usage && Math.Max(0, max - usage.InUse) <= free ? "left within the memory limit" : "free";

    // Gigabytes with two decimals, for the reasons.
    internal static string Gigabytes(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:0.##} GB");

    private static string Rate(double bytesPerSecond) => string.Create(CultureInfo.InvariantCulture, $"{bytesPerSecond / 1e9:0.#} GB/s");

    // The device layers a split takes: the user's count (within the model), else none where the device does not read a
    // stored type of its layers (they go to the CPU, as stored), else what fits.
    private static WeightPlan SplitPlan(WeightPlacementRequest r, string placement, string? why = null)
    {
        if (r.DeviceLayers is null && r.Unread is [_, ..] unread)
        {
            return new WeightPlan(placement, 0, r.Layers, false,
                $"every layer computed by the CPU from system memory, as stored: {r.Device} does not read {string.Join(", ", unread.Select(t => t.Name))} where it lives{(why is null ? "" : "; " + why)}");
        }

        int layers = Math.Clamp(r.DeviceLayers ?? r.LayersThatFit, 0, r.Layers);
        string sized = r.DeviceLayers is not null ? "as asked" : r.AvailableBytes is { } free
            ? $"as {Gigabytes(free)} {FreeWords(r.Device, free)} holds, {Gigabytes(r.LayerBytes)} a layer" : "the device reports no free memory";
        return new WeightPlan(placement, layers, r.Layers, false,
            $"{layers} of {r.Layers} layers on {r.Device}, {r.Layers - layers} computed by the CPU from system memory ({sized}{(why is null ? "" : "; " + why)})");
    }

    /// <summary>
    /// The device layers a run follows the memory with (split and auto, <see cref="IWeightPlacement.Adjust"/>): as many
    /// more as the free memory holds beside the working memory, each with its cache, when it holds at least one; under
    /// pressure (less free than the working memory) as many fewer as give it back; else as they are. A count the user gave
    /// stays.
    /// </summary>
    public static int Follow(WeightPlacementRequest request, int current)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.DeviceLayers is not null || request.AvailableBytes is not { } free || request.Unread.Count > 0)
        {
            return current;                                              // a layer of a type the device does not read stays on the CPU
        }

        long each = Math.Max(1, request.LayerBytes + request.LayerCacheBytes);
        long room = free - request.WorkingBytes;
        if (room < 0)
        {
            return Math.Max(0, current - (int)Math.Min(current, (-room + each - 1) / each));
        }

        return Math.Min(request.Layers, current + (int)Math.Min(request.Layers, room / each));
    }

    /// <summary>Every layer on the device (a model that does not fit fails as before).</summary>
    public sealed class DevicePlacement : IWeightPlacement
    {
        /// <inheritdoc />
        public string Name => AllOnDevice;

        /// <inheritdoc />
        public WeightPlan Place(WeightPlacementRequest request) =>
            new(AllOnDevice, request.Layers, request.Layers, false, $"every layer on {request.Device}");
    }

    /// <summary>The first layers on the device as its free memory allows (or IDRAK_DEVICE_LAYERS), the rest computed by the CPU from system memory.</summary>
    public sealed class SplitPlacement : IWeightPlacement
    {
        /// <inheritdoc />
        public string Name => Split;

        /// <inheritdoc />
        public WeightPlan Place(WeightPlacementRequest request) => SplitPlan(request, Split);

        /// <inheritdoc />
        public int Adjust(WeightPlacementRequest request, int current) => Follow(request, current);
    }

    /// <summary>
    /// Every layer on the device; what does not fit kept in system memory (offload), staged each pass or read in place,
    /// by a decoding step and by a prompt's pass apart, whichever the device's readings measure faster (or the request asks:
    /// <see cref="WeightPlacementRequest.Staging"/>).
    /// </summary>
    public sealed class StreamPlacement : IWeightPlacement
    {
        /// <inheritdoc />
        public string Name => Stream;

        /// <inheritdoc />
        public WeightPlan Place(WeightPlacementRequest request) => request.CanStream
            ? StreamPlan(request, Stream)
            : request.Fits
                ? new(Stream, request.Layers, request.Layers, false, $"every layer on {request.Device} (it fits; the device cannot stream weights)")
                : throw new NotSupportedException($"{request.Device} cannot keep weights in system memory (no offload support) and the model does not fit it: use the '{Split}' placement there.");
    }

    /// <summary>
    /// The device when the model fits; else split or stream, whichever the bus, the device's readings (staged and in place)
    /// and the CPU's measured at load make faster.
    /// </summary>
    public sealed class AutoPlacement : IWeightPlacement
    {
        /// <inheritdoc />
        public string Name => Auto;

        /// <inheritdoc />
        public int Adjust(WeightPlacementRequest request, int current) => Follow(request, current);

        /// <inheritdoc />
        public WeightPlan Place(WeightPlacementRequest request)
        {
            if (request.DeviceLayers is not null || request.Unread.Count > 0)
            {
                return SplitPlan(request, Auto);                          // the user's count; or the layers of a type the device does not read on the CPU
            }

            if (request.Fits)
            {
                return new(Auto, request.Layers, request.Layers, false, $"every layer on {request.Device} (it fits)");
            }

            if (!request.CanStream)
            {
                return SplitPlan(request, Auto, "the device cannot stream weights");
            }

            // The layers that do not fit, a token's time over each: kept in system memory for the device, staged (its
            // stored bytes over the bus, then the device's reading of each type) or read in place there (the device's
            // reading of each type where it lives), whichever is faster (Offloaded), or computed by the CPU from system
            // memory (the CPU's reading of each type), every reading measured on the model's own types. Whichever is
            // faster here wins.
            long probe = Math.Max(1, request.LayerBytes);
            double bus = MeasureBus(request.Device, probe);
            var read = Read(request);
            var (staged, promptStaged, offloaded, measured) = Offloaded(read, bus);
            var (_, _, _, cpu) = SecondsPerLayer(read, bus);
            if (offloaded is null || cpu is null)
            {
                measured = $"{measured}, CPU {Rate(MeasureCpu(Idrak.Abstraction.Types.F32.Type, probe))} for float32";
            }

            bool split = offloaded is { } o && cpu is { } cp ? cp <= o : MeasureCpu(Idrak.Abstraction.Types.F32.Type, probe) >= bus;
            return split
                ? SplitPlan(read, Auto, measured)
                : new(Auto, request.Layers, request.Layers, true,
                    $"every layer on {request.Device}, {request.Layers - request.LayersThatFit} kept in system memory and {ReadEachPass(staged, promptStaged)} ({measured})", staged, promptStaged);
        }
    }

    // A streaming plan (the stream placement's): every layer on the device, what does not fit kept in system memory and
    // read the way Offloaded measures faster (or the request asks); nothing measured where every layer fits.
    private static WeightPlan StreamPlan(WeightPlacementRequest request, string placement)
    {
        int away = Math.Max(0, request.Layers - request.LayersThatFit);
        if (away == 0)
        {
            return new(placement, request.Layers, request.Layers, true, $"every layer on {request.Device}, none of them kept in system memory", request.Staging ?? true, request.Staging ?? true);
        }

        if (request.Staging is not null || request.Stored is null)
        {
            bool staged = request.Staging ?? true;
            return new(placement, request.Layers, request.Layers, true,
                $"every layer on {request.Device}, {away} of them kept in system memory and {ReadEachPass(staged, staged)}{(request.Staging is null ? "" : " (as asked)")}", staged, staged);
        }

        var read = Read(request);
        var (best, promptBest, _, measured) = Offloaded(read, MeasureBus(request.Device, Math.Max(1, request.LayerBytes)));
        return new(placement, request.Layers, request.Layers, true,
            $"every layer on {request.Device}, {away} of them kept in system memory and {ReadEachPass(best, promptBest)} ({measured})", best, promptBest);
    }

    // How a plan's layers in system memory are read each pass, for its reason: in a decoding step and in a longer pass.
    private static string ReadEachPass(bool staged, bool promptStaged) => (staged, promptStaged) switch
    {
        (true, true) => "staged each pass",
        (false, true) => "read in place by a decoding step (staged for a longer pass)",
        (true, false) => "staged for a decoding step, read in place by a longer pass",
        (false, false) => "read in place each pass",
    };
}
