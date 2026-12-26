// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// Plan 37, W0 and W1: what crosses the bus per token (OffloadTraffic), and the plans of a decoder split between the device
// and the CPU (WeightPlacements).
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] OffloadTelemetryGroup =
    [
        ("devices: the memory a device reports available is bounded by the user's limit (ComputeResources.GpuMemoryLimit: the limit less the bytes in use), on any device, so a placement sized by it keeps every layer it plans within the limit (the stream placement's layers kept in system memory counted against it)", AvailableWithinLimit),
        ("offload telemetry: the counts add up, a snapshot's difference is what crossed since, the line and the JSON give per-token figures", OffloadTrafficCounts),
        ("offload telemetry: staging a layer's offloaded weights allocates nothing once warm (its storages found once, the forward's scope pooled), the weights staged on every pass and the next layer prefetched", StagingAllocatesNothing),
        ("offload telemetry: a device whose placement chose to read its layers in system memory in place for a decoding step (WeightPlan.Staged false) reads them there in a pass of its few-row products' rows (no staging, counted as read over the bus) and stages them in a longer pass, and one that chose it for a prompt's pass (PromptStaged false) the other way round; staged again once it chooses staging", InPlaceForFewRows),
        ("offload telemetry: a split model's activations are counted at each crossing (both ways, a step's positions × width × 4 bytes), no weight crosses; idrak run -v -j prints the placement, what it was decided from, and a \"bus\" object", SplitTrafficCounted),
    ];

    private static readonly (string Name, Action<Device> Run)[] WeightPlacementGroup =
    [
        ("weight placement: a decoder load short of the device's room asks the models there to lend it with ComputeResources.LendDeviceMemory on (every layer on the device, the loan in its notes); off (the default), fewer layers and nobody asked; a model loaded with lending on registers as a lender while it lives (with it off, not at all), held weakly so one dropped without Dispose is collected and skipped", DecoderBorrowsRoom),
        ("weight placement: a device layer's key/value cache is counted as the run is to hold it (a layout asked: its own bytes; auto: float16 where the layers' stored types pass the gate and the device holds float16 caches, float32 for float32 matrices), and said", CacheCountedAsHeld),
        ("weight placement: device, split, stream and auto plan from the request (the layers the free memory holds beside the fixed weights, the working memory and each layer's cache; the user's count; stream refused where the device cannot and the model does not fit; auto keeps a model that fits on the device); device layers parse", PlacementPlans),
        ("weight placement: layers follow the free memory at step boundaries (more on the device when it frees, fewer under pressure, a user's count kept), their weights and caches moved, the run going on with the all-CPU logits; FollowMemory off keeps them", LayersFollowMemory),
        ("weight placement: a type's reading is measured on the model's own type as stored, once per device and type, kept in the type's plan of the device (the CPU's slot, CUDA's plan of each device); the request counts a checkpoint's layers as stored, a type at a time", PlacementReadsTypes),
        ("weight placement: a type the device does not read sends every layer to the CPU as stored (the reason names it; following the memory keeps them there; a user's count kept); split or stream by the measured time a layer takes each way; a layer kept in system memory staged only where staging measures faster than reading it in place, a decoding step and a prompt's pass apart (IDRAK_WEIGHT_PROMPT_ROWS), or as asked (IDRAK_WEIGHT_STAGING)", PlacementByMeasurement),
    ];

    private static string PlacementModel => PretrainData("tiny-llama");

    private static string PlacementGguf => TestData("gguf/tiny-qwen3-q8.gguf");

    private static IFamilyProvider PlacementFamilies => Idrak.Text.Plugins.BuiltInFamilies.All;

    // A prompt of 4 positions, then 3 steps of one, as int32 ids, on the model's device.
    private static void DecodeSteps(PretrainedModel model, Device device)
    {
        using var noGrad = Autograd.NoGrad();
        using var context = new DecodingContext(device, 1, 32);
        foreach (int[] ids in new[] { new[] { 1, 5, 9, 3 }, [7], [2], [11] })
        {
            using var scope = new TensorScope();
            using var input = Tensor.Indices(ids, device).Reshape(1, ids.Length);
            _ = model.Network.ForwardCached(input, context).ToArray();
        }
    }

    // A lender of a test's: holds `bytes` of the device in a tensor, gives them back when asked.
    private sealed class TensorLender(Device device, long bytes) : IDeviceMemoryLender
    {
        private Tensor? _held = Tensor.Zeros([(int)(bytes / sizeof(float))], device);

        public int Asked { get; private set; }

        public Device Device => device;

        public string Name => "a test's lender";

        public long Lendable => _held is null ? 0 : bytes;

        public double CostPerByte => double.NaN;

        public (long Bytes, string Done) Lend(long asked, string forWhom)
        {
            Asked++;
            Free();
            device.Backend.ReleaseCachedMemory();
            return (bytes, $"{Name} gave back {bytes} bytes for {forWhom}");
        }

        public void Free()
        {
            _held?.Dispose();
            _held = null;
        }
    }

    private static void DecoderBorrowsRoom(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DecoderBorrowsRoom)))
        {
            return;
        }

        var split = MinimalKind.Devices[0];
        long? limit = ComputeResources.GpuMemoryLimit;
        bool lending = ComputeResources.LendDeviceMemory;
        PretrainedModel Load() => PretrainedModel.Load(PlacementModel, new PretrainedOptions { Device = split, Families = PlacementFamilies });
        TensorLender? lender = null;
        try
        {
            // Lending off at load: nothing registered. On: the model lends while it lives, and no more once disposed.
            int all;
            ComputeResources.LendDeviceMemory = false;
            using (var whole = Load())
            {
                all = whole.DeviceLayersNow ?? 0;
                Check(DeviceMemoryLenders.On(split).Count == 0, $"lending off at load: {DeviceMemoryLenders.On(split).Count} lenders on {split}");
            }

            ComputeResources.LendDeviceMemory = true;
            using (var lends = Load())
            {
                Check(DeviceMemoryLenders.On(split).Count == 1, $"lending on: a loaded model whose layers follow the memory lends ({DeviceMemoryLenders.On(split).Count} lenders)");
            }

            Check(DeviceMemoryLenders.On(split).Count == 0, "a disposed model lends no more");

            // A model dropped without Dispose: held weakly, it is collected, and the next request for room skips its entry.
            var dropped = LoadAndDrop(Load);
            CollectAll();                                                  // nothing of this frame's holds a lender meanwhile
            int left = LendersOn(split);
            Check(left == 0 && DeviceMemoryLenders.MakeRoom(split, 1L << 20, "a test") == 0,
                $"a model dropped without Dispose collected: {left} lenders left (the model itself {(dropped.TryGetTarget(out _) ? "still alive" : "collected")})");
            split.Backend.ReleaseCachedMemory();

            // Short of room: off, fewer layers and nobody asked; on, the lender gives back and every layer is on the device.
            lender = new TensorLender(split, 64L << 20);
            using var registration = DeviceMemoryLenders.Register(lender);
            split.Backend.ReleaseCachedMemory();
            ComputeResources.GpuMemoryLimit = split.Backend.GetMemoryUsage().InUse + (64L << 10);   // a little beside the lender's
            ComputeResources.LendDeviceMemory = false;
            int off;
            try
            {
                using var model = Load();
                off = model.DeviceLayersNow ?? 0;
            }
            catch (ResourceLimitExceededException)
            {
                off = -1;                                                  // nothing of it on the device
            }

            Check(off < all && lender.Asked == 0, $"lending off: {off} of {all} layers on {split}, the lender asked {lender.Asked} times");
            ComputeResources.LendDeviceMemory = true;
            using (var model = Load())
            {
                Check(model.DeviceLayersNow == all && lender.Asked == 1 && model.Notes.Any(n => n.Contains("lent", StringComparison.Ordinal)),
                    $"lending on: {model.DeviceLayersNow} of {all} layers, the lender asked {lender.Asked} times; {string.Join(" | ", model.Notes)}");
            }
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            ComputeResources.LendDeviceMemory = lending;
            lender?.Free();
        }
    }

    // A model loaded and dropped without Dispose (its frame gone, so nothing of this method's keeps it).
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference<PretrainedModel> LoadAndDrop(Func<PretrainedModel> load) => new(load());

    // Collections until finalizers have run and what they freed is collected too.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void CollectAll()
    {
        for (int i = 0; i < 3; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        GC.Collect();
    }

    // The living lenders on `device`, counted in a frame of its own (the list it reads is gone when it returns).
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static int LendersOn(Device device) => DeviceMemoryLenders.On(device).Count;

    private static void CacheCountedAsHeld(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(CacheCountedAsHeld)))
        {
            return;
        }

        var spec = TinyLlamaSpec();
        const int context = 64;
        long Each(KeyValueFormat format) => Idrak.Diagnostics.ModelMemory.KeyValueCacheBytes(spec, context, KeyValueLayouts.For(format)) / spec.Layers;
        var quantized = new WeightPlacementRequest(Device.Cpu, spec.Layers, LayerBytes: 100, FixedBytes: 50, LayerCacheBytes: 0, WorkingBytes: 40, AvailableBytes: 1L << 40,
            DeviceLayers: null, CanStream: false, Stored: [new StoredLayerWeights(Idrak.Types.Q4_K.Type, 100)]);
        var floats = quantized with { Stored = [new StoredLayerWeights(Idrak.Types.Q4_K.Type, 60), new StoredLayerWeights(Idrak.Abstraction.Types.F32.Type, 40)] };
        var uncounted = quantized with { Stored = null };
        var auto = KeyValueLayouts.For(KeyValueFormat.Auto);
        var (asked32, said32) = AutoWeights.LayerCache(spec, context, quantized, KeyValueLayouts.For(KeyValueFormat.Float32));
        var (asked16, _) = AutoWeights.LayerCache(spec, context, floats, KeyValueLayouts.For(KeyValueFormat.Float16));
        var (half, saidHalf) = AutoWeights.LayerCache(spec, context, quantized, auto);
        var (full, saidFull) = AutoWeights.LayerCache(spec, context, floats, auto);
        var (unknown, _) = AutoWeights.LayerCache(spec, context, uncounted, auto);
        Check(asked32 == Each(KeyValueFormat.Float32) && said32 == "float32" && asked16 == Each(KeyValueFormat.Float16) && Each(KeyValueFormat.Float16) * 2 == Each(KeyValueFormat.Float32),
            $"a layout asked: its own bytes ({asked32}, {asked16} of {Each(KeyValueFormat.Float32)}, {Each(KeyValueFormat.Float16)})");
        Check(half == Each(KeyValueFormat.Float16) && saidHalf == "float16, the gate's choice foreseen" && full == Each(KeyValueFormat.Float32)
              && saidFull == "float32, the gate's choice foreseen" && unknown == Each(KeyValueFormat.Float32),
            $"auto on the CPU (which holds float16 caches): q4_k layers {half} ({saidHalf}), with float32 matrices {full} ({saidFull}), uncounted {unknown}");
    }

    private static void SplitTrafficCounted(Device device)
    {
        int dim = TinyLlamaSpec().Dim;
        var split = device.Type == DeviceType.Cpu ? MinimalKind.Devices[0] : device;   // a device beside the CPU: the minimal one on the CPU's pass
        using (var model = PretrainedModel.Load(PlacementModel, new PretrainedOptions { Device = split, Families = PlacementFamilies, WeightPlacement = new WeightPlacements.SplitPlacement(), DeviceLayers = 1 }))
        {
            var start = OffloadTraffic.Read();
            DecodeSteps(model, split);
            var crossed = OffloadTraffic.Read().Since(start);
            long expected = 2L * (4 + 3) * dim * sizeof(float);          // to the CPU and back, at every position
            Check(model.DeviceLayersNow == 1 && crossed is { StagedBytes: 0, PrefetchedBytes: 0, MappedBytes: 0, BoundaryCrossings: 8 } && crossed.BoundaryBytes == expected,
                $"{split}: activations only, {expected} bytes in 8 crossings ({crossed.Describe(4)})");
            string said = model.Placement?.ToString() ?? "";
            Check(model.Placement?.Inputs is { } inputs && said.EndsWith($"[from {inputs}]", StringComparison.Ordinal) && inputs.Contains(" free (", StringComparison.Ordinal)
                  && inputs.Contains("key/value caches ", StringComparison.Ordinal) && inputs.Contains("working ", StringComparison.Ordinal)
                  && inputs.Contains("a prompt's pass ", StringComparison.Ordinal) && inputs.Contains("the host's room ", StringComparison.Ordinal),
                $"{split}: the placement says what it was decided from: {said}");
        }

        var (code, text, error) = RunIdrakOn(device, null, "run", CliModel, "Hello", "--max-tokens", "3", "--temperature", "0", "-j", "-v", "--device-layers", "1");
        Check(code == 0, $"idrak run on {device}: {error}");
        var bus = JsonOf(text, "run -j -v")["bus"] as JsonObject;
        Check(bus is not null && (long)bus["staged_bytes"]! == 0 && (long)bus["mapped_bytes"]! == 0, $"a \"bus\" object, no weight staged or read in place: {text}");
        if (device.Type == DeviceType.Cpu)
        {
            Check((long)bus!["bytes"]! == 0 && !error.Contains("placement", StringComparison.Ordinal), $"on the CPU nothing is split and nothing crosses: {bus} {error}");
        }
        else
        {
            Check((long)bus!["boundary_bytes"]! > 0 && (long)bus["boundary_crossings"]! % 2 == 0 && error.Contains("placement auto: 1 of 2 layers on", StringComparison.Ordinal)
                  && error.Contains("[from ", StringComparison.Ordinal),
                $"{device}: the split said and its activations counted: {bus} {error}");
        }
    }

    private static void PlacementReadsTypes(Device device)
    {
        // The CPU's reading of a type, kept in the type's CPU slot: measured once.
        var q4 = Idrak.Types.Q4_K.Type;
        double cpu = WeightPlacements.MeasureCpu(q4, 1 << 20);
        Check(cpu > 0 && WeightPlacements.MeasureCpu(q4, 1 << 20) == cpu && Device.Cpu.Backend.ReadRate(q4.Description, () => throw new InvalidOperationException("measured twice")) == cpu,
            $"the CPU reads q4_k at {cpu:E3} B/s, measured once and kept by the type");
        if (device.Type != DeviceType.Cpu && device.Backend.Reads(q4.Description))
        {
            double rate = WeightPlacements.MeasureRead(device, q4, 1 << 20);
            bool kept = device.Kind != "cuda" || device.Backend.ReadRate(q4.Description, () => throw new InvalidOperationException("measured twice")) == rate;
            Check(rate > 0 && kept, $"{device} reads q4_k at {rate:E3} B/s, kept in its plan of the device");
        }

        if (!FirstRun(nameof(PlacementReadsTypes)))
        {
            return;
        }

        // A checkpoint's layers counted as stored, a type at a time (the tiny GGUF model).
        var format = new GgufCheckpointFormat(PlacementFamilies);
        using var store = format.Open(format.Prepare(PlacementGguf));
        using var reference = PretrainedModel.Load(PlacementGguf, new PretrainedOptions { Device = Device.Cpu, Families = PlacementFamilies });
        var spec = reference.Spec;
        var counted = AutoWeights.PlacementRequest(spec, 64, Device.Cpu, null, null, stored: store);
        var floats = AutoWeights.PlacementRequest(spec, 64, Device.Cpu, null, null);
        Check(counted.Stored is { Count: > 0 } stored && stored.All(s => s.LayerBytes > 0) && counted.LayerBytes >= stored.Sum(s => s.LayerBytes)
              && floats.Stored is null && counted.LayerBytes <= floats.LayerBytes,
            $"stored {string.Join(", ", counted.Stored?.Select(s => $"{s.Type.Name} {s.LayerBytes} B") ?? [])}; a layer {counted.LayerBytes} B as stored, {floats.LayerBytes} B as float32");
    }

    private static void PlacementByMeasurement(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(PlacementByMeasurement)))
        {
            return;
        }

        // A device that reads no stored type (the minimal test device): its layers go to the CPU, as stored.
        var minimal = MinimalKind.Devices[0];
        var q4 = Idrak.Types.Q4_K.Type;
        var unread = new WeightPlacementRequest(minimal, 10, LayerBytes: 100, FixedBytes: 50, LayerCacheBytes: 10, WorkingBytes: 40, AvailableBytes: 1L << 40, DeviceLayers: null,
            CanStream: false, Stored: [new StoredLayerWeights(q4, 100)]);
        var auto = new WeightPlacements.AutoPlacement().Place(unread);
        var split = new WeightPlacements.SplitPlacement().Place(unread);
        var asked = new WeightPlacements.SplitPlacement().Place(unread with { DeviceLayers = 3 });
        Check(unread.Unread is [var t] && ReferenceEquals(t, q4) && auto is { DeviceLayers: 0, Split: true } && split.DeviceLayers == 0 && asked.DeviceLayers == 3
              && auto.Reason.Contains("does not read q4_k", StringComparison.Ordinal) && WeightPlacements.Follow(unread, 0) == 0,
            $"not read: {auto}; split {split}; asked {asked}");
        var floats = unread with { Stored = [new StoredLayerWeights(Idrak.Abstraction.Types.F32.Type, 100)] };
        Check(floats.Unread.Count == 0 && new WeightPlacements.AutoPlacement().Place(floats).DeviceLayers == 10, "float32 values are the device's own: every layer on it (it fits)");

        // A token's time over one layer each way, from the readings: the device's, streamed (the bus, then the device),
        // the CPU's.
        var read = unread with { Device = Device.Cpu, Stored = [new StoredLayerWeights(q4, 1000, DeviceRate: 1000, CpuRate: 250), new StoredLayerWeights(Idrak.Types.Q6_K.Type, 500, DeviceRate: 500, CpuRate: 100)] };
        var (onDevice, streamed, inPlace, onCpu) = WeightPlacements.SecondsPerLayer(read, bus: 500);
        Check(onDevice == 2 && streamed == 5 && inPlace is null && onCpu == 9, $"a layer: {onDevice} s on the device, {streamed} s streamed, {inPlace} s in place, {onCpu} s on the CPU");

        // Kept in system memory, a layer is staged only where staging measures faster than reading it in place (a tie
        // reads in place); the request's own choice wins; no in-place reading: staged.
        var mapped = read with { Stored = [new StoredLayerWeights(q4, 1000, DeviceRate: 1000, CpuRate: 250, InPlaceRate: 400), new StoredLayerWeights(Idrak.Types.Q6_K.Type, 500, DeviceRate: 500, CpuRate: 100, InPlaceRate: 250)] };
        var (_, _, mappedSeconds, _) = WeightPlacements.SecondsPerLayer(mapped, bus: 500);
        var faster = WeightPlacements.Offloaded(mapped, bus: 500);
        var slower = WeightPlacements.Offloaded(mapped, bus: 5000);
        var tie = WeightPlacements.Offloaded(mapped with { Stored = [new StoredLayerWeights(q4, 1000, DeviceRate: 1000, CpuRate: 250, InPlaceRate: 200)] }, bus: 250);
        var askedStaged = WeightPlacements.Offloaded(mapped with { Staging = true }, bus: 500);
        var none = WeightPlacements.Offloaded(read, bus: 500);
        Check(mappedSeconds == 4.5 && faster is { Staged: false, Seconds: 4.5 } && slower is { Staged: true } && slower.Seconds is { } st && Math.Abs(st - 2.3) < 1e-9
              && tie.Staged == false && askedStaged is { Staged: true, Seconds: 5 } && none is { Staged: true, Seconds: 5 }
              && faster.Measured == "a layer 2000 ms in device memory, 5000 ms staged, 4500 ms in place, 9000 ms on the CPU; bus 0 GB/s measured"
              && askedStaged.Measured.EndsWith("staged as asked", StringComparison.Ordinal),
            $"staged or in place: in place faster {faster}; staging faster {slower}; a tie {tie}; asked {askedStaged}; no in-place reading {none}");
        // A prompt's pass decides apart, from its readings at PromptRows rows: in place where that beats staging (the layer's
        // bytes over the bus, then the device's reading in device memory); the request's choice for both.
        var prompted = mapped with
        {
            PromptRows = 256,
            Stored =
            [
                new StoredLayerWeights(q4, 1000, DeviceRate: 1000, CpuRate: 250, InPlaceRate: 400, PromptDeviceRate: 4000, PromptInPlaceRate: 2000),
                new StoredLayerWeights(Idrak.Types.Q6_K.Type, 500, DeviceRate: 500, CpuRate: 100, InPlaceRate: 250, PromptDeviceRate: 2000, PromptInPlaceRate: 1000),
            ],
        };
        var (promptStagedSeconds, promptInPlaceSeconds) = WeightPlacements.PromptSecondsPerLayer(prompted, bus: 500);
        var promptFaster = WeightPlacements.Offloaded(prompted, bus: 500);
        var promptSlower = WeightPlacements.Offloaded(prompted, bus: 5000);
        Check(promptStagedSeconds == 3.5 && promptInPlaceSeconds == 1 && promptFaster is { Staged: false, PromptStaged: false } && promptSlower is { Staged: true, PromptStaged: true }
              && promptFaster.Measured.Contains("; a prompt's pass of 256 rows 3500 ms staged, 1000 ms in place; bus", StringComparison.Ordinal)
              && WeightPlacements.Offloaded(prompted with { Staging = false }, bus: 5000) is { Staged: false, PromptStaged: false }
              && WeightPlacements.Offloaded(prompted with { Staging = true }, bus: 500) is { Staged: true, PromptStaged: true }
              && WeightPlacements.Offloaded(mapped, bus: 500) is { Staged: false, PromptStaged: true },
            $"a prompt's pass: {promptStagedSeconds} s staged, {promptInPlaceSeconds} s in place; in place faster {promptFaster}; staging faster {promptSlower}");
        Check(WeightPlacements.DefaultPromptRowsCount == GenerationOptions.DefaultPrefillMinChunk, "a prompt's pass priced at the least piece a measured prompt's pass takes");
        Check(WeightPlacements.ParseStaging(null, "x") is null && WeightPlacements.ParseStaging(" auto ", "x") is null && WeightPlacements.ParseStaging("on", "x") == true
              && WeightPlacements.ParseStaging("staged", "x") == true && WeightPlacements.ParseStaging("OFF", "x") == false && WeightPlacements.ParseStaging("inplace", "x") == false,
            "staging settings: on, staged; off, inplace; auto or nothing: measured");
        bool badStaging = false;
        try
        {
            WeightPlacements.ParseStaging("sometimes", WeightPlacements.StagingVariable);
        }
        catch (ArgumentException e) when (e.Message.Contains(WeightPlacements.StagingVariable, StringComparison.Ordinal))
        {
            badStaging = true;
        }

        Check(badStaging, "a staging setting that is none of them fails naming the variable");
        var measured = WeightPlacements.Read(read with { Stored = [new StoredLayerWeights(q4, 1 << 20)] });
        Check(measured.Stored is [{ DeviceRate: > 0, CpuRate: > 0 }], "the readings measured where the request gives none");
    }

    private static void OffloadTrafficCounts(Device device)
    {
        _ = device;
        var before = OffloadTraffic.Read();
        OffloadTraffic.CountStaged(100);
        OffloadTraffic.CountPrefetched(50);
        OffloadTraffic.CountMapped(25);
        OffloadTraffic.CountLayer(null, staged: true, mapped: false);
        OffloadTraffic.CountLayer(OffloadTraffic.Layer("Linear up"), staged: false, mapped: true);
        OffloadTraffic.CountBoundary(16);
        var counted = OffloadTraffic.Read().Since(before);
        Check(counted is { StagedBytes: 100, PrefetchedBytes: 50, MappedBytes: 25, BoundaryBytes: 16, BoundaryCrossings: 1, LayersStaged: 1, LayersMapped: 1, BusBytes: 191 }
              && counted.MappedLayers.Count == 1 && counted.MappedLayers["Linear up"] == 1 && !counted.IsEmpty, $"the counts: {counted}");
        var json = counted.ToJson(2);
        string line = counted.Describe(2);
        Check((long)json["bytes"]! == 191 && (long)json["bytes_per_token"]! == 95 && (double)json["layers_staged_per_token"]! == 0.5 && (long)json["mapped_layers"]!["Linear up"]! == 1
              && line.StartsWith("bus: 191 B, 95 B a token", StringComparison.Ordinal) && line.Contains("Linear up ×1", StringComparison.Ordinal), $"per token: {line} {json}");
        Check(OffloadTraffic.Read().Since(OffloadTraffic.Read()).IsEmpty, "nothing since a snapshot of now");
    }

    private static void PlacementPlans(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(PlacementPlans)))
        {
            return;
        }

        var gpu = Device.Cpu;                                            // the plans read the request's figures, not the device's
        WeightPlacementRequest Request(long? free, int? asked = null, bool stream = false) =>
            new(gpu, 10, LayerBytes: 100, FixedBytes: 50, LayerCacheBytes: 10, WorkingBytes: 40, free, asked, stream);
        Check(Request(50 + 40 + 3 * 110 + 109).LayersThatFit == 3 && Request(10).LayersThatFit == 0 && Request(null).LayersThatFit == 10 && Request(5000).Fits,
            "the layers that fit: room after the fixed weights and the working memory, a layer and its cache each");
        var device_ = new WeightPlacements.DevicePlacement().Place(Request(200));
        var split = new WeightPlacements.SplitPlacement().Place(Request(50 + 40 + 4 * 110));
        var asked = new WeightPlacements.SplitPlacement().Place(Request(50 + 40 + 4 * 110, asked: 7));
        Check(device_ is { DeviceLayers: 10, Stream: false, Split: false } && split is { DeviceLayers: 4, Layers: 10, Split: true } && asked is { DeviceLayers: 7, Split: true }
              && split.ToString().StartsWith("split: 4 of 10 layers on cpu, 6 computed by the CPU", StringComparison.Ordinal),
            $"device all; split as the memory holds ({split}); split as asked ({asked})");
        var streamed = new WeightPlacements.StreamPlacement().Place(Request(300, stream: true));
        Check(streamed is { Stream: true, DeviceLayers: 10 } && new WeightPlacements.StreamPlacement().Place(Request(5000)) is { Stream: false, DeviceLayers: 10 }, $"stream: {streamed}");
        bool refused = false;
        try
        {
            new WeightPlacements.StreamPlacement().Place(Request(300));
        }
        catch (NotSupportedException)
        {
            refused = true;
        }

        Check(refused, "stream where the device cannot and the model does not fit: refused");
        Check(new WeightPlacements.AutoPlacement().Place(Request(5000)) is { DeviceLayers: 10, Split: false, Stream: false }
              && new WeightPlacements.AutoPlacement().Place(Request(300)) is { DeviceLayers: 1, Split: true }
              && new WeightPlacements.AutoPlacement().Place(Request(5000, asked: 3)) is { DeviceLayers: 3, Split: true },
            "auto: the device when it fits, a split where the device cannot stream, the user's count when given");
        bool bad = false;
        try
        {
            WeightPlacements.ParseDeviceLayers("many", "--device-layers");
        }
        catch (ArgumentException e)
        {
            bad = e.Message.Contains("--device-layers", StringComparison.Ordinal);
        }

        Check(WeightPlacements.ParseDeviceLayers("12", "x") == 12 && WeightPlacements.ParseDeviceLayers("auto", "x") is null && WeightPlacements.ParseDeviceLayers(null, "x") is null && bad,
            "device layers: a count, auto or nothing; anything else names where it came from");

        // Each placement states its own name, no two alike; a person's or a variable's text is matched against them where it
        // comes in (the load reading IDRAK_WEIGHT_PLACEMENT, on a device other than the CPU), the list walked there.
        Check(WeightPlacements.All.Select(p => p.Name).SequenceEqual([WeightPlacements.AllOnDevice, WeightPlacements.Split, WeightPlacements.Stream, WeightPlacements.Auto])
              && WeightPlacements.All.Select(p => p.Name).Distinct(StringComparer.OrdinalIgnoreCase).Count() == WeightPlacements.All.Count
              && WeightPlacements.All[1] is WeightPlacements.SplitPlacement && WeightPlacements.All[3] is WeightPlacements.AutoPlacement,
            "the placements state their own names");

        // The command line's --moe-experts: the expert placements walked where the text comes in, each one's own name
        // compared (any case, spaces around it), a name none states refused naming the option and theirs.
        var run = Idrak.Cli.CommandTable.All.First(c => c.Name == "run");
        string config = Path.Combine(TempFolder(), "config.json");
        IExpertPlacement? Chosen(string experts)
        {
            List<(string Name, string Value)> options = [("--config", config), ("--moe-experts", experts)];
            using var context = new Idrak.Cli.CommandContext(run, [], options, [], new StringWriter(), new StringWriter());
            return Idrak.Cli.Shared.ModelChoices.Choose(context, "model").MoeExperts;
        }

        string unnamed = "";
        try
        {
            Chosen("gpu");
        }
        catch (Idrak.Cli.UsageException e)
        {
            unnamed = e.Message;
        }

        Check(Chosen(" Offload ") is ExpertPlacements.OffloadPlacement && Chosen("RESIDENT") is ExpertPlacements.ResidentPlacement
              && unnamed.Contains("--moe-experts gpu", StringComparison.Ordinal) && unnamed.Contains("resident, offload, auto", StringComparison.Ordinal),
            $"--moe-experts by the placements' own names; a name none states refused naming the option and theirs: {unnamed}");
    }

    private static void LayersFollowMemory(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(LayersFollowMemory)))
        {
            return;
        }

        // Follow: as many more as the room past the working memory holds; under pressure as many fewer as give it back.
        var r = new WeightPlacementRequest(Device.Cpu, 10, LayerBytes: 100, FixedBytes: 50, LayerCacheBytes: 10, WorkingBytes: 40, AvailableBytes: 40 + 2 * 110 + 5, DeviceLayers: null, CanStream: false);
        Check(WeightPlacements.Follow(r, 3) == 5 && WeightPlacements.Follow(r with { AvailableBytes = 0 }, 3) == 2 && WeightPlacements.Follow(r with { AvailableBytes = 100 }, 3) == 3
              && WeightPlacements.Follow(r with { AvailableBytes = 0 }, 0) == 0 && WeightPlacements.Follow(r with { AvailableBytes = long.MaxValue / 4 }, 3) == 10
              && WeightPlacements.Follow(r with { DeviceLayers = 4 }, 3) == 3 && WeightPlacements.Follow(r with { AvailableBytes = null }, 3) == 3
              && ((IWeightPlacement)new WeightPlacements.DevicePlacement()).Adjust(r, 3) == 3 && new WeightPlacements.SplitPlacement().Adjust(r, 3) == 5 && new WeightPlacements.AutoPlacement().Adjust(r, 3) == 5,
            "grow by what the room holds, shrink by what the pressure asks, keep a user's count; device keeps its layers");
        LayersFollowMemoryOnDevice(device);
    }

    // The device half: a split model's layers move between the device and the CPU as the free memory changes, the run
    // going on with the all-CPU logits.
    private static void LayersFollowMemoryOnDevice(Device device)
    {
        if (device.Type == DeviceType.Cpu || device.Backend.AvailableMemory() is null)
        {
            return;                                                      // nothing to move between on the CPU (or no free memory reported)
        }

        using var reference = PretrainedModel.Load(PlacementModel, new PretrainedOptions { Device = Device.Cpu, Families = PlacementFamilies });
        var spec = reference.Spec;
        var request = AutoWeights.PlacementRequest(spec, Math.Min(AutoWeights.DefaultContext, spec.MaxPositions), device, null, null);
        long budget = request.FixedBytes + request.WorkingBytes + request.LayerBytes + request.LayerCacheBytes + request.LayerBytes / 2;
        long? reserveBefore = ComputeResources.GpuMemoryReserve;
        try
        {
            foreach (bool lazy in new[] { false, true })
            {
                ComputeResources.GpuMemoryReserve = 0;                   // the device's whole free memory: room to grow
                using var model = PretrainedModel.Load(PlacementModel, new PretrainedOptions
                {
                    Device = device, Families = PlacementFamilies, WeightPlacement = new WeightPlacements.AutoPlacement(), AutoWeightsBudget = budget, LazyLayers = lazy,
                });
                Check(model.Placement is { Split: true, DeviceLayers: 1 } && model.DeviceLayersNow == 1, $"lazy {lazy}: split at load ({model.Placement})");
                using var context = new DecodingContext(device, 1, 32);
                using var cpuContext = new DecodingContext(Device.Cpu, 1, 32);
                var moves = OffloadTraffic.Read();
                var counts = new List<int>();
                using (Autograd.NoGrad())
                {
                    void Step(int[] ids, string what)
                    {
                        using var scope = new TensorScope();
                        var got = model.Network.ForwardCached(Tensor.Indices(ids, device).Reshape(1, ids.Length), context).ToArray();
                        var expected = reference.Network.ForwardCached(Tensor.Indices(ids, Device.Cpu).Reshape(1, ids.Length), cpuContext).ToArray();
                        AssertClose(expected, got, 2e-3f, $"lazy {lazy}, {what} ({model.DeviceLayersNow} layers on {device})");
                        counts.Add(model.DeviceLayersNow ?? -1);
                    }

                    Step([1, 5, 9, 3], "the prompt");                       // its step's end: the room frees, layer 1 comes to the device
                    Step([7], "a step on the device");
                    ComputeResources.GpuMemoryReserve = long.MaxValue / 4;   // nothing reported free: pressure
                    Step([2], "a step under pressure");                    // its end: layers go back to the CPU
                    Step([11], "a step after shrinking");
                    ComputeResources.GpuMemoryReserve = 0;
                    Step([4], "a step with room again");
                    Step([6], "a step after growing again");
                }

                var moved = OffloadTraffic.Read().Since(moves);
                Check(counts[0] == 2 && counts[1] == 2 && counts[2] < 2 && counts[3] <= counts[2] && counts[4] == 2 && counts[5] == 2 && moved.LayersMoved >= 3 && moved.MovedBytes > 0,
                    $"lazy {lazy}: device layers after each step {string.Join(", ", counts)}; {moved.LayersMoved} layers moved ({moved.MovedBytes} bytes)");
            }

            // Following off: the layers stay where the load put them.
            ComputeResources.GpuMemoryReserve = 0;
            using var still = PretrainedModel.Load(PlacementModel, new PretrainedOptions { Device = device, Families = PlacementFamilies, WeightPlacement = new WeightPlacements.AutoPlacement(), AutoWeightsBudget = budget, FollowMemory = false });
            DecodeSteps(still, device);
            Check(still.DeviceLayersNow == 1, $"FollowMemory off: still {still.DeviceLayersNow} layer on {device}");
        }
        finally
        {
            ComputeResources.GpuMemoryReserve = reserveBefore;
        }
    }

    /// <summary>The staging test device's kind: one device, staging:0, whose every storage counts as offloaded; by name only.</summary>
    internal static readonly IDeviceKind StagingKind = new StagingDevices();

    private sealed class StagingDevices : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "staging";

        public string Display => "Staging";

        public string Summary => "a test device whose every storage counts as offloaded (the staging hooks measured without a GPU)";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => _devices ??= [new Device(this, new StagingFound())];

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "A test device: proves staging offloaded weights allocates nothing once warm.";
    }

    private sealed class StagingFound : IFoundDevice
    {
        public int Ordinal => 0;

        public string Name => StagingBackend.Instance.Name;

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => null;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => false;

        public string? Note => "test backend (every storage offloaded): by name only";

        public bool IsOpen => true;

        public Backend Open() => StagingBackend.Instance;

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    // A device that reports its memory (IMemoryReport) with a limit of its own (a separate backend's cap): what it reports
    // available, against the limit less the bytes in use.
    private sealed class ReportingBackend(long? reported, long inUse, long? limit) : Backend, IMemoryReport
    {
        public override BackendCapabilities Capabilities { get; } = Device.Cpu.Backend.Capabilities;

        public override string Kind => "reporting";

        public override string Name => "reporting test (its memory and its limit given)";

        public override Storage Allocate(int length, bool zeroed) => new MinimalStorage(this, new float[length], length);

        public override void Return(Storage storage)
        {
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => new(inUse, 0, limit);

        public override void ReleaseCachedMemory()
        {
        }

        public override void Upload(ReadOnlySpan<float> source, Storage destination) => source.CopyTo(((MinimalStorage)destination).Data);

        public override void Download(Storage source, Span<float> destination) => ((MinimalStorage)source).Data.AsSpan(0, destination.Length).CopyTo(destination);

        public override void DownloadRange(Storage source, int offset, Span<float> destination) =>
            ((MinimalStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);

        public override void Synchronize()
        {
        }

        long? IMemoryReport.ReportAvailableMemory() => reported;

        long? IMemoryReport.ReportFreeMemory() => reported;
    }

    private static void AvailableWithinLimit(Device device)
    {
        _ = device;
        const long G = 1L << 30, M = 1L << 20;
        Check(new ReportingBackend(12 * G, 100 * M, null).AvailableMemory() == 12 * G, "no limit: the device's report");
        Check(new ReportingBackend(12 * G, 100 * M, 1536 * M).AvailableMemory() == 1436 * M, "a limit under the report: the limit less the bytes in use");
        Check(new ReportingBackend(512 * M, 100 * M, 1536 * M).AvailableMemory() == 512 * M, "a report under the limit: the report");
        Check(new ReportingBackend(null, 100 * M, 1536 * M).AvailableMemory() == 1436 * M, "a device reporting nothing: the limit's room");
        Check(new ReportingBackend(12 * G, 2 * G, 1536 * M).AvailableMemory() == 0, "past its limit: no room");

        // A placement sized by it: 28 layers of 100 MiB beside 300 MiB fixed and 200 MiB working memory, under a 1.5 GiB
        // limit on a device reporting 12 GiB free, fits 10 layers, not all 28.
        long available = new ReportingBackend(12 * G, 0, 1536 * M).AvailableMemory()!.Value;
        var request = new WeightPlacementRequest(Device.Cpu, 28, 100 * M, 300 * M, 0, 200 * M, available, null, CanStream: true);
        Check(request.LayersThatFit == 10 && !request.Fits, $"the layers that fit within the limit: {request.LayersThatFit} of 28");
        var stream = WeightPlacements.All.First(p => p.Name == "stream").Place(request);
        Check(stream.Reason.Contains("18 of them kept in system memory", StringComparison.Ordinal), $"the stream placement names the layers past the limit: {stream.Reason}");

        // A plan's reason names the limit where it binds: its room at most the figure (a tie is the limit, since the
        // available memory is bounded by it), else the memory is free.
        long? cpuLimit = ComputeResources.CpuMemoryLimit;
        try
        {
            ComputeResources.CpuMemoryLimit = null;
            string unlimited = WeightPlacements.FreeWords(Device.Cpu, 64 * M);
            ComputeResources.CpuMemoryLimit = Device.Cpu.Backend.GetMemoryUsage().InUse + 64 * M;
            string tie = WeightPlacements.FreeWords(Device.Cpu, 64 * M), under = WeightPlacements.FreeWords(Device.Cpu, 64 * M - 1);
            Check(unlimited == "free" && tie == "left within the memory limit" && under == "free",
                $"the reason's words: no limit '{unlimited}', the limit's room equal to the figure '{tie}', above it '{under}'");
        }
        finally
        {
            ComputeResources.CpuMemoryLimit = cpuLimit;
        }
    }

    // A device whose every storage counts as offloaded: Stage hands back one token, Prefetch counts (the staging hooks
    // measured without a CUDA device's offloading).
    private sealed class StagingBackend : Backend, IOffloadingBackend, IMemoryOffload
    {
        public static readonly StagingBackend Instance = new();

        public long Stages, Prefetches;
        private readonly Token _token = new();

        public override BackendCapabilities Capabilities { get; } = Device.Cpu.Backend.Capabilities;

        public override string Kind => "staging";

        public override string Name => "staging test (every storage offloaded)";

        public override Storage Allocate(int length, bool zeroed) => new MinimalStorage(this, new float[length], length);

        public override void Return(Storage storage)
        {
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => new(0, 0, null);

        public override void ReleaseCachedMemory()
        {
        }

        public override void Upload(ReadOnlySpan<float> source, Storage destination) => source.CopyTo(((MinimalStorage)destination).Data);

        public override void Download(Storage source, Span<float> destination) => ((MinimalStorage)source).Data.AsSpan(0, destination.Length).CopyTo(destination);

        public override void DownloadRange(Storage source, int offset, Span<float> destination) =>
            ((MinimalStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);

        public override void Synchronize()
        {
        }

        IMemoryOffload IOffloadingBackend.MemoryOffload => this;

        public int OffloadedCount => 1;

        public bool IsOffloaded(Storage storage) => true;

        public void SetPriority(Storage storage, OffloadPriority priority)
        {
        }

        public bool MoveToHost(Storage storage, bool keep) => false;

        public bool MoveToDevice(Storage storage) => false;

        public int Rebalance(bool makeRoom = true) => 0;

        public void Prefetch(IReadOnlyList<Storage> storages) => Prefetches++;

        public IDisposable? Stage(IReadOnlyList<Storage> storages)
        {
            Stages++;
            return _token;
        }

        private sealed class Token : IDisposable
        {
            public void Dispose()
            {
            }
        }
    }

    private static void StagingAllocatesNothing(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(StagingAllocatesNothing)))
        {
            return;
        }

        var staging = StagingKind.Devices[0];
        var backend = StagingBackend.Instance;
        Check(staging.Backend == backend && staging.ToString() == "staging:0" && !staging.Found.Listed, "the staging kind's one device, by name only");
        using var first = new Linear(8, 8, device: staging, random: new Random(1));
        using var second = new Linear(8, 8, device: staging, random: new Random(2));
        using var input = Tensor.From(new float[8], [1, 8], staging);
        var hooks = TensorOffloading.Hooks!;
        void Pass()
        {
            hooks.EnterForward(first, input)?.Dispose();
            hooks.EnterForward(second, input)?.Dispose();
        }

        for (int i = 0; i < 3; i++)
        {
            Pass();                                                      // warm: storages found, order learned, scopes pooled
        }

        long stages = backend.Stages, prefetches = backend.Prefetches;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
        {
            Pass();
        }

        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Check(allocated == 0 && backend.Stages - stages == 200 && backend.Prefetches - prefetches == 200,
            $"100 passes of two layers: {allocated} bytes allocated, {backend.Stages - stages} stagings, {backend.Prefetches - prefetches} prefetches");
    }

    private static void InPlaceForFewRows(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(InPlaceForFewRows)))
        {
            return;
        }

        var staging = StagingKind.Devices[0];
        var backend = StagingBackend.Instance;
        IMemoryOffload offload = backend;
        int few = Math.Max(1, backend.Capabilities.FewRows);
        using var layer = new Linear(8, 8, device: staging, random: new Random(3));
        using var step = Tensor.From(new float[8], [1, 8], staging);
        using var longer = Tensor.From(new float[(few + 1) * 8], [few + 1, 8], staging);
        var hooks = TensorOffloading.Hooks!;
        try
        {
            Idrak.Offloading.ReadInPlace(offload, true);
            long stages = backend.Stages;
            var start = OffloadTraffic.Read();
            hooks.EnterForward(layer, step)?.Dispose();
            long stepStages = backend.Stages - stages, stepMapped = OffloadTraffic.Read().Since(start).MappedBytes;
            hooks.EnterForward(layer, longer)?.Dispose();
            long longerStages = backend.Stages - stages - stepStages;
            Idrak.Offloading.ReadInPlace(offload, step: false, longer: true);
            long before = backend.Stages;
            hooks.EnterForward(layer, step)?.Dispose();
            hooks.EnterForward(layer, longer)?.Dispose();
            long promptWay = backend.Stages - before;
            bool promptListed = Idrak.Offloading.LongerPassesReadInPlace(offload) && !Idrak.Offloading.ReadsInPlace(offload);
            Idrak.Offloading.ReadInPlace(offload, false);
            hooks.EnterForward(layer, step)?.Dispose();
            long againStages = backend.Stages - before - promptWay;
            Check(stepStages == 0 && stepMapped >= 8 * 8 * sizeof(float) && longerStages == 1 && promptWay == 1 && promptListed && againStages == 1
                  && !Idrak.Offloading.ReadsInPlace(offload) && !Idrak.Offloading.LongerPassesReadInPlace(offload),
                $"in place for a step: a step of 1 row {stepStages} stagings, {stepMapped} bytes read over the bus; a pass of {few + 1} rows {longerStages} stagings; in place for a longer pass: {promptWay} stagings over a step and a longer pass; staging chosen again: {againStages} stagings");
        }
        finally
        {
            Idrak.Offloading.ReadInPlace(offload, false);
        }
    }
}
