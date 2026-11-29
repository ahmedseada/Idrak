// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// Plan 37, W0 and W1: what crosses the bus per token (OffloadTraffic), and the plans of a decoder split between the device
// and the CPU (WeightPlacements).
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] OffloadTelemetryGroup =
    [
        ("offload telemetry: the counts add up, a snapshot's difference is what crossed since, the line and the JSON give per-token figures", OffloadTrafficCounts),
        ("offload telemetry: staging a layer's offloaded weights allocates nothing once warm (its storages found once, the forward's scope pooled), the weights staged on every pass and the next layer prefetched", StagingAllocatesNothing),
    ];

    private static readonly (string Name, Action<Device> Run)[] WeightPlacementGroup =
    [
        ("weight placement: device, split, stream and auto plan from the request (the layers the free memory holds beside the fixed weights, the working memory and each layer's cache; the user's count; stream refused where the device cannot and the model does not fit; auto keeps a model that fits on the device); device layers parse", PlacementPlans),
        ("weight placement: layers follow the free memory at step boundaries (more on the device when it frees, fewer under pressure, a user's count kept)", LayersFollowMemory),
    ];

    private static void OffloadTrafficCounts(Device device)
    {
        _ = device;
        var before = OffloadTraffic.Read();
        OffloadTraffic.CountStaged(100);
        OffloadTraffic.CountPrefetched(50);
        OffloadTraffic.CountMapped(25);
        OffloadTraffic.CountLayer("", staged: true, mapped: false);
        OffloadTraffic.CountLayer("Linear up", staged: false, mapped: true);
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
            var options = new Dictionary<string, List<string>> { ["--config"] = [config], ["--moe-experts"] = [experts] };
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

    // A device whose every storage counts as offloaded: Stage hands back one token, Prefetch counts (the staging hooks
    // measured without a GPU's offloading).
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

        IMemoryOffload IOffloadingBackend.Offload => this;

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
}
