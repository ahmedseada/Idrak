// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Operations;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// Plan 37, R1: a mixture-of-experts model's experts placed apart (ExpertPlacements, MixtureOfExperts.Cache).
// - On the CPU, the tests run on a test device: plain arrays with a memory limit (ComputeResources.GpuMemoryLimit), its
//   operations through the host fallback, the routing operations as kernels of its own. The CPU is the host.
// - On a CUDA, Vulkan or HIP device (Vulkan's software driver here), the device itself under the same limit.
// The limit is set from what the device holds, never a size of a card.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] MoePlacementGroup =
    [
        ("moe placement: auto keeps every expert resident when the model fits the measured free memory and offloads when it does not, the device's experts sized by the free memory or IDRAK_MOE_DEVICE_EXPERTS_MB; IDRAK_MOE_COLD takes copy or cpu", MoePlacementPlans),
        ("moe placement: a layer whose experts are placed apart (caches of 1, 2 and every expert; cold experts copied in or computed by the CPU; routed on the device and on the host) gives the resident layer's results bit for bit (a CUDA or Vulkan device's cold rows computed by the CPU within 1e-5: the CPU's activation), keeps at most its capacity on the device, keeps the most picked, and routes on the device once every expert is resident", MoePlacementLayer),
        ("moe placement: under a device memory limit below every expert's bytes, the layer with its experts placed apart runs and holds less device memory (on CUDA the experts copied in placed in slots of their size class's slabs), the time per token measured cold and warm", MoePlacementLimit),
        ("moe placement: a checkpoint loaded with the experts offloaded (each layer's cache) or lazily (each expert read the first time the router picks it, those never picked never read) predicts the whole load's logits bit for bit", MoePlacementLoad),
        ("weight placement: the host's room holds what it is charged with (the device's planned bytes times Backend.DeviceCommitShare, the host's own copies of the weights it keeps): AutoWeights.FitHost takes experts off the device first, then layers, each only where it lowers the need, and gives none where nothing that moves does; a load with a forced share and a small host room trades experts and layers and says so, and one whose host copies alone pass the room refuses before reading a weight, with the numbers", PlacementHostRoom),
        ("weight placement: a build never passes the device: a layer the device cannot hold as it is built (a limit below the placement's count, every layer asked on the device) is made on the host with every layer after it, the reason said (DecoderBuildOptions.Fell), the device's bytes in use never past the limit, the logits the whole build's (bit for bit on the test device, the CPU's activations on CUDA and Vulkan)", PlacementBuildFalls),
        ("moe placement: the expert request counts a checkpoint's weights as held (each expert's matrices at their stored type, or at the type the weights are written as; the rest beside them so too), and a layer's bytes on the device beside the experts kept off it at that size (the float32 count it replaced left a layer nothing); without a checkpoint, float32", MoePlacementStoredBytes),
    ];

    internal static void PlacementHostRoom(Device device)
    {
        // The solver alone, in gigabytes: a layer's device bytes 1, every expert of a layer 1/4 of it.
        Check(AutoWeights.FitHost(10, 1, (d, _) => d, (_, _) => 0, 8, 0, layersMove: true, expertsMove: false) == (8, 0), "within the room: the plan as it is");
        Check(AutoWeights.FitHost(5, 1, (d, _) => d, (_, _) => 0, 8, 0, layersMove: true, expertsMove: false) == (5, 0), "past it: three layers kept on the host (read in place: no copy)");
        Check(AutoWeights.FitHost(8, 1, (d, e) => d * e, (_, _) => 0, 4, 4, layersMove: true, expertsMove: true) == (4, 2), "experts off the device first, then layers");
        Check(AutoWeights.FitHost(5, 1, (d, _) => d, (d, _) => 8 - d, 8, 0, layersMove: true, expertsMove: false) is null,
            "a layer that copies as much to the host as it frees there lowers nothing: no placement fits both");
        Check(AutoWeights.FitHost(5, 0, (d, _) => 100 * d, (_, _) => 0, 8, 0, layersMove: false, expertsMove: false) == (8, 0), "a share of 0: the device's bytes charge the host none");

        // A load: the mixture of experts file (q8_0, read in place on the host) on a device that reads it where it lives
        // (CUDA, Vulkan: the test device reads no q8_0, and its layers would all be the CPU's), every byte of the device's
        // memory charged to the host (a forced share), the host's room between the whole plan's charge and the least.
        if (device.Type == DeviceType.Cpu)
        {
            return;
        }

        var target = device;
        string cache = TempFolder();
        var (share, reserve, available, limit) = (ComputeResources.DeviceCommitShare, ComputeResources.HostMemoryReserve, CpuBackend.HostAvailableForTests, ComputeResources.GpuMemoryLimit);
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string floats = Path.Combine(cache, "tiny-moe.gguf"), typed = Path.Combine(cache, "tiny-moe-q8.gguf");
            WriteTinyMoe(floats, typed);
            string folder = GgufModel.Prepare(typed, cache, families);
            // The share measured (once a process: a small block of the device's memory, the process's commit around it).
            ComputeResources.DeviceCommitShare = null;
            double measured = target.Backend.DeviceCommitShare;
            Check(measured is >= 0 and <= 4 && target.Backend.DeviceCommitShare == measured, $"{target}'s commit share measured, kept: {measured:0.###}");
            Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"    {target}: {measured:0.###} of each byte of its memory charged to the host's commit"));
            ComputeResources.HostMemoryReserve = 0;
            ComputeResources.DeviceCommitShare = 1;
            ComputeResources.GpuMemoryLimit = null;
            long room;
            using (var all = PretrainedModel.Load(folder, new PretrainedOptions { Device = target, Families = families }))
            using (var store = GgufModel.OpenTensors(folder, families))
            {
                Check(all.Placement is { Split: false } && all.ExpertPlacement is { Offload: false }, $"with room: every layer and expert on the device ({all.Placement}; {all.ExpertPlacement})");

                // A room between what the whole plan charges the host (every layer and expert on the device) and the least any
                // placement does (the fixed weights and the working memory alone there): a trade fits, the whole plan does not.
                var spec = all.Spec;
                var request = AutoWeights.PlacementRequest(spec, Math.Min(AutoWeights.DefaultContext, spec.MaxPositions), target, null, null, AutoWeights.DefaultHeadroom, store);
                long full = request.FixedBytes + request.WorkingBytes + spec.Layers * (request.LayerBytes + request.LayerCacheBytes);
                room = request.FixedBytes + request.WorkingBytes + spec.Layers * (request.LayerBytes + request.LayerCacheBytes) / 2;
                Check(room < full, $"the test's room {room} below the whole plan's {full}");
            }

            target.Backend.ReleaseCachedMemory();
            CpuBackend.HostAvailableForTests = () => room;
            using (var traded = PretrainedModel.Load(folder, new PretrainedOptions { Device = target, Families = families }))
            {
                string said = $"{traded.Placement}; {traded.ExpertPlacement}";
                Check(traded.ExpertPlacement is { Offload: true } && said.Contains("so the device's memory charged to the host fits", StringComparison.Ordinal),
                    $"half the room: experts (then layers) kept on the host, said ({said})");
            }

            // The host's own copies alone past the room (a room of a few bytes): refused before any weight is read.
            CpuBackend.HostAvailableForTests = () => 16;
            string? refused = null;
            try
            {
                using var none = PretrainedModel.Load(folder, new PretrainedOptions { Device = target, Families = families });
            }
            catch (ResourceLimitExceededException e)
            {
                refused = e.Message;
            }

            Check(refused is not null && refused.Contains("cannot hold", StringComparison.Ordinal) && refused.Contains("IDRAK_DEVICE_COMMIT_SHARE", StringComparison.Ordinal),
                $"the host's copies past its room: refused ({refused ?? "loaded"})");
        }
        finally
        {
            (ComputeResources.DeviceCommitShare, ComputeResources.HostMemoryReserve, CpuBackend.HostAvailableForTests, ComputeResources.GpuMemoryLimit) = (share, reserve, available, limit);
            Directory.Delete(cache, recursive: true);
        }
    }

    internal static void PlacementBuildFalls(Device device)
    {
        var target = PlacementDevice(device);
        var spec = SmallSpec with { Layers = 6 };
        var weights = new RandomWeights(91);
        float[] Logits(Sequential model)
        {
            using var input = Tensor.From([2f, 9f, 14f], [1, 3], target);
            using var scope = new TensorScope();
            using (Autograd.NoGrad())
            {
                return model.Predict(input).ToArray();
            }
        }

        long? limit = ComputeResources.GpuMemoryLimit;
        try
        {
            // The whole build on the device, its bytes there measured.
            ComputeResources.GpuMemoryLimit = null;
            target.Backend.ReleaseCachedMemory();
            long before = target.Backend.GetMemoryUsage().InUse;
            float[] expected;
            long whole;
            using (var full = spec.Build(weights, new DecoderBuildOptions { Device = target }))
            {
                whole = target.Backend.GetMemoryUsage().InUse - before;
                expected = Logits(full);
            }

            // A limit that holds about half of it, every layer asked on the device: the build falls to the host part way.
            target.Backend.ReleaseCachedMemory();
            long held = target.Backend.GetMemoryUsage().InUse;
            ComputeResources.GpuMemoryLimit = held + whole / 2;
            (int Layers, string Why)? fell = null;
            using var built = spec.Build(weights, new DecoderBuildOptions { Device = target, DeviceLayers = spec.Layers, HostDevice = Device.Cpu, Fell = (l, w) => fell = (l, w) });
            long peak = target.Backend.GetMemoryUsage().InUse;
            long? builtLimit = ComputeResources.GpuMemoryLimit;
            ComputeResources.GpuMemoryLimit = null;                          // the run's activations need room the build's limit left none of
            var blocks = built.Descendants().OfType<DecoderBlock>().ToList();
            int onDevice = blocks.Count(b => b.Parameters().All(p => p.Device == target)), onHost = blocks.Count(b => b.Parameters().All(p => p.Device == Device.Cpu));
            Check(fell is { } f && f.Layers > 0 && f.Layers < spec.Layers && f.Why.Contains("did not fit", StringComparison.Ordinal) && onDevice == f.Layers && onHost == spec.Layers - f.Layers,
                $"fell to the host: {(fell is { } g ? $"{g.Layers} of {spec.Layers} layers kept on {target} ({g.Why})" : "never")}; {onDevice} on the device, {onHost} on the host");
            Check(peak <= builtLimit, $"the device's bytes in use within the limit: {peak} of {builtLimit}");
            if (device.Type == DeviceType.Cpu)
            {
                Check(PlacementBits(Logits(built)).SequenceEqual(PlacementBits(expected)), "the fallen build's logits the whole build's bit for bit");
            }
            else
            {
                AssertClose(expected, Logits(built), 1e-4f, "the fallen build's logits the whole build's (the host's layers computed by the CPU)");
            }
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
        }
    }

    // A store of names, shapes and types alone: the requests read no value.
    private sealed class ShapesStore((string Name, int[] Shape, IElementType Type)[] tensors) : Idrak.Abstraction.Formats.ITensorStore
    {
        public IEnumerable<string> Names => tensors.Select(t => t.Name);

        public bool Contains(string name) => tensors.Any(t => t.Name == name);

        public int[] ShapeOf(string name) => tensors.First(t => t.Name == name).Shape;

        public IElementType TypeOf(string name) => tensors.First(t => t.Name == name).Type;

        public float[] Read(string name) => throw new NotSupportedException("a store of shapes holds no values");

        public void Dispose()
        {
        }
    }

    internal static void MoePlacementStoredBytes(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                          // counted from the spec and the store: once is enough
        }

        // Two layers of four experts of [512, 256] gated projections, q4_k as a Q4_K_M file keeps them; the attention and
        // the tables q6_k; the norms and the router float32.
        var spec = SmallSpec with { Dim = 256, Heads = 4, HeadDim = 64, KvHeads = 2, Experts = 4, ExpertsPerToken = 2, ExpertFfDim = 512 };
        IElementType q4 = Idrak.Types.Q4_K.Type, q6 = Idrak.Types.Q6_K.Type, f32 = Idrak.Abstraction.Types.F32.Type, q2 = Idrak.Types.Q2_K.Type;
        var tensors = new List<(string, int[], IElementType)> { ("embed", [spec.Vocabulary, 256], q6), ("head", [spec.Vocabulary, 256], q6), ("norm", [256], f32) };
        for (int l = 0; l < spec.Layers; l++)
        {
            tensors.AddRange([($"{l}.q", [256, 256], q6), ($"{l}.k", [128, 256], q6), ($"{l}.v", [128, 256], q6), ($"{l}.o", [256, 256], q6),
                ($"{l}.router", [4, 256], f32), ($"{l}.attention_norm", [256], f32), ($"{l}.ffn_norm", [256], f32)]);
            for (int e = 0; e < spec.Experts; e++)
            {
                tensors.AddRange([($"{l}.{e}.gate", [512, 256], q4), ($"{l}.{e}.up", [512, 256], q4), ($"{l}.{e}.down", [256, 512], q4)]);
            }
        }

        var store = new ShapesStore([.. tensors]);
        long Bytes((string Name, int[] Shape, IElementType Type) t) => t.Shape.Length < 2 ? t.Shape.Aggregate(1L, (a, d) => a * d) * sizeof(float) : t.Type.ByteCount(t.Shape.Aggregate(1L, (a, d) => a * d));
        long expert = 3 * q4.ByteCount(512L * 256), total = tensors.Sum(Bytes);
        var held = AutoWeights.ExpertRequest(spec, 64, Device.Cpu, null, null, false, stored: store);
        var floats = AutoWeights.ExpertRequest(spec, 64, Device.Cpu, null, null, false);
        var written = AutoWeights.ExpertRequest(spec, 64, Device.Cpu, null, null, false, stored: store, writes: q2);
        Check(held.ExpertBytes == expert && written.ExpertBytes == 3 * q2.ByteCount(512L * 256) && floats.ExpertBytes == 3L * 512 * 256 * sizeof(float),
            $"an expert's bytes as held: {held.ExpertBytes} (q4_k {expert}), written as q2_k {written.ExpertBytes}, without a checkpoint float32 {floats.ExpertBytes}");
        long rest = total - 2L * spec.Experts * expert, other = rest + AutoWeights.WorkingBytes(spec, 64, rest, AutoWeights.DefaultHeadroom);
        Check(held.OtherBytes == other, $"the rest beside the experts as held, its working memory's headroom of those bytes: {held.OtherBytes} (expected {other})");

        // One expert of each layer's four on the device: a layer's bytes there are its own less the three kept off it, as held.
        var layers = AutoWeights.PlacementRequest(spec, 64, Device.Cpu, null, null, stored: store);
        long beside = AutoWeights.LayerBytesBeside(layers.LayerBytes, held, 1, spec.Layers);
        Check(beside == layers.LayerBytes - 3 * expert && beside > 0 && AutoWeights.LayerBytesBeside(layers.LayerBytes, floats, 1, spec.Layers) == 0,
            $"a layer beside its experts kept off: {beside} of {layers.LayerBytes} (the float32 count left {AutoWeights.LayerBytesBeside(layers.LayerBytes, floats, 1, spec.Layers)})");
    }

    // A device with a memory limit (ComputeResources.GpuMemoryLimit), every operation through the host fallback and the
    // routing operations as kernels of its own (so a mixture's experts go through ExpertGatedPair and ExpertMatMul).
    internal sealed class PlacementBackend : Backend, IMemoryReport
    {
        public static readonly PlacementBackend Instance = new();

        private readonly MemoryAccountant _memory = new(() => ComputeResources.GpuMemoryLimit, "moe-placement-test:0");

        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities;

        public override string Kind => "moe-placement-test";

        public override string Name => "expert placement test (memory with a limit, routing kernels of its own)";

        long? IMemoryReport.ReportAvailableMemory() => GetMemoryUsage().Limit is { } limit ? Math.Max(0, limit - GetMemoryUsage().InUse) : CpuBackend.Instance.AvailableMemory();

        long? IMemoryReport.ReportFreeMemory() => null;

        public override Storage Allocate(int length, bool zeroed)
        {
            _memory.MustReleaseCacheFor(length * 4L);                     // throws over the limit
            _memory.Allocated(length * 4L);
            return new MinimalStorage(this, new float[length], length);
        }

        public override void Return(Storage storage)
        {
            _memory.Returned(storage.Length * 4L);
            _memory.Freed(storage.Length * 4L);
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => _memory.Usage;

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

        public override void RouteTopKKernel(Storage probabilities, Storage weights, Storage offsets, Storage tokenOfRow, Storage slotRow, int tokens, int experts, int k,
            bool normalize) => base.RouteTopKKernel(probabilities, weights, offsets, tokenOfRow, slotRow, tokens, experts, k, normalize);

        public override void ExpertGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage? GateBias, Storage Up, Storage? UpBias)> experts,
            Storage hidden, int rows, int k, int n, int activation) => base.ExpertGatedPairKernel(x, offsets, experts, hidden, rows, k, n, activation);

        public override void ExpertMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Bias)> experts, Storage y, int rows, int k, int n) =>
            base.ExpertMatMulKernel(x, offsets, experts, y, rows, k, n);
    }

    // The device the placement tests run on: a CUDA or Vulkan device itself, or the test device beside the CPU (a kind of its own, made here:
    // one device whose backend is PlacementBackend).
    private static Device PlacementDevice(Device device) => device.Type != DeviceType.Cpu ? device : PlacementKind.Instance.Devices[0];

    private sealed class PlacementKind : IDeviceKind
    {
        public static readonly PlacementKind Instance = new();

        private Device[]? _devices;

        public string Name => "moe-placement-test";

        public string Display => "MoE placement test";

        public string Summary => "a test device beside the CPU: memory with a limit, routing kernels of its own";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => _devices ??= [new Device(this, new Found())];

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "The expert placement tests run on a device with memory of its own, beside the CPU.";

        private sealed class Found : IFoundDevice
        {
            public int Ordinal => 0;

            public string Name => PlacementBackend.Instance.Name;

            public DeviceType Type => DeviceType.Other;

            public Guid? Uuid => null;

            public long? MemoryBytes => null;

            public string? Driver => null;

            public bool Listed => false;

            public string? Note => null;

            public bool IsOpen => true;

            public Backend Open() => PlacementBackend.Instance;

            public Backend? OpenSeparate(SeparateBackendOptions options) => null;
        }
    }

    internal static void MoePlacementPlans(Device device)
    {
        _ = device;
        // 2 layers of 8 experts of 1 MB beside 10 MB of the rest: 26 MB in all.
        const long Mb = 1L << 20;
        ExpertPlacementRequest Request(long? free, long? cache = null, bool cpu = false) => new(Device.Cpu, 2, 8, 2, Mb, 10 * Mb, free, cache, cpu);
        var fits = new ExpertPlacements.AutoPlacement().Place(Request(26 * Mb));
        var tight = new ExpertPlacements.AutoPlacement().Place(Request(15 * Mb));
        var limited = new ExpertPlacements.AutoPlacement().Place(Request(26 * Mb, cache: 4 * Mb, cpu: true));
        var none = new ExpertPlacements.OffloadPlacement().Place(Request(5 * Mb));
        Check(fits is { Offload: false, DeviceExperts: 8 }, $"auto, the model fits: {fits}");
        Check(tight is { Offload: true, DeviceExperts: 2, ColdOnCpu: false }, $"auto, 5 MB for 16 MB of experts: 2 of each layer's 8 on the device ({tight})");
        Check(limited is { Offload: true, DeviceExperts: 2, ColdOnCpu: true }, $"a limit of 4 MB: 2 a layer, cold ones on the CPU ({limited})");
        Check(none is { Offload: true, DeviceExperts: 1 }, $"no room: still one a layer ({none})");
        Check(new ExpertPlacements.ResidentPlacement().Place(Request(1 * Mb)) is { Offload: false, DeviceExperts: 8 }, "resident keeps every expert on the device");

        // Each placement states its own name, no two alike; a person's text is matched against them where it comes in (the
        // command line's --moe-experts, the load reading IDRAK_MOE_EXPERTS), the list walked there ("weight placement" checks
        // the command line's).
        Check(ExpertPlacements.All.Select(p => p.Name).SequenceEqual([ExpertPlacements.Resident, ExpertPlacements.Offload, ExpertPlacements.Auto])
              && ExpertPlacements.All.Select(p => p.Name).Distinct(StringComparer.OrdinalIgnoreCase).Count() == ExpertPlacements.All.Count
              && ExpertPlacements.All[1] is ExpertPlacements.OffloadPlacement && ExpertPlacements.All[2] is ExpertPlacements.AutoPlacement,
            "the placements state their own names");
        Check(ExpertPlacements.ParseCacheMegabytes("64", "x") == 64 * Mb && ExpertPlacements.ParseCacheMegabytes(" ", "x") is null
              && !ExpertPlacements.ParseCold(null, "x") && !ExpertPlacements.ParseCold("copy", "x") && ExpertPlacements.ParseCold("CPU", "x"), "the settings' values");
        foreach (var (bad, parse) in new (string, Action)[] { ("-3", () => ExpertPlacements.ParseCacheMegabytes("-3", "IDRAK_MOE_DEVICE_EXPERTS_MB")), ("gpu", () => ExpertPlacements.ParseCold("gpu", "IDRAK_MOE_COLD")) })
        {
            try
            {
                parse();
                Check(false, $"'{bad}' should be refused");
            }
            catch (ArgumentException ex)
            {
                Check(ex.Message.Contains(bad, StringComparison.Ordinal), ex.Message);
            }
        }
    }

    // A layer of `experts` experts, made from `seed` on `device` (its biases drawn too where it has them).
    private static MixtureOfExperts PlacementLayer(Device device, int dim, int hidden, int experts, int k, FeedForwardActivation activation, bool bias, int seed)
    {
        var moe = new MixtureOfExperts(dim, hidden, experts, k, normalizeTopK: true, sharedHidden: 0, activation, bias, device, new Random(seed));
        if (bias)
        {
            var random = new Random(seed + 1);
            foreach (var layer in moe.Experts.SelectMany(e => new[] { e.Gate!, e.Up, e.Down }))
            {
                layer.Bias!.CopyFrom([.. Enumerable.Range(0, layer.OutFeatures).Select(_ => random.NextSingle() - 0.5f)]);
            }
        }

        return moe;
    }

    // The layer's output for `input` [1, tokens, dim] (inference), routed on the device or not.
    private static float[] PlacementRun(MixtureOfExperts moe, Tensor input, bool onDevice)
    {
        bool before = MixtureOfExperts.RoutesOnDevice;
        MixtureOfExperts.RoutesOnDevice = onDevice;
        try
        {
            using var scope = new TensorScope();
            using (Autograd.NoGrad())
            {
                return moe.Forward(input).ToArray();
            }
        }
        finally
        {
            MixtureOfExperts.RoutesOnDevice = before;
        }
    }

    private static int[] PlacementBits(float[] values) => [.. values.Select(BitConverter.SingleToInt32Bits)];

    internal static void MoePlacementLayer(Device device)
    {
        var target = PlacementDevice(device);
        var backend = target.Backend;
        using var held = new HeldChoices(target);                         // the placements against the resident layer: the same lanes
        const int Dim = 24, Hidden = 40, Experts = 9, K = 2, Tokens = 30;
        var random = new Random(61);
        using var input = Tensor.From([.. Enumerable.Range(0, Tokens * Dim).Select(_ => random.NextSingle() * 2 - 1)], [1, Tokens, Dim], target);
        foreach (var (activation, bias) in new[] { (FeedForwardActivation.Silu, false), (FeedForwardActivation.Gelu, true) })
        {
            using var resident = PlacementLayer(target, Dim, Hidden, Experts, K, activation, bias, 62);
            held.WarmUp(() => PlacementRun(resident, input, onDevice: true));
            var expected = PlacementRun(resident, input, onDevice: true);
            foreach (int capacity in (int[])[1, 2, Experts])
            {
                foreach (bool cold in (bool[])[false, true])
                {
                    foreach (bool onDevice in (bool[])[true, false])
                    {
                        string what = $"{target}, {activation}{(bias ? " with biases" : "")}, a cache of {capacity}, cold experts {(cold ? "on the CPU" : "copied in")}, {(onDevice ? "device" : "host")} routing";
                        using var moe = PlacementLayer(target, Dim, Hidden, Experts, K, activation, bias, 62);
                        var cache = moe.OffloadExperts(target, capacity, cold);
                        Check(cache.Resident == 0 && cache.Capacity == capacity && moe.Experts.All(e => e.WeightsDevice == Device.Cpu), $"{what}: every expert moved to the host");
                        var first = PlacementRun(moe, input, onDevice);                // cold: experts copied in
                        var second = PlacementRun(moe, input, onDevice);               // warm
                        // Bit for bit wherever the experts compute on the device (copied in), and on the test device (whose
                        // operations are the CPU's); a CUDA or Vulkan device's cold rows computed by the CPU take the CPU's activation, within
                        // the device-against-CPU tolerance.
                        bool exact = !cold || cache.CpuRows == 0 || device.Type == DeviceType.Cpu;
                        float worst = first.Zip(expected, (a, b) => MathF.Abs(a - b) / MathF.Max(1f, MathF.Abs(b))).Concat(second.Zip(expected, (a, b) => MathF.Abs(a - b) / MathF.Max(1f, MathF.Abs(b)))).Max();
                        Check(exact ? PlacementBits(first).SequenceEqual(PlacementBits(expected)) && PlacementBits(second).SequenceEqual(PlacementBits(expected)) : worst <= 1e-5f,
                            $"{what}: the resident layer's values {(exact ? "bit for bit" : "within 1e-5")} (largest difference {worst})");
                        Check(cache.Resident <= capacity && moe.Experts.Count(e => e.WeightsDevice == target) == cache.Resident,
                            $"{what}: {cache.Resident} experts on the device, at most {capacity} ({cache})");
                        Check(cold ? cache.CpuRows > 0 || cache.Resident == capacity : cache.Misses > 0 && cache.CpuRows == 0, $"{what}: {cache}");

                        // The most picked stay: every resident expert is picked at least as often as every cold one.
                        int[] residentOnes = [.. Enumerable.Range(0, Experts).Where(cache.IsResident)];
                        int[] coldOnes = [.. Enumerable.Range(0, Experts).Where(e => !cache.IsResident(e) && cache.Uses(e) > 0)];
                        if (capacity < Experts && !cold && residentOnes.Length > 0 && coldOnes.Length > 0)
                        {
                            Check(residentOnes.Min(cache.Uses) >= coldOnes.Max(cache.Uses) || residentOnes.Length == capacity,
                                $"{what}: the resident experts are the most picked ({string.Join(", ", Enumerable.Range(0, Experts).Select(e => $"{e}:{cache.Uses(e)}{(cache.IsResident(e) ? "*" : "")}"))})");
                        }

                        if (capacity == Experts && !cold)
                        {
                            // Every expert picked once is resident: the layer routes on the device again, and a step can be recorded.
                            Check(cache.HoldsAll == (cache.Resident == Experts), $"{what}: {cache}");
                            if (cache.HoldsAll && onDevice)
                            {
                                using var trace = Kernels.Trace(backend);
                                var third = PlacementRun(moe, input, onDevice: true);
                                Check(trace.Calls(Ops.RouteTopK) == 1 && !moe.RoundTrips(backend) && PlacementBits(third).SequenceEqual(PlacementBits(expected)),
                                    $"{what}: every expert resident, routed on the device ({trace.Calls(Ops.RouteTopK)} RouteTopK, round trips {moe.RoundTrips(backend)})");
                            }
                        }
                        else
                        {
                            Check(moe.RoundTrips(backend) == !cache.HoldsAll,
                                $"{what}: the step reads its routing back (not recorded) exactly while not every expert is resident ({cache}; round trips {moe.RoundTrips(backend)})");
                        }
                    }
                }
            }
        }
    }

    internal static void MoePlacementLimit(Device device)
    {
        var target = PlacementDevice(device);
        var backend = target.Backend;
        const int Dim = 48, Hidden = 96, Experts = 16, K = 2, Tokens = 6, Capacity = 3;
        var random = new Random(71);
        float[] values = [.. Enumerable.Range(0, Tokens * Dim).Select(_ => random.NextSingle() * 2 - 1)];
        long? limitBefore = ComputeResources.GpuMemoryLimit;
        try
        {
            ComputeResources.GpuMemoryLimit = null;
            float[] expected;
            long residentBytes;
            using (var resident = PlacementLayer(target, Dim, Hidden, Experts, K, FeedForwardActivation.Silu, false, 72))
            using (var input = Tensor.From(values, [1, Tokens, Dim], target))
            {
                expected = PlacementRun(resident, input, onDevice: true);
                residentBytes = resident.Parameters().Concat(resident.Buffers()).Where(t => t.Device == target).Sum(t => (long)t.Storage.Length * sizeof(float));
            }

            backend.ReleaseCachedMemory();
            using var moe = PlacementLayer(target, Dim, Hidden, Experts, K, FeedForwardActivation.Silu, false, 72);
            moe.OffloadExperts(target, Capacity);
            backend.ReleaseCachedMemory();
            long expertBytes = ExpertCache.Bytes(moe.Experts[0]);
            // Room for the cache, a step's activations and the input: less than the experts not in it.
            long room = Capacity * expertBytes + 64L * Tokens * (Dim + Hidden) * K * sizeof(float);
            Check(room < (Experts - Capacity) * expertBytes, $"the test's room ({room} bytes) must be below the cold experts' ({(Experts - Capacity) * expertBytes})");
            ComputeResources.GpuMemoryLimit = backend.GetMemoryUsage().Reserved + room;
            Check(Experts * expertBytes > room, $"every expert ({Experts * expertBytes} bytes) exceeds the room the limit leaves ({room} bytes): a resident layer would not fit");

            using var input2 = Tensor.From(values, [1, Tokens, Dim], target);
            long slottedBefore = backend is Idrak.Gpu.Cuda.CudaBackend before ? before.SlabbedBlocks : 0;
            long start = Stopwatch.GetTimestamp();
            var first = PlacementRun(moe, input2, onDevice: true);
            double coldMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            start = Stopwatch.GetTimestamp();
            var second = PlacementRun(moe, input2, onDevice: true);
            double warmMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            var cache = moe.Cache!;
            long deviceBytes = moe.Parameters().Concat(moe.Buffers()).Where(t => t.Device == target).Sum(t => (long)t.Storage.Length * sizeof(float));
            Check(PlacementBits(first).SequenceEqual(PlacementBits(expected)) && PlacementBits(second).SequenceEqual(PlacementBits(expected)),
                "under the limit, the resident layer's values bit for bit");
            Check(cache.Resident <= Capacity && moe.Experts.Where(e => e.WeightsDevice == target).Sum(ExpertCache.Bytes) < residentBytes,
                $"the device holds {cache.Resident} experts ({moe.Experts.Where(e => e.WeightsDevice == target).Sum(ExpertCache.Bytes)} bytes), the resident layer {residentBytes}");
            if (backend is Idrak.Gpu.Cuda.CudaBackend cuda && cuda.ChunkSize > 0)
            {
                // The experts the cache copies in live on the device until evicted, each the size of the others: placed in
                // slots of their size class's slabs (the driver's rounding paid once a slab); an evicted expert's blocks are
                // the next one's (the pool's, by size), so the slots are the resident experts' at least.
                Check(cuda.SlabbedBlocks - slottedBefore >= cache.Resident && cuda.SlabCount > 0,
                    $"{cuda.SlabbedBlocks - slottedBefore} slots taken in {cuda.SlabCount} slabs for {cache.Resident} resident experts ({cache.Misses} copied in)");
            }
            Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"    {target}: {Experts} experts of {expertBytes} bytes, {Capacity} on the device under a limit of {ComputeResources.GpuMemoryLimit} bytes; resident layer {residentBytes} bytes, placed apart {deviceBytes} bytes; {Tokens} tokens: cold {coldMs:0.##} ms ({coldMs / Tokens:0.###} ms a token), warm {warmMs:0.##} ms ({warmMs / Tokens:0.###} ms a token); {cache}"));
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limitBefore;
        }
    }

    internal static void MoePlacementLoad(Device device)
    {
        var target = PlacementDevice(device);
        using var held = new HeldChoices(target);                         // the placed loads against the whole load: the same lanes
        var spec = SmallSpec with { Experts = 12, ExpertsPerToken = 2 };
        int[] ids = [2, 9, 14];
        string folder = TempFolder();
        try
        {
            var mixtral = Idrak.Text.Plugins.Mistral.MistralArchitectures.Mixtral();
            spec = mixtral.Spec(ExpertConfig("MixtralForCausalLM", spec), []);
            WriteExpertCheckpoint(folder, "MixtralForCausalLM", mixtral, spec, new RandomWeights(81));
            float[] Predict(PretrainedOptions options, out PretrainedModel model)
            {
                model = PretrainedModel.Load(folder, options with { Device = target, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
                using var input = Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], target);
                using var scope = new TensorScope();
                using (Autograd.NoGrad())
                {
                    return model.Network.Predict(input).ToArray();
                }
            }

            held.WarmUp(() =>
            {
                Predict(new PretrainedOptions(), out var warm);
                warm.Dispose();
            });
            var whole = Predict(new PretrainedOptions(), out var wholeModel);
            wholeModel.Dispose();
            long expertBytes = (long)spec.Dim * spec.ExpertHidden * 3 * sizeof(float);
            var offloaded = Predict(new PretrainedOptions { ExpertPlacement = new ExpertPlacements.OffloadPlacement(), DeviceExpertBytes = 2 * expertBytes * spec.Layers }, out var offloadedModel);
            using (offloadedModel)
            {
                var caches = offloadedModel.Network.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache).ToList();
                Check(offloadedModel.ExpertPlacement is { Offload: true, DeviceExperts: 2 } && caches.Count == spec.Layers && caches.All(c => c is { Capacity: 2 } && c.Resident <= 2),
                    $"offload: {offloadedModel.ExpertPlacement}; caches {string.Join("; ", caches)}");
                Check(PlacementBits(offloaded).SequenceEqual(PlacementBits(whole)), "offload: the whole load's logits bit for bit");
            }

            var lazy = Predict(new PretrainedOptions { LazyLayers = true }, out var lazyModel);
            using (lazyModel)
            {
                var caches = lazyModel.Network.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache).ToList();
                Check(caches.Count == spec.Layers && caches.All(c => c is { Lazy: true } && c.Built <= ids.Length * spec.ExpertsPerToken + 1 && c.Built < spec.Experts),
                    $"lazy: each layer read only the experts picked ({string.Join("; ", caches)})");
                Check(PlacementBits(lazy).SequenceEqual(PlacementBits(whole)), "lazy: the whole load's logits bit for bit");
            }
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }
}
