// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Reflection;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Operations;
using Idrak.Gpu;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;
using Idrak.Gpu.Vulkan;

// The device contract as interfaces. What every device provides (IDeviceBackend), each optional capability
// an interface read once when the backend starts, a device's own kernels found without names, storages in host memory,
// peer copies, providers registered by name, the offloading hooks and the plug-in kernels' launchers.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DeviceContractGroup =
    [
        ("device contracts: the capability interfaces a backend implements are read once when it starts (the CPU's own attention, recurrent kernels and memory report; no graphs, profiler, FP8, fused products, matrix units, offloading or peer copies), and its own kernels are the operations it overrides as reflection over its methods names them, or a capability's", DeviceCapabilitiesRead),
        ("device contracts: a host fallback takes a storage in host memory (IHostStorage) from its values in place, with no copy from its device; a copy to another backend goes straight there only where the device's IPeerCopyBackend reaches it, else through host memory", HostStorageAndPeerCopies),
        ("device contracts: every device kind is registered by its name with a summary; a kind without ISeparableDeviceProvider carves no separate backend; the library's offloading hooks are registered (ITensorOffloadingHooks)", ProvidersAndOffloadingHooks),
        ("device contracts: the default device is chosen again when the registered providers change (a GPU provider registered after the default was read, as a host loading Idrak.Gpu from a plug-in's folder does, becomes the default; taken away, the default before it comes back), and one read costs nothing more", DefaultFollowsProviders),
        ("device contracts: a kind's device is the one of the provider registered at the time: a provider that takes another's place under its name gives its own device and backend, and the one registered again finds the device it made before", DevicesFollowTheirProvider),
        ("device contracts: a plug-in's kernel runs on a backend that launches its type (IKernelLauncher, IVulkanKernelDispatcher), not on others; a Vulkan kernel in the common launch shape refuses shared memory and a storage at an offset", DeviceKernelsLaunch),
        ("device contracts: a device claims no operation it has no kernel for: the operations its capabilities name (strided inputs, value, sum and index types, weights kept as stored, attention up to a head size) are among its own kernels, and attention over rows and packed sequences, with its gradient, runs without the host where it says so; HIP's say what its kernels take whatever the CPU's say, its attention none where a block may not have the local memory", DeviceClaimsHaveKernels),
    ];

    // The operations `capabilities` says this backend's kernels run that it has no kernel of its own for: each would go
    // through the host while the layers choose their path as if it did not.
    private static List<string> ClaimsWithoutKernel(Backend backend, BackendCapabilities capabilities)
    {
        bool stores = capabilities.StoresAnyFormat || capabilities.StoresDecodedFormats || capabilities.StoredFormats.Count > 0;
        IEnumerable<(string Claim, Operation Operation)> claims =
        [
            .. capabilities.StridedInputs.Select(o => (nameof(capabilities.StridedInputs), o)),
            .. capabilities.ValueTypes.Keys.Select(o => (nameof(capabilities.ValueTypes), o)),
            .. capabilities.SumTypes.Keys.Select(o => (nameof(capabilities.SumTypes), o)),
            .. capabilities.IndexTypes.Keys.Select(o => (nameof(capabilities.IndexTypes), o)),
            .. (stores ? (Operation[])[Ops.StoredMatMul, Ops.ExpandStored] : []).Select(o => ("weights as stored", o)),
            .. (capabilities.DecodeAttentionHeadDim > 0 ? (Operation[])[Ops.AttentionDecode] : []).Select(o => (nameof(capabilities.DecodeAttentionHeadDim), o)),
            .. (capabilities.TiledAttentionHeadDim > 0 ? (Operation[])[Ops.AttentionTiled] : []).Select(o => (nameof(capabilities.TiledAttentionHeadDim), o)),
            .. (capabilities.SpanAttentionHeadDim > 0 ? (Operation[])[Ops.AttentionSpans] : []).Select(o => (nameof(capabilities.SpanAttentionHeadDim), o)),
        ];
        return [.. claims.Where(c => !c.Operation.IsPlugin && !backend.OwnKernels.Contains(c.Operation)).Select(c => $"{c.Claim}: {c.Operation.Name}").Order(StringComparer.Ordinal)];
    }

    // Attention over rows of different lengths and over packed sequences, forward and backward, for a head size the device
    // says it runs: none of it through the host.
    private static void SupportedAttentionStaysOnDevice(Device device)
    {
        const int Heads = 2, Steps = 4, Dim = 32;
        var backend = device.Backend;
        var random = new Random(17);
        var owned = new List<Storage>();
        Storage On(params float[] values)
        {
            var s = backend.Allocate(values.Length, zeroed: false);
            owned.Add(s);
            backend.Upload(values, s);
            return s;
        }

        try
        {
            Storage Rows() => On(RowsRandom(random, Heads * Steps * Dim, 1f));
            Storage q = Rows(), keys = Rows(), values = Rows(), y = Rows(), logSumExp = On(new float[Heads * Steps]), dOutput = Rows(), dq = Rows(), dkeys = Rows(), dvalues = Rows();
            Storage starts = On(0f, 0f, 2f, 2f), ends = On(2f, 2f, 4f, 4f), last = On(Steps - 1f), rowStart = On(1f);
            long before = Kernels.HostCalls(backend);
            if (backend.SupportsAttentionRows(Dim))
            {
                Check(backend.AttentionRows(q, keys, values, last, y, rowStart, Heads, Heads, 1, 1, Steps, Dim, 0.2f), $"{device} supports attention over rows, and runs none");
                Check(Kernels.HostCalls(backend) == before, $"{device} supports attention over rows of different lengths, and runs it on the host");
            }

            if (backend.SupportsSegmentedAttention(Dim))
            {
                Check(backend.AttentionSegmented(q, keys, values, y, logSumExp, starts, ends, Heads, Heads, Steps, Steps, Dim, 0.2f), $"{device} supports packed sequences, and runs none");
                Check(Kernels.HostCalls(backend) == before, $"{device} supports attention over packed sequences, and runs it on the host");
                Check(backend.AttentionSegmentedBackward(q, keys, values, y, logSumExp, dOutput, dq, dkeys, dvalues, starts, ends, Heads, Heads, Steps, Steps, Dim, 0.2f),
                    $"{device} supports packed sequences, and runs no gradient");
                Check(Kernels.HostCalls(backend) == before, $"{device} supports attention over packed sequences, and runs its gradient on the host");
            }
        }
        finally
        {
            foreach (var s in owned)
            {
                s.Release();
            }
        }
    }

    internal static void DeviceClaimsHaveKernels(Device device)
    {
        var claimed = ClaimsWithoutKernel(device.Backend, device.Backend.Capabilities);
        Check(claimed.Count == 0, $"{device} claims operations it has no kernel for: {string.Join(", ", claimed)}");
        SupportedAttentionStaysOnDevice(device);
        if (!FirstRun(nameof(DeviceClaimsHaveKernels)))
        {
            return;
        }

        // HIP's, with no device: its type tells its own kernels, and its capabilities follow from the limits alone.
        var hip = (HipBackend)RuntimeHelpers.GetUninitializedObject(typeof(HipBackend));
        GC.SuppressFinalize(hip);
        foreach (int shared in (int[])[65536, 32768, GcnKernels.AttentionLdsBytes, 1024])
        {
            foreach (bool writes in (bool[])[true, false])
            {
                var capabilities = HipBackend.CapabilitiesOf(HipLimits(64, 1024, shared), writes);
                claimed = ClaimsWithoutKernel(hip, capabilities);
                Check(claimed.Count == 0, $"HIP ({shared} bytes a block) claims operations it has no kernel for: {string.Join(", ", claimed)}");
                Check(capabilities.StridedInputs.Count == 0 && !capabilities.StoresAnyFormat && capabilities.StoresDecodedFormats == writes, "no strided input, and weights as stored only where kernels are written");
                bool decodes = GcnKernels.AttentionLdsBytes <= shared, trains = GcnKernels.AttentionBackwardLdsBytes <= shared;
                Check(capabilities.DecodeAttentionHeadDim > 0 == decodes && capabilities.DecodeAttentionHeadDim <= GcnKernels.AttentionMaxDim
                      && capabilities.TiledAttentionHeadDim > 0 == (decodes && trains) && capabilities.TiledAttentionHeadDim <= GcnKernels.AttentionMaxDim
                      && capabilities.SpanAttentionHeadDim == (decodes && trains ? GcnKernels.AttentionMaxDim : 0),
                    $"{shared} bytes a block, {HipBackend.DecodedHeadDim(HipLimits(64, 1024, shared))} and {HipBackend.TrainedHeadDim(HipLimits(64, 1024, shared))}: heads up to {capabilities.DecodeAttentionHeadDim} from a cache, {capabilities.TiledAttentionHeadDim} in a prompt, {capabilities.SpanAttentionHeadDim} over ranges");
            }
        }

        Check(((Operation[])[Ops.StoredMatMul, Ops.ExpandStored, Ops.StoredMatMulTransposed, Ops.StoredGather, Ops.ExpertStoredMatMul, Ops.KeyValueWriteStored, Ops.KeyValueExpandStored,
            Ops.AttentionStored]).All(hip.OwnKernels.Contains), "HIP has a kernel for every operation over values kept as stored");

        // What a device takes as stored follows from its capabilities unless it answers for a type itself: any type that widens,
        // one that describes its blocks, or one named, where an app's type under a built-in's name is not the one its kernels read.
        var none = CpuBackend.Instance.Capabilities with { StoresAnyFormat = false, StoresDecodedFormats = false, StoredFormats = System.Collections.Frozen.FrozenSet<string>.Empty };
        ElementType int8 = ElementType.Int8, plain = new() { Name = "test-plain", Summary = "a conversion alone", BlockSize = 2, BlockBits = 16, ToFloat32 = (_, values) => values.Clear() };
        var renamed = new ElementType { Name = int8.Name, Summary = "an app's own", BlockBits = 8, Decoder = BlockProgram.Create(1, 1, (b, _) => b.Byte(0).ToFloat()) };
        foreach (var (capabilities, takes) in ((BackendCapabilities, (bool Int8, bool Plain, bool Renamed))[])
                 [(none, (false, false, false)), (none with { StoresAnyFormat = true }, (true, true, true)), (none with { StoresDecodedFormats = true }, (true, false, true)),
                  (none with { StoredFormats = System.Collections.Frozen.FrozenSet.ToFrozenSet([int8.Name]) }, (true, false, false))])
        {
            var typed = new TypedBackend(capabilities);
            var given = (typed.SupportsStoredType(int8), typed.SupportsStoredType(plain), typed.SupportsStoredType(renamed));
            Check(given == takes, $"any {capabilities.StoresAnyFormat}, decoded {capabilities.StoresDecodedFormats}, named {capabilities.StoredFormats.Count}: takes {given}, not {takes}");
            Check(!new TypedBackend(capabilities, _ => false).SupportsStoredType(int8) && !WeightStorage.Multiplies(new TypedBackend(capabilities, _ => false), int8), "a type the device itself refuses is taken");
        }

        // What the check is for: the CPU's capabilities taken over whole, as HIP's were, name what only the CPU has.
        claimed = ClaimsWithoutKernel(hip, Device.Cpu.Backend.Capabilities);
        Check(claimed.SequenceEqual(["StridedInputs: AttentionTiledStrided", "StridedInputs: AttentionTiledStridedBackward", "StridedInputs: BatchedMatMulStrided"]),
            $"the CPU's capabilities on HIP: {string.Join(", ", claimed)}");
    }

    internal static void DeviceCapabilitiesRead(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DeviceCapabilitiesRead)))
        {
            return;
        }

        var cpu = Device.Cpu.Backend;
        Check(cpu is IDeviceBackend and ISegmentedAttentionBackend and IRowAttentionBackend and IRecurrentKernels and IMemoryReport
              && cpu is not (IGraphCaptureBackend or IKernelProfiler or IFloat8Backend or IFusedPackedKernels or IMatrixUnitBackend or IOffloadingBackend
                  or IPeerCopyBackend or ILongLivedAllocations), "the CPU's capabilities");
        Check(!cpu.SupportsGraphs && !cpu.FusedKernels && !cpu.MatrixUnits && !cpu.MatrixUnitAttention(64) && cpu.Offload is null && cpu.LongLivedAllocations() is null
              && cpu.FreeMemory() is null && cpu.AvailableMemory() > 0 && cpu.SupportsSegmentedAttention(64) && cpu.SupportsAttentionRows(64)
              && cpu.TensorCoresUnavailable() is not null, "what follows from them");

        var minimal = MinimalBackend.Instance;
        Check(minimal.OwnKernels.Count == 0 && !minimal.OwnKernels.Contains(Ops.Softmax) && minimal is IMemoryReport && minimal.AvailableMemory() > 0
              && minimal.SupportsSegmentedAttention(64) == cpu.SupportsSegmentedAttention(64), "a device with memory and copies only owns no kernel and asks the CPU");

        // The own kernels as the reflection over overrides named them before (an override declared below Backend), and a
        // capability's operations where the device implements the interface that declares them.
        var own = cpu.OwnKernels;
        var capabilities = cpu.GetType().GetInterfaces().Where(i => i.Namespace == typeof(Backend).Namespace).ToList();
        var differ = new List<string>();
        foreach (var operation in Ops.All)
        {
            var parameters = operation.KernelType.GetMethod("Invoke")!.GetParameters().Skip(1).Select(p => p.ParameterType).ToArray();
            string method = typeof(Backend).GetMethod(operation.Name + "Kernel", BindingFlags.Public | BindingFlags.Instance, parameters) is not null
                ? operation.Name
                : operation.Name.TrimEnd('0', '1', '2', '3', '4', '5', '6', '7', '8', '9');                     // an overload's number (MaxPoolBackward2)
            var kernel = typeof(Backend).GetMethod(method + "Kernel", BindingFlags.Public | BindingFlags.Instance, parameters)!;
            bool expected = kernel.IsVirtual
                ? cpu.GetType().GetMethod(kernel.Name, BindingFlags.Public | BindingFlags.Instance, parameters)!.DeclaringType != typeof(Backend)
                : capabilities.Any(i => i.GetMethod(method) is not null);
            if (expected != own.Contains(operation))
            {
                differ.Add($"{operation} (expected {expected})");
            }
        }

        Check(differ.Count == 0 && own.Count == own.Count(op => own.Contains(op)) && own.Contains(Ops.Softmax) && own.Contains(Ops.LstmCell) && !own.Contains(Ops.GemmStrided),
            $"the CPU's own kernels: {string.Join(", ", differ)}");
        Check(ReferenceEquals(cpu.OwnKernels, own) && ReferenceEquals(CpuBackend.CreateSeparate(new SeparateBackendOptions("separate", null)).OwnKernels, own),
            "built once per device type");
    }

    internal static void HostStorageAndPeerCopies(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HostStorageAndPeerCopies)))
        {
            return;
        }

        var first = new HostArrayBackend(peers: true);
        var second = new HostArrayBackend(peers: true);
        var y = first.Allocate(4, zeroed: true);
        try
        {
            first.Fill(y, 4, 2f);                                          // the host fallback: no kernel of its own
            Check(((IHostStorage)y).HostMemory.ToArray().All(v => v == 2f) && first.Downloads == 0 && first.Uploads == 0 && Kernels.HostCalls(first) == 1,
                $"in place: {first.Downloads} downloads, {first.Uploads} uploads, {Kernels.HostCalls(first)} host calls");

            var there = second.Allocate(4, zeroed: true);
            var minimal = MinimalBackend.Instance.Allocate(4, zeroed: true);
            try
            {
                first.CopyTo(y, there, 4);
                Check(first.PeerCopies == 1 && first.CopiesDirectlyTo(second) && first.CopiesDirectlyTo(first) && ((IHostStorage)there).HostMemory[3] == 2f,
                    "to a backend it reaches: its own copy");
                first.CopyTo(y, minimal, 4);
                var values = new float[4];
                MinimalBackend.Instance.Download(minimal, values);
                Check(first.PeerCopies == 1 && !first.CopiesDirectlyTo(MinimalBackend.Instance) && values.All(v => v == 2f), "elsewhere: through host memory");
            }
            finally
            {
                there.Release();
                minimal.Release();
            }
        }
        finally
        {
            y.Release();
        }
    }

    internal static void ProvidersAndOffloadingHooks(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(ProvidersAndOffloadingHooks)))
        {
            return;
        }

        var providers = DeviceProviders.All;
        Check(providers.All(p => ReferenceEquals(DeviceProviders.Find(p.Name), p) && !string.IsNullOrWhiteSpace(p.Summary))
              && DeviceProviders.Find("cuda") is ISeparableDeviceProvider && DeviceProviders.Find("vulkan") is ISeparableDeviceProvider
              && DeviceProviders.Find(DeferredTensors.Kind) is { } deferred && deferred is not ISeparableDeviceProvider,
            $"the providers: {string.Join(", ", providers.Select(p => p.Name))}");

        bool refused = false;
        try
        {
            Device.Get(DeferredTensors.Kind, 0).CreateSeparateBackend(new SeparateBackendOptions("separate", null));
        }
        catch (NotSupportedException)
        {
            refused = true;
        }

        Check(refused, "a kind that cannot carve says so");
        Check(TensorOffloading.Hooks is { } hooks && hooks.GetType().Assembly == typeof(Idrak.Layers.Linear).Assembly, "Idrak's offloading hooks");
    }

    internal static void DefaultFollowsProviders(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DefaultFollowsProviders)))
        {
            return;
        }

        var before = Device.Default;
        Check(ReferenceEquals(Device.Default, before), "read twice with nothing registered between, the same device");
        var late = new LateGpuProvider();
        DeviceProviders.Register(late);
        try
        {
            Check(Device.Default.ToString() == "late-gpu:0", $"a provider ranked above every other, registered after the default was read, is the default now (got {Device.Default})");
        }
        finally
        {
            DeviceProviders.Unregister(late.Name);
        }

        Check(Device.Default == before, $"taken away, the default is {before} again (got {Device.Default})");
        Check(late.Started == 0, "choosing the default starts no backend");
    }

    internal static void DevicesFollowTheirProvider(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DevicesFollowTheirProvider)))
        {
            return;
        }

        LateGpuProvider first = new(), second = new();
        DeviceProviders.Register(first);
        try
        {
            var taken = Device.Get(first.Name);
            Check(ReferenceEquals(Device.Get(first.Name), taken), "asked twice, the same device");
            DeviceProviders.Register(second);
            var replaced = Device.Get(second.Name);
            Check(!ReferenceEquals(replaced, taken), "the name's device is still the replaced provider's");
            Check(Throws<NotSupportedException>(() => _ = replaced.Backend) && (first.Started, second.Started) == (0, 1),
                $"the device starts the backend of the provider registered now (started: {first.Started} of the first, {second.Started} of the second)");
            DeviceProviders.Register(first);
            Check(ReferenceEquals(Device.Get(first.Name), taken), "a provider registered again finds the device it made before");
        }
        finally
        {
            DeviceProviders.Unregister(first.Name);
        }
    }

    // A listed device ranked above any GPU, never started (the default is only chosen, not used, by the test).
    private sealed class LateGpuProvider : IDeviceProvider
    {
        public int Started { get; private set; }

        public string Name => "late-gpu";

        public string Summary => "a test GPU registered after the default device was read";

        public DeviceType Type => DeviceType.Other;

        public int Count => 1;

        public Backend Create(int ordinal)
        {
            Started++;
            throw new NotSupportedException("the test's late GPU is never started");
        }

        public bool IsStarted(int ordinal) => false;

        public int? DefaultRank(int ordinal) => int.MaxValue;
    }

    internal static void DeviceKernelsLaunch(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DeviceKernelsLaunch)))
        {
            return;
        }

        const string Ptx = ".version 7.0\n.target sm_50\n.address_size 64\n.visible .entry contract_kernel(.param .u64 .ptr .global .align 4 a, .param .u32 n)\n{\n    ret;\n}\n";
        var cpu = Device.Cpu.Backend;
        var storage = cpu.Allocate(8, zeroed: true);
        try
        {
            IDeviceKernel[] kernels =
            [
                new CudaKernel(Ptx, "contract_kernel"),
                new VulkanKernel([0x07230203, 0, 0, 0, 0], bindings: 1, pushConstantBytes: 4, "contract_kernel"),
                new GcnKernel(".kernel contract_kernel\n.arg a, 8, global\n.arg n, 4, value\n  s_endpgm\n", "contract_kernel"),
            ];
            foreach (var kernel in kernels)
            {
                string? message = Refusal(() => kernel.Launch(cpu, 1, 1, 1, 64, 1, 1, [storage, 8]));
                Check(message is not null && message.Contains("runs on a", StringComparison.Ordinal) && message.Contains(cpu.Kind, StringComparison.Ordinal),
                    $"{kernel.GetType().Name} on the CPU: {message ?? "launched"}");
            }

            var vulkan = kernels[1];
            string? shared = Refusal(() => vulkan.Launch(cpu, 1, 1, 1, 64, 1, 1, [storage, 8], sharedBytes: 16));
            string? offset = Refusal(() => vulkan.Launch(cpu, 1, 1, 1, 64, 1, 1, [KernelArgument.Pointer(storage, 4), 8]));
            Check(shared is not null && shared.Contains("shared memory", StringComparison.Ordinal) && offset is not null && offset.Contains("bound at its start", StringComparison.Ordinal),
                $"the common shape on Vulkan: {shared}; {offset}");
        }
        finally
        {
            storage.Release();
        }

        static string? Refusal(Action launch)
        {
            try
            {
                launch();
                return null;
            }
            catch (ArgumentException e)
            {
                return e.Message;
            }
        }
    }

    // A device whose storages are host arrays (IHostStorage) and that copies straight to its own kind (IPeerCopyBackend),
    // counting the copies to and from it.
    internal sealed class HostArrayBackend(bool peers) : Backend, IPeerCopyBackend
    {
        private readonly MemoryAccountant _memory = new(() => null, "host-array");

        public int Downloads, Uploads, PeerCopies;

        public override BackendCapabilities Capabilities => CpuBackend.Instance.Capabilities;

        public override string Kind => "host-array";

        public override string Name => "host arrays (tests)";

        public override Storage Allocate(int length, bool zeroed) => new HostArrayStorage(this, new float[length]);

        public override void Return(Storage storage)
        {
        }

        protected override void Detach(Storage storage) => ((HostArrayStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((HostArrayStorage)storage).Data = ((HostArrayStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => _memory.Usage;

        public override void ReleaseCachedMemory()
        {
        }

        public override void Upload(ReadOnlySpan<float> source, Storage destination)
        {
            Uploads++;
            source.CopyTo(((HostArrayStorage)destination).Data);
        }

        public override void Download(Storage source, Span<float> destination) => DownloadRange(source, 0, destination);

        public override void DownloadRange(Storage source, int offset, Span<float> destination)
        {
            Downloads++;
            ((HostArrayStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);
        }

        public override void Synchronize()
        {
        }

        bool IPeerCopyBackend.CopiesDirectlyTo(Backend destination) => peers && destination is HostArrayBackend;

        void IPeerCopyBackend.CopyTo(Storage source, Storage destination, int count)
        {
            PeerCopies++;
            ((HostArrayStorage)source).Data.AsSpan(0, count).CopyTo(((HostArrayStorage)destination).Data);
        }

        private sealed class HostArrayStorage(Backend backend, float[] data) : Storage(backend, data.Length), IHostStorage
        {
            public float[] Data = data;

            public Span<float> HostMemory => Data.AsSpan(0, Length);
        }
    }
}
