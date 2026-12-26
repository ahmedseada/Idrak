// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Reflection;
using Idrak.Abstraction.Operations;
using Idrak.Gpu;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;
using Idrak.Gpu.Vulkan;

// Plan 33, C1: the device contract as interfaces. What every device provides (IDeviceBackend), each optional capability
// an interface read once when the backend starts, a device's own kernels found without names, storages in host memory,
// peer copies, the offloading hooks and the plug-in kernels' launchers.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DeviceContractGroup =
    [
        ("device contracts: the capability interfaces a backend implements are read once when it starts (the CPU's own attention, recurrent kernels and memory report; no graphs, profiler, offloading, peer copies or device clock), and its own kernels are the operations it overrides as reflection over its methods names them, or a capability's", DeviceCapabilitiesRead),
        ("device contracts: no member of a capability interface a backend implements shares a name with a member of Backend (Backend's members are public, so one a backend left out would be bound to Backend's of the same signature, which forwards to the capability: a call that never returns); each device answers whether it holds a float16 key/value cache, and why not (an odd head size, a cache larger than one storage), as its own kernels take it", CapabilityNamesApart),
        ("device contracts: a host fallback takes a storage in host memory (IHostStorage) from its values in place, with no copy from its device; a copy to another backend goes straight there only where the device's IPeerCopyBackend reaches it, else through host memory", HostStorageAndPeerCopies),
        ("device contracts: the library's offloading hooks are Idrak's (ITensorOffloadingHooks)", ProvidersAndOffloadingHooks),
        ("device contracts: a plug-in's kernel runs on a backend that launches its type (IKernelLauncher, IVulkanKernelDispatcher), not on others; a Vulkan kernel in the common launch shape refuses shared memory and a storage at an offset", DeviceKernelsLaunch),
        ("device contracts: what a device measured is kept on the device itself (its bus once; each measured link's profile once a device; each type's in-place reading once, none where it keeps no weights in system memory), no table keyed by the device", MeasurementsOnTheDevice),
        ("device proof: a device proves itself as it opens (seeded cases against the CPU's results: copies, gathers, permutes and int32 indices bit for bit, the rest within tolerance; a stored type's words, type and bytes through an upload, a device copy and a move to the CPU; the float32 product and each type it reads), each difference refused; the full proof runs every case and type handed in on odd shapes, timed on both sides, and is recorded as it ran", DeviceProvesItself),
        ("device proof: the kernels that round x for a stored product as they write it (a norm's, a gated activation's) give the product's own rounding of their outputs bit for bit, and the host's, for every type a device rounds x for so (its proof's XRounding case alone)", DeviceRoundsXAsItWrites),
        ("device proof: the precision gate's shares (ComputeResources.PrecisionShare, Int8PrecisionShare) set the lanes a device offers and the bound its proof holds them to: Q4_K and Q8_0 read at the default offer lanes that take x as one int8 digit and the proof's StoredReference passes them; read under an eighth set they take no fewer than two and agree; the default's one-digit lanes fail under an eighth set", DeviceProofHoldsTheShare),
        ("device proof: an operation whose results differ from the CPU's is refused (its host path from then on, the refusal reported), a basic copy that differs refuses the whole device, and IDRAK_DEVICE_PROOF reads open, full, off and throw", DeviceProofRefuses),
        ("device proof: the default device is the listed device (or the CPU) whose saved proof runs a model step's work fastest, its decoding and prompt products timed each its own way and read against their shapes; a tie within 3 % re-timed head to head, the outcome recorded and read while the tied records stand (none recorded, slower, refused, half a step, the proof off or no records kept: the CPU); the test runner pins the default to the device of its pass", DefaultFromRecords),
        ("device proof: the default's pick opens and proves a listed device with no model step recorded (a fresh cache or tuning folder), picks it where its step is faster and says what proving it took, and reads the record the next time; the CPU picked while a device is listed (slower, the proof off, no records kept, a device that does not open) is said as a device notice, never silently", DefaultProvesUnrecorded),
        ("device proof: a device's proof records of builds run in turn are kept side by side, each build reading its own and the pick the one used last; past ComputeResources.TuningBuildsKept the least recently used is left out; a file of the older format is read and written again", ProofRecordsKeptPerBuild),
        ("device proof: the default's pick waits for a device's proof at most ComputeResources.DefaultPickWait times the best's proof: a slow one is left out, said, and recorded as not finished, the next pick skipping it without waiting; its proof goes on, and once it has ended the pick scores it", DefaultPickWaitsBounded),
    ];

    // What a device measured is kept on the device itself (Device.Measured): the bus once, each measured link's profile once.
    internal static void MeasurementsOnTheDevice(Device device)
    {
        CpuOnly(device);
        var minimal = MinimalKind.Devices[0];
        double bus = Idrak.Models.Abstractions.WeightPlacements.MeasureBus(minimal, 1 << 20);
        Check(minimal.Measured.BusBytesPerSecond == bus && Idrak.Models.Abstractions.WeightPlacements.MeasureBus(minimal, 1 << 20) == bus && bus > 0,
            $"the bus measured once and kept on the device: {bus:E3} B/s");
        int calls = 0;
        var fresh = new DeviceMeasurements();
        Check(fresh.Bus(() => ++calls) == 1 && fresh.Bus(() => ++calls) == 1 && calls == 1, "a measurement runs once");
        var link = Idrak.Cluster.BuiltInLinks.All().OfType<Idrak.Cluster.Abstractions.IDeviceMeasuredLink>().First(l => l.Name == "shared-memory");
        var profile = link.On(minimal);
        Check(ReferenceEquals(link.On(minimal), profile) && profile.BandwidthBytesPerSecond > 0, $"a measured link's profile once a device: {profile.Name} {profile.BandwidthBytesPerSecond:E3} B/s");
        var other = new Idrak.Abstraction.Cluster.LinkProfile("other", 1, TimeSpan.Zero);
        Check(ReferenceEquals(fresh.Link(other, () => other), other) && ReferenceEquals(fresh.Link(other, () => throw new InvalidOperationException("measured twice")), other),
            "each link's own profile, kept by the device's measurements");
        var bf16 = Idrak.Abstraction.Types.BF16.Type.Description;
        var f16 = Idrak.Abstraction.Types.F16.Type.Description;
        int readings = 0;
        Check(fresh.InPlaceRead(bf16, () => { readings++; return 5e9; }) == 5e9 && fresh.InPlaceRead(bf16, () => throw new InvalidOperationException("measured twice")) == 5e9
              && fresh.InPlaceRead(f16, () => { readings++; return null; }) is null && fresh.InPlaceRead(f16, () => throw new InvalidOperationException("measured twice")) is null && readings == 2,
            "a type's in-place reading measured once a device and type, a type it cannot read there (null) kept too");
        Check(fresh.ReadAt(bf16, 256, inPlace: true, () => { readings++; return 2e9; }) == 2e9 && fresh.ReadAt(bf16, 256, inPlace: false, () => { readings++; return 4e9; }) == 4e9
              && fresh.ReadAt(bf16, 256, inPlace: true, () => throw new InvalidOperationException("measured twice")) == 2e9 && fresh.InPlaceRead(bf16, () => throw new InvalidOperationException("measured twice")) == 5e9
              && readings == 4,
            "a prompt's pass's readings kept apart by rows and place (in place, in device memory), beside a decoding step's");
        Check(Idrak.Models.Abstractions.WeightPlacements.MeasureInPlace(minimal, Idrak.Abstraction.Types.F32.Type, 1 << 20) is null
              && Idrak.Models.Abstractions.WeightPlacements.MeasureInPlace(Device.Cpu, Idrak.Abstraction.Types.F32.Type, 1 << 20) is null,
            "no in-place reading where the device keeps no weights in system memory (no offload), nor on the CPU");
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
              && cpu is not (IGraphCaptureBackend or IKernelProfiler or IOffloadingBackend or IPeerCopyBackend or ILongLivedAllocations or IDeviceTiming)
              && cpu.DeviceTiming is null, "the CPU's capabilities (no device clock: it is timed from the host)");
        Check(!cpu.SupportsGraphs && cpu.Offload is null && cpu.LongLivedAllocations() is null
              && cpu.FreeMemory() is null && cpu.AvailableMemory() > 0 && cpu.SupportsSegmentedAttention(64) && cpu.SupportsAttentionRows(64), "what follows from them");

        var minimal = MinimalBackend.Instance;
        // Its operations take the host fallback (the CPU's kernels); a capability is a device's own interface, so it has
        // none (no packed-sequence attention, which the CPU has).
        Check(minimal.OwnKernels.Count == 0 && !minimal.OwnKernels.Contains(Ops.Softmax) && minimal is IMemoryReport && minimal.AvailableMemory() > 0
              && !minimal.SupportsSegmentedAttention(64) && cpu.SupportsSegmentedAttention(64), "a device with memory and copies only owns no kernel and asks the CPU");

        // The own kernels as the reflection over overrides named them before (an override declared below Backend), and a
        // capability's operations where the device implements the interface that declares them (its Try member of the
        // operation's name: a capability's members are named apart from Backend's, CapabilityNamesApart).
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
                : capabilities.Any(i => i.GetMethod("Try" + method) is not null);
            if (expected != own.Contains(operation))
            {
                differ.Add($"{operation} (expected {expected})");
            }
        }

        Check(differ.Count == 0 && own.Count == own.Count(op => own.Contains(op)) && own.Contains(Ops.Softmax) && own.Contains(Ops.LstmCell),
            $"the CPU's own kernels: {string.Join(", ", differ)}");
        // Built once per backend (nothing is kept by type: d56b87ba), the same for another backend of the type.
        using var separate = CpuBackend.CreateSeparate(new SeparateBackendOptions("separate", null));
        Check(ReferenceEquals(cpu.OwnKernels, own) && ReferenceEquals(separate.OwnKernels, separate.OwnKernels) && separate.OwnKernels.SetEquals(own),
            "built once per backend, another backend of the type owning the same operations");
    }

    // A capability's member named as one of Backend's: where a backend leaves the member out (or the interface's default
    // would answer), C# makes Backend's public member of the same signature the implementation, and Backend's member
    // forwards to the capability, so the call never returns (CUDA's float16 cache refusal did so, every quantized model on
    // CUDA ending in a stack overflow). Every interface a backend of these assemblies implements, beyond Backend's own, is
    // held to names of its own; then the device of the pass answers the float16 cache's questions.
    internal static void CapabilityNamesApart(Device device)
    {
        if (FirstRun(nameof(CapabilityNamesApart)))
        {
            const BindingFlags Every = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static;
            static Type[] TypesOf(Assembly assembly)
            {
                try
                {
                    return assembly.GetTypes();
                }
                catch (ReflectionTypeLoadException e)
                {
                    return [.. e.Types.OfType<Type>()];
                }
            }

            Assembly?[] assemblies = [typeof(Backend).Assembly, typeof(CudaBackend).Assembly, typeof(Tests).Assembly, Assembly.GetEntryAssembly()];
            var backends = assemblies.OfType<Assembly>().Distinct().SelectMany(TypesOf).Where(t => t.IsSubclassOf(typeof(Backend))).ToList();
            var backendOwn = typeof(Backend).GetInterfaces();
            var capabilities = backends.SelectMany(t => t.GetInterfaces()).Select(i => i.IsGenericType ? i.GetGenericTypeDefinition() : i)
                .Where(i => !backendOwn.Contains(i)).Distinct().ToList();
            string[] names = [.. typeof(Backend).GetMethods(Every).Where(m => !m.IsPrivate).Select(m => m.Name).Distinct()];
            var shared = capabilities.SelectMany(i => i.GetMethods(Every).Where(m => names.Contains(m.Name)).Select(m => $"{i.Name}.{m.Name}")).Distinct().ToList();
            Check(backends.Any(t => t == typeof(CudaBackend)) && backends.Any(t => t == typeof(VulkanBackend)) && backends.Any(t => t == typeof(HipBackend))
                  && backends.Any(t => t == typeof(CpuBackend)) && capabilities.Contains(typeof(IHalfKeyValueBackend)) && capabilities.Contains(typeof(IRecurrentKernels))
                  && capabilities.Contains(typeof(IPeerCopyBackend)) && capabilities.Contains(typeof(IOffloadingBackend)),
                $"the backends ({string.Join(", ", backends.Select(t => t.Name))}) and the capabilities they implement ({string.Join(", ", capabilities.Select(i => i.Name))})");
            Check(shared.Count == 0, $"members of a capability named as Backend's: {string.Join(", ", shared)}");
            Console.WriteLine($"    {capabilities.Count} capabilities of {backends.Count} backends, no member named as Backend's");
        }

        // The device of the pass answers (a call that returns), alike from both questions, and refuses an odd head size and
        // a cache tensor past one storage (int.MaxValue four-byte words) wherever it would hold the head size.
        var backend = device.Backend;
        bool holds = backend.SupportsHalfKeyValues(64);
        string? small = backend.HalfKeyValueRefusal(64, 64), odd = backend.HalfKeyValueRefusal(63, 64), large = backend.HalfKeyValueRefusal(64, int.MaxValue + 1L);
        Check(holds == (small is null) && odd is not null && large is not null,
            $"{backend.Name}: holds a float16 cache of head size 64 {holds}, refusal [{small}]; head size 63 [{odd}]; {int.MaxValue + 1L:N0} words [{large}]");
        Console.WriteLine($"    {backend.Name}: float16 cache of head size 64 {(holds ? "held" : $"refused ({small})")}; head size 63: {odd}; {int.MaxValue + 1L:N0} words: {large}");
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

        Check(TensorOffloading.Hooks is { } hooks && hooks.GetType().Assembly == typeof(Idrak.Layers.Linear).Assembly, "Idrak's offloading hooks");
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

        bool IPeerCopyBackend.ReachesDirectly(Backend destination) => peers && destination is HostArrayBackend;

        void IPeerCopyBackend.CopyToPeer(Storage source, Storage destination, int count)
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
