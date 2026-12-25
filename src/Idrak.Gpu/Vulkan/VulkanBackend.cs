// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A device driven through Vulkan compute (Intel and AMD cards, and any other Vulkan 1.1 device). One compute queue; one
/// buffer and memory allocation per storage, pooled by exact size; kernels are SPIR-V dispatched in order
/// (<see cref="Dispatch"/>, VulkanBackend.Dispatch.cs).
///
/// Memory: storages live in one of the memories the device reports a storage could use (<see cref="StorageCandidates(VkPhysicalDeviceMemoryProperties, uint, uint)"/>):
/// device-local memory reached through a host-visible staging buffer, device-local memory the host maps (when about all
/// of it is mappable), or, on devices sharing the system's memory, host-visible system memory, host-cached or
/// write-combined, mapped. Which one is measured on the device when the backend starts and cached per device, driver and
/// power source (VulkanBackend.StorageMemory.cs); mapped storages are mapped once, so uploads and downloads are plain
/// copies (reads go through a host-cached staging buffer when that memory is not host-cached). IDRAK_VULKAN_STAGING=1
/// copies through staging everywhere; IDRAK_VULKAN_STORAGE names a memory.
///
/// Devices are numbered (vulkan:0, vulkan:1, …) by what they report, not the loader's order (<see cref="DeviceOrder"/>).
/// An integrated device whose system memory is larger than its own carve-out (<see cref="SystemMemoryCandidates(IReadOnlyList{StorageCandidate}, VkPhysicalDeviceMemoryProperties)"/>)
/// is listed a second time after all of them, as "NAME, system memory": the same device with its storages in the system
/// memory it reaches, for models the carve-out cannot hold (the first keeps the measured choice and its faster reads).
/// IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE=0 lists only the first.
/// </summary>
internal sealed unsafe partial class VulkanBackend : Backend
{
    // The process's Vulkan instance and the usable devices, found once.
    private static readonly Lazy<(PhysicalDevice[] Devices, string Reason)> Probe = new(ProbeDevices);
    private static readonly Lazy<Lazy<VulkanBackend>[]> Instances = new(CreateInstances);
    private static IntPtr s_instance;

    private readonly PhysicalDevice _physical;
    private readonly IntPtr _device;
    private readonly IntPtr _queue;
    private readonly MemoryAccountant _memory;

    // Memory types: where storages live, and (without mapped storages, or for reads of uncached mapped storages) the
    // staging buffer's.
    private uint _storageType;
    private bool _storageCoherent;
    private readonly int _stagingType;
    private readonly bool _stagingCoherent;

    // IDRAK_VULKAN_PAGE_BYTES or a test's page size (null: from the storage heap).
    private readonly long? _pageSetting;

    // Cached blocks by size class (SizeClasses: a request rounded up to its class, a block reused only within it, as the
    // CUDA pool does); their memory stays carved from its page until ReleaseCachedMemory.
    private readonly Stack<VulkanBlock>?[] _pool = new Stack<VulkanBlock>?[SizeClasses.Count];

    // The staging buffer, created on first use; copies larger than it go in chunks.
    private VulkanBlock? _staging;

    // The long-lived storages' batched staging copies (UploadThroughStaging): the buffer's two halves taken in turn, the
    // offset filled in the current one, which half, the batch that last read each, and whether any copy has not been waited
    // for.
    private long _stagingFilled;
    private int _stagingHalf;
    private readonly ulong[] _stagingHalfUse = new ulong[2];
    private bool _stagingPending;

    // Whether dispatches push their descriptors (decided once the queue runs: VulkanBackend.Tuning.cs).
    private bool _usePush;

    // Whether this is the device's own backend (Device.Backend), which lives for the process; every other one (a separate or
    // a test's) is its caller's to dispose.
    private readonly bool _processWide;

    // The device's ordinal (vulkan:N): what each type's plan keeps of the device is kept by it (VulkanTypePlan).
    private readonly int _ordinal;

    /// <summary>The device's ordinal among the probe's (vulkan:N), a separate backend's too.</summary>
    internal int Ordinal => _ordinal;

    protected override bool LivesForProcess => _processWide;

    private VulkanBackend(PhysicalDevice physical, int ordinal, bool preferMapped, bool? pushDescriptors = null, int? maxAllocations = null,
        long? stagingBytes = null, long? pageBytes = null, SeparateBackendOptions? separate = null, bool processWide = false, string? pipelineCacheFile = null)
    {
        _processWide = processWide;
        _pipelineCacheForTests = pipelineCacheFile;
        _physical = physical;
        var p = physical.Properties;
        MaxAllocations = MemoryAllocationCap(p.MaxMemoryAllocationCount, maxAllocations);
        Name = $"{physical.DeviceName}{(physical.SystemMemory ? ", system memory" : "")} (Vulkan {VersionOf(p.ApiVersion).Major}.{VersionOf(p.ApiVersion).Minor}, {physical.Driver})";
        long? cap = separate?.MemoryLimit;
        if (separate is not null)
        {
            Name = $"{separate.Name}: {Name}";
        }

        _memory = new MemoryAccountant(() => cap ?? ComputeResources.GpuMemoryLimit, Name);
        MaxStorageBytes = StorageRange(p.MaxStorageBufferRange, StorageRangeOverride);

        // One compute queue.
        float priority = 1f;
        var queueInfo = new VkDeviceQueueCreateInfo
        {
            SType = StructureDeviceQueueCreateInfo,
            QueueFamilyIndex = physical.QueueFamily,
            QueueCount = 1,
            QueuePriorities = &priority,
        };

        // The optional features: every one the device reports, as IDRAK_VULKAN_HIDE lowers them (and the tests' own
        // switches), enabled when the device is created (VulkanBackend.Features.cs, VulkanBackend.Hide.cs).
        _ordinal = ordinal;
        var testHidden = (MatrixUnitsOverride == false ? VulkanFeatureSet.Cooperative : 0)
                         | (SubgroupSizeControlOverride == false ? VulkanFeatures.SizeControl : 0)
                         | (DeviceLimits.SubgroupsOverride == false ? VulkanFeatures.Subgroups : 0)
                         | (DeviceLimits.InfNanOverride == false ? VulkanFeatures.InfNan : 0);
        _features = physical.Features.Lower(VulkanHide.Process, testHidden);

        // Push descriptors are enabled wherever the device has them: a dispatch may then write its storages into the
        // command buffer instead of allocating and updating a descriptor set (recording a dispatch on the host: 9.3 → 0.7
        // µs, measured with lavapipe). Whether dispatches do is measured once the queue runs (VulkanBackend.Tuning.cs);
        // a test's backend may decide instead; IDRAK_VULKAN_HIDE=push turns them off.
        bool push = _features.Has(VulkanFeatures.Push);

        // Subgroup size control only where the device reports it (VulkanBackend.SubgroupSize.cs).
        _sizeControl = _features.Has(VulkanFeatures.SizeControl)
            ? new SubgroupSizeSupport(true, _features.ApiVersion < MakeVersion(1, 3), _features.FullSubgroups)
            : default;

        // KHR bfloat16 cooperative matrices only where the device reports them (VulkanBackend.Matrix.cs).
        _matrix = ProbeMatrixUnits(physical, _features);

        // The memory budget only where the device reports it (VulkanBackend.MemoryBudget.cs): no features to ask for.
        _memoryBudget = UsesMemoryBudget(physical.Handle);
        bool stats = PipelineStatsRequested() && (physical.Features.Listed & VulkanExtensions.PipelineExecutable) != 0;   // VulkanBackend.PipelineStats.cs
        _device = _features.CreateDevice(physical.Handle, &queueInfo, _memoryBudget, _sizeControl.FullSubgroups, stats);
        UsePipelineStats(stats);
        vkGetDeviceQueue(_device, physical.QueueFamily, 0, out _queue);
        if (push)
        {
            fixed (byte* name = "vkCmdPushDescriptorSetKHR\0"u8)
            {
                _pushDescriptorSet = (delegate* unmanaged<IntPtr, uint, ulong, uint, uint, VkWriteDescriptorSet*, void>)vkGetDeviceProcAddr(_device, name);
            }
        }

        // Every storage buffer has the same memory requirements' type bits, so one probe buffer tells them.
        uint typeBits = StorageTypeBits();
        var memory = physical.Memory;

        // Staging memory (copies to device memory, reads of mapped memory the host does not cache): host-visible;
        // host-cached first (the host reads it fast), then coherent, then outside the device. Created on first use.
        _stagingType = BestType(memory, typeBits, MemoryHostVisible, static f =>
            ((f & MemoryHostCached) != 0 ? 4 : 0) + ((f & MemoryHostCoherent) != 0 ? 2 : 0) + ((f & MemoryDeviceLocal) == 0 ? 1 : 0));
        if (_stagingType < 0)
        {
            throw new VulkanException($"{Name} has no host-visible memory for copies.");
        }

        ulong maxAllocation = physical.Facts.MaxMemoryAllocationSize;
        _stagingCoherent = (memory.TypeFlags(_stagingType) & MemoryHostCoherent) != 0;
        StagingBytes = StagingSize(memory.HeapSize(memory.TypeHeap(_stagingType)), maxAllocation, p.NonCoherentAtomSize,
            stagingBytes ?? BytesSetting("IDRAK_VULKAN_STAGING_BYTES"));

        // Storage memory: one of the candidates the device reports, measured once the queue runs unless an override,
        // the cache or a single candidate decides it (VulkanBackend.StorageMemory.cs).
        _pageSetting = pageBytes ?? BytesSetting("IDRAK_VULKAN_PAGE_BYTES");
        _storageCandidates = [.. StorageCandidates(memory, typeBits, physical.Facts.DeviceType)];
        if (physical.SystemMemory)
        {
            // The second listing of an integrated device: its storages only in the system memory larger than its carve-out,
            // mapped (host-cached or write-combined) or reached through staging copies like any device memory (still
            // measured; IDRAK_VULKAN_STAGING and a test's staging backend take the last).
            var system = SystemMemoryCandidates(_storageCandidates, memory);
            if (system.Count == 0)
            {
                throw new VulkanException($"{Name}: no memory type storage buffers may use lies on a heap larger than the device's own.");
            }

            _storageCandidates = [new StorageCandidate(StorageMemory.Staging, system[0].Type), .. system];
        }

        var (decided, how, timings) = DecideStorage(_storageCandidates, preferMapped ? null : StorageMemory.Staging,
            Environment.GetEnvironmentVariable("IDRAK_VULKAN_STORAGE"), CachedChoices() is var cached ? (cached[StorageSlot], cached[StorageTimingsSlot]) : default);
        SayNotOffered("IDRAK_VULKAN_STORAGE", Environment.GetEnvironmentVariable("IDRAK_VULKAN_STORAGE"));   // VulkanBackend.Placement.cs
        UseStorage(CandidatesByKind(_storageCandidates)[(int)(decided ?? _storageCandidates[0].Kind)]!.Value);
        (StorageChoice, StorageTimings) = (how, timings);
        StartQueue();
        TuneRuntime(pushDescriptors);
        TuneStorage(decided);
        PlaceLongLived();                                                  // the long-lived storages' memory (VulkanBackend.Placement.cs)
        ReadGraphFormSetting();                                            // IDRAK_VULKAN_GRAPHS (else re-timed in the step: VulkanBackend.GraphForm.cs)
        ChooseWidth();                                                     // on the storage memory kept (VulkanBackend.WidthProbe.cs)
        CheckHandOff();                                                    // at that width (VulkanBackend.HandOff.cs)
        MeasureReserveFloor();                                             // what the start took beyond Idrak's own (VulkanBackend.Spans.cs)
        BoundBatches();                                                    // a batch's device time bounded from here (VulkanBackend.BatchTime.cs)
    }

    /// <summary>Whether dispatches push their descriptors (VK_KHR_push_descriptor) instead of allocating descriptor sets.</summary>
    public bool PushDescriptors => _usePush;

    /// <summary>Whether downloads of mapped storages go through a host-cached staging buffer (the mapped memory is not host-cached).</summary>
    public bool ReadsThroughStaging { get; private set; }

    /// <summary>The size of the memory heap storages live on (pages are sized from it).</summary>
    public long StorageHeapBytes { get; private set; }

    /// <summary>The staging buffer's size (copies larger than it go in chunks; the buffer is created on first use).</summary>
    public long StagingBytes { get; }

    // The staging buffer's size: the power of two at most 1/512 of the heap it lives on (16 MiB of an 8 GiB heap: chunks
    // large enough that a copy's fixed cost is small next to moving the chunk, memory held for good small next to the
    // heap), at most the largest allocation, at least nonCoherentAtomSize; `setting` (tests, IDRAK_VULKAN_STAGING_BYTES)
    // instead when given.
    internal static long StagingSize(ulong heapBytes, ulong maxAllocation, ulong atom, long? setting)
    {
        if (setting is long s and > 0)
        {
            return Math.Max(s / sizeof(float) * sizeof(float), sizeof(float));
        }

        ulong limit = heapBytes / 512;
        if (maxAllocation > 0)
        {
            limit = Math.Min(limit, maxAllocation);
        }

        long size = (long)Math.Max(PowerOfTwoAtMost(limit), Math.Max(atom, sizeof(float)));
        return size;
    }

    // The largest power of two at most `value` (1 for 0).
    private static ulong PowerOfTwoAtMost(ulong value) => value == 0 ? 1 : 1UL << (63 - System.Numerics.BitOperations.LeadingZeroCount(value));

    // vkCmdPushDescriptorSetKHR, or null without the extension.
    private readonly delegate* unmanaged<IntPtr, uint, ulong, uint, uint, VkWriteDescriptorSet*, void> _pushDescriptorSet;

    // Whether the device offers the extension `name`.
    private static bool HasExtension(IntPtr physical, string name)
    {
        uint count = 0;
        if (vkEnumerateDeviceExtensionProperties(physical, null, ref count, null) != Success || count == 0)
        {
            return false;
        }

        var properties = new VkExtensionProperties[count];
        fixed (VkExtensionProperties* p = properties)
        {
            if (vkEnumerateDeviceExtensionProperties(physical, null, ref count, p) is not (Success or Incomplete))
            {
                return false;
            }

            for (int i = 0; i < (int)count; i++)
            {
                if (Utf8(p[i].ExtensionName, 256) == name)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>Whether storages live in memory the host maps directly: uploads need no staging.</summary>
    public bool UnifiedMemory { get; private set; }

    /// <summary>The largest storage a kernel can bind (maxStorageBufferRange); larger ones are bound in windows where an
    /// operation can (VulkanBackend.LargeStorage.cs), else take the host fallback.</summary>
    public long MaxStorageBytes { get; private set; }

    public override string Kind => "vulkan";

    public override string Name { get; }

    public override BackendHardware Hardware => new()
    {
        MemoryBytes = StorageHeapBytes,
        SubgroupSize = (int)Facts.SubgroupSize,
        KernelWidth = Width,
        HardwareKind = Facts.DeviceType switch { 1 => "integrated", 2 => "discrete", 3 => "virtual", 4 => "cpu", _ => null },
        Driver = Driver,
        Facts = HardwareFacts(),
    };

    public override BackendCapabilities Capabilities { get; } = Device.Cpu.Backend.Capabilities with
    {
        DecodeAttentionHeadDim = Math.Min(Device.Cpu.Backend.Capabilities.DecodeAttentionHeadDim, VulkanKernels.AttentionMaxDim),
        TiledAttentionHeadDim = Math.Min(Device.Cpu.Backend.Capabilities.TiledAttentionHeadDim, VulkanKernels.AttentionMaxDim),
        SpanAttentionHeadDim = VulkanKernels.AttentionMaxDim,              // VulkanBackend.Spans.cs

        // No operation here reads a view where it is (none of the CPU's strided products, attention or cache writes has a
        // kernel): so no view is made, as on CUDA, and a permutation is copied on the device when it is made. Listing the
        // CPU's would send each of those operations to the host (a read back, which a recorded graph refuses).
        StridedInputs = new BackendCapabilities { FewRows = 0, DecodeAttentionHeadDim = 0, TiledAttentionHeadDim = 0 }.StridedInputs,   // the default: none
    };

    /// <summary>The number of usable Vulkan devices (0 when there is no loader or driver).</summary>
    public static int DeviceCount => Probe.Value.Devices.Length;

    /// <summary>Why there are no Vulkan devices ("" when there are).</summary>
    public static string UnavailableReason => Probe.Value.Reason;

    /// <summary>The backend of device <paramref name="ordinal"/>, started on first use.</summary>
    public static VulkanBackend Get(int ordinal) => Instances.Value[ordinal].Value;

    public static bool IsInitialized(int ordinal) => Instances.IsValueCreated && Instances.Value[ordinal].IsValueCreated;

    /// <summary>Device <paramref name="ordinal"/>'s type (VK_PHYSICAL_DEVICE_TYPE_*) and UUID (deviceUUID), without starting it.</summary>
    public static (uint Type, Guid Uuid) DeviceKind(int ordinal) =>
        (Probe.Value.Devices[ordinal].Properties.DeviceType, Probe.Value.Devices[ordinal].Facts.DeviceUuid);

    /// <summary>What orders device <paramref name="ordinal"/> among the others (<see cref="DeviceOrder"/>).</summary>
    internal static DeviceOrderKey OrderKey(int ordinal)
    {
        var d = Probe.Value.Devices[ordinal];
        return new DeviceOrderKey(d.Facts.DeviceType, d.Facts.DeviceUuid, d.Facts.DriverUuid, d.Facts.PciAddress, d.DeviceName);
    }

    /// <summary>The ordinal of the device that device <paramref name="ordinal"/> lists again with its storages in system memory, or null.</summary>
    public static int? SystemMemoryOf(int ordinal) => Probe.Value.Devices[ordinal].SystemMemoryOf;

    /// <summary>Device <paramref name="ordinal"/>'s reported facts, without starting it.</summary>
    internal static VulkanDeviceFacts FactsOf(int ordinal) => Probe.Value.Devices[ordinal].Facts;

    /// <summary>Device <paramref name="ordinal"/>'s name and driver as reported, without starting it.</summary>
    internal static (string Name, string Driver) NameOf(int ordinal) => (Probe.Value.Devices[ordinal].DeviceName, Probe.Value.Devices[ordinal].Driver);

    /// <summary>
    /// A second backend on device <paramref name="ordinal"/> (for tests: staging copies even where memory is shared; pushed
    /// descriptors or descriptor sets whatever the device's choice; a given staging buffer or page size).
    /// </summary>
    internal static VulkanBackend CreateSeparate(int ordinal, bool preferMapped, bool? pushDescriptors = null, int? maxAllocations = null,
        long? stagingBytes = null, long? pageBytes = null) =>
        new(Probe.Value.Devices[ordinal], ordinal, preferMapped, pushDescriptors, maxAllocations, stagingBytes, pageBytes);

    /// <summary>Tests: a second backend on device <paramref name="ordinal"/> whose pipeline cache is kept in <paramref name="pipelineCacheFile"/>, as the device's own backend keeps its (VulkanBackend.PipelineCache.cs).</summary>
    internal static VulkanBackend CreateWithPipelineCache(int ordinal, string pipelineCacheFile) =>
        new(Probe.Value.Devices[ordinal], ordinal, preferMapped: Environment.GetEnvironmentVariable("IDRAK_VULKAN_STAGING") is not ("1" or "true"), pipelineCacheFile: pipelineCacheFile);

    // A separate backend of the device (plan 23: a simulated cluster's devices carved from one Vulkan device): its own logical
    // device, queue, pool and cap, with the staging choice every backend of the process makes. Vulkan has no host
    // offloading, so the cap is hard.
    internal static VulkanBackend CreateSeparate(int ordinal, SeparateBackendOptions options) =>
        new(Probe.Value.Devices[ordinal], ordinal, preferMapped: Environment.GetEnvironmentVariable("IDRAK_VULKAN_STAGING") is not ("1" or "true"), separate: options);

    private static Lazy<VulkanBackend>[] CreateInstances()
    {
        bool staging = Environment.GetEnvironmentVariable("IDRAK_VULKAN_STAGING") is "1" or "true";
        return [.. Probe.Value.Devices.Select((d, i) => new Lazy<VulkanBackend>(() => new VulkanBackend(d, i, preferMapped: !staging, processWide: true)))];
    }

    // A physical device with what the backend reads of it.
    private sealed class PhysicalDevice(IntPtr handle, VkPhysicalDeviceProperties properties, string deviceName, string driver,
        VkPhysicalDeviceMemoryProperties memory, uint queueFamily, VulkanDeviceFacts facts, VulkanFeatureSet features, int? systemMemoryOf = null)
    {
        /// <summary>The optional features the device reports (VulkanBackend.Features.cs), before IDRAK_VULKAN_HIDE.</summary>
        public VulkanFeatureSet Features { get; } = features;

        /// <summary>The ordinal of the device this one lists again with its storages in system memory, or null (a device as reported).</summary>
        public int? SystemMemoryOf { get; } = systemMemoryOf;

        /// <summary>Whether this listing keeps its storages in system memory (<see cref="SystemMemoryCandidates(IReadOnlyList{StorageCandidate}, VkPhysicalDeviceMemoryProperties)"/>).</summary>
        public bool SystemMemory => SystemMemoryOf is not null;

        /// <summary>This device listed again, its storages in system memory; <paramref name="ordinal"/> is this one's.</summary>
        public PhysicalDevice OnSystemMemory(int ordinal) => new(Handle, Properties, DeviceName, Driver, Memory, QueueFamily, Facts, Features, ordinal);

        public VulkanDeviceFacts Facts { get; } = facts;

        public IntPtr Handle { get; } = handle;

        public VkPhysicalDeviceProperties Properties = properties;

        public string DeviceName { get; } = deviceName;

        public string Driver { get; } = driver;

        public VkPhysicalDeviceMemoryProperties Memory = memory;

        public uint QueueFamily { get; } = queueFamily;
    }

    private static (PhysicalDevice[], string) ProbeDevices()
    {
        if (Environment.GetEnvironmentVariable("IDRAK_DISABLE_VULKAN") is "1" or "true")
        {
            return ([], "disabled by the IDRAK_DISABLE_VULKAN environment variable");
        }

        if (!TryLoad(out string reason))
        {
            return ([], reason);
        }

        using var quiet = DeviceException.Handled();                     // a failed probe is a reason the backend reports, not an error
        try
        {
            uint loaderVersion = MakeVersion(1, 0);
            if (Exports(nameof(vkEnumerateInstanceVersion)))
            {
                Check(vkEnumerateInstanceVersion(out loaderVersion), nameof(vkEnumerateInstanceVersion));
            }

            if (loaderVersion < MakeVersion(1, 1))
            {
                return ([], "the Vulkan loader supports only Vulkan 1.0 (1.1 is needed); update the graphics driver");
            }

            uint apiVersion = Math.Min(loaderVersion & ~0xFFFu, MakeVersion(1, 3));
            byte* name = stackalloc byte[] { (byte)'I', (byte)'d', (byte)'r', (byte)'a', (byte)'k', 0 };
            var application = new VkApplicationInfo
            {
                SType = StructureApplicationInfo,
                ApplicationName = name,
                EngineName = name,
                ApiVersion = apiVersion,
            };
            var instanceInfo = new VkInstanceCreateInfo { SType = StructureInstanceCreateInfo, ApplicationInfo = &application };
            int result = vkCreateInstance(&instanceInfo, null, out var instance);
            if (result != Success)
            {
                return ([], $"vkCreateInstance failed: {VulkanDriver.Describe(result)} (no Vulkan driver installed?)");
            }

            s_instance = instance;                                              // kept for the process
            uint count = 0;
            Check(vkEnumeratePhysicalDevices(instance, ref count, null), nameof(vkEnumeratePhysicalDevices));
            var handles = new IntPtr[count];
            fixed (IntPtr* h = handles)
            {
                result = vkEnumeratePhysicalDevices(instance, ref count, h);
                if (result is not (Success or Incomplete))
                {
                    Check(result, nameof(vkEnumeratePhysicalDevices));
                }
            }

            var devices = new List<PhysicalDevice>();
            var skipped = new List<string>();
            foreach (var handle in handles.AsSpan(0, (int)count))
            {
                VkPhysicalDeviceProperties properties;
                vkGetPhysicalDeviceProperties(handle, &properties);
                string deviceName = Utf8(properties.DeviceName, 256);
                if (properties.ApiVersion < MakeVersion(1, 1))
                {
                    skipped.Add($"{deviceName} supports only Vulkan 1.0");
                    continue;
                }

                if (ComputeFamily(handle) is not uint family)
                {
                    skipped.Add($"{deviceName} has no compute queue");
                    continue;
                }

                VkPhysicalDeviceMemoryProperties memory;
                vkGetPhysicalDeviceMemoryProperties(handle, &memory);
                var (facts, driver) = QueryFacts(handle, properties, apiVersion);
                var features = VulkanFeatureSet.Probe(handle, properties, apiVersion, family);
                devices.Add(new PhysicalDevice(handle, properties, deviceName, driver, memory, family, facts, features));
            }

            int[] order = DeviceOrder([.. devices.Select(d => new DeviceOrderKey(d.Facts.DeviceType, d.Facts.DeviceUuid, d.Facts.DriverUuid,
                d.Facts.PciAddress, d.DeviceName))]);
            var listed = order.Select(i => devices[i]).ToList();
            if (Environment.GetEnvironmentVariable("IDRAK_VULKAN_SYSTEM_MEMORY_DEVICE") is not ("0" or "false"))
            {
                for (int i = 0, reported = listed.Count; i < reported; i++)
                {
                    var d = listed[i];
                    if (SystemMemoryCandidates(StorageCandidates(d.Memory, uint.MaxValue, d.Facts.DeviceType), d.Memory).Count > 0)
                    {
                        listed.Add(d.OnSystemMemory(i));                       // after every device, so their ordinals stay
                    }
                }
            }

            return devices.Count > 0 ? ([.. listed], "")
                : ([], skipped.Count > 0 ? $"no usable Vulkan device ({string.Join("; ", skipped)})" : "the Vulkan driver reports no devices");
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or VulkanException)
        {
            return ([], ex.Message);
        }
    }

    /// <summary>What orders a device among the others (<see cref="DeviceOrder"/>): all of it reported by the device.</summary>
    internal readonly record struct DeviceOrderKey(uint Type, Guid DeviceUuid, Guid DriverUuid,
        (uint Domain, uint Bus, uint Device, uint Function)? PciAddress, string Name);

    /// <summary>
    /// The order of the devices (indices into <paramref name="devices"/>, as the loader enumerated them) that vulkan:0,
    /// vulkan:1, … name. The loader's order is not stable across processes (on a laptop with two cards it changes with
    /// power state), so ordinals come from what each device reports instead: its type (discrete, integrated, virtual,
    /// CPU, other), then its deviceUUID's bytes, then its driverUUID's (one card through two drivers); a device without a
    /// UUID (all zeros) comes after those with one, by PCI address (when reported), then name. The loader's order only
    /// breaks what is left (identical reports). Never the vendor or the card.
    /// </summary>
    internal static int[] DeviceOrder(IReadOnlyList<DeviceOrderKey> devices)
    {
        int[] order = [.. Enumerable.Range(0, devices.Count)];
        Array.Sort(order, (a, b) => Compare(devices[a], devices[b]) is var c and not 0 ? c : a.CompareTo(b));
        return order;

        static int Compare(DeviceOrderKey a, DeviceOrderKey b)
        {
            int c = TypeRank(a.Type).CompareTo(TypeRank(b.Type));
            if (c != 0)
            {
                return c;
            }

            bool hasA = a.DeviceUuid != Guid.Empty, hasB = b.DeviceUuid != Guid.Empty;
            if (hasA != hasB)
            {
                return hasA ? -1 : 1;
            }

            if (hasA && (c = CompareBytes(a.DeviceUuid, b.DeviceUuid)) != 0)
            {
                return c;
            }

            if (!hasA)
            {
                if (a.PciAddress.HasValue != b.PciAddress.HasValue)
                {
                    return a.PciAddress.HasValue ? -1 : 1;
                }

                if (a.PciAddress is { } pa && b.PciAddress is { } pb && (c = pa.CompareTo(pb)) != 0)
                {
                    return c;
                }

                if ((c = string.CompareOrdinal(a.Name, b.Name)) != 0)
                {
                    return c;
                }
            }

            return CompareBytes(a.DriverUuid, b.DriverUuid) is var d and not 0 ? d : string.CompareOrdinal(a.Name, b.Name);
        }

        static int TypeRank(uint type) => type switch
        {
            DeviceTypeDiscreteGpu => 0,
            DeviceTypeIntegratedGpu => 1,
            DeviceTypeVirtualGpu => 2,
            DeviceTypeCpu => 3,
            _ => 4,
        };

        // The UUIDs' bytes as the device reported them (Guid's own order compares its fields, not its bytes).
        static int CompareBytes(Guid a, Guid b)
        {
            Span<byte> x = stackalloc byte[16], y = stackalloc byte[16];
            a.TryWriteBytes(x);
            b.TryWriteBytes(y);
            return x.SequenceCompareTo(y);
        }
    }

    // The first queue family that runs compute work.
    private static uint? ComputeFamily(IntPtr physical)
    {
        uint count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, null);
        var families = new VkQueueFamilyProperties[count];
        fixed (VkQueueFamilyProperties* f = families)
        {
            vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, f);
        }

        for (uint i = 0; i < count; i++)
        {
            if ((families[i].QueueFlags & QueueCompute) != 0 && families[i].QueueCount > 0)
            {
                return i;
            }
        }

        return null;
    }

    private static string Utf8(byte* text, int capacity)
    {
        int length = 0;
        while (length < capacity && text[length] != 0)
        {
            length++;
        }

        return Encoding.UTF8.GetString(text, length).Trim();
    }

    // The memory type of `typeBits` with all of `required` and none of `forbidden` on a heap of at least `minHeap` bytes, best by `score` then by
    // heap size; -1 when none.
    private static int BestType(VkPhysicalDeviceMemoryProperties memory, uint typeBits, uint required, Func<uint, int> score, ulong minHeap = 0,
        uint forbidden = 0)
    {
        int best = -1;
        (int Score, ulong Heap) bestKey = (int.MinValue, 0);
        for (int i = 0; i < (int)memory.MemoryTypeCount; i++)
        {
            uint flags = memory.TypeFlags(i);
            if ((typeBits & (1u << i)) == 0 || (flags & required) != required || (flags & forbidden) != 0 || memory.HeapSize(memory.TypeHeap(i)) < minHeap)
            {
                continue;
            }

            var key = (score(flags), memory.HeapSize(memory.TypeHeap(i)));
            if (best < 0 || key.Item1 > bestKey.Score || (key.Item1 == bestKey.Score && key.Item2 > bestKey.Heap))
            {
                (best, bestKey) = (i, key);
            }
        }

        return best;
    }

    private uint StorageTypeBits()
    {
        ulong buffer = CreateBuffer(4);
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(_device, buffer, &requirements);
        vkDestroyBuffer(_device, buffer, null);
        return requirements.MemoryTypeBits;
    }

    private ulong CreateBuffer(long bytes)
    {
        var info = new VkBufferCreateInfo
        {
            SType = StructureBufferCreateInfo,
            Size = (ulong)bytes,
            Usage = BufferStorage | BufferTransferSource | BufferTransferDestination | BufferIndirect,          // any block may hold a dispatch's counts
            SharingMode = SharingExclusive,
        };
        Check(vkCreateBuffer(_device, &info, null, out ulong buffer), nameof(vkCreateBuffer));
        return buffer;
    }

    private static long BlockBytes(int length) => (long)Math.Max(length, 1) * sizeof(float);

    private sealed class VulkanStorage(VulkanBackend backend, VulkanBlock block, int length) : Storage(backend, length)
    {
        public VulkanBlock? Block = block;

        // The shapes of the products over it already reported, decided and while a tie (VulkanBackend.Reported: a bit each),
        // made the first time.
        public ulong[]? Said;
    }

    // The block of a storage of this device, or an error naming what is wrong.
    internal VulkanBlock BlockOf(Storage storage)
    {
        ThrowIfDisposed();                                                 // every copy and dispatch reads its storages' blocks here
        if (storage is not VulkanStorage s || !ReferenceEquals(s.Backend, this))
        {
            throw new ArgumentException($"The storage is not on {Name}.", nameof(storage));
        }

        return s.Block ?? throw new InvalidOperationException("The storage was evicted (Backend.Evict); restore it first.");
    }

    public override Storage Allocate(int length, bool zeroed)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        int cls = SizeClasses.Of(length);                                    // a block of the length's class (SizeClasses)
        int capacity = (int)Math.Min(SizeClasses.Size(cls), int.MaxValue);
        long bytes = BlockBytes(capacity);
        bool releaseCache = _memory.MustReleaseCacheFor(bytes);              // throws over the limit
        bool placed = bytes >= PlacedMinBytes && PlacesHere();                // a long-lived storage in its own memory (VulkanBackend.Placement.cs)
        VulkanBlock? block = null;
        lock (_pool)
        {
            // While this thread records a graph, blocks the recording freed come first (VulkanBackend.Graphs.cs).
            block = _capture is not null && !placed ? TakeCaptured(cls) : null;
            block ??= TakeCached(cls, placed);
            if (block is not null)
            {
                _memory.Reused(BlockBytes(block.Capacity));
            }
        }

        if (block is null)
        {
            if (releaseCache)
            {
                ReleaseCachedMemory();
            }

            block = placed ? CreatePlaced(capacity) : CreateBlock(capacity, _storageType, map: UnifiedMemory);
            _memory.Allocated(bytes);
        }

        if (zeroed)
        {
            Zero(block);
        }

        return new VulkanStorage(this, block, length);
    }

    // A cached block of size class `cls` (varying shapes, e.g. batches or prompts of other sizes, share their classes'
    // blocks instead of caching one of every length). Under the pool lock.
    private VulkanBlock? TakeCached(int cls, bool placed)
    {
        if (placed)
        {
            return _placedPool[cls] is { Count: > 0 } kept ? kept.Pop() : null;
        }

        if (_pool[cls] is not { Count: > 0 } cached)
        {
            return null;
        }

        IdleTrim.Taken(cls);                                               // a class in use stays (VulkanBackend.PoolIdle.cs)
        return cached.Pop();
    }

    // Called when the last reference is released, possibly from the finalizer thread, so it only touches the pool
    // (queued work may still use the block: it is reused in queue order, and freed only after a wait).
    public override void Return(Storage storage)
    {
        var block = ((VulkanStorage)storage).Block;
        if (block is null)
        {
            return;
        }

        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // the dispose destroyed the block: nothing to keep
            }

            // A long-lived storage's block back among its memory's own (VulkanBackend.Placement.cs). Freed while this
            // thread records a graph: the graph owns it (VulkanBackend.Graphs.cs), so other work does not reuse memory the
            // graph uses on every replay.
            if (block.Placed)
            {
                (_placedPool[SizeClasses.Below(block.Capacity)] ??= new Stack<VulkanBlock>()).Push(block);
            }
            else if ((_capture is not null ? CaptureFreeFor(block.Capacity) : null) is { } captured)
            {
                captured.Push(block);
            }
            else
            {
                int cls = SizeClasses.Below(block.Capacity);
                (_pool[cls] ??= new Stack<VulkanBlock>()).Push(block);
                IdleTrim.Returned(cls);                                    // its idle time from now (VulkanBackend.PoolIdle.cs)
            }

            _memory.Returned(BlockBytes(block.Capacity));
        }
    }

    protected override void Detach(Storage storage) => ((VulkanStorage)storage).Block = null;

    protected override void Attach(Storage storage, Storage fresh) =>
        ((VulkanStorage)storage).Block = ((VulkanStorage)fresh).Block;     // the fresh storage object is dropped, its block kept

    public override MemoryUsage GetMemoryUsage() => _memory.Usage;

    public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

    /// <summary>Frees every cached (currently unused) block, after the work queued on them has finished.</summary>
    public override void ReleaseCachedMemory()
    {
        if (IsDisposed)
        {
            return;                                                        // nothing is cached once disposed
        }

        lock (_gate)
        {
            SubmitAndWait();
            lock (_pool)
            {
                foreach (var pool in (Stack<VulkanBlock>?[][])[_pool, _placedPool])
                {
                    foreach (var bucket in pool)
                    {
                        while (bucket is { Count: > 0 })
                        {
                            var block = bucket.Pop();
                            DestroyBlock(block);
                            _memory.Freed(BlockBytes(block.Capacity));
                        }
                    }

                    Array.Clear(pool);
                }
            }

            FreeEmptyPages();
        }
    }

    // Copies. Mapped storages are read and written in place once the queued work using them has finished; others go
    // through the staging buffer with copies recorded in queue order.

    public override void Upload(ReadOnlySpan<float> source, Storage destination)
    {
        var block = BlockOf(destination);
        if (source.Length > destination.Length)
        {
            throw new ArgumentException($"Uploading {source.Length} floats into a storage of {destination.Length}.", nameof(source));
        }

        lock (_gate)
        {
            ProfileEvent("write", (long)source.Length * sizeof(float));      // IDRAK_VULKAN_PROFILE
            if (block.Mapped != null)
            {
                WaitFor(block);
                source.CopyTo(new Span<float>(block.Mapped, source.Length));
                if (!Coherent(block))
                {
                    FlushOrInvalidate(block, flush: true);
                }

                return;
            }

            if (_capture is { } capture)
            {
                UploadOutsideCapture(capture, source, block);
                return;
            }

            UploadThroughStaging(source, block);
        }
    }

    // An upload while a graph is recorded: at once, outside the graph being recorded. Kept apart from Upload so its
    // usual calls make no closure.
    private void UploadOutsideCapture(Capture capture, ReadOnlySpan<float> source, VulkanBlock block)
    {
        var values = source.ToArray();
        OutsideCapture(capture, () => UploadThroughStaging(values, block));
    }

    // Straight to the offset (plan 23, C8b): mapped memory written in place, else through the staging buffer.
    public override void UploadRange(ReadOnlySpan<float> source, Storage destination, int offset)
    {
        var block = BlockOf(destination);
        if ((uint)offset > (uint)destination.Length || source.Length > destination.Length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Floats {offset} to {offset + source.Length} of a storage of {destination.Length}.");
        }

        if (source.IsEmpty)
        {
            return;
        }

        lock (_gate)
        {
            ProfileEvent("write", (long)source.Length * sizeof(float));      // IDRAK_VULKAN_PROFILE
            if (block.Mapped != null)
            {
                WaitFor(block);
                source.CopyTo(new Span<float>(block.Mapped + (long)offset * sizeof(float), source.Length));
                if (!Coherent(block))
                {
                    FlushOrInvalidate(block, flush: true);
                }

                return;
            }

            if (_capture is { } capture)
            {
                var values = source.ToArray();
                OutsideCapture(capture, () => UploadThroughStaging(values, block, offset));
                return;
            }

            UploadThroughStaging(source, block, offset);
        }
    }

    private void UploadThroughStaging(ReadOnlySpan<float> source, VulkanBlock block, long offset = 0)
    {
        var staging = Staging();
        if (block.Placed)
        {
            // A long-lived storage (VulkanBackend.Placement.cs: a model's weights, made once): its copies batched in the
            // staging buffer's halves in turn at rising offsets, recorded in queue order; a half is written again only once
            // the batch that last read it has run (no wait on the rest of the queue).
            long half = StagingBytes / 2 / 256 * 256;
            for (long done = 0; done < source.Length;)
            {
                long start = _stagingHalf * half, at = Math.Max(start, (_stagingFilled + 255) & ~255L);
                int count = (int)Math.Min(source.Length - done, Math.Max(0, start + half - at) / sizeof(float));
                if (count == 0)
                {
                    _stagingHalfUse[_stagingHalf] = staging.LastUse;     // this half full: the other next, once its copies ran
                    _stagingHalf ^= 1;
                    WaitForUse(_stagingHalfUse[_stagingHalf]);
                    _stagingFilled = _stagingHalf * half;
                    continue;
                }

                source.Slice((int)done, count).CopyTo(new Span<float>(staging.Mapped + at, count));
                if (!_stagingCoherent)
                {
                    FlushOrInvalidate(staging, flush: true);
                }

                RecordCopy(staging, at, block, (offset + done) * sizeof(float), count * sizeof(float));
                _stagingFilled = at + (long)count * sizeof(float);
                _stagingPending = true;
                done += count;
            }

            return;
        }

        FlushStagingUploads();                                             // the batched copies run before the buffer is reused
        for (long done = 0; done < source.Length;)
        {
            int count = (int)Math.Min(source.Length - done, StagingBytes / sizeof(float));
            source.Slice((int)done, count).CopyTo(new Span<float>(staging.Mapped, count));
            if (!_stagingCoherent)
            {
                FlushOrInvalidate(staging, flush: true);
            }

            RecordCopy(staging, 0, block, (offset + done) * sizeof(float), count * sizeof(float));
            SubmitAndWait();                                                   // the staging buffer is reused next
            done += count;
        }
    }

    public override void Download(Storage source, Span<float> destination) => DownloadRange(source, 0, destination);

    public override void DownloadRange(Storage source, int offset, Span<float> destination)
    {
        if (CollectingHere)
        {
            throw CollectionStopped.Instance;                              // a collected run reads what it never wrote: its collection stops (PrebuildCandidates)
        }

        var block = BlockOf(source);
        if ((uint)offset > (uint)source.Length || destination.Length > source.Length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Floats {offset} to {offset + destination.Length} of a storage of {source.Length}.");
        }

        lock (_gate)
        {
            if (_capture is not null)
            {
                throw new InvalidOperationException($"Reading device memory while a graph is recorded on {Name}: nothing recorded has run yet.");
            }

            ProfileEvent("read", (long)destination.Length * sizeof(float));  // IDRAK_VULKAN_PROFILE

            if (block.Mapped != null && !ReadsThroughStaging)
            {
                WaitFor(block);
                if (!Coherent(block))
                {
                    FlushOrInvalidate(block, flush: false);
                }

                new ReadOnlySpan<float>(block.Mapped + (long)offset * sizeof(float), destination.Length).CopyTo(destination);
                return;
            }

            FlushStagingUploads();                                         // the batched copies run before the buffer is reused
            var staging = Staging();
            for (long done = 0; done < destination.Length;)
            {
                int count = (int)Math.Min(destination.Length - done, StagingBytes / sizeof(float));
                RecordCopy(block, (offset + done) * sizeof(float), staging, 0, count * sizeof(float));
                SubmitAndWait();
                if (!_stagingCoherent)
                {
                    FlushOrInvalidate(staging, flush: false);
                }

                new ReadOnlySpan<float>(staging.Mapped, count).CopyTo(destination.Slice((int)done, count));
                done += count;
            }
        }
    }

    // Runs the long-lived storages' batched staging copies (UploadThroughStaging) and frees the buffer for reuse. Under the gate.
    private void FlushStagingUploads()
    {
        if (_stagingPending)
        {
            SubmitAndWait();                                               // which frees the buffer (SubmitAndWait)
        }
    }

    private VulkanBlock Staging() =>
        _staging ??= CreateBlock((int)(StagingBytes / sizeof(float)), (uint)_stagingType, map: true, dedicated: true);

    // Zeros a block: in place when it is mapped and idle, else with a fill in queue order.
    private void Zero(VulkanBlock block)
    {
        lock (_gate)
        {
            // While a graph is recorded the fill is recorded too, so every replay zeros the block again.
            if (block.Mapped != null && block.LastUse <= _completed && _capture is null)
            {
                new Span<float>(block.Mapped, Math.Max(block.Capacity, 1)).Clear();

                if (!Coherent(block))
                {
                    FlushOrInvalidate(block, flush: true);
                }

                return;
            }

            RecordFill(block);
        }
    }

    public override void Synchronize()
    {
        ThrowIfDisposed();
        lock (_gate)
        {
            SubmitAndWait();
        }
    }

    /// <summary>Disposes the backend (<see cref="Backend.Dispose()"/>): the name the tests used before backends were disposable.</summary>
    internal void Shutdown() => Dispose();

    /// <summary>
    /// Waits for the device, then frees everything it holds (a separate backend, <see cref="CreateSeparate(int, SeparateBackendOptions)"/>,
    /// or a test's): every block, in use by a tensor that outlives the backend or cached, its pages, the staging buffer, the
    /// queue's command pool, fences, pipelines and caches, and its logical device. Creating and disposing backends does not
    /// grow the device's memory (rule 77).
    /// </summary>
    protected override void Dispose(bool disposing)
    {
        lock (_pool)
        {
            IdleTrim.Dispose();                                            // no idle give-back from here (a tick inside the lock ends first)
        }

        lock (_gate)
        {
            SubmitAndWait();
            FreeTimestamps();
            FreeProfile();
            FreeBatchClock();
            lock (_pool)
            {
                foreach (var pool in (Stack<VulkanBlock>?[][])[_pool, _placedPool])
                {
                    foreach (var bucket in pool)
                    {
                        while (bucket is { Count: > 0 })
                        {
                            DestroyBlock(bucket.Pop());
                        }
                    }

                    Array.Clear(pool);
                }
            }

            if (_staging is not null)
            {
                DestroyBlock(_staging);
                _staging = null;
                _stagingFilled = 0;
            }

            VulkanBlock[] live;
            lock (_liveBlocks)
            {
                live = [.. _liveBlocks];
            }

            foreach (var block in live)
            {
                DestroyBlock(block);                                       // still held by a tensor that outlives the backend
            }

            FreeEmptyPages();
            ClosePipelineCache();                                          // written a last time (VulkanBackend.PipelineCache.cs)
            StopQueue();
            vkDestroyDevice(_device, null);
        }
    }
}

