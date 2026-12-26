// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

internal sealed class HipStorage(HipBackend backend, ulong pointer, int length, int capacity) : Storage(backend, length)
{
    public ulong Pointer = pointer;                                     // 0 while evicted (Backend.Evict)

    // The floats its block holds: its length's size class's (SizeClasses), or more where a longer block served it (one
    // freed earlier in a graph's recording, HipBackend.TakeRecorded).
    public int Capacity = capacity;

    // The pinned system block it lives in, mapped into the device's address space (Pointer its device address); null:
    // device memory (HipBackend.Offload.cs).
    public HipHostBlock? Host;

    // The device block Pointer is (null where it is a pinned block's address, or 0): what goes back to the pool.
    public HipDeviceBlock? Block;

    // Offloading (HipBackend.Moves.cs; Storage's OffloadPriority and KeepOnHost), under the pool lock: whether it never
    // leaves device memory (AllocateDeviceOnly); while staged, the pinned block it lives in (Pointer then on a device copy:
    // HipBackend.Staging.cs); its background copy under way; and its places in the backend's cold, away, prefetched and
    // lookup table sets (HipStorageSet; −1: none).
    public bool DeviceOnly;
    public HipHostBlock? Home;
    public (HipDeviceBlock Block, HipBackend.PrefetchBatch Batch)? PrefetchCopy;
    public int ColdPlace = -1, AwayPlace = -1, PrefetchPlace = -1, TablePlace = -1;
}

/// <summary>
/// A device driven through the HIP runtime (the graphics driver's on Windows, ROCm's runtime library on Linux; no part of
/// the HIP SDK): the third backend family after CUDA and Vulkan, started from the minimum backend. Memory, uploads,
/// downloads, copies and fills run on the device, and so do the row and element-wise operations, on Idrak's own GCN
/// kernels (plan 35: HipBackend.Kernels.cs, .Rows.cs, .Pointwise.cs); an operation without a kernel of its own has none
/// here. All work goes on one stream; uploads and downloads wait for it, so their host memory is never read or
/// written after they return. The device reports its memory (<see cref="IMemoryReport"/>), so paths that need much at
/// once (the composed attention's scores, a prompt's pieces) are sized by it.
/// </summary>
internal sealed unsafe partial class HipBackend : Backend, IMemoryReport, IKernelAvailability
{
    private static readonly Lazy<(HipDevice[] Devices, string Reason)> Probe = new(ProbeDevices);
    private static readonly Lazy<Lazy<HipBackend>[]> Instances = new(() =>
        [.. Probe.Value.Devices.Select(d => new Lazy<HipBackend>(() => new HipBackend(d)))]);

    // The runtime device bound to the calling thread, plus one (0: none yet).
    [ThreadStatic]
    private static int t_currentDevice;

    private readonly HipDevice _device;
    private readonly IntPtr _stream;
    private readonly MemoryAccountant _memory;

    // Freed blocks (with their capacities) by size class, reused before new memory is asked for (as on CUDA and Vulkan: a
    // training loop stops calling hipMalloc after its first step). SizeClasses: a block is made at its length's class's
    // size and kept at the largest class its capacity holds (SizeClasses.Below), so a request takes any block of its
    // length's class; nothing is searched. CUDA's pool.
    private readonly Stack<HipDeviceBlock>?[] _pool = new Stack<HipDeviceBlock>?[SizeClasses.Count];

    // A block freed earlier in a graph's recording up to this fraction longer than a request (of at least BestFitMinimum
    // floats) may serve it (TakeRecorded).
    private const int BestFitSlack = 4;                                          // 1 / 4: at most 25% longer
    private const int BestFitMinimum = 1024;

    /// <summary>A device the probe found: its runtime ordinal and what it reports.</summary>
    internal sealed record HipDevice(int RuntimeOrdinal, HipDeviceLimits Limits, int RuntimeVersion, int DriverVersion);

    // A separate backend of the device (plan 23: a simulated cluster's devices carved from one HIP device): its own stream, pool
    // and cap, and its own choice of offloading past it (SeparateBackendOptions.Offload, else the process's).
    internal static HipBackend CreateSeparate(int ordinal, SeparateBackendOptions options) => new(Probe.Value.Devices[ordinal], options);

    // Whether this is a separate backend (CreateSeparate), which its caller disposes; the device's own lives for the process.
    private readonly bool _separate;

    // Device blocks this backend took from the runtime (hipMalloc), in use or cached: what a dispose frees. Each block
    // keeps its place (HipDeviceBlocks: added and removed in constant time). Touched only when the runtime allocates or
    // frees (never on a pool hit), under the pool lock.
    private readonly HipDeviceBlocks _deviceBlocks = new();

    // Kernels loaded alone (LoadGcn) that own their module, unloaded when the backend is disposed if their owner has not.
    private readonly List<GcnFunction> _ownedFunctions = [];

    protected override bool LivesForProcess => !_separate;

    private HipBackend(HipDevice device, SeparateBackendOptions? separate = null)
    {
        _separate = separate is not null;
        _offload = separate?.Offload;
        _device = device;
        MakeCurrent();
        var atStart = DriverWindow();                                     // the reserve's floor: what the start takes beyond Idrak's own
        IntPtr stream;
        Check(hipStreamCreate(&stream), nameof(hipStreamCreate));
        _stream = stream;
        var limits = device.Limits;
        Capabilities = CapabilitiesFor(limits);
        string architecture = limits.Architecture.Length > 0 ? $", {limits.Architecture.Split(':')[0]}" : "";
        Name = $"{limits.Name} ({limits.TotalMemory / (1024 * 1024)} MiB, {limits.ComputeUnits} compute units{architecture}, "
               + $"{limits.WarpSize}-lane wavefronts, HIP {FormatVersion(device.RuntimeVersion)})";
        long? cap = separate?.MemoryLimit;
        if (separate is not null)
        {
            Name = $"{separate.Name}: {Name}";
        }

        _memory = new MemoryAccountant(() => cap ?? ComputeResources.GpuMemoryLimit, separate?.Name ?? $"hip:{Ordinal}");
        DriverTook(atStart);
    }

    /// <summary>The number of HIP devices found (0 when there is no runtime or no device).</summary>
    public static int DeviceCount => Probe.Value.Devices.Length;

    /// <summary>Why there are no HIP devices ("" when there are).</summary>
    public static string UnavailableReason => Probe.Value.Reason;

    public static HipBackend Get(int ordinal) => Instances.Value[ordinal].Value;

    public static bool IsInitialized(int ordinal) => Probe.IsValueCreated && Instances.IsValueCreated && Instances.Value[ordinal].IsValueCreated;

    /// <summary>What device <paramref name="ordinal"/> reports, read without starting its backend.</summary>
    internal static HipDeviceLimits Limits(int ordinal) => Probe.Value.Devices[ordinal].Limits;

    public override string Kind => "hip";

    public override string Name { get; }

    public override BackendHardware Hardware => new()
    {
        MemoryBytes = DeviceLimits.TotalMemory,
        ComputeUnits = DeviceLimits.ComputeUnits,
        SubgroupSize = DeviceLimits.WarpSize,
        KernelWidth = DeviceLimits.BlockSize,
        HardwareKind = DeviceLimits.Integrated ? "integrated" : "discrete",
        Facts = HardwareFacts(),
    };

    // What else the device reports, for listings (idrak devices -v): its target, its compute units' peak clock (to set a
    // profile's rates against), its L2 and its LDS a block; how it reaches host memory (HipDeviceLimits.DescribeHostAccess)
    // and the kind its offloaded blocks take (HipBackend.HostMemory.cs).
    private KeyValuePair<string, string>[] HardwareFacts()
    {
        var limits = DeviceLimits;
        return
        [
            new("target", limits.Architecture.Length > 0 ? limits.Architecture : "not reported"),
            new("clock", limits.ClockKhz > 0 ? string.Create(CultureInfo.InvariantCulture, $"{limits.ClockKhz / 1000.0:0.#} MHz") : "not reported"),
            new("L2", string.Create(CultureInfo.InvariantCulture, $"{limits.L2CacheBytes / 1024} KiB")),
            new("LDS a block", string.Create(CultureInfo.InvariantCulture, $"{limits.SharedMemoryPerBlock / 1024} KiB")),
            new("host memory", limits.DescribeHostAccess()),
            new("offloaded blocks", DescribeHostBlocks()),
        ];
    }

    /// <summary>What this device reports (tests and diagnostics).</summary>
    internal HipDeviceLimits DeviceLimits => _device.Limits;

    // The device's index among HIP devices (hip:N).
    private int Ordinal => Array.IndexOf(Probe.Value.Devices, _device);

    // HIP's own limits on this device (CapabilitiesFor), set when the backend starts.
    public override BackendCapabilities Capabilities { get; }

    /// <summary>
    /// HIP's own capabilities on a device with <paramref name="limits"/>, as Vulkan's are its own on purpose: the rows the
    /// few-row products take through their kernels (<see cref="GcnKernels.GemvRows"/>: MatMulMany's bound); the head sizes
    /// the attention kernels take where a block may have their LDS (<see cref="GcnKernels.AttentionMaxDim"/> for decoding
    /// and the tiled form, which falls back to the decoding kernel; the spans where their gradient's LDS fits too), none
    /// where it may not, so such a head takes the composed path on the device; and no strided inputs: no GCN kernel reads a
    /// view where it is, so no view is made here, and a permutation, a slice or a broadcast is copied on the device when it
    /// is made (permute_f32, copy2d_f32). The CPU's list, taken before, made views whose every reader (the products, the
    /// strided attention and cache writes, a view made contiguous) went through the host.
    /// </summary>
    internal static BackendCapabilities CapabilitiesFor(HipDeviceLimits limits)
    {
        ArgumentNullException.ThrowIfNull(limits);
        int attention = GcnKernels.AttentionLdsBytes <= limits.SharedMemoryPerBlock ? GcnKernels.AttentionMaxDim : 0;
        bool gradient = GcnKernels.AttentionBackwardLdsBytes <= limits.SharedMemoryPerBlock;
        return new BackendCapabilities
        {
            FewRows = GcnKernels.GemvRows,
            DecodeAttentionHeadDim = attention,
            TiledAttentionHeadDim = attention,
            SpanAttentionHeadDim = gradient ? attention : 0,
        };
    }

    /// <summary>"6.2.41134" for a runtime version 60241134 (major · 10⁷ + minor · 10⁵ + patch).</summary>
    internal static string FormatVersion(int version) => $"{version / 10_000_000}.{version / 100_000 % 100}.{version % 100_000}";

    private static (HipDevice[], string) ProbeDevices()
    {
        if (Environment.GetEnvironmentVariable("IDRAK_DISABLE_HIP") is "1" or "true")
        {
            return ([], "disabled by the IDRAK_DISABLE_HIP environment variable");
        }

        if (!TryLoad(out string reason))
        {
            return ([], reason);
        }

        using var quiet = DeviceException.Handled();                     // a failed probe is a reason the backend reports, not an error
        try
        {
            int result = hipInit(0);
            if (result == ErrorNoDevice)
            {
                return ([], "the HIP runtime reports no devices");
            }

            if (result != Success)
            {
                return ([], $"hipInit failed: {Describe(result)} (no supported GPU, or on Linux the user is not in the render and video groups)");
            }

            int count = 0;
            result = hipGetDeviceCount(&count);
            if (result == ErrorNoDevice || (result == Success && count == 0))
            {
                return ([], "the HIP runtime reports no devices");
            }

            Check(result, nameof(hipGetDeviceCount));
            int runtime = 0, driver = 0;
            hipRuntimeGetVersion(&runtime);
            hipDriverGetVersion(&driver);
            var devices = new List<HipDevice>();
            var skipped = new List<string>();
            for (int i = 0; i < count; i++)
            {
                try
                {
                    devices.Add(new HipDevice(i, HipDeviceLimits.Read(i), runtime, driver));
                }
                catch (HipException e)
                {
                    skipped.Add($"device {i}: {e.Message}");
                }
            }

            return devices.Count > 0 ? ([.. devices], "") : ([], $"no usable HIP device ({string.Join("; ", skipped)})");
        }
        catch (Exception ex) when (ex is HipException or DllNotFoundException or EntryPointNotFoundException)
        {
            return ([], ex.Message);
        }
    }

    /// <summary>
    /// Binds this device to the calling thread (the runtime keeps a current device per thread); throws, naming the backend,
    /// once it was disposed: every call that reaches the device comes through here.
    /// </summary>
    private void MakeCurrent()
    {
        ThrowIfDisposed();
        Bind();
    }

    // Binds the device without the disposed check (the dispose, and kernels given back after it).
    private void Bind()
    {
        if (t_currentDevice != _device.RuntimeOrdinal + 1)
        {
            Check(hipSetDevice(_device.RuntimeOrdinal), nameof(hipSetDevice));
            t_currentDevice = _device.RuntimeOrdinal + 1;
        }
    }

    private static long BlockBytes(int length) => (long)Math.Max(length, 1) * sizeof(float);

    /// <summary>Memory kept free on this HIP device (ComputeResources.GpuMemoryReserve, else a sixteenth of it, at least the floor: DeviceMemoryFloors, as on CUDA).</summary>
    internal long MemoryReserve => DeviceMemoryFloors.Reserve(ComputeResources.GpuMemoryReserve, ComputeResources.GpuMemoryReserveFloor, Interlocked.Read(ref _reserveFloor),
        _device.Limits.TotalMemory);

    // The reserve's measured floor: what the driver took for this backend as it started and as each code object loaded (the
    // GCN kernel set, a plug-in's kernel), added up, each over a window less what every backend of the process took from
    // the device's driver in it (DriverHeld: another thread's weights read in while a code object loads are Idrak's, not
    // the driver's), and never above what the device holds outside the library when it is measured (its total less its
    // free memory less DriverHeld), as CUDA's is; the return headroom's: the most a step has needed above what was in use
    // when it began (HipBackend.Moves.cs).
    private long _reserveFloor, _largestTransient;

    // The bytes every HIP backend of the process holds from each device's runtime (hipMalloc less hipFree: TakeFromDriver,
    // GiveToDriver), raised before a take and lowered after a give-back, so no window around a code object's load counts one
    // of Idrak's own allocations as the driver's. Made at the first take (as many as the runtime's devices).
    private static long[]? s_driverHeld;

    private static long[] DriverHeldCounts => LazyInitializer.EnsureInitialized(ref s_driverHeld, () => new long[Math.Max(1, Probe.Value.Devices.Length)]);

    /// <summary>The bytes every HIP backend of the process holds from this device's runtime (DriverTook; tests).</summary>
    internal long DriverHeld => Interlocked.Read(ref DriverHeldCounts[Math.Max(0, Ordinal)]);

    // Device memory from the runtime, counted in DriverHeld before it is asked for (taken back where the runtime refuses).
    private int TakeFromDriver(ulong* pointer, long bytes)
    {
        ref long held = ref DriverHeldCounts[Math.Max(0, Ordinal)];
        Interlocked.Add(ref held, bytes);
        int result = hipMalloc(pointer, (nuint)bytes);
        if (result != Success)
        {
            Interlocked.Add(ref held, -bytes);
        }

        return result;
    }

    // Device memory back to the runtime, taken out of DriverHeld once the runtime has it.
    private int GiveToDriver(ulong pointer, long bytes)
    {
        int result = hipFree(pointer);
        if (result == Success)
        {
            Interlocked.Add(ref DriverHeldCounts[Math.Max(0, Ordinal)], -bytes);
        }

        return result;
    }

    /// <summary>The reserve's and the return headroom's measured floors (DeviceMemoryFloors; tests and diagnostics).</summary>
    internal (long Reserve, long Headroom) MeasuredFloors => (Interlocked.Read(ref _reserveFloor), Interlocked.Read(ref _largestTransient));

    // The driver's free memory on this device, or -1 where it does not say.
    private long DriverFree()
    {
        nuint free, total;
        return hipMemGetInfo(&free, &total) == Success ? (long)free : -1;
    }

    // A window toward the reserve's floor (DriverTook): the driver's free memory and DriverHeld when it opens.
    private (long Free, long Held) DriverWindow() => (DriverFree(), DriverHeld);

    // Adds what the driver took since `window` opened to the reserve's floor, less what the process's backends took from it
    // meanwhile, the floor kept at most what the device holds outside the library now (nothing where a reading failed).
    private void DriverTook((long Free, long Held) window)
    {
        long after = DriverFree();
        long held = DriverHeld;                                           // after the free reading: a take in flight lowers the growth, never raises it
        if (window.Free < 0 || after < 0)
        {
            return;
        }

        DeviceMemoryFloors.AddDriverGrowth(ref _reserveFloor, window.Free, after, window.Held, held, _device.Limits.TotalMemory);
    }

    /// <summary>Runs <paramref name="inside"/> in a window toward the reserve's floor, as a code object's load is (tests: what another thread takes in it is not the driver's).</summary>
    internal void MeasureDriverWindow(Action inside)
    {
        var window = DriverWindow();
        inside();
        DriverTook(window);
    }

    public override Storage Allocate(int length, bool zeroed) => AllocatePlacing(length, zeroed, deviceOnly: false);

    // An allocation; when the device is at its limit or full with lookup tables on it, the tables to system memory for good
    // first (HipBackend.LookupTables.cs), then the allocation again. Outside the stream gate, so the placement waits for
    // other threads' operations (the move guard); while this thread holds the gate or measures, it runs only if no other
    // thread is inside an operation.
    private Storage AllocatePlacing(int length, bool zeroed, bool deviceOnly)
    {
        bool placed = false;
        while (true)
        {
            if (AllocateOn(length, zeroed, deviceOnly, placed) is { } storage)
            {
                return storage;
            }

            placed = true;
            PlaceLookupTables(wait: MayWaitForPlacement);
        }
    }

    // A block of device memory, or (offloading, `deviceOnly` not set) pinned system memory when the device is at its limit
    // or full (HipBackend.Offload.cs); null when it is and lookup tables could leave it first (not tried yet).
    private Storage? AllocateOn(int length, bool zeroed, bool deviceOnly, bool tablesPlaced)
    {
        MakeCurrent();
        int made = ClassCapacity(length);                                  // a new block's floats: its length's class's (SizeClasses)
        long bytes = BlockBytes(made);
        bool releaseCache;
        try
        {
            releaseCache = _memory.MustReleaseCacheFor(bytes);              // throws when over the in-use limit
        }
        catch (ResourceLimitExceededException) when (!tablesPlaced && Volatile.Read(ref _lookupTableCount) > 0)
        {
            return null;                                                   // the lookup tables leave first; then the limit again
        }
        catch (ResourceLimitExceededException) when (!deviceOnly && HostOffload)
        {
            return AllocateHost(length, zeroed);
        }

        HipDeviceBlock? block = null;
        lock (_pool)
        {
            if (RecordingHere && TakeRecorded(length) is { } recorded)
            {
                block = recorded;                                          // freed earlier in this recording: stream order keeps the uses apart
                _memory.Reused(BlockBytes(block.Capacity));
            }
            else if (TakeCached(length) is { } cached)
            {
                block = cached;
                _memory.Reused(BlockBytes(block.Capacity));
            }
        }

        if (block is null)
        {
            if (releaseCache && Volatile.Read(ref _recordingThread) == 0)
            {
                ReleaseCachedMemory();
            }

            block = AllocateDevice(made, spill: !deviceOnly && HostOffload, tablesPlaced, out bool placeTables);
            if (placeTables)
            {
                return null;                                               // the lookup tables leave first
            }

            if (block is null)
            {
                return AllocateHost(length, zeroed);                        // the device is full: pinned system memory
            }

            _memory.Allocated(bytes);
        }

        if (zeroed && length > 0)
        {
            using var use = UseStream();
            Check(hipMemsetD32Async(block.Pointer, 0, (nuint)length, _stream), nameof(hipMemsetD32Async));
        }

        return new HipStorage(this, block.Pointer, length, block.Capacity) { Block = block };
    }

    // A block freed earlier in the recording for `length` floats (the exact length, else the smallest at most 25% longer),
    // taken out of the recording's list; null when none. Under the pool lock.
    private HipDeviceBlock? TakeRecorded(int length)
    {
        int best = -1;
        long most = (long)length + (length >= BestFitMinimum ? length / BestFitSlack : 0);
        if (_captureFree is not { } free)
        {
            return null;                                                   // the recording is ending: its blocks are the graph's now
        }

        for (int i = 0; i < free.Count; i++)
        {
            int c = free[i].Capacity;
            if (c >= length && c <= most && (best < 0 || c < free[best].Capacity))
            {
                best = i;
            }
        }

        if (best < 0)
        {
            return null;
        }

        var block = free[best];
        free.RemoveAt(best);
        return block;
    }

    // A cached block for `length` floats: one of its length's size class (SizeClasses: varying shapes then reuse blocks
    // instead of caching one of every length), its capacity at least that class's size; null when none. Under the pool lock.
    private HipDeviceBlock? TakeCached(int length)
    {
        int cls = SizeClasses.Of(length);
        if (_pool[cls] is not { Count: > 0 } cached)
        {
            return null;
        }

        IdleTrim.Taken(cls);                                               // a class in use stays (HipBackend.PoolIdle.cs)
        return cached.Pop();
    }

    // A new block's floats for `length`: its size class's size (SizeClasses: at most an eighth more), within an int.
    private static int ClassCapacity(int length) => (int)Math.Min(SizeClasses.Size(SizeClasses.Of(length)), int.MaxValue);

    // A new device block of `capacity` floats; it fits when the HIP device keeps MemoryReserve free afterwards. Full: give
    // back the cache and what unreachable tensors hold, and try once more; then null with `placeTables` where lookup tables
    // on the device could leave it first (not tried yet), else null where the caller may `spill` to system memory, else
    // the failure.
    private HipDeviceBlock? AllocateDevice(int capacity, bool spill, bool tablesPlaced, out bool placeTables)
    {
        long bytes = BlockBytes(capacity);
        placeTables = false;
        bool Fits()
        {
            nuint free, total;
            return hipMemGetInfo(&free, &total) != Success || (long)free - bytes >= MemoryReserve;
        }

        int result = ErrorOutOfMemory;
        ulong pointer = 0;
        for (int attempt = 0; attempt < 2 && result == ErrorOutOfMemory; attempt++)
        {
            if (attempt == 1)
            {
                // While a graph records nothing may wait for the stream or free a block: the recording fails as out of
                // memory and its step runs as it is.
                if (Volatile.Read(ref _recordingThread) != 0)
                {
                    break;
                }

                GC.Collect();
                GC.WaitForPendingFinalizers();
                ReleaseCachedMemory();
            }

            result = Fits() ? TakeFromDriver(&pointer, bytes) : ErrorOutOfMemory;
        }

        if (result == ErrorOutOfMemory)
        {
            if (!tablesPlaced && Volatile.Read(ref _lookupTableCount) > 0 && Volatile.Read(ref _recordingThread) == 0)
            {
                placeTables = true;                                        // lookup tables to system memory for good, then again
                return null;
            }

            if (spill)
            {
                return null;
            }

            nuint free = 0, total = 0;
            hipMemGetInfo(&free, &total);
            throw new ResourceLimitExceededException(
                $"{Name} is out of memory: {bytes:N0} more bytes needed, {free:N0} of {total:N0} free with {MemoryReserve:N0} kept in reserve " +
                $"({_memory.Usage}). Use smaller batches or shorter sequences, or set ComputeResources.OffloadToHostMemory (IDRAK_OFFLOAD=1) " +
                "to keep what does not fit in system memory (slower).");
        }

        Check(result, nameof(hipMalloc));
        var block = new HipDeviceBlock(pointer, capacity);
        lock (_pool)
        {
            _deviceBlocks.Add(block);                                      // freed by the dispose if still held then
        }

        return block;
    }

    // Called when the last reference is released, possibly from the finalizer thread, so it only touches the pool.
    public override void Return(Storage storage)
    {
        var s = (HipStorage)storage;
        long bytes;
        bool pinned;
        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // the dispose freed the block: nothing to keep
            }

            // Offload bookkeeping first (HipBackend.Moves.cs): a staged storage gives back its device copy and points at
            // its pinned block again, which is then the block to give back.
            ForgetLocked(s);
            bytes = BlockBytes(s.Capacity);
            pinned = s.Host is not null;
            if (s.Host is { } host)
            {
                PushHostBlockLocked(host);                                 // reused in stream order, as a device block
            }
            else if (s.Block is { } block)
            {
                PoolDeviceBlockLocked(block);
                s.Block = null;
            }
        }

        if (pinned)
        {
            _memory.Offloaded(-bytes);
        }
        else
        {
            _memory.Returned(bytes);
        }
    }

    // A device block back to the cache, or (freed while this thread records a graph) to the graph's blocks
    // (TakeCaptureBlocks); counted by the caller. Under the pool lock.
    private void PoolDeviceBlockLocked(HipDeviceBlock block)
    {
        if (_captureFree is { } recorded && Environment.CurrentManagedThreadId == _recordingThread)
        {
            recorded.Add(block);
            return;
        }

        int cls = SizeClasses.Below(block.Capacity);
        (_pool[cls] ??= new Stack<HipDeviceBlock>()).Push(block);
        IdleTrim.Returned(cls);                                            // its idle time from now (HipBackend.PoolIdle.cs)
    }

    protected override void Detach(Storage storage) =>
        (((HipStorage)storage).Pointer, ((HipStorage)storage).Block, ((HipStorage)storage).Host, ((HipStorage)storage).Home) = (0, null, null, null);

    protected override void Attach(Storage storage, Storage fresh)
    {
        var (s, f) = ((HipStorage)storage, (HipStorage)fresh);
        (s.Pointer, s.Capacity, s.Block, s.Host) = (f.Pointer, f.Capacity, f.Block, f.Host);   // the fresh storage object is dropped, its block kept
        lock (_pool)
        {
            if (_awayCount > 0 && _away.Holds(f))
            {
                RemoveAwayLocked(f);
                AddAwayLocked(s);
            }
            else if (s.OffloadPriority > OffloadPriority.Hot && s.Host is null && !s.DeviceOnly)
            {
                _cold.Add(s);
            }
        }
    }

    public override MemoryUsage GetMemoryUsage() => _memory.Usage;

    public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

    /// <summary>Frees every cached block, after the work queued earlier (which may still use one) has finished.</summary>
    public override void ReleaseCachedMemory()
    {
        if (IsDisposed)
        {
            return;                                                        // nothing is cached once disposed
        }

        if (Volatile.Read(ref _recordingThread) != 0)
        {
            return;                                                        // recording a graph: no wait and no free until it ends
        }

        MakeCurrent();
        WaitStream();
        lock (_pool)
        {
            foreach (var bucket in _pool)
            {
                while (bucket is { Count: > 0 })
                {
                    var block = bucket.Pop();
                    Check(GiveToDriver(block.Pointer, BlockBytes(block.Capacity)), nameof(hipFree));
                    _deviceBlocks.Remove(block);
                    _memory.Freed(BlockBytes(block.Capacity));
                }
            }

            FreeHostPoolLocked();                                          // the pooled pinned blocks too (HipBackend.Offload.cs)
        }
    }

    public override void Upload(ReadOnlySpan<float> source, Storage destination)
    {
        if (source.IsEmpty)
        {
            return;
        }

        RefuseRecording("an upload");
        using var operation = EnterOperation();                            // addresses read until the copy is queued (the move guard)
        using var use = UseStream();
        using var copy = StreamGate.HostCopy();                            // one pageable copy on the device at a time (HipStreamGate)
        MakeCurrent();
        fixed (float* p = source)
        {
            Check(hipMemcpyAsync((void*)P(destination), p, (nuint)source.Length * sizeof(float), MemcpyHostToDevice, _stream), nameof(hipMemcpyAsync));
            WaitStream();                                                               // the span is not ours after return
        }
    }

    public override void Download(Storage source, Span<float> destination) => DownloadRange(source, 0, destination);

    public override void DownloadRange(Storage source, int offset, Span<float> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        RefuseRecording("a download (a read of device memory on the host)");
        using var operation = EnterOperation();                            // addresses read until the copy is queued (the move guard)
        using var use = UseStream();
        using var copy = StreamGate.HostCopy();                            // one pageable copy on the device at a time (HipStreamGate)
        MakeCurrent();
        fixed (float* p = destination)
        {
            Check(hipMemcpyAsync(p, (void*)(P(source) + (ulong)offset * sizeof(float)), (nuint)destination.Length * sizeof(float), MemcpyDeviceToHost, _stream),
                nameof(hipMemcpyAsync));
            WaitStream();
        }
    }

    public override void FillKernel(Storage y, int n, float value)
    {
        if (n > 0)
        {
            using var use = UseStream();
            MakeCurrent();
            Check(hipMemsetD32Async(P(y), BitConverter.SingleToInt32Bits(value), (nuint)n, _stream), nameof(hipMemsetD32Async));
        }
    }

    public override void Copy(Storage x, Storage y, int n)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        long bytes = CopiedBytes(x, y, n);                                 // n values: a typed storage's stored bytes
        if (bytes < 0)
        {
            // One type's values written in another's: on the device for the pairs its kernels take (HipBackend.Convert.cs),
            // else the host's.
            if (!ConvertCopy(x, y, n))
            {
                base.Copy(x, y, n);
            }

            return;
        }

        if (n > 0 && !ReferenceEquals(x, y))
        {
            using var use = UseStream();
            MakeCurrent();
            Check(hipMemcpyAsync((void*)P(y), (void*)P(x), (nuint)bytes, MemcpyDeviceToDevice, _stream), nameof(hipMemcpyAsync));
        }
    }

    protected override void Copy2DOnDevice(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        // A strided copy is one 2-D copy on the device; an adding one (narrow's and concatenation's gradients), one within a
        // storage and one with a pitch narrower than a row run on copy2d_f32 (HipBackend.Shapes.cs), as CUDA's do, or the
        // host fallback where the kernel cannot take them.
        if (accumulate || ReferenceEquals(src, dst) || srcStride < cols || dstStride < cols)
        {
            if (!Copy2DKernel(src, srcOffset, srcStride, dst, dstOffset, dstStride, rows, cols, accumulate))
            {
                base.Copy2DOnDevice(src, srcOffset, srcStride, dst, dstOffset, dstStride, rows, cols, accumulate);
            }

            return;
        }

        if (rows > 0 && cols > 0)
        {
            using var use = UseStream();
            MakeCurrent();
            Check(hipMemcpy2DAsync((void*)(P(dst) + (ulong)dstOffset * sizeof(float)), (nuint)dstStride * sizeof(float),
                (void*)(P(src) + (ulong)srcOffset * sizeof(float)), (nuint)srcStride * sizeof(float),
                (nuint)cols * sizeof(float), (nuint)rows, MemcpyDeviceToDevice, _stream), nameof(hipMemcpy2DAsync));
        }
    }

    public override void Synchronize()
    {
        MakeCurrent();
        WaitStream();
    }

    /// <summary>
    /// Whether waits for the stream poll it (hipStreamQuery in a spin that yields, never sleeps) instead of the runtime's
    /// blocking hipStreamSynchronize, which may sleep in steps of the operating system's timer (about a millisecond on
    /// Windows) and so charge every upload, download and drain that much however little work was queued. Polling keeps a
    /// core busy while it waits. IDRAK_HIP_WAIT=block or poll; poll by default where the runtime has hipStreamQuery.
    /// </summary>
    internal static bool PollWaits { get; set; } = Environment.GetEnvironmentVariable("IDRAK_HIP_WAIT") is not "block";

    // Waits until the stream's work is done (PollWaits says how); refused on a thread recording a graph (another waits
    // at the stream gate for the recording to end first).
    private void WaitStream()
    {
        RefuseRecording("a wait for the stream (a synchronize)");
        using var use = UseStream();
        if (PollWaits && hipStreamQuery != null)
        {
            var spin = new SpinWait();
            int result;
            while ((result = hipStreamQuery(_stream)) == ErrorNotReady)
            {
                spin.SpinOnce(sleep1Threshold: -1);                              // yields, never Sleep(1)
            }

            Check(result, nameof(hipStreamQuery));
            return;
        }

        Check(hipStreamSynchronize(_stream), nameof(hipStreamSynchronize));
    }

    // The commit share of this HIP device's memory (Backend.DeviceCommitShare): a block of the probe's bytes taken from the
    // runtime alone (hipMalloc, outside the pool), the process's commit read around it.
    protected override double MeasureCommitShare()
    {
        MakeCurrent();
        ulong pointer = 0;
        return CommitShareOf(CommitProbeBytes, () =>
        {
            ulong taken;
            bool ok = TakeFromDriver(&taken, CommitProbeBytes) == Success;
            pointer = taken;
            return ok;
        }, () => GiveToDriver(pointer, CommitProbeBytes));
    }

    long? IMemoryReport.ReportReserve() => MemoryReserve;

    long? IMemoryReport.ReportFreeMemory()
    {
        MakeCurrent();
        nuint free, total;
        return hipMemGetInfo(&free, &total) == Success ? (long)free : null;
    }

    // What the driver reports free plus the blocks the pool keeps, less the reserve this backend keeps free (as on CUDA).
    long? IMemoryReport.ReportAvailableMemory()
    {
        MakeCurrent();
        nuint free, total;
        if (hipMemGetInfo(&free, &total) != Success)
        {
            return null;
        }

        return Math.Max(0, (long)free + _memory.Usage.Cached - MemoryReserve);
    }

    private static ulong P(Storage s)
    {
        var storage = (HipStorage)s;
        if (CheckAddressReads && !((HipBackend)storage.Backend).HoldsAddresses)
        {
            throw new InvalidOperationException("A storage's address was read outside an operation or a move: a move on another thread may give its block up before the work using it is queued.");
        }

        ulong pointer = storage.Pointer;
        return pointer != 0 ? pointer : throw new InvalidOperationException("The storage was evicted (its memory was given back) and not restored.");
    }

    /// <summary>
    /// Tests: every address read must come from inside an operation or a move (the move guard, which offloading turns on),
    /// else it throws, naming the path that misses its scope (as CUDA's).
    /// </summary>
    internal static bool CheckAddressReads;
}

