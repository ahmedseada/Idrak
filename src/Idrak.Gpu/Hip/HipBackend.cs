// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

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

    // Offloading (HipBackend.Moves.cs; Storage's OffloadPriority and KeepOnHost), under the pool lock: whether it never
    // leaves device memory (AllocateDeviceOnly); while staged, the pinned block it lives in (Pointer then on a device copy:
    // HipBackend.Staging.cs); its background copy under way; and its places in the backend's cold, away, prefetched and
    // lookup table sets (HipStorageSet; −1: none).
    public bool DeviceOnly;
    public HipHostBlock? Home;
    public (ulong Pointer, int Capacity, HipBackend.PrefetchBatch Batch)? PrefetchCopy;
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
    private readonly Stack<(ulong Pointer, int Capacity)>?[] _pool = new Stack<(ulong Pointer, int Capacity)>?[SizeClasses.Count];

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

    // Device blocks this backend took from the runtime (hipMalloc), in use or cached: what a dispose frees. Touched only
    // when the runtime allocates or frees (never on a pool hit), under the pool lock.
    private readonly HashSet<ulong> _deviceBlocks = [];

    // Kernels loaded alone (LoadGcn) that own their module, unloaded when the backend is disposed if their owner has not.
    private readonly List<GcnFunction> _ownedFunctions = [];

    protected override bool LivesForProcess => !_separate;

    private HipBackend(HipDevice device, SeparateBackendOptions? separate = null)
    {
        _separate = separate is not null;
        _offload = separate?.Offload;
        _device = device;
        MakeCurrent();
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
    };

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

    /// <summary>Memory kept free on this HIP device (ComputeResources.GpuMemoryReserve, else a sixteenth of it, at least 256 MiB, as on CUDA).</summary>
    private long MemoryReserve => ComputeResources.GpuMemoryReserve ?? Math.Max(256L << 20, _device.Limits.TotalMemory / 16);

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

        ulong pointer = 0;
        int capacity = length;
        lock (_pool)
        {
            if (RecordingHere && TakeRecorded(length, out capacity) is var recorded && recorded != 0)
            {
                pointer = recorded;                                        // freed earlier in this recording: stream order keeps the uses apart
                _memory.Reused(BlockBytes(capacity));
            }
            else if (TakeCached(length, out capacity) is var cached && cached != 0)
            {
                pointer = cached;
                _memory.Reused(BlockBytes(capacity));
            }
        }

        if (pointer == 0)
        {
            if (releaseCache && Volatile.Read(ref _recordingThread) == 0)
            {
                ReleaseCachedMemory();
            }

            pointer = AllocateDevice(bytes, spill: !deviceOnly && HostOffload, tablesPlaced, out bool placeTables);
            if (placeTables)
            {
                return null;                                               // the lookup tables leave first
            }

            if (pointer == 0)
            {
                return AllocateHost(length, zeroed);                        // the device is full: pinned system memory
            }

            _memory.Allocated(bytes);
            capacity = made;
        }

        if (zeroed && length > 0)
        {
            using var use = UseStream();
            Check(hipMemsetD32Async(pointer, 0, (nuint)length, _stream), nameof(hipMemsetD32Async));
        }

        return new HipStorage(this, pointer, length, capacity);
    }

    // A block freed earlier in the recording for `length` floats (the exact length, else the smallest at most 25% longer),
    // taken out of the recording's list; 0 when none. Under the pool lock.
    private ulong TakeRecorded(int length, out int capacity)
    {
        capacity = length;
        int best = -1;
        long most = (long)length + (length >= BestFitMinimum ? length / BestFitSlack : 0);
        if (_captureFree is not { } free)
        {
            return 0;                                                      // the recording is ending: its blocks are the graph's now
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
            return 0;
        }

        (ulong pointer, capacity) = free[best];
        free.RemoveAt(best);
        return pointer;
    }

    // A cached block for `length` floats: one of its length's size class (SizeClasses: varying shapes then reuse blocks
    // instead of caching one of every length), its capacity at least that class's size; 0 when none. Under the pool lock.
    private ulong TakeCached(int length, out int capacity)
    {
        capacity = length;
        if (_pool[SizeClasses.Of(length)] is not { Count: > 0 } cached)
        {
            return 0;
        }

        (ulong pointer, capacity) = cached.Pop();
        return pointer;
    }

    // A new block's floats for `length`: its size class's size (SizeClasses: at most an eighth more), within an int.
    private static int ClassCapacity(int length) => (int)Math.Min(SizeClasses.Size(SizeClasses.Of(length)), int.MaxValue);

    // New device memory; a block fits when the HIP device keeps MemoryReserve free afterwards. Full: give back the cache and
    // what unreachable tensors hold, and try once more; then 0 with `placeTables` where lookup tables on the device could
    // leave it first (not tried yet), else 0 where the caller may `spill` to system memory, else the failure.
    private ulong AllocateDevice(long bytes, bool spill, bool tablesPlaced, out bool placeTables)
    {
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

            result = Fits() ? hipMalloc(&pointer, (nuint)bytes) : ErrorOutOfMemory;
        }

        if (result == ErrorOutOfMemory)
        {
            if (!tablesPlaced && Volatile.Read(ref _lookupTableCount) > 0 && Volatile.Read(ref _recordingThread) == 0)
            {
                placeTables = true;                                        // lookup tables to system memory for good, then again
                return 0;
            }

            if (spill)
            {
                return 0;
            }

            nuint free = 0, total = 0;
            hipMemGetInfo(&free, &total);
            throw new ResourceLimitExceededException(
                $"{Name} is out of memory: {bytes:N0} more bytes needed, {free:N0} of {total:N0} free with {MemoryReserve:N0} kept in reserve " +
                $"({_memory.Usage}). Use smaller batches or shorter sequences, or set ComputeResources.OffloadToHostMemory (IDRAK_OFFLOAD=1) " +
                "to keep what does not fit in system memory (slower).");
        }

        Check(result, nameof(hipMalloc));
        lock (_pool)
        {
            _deviceBlocks.Add(pointer);                                    // freed by the dispose if still held then
        }

        return pointer;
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
            else if (s.Pointer != 0)
            {
                PoolDeviceBlockLocked(s.Pointer, s.Capacity);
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
    private void PoolDeviceBlockLocked(ulong pointer, int capacity)
    {
        if (_captureFree is { } recorded && Environment.CurrentManagedThreadId == _recordingThread)
        {
            recorded.Add((pointer, capacity));
            return;
        }

        (_pool[SizeClasses.Below(capacity)] ??= new Stack<(ulong Pointer, int Capacity)>()).Push((pointer, capacity));
    }

    protected override void Detach(Storage storage) =>
        (((HipStorage)storage).Pointer, ((HipStorage)storage).Host, ((HipStorage)storage).Home) = (0, null, null);

    protected override void Attach(Storage storage, Storage fresh)
    {
        var (s, f) = ((HipStorage)storage, (HipStorage)fresh);
        (s.Pointer, s.Capacity, s.Host) = (f.Pointer, f.Capacity, f.Host);   // the fresh storage object is dropped, its block kept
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
                    var (pointer, capacity) = bucket.Pop();
                    Check(hipFree(pointer), nameof(hipFree));
                    _deviceBlocks.Remove(pointer);
                    _memory.Freed(BlockBytes(capacity));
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

