// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

internal sealed class HipStorage(HipBackend backend, ulong pointer, int length, int capacity) : Storage(backend, length)
{
    public ulong Pointer = pointer;                                     // 0 while evicted (Backend.Evict)

    // The floats its block holds: the length, or more when a longer cached block served it (HipBackend.TakeCached).
    public int Capacity = capacity;
}

/// <summary>
/// A GPU driven through the HIP runtime (the graphics driver's on Windows, ROCm's runtime library on Linux; no part of
/// the HIP SDK): the third backend family after CUDA and Vulkan, started from the minimum backend. Memory, uploads,
/// downloads, copies and fills run on the device, and so do the row and element-wise operations, on Idrak's own GCN
/// kernels (HipBackend.Kernels.cs, .Rows.cs, .Pointwise.cs); every other operation takes the host fallback
/// (<see cref="HostCall"/>) until its kernel lands, so every model runs from the start. All work goes on one stream; uploads and downloads wait for it, so their host memory is never read or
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

    // Freed blocks by length, reused before new memory is asked for (as on the other GPUs: a training loop stops
    // calling hipMalloc after its first step).
    private readonly Dictionary<int, Stack<ulong>> _pool = [];

    // Lengths with cached blocks, for best-fit reuse when no block of the exact length is cached (as the CUDA pool).
    private readonly PoolSizes _poolSizes = new();

    // A cached block up to this fraction longer than a request (of at least BestFitMinimum floats) may serve it.
    private const int BestFitSlack = 4;                                          // 1 / 4: at most 25% longer
    private const int BestFitMinimum = 1024;

    /// <summary>A device the probe found: its runtime ordinal and what it reports.</summary>
    internal sealed record HipDevice(int RuntimeOrdinal, HipDeviceLimits Limits, int RuntimeVersion, int DriverVersion);

    // A separate backend of the device (a simulated cluster's devices carved from one GPU): its own stream, pool
    // and cap. HIP has no host offloading, so the cap is hard.
    internal static HipBackend CreateSeparate(int ordinal, SeparateBackendOptions options) => CreateSeparate(Probe.Value.Devices[ordinal], options);

    // The same on a device given (a test's, which answers the runtime's calls itself).
    internal static HipBackend CreateSeparate(HipDevice device, SeparateBackendOptions options) => new(device, options);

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
        _device = device;
        MakeCurrent();
        IntPtr stream;
        Check(hipStreamCreate(&stream), nameof(hipStreamCreate));
        _stream = stream;
        var limits = device.Limits;
        string architecture = limits.Architecture.Length > 0 ? $", {limits.Architecture.Split(':')[0]}" : "";
        Name = $"{limits.Name} ({limits.TotalMemory / (1024 * 1024)} MiB, {limits.ComputeUnits} compute units{architecture}, "
               + $"{limits.WarpSize}-lane wavefronts, HIP {FormatVersion(device.RuntimeVersion)})";
        long? cap = separate?.MemoryLimit;
        if (separate is not null)
        {
            Name = $"{separate.Name}: {Name}";
        }

        string named = $"hip:{Ordinal}";
        _memory = new MemoryAccountant(() => cap ?? ComputeResources.GpuMemoryLimitOf(named), separate?.Name ?? named);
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

    public override BackendCapabilities Capabilities => field ??= CapabilitiesOf(DeviceLimits,
        KernelsSettingReason(Environment.GetEnvironmentVariable(KernelsVariable)) is null && DeviceLimits.Problem() is null
        && TargetUnavailable(Name, DeviceLimits.Architecture, out _, out _) is null);

    /// <summary>
    /// The largest head size the attention kernels take on a device of these <paramref name="limits"/>: none where a block may
    /// not have their local memory (the layers then compose the attention on the device).
    /// </summary>
    internal static int DecodedHeadDim(HipDeviceLimits limits) => GcnKernels.AttentionLdsBytes <= limits.SharedMemoryPerBlock ? GcnKernels.AttentionMaxDim : 0;

    /// <summary>The largest head size whose attention and its gradient both run on the kernels (<see cref="DecodedHeadDim"/>).</summary>
    internal static int TrainedHeadDim(HipDeviceLimits limits) => GcnKernels.AttentionBackwardLdsBytes <= limits.SharedMemoryPerBlock ? DecodedHeadDim(limits) : 0;

    /// <summary>
    /// What the kernels do on a device of these <paramref name="limits"/>, each said here: nothing is taken over from the
    /// CPU's capabilities, which would claim for this device what only the CPU's code does.
    /// <paramref name="writesKernels"/>: whether GCN code can be written for the device while it runs.
    /// </summary>
    internal static BackendCapabilities CapabilitiesOf(HipDeviceLimits limits, bool writesKernels)
    {
        // Within the CPU's limits for a cache and a prompt, so the two devices' layers take the same path.
        int trained = TrainedHeadDim(limits);
        var cpu = Device.Cpu.Backend.Capabilities;
        return new()
        {
            FewRows = GcnKernels.GemvRows,
            DecodeAttentionHeadDim = Math.Min(cpu.DecodeAttentionHeadDim, DecodedHeadDim(limits)),
            TiledAttentionHeadDim = Math.Min(cpu.TiledAttentionHeadDim, trained),
            SpanAttentionHeadDim = trained,
            StridedInputs = new HashSet<Operation>(),                           // no kernel here reads strides (nor copies them)
            IndexType = ElementType.Int32,                                      // indices, token ids and offsets
            // Weights and caches kept in a type's own blocks run on kernels written from the type's description
            // (HipBackend.Stored.cs); a type without one is expanded at load.
            StoresDecodedFormats = writesKernels,
            NativeTypes = [ElementType.Float32],                                // no 16-bit product is built in GCN yet: auto picks float32
            NativeReport = "the HIP kernels compute float32 (no 16-bit products are built in GCN yet)",
            DefaultValueTypes = [ElementType.Float32],                          // what the kernels, and the host fallback, read, write and sum in
            DefaultSumTypes = [ElementType.Float32],
            ValueTypes = new Dictionary<Operation, IReadOnlyList<ElementType>> { [Ops.ConvertElements] = DeviceConversions.Types },   // its conversion kernels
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

    /// <summary>Memory kept free on this GPU (ComputeResources.GpuMemoryReserve, else a sixteenth of it, at least 256 MiB, as on CUDA).</summary>
    private long MemoryReserve => ComputeResources.GpuMemoryReserve ?? Math.Max(256L << 20, _device.Limits.TotalMemory / 16);

    public override Storage Allocate(int length, bool zeroed)
    {
        ulong pointer = TakeBlock(length, out int capacity);
        if (zeroed && length > 0)
        {
            Check(hipMemsetD32Async(pointer, 0, (nuint)length, _stream), nameof(hipMemsetD32Async));
        }

        return new HipStorage(this, pointer, length, capacity);
    }

    // The address of a block of at least `length` floats, `capacity` of them: a cached one, else new device memory.
    private ulong TakeBlock(int length, out int capacity)
    {
        MakeCurrent();
        long bytes = BlockBytes(length);
        bool releaseCache = _memory.MustReleaseCacheFor(bytes);              // throws when over the in-use limit
        ulong pointer = 0;
        capacity = length;
        lock (_pool)
        {
            if (TakeCached(length, out capacity) is var cached && cached != 0)
            {
                pointer = cached;
                _memory.Reused(BlockBytes(capacity));
            }
        }

        if (pointer == 0)
        {
            if (releaseCache)
            {
                FreeCached(_memory.Excess(bytes));
            }

            pointer = AllocateDevice(bytes);
            _memory.Allocated(bytes);
        }

        return pointer;
    }

    /// <summary>
    /// A block of the pool that one operation writes and reads within the work it queues (a split product's partial sums):
    /// its address until it is disposed, when the pool takes it back; work queued later, which may get the same block, runs
    /// after it. It is no <see cref="Storage"/>, so an operation of every decoding step makes no object for it.
    /// </summary>
    private readonly ref struct ScratchBlock(HipBackend owner, ulong address, int capacity)
    {
        /// <summary>The block's address; 0 where none was taken (the default).</summary>
        public ulong Address => address;

        public void Dispose()
        {
            if (address != 0)
            {
                owner.ReturnBlock(address, capacity);
            }
        }
    }

    // A block of at least `length` floats, what it holds unknown, for a `using`.
    private ScratchBlock Scratch(int length)
    {
        ulong address = TakeBlock(length, out int capacity);
        return new ScratchBlock(this, address, capacity);
    }

    // A cached block for `length` floats: the exact length, else the smallest cached length at most 25% longer (varying
    // shapes then reuse blocks instead of caching one of every length); 0 when none. Under the pool lock.
    private ulong TakeCached(int length, out int capacity)
    {
        capacity = length;
        if (!_pool.TryGetValue(length, out var bucket) || bucket.Count == 0)
        {
            if (length < BestFitMinimum || length == int.MaxValue || _poolSizes.Count == 0)
            {
                return 0;
            }

            int fitting = _poolSizes.Smallest(length + 1, (int)Math.Min(int.MaxValue, (long)length + length / BestFitSlack));
            if (fitting == 0)
            {
                return 0;
            }

            capacity = fitting;
            bucket = _pool[capacity];
        }

        ulong pointer = bucket.Pop();
        if (bucket.Count == 0)
        {
            _poolSizes.Remove(capacity);
        }

        return pointer;
    }

    // New device memory; a block fits when the GPU keeps MemoryReserve free afterwards. Full: give back the cache and
    // what unreachable tensors hold, and try once more.
    private ulong AllocateDevice(long bytes)
    {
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
                // As many cached blocks as are missing; not enough: every one, and what unreachable tensors hold.
                nuint left, all;
                long missing = hipMemGetInfo(&left, &all) == Success ? bytes + MemoryReserve - (long)left : bytes;
                if (FreeCached(missing) >= missing && Fits() && hipMalloc(&pointer, (nuint)bytes) == Success)
                {
                    result = Success;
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
            nuint free = 0, total = 0;
            hipMemGetInfo(&free, &total);
            throw new ResourceLimitExceededException(
                $"{Name} is out of memory: {bytes:N0} more bytes needed, {free:N0} of {total:N0} free with {MemoryReserve:N0} kept in reserve " +
                $"({_memory.Usage}). Use smaller batches or shorter sequences.") { RequestedBytes = bytes };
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
        ReturnBlock(s.Pointer, s.Capacity);
    }

    private void ReturnBlock(ulong pointer, int capacity)
    {
        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // the dispose freed the block: nothing to keep
            }

            if (pointer != 0)
            {
                if (!_pool.TryGetValue(capacity, out var bucket))
                {
                    _pool[capacity] = bucket = new Stack<ulong>();
                }

                bucket.Push(pointer);
                _poolSizes.Add(capacity);
            }
        }

        _memory.Returned(BlockBytes(capacity));
    }

    protected override void Detach(Storage storage) => ((HipStorage)storage).Pointer = 0;

    protected override void Attach(Storage storage, Storage fresh) =>
        (((HipStorage)storage).Pointer, ((HipStorage)storage).Capacity) = (((HipStorage)fresh).Pointer, ((HipStorage)fresh).Capacity);

    public override MemoryUsage GetMemoryUsage() => _memory.Usage;

    public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

    /// <summary>Frees every cached block, after the work queued earlier (which may still use one) has finished.</summary>
    public override void ReleaseCachedMemory()
    {
        if (IsDisposed)
        {
            return;                                                        // nothing is cached once disposed
        }

        MakeCurrent();
        WaitStream();
        lock (_pool)
        {
            foreach (var (length, bucket) in _pool)
            {
                while (bucket.Count > 0)
                {
                    ulong pointer = bucket.Pop();
                    Check(hipFree(pointer), nameof(hipFree));
                    _deviceBlocks.Remove(pointer);
                    _memory.Freed(BlockBytes(length));
                }
            }

            _poolSizes.Clear();
        }
    }

    // Gives cached blocks back to the driver until `missing` bytes are free there, the largest first (PoolSizes.Largest); the
    // bytes given back.
    private long FreeCached(long missing)
    {
        if (missing <= 0 || IsDisposed)
        {
            return 0;
        }

        MakeCurrent();
        WaitStream();
        long freed = 0;
        lock (_pool)
        {
            while (freed < missing && _poolSizes.Largest is var size and > 0)
            {
                var bucket = _pool[size];
                ulong pointer = bucket.Pop();
                if (bucket.Count == 0)
                {
                    _poolSizes.Remove(size);
                }

                Check(hipFree(pointer), nameof(hipFree));
                _deviceBlocks.Remove(pointer);
                _memory.Freed(BlockBytes(size));
                freed += BlockBytes(size);
            }
        }

        return freed;
    }

    public override void Upload(ReadOnlySpan<float> source, Storage destination)
    {
        if (source.IsEmpty)
        {
            return;
        }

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
            MakeCurrent();
            Check(hipMemsetD32Async(P(y), BitConverter.SingleToInt32Bits(value), (nuint)n, _stream), nameof(hipMemsetD32Async));
        }
    }

    public override void Copy(Storage x, Storage y, int n)
    {
        if (n > 0 && !ReferenceEquals(x, y))
        {
            MakeCurrent();
            Check(hipMemcpyAsync((void*)P(y), (void*)P(x), (nuint)n * sizeof(float), MemcpyDeviceToDevice, _stream), nameof(hipMemcpyAsync));
        }
    }

    public override void Copy2D(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        // A strided copy is one 2-D copy on the device; an adding one (narrow's and concatenation's gradients), one within a
        // storage and one with a pitch narrower than a row run on copy2d_f32 (HipBackend.Shapes.cs), as CUDA's do, or the
        // host fallback where the kernel cannot take them.
        if (accumulate || ReferenceEquals(src, dst) || srcStride < cols || dstStride < cols)
        {
            if (!Copy2DKernel(src, srcOffset, srcStride, dst, dstOffset, dstStride, rows, cols, accumulate))
            {
                base.Copy2D(src, srcOffset, srcStride, dst, dstOffset, dstStride, rows, cols, accumulate);
            }

            return;
        }

        if (rows > 0 && cols > 0)
        {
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

    // Waits until the stream's work is done (PollWaits says how).
    private void WaitStream()
    {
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

    void IMemoryReport.StartPeak() => _memory.MarkPeak();

    long? IMemoryReport.PeakSinceStart() => _memory.PeakSinceMark;

    long? IMemoryReport.FreeMemory()
    {
        MakeCurrent();
        nuint free, total;
        return hipMemGetInfo(&free, &total) == Success ? (long)free : null;
    }

    // What the driver reports free plus the blocks the pool keeps, less the reserve this backend keeps free (as on CUDA).
    long? IMemoryReport.AvailableMemory()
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
        ulong pointer = ((HipStorage)s).Pointer;
        return pointer != 0 ? pointer
            : BringBack(s) ? ((HipStorage)s).Pointer : throw new InvalidOperationException("The storage was evicted (its memory was given back) and not restored.");
    }
}

/// <summary>
/// HIP devices: listed (a plain test run covers them), never the default unless IDRAK_HIP_DEFAULT=1 opts in, and then
/// after CUDA (registered first, ranked higher) and before Vulkan, discrete GPUs before integrated ones as reported.
/// </summary>
internal sealed class HipProvider : ISeparableDeviceProvider
{
    public string Name => "hip";

    public string Summary => "GPUs through the HIP runtime (the graphics driver's; Idrak's own GCN kernels)";

    public string Display => "HIP";

    public DeviceType Type => DeviceType.Hip;

    public int Count => HipBackend.DeviceCount;

    public string? UnavailableReason => HipBackend.UnavailableReason;

    public Backend Create(int ordinal) => HipBackend.Get(ordinal);

    public Backend CreateSeparate(int ordinal, SeparateBackendOptions options) => HipBackend.CreateSeparate(ordinal, options);

    public bool IsStarted(int ordinal) => HipBackend.IsInitialized(ordinal);

    public Guid? DeviceUuid(int ordinal) => (uint)ordinal < (uint)Count ? HipBackend.Limits(ordinal).Uuid : null;

    // Untested on real hardware so far, and most operations still take the host fallback: by name or by opting in.
    public int? DefaultRank(int ordinal) => Environment.GetEnvironmentVariable("IDRAK_HIP_DEFAULT") != "1" ? null
        : HipBackend.Limits(ordinal).Integrated ? 45 : 60;

    public string? Note(int ordinal) =>
        DefaultRank(ordinal) is null ? "not the default device (IDRAK_HIP_DEFAULT=1 to prefer it)" : null;
}
