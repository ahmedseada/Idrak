// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

internal sealed class CudaStorage(CudaBackend backend, ulong pointer, int length, int capacity) : Storage(backend, length)
{
    public ulong Pointer = pointer;                                     // 0 while evicted (Backend.Evict)

    /// <summary>
    /// While a copy of an offloaded storage is staged on the GPU (see CudaBackend.Offload.cs): the system-memory block it
    /// lives in, with <see cref="Pointer"/> on the GPU copy; 0 otherwise.
    /// </summary>
    public ulong Home;

    /// <summary>Floats in the block of <see cref="Home"/>.</summary>
    public int HomeCapacity;

    /// <summary>Floats in the device block (at least <see cref="Storage.Length"/>: a cached block a little larger may be reused).</summary>
    public int Capacity = capacity;

    /// <summary>
    /// Where the words hold stored values the block-scaled float4 lane reads (CudaBackend.Float4.cs): the base scale code
    /// checked when they were uploaded whole (their scales within the kind's UE4M3 below it), else −1 (not checked, a part
    /// written since, or scales the kind does not hold).
    /// </summary>
    public int Float4Base = -1;

    public CudaStorage(CudaBackend backend, ulong pointer, int length) : this(backend, pointer, length, length)
    {
    }
}

/// <summary>
/// CUDA implementation. Memory comes from a caching allocator (freed blocks are kept per size
/// and reused, so a training loop stops calling cuMemAlloc after its first iteration), and all
/// kernels are the PTX from <see cref="PtxKernels"/>, launched on the default stream.
/// </summary>
internal sealed unsafe partial class CudaBackend : Backend, IKernelProfiler, IMemoryReport
{
    private static readonly Lazy<(int Count, string Reason)> Probe = new(ProbeDriver);
    private static readonly Lazy<CudaBackend>[] Instances = CreateInstances();

    [ThreadStatic]
    private static IntPtr t_currentContext;

    private readonly IntPtr _context;

    /// <summary>
    /// All work runs on this (blocking) stream rather than the legacy default stream, because only work on an
    /// explicit stream can be recorded into a CUDA Graph. Synchronous copies on the legacy stream still order
    /// correctly with it.
    /// </summary>
    private readonly IntPtr _stream;

    /// <summary>Non-null while a graph is being recorded: blocks freed during capture, owned by the graph.</summary>
    private Dictionary<int, Stack<ulong>>? _captureFree;

    /// <summary>
    /// Work on the stream (launches, copies, allocation, synchronization) holds this for reading; recording a graph
    /// holds it for writing from BeginCapture to EndCapture. Recording captures everything issued on the stream, and
    /// the driver refuses synchronous copies and synchronization while it records, so other threads wait until the
    /// recording ends rather than landing in the graph or failing. The recording thread's own work still goes through.
    /// One gate for every backend of the device (<see cref="CreateSeparate"/>: a simulated cluster's ranks carved from one
    /// GPU): they share the device's primary context, whose synchronous copies and synchronization wait on every blocking
    /// stream in it, so another rank's download while one rank records fails both (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
    /// _UNSUPPORTED) unless it waits for the recording too.
    /// </summary>
    private readonly ReaderWriterLockSlim _streamGate;

    // The stream gate of each device (by ordinal), shared by its backends.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<int, ReaderWriterLockSlim> StreamGates = new();

    /// <summary>Managed thread id of the thread recording a graph (0 when none).</summary>
    private int _captureThread;

    private StreamUse UseStream()
    {
        _streamGate.EnterReadLock();
        return new StreamUse(_streamGate);
    }

    private readonly struct StreamUse(ReaderWriterLockSlim gate) : IDisposable
    {
        public void Dispose() => gate.ExitReadLock();
    }
    private readonly Dictionary<int, Stack<ulong>> _pool = [];

    // Sizes with cached blocks, for best-fit reuse when no block of the exact size is cached.
    private readonly PoolSizes _poolSizes = new();

    // A cached block up to this fraction larger than a request (of at least BestFitMinimum floats) may serve it.
    private const int BestFitSlack = 4;                                          // 1 / 4: at most 25% larger
    private const int BestFitMinimum = 1024;
    private readonly MemoryAccountant _memory;
    private readonly int _multiprocessors;
    private readonly long _totalMemory;

    /// <summary>Memory kept free on this GPU (ComputeResources.GpuMemoryReserve, else a sixteenth of it, at least 256 MiB).</summary>
    internal long MemoryReserve => ComputeResources.GpuMemoryReserve ?? Math.Max(256L << 20, _totalMemory / 16);

    /// <summary>Memory kept free when offloaded tensors come back (ComputeResources.OffloadReturnHeadroom, else an eighth, at least 256 MiB).</summary>
    internal long ReturnHeadroom => ComputeResources.OffloadReturnHeadroom ?? Math.Max(256L << 20, _totalMemory / 8);
    private readonly int _computeMajor, _computeMinor;
    private readonly string _deviceName;
    private readonly int _driverVersion;                                         // the CUDA version the driver supports (13000 = 13.0)

    // What the device reports, and the kernel shapes derived from it (CudaDeviceLimits.cs).
    private readonly CudaDeviceLimits _limits;
    private readonly KernelShapes _shapes;

    /// <summary>What this GPU reports about itself (tests and diagnostics).</summary>
    internal CudaDeviceLimits Limits => _limits;

    /// <summary>The kernel shapes generated for this GPU (tests and diagnostics).</summary>
    internal KernelShapes Shapes => _shapes;

    // Dynamic shared memory of the next launch on this thread (consumed by Launch).
    [ThreadStatic]
    private static uint t_sharedBytes;

    // Whether the next launch on this thread is cooperative (cuLaunchCooperativeKernel: every block resident at once;
    // consumed by Launch).
    [ThreadStatic]
    private static bool t_cooperative;

    // Whether the next launch on this thread waits for the kernel before it to end, though its kernel is a programmatic
    // dependent's (a measured choice: IndependentLane; consumed by Launch).
    [ThreadStatic]
    private static bool t_independent;

    // Kernel times per name while GpuProfiler runs (null otherwise); matrix products are keyed by kernel and shape.
    private Dictionary<string, (long Calls, long Ticks, double Flops)>? _profile;
    private (IntPtr Start, IntPtr End) _profileEvents;

    [ThreadStatic]
    private static string? _profileLabel;

    [ThreadStatic]
    private static double _profileFlops;

    void IKernelProfiler.StartProfile() => _profile = [];

    Dictionary<string, (long Calls, long Ticks, double Flops)> IKernelProfiler.StopProfile()
    {
        var profile = _profile ?? [];
        _profile = null;
        return profile;
    }

    public override BackendCapabilities Capabilities { get; } = new()
    {
        FewRows = PtxKernels.GemvRows,
        DecodeAttentionHeadDim = PtxKernels.DecodeMaxDim,
        TiledAttentionHeadDim = PtxKernels.FlashMaxDim,
        SpanAttentionHeadDim = PtxKernels.FlashMaxDim,                     // set from the device's limits (SpanHeadDim) once they are read
    };

    // Why kernels declaring PTX `target` (".target sm_NN") do not load here, or null when they can: the compute capability
    // the device reports is below the one the target names. The comparison is between what the device reports and what
    // the kernels declare, never a list of cards; a target that does not read as "sm_" and digits is left to the driver.
    private string? BelowTarget(ReadOnlySpan<char> target)
    {
        int needed = PtxKernels.TargetNumber(target);
        return needed >= 0 && _computeMajor * 10 + _computeMinor < needed
            ? $"the device reports compute capability {_computeMajor}.{_computeMinor}; the kernels declare {target.ToString()}"
            : null;
    }

    // Kernel name and declared parameter count per loaded function: a launch with the wrong number of arguments
    // would make the driver read past the argument array (CUDA_ERROR_INVALID_VALUE or silent garbage). Read on every
    // launch without a lock: a frozen map, replaced whole (never changed) after each module load (AddSignatures).
    private volatile FrozenDictionary<IntPtr, (string Name, int Parameters)> _signatures = FrozenDictionary<IntPtr, (string Name, int Parameters)>.Empty;

    // Writers of _signatures (module loads, rare): each copies the current map with its kernels added and publishes it.
    private readonly object _signaturesLock = new();

    // Adds a loaded module's kernels to _signatures: one new frozen map, published once its entries are all in.
    private void AddSignatures(IEnumerable<KeyValuePair<IntPtr, (string Name, int Parameters)>> added)
    {
        lock (_signaturesLock)
        {
            var next = new Dictionary<IntPtr, (string Name, int Parameters)>(_signatures);
            foreach (var (function, signature) in added)
            {
                next[function] = signature;
            }

            _signatures = next.ToFrozenDictionary();
        }
    }

    // The functions launched as programmatic dependents (their modules loaded as PtxKernels.Dependent gives them: every
    // kernel waits for the kernels before it at griddepcontrol.wait), read on every launch like _signatures.
    private volatile FrozenSet<IntPtr> _dependents = FrozenSet<IntPtr>.Empty;

    private void AddDependents(IEnumerable<IntPtr> added)
    {
        lock (_signaturesLock)
        {
            _dependents = _dependents.Concat(added).ToFrozenSet();
        }
    }

    // Whether this device launches the library's kernels as programmatic dependents: compute 9.0 and later have
    // griddepcontrol (a kernel's launch and its blocks' start overlap the last blocks of the kernel before it); without it
    // (an older device, or IDRAK_CUDA_HIDE=pdl) each kernel starts once the one before has ended, as before part eight.
    private bool DependentLaunches => (_limits.Features & CudaFeatures.DependentLaunch) != 0;

    // Loads one of the library's modules at the PTX ISA and target of this driver and device (CudaDeviceLimits.PtxVersion,
    // Target), as a programmatic dependent's where the device launches them so (`dependent`). A text the driver does not
    // compile so falls back, never fails there: the same without the dependent launch, then the text as it is written
    // (its own declared ISA and target, the least it needs); each fallback is kept in KernelPaths.
    private IntPtr LoadLibraryModule(string ptx, string what, out bool dependent)
    {
        dependent = false;
        string? failed = null;
        if (_limits.PlainOnly)
        {
            // IDRAK_CUDA_HIDE=plain: a driver that compiles only the plain texts, as written (every fallback runs).
            if (PtxKernels.DeclaredVersionNumber(ptx) > 60 || PtxKernels.TargetNumber(PtxKernels.DeclaredTarget(ptx)) > 50)
            {
                throw new CudaException($"{PtxKernels.DeclaredVersion(ptx)} {PtxKernels.DeclaredTarget(ptx).ToString()} is not plain ({CudaDeviceLimits.HideVariable}: plain)");
            }

            KeepPath($"{what}: as written ({PtxKernels.DeclaredVersion(ptx)}, {PtxKernels.DeclaredTarget(ptx).ToString()}; {CudaDeviceLimits.HideVariable}: plain)");
            return LoadModule(ptx, what);
        }

        if (DependentLaunches)
        {
            try
            {
                var module = LoadModule(PtxKernels.Retarget(PtxKernels.Dependent(ptx), _limits.PtxVersion, _limits.Target), what);
                dependent = true;
                return module;
            }
            catch (CudaException e)
            {
                failed = e.Message;                                      // the text without the dependent launch below
            }
        }

        try
        {
            var module = LoadModule(PtxKernels.Retarget(ptx, _limits.PtxVersion, _limits.Target), what);
            if (failed is not null)
            {
                KeepPath($"{what}: launched one after another (its dependent text did not load: {Short(failed)})");
                KeepFailure($"{what}: its dependent text did not load: {Short(failed)}");
            }

            return module;
        }
        catch (CudaException e)
        {
            var declared = PtxKernels.DeclaredTarget(ptx).ToString();
            if (PtxKernels.DeclaredVersionNumber(ptx) > _limits.PtxVersion || PtxKernels.TargetNumber(declared) > _limits.ComputeCapability)
            {
                // What the driver or device the backend runs as (IDRAK_CUDA_HIDE) would refuse, refused here too.
                throw new CudaException($"{what}: it declares {PtxKernels.DeclaredVersion(ptx)} and {declared}; the driver takes PTX "
                                        + $"{CudaDeviceLimits.Dotted(_limits.PtxVersion)}, the device compute {CudaDeviceLimits.Dotted(_limits.ComputeCapability)}: {e.Message}");
            }

            var module = LoadModule(ptx, what);                          // as written: throws where even that does not load
            KeepPath($"{what}: loaded as written ({PtxKernels.DeclaredVersion(ptx)}, {declared}); PTX {CudaDeviceLimits.Dotted(_limits.PtxVersion)} sm_{_limits.Target} did not: {Short(e.Message)}");
            KeepFailure($"{what}: its text at PTX {CudaDeviceLimits.Dotted(_limits.PtxVersion)} sm_{_limits.Target} did not load: {Short(e.Message)}");
            return module;
        }

        static string Short(string message) => message.Length > 200 ? message[..200] + "..." : message;
    }

    // What the kernels run as: the PTX ISA, target and features, then each module that fell back to a plainer text.
    private readonly List<string> _paths = [];

    private void KeepPath(string line)
    {
        lock (_paths)
        {
            if (!_paths.Contains(line))
            {
                _paths.Add(line);
            }
        }
    }

    /// <summary>
    /// What this device's kernels run as (the proof records it): the driver's PTX ISA and the one the modules declare, their
    /// target, the features they use (and what IDRAK_CUDA_HIDE took away), then each module that loaded a plainer text.
    /// </summary>
    public override IReadOnlyList<string> KernelPaths
    {
        get
        {
            string header = $"PTX {CudaDeviceLimits.Dotted(_limits.PtxVersion)} (the driver's {CudaDeviceLimits.Dotted(_limits.DriverPtxVersion)}), target sm_{_limits.Target}{(_limits.SpecificTarget is { } specific ? $" ({specific} for the architecture's own instructions)" : "")}, "
                            + $"compute {CudaDeviceLimits.Dotted(_limits.ComputeCapability)}; features: {CudaDeviceLimits.NamesOf(_limits.Features)}"
                            + (_limits.Lowered is { } lowered ? $" ({CudaDeviceLimits.HideVariable}: {lowered})" : "");
            lock (_paths)
            {
                return [header, .. _paths];
            }
        }
    }

    // The modules that did not load for a reason the limits do not give (KernelFailures): a text the driver and the target
    // it runs as should take, refused, with no IDRAK_CUDA_HIDE setting behind it.
    private readonly List<string> _failures = [];

    public override IReadOnlyList<string> KernelFailures
    {
        get
        {
            lock (_failures)
            {
                return [.. _failures];
            }
        }
    }

    // Keeps a module's failure to load (KernelFailures), except where IDRAK_CUDA_HIDE's "plain" refuses every text but the
    // plain ones on purpose (its fallbacks are the setting's point). A module generated for a lowered device's features
    // should load there as on the device itself: its failure is kept.
    private void KeepFailure(string line)
    {
        if (_limits.PlainOnly)
        {
            return;
        }

        lock (_failures)
        {
            if (!_failures.Contains(line))
            {
                _failures.Add(line);
            }
        }
    }

    private readonly IntPtr _fill, _affine, _axpy, _mulAdd, _add, _sub, _mul, _clipFactor;
    private readonly IntPtr _sigmoid, _tanh, _relu, _square, _abs;
    private readonly IntPtr _sigmoidBwd, _tanhBwd, _reluBwd, _squareBwd, _absBwd, _dropout;
    private readonly IntPtr _addRowVec, _addScalar, _sumRows, _sum, _sgdMomentum, _adam, _matmul;

    // The device's ordinal among the driver's (cuda:N), which its own backend's part of each type's plan is kept by.
    private readonly int _ordinal;

    // The driver's handle of this device (cuDeviceGet).
    private readonly int _deviceHandle;

    // A separate backend of the device (plan 23: a simulated cluster's devices carved from one GPU): its own stream, pool
    // and cap on the device's primary context.
    internal static CudaBackend CreateSeparate(int ordinal, SeparateBackendOptions options) => new(ordinal, options);

    // Whether allocations past the limit go to pinned host memory: this backend's own choice, else the process's.
    private bool Offloading => _offload ?? ComputeResources.OffloadToHostMemory;

    private readonly bool? _offload;

    // Whether this is a separate backend (CreateSeparate), which its caller disposes; the device's own lives for the process.
    private readonly bool _separate;

    // Every module this backend loaded (main, tensor-core, span and plug-in), unloaded when it is disposed.
    private readonly List<IntPtr> _modules = [];

    // Device blocks this backend took from the driver itself (cuMemAlloc, outside chunks), in use or cached: what a dispose
    // frees besides the chunks. Touched only when the driver allocates or frees (never on a pool hit), under the pool lock.
    private readonly HashSet<ulong> _deviceBlocks = [];

    // Graphs recorded on this backend and not destroyed yet (their executable and graph), destroyed when it is disposed.
    private readonly HashSet<(IntPtr Executable, IntPtr Graph)> _graphHandles = [];

    protected override bool LivesForProcess => !_separate;

    private CudaBackend(int ordinal, SeparateBackendOptions? separate = null)
    {
        _separate = separate is not null;
        _ordinal = ordinal;
        _offload = separate?.Offload;
        _streamGate = StreamGates.GetOrAdd(ordinal, static _ => new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion));
        Check(cuDeviceGet(out int device, ordinal), nameof(cuDeviceGet));
        _deviceHandle = device;
        Check(cuDevicePrimaryCtxRetain(out _context, device), nameof(cuDevicePrimaryCtxRetain));
        MakeCurrent();

        // The stack every thread the device can run at once is given (ComputeResources.GpuStackBytes): none by default,
        // since the driver raises it for any kernel that needs more and the library's kernels need none. A value the
        // driver refuses leaves its own.
        cuCtxSetLimit(LimitStackSize, (nuint)Math.Max(0, ComputeResources.GpuStackBytes ?? 0));
        Check(cuStreamCreate(out _stream, 0), nameof(cuStreamCreate));

        byte* name = stackalloc byte[256];
        Check(cuDeviceGetName(name, 256, device), nameof(cuDeviceGetName));
        Check(cuDeviceTotalMem(out nuint memory, device), nameof(cuDeviceTotalMem));
        _totalMemory = (long)memory;
        Check(cuDeviceGetAttribute(out _multiprocessors, AttributeMultiprocessorCount, device), nameof(cuDeviceGetAttribute));
        // Kernel shapes from what the device reports (KernelShapes); the main module is generated for them. The compute
        // capability every gate reads is the limits' (IDRAK_CUDA_COMPUTE may lower it: as a lower device runs).
        _limits = CudaDeviceLimits.Read(device, (long)memory);
        (_computeMajor, _computeMinor) = (_limits.ComputeMajor, _limits.ComputeMinor);
        Capabilities = Capabilities with { SpanAttentionHeadDim = SpanHeadDim(_limits) };   // the span kernels this device holds
        _shapes = KernelShapes.Derive(_limits, out string? unsupported)
                  ?? throw new CudaException($"{Marshal.PtrToStringAnsi((IntPtr)name)} cannot run the Idrak kernels: {unsupported}.");
        // The CUDA version the installed driver supports (13000 = 13.0), not the driver's own release number.
        string cuda = cuDriverGetVersion(out int version) == 0 ? $", CUDA {version / 1000}.{version % 1000 / 10} driver" : "";
        _driverVersion = cuda.Length > 0 ? version : 0;
        _deviceName = Marshal.PtrToStringAnsi((IntPtr)name) ?? "";
        Name = $"{_deviceName} ({memory / (1024 * 1024)} MiB, {_multiprocessors} SMs, compute {_limits.ReportedCapability / 10}.{_limits.ReportedCapability % 10}{cuda}"
               + (_limits.Lowered is { } lowered ? $"; run {lowered})" : ")");
        long? cap = separate?.MemoryLimit;
        _memory = new MemoryAccountant(() => cap ?? ComputeResources.GpuMemoryLimit, separate?.Name ?? $"cuda:{ordinal}");
        if (separate is not null)
        {
            Name = $"{separate.Name}: {Name}";
        }

        IntPtr module = LoadLibraryModule(PtxKernels.SourceFor(_shapes), "the Idrak kernels", out bool dependentModule);
        var signatures = new List<KeyValuePair<IntPtr, (string Name, int Parameters)>>();
        IntPtr Fn(string kernel)
        {
            byte[] bytes = Encoding.ASCII.GetBytes(kernel + "\0");
            fixed (byte* p = bytes)
            {
                Check(cuModuleGetFunction(out IntPtr function, module, p), $"cuModuleGetFunction({kernel})");
                signatures.Add(new(function, (kernel, PtxKernels.ParameterCounts[kernel])));
                return function;
            }
        }

        _fill = Fn("fill_f32");
        _affine = Fn("affine_f32");
        _clipFactor = Fn("clip_factor_f32");
        _axpy = Fn("axpy_f32");
        _mulAdd = Fn("muladd_f32");
        _add = Fn("add_f32");
        _sub = Fn("sub_f32");
        _mul = Fn("mul_f32");
        _sigmoid = Fn("sigmoid_f32");
        _tanh = Fn("tanh_f32");
        _relu = Fn("relu_f32");
        _square = Fn("square_f32");
        _abs = Fn("abs_f32");
        _sigmoidBwd = Fn("sigmoid_bwd_f32");
        _tanhBwd = Fn("tanh_bwd_f32");
        _reluBwd = Fn("relu_bwd_f32");
        _squareBwd = Fn("square_bwd_f32");
        _absBwd = Fn("abs_bwd_f32");
        _dropout = Fn("dropout_f32");
        _addRowVec = Fn("add_rowvec_f32");
        _addScalar = Fn("add_scalar_f32");
        _sumRows = Fn("sum_rows_f32");
        _sum = Fn("sum_f32");
        _sgdMomentum = Fn("sgd_momentum_f32");
        _adam = Fn("adam_f32");
        _matmul = Fn("matmul_f32");
        _kernels = PtxKernels.AdvancedNames.Concat(PtxKernels.DecodingNames).Concat(PtxKernels.DecoderNames).Concat(PtxKernels.RowNames).Concat(PtxKernels.ConvolutionNames).Concat(PtxKernels.ResamplingNames).Concat(PtxKernels.CtcNames).Concat(PtxKernels.RecurrentNames).Concat(PtxKernels.PointwiseNames).Concat(PtxKernels.RoutingNames).Append("add_dropout_f32").ToDictionary(k => k, Fn);
        AddSignatures(signatures);                                  // the main module's kernels, before the first launch
        if (dependentModule)
        {
            AddDependents(signatures.Select(loaded => loaded.Key));
        }

        CtcOptIn();
        SequenceBarrier();
    }

    public static int DeviceCount => Probe.Value.Count;

    public static string UnavailableReason => Probe.Value.Reason;

    public override string Kind => "cuda";

    public override string Name { get; }

    public override BackendHardware Hardware => new()
    {
        MemoryBytes = Limits.MemoryBytes,
        ComputeUnits = Limits.Multiprocessors,
        SubgroupSize = Limits.WarpSize,
        KernelWidth = Shapes.BlockSize,
        Driver = TuningIdentity.Driver,
    };

    public static CudaBackend Get(int ordinal) => Instances[ordinal].Value;

    public static bool IsInitialized(int ordinal) => Instances[ordinal].IsValueCreated;

    private static readonly Lazy<Guid?[]> Uuids = new(() =>
    {
        var uuids = new Guid?[DeviceCount];
        byte* bytes = stackalloc byte[16];
        for (int i = 0; i < uuids.Length; i++)
        {
            if (cuDeviceGet(out int device, i) == 0 && cuDeviceGetUuid(bytes, device) == 0)
            {
                uuids[i] = new Guid(new ReadOnlySpan<byte>(bytes, 16));
            }
        }

        return uuids;
    });

    /// <summary>
    /// Device <paramref name="ordinal"/>'s UUID (null when the driver does not report it), read without creating a context:
    /// other APIs report the same UUID for the same GPU (Vulkan's deviceUUID), so a device two providers reach is found.
    /// </summary>
    public static Guid? DeviceUuid(int ordinal)
    {
        try
        {
            return (uint)ordinal < (uint)DeviceCount ? Uuids.Value[ordinal] : null;
        }
        catch (EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>
    /// What the driver reports of device <paramref name="ordinal"/> without a context (cuDeviceGetName, cuDeviceTotalMem,
    /// cuDriverGetVersion): its name, its memory and the CUDA version the driver supports; empty values where it reports none.
    /// </summary>
    internal static (string Name, long? MemoryBytes, string? Driver) Probed(int ordinal)
    {
        if ((uint)ordinal >= (uint)DeviceCount || cuDeviceGet(out int device, ordinal) != 0)
        {
            return ("", null, null);
        }

        byte* name = stackalloc byte[256];
        string text = cuDeviceGetName(name, 256, device) == 0 ? Marshal.PtrToStringAnsi((IntPtr)name) ?? "" : "";
        long? memory = cuDeviceTotalMem(out nuint bytes, device) == 0 ? (long)bytes : null;
        string? driver = cuDriverGetVersion(out int version) == 0
            ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"CUDA {version / 1000}.{version % 1000 / 10} driver") : null;
        return (text, memory, driver);
    }

    private static (int, string) ProbeDriver()
    {
        if (Environment.GetEnvironmentVariable("IDRAK_DISABLE_CUDA") is "1" or "true")
        {
            return (0, "disabled by the IDRAK_DISABLE_CUDA environment variable");
        }

        if (!TryLoad(out string reason))
        {
            return (0, reason);
        }

        using var quiet = DeviceException.Handled();                     // a failed probe is a reason the backend reports, not an error
        try
        {
            int result = cuInit(0);
            if (result != 0)
            {
                return (0, $"cuInit failed with error {result} (no usable NVIDIA GPU?)");
            }

            Check(cuDeviceGetCount(out int count), nameof(cuDeviceGetCount));
            return count > 0 ? (count, "") : (0, "the NVIDIA driver reports no CUDA devices");
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or CudaException)
        {
            return (0, ex.Message);
        }
    }

    private static Lazy<CudaBackend>[] CreateInstances()
    {
        int count = DeviceCount;
        var instances = new Lazy<CudaBackend>[count];
        for (int i = 0; i < count; i++)
        {
            int ordinal = i;
            instances[i] = new Lazy<CudaBackend>(() => new CudaBackend(ordinal));
        }

        return instances;
    }

    // A type's product kernels all prefer one split of each SM's L1 and shared memory (`percent` of it shared memory, the
    // type's own: CudaBackend.Typed.cs, Carveout): a kernel launched as a programmatic dependent starts on SMs that still
    // hold the kernel before it, in that kernel's split, and with each kernel in a split of its own (the driver's choice,
    // by its shared memory) a product's time hung on the product before it: Q4_K's 1x6144->2048 reading its weights where
    // they lie ran far slower right after the staged gate/up group than after itself, the staged one likewise right
    // after the direct group, and no measurement of one kernel could say what the step would run. In one split a
    // product takes the same time after any other. The short kernels between them (norms, attention, the activation)
    // keep the driver's split: their blocks fit beside either (all in the most shared memory, IQ1_S's step ran slower).
    // A hint the driver may refuse (an older device).
    private static void OneCarveout(IntPtr function, int percent) => _ = cuFuncSetAttribute(function, FunctionAttributePreferredSharedMemoryCarveout, percent);

    // Loads a module and keeps it for the dispose (LoadImage does the loading).
    private IntPtr LoadModule(string ptx, string what = "the Idrak kernels")
    {
        IntPtr module = LoadImage(ptx, what);
        lock (_modules)
        {
            _modules.Add(module);
        }

        return module;
    }

    private static IntPtr LoadImage(string ptx, string what)
    {
        const int LogSize = 16 * 1024;
        byte[] image = Encoding.ASCII.GetBytes(ptx + "\0");
        byte[] errors = new byte[LogSize];                                // the JIT's error log: too large for the stack
        int* options = stackalloc int[] { JitErrorLogBuffer, JitErrorLogBufferSizeBytes };
        fixed (byte* p = image, log = errors)
        {
            void** values = stackalloc void*[] { log, (void*)LogSize };
            int result = cuModuleLoadDataEx(out IntPtr module, p, 2, options, values);
            if (result != 0)
            {
                string details = Marshal.PtrToStringAnsi((IntPtr)log) ?? "";
                throw new CudaException($"The CUDA driver could not JIT-compile {what} (error {result}). {details}");
            }

            return module;
        }
    }

    /// <summary>
    /// Binds this device's context to the calling thread (cheap no-op when already bound); throws, naming the backend, once
    /// it was disposed: every call that reaches the device comes through here.
    /// </summary>
    private void MakeCurrent()
    {
        ThrowIfDisposed();
        Bind();
    }

    // Binds the context without the disposed check (the dispose itself).
    private void Bind()
    {
        if (t_currentContext != _context)
        {
            Check(cuCtxSetCurrent(_context), nameof(cuCtxSetCurrent));
            t_currentContext = _context;
        }
    }

    public override Storage Allocate(int length, bool zeroed)
    {
        bool placed = false;
        while (true)
        {
            if (TryAllocate(length, zeroed, placed) is { } storage)
            {
                return storage;
            }

            // The device is full with lookup tables on it: they leave it for good, then the allocation again. Outside the
            // stream gate, so the placement waits for other threads' operations (the move guard); while this thread still holds
            // the gate or measures, it runs only if no other thread is inside an operation.
            placed = true;
            PlaceLookupTables(wait: !_streamGate.IsReadLockHeld && !_streamGate.IsWriteLockHeld && !_measuring.IsHeldByCurrentThread);
        }
    }

    // A block for `length` floats, or null when the device is full and lookup tables could leave it (not tried yet).
    private CudaStorage? TryAllocate(int length, bool zeroed, bool tablesPlaced)
    {
        MakeCurrent();
        using var use = UseStream();
        long bytes = BlockBytes(length);
        bool releaseCache;
        try
        {
            releaseCache = _memory.MustReleaseCacheFor(bytes);     // throws when over the in-use limit
        }
        catch (ResourceLimitExceededException) when (!tablesPlaced && Volatile.Read(ref _lookupTableCount) > 0)
        {
            return null;                                           // the lookup tables leave first; then the limit again
        }
        catch (ResourceLimitExceededException) when (Offloading)
        {
            return AllocateHost(length, zeroed);
        }

        ulong pointer = 0;
        int capacity = length;
        lock (_pool)
        {
            if (_captureFree is not null && _captureFree.TryGetValue(length, out var captured) && captured.Count > 0)
            {
                // Reuse a block freed earlier in this capture: stream order keeps the recorded uses apart.
                pointer = captured.Pop();
                if (_hostBlocks.ContainsKey(pointer))
                {
                    _memory.Offloaded(bytes);
                    if (zeroed && length > 0)
                    {
                        Check(cuMemsetD32Async(pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
                    }

                    var host = new CudaStorage(this, pointer, length, capacity);
                    AddAwayLocked(host);
                    return host;
                }

                _memory.Reused(bytes);
            }
            else if (TakeCached(length, out capacity) is var cached && cached != 0)
            {
                pointer = cached;
                _memory.Reused(BlockBytes(capacity));
            }
        }

        if (pointer == 0)
        {
            if (releaseCache && _captureFree is null)
            {
                ReleaseCachedMemory();
            }

            if (Chunked(bytes) && ChunkTake(bytes, out int chunkCapacity) is var chunkBlock && chunkBlock != 0)
            {
                (pointer, capacity) = (chunkBlock, chunkCapacity);              // a long-lived block in a shared chunk
                _memory.Reused(BlockBytes(capacity));
            }
            else if (_chunkBlocks.Count > 0 && Chunkable(bytes) && ChunkRoom(bytes, out int roomCapacity) is var room && room != 0)
            {
                (pointer, capacity) = (room, roomCapacity);                     // a chunk's free room before new memory
                _memory.Reused(BlockBytes(capacity));
            }
            else
            {
                ulong last = 0;
                int lastCapacity = 0;
                try
                {
                    pointer = AllocateDevice(length, tablesPlaced, out bool placeTables);
                    if (placeTables)
                    {
                        return null;                                        // the lookup tables leave first
                    }
                }
                catch (ResourceLimitExceededException)
                {
                    last = ChunkRoom(bytes, out lastCapacity);             // the chunks' free room: the last place a block fits
                    if (last == 0)
                    {
                        throw;
                    }
                }

                if (last == 0 && pointer == 0)
                {
                    last = ChunkRoom(bytes, out lastCapacity);
                }

                if (last != 0)
                {
                    (pointer, capacity) = (last, lastCapacity);
                    _memory.Reused(BlockBytes(capacity));
                }
                else if (pointer == 0)
                {
                    return AllocateHost(length, zeroed);
                }
                else
                {
                    _memory.Allocated(bytes);
                }
            }
        }

        if (zeroed && length > 0)
        {
            Check(cuMemsetD32Async(pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
        }

        return new CudaStorage(this, pointer, length, capacity);
    }

    // A cached block for `length` floats: the exact size, else the smallest cached size at most 25% larger (varying
    // shapes, e.g. prompt lengths, then reuse blocks instead of caching one of every size). Called under the pool lock.
    private ulong TakeCached(int length, out int capacity)
    {
        capacity = length;
        if (!_pool.TryGetValue(length, out var bucket) || bucket.Count == 0)
        {
            if (length < BestFitMinimum || _poolSizes.Count == 0)
            {
                return 0;
            }

            // The smallest size in range (0 when none).
            int fitting = _poolSizes.Smallest(length + 1, length + length / BestFitSlack);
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

    // New GPU memory, or 0 when the GPU is full and offloading is on (the caller then uses system memory). A block
    // "fits" when the GPU keeps MemoryReserve free afterwards, so the driver never pages GPU
    // memory out on its own.
    private ulong AllocateDevice(int length, bool tablesPlaced, out bool placeTables)
    {
        placeTables = false;
        nuint bytes = (nuint)BlockBytes(length);
        bool Fits() => cuMemGetInfo(out nuint free, out _) != 0 || (long)free - (long)bytes >= MemoryReserve;
        int result = ErrorOutOfMemory;
        ulong pointer = 0;
        for (int attempt = 0; attempt < 3 && result == ErrorOutOfMemory; attempt++)
        {
            if (attempt == 2)
            {
                // Still full: lookup tables (LookupTablePlacement.Automatic) go to system memory for good, where kernels read
                // the few rows a lookup needs in place. The caller places them outside the stream gate, then tries again.
                placeTables = !tablesPlaced && Volatile.Read(ref _lookupTableCount) > 0;
                break;
            }
            else if (attempt == 1)
            {
                // While a graph is recorded nothing may wait for the stream or free a block (the driver ends the capture
                // with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED): the recording fails as out of memory and its step runs
                // as an ordinary one.
                if (_captureFree is not null)
                {
                    break;
                }

                // Give back cached blocks and anything held only by unreachable tensors, then retry once.
                GC.Collect();
                GC.WaitForPendingFinalizers();
                ReleaseCachedMemory();
            }

            result = Fits() ? cuMemAlloc(out pointer, bytes) : ErrorOutOfMemory;
        }

        if (result == ErrorOutOfMemory)
        {
            if (placeTables)
            {
                return 0;
            }

            if (Offloading)
            {
                return 0;
            }

            cuMemGetInfo(out nuint free, out nuint total);
            var usage = _memory.Usage;
            long other = Math.Max(0, (long)total - (long)free - usage.InUse - usage.Cached);
            throw new ResourceLimitExceededException(
                $"{Name} is out of memory: {bytes:N0} more bytes needed, {free:N0} of {total:N0} free with {MemoryReserve:N0} kept in reserve " +
                $"({usage}; {other:N0} held outside the library: the driver's context and kernels, other programs). Use smaller batches or shorter sequences, or set ComputeResources.OffloadToHostMemory (IDRAK_OFFLOAD=1) " +
                "to keep what does not fit in system memory (slower).");
        }

        Check(result, nameof(cuMemAlloc));
        lock (_pool)
        {
            _deviceBlocks.Add(pointer);                                    // freed by the dispose if still held then
        }

        return pointer;
    }

    // Pinned system memory the GPU reads and writes over PCIe, addressed by the kernels like GPU memory (unified
    // addressing): used when the GPU is full and ComputeResources.OffloadToHostMemory is on.
    private CudaStorage AllocateHost(int length, bool zeroed)
    {
        ulong pointer = 0;
        lock (_pool)
        {
            if (_hostPool.TryGetValue(length, out var bucket) && bucket.Count > 0)
            {
                pointer = bucket.Pop();
            }
        }

        if (pointer == 0)
        {
            Check(cuMemHostAlloc(out IntPtr host, (nuint)BlockBytes(length), HostAllocPortable | HostAllocDeviceMap), nameof(cuMemHostAlloc));
            Check(cuMemHostGetDevicePointer(out pointer, host, 0), nameof(cuMemHostGetDevicePointer));
            lock (_pool)
            {
                _hostBlocks[pointer] = host;
            }
        }

        _memory.Offloaded(BlockBytes(length));
        if (zeroed && length > 0)
        {
            Check(cuMemsetD32Async(pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
        }

        var storage = new CudaStorage(this, pointer, length, length);
        lock (_pool)
        {
            AddAwayLocked(storage);
            _spilled += BlockBytes(length);                                // made room for at the next Rebalance (cold first)
        }

        return storage;
    }

    // System-memory blocks by device address (to their host address), and the unused ones by size.
    private readonly Dictionary<ulong, IntPtr> _hostBlocks = [];
    private readonly Dictionary<int, Stack<ulong>> _hostPool = [];

    private static long BlockBytes(int length) => (long)Math.Max(length, 1) * sizeof(float);

    public override MemoryUsage GetMemoryUsage() => _memory.Usage;

    public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

    /// <summary>Frees every cached (currently unused) device block back to the driver.</summary>
    public override void ReleaseCachedMemory()
    {
        if (IsDisposed)
        {
            return;                                                        // nothing is cached once disposed
        }

        // With the work stream held: another thread's recording ends first (a synchronize issued during it would end the
        // recording with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED and fail here); the recording thread's own call returns.
        MakeCurrent();
        using var use = UseStream();
        if (_captureFree is not null)
        {
            return;                                                        // recording a graph: no wait and no free until it ends
        }

        // A cached block was released by the host, but kernels queued earlier may still read or write it: wait for
        // them before the memory goes back to the driver.
        Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));
        lock (_pool)
        {
            foreach (var (length, bucket) in _pool)
            {
                while (bucket.Count > 0)
                {
                    ulong pointer = bucket.Pop();
                    if (!ChunkRelease(pointer))                            // a chunk's block goes back to its chunk
                    {
                        Check(cuMemFree(pointer), nameof(cuMemFree));
                        _deviceBlocks.Remove(pointer);
                        _memory.Freed(BlockBytes(length));
                    }
                }
            }

            _poolSizes.Clear();
            foreach (var (_, bucket) in _hostPool)
            {
                while (bucket.Count > 0)
                {
                    ulong pointer = bucket.Pop();
                    Check(cuMemFreeHost(_hostBlocks[pointer]), nameof(cuMemFreeHost));
                    _hostBlocks.Remove(pointer);
                }
            }
        }
    }

    // Gives the cached blocks at `pointers` back to the driver now (a chunk's block to its chunk), leaving the rest of the
    // cache: scratch used once whose sizes rarely come back. Not while a graph is recorded (its blocks are the graph's).
    private void FreeCachedBlocks(HashSet<ulong> pointers)
    {
        if (pointers.Count == 0)
        {
            return;
        }

        MakeCurrent();
        using var use = UseStream();                                       // as ReleaseCachedMemory: after another thread's recording
        if (_captureFree is not null)
        {
            return;
        }

        Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));  // kernels queued earlier may still use them
        lock (_pool)
        {
            foreach (var (length, bucket) in _pool)
            {
                if (!bucket.Any(pointers.Contains))
                {
                    continue;
                }

                var kept = bucket.Where(p => !pointers.Contains(p)).Reverse().ToArray();   // bottom first, as pushed
                foreach (ulong pointer in bucket.Where(pointers.Contains))
                {
                    if (!ChunkRelease(pointer))
                    {
                        Check(cuMemFree(pointer), nameof(cuMemFree));
                        _deviceBlocks.Remove(pointer);
                        _memory.Freed(BlockBytes(length));
                    }
                }

                bucket.Clear();
                foreach (ulong pointer in kept)
                {
                    bucket.Push(pointer);
                }

                if (bucket.Count == 0)
                {
                    _poolSizes.Remove(length);
                }
            }
        }
    }

    // Called when the last reference is released, possibly from the finalizer thread, so it only
    // touches the pool and never the driver.
    protected override void Detach(Storage storage) => (((CudaStorage)storage).Pointer, ((CudaStorage)storage).Home) = (0, 0);

    protected override void Attach(Storage storage, Storage fresh)
    {
        var (s, f) = ((CudaStorage)storage, (CudaStorage)fresh);
        (s.Pointer, s.Capacity) = (f.Pointer, f.Capacity);                // the fresh storage object is dropped, its block kept
        lock (_pool)
        {
            if (_awayCount > 0 && _away.Contains(f))
            {
                RemoveAwayLocked(f);
                AddAwayLocked(s);
            }
            else if (s.OffloadPriority > OffloadPriority.Hot)
            {
                _cold.Add(s);
            }
        }
    }

    public override void Return(Storage storage)
    {
        var s = (CudaStorage)storage;
        Interlocked.Increment(ref _returned);                              // (no launch before it runs again: Predecessor)
        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // the dispose freed the block: nothing to keep
            }

            if (_cold.Count > 0 || _awayCount > 0 || _prefetched.Count > 0 || _lookupTableCount > 0)
            {
                ForgetLocked(s);                                           // offload bookkeeping (CudaBackend.Offload.cs)
            }

            bool recording = _captureFree is not null && Environment.CurrentManagedThreadId == _captureThread;
            bool host = _hostBlocks.Count > 0 && _hostBlocks.ContainsKey(s.Pointer);
            if (host && recording)
            {
                // Freed while a graph is recorded: the graph owns it (see TakeCaptureBlocks).
                if (!_captureFree!.TryGetValue(s.Capacity, out var captured))
                {
                    _captureFree[s.Capacity] = captured = new Stack<ulong>();
                }

                captured.Push(s.Pointer);
                _memory.Offloaded(-BlockBytes(s.Capacity));
                return;
            }

            if (host)
            {
                PushHostBlockLocked(s.Pointer, s.Capacity);
                _memory.Offloaded(-BlockBytes(s.Capacity));
                return;
            }

            // While recording a graph, blocks the recording frees belong to the graph: returning them to the shared pool
            // would let unrelated tensors reuse memory the graph writes on every replay. (Other threads' blocks,
            // including the finalizer's, go back to the pool.)
            ReturnDeviceBlockLocked(s.Pointer, s.Capacity);
        }
    }

    public override void Upload(ReadOnlySpan<float> source, Storage destination)
    {
        NoteFloat4(source, destination);                                   // the float4 lane's check of stored weights (CudaBackend.Float4.cs)
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        if (TryUploadAsync(source, destination))
        {
            return;                                               // queued on the stream (see CudaBackend.Staging.cs)
        }

        fixed (float* p = source)
        {
            Check(cuMemcpyHtoD(P(destination), p, (nuint)source.Length * sizeof(float)), nameof(cuMemcpyHtoD));
        }
    }

    // Straight to the offset (plan 23, C8b: a gradient piece of a parameter cut across buckets, which went through a kept
    // bucket-sized scratch on the device before).
    public override void UploadRange(ReadOnlySpan<float> source, Storage destination, int offset)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if ((uint)offset > (uint)destination.Length || source.Length > destination.Length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"Floats {offset} to {offset + source.Length} of a storage of {destination.Length}.");
        }

        if (source.IsEmpty)
        {
            return;
        }

        if (destination is CudaStorage written)
        {
            written.Float4Base = -1;                                       // (a part written: the float4 lane's check no longer holds)
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        if (TryUploadAsync(source, destination, offset))
        {
            return;
        }

        fixed (float* p = source)
        {
            Check(cuMemcpyHtoD(P(destination) + ((ulong)offset * sizeof(float)), p, (nuint)source.Length * sizeof(float)), nameof(cuMemcpyHtoD));
        }
    }

    public override void Download(Storage source, Span<float> destination) => DownloadRange(source, 0, destination);

    public override void DownloadRange(Storage source, int offset, Span<float> destination)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        fixed (float* p = destination)
        {
            Check(cuMemcpyDtoH(p, P(source) + (ulong)offset * sizeof(float), (nuint)destination.Length * sizeof(float)), nameof(cuMemcpyDtoH));
        }
    }

    public override void FillKernel(Storage y, int n, float value) => Launch1D(_fill, n, P(y), F(value), U(n));

    public override void Copy(Storage x, Storage y, int n)
    {
        long bytes = CopiedBytes(x, y, n);                                 // n values: a typed storage's stored bytes
        CopiedFloat4(x, y, n);                                             // the float4 lane's check goes with a whole copy
        if (bytes < 0)
        {
            // One type's values written in another's: on the device where its kernel takes both types (CudaBackend.Convert.cs), else the host's.
            if (!ConvertCopy(x, y, n))
            {
                base.Copy(x, y, n);
            }

            return;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        Check(cuMemcpyDtoDAsync(P(y), P(x), (nuint)bytes, _stream), nameof(cuMemcpyDtoDAsync));
    }

    public override void UnaryKernel(UnaryOp op, Storage x, Storage y, int n)
    {
        IntPtr fn = op switch
        {
            UnaryOp.Sigmoid => _sigmoid,
            UnaryOp.Tanh => _tanh,
            UnaryOp.Relu => _relu,
            UnaryOp.Square => _square,
            UnaryOp.Abs => _abs,
            UnaryOp.Exp => _kernels["exp_f32"],
            UnaryOp.Log => _kernels["log_f32"],
            UnaryOp.Gelu => _kernels["gelu_f32"],
            UnaryOp.Sqrt => K("sqrt_f32"),
            UnaryOp.Sin => K("sin_f32"),
            UnaryOp.Cos => K("cos_f32"),
            UnaryOp.Silu => K("silu_f32"),
            UnaryOp.Sign => K("sign_f32"),
            UnaryOp.GeluErf => K("gelu_erf_f32"),
            _ => IntPtr.Zero,
        };
        if (fn == IntPtr.Zero)
        {
            base.UnaryKernel(op, x, y, n);                                         // no kernel yet: the host fallback
            return;
        }

        Launch1D(fn, n, P(x), P(y), U(n));
    }

    public override void UnaryBackwardKernel(UnaryOp op, Storage x, Storage y, Storage dy, Storage dx, int n)
    {
        if (op == UnaryOp.Sign)
        {
            return;                                                                 // sign's gradient is zero: dx stays as it is
        }

        IntPtr fn = op switch
        {
            UnaryOp.Sigmoid => _sigmoidBwd,
            UnaryOp.Tanh => _tanhBwd,
            UnaryOp.Relu => _reluBwd,
            UnaryOp.Square => _squareBwd,
            UnaryOp.Abs => _absBwd,
            UnaryOp.Exp => _kernels["exp_bwd_f32"],
            UnaryOp.Log => _kernels["log_bwd_f32"],
            UnaryOp.Gelu => _kernels["gelu_bwd_f32"],
            UnaryOp.Sqrt => K("sqrt_bwd_f32"),
            UnaryOp.Sin => K("sin_bwd_f32"),
            UnaryOp.Cos => K("cos_bwd_f32"),
            UnaryOp.Silu => K("silu_bwd_f32"),
            UnaryOp.GeluErf => K("gelu_erf_bwd_f32"),
            _ => IntPtr.Zero,
        };
        if (fn == IntPtr.Zero)
        {
            base.UnaryBackwardKernel(op, x, y, dy, dx, n);
            return;
        }

        Launch1D(fn, n, P(x), P(y), P(dy), P(dx), U(n));
    }

    public override void BinaryKernel(BinaryOp op, Storage a, Storage b, Storage c, int n)
    {
        IntPtr fn = op switch
        {
            BinaryOp.Add => _add,
            BinaryOp.Sub => _sub,
            BinaryOp.Mul => _mul,
            BinaryOp.Maximum => K("max_f32"),
            BinaryOp.Minimum => K("min_f32"),
            _ => IntPtr.Zero,
        };
        if (fn == IntPtr.Zero)
        {
            base.BinaryKernel(op, a, b, c, n);
            return;
        }

        Launch1D(fn, n, P(a), P(b), P(c), U(n));
    }

    public override void AffineKernel(Storage x, Storage y, int n, float alpha, float beta) => Launch1D(_affine, n, P(x), P(y), F(alpha), F(beta), U(n));

    public override void ClipFactorKernel(Storage sumSquares, Storage factor, float maxNorm) => Launch1D(_clipFactor, 1, P(sumSquares), P(factor), F(maxNorm), U(1));

    public override void AxpyKernel(Storage x, Storage y, int n, float alpha) => Launch1D(_axpy, n, P(x), P(y), F(alpha), U(n));

    public override void MulAddKernel(Storage a, Storage b, Storage c, int n) => Launch1D(_mulAdd, n, P(a), P(b), P(c), U(n));

    public override void AddRowVectorKernel(Storage a, Storage v, Storage c, int rows, int cols)
    {
        if (StoredRowVector(a, v, c, rows, cols, gelu: false))
        {
            return;                                                         // a bias kept as stored, read through its type
        }

        int n = rows * cols;
        Launch1D(_addRowVec, n, P(a), P(v), P(c), U(cols), U(n));
    }

    public override void SumRowsKernel(Storage x, Storage y, int rows, int cols)
    {
        if (rows >= 256)
        {
            SumColumns(x, 0, cols, y, rows, cols);                  // chunks of rows in parallel (a bias gradient)
            return;
        }

        Launch1D(_sumRows, cols, P(x), P(y), U(rows), U(cols));
    }

    // Blocks of the grid fixed by n (at most SumBlocks: any device filled, the grid-stride loop covers the rest), never by the
    // device's multiprocessors; one block stores the sum, several store theirs for sum_blocks_f32 to add in block order
    // (rule 86: the same bits on every run and card).
    public override void SumKernel(Storage x, Storage result, int n, float scale)
    {
        if (n == 0)
        {
            MakeCurrent();
            using (UseStream())
            {
                Check(cuMemsetD32Async(P(result), 0, 1, _stream), nameof(cuMemsetD32Async));
            }

            return;
        }

        int blocks = Math.Min((n + _shapes.BlockSize - 1) / _shapes.BlockSize, SumBlocks);
        if (blocks == 1)
        {
            Launch(_sum, 1, 1, (uint)_shapes.BlockSize, 1, P(x), P(result), P(result), U(n), F(scale));
            return;
        }

        var partials = Allocate(blocks, zeroed: false);
        try
        {
            Launch(_sum, (uint)blocks, 1, (uint)_shapes.BlockSize, 1, P(x), P(result), P(partials), U(n), F(scale));
            LaunchRows(K("sum_blocks_f32"), 1, P(partials), P(result), U(blocks), F(scale), U(0), U(1));
        }
        finally
        {
            partials.Release();                                                // reused in stream order
        }
    }

    // The most blocks a sum's first pass uses (a fixed number: rule 86).
    private const int SumBlocks = 1024;

    public override void AxpyAtKernel(Storage x, Storage y, int offset, float alpha) =>
        Launch1D(_addScalar, 1, P(x), P(y) + (ulong)offset * sizeof(float), F(alpha), U(1));

    public override void AddBroadcastScalarKernel(Storage s, Storage y, int n, float scale) => Launch1D(_addScalar, n, P(s), P(y), F(scale), U(n));

    public override void MatMulManyKernel(Storage a, int m, int k, ReadOnlySpan<(Storage Weight, Storage? Bias, Storage Output, int Columns)> products)
    {
        if (products.Length is 0 or > 3 || m > PtxKernels.GemvRows)
        {
            base.MatMulManyKernel(a, m, k, products);
            return;
        }

        // One launch for all of them: grid y picks the product (up to three), x covers the widest.
        Span<ulong> args = stackalloc ulong[3 + 4 * 3];
        args[0] = P(a);
        args[1] = U(m);
        args[2] = U(k);
        int widest = 0;
        for (int j = 0; j < 3; j++)
        {
            var (weight, bias, output, columns) = products[Math.Min(j, products.Length - 1)];
            bool used = j < products.Length;
            args[3 + 4 * j] = P(weight);
            args[4 + 4 * j] = bias is null ? 0UL : P(bias);
            args[5 + 4 * j] = P(output);
            args[6 + 4 * j] = used ? U(columns) : 0UL;
            widest = Math.Max(widest, used ? columns : 0);
        }

        Launch(K("gemv_multi_f32"), (uint)((widest + 31) / 32), (uint)products.Length, 1, PtxKernels.GemvThreads, 1, args);
    }

    // Row groups of GemvRows one few-row launch takes (grid y).
    private const int FewRowGroups = 2;

    public override void BatchedMatMulKernel(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        if (m == 0 || n == 0 || batch == 0)
        {
            return;
        }

        if (StoredProduct(a, b, c, batch, m, n, k, transA, transB, beta))
        {
            return;                                                         // a B kept as stored, read through its type
        }

        const int T = PtxKernels.Tile;
        int maxGridZ = _limits.MaxGridZ > 0 ? _limits.MaxGridZ : 65535;           // as reported (65535 on every CUDA GPU so far)

        // Rows beyond the grid's y limit (a Conv2d's im2col product has N·OH·OW rows: 7.8 million for 10,000 MNIST images)
        // run in row blocks below, each at most MaxGridY tiles of the smallest kernel tile high. A transposed A has no
        // contiguous row blocks, so it is copied as stored first.
        int maxGridY = _limits.MaxGridY > 0 ? _limits.MaxGridY : 65535;
        int rowsPerLaunch = maxGridY * T;
        if (transA && m > rowsPerLaunch)
        {
            var stored = Allocate(batch * m * k, zeroed: false);
            try
            {
                TransposeBatched(a, stored, batch, k, m);
                BatchedMatMul(stored, b, c, batch, m, n, k, false, transB, beta);
            }
            finally
            {
                stored.Release();
            }

            return;
        }
        ulong mk = (ulong)m * (ulong)k, kn = (ulong)k * (ulong)n, mn = (ulong)m * (ulong)n;
        // Token-by-token decoding and a recurrent layer's steps: few rows through a large matrix, in groups of GemvRows
        // (grid y; up to FewRowGroups, each reading the weights once more from cache), where the 16 × 16 kernel would give
        // the device n / 16 blocks walking all of k. (Smaller products keep the tiled kernel, whose sums do not depend on
        // the number of rows, so small models predict identically in any batch; neither do the few-row kernels' sums.)
        bool few = m <= FewRowGroups * PtxKernels.GemvRows && !transA && (long)n * k >= 1 << 16;

        // Larger products: register-blocked tiles, 128 × 128 when that still gives every multiprocessor a block, else
        // 64 × 64 (then measured per shape, see below). (Small ones keep the 16 × 16 kernel; all add k terms in the same order, so results are identical.)
        int gemmTile = 0;
        if (!few && m >= 64 && n >= 64 && k >= 8)
        {
            long tiles128 = (long)((m + 127) / 128) * ((n + 127) / 128) * batch;
            gemmTile = tiles128 >= Math.Max(1, _multiprocessors) ? 128 : 64;
        }

        for (int first = 0; first < batch; first += maxGridZ)
        {
            int count = Math.Min(maxGridZ, batch - first);
            ulong offset = (ulong)first * sizeof(float);
            for (int row = 0; row < m; row += rowsPerLaunch)
            {
                int rows = Math.Min(rowsPerLaunch, m - row);
                ulong aRow = (ulong)row * (ulong)k * sizeof(float), cRow = (ulong)row * (ulong)n * sizeof(float);
                if (few)
                {
                    uint columnsPerBlock = transB ? 8u : 32u;
                    Launch(K(transB ? "gemv_nt_f32" : "gemv_nn_f32"), (uint)((n + columnsPerBlock - 1) / columnsPerBlock),
                        (uint)((rows + PtxKernels.GemvRows - 1) / PtxKernels.GemvRows), (uint)count,
                        (uint)(transB ? PtxKernels.RowThreads : PtxKernels.GemvThreads), 1, P(a) + offset * mk + aRow, P(b) + offset * kn, P(c) + offset * mn + cRow, U(rows), U(n), U(k), F(beta), mk, kn, mn);
                    continue;
                }

                if (_profile is not null)
                {
                    string kind = few ? "gemv" : gemmTile > 0 ? $"gemm{gemmTile}" : "matmul16";
                    _profileLabel = $"{kind}_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')} {rows}x{n}x{k}{(count > 1 ? $" batch {count}" : "")}";
                    _profileFlops = 2.0 * rows * n * k * count;
                }

                if (gemmTile > 0)
                {
                    FloatTileRows(gemmTile, new FloatProduct(P(a) + offset * mk + aRow, P(b) + offset * kn, rows, m, n, k, count, transA, transB, beta, mk, kn, mn),
                        P(c) + offset * mn + cRow);
                    continue;
                }

                Launch(_matmul, (uint)((n + T - 1) / T), (uint)((rows + T - 1) / T), (uint)count, T, T,
                    P(a) + offset * mk + aRow, P(b) + offset * kn, P(c) + offset * mn + cRow, U(rows), U(n), U(k), U(transA ? 1 : 0), U(transB ? 1 : 0), F(beta),
                    mk, kn, mn);
            }
        }
    }

    // One launch's rows of a float32 product (BatchedMatMulKernel) but for its output: the operands' addresses, `rows` of
    // the `m` rows, `count` batch entries `mk`, `kn` and `mn` floats apart.
    private readonly record struct FloatProduct(ulong A, ulong B, int Rows, int M, int N, int K, int Count, bool TransA, bool TransB, float Beta,
        ulong Mk, ulong Kn, ulong Mn);

    // The register-blocked product of `p` into `cAt`: the tile from the SM count, then measured once per shape (both
    // tiles add k terms in the same order). Once known, read without allocating (no candidate array, no closure). An
    // inference pass's product (x · W, neither transposed, one batch entry, k and n whole fours on 16 bytes) measures the
    // register-tiled kernels too (FloatTiled).
    private void FloatTileRows(int gemmTile, in FloatProduct p, ulong cAt)
    {
        if (FloatTiledTakes(p, cAt))
        {
            FloatTiled(gemmTile, p, cAt);
            return;
        }

        var key = new TuneKey(TuneOp.FloatTile, (p.TransA ? 2 : 0) + (p.TransB ? 1 : 0), TuneSizes.Class(p.Rows), p.N, p.K, TuneSizes.Class(p.Count),
            p.Beta == 0f ? 0 : 1);
        if (!TryTuned(key, FloatTiles, gemmTile, out int tile))
        {
            tile = MeasureFloatTile(key, gemmTile, p, cAt);
        }

        LaunchFloatTile(p, tile, cAt);
    }

    // The register-tiled float32 product's kernels (PtxKernels.GemmTiled, a module loaded on first use), or null where it
    // does not load.
    private IntPtr[]? _gemmTiled;
    private bool _gemmTiledTried;

    private IntPtr[]? GemmTiled()
    {
        if (_gemmTiledTried)
        {
            return _gemmTiled;
        }

        lock (_typedLock)
        {
            if (!_gemmTiledTried)
            {
                var (names, source) = PtxKernels.GemmTiledModule();
                _gemmTiled = LoadDynamicModule("gemm_tiled", names, source, static _ => 0, out _) is { } kernels ? [.. names.Select(name => kernels[name])] : null;
                _gemmTiledTried = true;
            }

            return _gemmTiled;
        }
    }

    // Whether the register-tiled kernels take `p`: an inference pass's product (neither operand transposed, one batch entry),
    // k and n whole fours and the operands on 16 bytes (float4 loads and stores), the module loads, and the device does not
    // offload to system memory (its measured candidates' split sums and timings would land there).
    private bool FloatTiledTakes(in FloatProduct p, ulong cAt) =>
        !p.TransA && !p.TransB && p.Count == 1 && p.N % 4 == 0 && p.K % 4 == 0 && ((p.A | p.B | cAt) & 15) == 0 && !Offloading && GemmTiled() is not null;

    // The float32 product's candidates: gemm64_f32 and gemm128_f32 (64, 128), and the register-tiled kernels' shapes by
    // their k splits (1000 + 100 · shape + split count: each split whole steps of 8, two at least, up to four waves of
    // blocks on the device's multiprocessors; one where the output adds to what it holds), measured once a shape, cold as the stored products are (a pass reads each weight from
    // memory); the formula's tile before.
    private void FloatTiled(int gemmTile, in FloatProduct p, ulong cAt)
    {
        var key = new TuneKey(TuneOp.FloatTile, 8, TuneSizes.Class(p.Rows), p.N, p.K, 1, p.Beta == 0f ? 0 : 1);
        Span<int> candidates = stackalloc int[2 + 4 * SplitCountsLength];
        Span<int> splits = stackalloc int[SplitCountsLength];
        int count = 0;
        candidates[count++] = 64;
        candidates[count++] = 128;
        int steps = (p.K + 7) / 8;
        for (int shape = 0; shape < PtxKernels.GemmTiles.Length; shape++)
        {
            // Splits up to four waves of blocks on the device's multiprocessors (two steps of 8 a split at least): more
            // only add partial sums to write and add.
            var (rows, columns) = PtxKernels.GemmTiles[shape];
            long tiles = (long)((p.Rows + rows - 1) / rows) * ((p.N + columns - 1) / columns);
            int most = p.Beta == 0f ? (int)Math.Clamp(4L * Math.Max(1, _multiprocessors) / Math.Max(1, tiles), 1, Math.Min(64, steps / 2)) : 1;
            int splitCount = SplitCounts(Math.Max(1, most), splits);
            for (int i = 0; i < splitCount; i++)
            {
                candidates[count++] = 1000 + 100 * shape + splits[i];
            }
        }

        if (!TryTuned(key, candidates[..count], gemmTile, out int chosen))
        {
            chosen = MeasureFloatTiled(key, candidates[..count].ToArray(), gemmTile, p, cAt);
        }

        LaunchFloatTiled(p, chosen, cAt);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureFloatTiled(TuneKey key, int[] candidates, int gemmTile, FloatProduct p, ulong cAt)
    {
        if (p.Beta == 0f)
        {
            return Tune(key, candidates, gemmTile, t => LaunchFloatTiled(p, t, cAt), cold: true);
        }

        int chosen = gemmTile;
        WithScratch((long)p.Rows * p.N, scratch => chosen = Tune(key, candidates, gemmTile, t => LaunchFloatTiled(p, t, scratch), cold: true));
        return chosen;
    }

    // One candidate of FloatTiled: an old tile (64, 128), or a register-tiled shape and k split (each split's sums in
    // scratch, then added in split order).
    private void LaunchFloatTiled(in FloatProduct p, int candidate, ulong cAt)
    {
        if (candidate < 1000)
        {
            LaunchFloatTile(p, candidate, cAt);
            return;
        }

        int shape = (candidate - 1000) / 100, wanted = (candidate - 1000) % 100;
        var (rows, columns) = PtxKernels.GemmTiles[shape];
        int steps = (p.K + 7) / 8, per = (steps + wanted - 1) / wanted * 8, used = (p.K + per - 1) / per;
        long mn = (long)p.Rows * p.N;
        ulong target = used == 1 ? cAt : P(_splitPartials.Get(this, (int)(used * mn)));
        Launch(GemmTiled()![shape], (uint)((p.N + columns - 1) / columns), (uint)((p.Rows + rows - 1) / rows), (uint)used, 256, 1,
            p.A, p.B, target, U(p.Rows), U(p.N), U(p.K), F(p.Beta), U(per), used == 1 ? 0UL : (ulong)mn);
        if (used > 1)
        {
            Launch(SplitSum(), (uint)((mn + 255) / 256), 1, 256, 1, target, cAt, U((int)mn), U(used));
        }
    }

    private static ReadOnlySpan<int> FloatTiles => [64, 128];

    // Measures the tile into `cAt` (written again by the launch after), or with beta != 0 into scratch memory; the
    // formula's tile when there is no room for the scratch.
    private int MeasureFloatTile(TuneKey key, int gemmTile, FloatProduct p, ulong cAt)
    {
        if (p.Beta == 0f)
        {
            return Tune(key, FloatTiles, gemmTile, t => LaunchFloatTile(p, t, cAt));
        }

        int tile = gemmTile;
        WithScratch((long)p.Count * p.Rows * p.N, scratch => tile = Tune(key, FloatTiles, gemmTile, t => LaunchFloatTile(p, t, scratch)));
        return tile;
    }

    private void LaunchFloatTile(in FloatProduct p, int tile, ulong target) =>
        Launch(K(tile == 128 ? "gemm128_f32" : "gemm64_f32"), (uint)((p.N + tile - 1) / tile), (uint)((p.Rows + tile - 1) / tile),
            (uint)p.Count, PtxKernels.GemmThreads, 1, p.A, p.B, target,
            U(p.Rows), U(p.N), U(p.K), U(p.TransA ? 1 : 0), U(p.TransB ? 1 : 0), F(p.Beta), p.Mk, p.Kn, p.Mn);

    internal void TransposeForBenchmark(Storage x, Storage y, int rows, int cols) => TransposeBatched(x, y, 1, rows, cols);

    // y[b] = x[b]ᵀ for x [batch][rows, cols].
    private void TransposeBatched(Storage x, Storage y, int batch, int rows, int cols) =>
        Launch(K("transpose_f32"), (uint)((cols + 31) / 32), (uint)((rows + 31) / 32), (uint)batch, 32, 8,
            P(x), P(y), U(rows), U(cols), (ulong)rows * (ulong)cols, (ulong)rows * (ulong)cols);

    public override void SgdStepKernel(Storage p, Storage g, Storage? v, int n, float lr, float momentum)
    {
        if (v is null)
        {
            Axpy(g, p, n, -lr);
        }
        else
        {
            Launch1D(_sgdMomentum, n, P(p), P(g), P(v), F(-lr), F(momentum), U(n));
        }
    }

    public override void AdamStepKernel(Storage p, Storage g, Storage m, Storage v, int n, float lr, float beta1, float beta2, float eps) =>
        Launch1D(_adam, n, P(p), P(g), P(m), P(v), F(lr), F(beta1), F(beta2), F(1f - beta1), F(1f - beta2), F(eps), U(n));

    // The device tables of FusedAdamW: chunks (tensor, first element) of 4096 elements, rebuilt when the sizes change; the
    // tensors' pointers and sizes, uploaded again only when a pointer changes; the norm / factor value.
    private sealed class FusedAdamState(CudaBackend backend) : IDisposable
    {
        public int[] Sizes = [];
        public ulong[] Pointers = [];
        public ulong[] Spare = [];                                         // the next step's pointers, compared with Pointers
        public Storage? Chunks, Table, Factor, Partials;               // Partials: each chunk's sum of squares (the clipping norm)
        public int ChunkCount;

        public void Dispose()
        {
            foreach (var storage in new[] { Chunks, Table, Factor, Partials })
            {
                if (storage is not null)
                {
                    backend.Return(storage);
                }
            }

            (Chunks, Table, Factor, Partials) = (null, null, null, null);
        }
    }

    public override bool FusedAdamWKernel(ReadOnlySpan<(Storage P, Storage G, Storage M, Storage V, int N)> tensors, ref IDisposable? cache, float maxNorm,
        float lr, float decay, float beta1, float beta2, float eps, bool zeroGradients)
    {
        if (tensors.Length == 0 || !_kernels.TryGetValue("multi_adamw_f32", out var adam) || !_kernels.TryGetValue("multi_sumsq_f32", out var sumSquares))
        {
            return false;
        }

        var state = cache as FusedAdamState;
        if (state is null)
        {
            cache?.Dispose();
            cache = state = new FusedAdamState(this);
        }

        bool resized = state.Sizes.Length != tensors.Length;
        for (int t = 0; t < tensors.Length && !resized; t++)
        {
            resized = state.Sizes[t] != tensors[t].N;
        }

        if (resized)
        {
            state.Sizes = new int[tensors.Length];
            for (int t = 0; t < tensors.Length; t++)
            {
                state.Sizes[t] = tensors[t].N;
            }

            var chunks = new List<uint>();
            for (int t = 0; t < tensors.Length; t++)
            {
                for (int start = 0; start < Math.Max(1, tensors[t].N); start += 4096)
                {
                    chunks.Add((uint)t);
                    chunks.Add((uint)start);
                }
            }

            if (state.Chunks is not null)
            {
                Return(state.Chunks);
            }

            state.ChunkCount = chunks.Count / 2;
            state.Chunks = Allocate(chunks.Count, zeroed: false);
            if (state.Partials is not null)
            {
                Return(state.Partials);
            }

            state.Partials = Allocate(state.ChunkCount, zeroed: false);
            Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<uint, float>(chunks.ToArray()), state.Chunks);
            state.Pointers = [];
        }

        if (state.Spare.Length != tensors.Length * 5)
        {
            state.Spare = new ulong[tensors.Length * 5];
        }

        var pointers = state.Spare;
        for (int t = 0; t < tensors.Length; t++)
        {
            (pointers[5 * t], pointers[5 * t + 1], pointers[5 * t + 2], pointers[5 * t + 3], pointers[5 * t + 4]) =
                (P(tensors[t].P), P(tensors[t].G), P(tensors[t].M), P(tensors[t].V), (ulong)(uint)tensors[t].N);
        }

        if (!pointers.AsSpan().SequenceEqual(state.Pointers))
        {
            (state.Pointers, state.Spare) = (pointers, state.Pointers);
            state.Table ??= Allocate(tensors.Length * 10, zeroed: false);
            if (state.Table.Length != tensors.Length * 10)
            {
                Return(state.Table);
                state.Table = Allocate(tensors.Length * 10, zeroed: false);
            }

            Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<ulong, float>(pointers), state.Table);
        }

        state.Factor ??= Allocate(1, zeroed: false);
        if (maxNorm > 0f)
        {
            // Each chunk's sum of squares, then their sum in chunk order (rule 86: the clipping factor the same on every run).
            LaunchRows(sumSquares, state.ChunkCount, P(state.Chunks!), P(state.Table!), P(state.Partials!), U(state.ChunkCount));
            LaunchRows(K("sum_blocks_f32"), 1, P(state.Partials!), P(state.Factor), U(state.ChunkCount), F(1f), U(0), U(1));
            ClipFactor(state.Factor, state.Factor, maxNorm);
        }
        else
        {
            Fill(state.Factor, 1, 1f);
        }

        LaunchRows(adam, state.ChunkCount, P(state.Chunks!), P(state.Table!), P(state.Factor), F(lr), F(decay), F(beta1), F(beta2), F(1f - beta1),
            F(1f - beta2), F(eps), U(zeroGradients ? 1 : 0), U(state.ChunkCount));
        return true;
    }

    // total[0] += Σ x²: one block adds its sum, several store theirs for sum_blocks_f32 to add in block order (rule 86).
    public override void SumSquaresKernel(Storage x, Storage total, int n)
    {
        if (n <= 0)
        {
            return;
        }

        int blocks = Math.Min(SumBlocks, (n + PtxKernels.RowThreads - 1) / PtxKernels.RowThreads);
        if (blocks == 1)
        {
            LaunchRows(K("sumsq_f32"), 1, P(x), P(total), P(total), U(n), U(1), U(1));
            return;
        }

        var partials = Allocate(blocks, zeroed: false);
        try
        {
            LaunchRows(K("sumsq_f32"), blocks, P(x), P(total), P(partials), U(n), U(0), U(blocks));
            LaunchRows(K("sum_blocks_f32"), 1, P(partials), P(total), U(blocks), F(1f), U(1), U(1));
        }
        finally
        {
            partials.Release();                                                // reused in stream order
        }
    }

    public override void DropoutKernel(Storage x, Storage y, int n, float p, uint seed) =>
        Launch1D(_dropout, n, P(x), P(y), F(p), F(1f / (1f - p)), seed, 0UL, U(n));

    public override void AddDropoutKernel(Storage residual, Storage x, Storage output, int n, float p, uint seed) =>
        Launch1D(K("add_dropout_f32"), n, P(residual), P(x), P(output), F(p), F(1f / (1f - p)), seed, U(n));

    public override void DropoutBackwardKernel(Storage dy, Storage dx, int n, float p, uint seed) =>
        Launch1D(_dropout, n, P(dy), P(dx), F(p), F(1f / (1f - p)), seed, 1UL, U(n));

    public override void Synchronize()
    {
        MakeCurrent();
        using var use = UseStream();
        Check(cuCtxSynchronize(), nameof(cuCtxSynchronize));
    }

    // One block of PtxKernels.RowThreads threads per row (PtxKernels.RowBlock kernels).
    private void LaunchRows(IntPtr function, int rows, params ReadOnlySpan<ulong> args) => LaunchRows(function, rows, PtxKernels.RowThreads, args);

    private void LaunchRows(IntPtr function, int rows, int threads, params ReadOnlySpan<ulong> args)
    {
        if (rows > 0)
        {
            Launch(function, (uint)rows, 1, 1, (uint)threads, 1, args);
        }
    }

    private void Launch1D(IntPtr function, int n, params ReadOnlySpan<ulong> args)
    {
        if (n > 0)
        {
            Launch(function, (uint)((n + _shapes.BlockSize - 1) / _shapes.BlockSize), 1, (uint)_shapes.BlockSize, 1, args);
        }
    }

    // Whether this thread's next launch may run again as it is (MarkRepeatable): its outputs none of its inputs, nothing
    // kept between launches. A measurement replays such a launch before each timed run when it is the launch right before
    // the product measured (Spacer): the product's own neighbour in the step.
    [ThreadStatic]
    private static bool t_repeatable;

    // Marks this thread's next launch repeatable where none of `outputs` is one of `inputs` (device addresses).
    private static void MarkRepeatable(ReadOnlySpan<ulong> outputs, ReadOnlySpan<ulong> inputs)
    {
        foreach (ulong output in outputs)
        {
            if (inputs.Contains(output) || outputs.Count(output) > 1)
            {
                return;
            }
        }

        t_repeatable = true;
    }

    // The last launch where it was repeatable (its launch index, the storages given back before it, function, grid, block,
    // shared bytes, arguments), else none.
    private (long Index, long Returned, IntPtr Function, uint GridX, uint GridY, uint GridZ, uint BlockX, uint BlockY, uint BlockZ, uint Shared, ulong[] Args)? _lastRepeatable;

    // Storages given back to the pool (Return; any thread, the finalizer's too): a launch is run again only while none was
    // given back since it ran (Predecessor).
    private long _returned;

    private void KeepLast(bool repeatable, long index, IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint shared,
        ReadOnlySpan<ulong> args) =>
        _lastRepeatable = repeatable ? (index, Volatile.Read(ref _returned), function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, args.ToArray()) : null;

    // The launch right before now where it was repeatable (no launch since), to run again before a measurement's runs; else
    // null. Not where a storage was given back since it ran: its block may hold another tensor's values by then (a pass's
    // product freed once the pass read it, then another's allocated there), and running the launch again would write the
    // outputs its caller still holds from them.
    private Action? Predecessor()
    {
        if (_lastRepeatable is not { } last || last.Index != Volatile.Read(ref _launches) || last.Returned != Volatile.Read(ref _returned))
        {
            return null;
        }

        return () =>
        {
            t_sharedBytes = last.Shared;
            LaunchGrid(last.Function, last.GridX, last.GridY, last.GridZ, last.BlockX, last.BlockY, last.BlockZ, last.Args);
        };
    }

    /// <summary>
    /// Launches a kernel. Every argument is widened to a 64-bit slot; the driver reads each
    /// parameter's actual size from the slot's start, which on little-endian hosts is the value itself.
    /// </summary>
    private void Launch(IntPtr function, uint gridX, uint gridY, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        Launch(function, gridX, gridY, 1, blockX, blockY, args);

    private void Launch(IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        LaunchGrid(function, gridX, gridY, gridZ, blockX, blockY, 1, args);

    private void LaunchGrid(IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, ReadOnlySpan<ulong> args)
    {
        // This launch's settings, taken and reset first: a launch refused below must not leave them to the next one.
        long index = Interlocked.Increment(ref _launches);
        uint shared = t_sharedBytes;
        bool cooperative = t_cooperative, repeatable = t_repeatable, independent = t_independent;
        (t_sharedBytes, t_cooperative, t_repeatable, t_independent) = (0, false, false, false);
        KeepLast(repeatable && !cooperative, index, function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, args);
        if (t_laneCarveout != NoCarveout)
        {
            // A lane's own split (LaneCarveout) given to its kernel as it is launched.
            OneCarveout(function, t_laneCarveout);
            t_carveFunctions?.Add(function);
        }

        if (_signatures.TryGetValue(function, out var signature) && signature.Parameters != args.Length)
        {
            throw new InvalidOperationException(
                $"Kernel {signature.Name} declares {signature.Parameters} parameters but was launched with {args.Length} arguments.");
        }

        MakeCurrent();

        // The values, then a pointer to each: on the stack up to StackArguments (a plug-in's PTX decides how many it
        // declares), else on the heap, pinned while the launch reads them.
        Span<ulong> slots = args.Length <= StackArguments ? stackalloc ulong[2 * args.Length] : new ulong[2 * args.Length];
        fixed (ulong* values = slots)
        {
            void** pointers = (void**)(values + args.Length);
            for (int i = 0; i < args.Length; i++)
            {
                values[i] = args[i];
                pointers[i] = &values[i];
            }

            LaunchStaged(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, cooperative, pointers, args, independent);
        }
    }

    private void LaunchStaged(IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint shared, bool cooperative,
        void** pointers, ReadOnlySpan<ulong> args, bool independent = false)
    {
        using var use = UseStream();
        if (_profile is { } profile && _captureFree is null)
        {
            // Profiling (GpuProfiler): the kernel's GPU time between two events (host launch overhead excluded).
            if (_profileEvents.Start == IntPtr.Zero)
            {
                Check(cuEventCreate(out var start, 0), nameof(cuEventCreate));
                Check(cuEventCreate(out var end, 0), nameof(cuEventCreate));
                _profileEvents = (start, end);
            }

            Check(cuEventRecord(_profileEvents.Start, _stream), nameof(cuEventRecord));
            Check(cooperative
                ? cuLaunchCooperativeKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers)
                : cuLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers, null), nameof(cuLaunchKernel));
            Check(cuEventRecord(_profileEvents.End, _stream), nameof(cuEventRecord));
            Check(cuEventSynchronize(_profileEvents.End), nameof(cuEventSynchronize));
            Check(cuEventElapsedTime(out float elapsed, _profileEvents.Start, _profileEvents.End), nameof(cuEventElapsedTime));
            long ticks = (long)(elapsed * (System.Diagnostics.Stopwatch.Frequency / 1000.0));
            string key = _profileLabel ?? (_signatures.TryGetValue(function, out var named) ? named.Name : $"0x{function:X}");
            lock (profile)
            {
                var entry = profile.GetValueOrDefault(key);
                profile[key] = (entry.Calls + 1, entry.Ticks + ticks, entry.Flops + _profileFlops);
            }

            _profileLabel = null;
            _profileFlops = 0;
            return;
        }

        if (!cooperative && !independent && _dependents.Contains(function))
        {
            // A programmatic dependent: launched while the kernel before it runs, it waits for it at griddepcontrol.wait.
            LaunchAttribute attribute = default;
            attribute.Id = LaunchAttributeProgrammaticStreamSerialization;
            attribute.Value = 1;
            var config = new LaunchConfig
            {
                GridX = gridX, GridY = gridY, GridZ = gridZ, BlockX = blockX, BlockY = blockY, BlockZ = blockZ, SharedBytes = shared,
                Stream = _stream, Attributes = &attribute, Count = 1,
            };
            Check(cuLaunchKernelEx(&config, function, pointers, null), nameof(cuLaunchKernelEx));
        }
        else
        {
            Check(cooperative
                    ? cuLaunchCooperativeKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers)
                    : cuLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers, null), nameof(cuLaunchKernel));
        }

        if (DebugLaunches && _captureFree is null)
        {
            // Debugging aid: wait for every kernel so a fault is reported by the kernel that caused it.
            int result = cuStreamSynchronize(_stream);
            if (result != 0)
            {
                string name = _signatures.TryGetValue(function, out var failed) ? failed.Name : $"0x{function:X}";
                var shown = new List<string>();
                for (int i = 0; i < args.Length; i++)
                {
                    shown.Add($"0x{args[i]:X}");
                }

                throw new CudaException($"Kernel {name} failed (grid {gridX}×{gridY}×{gridZ}, block {blockX}×{blockY}×{blockZ}; arguments {string.Join(", ", shown)}): "
                    + CudaDriver.Describe(result));
            }
        }
    }

    /// <summary>The launch settings this thread leaves for its next launch: (0, false) after every launch, refused or not (tests).</summary>
    internal static (uint SharedBytes, bool Cooperative) PendingLaunchSettings => (t_sharedBytes, t_cooperative);

    /// <summary>Sets this thread's launch settings, then launches fill_f32 over one element with <paramref name="args"/> (tests: a wrong count is refused).</summary>
    internal void LaunchFill(uint sharedBytes, bool cooperative, params ReadOnlySpan<ulong> args)
    {
        (t_sharedBytes, t_cooperative) = (sharedBytes, cooperative);
        Launch1D(_fill, 1, args);
    }

    // Kernel arguments staged on the stack at most (two 8-byte slots each: 1 KiB); more go to pinned memory.
    private const int StackArguments = 64;

    // IDRAK_CUDA_DEBUG=1: synchronize after every kernel launch and name the kernel that failed (slow).
    private static readonly bool DebugLaunches = Environment.GetEnvironmentVariable("IDRAK_CUDA_DEBUG") is "1" or "true";

    private static ulong P(Storage s)
    {
        var storage = (CudaStorage)s;
        if (CheckAddressReads && !((CudaBackend)storage.Backend).HoldsAddresses)
        {
            throw new InvalidOperationException("A storage's address was read outside an operation or a move: a move on another thread may give its block up before the work using it is queued.");
        }

        return storage.Pointer;
    }

    /// <summary>
    /// Tests: every address read must come from inside an operation or a move (the move guard), else it throws, naming
    /// the path that misses its scope.
    /// </summary>
    internal static bool CheckAddressReads;

    private static ulong F(float value) => BitConverter.SingleToUInt32Bits(value);

    private static ulong U(int value) => (uint)value;
}
