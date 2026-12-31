// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;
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

    public CudaStorage(CudaBackend backend, ulong pointer, int length) : this(backend, pointer, length, length)
    {
    }
}

/// <summary>
/// CUDA implementation. Memory comes from a caching allocator (freed blocks are kept per size
/// and reused, so a training loop stops calling cuMemAlloc after its first iteration), and all
/// kernels are the PTX from <see cref="PtxKernels"/>, launched on the default stream.
/// </summary>
internal sealed unsafe partial class CudaBackend : Backend, IKernelProfiler, IFloat8Backend, IMatrixUnitBackend, IMemoryReport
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

    // The tensor-core modules (where the device reaches the target they declare, PtxKernels.TensorCoreTarget), loaded on
    // first use; null when unavailable.
    private Dictionary<string, IntPtr>? _tensorCore;

    // Set (with a release write) only after the load ended and its results were stored: a caller that sees it reads them.
    private bool _tensorCoreTried;

    // Every entry to the tensor-core load takes this: one thread loads, the others wait for its result (never the slower path).
    private readonly object _tensorCoreLock = new();

    /// <summary>How many times this backend tried to load the tensor-core modules: once, whatever the threads (tests).</summary>
    internal int TensorCoreLoads { get; private set; }

    /// <summary>Why bfloat16 tensor-core products are unavailable on this GPU (null when they are available or untried).</summary>
    public string? TensorCoreUnavailableReason { get; private set; }

    /// <summary>Tensor-core modules the driver could not load, with its message (empty when all loaded).</summary>
    public IReadOnlyList<string> TensorCoreModuleErrors { get; private set; } = [];

    // Every tensor-core kernel that loaded (attention even when the products did not).
    private Dictionary<string, IntPtr> _tensorCoreAny = [];

    /// <summary>
    /// Tensor-core products copy a transposed operand into [m, k] / [k, n] layout first. Off: the transposing kernels
    /// measured as fast as the plain one (tests --bench-gemm), so the copy only costs time and memory.
    /// </summary>
    internal static bool PretransposeForTensorCores;

    // Dynamic shared memory of the next launch on this thread (consumed by Launch).
    [ThreadStatic]
    private static uint t_sharedBytes;

    // Whether the next launch on this thread is cooperative (cuLaunchCooperativeKernel: every block resident at once;
    // consumed by Launch).
    [ThreadStatic]
    private static bool t_cooperative;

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

    /// <summary>Number of tensor-core GEMM launches (for tests and diagnostics).</summary>
    internal long TensorCoreLaunches;

    public override BackendCapabilities Capabilities { get; } = new()
    {
        FewRows = PtxKernels.GemvRows,
        DecodeAttentionHeadDim = int.MaxValue,                             // past DecodeMaxDim the kernel made for wide heads (CudaBackend.WideAttention.cs)
        TiledAttentionHeadDim = PtxKernels.FlashMaxDim,
        SpanAttentionHeadDim = PtxKernels.FlashMaxDim,                     // set from the device's limits (SpanHeadDim) once they are read
        StoresDecodedFormats = true,                                       // kernels made from any type's block program (CudaBackend.Stored.cs)
        IndexType = ElementType.Int32,                                      // indices, token ids and offsets (the int32 kernels)
        // From the kernels: every kernel reads and writes float32 values (a reduced precision
        // rounds operands inside the product's tiles, its storage stays float32), and sums in float32: the products,
        // on tensor cores too (bfloat16 or fp8 operands, float32 accumulators), the reductions, norms and attention (the
        // CTC loss keeps its rows in float32 and only their running offsets in float64).
        DefaultValueTypes = [ElementType.Float32],
        DefaultSumTypes = [ElementType.Float32],
        ValueTypes = new Dictionary<Operation, IReadOnlyList<ElementType>> { [Ops.ConvertElements] = DeviceConversions.Types },   // its conversion kernels
    };

    bool IMatrixUnitBackend.AttentionHeadDim(int dim) => PtxKernels.FlashTensorDim(dim);

    string? IMatrixUnitBackend.TensorCoresUnavailable() =>
        TensorCoreKernels() is null ? TensorCoreUnavailableReason ?? "the tensor-core products did not load" : null;

    // Whether the thread's MixedPrecision asks for bfloat16 products: the only mode the bfloat16 tensor-core kernels serve
    // (an fp8 run takes the fp8 kernels where they loaded and float32 elsewhere, counted: ReducedPrecision).
    private static bool BFloat16Products => MixedPrecision.Current == MatMulPrecision.BFloat16;

    // A loaded tensor-core kernel by name, or null.
    private IntPtr? TensorKernel(string name)
    {
        TensorCoreKernels();
        return _tensorCoreAny.TryGetValue(name, out var function) ? function : null;
    }

    // The tensor-core kernels, loaded once on first use whichever entry reaches them first (TensorKernel,
    // the products, TensorCoresUnavailable): after the first load ended, a lock-free read.
    private Dictionary<string, IntPtr>? TensorCoreKernels()
    {
        if (Volatile.Read(ref _tensorCoreTried))
        {
            return _tensorCore;
        }

        lock (_tensorCoreLock)
        {
            if (!_tensorCoreTried)
            {
                try
                {
                    LoadTensorCores();
                }
                finally
                {
                    Volatile.Write(ref _tensorCoreTried, true);         // after the results: a failed load is not retried on every product
                }
            }

            return _tensorCore;
        }
    }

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

    // Loads the tensor-core modules (under _tensorCoreLock): _tensorCore, _tensorCoreAny and the reasons set before it returns.
    private void LoadTensorCores()
    {
        TensorCoreLoads++;
        if (BelowTarget(PtxKernels.TensorCoreTarget) is { } below)
        {
            TensorCoreUnavailableReason = $"no bfloat16 tensor-core kernels: {below}";
            return;
        }

        // Each module on its own: a driver that rejects one (a JIT compiler error) still runs the others. Its error is
        // the reason tensor cores are off (TensorCoreUnavailableReason), not a failure to report.
        MakeCurrent();
        using var quiet = DeviceException.Handled();
        var kernels = new Dictionary<string, IntPtr>();
        var signatures = new List<KeyValuePair<IntPtr, (string Name, int Parameters)>>();
        var errors = new List<string>();
        foreach (var (moduleName, names, source) in PtxKernels.TensorCoreModules)
        {
            if (BelowTarget(PtxKernels.DeclaredTarget(source)) is not null)
            {
                continue;                                           // a module whose declared target the device does not reach (fp8's)
            }

            if (PtxKernels.Fits(source, _limits) is { } tooLarge)
            {
                errors.Add($"{moduleName}: not loaded, {tooLarge}");          // judged by the device's reported limits
                continue;
            }

            try
            {
                IntPtr module = LoadModule(source);
                foreach (var kernel in names)
                {
                    byte[] bytes = Encoding.ASCII.GetBytes(kernel + "\0");
                    fixed (byte* p = bytes)
                    {
                        Check(cuModuleGetFunction(out IntPtr function, module, p), $"cuModuleGetFunction({kernel})");
                        signatures.Add(new(function, (kernel, PtxKernels.TensorCoreParameterCounts[kernel])));
                        if (PtxKernels.DynamicSharedBytes(kernel) is > 0 and var sharedBytes)
                        {
                            Check(cuFuncSetAttribute(function, FunctionAttributeMaxDynamicSharedSizeBytes, sharedBytes), $"cuFuncSetAttribute({kernel})");
                        }

                        kernels[kernel] = function;
                    }
                }
            }
            catch (CudaException e)
            {
                errors.Add($"{moduleName}: {e.Message}");
            }
        }

        AddSignatures(signatures);                                  // before any of them can be launched
        TensorCoreModuleErrors = errors;
        if (errors.Count > 0)
        {
            TensorCoreUnavailableReason = string.Join(" | ", errors);
        }

        _tensorCore = kernels.ContainsKey("gemm_tc_nn_f32") ? kernels : null;
        _tensorCoreAny = kernels;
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
    private readonly IntPtr _fill, _affine, _axpy, _mulAdd, _add, _sub, _mul, _clipFactor, _packBFloat16;
    private readonly IntPtr _sigmoid, _tanh, _relu, _square, _abs;
    private readonly IntPtr _sigmoidBwd, _tanhBwd, _reluBwd, _squareBwd, _absBwd, _dropout;
    private readonly IntPtr _addRowVec, _addScalar, _sumRows, _sum, _sgdMomentum, _adam, _matmul;

    // The driver's handle of this device (cuDeviceGet).
    private readonly int _deviceHandle;

    // A separate backend of the device (a simulated cluster's devices carved from one GPU): its own stream, pool
    // and cap on the device's primary context.
    internal static CudaBackend CreateSeparate(int ordinal, SeparateBackendOptions options) => new(ordinal, options);

    // Whether allocations past the limit go to pinned host memory: this backend's own choice, else the process's, else that of
    // the model this thread computes for (TensorOffloading.Allowed).
    private bool Offloading => _offload ?? TensorOffloading.Allowed;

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
        Check(cuDeviceGetAttribute(out _computeMajor, AttributeComputeCapabilityMajor, device), nameof(cuDeviceGetAttribute));
        Check(cuDeviceGetAttribute(out _computeMinor, AttributeComputeCapabilityMinor, device), nameof(cuDeviceGetAttribute));
        // Kernel shapes from what the device reports (KernelShapes); the main module is generated for them.
        _limits = CudaDeviceLimits.Read(device, (long)memory);
        Capabilities = Capabilities with { SpanAttentionHeadDim = SpanHeadDim(_limits) };   // the span kernels this device holds
        Capabilities = Capabilities with                                    // the types its kernels compute natively here
        {
            NativeTypes = CudaNativeTypes.Of(BelowTarget(PtxKernels.TensorCoreTarget) is null, BelowTarget(PtxKernels.Float8Target) is null),
            NativeReport = CudaNativeTypes.Report(_computeMajor, _computeMinor, BelowTarget(PtxKernels.TensorCoreTarget) is null, BelowTarget(PtxKernels.Float8Target) is null),
        };
        _shapes = KernelShapes.Derive(_limits, out string? unsupported)
                  ?? throw new CudaException($"{Marshal.PtrToStringAnsi((IntPtr)name)} cannot run the Idrak kernels: {unsupported}.");
        // The CUDA version the installed driver supports (13000 = 13.0), not the driver's own release number.
        string cuda = cuDriverGetVersion(out int version) == 0 ? $", CUDA {version / 1000}.{version % 1000 / 10} driver" : "";
        _driverVersion = cuda.Length > 0 ? version : 0;
        _deviceName = Marshal.PtrToStringAnsi((IntPtr)name) ?? "";
        Name = $"{_deviceName} ({memory / (1024 * 1024)} MiB, {_multiprocessors} SMs, compute {_computeMajor}.{_computeMinor}{cuda})";
        long? cap = separate?.MemoryLimit;
        string named = $"cuda:{ordinal}";
        _memory = new MemoryAccountant(() => cap ?? ComputeResources.GpuMemoryLimitOf(named), separate?.Name ?? named);
        if (separate is not null)
        {
            Name = $"{separate.Name}: {Name}";
        }

        IntPtr module = LoadModule(PtxKernels.SourceFor(_shapes));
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
        _packBFloat16 = Fn("bf16_pack_f32");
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
        _kernels = PtxKernels.AdvancedNames.Concat(PtxKernels.DecodingNames).Concat(PtxKernels.QuantizedNames).Concat(PtxKernels.DecoderNames).Concat(PtxKernels.RowNames).Concat(PtxKernels.ConvolutionNames).Concat(PtxKernels.ResamplingNames).Concat(PtxKernels.CtcNames).Concat(PtxKernels.RecurrentNames).Concat(PtxKernels.PointwiseNames).Concat(PtxKernels.RoutingNames).Concat(PtxKernels.SequenceNames).Concat(PtxKernels.GroupNames).Append("add_dropout_f32").ToDictionary(k => k, Fn);
        AddSignatures(signatures);                                  // the main module's kernels, before the first launch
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
            if (_captureFree is not null && t_longLived == 0 && _captureFree.TryGetValue(length, out var captured) && captured.Count > 0)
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
            else
            {
                ulong cached;
                while ((cached = TakeCached(length, out capacity)) != 0 && InOthersChunk(cached))
                {
                    ChunkPut(cached, out _);                               // not for this owner's weights: its chunk has the room again
                }

                if (cached != 0)
                {
                    pointer = cached;
                    _memory.Reused(BlockBytes(capacity));
                }
            }
        }

        if (pointer == 0)
        {
            if (Chunked(bytes) && ChunkTake(bytes, out int chunkCapacity) is var chunkBlock && chunkBlock != 0)
            {
                (pointer, capacity) = (chunkBlock, chunkCapacity);              // a long-lived block in a shared chunk
                _memory.Reused(BlockBytes(capacity));
            }
            else if (_chunkBlocks.Count > 0 && (Chunkable(bytes) || (releaseCache && _captureFree is null)) && ChunkRoom(bytes, out int roomCapacity) is var room && room != 0)
            {
                (pointer, capacity) = (room, roomCapacity);                     // a chunk's free room before new memory
                _memory.Reused(BlockBytes(capacity));
            }
            else
            {
                if (releaseCache && _captureFree is null)
                {
                    FreeCached(_memory.Excess(bytes) - ChunkHoles());
                }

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
                    last = ChunkRoom(bytes, out lastCapacity, last: true); // the chunks' free room: the last place a block fits
                    if (last == 0)
                    {
                        throw;
                    }
                }

                if (last == 0 && pointer == 0)
                {
                    last = ChunkRoom(bytes, out lastCapacity, last: true);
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

                // As many cached blocks as are missing; not enough: every one, and anything held only by unreachable tensors.
                long missing = cuMemGetInfo(out nuint left, out _) == 0 ? (long)bytes + MemoryReserve - (long)left : (long)bytes;
                if (FreeCached(missing) >= missing && Fits() && cuMemAlloc(out pointer, bytes) == 0)
                {
                    result = 0;
                    break;
                }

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
                "to keep what does not fit in system memory (slower).") { RequestedBytes = (long)bytes };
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

        DestroyAbandonedGraphs();                                          // their blocks go to the cache, then with it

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
            EmptyChunksFree(long.MaxValue);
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

    // Gives chunks with nothing taken, then cached blocks, the largest first (PoolSizes.Largest), back to the driver until
    // `missing` bytes are free there; the bytes given back. Not while a graph is recorded.
    private long FreeCached(long missing)
    {
        if (missing <= 0 || IsDisposed)
        {
            return 0;
        }

        DestroyAbandonedGraphs();
        MakeCurrent();
        using var use = UseStream();                                       // as ReleaseCachedMemory: after another thread's recording
        if (_captureFree is not null)
        {
            return 0;
        }

        Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));  // kernels queued earlier may still use them
        lock (_pool)
        {
            long freed = EmptyChunksFree(missing);
            while (freed < missing && _poolSizes.Largest is var size and > 0)
            {
                var bucket = _pool[size];
                ulong pointer = bucket.Pop();
                if (bucket.Count == 0)
                {
                    _poolSizes.Remove(size);
                }

                if (ChunkRelease(pointer, out long chunk))                 // a chunk's block goes back to its chunk
                {
                    freed += chunk;
                    continue;
                }

                Check(cuMemFree(pointer), nameof(cuMemFree));
                _deviceBlocks.Remove(pointer);
                _memory.Freed(BlockBytes(size));
                freed += BlockBytes(size);
            }

            return freed;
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

            if (t_longLived > 0 && !recording && ChunkPut(s.Pointer, out _))
            {
                _memory.Returned(BlockBytes(s.Capacity));                  // free room of its owner's chunk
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
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        if (TryUploadAsync(source, destination) || TryUploadBesideRecording(source, destination))
        {
            return;                                               // queued on the stream (see CudaBackend.Staging.cs)
        }

        fixed (float* p = source)
        {
            Check(cuMemcpyHtoD(P(destination), p, (nuint)source.Length * sizeof(float)), nameof(cuMemcpyHtoD));
        }
    }

    // Straight to the offset (a gradient piece of a parameter cut across buckets, which went through a kept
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

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        if (TryUploadAsync(source, destination, offset) || TryUploadBesideRecording(source, destination, offset))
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
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        MakeCurrent();
        using var use = UseStream();
        Check(cuMemcpyDtoDAsync(P(y), P(x), (nuint)n * sizeof(float), _stream), nameof(cuMemcpyDtoDAsync));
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

    public override void PackBFloat16Kernel(Storage x, Storage packed, int n) =>
        Launch1D(_packBFloat16, (n + 1) / 2, P(x), P(packed), U(n), U((n + 1) / 2));

    public override void ClipFactorKernel(Storage sumSquares, Storage factor, float maxNorm) => Launch1D(_clipFactor, 1, P(sumSquares), P(factor), F(maxNorm), U(1));

    public override void AxpyKernel(Storage x, Storage y, int n, float alpha) => Launch1D(_axpy, n, P(x), P(y), F(alpha), U(n));

    public override void MulAddKernel(Storage a, Storage b, Storage c, int n) => Launch1D(_mulAdd, n, P(a), P(b), P(c), U(n));

    public override void AddRowVectorKernel(Storage a, Storage v, Storage c, int rows, int cols)
    {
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

    // Few rows through a large matrix: the row kernels' products (BatchedMatMulKernel).
    private static bool RunsAsRows(int m, int n, int k, bool transA) => m <= FewRowGroups * PtxKernels.GemvRows && !transA && (long)n * k >= 1 << 16;

    // Products the tensor cores take (MixedPrecision): those large enough to fill 128 × 128 tiles, and skinny ones with a
    // side of 8-63 (a LoRA adapter's rank-16 products: x·A, g·Bᵀ, xᵀ·dt, u·B), which the float kernels ran at 1-3
    // TFLOPS; with k split across blocks they read their wide operand about as fast as memory allows.
    private static bool TensorCoreLarge(int m, int n, int k) => m >= 64 && n >= 64 && k >= 32;

    // (Also a long k over a small output, such as the rank-16 gradient of a 128-wide key/value projection: 16 × 128 ×
    // tokens, which the 16 × 16 float kernel ran at 0.1 TFLOPS with 8 blocks.)
    private static bool TensorCoreSkinny(int m, int n, int k) => Math.Min(m, n) >= 8 && k >= 16
        && (Math.Max(m, n) >= 256 && (long)m * n * k >= 1 << 24 || Math.Max(m, n) >= 64 && k >= 2048);

    // Whether a product of this shape runs on the tensor cores in a reduced precision: a large one, or a skinny one.
    private static bool OnTensorCores(int batch, int m, int n, int k, bool transA) => !RunsAsRows(m, n, k, transA)
        && (TensorCoreLarge(m, n, k) || batch == 1 && TensorCoreSkinny(m, n, k));

    public override void BatchedMatMulKernel(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        if (m == 0 || n == 0 || batch == 0)
        {
            return;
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
        bool few = RunsAsRows(m, n, k, transA);

        // Larger products: register-blocked tiles, 128 × 128 when that still gives every multiprocessor a block, else
        // 64 × 64 (then measured per shape, see below). (Small ones keep the 16 × 16 kernel; all add k terms in the same order, so results are identical.)
        int gemmTile = 0;
        if (!few && m >= 64 && n >= 64 && k >= 8)
        {
            long tiles128 = (long)((m + 127) / 128) * ((n + 127) / 128) * batch;
            gemmTile = tiles128 >= Math.Max(1, _multiprocessors) ? 128 : 64;
        }
        bool large = TensorCoreLarge(m, n, k);
        // Each precision on its own kernels: fp8 products on the fp8 kernels (large ones, where they loaded), bfloat16 on
        // the bfloat16 ones, float16 on the float16 ones (each line scaled by a power of two first: HalfShifts); a reduced
        // precision without a kernel here for the call runs float32, counted (ReducedPrecision), never another reduced
        // type in its place.
        var precision = MixedPrecision.Current;
        bool reduced = OnTensorCores(batch, m, n, k, transA) && precision != MatMulPrecision.Float32;
        var tensorCore = reduced ? TensorCoreKernels() : null;
        if (tensorCore is not null && large && precision == MatMulPrecision.Float8 && EightBitReady(fp8: true) && batch <= 64)
        {
            for (int i = 0; i < batch; i++)
            {
                ulong at = (ulong)i * mk * 4, bt = (ulong)i * kn * 4, ct = (ulong)i * mn * 4;
                Gemm8(true, P(a) + at, transA ? m : k, transA, P(b) + bt, transB ? k : n, transB, P(c) + ct, n, m, n, k, beta, 0UL, GemmEpilogue.None, 0UL);
            }

            return;
        }

        // The float16 products take one launch: a batch within the grid's z and y limits, rows within one launch's.
        bool half = precision == MatMulPrecision.Float16;
        if (precision != MatMulPrecision.BFloat16
            && !(half && tensorCore is not null && tensorCore.ContainsKey(HalfKernel(transA, transB)) && batch <= maxGridZ && batch <= maxGridY && m <= rowsPerLaunch))
        {
            tensorCore = null;
        }

        if (reduced && tensorCore is null)
        {
            ReducedPrecision.InFloat32(this, Ops.BatchedMatMul, (long)batch * (long)(mk + kn));
        }

        if (tensorCore is not null && (transA || transB) && batch <= maxGridZ && PretransposeForTensorCores)
        {
            // The tensor-core kernel is fastest with both operands as stored ([m, k] · [k, n]): a transposed operand is
            // copied into that layout first (a memory-bound pass, far cheaper than the product it speeds up).
            Storage? at = transA ? Allocate(batch * m * k, zeroed: false) : null;
            Storage? bt = transB ? Allocate(batch * k * n, zeroed: false) : null;
            try
            {
                if (at is not null)
                {
                    TransposeBatched(a, at, batch, k, m);
                }

                if (bt is not null)
                {
                    TransposeBatched(b, bt, batch, n, k);
                }

                BatchedMatMul(at ?? a, bt ?? b, c, batch, m, n, k, false, false, beta);
            }
            finally
            {
                at?.Release();
                bt?.Release();
            }

            return;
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
                    string kind = tensorCore is not null ? "gemm_tc" : few ? "gemv" : gemmTile > 0 ? $"gemm{gemmTile}" : "matmul16";
                    _profileLabel = $"{kind}_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')} {rows}x{n}x{k}{(count > 1 ? $" batch {count}" : "")}";
                    _profileFlops = 2.0 * rows * n * k * count;
                }

                if (tensorCore is not null && half)
                {
                    HalfProduct(tensorCore, new FloatProduct(P(a), P(b), m, m, n, k, batch, transA, transB, beta, mk, kn, mn), P(c));
                    Interlocked.Increment(ref TensorCoreLaunches);
                    continue;
                }

                if (tensorCore is not null)
                {
                    string kernel = transA ? (transB ? "gemm_tc_tt_f32" : "gemm_tc_tn_f32") : (transB ? "gemm_tc_nt_f32" : "gemm_tc_nn_f32");
                    TensorCoreRows(tensorCore[kernel], new FloatProduct(P(a) + offset * mk + aRow, P(b) + offset * kn, rows, m, n, k, count, transA, transB, beta, mk, kn, mn),
                        P(c) + offset * mn + cRow);
                    Interlocked.Increment(ref TensorCoreLaunches);
                    continue;
                }

                if (gemmTile > 0)
                {
                    FloatTileRows(gemmTile, new FloatProduct(P(a) + offset * mk + aRow, P(b) + offset * kn, rows, m, n, k, count, transA, transB, beta, mk, kn, mn),
                        P(c) + offset * mn + cRow);
                    continue;
                }

                SmallProduct(new FloatProduct(P(a) + offset * mk + aRow, P(b) + offset * kn, rows, m, n, k, count, transA, transB, beta, mk, kn, mn),
                    P(c) + offset * mn + cRow);
            }
        }
    }

    /// <summary>Tests only: the terms of k a block of the 16 × 16 product holds at a time (one of <see cref="SmallDepths"/>).</summary>
    internal static int? SmallProductDepth { get; set; }

    private static ReadOnlySpan<int> SmallDepths => [PtxKernels.StagedTerms, PtxKernels.Tile];

    // The 16 × 16 product of `p` into `cAt`: 16 terms of k in shared memory at a time, or for sums longer than a stage many
    // more (matmul_staged_f32), which waits for the memory far less often. Both add the terms in the same order (the same
    // bits), so the device's own timing picks, once per shape; more terms a stage where nothing is measured.
    private void SmallProduct(in FloatProduct p, ulong cAt)
    {
        int depth = PtxKernels.Tile;
        if (p.K > PtxKernels.StagedTerms && PtxKernels.StagedShared <= _limits.SharedPerBlock)
        {
            var key = new TuneKey(TuneOp.SmallProduct, (p.TransA ? 2 : 0) + (p.TransB ? 1 : 0), TuneSizes.Class(p.Rows), p.N, p.K, TuneSizes.Class(p.Count), p.Beta == 0f ? 0 : 1);
            if (SmallProductDepth is { } forced)
            {
                depth = forced;
            }
            else if (!TryTuned(key, SmallDepths, PtxKernels.StagedTerms, out depth))
            {
                depth = MeasureSmallProduct(key, p, cAt);
            }
        }

        LaunchSmallProduct(p, depth, cAt);
    }

    // Measures the depth into `cAt` (written again by the launch after), or with beta != 0 into scratch memory. Apart from
    // the choice, so its usual calls make no closure.
    private int MeasureSmallProduct(TuneKey key, FloatProduct p, ulong cAt)
    {
        int depth = PtxKernels.StagedTerms;
        if (p.Beta == 0f)
        {
            return Tune(key, SmallDepths, depth, d => LaunchSmallProduct(p, d, cAt));
        }

        WithScratch((long)p.Count * p.Rows * p.N, scratch => depth = Tune(key, SmallDepths, depth, d => LaunchSmallProduct(p, d, scratch)));
        return depth;
    }

    private void LaunchSmallProduct(in FloatProduct p, int depth, ulong target)
    {
        const int T = PtxKernels.Tile;
        bool staged = depth == PtxKernels.StagedTerms;
        if (_profile is not null)
        {
            _profileLabel = $"matmul16{(staged ? "_staged" : "")}_{(p.TransA ? 't' : 'n')}{(p.TransB ? 't' : 'n')} {p.Rows}x{p.N}x{p.K}{(p.Count > 1 ? $" batch {p.Count}" : "")}";
            _profileFlops = 2.0 * p.Rows * p.N * p.K * p.Count;
        }

        Launch(staged ? K("matmul_staged_f32") : _matmul, (uint)((p.N + T - 1) / T), (uint)((p.Rows + T - 1) / T), (uint)p.Count, (uint)(staged ? PtxKernels.GemmThreads : T), staged ? 1u : T,
            p.A, p.B, target, U(p.Rows), U(p.N), U(p.K), U(p.TransA ? 1 : 0), U(p.TransB ? 1 : 0), F(p.Beta), p.Mk, p.Kn, p.Mn);
    }

    // One launch's rows of a float32 product (BatchedMatMulKernel) but for its output: the operands' addresses, `rows` of
    // the `m` rows, `count` batch entries `mk`, `kn` and `mn` floats apart.
    private readonly record struct FloatProduct(ulong A, ulong B, int Rows, int M, int N, int K, int Count, bool TransA, bool TransB, float Beta,
        ulong Mk, ulong Kn, ulong Mn);

    // The tensor-core product of `p` into `cAt`. A method of its own: the closure TensorSplits needs is created only when
    // it runs (inside BatchedMatMulKernel it was created on every call, the few-row and 16 × 16 products included). The
    // float16 products (`rowShifts` set) also take the shifts of op(a)'s rows and op(b)'s columns (HalfProduct).
    private void TensorCoreRows(IntPtr function, FloatProduct p, ulong cAt, ulong rowShifts = 0, ulong columnShifts = 0)
    {
        bool half = rowShifts != 0;
        void Run(int splits, ulong target)
        {
            int columnTiles = (p.N + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, rowTiles = (p.Rows + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile;
            uint gridZ = (uint)(splits > 1 ? splits : p.Count);
            ulong sa = splits > 1 ? 0UL : p.Mk, sb = splits > 1 ? 0UL : p.Kn, sc = splits > 1 ? 0UL : p.Mn;
            if (half)
            {
                LaunchTensor(function, columnTiles, rowTiles, PtxKernels.TensorTile, splits, gridZ, p.A, p.B, target, U(p.Rows), U(p.N), U(p.K), F(p.Beta), sa, sb, sc,
                    0UL, U(p.TransA ? p.M : p.K), U(p.TransB ? p.K : p.N), U(p.N), 0UL, rowShifts, columnShifts);
                return;
            }

            LaunchTensor(function, columnTiles, rowTiles, PtxKernels.TensorTile, splits, gridZ, p.A, p.B, target, U(p.Rows), U(p.N), U(p.K), F(p.Beta), sa, sb, sc,
                0UL, U(p.TransA ? p.M : p.K), U(p.TransB ? p.K : p.N), U(p.N), 0UL);
        }

        Run(p.Count == 1 ? TensorSplits(p.Rows, p.N, p.K, p.Beta, cAt, p.N, (half ? 16 : 0) + (p.TransA ? 2 : 0) + (p.TransB ? 1 : 0), Run) : 1, cAt);
    }

    // The float16 product of a layout (PtxKernels.TensorCore.cs, …_f16_f32).
    private static string HalfKernel(bool transA, bool transB) => $"gemm_tc_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')}_f16_f32";

    // The float16 tensor-core product of `p` (all its rows and batch entries in one launch) into `cAt`: first the shift of
    // every row of op(a) and every column of op(b) (line_shifts_*: the power of two that brings the line's largest
    // magnitude into [2^14, 2^15), so no value overflows a half and the small ones keep their bits), into scratch memory
    // given back after the launch (stream order keeps it until the kernels are done); the product scales its tiles by
    // them before rounding to halves and its sums back after.
    private void HalfProduct(Dictionary<string, IntPtr> tensorCore, in FloatProduct p, ulong cAt)
    {
        var shifts = Allocate(checked(p.Count * (p.M + p.N)), zeroed: false);
        try
        {
            ulong rows = P(shifts), columns = rows + (ulong)p.Count * (ulong)p.M * sizeof(float);
            // op(a)'s rows: A's rows as stored ([m, k], contiguous), its columns transposed ([k, m]).
            LineShifts(tensorCore, p.A, rows, p.M, p.K, p.TransA ? p.M : p.K, contiguous: !p.TransA, p.Count, p.Mk);
            // op(b)'s columns: B's columns as stored ([k, n]), its rows transposed ([n, k], contiguous).
            LineShifts(tensorCore, p.B, columns, p.N, p.K, p.TransB ? p.K : p.N, contiguous: p.TransB, p.Count, p.Kn);
            TensorCoreRows(tensorCore[HalfKernel(p.TransA, p.TransB)], p, cAt, rows, columns);
        }
        finally
        {
            shifts.Release();
        }
    }

    // line_shifts_{rows,cols}_f32 over `count` matrices `batch` floats apart: `lines` lines of `length` floats, `ld` apart
    // (rows: a warp a line, 8 a block; columns: a thread a line).
    private void LineShifts(Dictionary<string, IntPtr> tensorCore, ulong x, ulong shifts, int lines, int length, int ld, bool contiguous, int count, ulong batch)
    {
        uint perBlock = contiguous ? 8u : 256u;
        Launch(tensorCore[contiguous ? "line_shifts_rows_f32" : "line_shifts_cols_f32"], (uint)((lines + perBlock - 1) / perBlock), (uint)count, 1, 256, 1,
            x, shifts, U(lines), U(length), U(ld), batch);
    }

    // The register-blocked product of `p` into `cAt`: the tile from the SM count, then measured once per shape (both
    // tiles add k terms in the same order). Once known, read without allocating (no candidate array, no closure).
    private void FloatTileRows(int gemmTile, in FloatProduct p, ulong cAt)
    {
        var key = new TuneKey(TuneOp.FloatTile, (p.TransA ? 2 : 0) + (p.TransB ? 1 : 0), TuneSizes.Class(p.Rows), p.N, p.K, TuneSizes.Class(p.Count),
            p.Beta == 0f ? 0 : 1);
        if (!TryTuned(key, FloatTiles, gemmTile, out int tile))
        {
            tile = MeasureFloatTile(key, gemmTile, p, cAt);
        }

        LaunchFloatTile(p, tile, cAt);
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

    public override bool MatMulBiasKernel(Storage a, Storage b, Storage bias, Storage c, int m, int n, int k)
    {
        if (m < 64 || n < 64 || k < 32 || !MixedPrecision.UsesTensorCores || TensorCoreKernels() is not { } tensorCore)
        {
            return false;
        }

        if (MixedPrecision.Current == MatMulPrecision.Float8)
        {
            // fp8 on the fp8 kernels where they loaded; else the caller's composed product (float32, counted there),
            // never the bfloat16 kernel in fp8's place.
            if (!EightBitReady(fp8: true))
            {
                return false;
            }

            Gemm8(true, P(a), k, false, P(b), n, false, P(c), n, m, n, k, 0f, P(bias), GemmEpilogue.None, 0UL);
            return true;
        }

        if (_profile is not null)
        {
            _profileLabel = $"gemm_tc_nn+bias {m}x{n}x{k}";
            _profileFlops = 2.0 * m * n * k;
        }

        LaunchTensor(tensorCore["gemm_tc_nn_f32"], (n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, (m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile,
            PtxKernels.TensorTile, 1, 1, P(a), P(b), P(c), U(m), U(n), U(k), F(0f), 0UL, 0UL, 0UL, P(bias), U(k), U(n), U(n), 0UL);
        Interlocked.Increment(ref TensorCoreLaunches);
        return true;
    }

    bool IMatrixUnitBackend.MatMulLowRank(Storage a, Storage b, Storage c, int m, int n, int k, bool transB, float beta, Storage u, Storage v, int rank)
    {
        if (m == 0 || n == 0 || k < 16 || rank is < 1 or > 32 || !MixedPrecision.UsesTensorCores || MixedPrecision.Current == MatMulPrecision.Float8
            || TensorCoreKernels() is not { } tensorCore || !tensorCore.TryGetValue(transB ? "gemm_tc_nt_lr_f32" : "gemm_tc_nn_lr_f32", out var function))
        {
            return false;
        }

        if (_profile is not null)
        {
            _profileLabel = $"gemm_tc_{(transB ? "nt" : "nn")}_lr {m}x{n}x{k}+{rank}";
            _profileFlops = 2.0 * m * n * (k + rank);
        }

        void Run(int splits, ulong target) =>
            LaunchTensor(function, (n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, (m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile,
                PtxKernels.TensorTile, splits, (uint)splits, P(a), P(b), target, U(m), U(n), U(k), F(beta), 0UL, 0UL, 0UL, 0UL,
                U(k), U(transB ? k : n), U(n), 0UL, P(u), P(v), U(rank));
        Run(TensorSplits(m, n, k, beta, P(c), n, transB ? 5 : 4, Run, rank), P(c));
        Interlocked.Increment(ref TensorCoreLaunches);
        return true;
    }

    bool IMatrixUnitBackend.BFloat16TransposedMatMul(Storage a, Storage packed, Storage c, int m, int n, int k, float beta, Storage? u, Storage? v, int rank)
    {
        if (m == 0 || n == 0 || k < 16 || u is not null && rank is < 1 or > 32 || !MixedPrecision.UsesTensorCores
            || MixedPrecision.Current == MatMulPrecision.Float8 || TensorCoreKernels() is not { } tensorCore
            || !tensorCore.TryGetValue("gemm_tc_nt_bf16w_lr_f32", out var function))
        {
            return false;
        }

        if (_profile is not null)
        {
            _profileLabel = $"gemm_tc_nt_bf16w{(u is null ? "" : "_lr")} {m}x{n}x{k}{(u is null ? "" : $"+{rank}")}";
            _profileFlops = 2.0 * m * n * (k + (u is null ? 0 : rank));
        }

        void Run(int splits, ulong target) =>
            LaunchTensor(function, (n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, (m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile,
                PtxKernels.TensorTile, splits, (uint)splits, P(a), P(packed), target, U(m), U(n), U(k), F(beta), 0UL, 0UL, 0UL, 0UL,
                U(k), U((k + 1) / 2), U(n), 0UL, u is null ? 0UL : P(u), v is null ? 0UL : P(v), U(u is null ? 0 : rank));
        Run(TensorSplits(m, n, k, beta, P(c), n, 6, Run, u is null ? 0 : rank), P(c));
        Interlocked.Increment(ref TensorCoreLaunches);
        return true;
    }

    bool IMatrixUnitBackend.GemmStrided(Storage a, long aOffset, int lda, bool transA, Storage b, long bOffset, int ldb, bool transB,
        Storage c, long cOffset, int ldc, int m, int n, int k, float beta, Storage? bias, GemmEpilogue epilogue,
        Storage? aux, long auxOffset)
    {
        if (m == 0 || n == 0 || TensorCoreKernels() is not { } tensorCore)
        {
            return false;
        }

        if (MixedPrecision.Current == MatMulPrecision.Float8)
        {
            // fp8 on the fp8 kernels where they loaded; else the caller's composed products (float32, counted there),
            // never the bfloat16 kernels in fp8's place.
            if (!EightBitReady(fp8: true) || k < 16)
            {
                return false;
            }

            Gemm8(true, P(a) + (ulong)aOffset * 4, lda, transA, P(b) + (ulong)bOffset * 4, ldb, transB, P(c) + (ulong)cOffset * 4, ldc, m, n, k, beta,
                bias is null ? 0UL : P(bias), epilogue, aux is null ? 0UL : P(aux) + (ulong)auxOffset * 4);
            return true;
        }

        if (PtxKernels.GemmKernel(transA, transB, epilogue) is not { } kernel || !tensorCore.TryGetValue(kernel, out var function))
        {
            return false;
        }

        if (_profile is not null)
        {
            _profileLabel = $"gemm_tc_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')}{(epilogue == GemmEpilogue.None ? "" : epilogue == GemmEpilogue.Gelu ? "+gelu" : "+gelu'")}"
                            + $"{(bias is null ? "" : "+bias")} {m}x{n}x{k}";
            _profileFlops = 2.0 * m * n * k;
        }

        ulong aAt = P(a) + (ulong)aOffset * 4, bAt = P(b) + (ulong)bOffset * 4, cAt = P(c) + (ulong)cOffset * 4;
        ulong biasAt = bias is null ? 0UL : P(bias), auxAt = aux is null ? 0UL : P(aux) + (ulong)auxOffset * 4;
        int columnTiles = (n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile, rowTiles = (m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile;
        void Run(int splits, ulong target)
        {
            ReadOnlySpan<ulong> args = [aAt, bAt, target, U(m), U(n), U(k), F(beta), 0UL, 0UL, 0UL, biasAt, U(lda), U(ldb), U(ldc), auxAt];
            if (epilogue == GemmEpilogue.None)
            {
                LaunchTensor(function, columnTiles, rowTiles, PtxKernels.TensorTile, splits, (uint)splits, args);
            }
            else
            {
                Launch(function, (uint)columnTiles, (uint)rowTiles, 1, PtxKernels.TensorThreads, 1, args);       // GELU epilogues: never split
            }
        }

        Run(epilogue == GemmEpilogue.None ? TensorSplits(m, n, k, beta, cAt, ldc, 8 + (transA ? 2 : 0) + (transB ? 1 : 0) + (bias is null ? 0 : 4), Run, lda, ldb) : 1, cAt);
        Interlocked.Increment(ref TensorCoreLaunches);
        return true;
    }

    /// <summary>Benchmarks only: the k splits of plain tensor-core products instead of the heuristic's (1: none).</summary>
    internal static int? TensorSplitsOverride { get; set; }

    // k splits of a plain tensor-core product with fewer than 4 output tiles per SM and a long k (weight gradients). Before
    // measuring: about 16 blocks per SM, at most 8 splits of 1024 k or more, or for a few output tiles (a LoRA adapter's
    // gradients) up to 64 of 256 or more. Then measured once per shape on this card (see CudaBackend.Tuning.cs): `run`
    // launches the product with a split count into an output address; `variant` names the kernel (numbers, so the key
    // allocates nothing). The kernel adds the splits in split order (LaunchTensor). Products split with beta 1 (measured
    // into scratch memory, since they add to c) or 0 with contiguous rows (measured into c, which the final launch writes
    // again), the ones measured so far. `extra`, `extra2`: what else tells shapes apart.
    private int TensorSplits(int m, int n, int k, float beta, ulong c, int ldc, int variant, Action<int, ulong> run, int extra = 0, int extra2 = 0)
    {
        if (beta != 1f && (beta != 0f || ldc != n))
        {
            return 1;
        }

        int sms = Math.Max(1, _multiprocessors);
        int tiles = ((m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile) * ((n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile);
        int wanted = TensorSplitsOverride ?? (tiles >= 4 * sms ? 1 : (16 * sms + tiles - 1) / tiles);
        int limit = tiles <= 8 ? Math.Min(64, k / 256) : Math.Min(8, k / 1024);
        int splits = Math.Clamp(wanted, 1, Math.Max(1, Math.Min(limit, MaxSplits(tiles))));
        if (TensorSplitsOverride is null && tiles < 4 * sms)
        {
            // Once known, read without allocating (no candidate array, no closure).
            int formula = splits;
            Span<int> candidates = stackalloc int[SplitCountsLength];
            candidates = candidates[..SplitCounts(Math.Min(Math.Min(64, k / 128), MaxSplits(tiles)), candidates)];
            var key = new TuneKey(TuneOp.TensorSplits, variant * 2 + (beta == 0f ? 0 : 1), TuneSizes.Class(m), n, k, ldc, extra, extra2);
            if (!TryTuned(key, candidates, formula, out splits))
            {
                splits = MeasureTensorSplits(key, candidates.ToArray(), formula, m, n, beta, c, ldc, run);
            }
        }

        return splits;
    }

    // Measures TensorSplits' count: with beta 0 into c (the final launch writes it again), with beta 1 into scratch memory
    // (the formula's count when there is no room for it).
    private int MeasureTensorSplits(TuneKey key, int[] candidates, int formula, int m, int n, float beta, ulong c, int ldc, Action<int, ulong> run)
    {
        if (beta == 0f)
        {
            return Tune(key, candidates, formula, count => run(count, c));
        }

        int splits = formula;
        WithScratch((long)(m - 1) * ldc + n, scratch => splits = Tune(key, candidates, formula, count => run(count, scratch)));
        return splits;
    }

    // The most k splits a tensor-core product with `tiles` output tiles takes: about 16 blocks per SM (TensorSplits' own
    // aim, rounded the same way). The ordered sum keeps one partial tile per block (LaunchTensor), so its workspace follows
    // the device's size, not k.
    private int MaxSplits(int tiles) => Math.Max(1, (16 * Math.Max(1, _multiprocessors) + tiles - 1) / Math.Max(1, tiles));

    // A tensor-core product's launch (PtxKernels.TensorCore.cs, mode 0): columnTiles × rowTiles × gridZ blocks; `args` are
    // the kernel's arguments but its last two, the split-k sum's workspace and counters, added here. With more than one
    // split each block writes its partial tile (tileRows × 128 floats) to the workspace, taken from the pool and given back
    // after the launch (stream order keeps it until the kernel is done), and the last block of each output tile, counted in
    // the shared split counters (which it leaves zero), adds them in split order: the same sums on every run and for every
    // row (rule 86), where atomic additions summed in the order the blocks finished.
    private void LaunchTensor(IntPtr function, int columnTiles, int rowTiles, int tileRows, int splits, uint gridZ, params ReadOnlySpan<ulong> args) =>
        LaunchTensorSharing(function, columnTiles, rowTiles, tileRows, splits, gridZ, 0, args);

    // The same with `shared` bytes of dynamic shared memory. They are named here, not before the call: the workspace may be
    // refused, and a setting left on the thread would go to whatever launches next.
    internal void LaunchTensorSharing(IntPtr function, int columnTiles, int rowTiles, int tileRows, int splits, uint gridZ, uint shared, ReadOnlySpan<ulong> args)
    {
        Span<ulong> all = stackalloc ulong[args.Length + 2];
        args.CopyTo(all);
        all[^2] = 0UL;
        all[^1] = 0UL;
        Storage? part = null;
        if (splits > 1)
        {
            int tiles = columnTiles * rowTiles;
            part = Allocate(checked(splits * tiles * tileRows * PtxKernels.TensorTile), zeroed: false);
            all[^2] = P(part);
            all[^1] = P(SplitCounters(tiles));
        }

        try
        {
            t_sharedBytes = shared;
            Launch(function, (uint)columnTiles, (uint)rowTiles, gridZ, (uint)PtxKernels.TensorThreadsOf(tileRows), 1, all);
        }
        finally
        {
            part?.Release();
        }
    }

    // The 8-bit products and their quantizers loaded (each where the device reaches its module's declared PTX target:
    // PtxKernels.Float8Target for FP8, PtxKernels.TensorCoreTarget for INT8).
    // Benchmarks: x [rows][ld] quantized by rows (the a operand's quantizer).
    internal void QuantizeRowsForBenchmark(bool fp8, Storage x, int ld, Storage output, Storage scale, int rows, int k) =>
        QuantizeOperand(fp8, P(x), ld, byRows: true, output, scale, rows, k, PtxKernels.EightBitPaddedK(k));

    internal bool EightBitReady(bool fp8)
    {
        return TensorKernel(fp8 ? "gemm8_e4m3_f32" : "gemm8_s8_f32") is not null && TensorKernel(fp8 ? "quant_rows_e4m3" : "quant_rows_s8") is not null;
    }

    // c = beta·c + f(op(a)·op(b)) on 8-bit tensor cores (addresses in bytes, strides in floats): op(a) is quantized per row
    // and op(b) per column into k-major bytes (padded to a multiple of 64 k), then the 8-bit product applies the scales.
    internal void Gemm8(bool fp8, ulong a, int lda, bool transA, ulong b, int ldb, bool transB, ulong c, int ldc, int m, int n, int k,
        float beta, ulong bias, GemmEpilogue epilogue, ulong aux)
    {
        int kp = PtxKernels.EightBitPaddedK(k);
        // op(a) [m, k]: stored [m][lda] (rows) or, transposed, [k][lda] (columns). op(b) needs [n][k]: stored
        // transposed [n][ldb] (rows) or as is, [k][ldb] (columns).
        var (a8, sa, ownA) = Quantized(fp8, a, lda, byRows: !transA, m, k, kp);
        var (b8, sb, ownB) = Quantized(fp8, b, ldb, byRows: transB, n, k, kp);
        try
        {
            if (_profile is not null)
            {
                _profileLabel = $"gemm8_{(fp8 ? "e4m3" : "s8")}_{(transA ? 't' : 'n')}{(transB ? 't' : 'n')}"
                                + $"{(epilogue == GemmEpilogue.None ? "" : epilogue == GemmEpilogue.Gelu ? "+gelu" : "+gelu'")}{(bias == 0 ? "" : "+bias")} {m}x{n}x{k}";
                _profileFlops = 2.0 * m * n * k;
            }

            t_sharedBytes = PtxKernels.EightBitShared;
            Launch(TensorKernel(PtxKernels.EightBitKernel(fp8, epilogue))!.Value, (uint)((n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile),
                (uint)((m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile), 1, PtxKernels.TensorThreads, 1,
                P(a8), P(b8), c, U(m), U(n), U(kp), F(beta), P(sa), P(sb), bias, U(kp), U(kp), U(ldc), aux);
            Interlocked.Increment(ref TensorCoreLaunches);
        }
        finally
        {
            if (ownA)
            {
                a8.Release();
                sa.Release();
            }

            if (ownB)
            {
                b8.Release();
                sb.Release();
            }
        }
    }

    int IFloat8Backend.PaddedK(int k) => EightBitReady(fp8: true) ? PtxKernels.EightBitPaddedK(k) : 0;

    bool IFloat8Backend.Float8QuantizeWeight(Storage w, int k, int n, Storage values, Storage scales)
    {
        if (!EightBitReady(fp8: true))
        {
            return false;
        }

        // The columns of w [k][n] become rows of k bytes: exact maxima (not the delayed ones), once.
        var amax = Allocate(n, zeroed: true);
        try
        {
            Launch(TensorKernel("absmax_cols_e4m3")!.Value, (uint)((n + 255) / 256), (uint)((k + 63) / 64), 1, 256, 1, P(w), P(amax), U(n), U(k), U(n), U(64));
            QuantizeColumnsWithMaxima(true, P(w), n, values, scales, n, k, PtxKernels.EightBitPaddedK(k), amax, null);
        }
        finally
        {
            amax.Release();
        }

        return true;
    }

    bool IFloat8Backend.Float8MatMul(Storage x, int m, int k, Storage values, Storage scales, int n, Storage y, float beta)
    {
        if (m == 0 || n == 0 || !EightBitReady(fp8: true))
        {
            return false;
        }

        int kp = PtxKernels.EightBitPaddedK(k);
        var (x8, sx, owned) = Quantized(true, P(x), k, byRows: true, m, k, kp);
        try
        {
            if (_profile is not null)
            {
                _profileLabel = $"gemm8_e4m3_nn_fp8w {m}x{n}x{k}";
                _profileFlops = 2.0 * m * n * k;
            }

            t_sharedBytes = PtxKernels.EightBitShared;
            Launch(TensorKernel(PtxKernels.EightBitKernel(true, GemmEpilogue.None))!.Value, (uint)((n + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile),
                (uint)((m + PtxKernels.TensorTile - 1) / PtxKernels.TensorTile), 1, PtxKernels.TensorThreads, 1,
                P(x8), P(values), P(y), U(m), U(n), U(kp), F(beta), P(sx), P(scales), 0UL, U(kp), U(kp), U(n), 0UL);
            Interlocked.Increment(ref TensorCoreLaunches);
        }
        finally
        {
            if (owned)
            {
                x8.Release();
                sx.Release();
            }
        }

        return true;
    }

    // Quantized operands kept while a ReuseQuantizedOperands scope is open (on the thread that opened it).
    [ThreadStatic]
    private static Dictionary<(ulong Address, int Ld, bool ByRows, int Rows, int K, bool Fp8), (Storage Values, Storage Scales)>? t_reuse;

    // The operand quantized (or the kept copy): Owned = the caller releases it.
    private (Storage Values, Storage Scales, bool Owned) Quantized(bool fp8, ulong x, int ld, bool byRows, int rows, int k, int kp)
    {
        var key = (x, ld, byRows, rows, k, fp8);
        if (t_reuse is { } reuse && reuse.TryGetValue(key, out var kept))
        {
            return (kept.Values, kept.Scales, false);
        }

        var values = Allocate(Math.Max(1, rows * kp / 4), zeroed: false);
        var scales = Allocate(rows, zeroed: false);
        QuantizeOperand(fp8, x, ld, byRows, values, scales, rows, k, kp);
        if (t_reuse is { } open)
        {
            open[key] = (values, scales);
            return (values, scales, false);
        }

        return (values, scales, true);
    }

    public override IDisposable? ReuseQuantizedOperands()
    {
        if (t_reuse is not null || t_rounded is not null)
        {
            return null;                                            // nested
        }

        switch (MixedPrecision.Current)
        {
            case MatMulPrecision.Float8:
                t_reuse = [];
                return new ReuseScope();
            case MatMulPrecision.BFloat16:
                t_rounded = [];
                return new ReuseScope();
            default:
                return null;                                        // nothing is quantized or rounded
        }
    }

    private sealed class ReuseScope : IDisposable
    {
        public void Dispose()
        {
            if (t_reuse is { } reuse)
            {
                t_reuse = null;
                foreach (var (values, scales) in reuse.Values)
                {
                    values.Release();
                    scales.Release();
                }
            }

            if (t_rounded is { } rounded)
            {
                t_rounded = null;
                foreach (var panels in rounded.Values)
                {
                    panels.Release();
                }
            }
        }
    }

    // out [rows][kp] bytes (k-major) + scale [rows] from x: byRows: x rows [rows][ld] of `k` values; else x [k][ld] whose
    // `rows` columns become the output rows.
    private void QuantizeOperand(bool fp8, ulong x, int ld, bool byRows, Storage output, Storage scale, int rows, int k, int kp)
    {
        if (byRows)
        {
            Launch(TensorKernel(fp8 ? "quant_rows_e4m3" : "quant_rows_s8")!.Value, (uint)rows, 1, 1, 256, 1, x, P(output), P(scale), U(ld), U(kp), U(rows), U(k));
            return;
        }

        const int Chunk = 64;
        bool delayed = fp8 && DelayedColumnScaling && _captureThread == 0;
        var key = (x, ld, rows, k);
        if (delayed)
        {
            Storage? kept;
            lock (_keptMaxima)
            {
                _keptMaxima.Remove(key, out kept);
            }

            if (kept is not null)
            {
                var record = Allocate(rows, zeroed: true);
                QuantizeColumnsDelayed(fp8, x, ld, output, scale, rows, k, kp, kept, record);
                kept.Release();
                Keep(key, record);
                return;
            }
        }

        var amax = Allocate(rows, zeroed: true);
        bool keepAmax = false;
        try
        {
            Launch(TensorKernel(fp8 ? "absmax_cols_e4m3" : "absmax_cols_s8")!.Value, (uint)((rows + 255) / 256), (uint)((k + Chunk - 1) / Chunk), 1, 256, 1,
                x, P(amax), U(ld), U(k), U(rows), U(Chunk));
            QuantizeColumnsWithMaxima(fp8, x, ld, output, scale, rows, k, kp, amax, null);
            if (delayed)
            {
                Keep(key, amax);                                    // the first time: exact maxima, kept for the next
                keepAmax = true;
            }
        }
        finally
        {
            if (!keepAmax)
            {
                amax.Release();
            }
        }
    }

    private void Keep((ulong X, int Ld, int Rows, int K) key, Storage maxima)
    {
        lock (_keptMaxima)
        {
            if (_keptMaxima.Count >= 4096)
            {
                foreach (var old in _keptMaxima.Values)
                {
                    old.Release();
                }

                _keptMaxima.Clear();
            }

            if (_keptMaxima.Remove(key, out var previous))
            {
                previous.Release();
            }

            _keptMaxima[key] = maxima;
        }
    }

    // The column quantization with given maxima (one per output row: the absmax_cols result, or maxima kept from an
    // earlier pass for delayed scaling: with `record` set they are doubled as headroom, larger values saturating);
    // `record` (zeroed) receives this x's maxima.
    internal void QuantizeColumnsWithMaxima(bool fp8, ulong x, int ld, Storage output, Storage scale, int rows, int k, int kp, Storage maxima,
        Storage? record)
    {
        Launch(TensorKernel(fp8 ? "quant_cols_e4m3" : "quant_cols_s8")!.Value, (uint)((rows + 31) / 32), (uint)(kp / 32), 1, 32, 8,
            x, P(output), P(maxima), P(scale), U(ld), U(kp), U(k), U(rows), record is null ? 0UL : P(record), 0UL);
    }

    // Delayed scaling: quantized with twice the kept maxima (headroom: step-to-step growth does not saturate) while
    // recording x's own, then the correction pass quantizes again, with the recorded maxima, the 32-column strips where a
    // value more than doubled and saturated (a few blocks per strip, which return at once when none did). FP8's exponent
    // keeps the relative precision the same under the larger scale.
    internal void QuantizeColumnsDelayed(bool fp8, ulong x, int ld, Storage output, Storage scale, int rows, int k, int kp, Storage kept,
        Storage record)
    {
        QuantizeColumnsWithMaxima(fp8, x, ld, output, scale, rows, k, kp, kept, record);
        Launch(TensorKernel(fp8 ? "quant_cols_e4m3" : "quant_cols_s8")!.Value, (uint)((rows + 31) / 32), (uint)Math.Min(kp / 32, 4), 1, 32, 8,
            x, P(output), P(record), P(scale), U(ld), U(kp), U(k), U(rows), 0UL, P(kept));
    }

    /// <summary>
    /// FP8 training: column operands are quantized with the maxima the same operand (address and shape) had the last
    /// time, measured in the same pass, plus a correction pass for columns that grew (one read of x instead of two).
    /// Off by default; IDRAK_FP8_DELAYED=1 turns it on.
    /// </summary>
    internal static bool DelayedColumnScaling { get; set; } = Environment.GetEnvironmentVariable("IDRAK_FP8_DELAYED") is "1" or "true";

    // Kept column maxima per operand (address, leading dimension, columns, rows), bounded: cleared past 4096 entries.
    private readonly Dictionary<(ulong X, int Ld, int Rows, int K), Storage> _keptMaxima = [];

    // Benchmarks and tests: the column quantization of x [k][ld] (rows = its columns) by the two-launch pair (variant 0),
    // with given maxima, recording x's own (2), or that plus the correction pass (3: delayed scaling as training uses it;
    // record zeroed).
    internal void QuantizeColumnsVariant(bool fp8, Storage x, int ld, Storage output, Storage scale, int rows, int k, int variant,
        Storage? maxima = null, Storage? record = null)
    {
        if (variant == 2)
        {
            QuantizeColumnsWithMaxima(fp8, P(x), ld, output, scale, rows, k, PtxKernels.EightBitPaddedK(k), maxima!, record);
            return;
        }

        if (variant == 3)
        {
            QuantizeColumnsDelayed(fp8, P(x), ld, output, scale, rows, k, PtxKernels.EightBitPaddedK(k), maxima!, record!);
            return;
        }

        QuantizeOperand(fp8, P(x), ld, byRows: false, output, scale, rows, k, PtxKernels.EightBitPaddedK(k));
    }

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

    public override void AdamStep8BitKernel(Storage p, Storage g, Storage m, Storage v, Storage absMax, Storage map, int n, float lr, float beta1, float beta2, float eps,
        float gradientScale, float decay)
    {
        int blocks = (n + EightBitMoments.BlockSize - 1) / EightBitMoments.BlockSize;
        LaunchRows(K("adam8_f32"), blocks, P(p), P(g), P(m), P(v), P(absMax), P(map),
            F(lr), F(beta1), F(beta2), F(1f - beta1), F(1f - beta2), F(eps), U(n), F(gradientScale), F(decay), U(blocks));
    }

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
        uint shared = t_sharedBytes;
        bool cooperative = t_cooperative;
        (t_sharedBytes, t_cooperative) = (0, false);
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

            LaunchStaged(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, cooperative, pointers, args);
        }
    }

    private void LaunchStaged(IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint shared, bool cooperative,
        void** pointers, ReadOnlySpan<ulong> args)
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

        int result = cooperative
            ? cuLaunchCooperativeKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers)
            : cuLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, _stream, pointers, null);
        bool refused = result != 0;
        if (!refused && DebugLaunches && _captureFree is null)
        {
            result = cuStreamSynchronize(_stream);                         // debugging aid: every kernel waited for, so the one that faults is named
        }

        if (result != 0)
        {
            string name = _signatures.TryGetValue(function, out var failed) ? failed.Name : $"0x{function:X}";
            var shown = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                shown.Add($"0x{args[i]:X}");
            }

            throw new CudaException($"Kernel {name} {(refused ? "was refused" : "failed")} (grid {gridX}×{gridY}×{gridZ}, block {blockX}×{blockY}×{blockZ}, "
                + $"{shared} shared bytes{(cooperative ? ", cooperative" : "")}; arguments {string.Join(", ", shown)}): {CudaDriver.Describe(result)}");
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

        ulong pointer = storage.Pointer;
        return pointer != 0 || !storage.Evicted ? pointer : Returned(storage);
    }

    // The address of a storage whose values wait in system memory, back on the device. It may be an argument of a launch whose
    // settings are named already: they are kept for it, and dropped with it when the device has no room.
    private static ulong Returned(CudaStorage storage)
    {
        var settings = (t_sharedBytes, t_cooperative);
        (t_sharedBytes, t_cooperative) = (0, false);
        BringBack(storage);
        (t_sharedBytes, t_cooperative) = settings;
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
