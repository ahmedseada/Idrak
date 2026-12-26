// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Operations;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

internal sealed class CudaStorage(CudaBackend backend, ulong pointer, int length, int capacity) : Storage(backend, length)
{
    public ulong Pointer = pointer;                                     // 0 while evicted (Backend.Evict)

    /// <summary>The block its words live in (<see cref="Pointer"/> its address), null while evicted and for a view of another's.</summary>
    public CudaBlock? Block;

    /// <summary>
    /// While a copy of an offloaded storage is staged on the CUDA device (see CudaBackend.Offload.cs): the system-memory block it
    /// lives in, with <see cref="Pointer"/> on the copy in device memory; null otherwise.
    /// </summary>
    public CudaBlock? HomeBlock;

    /// <summary>The address of <see cref="HomeBlock"/>; 0 where none.</summary>
    public ulong Home => HomeBlock?.Pointer ?? 0;

    /// <summary>A storage of <paramref name="length"/> floats in <paramref name="block"/>.</summary>
    public CudaStorage(CudaBackend backend, CudaBlock block, int length) : this(backend, block.Pointer, length, block.Capacity) => Block = block;

    /// <summary>Its words now live in <paramref name="block"/> (null: nowhere, evicted).</summary>
    public void Put(CudaBlock? block) => (Block, Pointer, Capacity) = (block, block?.Pointer ?? 0, block?.Capacity ?? Capacity);

    /// <summary>The shapes of the products over it already reported, decided and while a tie (CudaBackend.FirstSaid: a bit each), made the first time.</summary>
    public ulong[]? Said;

    /// <summary>Its place in each of its backend's storage sets (CudaStorageSet: cold, away, tables, prefetched), −1 where none.</summary>
    public readonly int[] SetPlaces = [-1, -1, -1, -1];

    /// <summary>While a background copy of it is under way (CudaBackend.Offload.cs, Prefetch): the copy's block and the batch.</summary>
    public (CudaBlock Block, CudaBackend.PrefetchBatch Batch) PrefetchCopy;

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

    private readonly IntPtr _context;

    /// <summary>
    /// All work runs on this (blocking) stream rather than the legacy default stream, because only work on an
    /// explicit stream can be recorded into a CUDA Graph. Synchronous copies on the legacy stream still order
    /// correctly with it.
    /// </summary>
    private readonly IntPtr _stream;

    /// <summary>Non-null while a graph is being recorded: blocks freed during capture, owned by the graph, by their floats.</summary>
    private Stack<CudaBlock>?[]? _captureFree;

    /// <summary>
    /// Work on the stream (launches, copies, allocation, synchronization) holds this for reading; recording a graph
    /// holds it for writing from BeginCapture to EndCapture. Recording captures everything issued on the stream, and
    /// the driver refuses synchronous copies and synchronization while it records, so other threads wait until the
    /// recording ends rather than landing in the graph or failing. The recording thread's own work still goes through.
    /// One gate for every backend of the device (<see cref="CreateSeparate"/>: a simulated cluster's ranks carved from one
    /// CUDA device): they share the device's primary context, whose synchronous copies and synchronization wait on every blocking
    /// stream in it, so another rank's download while one rank records fails both (CUDA_ERROR_STREAM_CAPTURE_IMPLICIT,
    /// _UNSUPPORTED) unless it waits for the recording too.
    /// </summary>
    private readonly ReaderWriterLockSlim _streamGate;

    // The stream gate of each device (by ordinal), shared by its backends: one made for each device up front.
    private static readonly ReaderWriterLockSlim[] StreamGates = CreateStreamGates();

    private static ReaderWriterLockSlim[] CreateStreamGates()
    {
        var gates = new ReaderWriterLockSlim[Instances.Length];
        for (int i = 0; i < gates.Length; i++)
        {
            gates[i] = new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion);
        }

        return gates;
    }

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
    // The cached device blocks (the driver's alone and chunks' ranges) by size class (SizeClasses: a request rounded up to
    // its class, a block reused only within it), a stack each at the class's place.
    private readonly Stack<CudaBlock>?[] _pool = new Stack<CudaBlock>?[SizeClasses.Count];
    private readonly MemoryAccountant _memory;
    private readonly int _multiprocessors;
    private readonly long _totalMemory;

    /// <summary>Memory kept free on this CUDA device (ComputeResources.GpuMemoryReserve, else a sixteenth of it, at least the floor: DeviceMemoryFloors).</summary>
    internal long MemoryReserve => DeviceMemoryFloors.Reserve(ComputeResources.GpuMemoryReserve, ComputeResources.GpuMemoryReserveFloor, Interlocked.Read(ref _reserveFloor), _totalMemory);

    /// <summary>Memory kept free when offloaded tensors come back (ComputeResources.OffloadReturnHeadroom, else an eighth, at least the floor: DeviceMemoryFloors).</summary>
    internal long ReturnHeadroom => DeviceMemoryFloors.Headroom(ComputeResources.OffloadReturnHeadroom, ComputeResources.OffloadReturnHeadroomFloor, Volatile.Read(ref _largestTransient), _totalMemory);

    // The reserve's measured floor: what the driver took for this backend beyond Idrak's own allocations: the context's
    // setup (its stream and stack limit), each module it loads (LoadModule) and each kernel's first launch (LaunchStaged:
    // lazy loading defers a kernel's allocation in the driver to it), added up, each over a window less what every backend
    // of the process took from the device's driver in it (DriverHeld: another thread's weights read in while a kernel
    // compiles are Idrak's, not the driver's), and never above what the device holds outside the library when it is
    // measured (its total less its free memory less DriverHeld); and the return headroom's: the most a step has needed above
    // what was in use when it began (NoteStepTransient, at each step's boundary).
    private long _reserveFloor, _largestTransient;

    // The bytes every CUDA backend of the process holds from each device's driver (cuMemAlloc less cuMemFree: TakeFromDriver,
    // GiveToDriver), raised before a take and lowered after a give-back, so no window around a module's load counts one of
    // Idrak's own allocations as the driver's.
    private static readonly long[] s_driverHeld = new long[Instances.Length];

    /// <summary>The bytes every CUDA backend of the process holds from this device's driver (DriverTook; tests).</summary>
    internal long DriverHeld => Interlocked.Read(ref s_driverHeld[_ordinal]);

    /// <summary>What this device holds outside the library now: its total less its free memory less <see cref="DriverHeld"/> (the driver's context and kernels, other programs).</summary>
    internal long HeldOutside => DriverFree() is var free and >= 0 ? Math.Max(0, _totalMemory - free - DriverHeld) : 0;

    // Device memory from the driver, counted in DriverHeld before it is asked for (taken back where the driver refuses).
    private int TakeFromDriver(out ulong pointer, long bytes)
    {
        Interlocked.Add(ref s_driverHeld[_ordinal], bytes);
        int result = cuMemAlloc(out pointer, (nuint)bytes);
        if (result != 0)
        {
            Interlocked.Add(ref s_driverHeld[_ordinal], -bytes);
        }

        return result;
    }

    // Device memory back to the driver, taken out of DriverHeld once the driver has it.
    private int GiveToDriver(ulong pointer, long bytes)
    {
        int result = cuMemFree(pointer);
        if (result == 0)
        {
            Interlocked.Add(ref s_driverHeld[_ordinal], -bytes);
        }

        return result;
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

        DeviceMemoryFloors.AddDriverGrowth(ref _reserveFloor, window.Free, after, window.Held, held, _totalMemory);
    }

    /// <summary>Runs <paramref name="inside"/> in a window toward the reserve's floor, as a module's load is (tests: what another thread takes in it is not the driver's).</summary>
    internal void MeasureDriverWindow(Action inside)
    {
        var window = DriverWindow();
        inside();
        DriverTook(window);
    }

    /// <summary>The reserve's and the return headroom's measured floors (DeviceMemoryFloors; tests and diagnostics).</summary>
    internal (long Reserve, long Headroom) MeasuredFloors => (Interlocked.Read(ref _reserveFloor), Volatile.Read(ref _largestTransient));

    // The driver's free memory on the current context, or -1 where it does not say.
    private static long DriverFree() => cuMemGetInfo(out nuint free, out _) == 0 ? (long)free : -1;

    // A step's boundary (Rebalance, KeepFree): the most it needed above what it left, kept where it is the most yet.
    private void NoteStepTransient()
    {
        long transient = _memory.TakeTransient();
        long kept = Volatile.Read(ref _largestTransient);
        while (transient > kept && Interlocked.CompareExchange(ref _largestTransient, transient, kept) is var seen && seen != kept)
        {
            kept = seen;
        }
    }
    private readonly int _computeMajor, _computeMinor;
    private readonly string _deviceName;
    private readonly int _driverVersion;                                         // the CUDA version the driver supports (13000 = 13.0)

    // What the device reports, and the kernel shapes derived from it (CudaDeviceLimits.cs).
    private readonly CudaDeviceLimits _limits;
    private readonly KernelShapes _shapes;

    // The library build and its kernels' hash (TuningCache.LibraryBuild over the main module as this device loads it first).
    private readonly string _kernelsBuild;

    /// <summary>What this CUDA device reports about itself (tests and diagnostics).</summary>
    internal CudaDeviceLimits Limits => _limits;

    /// <summary>The kernel shapes generated for this CUDA device (tests and diagnostics).</summary>
    internal KernelShapes Shapes => _shapes;

    /// <summary>
    /// What a launch takes beside its grid, block and arguments, handed to the launch itself (never left on a thread for
    /// the next one): its dynamic shared memory (bytes), whether it is cooperative (cuLaunchCooperativeKernel: every block
    /// resident at once), whether it may run again as it is (<see cref="MayRepeat"/>: a measurement replays it before its
    /// timed runs, as the product's neighbour in the step), whether it waits for the kernel before it to end though its
    /// kernel is a programmatic dependent (a measured choice: IndependentLane), the floating-point operations a profile
    /// rates its kernel by, and the split of each SM's L1 and shared memory its lane gives its kernel (<see cref="LaneCarve"/>;
    /// none by default).
    /// </summary>
    internal readonly record struct LaunchSettings(uint Shared = 0, bool Cooperative = false, bool Repeatable = false, bool Independent = false, double Flops = 0,
        LaneCarve Carve = default);

    // The kernels timed while GpuProfiler runs, in the order each was first launched (null otherwise): each kernel holds its
    // own times (CudaFunction's), this list only where they are.
    private List<CudaFunction>? _profile;
    private (IntPtr Start, IntPtr End) _profileEvents;

    void IKernelProfiler.StartProfile() => _profile = [];

    IReadOnlyList<KernelProfile> IKernelProfiler.StopProfile()
    {
        var profile = _profile ?? [];
        _profile = null;
        var entries = new KernelProfile[profile.Count];
        lock (profile)
        {
            for (int i = 0; i < entries.Length; i++)
            {
                var f = profile[i];
                entries[i] = new KernelProfile(f.Name, f.ProfiledCalls, f.ProfiledTicks, f.ProfiledFlops);
                (f.ProfiledCalls, f.ProfiledTicks, f.ProfiledFlops, f.Profiled) = (0, 0, 0, false);
            }
        }

        return entries;
    }

    public override BackendCapabilities Capabilities { get; } = new()
    {
        FewRows = PtxKernels.GemvRows,
        DecodeAttentionHeadDim = PtxKernels.DecodeMaxDim,
        TiledAttentionHeadDim = PtxKernels.FlashMaxDim,                    // set with the span kernels' head sizes (SpanHeadDim) once the limits are read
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

    // Whether this device launches the library's kernels as programmatic dependents: compute 9.0 and later have
    // griddepcontrol (a kernel's launch and its blocks' start overlap the last blocks of the kernel before it); without it
    // (an older device, or IDRAK_CUDA_HIDE=pdl) each kernel starts once the one before has ended, as before part eight.
    private bool DependentLaunches => (_limits.Features & CudaFeatures.DependentLaunch) != 0;

    // The form this device's modules are generated in first (PtxKernels.PtxForm): at the PTX ISA and target of this driver
    // and device (CudaDeviceLimits.PtxVersion, Target), as programmatic dependents where the device launches them so; as
    // written where IDRAK_CUDA_HIDE=plain keeps the driver to the plain texts.
    private PtxKernels.PtxForm FirstForm => _limits.PlainOnly ? PtxKernels.PtxForm.AsWritten : new(DependentLaunches, _limits.PtxVersion, _limits.Target);

    // A module's text generated in this device's first form (PtxText: generated again in another where that does not load),
    // its header written through the PtxHeader its generator is handed.
    private PtxText Ptx(Func<PtxKernels.PtxHeader, string> build) => new(FirstForm, build);

    // A module's text and what its generator made with it (`made`: its kernels' names, roles, parameters), the text
    // generated in this device's first form; another form's text is generated anew from the same call.
    private (T Made, PtxText Text) Ptx<T>(Func<PtxKernels.PtxHeader, T> build, Func<T, string> textOf)
    {
        T made = default!;
        var text = new PtxText(FirstForm, header => textOf(made = build(header)));
        return (made, text);
    }

    // Loads one of the library's modules at the PTX ISA and target of this driver and device (CudaDeviceLimits.PtxVersion,
    // Target), as a programmatic dependent's where the device launches them so (`dependent`). A text the driver does not
    // compile so falls back, never fails there: the same without the dependent launch, then the text as it is written
    // (its own declared ISA and target, the least it needs); each fallback is kept in KernelPaths. Each form's text is
    // generated as it is (PtxText), never changed after.
    private KernelModule LoadLibraryModule(PtxText ptx, string what, out bool dependent)
    {
        dependent = false;
        string? failed = null;
        if (_limits.PlainOnly)
        {
            // IDRAK_CUDA_HIDE=plain: a driver that compiles only the plain texts, as written (every fallback runs).
            if (ptx.VersionNumber > 60 || PtxKernels.TargetNumber(ptx.Target) > 50)
            {
                throw new CudaException($"PTX {ptx.Version} {ptx.Target} is not plain ({CudaDeviceLimits.HideVariable}: plain)");
            }

            KeepPath($"{what}: as written (PTX {ptx.Version}, {ptx.Target}; {CudaDeviceLimits.HideVariable}: plain)");
            return LoadModule(ptx.In(PtxKernels.PtxForm.AsWritten), what);
        }

        if (DependentLaunches)
        {
            try
            {
                var module = LoadModule(ptx.In(new PtxKernels.PtxForm(true, _limits.PtxVersion, _limits.Target)), what);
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
            var module = LoadModule(ptx.In(new PtxKernels.PtxForm(false, _limits.PtxVersion, _limits.Target)), what);
            if (failed is not null)
            {
                KeepPath($"{what}: launched one after another (its dependent text did not load: {Short(failed)})");
                KeepFailure($"{what}: its dependent text did not load: {Short(failed)}");
            }

            return module;
        }
        catch (CudaException e)
        {
            var declared = ptx.Target;
            if (ptx.VersionNumber > _limits.PtxVersion || PtxKernels.TargetNumber(declared) > _limits.ComputeCapability)
            {
                // What the driver or device the backend runs as (IDRAK_CUDA_HIDE) would refuse, refused here too.
                throw new CudaException($"{what}: it declares PTX {ptx.Version} and {declared}; the driver takes PTX "
                                        + $"{CudaDeviceLimits.Dotted(_limits.PtxVersion)}, the device compute {CudaDeviceLimits.Dotted(_limits.ComputeCapability)}: {e.Message}");
            }

            var module = LoadModule(ptx.In(PtxKernels.PtxForm.AsWritten), what);   // as written: throws where even that does not load
            KeepPath($"{what}: loaded as written (PTX {ptx.Version}, {declared}); PTX {CudaDeviceLimits.Dotted(_limits.PtxVersion)} sm_{_limits.Target} did not: {Short(e.Message)}");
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
            _paths.Add(line);                                              // each module is loaded once by its owner: each line once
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
                            + (_limits.Lowered is { } lowered ? $" ({CudaDeviceLimits.HideVariable}: {lowered})" : "")
                            + (DriverCacheTurnedOff ? "; the driver's own JIT cache off for this process (IDRAK_CUDA_DRIVER_CACHE=off)" : "");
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
            _failures.Add(line);                                           // each module is loaded once by its owner: each line once
        }
    }

    private readonly CudaFunction _fill, _affine, _axpy, _mulAdd, _add, _sub, _mul, _clipFactor;
    private readonly CudaFunction _sigmoid, _tanh, _relu, _square, _abs;
    private readonly CudaFunction _sigmoidBwd, _tanhBwd, _reluBwd, _squareBwd, _absBwd, _dropout;
    private readonly CudaFunction _addRowVec, _addScalar, _sumRows, _sum, _sgdMomentum, _adam, _matmul;

    // The device's ordinal among the driver's (cuda:N), which its own backend's part of each type's plan is kept by.
    private readonly int _ordinal;

    // The driver's handle of this device (cuDeviceGet).
    private readonly int _deviceHandle;

    // A separate backend of the device (plan 23: a simulated cluster's devices carved from one CUDA device): its own stream, pool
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
    private readonly CudaHeldBlocks _deviceBlocks = new();

    // Graphs recorded on this backend and not destroyed yet (a step's and the token loops'), destroyed when it is disposed.
    private readonly List<CudaGraphRecord> _graphs = [];

    // Holds a graph until its owner or the dispose destroys it.
    private void HoldGraph(CudaGraphRecord graph)
    {
        lock (_graphs)
        {
            graph.HeldPlace = _graphs.Count;
            _graphs.Add(graph);
        }
    }

    // Takes `graph` out of the held ones for its owner to destroy: false where the dispose destroyed it (or it was taken).
    private bool TakeGraph(CudaGraphRecord graph)
    {
        lock (_graphs)
        {
            int at = graph.HeldPlace;
            if (IsDisposed || at < 0)
            {
                return false;
            }

            var last = _graphs[^1];
            _graphs[at] = last;
            last.HeldPlace = at;
            _graphs.RemoveAt(_graphs.Count - 1);
            graph.HeldPlace = -1;
            return true;
        }
    }

    protected override bool LivesForProcess => !_separate;

    private CudaBackend(int ordinal, SeparateBackendOptions? separate = null)
    {
        _separate = separate is not null;
        SeparateSlot = _separate ? TakeSeparateSlot() : 0;
        _ordinal = ordinal;
        _offload = separate?.Offload;
        _streamGate = StreamGates[ordinal];
        _peers = new int[StreamGates.Length];
        Check(cuDeviceGet(out int device, ordinal), nameof(cuDeviceGet));
        _deviceHandle = device;
        Check(cuDevicePrimaryCtxRetain(out _context, device), nameof(cuDevicePrimaryCtxRetain));
        MakeCurrent();
        var atContext = (DriverFree(), Interlocked.Read(ref s_driverHeld[ordinal]));   // the reserve's floor: the context's setup (DriverTook)

        // The stack every thread the device can run at once is given (ComputeResources.GpuStackBytes): none by default,
        // since the driver raises it for any kernel that needs more and the library's kernels need none. A value the
        // driver refuses leaves its own.
        cuCtxSetLimit(LimitStackSize, (nuint)Math.Max(0, ComputeResources.GpuStackBytes ?? 0));
        Check(cuStreamCreate(out _stream, 0), nameof(cuStreamCreate));
        DriverTook(atContext);                                            // the context's setup (its stack limit and stream)

        byte* name = stackalloc byte[256];
        Check(cuDeviceGetName(name, 256, device), nameof(cuDeviceGetName));
        Check(cuDeviceTotalMem(out nuint memory, device), nameof(cuDeviceTotalMem));
        _totalMemory = (long)memory;
        Check(cuDeviceGetAttribute(out _multiprocessors, AttributeMultiprocessorCount, device), nameof(cuDeviceGetAttribute));
        // Kernel shapes from what the device reports (KernelShapes); the main module is generated for them. The compute
        // capability every gate reads is the limits' (IDRAK_CUDA_COMPUTE may lower it: as a lower device runs).
        _limits = CudaDeviceLimits.Read(device, (long)memory);
        (_computeMajor, _computeMinor) = (_limits.ComputeMajor, _limits.ComputeMinor);
        Capabilities = Capabilities with { SpanAttentionHeadDim = SpanHeadDim(_limits), TiledAttentionHeadDim = SpanHeadDim(_limits) };   // the span kernels this device holds (a tiled pass past FlashMaxDim runs on them)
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

        // The main module, generated for the shapes in this device's first form: its kernels' static shared memory within
        // what a block may declare, its text the tuning identity's kernels (TuningIdentity).
        var main = Ptx(header => PtxKernels.MainModule(header, _shapes));
        if (PtxKernels.Fits(main.Text, _limits) is { } tooLarge)
        {
            throw new CudaException($"{Marshal.PtrToStringAnsi((IntPtr)name)} cannot run the Idrak kernels: {tooLarge}.");
        }

        _kernelsBuild = TuningCache.LibraryBuild(main.Text, typeof(PtxKernels), typeof(DescribedPlan));   // (the per-type kernels' generators too)
        var module = LoadLibraryModule(main, "the Idrak kernels", out bool dependentModule);
        CudaFunction Fn(string kernel) => CudaFunction.Of(module.Of(kernel), kernel, -1, dependentModule);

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
        _k = new MainKernels(Fn);                                   // the main module's kernels, each in its field
        (_lstmSeq, _lstmSeqBwd, _gruSeq, _gruSeqBwd) = (SequenceKernelOf(_k.LstmSeqF32), SequenceKernelOf(_k.LstmSeqBwdF32), SequenceKernelOf(_k.GruSeqF32),
            SequenceKernelOf(_k.GruSeqBwdF32));
        CtcOptIn();
        SequenceBarrier();
        _memory.TakeTransient();                                          // a step's transient counts from here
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
    /// other APIs report the same UUID for the same card (Vulkan's deviceUUID), so a device two providers reach is found.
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

        TurnDriverCacheOff();                                             // before the driver loads: it reads its cache's setting at its start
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

    /// <summary>
    /// Whether this process turned the driver's own JIT cache off (ComputeResources.CudaDriverCache false: the library's
    /// kernel cache keeps the code the driver's linker compiles), so KernelPaths says so.
    /// </summary>
    internal static bool DriverCacheTurnedOff { get; private set; }

    // ComputeResources.CudaDriverCache (IDRAK_CUDA_DRIVER_CACHE=off): CUDA_CACHE_DISABLE=1 for the process, before the
    // driver starts, where the library's kernel cache is on (CudaParallelCompile, a folder) and the user did not set
    // CUDA_CACHE_DISABLE. The driver writes each module its linker compiles into its own cache one at a time, so modules
    // compiled side by side waited on each other's writes; the library's cache keeps them already. The cache's folder as
    // the environment sets it: the probe runs as the type starts, before s_kernelCache is made.
    private static void TurnDriverCacheOff()
    {
        if (ComputeResources.CudaDriverCache || !ComputeResources.CudaParallelCompile || CudaKernelCache.DefaultFolder() is null
            || Environment.GetEnvironmentVariable("CUDA_CACHE_DISABLE") is not null)
        {
            return;
        }

        Environment.SetEnvironmentVariable("CUDA_CACHE_DISABLE", "1");
        DriverCacheTurnedOff = true;
        if (Environment.GetEnvironmentVariable("IDRAK_TUNE_LOG") is "1" or "true")             // (LogTuning may not be read yet: the type is starting)
        {
            Console.Error.WriteLine("idrak cuda: the driver's own JIT cache is off for this process (IDRAK_CUDA_DRIVER_CACHE=off: CUDA_CACHE_DISABLE=1); "
                                    + "the library's kernel cache keeps the modules its linker compiles");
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

    // Loads a module and keeps it for the dispose: through the CUDA kernel cache where it is on (LoadThroughCache), else the
    // driver's own compile (LoadImage). With IDRAK_TUNE_LOG, each load's size, way and time.
    private KernelModule LoadModule(string ptx, string what = "the Idrak kernels")
    {
        var before = DriverWindow();                                      // the module's load, toward the reserve's floor
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        var module = LoadThroughCache(ptx, out string how) ?? new KernelModule([LoadImage(ptx, what)], null);
        if (LogTuning)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak cuda module {what}: {ptx.Length / 1024.0:F0} KiB of PTX {how} in {System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms on thread {Environment.CurrentManagedThreadId}"));
        }

        DriverTook(before);
        lock (_modules)
        {
            _modules.AddRange(module.Handles);
        }

        return module;
    }

    /// <summary>
    /// A module as loaded: one module of the driver's, or one for each piece of its text (PtxPieces) with the kernels each
    /// holds.
    /// </summary>
    private sealed class KernelModule(IntPtr[] handles, string[][]? kernels)
    {
        /// <summary>The driver's modules, one a piece.</summary>
        public IntPtr[] Handles => handles;

        /// <summary>The module holding <paramref name="kernel"/>: the first where no piece holds it (the driver then says it is not declared).</summary>
        public IntPtr Of(string kernel)
        {
            for (int i = 0; kernels is not null && i < kernels.Length; i++)
            {
                if (Array.IndexOf(kernels[i], kernel) >= 0)
                {
                    return handles[i];
                }
            }

            return handles[0];
        }
    }

    // The cubins this process keeps (ComputeResources.CudaParallelCompile: IDRAK_CUDA_KERNEL_CACHE's folder, or none).
    private static readonly CudaKernelCache s_kernelCache = CudaKernelCache.FromEnvironment();

    // A module through the CUDA kernel cache (ComputeResources.CudaParallelCompile), its text cut by kernel into pieces
    // (PtxPieces: at most ComputeResources.CudaCompileThreads, each at least ComputeResources.CudaModulePieceBytes), each
    // piece a module of its own: the cubin kept for its PTX, this device and driver where one is (one the driver refuses
    // deleted and compiled again), else the PTX compiled by the driver's linker, the pieces side by side on threads of
    // their own (one context compiles one module at a time through the driver's own compile, its linker on every thread
    // that calls it), and kept. Null where the cache is off or the linker refuses a piece: the driver's own compile then
    // loads the whole text, or says why it cannot. `how`: which way, for the log.
    private KernelModule? LoadThroughCache(string ptx, out string how)
    {
        how = "compiled by the driver";
        if (!ComputeResources.CudaParallelCompile || s_kernelCache.Folder is null)
        {
            return null;
        }

        string target = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"sm_{_computeMajor}{_computeMinor}");
        string device = $"{_deviceName}; {target}", driver = $"CUDA {_driverVersion}; {TuningCache.DriverRelease()}";
        int threads = Math.Max(1, ComputeResources.CudaCompileThreads ?? ComputeResources.MaxCpuThreads);
        string[] pieces = PtxPieces.Of(ptx, threads, ComputeResources.CudaModulePieceBytes, out string[][]? kernels);
        var keys = new string[pieces.Length];
        var handles = new IntPtr[pieces.Length];
        var missing = new List<int>();
        for (int i = 0; i < pieces.Length; i++)
        {
            keys[i] = CudaKernelCache.Key(pieces[i], device, driver);
            if (s_kernelCache.Load(keys[i], target) is { } kept)
            {
                if (LoadCubin(kept) is { } cached)
                {
                    handles[i] = cached;
                    continue;
                }

                s_kernelCache.Delete(keys[i], target);                    // the driver refused it: compiled again
            }

            missing.Add(i);
        }

        var compiled = new byte[]?[pieces.Length];
        if (missing.Count == 1)
        {
            compiled[missing[0]] = Link(pieces[missing[0]]);
        }
        else if (missing.Count > 1)
        {
            Parallel.ForEach(missing, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
            {
                Bind();                                                   // the linker compiles for the current context's device
                compiled[i] = Link(pieces[i]);
            });
        }

        foreach (int i in missing)
        {
            if (compiled[i] is not { } cubin || LoadCubin(cubin) is not { } module)
            {
                foreach (IntPtr loaded in handles)
                {
                    if (loaded != IntPtr.Zero)
                    {
                        _ = cuModuleUnload(loaded);
                    }
                }

                return null;
            }

            handles[i] = module;
            s_kernelCache.Store(keys[i], target, cubin);
        }

        how = (pieces.Length, missing.Count) switch
        {
            (1, 0) => "loaded from the kernel cache",
            (1, _) => "compiled by the driver's linker",
            (_, 0) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"loaded from the kernel cache in {pieces.Length} pieces"),
            var (all, linked) when linked == all => string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"compiled by the driver's linker in {all} pieces side by side"),
            var (all, linked) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"in {all} pieces, {all - linked} loaded from the kernel cache and {linked} compiled by the driver's linker side by side"),
        };

        return new KernelModule(handles, kernels);
    }

    // A cubin loaded on the current context, or null where the driver refuses it.
    private static IntPtr? LoadCubin(byte[] cubin)
    {
        fixed (byte* p = cubin)
        {
            return cuModuleLoadData(out IntPtr module, p) == 0 ? module : null;
        }
    }

    // `ptx` compiled by the driver's linker into a cubin on the current context, or null where it refuses the text (the
    // driver's own compile then says why).
    private static byte[]? Link(string ptx)
    {
        const int LogSize = 16 * 1024;
        byte[] image = Encoding.ASCII.GetBytes(ptx + "\0");
        byte[] errors = new byte[LogSize];
        int* options = stackalloc int[] { JitErrorLogBuffer, JitErrorLogBufferSizeBytes };
        fixed (byte* p = image, log = errors, name = "module\0"u8)
        {
            void** values = stackalloc void*[] { log, (void*)LogSize };
            if (cuLinkCreate_v2(2, options, values, out IntPtr state) != 0)
            {
                return null;
            }

            try
            {
                if (cuLinkAddData_v2(state, JitInputPtx, p, (nuint)image.Length, name, 0, null, null) != 0
                    || cuLinkComplete(state, out IntPtr cubin, out nuint size) != 0 || size == 0 || size > (nuint)Array.MaxLength)
                {
                    return null;
                }

                var code = GC.AllocateUninitializedArray<byte>((int)size);
                new ReadOnlySpan<byte>((void*)cubin, (int)size).CopyTo(code);
                return code;
            }
            finally
            {
                _ = cuLinkDestroy(state);
            }
        }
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

    // Binds the context without the disposed check (the dispose itself): the context current on the calling thread read
    // from the driver (cuCtxGetCurrent), bound only where it is another; nothing kept on the thread, so it is exact
    // whichever backends share the thread.
    private void Bind()
    {
        Check(cuCtxGetCurrent(out IntPtr current), nameof(cuCtxGetCurrent));
        if (current != _context)
        {
            Check(cuCtxSetCurrent(_context), nameof(cuCtxSetCurrent));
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
        int cls = SizeClasses.Of(length);                          // a block of the length's class (SizeClasses)
        int capacity = (int)Math.Min(SizeClasses.Size(cls), int.MaxValue);
        long bytes = BlockBytes(capacity);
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

        CudaBlock? block = null;
        lock (_pool)
        {
            if (_captureFree?[cls] is { Count: > 0 } captured)
            {
                // Reuse a block freed earlier in this capture: stream order keeps the recorded uses apart.
                block = captured.Pop();
                if (block.OnHost)
                {
                    _memory.Offloaded(BlockBytes(block.Capacity));
                    if (zeroed && length > 0)
                    {
                        Check(cuMemsetD32Async(block.Pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
                    }

                    var host = new CudaStorage(this, block, length);
                    AddAwayLocked(host);
                    return host;
                }

                _memory.Reused(BlockBytes(block.Capacity));
            }
            else if (TakeCached(cls) is { } cached)
            {
                block = cached;
                _memory.Reused(BlockBytes(cached.Capacity));
            }
        }

        if (block is null)
        {
            if (releaseCache && _captureFree is null)
            {
                ReleaseCachedMemory();
            }

            if (Slabbed(bytes) && SlabTake(cls, bytes) is { } slot)
            {
                block = slot;                                               // a slot of its size class's slab
                _memory.Reused(BlockBytes(block.Capacity));
            }
            else if (Chunked(bytes) && ChunkTake(bytes) is { } chunkBlock)
            {
                block = chunkBlock;                                         // a long-lived block in a shared chunk
                _memory.Reused(BlockBytes(block.Capacity));
            }
            else if (_chunkBlocks > 0 && Chunkable(bytes) && ChunkRoom(bytes) is { } room)
            {
                block = room;                                               // a chunk's free room before new memory
                _memory.Reused(BlockBytes(block.Capacity));
            }
            else
            {
                CudaBlock? last = null;
                try
                {
                    block = AllocateDevice(capacity, tablesPlaced, out bool placeTables);
                    if (placeTables)
                    {
                        return null;                                        // the lookup tables leave first
                    }
                }
                catch (ResourceLimitExceededException)
                {
                    last = ChunkRoom(bytes);                               // the chunks' free room: the last place a block fits
                    if (last is null)
                    {
                        throw;
                    }
                }

                if (last is null && block is null)
                {
                    last = ChunkRoom(bytes);
                }

                if (last is not null)
                {
                    block = last;
                    _memory.Reused(BlockBytes(block.Capacity));
                }
                else if (block is null)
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
            Check(cuMemsetD32Async(block.Pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
        }

        return new CudaStorage(this, block, length);
    }

    // A cached block of size class `cls` (varying shapes, e.g. prompt lengths, share their classes' blocks instead of
    // caching one of every size); null where none. Called under the pool lock.
    private CudaBlock? TakeCached(int cls)
    {
        if (_pool[cls] is not { Count: > 0 } cached)
        {
            return null;
        }

        IdleTrim.Taken(cls);                                               // a class in use stays (CudaBackend.PoolIdle.cs)
        return cached.Pop();
    }

    // New device memory, or null when the CUDA device is full and offloading is on (the caller then uses system memory). A block
    // "fits" when the CUDA device keeps MemoryReserve free afterwards, so the driver never pages device
    // memory out on its own.
    private CudaBlock? AllocateDevice(int length, bool tablesPlaced, out bool placeTables)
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

            result = Fits() ? TakeFromDriver(out pointer, (long)bytes) : ErrorOutOfMemory;
        }

        if (result == ErrorOutOfMemory)
        {
            if (placeTables)
            {
                return null;
            }

            if (Offloading)
            {
                return null;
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
        var block = CudaBlock.Device(pointer, length);
        lock (_pool)
        {
            _deviceBlocks.Add(block);                                      // freed by the dispose if still held then
        }

        return block;
    }

    // Pinned system memory the CUDA device reads and writes over PCIe, addressed by the kernels like device memory (unified
    // addressing): used when the CUDA device is full and ComputeResources.OffloadToHostMemory is on.
    private CudaStorage AllocateHost(int length, bool zeroed)
    {
        var block = TakeHostBlock(length);
        _memory.Offloaded(BlockBytes(block.Capacity));
        if (zeroed && length > 0)
        {
            Check(cuMemsetD32Async(block.Pointer, 0, (nuint)length, _stream), nameof(cuMemsetD32Async));
        }

        var storage = new CudaStorage(this, block, length);
        lock (_pool)
        {
            AddAwayLocked(storage);
            _spilled += BlockBytes(length);                                // made room for at the next Rebalance (cold first)
        }

        return storage;
    }

    // The pinned system blocks held (a dispose frees them), and the unused ones by size class.
    private readonly CudaHeldBlocks _hostBlocks = new();
    private readonly Stack<CudaBlock>?[] _hostPool = new Stack<CudaBlock>?[SizeClasses.Count];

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
            foreach (var bucket in _pool)
            {
                while (bucket is { Count: > 0 })
                {
                    FreeDeviceBlockLocked(bucket.Pop());
                }
            }

            foreach (var bucket in _hostPool)
            {
                while (bucket is { Count: > 0 })
                {
                    var block = bucket.Pop();
                    Check(cuMemFreeHost(block.Host), nameof(cuMemFreeHost));
                    _hostBlocks.Remove(block);
                    _memory.HostCachedBlocks(-BlockBytes(block.Capacity));
                }
            }

            FreeSetApartLocked();
        }
    }

    // Device blocks returned to go back to the driver (ReleaseToDriver), not cached. Under the pool lock.
    private readonly List<CudaBlock> _toDriver = [];

    // Frees the blocks set apart for the driver. Under the pool lock, the work stream synchronized.
    private void FreeSetApartLocked()
    {
        foreach (var block in _toDriver)
        {
            block.ToDriver = false;
            FreeDeviceBlockLocked(block);
        }

        _toDriver.Clear();
    }

    // A cached device block back to the driver (a chunk's to its chunk). Under the pool lock, the work stream synchronized.
    private void FreeDeviceBlockLocked(CudaBlock block)
    {
        if (!ChunkRelease(block))                                          // a chunk's block goes back to its chunk
        {
            Check(GiveToDriver(block.Pointer, BlockBytes(block.Capacity)), nameof(cuMemFree));
            _deviceBlocks.Remove(block);
            _memory.Freed(BlockBytes(block.Capacity));
        }
    }

    // Gives the device blocks of `scratch` back to the driver now (a chunk's block to its chunk), not to the cache:
    // scratch used once whose sizes rarely come back. Each block is marked before its storage is released, so its return
    // (now, or later where another reference holds it) sets it apart (_toDriver) instead of caching it. While a graph is
    // recorded (its blocks are the graph's) they are cached as any.
    private void ReleaseToDriver(List<Storage> scratch)
    {
        foreach (var storage in scratch)
        {
            if (storage is CudaStorage { Block: { OnHost: false } block } && ReferenceEquals(storage.Backend, this))
            {
                block.ToDriver = true;
            }

            storage.Release();
        }

        MakeCurrent();
        using var use = UseStream();                                       // as ReleaseCachedMemory: after another thread's recording
        lock (_pool)
        {
            if (_toDriver.Count == 0)
            {
                return;
            }

            if (_captureFree is not null)
            {
                foreach (var block in _toDriver)
                {
                    block.ToDriver = false;
                    PoolLocked(block);                                     // cached: no free while a graph is recorded
                }

                _toDriver.Clear();
                return;
            }
        }

        Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));  // kernels queued earlier may still use them
        lock (_pool)
        {
            FreeSetApartLocked();
        }
    }

    // Called when the last reference is released, possibly from the finalizer thread, so it only
    // touches the pool and never the driver.
    protected override void Detach(Storage storage)
    {
        var s = (CudaStorage)storage;
        s.Put(null);
        s.HomeBlock = null;
    }

    protected override void Attach(Storage storage, Storage fresh)
    {
        var (s, f) = ((CudaStorage)storage, (CudaStorage)fresh);
        s.Put(f.Block);                                                    // the fresh storage object is dropped, its block kept
        lock (_pool)
        {
            if (_awayCount > 0 && _away.Holds(f))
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

            if (_cold.Members > 0 || _awayCount > 0 || _prefetched.Members > 0 || _lookupTableCount > 0)
            {
                ForgetLocked(s);                                           // offload bookkeeping (CudaBackend.Offload.cs)
            }

            if (s.Block is not { } block)
            {
                return;                                                    // a view of another's block: nothing its own
            }

            bool recording = _captureFree is not null && Environment.CurrentManagedThreadId == _captureThread;
            if (block.OnHost && recording)
            {
                // Freed while a graph is recorded: the graph owns it (see TakeCaptureBlocks).
                CaptureLocked(block);
                _memory.Offloaded(-BlockBytes(s.Capacity));
                return;
            }

            if (block.OnHost)
            {
                PushHostBlockLocked(block);
                _memory.Offloaded(-BlockBytes(s.Capacity));
                return;
            }

            // While recording a graph, blocks the recording frees belong to the graph: returning them to the shared pool
            // would let unrelated tensors reuse memory the graph writes on every replay. (Other threads' blocks,
            // including the finalizer's, go back to the pool.)
            ReturnDeviceBlockLocked(block);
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
        CudaFunction? fn = op switch
        {
            UnaryOp.Sigmoid => _sigmoid,
            UnaryOp.Tanh => _tanh,
            UnaryOp.Relu => _relu,
            UnaryOp.Square => _square,
            UnaryOp.Abs => _abs,
            UnaryOp.Exp => _k.ExpF32,
            UnaryOp.Log => _k.LogF32,
            UnaryOp.Gelu => _k.GeluF32,
            UnaryOp.Sqrt => _k.SqrtF32,
            UnaryOp.Sin => _k.SinF32,
            UnaryOp.Cos => _k.CosF32,
            UnaryOp.Silu => _k.SiluF32,
            UnaryOp.Sign => _k.SignF32,
            UnaryOp.GeluErf => _k.GeluErfF32,
            _ => null,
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

        CudaFunction? fn = op switch
        {
            UnaryOp.Sigmoid => _sigmoidBwd,
            UnaryOp.Tanh => _tanhBwd,
            UnaryOp.Relu => _reluBwd,
            UnaryOp.Square => _squareBwd,
            UnaryOp.Abs => _absBwd,
            UnaryOp.Exp => _k.ExpBwdF32,
            UnaryOp.Log => _k.LogBwdF32,
            UnaryOp.Gelu => _k.GeluBwdF32,
            UnaryOp.Sqrt => _k.SqrtBwdF32,
            UnaryOp.Sin => _k.SinBwdF32,
            UnaryOp.Cos => _k.CosBwdF32,
            UnaryOp.Silu => _k.SiluBwdF32,
            UnaryOp.GeluErf => _k.GeluErfBwdF32,
            _ => null,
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
        CudaFunction? fn = op switch
        {
            BinaryOp.Add => _add,
            BinaryOp.Sub => _sub,
            BinaryOp.Mul => _mul,
            BinaryOp.Maximum => _k.MaxF32,
            BinaryOp.Minimum => _k.MinF32,
            _ => null,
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

    [ReadsStored(nameof(v))]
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
            LaunchRows(_k.SumBlocksF32, 1, P(partials), P(result), U(blocks), F(scale), U(0), U(1));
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

        Launch(_k.GemvMultiF32, (uint)((widest + 31) / 32), (uint)products.Length, 1, PtxKernels.GemvThreads, 1, args);
    }

    // Row groups of GemvRows one few-row launch takes (grid y).
    private const int FewRowGroups = 2;

    [ReadsStored(nameof(b))]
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
        int maxGridZ = _limits.MaxGridZ > 0 ? _limits.MaxGridZ : 65535;           // as reported (65535 on every CUDA device so far)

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
                    Launch((transB ? _k.GemvNtF32 : _k.GemvNnF32), (uint)((n + columnsPerBlock - 1) / columnsPerBlock),
                        (uint)((rows + PtxKernels.GemvRows - 1) / PtxKernels.GemvRows), (uint)count,
                        (uint)(transB ? PtxKernels.RowThreads : PtxKernels.GemvThreads), 1, P(a) + offset * mk + aRow, P(b) + offset * kn, P(c) + offset * mn + cRow, U(rows), U(n), U(k), F(beta), mk, kn, mn);
                    continue;
                }

                double flops = _profile is not null ? 2.0 * rows * n * k * count : 0;   // the profile's rate for the product's kernel
                if (gemmTile > 0)
                {
                    FloatTileRows(gemmTile, new FloatProduct(P(a) + offset * mk + aRow, P(b) + offset * kn, rows, m, n, k, count, transA, transB, beta, mk, kn, mn),
                        P(c) + offset * mn + cRow, flops);
                    continue;
                }

                Launch(new LaunchSettings(Flops: flops), _matmul, (uint)((n + T - 1) / T), (uint)((rows + T - 1) / T), (uint)count, T, T,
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
    // register-tiled kernels too (FloatTiled). `flops`: the profile's rate for the product's kernel (its first launch).
    private void FloatTileRows(int gemmTile, in FloatProduct p, ulong cAt, double flops = 0)
    {
        if (FloatTiledTakes(p, cAt))
        {
            FloatTiled(gemmTile, p, cAt, flops);
            return;
        }

        var key = new TuneKey(TuneOp.FloatTile, (p.TransA ? 2 : 0) + (p.TransB ? 1 : 0), TuneSizes.Class(p.Rows), p.N, p.K, TuneSizes.Class(p.Count),
            p.Beta == 0f ? 0 : 1);
        if (!TryTuned(key, FloatTiles, gemmTile, out int tile))
        {
            tile = MeasureFloatTile(key, gemmTile, p, cAt);
        }

        LaunchFloatTile(p, tile, cAt, flops);
    }

    // The register-tiled float32 product's kernels (PtxKernels.GemmTiled, a module loaded on first use), or null where it
    // does not load.
    private CudaFunction[]? _gemmTiled;
    private bool _gemmTiledTried;

    private CudaFunction[]? GemmTiled()
    {
        if (_gemmTiledTried)
        {
            return _gemmTiled;
        }

        lock (_typedLock)
        {
            if (!_gemmTiledTried)
            {
                var ((names, _), text) = Ptx(PtxKernels.GemmTiledModule, made => made.Source);
                _gemmTiled = LoadDynamicModule("gemm_tiled", names, text, new int[names.Length], out _);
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
    private void FloatTiled(int gemmTile, in FloatProduct p, ulong cAt, double flops = 0)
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
            // only add partial sums to write and add. A k of one step (8 or less) takes no split: one at most.
            var (rows, columns) = PtxKernels.GemmTiles[shape];
            long tiles = (long)((p.Rows + rows - 1) / rows) * ((p.N + columns - 1) / columns);
            int most = p.Beta == 0f ? (int)Math.Clamp(4L * Math.Max(1, _multiprocessors) / Math.Max(1, tiles), 1, Math.Max(1, Math.Min(64, steps / 2))) : 1;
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

        LaunchFloatTiled(p, chosen, cAt, flops);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureFloatTiled(TuneKey key, int[] candidates, int gemmTile, FloatProduct p, ulong cAt)
    {
        if (p.Beta == 0f)
        {
            return Tune(key, candidates, GemmTileAt(gemmTile), t => LaunchFloatTiled(p, t, cAt), cold: true);
        }

        int chosen = gemmTile;
        WithScratch((long)p.Rows * p.N, scratch => chosen = Tune(key, candidates, GemmTileAt(gemmTile), t => LaunchFloatTiled(p, t, scratch), cold: true));
        return chosen;
    }

    // One candidate of FloatTiled: an old tile (64, 128), or a register-tiled shape and k split (each split's sums in
    // scratch, then added in split order). `flops`: the profile's rate for its product kernel.
    private void LaunchFloatTiled(in FloatProduct p, int candidate, ulong cAt, double flops = 0)
    {
        if (candidate < 1000)
        {
            LaunchFloatTile(p, candidate, cAt, flops);
            return;
        }

        int shape = (candidate - 1000) / 100, wanted = (candidate - 1000) % 100;
        var (rows, columns) = PtxKernels.GemmTiles[shape];
        int steps = (p.K + 7) / 8, per = (steps + wanted - 1) / wanted * 8, used = (p.K + per - 1) / per;
        long mn = (long)p.Rows * p.N;
        ulong target = used == 1 ? cAt : P(Partials((int)(used * mn), p.Rows));
        Launch(new LaunchSettings(Flops: flops), GemmTiled()![shape], (uint)((p.N + columns - 1) / columns), (uint)((p.Rows + rows - 1) / rows), (uint)used, 256, 1,
            p.A, p.B, target, U(p.Rows), U(p.N), U(p.K), F(p.Beta), U(per), used == 1 ? 0UL : (ulong)mn);
        if (used > 1)
        {
            Launch(SplitSum(), (uint)((mn + 255) / 256), 1, 256, 1, target, cAt, U((int)mn), U(used));
        }
    }

    private static ReadOnlySpan<int> FloatTiles => [64, 128];

    // The formula's tile's position among FloatTiles (the register-tiled candidates' first two alike): 64 at 0, 128 at 1.
    private static int GemmTileAt(int gemmTile) => gemmTile == 128 ? 1 : gemmTile == 64 ? 0 : -1;

    // Measures the tile into `cAt` (written again by the launch after), or with beta != 0 into scratch memory; the
    // formula's tile when there is no room for the scratch.
    private int MeasureFloatTile(TuneKey key, int gemmTile, FloatProduct p, ulong cAt)
    {
        if (p.Beta == 0f)
        {
            return Tune(key, FloatTiles, GemmTileAt(gemmTile), t => LaunchFloatTile(p, t, cAt));
        }

        int tile = gemmTile;
        WithScratch((long)p.Count * p.Rows * p.N, scratch => tile = Tune(key, FloatTiles, GemmTileAt(gemmTile), t => LaunchFloatTile(p, t, scratch)));
        return tile;
    }

    private void LaunchFloatTile(in FloatProduct p, int tile, ulong target, double flops = 0) =>
        Launch(new LaunchSettings(Flops: flops), (tile == 128 ? _k.Gemm128F32 : _k.Gemm64F32), (uint)((p.N + tile - 1) / tile), (uint)((p.Rows + tile - 1) / tile),
            (uint)p.Count, PtxKernels.GemmThreads, 1, p.A, p.B, target,
            U(p.Rows), U(p.N), U(p.K), U(p.TransA ? 1 : 0), U(p.TransB ? 1 : 0), F(p.Beta), p.Mk, p.Kn, p.Mn);

    internal void TransposeForBenchmark(Storage x, Storage y, int rows, int cols) => TransposeBatched(x, y, 1, rows, cols);

    // y[b] = x[b]ᵀ for x [batch][rows, cols].
    private void TransposeBatched(Storage x, Storage y, int batch, int rows, int cols) =>
        Launch(_k.TransposeF32, (uint)((cols + 31) / 32), (uint)((rows + 31) / 32), (uint)batch, 32, 8,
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
        if (tensors.Length == 0)
        {
            return false;
        }

        var (adam, sumSquares) = (_k.MultiAdamwF32, _k.MultiSumsqF32);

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
            LaunchRows(_k.SumBlocksF32, 1, P(state.Partials!), P(state.Factor), U(state.ChunkCount), F(1f), U(0), U(1));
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
            LaunchRows(_k.SumsqF32, 1, P(x), P(total), P(total), U(n), U(1), U(1));
            return;
        }

        var partials = Allocate(blocks, zeroed: false);
        try
        {
            LaunchRows(_k.SumsqF32, blocks, P(x), P(total), P(partials), U(n), U(0), U(blocks));
            LaunchRows(_k.SumBlocksF32, 1, P(partials), P(total), U(blocks), F(1f), U(1), U(1));
        }
        finally
        {
            partials.Release();                                                // reused in stream order
        }
    }

    public override void DropoutKernel(Storage x, Storage y, int n, float p, uint seed) =>
        Launch1D(_dropout, n, P(x), P(y), F(p), F(1f / (1f - p)), seed, 0UL, U(n));

    public override void AddDropoutKernel(Storage residual, Storage x, Storage output, int n, float p, uint seed) =>
        Launch1D(_k.AddDropoutF32, n, P(residual), P(x), P(output), F(p), F(1f / (1f - p)), seed, U(n));

    public override void DropoutBackwardKernel(Storage dy, Storage dx, int n, float p, uint seed) =>
        Launch1D(_dropout, n, P(dy), P(dx), F(p), F(1f / (1f - p)), seed, 1UL, U(n));

    public override void Synchronize()
    {
        MakeCurrent();
        using var use = UseStream();
        Check(cuCtxSynchronize(), nameof(cuCtxSynchronize));
    }

    // One block of PtxKernels.RowThreads threads per row (PtxKernels.RowBlock kernels).
    private void LaunchRows(CudaFunction? function, int rows, params ReadOnlySpan<ulong> args) => LaunchRows(default, function, rows, PtxKernels.RowThreads, args);

    private void LaunchRows(CudaFunction? function, int rows, int threads, params ReadOnlySpan<ulong> args) => LaunchRows(default, function, rows, threads, args);

    private void LaunchRows(LaunchSettings settings, CudaFunction? function, int rows, int threads, params ReadOnlySpan<ulong> args)
    {
        if (rows > 0)
        {
            Launch(settings, function, (uint)rows, 1, 1, (uint)threads, 1, args);
        }
    }

    private void Launch1D(CudaFunction? function, int n, params ReadOnlySpan<ulong> args) => Launch1D(default, function, n, args);

    private void Launch1D(LaunchSettings settings, CudaFunction? function, int n, params ReadOnlySpan<ulong> args)
    {
        if (n > 0)
        {
            Launch(settings, function, (uint)((n + _shapes.BlockSize - 1) / _shapes.BlockSize), 1, (uint)_shapes.BlockSize, 1, args);
        }
    }

    // Whether a launch may run again as it is (LaunchSettings.Repeatable): none of `outputs` is one of `inputs` (device
    // addresses) and no output is given twice, so nothing it reads is what it wrote. A measurement replays such a launch
    // before each timed run when it is the launch right before the product measured (Spacer): the product's own neighbour
    // in the step.
    private static bool MayRepeat(ReadOnlySpan<ulong> outputs, ReadOnlySpan<ulong> inputs)
    {
        foreach (ulong output in outputs)
        {
            if (inputs.Contains(output) || outputs.Count(output) > 1)
            {
                return false;
            }
        }

        return true;
    }

    // The last launch where it was repeatable (its launch index, the storages given back before it, function, grid, block,
    // shared bytes, arguments), else none.
    private (long Index, long Returned, CudaFunction Function, uint GridX, uint GridY, uint GridZ, uint BlockX, uint BlockY, uint BlockZ, uint Shared, ulong[] Args)? _lastRepeatable;

    // Storages given back to the pool (Return; any thread, the finalizer's too): a launch is run again only while none was
    // given back since it ran (Predecessor).
    private long _returned;

    private void KeepLast(bool repeatable, long index, CudaFunction function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint shared,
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

        return () => LaunchGrid(new LaunchSettings(Shared: last.Shared), last.Function, last.GridX, last.GridY, last.GridZ, last.BlockX, last.BlockY, last.BlockZ, last.Args);
    }

    /// <summary>
    /// Launches a kernel. Every argument is widened to a 64-bit slot; the driver reads each
    /// parameter's actual size from the slot's start, which on little-endian hosts is the value itself.
    /// </summary>
    private void Launch(CudaFunction? function, uint gridX, uint gridY, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        LaunchGrid(default, function, gridX, gridY, 1, blockX, blockY, 1, args);

    private void Launch(CudaFunction? function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        LaunchGrid(default, function, gridX, gridY, gridZ, blockX, blockY, 1, args);

    // A launch with `settings` (LaunchSettings: its shared memory, cooperative, repeatable, independent, its profile's flops).
    private void Launch(LaunchSettings settings, CudaFunction? function, uint gridX, uint gridY, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        LaunchGrid(settings, function, gridX, gridY, 1, blockX, blockY, 1, args);

    private void Launch(LaunchSettings settings, CudaFunction? function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, params ReadOnlySpan<ulong> args) =>
        LaunchGrid(settings, function, gridX, gridY, gridZ, blockX, blockY, 1, args);

    private void LaunchGrid(CudaFunction? function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, ReadOnlySpan<ulong> args) =>
        LaunchGrid(default, function, gridX, gridY, gridZ, blockX, blockY, blockZ, args);

    private void LaunchGrid(LaunchSettings settings, CudaFunction? function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ,
        ReadOnlySpan<ulong> args)
    {
        // A slot whose kernel did not load is never launched (its caller asks first).
        ArgumentNullException.ThrowIfNull(function);

        long index = Interlocked.Increment(ref _launches);
        var (shared, cooperative, repeatable, independent, flops, carve) = settings;
        KeepLast(repeatable && !cooperative, index, function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, args);
        if (carve.Given)
        {
            // A lane's own split (LaneCarveout) given to its kernel as it is launched.
            OneCarveout(function, carve.Carveout);
            carve.Functions?.Add(function);
        }

        if (function.Parameters >= 0 && function.Parameters != args.Length)
        {
            throw new InvalidOperationException(
                $"Kernel {function.Name} declares {function.Parameters} parameters but was launched with {args.Length} arguments.");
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

            LaunchStaged(function, gridX, gridY, gridZ, blockX, blockY, blockZ, shared, cooperative, pointers, args, independent, flops);
        }
    }

    private void LaunchStaged(CudaFunction function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint shared, bool cooperative,
        void** pointers, ReadOnlySpan<ulong> args, bool independent = false, double flops = 0)
    {
        using var use = UseStream();
        if (_profile is { } profile && _captureFree is null)
        {
            // Profiling (GpuProfiler): the kernel's device time between two events (host launch overhead excluded).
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
            lock (profile)
            {
                if (!function.Profiled)
                {
                    function.Profiled = true;
                    profile.Add(function);
                }

                (function.ProfiledCalls, function.ProfiledTicks, function.ProfiledFlops) =
                    (function.ProfiledCalls + 1, function.ProfiledTicks + ticks, function.ProfiledFlops + flops);
            }

            return;
        }

        // A kernel's first launch (none while a graph records): what the driver takes for it then, toward the reserve's floor.
        var firstLaunch = Volatile.Read(ref function.FirstLaunch) == 0 && _captureFree is null && Interlocked.Exchange(ref function.FirstLaunch, 1) == 0
            ? DriverWindow() : (-1, 0);
        if (!cooperative && !independent && function.Dependent)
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

        if (firstLaunch.Free >= 0)
        {
            DriverTook(firstLaunch);
        }

        if (DebugLaunches && _captureFree is null)
        {
            // Debugging aid: wait for every kernel so a fault is reported by the kernel that caused it.
            int result = cuStreamSynchronize(_stream);
            if (result != 0)
            {
                string name = function.Name;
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

    /// <summary>Launches fill_f32 over one element with <paramref name="args"/> and these settings (tests: a wrong count is refused).</summary>
    internal void LaunchFill(uint sharedBytes, bool cooperative, params ReadOnlySpan<ulong> args) =>
        Launch1D(new LaunchSettings(Shared: sharedBytes, Cooperative: cooperative), _fill, 1, args);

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
