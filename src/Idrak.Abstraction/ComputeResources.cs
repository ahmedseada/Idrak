// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction;

/// <summary>A snapshot of a device's memory accounting, in bytes.</summary>
/// <param name="InUse">Bytes held by live tensors.</param>
/// <param name="Cached">Bytes of freed blocks kept for reuse (returned to the system by <see cref="ComputeResources.ReleaseCachedMemory"/>).</param>
/// <param name="Limit">The configured cap, or null when unlimited.</param>
/// <param name="Offloaded">Bytes of this device's tensors kept in system memory (see <see cref="ComputeResources.OffloadToHostMemory"/>).</param>
/// <param name="Peak">The most bytes held by live tensors at once since the device started or <see cref="ComputeResources.ResetPeakMemoryUsage"/>.</param>
/// <param name="Largest">The largest single block taken since then (what made a peak, when one block did).</param>
/// <param name="HostStaging">
/// Bytes of page-locked system memory this device's host staging holds (IHostStaging's slots for background copies): its
/// own figure, neither the device's memory nor an offloaded tensor's.
/// </param>
/// <param name="HostCached">
/// Bytes of page-locked system memory the device keeps for reuse: the pinned blocks of offloaded tensors since released
/// or moved back to device memory, still locked until reused or <see cref="ComputeResources.ReleaseCachedMemory"/> gives
/// them back (as <paramref name="Cached"/> is to <paramref name="InUse"/>, this is to <paramref name="Offloaded"/>).
/// </param>
/// <param name="IdleFreed">
/// Bytes the device's pool gave back to the driver after its sizes stood untouched for <see cref="ComputeResources.GpuPoolIdle"/>
/// since the device started (cached device blocks and pinned system blocks kept for reuse).
/// </param>
/// <param name="IdleTrims">The idle give-backs that freed anything since the device started (<paramref name="IdleFreed"/>'s).</param>
public readonly record struct MemoryUsage(long InUse, long Cached, long? Limit, long Offloaded = 0, long Peak = 0, long Largest = 0, long HostStaging = 0,
    long HostCached = 0, long IdleFreed = 0, long IdleTrims = 0)
{
    /// <summary>InUse + Cached: what the library currently holds from the system.</summary>
    public long Reserved => InUse + Cached;

    /// <inheritdoc />
    public override string ToString() =>
        $"in use {Format(InUse)}, cached {Format(Cached)}" + (Limit is { } l ? $", limit {Format(l)}" : "")
        + (Offloaded > 0 ? $", offloaded to system memory {Format(Offloaded)}" : "")
        + (HostCached > 0 ? $", pinned system memory cached {Format(HostCached)}" : "")
        + (HostStaging > 0 ? $", host staging {Format(HostStaging)}" : "")
        + (IdleTrims > 0 ? $", given back after its idle time {Format(IdleFreed)} in {IdleTrims} trims" : "");

    private static string Format(long bytes) => bytes switch
    {
        >= 1L << 30 => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 30):F2} GiB"),
        >= 1L << 20 => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 20):F1} MiB"),
        >= 1L << 10 => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 10):F1} KiB"),
        _ => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes} B"),
    };
}

/// <summary>Thrown when an allocation would exceed a limit set on <see cref="ComputeResources"/>.</summary>
public sealed class ResourceLimitExceededException(string message) : Exception(message);

/// <summary>When a weight read in place from a file's mapping that moves to another device is read from its file (<see cref="ComputeResources.MappedUploadReads"/>).</summary>
public enum MappedUploadReading
{
    /// <summary>Never: copied out of the mapping (its page faults).</summary>
    Mapping,

    /// <summary>
    /// For a pass over several positions (a prompt's, whose waves copy many experts in at once): read ahead, the next
    /// wave's while one computes; a decoding step's few copies in out of the mapping.
    /// </summary>
    PromptPasses,

    /// <summary>Always: read ahead where the copies in are known before (a wave's), else read on the move itself.</summary>
    Always,

    /// <summary>
    /// Decided once a file, at its first copy in: <see cref="Always"/> (with the host tier,
    /// <see cref="ComputeResources.HostWeightCacheBytes"/>) where the file is larger than the host's available physical
    /// memory (its cache cannot hold it: the mapping's faults would wait on the disk a page at a time) and the tier can
    /// expect room (the commit available less <see cref="ComputeResources.HostWeightCacheReserveBytes"/>) for at least
    /// <see cref="ComputeResources.HostWeightCacheLeastShare"/> of the file's weights read in place; <see cref="Mapping"/>
    /// elsewhere (a file the host's memory holds: its pages stay the process's, a copy in takes no fault; or a tier too
    /// small to serve a decoding step's copies, which would then read the disk for each).
    /// </summary>
    Auto,
}

/// <summary>
/// Controls how much of the machine Idrak may use, and where it keeps its caches (<see cref="CacheFolder"/>). By default
/// there are no limits: every CPU core is available and memory is allocated as the network needs it.
/// </summary>
/// <example>
/// <code>
/// ComputeResources.MaxCpuThreads = 4;                       // leave the other cores for the app
/// ComputeResources.GpuMemoryLimit = 2L * 1024 * 1024 * 1024; // at most 2 GiB per CUDA, Vulkan or HIP device
/// </code>
/// </example>
public static class ComputeResources
{
    private static ParallelOptions s_parallelOptions = new() { MaxDegreeOfParallelism = Math.Clamp(EnvironmentInt("IDRAK_CPU_THREADS") ?? Environment.ProcessorCount, 1, Environment.ProcessorCount) };

    private static int s_stateSnapshots = Math.Max(0, EnvironmentInt("IDRAK_STATE_SNAPSHOTS") ?? 0);
    private static int s_linearAttentionChunk = Math.Max(0, EnvironmentInt("IDRAK_LINEAR_ATTENTION_CHUNK") ?? 0);

    /// <summary>
    /// The tokens a linear attention's prompt is run in at a time (its chunked form; 1: token by token), 0 for automatic:
    /// each device's measured length for the shape and the prompt's length (the CPU measures and keeps it per machine).
    /// The environment variable IDRAK_LINEAR_ATTENTION_CHUNK sets it at start.
    /// </summary>
    public static int LinearAttentionChunk
    {
        get => s_linearAttentionChunk;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_linearAttentionChunk = value;
        }
    }

    /// <summary>
    /// Whether a linear attention's q and k norms take the hardware's reciprocal square root (CUDA's recurrent kernel's
    /// rsqrt.approx, within the float32 bound its proof holds the kernels to) rather than the rounded square root and a
    /// division. On by default; false (IDRAK_LINEAR_ATTENTION_APPROX_NORM=0) rounds them. Read when a device makes the
    /// kernels.
    /// </summary>
    public static bool LinearAttentionApproximateNorm { get; set; } =
        Environment.GetEnvironmentVariable("IDRAK_LINEAR_ATTENTION_APPROX_NORM") is not ("0" or "false" or "off" or "no");

    /// <summary>
    /// What a prompt over int8 key/value rows widens the slots it can see to, where a device runs the float caches'
    /// prompt lanes over them (Vulkan; CUDA widens to float32): false (the default) float16, one rounding past each value's
    /// code times its scale, the float16 cache's prompt lanes (its cooperative ones among them) taking the rows; true
    /// float32, every value exact, the float32 cache's lanes. IDRAK_KV_PROMPT_WIDEN: float16 or float32. Read at each
    /// prompt.
    /// </summary>
    public static bool StoredPromptsInFloat32 { get; set; } =
        string.Equals(Environment.GetEnvironmentVariable("IDRAK_KV_PROMPT_WIDEN"), "float32", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// How many snapshots of the recurrent layers' state a decoding context keeps for each run of sequences
    /// (<c>DecodingContext.Snapshot</c>: the lengths it can rewind to), 0 for automatic: a snapshot is kept while the
    /// device's measured room holds it twice over, the oldest giving way. The environment variable IDRAK_STATE_SNAPSHOTS
    /// sets it at start.
    /// </summary>
    public static int StateSnapshots
    {
        get => s_stateSnapshots;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_stateSnapshots = value;
        }
    }

    /// <summary>
    /// The maximum number of CPU threads used by CPU kernels, data loading and parsing.
    /// Defaults to <see cref="Environment.ProcessorCount"/> (every core); 1 makes all CPU work single-threaded. The
    /// environment variable IDRAK_CPU_THREADS sets it at start.
    /// </summary>
    public static int MaxCpuThreads
    {
        get => s_parallelOptions.MaxDegreeOfParallelism;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            s_parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(value, Environment.ProcessorCount) };
        }
    }

    /// <summary>
    /// The most host threads one upload's copy into CUDA's pinned staging is split over: a copy of several
    /// stretches of <see cref="UploadCopyStretchBytes"/> runs on as many threads as it has stretches, up to this, since one
    /// thread's copy out of memory not yet in the caches (a weight read in place from a file's mapping, an expert copied in)
    /// takes a share of what the memory gives several. Null (the default): <see cref="MaxCpuThreads"/>; 1: every copy on
    /// the calling thread. IDRAK_UPLOAD_COPY_THREADS sets it.
    /// </summary>
    public static int? UploadCopyThreads
    {
        get => s_uploadCopyThreads;
        set
        {
            if (value is < 1)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "An upload's copy takes 1 thread or more, or null: every CPU thread the library uses.");
            }

            s_uploadCopyThreads = value;
        }
    }

    private static int? s_uploadCopyThreads = EnvironmentInt("IDRAK_UPLOAD_COPY_THREADS") is { } copyThreads and >= 1 ? copyThreads : null;

    /// <summary>
    /// The least bytes each thread copies of an upload split over several (<see cref="UploadCopyThreads"/>): a copy shorter
    /// than two stretches stays on the calling thread. 128 KiB by default; IDRAK_UPLOAD_COPY_STRETCH_KB sets it in KiB.
    /// </summary>
    public static long UploadCopyStretchBytes
    {
        get => s_uploadCopyStretch;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            s_uploadCopyStretch = value;
        }
    }

    private static long s_uploadCopyStretch = EnvironmentInt("IDRAK_UPLOAD_COPY_STRETCH_KB") is { } stretch and >= 1 ? (long)stretch << 10 : 128L << 10;

    /// <summary>
    /// When a weight read in place from a file's mapping that moves to another device (an expert copied in) is read from
    /// the file with explicit reads, <see cref="FileReadsInFlight"/> at once (the disk's speed where the system's cache does
    /// not hold the file), instead of copied out of the mapping (its page faults, a page or a few at a time): see
    /// <see cref="MappedUploadReading"/>. <see cref="MappedUploadReading.Auto"/> by default: the mapping where the file
    /// fits the host's available memory (its pages are the process's already and a decoding step's copies take no fault),
    /// every copy read, past the cache, with the host tier keeping what was read, where it does not and the tier has room
    /// (a prompt's pass about twice as fast and decoding served from the host's memory: faster to the answer than the
    /// mapping's faults, the host's memory kept above the reserve). IDRAK_MAPPED_UPLOADS sets it: auto, map, prompt or read.
    /// </summary>
    public static MappedUploadReading MappedUploadReads { get; set; } = Environment.GetEnvironmentVariable("IDRAK_MAPPED_UPLOADS")?.Trim().ToLowerInvariant() switch
    {
        "map" or "mapped" or "mapping" => MappedUploadReading.Mapping,
        "prompt" or "passes" => MappedUploadReading.PromptPasses,
        "read" or "always" => MappedUploadReading.Always,
        _ => MappedUploadReading.Auto,
    };

    /// <summary>
    /// The most bytes of weights read from their files (<see cref="MappedUploadReads"/>) the host keeps after their upload,
    /// the most recently used first (the host tier), so a weight copied in again (an expert a decoding step picks again)
    /// uploads from the host's memory instead of reading its file: null (the default) for as many as the host's available
    /// memory holds beside <see cref="HostWeightCacheReserveBytes"/>, 0 for none. Every addition checks the host's
    /// available memory: under the reserve, the least recently used go back to the system, so the tier shrinks as the run
    /// or another program takes memory and never holds what the host lacks. IDRAK_HOST_WEIGHT_CACHE_MB sets it in MiB (auto:
    /// the default; 0: none kept).
    /// </summary>
    public static long? HostWeightCacheBytes { get; set; } = Environment.GetEnvironmentVariable("IDRAK_HOST_WEIGHT_CACHE_MB")?.Trim() is { Length: > 0 } tier
        && long.TryParse(tier, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long tierMb) && tierMb >= 0 ? tierMb << 20 : null;

    /// <summary>
    /// The least share of a file's weights read in place (its mapped bytes) the host tier must expect room for before
    /// <see cref="MappedUploadReading.Auto"/> reads the file: below it, a decoding step's copies would mostly read the disk
    /// and the mapping's cache serves them better. 0.25 by default (a tier of a fifth of a mixture's experts already answers
    /// faster than the mapping where the file does not fit the host's memory, one of a seventh slower);
    /// IDRAK_HOST_WEIGHT_CACHE_LEAST_SHARE sets it (0 to 1).
    /// </summary>
    public static double HostWeightCacheLeastShare
    {
        get => s_hostWeightLeastShare;
        set
        {
            if (value is < 0 or > 1 || double.IsNaN(value))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "A share from 0 to 1.");
            }

            s_hostWeightLeastShare = value;
        }
    }

    private static double s_hostWeightLeastShare = EnvironmentDouble("IDRAK_HOST_WEIGHT_CACHE_LEAST_SHARE") is { } least and >= 0 and <= 1 ? least : 0.25;

    /// <summary>
    /// The host's available memory the host tier (<see cref="HostWeightCacheBytes"/>) always leaves: it keeps no weight
    /// that would take the host's available memory under this, and gives back its least recently used where the host's
    /// available memory falls under it. Null (the default): the library's host reserve, the room a placement leaves the
    /// host (<see cref="HostMemoryReserve"/>, an eighth of the host's memory unless set), so the tier and a placement
    /// leave the host the same. IDRAK_HOST_WEIGHT_CACHE_RESERVE_MB sets it in MiB.
    /// </summary>
    public static long? HostWeightCacheReserveBytes
    {
        get => s_hostWeightReserve;
        set
        {
            if (value is < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The host tier's reserve is 0 or more bytes, or null: the library's host reserve.");
            }

            s_hostWeightReserve = value;
        }
    }

    private static long? s_hostWeightReserve = EnvironmentMebibytes("IDRAK_HOST_WEIGHT_CACHE_RESERVE_MB");

    /// <summary>
    /// The reads of a file the library keeps under way at once (<see cref="MappedUploadReads"/>: a wave's experts, each a
    /// piece of <see cref="FileReadPieceBytes"/> at a time): 4 by default, past which a solid-state disk read no faster.
    /// IDRAK_FILE_READS_IN_FLIGHT sets it (1: one read at a time).
    /// </summary>
    public static int FileReadsInFlight
    {
        get => s_fileReadsInFlight;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            s_fileReadsInFlight = value;
        }
    }

    private static int s_fileReadsInFlight = EnvironmentInt("IDRAK_FILE_READS_IN_FLIGHT") is { } inFlight and >= 1 ? inFlight : 4;

    /// <summary>
    /// The most bytes one read of a file takes (<see cref="MappedUploadReads"/>: a weight's range read as pieces of this,
    /// several at once): 1 MiB by default, a multiple of 4 KiB. IDRAK_FILE_READ_PIECE_KB sets it in KiB.
    /// </summary>
    public static long FileReadPieceBytes
    {
        get => s_fileReadPiece;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 4096L);
            s_fileReadPiece = value;
        }
    }

    private static long s_fileReadPiece = EnvironmentInt("IDRAK_FILE_READ_PIECE_KB") is { } piece and >= 4 ? (long)piece << 10 : 1L << 20;

    /// <summary>
    /// Whether the library's reads of a file (<see cref="MappedUploadReads"/>) go past the system's cache, so its pages do
    /// not fill the host's memory: null (the default) for a file larger than the host's available memory (its cache could
    /// not hold it: read through it, its pages would only push the rest out), and through the cache for one it can hold
    /// (a handle past the cache drops the file's cached pages, every other reader's too); true or false for every file.
    /// IDRAK_FILE_READS_UNBUFFERED=1 or 0 sets it (auto: the default).
    /// </summary>
    public static bool? FileReadsUnbuffered { get; set; } = Environment.GetEnvironmentVariable("IDRAK_FILE_READS_UNBUFFERED")?.Trim().ToLowerInvariant() switch
    {
        "1" or "true" or "on" or "yes" => true,
        "0" or "false" or "off" or "no" => false,
        _ => null,
    };

    /// <summary>Maximum bytes of tensor memory on the CPU (null = unlimited). IDRAK_CPU_MEMORY_LIMIT_MB sets it in MiB.</summary>
    public static long? CpuMemoryLimit { get; set; } = EnvironmentMebibytes("IDRAK_CPU_MEMORY_LIMIT_MB");

    /// <summary>
    /// How long a size of the CPU pool's blocks stays cached with none of its blocks taken or given back before they are
    /// freed: a running model takes and gives back its sizes every step, so they stay; a released model's, and sizes never
    /// taken again (shapes that change), go. Null (the default): 30 seconds; zero or less: kept until a miss frees them or
    /// <see cref="ReleaseCachedMemory"/>. IDRAK_CPU_POOL_IDLE_MS sets it in milliseconds (0: kept).
    /// </summary>
    public static TimeSpan? CpuPoolIdle { get; set; } = EnvironmentInt("IDRAK_CPU_POOL_IDLE_MS") is { } idle ? TimeSpan.FromMilliseconds(idle) : null;

    /// <summary>
    /// Whether a CUDA device compiles its kernels' PTX through the driver's linker into code it keeps itself (the CUDA kernel
    /// cache, IDRAK_CUDA_KERNEL_CACHE): the driver compiles one module at a time on a device's context, its linker on as
    /// many threads at once as call it, so the modules a device loads together (a measurement's candidates) compile side by
    /// side on <see cref="CudaCompileThreads"/>, and a later process loads the kept code without compiling. On by default;
    /// false (IDRAK_CUDA_PARALLEL_COMPILE=0) loads the PTX through the driver's own compile and its cache, one at a time.
    /// </summary>
    public static bool CudaParallelCompile { get; set; } = Environment.GetEnvironmentVariable("IDRAK_CUDA_PARALLEL_COMPILE") is not ("0" or "false");

    /// <summary>
    /// How many of a CUDA device's kernel modules compile at once where it loads several together (<see cref="CudaParallelCompile"/>).
    /// Null (the default): <see cref="MaxCpuThreads"/>; IDRAK_CUDA_COMPILE_THREADS sets it.
    /// </summary>
    public static int? CudaCompileThreads { get; set; } = EnvironmentInt("IDRAK_CUDA_COMPILE_THREADS");

    /// <summary>
    /// The least PTX, in bytes, a piece of a CUDA kernel module holds where the module is cut by kernel into pieces that
    /// compile side by side, each a module of its own (<see cref="CudaParallelCompile"/>: at most
    /// <see cref="CudaCompileThreads"/> pieces): the driver's linker compiles one text on one thread, so a module of many
    /// kernels, compiled whole, held its load for seconds on one thread. 64 KiB by default; IDRAK_CUDA_MODULE_PIECE_KB sets
    /// it, 0 compiling every module whole.
    /// </summary>
    public static long CudaModulePieceBytes { get; set; } = (EnvironmentInt("IDRAK_CUDA_MODULE_PIECE_KB") is { } kib and >= 0 ? kib : 64) * 1024L;

    /// <summary>
    /// Whether a CUDA device keeps the driver's own JIT cache on where the library's kernel cache holds the code its kernels
    /// compile to (<see cref="CudaParallelCompile"/>). The driver writes each module its linker compiles into its own cache
    /// one at a time, so modules compiled side by side wait on each other's writes on a first run; the library's cache keeps
    /// them already. True (the default) leaves the driver's cache as the process has it. False (IDRAK_CUDA_DRIVER_CACHE=off)
    /// sets CUDA_CACHE_DISABLE=1 for the whole process before the driver starts, where the library's kernel cache is on and
    /// CUDA_CACHE_DISABLE is not set already: faster first-run compiles, at the cost of the driver's cache for any other CUDA
    /// code in the process and for the modules the driver compiles itself (where its linker refuses a text). Read when the
    /// driver first starts.
    /// </summary>
    public static bool CudaDriverCache { get; set; } = Environment.GetEnvironmentVariable("IDRAK_CUDA_DRIVER_CACHE") is not ("0" or "off" or "false");

    /// <summary>
    /// The most MiB the CUDA kernel cache keeps (the compiled code of <see cref="CudaParallelCompile"/>): past it, the least
    /// recently written files go. 1024 by default (a model's kernels take tens of MiB); IDRAK_CUDA_KERNEL_CACHE_MB sets it.
    /// </summary>
    public static long CudaKernelCacheBytes { get; set; } = (EnvironmentInt("IDRAK_CUDA_KERNEL_CACHE_MB") is { } mib and > 0 ? mib : 1024) * 1048576L;

    /// <summary>
    /// The most MiB HIP's kernel cache keeps of the kernels written at a load (a stored type's: each one's code object,
    /// keyed by its GCN text): past it, the least recently written files go (HIP's kernel set, one file a build, is not
    /// counted). 1024 by default; IDRAK_HIP_KERNEL_CACHE_MB sets it.
    /// </summary>
    public static long HipKernelCacheBytes { get; set; } = (EnvironmentInt("IDRAK_HIP_KERNEL_CACHE_MB") is { } hipMib and > 0 ? hipMib : 1024) * 1048576L;

    /// <summary>
    /// How long a size of a CUDA, Vulkan or HIP device's pool (its cached device blocks, and the pinned system blocks it keeps
    /// for reuse) stays cached with none of its blocks taken or given back before they go back to the driver: a running
    /// model takes and gives back its sizes every step, so they stay; a released model's, and sizes never taken again, go
    /// (on a device sharing the system's memory, back to the system). A block goes once the device has finished the work
    /// queued on it, never waiting for the device. Null (the default): 30 seconds; zero or less: kept until a miss frees
    /// them or <see cref="ReleaseCachedMemory"/>. IDRAK_GPU_POOL_IDLE_MS sets it in milliseconds (0: kept).
    /// </summary>
    public static TimeSpan? GpuPoolIdle { get; set; } = EnvironmentInt("IDRAK_GPU_POOL_IDLE_MS") is { } gpuIdle ? TimeSpan.FromMilliseconds(gpuIdle) : null;

    /// <summary>
    /// Whether a CUDA, Vulkan or HIP device gives back what a measurement of its kernel choices left in its pool once the
    /// measurement ends: each size of the pool back to the blocks it held when the measurement began (the candidates'
    /// outputs and scratch, the replays' operand copies and recorded graphs' blocks, sizes the model's own work does not
    /// take), after the device has finished the work on them. On by default (a first run's measurements otherwise keep
    /// gigabytes cached for <see cref="GpuPoolIdle"/>, on a device sharing the system's memory the system's); false keeps
    /// them cached for reuse. IDRAK_TUNE_GIVE_BACK=0 turns it off.
    /// </summary>
    public static bool TuningGivesBack { get; set; } = Environment.GetEnvironmentVariable("IDRAK_TUNE_GIVE_BACK") is not ("0" or "false");

    /// <summary>
    /// The builds whose measured choices a device's tuning file keeps side by side, the least recently used left out first:
    /// CUDA's and HIP's files (one identity a section: the device, driver and library build), the kernel choices in
    /// Vulkan's file (one generator fingerprint each; IDRAK_VULKAN_TUNING_KEEP over this), and the CPU's choices (the
    /// variants of each shape). Two builds run in turn on one machine (an installed tool and an app at another commit, two
    /// development builds) each keep their own rather than wiping the other's. 4 by default: the installed tool, an app and
    /// two builds under development, while a file of a large model's choices stays small to read at each start. At least 1;
    /// IDRAK_TUNING_KEEP sets it.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Fewer than 1.</exception>
    public static int TuningBuildsKept
    {
        get => s_tuningBuildsKept;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            s_tuningBuildsKept = value;
        }
    }

    private static int s_tuningBuildsKept = EnvironmentInt("IDRAK_TUNING_KEEP") is { } kept and >= 1 ? kept : 4;

    /// <summary>
    /// How long the default device's pick (DeviceProof.Fastest) waits for a listed device's proof where no record holds its
    /// model step, in multiples of the proof time of the best device scored so far (proved in this pick, or as its record
    /// keeps it): past it the device is left out of this pick and recorded as not finished, so later starts skip it until
    /// its device or driver changes; its proof goes on and records its step when it ends. Devices of comparable speed prove
    /// in comparable time (the same cases, each step timed for the same rounds), and 2 leaves room for one's kernels being
    /// compiled where the other's are cached, while a device whose proof runs past it scores far behind. 2 by default; 0
    /// waits for every proof. IDRAK_DEFAULT_PICK_WAIT sets it.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative, or not a number.</exception>
    public static double DefaultPickWait
    {
        get => s_defaultPickWait;
        set
        {
            if (!(value >= 0))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "a multiple of 0 or more (0 waits for every proof)");
            }

            s_defaultPickWait = value;
        }
    }

    private static double s_defaultPickWait = EnvironmentDouble("IDRAK_DEFAULT_PICK_WAIT") is { } wait && wait >= 0 && !double.IsPositiveInfinity(wait) ? wait : 2;

    /// <summary>
    /// The bytes the CPU pool's frees (a released model's sizes nobody holds, the sizes idle for <see cref="CpuPoolIdle"/>,
    /// <see cref="ReleaseCachedMemory"/>) add up to before the runtime's heap is compacted, a second after, so the memory goes
    /// back to the system (a full, compacting collection: every thread waits while it runs) rather than staying with the
    /// runtime for later arrays. Null (the default): a sixty-fourth of the CPU's memory as the system reports it; 0: every
    /// free; negative: never. IDRAK_CPU_POOL_GIVE_BACK_MB sets it in MiB (negative: never).
    /// </summary>
    public static long? CpuPoolGiveBack { get; set; } = EnvironmentInt("IDRAK_CPU_POOL_GIVE_BACK_MB") is { } giveBack ? (long)giveBack << 20 : null;

    /// <summary>
    /// The most bytes of a typed key/value cache's rows (a float16 or other stored cache) the CPU widens into float32 at once
    /// for a prompt's attention: the rows a call reads, widened once and read by every query of their head, a group of
    /// heads at a time, as many as fit (one at least, whatever its rows take), so a prompt of any length reads them widened
    /// and the buffer stays this size. Null (the default): the CPU's caches together as the machine reports them (its last
    /// level and every core's L2). The results are the same at any size. IDRAK_CPU_WIDEN_MB sets it in MiB.
    /// </summary>
    public static long? CpuWidenedBytes { get; set; } = EnvironmentMebibytes("IDRAK_CPU_WIDEN_MB");

    /// <summary>Maximum bytes of tensor memory on each CUDA, Vulkan and HIP device (null = unlimited, up to what the card has). IDRAK_GPU_MEMORY_LIMIT_MB sets it in MiB.</summary>
    public static long? GpuMemoryLimit { get; set; } = EnvironmentMebibytes("IDRAK_GPU_MEMORY_LIMIT_MB");

    /// <summary>
    /// The share of the memory a device reports available that one operation's working buffers may take at once (the
    /// patches an unfolded convolution makes of a batch, the composed attention's scores, a measured batch's items): the
    /// rest is the room for everything else the pass allocates. In (0, 1]; half by default. IDRAK_WORKSPACE_SHARE sets it.
    /// </summary>
    public static double WorkspaceShare
    {
        get => s_workspaceShare;
        set
        {
            if (!(value > 0) || value > 1)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The workspace share is in (0, 1].");
            }

            s_workspaceShare = value;
        }
    }

    /// <summary>
    /// How far a measured choice reaches, in octaves of the work that follows the data (a convolution's batch × height ×
    /// width, a product's rows × batch, attention's rows × key rows): a shape at a size class none measured takes the choice
    /// of the nearest measured class of the same shape within this distance instead of measuring its own. Training on
    /// utterances or images of varied lengths lands in a new class with nearly every batch, and each class measured costs
    /// every such shape of the model once (seconds a class on a large batch), while within an octave the fastest choice is
    /// nearly always the same. CUDA's stored products of a few rows (2 to 8) take a measured neighbouring count's choice so
    /// too: a mixture's experts are routed every count of rows. 1 by default; 0 measures every class. IDRAK_TUNE_NEIGHBOUR_OCTAVES sets it.
    /// </summary>
    public static double TuningNeighbourOctaves
    {
        get => s_tuningNeighbourOctaves;
        set
        {
            if (!(value >= 0))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The tuning neighbour distance is 0 or more octaves.");
            }

            s_tuningNeighbourOctaves = value;
        }
    }

    /// <summary>
    /// How long the first use of a shape may stall while its kernel choices are measured (a backend that bounds its
    /// measurement: Vulkan, HIP): each candidate runs once, and where every candidate's full rounds would outlast this, those whose
    /// single run is clearly slower than the quickest's are left out of the rounds (the quickest of them kept while the rounds
    /// still fit); every other candidate is measured in full all the same, so this bounds only how many clearly slower
    /// candidates are measured and never decides the choice. 500 ms by default; IDRAK_TUNE_BUDGET_MS sets it in milliseconds.
    /// </summary>
    public static TimeSpan TuningBudget
    {
        get => s_tuningBudget;
        set
        {
            if (!(value > TimeSpan.Zero))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The tuning budget is a positive time.");
            }

            s_tuningBudget = value;
        }
    }

    /// <summary>
    /// When a measurement's rounds count as settled (every device's: the CPU's, CUDA's, Vulkan's, HIP's): each candidate's
    /// median has an interval from its own samples that holds the median at this confidence (the samples' order statistics,
    /// whatever their distribution), and once every candidate's interval puts it inside the 3 % tie band of the fastest
    /// or outside it, whatever the others' medians within theirs, its rounds stop. A head to head stops once every other
    /// lane is slower than the leader at this confidence. A quiet measurement settles in a few rounds and a noisy one
    /// takes more. The fewest rounds that can settle follow from the confidence. 0.8 by default (against 0.9, it shortens
    /// a first run's measurements with the tuned runs' speed the same, measured on models of three sizes);
    /// IDRAK_TUNE_CONFIDENCE sets it; 1 takes every round.
    /// </summary>
    public static double TuningConfidence
    {
        get => s_tuningConfidence;
        set
        {
            if (!(value > 0 && value <= 1))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The tuning confidence is a share above 0, up to 1.");
            }

            s_tuningConfidence = value;
        }
    }

    /// <summary>
    /// How long a measurement's timed rounds may run, as a multiple of <see cref="TuningBudget"/>, on every device: once
    /// its pairs, confirmation and head to head have run this long, each phase stops at its next even round, settled or
    /// not. This bounds a measurement whose candidates stay within the noise of the tie band. 4 by default (four
    /// budgets); IDRAK_TUNE_ROUNDS_SHARE sets it; 0 sets no limit.
    /// </summary>
    public static double TuningRoundsShare
    {
        get => s_tuningRoundsShare;
        set
        {
            if (!(value >= 0) || double.IsPositiveInfinity(value))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The tuning rounds' share is 0 or a finite positive multiple of the budget.");
            }

            s_tuningRoundsShare = value;
        }
    }

    /// <summary>
    /// How far behind the measurement's winner a decoding step's candidate may be and still be re-timed in the real step
    /// (CUDA's and Vulkan's decoding-step ties, HIP's step-sized ones): a product measured on its own ranks its lanes
    /// other than the step runs them (a lane of two launches can measure a few percent behind and run faster in the step),
    /// so every candidate within this share of the winner's time joins the tie the step decides, beside the head to head's
    /// (within 3 %). 0.10 by default (10 %); IDRAK_TUNE_STEP_BAND sets it (0 keeps the head to head's alone). Each lane added
    /// is a step's chunks more in a first fill.
    /// </summary>
    public static double StepTieBand
    {
        get => s_stepTieBand;
        set
        {
            if (!(value >= 0 && value < 1))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The step's tie band is a share from 0 to below 1.");
            }

            s_stepTieBand = value;
        }
    }

    /// <summary>
    /// Whether a lane's own settings (CUDA's: its L1/shared split, its rows and warps) are decided in the decoding step
    /// before the choice among the lanes they belong to (inner first), as the choices inside a composition are (a fused
    /// pass's group and its products' route, always first). Off by default: every lane of a tie then has its settings
    /// decided first, many chunks more in a first fill for no measured gain; the choice among the lanes is made with each
    /// lane's settings as measured. IDRAK_TUNE_INNER_LANES=1 sets it.
    /// </summary>
    public static bool StepInnerLanes { get; set; } = Environment.GetEnvironmentVariable("IDRAK_TUNE_INNER_LANES") is "1";

    /// <summary>
    /// How far apart a decoding step's re-time in the real step (CUDA's and Vulkan's step ties) may find one lane's two
    /// chunks (forwards and backwards, each its faster half) and still decide, as a share of the faster: further apart, the
    /// step's own time moved inside the set (a device leaving a low clock state part way through it, after an idle gap),
    /// which the chunks' order (A B B A) cancels only where the time drifts evenly, and the set starts its chunks over, at
    /// most <see cref="StepRestarts"/> times. The lane first and last in the order straddles any such move. 0.03 by default
    /// (the 3 % a tie may differ by); IDRAK_TUNE_STEP_DRIFT sets it.
    /// </summary>
    public static double StepDrift
    {
        get => s_stepDrift;
        set
        {
            if (!(value > 0 && value < 1))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The step's drift bound is a share above 0 and below 1.");
            }

            s_stepDrift = value;
        }
    }

    /// <summary>
    /// How many times a decoding step's re-time may start a set's chunks over where its lanes' chunks drifted apart past
    /// <see cref="StepDrift"/>; past them the set is decided on its last chunks. 2 by default; 0 never starts one over;
    /// IDRAK_TUNE_STEP_RESTARTS sets it. Each restart is a set's chunks more in a fill.
    /// </summary>
    public static int StepRestarts
    {
        get => s_stepRestarts;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_stepRestarts = value;
        }
    }

    /// <summary>
    /// The longest a measured choice's tie may be re-timed in the real pass or step before it is closed on its first lane
    /// (the head to head's winner where it was measured): a tie whose lanes the pass cannot tell apart, or cannot time,
    /// then ends in bounded time on every device instead of keeping a fill's runs going. A pass's tie counts from its
    /// opening, a decoding step's from its first chunk. Two minutes by default; IDRAK_RETIME_LIMIT_S sets it (seconds),
    /// 0 for no limit.
    /// </summary>
    public static TimeSpan RetimeLimit { get; set; } =
        TimeSpan.FromSeconds(EnvironmentInt("IDRAK_RETIME_LIMIT_S") is { } seconds and >= 0 ? seconds : 120);

    /// <summary>
    /// The folder the library keeps what it downloads, prepares and measures in: downloads (<c>downloads/</c>), prepared
    /// <c>.gguf</c> models (<c>gguf/</c>), the CPU's, Vulkan's, CUDA's, HIP's and the cluster's measured choices and
    /// compiled kernels, the feature cache and the noise model. Set it at start-up, before the first device or download
    /// (an app sets its own storage here): every cache reads it when it first needs a path, so a value set then takes
    /// effect everywhere. Null (the default, and what setting null brings back): the folder <c>IDRAK_CACHE</c> names,
    /// else <c>.cache/idrak</c> in the user's profile folder; where the profile folder is empty or not absolute (as it can
    /// be inside a phone's app), <c>idrak</c> in the local application data folder, and where that is not absolute either,
    /// <c>idrak</c> in the temporary folder. A relative value is made absolute against the current folder when it is read,
    /// so the result is never relative. A cache's own variable still wins for that cache (<c>IDRAK_VULKAN_TUNING_CACHE</c>,
    /// <c>IDRAK_TUNING_CACHE</c>, <c>IDRAK_HIP_KERNEL_CACHE</c>, <c>IDRAK_RNNOISE_MODEL</c>, …).
    /// </summary>
    /// <exception cref="ArgumentException">Set to an empty or blank folder.</exception>
    [System.Diagnostics.CodeAnalysis.AllowNull]
    public static string CacheFolder
    {
        get => Volatile.Read(ref s_cacheFolder) is { } set ? Path.GetFullPath(set) : CacheFolderFrom(Environment.GetEnvironmentVariable("IDRAK_CACHE"));
        set
        {
            if (value is not null)
            {
                ArgumentException.ThrowIfNullOrWhiteSpace(value);
            }

            Volatile.Write(ref s_cacheFolder, value);
        }
    }

    // CacheFolder as set (null: from IDRAK_CACHE or the default, read each time it is asked).
    private static string? s_cacheFolder;

    // Whether a switch variable's value turns its setting on: 1, on, true or yes (any case, spaces around).
    internal static bool SwitchedOn(string? value) => value.AsSpan().Trim() is var v
        && (v is "1" || v.Equals("on", StringComparison.OrdinalIgnoreCase) || v.Equals("true", StringComparison.OrdinalIgnoreCase) || v.Equals("yes", StringComparison.OrdinalIgnoreCase));

    // Whether a switch variable's value turns its setting off: 0, off, false or no (any case, spaces around).
    internal static bool SwitchedOff(string? value) => value.AsSpan().Trim() is var v
        && (v is "0" || v.Equals("off", StringComparison.OrdinalIgnoreCase) || v.Equals("false", StringComparison.OrdinalIgnoreCase) || v.Equals("no", StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// The cache folder when <see cref="CacheFolder"/> is not set: <paramref name="variable"/> (IDRAK_CACHE's value) made
    /// absolute when given, else under the first absolute folder of <paramref name="profile"/> (the user's profile),
    /// <paramref name="localData"/> (the local application data) and <paramref name="temporary"/> (the temporary folder),
    /// each the system's when null.
    /// </summary>
    internal static string CacheFolderFrom(string? variable, string? profile = null, string? localData = null, string? temporary = null)
    {
        if (!string.IsNullOrWhiteSpace(variable))
        {
            return Path.GetFullPath(variable);
        }

        profile ??= Environment.GetFolderPath(Environment.SpecialFolder.UserProfile, Environment.SpecialFolderOption.DoNotVerify);
        if (Path.IsPathFullyQualified(profile))
        {
            return Path.Combine(profile, ".cache", "idrak");
        }

        localData ??= Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.DoNotVerify);
        return Path.IsPathFullyQualified(localData) ? Path.Combine(localData, "idrak") : Path.GetFullPath(Path.Combine(temporary ?? Path.GetTempPath(), "idrak"));
    }

    private static double s_tuningNeighbourOctaves = EnvironmentDouble("IDRAK_TUNE_NEIGHBOUR_OCTAVES") is { } octaves && octaves >= 0 ? octaves : 1;

    private static TimeSpan s_tuningBudget = TimeSpan.FromMilliseconds(EnvironmentDouble("IDRAK_TUNE_BUDGET_MS") is { } budget && budget > 0 ? budget : 500);

    private static double s_tuningConfidence = EnvironmentDouble("IDRAK_TUNE_CONFIDENCE") is { } confidence && confidence > 0 && confidence <= 1 ? confidence : 0.8;

    private static double s_tuningRoundsShare = EnvironmentDouble("IDRAK_TUNE_ROUNDS_SHARE") is { } roundsShare && roundsShare >= 0 && !double.IsPositiveInfinity(roundsShare) ? roundsShare : 4;

    private static double s_stepTieBand = EnvironmentDouble("IDRAK_TUNE_STEP_BAND") is { } band && band >= 0 && band < 1 ? band : 0.10;

    private static double s_stepDrift = EnvironmentDouble("IDRAK_TUNE_STEP_DRIFT") is { } drift && drift > 0 && drift < 1 ? drift : 0.03;

    private static int s_stepRestarts = EnvironmentInt("IDRAK_TUNE_STEP_RESTARTS") is { } restarts && restarts >= 0 ? restarts : 2;

    private static double s_workspaceShare = EnvironmentDouble("IDRAK_WORKSPACE_SHARE") is { } share && share > 0 && share <= 1 ? share : 0.5;

    // The shares as set (NaN: not set, the defaults apply).
    private static double s_precisionShare = ShareSetting(Environment.GetEnvironmentVariable("IDRAK_PRECISION_SHARE"));

    private static double s_int8PrecisionShare = ShareSetting(Environment.GetEnvironmentVariable("IDRAK_INT8_PRECISION_SHARE"));

    // A share's text as a setting: NaN for none (empty or "default"), else the share it reads (ParsePrecisionShare).
    private static double ShareSetting(string? text) =>
        text.AsSpan().Trim() is var s && (s.IsEmpty || s.Equals("default", StringComparison.OrdinalIgnoreCase)) ? double.NaN : ParsePrecisionShare(text);

    /// <summary>
    /// The share of a stored type's own weight error that a product's rounding of x may add: the precision gate
    /// (<see cref="ProductPrecision.Gate(TypeDescription, XForm)"/>) by which the CUDA, Vulkan and HIP devices offer their lanes that round x (the
    /// fewest int8 digits, float terms or E2M1 digits of x that pass it) and to which the device proof holds every such
    /// lane. <see cref="ProductPrecision.Share"/>, an eighth, by default: the total error then grows by under 1 %. The
    /// default holds for every form of x but one: x's int8 digits over a scaled integer block type of codes up to 8 bits
    /// (every type the CPU's integer lanes take: Q4_K, Q8_0, the 2- to 6-bit K types, the IQ and TQ types;
    /// <see cref="ProductPrecision.IntegerBlocks"/>) take <see cref="Int8PrecisionShare"/>'s default,
    /// <see cref="ProductPrecision.Int8Share"/>: one int8 digit a block, as the CPU's integer lanes round x. A share set
    /// here (or by IDRAK_PRECISION_SHARE) applies to every form, those int8 digits included (an eighth: two digits for
    /// Q4_K and Q8_0, as before the int8 default), unless <see cref="Int8PrecisionShare"/> is set too. A share above the
    /// default lets the lanes round x more coarsely, in fewer digits or terms: faster, as their products do less work,
    /// with more of x's rounding in the products. A type with no scale keeps float32's floor (<see cref="ProductPrecision.Floor"/>)
    /// whatever the share. A device reads it when it first makes a type's plan, so set it before a type's first product.
    /// Device proofs and the CUDA, Vulkan and HIP tuning records are keyed by the shares in effect: one made under others
    /// is not read. IDRAK_PRECISION_SHARE sets it (<see cref="ParsePrecisionShare"/>; empty or "default": not set).
    /// Reading gives the share in effect for every form but those int8 digits; <see cref="PrecisionShareSetting"/> says
    /// whether it is set.
    /// </summary>
    public static double PrecisionShare
    {
        get => PrecisionShareSetting ?? ProductPrecision.Share;
        set => PrecisionShareSetting = value;
    }

    /// <summary>
    /// The share <see cref="PrecisionShare"/> is set to, or null where it is not set (the defaults: <see cref="ProductPrecision.Share"/>
    /// for every form, <see cref="ProductPrecision.Int8Share"/> for the int8 digits of a scaled integer block type); setting
    /// null restores them.
    /// </summary>
    public static double? PrecisionShareSetting
    {
        get => Volatile.Read(ref s_precisionShare) is var share && double.IsNaN(share) ? null : share;
        set => Volatile.Write(ref s_precisionShare, value is { } share ? Positive(share, nameof(value)) : double.NaN);
    }

    /// <summary>
    /// The share of x's int8 digits over a scaled integer block type of codes up to 8 bits (every type the CPU's integer
    /// lanes take: <see cref="ProductPrecision.IntegerBlocks"/>), or null where it is not set: then <see cref="PrecisionShare"/>'s
    /// where that is set, else <see cref="ProductPrecision.Int8Share"/> (one int8 digit a block for every such type, as the
    /// CPU's integer lanes round x). Other types' int8 digits, and every other form of x, take <see cref="PrecisionShare"/>.
    /// IDRAK_INT8_PRECISION_SHARE sets it (<see cref="ParsePrecisionShare"/>; empty or "default": not set).
    /// </summary>
    public static double? Int8PrecisionShare
    {
        get => Volatile.Read(ref s_int8PrecisionShare) is var share && double.IsNaN(share) ? null : share;
        set => Volatile.Write(ref s_int8PrecisionShare, value is { } share ? Positive(share, nameof(value)) : double.NaN);
    }

    // A share as set: a positive finite number.
    private static double Positive(double share, string name) =>
        share > 0 && double.IsFinite(share) ? share : throw new ArgumentOutOfRangeException(name, share, "The precision share is a positive number.");

    /// <summary>
    /// A precision share (<see cref="PrecisionShare"/>) by its text: empty or "default" for <see cref="ProductPrecision.Share"/>,
    /// else a positive number ("0.25", "4") or a fraction of two ("1/4"), invariant culture.
    /// </summary>
    /// <exception cref="ArgumentException">Text that is none of these, or a share that is not a positive finite number.</exception>
    public static double ParsePrecisionShare(string? text)
    {
        var s = text.AsSpan().Trim();
        if (s.IsEmpty || s.Equals("default", StringComparison.OrdinalIgnoreCase))
        {
            return ProductPrecision.Share;
        }

        const System.Globalization.NumberStyles Style = System.Globalization.NumberStyles.Float;
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        int slash = s.IndexOf('/');
        double share = double.NaN;
        if (slash < 0)
        {
            _ = double.TryParse(s, Style, culture, out share);
        }
        else if (double.TryParse(s[..slash], Style, culture, out double over) && double.TryParse(s[(slash + 1)..], Style, culture, out double under))
        {
            share = over / under;
        }

        return share > 0 && double.IsFinite(share) ? share
            : throw new ArgumentException(string.Create(culture,
                $"Precision share '{text}': use a positive number or a fraction (0.25, 1/4, 4), or default ({ProductPrecision.Share})."), nameof(text));
    }

    /// <summary>
    /// Device memory left free for the display and other programs: a new allocation on a CUDA, Vulkan or HIP device that would leave less free is treated
    /// as not fitting, so the driver never has to page device memory out to system memory on its own (on Windows that makes
    /// long kernels, which the watchdog resets as a hung device). Null (the default): a sixteenth of each device's memory, at
    /// least <see cref="GpuMemoryReserveFloor"/>. IDRAK_GPU_MEMORY_RESERVE_MB sets it in MiB (0: none).
    /// </summary>
    public static long? GpuMemoryReserve { get; set; } = EnvironmentMebibytes("IDRAK_GPU_MEMORY_RESERVE_MB");

    /// <summary>
    /// The host's memory left free (its physical memory and the commit the system can still charge) by a device whose
    /// storages are mapped into the process (an integrated device's system memory, a mapped heap): a measurement that would
    /// leave less free on the host takes a lighter path (Vulkan's prompt measurement leaves out the splits of k whose
    /// partial sums would). Null (the default): an eighth of the host's memory, at least the device's own reserve;
    /// IDRAK_HOST_MEMORY_RESERVE_MB sets it in MiB (0: the device's reserve alone).
    /// </summary>
    public static long? HostMemoryReserve { get; set; } = EnvironmentMebibytes("IDRAK_HOST_MEMORY_RESERVE_MB");

    /// <summary>
    /// The share of each byte of a CUDA, Vulkan or HIP device's memory the platform charges to the host's commit (a
    /// platform whose display driver backs device memory with the host's commit charges it one for one): a load's
    /// placement counts that share of the device's planned bytes against the host's room, beside the host's own copies of
    /// weights. Null (the default): each device's own, measured once a process (Backend.DeviceCommitShare: a small block
    /// of the device's memory allocated, the process's commit read before and after). IDRAK_DEVICE_COMMIT_SHARE sets it
    /// (0: device memory charges none).
    /// </summary>
    public static double? DeviceCommitShare
    {
        get => s_deviceCommitShare;
        set
        {
            if (value is { } share && !(share >= 0 && share <= 4))
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The device's commit share is from 0 to 4 (or null: measured).");
            }

            s_deviceCommitShare = value;
        }
    }

    private static double? s_deviceCommitShare = EnvironmentDouble("IDRAK_DEVICE_COMMIT_SHARE") is { } commitShare && commitShare >= 0 && commitShare <= 4 ? commitShare : null;

    /// <summary>
    /// The least <see cref="GpuMemoryReserve"/> keeps free on a CUDA, Vulkan or HIP device (its share, a sixteenth, where that is
    /// more). Null (the default): measured on the device, what its driver took for the backend beyond Idrak's own allocations
    /// while it opened the device and loaded or ran its first kernels (Vulkan's where the driver reports its memory budget;
    /// 0 where nothing is reported). IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB sets it in MiB.
    /// </summary>
    public static long? GpuMemoryReserveFloor { get; set; } = EnvironmentMebibytes("IDRAK_GPU_MEMORY_RESERVE_FLOOR_MB");

    /// <summary>
    /// When a device is full (or at <see cref="GpuMemoryLimit"/>), place new tensors in pinned system memory that the device
    /// reads and writes directly over PCIe, instead of failing: larger models and training runs work, slower for the data
    /// kept there. Off by default (then a full device raises <see cref="ResourceLimitExceededException"/>); the environment
    /// variable IDRAK_OFFLOAD=1 turns it on.
    /// </summary>
    public static bool OffloadToHostMemory { get; set; } = Environment.GetEnvironmentVariable("IDRAK_OFFLOAD") is "1" or "true";

    /// <summary>
    /// Whether a checkpoint's projection weights a load keeps in system memory (the CPU's layers, a mixture's experts kept
    /// off the device) are held where the file lies, mapped read-only, where the store maps them and the CPU's products
    /// read their type in place: the system's page cache holds their pages once, gives them back under pressure and reads
    /// them again from the file, so they take none of the process's own memory. On by default; IDRAK_MAP_WEIGHTS=0 (or
    /// off, false, no) copies them into the CPU's memory instead.
    /// </summary>
    public static bool MapWeights { get; set; } = !SwitchedOff(Environment.GetEnvironmentVariable("IDRAK_MAP_WEIGHTS"));

    /// <summary>
    /// The most bytes the converted copies of checkpoints may take in the cache folder (<see cref="CacheFolder"/>'s
    /// <c>converted</c>): a load that writes its weights as another type (PretrainedOptions.Weights) from a GGUF file keeps
    /// the converted file there, keyed by the source's identity, the type and the encoder's version, and a later load reuses
    /// it instead of converting again; past this, the least recently used copies go first, and a copy larger than the
    /// bound alone is not kept. Null (the default): half the cache folder's drive's free space when a copy is written;
    /// 0: none kept (every such load converts). IDRAK_CONVERTED_CACHE_MB sets it in MiB.
    /// </summary>
    public static long? ConvertedCacheBytes
    {
        get => s_convertedCacheBytes;
        set
        {
            if (value is < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(value), value, "The converted copies' bound is 0 (none kept) or more bytes, or null: measured.");
            }

            s_convertedCacheBytes = value;
        }
    }

    private static long? s_convertedCacheBytes = EnvironmentMebibytes("IDRAK_CONVERTED_CACHE_MB");

    /// <summary>
    /// Whether the caches of a mixture's experts placed apart follow the device's memory: a prompt's pass that meets a
    /// shortage first takes a quarter of each back, once a pass (the least used experts to system memory, at least one a
    /// layer kept), before layers go back to the host or the pass takes smaller pieces; a prompt's pieces are sized
    /// beside the caches' room still to fill; at a step boundary short of the run's working memory they give the room
    /// (the least used experts, spread over the caches) before a layer goes back to the host; and at step boundaries they
    /// grow back, up to the size they were placed at, into room beside the run's need. On by default; IDRAK_MOE_CACHE_ELASTIC=0 (or off, false, no) keeps each cache at
    /// its placed size.
    /// </summary>
    public static bool ElasticExpertCaches { get; set; } = !SwitchedOff(Environment.GetEnvironmentVariable("IDRAK_MOE_CACHE_ELASTIC"));

    /// <summary>
    /// Whether a load that does not fit a device asks the models already loaded on it to give back device memory
    /// (<see cref="Devices.DeviceMemoryLenders"/>: their layers to the host, cheapest first, each loan said to the telemetry)
    /// before it places itself on the host. A loan slows the lender's run (its layers given back are computed by the CPU or
    /// read across the bus), so off by default: a new model that does not fit goes to the host and the loaded ones keep
    /// their speed. IDRAK_LEND_DEVICE_MEMORY=1 (or on, true, yes) turns it on.
    /// </summary>
    public static bool LendDeviceMemory { get; set; } = SwitchedOn(Environment.GetEnvironmentVariable("IDRAK_LEND_DEVICE_MEMORY"));

    /// <summary>
    /// The size of the chunks a device places long-lived blocks in (<see cref="Backend.LongLivedAllocations"/>: weights and
    /// attention caches), so the driver's page rounding of each block (a block of a page and a little more takes two
    /// pages) is paid once a chunk. Null (the default): 32 of the device's allocation pages, as its driver reports them; 0:
    /// every block its own allocation. IDRAK_GPU_CHUNK_MB sets it in MiB.
    /// </summary>
    public static long? GpuChunkBytes { get; set; } = Environment.GetEnvironmentVariable("IDRAK_GPU_CHUNK_MB") is { Length: > 0 } chunk
        ? long.Parse(chunk, System.Globalization.CultureInfo.InvariantCulture) << 20 : null;

    /// <summary>
    /// The stack each kernel thread is given when a device opens: the driver reserves it for every thread the device can run
    /// at once. Null (the default): none beyond what a kernel needs (the driver raises it for any kernel that needs more,
    /// and the library's kernels need none); a value sets it. IDRAK_GPU_STACK_BYTES sets it.
    /// </summary>
    public static long? GpuStackBytes { get; set; } = Environment.GetEnvironmentVariable("IDRAK_GPU_STACK_BYTES") is { Length: > 0 } stack
        ? long.Parse(stack, System.Globalization.CultureInfo.InvariantCulture) : null;

    /// <summary>
    /// Where frozen lookup tables live on a device that can keep storages in system memory (see <see cref="LookupTablePlacement"/>):
    /// <see cref="LookupTablePlacement.Automatic"/> by default (on the device until it is full, then in system memory for
    /// good). IDRAK_LOOKUP_TABLES sets it: auto, host or device. A build's own setting (DecoderBuildOptions.LookupTables,
    /// PretrainedOptions.LookupTables) wins.
    /// </summary>
    public static LookupTablePlacement LookupTables { get; set; } = ParseLookupTables(Environment.GetEnvironmentVariable("IDRAK_LOOKUP_TABLES"));

    /// <summary>
    /// A placement by name: "auto" (or empty), "host" or "device", any case.
    /// </summary>
    /// <exception cref="ArgumentException">Another name.</exception>
    public static LookupTablePlacement ParseLookupTables(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        null or "" or "auto" or "automatic" => LookupTablePlacement.Automatic,
        "host" or "system" => LookupTablePlacement.HostMemory,
        "device" or "gpu" => LookupTablePlacement.DeviceMemory,
        _ => throw new ArgumentException($"Lookup table placement '{name}': use auto, host or device.", nameof(name)),
    };

    /// <summary>
    /// Which vector paths the CPU's kernels take (<see cref="CpuVectorPaths"/>): <see cref="CpuVectorPaths.Automatic"/> by
    /// default (the platform's intrinsics where the runtime reports them, else portable 128-bit vectors where it
    /// accelerates them). IDRAK_CPU_VECTORS sets it at start: auto, native, portable or scalar. Every path gives the same
    /// results; the products read it on every call.
    /// </summary>
    public static CpuVectorPaths CpuVectors { get; set; } = ParseCpuVectors(Environment.GetEnvironmentVariable("IDRAK_CPU_VECTORS"));

    /// <summary>A vector path setting by name: "auto" (or empty), "native", "portable" or "scalar", any case.</summary>
    /// <exception cref="ArgumentException">Another name.</exception>
    public static CpuVectorPaths ParseCpuVectors(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        null or "" or "auto" or "automatic" => CpuVectorPaths.Automatic,
        "native" or "intrinsics" => CpuVectorPaths.Native,
        "portable" => CpuVectorPaths.Portable,
        "scalar" or "none" => CpuVectorPaths.Scalar,
        _ => throw new ArgumentException($"CPU vector paths '{name}': use auto, native, portable or scalar.", nameof(name)),
    };

    /// <summary>
    /// With <see cref="OffloadToHostMemory"/>: when the device fills up, first move the storages that are used least to
    /// system memory (optimizer state, then frozen weights such as a LoRA base model, largest first) to make room, and
    /// only then place new tensors there. On by default; off restores the older behaviour (whatever is allocated after
    /// the device is full goes to system memory).
    /// </summary>
    public static bool OffloadColdFirst { get; set; } = true;

    /// <summary>
    /// Before a layer computes (forward or backward), copy its offloaded weights to the device, the next layer's in the
    /// background while this one runs, instead of reading them over PCIe as the kernels go. On by default.
    /// </summary>
    public static bool PrefetchOffloadedWeights { get; set; } = true;

    /// <summary>
    /// Bring offloaded tensors back to the device when memory frees up (checked at each optimizer step and by
    /// <see cref="ReturnOffloaded"/>), hottest first, while the device keeps <see cref="OffloadReturnHeadroom"/> free.
    /// On by default.
    /// </summary>
    public static bool ReturnOffloadedTensors { get; set; } = true;

    /// <summary>
    /// Device memory kept free when offloaded tensors come back, so a step that needs a little more does not push them
    /// straight out again. Null (the default): an eighth of each device's memory, at least <see cref="OffloadReturnHeadroomFloor"/>.
    /// IDRAK_OFFLOAD_RETURN_HEADROOM_MB sets it in MiB.
    /// </summary>
    public static long? OffloadReturnHeadroom { get; set; } = EnvironmentMebibytes("IDRAK_OFFLOAD_RETURN_HEADROOM_MB");

    /// <summary>
    /// The least <see cref="OffloadReturnHeadroom"/> keeps free on a CUDA or HIP device (its share, an eighth, where that is
    /// more). Null (the default): measured, the most a step has needed above what was in use when it began (0 before a step
    /// has run). IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB sets it in MiB.
    /// </summary>
    public static long? OffloadReturnHeadroomFloor { get; set; } = EnvironmentMebibytes("IDRAK_OFFLOAD_RETURN_HEADROOM_FLOOR_MB");

    /// <summary>
    /// Brings offloaded tensors back to the device (or every device when <paramref name="device"/> is null) where they fit now,
    /// e.g. after training, when the activations are gone: the device's cached blocks are released first, then tensors come
    /// back hottest first while the headroom (<see cref="OffloadReturnHeadroom"/>) stays free. Returns how many moved.
    /// </summary>
    public static int ReturnOffloaded(Device? device = null)
    {
        int moved = 0;
        foreach (var d in device is null ? Device.InUse() : [device])
        {
            if (d.Backend.Offload is { OffloadedCount: > 0 } offload)
            {
                d.Backend.ReleaseCachedMemory();
                moved += offload.Rebalance(makeRoom: false);
            }
        }

        return moved;
    }

    private static int? EnvironmentInt(string name) =>
        Environment.GetEnvironmentVariable(name) is { Length: > 0 } s && int.TryParse(s, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int value) ? value : null;

    private static double? EnvironmentDouble(string name) =>
        Environment.GetEnvironmentVariable(name) is { Length: > 0 } s && double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double value) ? value : null;

    private static long? EnvironmentMebibytes(string name) =>
        Environment.GetEnvironmentVariable(name) is { Length: > 0 } s && long.TryParse(s, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long value) && value >= 0 ? value << 20 : null;

    /// <summary>The options CPU loops run <see cref="Parallel"/> with: at most <see cref="MaxCpuThreads"/> threads.</summary>
    public static ParallelOptions ParallelOptions => s_parallelOptions;

    /// <summary>Whether CPU work should be split across threads at all.</summary>
    public static bool AllowParallel => s_parallelOptions.MaxDegreeOfParallelism > 1;

    /// <summary>Returns the memory accounting for <paramref name="device"/>.</summary>
    public static MemoryUsage GetMemoryUsage(Device device) => device.Backend.GetMemoryUsage();

    /// <summary>Starts the device's peak of bytes in use (<see cref="MemoryUsage.Peak"/>) again from what is in use now.</summary>
    public static void ResetPeakMemoryUsage(Device device) => device.Backend.ResetPeakMemoryUsage();

    /// <summary>
    /// Writes what every device in use keeps for later processes and has not written yet (Vulkan's pipeline cache, which a
    /// device otherwise writes a short while after its last new pipeline and when the process exits), reporting it to
    /// telemetry as it does when it writes on its own (<c>KernelsLoaded</c>). A command line calls it before its last output, so
    /// a run that ends sooner than that still reports its pipelines; an app may call it whenever it wants them kept.
    /// </summary>
    public static void FlushCaches()
    {
        foreach (var started in Device.InUse())
        {
            started.Backend.FlushCaches();
        }
    }

    /// <summary>Returns cached (unused) blocks to the system for one device, or every initialized device when null.</summary>
    public static void ReleaseCachedMemory(Device? device = null)
    {
        if (device is not null)
        {
            device.Backend.ReleaseCachedMemory();
            return;
        }

        foreach (var started in Device.InUse())
        {
            started.Backend.ReleaseCachedMemory();
        }
    }
}
