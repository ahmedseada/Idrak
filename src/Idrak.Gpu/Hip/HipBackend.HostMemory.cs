// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Cuda;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// The kind of HIP's offloaded blocks in system memory (HipBackend.Offload.cs, TakeHostBlock), two candidates measured on
// the device and never assumed from its kind:
// - coherent (hipHostMallocPortable | hipHostMallocMapped): fine-grained memory, which the runtime gives any mapped block
//   (the Mapped flag asks for atomics across the host and the device); the device reads it without keeping it in its own
//   caches;
// - non-coherent (the same and hipHostMallocNonCoherent): coarse-grained memory, which the device may keep in its caches
//   between synchronization points; offered only where the device reports that it maps host memory.
// When the first block is taken, one probe block of each kind is pinned and a kernel (sum_f32) reads each in place, timed
// by HIP's Tune between two events (CUDA's comparison and tie rule: the coherent kind, today's, wins a tie); the faster is
// kept for every later block and recorded with the device's tuning (TuneOp.HostMemory, its cache file), so a later process
// reads it instead of measuring. Blocks are pooled by kind (HostPoolIndex), so a block reused is of the kind chosen. Where
// nothing can be measured at that moment (a graph recording, a measurement running, the proof's hold, a profile), that
// block takes the coherent kind and a later block measures. IDRAK_HIP_HOST_MEMORY (auto, coherent, noncoherent)
// overrides the measurement. The placements' readings of a stored type (StoredReadRate) are kept with the same tuning,
// an in-place one by the kind of block it read from.
//
// Why the non-coherent kind is safe for Idrak's use of these blocks (HIP's contract for coarse-grained memory: its
// values are up to date at the stream's synchronization points and kernel boundaries, not while a kernel runs):
// - Stream order: the host never reads or writes a block's host address itself. Every access is a copy
//   (hipMemcpyAsync, hipMemsetD32Async) or a kernel on this device's stream, or on the copy stream after an event the
//   work stream recorded (a prefetch, HipBackend.Staging.cs), so each access begins after the one before it ends. The host
//   sees a block's values only through a runtime copy it waited for (a download, a move back), never by a load of its own
//   while a kernel may hold them in the device's caches.
// - No device-scope atomics on host blocks: the storages kernels reach with atomics (the completion counters, the
//   recurrent sequences' grid barrier) are device-only (AllocateDeviceOnly) and never offloaded or moved, so no atomic
//   needs the fine-grained kind's coherence across the bus. Within one kernel, blocks that pass values through a host
//   block (a split sum's partials) meet in the device's own caches, which coarse-grained memory keeps.
// - One device: a block belongs to the backend that took it; another device reads its values only through copies.
internal sealed unsafe partial class HipBackend
{
    /// <summary>hipHostMalloc's flag of coarse-grained memory: the device may keep it in its caches (it clears the atomics that the Mapped flag asks for).</summary>
    internal const uint HostMallocNonCoherent = 0x80000000;

    /// <summary>The setting of the offloaded blocks' kind: auto (measured), coherent or noncoherent.</summary>
    internal const string HostMemoryVariable = "IDRAK_HIP_HOST_MEMORY";

    /// <summary>
    /// IDRAK_HIP_HOST_MEMORY's text (auto, coherent or noncoherent; unset: auto), read when a backend first needs a new
    /// pinned block; tests and benchmarks set it to compare the kinds.
    /// </summary>
    internal static string? HostMemorySetting { get; set; } = Environment.GetEnvironmentVariable(HostMemoryVariable);

    /// <summary>The coherent kind (fine-grained): a candidate's number in the measurement and the tuning record.</summary>
    internal const int CoherentHostBlocks = 0;

    /// <summary>The non-coherent kind (coarse-grained): a candidate's number in the measurement and the tuning record.</summary>
    internal const int NonCoherentHostBlocks = 1;

    private static readonly int[] HostKinds = [CoherentHostBlocks, NonCoherentHostBlocks];

    // The measured choice's key (one a device: the kind serves every block).
    private static TuneKey HostMemoryKey => new(TuneOp.HostMemory, 0, 0, 0, 0);

    // The kind every new block takes (−1: not chosen yet), why, and whether a thread is measuring it now.
    private int _hostKind = -1;
    private string _hostKindWhy = "";
    private int _choosingHostKind;
    private readonly Lock _hostKindLock = new();

    /// <summary>
    /// The kind IDRAK_HIP_HOST_MEMORY's text asks for: null for auto (or nothing given), else
    /// <see cref="CoherentHostBlocks"/> or <see cref="NonCoherentHostBlocks"/>.
    /// </summary>
    /// <exception cref="ArgumentException">Neither auto, coherent nor noncoherent.</exception>
    internal static int? ParseHostMemory(string? value)
    {
        string text = value?.Trim() ?? "";
        if (text.Length == 0 || text.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        if (text.Equals("coherent", StringComparison.OrdinalIgnoreCase))
        {
            return CoherentHostBlocks;
        }

        return text.Equals("noncoherent", StringComparison.OrdinalIgnoreCase) || text.Equals("non-coherent", StringComparison.OrdinalIgnoreCase)
            ? NonCoherentHostBlocks
            : throw new ArgumentException($"{HostMemoryVariable} '{value}': auto (measured), coherent or noncoherent.");
    }

    /// <summary>The kind this backend's new pinned blocks take (−1: not chosen yet), for tests and diagnostics.</summary>
    internal int HostBlockKind => Volatile.Read(ref _hostKind);

    /// <summary>Whether <paramref name="storage"/> lives in a coherent pinned block (null: not in system memory), for tests and diagnostics.</summary>
    internal static bool? HostBlockCoherent(Storage storage) => storage is HipStorage { Host: { } block } ? block.Coherent : null;

    /// <summary>
    /// Forgets the kind chosen (tests: a setting changed takes effect at the next new block); the pooled blocks are given
    /// back, so the next block is new. Blocks in use keep their kind: both kinds serve every use.
    /// </summary>
    internal void ForgetHostBlockKind()
    {
        ReleaseCachedMemory();
        lock (_hostKindLock)
        {
            (_hostKindWhy, _hostKind) = ("", -1);
        }
    }

    // The flags of a new pinned block of `bytes`: the kind chosen, else chosen now (measured where it can be).
    private uint HostBlockFlags(long bytes, out bool coherent)
    {
        int kind = Volatile.Read(ref _hostKind);
        if (kind < 0)
        {
            kind = ChooseHostKind(bytes);
        }

        coherent = kind != NonCoherentHostBlocks;
        return HostMallocPortable | HostMallocMapped | (coherent ? 0 : HostMallocNonCoherent);
    }

    // The kind for a new block: the setting's; the one kind where the device does not report mapping host memory; the
    // formula's with tuning off or no kernel to time; the one measured before (the device's tuning); else measured now.
    // A kind kept serves every later block; where nothing can be measured now (or another thread is measuring it) this
    // block takes the coherent kind and a later new block measures.
    private int ChooseHostKind(long bytes)
    {
        if (ParseHostMemory(HostMemorySetting) is { } asked)
        {
            return KeepHostKind(asked, $"{HostMemoryVariable}={HostMemorySetting!.Trim()}");
        }

        if (DeviceLimits.CanMapHostMemory != 1)
        {
            return KeepHostKind(CoherentHostBlocks, DeviceLimits.CanMapHostMemory == 0
                ? "the device reports that it maps no host memory: the mapped kind only"
                : "the device does not report whether it maps host memory: the mapped kind only");
        }

        if (!Autotune)
        {
            return KeepHostKind(CoherentHostBlocks, "IDRAK_AUTOTUNE=0: the formula's");
        }

        if (Tuning.TryKnown(HostMemoryKey, HostKinds, out int known))
        {
            return KeepHostKind(known, "measured on this device before (its tuning)");
        }

        if (Gcn(Kernel.SumF32) is null)
        {
            return KeepHostKind(CoherentHostBlocks, "no kernel to time a read with: the formula's");
        }

        if (!CanMeasure || Interlocked.CompareExchange(ref _choosingHostKind, 1, 0) != 0)
        {
            return CoherentHostBlocks;                                     // not kept: a later new block measures
        }

        try
        {
            int measured = MeasureHostKinds(bytes);
            if (measured < 0)
            {
                return KeepHostKind(CoherentHostBlocks, "the probe blocks could not be pinned: the formula's");
            }

            return Tuning.TryKnown(HostMemoryKey, HostKinds, out int recorded)
                ? KeepHostKind(recorded, "measured: a kernel's read of a block of each kind in place")
                : CoherentHostBlocks;                                      // the measurement was held meanwhile: a later block measures
        }
        finally
        {
            Volatile.Write(ref _choosingHostKind, 0);
        }
    }

    private int KeepHostKind(int kind, string why)
    {
        lock (_hostKindLock)
        {
            if (_hostKind < 0)
            {
                _hostKindWhy = why;
                Volatile.Write(ref _hostKind, kind);
            }

            return _hostKind;
        }
    }

    // Times a kernel's read in place of a probe block of each kind (sum_f32 over the block, its partials in the block's
    // tail), Tune choosing and recording the faster; −1 where the probes cannot be pinned. The probe holds `bytes` (the
    // block asked), at least four of the device's L2 caches and at least PinProbeBytes, at most four times that, so the
    // read comes from memory, not the caches. Inside this thread's measurement (t_timing), the kernel's arguments are
    // the probes' own addresses: nothing is allocated, so no allocation comes back here.
    private int MeasureHostKinds(long bytes)
    {
        long probe = Math.Clamp(Math.Max(bytes, 4L * Math.Max(0, DeviceLimits.L2CacheBytes)), PinProbeBytes, 4 * PinProbeBytes);
        int n = (int)(probe / sizeof(float));
        nuint words = (nuint)(n + SumBlocks + 1);
        void* coherent = null, nonCoherent = null;
        try
        {
            void* coherentDevice = null, nonCoherentDevice = null;
            if (hipHostMalloc(&coherent, words * sizeof(float), HostMallocPortable | HostMallocMapped) != Success
                || hipHostMalloc(&nonCoherent, words * sizeof(float), HostMallocPortable | HostMallocMapped | HostMallocNonCoherent) != Success
                || hipHostGetDevicePointer(&coherentDevice, coherent, 0) != Success
                || hipHostGetDevicePointer(&nonCoherentDevice, nonCoherent, 0) != Success)
            {
                return -1;
            }

            MakeCurrent();
            using var use = UseStream();
            ulong[] reads = [(ulong)coherentDevice, (ulong)nonCoherentDevice];
            foreach (ulong x in reads)
            {
                Check(hipMemsetD32Async(x, 0, words, _stream), nameof(hipMemsetD32Async));   // zeros: no value takes a slow path
            }

            var f = Gcn(Kernel.SumF32)!;
            uint blocks = (uint)Math.Min((n + GcnKernels.RowThreads - 1) / GcnKernels.RowThreads, SumBlocks);
            ulong partials = (ulong)n * sizeof(float), result = (ulong)(n + SumBlocks) * sizeof(float);
            return Tune(HostMemoryKey, HostKinds, CoherentHostBlocks, kind =>
            {
                ulong x = reads[kind];
                LaunchKernel(f, blocks, 1, x, x + result, x + partials, U(n), F(1f));
            });
        }
        finally
        {
            if (coherent != null || nonCoherent != null)
            {
                _ = hipStreamSynchronize(_stream);                         // the reads done before the probes go back
            }

            if (coherent != null)
            {
                _ = hipHostFree(coherent);
            }

            if (nonCoherent != null)
            {
                _ = hipHostFree(nonCoherent);
            }
        }
    }

    /// <summary>
    /// The placements' reading of <paramref name="description"/> (Backend.StoredReadRate), kept with this device's tuning
    /// (TuneOp.InPlaceRead or StoredRead: once per machine, device, driver, build, type, probe size and rows' size class;
    /// in place also by kind of block): the record where one is held (in place: for the kind new blocks take, known without
    /// measuring: chosen, the setting's, or the tuning's), else measured and recorded (in place: by the kind of block the
    /// measurement read; its first block chooses the kind where none was chosen, the coherent kind where it could not).
    /// </summary>
    public override double? StoredReadRate(TypeDescription description, long probeBytes, int rows, bool inPlace, Func<double?> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var table = Tuning;
        int? known = inPlace ? KnownHostKind() : 0;
        if (known is { } kind && table.TryMeasured(InPlaceReadings.Key(kind, description, probeBytes, rows, inPlace), out int kept))
        {
            return InPlaceReadings.Rate(kept);
        }

        double? rate = measure();
        if (rate is { } r && r > 0)
        {
            int read = !inPlace ? 0 : Volatile.Read(ref _hostKind) is var chosen && chosen >= 0 ? chosen : CoherentHostBlocks;
            table.Record(InPlaceReadings.Key(read, description, probeBytes, rows, inPlace), InPlaceReadings.Record(r));
        }

        return rate;
    }

    // The kind new blocks take where it is known without measuring (chosen; the setting's; the one kind; the formula's
    // with tuning off; the tuning's), else null.
    private int? KnownHostKind()
    {
        int kind = Volatile.Read(ref _hostKind);
        if (kind >= 0)
        {
            return kind;
        }

        if (ParseHostMemory(HostMemorySetting) is { } asked)
        {
            return asked;
        }

        if (DeviceLimits.CanMapHostMemory != 1 || !Autotune)
        {
            return CoherentHostBlocks;
        }

        return Tuning.TryKnown(HostMemoryKey, HostKinds, out int known) ? known : null;
    }

    // The offloaded blocks' kind and why, for `idrak devices -v` (no commas: the facts' line separates facts by them).
    private string DescribeHostBlocks()
    {
        int kind = Volatile.Read(ref _hostKind);
        string setting = string.IsNullOrWhiteSpace(HostMemorySetting) ? "" : string.Create(CultureInfo.InvariantCulture, $"; {HostMemoryVariable}={HostMemorySetting.Trim()}");
        return kind switch
        {
            CoherentHostBlocks => $"coherent (fine-grained): {_hostKindWhy}",
            NonCoherentHostBlocks => $"non-coherent (coarse-grained; kept in the device's caches): {_hostKindWhy}",
            _ => $"not chosen yet (the first new block measures coherent against non-coherent{setting})",
        };
    }
}
