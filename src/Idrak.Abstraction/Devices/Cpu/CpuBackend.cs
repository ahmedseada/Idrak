// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction.Devices.Cpu;

internal sealed class CpuStorage(CpuBackend backend, float[] data, int length) : Storage(backend, length), IHostStorage
{
    public float[] Data = data;                                         // null while evicted (Backend.Evict)

    /// <summary>The described lanes settled for its products where it is a stored weight (made the first time one settles).</summary>
    public ProductLanes? Lanes;

    /// <inheritdoc />
    public Span<float> HostMemory => Data.AsSpan(0, Length);
}

/// <summary>
/// The CPU device: pooled managed arrays as its memory, and the described lane's products of stored weights
/// (CpuBackend.Lanes.cs), its only kernels.
/// </summary>
internal sealed partial class CpuBackend : Backend, IMemoryReport
{
    public static readonly CpuBackend Instance = new();

    /// <summary>Element-wise work (≈ element operations) from which kernels split across cores: measured, see <see cref="CpuTuning.ParallelElements"/>.</summary>
    internal static int ParallelThreshold => CpuTuning.ParallelElements;

    // The pool: the arrays given back, by their size class (SizeClasses: a length rounded up to its class, each array of
    // its class's length), a bucket each at the class's place, made the first time an array of the class comes back.
    private readonly PoolBucket?[] _pool = new PoolBucket?[SizeClasses.Count];
    private long _poolClock;

    // A class's arrays given back, and when the class was last taken or given back (a count of pool events): the least
    // recently used classes go first when a miss frees cached blocks (ReleaseCachedFor).
    private sealed class PoolBucket
    {
        public readonly Stack<float[]> Blocks = new();
        public long Used;
    }
    private readonly MemoryAccountant _memory;
    private readonly string? _name;

    private CpuBackend()
    {
        _memory = new(() => ComputeResources.CpuMemoryLimit, "the CPU");
    }

    // A separate CPU backend (Device.CreateSeparateBackend): its own pool, held to its own cap (the CPU's limit when none).
    private CpuBackend(SeparateBackendOptions options)
    {
        long? cap = options.MemoryLimit;
        _memory = new(() => cap ?? ComputeResources.CpuMemoryLimit, options.Name);
        _name = options.Name;
    }

    internal static CpuBackend CreateSeparate(SeparateBackendOptions options) => new(options);

    // The CPU's own backend (Instance) lives for the process; a separate one (it has a name) is disposed by its caller.
    protected override bool LivesForProcess => _name is null;

    // A separate backend's pool goes: the arrays are the garbage collector's once nothing holds them.
    protected override void Dispose(bool disposing)
    {
        lock (_pool)
        {
            foreach (var bucket in _pool)
            {
                if (bucket is null)
                {
                    continue;
                }

                foreach (var data in bucket.Blocks)
                {
                    _memory.Freed((long)data.Length * sizeof(float));
                }
            }

            Array.Clear(_pool);
        }
    }

    // The CPU's limits: its described lane takes the rows of x it measures fastest at each shape; its attention reads any head size.
    public override BackendCapabilities Capabilities { get; } = new()
    {
        FewRows = CpuTuning.FewRows,
        DecodeAttentionHeadDim = int.MaxValue,
        TiledAttentionHeadDim = int.MaxValue,
        StridedInputs = StridedInputSet(),
    };

    public override string Kind => "cpu";

    /// <summary>Whether a measured choice's tie is still re-timed in the real pass (CpuRetimes).</summary>
    public override bool ChoicesOpen => CpuRetimes.Pending;

    /// <summary>A prompt's pass ended: the tie re-timed in it has its latest segment closed here (CpuRetimes.PassEnds).</summary>
    public override void PassEnds() => CpuRetimes.PassEnds();

    public override string Name => _name ?? $"CPU ({Environment.ProcessorCount} threads, {System.Numerics.Vector<float>.Count}-wide SIMD)";

    public override BackendHardware Hardware
    {
        get
        {
            var memory = Memory;
            return new()
            {
                MemoryBytes = memory.Total,
                HardwareKind = "cpu",
                ComputeUnits = Environment.ProcessorCount,
                SubgroupSize = Vector<float>.Count,
                Facts = [.. HardwareFacts(CpuInfo.Current), .. MemoryFacts(memory)],
            };
        }
    }

    // What the processor reports (CpuInfo), for device listings.
    internal static KeyValuePair<string, string>[] HardwareFacts(CpuInfo cpu)
    {
        var facts = new List<KeyValuePair<string, string>>(7) { new("processor", cpu.Model.Length > 0 ? cpu.Model : "not reported") };
        if (cpu.CoreGroups.Length > 0)
        {
            facts.Add(new("core groups", CpuInfo.DescribeGroups(cpu.CoreGroups)));
        }

        facts.Add(new("threads", string.Create(CultureInfo.InvariantCulture, $"{cpu.LogicalProcessors} threads, {cpu.PhysicalCores} cores")));
        facts.Add(new("instruction sets", cpu.InstructionSets));
        facts.Add(new("vectors", string.Create(CultureInfo.InvariantCulture,
            $"{cpu.VectorFloats} floats ({cpu.WidestFloats} at the widest), {cpu.VectorRegisters} registers, fused multiply-add {(cpu.FusedMultiplyAdd ? "yes" : "no")}")));
        facts.Add(new("vector paths", CpuTuning.DescribeVectorPaths()));
        facts.Add(new("caches", string.Create(CultureInfo.InvariantCulture,
            $"L1d {cpu.L1 >> 10} KiB, L2 {cpu.L2 >> 10} KiB per core, L3 {(cpu.L3 > 0 ? $"{cpu.L3 >> 20} MiB" : "unknown")}, line {cpu.CacheLine} B{(cpu.CachesReported ? "" : " (not reported: fallbacks)")}")));
        return [.. facts];
    }

    public override Storage Allocate(int length, bool zeroed)
    {
        ThrowIfDisposed();
        int cls = SizeClasses.Of(length);                       // the array: the length rounded up to its class
        int capacity = (int)Math.Min(SizeClasses.Size(cls), Array.MaxLength);
        long bytes = (long)capacity * sizeof(float);
        bool releaseCache = _memory.MustReleaseCacheFor(bytes); // throws when over the in-use limit
        float[]? data = null;
        lock (_pool)
        {
            if (_pool[cls] is { Blocks.Count: > 0 } bucket)
            {
                data = bucket.Blocks.Pop();
                bucket.Used = ++_poolClock;
                _memory.Reused((long)data.Length * sizeof(float));
            }
        }

        if (data is null)
        {
            // A miss while the pool caches more than is in use: as much as the miss takes goes first, the least recently
            // used sizes first (rule 77), so the process does not grow past twice what it uses. Shapes that change (lines
            // of other widths, page after page) would otherwise leave every earlier size cached and grow the process until
            // the machine runs out. Freeing as much whenever the pool held as much as the miss took (as before) dropped
            // the sizes a cycle reuses: a decoding step's misses freed the prompt pass's blocks, and a prompt pass's layer
            // allocating any size it did not last time freed its feed-forward block's (then the least recently used), so
            // each layer's activations were allocated anew (Qwen3-1.7B Q4_K, a bench run: [128, 6144] 128 of 588
            // allocations from the pool, [1, 2048] 32,088 of 48,077), into memory the process had not touched.
            if (releaseCache)
            {
                ReleaseCachedMemory();
            }
            else if (_memory.Usage is var usage && usage.Cached > usage.InUse)
            {
                ReleaseCachedFor(bytes);
            }

            data = zeroed ? new float[capacity] : GC.AllocateUninitializedArray<float>(capacity);
            _memory.Allocated(bytes);
        }
        else if (zeroed)
        {
            Array.Clear(data);
        }

        return new CpuStorage(this, data, length);
    }

    protected override void Detach(Storage storage) => ((CpuStorage)storage).Data = null!;

    protected override void Attach(Storage storage, Storage fresh) => ((CpuStorage)storage).Data = ((CpuStorage)fresh).Data;

    public override void Return(Storage storage)
    {
        if (storage is MappedStorage mapped)
        {
            ReleaseMapping(mapped);                                        // a file's mapping (plan 37, W3): not pooled
            return;
        }

        var data = ((CpuStorage)storage).Data;
        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // a tensor that outlived its backend: nothing to keep
            }

            int cls = SizeClasses.Below(data.Length);                     // (the class's length, or a longer one)
            var bucket = _pool[cls] ??= new PoolBucket();
            bucket.Blocks.Push(data);
            bucket.Used = ++_poolClock;
            _memory.Returned((long)data.Length * sizeof(float));
        }
    }

    // Frees cached blocks, the sizes least recently taken or given back first, until at least `bytes` are freed (or the
    // pool is empty). A few sizes at most: each round finds the oldest by a scan, nothing allocated.
    private void ReleaseCachedFor(long bytes)
    {
        lock (_pool)
        {
            long freed = 0;
            while (freed < bytes)
            {
                long stamp = long.MaxValue;
                PoolBucket? found = null;
                foreach (var bucket in _pool)
                {
                    if (bucket is { Blocks.Count: > 0 } && bucket.Used < stamp)
                    {
                        (stamp, found) = (bucket.Used, bucket);
                    }
                }

                if (found is null)
                {
                    return;
                }

                var blocks = found.Blocks;
                while (blocks.Count > 0 && freed < bytes)
                {
                    long each = (long)blocks.Pop().Length * sizeof(float);
                    _memory.Freed(each);
                    freed += each;
                }
            }
        }
    }

    public override MemoryUsage GetMemoryUsage() => _memory.Usage;

    public override void ResetPeakMemoryUsage() => _memory.ResetPeak();

    // System memory not in use (CpuBackend.Memory: the system's MemAvailable and its group limit where reported, held to
    // the runtime's heap limit where it has one; elsewhere the runtime's total less its load).
    long? IMemoryReport.ReportAvailableMemory() => Memory.Available;

    // The driver's free memory: the CPU has no driver of its own (AvailableMemory is what the system reports).
    long? IMemoryReport.ReportFreeMemory() => null;

    public override void ReleaseCachedMemory()
    {
        lock (_pool)
        {
            foreach (var bucket in _pool)
            {
                while (bucket is { Blocks.Count: > 0 })
                {
                    _memory.Freed((long)bucket.Blocks.Pop().Length * sizeof(float));
                }
            }
        }
    }

    public override void Upload(ReadOnlySpan<float> source, Storage destination)
    {
        ThrowIfDisposed();
        if (destination is MappedStorage mapped)
        {
            WriteIntoMapping(source, mapped, 0);
            return;
        }

        source.CopyTo(D(destination));
    }

    public override void Download(Storage source, Span<float> destination)
    {
        ThrowIfDisposed();
        if (source is MappedStorage mapped)
        {
            CopyOutOfMapping(mapped, 0, destination, s_downloaded);
            return;
        }

        D(source).AsSpan(0, destination.Length).CopyTo(destination);
    }

    public override void DownloadRange(Storage source, int offset, Span<float> destination)
    {
        ThrowIfDisposed();
        if (source is MappedStorage mapped)
        {
            CopyOutOfMapping(mapped, offset, destination, s_downloaded);
            return;
        }

        D(source).AsSpan(offset, destination.Length).CopyTo(destination);
    }

    public override void UploadRange(ReadOnlySpan<float> source, Storage destination, int offset)
    {
        ThrowIfDisposed();
        if (destination is MappedStorage mapped)
        {
            WriteIntoMapping(source, mapped, offset);
            return;
        }

        source.CopyTo(D(destination).AsSpan(offset, source.Length));
    }

    public override void Copy(Storage x, Storage y, int n)
    {
        if (x is MappedStorage mapped)
        {
            CopyOutOfMapping(mapped, 0, D(y).AsSpan(0, n), s_cloned);
            return;
        }

        if ((x.Typed || y.Typed) && !(NativeFloats(x) && NativeFloats(y)))
        {
            CopyValues(x, y, n);
            return;
        }

        D(x).AsSpan(0, n).CopyTo(D(y));
    }

    // y's first n values from x's where either is typed: the stored bytes where both hold one description; else x's values
    // read a chunk at a time in float64 (every type's exact read) and written in y's type (float64's own, float32 rounded
    // once, any other type through its writer, whole groups of its blocks a chunk).
    private static unsafe void CopyValues(Storage x, Storage y, long n)
    {
        fixed (float* wx = D(x), wy = D(y))
        {
            if (x.Typed && y.Typed && x.Type.Description == y.Type.Description)
            {
                long bytes = x.Type.ByteCount(n);
                Buffer.MemoryCopy(wx, wy, bytes, bytes);
                return;
            }

            var type = y.Type;
            bool direct = !y.Typed || type.Native is NativeKind.Float32 or NativeKind.Float64;
            long unit = direct ? 1 : Math.Max(1, type.Description.UnitValues), piece = Math.Max(unit, ChunkValues / unit * unit);
            double* values = DoubleBuffer(6, piece);
            for (long i = 0; i < n; i += piece)
            {
                int count = (int)Math.Min(piece, n - i);
                ReadDoubles(x, wx, i, count, values);
                if (direct)
                {
                    WriteDoubles(y, wy, i, count, values);
                }
                else
                {
                    type.Write(new ReadOnlySpan<double>(values, count), new Span<byte>((byte*)wy + type.ByteCount(i), (int)type.ByteCount(count)));
                }
            }
        }
    }

    public override void Synchronize()
    {
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float[] D(Storage s) => ((CpuStorage)s).Data;
}
