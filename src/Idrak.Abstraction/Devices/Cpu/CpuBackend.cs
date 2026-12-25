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

    // A class's arrays given back; when one was last taken from it or given back (a count of pool events: the least
    // recently used classes go first when a miss frees cached blocks, ReleaseCachedFor); how many of the class's blocks are
    // out (taken and not given back: a class nobody holds goes when a model is released, ReleaseUnheld); and when the class
    // was last taken or given back (Environment.TickCount64: a class untouched for the idle time goes, TrimIdle).
    private sealed class PoolBucket
    {
        public readonly Stack<float[]> Blocks = new();
        public long Used;
        public int Held;
        public long Touched;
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

    // A separate backend's pool goes: the arrays are the garbage collector's once nothing holds them; its timer stops.
    protected override void Dispose(bool disposing)
    {
        lock (_pool)
        {
            _timer?.Dispose();
            _timer = null;
            _timerDue = long.MaxValue;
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

    /// <summary>For the log: each tie still re-timed in the real pass, by its site, and where it stands (CpuRetimes.OpenSites).</summary>
    public override IReadOnlyList<string> OpenChoices => CpuRetimes.OpenSites;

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
        long now = Environment.TickCount64;
        lock (_pool)
        {
            var bucket = _pool[cls] ??= new PoolBucket();
            bucket.Touched = now;
            if (bucket.Blocks.Count > 0)
            {
                data = bucket.Blocks.Pop();
                bucket.Used = ++_poolClock;
                bucket.Held++;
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
            lock (_pool)
            {
                (_pool[cls] ??= new PoolBucket()).Held++;
            }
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

        // The storage holds no memory once given back: a released tensor still reachable (a disposed model a caller keeps)
        // keeps no array alive once the pool frees it.
        var cpu = (CpuStorage)storage;
        var data = cpu.Data;
        cpu.Data = null!;
        cpu.Lanes = null;
        if (data is null)
        {
            return;
        }

        long now = Environment.TickCount64;
        lock (_pool)
        {
            if (IsDisposed)
            {
                return;                                                    // a tensor that outlived its backend: nothing to keep
            }

            if (_pool[SizeClasses.Of(data.Length)] is { Held: > 0 } holder)
            {
                holder.Held--;                                             // (the class it was taken from)
                holder.Touched = now;
            }

            int cls = SizeClasses.Below(data.Length);                     // (the class's length, or a longer one)
            var bucket = _pool[cls] ??= new PoolBucket();
            bucket.Blocks.Push(data);
            bucket.Used = ++_poolClock;
            bucket.Touched = now;
            _memory.Returned((long)data.Length * sizeof(float));
            if (IdleMilliseconds is > 0 and var idle && now + idle < _timerDue)
            {
                Arm(now + idle, now);                                      // the idle trim looks at it then
            }
        }

        // The kernels' scratch grew since (WorkerPool.Grown): the CPU's own backend's idle trim looks at it, armed by its own
        // give-backs as above and here by a separate backend's.
        if (WorkerPool.Grown)
        {
            WorkerPool.Grown = false;
            if (_name is not null)
            {
                Instance.ArmScratchTrim();
            }
        }
    }

    // ------------------------------------------------------------------ trims: a released model, the idle time, the give-back

    // The milliseconds a class's cached blocks stay untouched before the idle trim frees them (ComputeResources.CpuPoolIdle:
    // 30 seconds by default); 0: no idle trim.
    internal static long IdleMilliseconds => ComputeResources.CpuPoolIdle is not { } set ? DefaultIdleMilliseconds
        : set > TimeSpan.Zero ? (long)Math.Min(set.TotalMilliseconds, MostWaitMilliseconds) : 0;

    // The idle time where none is set: long against a running model's steps and a person's pause between requests (a
    // size it cycles is taken and given back each step), short against a model released and never loaded again.
    private const long DefaultIdleMilliseconds = 30_000;

    // The longest wait the pool's timer takes at once (a timer's limit is just under 2^32 ms).
    private const long MostWaitMilliseconds = uint.MaxValue - 1L;

    // How long after a trim the runtime's heap is compacted (CompactHeap): a command that releases its model and ends is gone
    // by then, and a release followed at once by another gives its blocks back once.
    private const long SettleMilliseconds = 1_000;

    // The pool's timer: one shot, armed only while something is due (a cached class turning idle, freed bytes to give
    // back); `_timerDue` when it fires (Environment.TickCount64), long.MaxValue while it is not armed.
    private Timer? _timer;
    private long _timerDue = long.MaxValue;

    // Bytes the trims freed since the runtime's heap was last compacted (CompactHeap), and when the compaction is due.
    private long _unreturned;
    private long _giveBackDue = long.MaxValue;

    // What the trims did in this process: bytes freed by each (a released model's, the idle time's, an explicit release),
    // and the compactions run (CompactHeap).
    private long _trimmedOnRelease, _trimmedIdle, _trimmedReleased, _givenBack;

    /// <summary>The bytes the pool freed for a released model (<see cref="ReleaseUnheld"/>), on its idle time (<see cref="TrimIdle"/>) and on an explicit release (<see cref="ReleaseCachedMemory"/>), and the compactions that gave them back (<see cref="CompactHeap"/>).</summary>
    internal (long OnRelease, long Idle, long Released, long GivenBack) Trims
    {
        get
        {
            lock (_pool)
            {
                return (_trimmedOnRelease, _trimmedIdle, _trimmedReleased, _givenBack);
            }
        }
    }

    // Arms the timer for `due` (it fires once then); under the pool's lock.
    private void Arm(long due, long now)
    {
        _timerDue = due;
        _timer ??= new Timer(static state => ((CpuBackend)state!).Tick(), this, Timeout.Infinite, Timeout.Infinite);
        _timer.Change(Math.Clamp(due - now, 0, MostWaitMilliseconds), Timeout.Infinite);
    }

    // The timer fired: the classes untouched for the idle time freed (TrimIdle), the heap compacted where it is due
    // (CompactHeap), and the timer armed again for what is due next.
    private void Tick()
    {
        bool giveBack;
        lock (_pool)
        {
            _timerDue = long.MaxValue;
            if (IsDisposed)
            {
                return;
            }

            long now = Environment.TickCount64;
            long next = TrimIdleLocked(now, IdleMilliseconds);
            giveBack = _giveBackDue <= now;
            if (giveBack)
            {
                _giveBackDue = long.MaxValue;
                _unreturned = 0;
            }

            next = Math.Min(next, _giveBackDue);
            if (next != long.MaxValue)
            {
                Arm(next, now);
            }
        }

        if (giveBack)
        {
            CompactHeap();
        }
    }

    /// <summary>
    /// Frees the cached blocks of every class untouched (none of its blocks taken or given back) for <paramref name="idle"/>
    /// milliseconds by <paramref name="now"/> (<see cref="Environment.TickCount64"/>): a released model's sizes, and sizes
    /// never taken again; a running model's, taken and given back every step, stay. Returns the bytes freed (tests: the
    /// timer runs it on its own, <see cref="ComputeResources.CpuPoolIdle"/>).
    /// </summary>
    internal long TrimIdle(long now, long idle)
    {
        lock (_pool)
        {
            long before = _trimmedIdle;
            TrimIdleLocked(now, idle);
            return _trimmedIdle - before;
        }
    }

    // TrimIdle under the pool's lock: returns when the next cached class turns idle (long.MaxValue: none cached, or no idle time).
    private long TrimIdleLocked(long now, long idle)
    {
        if (idle <= 0)
        {
            return long.MaxValue;
        }

        long freed = 0, next = long.MaxValue;
        foreach (var bucket in _pool)
        {
            if (bucket is not { Blocks.Count: > 0 })
            {
                continue;
            }

            if (now - bucket.Touched >= idle)
            {
                freed += Drop(bucket);
            }
            else
            {
                next = Math.Min(next, bucket.Touched + idle);
            }
        }

        _trimmedIdle += freed;
        if (_name is null)
        {
            // The kernels' scratch (every CpuWorker's buffers: the crew's, the pool's) idle as long goes too, toward the same
            // give-back, so an idle process holds none.
            long scratch = TrimWorkers(now, idle, out long scratchNext);
            _trimmedScratch += scratch;
            freed += scratch;
            next = Math.Min(next, scratchNext);
        }

        Trimmed(freed, now);
        return next;
    }

    // Bytes of the kernels' scratch the trims freed (TrimWorkers: on the idle time, on an explicit release).
    private long _trimmedScratch;

    /// <summary>The bytes of the CPU kernels' scratch buffers the device's own backend freed on their idle time and on an explicit release (<see cref="TrimWorkers"/>).</summary>
    internal long ScratchTrimmed
    {
        get
        {
            lock (_pool)
            {
                return _trimmedScratch;
            }
        }
    }

    // A worker's buffer grew (WorkerPool.Grown, seen by a separate backend's give-back): the CPU's own backend's idle trim
    // looks at the workers an idle time from now, its timer armed for it unless something earlier is due.
    internal void ArmScratchTrim()
    {
        long idle = IdleMilliseconds;
        if (idle <= 0)
        {
            return;
        }

        long now = Environment.TickCount64;
        lock (_pool)
        {
            if (!IsDisposed && now + idle < _timerDue)
            {
                Arm(now + idle, now);
            }
        }
    }

    /// <summary>
    /// Frees the cached blocks of every class nobody holds a block of now (a released model's weights and activations,
    /// sizes no live tensor has), the classes still held keeping theirs (a running model's sizes hit as before), and gives
    /// them back to the system where they are many (<see cref="CompactHeap"/>, a second after). Returns the bytes freed.
    /// </summary>
    internal override long ReleaseUnheld()
    {
        lock (_pool)
        {
            long freed = 0;
            foreach (var bucket in _pool)
            {
                if (bucket is { Held: 0, Blocks.Count: > 0 })
                {
                    freed += Drop(bucket);
                }
            }

            _trimmedOnRelease += freed;
            Trimmed(freed, Environment.TickCount64);
            return freed;
        }
    }

    // Frees a class's cached blocks (the runtime's once nothing else holds them); under the pool's lock.
    private long Drop(PoolBucket bucket)
    {
        long freed = 0;
        while (bucket.Blocks.Count > 0)
        {
            long each = (long)bucket.Blocks.Pop().Length * sizeof(float);
            _memory.Freed(each);
            freed += each;
        }

        return freed;
    }

    // Counts bytes a trim freed toward the next compaction, due a second after the trim that makes them enough (GivesBack);
    // under the pool's lock.
    private void Trimmed(long freed, long now)
    {
        if (freed <= 0)
        {
            return;
        }

        _unreturned += freed;
        if (_giveBackDue == long.MaxValue && GivesBack(_unreturned, ComputeResources.CpuPoolGiveBack, Memory.Total))
        {
            _giveBackDue = now + SettleMilliseconds;
            if (_giveBackDue < _timerDue)
            {
                Arm(_giveBackDue, now);
            }
        }
    }

    /// <summary>
    /// Whether <paramref name="freed"/> bytes the trims freed are enough for the runtime's heap to be compacted
    /// (<paramref name="setting"/>: <see cref="ComputeResources.CpuPoolGiveBack"/>, null for a sixty-fourth of the CPU's
    /// memory, <paramref name="total"/>; negative: never).
    /// </summary>
    internal static bool GivesBack(long freed, long? setting, long total) =>
        freed > 0 && (setting ?? Math.Max(1, total / 64)) is var least && least >= 0 && freed >= least;

    // The arrays the pool freed are the runtime's: its heap compacted at once, so the memory goes back to the system rather
    // than staying with the runtime for later arrays (a full collection that leaves the freed regions mapped gives none back).
    private void CompactHeap()
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        Interlocked.Increment(ref _givenBack);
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
            long freed = 0;
            foreach (var bucket in _pool)
            {
                if (bucket is { Blocks.Count: > 0 })
                {
                    freed += Drop(bucket);
                }
            }

            _trimmedReleased += freed;
            if (_name is null)
            {
                long scratch = TrimWorkers(Environment.TickCount64, 0, out _);   // every idle worker's buffers (none in a call)
                _trimmedScratch += scratch;
                freed += scratch;
            }

            Trimmed(freed, Environment.TickCount64);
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
            using var lease = LeaseWorker();
            double* values = lease.Worker.Doubles(6, piece);
            for (long i = 0; i < n; i += piece)
            {
                int count = (int)Math.Min(piece, n - i);
                ReadDoubles(lease.Worker, x, wx, i, count, values);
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
