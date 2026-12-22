// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// Offloading on HIP, as CUDA's (ComputeResources.OffloadToHostMemory, IDRAK_OFFLOAD; a separate backend's own choice):
// an allocation that finds the HIP device at its limit or full goes to pinned system memory mapped into the device's
// address space (hipHostMalloc's mapped memory, its device address from hipHostGetDevicePointer; coherent or
// non-coherent, as measured: HipBackend.HostMemory.cs), which every kernel reads and writes in place over the bus, slower,
// instead of failing. The blocks come in the size classes of SizeClasses, kept
// by class when freed (an array of stacks: a step's allocations reuse them), and are given back to the runtime by
// ReleaseCachedMemory and the dispose. Storages the kernels reach with device-scope atomics (the completion counters, the
// recurrent sequences' grid barrier) are device-only: never in system memory, where atomics would cross the bus, and a
// full device names them when it fails. Moving storages between the two (IMemoryOffload) is HipBackend.Moves.cs: an
// allocation that went to system memory here joins the storages away and counts as spilled for the next Rebalance.
internal sealed unsafe partial class HipBackend
{
    /// <summary>hipHostMalloc's flag of memory mapped into the device's address space.</summary>
    private const uint HostMallocMapped = 2;

    // Pinned system blocks not in use, by kind and size class (HostPoolIndex: the coherent kind's classes, then the
    // non-coherent kind's), under the pool lock: a block is reused only for the kind new blocks take.
    private readonly Stack<HipHostBlock>?[] _hostPool = new Stack<HipHostBlock>?[2 * SizeClasses.Count];

    private static int HostPoolIndex(int cls, bool coherent) => coherent ? cls : SizeClasses.Count + cls;

    // Every pinned system block this backend took (in use or pooled): what a dispose frees. Under the pool lock.
    private readonly HipHostBlocks _hostBlocks = new();

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "offload" keeps the hard cap: an allocation past the limit fails as before, never pinned
    /// system memory, whatever ComputeResources.OffloadToHostMemory says (tests set it).
    /// </summary>
    internal static bool OffloadHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "offload");

    // Whether allocations past the limit go to pinned system memory: this backend's own choice, else the process's; the
    // runtime can (mapped pinned memory and its device address); and IDRAK_HIP_HIDE leaves it.
    private bool HostOffload => (_offload ?? ComputeResources.OffloadToHostMemory) && !OffloadHidden
        && hipHostMalloc != null && hipHostFree != null && hipHostGetDevicePointer != null;

    private readonly bool? _offload;

    /// <summary>Whether <paramref name="storage"/> lives in pinned system memory (tests and diagnostics).</summary>
    internal static bool OnHost(Storage storage) => storage is HipStorage { Host: not null };

    /// <summary>
    /// A storage in device memory only (one the kernels reach with device-scope atomics: <paramref name="what"/> names it),
    /// never system memory, whatever ComputeResources.OffloadToHostMemory says; a full device fails naming it.
    /// </summary>
    internal Storage AllocateDeviceOnly(int length, bool zeroed, string what)
    {
        try
        {
            var storage = (HipStorage)AllocatePlacing(length, zeroed, deviceOnly: true);
            storage.DeviceOnly = true;                                     // never moved either (HipBackend.Moves.cs)
            return storage;
        }
        catch (ResourceLimitExceededException e)
        {
            throw new ResourceLimitExceededException($"{what} need device memory (the kernels' atomics on them never go to system memory): {e.Message}");
        }
    }

    // A storage in pinned system memory for `length` floats (a block of its size class: pooled, else new), counted as
    // offloaded.
    private HipStorage AllocateHost(int length, bool zeroed)
    {
        var block = TakeHostBlock(length);
        _memory.Offloaded(BlockBytes(block.Capacity));
        if (zeroed && length > 0)
        {
            Check(hipMemsetD32Async(block.Pointer, 0, (nuint)length, _stream), nameof(hipMemsetD32Async));
        }

        var storage = new HipStorage(this, block.Pointer, length, block.Capacity) { Host = block };
        lock (_pool)
        {
            AddAwayLocked(storage);
            _spilled += BlockBytes(length);                                // made room for at the next Rebalance (cold first)
        }

        return storage;
    }

    // A pinned system block for `length` floats, of the length's size class and the kind new blocks take (from the pool,
    // else new).
    private HipHostBlock TakeHostBlock(int length)
    {
        int cls = SizeClasses.Of(length);
        int capacity = (int)Math.Min(SizeClasses.Size(cls), int.MaxValue);
        long bytes = BlockBytes(capacity);
        uint flags = HostBlockFlags(bytes, out bool coherent);             // the kind, measured at the first block (HipBackend.HostMemory.cs)
        lock (_pool)
        {
            if (_hostPool[HostPoolIndex(cls, coherent)] is { Count: > 0 } bucket)
            {
                IdleTrim.Taken(SizeClasses.Count + HostPoolIndex(cls, coherent));   // the pinned classes after the device's (HipBackend.PoolIdle.cs)
                var pooled = bucket.Pop();
                _memory.HostCachedBlocks(-BlockBytes(pooled.Capacity));   // no longer kept for reuse: its taker counts it
                return pooled;
            }
        }

        nuint before = 0, after = 0, total = 0;
        bool probe = Volatile.Read(ref _pinnedInFree) == 0 && bytes >= PinProbeBytes && hipMemGetInfo(&before, &total) == Success;
        void* host;
        Check(hipHostMalloc(&host, (nuint)bytes, flags), nameof(hipHostMalloc));
        if (probe && hipMemGetInfo(&after, &total) == Success)
        {
            // The runtime's free figure dropped by about the block (within a factor of two either way, so another thread's
            // allocation meanwhile does not count): pinned memory comes out of what the device reports free.
            long drop = (long)before - (long)after;
            Interlocked.CompareExchange(ref _pinnedInFree, drop >= bytes / 2 && drop <= 2 * bytes ? 1 : 2, 0);
        }

        void* device;
        int result = hipHostGetDevicePointer(&device, host, 0);
        if (result != Success)
        {
            hipHostFree(host);
            Check(result, nameof(hipHostGetDevicePointer));
        }

        var block = new HipHostBlock((IntPtr)host, (ulong)device, capacity, coherent);
        lock (_pool)
        {
            _hostBlocks.Add(block);                                        // freed by the dispose if still held then
        }

        return block;
    }

    // Whether pinning system memory lowers the free memory the HIP device reports (one that shares its memory with the host):
    // measured once, at the first pinned block of PinProbeBytes or more, by the runtime's free figure before and after it;
    // 0 not yet, 1 it does, 2 it does not. Never assumed from the device's kind.
    private int _pinnedInFree;
    private const long PinProbeBytes = 16L << 20;

    bool? IMemoryReport.ReportPinnedMemoryInFree() => Volatile.Read(ref _pinnedInFree) switch { 1 => true, 2 => false, _ => null };

    // A pinned block back to its class's pool, counted as pinned memory kept for reuse (MemoryUsage.HostCached). Under the
    // pool lock.
    private void PushHostBlockLocked(HipHostBlock block)
    {
        int index = HostPoolIndex(SizeClasses.Below(block.Capacity), block.Coherent);
        (_hostPool[index] ??= new Stack<HipHostBlock>()).Push(block);
        IdleTrim.Returned(SizeClasses.Count + index);
        _memory.HostCachedBlocks(BlockBytes(block.Capacity));
    }

    // The pooled pinned blocks given back to the runtime (the work using them finished: the caller waited). Under the pool lock.
    private void FreeHostPoolLocked()
    {
        foreach (var bucket in _hostPool)
        {
            while (bucket is { Count: > 0 })
            {
                var block = bucket.Pop();
                _hostBlocks.Remove(block);
                _memory.HostCachedBlocks(-BlockBytes(block.Capacity));
                Check(hipHostFree((void*)block.Host), nameof(hipHostFree));
            }
        }
    }

    // Every pinned block given back (the dispose): every block freed, the first failure's result returned (Success: none).
    // Under the pool lock.
    private int FreeHostBlocksLocked()
    {
        int first = Success;
        foreach (var block in _hostBlocks.All)
        {
            int result = hipHostFree((void*)block.Host);
            first = first == Success ? result : first;
        }

        foreach (var bucket in _hostPool)
        {
            foreach (var block in bucket ?? [])
            {
                _memory.HostCachedBlocks(-BlockBytes(block.Capacity));
            }
        }

        _hostBlocks.Clear();
        Array.Clear(_hostPool);
        return first;
    }
}

/// <summary>A pinned system block mapped into the HIP device's address space: its host address, its device address, the floats it holds.</summary>
internal sealed class HipHostBlock(IntPtr host, ulong pointer, int capacity, bool coherent = true)
{
    public readonly IntPtr Host = host;
    public readonly ulong Pointer = pointer;
    public readonly int Capacity = capacity;

    /// <summary>Whether the block is coherent (fine-grained) rather than non-coherent (coarse-grained): HipBackend.HostMemory.cs.</summary>
    public readonly bool Coherent = coherent;

    /// <summary>Its place in <see cref="HipHostBlocks"/> (−1: none).</summary>
    public int HeldPlace = -1;
}

/// <summary>The pinned blocks a HIP backend holds: added and removed in constant time (each knows its place), walked by the dispose.</summary>
internal sealed class HipHostBlocks
{
    private readonly List<HipHostBlock> _blocks = [];

    /// <summary>The blocks held.</summary>
    public IReadOnlyList<HipHostBlock> All => _blocks;

    public void Add(HipHostBlock block)
    {
        block.HeldPlace = _blocks.Count;
        _blocks.Add(block);
    }

    public void Remove(HipHostBlock block)
    {
        int at = block.HeldPlace;
        if (at < 0 || at >= _blocks.Count || !ReferenceEquals(_blocks[at], block))
        {
            return;
        }

        var last = _blocks[^1];
        _blocks[at] = last;
        last.HeldPlace = at;
        _blocks.RemoveAt(_blocks.Count - 1);
        block.HeldPlace = -1;
    }

    public void Clear()
    {
        foreach (var block in _blocks)
        {
            block.HeldPlace = -1;
        }

        _blocks.Clear();
    }
}
