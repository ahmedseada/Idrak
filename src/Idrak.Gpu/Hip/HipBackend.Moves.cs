// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// IMemoryOffload on HIP, as CUDA's (CudaBackend.Offload.cs), over the pinned blocks of HipBackend.Offload.cs:
// - Moving: a storage moves by an asynchronous copy on the work stream and a swap of its address; the old block goes back
//   to its pool, where stream order keeps it from being reused before the copy has read it. Nothing moves while a graph
//   lives or records (a graph holds raw addresses), nor a device-only storage (the completion counters, the grid
//   barrier). A move waits until no other thread is inside an operation: IOffloadingBackend turns the move guard on, so
//   every address read sits inside an operation or a move (CheckAddressReads proves it in tests).
// - Cold first: the bytes of allocations that found the device at its limit or full and went to system memory are
//   counted; at the next step boundary (Rebalance, called by Optimizer.ZeroGrad) that many bytes of cold storages
//   (optimizer state, then frozen weights, largest first) move out instead, so the next step's own data fits the device.
// - Before inference (KeepFree): cold storages move out until the device has its return headroom free.
// - Returning: when the device has room again beyond the return headroom (ComputeResources.OffloadReturnHeadroom; the
//   cache not counted, so a step's own activations are never pushed out), offloaded storages come back, hottest first.
// - Staging and prefetching: HipBackend.Staging.cs (a staged storage counts as offloaded; it never moves while staged).
internal sealed unsafe partial class HipBackend : IOffloadingBackend, IMemoryOffload
{
    IMemoryOffload IOffloadingBackend.MemoryOffload => this;

    // Under the pool lock: storages colder than Hot in device memory (candidates to move out), storages away in system
    // memory, the bytes of hot allocations that went to system memory since the last Rebalance, and the largest such spill
    // since the last explicit return.
    private readonly HipStorageSet _cold = new(HipStorageSet.Cold);
    private readonly HipStorageSet _away = new(HipStorageSet.Away);
    private int _awayCount;
    private long _spilled;
    private long _peakSpill;

    /// <summary>Storages moved to system memory and back to the HIP device (tests and diagnostics).</summary>
    internal long MovedToHost, MovedToDevice;

    /// <summary>Memory kept free when offloaded storages come back (ComputeResources.OffloadReturnHeadroom, else an eighth of the device, at least the floor: DeviceMemoryFloors, as on CUDA).</summary>
    internal long ReturnHeadroom => DeviceMemoryFloors.Headroom(ComputeResources.OffloadReturnHeadroom, ComputeResources.OffloadReturnHeadroomFloor,
        Interlocked.Read(ref _largestTransient), _device.Limits.TotalMemory);

    // A step's boundary (Rebalance, KeepFree): the most it needed above what it left, kept where it is the most yet.
    private void NoteStepTransient()
    {
        long transient = _memory.TakeTransient();
        long kept = Interlocked.Read(ref _largestTransient);
        while (transient > kept && Interlocked.CompareExchange(ref _largestTransient, transient, kept) is var seen && seen != kept)
        {
            kept = seen;
        }
    }

    public int OffloadedCount => Volatile.Read(ref _awayCount);

    // Whether storages may move now: no graph lives (each holds raw addresses) and none records. The graphs are counted
    // outside the pool lock: a graph is made only inside an operation, which a move waits out.
    private bool Movable()
    {
        if (LiveGraphs > 0)
        {
            return false;
        }

        lock (_pool)
        {
            return MovableLocked;
        }
    }

    // No graph records now. Under the pool lock.
    private bool MovableLocked => _captureFree is null && Volatile.Read(ref _recordingThread) == 0;

    private void AddAwayLocked(HipStorage s)
    {
        _away.Add(s);
        _awayCount = _away.Members;
    }

    private void RemoveAwayLocked(HipStorage s)
    {
        _away.Remove(s);
        _awayCount = _away.Members;
    }

    // A move of live storages (Backend.BeginMove): Began false when it may not run now. Disposing it ends the move.
    private Moving Move(bool wait, bool lookupTablesOnly = false) => new(this, BeginMove(wait, lookupTablesOnly));

    private readonly struct Moving(HipBackend backend, bool began) : IDisposable
    {
        public readonly bool Began = began;

        public void Dispose()
        {
            if (Began)
            {
                backend.EndMove();
            }
        }
    }

    private HipStorage? Mine(Storage storage) => storage is HipStorage s && ReferenceEquals(s.Backend, this) ? s : null;

    public bool IsOffloaded(Storage storage)
    {
        if (Mine(storage) is not { } s || OffloadedCount == 0)
        {
            return false;
        }

        lock (_pool)
        {
            return s.Pointer != 0 && (s.Host is not null || s.Home is not null);
        }
    }

    public void SetPriority(Storage storage, OffloadPriority priority)
    {
        if (Mine(storage) is not { } s)
        {
            return;
        }

        lock (_pool)
        {
            s.OffloadPriority = priority;
            if (!s.Alive || s.Evicted || s.Pointer == 0 || s.DeviceOnly)
            {
                return;
            }

            if (s.Host is not null || s.Home is not null)
            {
                // Cold data that went to system memory when allocated is where it belongs: nothing to make room for.
                if (priority > OffloadPriority.Hot && _away.Holds(s))
                {
                    _spilled = Math.Max(0, _spilled - BlockBytes(s.Length));
                }
            }
            else if (priority > OffloadPriority.Hot)
            {
                _cold.Add(s);
            }
            else
            {
                _cold.Remove(s);
            }
        }
    }

    public bool MoveToHost(Storage storage, bool keep)
    {
        if (Mine(storage) is not { } s)
        {
            return false;
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began || !Movable())
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && (s.Host is not null || s.Home is not null))
            {
                s.KeepOnHost |= keep;
                return true;
            }
        }

        if (!MoveOut(s))
        {
            return false;
        }

        s.KeepOnHost = keep;
        return true;
    }

    public bool MoveToDevice(Storage storage)
    {
        if (Mine(storage) is not { } s)
        {
            return false;
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began || !Movable())
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && s.Host is null && s.Home is null)
            {
                return true;
            }
        }

        DropPrefetches(all: true);
        return MoveIn(s, keepFree: 0, useCache: true, released: null);
    }

    public int Rebalance(bool makeRoom = true)
    {
        NoteStepTransient();                                               // the return headroom's floor (DeviceMemoryFloors)
        lock (_pool)
        {
            if (_spilled == 0 && _awayCount == 0 && _prefetched.Members == 0 && _stalePrefetches.Count == 0)
            {
                return 0;                                                  // the usual case: nothing offloaded
            }
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began || !Movable())
        {
            return 0;
        }

        MakeCurrent();
        using var use = UseStream();
        DropPrefetches(all: true);
        long spilled;
        lock (_pool)
        {
            (spilled, _spilled) = (_spilled, 0);
            _peakSpill = makeRoom ? Math.Max(_peakSpill, spilled) : 0;
        }

        int moved = 0;
        if (makeRoom && spilled > 0 && ComputeResources.OffloadColdFirst)
        {
            // The last step put `spilled` bytes of its own data in system memory: move that much cold data out instead.
            HipStorage[] cold;
            lock (_pool)
            {
                cold = [.. _cold.OrderByDescending(c => c.OffloadPriority).ThenByDescending(c => c.Length)];
            }

            long freed = 0;
            foreach (var c in cold)
            {
                if (freed >= spilled)
                {
                    break;
                }

                if (MoveOut(c))
                {
                    freed += BlockBytes(c.Length);
                    moved++;
                }
            }

            if (moved > 0)
            {
                return moved;                                              // nothing comes back in the round that made room
            }
        }

        if (!ComputeResources.ReturnOffloadedTensors || OffloadedCount == 0)
        {
            return moved;
        }

        HipStorage[] away;
        long peak;
        lock (_pool)
        {
            away = [.. _away.Where(a => !a.KeepOnHost && a.Home is null).OrderBy(a => a.OffloadPriority).ThenByDescending(a => a.Length)];
            peak = _peakSpill;
        }

        // New device memory only (the cache holds the step's own activations), keeping the headroom free; cold data also
        // leaves room for the largest spill seen, so it does not come back only to be pushed out by the next step.
        var released = new List<HipHostBlock>();
        foreach (var a in away)
        {
            long keepFree = ReturnHeadroom + (a.OffloadPriority > OffloadPriority.Hot ? peak : 0);
            if (MoveIn(a, keepFree, useCache: false, released))
            {
                moved++;
            }
        }

        if (released.Count > 0)
        {
            // Pinned memory is locked system memory: give back the blocks that came home once their copies have run.
            WaitStream();
            lock (_pool)
            {
                foreach (var block in released)
                {
                    _hostBlocks.Remove(block);
                    Check(hipHostFree((void*)block.Host), nameof(hipHostFree));
                }
            }
        }

        return moved;
    }

    public int KeepFree()
    {
        NoteStepTransient();
        if (OffloadedCount == 0)
        {
            return 0;                                                      // the model fits: nothing to make room for
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began || !Movable())
        {
            return 0;
        }

        MakeCurrent();
        using var use = UseStream();
        long need = ReturnHeadroom - DeviceRoom();
        if (need <= 0)
        {
            return 0;
        }

        HipStorage[] cold;
        lock (_pool)
        {
            cold = [.. _cold.OrderByDescending(c => c.OffloadPriority).ThenByDescending(c => c.Length)];
        }

        DropPrefetches(all: true);
        int moved = 0;
        long freed = 0;
        foreach (var c in cold)
        {
            if (freed >= need)
            {
                break;
            }

            if (MoveOut(c))
            {
                freed += BlockBytes(c.Length);
                moved++;
            }
        }

        return moved;
    }

    // What a pass can still allocate on the HIP device: the runtime's free memory and the cache (released when an
    // allocation needs it) past the reserve, within the memory limit.
    private long DeviceRoom()
    {
        var usage = _memory.Usage;
        nuint free, total;
        long room = hipMemGetInfo(&free, &total) == Success ? (long)free + usage.Cached - MemoryReserve : long.MaxValue;
        return usage.Limit is { } max ? Math.Min(room, max - usage.InUse) : room;
    }

    // Moves a device storage to system memory (inside a move, the stream held); false when it cannot move now.
    private bool MoveOut(HipStorage s)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Pointer == 0 || s.Host is not null || s.Home is not null || s.DeviceOnly || !MovableLocked)
            {
                return false;
            }
        }

        var host = TakeHostBlock(s.Length);
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Pointer == 0 || s.Host is not null || s.Home is not null || s.DeviceOnly || !MovableLocked)
            {
                PushHostBlockLocked(host);
                return false;
            }

            Check(hipMemcpyAsync((void*)host.Host, (void*)s.Pointer, (nuint)BlockBytes(s.Length), MemcpyDeviceToHost, _stream), nameof(hipMemcpyAsync));
            PoolDeviceBlockLocked(s.Block!);                               // reused only after the copy, in stream order
            _memory.Returned(BlockBytes(s.Capacity));
            (s.Pointer, s.Capacity, s.Block, s.Host) = (host.Pointer, host.Capacity, null, host);
            _memory.Offloaded(BlockBytes(host.Capacity));
            _cold.Remove(s);
            AddAwayLocked(s);
            MovedToHost++;
            return true;
        }
    }

    // Moves an offloaded storage into device memory if it fits with keepFree bytes to spare; its pinned block goes to the
    // host pool, or into `released` when given (the caller frees those).
    private bool MoveIn(HipStorage s, long keepFree, bool useCache, List<HipHostBlock>? released)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Host is null || s.Home is not null || !MovableLocked)
            {
                return false;
            }
        }

        if (TryDeviceBlock(s.Length, keepFree, useCache) is not { } block)
        {
            return false;
        }

        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Host is not { } old || s.Home is not null || !MovableLocked)
            {
                PoolDeviceBlockLocked(block);
                _memory.Returned(BlockBytes(block.Capacity));
                return false;
            }

            Check(hipMemcpyAsync((void*)block.Pointer, (void*)old.Host, (nuint)BlockBytes(s.Length), MemcpyHostToDevice, _stream), nameof(hipMemcpyAsync));
            (s.Pointer, s.Capacity, s.Block, s.Host) = (block.Pointer, block.Capacity, block, null);
            s.KeepOnHost = false;
            _memory.Offloaded(-BlockBytes(old.Capacity));
            if (released is null)
            {
                PushHostBlockLocked(old);                                  // reused only after the copy, in stream order
            }
            else
            {
                released.Add(old);
            }

            RemoveAwayLocked(s);
            if (s.OffloadPriority > OffloadPriority.Hot)
            {
                _cold.Add(s);
            }

            MovedToDevice++;
            return true;
        }
    }

    // A device block for `length` floats: from the cache (when allowed), else new memory if the HIP device keeps the
    // reserve plus keepFree free and the memory limit allows it; null when there is no room. Never system memory.
    private HipDeviceBlock? TryDeviceBlock(int length, long keepFree, bool useCache)
    {
        int made = ClassCapacity(length);                                  // a new block's floats: its length's class's (SizeClasses)
        long bytes = BlockBytes(made);
        var usage = _memory.Usage;
        if (usage.Limit is { } max && usage.InUse + bytes + keepFree > max)
        {
            return null;
        }

        if (useCache)
        {
            lock (_pool)
            {
                if (TakeCached(length) is { } cached)
                {
                    _memory.Reused(BlockBytes(cached.Capacity));
                    return cached;
                }
            }
        }

        nuint free, total;
        if (hipMemGetInfo(&free, &total) != Success || (long)free - bytes < MemoryReserve + keepFree)
        {
            return null;
        }

        ulong pointer = 0;
        if (hipMalloc(&pointer, (nuint)bytes) != Success || pointer == 0)
        {
            return null;
        }

        _memory.Allocated(bytes);
        var block = new HipDeviceBlock(pointer, made);
        lock (_pool)
        {
            _deviceBlocks.Add(block);                                      // freed by the dispose if still held then
        }

        return block;
    }

    // Offload bookkeeping when a storage is released for good (from Return, under the pool lock; possibly on the finalizer
    // thread, so no runtime calls): a staged storage points at its pinned block again first (HipBackend.Staging.cs).
    private void ForgetLocked(HipStorage s)
    {
        ForgetStagingLocked(s);
        _cold.Remove(s);
        if (_lookupTableCount > 0)
        {
            RemoveTableLocked(s);
        }

        if (_awayCount > 0 && _away.Holds(s))
        {
            RemoveAwayLocked(s);
        }
    }
}
