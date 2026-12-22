// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Offloading (ComputeResources.OffloadToHostMemory): CUDA's implementation of IMemoryOffload. An offloaded storage lives
// in pinned system memory mapped into the CUDA device's address space, so every kernel can still read and write it (over PCIe).
//
// - Moving: a storage moves by an asynchronous copy on the work stream and a swap of its address; the old block goes back
//   to its pool, where stream order keeps it from being reused before the copy has read it. Moving is refused while a
//   recorded graph exists (graphs hold raw addresses) or one is being recorded.
// - Cold first: allocations that found the CUDA device full and went to system memory are counted; at the next step boundary
//   (Rebalance, called by Optimizer.ZeroGrad) that many bytes of cold storages (optimizer state, then frozen weights,
//   largest first) move out instead, so the next step's activations fit on the CUDA device. Moving happens at step boundaries;
//   with other threads computing on the device, a move waits until none is inside an operation (the move guard of a device that offloads:
//   every operation reads its addresses and queues its work inside one), and an allocation's placement of lookup tables
//   runs only while none is.
// - Staging: before a layer computes, its offloaded weights get a CUDA device copy (Pointer on the copy, Home on the system
//   block) until the stage token is disposed; the next layer's copies start on a separate copy stream while this one
//   computes (Prefetch). Copy blocks come from the caching pool, and layers of one model share shapes, so after the
//   first pass staging allocates nothing.
// - Returning: when the CUDA device has room again (beyond the return headroom (ComputeResources.OffloadReturnHeadroom), not counting the cache, so a
//   step's own activations are never pushed out), offloaded storages come back, hottest first.
internal sealed unsafe partial class CudaBackend : IOffloadingBackend, IMemoryOffload
{
    IMemoryOffload IOffloadingBackend.MemoryOffload => this;

    /// <summary>Recorded graphs not yet destroyed: they hold raw addresses, so nothing moves while any exists.</summary>
    private int _liveGraphs;

    /// <summary>Recorded graphs not yet destroyed (tests: no move runs while one exists).</summary>
    internal int LiveGraphs => Volatile.Read(ref _liveGraphs);

    // Under the pool lock: storages colder than Hot on the CUDA device (candidates to move out), storages in system memory (staged
    // or not), and the bytes of hot allocations that went to system memory since the last Rebalance.
    private readonly CudaStorageSet _cold = new(CudaStorageSet.Cold);
    private readonly CudaStorageSet _away = new(CudaStorageSet.Away);
    private int _awayCount;
    private long _spilled;
    private long _peakSpill;                                               // the largest spill since the last explicit return

    // Background copies to the CUDA device (Prefetch): the copy block and the batch whose event marks the copy done, and the copies
    // dropped (their storage released, or not staged in time) whose blocks go back to the pool once the copy finished.
    internal sealed class PrefetchBatch(IntPtr done)
    {
        public readonly IntPtr Done = done;
        public int Pending;
    }

    // The storages with a background copy under way, each holding its copy (CudaStorage.PrefetchCopy).
    private readonly CudaStorageSet _prefetched = new(CudaStorageSet.Prefetched);

    // Takes `s`'s background copy out of the prefetched ones (false where it has none). Under the pool lock.
    private bool TakePrefetched(CudaStorage s, out (CudaBlock Block, PrefetchBatch Batch) prefetched)
    {
        prefetched = s.PrefetchCopy;
        if (!_prefetched.Remove(s))
        {
            return false;
        }

        s.PrefetchCopy = default;
        return true;
    }
    private readonly List<(CudaBlock Block, PrefetchBatch Batch)> _stalePrefetches = [];
    private PrefetchBatch? _latestBatch;
    private IntPtr _copyStream;
    private readonly Stack<IntPtr> _offloadEvents = new();

    /// <summary>Storages moved to system memory / back to the CUDA device, layers staged, and storages prefetched (for tests and diagnostics).</summary>
    internal long MovedToHost, MovedToDevice, StagedStorages, PrefetchedStorages;

    public int OffloadedCount => Volatile.Read(ref _awayCount);

    // Under the pool lock.
    private bool Movable => Volatile.Read(ref _liveGraphs) == 0 && _captureFree is null;

    private static bool OnHostLocked(CudaStorage s) => s.HomeBlock is not null || s.Block is { OnHost: true };

    private void AddAwayLocked(CudaStorage s)
    {
        _away.Add(s);
        _awayCount = _away.Members;
    }

    private void RemoveAwayLocked(CudaStorage s)
    {
        _away.Remove(s);
        _awayCount = _away.Members;
    }

    // A move of live storages (Backend.BeginMove): Began false when it may not run now. Disposing it ends the move.
    private Moving Move(bool wait, bool lookupTablesOnly = false) => new(this, BeginMove(wait, lookupTablesOnly));

    private readonly struct Moving(CudaBackend backend, bool began) : IDisposable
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

    private CudaStorage? Mine(Storage storage) => storage is CudaStorage s && ReferenceEquals(s.Backend, this) ? s : null;

    public bool IsOffloaded(Storage storage)
    {
        if (Mine(storage) is not { } s || OffloadedCount == 0)
        {
            return false;
        }

        lock (_pool)
        {
            return s.Pointer != 0 && OnHostLocked(s);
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
            if (!s.Alive || s.Evicted || s.Pointer == 0)
            {
                return;
            }

            if (OnHostLocked(s))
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
        if (!move.Began)
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && OnHostLocked(s))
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
        if (!move.Began)
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && !OnHostLocked(s))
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
        if (!move.Began)
        {
            return 0;
        }

        MakeCurrent();
        using var use = UseStream();
        DropPrefetches(all: true);
        long spilled;
        lock (_pool)
        {
            if (!Movable)
            {
                return 0;
            }

            (spilled, _spilled) = (_spilled, 0);
            _peakSpill = makeRoom ? Math.Max(_peakSpill, spilled) : 0;
        }

        int moved = 0;
        if (makeRoom && spilled > 0 && ComputeResources.OffloadColdFirst)
        {
            // The last step put `spilled` bytes of its own data in system memory: move that much cold data out instead.
            CudaStorage[] cold;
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

        CudaStorage[] away;
        lock (_pool)
        {
            away = [.. _away.Where(a => !a.KeepOnHost && a.Home == 0).OrderBy(a => a.OffloadPriority).ThenByDescending(a => a.Length)];
        }

        // New device memory only (the cache holds the step's own activations), keeping the headroom free; cold data also
        // leaves room for the largest spill seen, so it does not come back only to be pushed out by the next step.
        var released = new List<CudaBlock>();
        long peak;
        lock (_pool)
        {
            peak = _peakSpill;
        }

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
            // Pinned memory is locked system RAM: give back the blocks that came home once their copies have run.
            Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));
            lock (_pool)
            {
                foreach (var block in released)
                {
                    Check(cuMemFreeHost(block.Host), nameof(cuMemFreeHost));
                    _hostBlocks.Remove(block);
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
        if (!move.Began)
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

        CudaStorage[] cold;
        lock (_pool)
        {
            if (!Movable)
            {
                return 0;
            }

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

    // What a pass can still allocate on the CUDA device: the driver's free memory and the cache (released when an allocation needs
    // it) past the reserve, within the memory limit.
    private long DeviceRoom()
    {
        var usage = _memory.Usage;
        long room = cuMemGetInfo(out nuint free, out _) == 0 ? (long)free + usage.Cached - MemoryReserve : long.MaxValue;
        return usage.Limit is { } max ? Math.Min(room, max - usage.InUse) : room;
    }

    public void Prefetch(IReadOnlyList<Storage> storages)
    {
        if (OffloadedCount == 0 || !ComputeResources.PrefetchOffloadedWeights || storages.Count == 0)
        {
            return;
        }

        // A move's scope: the system blocks it copies from stay theirs while another thread's move could give them up.
        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began)
        {
            return;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (_captureFree is not null)
            {
                return;
            }
        }

        DropPrefetches(all: false);
        PrefetchBatch? batch = null;
        foreach (var storage in storages)
        {
            if (Mine(storage) is not { } s)
            {
                continue;
            }

            IntPtr host;
            lock (_pool)
            {
                if (!s.Alive || s.Evicted || s.Home != 0 || _prefetched.Holds(s) || s.Block is not { OnHost: true } home)
                {
                    continue;
                }

                host = home.Host;
            }

            if (TryDeviceBlock(s.Length, 0, useCache: true) is not { } block)
            {
                break;                                                     // no room: the layer reads system memory directly
            }

            if (batch is null)
            {
                // The copy stream first waits for the work queued so far: pooled blocks may still be read by it.
                if (_copyStream == IntPtr.Zero)
                {
                    Check(cuStreamCreate(out _copyStream, StreamNonBlocking), nameof(cuStreamCreate));
                }

                IntPtr ready = TakeOffloadEvent();
                Check(cuEventRecord(ready, _stream), nameof(cuEventRecord));
                Check(cuStreamWaitEvent(_copyStream, ready, 0), nameof(cuStreamWaitEvent));
                _offloadEvents.Push(ready);                                // the wait above already took its state
                batch = new PrefetchBatch(TakeOffloadEvent());
            }

            Check(cuMemcpyHtoDAsync(block.Pointer, (void*)host, (nuint)BlockBytes(s.Length), _copyStream), nameof(cuMemcpyHtoDAsync));
            lock (_pool)
            {
                s.PrefetchCopy = (block, batch);
                _prefetched.Add(s);
            }

            batch.Pending++;
            PrefetchedStorages++;
            OffloadTraffic.CountPrefetched(BlockBytes(s.Length));
        }

        if (batch is not null)
        {
            Check(cuEventRecord(batch.Done, _copyStream), nameof(cuEventRecord));
            _latestBatch = batch;
        }
    }

    public IDisposable? Stage(IReadOnlyList<Storage> storages)
    {
        if (OffloadedCount == 0 || storages.Count == 0)
        {
            return null;
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began)
        {
            return null;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (_captureFree is not null)
            {
                return null;
            }
        }

        // The pool's lock once for the layer's storages, not two or three times each (the locks inside are the same one,
        // taken again by this thread at no cost); the token and its list reused from the last layers (no allocation per
        // layer once warm).
        StageToken? token = null;
        PrefetchBatch? waited = null;
        lock (_pool)
        {
            foreach (var storage in storages)
            {
                if (Mine(storage) is not { } s)
                {
                    continue;
                }

                lock (_pool)
                {
                    if (!s.Alive || s.Evicted || s.Pointer == 0 || s.Home != 0 || s.Block is not { OnHost: true })
                    {
                        continue;
                    }

                    if (TakePrefetched(s, out var prefetched))
                    {
                        // Copied in the background: the work stream waits for the copy, the host does not.
                        if (!ReferenceEquals(waited, prefetched.Batch))
                        {
                            Check(cuStreamWaitEvent(_stream, prefetched.Batch.Done, 0), nameof(cuStreamWaitEvent));
                            waited = prefetched.Batch;
                        }

                        FinishPrefetchLocked(prefetched.Batch);
                        StageLocked(s, prefetched.Block);
                        (token ??= TakeToken()).Staged.Add(s);
                        continue;
                    }
                }

                if (TryDeviceBlock(s.Length, 0, useCache: true) is not { } block)
                {
                    OffloadTraffic.CountMapped(BlockBytes(s.Length));            // no room: the layer's kernels read it over the bus
                    continue;
                }

                lock (_pool)
                {
                    if (!s.Alive || s.Evicted || s.Home != 0 || s.Block is not { OnHost: true } home)
                    {
                        ReturnDeviceBlockLocked(block);
                        continue;
                    }

                    Check(cuMemcpyHtoDAsync(block.Pointer, (void*)home.Host, (nuint)BlockBytes(s.Length), _stream), nameof(cuMemcpyHtoDAsync));
                    OffloadTraffic.CountStaged(BlockBytes(s.Length));
                    StageLocked(s, block);
                    (token ??= TakeToken()).Staged.Add(s);
                }
            }
        }

        return token;
    }

    // Stage tokens given back (Unstage), reused under the pool's lock.
    private readonly Stack<StageToken> _tokens = new();

    // Under the pool's lock: a token with an empty list, reused when one was given back.
    private StageToken TakeToken()
    {
        var token = _tokens.Count > 0 ? _tokens.Pop() : new StageToken(this);
        token.Open();
        return token;
    }

    // Kernels read the CUDA device copy from now on; HomeBlock keeps the system block.
    private void StageLocked(CudaStorage s, CudaBlock block)
    {
        s.HomeBlock = s.Block;
        s.Put(block);
        StagedStorages++;
    }

    private void Unstage(List<CudaStorage> staged)
    {
        using var move = Move(wait: true);                                 // the addresses go back home: after other threads' operations
        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            foreach (var s in staged)
            {
                if (s.Home == 0)
                {
                    continue;                                              // released while staged (Return gave both back)
                }

                // Queued kernels still read the copy: the pool hands it out again only in stream order.
                ReturnDeviceBlockLocked(s.Block!);
                s.Put(s.HomeBlock);
                s.HomeBlock = null;
            }
        }
    }

    private sealed class StageToken(CudaBackend backend) : IDisposable
    {
        private int _disposed = 1;

        public List<CudaStorage> Staged { get; } = [];

        // Taken again (under the pool's lock): open, with nothing staged yet.
        public void Open()
        {
            Staged.Clear();
            Volatile.Write(ref _disposed, 0);
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                backend.Unstage(Staged);
                Staged.Clear();
                lock (backend._pool)
                {
                    backend._tokens.Push(this);                         // reused by the next layer's Stage
                }
            }
        }
    }

    // Moves a CUDA device storage to system memory (with the stream gate held); false when it cannot move now.
    private bool MoveOut(CudaStorage s)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Block is null || OnHostLocked(s) || !Movable)
            {
                return false;
            }
        }

        var host = TakeHostBlock(s.Length);
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Block is null || OnHostLocked(s) || !Movable)
            {
                PushHostBlockLocked(host);
                return false;
            }

            Check(cuMemcpyDtoHAsync((void*)host.Host, s.Pointer, (nuint)BlockBytes(s.Length), _stream), nameof(cuMemcpyDtoHAsync));
            var old = s.Block!;
            s.Put(host);
            ReturnDeviceBlockLocked(old);                                  // reused only after the copy, in stream order
            _memory.Offloaded(BlockBytes(host.Capacity));
            _cold.Remove(s);
            AddAwayLocked(s);
            MovedToHost++;
            return true;
        }
    }

    // Lookup tables (LookupTablePlacement.Automatic) still on the CUDA device: the first to leave it, for good, when an allocation
    // finds it full. Under the pool lock (the count is read without it, as a quick test).
    private readonly CudaStorageSet _lookupTables = new(CudaStorageSet.Tables);
    private int _lookupTableCount;

    /// <summary>Lookup tables placed in system memory for good (for tests and diagnostics).</summary>
    internal long PlacedOnHost;

    public void MarkLookupTable(Storage storage)
    {
        if (Mine(storage) is not { } s)
        {
            return;
        }

        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && !OnHostLocked(s))
            {
                _lookupTables.Add(s);
                _lookupTableCount = _lookupTables.Members;
            }
        }
    }

    public bool PlaceOnHost(Storage storage)
    {
        if (Mine(storage) is not { } s)
        {
            return false;
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began)
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        if (!Place(s))
        {
            return false;
        }

        ReleaseCachedMemory();                                             // its device block back to the driver
        return true;
    }

    // The marked lookup tables to system memory for good, their device blocks back to the driver; false when none moved (none
    // marked, another thread placed them meanwhile, or a graph may hold their addresses).
    private bool PlaceLookupTables(bool wait)
    {
        // From an allocation, outside the stream gate: a placement of lookup tables, which waits for other threads'
        // operations even from inside one (wait false when this thread still holds a lock they may need).
        using var move = Move(wait, lookupTablesOnly: true);
        if (!move.Began)
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();                                       // the copies, after the move began (lock order)
        CudaStorage[] tables;
        lock (_pool)
        {
            if (_lookupTables.Members == 0 || !Movable)
            {
                return false;
            }

            tables = [.. _lookupTables];
        }

        int placed = 0;
        foreach (var table in tables)
        {
            placed += Place(table) ? 1 : 0;
        }

        if (placed > 0)
        {
            ReleaseCachedMemory();
        }

        return placed > 0;
    }

    // Moves a storage to a pinned system block for good, as MoveOut does, except that it is not offloaded in the
    // bookkeeping's sense (not away, never staged, rebalanced or brought back): kernels read it there.
    private bool Place(CudaStorage s)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Pointer == 0 || !Movable)
            {
                return false;
            }

            if (OnHostLocked(s))
            {
                _lookupTables.Remove(s);
                _lookupTableCount = _lookupTables.Members;
                return true;
            }
        }

        var host = TakeHostBlock(s.Length);
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Block is null || OnHostLocked(s) || !Movable)
            {
                PushHostBlockLocked(host);
                return false;
            }

            Check(cuMemcpyDtoHAsync((void*)host.Host, s.Pointer, (nuint)BlockBytes(s.Length), _stream), nameof(cuMemcpyDtoHAsync));
            var old = s.Block!;
            s.Put(host);
            ReturnDeviceBlockLocked(old);                                  // reused only after the copy, in stream order
            _memory.Offloaded(BlockBytes(host.Capacity));
            _cold.Remove(s);
            _lookupTables.Remove(s);
            _lookupTableCount = _lookupTables.Members;
            s.KeepOnHost = true;
            PlacedOnHost++;
            return true;
        }
    }

    // Moves an offloaded storage into CUDA device memory if it fits with keepFree bytes to spare; the system block goes to the host
    // pool, or into `released` when given (the caller frees those).
    private bool MoveIn(CudaStorage s, long keepFree, bool useCache, List<CudaBlock>? released)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Home != 0 || s.Block is not { OnHost: true } || !Movable)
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
            if (!s.Alive || s.Evicted || s.Home != 0 || s.Block is not { OnHost: true } old || !Movable)
            {
                ReturnDeviceBlockLocked(block);
                return false;
            }

            Check(cuMemcpyHtoDAsync(block.Pointer, (void*)old.Host, (nuint)BlockBytes(s.Length), _stream), nameof(cuMemcpyHtoDAsync));
            s.Put(block);
            s.KeepOnHost = false;
            _memory.Offloaded(-BlockBytes(old.Capacity));
            if (released is null)
            {
                PushHostBlockLocked(old);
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

    // A device block for `length` floats: from the cache (when allowed), else new memory if the CUDA device keeps the reserve plus
    // keepFree free and the memory limit allows it; null when there is no room. Never falls back to system memory.
    private CudaBlock? TryDeviceBlock(int length, long keepFree, bool useCache)
    {
        int cls = SizeClasses.Of(length);                                  // a block of the length's class (SizeClasses)
        int capacity = (int)Math.Min(SizeClasses.Size(cls), int.MaxValue);
        long bytes = BlockBytes(capacity);
        var usage = _memory.Usage;
        if (usage.Limit is { } max && usage.InUse + bytes + keepFree > max)
        {
            return null;
        }

        if (useCache)
        {
            lock (_pool)
            {
                if (TakeCached(cls) is { } cached)
                {
                    _memory.Reused(BlockBytes(cached.Capacity));
                    return cached;
                }
            }
        }

        if (cuMemGetInfo(out nuint free, out _) != 0 || (long)free - bytes < MemoryReserve + keepFree)
        {
            return null;
        }

        if (cuMemAlloc(out ulong pointer, (nuint)bytes) != 0)
        {
            return null;
        }

        _memory.Allocated(bytes);
        var block = CudaBlock.Device(pointer, capacity);
        lock (_pool)
        {
            _deviceBlocks.Add(block);                                      // freed by the dispose if still held then
        }

        return block;
    }

    // A pinned system block for `length` floats, of the length's size class (from the host pool, else new); counted by
    // the caller.
    private CudaBlock TakeHostBlock(int length)
    {
        int cls = SizeClasses.Of(length);
        lock (_pool)
        {
            if (_hostPool[cls] is { Count: > 0 } bucket)
            {
                IdleTrim.Taken(SizeClasses.Count + cls);                   // the pinned classes after the device's (CudaBackend.PoolIdle.cs)
                var pooled = bucket.Pop();
                _memory.HostCachedBlocks(-BlockBytes(pooled.Capacity));   // no longer kept for reuse: its taker counts it
                return pooled;
            }
        }

        int capacity = (int)Math.Min(SizeClasses.Size(cls), int.MaxValue);
        long bytes = BlockBytes(capacity);
        nuint before = 0, after;
        bool probe = Volatile.Read(ref _pinnedInFree) == 0 && bytes >= PinProbeBytes && cuMemGetInfo(out before, out _) == 0;
        Check(cuMemHostAlloc(out IntPtr host, (nuint)bytes, HostAllocPortable | HostAllocDeviceMap), nameof(cuMemHostAlloc));
        if (probe && cuMemGetInfo(out after, out _) == 0)
        {
            // The driver's free figure dropped by about the block (within a factor of two either way, so another thread's
            // allocation meanwhile does not count): pinned memory comes out of what the device reports free.
            long drop = (long)before - (long)after;
            Interlocked.CompareExchange(ref _pinnedInFree, drop >= bytes / 2 && drop <= 2 * bytes ? 1 : 2, 0);
        }

        Check(cuMemHostGetDevicePointer(out ulong pointer, host, 0), nameof(cuMemHostGetDevicePointer));
        var block = CudaBlock.Pinned(pointer, capacity, host);
        lock (_pool)
        {
            _hostBlocks.Add(block);                                        // freed by the dispose if still held then
        }

        return block;
    }

    // Whether pinning system memory lowers the free memory the CUDA device reports (one that shares its memory with the
    // host): measured once, at the first pinned block of PinProbeBytes or more, by the driver's free figure before and after
    // it; 0 not yet, 1 it does, 2 it does not. Never assumed from the device's kind.
    private int _pinnedInFree;
    private const long PinProbeBytes = 16L << 20;

    bool? IMemoryReport.ReportPinnedMemoryInFree() => Volatile.Read(ref _pinnedInFree) switch { 1 => true, 2 => false, _ => null };

    // A pinned block back to its class's pool, counted as pinned memory kept for reuse (MemoryUsage.HostCached). Under the
    // pool lock.
    private void PushHostBlockLocked(CudaBlock block)
    {
        int cls = SizeClasses.Below(block.Capacity);
        (_hostPool[cls] ??= new Stack<CudaBlock>()).Push(block);
        IdleTrim.Returned(SizeClasses.Count + cls);
        _memory.HostCachedBlocks(BlockBytes(block.Capacity));
    }

    // A device block back to the cache (or, while this thread records a graph, to the graph's blocks; or, marked for the
    // driver, set apart: ReleaseToDriver). Under the pool lock.
    private void ReturnDeviceBlockLocked(CudaBlock block)
    {
        if (_captureFree is not null && Environment.CurrentManagedThreadId == _captureThread)
        {
            CaptureLocked(block);
        }
        else if (block.ToDriver)
        {
            _toDriver.Add(block);
        }
        else
        {
            PoolLocked(block);
        }

        _memory.Returned(BlockBytes(block.Capacity));
    }

    // A block into the cache at its size class (the largest whose size it holds: a chunk's range may be a little more).
    // Under the pool lock.
    private void PoolLocked(CudaBlock block)
    {
        int cls = SizeClasses.Below(block.Capacity);
        (_pool[cls] ??= new Stack<CudaBlock>()).Push(block);
        IdleTrim.Returned(cls);                                            // its idle time from now (CudaBackend.PoolIdle.cs)
    }

    // A block freed while this thread records a graph: the graph's (TakeCaptureBlocks). Under the pool lock.
    private void CaptureLocked(CudaBlock block)
    {
        block.ToDriver = false;                                            // the graph's now: cached as any once it lets go
        (_captureFree![SizeClasses.Below(block.Capacity)] ??= new Stack<CudaBlock>()).Push(block);
    }

    // Offload bookkeeping when a storage is released for good (from Return, under the pool lock; possibly on the finalizer
    // thread, so no driver calls): a staged storage gives back its device copy and points at its system block again.
    private void ForgetLocked(CudaStorage s)
    {
        _cold.Remove(s);
        if (_lookupTableCount > 0)
        {
            _lookupTables.Remove(s);
            _lookupTableCount = _lookupTables.Members;
        }

        if (_awayCount > 0 && _away.Holds(s))
        {
            RemoveAwayLocked(s);
            if (s.HomeBlock is { } home)
            {
                ReturnDeviceBlockLocked(s.Block!);
                s.Put(home);
                s.HomeBlock = null;
            }
        }

        if (_prefetched.Members > 0 && TakePrefetched(s, out var prefetched))
        {
            _stalePrefetches.Add(prefetched);                              // its block returns once the copy has run
        }
    }

    // Prefetched copies not staged: all of them, or those of batches before the latest (with the stream gate held).
    // Their blocks return to the pool after the work stream waited for the copies.
    private void DropPrefetches(bool all)
    {
        lock (_pool)
        {
            if (_prefetched.Members > 0)
            {
                foreach (var s in _prefetched.ToList())
                {
                    if (all || !ReferenceEquals(s.PrefetchCopy.Batch, _latestBatch))
                    {
                        TakePrefetched(s, out var prefetched);
                        _stalePrefetches.Add(prefetched);
                    }
                }
            }

            PrefetchBatch? waited = null;
            foreach (var (block, batch) in _stalePrefetches)
            {
                if (!ReferenceEquals(waited, batch))
                {
                    Check(cuStreamWaitEvent(_stream, batch.Done, 0), nameof(cuStreamWaitEvent));
                    waited = batch;
                }

                FinishPrefetchLocked(batch);
                ReturnDeviceBlockLocked(block);
            }

            _stalePrefetches.Clear();
        }
    }

    private void FinishPrefetchLocked(PrefetchBatch batch)
    {
        if (--batch.Pending == 0)
        {
            _offloadEvents.Push(batch.Done);                               // a later record replaces its state
        }
    }

    private IntPtr TakeOffloadEvent()
    {
        lock (_pool)
        {
            if (_offloadEvents.Count > 0)
            {
                return _offloadEvents.Pop();
            }
        }

        return CreateEvent();
    }

    // Recorded graphs hold raw addresses: counted so nothing moves while one exists.
    private void GraphCreated() => Interlocked.Increment(ref _liveGraphs);

    private void GraphDestroyed() => Interlocked.Decrement(ref _liveGraphs);
}
