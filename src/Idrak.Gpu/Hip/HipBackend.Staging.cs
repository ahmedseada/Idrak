// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// Staging and prefetch on HIP, as CUDA's (CudaBackend.Offload.cs), for storages offloaded to pinned system memory
// (HipBackend.Moves.cs):
// - Staging: before a layer computes, its offloaded weights get a device copy (Pointer on the copy, Home keeping the
//   pinned block) until the stage token is disposed; the copy blocks come from the caching pool, and layers of one model
//   share shapes, so after the first pass staging allocates nothing. A weight with no room for a copy is read in place
//   over the bus. Nothing is staged while a graph records.
// - Prefetch: the next layer's copies start on a second stream while this one computes. The copy stream first waits for
//   the work queued so far (pooled blocks may still be read by it); each batch of copies records one event, and the work
//   stream waits for that event only when it stages a storage of the batch, so it waits for the copy it reads, never for
//   the whole copy stream. Copies not staged in time (a later batch came, the storage was released, a move needs the
//   stream) are dropped: their blocks go back to the pool once the work stream has waited for their copy.
// - Off: IDRAK_HIP_HIDE's stage (no device copies: kernels read offloaded weights in place) and prefetch (no background
//   copies: each layer's copies on the work stream), ComputeResources.PrefetchOffloadedWeights, or a runtime without
//   hipStreamWaitEvent or events (no prefetch).
internal sealed unsafe partial class HipBackend
{
    /// <summary>Whether IDRAK_HIP_HIDE's "stage" leaves offloaded weights in place, no device copies made (tests set it).</summary>
    internal static bool StageHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "stage");

    /// <summary>Whether IDRAK_HIP_HIDE's "prefetch" copies each layer's weights on the work stream when staged, none in the background (tests set it).</summary>
    internal static bool PrefetchHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "prefetch");

    /// <summary>A batch of background copies: the event its copies' end records, and the copies not yet staged or dropped.</summary>
    internal sealed class PrefetchBatch(IntPtr done)
    {
        public readonly IntPtr Done = done;
        public int Pending;
    }

    // The storages with a background copy under way (HipStorage.PrefetchCopy), the copies dropped whose blocks go back to
    // the pool once the work stream waited for them, the latest batch, the copy stream, the events free for reuse and
    // every event made (the dispose destroys them). Under the pool lock, but the copy stream (made once, under a move).
    private readonly HipStorageSet _prefetched = new(HipStorageSet.Prefetched);
    private readonly List<(ulong Pointer, int Capacity, PrefetchBatch Batch)> _stalePrefetches = [];
    private PrefetchBatch? _latestBatch;
    private IntPtr _copyStream;
    private readonly Stack<IntPtr> _offloadEvents = new();
    private readonly List<IntPtr> _madeEvents = [];

    /// <summary>Storages staged and prefetched (tests and diagnostics).</summary>
    internal long StagedStorages, PrefetchedStorages;

    // Whether the runtime has what a background copy needs: a stream waiting for an event, and events (tests read it).
    internal static bool CanPrefetch => hipStreamWaitEvent != null && hipEventRecord != null && (hipEventCreateWithFlags != null || hipEventCreate != null);

    public void Prefetch(IReadOnlyList<Storage> storages)
    {
        if (OffloadedCount == 0 || storages.Count == 0 || !ComputeResources.PrefetchOffloadedWeights || StageHidden || PrefetchHidden || !CanPrefetch)
        {
            return;
        }

        // A move's scope: the pinned blocks it copies from stay theirs while another thread's move could give them up.
        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began)
        {
            return;
        }

        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            if (!MovableLocked)
            {
                return;                                                    // a graph records: nothing staged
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
                if (!s.Alive || s.Evicted || s.Home is not null || _prefetched.Holds(s) || s.Host is not { } home || !_away.Holds(s))
                {
                    continue;                                              // (a lookup table placed for good is not away: never staged)
                }

                host = home.Host;
            }

            if (TryDeviceBlock(s.Length, 0, useCache: true) is not var (pointer, capacity))
            {
                break;                                                     // no room: the layer reads system memory directly
            }

            if (batch is null)
            {
                // The copy stream first waits for the work queued so far: pooled blocks may still be read by it.
                if (_copyStream == IntPtr.Zero)
                {
                    IntPtr made;
                    Check(hipStreamCreate(&made), nameof(hipStreamCreate));
                    _copyStream = made;
                }

                IntPtr ready = TakeOffloadEvent();
                Check(hipEventRecord(ready, _stream), nameof(hipEventRecord));
                Check(hipStreamWaitEvent(_copyStream, ready, 0), nameof(hipStreamWaitEvent));
                lock (_pool)
                {
                    _offloadEvents.Push(ready);                            // the wait above already took its state
                }

                batch = new PrefetchBatch(TakeOffloadEvent());
            }

            long bytes = BlockBytes(s.Length);
            Check(hipMemcpyAsync((void*)pointer, (void*)host, (nuint)bytes, MemcpyHostToDevice, _copyStream), nameof(hipMemcpyAsync));
            lock (_pool)
            {
                s.PrefetchCopy = (pointer, capacity, batch);
                _prefetched.Add(s);
            }

            batch.Pending++;
            PrefetchedStorages++;
            OffloadTraffic.CountPrefetched(bytes);
        }

        if (batch is not null)
        {
            Check(hipEventRecord(batch.Done, _copyStream), nameof(hipEventRecord));
            _latestBatch = batch;
        }
    }

    public IDisposable? Stage(IReadOnlyList<Storage> storages)
    {
        if (OffloadedCount == 0 || storages.Count == 0)
        {
            return null;
        }

        if (StageHidden)
        {
            // No device copies (IDRAK_HIP_HIDE's stage): the layer's kernels read its offloaded weights over the bus, counted
            // as mapped traffic as a weight with no room for a copy is (OffloadTraffic: the run's bus section shows them).
            lock (_pool)
            {
                foreach (var storage in storages)
                {
                    if (Mine(storage) is { } s && s.Alive && !s.Evicted && s.Host is not null && _away.Holds(s))
                    {
                        OffloadTraffic.CountMapped(BlockBytes(s.Length));
                    }
                }
            }

            return null;
        }

        using var move = Move(wait: true);                                 // after other threads' operations (the move guard)
        if (!move.Began)
        {
            return null;
        }

        MakeCurrent();
        using var use = UseStream();

        // The pool's lock once for the layer's storages (the locks inside are the same one, taken again at no cost); the
        // token and its list reused from the last layers, so no allocation per layer once warm.
        StageToken? token = null;
        PrefetchBatch? waited = null;
        lock (_pool)
        {
            if (!MovableLocked)
            {
                return null;                                               // a graph records: its step reads system memory in place
            }

            foreach (var storage in storages)
            {
                if (Mine(storage) is not { } s || !s.Alive || s.Evicted || s.Pointer == 0 || s.Home is not null || s.Host is not { } home || !_away.Holds(s))
                {
                    continue;                                              // (a lookup table placed for good is not away: never staged)
                }

                if (TakePrefetchedLocked(s, out var copy))
                {
                    // Copied in the background: the work stream waits for that batch's copies, the host does not.
                    if (!ReferenceEquals(waited, copy.Batch))
                    {
                        Check(hipStreamWaitEvent(_stream, copy.Batch.Done, 0), nameof(hipStreamWaitEvent));
                        waited = copy.Batch;
                    }

                    FinishPrefetchLocked(copy.Batch);
                    StageLocked(s, home, copy.Pointer, copy.Capacity);
                    (token ??= TakeTokenLocked()).Staged.Add(s);
                    continue;
                }

                long bytes = BlockBytes(s.Length);
                if (TryDeviceBlock(s.Length, 0, useCache: true) is not var (pointer, capacity))
                {
                    OffloadTraffic.CountMapped(bytes);                     // no room: the layer's kernels read it over the bus
                    continue;
                }

                Check(hipMemcpyAsync((void*)pointer, (void*)home.Host, (nuint)bytes, MemcpyHostToDevice, _stream), nameof(hipMemcpyAsync));
                OffloadTraffic.CountStaged(bytes);
                StageLocked(s, home, pointer, capacity);
                (token ??= TakeTokenLocked()).Staged.Add(s);
            }
        }

        return token;
    }

    // Kernels read the device copy from now on; Home keeps the pinned block. Under the pool lock.
    private void StageLocked(HipStorage s, HipHostBlock home, ulong pointer, int capacity)
    {
        s.Home = home;
        (s.Pointer, s.Capacity, s.Host) = (pointer, capacity, null);
        StagedStorages++;
    }

    // The staged storages back to their pinned blocks: their copies to the pool, which hands them out again only in
    // stream order (queued kernels still read them).
    private void Unstage(List<HipStorage> staged)
    {
        using var move = Move(wait: true);                                 // the addresses go back home: after other threads' operations
        MakeCurrent();
        using var use = UseStream();
        lock (_pool)
        {
            foreach (var s in staged)
            {
                if (s.Home is not { } home)
                {
                    continue;                                              // released while staged (Return gave both back)
                }

                PoolDeviceBlockLocked(s.Pointer, s.Capacity);
                _memory.Returned(BlockBytes(s.Capacity));
                (s.Pointer, s.Capacity, s.Host, s.Home) = (home.Pointer, home.Capacity, home, null);
            }
        }
    }

    // Stage tokens given back (Unstage), reused under the pool's lock.
    private readonly Stack<StageToken> _tokens = new();

    // A token with an empty list, reused when one was given back. Under the pool's lock.
    private StageToken TakeTokenLocked()
    {
        var token = _tokens.Count > 0 ? _tokens.Pop() : new StageToken(this);
        token.Open();
        return token;
    }

    private sealed class StageToken(HipBackend backend) : IDisposable
    {
        private int _disposed = 1;

        public List<HipStorage> Staged { get; } = [];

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
                    backend._tokens.Push(this);                            // reused by the next layer's Stage
                }
            }
        }
    }

    // Takes `s`'s background copy out of the prefetched ones (false where it has none). Under the pool lock.
    private bool TakePrefetchedLocked(HipStorage s, out (ulong Pointer, int Capacity, PrefetchBatch Batch) copy)
    {
        if (s.PrefetchCopy is not { } held || !_prefetched.Remove(s))
        {
            copy = default;
            return false;
        }

        copy = held;
        s.PrefetchCopy = null;
        return true;
    }

    // Prefetched copies not staged: all of them, or those of batches before the latest (inside a move, the stream held).
    // Their blocks go back to the pool after the work stream waited for their copies.
    private void DropPrefetches(bool all)
    {
        lock (_pool)
        {
            if (_prefetched.Members > 0)
            {
                foreach (var s in _prefetched.ToList())
                {
                    if (all || !ReferenceEquals(s.PrefetchCopy?.Batch, _latestBatch))
                    {
                        TakePrefetchedLocked(s, out var copy);
                        _stalePrefetches.Add(copy);
                    }
                }
            }

            PrefetchBatch? waited = null;
            foreach (var (pointer, capacity, batch) in _stalePrefetches)
            {
                if (!ReferenceEquals(waited, batch))
                {
                    Check(hipStreamWaitEvent(_stream, batch.Done, 0), nameof(hipStreamWaitEvent));
                    waited = batch;
                }

                FinishPrefetchLocked(batch);
                PoolDeviceBlockLocked(pointer, capacity);
                _memory.Returned(BlockBytes(capacity));
            }

            _stalePrefetches.Clear();
        }
    }

    // A batch's copy staged or dropped; its event free again once none is left. Under the pool lock.
    private void FinishPrefetchLocked(PrefetchBatch batch)
    {
        if (--batch.Pending == 0)
        {
            _offloadEvents.Push(batch.Done);                               // a later record replaces its state
        }
    }

    // An event for a background copy: one given back, else a new one without timing (else the runtime's plain event).
    private IntPtr TakeOffloadEvent()
    {
        lock (_pool)
        {
            if (_offloadEvents.Count > 0)
            {
                return _offloadEvents.Pop();
            }
        }

        IntPtr made;
        const uint DisableTiming = 2;
        Check(hipEventCreateWithFlags != null ? hipEventCreateWithFlags(&made, DisableTiming) : hipEventCreate(&made), nameof(hipEventCreate));
        lock (_pool)
        {
            _madeEvents.Add(made);                                         // destroyed by the dispose
        }

        return made;
    }

    // Offload bookkeeping of staging when a storage is released for good (from ForgetLocked, under the pool lock; possibly
    // on the finalizer thread, so no runtime calls): a staged storage gives back its device copy and points at its pinned
    // block again, and a background copy of it is dropped (its block returns once the copy has run).
    private void ForgetStagingLocked(HipStorage s)
    {
        if (s.Home is { } home)
        {
            PoolDeviceBlockLocked(s.Pointer, s.Capacity);
            _memory.Returned(BlockBytes(s.Capacity));
            (s.Pointer, s.Capacity, s.Host, s.Home) = (home.Pointer, home.Capacity, home, null);
        }

        if (_prefetched.Members > 0 && TakePrefetchedLocked(s, out var copy))
        {
            _stalePrefetches.Add(copy);
        }
    }

    // The dispose's part (the streams synchronized): the copy stream and every event made for background copies
    // destroyed; the first failure's result returned (Success: none).
    private int DestroyStaging()
    {
        int first = Success;
        lock (_pool)
        {
            if (hipEventDestroy != null)
            {
                foreach (var made in _madeEvents)
                {
                    int result = hipEventDestroy(made);
                    first = first == Success ? result : first;
                }
            }

            _madeEvents.Clear();
            _offloadEvents.Clear();
            _prefetched.Clear();
            _stalePrefetches.Clear();
        }

        if (_copyStream != IntPtr.Zero && hipStreamDestroy != null)
        {
            int result = hipStreamDestroy(_copyStream);
            first = first == Success ? result : first;
        }

        _copyStream = IntPtr.Zero;
        return first;
    }
}
