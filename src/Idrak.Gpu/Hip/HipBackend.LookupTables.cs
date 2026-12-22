// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// Lookup tables on HIP (LookupTablePlacement, ComputeResources.LookupTables), as CUDA's: a frozen table a lookup reads a
// few rows of (a token embedding beside a head of another format), marked by the library (MarkLookupTable). When an
// allocation finds the device at its limit or full, the marked tables still in device memory go to pinned system memory
// for good first, where kernels read the few rows a lookup needs in place over the bus, and the allocation tries again
// (HipBackend.Allocate). A table placed so never comes back on its own, is never staged, and does not count as
// offloaded; PlaceOnHost places one at once (LookupTablePlacement.HostMemory). Nothing is placed while a graph lives or
// records.
internal sealed unsafe partial class HipBackend
{
    // The marked tables still in device memory (under the pool lock; the count is read without it, as a quick test).
    private readonly HipStorageSet _lookupTables = new(HipStorageSet.Tables);
    private int _lookupTableCount;

    /// <summary>Lookup tables placed in system memory for good (tests and diagnostics).</summary>
    internal long PlacedOnHost;

    public void MarkLookupTable(Storage storage)
    {
        if (Mine(storage) is not { } s)
        {
            return;
        }

        lock (_pool)
        {
            if (s.Alive && !s.Evicted && s.Pointer != 0 && s.Host is null && s.Home is null && !s.DeviceOnly)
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
        if (!move.Began || !Movable())
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();
        if (!Place(s))
        {
            return false;
        }

        ReleaseCachedMemory();                                             // its device block back to the runtime
        return true;
    }

    // The marked lookup tables to system memory for good, their device blocks back to the runtime; false when none moved
    // (none marked, another thread placed them meanwhile, or a graph may hold their addresses).
    private bool PlaceLookupTables(bool wait)
    {
        // From an allocation, outside the stream gate: a placement of lookup tables, which waits for other threads'
        // operations even from inside one (wait false when this thread still holds a lock they may need).
        using var move = Move(wait, lookupTablesOnly: true);
        if (!move.Began || LiveGraphs > 0)
        {
            return false;
        }

        MakeCurrent();
        using var use = UseStream();                                       // the copies, after the move began (lock order)
        HipStorage[] tables;
        lock (_pool)
        {
            if (_lookupTables.Members == 0 || !MovableLocked)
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

    // Moves a storage to a pinned block for good, as MoveOut does, except that it is not offloaded in the bookkeeping's
    // sense (not away: never staged, rebalanced or brought back); kernels read it there.
    private bool Place(HipStorage s)
    {
        lock (_pool)
        {
            if (!s.Alive || s.Evicted || s.Pointer == 0 || s.DeviceOnly || !MovableLocked)
            {
                return false;
            }

            if (s.Host is not null || s.Home is not null)
            {
                RemoveTableLocked(s);
                return true;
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
            RemoveTableLocked(s);
            s.KeepOnHost = true;
            PlacedOnHost++;
            return true;
        }
    }

    // A table out of the marked ones. Under the pool lock.
    private void RemoveTableLocked(HipStorage s)
    {
        _lookupTables.Remove(s);
        _lookupTableCount = _lookupTables.Members;
    }

    // Whether this thread may wait for other threads' operations while it places lookup tables: not while it holds the
    // stream gate or measures (they may wait for what this thread holds).
    private bool MayWaitForPlacement => !StreamGate.HeldHere && !(Volatile.Read(ref _tuning) is { } table && table.Measuring.IsHeldByCurrentThread);
}
