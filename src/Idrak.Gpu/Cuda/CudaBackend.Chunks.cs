// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Long-lived blocks in shared chunks (Backend.LongLivedAllocations, ComputeResources.GpuChunkBytes). The driver rounds
// every allocation above half a page up to whole pages (measured: 1 MiB + 4 KiB takes 2 MiB, 10 MiB + 4 KiB 12 MiB),
// and a model's weights and its attention caches are hundreds of such blocks. Inside the scope, a block the driver would
// round (at least half a page, not a whole number of pages, at most a quarter of a chunk) is taken first-fit from a
// chunk's free ranges, else from a new chunk; the rounding is then paid once a chunk. Any other block of that kind takes
// a chunk's free room before new memory (the chunks are held by what lives in them; their room would otherwise idle).
//
// - Freeing: a chunk's block goes back to the pool by its size like any other (Return); only when the pool's cache is
//   released (ReleaseCachedMemory) does it go back to its chunk's free ranges, merged with its neighbours, and a chunk
//   with nothing taken goes back to the driver. A block given back inside the scope (weights that make room for another
//   model) goes to its chunk at once.
// - Owners (ModelShare.Id): a chunk holds the long-lived blocks of one loaded model, since they leave and return together.
//   With two models' in one chunk, the one that stays keeps it from the driver while the other's room in it is taken by
//   passing blocks, and the other takes a new chunk at each return. A chunk with nothing taken is free for any owner.
// - Accounting: a new chunk counts as cached; a block taken from it moves its bytes to in use, as a cached block reused.
// - Never while a graph is recorded (the recording owns the blocks freed meanwhile), and never for a host block.
// - A full device: any block may take a chunk's free room (ChunkRoom) before the allocation fails.
internal sealed unsafe partial class CudaBackend : ILongLivedAllocations
{
    private sealed class Chunk(ulong address, long bytes)
    {
        public readonly ulong Address = address;
        public readonly long Bytes = bytes;
        public readonly SortedDictionary<long, long> Free = new() { [0] = bytes };   // offset → bytes
        public long FreeBytes = bytes;
        public long Owner;                                                 // whose long-lived blocks it holds; 0: nobody's

        /// <summary>Whether nothing in it is taken.</summary>
        public bool Empty => FreeBytes == Bytes;
    }

    // Blocks start on this boundary inside a chunk (the driver's own allocations are at least 256-byte aligned).
    private const long ChunkAlignment = 512;

    // Under the pool lock: the chunks, and every block taken from one by its address (its chunk and its bytes).
    private readonly List<Chunk> _chunks = [];
    private readonly Dictionary<ulong, (Chunk Chunk, long Bytes)> _chunkBlocks = [];

    [ThreadStatic]
    private static int t_longLived;

    [ThreadStatic]
    private static long t_owner;                                           // whose blocks the innermost scope places

    private long _page = -1;                                             // the driver's allocation page; 0 when it reports none

    /// <summary>Chunks taken from the driver and blocks placed in them (tests and diagnostics).</summary>
    internal long ChunksAllocated, ChunkedBlocks;

    /// <summary>The chunks held now (tests and diagnostics).</summary>
    internal int ChunkCount
    {
        get
        {
            lock (_pool)
            {
                return _chunks.Count;
            }
        }
    }

    IDisposable ILongLivedAllocations.LongLivedAllocations() => new LongLived(0);

    IDisposable ILongLivedAllocations.LongLivedAllocations(long owner) => new LongLived(owner);

    private sealed class LongLived : IDisposable
    {
        private readonly long _outer = t_owner;
        private bool _done;

        public LongLived(long owner)
        {
            t_longLived++;
            t_owner = owner;
        }

        public void Dispose()
        {
            if (!_done)
            {
                _done = true;
                t_longLived--;
                t_owner = _outer;
            }
        }
    }

    // Whether this thread's long-lived blocks may go into `chunk`: its owner's, any for nobody's. Under the pool lock.
    private static bool Mine(Chunk chunk) => t_owner == 0 || chunk.Owner == t_owner || chunk.Empty;

    // Whether a cached block lies in a chunk of another owner than the long-lived block it would serve. Under the pool lock.
    private bool InOthersChunk(ulong pointer) =>
        t_longLived > 0 && _chunkBlocks.TryGetValue(pointer, out var block) && !Mine(block.Chunk);

    // The driver's allocation page (cuMemGetAllocationGranularity), asked once; 0 when it does not report one (no chunks).
    internal long Page
    {
        get
        {
            if (_page < 0)
            {
                var prop = new MemAllocationProp { Type = 1, LocationType = 1, LocationId = _deviceHandle };
                _page = cuMemGetAllocationGranularity(out nuint page, in prop, 0) == 0 ? (long)page : 0;
            }

            return _page;
        }
    }

    // The chunk size in use: the setting, else 32 pages; 0 when chunks are off.
    internal long ChunkSize => ComputeResources.GpuChunkBytes is { } set ? Math.Max(0, set) : 32 * Page;

    // Whether a new long-lived block of `bytes` goes into a chunk (a new one when none has room).
    private bool Chunked(long bytes) => t_longLived > 0 && Chunkable(bytes);

    // Whether a block of `bytes` may sit in a chunk: one the driver would round (half a page or more, not whole pages), at
    // most a quarter of a chunk, never while a graph is recorded.
    private bool Chunkable(long bytes)
    {
        if (_captureFree is not null)
        {
            return false;
        }

        long page = Page, chunk = ChunkSize;
        return page > 0 && chunk > 0 && bytes >= page / 2 && bytes % page != 0 && bytes <= chunk / 4;
    }

    // A block of `bytes` from a chunk (a new one when none has room), with its capacity in floats; 0 when no chunk can
    // be made (the caller then allocates the block alone). With the work stream held, outside the pool lock.
    private ulong ChunkTake(long bytes, out int capacity)
    {
        long size = (bytes + ChunkAlignment - 1) / ChunkAlignment * ChunkAlignment;
        capacity = (int)(size / sizeof(float));
        ulong placed;
        lock (_pool)
        {
            if ((placed = TakeOwn(size)) != 0)
            {
                return placed;
            }
        }

        // Within the user's limit too: a chunk beyond it would hold room that cached blocks then make way for in vain.
        long chunkBytes = Math.Max(ChunkSize, (size + Page - 1) / Page * Page);
        if (_memory.Excess(chunkBytes) is > 0 and var over)
        {
            lock (_pool)
            {
                // Passing blocks may lie, cached, in the room this owner's left.
                if (CachedToChunks() && (placed = TakeOwn(size)) != 0)
                {
                    return placed;
                }
            }

            if (_memory.Usage.Cached - ChunkHoles() < over)
            {
                return 0;
            }

            FreeCached(over);
            if (_memory.Excess(chunkBytes) > 0)
            {
                return 0;
            }
        }

        if (cuMemGetInfo(out nuint free, out _) != 0 || (long)free - chunkBytes < MemoryReserve || cuMemAlloc(out ulong address, (nuint)chunkBytes) != 0)
        {
            return 0;
        }

        lock (_pool)
        {
            var made = new Chunk(address, chunkBytes) { Owner = t_owner };
            _chunks.Add(made);
            ChunksAllocated++;
            _memory.Allocated(chunkBytes);
            _memory.Returned(chunkBytes);                                  // free space in a chunk is cached memory
            return TakeFrom(made, size);
        }
    }

    // `size` bytes from the first chunk of this thread's owner with room, else from one with nothing taken, which is its
    // from then on; 0 when none has it. Under the pool lock.
    private ulong TakeOwn(long size)
    {
        Chunk? empty = null;
        foreach (var chunk in _chunks)
        {
            if (chunk.FreeBytes < size || !Mine(chunk))
            {
                continue;
            }

            if (chunk.Empty)
            {
                empty ??= chunk;
            }
            else if (TakeFrom(chunk, size) is var found && found != 0)
            {
                return found;
            }
        }

        if (empty is null)
        {
            return 0;
        }

        empty.Owner = t_owner;
        return TakeFrom(empty, size);
    }

    // The cached blocks that lie in chunks go back to them; whether there were any. Under the pool lock.
    private bool CachedToChunks()
    {
        if (_chunkBlocks.Count == 0)
        {
            return false;
        }

        bool any = false;
        var kept = new List<ulong>();
        foreach (var (length, bucket) in _pool)
        {
            if (bucket.Count == 0)
            {
                continue;
            }

            kept.Clear();
            foreach (ulong pointer in bucket)
            {
                if (!ChunkPut(pointer, out _))
                {
                    kept.Add(pointer);
                }
            }

            if (kept.Count == bucket.Count)
            {
                continue;
            }

            any = true;
            bucket.Clear();
            for (int i = kept.Count - 1; i >= 0; i--)
            {
                bucket.Push(kept[i]);                                      // in the order they were
            }

            if (bucket.Count == 0)
            {
                _poolSizes.Remove(length);
            }
        }

        return any;
    }

    // A block of `bytes` from the chunks' free room, for any block once the device has no room of its own (no chunk is
    // made for it); 0 when none holds it. `last`: from a chunk with nothing taken too, which could go back to the driver.
    private ulong ChunkRoom(long bytes, out int capacity, bool last = false)
    {
        long size = (bytes + ChunkAlignment - 1) / ChunkAlignment * ChunkAlignment;
        capacity = (int)Math.Min(int.MaxValue, size / sizeof(float));
        lock (_pool)
        {
            foreach (var chunk in _chunks)
            {
                if (chunk.FreeBytes >= size && (last || !chunk.Empty) && TakeFrom(chunk, size) is var found && found != 0)
                {
                    return found;
                }
            }
        }

        return 0;
    }

    // The free room inside chunks that hold other blocks: counted as cached, and not to be given to the driver (a chunk with
    // nothing taken is). Blocks go into it first when memory is short, and it is no reason to empty the pool.
    private long ChunkHoles()
    {
        lock (_pool)
        {
            long free = 0;
            foreach (var chunk in _chunks)
            {
                free += chunk.Empty ? 0 : chunk.FreeBytes;
            }

            return free;
        }
    }

    // The first free range of `chunk` that holds `size` bytes, taken from its start; 0 when none does. Under the pool lock.
    private ulong TakeFrom(Chunk chunk, long size)
    {
        foreach (var (offset, length) in chunk.Free)
        {
            if (length < size)
            {
                continue;
            }

            chunk.Free.Remove(offset);
            if (length > size)
            {
                chunk.Free[offset + size] = length - size;
            }

            chunk.FreeBytes -= size;
            ulong address = chunk.Address + (ulong)offset;
            _chunkBlocks[address] = (chunk, size);
            ChunkedBlocks++;
            return address;
        }

        return 0;
    }

    // Gives a cached block back to its chunk, and the chunk back to the driver when nothing in it is taken; false when the
    // block is not a chunk's. Under the pool lock, the work stream synchronized.
    private bool ChunkRelease(ulong pointer) => ChunkRelease(pointer, out _);

    // The same, with the bytes the driver got back: the chunk's when it was the last block in it, else 0.
    private bool ChunkRelease(ulong pointer, out long freed)
    {
        freed = 0;
        if (!ChunkPut(pointer, out var chunk))
        {
            return false;
        }

        if (chunk!.Empty)
        {
            freed = ChunkFree(chunk);
        }

        return true;
    }

    // A chunk with nothing taken back to the driver; its bytes. Under the pool lock, the work stream synchronized.
    private long ChunkFree(Chunk chunk)
    {
        Check(cuMemFree(chunk.Address), nameof(cuMemFree));
        _chunks.Remove(chunk);
        _memory.Freed(chunk.Bytes);
        return chunk.Bytes;
    }

    // Chunks with nothing taken back to the driver until `missing` bytes are free there; the bytes given back. Under the pool
    // lock, the work stream synchronized.
    private long EmptyChunksFree(long missing)
    {
        long freed = 0;
        for (int i = _chunks.Count - 1; i >= 0 && freed < missing; i--)
        {
            if (_chunks[i].Empty)
            {
                freed += ChunkFree(_chunks[i]);
            }
        }

        return freed;
    }

    // Gives a cached block back to its chunk's free ranges, merged with those beside it (its memory stays with the device and
    // is used again in stream order, as a pooled block's); false when the block is not a chunk's. Under the pool lock.
    private bool ChunkPut(ulong pointer, out Chunk? chunk)
    {
        chunk = null;
        if (_chunkBlocks.Count == 0 || !_chunkBlocks.Remove(pointer, out var block))
        {
            return false;
        }

        chunk = block.Chunk;
        long offset = (long)(pointer - chunk.Address), size = block.Bytes;
        foreach (var (start, length) in chunk.Free)
        {
            if (start + length == offset)
            {
                chunk.Free.Remove(start);
                (offset, size) = (start, length + size);                   // merged with the range before it
                break;
            }
        }

        if (chunk.Free.Remove(offset + size, out long after))
        {
            size += after;                                                 // and with the one after it
        }

        chunk.Free[offset] = size;
        chunk.FreeBytes += block.Bytes;
        return true;
    }
}
