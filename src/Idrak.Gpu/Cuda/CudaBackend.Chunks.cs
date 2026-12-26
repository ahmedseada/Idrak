// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Long-lived blocks in shared chunks (Backend.LongLivedAllocations, ComputeResources.GpuChunkBytes). The driver rounds
// every allocation above half a page up to whole pages (measured: a block a little past a page takes the next page),
// and those below it up to size classes of its own (measured: a block of 720,896 bytes, Q3_K's down projection of a
// mixture's expert with its rows on 32 bytes, took 1 MiB, 884,736 bytes 1 MiB, 450,560 bytes 512 KiB): a model's
// weights and its attention caches are hundreds of such blocks, and a mixture's experts thousands (a 30B model's took
// 2.2 GB past their bytes on an 8 GB card, which the library's count of its bytes in use never saw). Inside the scope, a
// block the driver would round (not a whole number of pages, at most a quarter of a chunk) is taken first-fit from a
// chunk's free ranges, else from a new chunk; the rounding is then paid once a chunk. Any other block of that kind takes
// a chunk's free room before new memory (the chunks are held by what lives in them; their room would otherwise idle).
//
// - Freeing: a chunk's block goes back to the pool by its size like any other (Return); only when the pool's cache is
//   released (ReleaseCachedMemory) does it go back to its chunk's free ranges, merged with its neighbours, and a chunk
//   with nothing taken goes back to the driver.
// - A chunk's ranges, taken and free, are a list in address order (each linked to its neighbours): a block holds its own
//   range, so giving it back merges it with the free ranges beside it at once.
// - Accounting: a new chunk counts as cached; a block taken from it moves its bytes to in use, as a cached block reused.
// - Never while a graph is recorded (the recording owns the blocks freed meanwhile), and never for a host block.
// - A full device: any block may take a chunk's free room (ChunkRoom) before the allocation fails.
// - Slabs (Backend.SlabAllocations: an expert cache's experts, blocks of a few sizes made and freed over and over): a
//   slab is a chunk of one size class's slots, kept apart from the shared chunks (ChunkRoom never walks it); a slot is
//   taken from its class's free slots and given back to them in constant time, and a slab with nothing taken goes back to
//   the driver. Experts churned through the shared chunks fragmented them, and every other block's first fit then walked
//   their ranges: the 35B's decoding at half its speed.
internal sealed unsafe partial class CudaBackend : ILongLivedAllocations
{
    internal sealed class Chunk(ulong address, long bytes)
    {
        public readonly ulong Address = address;
        public readonly long Bytes = bytes;
        public long FreeBytes = bytes;

        // Its first range (the ranges in address order: the whole chunk, free, at first).
        public ChunkRange First = null!;

        // Its place among the backend's chunks.
        public int Place;

        // Blocks taken from it now.
        public int Taken;

        // A slab's slot (Backend.SlabAllocations: every block in it this many bytes, of size class Class); 0 for a shared chunk.
        public long SlotBytes;
        public int Class;
    }

    /// <summary>A range of a chunk, taken (a block's) or free, between its neighbours in address order.</summary>
    internal sealed class ChunkRange(Chunk chunk, long offset, long bytes)
    {
        public readonly Chunk Chunk = chunk;
        public long Offset = offset, Bytes = bytes;
        public bool Free = true;
        public ChunkRange? Previous, Next;
    }

    // Blocks start on this boundary inside a chunk (the driver's own allocations are at least 256-byte aligned).
    private const long ChunkAlignment = 512;

    // Under the pool lock: the chunks in the order made (first fit across them), and how many blocks they hold.
    private readonly List<Chunk> _chunks = [];
    private int _chunkBlocks;

    // This thread's long-lived scopes (Backend.LongLivedAllocations) in the low bits and its slab scopes
    // (Backend.SlabAllocations, each also a long-lived one) from SlabStep up: one field for both.
    [ThreadStatic]
    private static int t_longLived;

    // A slab scope's step in t_longLived (above any depth of long-lived scopes a thread nests).
    private const int SlabStep = 1 << 16;

    // Slabs (Backend.SlabAllocations): chunks of one size class's slots, apart from the shared chunks (ChunkRoom never walks
    // them), each class's free slots a stack (taken and given back in constant time). Under the pool lock.
    private readonly List<Chunk> _slabs = [];
    private readonly Stack<ChunkRange>?[] _slabFree = new Stack<ChunkRange>?[SizeClasses.Count];

    /// <summary>Slabs taken from the driver and slots taken from them (tests and diagnostics).</summary>
    internal long SlabsAllocated, SlabbedBlocks;

    /// <summary>The slabs held now (tests and diagnostics).</summary>
    internal int SlabCount
    {
        get
        {
            lock (_pool)
            {
                return _slabs.Count;
            }
        }
    }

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

    IDisposable ILongLivedAllocations.BeginLongLivedAllocations()
    {
        t_longLived++;
        return new LongLived();
    }

    IDisposable ILongLivedAllocations.BeginSlabAllocations()
    {
        t_longLived += SlabStep + 1;                                      // long-lived too: a block no slot takes goes to the shared chunks
        return new SlabScope();
    }

    private sealed class SlabScope : IDisposable
    {
        private bool _done;

        public void Dispose()
        {
            if (!_done)
            {
                _done = true;
                t_longLived -= SlabStep + 1;
            }
        }
    }

    private sealed class LongLived : IDisposable
    {
        private bool _done;

        public void Dispose()
        {
            if (!_done)
            {
                _done = true;
                t_longLived--;
            }
        }
    }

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
    private bool Chunked(long bytes) => (t_longLived & (SlabStep - 1)) > 0 && Chunkable(bytes);

    // Whether a new block of `bytes` goes into a slot of a slab of its size class (a new slab when none has a free slot).
    private bool Slabbed(long bytes) => t_longLived >= SlabStep && Chunkable(bytes);

    // A slot of size class `cls` for a block of `bytes` from the class's free slots, else from a new slab of the class (a
    // chunk's size of whole slots, rounded to whole pages: the driver rounds nothing); null when no slab can be made (the
    // caller then places the block as a long-lived one). With the work stream held, outside the pool lock.
    private CudaBlock? SlabTake(int cls, long bytes)
    {
        long slot = (bytes + ChunkAlignment - 1) / ChunkAlignment * ChunkAlignment;
        lock (_pool)
        {
            if (_slabFree[cls] is { Count: > 0 } free)
            {
                return SlotTaken(free.Pop(), bytes);
            }
        }

        long page = Page;
        long slabBytes = (Math.Max(1, ChunkSize / slot) * slot + page - 1) / page * page;
        if (cuMemGetInfo(out nuint room, out _) != 0 || (long)room - slabBytes < MemoryReserve || TakeFromDriver(out ulong address, slabBytes) != 0)
        {
            return null;
        }

        lock (_pool)
        {
            var slab = new Chunk(address, slabBytes) { Place = _slabs.Count, SlotBytes = slot, Class = cls };
            _slabs.Add(slab);
            SlabsAllocated++;
            _memory.Allocated(slabBytes);
            _memory.Returned(slabBytes);                                   // a slab's free slots are cached memory
            var stack = _slabFree[cls] ??= new Stack<ChunkRange>();
            for (long offset = (slabBytes / slot - 1) * slot; offset > 0; offset -= slot)
            {
                stack.Push(new ChunkRange(slab, offset, slot));
            }

            return SlotTaken(new ChunkRange(slab, 0, slot), bytes);
        }
    }

    // A slab's free slot taken as a block of `bytes` (its capacity the request's: TakeFrom). Under the pool lock.
    private CudaBlock SlotTaken(ChunkRange range, long bytes)
    {
        var slab = range.Chunk;
        range.Free = false;
        slab.FreeBytes -= slab.SlotBytes;
        slab.Taken++;
        SlabbedBlocks++;
        return CudaBlock.Chunked(slab.Address + (ulong)range.Offset, (int)(bytes / sizeof(float)), range);
    }

    // A cached slot back to its class's free slots, and its slab back to the driver when nothing in it is taken (its free
    // slots taken off the class's stack). Under the pool lock, the work stream synchronized.
    private void SlotRelease(ChunkRange range)
    {
        var slab = range.Chunk;
        range.Free = true;
        slab.FreeBytes += slab.SlotBytes;
        slab.Taken--;
        var stack = _slabFree[slab.Class]!;
        if (slab.Taken > 0)
        {
            stack.Push(range);
            return;
        }

        var kept = stack.Where(r => r.Chunk != slab).ToArray();          // top first
        stack.Clear();
        for (int i = kept.Length - 1; i >= 0; i--)
        {
            stack.Push(kept[i]);
        }

        Check(GiveToDriver(slab.Address, slab.Bytes), nameof(cuMemFree));
        _slabs.RemoveAt(slab.Place);
        for (int i = slab.Place; i < _slabs.Count; i++)
        {
            _slabs[i].Place = i;
        }

        _memory.Freed(slab.Bytes);
    }

    // Whether a block of `bytes` may sit in a chunk: one the driver would round (not whole pages: above half a page to the
    // next page, below it to its own size classes), at most a quarter of a chunk, never while a graph is recorded.
    private bool Chunkable(long bytes)
    {
        if (_captureFree is not null)
        {
            return false;
        }

        long page = Page, chunk = ChunkSize;
        return page > 0 && chunk > 0 && bytes > 0 && bytes % page != 0 && bytes <= chunk / 4;
    }

    // A block of `bytes` from a chunk (a new one when none has room); null when no chunk can be made (the caller then
    // allocates the block alone). With the work stream held, outside the pool lock.
    private CudaBlock? ChunkTake(long bytes)
    {
        long size = (bytes + ChunkAlignment - 1) / ChunkAlignment * ChunkAlignment;
        lock (_pool)
        {
            foreach (var chunk in _chunks)
            {
                if (chunk.FreeBytes >= size && TakeFrom(chunk, size, bytes) is { } found)
                {
                    return found;
                }
            }
        }

        long chunkBytes = Math.Max(ChunkSize, (size + Page - 1) / Page * Page);
        if (cuMemGetInfo(out nuint free, out _) != 0 || (long)free - chunkBytes < MemoryReserve || TakeFromDriver(out ulong address, chunkBytes) != 0)
        {
            return null;
        }

        lock (_pool)
        {
            var made = new Chunk(address, chunkBytes) { Place = _chunks.Count };
            made.First = new ChunkRange(made, 0, chunkBytes);
            _chunks.Add(made);
            ChunksAllocated++;
            _memory.Allocated(chunkBytes);
            _memory.Returned(chunkBytes);                                  // free space in a chunk is cached memory
            return TakeFrom(made, size, bytes);
        }
    }

    // A block of `bytes` from the chunks' free room, for any block once the device has no room of its own (no chunk is
    // made for it); null when none holds it.
    private CudaBlock? ChunkRoom(long bytes)
    {
        long size = (bytes + ChunkAlignment - 1) / ChunkAlignment * ChunkAlignment;
        if (size / sizeof(float) > int.MaxValue)
        {
            return null;
        }

        lock (_pool)
        {
            foreach (var chunk in _chunks)
            {
                if (chunk.FreeBytes >= size && TakeFrom(chunk, size, bytes) is { } found)
                {
                    return found;
                }
            }
        }

        return null;
    }

    // The first free range of `chunk` (in address order) that holds `size` bytes, taken from its start (the rest a free
    // range after it), as a block of the `bytes` asked: its capacity the request's (its size class's), not the range's (the
    // request rounded to ChunkAlignment), so the pool files it at the class asked and the next request of that class
    // takes it again (a range's capacity filed a small block a class above, where its own requests never found it, and
    // each carved another range: the 35B's decoding carved 65,000 of them, and every first fit walked them). Null when
    // none does. Under the pool lock.
    private CudaBlock? TakeFrom(Chunk chunk, long size, long bytes)
    {
        for (var range = chunk.First; range is not null; range = range.Next)
        {
            if (!range.Free || range.Bytes < size)
            {
                continue;
            }

            if (range.Bytes > size)
            {
                var rest = new ChunkRange(chunk, range.Offset + size, range.Bytes - size) { Previous = range, Next = range.Next };
                if (range.Next is { } next)
                {
                    next.Previous = rest;
                }

                (range.Next, range.Bytes) = (rest, size);
            }

            range.Free = false;
            chunk.FreeBytes -= size;
            chunk.Taken++;
            _chunkBlocks++;
            ChunkedBlocks++;
            return CudaBlock.Chunked(chunk.Address + (ulong)range.Offset, (int)(bytes / sizeof(float)), range);
        }

        return null;
    }

    // Gives a cached block back to its chunk (merged with the free ranges beside it), and the chunk back to the driver
    // when nothing in it is taken; false when the block is not a chunk's. Under the pool lock, the work stream synchronized.
    private bool ChunkRelease(CudaBlock block)
    {
        if (block.Range is not { Free: false } range)
        {
            return false;
        }

        if (range.Chunk.SlotBytes > 0)
        {
            SlotRelease(range);                                            // a slab's slot: back to its class's free slots
            return true;
        }

        var chunk = range.Chunk;
        long bytes = range.Bytes;
        range.Free = true;
        if (range.Previous is { Free: true } before)
        {
            before.Bytes += range.Bytes;                                   // merged with the range before it
            before.Next = range.Next;
            if (range.Next is { } following)
            {
                following.Previous = before;
            }

            range = before;
        }

        if (range.Next is { Free: true } after)
        {
            range.Bytes += after.Bytes;                                    // and with the one after it
            range.Next = after.Next;
            if (after.Next is { } following)
            {
                following.Previous = range;
            }
        }

        chunk.FreeBytes += bytes;
        chunk.Taken--;
        _chunkBlocks--;
        if (chunk.FreeBytes == chunk.Bytes)
        {
            Check(GiveToDriver(chunk.Address, chunk.Bytes), nameof(cuMemFree));
            _chunks.RemoveAt(chunk.Place);                                 // the later chunks keep their order
            for (int i = chunk.Place; i < _chunks.Count; i++)
            {
                _chunks[i].Place = i;
            }

            _memory.Freed(chunk.Bytes);
        }

        return true;
    }
}
