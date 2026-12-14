// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>
/// A block of memory a CUDA storage's words live in: device memory the driver gave alone (cuMemAlloc), a range of a chunk
/// (CudaBackend.Chunks.cs), or pinned system memory mapped into the device's addresses (offloading). Held by its storage
/// while in use and by its size's pool while cached; what it is travels with it, so nothing is looked up by address.
/// </summary>
internal sealed class CudaBlock
{
    private CudaBlock(ulong pointer, int capacity, IntPtr host, CudaBackend.ChunkRange? range) =>
        (Pointer, Capacity, Host, Range) = (pointer, capacity, host, range);

    /// <summary>Device memory the driver gave alone.</summary>
    public static CudaBlock Device(ulong pointer, int capacity) => new(pointer, capacity, IntPtr.Zero, null);

    /// <summary>Pinned system memory at <paramref name="host"/>, at <paramref name="pointer"/> in the device's addresses.</summary>
    public static CudaBlock Pinned(ulong pointer, int capacity, IntPtr host) => new(pointer, capacity, host, null);

    /// <summary>A range of a chunk.</summary>
    public static CudaBlock Chunked(ulong pointer, int capacity, CudaBackend.ChunkRange range) => new(pointer, capacity, IntPtr.Zero, range);

    /// <summary>Its address on the device.</summary>
    public readonly ulong Pointer;

    /// <summary>Its floats.</summary>
    public readonly int Capacity;

    /// <summary>Pinned system memory's host address; 0 for device memory.</summary>
    public readonly IntPtr Host;

    /// <summary>Its range of a chunk; null where the driver gave it alone.</summary>
    public readonly CudaBackend.ChunkRange? Range;

    /// <summary>Whether it is pinned system memory.</summary>
    public bool OnHost => Host != IntPtr.Zero;

    /// <summary>Its place among the blocks its backend holds from the driver (a dispose frees them), −1 where none (a chunk's).</summary>
    public int HeldPlace = -1;

    /// <summary>Whether its return gives it back to the driver rather than to the cache (CudaBackend.ReleaseToDriver).</summary>
    public bool ToDriver;
}

/// <summary>
/// Blocks a backend holds from the driver until it frees them (a dispose frees those left), each knowing its place: added
/// at the end, removed by its place (the last moved into it). Its owner's lock guards it.
/// </summary>
internal sealed class CudaHeldBlocks
{
    private readonly List<CudaBlock> _blocks = [];

    /// <summary>The blocks held.</summary>
    public IReadOnlyList<CudaBlock> All => _blocks;

    public void Add(CudaBlock block)
    {
        block.HeldPlace = _blocks.Count;
        _blocks.Add(block);
    }

    public void Remove(CudaBlock block)
    {
        int at = block.HeldPlace;
        if (at < 0)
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

/// <summary>
/// A graph this backend instantiated (a recorded step's, its caller handed a handle to this: the step's graph slot, or a
/// token loop's), destroyed by its owner or by the dispose, whichever comes first, and knowing its place among the held.
/// </summary>
internal sealed class CudaGraphRecord(IntPtr executable, IntPtr graph)
{
    public readonly IntPtr Executable = executable, Graph = graph;

    /// <summary>Its place among its backend's graphs, −1 once destroyed.</summary>
    public int HeldPlace = -1;
}
