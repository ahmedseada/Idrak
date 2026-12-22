// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

/// <summary>
/// A block of HIP device memory the backend took from the runtime (hipMalloc): its device address, the floats it holds
/// (its size class's, fixed when made), and its place among the backend's blocks (HipDeviceBlocks). A storage holds it
/// while it lives in it (HipStorage.Block), the pool while it is cached.
/// </summary>
internal sealed class HipDeviceBlock(ulong pointer, int capacity)
{
    public readonly ulong Pointer = pointer;
    public readonly int Capacity = capacity;

    /// <summary>Its place in <see cref="HipDeviceBlocks"/> (−1: none).</summary>
    public int HeldPlace = -1;
}

/// <summary>
/// The device blocks a backend holds, in use or cached (what its dispose frees): each knows its place, so a block is added
/// and removed in constant time (the last one moved into a removed one's place), and the dispose walks them once. Not
/// thread-safe: the backend calls it under its pool lock.
/// </summary>
internal sealed class HipDeviceBlocks
{
    private readonly List<HipDeviceBlock> _blocks = [];

    /// <summary>The blocks held.</summary>
    public IReadOnlyList<HipDeviceBlock> All => _blocks;

    public void Add(HipDeviceBlock block)
    {
        block.HeldPlace = _blocks.Count;
        _blocks.Add(block);
    }

    public void Remove(HipDeviceBlock block)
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
