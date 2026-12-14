// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// A set of a backend's storages kept as a list walked in order, each member holding its own place in it
/// (CudaStorage.SetPlaces at the set's <see cref="Which"/>): adding, removing and asking take that place, never a search;
/// a removal moves the last member into the gap. Guarded by its backend's pool lock.
/// </summary>
internal sealed class CudaStorageSet(int which) : IEnumerable<CudaStorage>
{
    /// <summary>The cold storages (candidates to move out), those away in system memory, the lookup tables, the prefetched.</summary>
    public const int Cold = 0, Away = 1, Tables = 2, Prefetched = 3, Count = 4;

    private readonly List<CudaStorage> _members = [];

    /// <summary>The set's place in each storage's SetPlaces.</summary>
    public int Which { get; } = which;

    /// <summary>Its members.</summary>
    public int Members => _members.Count;

    /// <summary>Whether <paramref name="storage"/> is a member (its own place read).</summary>
    public bool Holds(CudaStorage storage) => storage.SetPlaces[Which] >= 0;

    /// <summary>Adds <paramref name="storage"/>; false where it is a member already.</summary>
    public bool Add(CudaStorage storage)
    {
        if (Holds(storage))
        {
            return false;
        }

        storage.SetPlaces[Which] = _members.Count;
        _members.Add(storage);
        return true;
    }

    /// <summary>Removes <paramref name="storage"/>; false where it is no member.</summary>
    public bool Remove(CudaStorage storage)
    {
        int at = storage.SetPlaces[Which];
        if (at < 0)
        {
            return false;
        }

        var last = _members[^1];
        _members[at] = last;
        last.SetPlaces[Which] = at;
        _members.RemoveAt(_members.Count - 1);
        storage.SetPlaces[Which] = -1;
        return true;
    }

    /// <summary>Empties the set.</summary>
    public void Clear()
    {
        foreach (var storage in _members)
        {
            storage.SetPlaces[Which] = -1;
        }

        _members.Clear();
    }

    public IEnumerator<CudaStorage> GetEnumerator() => _members.GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
