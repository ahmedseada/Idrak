// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Gpu.Hip;

/// <summary>
/// A set of a HIP backend's storages kept as a list walked in order, each member holding its own place in it (a field of
/// HipStorage for each set, <see cref="Which"/>): adding, removing and asking take that place, never a search; a removal
/// moves the last member into the gap. Guarded by its backend's pool lock.
/// </summary>
internal sealed class HipStorageSet(int which) : IEnumerable<HipStorage>
{
    /// <summary>The cold storages in device memory (candidates to move out), those away in system memory, those with a background copy under way, and the lookup tables still in device memory.</summary>
    public const int Cold = 0, Away = 1, Prefetched = 2, Tables = 3;

    private readonly List<HipStorage> _members = [];

    /// <summary>Which of a storage's places this set keeps.</summary>
    public int Which { get; } = which;

    /// <summary>Its members.</summary>
    public int Members => _members.Count;

    // The storage's own place in this set (−1: not a member).
    private ref int Place(HipStorage storage)
    {
        if (Which == Cold)
        {
            return ref storage.ColdPlace;
        }

        if (Which == Away)
        {
            return ref storage.AwayPlace;
        }

        return ref Which == Prefetched ? ref storage.PrefetchPlace : ref storage.TablePlace;
    }

    /// <summary>Whether <paramref name="storage"/> is a member (its own place read).</summary>
    public bool Holds(HipStorage storage) => Place(storage) >= 0;

    /// <summary>Adds <paramref name="storage"/>; false where it is a member already.</summary>
    public bool Add(HipStorage storage)
    {
        ref int place = ref Place(storage);
        if (place >= 0)
        {
            return false;
        }

        place = _members.Count;
        _members.Add(storage);
        return true;
    }

    /// <summary>Removes <paramref name="storage"/>; false where it is no member.</summary>
    public bool Remove(HipStorage storage)
    {
        ref int place = ref Place(storage);
        int at = place;
        if (at < 0)
        {
            return false;
        }

        var last = _members[^1];
        _members[at] = last;
        Place(last) = at;
        _members.RemoveAt(_members.Count - 1);
        place = -1;
        return true;
    }

    /// <summary>Empties the set.</summary>
    public void Clear()
    {
        foreach (var storage in _members)
        {
            Place(storage) = -1;
        }

        _members.Clear();
    }

    public IEnumerator<HipStorage> GetEnumerator() => _members.GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
