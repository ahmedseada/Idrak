// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Networking.Abstractions;

/// <summary>
/// Values by peer rank and tag, without a table. Each peer has a small array of (tag, value) pairs (a peer carries a few
/// tags), read without a lock and walked in order. A value is added under the table's lock as a new array for its peer, so
/// a reader sees the old array or the new one, never a half-written one. A value is made once: two threads asking for one
/// at once get the same.
/// </summary>
internal sealed class PeerTable<T>(int peers) where T : class
{
    private readonly (int Tag, T Value)[]?[] _byPeer = new (int, T)[]?[peers];
    private readonly Lock _gate = new();

    /// <summary>The value of <paramref name="tag"/> for <paramref name="peer"/>, or null.</summary>
    public T? Find(int peer, int tag) => Find(Volatile.Read(ref _byPeer[peer]), tag);

    /// <summary>The value of <paramref name="tag"/> for <paramref name="peer"/>: the one made already, else <paramref name="make"/>'s, kept.</summary>
    public T GetOrAdd<TState>(int peer, int tag, Func<int, TState, T> make, TState state)
    {
        ref var values = ref _byPeer[peer];
        if (Find(Volatile.Read(ref values), tag) is { } found)
        {
            return found;
        }

        lock (_gate)
        {
            var current = values;
            if (Find(current, tag) is { } made)
            {
                return made;
            }

            var value = make(peer, state);
            Volatile.Write(ref values, [.. current ?? [], (tag, value)]);
            return value;
        }
    }

    /// <summary>Every value made so far, with its peer, peer by peer.</summary>
    public IEnumerable<(int Peer, T Value)> All()
    {
        for (int peer = 0; peer < _byPeer.Length; peer++)
        {
            foreach (var (_, value) in Volatile.Read(ref _byPeer[peer]) ?? [])
            {
                yield return (peer, value);
            }
        }
    }

    /// <summary>Every value made so far for <paramref name="peer"/>.</summary>
    public IEnumerable<T> Of(int peer)
    {
        foreach (var (_, value) in Volatile.Read(ref _byPeer[peer]) ?? [])
        {
            yield return value;
        }
    }

    private static T? Find((int Tag, T Value)[]? values, int tag)
    {
        foreach (var (t, value) in values ?? [])
        {
            if (t == tag)
            {
                return value;
            }
        }

        return null;
    }
}
