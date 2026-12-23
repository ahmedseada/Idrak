// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Audio;

/// <summary>
/// Values made once and kept for the process (or their owner), by key: a few entries (an FFT plan per size, a filterbank per
/// setting, a kernel per rate pair), walked in order with the key's own equality. Read without a lock (the entries are an
/// array replaced, never changed, when one is added); a value is made outside the lock, so a slow one (a file decoded)
/// holds no other key back, and of two made at once for one key the first kept is everyone's (the other handed to
/// <c>discard</c>: a device tensor's memory given back).
/// </summary>
internal sealed class KeptValues<TKey, TValue>
{
    private readonly Lock _gate = new();
    private (TKey Key, TValue Value)[] _entries = [];

    /// <summary>The value kept for <paramref name="key"/>, made by <paramref name="make"/> the first time.</summary>
    public TValue GetOrAdd(TKey key, Func<TKey, TValue> make, Action<TValue>? discard = null)
    {
        if (Find(Volatile.Read(ref _entries), key, out var kept))
        {
            return kept;
        }

        var made = make(key);
        lock (_gate)
        {
            if (Find(_entries, key, out kept))
            {
                discard?.Invoke(made);
                return kept;
            }

            Volatile.Write(ref _entries, [.. _entries, (key, made)]);
            return made;
        }
    }

    /// <summary>Every value kept, in the order they were added.</summary>
    public IEnumerable<TValue> Values
    {
        get
        {
            foreach (var (_, value) in Volatile.Read(ref _entries))
            {
                yield return value;
            }
        }
    }

    /// <summary>Forgets every value (the caller disposes what needs it).</summary>
    public void Clear()
    {
        lock (_gate)
        {
            Volatile.Write(ref _entries, []);
        }
    }

    private static bool Find((TKey Key, TValue Value)[] entries, TKey key, out TValue value)
    {
        foreach (var entry in entries)
        {
            if (EqualityComparer<TKey>.Default.Equals(entry.Key, key))
            {
                value = entry.Value;
                return true;
            }
        }

        value = default!;
        return false;
    }
}
