// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Idrak.Maui;

/// <summary>
/// Values by name, walked in the order first given (a later value of a name takes the earlier one's place and keeps its
/// first spelling, as a dictionary does), names compared by the given comparer: for the app's handfuls (sections and
/// pages by name, the models' hosts, the stores held in memory). Not safe for concurrent use: a caller that shares one
/// holds a lock around it.
/// </summary>
internal sealed class NamedList<T>(StringComparer comparer) : IReadOnlyDictionary<string, T>
{
    private readonly List<KeyValuePair<string, T>> _pairs = [];

    public int Count => _pairs.Count;

    public IEnumerable<string> Keys => _pairs.Select(p => p.Key);

    public IEnumerable<T> Values => _pairs.Select(p => p.Value);

    public T this[string key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    public bool ContainsKey(string key) => IndexOf(key) >= 0;

    public bool TryGetValue(string key, [MaybeNullWhen(false)] out T value)
    {
        int at = IndexOf(key);
        value = at >= 0 ? _pairs[at].Value : default;
        return at >= 0;
    }

    /// <summary>Sets the value of <paramref name="key"/>: in its place when it is there, else added last.</summary>
    public void Set(string key, T value)
    {
        int at = IndexOf(key);
        if (at >= 0)
        {
            _pairs[at] = new(_pairs[at].Key, value);
        }
        else
        {
            _pairs.Add(new(key, value));
        }
    }

    /// <summary>Removes <paramref name="key"/>; false when it is not there.</summary>
    public bool Remove(string key)
    {
        int at = IndexOf(key);
        if (at >= 0)
        {
            _pairs.RemoveAt(at);
        }

        return at >= 0;
    }

    public void Clear() => _pairs.Clear();

    public IEnumerator<KeyValuePair<string, T>> GetEnumerator() => _pairs.GetEnumerator();

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

    private int IndexOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        for (int i = 0; i < _pairs.Count; i++)
        {
            if (comparer.Equals(_pairs[i].Key, key))
            {
                return i;
            }
        }

        return -1;
    }
}
