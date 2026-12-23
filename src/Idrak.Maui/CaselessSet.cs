// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Maui;

/// <summary>
/// A set of names, case ignored (ordinal), walked in the order they were added: for a handful (the features turned off),
/// found by walking, not hashed.
/// </summary>
internal sealed class CaselessSet : ISet<string>
{
    private readonly List<string> _names = [];

    /// <summary>An empty set.</summary>
    public CaselessSet()
    {
    }

    /// <summary>The set of <paramref name="names"/>, each once (its first spelling), in their order.</summary>
    public CaselessSet(IEnumerable<string> names) => UnionWith(names);

    public int Count => _names.Count;

    public bool IsReadOnly => false;

    public bool Contains(string item) => IndexOf(item) >= 0;

    public bool Add(string item)
    {
        ArgumentNullException.ThrowIfNull(item);
        if (IndexOf(item) >= 0)
        {
            return false;
        }

        _names.Add(item);
        return true;
    }

    void ICollection<string>.Add(string item) => Add(item);

    public bool Remove(string item)
    {
        int at = IndexOf(item);
        if (at >= 0)
        {
            _names.RemoveAt(at);
        }

        return at >= 0;
    }

    public void Clear() => _names.Clear();

    public void CopyTo(string[] array, int arrayIndex) => _names.CopyTo(array, arrayIndex);

    public void UnionWith(IEnumerable<string> other)
    {
        ArgumentNullException.ThrowIfNull(other);
        foreach (string name in other)
        {
            Add(name);
        }
    }

    public void ExceptWith(IEnumerable<string> other)
    {
        ArgumentNullException.ThrowIfNull(other);
        foreach (string name in other)
        {
            Remove(name);
        }
    }

    public void IntersectWith(IEnumerable<string> other)
    {
        var kept = Of(other);
        _names.RemoveAll(n => !kept.Contains(n));
    }

    public void SymmetricExceptWith(IEnumerable<string> other)
    {
        foreach (string name in Of(other)._names)
        {
            if (!Remove(name))
            {
                _names.Add(name);
            }
        }
    }

    public bool IsSubsetOf(IEnumerable<string> other)
    {
        var them = Of(other);
        return _names.TrueForAll(them.Contains);
    }

    public bool IsSupersetOf(IEnumerable<string> other) => Of(other)._names.TrueForAll(Contains);

    public bool IsProperSubsetOf(IEnumerable<string> other)
    {
        var them = Of(other);
        return _names.TrueForAll(them.Contains) && them.Count > Count;
    }

    public bool IsProperSupersetOf(IEnumerable<string> other)
    {
        var them = Of(other);
        return them._names.TrueForAll(Contains) && Count > them.Count;
    }

    public bool Overlaps(IEnumerable<string> other) => Of(other)._names.Exists(Contains);

    public bool SetEquals(IEnumerable<string> other)
    {
        var them = Of(other);
        return them.Count == Count && them._names.TrueForAll(Contains);
    }

    public IEnumerator<string> GetEnumerator() => _names.GetEnumerator();

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

    // The other collection's names, each once, case ignored.
    private static CaselessSet Of(IEnumerable<string> other)
    {
        ArgumentNullException.ThrowIfNull(other);
        return other as CaselessSet ?? new CaselessSet(other);
    }

    private int IndexOf(string item)
    {
        for (int i = 0; i < _names.Count; i++)
        {
            if (string.Equals(_names[i], item, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }
}
