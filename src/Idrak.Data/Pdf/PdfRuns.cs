// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Data.Pdf;

/// <summary>
/// Values by key, found without hashing the keys: in sorted runs whose lengths are distinct powers of two, a new key merged
/// in as a binary counter carries (each key moves a logarithmic number of times), a key found by halving each run; also
/// kept in the order first added, as a dictionary with no removals enumerates them. For the tables a file chooses the size
/// of. Keys are ordered by a comparison and told apart, where it ties, by a test of their own. Not safe from several threads.
/// </summary>
internal sealed class PdfRuns<TKey, TValue>(Comparison<TKey> order, Func<TKey, TKey, bool> same)
{
    private readonly List<(TKey Key, int At)[]?> _runs = [];
    private readonly List<TKey> _keys = [];
    private readonly List<TValue> _values = [];

    /// <summary>How many keys it holds.</summary>
    public int Count => _keys.Count;

    /// <summary>The keys and their values, in the order the keys were first added.</summary>
    public IEnumerable<(TKey Key, TValue Value)> Pairs
    {
        get
        {
            for (int i = 0; i < _keys.Count; i++)
            {
                yield return (_keys[i], _values[i]);
            }
        }
    }

    public bool ContainsKey(TKey key) => Find(key) >= 0;

    public bool TryGetValue(TKey key, out TValue value)
    {
        int at = Find(key);
        value = at >= 0 ? _values[at] : default!;
        return at >= 0;
    }

    /// <summary>The value of <paramref name="key"/>, or the default when it holds none.</summary>
    public TValue? GetValueOrDefault(TKey key) => Find(key) is int at && at >= 0 ? _values[at] : default;

    /// <summary>Sets the value of <paramref name="key"/>: in its place when it holds it, else added last.</summary>
    public void Set(TKey key, TValue value)
    {
        int at = Find(key);
        if (at >= 0)
        {
            _values[at] = value;
        }
        else
        {
            Append(key, value);
        }
    }

    /// <summary>Adds <paramref name="key"/> with <paramref name="value"/>; false (nothing changed) when it holds the key.</summary>
    public bool Add(TKey key, TValue value)
    {
        if (Find(key) >= 0)
        {
            return false;
        }

        Append(key, value);
        return true;
    }

    private void Append(TKey key, TValue value)
    {
        int at = _keys.Count;
        _keys.Add(key);
        _values.Add(value);
        (TKey Key, int At)[] carry = [(key, at)];
        for (int level = 0; ; level++)
        {
            if (level == _runs.Count)
            {
                _runs.Add(carry);
                return;
            }

            if (_runs[level] is not { } run)
            {
                _runs[level] = carry;
                return;
            }

            carry = Merge(run, carry);
            _runs[level] = null;
        }
    }

    // The place (in the order added) of `key`, or -1.
    private int Find(TKey key)
    {
        foreach (var run in _runs)
        {
            if (run is null)
            {
                continue;
            }

            int low = 0, high = run.Length;
            while (low < high)
            {
                int middle = (low + high) >>> 1;
                if (order(run[middle].Key, key) < 0)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }

            for (int i = low; i < run.Length && order(run[i].Key, key) == 0; i++)
            {
                if (same(run[i].Key, key))
                {
                    return run[i].At;
                }
            }
        }

        return -1;
    }

    private (TKey Key, int At)[] Merge((TKey Key, int At)[] a, (TKey Key, int At)[] b)
    {
        var merged = new (TKey Key, int At)[a.Length + b.Length];
        int i = 0, j = 0, k = 0;
        while (i < a.Length && j < b.Length)
        {
            int c = order(a[i].Key, b[j].Key);
            merged[k++] = c < 0 || (c == 0 && a[i].At < b[j].At) ? a[i++] : b[j++];
        }

        while (i < a.Length)
        {
            merged[k++] = a[i++];
        }

        while (j < b.Length)
        {
            merged[k++] = b[j++];
        }

        return merged;
    }
}

/// <summary>The orders <see cref="PdfRuns{TKey, TValue}"/> keeps its keys in.</summary>
internal static class PdfRuns
{
    /// <summary>Keys told apart by reference, ordered by their identity hash.</summary>
    public static PdfRuns<TKey, TValue> ByReference<TKey, TValue>() where TKey : class =>
        new((a, b) => RuntimeHelpers.GetHashCode(a).CompareTo(RuntimeHelpers.GetHashCode(b)), ReferenceEquals);

    /// <summary>Names, ordinal.</summary>
    public static PdfRuns<string, TValue> ByName<TValue>() => new(string.CompareOrdinal, (a, b) => string.Equals(a, b, StringComparison.Ordinal));
}
