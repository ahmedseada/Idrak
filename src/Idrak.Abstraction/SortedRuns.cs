// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

/// <summary>
/// A growing set of keys found without hashing them, for "each once" over as many keys as a file or a folder chooses: the
/// keys are kept in sorted runs whose lengths are distinct powers of two, a new key merged in as a binary counter carries
/// (each key moves a logarithmic number of times), and a key is found by halving each run. Keys are ordered by a comparer
/// and, where it ties, told apart by a test of their own when one is given (so keys ordered by an identity hash are told
/// apart by reference); without one, keys it ties are the same key. <see cref="SortedRuns{TKey, TValue}"/> keeps values
/// beside them, in the order first added. Not safe from several threads.
/// </summary>
/// <typeparam name="TKey">The keys' type.</typeparam>
public sealed class SortedRuns<TKey>
{
    private readonly IComparer<TKey> _order;
    private readonly Func<TKey, TKey, bool>? _same;
    private readonly List<TKey[]?> _runs = [];                         // run r: 2^r keys in order, or none
    private readonly List<int[]?>? _places;                            // each run's keys' places in the order added (a table of values), else null

    /// <summary>An empty set, keys ordered by <paramref name="order"/>; where it ties, the same key when <paramref name="same"/> says so (null: always).</summary>
    /// <param name="order">The keys' order.</param>
    /// <param name="same">Whether two keys the order ties are the same key; null when the order ties only the same key.</param>
    public SortedRuns(IComparer<TKey> order, Func<TKey, TKey, bool>? same = null)
        : this(order, same, places: false)
    {
    }

    // `places`: each key's place in the order added kept beside it (SortedRuns<TKey, TValue>'s values are found by it).
    internal SortedRuns(IComparer<TKey> order, Func<TKey, TKey, bool>? same, bool places)
    {
        _order = order ?? throw new ArgumentNullException(nameof(order));
        _same = same;
        _places = places ? [] : null;
    }

    /// <summary>How many keys it holds.</summary>
    public int Count { get; private set; }

    /// <summary>Whether it holds <paramref name="key"/>.</summary>
    public bool Contains(TKey key) => IndexOf(key) >= 0;

    /// <summary>Adds <paramref name="key"/>; false (nothing changed) when it holds the key already.</summary>
    public bool Add(TKey key)
    {
        if (IndexOf(key) >= 0)
        {
            return false;
        }

        Append(key);
        return true;
    }

    // The place (in the order added) of `key` (0 where no places are kept), or -1 when it is not held.
    internal int IndexOf(TKey key)
    {
        var order = _order;
        if (_same is not { } same)
        {
            for (int r = 0; r < _runs.Count; r++)
            {
                if (_runs[r] is { } run && Array.BinarySearch(run, key, order) is int found and >= 0)   // a key the order ties is the key
                {
                    return _places is null ? 0 : _places[r]![found];
                }
            }

            return -1;
        }

        for (int r = 0; r < _runs.Count; r++)
        {
            if (_runs[r] is not { } keys)
            {
                continue;
            }

            int low = 0, high = keys.Length;                            // the first key not below it, then those it ties
            while (low < high)
            {
                int middle = (int)((uint)(low + high) >> 1);
                if (order.Compare(keys[middle], key) < 0)
                {
                    low = middle + 1;
                }
                else
                {
                    high = middle;
                }
            }

            for (int i = low; i < keys.Length && order.Compare(keys[i], key) == 0; i++)
            {
                if (same(keys[i], key))
                {
                    return _places is null ? 0 : _places[r]![i];
                }
            }
        }

        return -1;
    }

    // Adds `key` (not held): its place is the count before it.
    internal void Append(TKey key)
    {
        TKey[] carry = [key];
        int[]? places = _places is null ? null : [Count];
        Count++;
        for (int level = 0; ; level++)
        {
            if (level == _runs.Count)
            {
                _runs.Add(carry);
                _places?.Add(places);
                return;
            }

            if (_runs[level] is not { } run)
            {
                _runs[level] = carry;
                if (_places is not null)
                {
                    _places[level] = places;
                }

                return;
            }

            if (_places is null)
            {
                carry = Merge(run, carry);
            }
            else
            {
                (carry, places) = Merge(run, _places[level]!, carry, places!);
                _places[level] = null;
            }

            _runs[level] = null;
        }
    }

    // Two runs of a set as one, by the order (a set's keys are each once).
    private TKey[] Merge(TKey[] a, TKey[] b)
    {
        var keys = new TKey[a.Length + b.Length];
        int i = 0, j = 0, k = 0;
        while (i < a.Length && j < b.Length)
        {
            keys[k++] = _order.Compare(a[i], b[j]) <= 0 ? a[i++] : b[j++];
        }

        while (i < a.Length)
        {
            keys[k++] = a[i++];
        }

        while (j < b.Length)
        {
            keys[k++] = b[j++];
        }

        return keys;
    }

    // Two runs and their places as one: by the order, keys it ties in the order added.
    private (TKey[] Keys, int[] Places) Merge(TKey[] a, int[] aAt, TKey[] b, int[] bAt)
    {
        var keys = new TKey[a.Length + b.Length];
        var at = new int[keys.Length];
        int i = 0, j = 0, k = 0;
        while (i < a.Length && j < b.Length)
        {
            int c = _order.Compare(a[i], b[j]);
            if (c < 0 || (c == 0 && aAt[i] < bAt[j]))
            {
                (keys[k], at[k]) = (a[i], aAt[i]);
                i++;
            }
            else
            {
                (keys[k], at[k]) = (b[j], bAt[j]);
                j++;
            }

            k++;
        }

        for (; i < a.Length; i++, k++)
        {
            (keys[k], at[k]) = (a[i], aAt[i]);
        }

        for (; j < b.Length; j++, k++)
        {
            (keys[k], at[k]) = (b[j], bAt[j]);
        }

        return (keys, at);
    }
}

/// <summary>
/// Values by key on a <see cref="SortedRuns{TKey}"/>: found without hashing, a new key added last, the pairs enumerated in
/// the order the keys were first added (as a dictionary with no removals enumerates them). Not safe from several threads.
/// </summary>
/// <typeparam name="TKey">The keys' type.</typeparam>
/// <typeparam name="TValue">The values' type.</typeparam>
/// <param name="order">The keys' order.</param>
/// <param name="same">Whether two keys the order ties are the same key; null when the order ties only the same key.</param>
public sealed class SortedRuns<TKey, TValue>(IComparer<TKey> order, Func<TKey, TKey, bool>? same = null)
{
    private readonly SortedRuns<TKey> _index = new(order, same, places: true);
    private readonly List<TKey> _keys = [];
    private readonly List<TValue> _values = [];

    /// <summary>How many keys it holds.</summary>
    public int Count => _keys.Count;

    /// <summary>The keys and their values, in the order the keys were first added.</summary>
    public IEnumerable<(TKey Key, TValue Value)> Pairs
    {
        get
        {
            for (int i = 0; i < _values.Count; i++)
            {
                yield return (_keys[i], _values[i]);
            }
        }
    }

    /// <summary>Whether it holds <paramref name="key"/>.</summary>
    public bool ContainsKey(TKey key) => _index.IndexOf(key) >= 0;

    /// <summary>The value of <paramref name="key"/>, when it holds the key.</summary>
    public bool TryGetValue(TKey key, out TValue value)
    {
        int at = _index.IndexOf(key);
        value = at >= 0 ? _values[at] : default!;
        return at >= 0;
    }

    /// <summary>The value of <paramref name="key"/>, or the default when it holds none.</summary>
    public TValue? GetValueOrDefault(TKey key) => _index.IndexOf(key) is int at && at >= 0 ? _values[at] : default;

    /// <summary>Sets the value of <paramref name="key"/>: in its place when it holds it, else added last.</summary>
    public void Set(TKey key, TValue value)
    {
        int at = _index.IndexOf(key);
        if (at >= 0)
        {
            _values[at] = value;
        }
        else
        {
            _index.Append(key);
            _keys.Add(key);
            _values.Add(value);
        }
    }

    /// <summary>Adds <paramref name="key"/> with <paramref name="value"/>; false (nothing changed) when it holds the key.</summary>
    public bool Add(TKey key, TValue value)
    {
        if (_index.IndexOf(key) >= 0)
        {
            return false;
        }

        _index.Append(key);
        _keys.Add(key);
        _values.Add(value);
        return true;
    }
}

/// <summary>The orders <see cref="SortedRuns{TKey}"/> and <see cref="SortedRuns{TKey, TValue}"/> commonly keep their keys in.</summary>
public static class SortedRuns
{
    /// <summary>Values by keys told apart by reference, ordered by their identity hash.</summary>
    /// <typeparam name="TKey">The keys' type.</typeparam>
    /// <typeparam name="TValue">The values' type.</typeparam>
    public static SortedRuns<TKey, TValue> ByReference<TKey, TValue>()
        where TKey : class => new(IdentityOrder<TKey>.Instance, ReferenceEquals);

    /// <summary>Values by name, names compared by <paramref name="comparer"/> (null: ordinal).</summary>
    /// <typeparam name="TValue">The values' type.</typeparam>
    /// <param name="comparer">How names compare.</param>
    public static SortedRuns<string, TValue> ByName<TValue>(StringComparer? comparer = null) => new(comparer ?? StringComparer.Ordinal);

    /// <summary>A set of names compared by <paramref name="comparer"/> (null: ordinal).</summary>
    /// <param name="comparer">How names compare.</param>
    public static SortedRuns<string> Names(StringComparer? comparer = null) => new(comparer ?? StringComparer.Ordinal);

    // Objects by their identity hash (ties told apart by reference).
    private sealed class IdentityOrder<T> : IComparer<T>
        where T : class
    {
        public static readonly IdentityOrder<T> Instance = new();

        public int Compare(T? x, T? y) => RuntimeHelpers.GetHashCode(x).CompareTo(RuntimeHelpers.GetHashCode(y));
    }
}
