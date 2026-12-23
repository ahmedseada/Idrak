// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction;

/// <summary>
/// A read-only table by name: each name once, in the order it was first given, beside its value. It is built from pairs,
/// and a later pair of a name over an earlier one takes the new value and keeps the earlier one's place (as a
/// dictionary's indexer keeps it), so it enumerates as a dictionary filled from the same pairs does. Names compare
/// ordinally, not hashed: a table of a handful of names (environment variables, option bags) is walked in order; a
/// larger one (names a file chooses) is built by sorting its names and searched by halving them. Immutable.
/// </summary>
/// <typeparam name="TValue">The values' type.</typeparam>
public sealed class OrderedNames<TValue> : IReadOnlyDictionary<string, TValue>
{
    // Past this many pairs a table is built by sorting its names, and past this many names searched by halving them.
    private const int WalkedNames = 16;

    private readonly string[] _names;
    private readonly TValue[] _values;
    private readonly int[]? _sorted;                                    // the names' places in ordinal order (past WalkedNames), else null

    /// <summary>The table of <paramref name="pairs"/>, in their order, a later pair of a name over an earlier one.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="pairs"/> or a name in it is null.</exception>
    public OrderedNames(IEnumerable<KeyValuePair<string, TValue>> pairs)
        : this(pairs, firstWins: false)
    {
    }

    /// <summary>The table of <paramref name="pairs"/>, in their order, a later pair of a name over an earlier one.</summary>
    /// <exception cref="ArgumentNullException">A name in <paramref name="pairs"/> is null.</exception>
    public OrderedNames(params ReadOnlySpan<(string Name, TValue Value)> pairs)
    {
        string[] names = pairs.Length == 0 ? [] : new string[pairs.Length];
        TValue[] values = pairs.Length == 0 ? [] : new TValue[pairs.Length];
        int count = 0;
        foreach (var (name, value) in pairs)
        {
            ArgumentNullException.ThrowIfNull(name);
            (names[count], values[count]) = (name, value);
            count++;
        }

        (_names, _values, _sorted) = Built(names, values, count, firstWins: false);
    }

    // The table of `pairs` in their order; a name given again keeps its first place and takes the later value, or with
    // `firstWins` keeps its first value.
    internal OrderedNames(IEnumerable<KeyValuePair<string, TValue>> pairs, bool firstWins)
    {
        ArgumentNullException.ThrowIfNull(pairs);
        int room = pairs.TryGetNonEnumeratedCount(out int known) ? known : 4;
        string[] names = room == 0 ? [] : new string[room];
        TValue[] values = room == 0 ? [] : new TValue[room];
        int count = 0;
        if (pairs is IReadOnlyList<KeyValuePair<string, TValue>> list)
        {
            for (int i = 0; i < list.Count; i++)                         // by index: no enumerator to make
            {
                Add(ref names, ref values, ref count, list[i].Key, list[i].Value);
            }
        }
        else
        {
            foreach (var (name, value) in pairs)
            {
                Add(ref names, ref values, ref count, name, value);
            }
        }

        (_names, _values, _sorted) = Built(names, values, count, firstWins);
    }

    /// <summary>The table with no names.</summary>
    public static OrderedNames<TValue> Empty { get; } = new(Array.Empty<KeyValuePair<string, TValue>>());

    /// <summary>The number of names.</summary>
    public int Count => _names.Length;

    /// <summary>The names, in their order.</summary>
    public IEnumerable<string> Keys
    {
        get
        {
            for (int i = 0; i < _names.Length; i++)
            {
                yield return _names[i];
            }
        }
    }

    /// <summary>The values, in their names' order.</summary>
    public IEnumerable<TValue> Values
    {
        get
        {
            for (int i = 0; i < _values.Length; i++)
            {
                yield return _values[i];
            }
        }
    }

    /// <summary>The value of <paramref name="key"/>.</summary>
    /// <exception cref="KeyNotFoundException">The table has no such name.</exception>
    public TValue this[string key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    /// <summary>
    /// A new table: this one's pairs, then <paramref name="over"/>'s over them, in their order (a name given again takes the
    /// new value and keeps its place).
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="over"/> or a name in it is null.</exception>
    public OrderedNames<TValue> With(IEnumerable<KeyValuePair<string, TValue>> over)
    {
        ArgumentNullException.ThrowIfNull(over);
        return new OrderedNames<TValue>(this.Concat(over));
    }

    /// <summary>Whether the table has the name <paramref name="key"/>.</summary>
    public bool ContainsKey(string key) => IndexOf(key) >= 0;

    /// <summary>The value of <paramref name="key"/>, when the table has that name.</summary>
    public bool TryGetValue(string key, [MaybeNullWhen(false)] out TValue value)
    {
        int at = IndexOf(key);
        if (at < 0)
        {
            value = default;
            return false;
        }

        value = _values[at];
        return true;
    }

    /// <summary>The pairs, in their order.</summary>
    public IEnumerator<KeyValuePair<string, TValue>> GetEnumerator()
    {
        for (int i = 0; i < _names.Length; i++)
        {
            yield return new KeyValuePair<string, TValue>(_names[i], _values[i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // A pair added after the others (a name given again is merged by Built); the arrays grow when full.
    private static void Add(ref string[] names, ref TValue[] values, ref int count, string name, TValue value)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (count == names.Length)
        {
            Array.Resize(ref names, Math.Max(4, names.Length * 2));
            Array.Resize(ref values, names.Length);
        }

        names[count] = name;
        values[count++] = value;
    }

    // The table of the first `count` pairs: each name once at its first place, with its last value (`firstWins`: its
    // first); up to WalkedNames pairs by walking the names kept so far, past it by one stable sort of the pairs by name,
    // which also gives the names' ordinal order for halving.
    private static (string[] Names, TValue[] Values, int[]? Sorted) Built(string[] names, TValue[] values, int count, bool firstWins)
    {
        if (count <= WalkedNames)
        {
            int kept = 0;
            for (int i = 0; i < count; i++)
            {
                int at = -1;
                for (int j = 0; j < kept && at < 0; j++)
                {
                    at = string.Equals(names[j], names[i], StringComparison.Ordinal) ? j : -1;
                }

                if (at >= 0)
                {
                    values[at] = firstWins ? values[at] : values[i];
                }
                else
                {
                    if (kept != i)                                         // a name kept before moves up past a name given twice
                    {
                        (names[kept], values[kept]) = (names[i], values[i]);
                    }

                    kept++;
                }
            }

            return (Trimmed(names, kept), Trimmed(values, kept), null);
        }

        return BuiltBySorting(names, values, count, firstWins);
    }

    // Built's way past WalkedNames pairs: one stable sort of the pairs by name (its own method, so a handful's build
    // makes no comparison).
    private static (string[] Names, TValue[] Values, int[]? Sorted) BuiltBySorting(string[] names, TValue[] values, int count, bool firstWins)
    {
        var order = new int[count];
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }

        var ordered = names;
        Array.Sort(order, (a, b) => string.CompareOrdinal(ordered[a], ordered[b]) is var c && c != 0 ? c : a.CompareTo(b));

        // Each run of one name (its places ascending): its first place keeps the run's last value, or its first; the others go.
        var first = new int[count];
        int distinct = 0;
        for (int r = 0; r < count;)
        {
            int start = r, at = order[r];
            while (r + 1 < count && string.Equals(names[order[r + 1]], names[at], StringComparison.Ordinal))
            {
                r++;
            }

            values[at] = firstWins ? values[at] : values[order[r]];
            for (int j = start; j <= r; j++)
            {
                first[order[j]] = at;
            }

            order[distinct++] = at;                                    // the runs' first places, in the names' order
            r++;
        }

        // The kept places closed up in their order, and the names' order in the closed places.
        var place = new int[count];
        int keptNames = 0;
        for (int i = 0; i < count; i++)
        {
            if (first[i] == i)
            {
                place[i] = keptNames;
                (names[keptNames], values[keptNames]) = (names[i], values[i]);
                keptNames++;
            }
        }

        var sorted = new int[distinct];
        for (int j = 0; j < distinct; j++)
        {
            sorted[j] = place[order[j]];
        }

        return (Trimmed(names, keptNames), Trimmed(values, keptNames), keptNames > WalkedNames ? sorted : null);
    }

    // An array cut to its first `count` items (a name given twice, or a count not known before).
    private static T[] Trimmed<T>(T[] items, int count)
    {
        if (count != items.Length)
        {
            Array.Resize(ref items, count);
        }

        return items;
    }

    // The place of `key` among the names, or -1.
    private int IndexOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        if (_sorted is { } sorted)
        {
            int low = 0, high = sorted.Length - 1;
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int c = string.CompareOrdinal(_names[sorted[middle]], key);
                if (c == 0)
                {
                    return sorted[middle];
                }

                (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
            }

            return -1;
        }

        for (int i = 0; i < _names.Length; i++)
        {
            if (string.Equals(_names[i], key, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }
}
