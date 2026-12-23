// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Audio.Abstractions;

// A copy of Idrak.Abstraction's internal CaselessNames (its internals are not visible to this package), for the audio
// pipeline's steps: the same table, a candidate to share later.

/// <summary>
/// A read-only table of text options by name, names compared ignoring case (ordinal): each name once, spelled as first
/// given, with the last value given for it (as a dictionary's indexer keeps a key and replaces its value), in the order
/// first given (<see cref="InOrder"/>) or sorted by name (<see cref="Sorted"/>, as a sorted dictionary enumerates). Not
/// hashed: a handful of names is walked; more (names a file or a command line chooses) are built by sorting them and
/// searched by halving. Immutable.
/// </summary>
internal sealed class CaselessNames : IReadOnlyDictionary<string, string>
{
    // Past this many pairs a table is built by sorting its names, and past this many names searched by halving them.
    private const int WalkedNames = 16;

    private readonly string[] _names;
    private readonly string[] _values;
    private readonly int[]? _sorted;                                    // the names' places in their order ignoring case, else null
    private readonly bool _byName;                                      // the names are in that order already

    private CaselessNames(string[] names, string[] values, int[]? sorted, bool byName) => (_names, _values, _sorted, _byName) = (names, values, sorted, byName);

    /// <summary>The table with no names.</summary>
    public static CaselessNames Empty { get; } = new([], [], null, byName: true);

    /// <summary>The number of names.</summary>
    public int Count => _names.Length;

    /// <summary>The names, in the table's order.</summary>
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
    public IEnumerable<string> Values
    {
        get
        {
            for (int i = 0; i < _values.Length; i++)
            {
                yield return _values[i];
            }
        }
    }

    /// <summary>The value of <paramref name="key"/> (ignoring case).</summary>
    /// <exception cref="KeyNotFoundException">The table has no such name.</exception>
    public string this[string key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    /// <summary>The table of <paramref name="pairs"/> (names not null), in the order each name is first given.</summary>
    public static CaselessNames InOrder(IReadOnlyList<KeyValuePair<string, string>> pairs) => Of(pairs, byName: false);

    /// <summary>The table of <paramref name="pairs"/> (names not null), sorted by name ignoring case.</summary>
    public static CaselessNames Sorted(IReadOnlyList<KeyValuePair<string, string>> pairs) => Of(pairs, byName: true);

    /// <summary>Whether the table has the name <paramref name="key"/> (ignoring case).</summary>
    public bool ContainsKey(string key) => IndexOf(key) >= 0;

    /// <summary>The value of <paramref name="key"/> (ignoring case), when the table has that name.</summary>
    public bool TryGetValue(string key, [MaybeNullWhen(false)] out string value)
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

    /// <summary>The pairs, in the table's order.</summary>
    public IEnumerator<KeyValuePair<string, string>> GetEnumerator()
    {
        for (int i = 0; i < _names.Length; i++)
        {
            yield return new KeyValuePair<string, string>(_names[i], _values[i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // Each name once at its first place (its first spelling, its last value); then, `byName`, the names in their order.
    private static CaselessNames Of(IReadOnlyList<KeyValuePair<string, string>> pairs, bool byName)
    {
        ArgumentNullException.ThrowIfNull(pairs);
        int count = pairs.Count;
        if (count == 0)
        {
            return Empty;
        }

        var names = new string[count];
        var values = new string[count];
        for (int i = 0; i < count; i++)
        {
            (names[i], values[i]) = (pairs[i].Key ?? throw new ArgumentNullException(nameof(pairs), $"Pair {i} has no name."), pairs[i].Value);
        }

        if (count <= WalkedNames)
        {
            int kept = 0;
            for (int i = 0; i < count; i++)
            {
                int at = -1;
                for (int j = 0; j < kept && at < 0; j++)
                {
                    at = string.Equals(names[j], names[i], StringComparison.OrdinalIgnoreCase) ? j : -1;
                }

                if (at >= 0)
                {
                    values[at] = values[i];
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

            (names, values) = (Trimmed(names, kept), Trimmed(values, kept));
            for (int i = 1; byName && i < names.Length; i++)               // by insertion (unique ignoring case: the names' order)
            {
                var (name, value) = (names[i], values[i]);
                int j = i - 1;
                for (; j >= 0 && string.Compare(names[j], name, StringComparison.OrdinalIgnoreCase) > 0; j--)
                {
                    (names[j + 1], values[j + 1]) = (names[j], values[j]);
                }

                (names[j + 1], values[j + 1]) = (name, value);
            }

            return new CaselessNames(names, values, null, byName);
        }

        return BuiltBySorting(names, values, count, byName);
    }

    // Of's way past WalkedNames pairs: one stable sort of the pairs by name (its own method, so a handful's build makes
    // no comparison).
    private static CaselessNames BuiltBySorting(string[] names, string[] values, int count, bool byName)
    {
        var order = new int[count];
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) => string.Compare(names[a], names[b], StringComparison.OrdinalIgnoreCase) is var c && c != 0 ? c : a.CompareTo(b));

        // Each run of one name (its places ascending): its first place keeps the run's last value; the others go.
        var first = new int[count];
        int distinct = 0;
        for (int r = 0; r < count;)
        {
            int start = r, at = order[r];
            while (r + 1 < count && string.Equals(names[order[r + 1]], names[at], StringComparison.OrdinalIgnoreCase))
            {
                r++;
            }

            values[at] = values[order[r]];
            for (int j = start; j <= r; j++)
            {
                first[order[j]] = at;
            }

            order[distinct++] = at;                                    // the runs' first places, in the names' order
            r++;
        }

        if (byName)
        {
            var sortedNames = new string[distinct];
            var sortedValues = new string[distinct];
            for (int j = 0; j < distinct; j++)
            {
                (sortedNames[j], sortedValues[j]) = (names[order[j]], values[order[j]]);
            }

            return new CaselessNames(sortedNames, sortedValues, null, byName: true);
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

        return new CaselessNames(Trimmed(names, keptNames), Trimmed(values, keptNames), keptNames > WalkedNames ? sorted : null, byName: false);
    }

    // An array cut to its first `count` items.
    private static T[] Trimmed<T>(T[] items, int count)
    {
        if (count != items.Length)
        {
            Array.Resize(ref items, count);
        }

        return items;
    }

    // The place of `key` among the names (ignoring case), or -1.
    private int IndexOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        if (_byName && _names.Length > WalkedNames || _sorted is not null)
        {
            int low = 0, high = _names.Length - 1;
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int at = _sorted is { } sorted ? sorted[middle] : middle;
                int c = string.Compare(_names[at], key, StringComparison.OrdinalIgnoreCase);
                if (c == 0)
                {
                    return at;
                }

                (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
            }

            return -1;
        }

        for (int i = 0; i < _names.Length; i++)
        {
            if (string.Equals(_names[i], key, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }
}
