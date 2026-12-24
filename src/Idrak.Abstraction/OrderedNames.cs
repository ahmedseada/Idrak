// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction;

/// <summary>
/// A read-only table by name: each name once, in the order it was first given, beside its value. It is built from pairs,
/// and a later pair of a name over an earlier one takes the new value and keeps the earlier one's place and spelling (as a
/// dictionary's indexer keeps it), so it enumerates as a dictionary filled from the same pairs does. Names compare
/// ordinally (<see cref="IgnoringCase"/>: ordinally ignoring case), not hashed: a table of a handful of names
/// (environment variables, option bags) is walked in order; a larger one (names a file chooses) is built by sorting its
/// names and searched by halving them. <see cref="Sorted"/> and <see cref="SortedIgnoringCase"/> keep the names in their
/// order instead, as a sorted dictionary enumerates. Immutable.
/// </summary>
/// <typeparam name="TValue">The values' type.</typeparam>
public sealed class OrderedNames<TValue> : IReadOnlyDictionary<string, TValue>
{
    private readonly string[] _names;
    private readonly TValue[] _values;
    private readonly int[]? _sorted;                                    // the names' places in their order (past NameOrder.WalkedNames), else null
    private readonly bool _ignoreCase;                                  // names compared ordinally ignoring case
    private readonly bool _byName;                                      // the names kept in their order, not as first given
    private readonly bool _halved;                                      // kept in their order, past NameOrder.WalkedNames: halved where they are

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

        (_names, var kept, _sorted) = NameOrder.Built(names, values, count, ignoreCase: false, byName: false, firstWins: false);
        _values = kept!;
    }

    // The table of `pairs` in their order; a name given again keeps its first place and takes the later value, or with
    // `firstWins` keeps its first value.
    internal OrderedNames(IEnumerable<KeyValuePair<string, TValue>> pairs, bool firstWins)
        : this(pairs, ignoreCase: false, byName: false, firstWins)
    {
    }

    private OrderedNames(IEnumerable<KeyValuePair<string, TValue>> pairs, bool ignoreCase, bool byName, bool firstWins)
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

        (_names, var kept, _sorted) = NameOrder.Built(names, values, count, ignoreCase, byName, firstWins);
        (_values, _ignoreCase, _byName, _halved) = (kept!, ignoreCase, byName, byName && _names.Length > NameOrder.WalkedNames);
    }

    // Names already in their ordinal order, each once, and their values: a sorted table as it is.
    private OrderedNames(string[] names, TValue[] values) => (_names, _values, _byName, _halved) = (names, values, true, names.Length > NameOrder.WalkedNames);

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
    /// The table of <paramref name="pairs"/>, names compared ordinally ignoring case: in the order each name is first given,
    /// spelled as first given, with the last value given for it (as a case-ignoring dictionary's indexer keeps them).
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="pairs"/> or a name in it is null.</exception>
    public static OrderedNames<TValue> IgnoringCase(IEnumerable<KeyValuePair<string, TValue>> pairs) => new(pairs, ignoreCase: true, byName: false, firstWins: false);

    /// <summary>The table of <paramref name="pairs"/>, a later pair of a name over an earlier one, in the names' ordinal order (as a sorted dictionary enumerates).</summary>
    /// <exception cref="ArgumentNullException"><paramref name="pairs"/> or a name in it is null.</exception>
    public static OrderedNames<TValue> Sorted(IEnumerable<KeyValuePair<string, TValue>> pairs) => new(pairs, ignoreCase: false, byName: true, firstWins: false);

    /// <summary>
    /// The table of <paramref name="pairs"/>, names compared ordinally ignoring case (each spelled as first given, with its
    /// last value), in the names' order ignoring case.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="pairs"/> or a name in it is null.</exception>
    public static OrderedNames<TValue> SortedIgnoringCase(IEnumerable<KeyValuePair<string, TValue>> pairs) => new(pairs, ignoreCase: true, byName: true, firstWins: false);

    // A sorted table of `names`, already in their ordinal order and each once, and their `values` (both taken as they are).
    internal static OrderedNames<TValue> FromSorted(string[] names, TValue[] values) => new(names, values);

    /// <summary>
    /// A new table: this one's pairs, then <paramref name="over"/>'s over them (a name given again takes the new value and
    /// keeps its place), compared and ordered as this one is.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="over"/> or a name in it is null.</exception>
    public OrderedNames<TValue> With(IEnumerable<KeyValuePair<string, TValue>> over)
    {
        ArgumentNullException.ThrowIfNull(over);
        return new OrderedNames<TValue>(this.Concat(over), _ignoreCase, _byName, firstWins: false);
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

    // A pair added after the others (a name given again is merged by NameOrder.Built); the arrays grow when full.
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

    // The place of `key` among the names, or -1.
    private int IndexOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        return _halved ? NameOrder.IndexOfSorted(_names, _ignoreCase, key) : NameOrder.IndexOf(_names, _sorted, _ignoreCase, key);
    }
}
