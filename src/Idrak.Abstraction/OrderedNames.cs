// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction;

/// <summary>
/// A read-only table by name: each name once, in the order it was first given, beside its value. It is built from pairs,
/// and a later pair of a name over an earlier one takes the new value and keeps the earlier one's place (as a
/// dictionary's indexer keeps it), so it enumerates as a dictionary filled from the same pairs does. Names compare
/// ordinally and are found by walking the table in order, not hashed: it is made for a handful of names (environment
/// variables, option bags). Immutable.
/// </summary>
/// <typeparam name="TValue">The values' type.</typeparam>
public sealed class OrderedNames<TValue> : IReadOnlyDictionary<string, TValue>
{
    private readonly string[] _names;
    private readonly TValue[] _values;

    /// <summary>The table of <paramref name="pairs"/>, in their order, a later pair of a name over an earlier one.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="pairs"/> or a name in it is null.</exception>
    public OrderedNames(IEnumerable<KeyValuePair<string, TValue>> pairs)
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
                Put(ref names, ref values, ref count, list[i].Key, list[i].Value);
            }
        }
        else
        {
            foreach (var (name, value) in pairs)
            {
                Put(ref names, ref values, ref count, name, value);
            }
        }

        (_names, _values) = Trimmed(names, values, count);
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
            Put(ref names, ref values, ref count, name, value);
        }

        (_names, _values) = Trimmed(names, values, count);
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

    // A pair added in order: a name already there takes the value in its place; the arrays grow when full.
    private static void Put(ref string[] names, ref TValue[] values, ref int count, string name, TValue value)
    {
        ArgumentNullException.ThrowIfNull(name);
        for (int i = 0; i < count; i++)
        {
            if (string.Equals(names[i], name, StringComparison.Ordinal))
            {
                values[i] = value;
                return;
            }
        }

        if (count == names.Length)
        {
            Array.Resize(ref names, Math.Max(4, names.Length * 2));
            Array.Resize(ref values, names.Length);
        }

        names[count] = name;
        values[count++] = value;
    }

    // The arrays cut to the names given (a name given twice, or a count not known before).
    private static (string[] Names, TValue[] Values) Trimmed(string[] names, TValue[] values, int count)
    {
        if (count != names.Length)
        {
            Array.Resize(ref names, count);
            Array.Resize(ref values, count);
        }

        return (names, values);
    }

    // The place of `key` among the names, or -1.
    private int IndexOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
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
