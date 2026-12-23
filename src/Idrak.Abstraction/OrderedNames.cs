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
        var names = new List<string>();
        var values = new List<TValue>();
        foreach (var (name, value) in pairs)
        {
            Put(names, values, name, value);
        }

        (_names, _values) = ([.. names], [.. values]);
    }

    /// <summary>The table of <paramref name="pairs"/>, in their order, a later pair of a name over an earlier one.</summary>
    /// <exception cref="ArgumentNullException">A name in <paramref name="pairs"/> is null.</exception>
    public OrderedNames(params ReadOnlySpan<(string Name, TValue Value)> pairs)
    {
        var names = new List<string>(pairs.Length);
        var values = new List<TValue>(pairs.Length);
        foreach (var (name, value) in pairs)
        {
            Put(names, values, name, value);
        }

        (_names, _values) = ([.. names], [.. values]);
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

    // A pair added in order: a name already there takes the value in its place.
    private static void Put(List<string> names, List<TValue> values, string name, TValue value)
    {
        ArgumentNullException.ThrowIfNull(name);
        for (int i = 0; i < names.Count; i++)
        {
            if (string.Equals(names[i], name, StringComparison.Ordinal))
            {
                values[i] = value;
                return;
            }
        }

        names.Add(name);
        values.Add(value);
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
