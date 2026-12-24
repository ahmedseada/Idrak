// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction;

/// <summary>
/// Values by name that change: in the order each name was first set, a name set again keeping its place and first
/// spelling with the new value (as a dictionary's indexer does), a name removed giving its place up. Names compare
/// ordinally (or ordinally ignoring case) and are found by walking them in order, not hashed: made for a handful (an
/// update's measures, the models an API serves, an app's sections). Not safe from several threads while it changes: a
/// caller that shares one holds a lock around it. For a table that does not change, <see cref="OrderedNames{TValue}"/>.
/// </summary>
/// <typeparam name="TValue">The values' type.</typeparam>
public sealed class NamedValues<TValue> : IReadOnlyDictionary<string, TValue>
{
    private readonly bool _ignoreCase;
    private (string Name, TValue Value)[] _items;                       // one array: a table made per update allocates once
    private int _count;

    /// <summary>An empty table, room for <paramref name="capacity"/> names, names compared ordinally or, <paramref name="ignoreCase"/>, ignoring case.</summary>
    public NamedValues(int capacity = 4, bool ignoreCase = false)
    {
        (_items, _ignoreCase) = (new (string, TValue)[Math.Max(1, capacity)], ignoreCase);
    }

    /// <summary>A copy of <paramref name="values"/>, in their order (ordinal), with room for <paramref name="room"/> names more.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="values"/> is null.</exception>
    public NamedValues(IReadOnlyDictionary<string, TValue> values, int room = 0)
        : this((values ?? throw new ArgumentNullException(nameof(values))).Count + room)
    {
        foreach (var (name, value) in values)
        {
            this[name] = value;
        }
    }

    /// <summary>An empty table no one fills (an epoch's metrics when there are none).</summary>
    public static IReadOnlyDictionary<string, TValue> None { get; } = new NamedValues<TValue>(1);

    /// <summary>The number of names.</summary>
    public int Count => _count;

    /// <summary>The names, in their order.</summary>
    public IEnumerable<string> Keys
    {
        get
        {
            for (int i = 0; i < _count; i++)
            {
                yield return _items[i].Name;
            }
        }
    }

    /// <summary>The values, in their names' order.</summary>
    public IEnumerable<TValue> Values
    {
        get
        {
            for (int i = 0; i < _count; i++)
            {
                yield return _items[i].Value;
            }
        }
    }

    /// <summary>The value of <paramref name="name"/>; set: a new name goes last, a known one keeps its place.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> is null.</exception>
    /// <exception cref="KeyNotFoundException">Read, the table has no such name.</exception>
    public TValue this[string name]
    {
        get => TryGetValue(name, out var value) ? value : throw new KeyNotFoundException($"The given key '{name}' was not present in the dictionary.");
        set => Set(name, value);
    }

    /// <summary>Sets the value of <paramref name="name"/>: in its place when it is there, else added last.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> is null.</exception>
    public void Set(string name, TValue value)
    {
        int at = IndexOf(name);
        if (at >= 0)
        {
            _items[at].Value = value;
            return;
        }

        if (_count == _items.Length)
        {
            Array.Resize(ref _items, _items.Length * 2);
        }

        _items[_count++] = (name, value);
    }

    /// <summary>Removes <paramref name="name"/> (the names after it move up); false when it is not there.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="name"/> is null.</exception>
    public bool Remove(string name)
    {
        int at = IndexOf(name);
        if (at < 0)
        {
            return false;
        }

        _count--;
        Array.Copy(_items, at + 1, _items, at, _count - at);
        _items[_count] = default;                                       // nothing held past the count
        return true;
    }

    /// <summary>Removes every name.</summary>
    public void Clear()
    {
        Array.Clear(_items, 0, _count);
        _count = 0;
    }

    /// <summary>Whether the table has the name <paramref name="key"/>.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="key"/> is null.</exception>
    public bool ContainsKey(string key) => IndexOf(key) >= 0;

    /// <summary>The value of <paramref name="key"/>, when the table has that name.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="key"/> is null.</exception>
    public bool TryGetValue(string key, [MaybeNullWhen(false)] out TValue value)
    {
        int at = IndexOf(key);
        value = at >= 0 ? _items[at].Value : default;
        return at >= 0;
    }

    /// <summary>The pairs, in their order.</summary>
    public IEnumerator<KeyValuePair<string, TValue>> GetEnumerator()
    {
        for (int i = 0; i < _count; i++)
        {
            yield return new KeyValuePair<string, TValue>(_items[i].Name, _items[i].Value);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // The place of `name` among the names, or -1.
    private int IndexOf(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var items = _items;
        int count = _count;
        if (_ignoreCase)
        {
            for (int i = 0; i < count; i++)
            {
                if (string.Equals(items[i].Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    return i;
                }
            }

            return -1;
        }

        for (int i = 0; i < count; i++)
        {
            if (string.Equals(items[i].Name, name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }
}
