// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Training;

/// <summary>
/// Named measures in the order each name was first set, a name set again keeping its place with the new value (as a
/// dictionary's indexer keeps it): what the library's trainers and policies hand out as
/// <see cref="IReadOnlyDictionary{TKey, TValue}"/> (an update's measures, an epoch's metrics, an iteration's means). A
/// handful of names, walked in order (ordinal) rather than hashed. Not safe from several threads while it is filled.
/// </summary>
internal sealed class NamedValues : IReadOnlyDictionary<string, double>
{
    private (string Name, double Value)[] _items;
    private int _count;

    /// <summary>An empty table, room for <paramref name="capacity"/> names.</summary>
    public NamedValues(int capacity = 4) => _items = new (string, double)[Math.Max(1, capacity)];

    /// <summary>A copy of <paramref name="values"/>, in their order.</summary>
    public NamedValues(IReadOnlyDictionary<string, double> values, int room = 0)
        : this(values.Count + room)
    {
        foreach (var (name, value) in values)
        {
            this[name] = value;
        }
    }

    /// <summary>An empty table no one fills: for a call's empty metrics.</summary>
    public static IReadOnlyDictionary<string, double> None { get; } = new NamedValues(1);

    public int Count => _count;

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

    public IEnumerable<double> Values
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
    public double this[string name]
    {
        get => TryGetValue(name, out double value) ? value : throw new KeyNotFoundException($"The given key '{name}' was not present in the dictionary.");
        set
        {
            ArgumentNullException.ThrowIfNull(name);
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
    }

    public bool ContainsKey(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        return IndexOf(key) >= 0;
    }

    public bool TryGetValue(string key, [MaybeNullWhen(false)] out double value)
    {
        ArgumentNullException.ThrowIfNull(key);
        int at = IndexOf(key);
        value = at >= 0 ? _items[at].Value : 0;
        return at >= 0;
    }

    public IEnumerator<KeyValuePair<string, double>> GetEnumerator()
    {
        for (int i = 0; i < _count; i++)
        {
            yield return new KeyValuePair<string, double>(_items[i].Name, _items[i].Value);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    private int IndexOf(string name)
    {
        for (int i = 0; i < _count; i++)
        {
            if (string.Equals(_items[i].Name, name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }
}
