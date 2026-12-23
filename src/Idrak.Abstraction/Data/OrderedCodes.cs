// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A read-only table by code point (a font map's letters, characters, marks and aliases): each code once, in the order it
/// was first given, beside its value; a later pair of a code over an earlier one takes the new value and keeps the
/// earlier one's place (as a dictionary's indexer keeps it), so it enumerates as a dictionary filled from the same pairs
/// does. Built by one sort of the codes (as many as a file gives) and searched by halving them. Immutable.
/// </summary>
/// <typeparam name="TValue">The values' type.</typeparam>
internal sealed class OrderedCodes<TValue> : IReadOnlyDictionary<int, TValue>
{
    private readonly int[] _codes;
    private readonly TValue[] _values;
    private readonly int[] _sorted;                                     // the codes' places in ascending order of code

    /// <summary>The table of <paramref name="pairs"/>, in their order, a later pair of a code over an earlier one.</summary>
    public OrderedCodes(IReadOnlyList<(int Code, TValue Value)> pairs)
    {
        ArgumentNullException.ThrowIfNull(pairs);
        int count = pairs.Count;

        // The pairs' places by code (ties by place, so each code's run is in the order given).
        var keys = new long[count];
        for (int i = 0; i < count; i++)
        {
            keys[i] = ((long)pairs[i].Code << 32) | (uint)i;
        }

        Array.Sort(keys);

        // Each run of one code: its first place keeps the run's last value; the runs' first places in the codes' order.
        var keptAt = new bool[count];
        var values = new TValue[count];
        var byCode = new int[count];
        int distinct = 0;
        for (int r = 0; r < count;)
        {
            int at = (int)(uint)keys[r];
            int code = (int)(keys[r] >> 32);
            while (r + 1 < count && (int)(keys[r + 1] >> 32) == code)
            {
                r++;
            }

            keptAt[at] = true;
            values[at] = pairs[(int)(uint)keys[r]].Value;
            byCode[distinct++] = at;
            r++;
        }

        // The kept places closed up in their order, and the codes' order in the closed places.
        var place = new int[count];
        _codes = new int[distinct];
        _values = new TValue[distinct];
        int kept = 0;
        for (int i = 0; i < count; i++)
        {
            if (keptAt[i])
            {
                place[i] = kept;
                (_codes[kept], _values[kept]) = (pairs[i].Code, values[i]);
                kept++;
            }
        }

        _sorted = new int[distinct];
        for (int j = 0; j < distinct; j++)
        {
            _sorted[j] = place[byCode[j]];
        }
    }

    /// <summary>The table with no codes.</summary>
    public static OrderedCodes<TValue> Empty { get; } = new(Array.Empty<(int, TValue)>());

    /// <summary>The number of codes.</summary>
    public int Count => _codes.Length;

    /// <summary>The codes, in their order.</summary>
    public IEnumerable<int> Keys
    {
        get
        {
            for (int i = 0; i < _codes.Length; i++)
            {
                yield return _codes[i];
            }
        }
    }

    /// <summary>The values, in their codes' order.</summary>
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
    /// <exception cref="KeyNotFoundException">The table has no such code.</exception>
    public TValue this[int key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    /// <summary>Whether the table has the code <paramref name="key"/>.</summary>
    public bool ContainsKey(int key) => IndexOf(key) >= 0;

    /// <summary>The value of <paramref name="key"/>, when the table has that code.</summary>
    public bool TryGetValue(int key, [MaybeNullWhen(false)] out TValue value)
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
    public IEnumerator<KeyValuePair<int, TValue>> GetEnumerator()
    {
        for (int i = 0; i < _codes.Length; i++)
        {
            yield return new KeyValuePair<int, TValue>(_codes[i], _values[i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // The place of `key` among the codes, or -1.
    private int IndexOf(int key)
    {
        int low = 0, high = _sorted.Length - 1;
        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int code = _codes[_sorted[middle]];
            if (code == key)
            {
                return _sorted[middle];
            }

            (low, high) = code < key ? (middle + 1, high) : (low, middle - 1);
        }

        return -1;
    }
}
