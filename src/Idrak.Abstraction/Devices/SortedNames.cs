// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// A read-only table by name kept as names sorted by their ordinal order, each once, beside their values: what the "by
/// name" views hand out (Kernels.HostCallsByOperation, OffloadTrafficCounts.MappedLayers, MappedWeightCounts.CopiedFor,
/// ProductRoutes.Choices). A name is found by halving the sorted names; the pairs are enumerated in the names' order.
/// </summary>
internal sealed class SortedNames<TValue> : IReadOnlyDictionary<string, TValue>
{
    private readonly string[] _names;
    private readonly TValue[] _values;

    /// <summary>The table of <paramref name="names"/> (sorted by ordinal order, each once) and their <paramref name="values"/>.</summary>
    internal SortedNames(string[] names, TValue[] values)
    {
        _names = names;
        _values = values;
    }

    public int Count => _names.Length;

    public IEnumerable<string> Keys => _names;

    public IEnumerable<TValue> Values => _values;

    public TValue this[string key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    public bool ContainsKey(string key) => Find(key) >= 0;

    public bool TryGetValue(string key, [MaybeNullWhen(false)] out TValue value)
    {
        int at = Find(key);
        if (at < 0)
        {
            value = default;
            return false;
        }

        value = _values[at];
        return true;
    }

    public IEnumerator<KeyValuePair<string, TValue>> GetEnumerator()
    {
        for (int i = 0; i < _names.Length; i++)
        {
            yield return new KeyValuePair<string, TValue>(_names[i], _values[i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // The place of `key` among the names, or -1.
    private int Find(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        int lo = 0, hi = _names.Length - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            int c = string.CompareOrdinal(_names[mid], key);
            if (c == 0)
            {
                return mid;
            }

            if (c < 0)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid - 1;
            }
        }

        return -1;
    }
}

/// <summary>Makes <see cref="SortedNames{TValue}"/> tables.</summary>
internal static class SortedNames
{
    /// <summary>Counts by name: <paramref name="counted"/> sorted by name (in place), the counts of equal names summed.</summary>
    internal static SortedNames<long> Summed(List<(string Name, long Count)> counted)
    {
        counted.Sort(static (a, b) => string.CompareOrdinal(a.Name, b.Name));
        var names = new List<string>();
        var sums = new List<long>();
        for (int i = 0; i < counted.Count;)
        {
            long sum = 0;
            int j = i;
            for (; j < counted.Count && counted[j].Name == counted[i].Name; j++)
            {
                sum += counted[j].Count;
            }

            names.Add(counted[i].Name);
            sums.Add(sum);
            i = j;
        }

        return new SortedNames<long>([.. names], [.. sums]);
    }
}
