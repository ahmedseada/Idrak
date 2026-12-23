// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Reinforcement.Plugins.Coding;

/// <summary>
/// A read-only set of names, compared ordinally: enumerated in the order each was first given, each once, and found by
/// halving a sorted copy of them. The set comparisons count each name of the other collection once (as a hash set's do).
/// What the coding kinds hand out as their option keys.
/// </summary>
internal sealed class NameSet : IReadOnlySet<string>
{
    private readonly string[] _inOrder;                  // each name once, in the order first given
    private readonly string[] _sorted;                   // the same names, sorted ordinally

    public NameSet(IEnumerable<string> names)
    {
        ArgumentNullException.ThrowIfNull(names);
        var inOrder = new List<string>();
        var sorted = new List<string>();
        foreach (string name in names)
        {
            ArgumentNullException.ThrowIfNull(name, nameof(names));
            int at = Find(sorted, name);
            if (at < 0)
            {
                sorted.Insert(~at, name);
                inOrder.Add(name);
            }
        }

        (_inOrder, _sorted) = ([.. inOrder], [.. sorted]);
    }

    public int Count => _inOrder.Length;

    public bool Contains(string item) => item is not null && Find(_sorted, item) >= 0;

    public bool IsSubsetOf(IEnumerable<string> other) => Compare(other, stopAtOutside: false).Found == Count;

    public bool IsProperSubsetOf(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: false);
        return found == Count && outside;
    }

    public bool IsSupersetOf(IEnumerable<string> other) => !Compare(other, stopAtOutside: true).Outside;

    public bool IsProperSupersetOf(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: true);
        return !outside && found < Count;
    }

    public bool Overlaps(IEnumerable<string> other) => Compare(other, stopAtOutside: false).Found > 0;

    public bool SetEquals(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: true);
        return !outside && found == Count;
    }

    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)_inOrder).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // How many of this set's names `other` holds (each counted once), and whether it holds a name this set does not.
    private (int Found, bool Outside) Compare(IEnumerable<string> other, bool stopAtOutside)
    {
        ArgumentNullException.ThrowIfNull(other);
        var seen = new bool[_sorted.Length];
        int found = 0;
        bool outside = false;
        foreach (string name in other)
        {
            int at = name is null ? -1 : Find(_sorted, name);
            if (at < 0)
            {
                outside = true;
                if (stopAtOutside)
                {
                    break;
                }
            }
            else if (!seen[at])
            {
                seen[at] = true;
                found++;
            }
        }

        return (found, outside);
    }

    // The place of `name` in the sorted names, or the complement of where it would go.
    private static int Find(IReadOnlyList<string> sorted, string name)
    {
        int low = 0, high = sorted.Count - 1;
        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int order = string.CompareOrdinal(sorted[middle], name);
            if (order == 0)
            {
                return middle;
            }

            if (order < 0)
            {
                low = middle + 1;
            }
            else
            {
                high = middle - 1;
            }
        }

        return ~low;
    }
}
