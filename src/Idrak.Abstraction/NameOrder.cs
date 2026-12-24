// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

/// <summary>
/// What <see cref="OrderedNames{TValue}"/> and <see cref="OrderedNameSet"/> share: names kept each once, compared
/// ordinally or ordinally ignoring case, in the order first given or sorted by name, and found without hashing (up to
/// <see cref="WalkedNames"/> by walking them, past it by halving the names sorted). One implementation for the library's
/// read-only tables and sets by name.
/// </summary>
internal static class NameOrder
{
    /// <summary>Past this many pairs a table is built by sorting its names, and past this many names searched by halving them.</summary>
    public const int WalkedNames = 16;

    /// <summary>
    /// The first <paramref name="count"/> names of <paramref name="names"/> (and their <paramref name="values"/>, or none: a
    /// set) each once: a name given again keeps its first place and spelling and takes the later value (<paramref name="firstWins"/>:
    /// keeps its first). In the order first given, or with <paramref name="byName"/> in the names' order. Up to
    /// <see cref="WalkedNames"/> pairs by walking the names kept so far, past it by one stable sort of the pairs by name,
    /// which also gives the names' order for halving (<c>Sorted</c>: their places in that order, past WalkedNames kept names
    /// in the order first given, else null: names kept in their own order are halved where they are). The arrays given are
    /// reused.
    /// </summary>
    public static (string[] Names, TValue[]? Values, int[]? Sorted) Built<TValue>(string[] names, TValue[]? values, int count, bool ignoreCase, bool byName, bool firstWins)
    {
        if (count <= WalkedNames)
        {
            int kept = 0;
            for (int i = 0; i < count; i++)
            {
                int at = -1;
                for (int j = 0; j < kept && at < 0; j++)
                {
                    at = Same(names[j], names[i], ignoreCase) ? j : -1;
                }

                if (at >= 0)
                {
                    if (values is not null && !firstWins)
                    {
                        values[at] = values[i];
                    }
                }
                else
                {
                    if (kept != i)                                         // a name kept before moves up past a name given twice
                    {
                        names[kept] = names[i];
                        if (values is not null)
                        {
                            values[kept] = values[i];
                        }
                    }

                    kept++;
                }
            }

            names = Trimmed(names, kept);
            values = values is null ? null : Trimmed(values, kept);
            for (int i = 1; byName && i < names.Length; i++)               // by insertion (each name once: their order)
            {
                string name = names[i];
                var value = values is null ? default : values[i];
                int j = i - 1;
                for (; j >= 0 && Order(names[j], name, ignoreCase) > 0; j--)
                {
                    names[j + 1] = names[j];
                    if (values is not null)
                    {
                        values[j + 1] = values[j];
                    }
                }

                names[j + 1] = name;
                if (values is not null)
                {
                    values[j + 1] = value!;
                }
            }

            return (names, values, null);
        }

        return BuiltBySorting(names, values, count, ignoreCase, byName, firstWins);
    }

    // Built's way past WalkedNames pairs: one stable sort of the pairs by name (its own method, so a handful's build makes
    // no comparison).
    private static (string[] Names, TValue[]? Values, int[]? Sorted) BuiltBySorting<TValue>(string[] names, TValue[]? values, int count, bool ignoreCase, bool byName, bool firstWins)
    {
        var order = new int[count];
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }

        var ordered = names;
        if (ignoreCase)
        {
            Array.Sort(order, (a, b) => string.Compare(ordered[a], ordered[b], StringComparison.OrdinalIgnoreCase) is var c && c != 0 ? c : a.CompareTo(b));
        }
        else
        {
            Array.Sort(order, (a, b) => string.CompareOrdinal(ordered[a], ordered[b]) is var c && c != 0 ? c : a.CompareTo(b));
        }

        // Each run of one name (its places ascending): its first place keeps the run's last value, or its first; the others go.
        var first = new int[count];
        int distinct = 0;
        for (int r = 0; r < count;)
        {
            int start = r, at = order[r];
            while (r + 1 < count && Same(names[order[r + 1]], names[at], ignoreCase))
            {
                r++;
            }

            if (values is not null && !firstWins)
            {
                values[at] = values[order[r]];
            }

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
            var sortedValues = values is null ? null : new TValue[distinct];
            for (int j = 0; j < distinct; j++)
            {
                sortedNames[j] = names[order[j]];
                if (sortedValues is not null)
                {
                    sortedValues[j] = values![order[j]];
                }
            }

            return (sortedNames, sortedValues, null);                   // in their order: halved where they are
        }

        // The kept places closed up in their order, and the names' order in the closed places.
        var place = new int[count];
        int keptNames = 0;
        for (int i = 0; i < count; i++)
        {
            if (first[i] == i)
            {
                place[i] = keptNames;
                names[keptNames] = names[i];
                if (values is not null)
                {
                    values[keptNames] = values[i];
                }

                keptNames++;
            }
        }

        var sorted = new int[distinct];
        for (int j = 0; j < distinct; j++)
        {
            sorted[j] = place[order[j]];
        }

        return (Trimmed(names, keptNames), values is null ? null : Trimmed(values, keptNames), keptNames > WalkedNames ? sorted : null);
    }

    /// <summary>
    /// The place of <paramref name="key"/> among <paramref name="names"/> (by halving <paramref name="sorted"/>, their places
    /// in the names' order, when there is one; else by walking them), or -1. Ordinal, or ordinal ignoring case.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int IndexOf(string[] names, int[]? sorted, bool ignoreCase, string key) => ignoreCase
        ? IndexOfIgnoringCase(names, sorted, key)
        : IndexOfOrdinal(names, sorted, key);

    private static int IndexOfOrdinal(string[] names, int[]? sorted, string key)
    {
        if (sorted is not null)
        {
            int low = 0, high = sorted.Length - 1;
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int c = string.CompareOrdinal(names[sorted[middle]], key);
                if (c == 0)
                {
                    return sorted[middle];
                }

                (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
            }

            return -1;
        }

        for (int i = 0; i < names.Length; i++)
        {
            if (string.Equals(names[i], key, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }

    private static int IndexOfIgnoringCase(string[] names, int[]? sorted, string key)
    {
        if (sorted is not null)
        {
            int low = 0, high = sorted.Length - 1;
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int c = string.Compare(names[sorted[middle]], key, StringComparison.OrdinalIgnoreCase);
                if (c == 0)
                {
                    return sorted[middle];
                }

                (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
            }

            return -1;
        }

        for (int i = 0; i < names.Length; i++)
        {
            if (string.Equals(names[i], key, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// The place of <paramref name="key"/> among <paramref name="names"/> already in their order (ordinal, or ignoring case),
    /// found by halving them, or -1: a set's sorted copy of its names, where no place in another order is wanted.
    /// </summary>
    public static int IndexOfSorted(string[] names, bool ignoreCase, string key)
    {
        int low = 0, high = names.Length - 1;
        if (ignoreCase)
        {
            while (low <= high)
            {
                int middle = low + ((high - low) >> 1);
                int c = string.Compare(names[middle], key, StringComparison.OrdinalIgnoreCase);
                if (c == 0)
                {
                    return middle;
                }

                (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
            }

            return -1;
        }

        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int c = string.CompareOrdinal(names[middle], key);
            if (c == 0)
            {
                return middle;
            }

            (low, high) = c < 0 ? (middle + 1, high) : (low, middle - 1);
        }

        return -1;
    }

    private static bool Same(string a, string b, bool ignoreCase) => string.Equals(a, b, ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

    private static int Order(string a, string b, bool ignoreCase) => ignoreCase ? string.Compare(a, b, StringComparison.OrdinalIgnoreCase) : string.CompareOrdinal(a, b);

    // An array cut to its first `count` items (a name given twice, or a count not known before).
    private static T[] Trimmed<T>(T[] items, int count)
    {
        if (count != items.Length)
        {
            Array.Resize(ref items, count);
        }

        return items;
    }
}
