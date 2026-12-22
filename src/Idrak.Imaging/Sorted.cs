// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>Ascending ints: a search with no comparer (the values compared as they are), and a sort that keeps each value once.</summary>
internal static class Sorted
{
    /// <summary>The index of <paramref name="value"/> in <paramref name="ascending"/>, else the complement of where it would go (as Array.BinarySearch).</summary>
    public static int Find(ReadOnlySpan<int> ascending, int value)
    {
        int lo = 0, hi = ascending.Length - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >>> 1;
            int at = ascending[mid];
            if (at == value)
            {
                return mid;
            }

            if (at < value)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid - 1;
            }
        }

        return ~lo;
    }

    /// <summary>Sorts <paramref name="values"/> ascending in place, each value once at the front; returns how many.</summary>
    public static int Distinct(Span<int> values)
    {
        values.Sort();
        int n = 0;
        foreach (int v in values)
        {
            if (n == 0 || values[n - 1] != v)
            {
                values[n++] = v;
            }
        }

        return n;
    }
}
