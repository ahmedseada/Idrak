// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// Makes the "by name" views (Kernels.HostCallsByOperation, OffloadTrafficCounts.MappedLayers, MappedWeightCounts.CopiedFor):
/// counts by name as an <see cref="OrderedNames{TValue}"/> kept in the names' ordinal order, each name once.
/// </summary>
internal static class SortedNames
{
    /// <summary>Counts by name: <paramref name="counted"/> sorted by name (in place), the counts of equal names summed.</summary>
    internal static OrderedNames<long> Summed(List<(string Name, long Count)> counted)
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

        return OrderedNames<long>.FromSorted([.. names], [.. sums]);
    }
}
