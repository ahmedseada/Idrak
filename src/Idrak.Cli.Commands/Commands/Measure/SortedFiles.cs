// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Cli.Commands.Measure;

// File names sorted ordinally, each once, found by halving: the sets of files the document bench compares and leaves out.
internal static class SortedFiles
{
    // `files` sorted, each once.
    public static string[] Of(IEnumerable<string> files)
    {
        var sorted = files.ToList();
        sorted.Sort(StringComparer.Ordinal);
        int kept = 0;
        for (int i = 0; i < sorted.Count; i++)
        {
            if (kept == 0 || !string.Equals(sorted[kept - 1], sorted[i], StringComparison.Ordinal))
            {
                sorted[kept++] = sorted[i];
            }
        }

        sorted.RemoveRange(kept, sorted.Count - kept);
        return [.. sorted];
    }

    // Whether `sorted` (made by Of) holds `file`.
    public static bool Has(string[] sorted, string file)
    {
        int low = 0, high = sorted.Length - 1;
        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int order = string.CompareOrdinal(sorted[middle], file);
            if (order == 0)
            {
                return true;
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

        return false;
    }
}
