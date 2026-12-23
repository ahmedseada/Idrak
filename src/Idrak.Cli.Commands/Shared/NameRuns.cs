// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Cli.Shared;

/// <summary>
/// A growing set of names found without hashing, for "each once" over lists a folder or a file chooses the length of:
/// the names are kept in sorted runs whose lengths are distinct powers of two, a new name merged in as a binary counter
/// carries (each name is merged a logarithmic number of times), and a name is found by halving each run.
/// </summary>
internal sealed class NameRuns(StringComparer comparer)
{
    private readonly List<string[]?> _runs = [];

    /// <summary>The number of names.</summary>
    public int Count { get; private set; }

    /// <summary>Whether <paramref name="name"/> is in the set (by the set's comparer).</summary>
    public bool Contains(string name)
    {
        foreach (var run in _runs)
        {
            if (run is not null && Array.BinarySearch(run, name, comparer) >= 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Adds <paramref name="name"/>; false when it is in the set already (the set unchanged).</summary>
    public bool Add(string name)
    {
        if (Contains(name))
        {
            return false;
        }

        string[] carry = [name];
        for (int level = 0; ; level++)
        {
            if (level == _runs.Count)
            {
                _runs.Add(carry);
                break;
            }

            if (_runs[level] is not { } run)
            {
                _runs[level] = carry;
                break;
            }

            carry = Merge(run, carry);
            _runs[level] = null;
        }

        Count++;
        return true;
    }

    // Two sorted runs of distinct names as one.
    private string[] Merge(string[] a, string[] b)
    {
        var merged = new string[a.Length + b.Length];
        int i = 0, j = 0, k = 0;
        while (i < a.Length && j < b.Length)
        {
            merged[k++] = comparer.Compare(a[i], b[j]) <= 0 ? a[i++] : b[j++];
        }

        while (i < a.Length)
        {
            merged[k++] = a[i++];
        }

        while (j < b.Length)
        {
            merged[k++] = b[j++];
        }

        return merged;
    }
}
