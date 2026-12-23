// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Abstraction;

/// <summary>
/// A read-only set of names: each name once, in the order it was first given (a later repeat of a name keeps the
/// earlier one's place), so it enumerates as a set filled from the same names keeps them. Names compare ordinally and are
/// found by walking the set in order, not hashed: it is made for a handful of names (part kinds, option keys). The set
/// comparisons count each name of the other collection once, as a hash set's do. Immutable.
/// </summary>
public sealed class OrderedNameSet : IReadOnlySet<string>
{
    private readonly string[] _names;

    /// <summary>The set of <paramref name="names"/>, in their order, each once.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="names"/> or a name in it is null.</exception>
    public OrderedNameSet(IEnumerable<string> names)
    {
        ArgumentNullException.ThrowIfNull(names);
        var kept = new List<string>(names.TryGetNonEnumeratedCount(out int known) ? known : 4);
        foreach (string name in names)
        {
            Keep(kept, name);
        }

        _names = [.. kept];
    }

    /// <summary>The set of <paramref name="names"/>, in their order, each once.</summary>
    /// <exception cref="ArgumentNullException">A name in <paramref name="names"/> is null.</exception>
    public OrderedNameSet(params ReadOnlySpan<string> names)
    {
        var kept = new List<string>(names.Length);
        foreach (string name in names)
        {
            Keep(kept, name);
        }

        _names = [.. kept];
    }

    /// <summary>The set with no names.</summary>
    public static OrderedNameSet Empty { get; } = new(Array.Empty<string>().AsSpan());

    /// <summary>The number of names.</summary>
    public int Count => _names.Length;

    /// <summary>Whether <paramref name="item"/> is one of the names (ordinal; null never is).</summary>
    public bool Contains(string item) => item is not null && IndexOf(_names, item) >= 0;

    /// <inheritdoc />
    public bool IsSubsetOf(IEnumerable<string> other) => Compare(other, stopAtOutside: false).Found == Count;

    /// <inheritdoc />
    public bool IsProperSubsetOf(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: false);
        return found == Count && outside;
    }

    /// <inheritdoc />
    public bool IsSupersetOf(IEnumerable<string> other) => !Compare(other, stopAtOutside: true).Outside;

    /// <inheritdoc />
    public bool IsProperSupersetOf(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: true);
        return !outside && found < Count;
    }

    /// <inheritdoc />
    public bool Overlaps(IEnumerable<string> other) => Compare(other, stopAtOutside: false).Found > 0;

    /// <inheritdoc />
    public bool SetEquals(IEnumerable<string> other)
    {
        var (found, outside) = Compare(other, stopAtOutside: true);
        return !outside && found == Count;
    }

    /// <summary>The names, in their order.</summary>
    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)_names).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    // `name` after the names kept, unless it is one of them.
    private static void Keep(List<string> kept, string name)
    {
        ArgumentNullException.ThrowIfNull(name, "names");
        if (IndexOf(kept, name) < 0)
        {
            kept.Add(name);
        }
    }

    // How many of the set's names `other` holds (each counted once), and whether it holds a name the set does not.
    private (int Found, bool Outside) Compare(IEnumerable<string> other, bool stopAtOutside)
    {
        ArgumentNullException.ThrowIfNull(other);
        var seen = _names.Length == 0 ? [] : new bool[_names.Length];
        int found = 0;
        bool outside = false;
        foreach (string name in other)
        {
            int at = name is null ? -1 : IndexOf(_names, name);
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

    // The place of `name` among `names` (ordinal), or −1.
    private static int IndexOf(IReadOnlyList<string> names, string name)
    {
        for (int i = 0; i < names.Count; i++)
        {
            if (string.Equals(names[i], name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }
}
