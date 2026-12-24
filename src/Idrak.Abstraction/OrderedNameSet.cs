// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Abstraction;

/// <summary>
/// A read-only set of names: each name once, in the order it was first given (a later repeat of a name keeps the
/// earlier one's place and spelling), so it enumerates as a set filled from the same names keeps them. Names compare
/// ordinally (<see cref="IgnoringCase"/>: ordinally ignoring case), not hashed: a handful of names (part kinds, option
/// keys) is walked in order; more (a recognizer's languages, names a file chooses) are sorted once and found by halving
/// them. The set comparisons count each name of the other collection once, as a hash set's do; as a read-only
/// <see cref="ICollection{T}"/>, <c>Enumerable.Contains</c> asks the set itself. Immutable.
/// </summary>
public sealed class OrderedNameSet : IReadOnlySet<string>, ICollection<string>
{
    private readonly string[] _names;
    private readonly string[]? _sorted;                                 // the names in their order (past NameOrder.WalkedNames), else null
    private readonly bool _ignoreCase;

    /// <summary>The set of <paramref name="names"/>, in their order, each once.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="names"/> or a name in it is null.</exception>
    public OrderedNameSet(IEnumerable<string> names)
        : this(names, ignoreCase: false)
    {
    }

    /// <summary>The set of <paramref name="names"/>, in their order, each once.</summary>
    /// <exception cref="ArgumentNullException">A name in <paramref name="names"/> is null.</exception>
    public OrderedNameSet(params ReadOnlySpan<string> names)
    {
        var given = names.Length == 0 ? [] : new string[names.Length];
        for (int i = 0; i < names.Length; i++)
        {
            given[i] = names[i] ?? throw new ArgumentNullException(nameof(names));
        }

        (_names, _, var sorted) = NameOrder.Built<byte>(given, null, given.Length, ignoreCase: false, byName: false, firstWins: true);
        _sorted = SortedCopy(_names, sorted);
    }

    private OrderedNameSet(IEnumerable<string> names, bool ignoreCase)
    {
        ArgumentNullException.ThrowIfNull(names);
        var given = names.TryGetNonEnumeratedCount(out int known) ? new string[known] : null;
        int count = 0;
        foreach (string name in names)
        {
            ArgumentNullException.ThrowIfNull(name, nameof(names));
            if (given is null || count == given.Length)
            {
                Array.Resize(ref given, Math.Max(4, (given?.Length ?? 0) * 2));
            }

            given[count++] = name;
        }

        (_names, _, var sorted) = NameOrder.Built<byte>(given ?? [], null, count, ignoreCase, byName: false, firstWins: true);
        (_sorted, _ignoreCase) = (SortedCopy(_names, sorted), ignoreCase);
    }

    /// <summary>The set with no names.</summary>
    public static OrderedNameSet Empty { get; } = new(Array.Empty<string>().AsSpan());

    /// <summary>The set of <paramref name="names"/>, compared ordinally ignoring case: in their order, each once, spelled as first given.</summary>
    /// <exception cref="ArgumentNullException"><paramref name="names"/> or a name in it is null.</exception>
    public static OrderedNameSet IgnoringCase(IEnumerable<string> names) => new(names, ignoreCase: true);

    /// <summary>The number of names.</summary>
    public int Count => _names.Length;

    bool ICollection<string>.IsReadOnly => true;

    /// <summary>Whether <paramref name="item"/> is one of the names (ordinal, or ignoring case; null never is).</summary>
    public bool Contains(string item) => item is not null && IndexOf(item) >= 0;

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

    /// <summary>Copies the names, in their order, into <paramref name="array"/> from <paramref name="arrayIndex"/>.</summary>
    public void CopyTo(string[] array, int arrayIndex) => _names.CopyTo(array, arrayIndex);

    /// <summary>The names, in their order.</summary>
    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)_names).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    void ICollection<string>.Add(string item) => throw new NotSupportedException("The set is read-only.");

    bool ICollection<string>.Remove(string item) => throw new NotSupportedException("The set is read-only.");

    void ICollection<string>.Clear() => throw new NotSupportedException("The set is read-only.");

    // How many of the set's names `other` holds (each counted once), and whether it holds a name the set does not.
    private (int Found, bool Outside) Compare(IEnumerable<string> other, bool stopAtOutside)
    {
        ArgumentNullException.ThrowIfNull(other);
        var seen = _names.Length == 0 ? [] : new bool[_names.Length];
        int found = 0;
        bool outside = false;
        foreach (string name in other)
        {
            int at = name is null ? -1 : IndexOf(name);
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

    // `name`'s place among the names walked in order, or in their sorted copy (each name has one place in either), or -1.
    private int IndexOf(string name)
    {
        if (_sorted is { } sorted)
        {
            return NameOrder.IndexOfSorted(sorted, _ignoreCase, name);
        }

        if (_ignoreCase)
        {
            return NameOrder.IndexOf(_names, null, ignoreCase: true, name);
        }

        var names = _names;                                             // a handful, ordinal: the common set, walked here
        for (int i = 0; i < names.Length; i++)
        {
            if (string.Equals(names[i], name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }

    // The names in the order `sorted` gives their places in, or null (walked).
    private static string[]? SortedCopy(string[] names, int[]? sorted)
    {
        if (sorted is null)
        {
            return null;
        }

        var copy = new string[sorted.Length];
        for (int i = 0; i < sorted.Length; i++)
        {
            copy[i] = names[sorted[i]];
        }

        return copy;
    }
}
