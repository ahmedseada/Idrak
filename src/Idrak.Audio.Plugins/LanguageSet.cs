// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Audio.Plugins;

/// <summary>
/// A recognizer's language codes as a read-only set (ISpeechRecognizer.Languages): each code once (compared ordinally), in
/// the order first given (as a hash set filled from them enumerates), found by halving the codes sorted. Immutable.
/// </summary>
internal sealed class LanguageSet : IReadOnlySet<string>
{
    private readonly string[] _codes;
    private readonly string[] _sorted;

    /// <summary>The set of <paramref name="codes"/>, in their order, each once.</summary>
    public LanguageSet(IEnumerable<string> codes)
    {
        ArgumentNullException.ThrowIfNull(codes);
        var given = codes.ToArray();
        var sorted = given.ToArray();
        Array.Sort(sorted, StringComparer.Ordinal);
        int distinct = 0;
        for (int i = 0; i < sorted.Length; i++)
        {
            if (distinct == 0 || !string.Equals(sorted[distinct - 1], sorted[i], StringComparison.Ordinal))
            {
                sorted[distinct++] = sorted[i];
            }
        }

        Array.Resize(ref sorted, distinct);
        _sorted = sorted;
        if (distinct == given.Length)
        {
            _codes = given;
            return;
        }

        // A code given twice: its first place kept (a hash set's enumeration).
        var kept = new List<string>(distinct);
        var taken = new bool[distinct];
        foreach (string code in given)
        {
            int at = Array.BinarySearch(sorted, code, StringComparer.Ordinal);
            if (!taken[at])
            {
                taken[at] = true;
                kept.Add(code);
            }
        }

        _codes = [.. kept];
    }

    /// <summary>The set with no codes.</summary>
    public static LanguageSet Empty { get; } = new([]);

    /// <summary>The number of codes.</summary>
    public int Count => _codes.Length;

    /// <summary>Whether <paramref name="item"/> is one of the codes.</summary>
    public bool Contains(string item) => item is not null && Array.BinarySearch(_sorted, item, StringComparer.Ordinal) >= 0;

    /// <summary>The codes, in the order first given.</summary>
    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)_codes).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    /// <inheritdoc/>
    public bool IsProperSubsetOf(IEnumerable<string> other)
    {
        var (shared, others) = Compare(other);
        return shared == Count && others > Count;
    }

    /// <inheritdoc/>
    public bool IsProperSupersetOf(IEnumerable<string> other)
    {
        var (shared, others) = Compare(other);
        return shared == others && Count > others;
    }

    /// <inheritdoc/>
    public bool IsSubsetOf(IEnumerable<string> other) => Compare(other).Shared == Count;

    /// <inheritdoc/>
    public bool IsSupersetOf(IEnumerable<string> other)
    {
        var (shared, others) = Compare(other);
        return shared == others;
    }

    /// <inheritdoc/>
    public bool Overlaps(IEnumerable<string> other) => Compare(other).Shared > 0;

    /// <inheritdoc/>
    public bool SetEquals(IEnumerable<string> other)
    {
        var (shared, others) = Compare(other);
        return shared == Count && others == Count;
    }

    // The distinct codes of `other` (ordinal) and how many of them are in this set.
    private (int Shared, int Others) Compare(IEnumerable<string> other)
    {
        ArgumentNullException.ThrowIfNull(other);
        var theirs = other.Where(c => c is not null).ToArray();
        Array.Sort(theirs, StringComparer.Ordinal);
        int shared = 0, distinct = 0;
        for (int i = 0; i < theirs.Length; i++)
        {
            if (i > 0 && string.Equals(theirs[i - 1], theirs[i], StringComparison.Ordinal))
            {
                continue;
            }

            distinct++;
            shared += Contains(theirs[i]) ? 1 : 0;
        }

        return (shared, distinct);
    }
}
