// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Data.Pdf;

/// <summary>
/// A set of one file's object numbers: a bit for each number its cross-reference lists (made on the first one added),
/// and a sorted list searched by halving for any other (a damaged or hostile file's references past its count, as many
/// as it holds). Not safe from several threads.
/// </summary>
/// <param name="count">One past the highest object number the file lists (<see cref="PdfXref.Count"/>).</param>
internal sealed class PdfObjectSet(int count)
{
    private readonly int _words = (int)(((long)Math.Max(count, 0) + 63) >> 6);
    private ulong[]? _bits;
    private List<int>? _beyond;

    /// <summary>How many numbers it holds.</summary>
    public int Count { get; private set; }

    /// <summary>Whether it holds <paramref name="number"/>.</summary>
    public bool Contains(int number)
    {
        uint word = (uint)number >> 6;
        if (word < (uint)_words)
        {
            return _bits is { } bits && (bits[word] & (1UL << number)) != 0;
        }

        return Beyond(number);
    }

    /// <summary>Adds <paramref name="number"/>: whether it was not held.</summary>
    public bool Add(int number)
    {
        uint word = (uint)number >> 6;
        if (word < (uint)_words)
        {
            var bits = _bits ??= new ulong[_words];
            ulong bit = 1UL << number;
            if ((bits[word] & bit) != 0)
            {
                return false;
            }

            bits[word] |= bit;
        }
        else
        {
            int at = Place(number);
            if (at >= 0)
            {
                return false;
            }

            (_beyond ??= []).Insert(~at, number);
        }

        Count++;
        return true;
    }

    /// <summary>Adds each of <paramref name="numbers"/>.</summary>
    public void UnionWith(IEnumerable<int> numbers)
    {
        foreach (int number in numbers)
        {
            Add(number);
        }
    }

    private bool Beyond(int number) => Place(number) >= 0;

    // The place of `number` among the sorted numbers past the count, or the complement of where it goes.
    private int Place(int number)
    {
        if (_beyond is not { } beyond)
        {
            return ~0;
        }

        int low = 0, high = beyond.Count - 1;
        while (low <= high)
        {
            int middle = low + ((high - low) >> 1);
            int held = beyond[middle];
            if (held == number)
            {
                return middle;
            }

            if (held < number)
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
