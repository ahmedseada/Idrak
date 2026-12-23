// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Data.Pdf;

/// <summary>
/// A set of one file's object numbers: a bit for each number its cross-reference lists (made on the first one added);
/// any other (a damaged or hostile file's references past its count, as many as it holds) the latest in a batch walked
/// in order, the others in runs sorted and searched by halving (run r holds 2^r batches, or none). Not safe from several
/// threads.
/// </summary>
/// <param name="count">One past the highest object number the file lists (<see cref="PdfXref.Count"/>).</param>
internal sealed class PdfObjectSet(int count)
{
    private readonly int _words = (int)(((long)Math.Max(count, 0) + 63) >> 6);
    private const int Batch = 16;                                              // the numbers past the count: few in most files
    private ulong[]? _bits;
    private int[]? _batch;
    private int _batched;
    private int[]?[] _runs = [];
    private int _full;                                                         // bit r: run r holds its 2^r batches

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
            if (Beyond(number))
            {
                return false;
            }

            Keep(number);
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

    // Whether `number` (past the count) is held: in the batch, or in a full run.
    private bool Beyond(int number)
    {
        if (_batch is not { } batch)
        {
            return false;
        }

        for (int i = 0; i < _batched; i++)
        {
            if (batch[i] == number)
            {
                return true;
            }
        }

        for (int r = 0; r < _runs.Length; r++)
        {
            if ((_full & (1 << r)) == 0)
            {
                continue;
            }

            var run = _runs[r]!;
            int low = 0, high = run.Length - 1;
            while (low <= high)
            {
                int middle = (int)((uint)(low + high) >> 1);
                int held = run[middle];
                if (held == number)
                {
                    return true;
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
        }

        return false;
    }

    // Keeps `number` (past the count, not held). A full batch is sorted and merged, with the full runs below the first
    // empty one, into that one: each number is moved once for each run it climbs.
    private void Keep(int number)
    {
        var batch = _batch ??= new int[Batch];
        batch[_batched++] = number;
        if (_batched < Batch)
        {
            return;
        }

        for (int i = 1; i < Batch; i++)                                        // sorted by insertion: a batch is small
        {
            int moved = batch[i], j = i - 1;
            for (; j >= 0 && batch[j] > moved; j--)
            {
                batch[j + 1] = batch[j];
            }

            batch[j + 1] = moved;
        }

        int target = BitOperations.TrailingZeroCount(~_full);
        if (target >= _runs.Length)
        {
            Array.Resize(ref _runs, target + 1);
        }

        var kept = _runs[target] ??= new int[Batch << target];
        batch.CopyTo(kept, 0);
        int length = Batch;
        for (int r = 0; r < target; r++)                                       // merged from the back: the numbers so far first, run r's after
        {
            var run = _runs[r]!;
            int a = length - 1, b = run.Length - 1, w = length + run.Length - 1;
            for (; b >= 0; w--)
            {
                kept[w] = a >= 0 && kept[a] > run[b] ? kept[a--] : run[b--];
            }

            length += run.Length;
        }

        _full = (_full & ~((1 << target) - 1)) | (1 << target);
        _batched = 0;
    }
}
