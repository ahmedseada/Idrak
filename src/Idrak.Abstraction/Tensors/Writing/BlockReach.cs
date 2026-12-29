// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// Which values each bit of a block changes, by how much at most (a part of the largest of them), and whether it only turns their
// signs: seen by flipping bits of a few random blocks. Bits that share no value are flipped together, so the work
// follows from how many bits a value depends on, not from how many the block has: long runs of bits first, then shorter ones
// among the values a run was seen to change, down to single bits.
internal sealed class BlockReach
{
    // Into how many a run is cut.
    private const int Cut = 8;

    // More bits than any value that can be written depends on: the block's scale and offset, its group's, a choice of levels,
    // signs and a code.
    private const int MostBits = 256;

    // Values decoded at a time.
    private const int Together = 1 << 16;

    private readonly int _values, _bytes, _bits, _rounds;
    private readonly ElementDecoder _decode;
    private readonly byte[] _blocks;
    private readonly float[] _before;
    private readonly SeededNumbers _some;

    /// <summary>Looks at <paramref name="rounds"/> blocks of <paramref name="values"/> values and what they decode to.</summary>
    /// <exception cref="CannotWriteException">A value depends on more bits than one that can be written.</exception>
    public BlockReach(int values, int bytes, ElementDecoder decode, byte[] blocks, float[] before, int rounds)
    {
        (_values, _bytes, _bits, _decode, _blocks, _before, _rounds) = (values, bytes, 8 * bytes, decode, blocks, before, rounds);
        (Values, Weights, Turns) = (new int[_bits][], new double[_bits], new bool[_bits]);
        Array.Fill(Values, []);
        Array.Fill(Turns, true);
        _some = new SeededNumbers(1);
        Find();
    }

    /// <summary>The values each bit changes, ascending.</summary>
    public int[][] Values { get; }

    public double[] Weights { get; }

    public bool[] Turns { get; }

    // Runs of bits of one length: the first bit of each, and the values each may change.
    private readonly record struct Runs(int[] First, int[][] Within, int Size)
    {
        public int Count => First.Length;
    }

    private void Find()
    {
        int size = 1;
        while (size * Cut < _bits)
        {
            size *= Cut;
        }

        var all = new int[_values];
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = i;
        }

        for (var runs = Every(size, all); ;)
        {
            // A change where none was expected: a longer run hid it (two bits that undo each other). Each run is then flipped alone.
            int[][]? reach = Seen(runs);
            if (reach is null)
            {
                runs = Every(runs.Size, all);
                reach = Seen(runs)!;
            }

            if (runs.Size == 1)
            {
                break;
            }

            runs = Shorter(runs, reach);
        }
    }

    private Runs Every(int size, int[] all)
    {
        var first = new int[(_bits + size - 1) / size];
        var within = new int[first.Length][];
        for (int k = 0; k < first.Length; k++)
        {
            (first[k], within[k]) = (k * size, all);
        }

        return new(first, within, size);
    }

    // Each run that changed any value, cut.
    private Runs Shorter(Runs runs, int[][] reach)
    {
        int size = runs.Size / Cut, count = 0;
        var first = new int[runs.Count * Cut];
        var within = new int[first.Length][];
        for (int k = 0; k < runs.Count; k++)
        {
            for (int j = 0; j < Cut && reach[k].Length > 0 && runs.First[k] + j * size < _bits; j++)
            {
                (first[count], within[count]) = (runs.First[k] + j * size, reach[k]);
                count++;
            }
        }

        return new(first[..count], within[..count], size);
    }

    // The values each run changes, or null when one outside those it may change does. Single bits are measured too.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int[][]? Seen(Runs runs)
    {
        int size = runs.Size, wide = (_values + 7) / 8, rows = Math.Clamp(Together / _values, 1, 256), passes = size == 1 ? _rounds : 2 * _rounds;
        int[] turn = Turned(runs, out int turns), order = Ordered(turn, turns, out int[] starts);
        var changed = new byte[turns * wide];
        var blocks = new byte[rows * _bytes];
        var after = new float[rows * _values];
        var part = new byte[_bytes];
        for (int pass = 0; pass < passes; pass++)
        {
            // All bits of a run, then as often some of them: together they may undo each other.
            int round = pass % _rounds;
            var block = _blocks.AsSpan(round * _bytes, _bytes);
            var before = _before.AsSpan(round * _values, _values);
            if (pass >= _rounds)
            {
                _some.NextBytes(part);
            }

            for (int first = 0; first < turns; first += rows)
            {
                int count = Math.Min(rows, turns - first);
                for (int k = 0; k < count; k++)
                {
                    var flipped = blocks.AsSpan(k * _bytes, _bytes);
                    block.CopyTo(flipped);
                    foreach (int run in order.AsSpan(starts[first + k]..starts[first + k + 1]))
                    {
                        Flip(flipped, runs.First[run], size, pass >= _rounds ? part : default);
                    }
                }

                _decode(blocks.AsSpan(0, count * _bytes), after.AsSpan(0, count * _values));
                for (int k = 0; k < count; k++)
                {
                    var values = after.AsSpan(k * _values, _values);
                    Compare(before, values, changed.AsSpan((first + k) * wide, wide));
                    if (size == 1)
                    {
                        Weigh(runs, order.AsSpan(starts[first + k]..starts[first + k + 1]), before, values);
                    }
                }
            }

            if (pass is 0 && turns > MostBits)
            {
                Refuse(changed, turns, wide);
            }
        }

        var reach = new int[runs.Count][];
        var expected = new int[turns];
        for (int k = 0; k < runs.Count; k++)
        {
            reach[k] = Among(runs.Within[k], changed.AsSpan(turn[k] * wide, wide));
            expected[turn[k]] += reach[k].Length;
        }

        for (int t = 0; t < turns; t++)
        {
            int all = 0;
            foreach (byte b in changed.AsSpan(t * wide, wide))
            {
                all += BitOperations.PopCount(b);
            }

            if (all != expected[t])
            {
                Array.Clear(Weights);
                Array.Fill(Turns, true);
                return null;
            }
        }

        for (int k = 0; k < runs.Count && size == 1; k++)
        {
            Values[runs.First[k]] = reach[k];
        }

        return reach;
    }

    // Which runs are flipped together: a turn for each, runs of one turn changing none of the same values. Those that may change
    // every value have one to themselves; the others, the ones that change most first, take the first that is free at all their
    // values: as many turns as runs meet at a value or a little more, however long a chain of them is.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int[] Turned(Runs runs, out int turns)
    {
        var less = new int[runs.Count];
        for (int k = 0; k < less.Length; k++)
        {
            less[k] = _values - runs.Within[k].Length;
        }

        // Each value's turns taken, 64 a word.
        var taken = new List<ulong[]>();
        var turn = new int[runs.Count];
        int whole = 0;
        turns = 0;
        foreach (int k in Ordered(less, _values + 1, out _))
        {
            if (less[k] == 0)
            {
                turn[k] = whole++;
                turns = whole;
                continue;
            }

            for (int word = 0; ; word++)
            {
                if (word == taken.Count)
                {
                    taken.Add(new ulong[_values]);
                }

                ulong[] here = taken[word];
                ulong any = 0;
                foreach (int i in runs.Within[k])
                {
                    any |= here[i];
                }

                if (any == ulong.MaxValue)
                {
                    continue;
                }

                int free = BitOperations.TrailingZeroCount(~any);
                foreach (int i in runs.Within[k])
                {
                    here[i] |= 1ul << free;
                }

                turn[k] = whole + 64 * word + free;
                turns = Math.Max(turns, turn[k] + 1);
                break;
            }
        }

        return turn;
    }

    // The places of `keys` by key, those of key k from starts[k] on in their own order.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int[] Ordered(int[] keys, int kinds, out int[] starts)
    {
        var next = new int[kinds + 1];
        foreach (int key in keys)
        {
            next[key + 1]++;
        }

        for (int k = 0; k < kinds; k++)
        {
            next[k + 1] += next[k];
        }

        starts = [.. next];
        var order = new int[keys.Length];
        for (int k = 0; k < keys.Length; k++)
        {
            order[next[keys[k]]++] = k;
        }

        return order;
    }

    // Every turn that changed a value flipped a bit it depends on.
    private void Refuse(byte[] changed, int turns, int wide)
    {
        for (int i = 0; i < _values; i++)
        {
            int count = 0;
            for (int t = 0; t < turns; t++)
            {
                count += changed[t * wide + (i >> 3)] >> (i & 7) & 1;
            }

            if (count > MostBits)
            {
                throw new CannotWriteException(BlockStructureFinder.Nested, isCertain: true);
            }
        }
    }

    // Flips `size` bits (one, or whole bytes) from `first` on, or those of them that `part` has.
    private static void Flip(Span<byte> block, int first, int size, ReadOnlySpan<byte> part)
    {
        int at = first >> 3;
        if (size == 1)
        {
            block[at] ^= (byte)(1 << (first & 7));
            return;
        }

        for (int i = at; i < Math.Min(block.Length, at + size / 8); i++)
        {
            block[i] ^= part.IsEmpty ? (byte)0xFF : part[i];
        }
    }

    // Marks the values that differ, a bit each. A NaN is no other than a NaN.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Compare(ReadOnlySpan<float> before, ReadOnlySpan<float> after, Span<byte> changed)
    {
        ref float b = ref MemoryMarshal.GetReference(before), a = ref MemoryMarshal.GetReference(after);
        int i = 0;
        for (; i + 8 <= before.Length; i += 8)
        {
            Vector256<float> x = Vector256.LoadUnsafe(ref b, (nuint)i), y = Vector256.LoadUnsafe(ref a, (nuint)i);
            var same = Vector256.Equals(x, y) | ~(Vector256.Equals(x, x) | Vector256.Equals(y, y));
            changed[i >> 3] |= (byte)~same.ExtractMostSignificantBits();
        }

        for (; i < before.Length; i++)
        {
            changed[i >> 3] |= (byte)(IsSame(before[i], after[i]) ? 0 : 1 << (i & 7));
        }
    }

    private static bool IsSame(float before, float after) => before == after || float.IsNaN(before) && float.IsNaN(after);

    // How much each bit changed its values, and whether it only turned them.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Weigh(Runs bits, ReadOnlySpan<int> some, ReadOnlySpan<float> before, ReadOnlySpan<float> after)
    {
        foreach (int run in some)
        {
            double by = 0, most = 0;
            bool turns = true, odd = false;
            foreach (int i in bits.Within[run])
            {
                float x = before[i], y = after[i];
                if (IsSame(x, y))
                {
                    continue;
                }

                // A value that was infinite or no number says nothing of how much a bit does.
                turns &= y == -x;
                double size = Math.Max(Math.Abs(x), Math.Abs(y)), away = Math.Abs((double)y - x);
                if (double.IsFinite(away))
                {
                    (by, most) = (Math.Max(by, away), Math.Max(most, size));
                }
                else
                {
                    odd |= float.IsFinite(x);
                }
            }

            int t = bits.First[run];
            by = odd ? 1 : most > 0 ? by / most : 0;
            Weights[t] = by > Weights[t] ? by : Weights[t];
            Turns[t] &= turns;
        }
    }

    // The ones of `within` that are marked: itself where all are, so bits that change the same values share them.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int[] Among(int[] within, ReadOnlySpan<byte> changed)
    {
        int count = 0;
        foreach (int i in within)
        {
            count += changed[i >> 3] >> (i & 7) & 1;
        }

        if (count == within.Length)
        {
            return within;
        }

        var some = new int[count];
        count = 0;
        foreach (int i in within)
        {
            if ((changed[i >> 3] >> (i & 7) & 1) != 0)
            {
                some[count++] = i;
            }
        }

        return some;
    }
}
