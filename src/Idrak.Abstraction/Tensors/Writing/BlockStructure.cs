// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction;

// How a type's blocks are made, as its decoder alone tells (BlockStructureFinder):
//
//     value = S · m · level(code) + offset          S the block's scale, m its group's multiplier
//
// and which bits store each of them. Nothing here names a type or a format.

// The numbers a scale, an offset or a multiplier can take, ascending, and the bits that store each.
internal sealed class NumberSet
{
    /// <summary>A number that is always 1, and one that is always 0: fields a type does not have.</summary>
    public static readonly NumberSet One = new() { Bits = [], Values = [1], Patterns = [0] }, Zero = new() { Bits = [], Values = [0], Patterns = [0] };

    public required int[] Bits { get; init; }

    public float[] Values { get; init; } = [];

    public uint[] Patterns { get; init; } = [];

    // 32 bits holding a float32, of which the number is `Unit` times.
    public bool Wide { get; init; }

    public float Unit { get; init; } = 1;

    public bool Any => Bits.Length > 0;

    public bool Negative => Wide || Values.Length > 0 && Values[0] < 0;

    // The positive numbers as a small float format: from FirstNormal on (at place NormalRank among them) float32's bits less
    // the last Shift, below it whole steps of Smallest.
    public bool IsFloat { get; private set; }

    public int Shift { get; private set; }

    public int NormalRank { get; private set; }

    public float FirstNormal { get; private set; }

    public float Smallest { get; private set; }

    // The place of 0, or of the first positive number.
    public int ZeroPlace { get; private set; }

    /// <summary>The place of the number nearest to <paramref name="value"/>, the lower of two as near.</summary>
    public int Nearest(float value)
    {
        int i = Array.BinarySearch(Values, float.IsNaN(value) ? 0 : value);
        if (i >= 0)
        {
            return i;
        }

        i = ~i;
        return i == 0 ? 0 : i == Values.Length ? i - 1 : value - Values[i - 1] <= Values[i] - value ? i - 1 : i;
    }

    /// <summary>The ratio between neighbours near the top: how coarse the numbers are.</summary>
    public float Coarseness
    {
        get
        {
            float ratio = 1;
            for (int k = Values.Length - 1; !Wide && Any && k > Math.Max(0, Values.Length - 40); k--)
            {
                ratio = Values[k - 1] > 0 ? Math.Max(ratio, Values[k] / Values[k - 1]) : ratio;
            }

            return ratio;
        }
    }

    /// <summary>The same numbers, stored in other bits.</summary>
    public NumberSet For(int[] bits) => new()
    {
        Bits = bits, Values = Values, Patterns = Patterns, Wide = Wide, Unit = Unit, IsFloat = IsFloat, Shift = Shift, NormalRank = NormalRank, FirstNormal = FirstNormal,
        Smallest = Smallest, ZeroPlace = ZeroPlace,
    };

    // Sees whether the positive numbers are a small float format's.
    public NumberSet Shaped()
    {
        ZeroPlace = Array.FindIndex(Values, v => v >= 0);
        float[] positive = ZeroPlace < 0 ? [] : [.. Values.Where(v => v > 0)];
        if (positive.Length < 4)
        {
            return this;
        }

        int step = BitConverter.SingleToInt32Bits(positive[^1]) - BitConverter.SingleToInt32Bits(positive[^2]), first = positive.Length - 1;
        if (!BitOperations.IsPow2(step) || step < 2)
        {
            return this;
        }

        while (first > 0 && BitConverter.SingleToInt32Bits(positive[first]) - BitConverter.SingleToInt32Bits(positive[first - 1]) == step)
        {
            first--;
        }

        if ((BitConverter.SingleToInt32Bits(positive[first]) & (step - 1)) != 0)
        {
            return this;
        }

        for (int k = 0; k <= first; k++)
        {
            if (Math.Abs(positive[k] - positive[0] * (k + 1)) > 1e-6f * positive[k] && first > 0)
            {
                return this;
            }
        }

        (IsFloat, Shift, FirstNormal, NormalRank, Smallest) = (true, BitOperations.TrailingZeroCount(step), positive[first], first + 1, positive[0]);
        return this;
    }
}

// How the bits that turn signs may be set: any of them, or an even number only.
internal enum SignForm
{
    None,
    Free,
    Even,
}

// What an offset's number is multiplied by: nothing, the block's scale, or the block's scale and the group's multiplier.
internal enum OffsetTie
{
    None,
    Block,
    Group,
}

// What the patterns of a code stand for: a level each (Size 1, ascending), or an entry of Size levels each.
internal sealed class CodeBook
{
    public required int Size { get; init; }

    public required int Count { get; init; }

    public required float[] Levels { get; init; }

    public required uint[] Patterns { get; init; }

    private float[][]? _free;

    /// <summary>
    /// The levels of each value of an entry whose levels are free of each other (every combination is there): it is as many
    /// plain values stored together. Null for any other.
    /// </summary>
    public float[][]? FreeLevels()
    {
        _free ??= [.. Enumerable.Range(0, Size).Select(j => Enumerable.Range(0, Count).Select(e => Levels[e * Size + j]).Distinct().Order().ToArray())];
        return _free.Aggregate(1L, (n, l) => n * l.Length) == Count ? _free : null;
    }

    // The patterns of a NaN and the infinities, where a type with no scale has them.
    public uint? NaN { get; init; }

    public uint? Up { get; init; }

    public uint? Down { get; init; }
}

// The values one code decides, its bits, and its book for each variant of the group.
internal sealed class CodeUnit
{
    public required int[] Positions { get; init; }

    public required int[] Bits { get; init; }

    public required CodeBook[] Books { get; init; }

    /// <summary>Its values' levels where they are free of each other (<see cref="CodeBook.FreeLevels"/>), in a group without variants.</summary>
    public float[][]? FreeLevels() => Books.Length == 1 ? Books[0].FreeLevels() : null;
}

// Codes whose values' signs are stored together, apart from the levels; one code when there are none. SignPatterns: the bits
// for each set of turned values (bit j: value j of Positions), or -1 for one that cannot be stored.
internal sealed class CodeScope
{
    public required int[] Positions { get; init; }

    public int[] SignBits { get; init; } = [];

    public SignForm Signs { get; init; }

    public int[] SignPatterns { get; init; } = [];

    public required CodeUnit[] Units { get; init; }
}

// Values with a multiplier, an offset and a choice of levels of their own.
internal sealed class CodeGroup
{
    public required int[] Positions { get; init; }

    public NumberSet Scale { get; init; } = NumberSet.One;

    public NumberSet Offset { get; init; } = NumberSet.Zero;

    public int[] VariantBits { get; init; } = [];

    public int Variants => 1 << VariantBits.Length;

    public required CodeScope[] Scopes { get; init; }

    public CodeGroup With(NumberSet? scale = null, NumberSet? offset = null) =>
        new() { Positions = Positions, Scale = scale ?? Scale, Offset = offset ?? Offset, VariantBits = VariantBits, Scopes = Scopes };
}

internal sealed class BlockStructure
{
    public required int Values { get; init; }

    public required int Bytes { get; init; }

    public required NumberSet Scale { get; init; }

    public required NumberSet Offset { get; init; }

    public required CodeGroup[] Groups { get; init; }

    public OffsetTie Tie { get; init; }

    /// <summary>
    /// As many blocks as make whole 32-bit words and 64 values, taken as one: blocks with no scale have nothing in common, and
    /// a small one alone would be written a few bytes at a time. Null where the blocks are to be written one by one.
    /// </summary>
    public BlockStructure? Joined(out int blocks)
    {
        blocks = 1;
        if (Scale.Any || Offset.Any || Values >= 64 || Groups.Any(g => g.Scale.Any || g.Offset.Any))
        {
            return null;
        }

        for (blocks = (64 + Values - 1) / Values; blocks * Bytes % 4 != 0;)
        {
            blocks++;
        }

        return new BlockStructure
        {
            Values = blocks * Values, Bytes = blocks * Bytes, Scale = Scale, Offset = Offset, Groups = [.. Enumerable.Range(0, blocks).SelectMany(b => Groups.Select(g => At(g, b)))],
        };

        CodeGroup At(CodeGroup g, int b) => new()
        {
            Positions = Values1(g.Positions, b), VariantBits = Bits1(g.VariantBits, b),
            Scopes = [.. g.Scopes.Select(c => new CodeScope
            {
                Positions = Values1(c.Positions, b), SignBits = Bits1(c.SignBits, b), Signs = c.Signs, SignPatterns = c.SignPatterns,
                Units = [.. c.Units.Select(u => new CodeUnit { Positions = Values1(u.Positions, b), Bits = Bits1(u.Bits, b), Books = u.Books })],
            })],
        };

        int[] Values1(int[] positions, int b) => Array.ConvertAll(positions, i => i + b * Values);
        int[] Bits1(int[] bits, int b) => Array.ConvertAll(bits, i => i + 8 * b * Bytes);
    }
}

// Why a type cannot be written by the general method: a clause of its own ("a value depends on ...").
internal sealed class CannotWriteException(string why, bool isCertain = false) : Exception(why)
{
    // Whether another draw would say the same.
    public bool IsCertain => isCertain;
}
