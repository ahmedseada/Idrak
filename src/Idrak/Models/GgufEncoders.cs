// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// The other way of GgufDecoders: values stored in the ggml formats whose codes follow from a block's extremes by a formula,
// as block programs (ElementType.Encoder), so every device that writes a cache in a type writes these. The formats whose
// scales and codes take a search have none: a method of BlockWriters writes them, or nothing does.
//
// A NaN or an infinity takes no part in a block's scale and costs the block nothing but itself, and the scales are held within a
// half's range, so values past it are stored as the largest the block can hold and never as infinities. Each block is
// written from its own values alone. Where a half holds the scale (values neither past its range nor below float32's normal
// ones) the bytes of q4_0, q4_1, q5_0, q5_1, q8_0, tq1_0 and tq2_0 are the ggml library's own, compared on a million values of
// each of several kinds; a small record of its bytes is a test's (data/gguf/formula-encoders.bin). mxfp4's are its own except
// where the better of two exponents is not the one it takes, about one block in six of ordinary weights, whose error is then
// lower.
internal static class GgufEncoders
{
    private const float LargestHalf = 65504f;

    private static readonly ConcurrentDictionary<int, BlockProgram?> Programs = new();

    /// <summary>The program storing the type registered with id <paramref name="id"/>, the library's own types' only; null for one whose codes take a search.</summary>
    public static BlockProgram? Find(int id, IGgufType type) =>
        ReferenceEquals(type, GgufTypes.Default(id)) ? Programs.GetOrAdd(id, _ => Make(id) is { } encode ? BlockProgram.CreateEncoder(type.BlockValues, type.BlockBytes, encode) : null) : null;

    private static BlockEncode? Make(int id) => id switch
    {
        2 => b => Symmetric(b, bits: 4),              // Q4_0
        3 => b => Ranged(b, bits: 4),                 // Q4_1
        6 => b => Symmetric(b, bits: 5),              // Q5_0
        7 => b => Ranged(b, bits: 5),                 // Q5_1
        8 => Q8,                                      // Q8_0
        34 => Tq1,
        35 => Tq2,
        39 => MxFp4,
        _ => null,
    };

    // A block's bytes being put together: each field at its bit, within one 32-bit word.
    private readonly struct Fields(BlockBuilder b, int bytes)
    {
        private readonly BlockValue?[] _words = new BlockValue?[(bytes + 3) / 4];

        public void Put(int bit, BlockValue value)
        {
            ref var word = ref _words[bit >> 5];
            var placed = value << (bit & 31);
            word = word is { } before ? before | placed : placed;
        }

        public BlockValue[] Words
        {
            get
            {
                var zero = b.Int(0);
                return Array.ConvertAll(_words, w => w ?? zero);
            }
        }
    }

    // The block's values, a NaN or an infinity as zero.
    private static BlockValue[] Finite(BlockBuilder b, int count)
    {
        var values = new BlockValue[count];
        for (int i = 0; i < count; i++)
        {
            var x = b.Value(i);
            values[i] = b.Select(x.Abs() < b.Float(float.PositiveInfinity), x, b.Float(0f));
        }

        return values;
    }

    private static BlockValue LargestMagnitude(BlockBuilder b, BlockValue[] values)
    {
        var most = b.Float(0f);
        foreach (var x in values)
        {
            most = b.Max(x.Abs(), most);
        }

        return most;
    }

    // A scale within what a half holds.
    private static BlockValue Scale(BlockBuilder b, BlockValue d) => b.Max(b.Min(d, b.Float(LargestHalf)), b.Float(-LargestHalf));

    // 1 / d, or 0 for a scale of zero (a block of equal values, whose codes are then all the same).
    private static BlockValue Inverse(BlockBuilder b, BlockValue d) => b.Select((d.AsInt() & int.MaxValue).Is(0), b.Float(0f), b.Float(1f) / d);

    // The whole part of a value, 0 for one below zero or a NaN.
    private static BlockValue Whole(BlockBuilder b, BlockValue x)
    {
        var from = b.Max(x, b.Float(0f));
        var near = from.Round();
        return near - b.Select(from < near.ToFloat(), b.Int(1), b.Int(0));
    }

    // A code from 0 to the largest `bits` bits hold.
    private static BlockValue Code(BlockBuilder b, BlockValue x, int bits) => b.Min(Whole(b, x), b.Int((1 << bits) - 1));

    // 32 codes of 4 bits from byte `at`, the first 16 in the low halves; a fifth bit each in the 32 bits before them.
    private static void PutCodes(Fields fields, int at, BlockValue[] codes, int bits)
    {
        for (int i = 0; i < 16; i++)
        {
            fields.Put(8 * (at + i), codes[i] & 15);
            fields.Put(8 * (at + i) + 4, codes[i + 16] & 15);
        }

        for (int i = 0; i < codes.Length && bits > 4; i++)
        {
            fields.Put(8 * (at - 4) + i, codes[i] >> 4);
        }
    }

    // A half scale and codes around the middle: (code - 2^(bits - 1)) · d, d chosen so that the value of the largest magnitude
    // is the lowest code, which reaches one step further than the highest.
    private static BlockValue[] Symmetric(BlockBuilder b, int bits)
    {
        var x = Finite(b, 32);
        BlockValue most = b.Float(0f), signed = b.Float(0f);
        foreach (var v in x)
        {
            var further = most < v.Abs();
            (most, signed) = (b.Select(further, v.Abs(), most), b.Select(further, v, signed));
        }

        int middle = 1 << (bits - 1);
        var d = Scale(b, signed / -(float)middle);
        var by = Inverse(b, d);
        int bytes = bits == 4 ? 18 : 22;
        var fields = new Fields(b, bytes);
        fields.Put(0, d.ToHalf());
        PutCodes(fields, bytes - 16, Array.ConvertAll(x, v => Code(b, v * by + (middle + 0.5f), bits)), bits);
        return fields.Words;
    }

    // A half scale and a half minimum: code · d + m, from the block's least value to its greatest.
    private static BlockValue[] Ranged(BlockBuilder b, int bits)
    {
        // A NaN or an infinity takes no part in the range, and is stored as its least value.
        BlockValue none = b.Float(float.PositiveInfinity), below = b.Float(float.NegativeInfinity), least = none, greatest = below;
        var finite = new BlockValue[32];
        for (int i = 0; i < finite.Length; i++)
        {
            var v = b.Value(i);
            finite[i] = v.Abs() < none;
            (least, greatest) = (b.Min(b.Select(finite[i], v, none), least), b.Max(b.Select(finite[i], v, below), greatest));
        }

        least = b.Select(least < none, least, b.Float(0f));
        greatest = b.Max(greatest, least);
        var x = finite.Select((f, i) => b.Select(f, b.Value(i), least)).ToArray();

        var d = Scale(b, (greatest - least) / ((1 << bits) - 1f));
        var m = Scale(b, least);
        var by = Inverse(b, d);
        int bytes = bits == 4 ? 20 : 24;
        var fields = new Fields(b, bytes);
        fields.Put(0, d.ToHalf());
        fields.Put(16, m.ToHalf());
        PutCodes(fields, bytes - 16, Array.ConvertAll(x, v => Code(b, (v - m) * by + 0.5f, bits)), bits);
        return fields.Words;
    }

    private static BlockValue[] Q8(BlockBuilder b)
    {
        var x = Finite(b, 32);
        var d = Scale(b, LargestMagnitude(b, x) / 127f);
        var by = Inverse(b, d);
        var fields = new Fields(b, 34);
        fields.Put(0, d.ToHalf());
        for (int i = 0; i < x.Length; i++)
        {
            // To the nearest whole number, a half away from zero: Round takes ties to even, so one it took down goes up.
            var size = x[i].Abs() * by;
            var near = size.Round();
            var code = b.Min(near + b.Select(size - near.ToFloat() < b.Float(0.5f), b.Int(0), b.Int(1)), b.Int(127));
            fields.Put(16 + 8 * i, b.Select(x[i] < b.Float(0f), b.Int(0) - code, code) & 0xFF);
        }

        return fields.Words;
    }

    // -1, 0 or 1 times the largest magnitude, as 0, 1 or 2: half of it and more is not zero.
    private static (BlockValue Scale, BlockValue[] Codes) Ternary(BlockBuilder b)
    {
        var x = Finite(b, 256);
        var d = Scale(b, LargestMagnitude(b, x));
        var by = Inverse(b, d);
        BlockValue zero = b.Int(0), one = b.Int(1), two = b.Int(2), half = b.Float(0.5f);
        return (d, Array.ConvertAll(x, v => b.Select(v.Abs() * by < half, one, b.Select(v < b.Float(0f), zero, two))));
    }

    private static BlockValue[] Tq1(BlockBuilder b)
    {
        var (d, t) = Ternary(b);
        var fields = new Fields(b, 54);
        fields.Put(8 * 52, d.ToHalf());

        // Five values a byte, base 3, the first the highest digit: 32 bytes of values 32 apart, 16 of values 16 apart, then
        // 4 of four values 4 apart. The number (0 to 242) is stored as the least byte its digits come back out of when
        // multiplied by 3 and shifted: 256/243 of it, rounded up.
        Digits(0, 32, 0, 5);
        Digits(32, 16, 160, 5);
        Digits(48, 4, 240, 4);
        return fields.Words;

        void Digits(int at, int apart, int first, int digits)
        {
            for (int m = 0; m < apart; m++)
            {
                var number = t[first + m];
                for (int n = 1; n < 5; n++)
                {
                    number = n < digits ? number * 3 + t[first + m + n * apart] : number * 3;
                }

                fields.Put(8 * (at + m), ((number * 256 + 242) * 17262) >> 22);          // over 243, exact for each of the 243 numbers
            }
        }
    }

    private static BlockValue[] Tq2(BlockBuilder b)
    {
        var (d, t) = Ternary(b);
        var fields = new Fields(b, 66);
        fields.Put(8 * 64, d.ToHalf());
        for (int i = 0; i < t.Length; i++)
        {
            fields.Put(8 * ((i >> 7 << 5) + (i & 31)) + 2 * ((i >> 5) & 3), t[i]);   // four values a byte, 32 apart
        }

        return fields.Words;
    }

    // The code of a magnitude in half units, rounded up: the nearest of 0, 1, 2, 3, 4, 6, 8 and 12 units (a tie to the lower),
    // and that value.
    private static readonly BlockTable Fp4Codes = new([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7]);
    private static readonly BlockTable Fp4Values = new([0f, 1f, 2f, 3f, 4f, 6f, 8f, 12f]);

    // One power of two for the block and 32 FP4 values. The largest magnitude is 8 to 16 units under the lower exponent, which
    // clips what passes 12, and 4 to 8 under the next, which clips nothing but has coarser steps: the one whose values are
    // nearer is stored.
    private static BlockValue[] MxFp4(BlockBuilder b)
    {
        var x = Finite(b, 32);
        var most = LargestMagnitude(b, x);
        var lower = b.Max(((most.AsInt() >> 23) & 0xFF) - 2, b.Int(0));      // floor(log2 most) + 125
        var higher = b.Min(lower + 1, b.Int(252));                           // 253's largest value passes float32's
        var (codes, error) = Under(lower, b.Float(1f));
        var (coarser, other) = Under(higher, b.Select(lower < 252, b.Float(2f), b.Float(1f)));
        var up = other < error;
        var fields = new Fields(b, 17);
        fields.Put(0, b.Select(up, higher, lower));
        for (int i = 0; i < 16; i++)
        {
            fields.Put(8 + 8 * i, b.Select(up, coarser[i], codes[i]));
            fields.Put(12 + 8 * i, b.Select(up, coarser[i + 16], codes[i + 16]));
        }

        return fields.Words;

        // The codes under the unit 2^(e - 128), `coarse` lower ones, and their squared error in the lower one.
        (BlockValue[] Codes, BlockValue Error) Under(BlockValue e, BlockValue coarse)
        {
            // Twice 1 / unit is 2^(129 - e), which passes float32's range at both ends: multiplied in as two powers of two.
            BlockValue first = ((b.Int(129) - (e >> 1)) << 23).AsFloat(), second = ((b.Int(254) - ((e + 1) >> 1)) << 23).AsFloat();
            var sum = b.Float(0f);
            var result = new BlockValue[x.Length];
            for (int i = 0; i < x.Length; i++)
            {
                var size = x[i].Abs() * first * second;
                var near = size.Round();
                var up = near + b.Select(near.ToFloat() < size, b.Int(1), b.Int(0));
                var code = b.Table(Fp4Codes, b.Min(up, b.Int(21)));
                var off = (size * 0.5f - b.Table(Fp4Values, code)) * coarse;
                sum += off * off;
                result[i] = b.Select(x[i] < b.Float(0f), b.Select(code.Is(0), code, code | 8), code);
            }

            return (result, sum);
        }
    }
}
