// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// The quick forms of the two ggml formats with a block minimum (Q4_1, Q5_1): scale and minimum from a block's least and
// greatest value by a formula, as block programs (ElementType.Encoder, marked ElementType.QuickWriting), so what is written at every
// step (caches) takes about half the time a first guess of the general method takes. Weights stored to stay are searched by the
// general method, which writes the other formats always (BlockWriters.Generic).
//
// A NaN or an infinity takes no part in a block's scale and costs the block nothing but itself, and the scales are held within a
// half's range, so values past it are stored as the largest the block can hold and never as infinities. Each block is written
// from its own values alone. Where a half holds the scale (values neither past its range nor below float32's normal ones) the
// bytes are the ggml library's own, compared on a million values of each of several kinds; a small record of its bytes is a
// test's (data/gguf/ggml-encoders.bin).
internal static class GgufEncoders
{
    private const float LargestHalf = 65504f;

    private static readonly ConcurrentDictionary<int, BlockProgram?> Programs = new();

    /// <summary>The program storing the type registered with id <paramref name="id"/> quickly, the library's own types' only; null for one that has no such form.</summary>
    public static BlockProgram? Find(int id, IGgufType type) =>
        ReferenceEquals(type, GgufTypes.Default(id)) ? Programs.GetOrAdd(id, _ => Make(id) is { } encode ? BlockProgram.CreateEncoder(type.BlockValues, type.BlockBytes, encode) : null) : null;

    private static BlockEncode? Make(int id) => id switch
    {
        3 => b => Ranged(b, bits: 4),                 // Q4_1
        7 => b => Ranged(b, bits: 5),                 // Q5_1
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
}
