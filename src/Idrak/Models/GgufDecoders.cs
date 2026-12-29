// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// ggml's block formats as block programs (ElementType.Decoder): each value as GgufFile.DequantizeBlock gives it, its float
// products and sums in the same order, so every device decodes them bit for bit. i is the value's position in the block.
internal static class GgufDecoders
{
    private static readonly ConcurrentDictionary<int, BlockProgram?> Programs = new();

    /// <summary>The program of the type registered with id <paramref name="id"/>: the library's own types' only (an app's type over one of them decodes as the app says).</summary>
    public static BlockProgram? Find(int id, IGgufType type) =>
        ReferenceEquals(type, GgufTypes.Default(id)) ? Programs.GetOrAdd(id, _ => Make(id)?.Invoke(type.BlockValues, type.BlockBytes)) : null;

    private static Func<int, int, BlockProgram>? Make(int id)
    {
        BlockDecode? decode = id switch
        {
            2 => (b, i) => (Nibble(b, 2, i) - 8).ToFloat() * b.Half(0),                                    // Q4_0
            3 => (b, i) => Nibble(b, 4, i).ToFloat() * b.Half(0) + b.Half(2),                              // Q4_1
            6 => (b, i) => ((Nibble(b, 6, i) | Fifth(b, 2, i)) - 16).ToFloat() * b.Half(0),                // Q5_0
            7 => (b, i) => (Nibble(b, 8, i) | Fifth(b, 4, i)).ToFloat() * b.Half(0) + b.Half(2),           // Q5_1
            8 => (b, i) => b.SByte(i + 2).ToFloat() * b.Half(0),                                           // Q8_0
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            20 => (b, i) => b.Half(0) * b.Table(Iq4, Nibble(b, 2, i)).ToFloat(),                           // IQ4_NL
            23 => Iq4Xs,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            22 => Iq2S,
            18 => Iq3Xxs,
            21 => Iq3S,
            19 => Iq1S,
            29 => Iq1M,
            34 => Tq1,
            35 => (b, i) => b.Half(64) * (((b.Byte((i >> 7 << 5) + (i & 31)) >> (((i >> 5) & 3) << 1)) & 3) - 1).ToFloat(),   // TQ2_0
            39 => MxFp4,
            _ => null,
        };
        return decode is null ? null : (values, bytes) => BlockProgram.Create(values, bytes, decode);
    }

    private static readonly BlockTable Iq4 = new([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]);
    private static readonly BlockTable Mxfp4 = new([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);
    private static readonly BlockTable Powers = new([1, 3, 9, 27, 81]);
    private static readonly BlockTable KSigns = Table(GgufGrids.KSigns);
    private static readonly Lazy<BlockTable> GridIq2Xxs = new(() => Table(GgufGrids.IQ2XXS)), GridIq2Xs = new(() => Table(GgufGrids.IQ2XS)), GridIq2S = new(() => Table(GgufGrids.IQ2S)),
        GridIq3Xxs = new(() => Table(GgufGrids.IQ3XXS)), GridIq3S = new(() => Table(GgufGrids.IQ3S)), GridIq1S = new(() => Table(GgufGrids.IQ1S));

    // Bytes (a grid's values, the sign masks) packed four a word, as Entry reads them.
    private static BlockTable Table<T>(ReadOnlySpan<T> values)
        where T : unmanaged, System.Numerics.IBinaryInteger<T>
    {
        var words = new int[(values.Length + 3) / 4];
        for (int i = 0; i < values.Length; i++)
        {
            words[i >> 2] |= (int.CreateTruncating(values[i]) & 0xFF) << (8 * (i & 3));
        }

        return new BlockTable(words);
    }

    // Byte `at` of a packed table.
    private static BlockValue Entry(BlockBuilder b, BlockTable table, BlockValue at) => (b.Table(table, at >> 2) >> ((at & 3) << 3)) & 0xFF;

    // Value i of 32 nibbles from byte `at`: the low nibbles of 16 bytes, then their high ones.
    private static BlockValue Nibble(BlockBuilder b, int at, BlockValue i) => (b.Byte((i & 15) + at) >> ((i >> 4) << 2)) & 15;

    // Value i's fifth bit, at 16: bit i of the 32 from byte `at`.
    private static BlockValue Fifth(BlockBuilder b, int at, BlockValue i) => ((b.UInt32(at) >> i) & 1) << 4;

    // The 6-bit scale and minimum of sub-block j (0 to 7) in the 12 bytes from byte `at` (GgufFile.ScaleMin).
    private static (BlockValue Scale, BlockValue Min) ScaleMin(BlockBuilder b, int at, BlockValue j)
    {
        // Words 0 to 2: j's low byte is byte j & 3 of each.
        var shift = (j & 3) << 3;
        BlockValue w0 = b.UInt32(at) >> shift, w1 = b.UInt32(at + 4) >> shift, w2 = b.UInt32(at + 8) >> shift;
        var low = j < 4;
        return (b.Select(low, w0 & 63, (w2 & 15) | (((w0 >> 6) & 3) << 4)),
            b.Select(low, w1 & 63, ((w2 >> 4) & 15) | (((w1 >> 6) & 3) << 4)));
    }

    private static BlockValue Q2K(BlockBuilder b, BlockValue i)
    {
        var sc = b.Byte(i >> 4);
        BlockValue dl = b.Half(80) * (sc & 15).ToFloat(), ml = b.Half(82) * (sc >> 4).ToFloat();
        var q = (b.Byte((i >> 7 << 5) + (i & 31) + 16) >> (((i >> 5) & 3) << 1)) & 3;
        return dl * q.ToFloat() - ml;
    }

    private static BlockValue Q3K(BlockBuilder b, BlockValue i)
    {
        // Scale j's low 4 bits in bytes 96 to 103 (j below 8 the low nibbles), its high 2 in bytes 104 to 107.
        var j = i >> 4;
        var low = (b.Byte((j & 7) + 96) >> ((j >> 3) << 2)) & 15;
        var high = (b.Byte((j & 3) + 104) >> ((j >> 2) << 1)) & 3;
        var dl = b.Half(108) * ((low | (high << 4)) - 32).ToFloat();
        var q = (b.Byte((i >> 7 << 5) + (i & 31) + 32) >> (((i >> 5) & 3) << 1)) & 3;
        var h = (b.Byte(i & 31) >> (i >> 5)) & 1;
        return dl * (q + (h << 2) - 4).ToFloat();
    }

    private static BlockValue Q4K(BlockBuilder b, BlockValue i)
    {
        var (sc, m) = ScaleMin(b, 4, i >> 5);
        var q = (b.Byte((i >> 6 << 5) + (i & 31) + 16) >> (((i >> 5) & 1) << 2)) & 15;
        return b.Half(0) * sc.ToFloat() * q.ToFloat() - b.Half(2) * m.ToFloat();
    }

    private static BlockValue Q5K(BlockBuilder b, BlockValue i)
    {
        var (sc, m) = ScaleMin(b, 4, i >> 5);
        var q = (b.Byte((i >> 6 << 5) + (i & 31) + 48) >> (((i >> 5) & 1) << 2)) & 15;
        var h = (b.Byte((i & 31) + 16) >> (i >> 5)) & 1;
        return b.Half(0) * sc.ToFloat() * (q | (h << 4)).ToFloat() - b.Half(2) * m.ToFloat();
    }

    private static BlockValue Q6K(BlockBuilder b, BlockValue i)
    {
        // Rows of 32 values: two of low nibbles over 64 bytes, then two of their high ones; 2 high bits each in qh.
        BlockValue half = i >> 7, row = (i >> 5) & 3, l = i & 31;
        var ql = (b.Byte((half << 6) + ((row & 1) << 5) + l) >> ((row >> 1) << 2)) & 15;
        var qh = (b.Byte((half << 5) + l + 128) >> (row << 1)) & 3;
        return b.Half(208) * b.SByte((i >> 4) + 192).ToFloat() * ((ql | (qh << 4)) - 32).ToFloat();
    }

    private static BlockValue Iq4Xs(BlockBuilder b, BlockValue i)
    {
        var ib = i >> 5;
        var ls = ((b.Byte((ib >> 1) + 4) >> ((ib & 1) << 2)) & 15) | (((b.UInt16(2) >> (ib << 1)) & 3) << 4);
        var q = (b.Byte((ib << 4) + (i & 15) + 8) >> (((i >> 4) & 1) << 2)) & 15;
        return b.Half(0) * (ls - 32).ToFloat() * b.Table(Iq4, q).ToFloat();
    }

    // scale · the grid's value · ±1 by the sign's bit (multiplied, as ggml does).
    private static BlockValue Signed(BlockBuilder b, BlockValue scale, BlockValue grid, BlockValue bit) =>
        scale * grid.ToFloat() * (b.Int(1) - ((bit & 1) << 1)).ToFloat();

    private static BlockValue Iq2Xxs(BlockBuilder b, BlockValue i)
    {
        BlockValue ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
        var signs = b.UInt32((ib << 3) + 6);
        var db = b.Half(0) * ((signs >> 28).ToFloat() + 0.5f) * 0.25f;
        var g = b.Byte((ib << 3) + l + 2);
        return Signed(b, db, Entry(b, GridIq2Xxs.Value, (g << 3) + j), Entry(b, KSigns, (signs >> (l * 7)) & 127) >> j);
    }

    private static BlockValue Iq2Xs(BlockBuilder b, BlockValue i)
    {
        BlockValue k = i >> 4, j = i & 7;
        var db = b.Half(0) * (((b.Byte((k >> 1) + 66) >> ((k & 1) << 2)) & 15).ToFloat() + 0.5f) * 0.25f;
        var q = b.UInt16((i >> 3 << 1) + 2);
        return Signed(b, db, Entry(b, GridIq2Xs.Value, ((q & 511) << 3) + j), Entry(b, KSigns, q >> 9) >> j);
    }

    private static BlockValue Iq2S(BlockBuilder b, BlockValue i)
    {
        BlockValue k = i >> 4, e = i >> 3, j = i & 7;
        var db = b.Half(0) * (((b.Byte((k >> 1) + 74) >> ((k & 1) << 2)) & 15).ToFloat() + 0.5f) * 0.25f;
        var g = b.Byte(e + 2) | (((b.Byte((e >> 2) + 66) >> ((e & 3) << 1)) & 3) << 8);
        return Signed(b, db, Entry(b, GridIq2S.Value, (g << 3) + j), b.Byte(e + 34) >> j);
    }

    private static BlockValue Iq3Xxs(BlockBuilder b, BlockValue i)
    {
        BlockValue ib = i >> 5, l = (i >> 3) & 3;
        var aux = b.UInt32((ib << 2) + 66);
        var db = b.Half(0) * ((aux >> 28).ToFloat() + 0.5f) * 0.5f;
        var g = b.Byte((i >> 2) + 2);
        return Signed(b, db, Entry(b, GridIq3Xxs.Value, (g << 2) + (i & 3)), Entry(b, KSigns, (aux >> (l * 7)) & 127) >> (i & 7));
    }

    private static BlockValue Iq3S(BlockBuilder b, BlockValue i)
    {
        BlockValue ib = i >> 5, e = i >> 2;
        var db = b.Half(0) * ((((b.Byte((ib >> 1) + 106) >> ((ib & 1) << 2)) & 15) << 1) + 1).ToFloat();
        var g = b.Byte(e + 2) | (((b.Byte((e >> 3) + 66) >> (e & 7)) & 1) << 8);
        return Signed(b, db, Entry(b, GridIq3S.Value, (g << 2) + (i & 3)), b.Byte((i >> 3) + 74) >> (i & 7));
    }

    // scale · (the grid's signed value ± 1/8), the grid's bytes signed.
    private static BlockValue Ternary(BlockBuilder b, BlockValue scale, BlockValue g, BlockValue i, BlockValue negative) =>
        scale * (Entry(b, GridIq1S.Value, (g << 3) + (i & 7)).SignExtend(8).ToFloat() + b.Select(negative.Is(0), b.Float(0.125f), b.Float(-0.125f)));

    private static BlockValue Iq1S(BlockBuilder b, BlockValue i)
    {
        BlockValue ib = i >> 5, e = i >> 3;
        var h = b.UInt16((ib << 1) + 34);
        var dl = b.Half(0) * ((((h >> 12) & 7) << 1) + 1).ToFloat();
        var g = b.Byte(e + 2) | (((h >> ((e & 3) * 3)) & 7) << 8);
        return Ternary(b, dl, g, i, h >> 15);
    }

    private static BlockValue Iq1M(BlockBuilder b, BlockValue i)
    {
        // The block's float16 scale is the top nibbles of the four scale words.
        BlockValue m = i >> 4, e = i >> 3;
        var d = (((b.UInt16(48) & 0xF000) >> 12) | ((b.UInt16(50) & 0xF000) >> 8) | ((b.UInt16(52) & 0xF000) >> 4) | (b.UInt16(54) & 0xF000)).HalfToFloat();
        var dl = d * ((((b.UInt16((m >> 2 << 1) + 48) >> ((m & 3) * 3)) & 7) << 1) + 1).ToFloat();
        var q = (b.Byte((e >> 1) + 32) >> ((e & 1) << 2)) & 15;
        return Ternary(b, dl, b.Byte(e) | ((q & 7) << 8), i, q >> 3);
    }

    private static BlockValue Tq1(BlockBuilder b, BlockValue i)
    {
        // Values 0-159: digit i / 32 of bytes 0-31; 160-239: digit of bytes 32-47; 240-255: digit of bytes 48-51.
        BlockValue r = i - 160, t = i - 240;
        BlockValue first = i < 160, second = i < 240;
        var at = b.Select(first, i & 31, b.Select(second, (i & 15) + 32, (i & 3) + 48));
        var digit = b.Select(first, i >> 5, b.Select(second, (r >> 4) & 7, (t >> 2) & 3));
        var q = (b.Byte(at) * b.Table(Powers, digit)) & 0xFF;
        return b.Half(52) * (((q * 3) >> 8) - 1).ToFloat();
    }

    private static BlockValue MxFp4(BlockBuilder b, BlockValue i)
    {
        var e = b.Byte(0);
        var d = b.Select(e < 2, b.Int(0x00200000) << (e & 1), (e - 1) << 23).AsFloat();
        return d * b.Table(Mxfp4, Nibble(b, 1, i)).ToFloat();
    }
}
