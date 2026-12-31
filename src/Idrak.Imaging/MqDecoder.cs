// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// The MQ arithmetic decoder JBIG2 (ITU-T T.88, Annex E) and JPEG 2000 (ITU-T T.800, Annex C) share: 47 probability
/// states, a context a byte (its state twice, plus its more probable symbol). The code register holds several bytes at
/// once (a byte after 0xFF is added seven bits on, its top bit into the byte before it, as the coder's carry is), so it
/// is filled once in about five bytes rather than at each. Past the data's end, or at a marker, ones are read, as the
/// standards say.
/// <para>
/// A decoding loop keeps the register, the interval and the fill in locals (<see cref="Decode"/> is inlined, on them) and
/// puts them back when it ends; a decision here and there goes through <see cref="Bit"/>.
/// </para>
/// </summary>
internal ref struct MqDecoder
{
    // Qe, the next state after a more and a less probable symbol, whether that one turns the symbol over (Table E.1, C.2).
    private static ReadOnlySpan<ushort> Rows =>
    [
        0x5601, 1, 1, 1, 0x3401, 2, 6, 0, 0x1801, 3, 9, 0, 0x0AC1, 4, 12, 0, 0x0521, 5, 29, 0, 0x0221, 38, 33, 0,
        0x5601, 7, 6, 1, 0x5401, 8, 14, 0, 0x4801, 9, 14, 0, 0x3801, 10, 14, 0, 0x3001, 11, 17, 0, 0x2401, 12, 18, 0,
        0x1C01, 13, 20, 0, 0x1601, 29, 21, 0, 0x5601, 15, 14, 1, 0x5401, 16, 14, 0, 0x5101, 17, 15, 0, 0x4801, 18, 16, 0,
        0x3801, 19, 17, 0, 0x3401, 20, 18, 0, 0x3001, 21, 19, 0, 0x2801, 22, 19, 0, 0x2401, 23, 20, 0, 0x2201, 24, 21, 0,
        0x1C01, 25, 22, 0, 0x1801, 26, 23, 0, 0x1601, 27, 24, 0, 0x1401, 28, 25, 0, 0x1201, 29, 26, 0, 0x1101, 30, 27, 0,
        0x0AC1, 31, 28, 0, 0x09C1, 32, 29, 0, 0x08A1, 33, 30, 0, 0x0521, 34, 31, 0, 0x0441, 35, 32, 0, 0x02A1, 36, 33, 0,
        0x0221, 37, 34, 0, 0x0141, 38, 35, 0, 0x0111, 39, 36, 0, 0x0085, 40, 37, 0, 0x0049, 41, 38, 0, 0x0025, 42, 39, 0,
        0x0015, 43, 40, 0, 0x0009, 44, 41, 0, 0x0005, 45, 42, 0, 0x0001, 45, 43, 0, 0x5601, 46, 46, 0,
    ];

    // By context byte: Qe << 16 | the context after a more probable symbol << 8 | after a less probable one.
    private static readonly uint[] StateTable = BuildStates();

    private readonly ReadOnlySpan<byte> _data;
    private int _position;
    private bool _afterOnes;                 // the last byte read was 0xFF: the next is stuffed, or a marker

    public MqDecoder(ReadOnlySpan<byte> data)
    {
        _data = data;
        A = 0x8000;
        Next = 55;
        C = Refill(0, 55);
    }

    /// <summary>The code register: its 16 high bits are the ones compared, the bytes read ahead below them.</summary>
    public ulong C;

    /// <summary>The interval, 0x8000 to 0xFFFF between decisions.</summary>
    public uint A;

    /// <summary>Where in the register the next byte's low bit goes: 40 or more means one must be read.</summary>
    public int Next;

    /// <summary>The bytes of ones read past the data's end (up to six of them are read ahead of their use).</summary>
    public int PastEnd { get; private set; }

    /// <summary>The state table's first entry, for <see cref="Decode"/>.</summary>
    public static ref uint States => ref MemoryMarshal.GetArrayDataReference(StateTable);

    /// <summary>One decision under context <paramref name="cx"/>, the decoder's registers in the caller's locals.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static uint Decode(ref MqDecoder mq, scoped ref uint states, scoped ref ulong c, scoped ref uint a, scoped ref int next, scoped ref byte cx)
    {
        uint state = cx, entry = Unsafe.Add(ref states, (nint)state), qe = entry >> 16, d = state & 1;
        ulong low = (ulong)qe << 48;
        a -= qe;
        if (c >= low)
        {
            c -= low;
            if ((a & 0x8000) != 0)
            {
                return d;
            }

            if (a < qe)
            {
                d ^= 1;
                cx = (byte)entry;
            }
            else
            {
                cx = (byte)(entry >> 8);
            }
        }
        else
        {
            if (a < qe)
            {
                cx = (byte)(entry >> 8);
            }
            else
            {
                d ^= 1;
                cx = (byte)entry;
            }

            a = qe;
        }

        int n = BitOperations.LeadingZeroCount(a) - 16;
        a <<= n;
        c <<= n;
        next += n;
        if (next >= 40)
        {
            c = mq.Refill(c, next);
            next = mq.Next;
        }

        return d;
    }

    /// <summary>One decision under context <paramref name="cx"/>.</summary>
    public uint Bit(scoped ref byte cx)
    {
        ulong c = C;
        uint a = A;
        int next = Next;
        uint d = Decode(ref this, ref States, ref c, ref a, ref next, ref cx);
        (C, A, Next) = (c, a, next);
        return d;
    }

    /// <summary>The register with bytes added from bit <paramref name="next"/> down; <see cref="Next"/> is left for the following one.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public ulong Refill(ulong c, int next)
    {
        while (next >= 0)
        {
            uint b = _position < _data.Length ? _data[_position] : 0xFFu;
            if (_afterOnes)
            {
                if (b > 0x8F)
                {
                    c += 0xFFul << next;     // a marker, or the end: ones from here on
                    PastEnd++;
                    next -= 8;
                    continue;
                }

                next++;                      // seven bits after the 0xFF: its top bit is the carry's place
            }

            c += (ulong)b << next;
            next -= 8;
            _position++;
            _afterOnes = b == 0xFF;
        }

        Next = next;
        return c;
    }

    private static uint[] BuildStates()
    {
        var table = new uint[256];
        for (int s = 0; s < 47; s++)
        {
            var row = Rows.Slice(4 * s, 4);
            for (uint mps = 0; mps < 2; mps++)
            {
                table[2 * s + (int)mps] = (uint)row[0] << 16 | (uint)(row[1] << 1 | (int)mps) << 8 | (uint)(row[2] << 1 | (int)(mps ^ row[3]));
            }
        }

        // Contexts past the last state do not occur: they read as the first, so a damaged one cannot loop.
        for (int k = 94; k < table.Length; k++)
        {
            table[k] = table[k & 1];
        }

        return table;
    }
}
