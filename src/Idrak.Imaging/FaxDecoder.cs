// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Imaging;

/// <summary>
/// Fax rows (ITU-T T.4 one- and two-dimensional, T.6): each row as the columns where its colour changes, coded by run
/// lengths or against the row above, painted into packed bits with 1 for black. <see cref="CcittCodec"/> and JBIG2's MMR
/// regions read their rows here.
/// </summary>
internal static class FaxDecoder
{
    private const int LookBits = 13;                       // the longest run code

    // The run codes of T.4, tables 2 and 3: runs 0 to 63, then 64 to 1728 in steps of 64; the last thirteen (1792 to
    // 2560) are both colours'.
    private const string WhiteCodes =
        "00110101 000111 0111 1000 1011 1100 1110 1111 10011 10100 00111 01000 001000 000011 110100 110101 101010 101011 0100111 0001100 0001000 "
        + "0010111 0000011 0000100 0101000 0101011 0010011 0100100 0011000 00000010 00000011 00011010 00011011 00010010 00010011 00010100 00010101 "
        + "00010110 00010111 00101000 00101001 00101010 00101011 00101100 00101101 00000100 00000101 00001010 00001011 01010010 01010011 01010100 "
        + "01010101 00100100 00100101 01011000 01011001 01011010 01011011 01001010 01001011 00110010 00110011 00110100 "
        + "11011 10010 010111 0110111 00110110 00110111 01100100 01100101 01101000 01100111 011001100 011001101 011010010 011010011 011010100 "
        + "011010101 011010110 011010111 011011000 011011001 011011010 011011011 010011000 010011001 010011010 011000 010011011";

    private const string BlackCodes =
        "0000110111 010 11 10 011 0011 0010 00011 000101 000100 0000100 0000101 0000111 00000100 00000111 000011000 0000010111 0000011000 "
        + "0000001000 00001100111 00001101000 00001101100 00000110111 00000101000 00000010111 00000011000 000011001010 000011001011 000011001100 "
        + "000011001101 000001101000 000001101001 000001101010 000001101011 000011010010 000011010011 000011010100 000011010101 000011010110 "
        + "000011010111 000001101100 000001101101 000011011010 000011011011 000001010100 000001010101 000001010110 000001010111 000001100100 "
        + "000001100101 000001010010 000001010011 000000100100 000000110111 000000111000 000000100111 000000101000 000001011000 000001011001 "
        + "000000101011 000000101100 000001011010 000001100110 000001100111 "
        + "0000001111 000011001000 000011001001 000001011011 000000110011 000000110100 000000110101 0000001101100 0000001101101 0000001001010 "
        + "0000001001011 0000001001100 0000001001101 0000001110010 0000001110011 0000001110100 0000001110101 0000001110110 0000001110111 "
        + "0000001010010 0000001010011 0000001010100 0000001010101 0000001011010 0000001011011 0000001100100 0000001100101";

    private const string LongCodes =
        "00000001000 00000001100 00000001101 000000010010 000000010011 000000010100 000000010101 000000010110 000000010111 000000011100 "
        + "000000011101 000000011110 000000011111";

    // By the next 13 bits: the run << 4 | its code's length, 0 for no code. White first, black after it.
    private static readonly ushort[] Runs = BuildRuns();

    // By the next 7 bits: the row's mode << 4 | its code's length, 0 for none (an end of line, an extension, damage).
    private static readonly byte[] Modes = BuildModes();

    private const int Pass = 1, Horizontal = 2, Vertical = 6;   // vertical modes: Vertical + the offset, 3 to 9

    /// <summary>The ints a row's changes take: one for each column, the end marks, and one more change than columns.</summary>
    public static int Changes(int columns) => columns + 8;

    /// <summary>What a row came to: whole; cut (its runs pass its end, which an encoder with another width writes: what fits stays); damaged (white from the damage on).</summary>
    public enum Row : byte
    {
        Whole,
        Cut,
        Damaged,
    }

    /// <summary>
    /// A row coded by its runs (one-dimensional): its changes into <paramref name="changes"/>, ending in marks at
    /// <paramref name="columns"/>.
    /// </summary>
    public static Row RunRow(ref FaxBits bits, Span<int> changes, int columns)
    {
        int at = 0, count = 0;
        for (int colour = 0; at < columns; colour ^= 1)
        {
            int run = Run(ref bits, colour, columns);
            if (run < 0)
            {
                return Damaged(changes, count, columns);
            }

            at += run;
            Change(changes, ref count, Math.Min(at, columns));
        }

        End(changes, count, columns);
        return at > columns ? Row.Cut : Row.Whole;
    }

    /// <summary>A row coded against <paramref name="above"/> (two-dimensional, and every row of T.6).</summary>
    public static Row ReferenceRow(ref FaxBits bits, ReadOnlySpan<int> above, Span<int> changes, int columns)
    {
        int at = 0, count = 0, colour = 0, i = 0;          // above[i]: the first change past `at` into the other colour
        var row = Row.Whole;
        ReadOnlySpan<byte> modes = Modes;
        while (at < columns)
        {
            int mode = modes[(int)bits.Peek(7)];
            bits.Skip(mode & 15);
            mode >>= 4;
            if (mode >= Vertical - 3)
            {
                int to = above[i] + mode - Vertical;
                if (to < at)
                {
                    return Damaged(changes, count, columns);
                }

                if (to > columns)
                {
                    (to, row) = (columns, Row.Cut);
                }

                Change(changes, ref count, to);
                at = to;
                colour ^= 1;
                i = i > 0 ? i - 1 : 1;                      // the changes into the other colour are the ones between
            }
            else if (mode == Pass)
            {
                at = above[i + 1];
                i += 2;
            }
            else if (mode == Horizontal)
            {
                int first = Run(ref bits, colour, columns), second = first < 0 ? -1 : Run(ref bits, colour ^ 1, columns);
                if (second < 0)
                {
                    return Damaged(changes, count, columns);
                }

                if ((long)at + first + second > columns)
                {
                    row = Row.Cut;
                    first = Math.Min(first, columns - at);
                    second = Math.Min(second, columns - at - first);
                }

                Change(changes, ref count, at + first);
                at += first + second;
                Change(changes, ref count, at);
            }
            else
            {
                return Damaged(changes, count, columns);
            }

            while (above[i] <= at && above[i] < columns)
            {
                i += 2;
            }
        }

        End(changes, count, columns);
        return row;
    }

    // A row given up at its last change: a black run that was open is not painted to the row's end.
    private static Row Damaged(Span<int> changes, int count, int columns)
    {
        End(changes, count & ~1, columns);
        return Row.Damaged;
    }

    /// <summary>The black runs of a row's changes painted (1 bits) into <paramref name="row"/>, cut to <paramref name="width"/> columns.</summary>
    public static void Paint(ReadOnlySpan<int> changes, Span<byte> row, int width)
    {
        for (int k = 0; ; k += 2)
        {
            int from = changes[k], to = Math.Min(changes[k + 1], width);
            if (from >= width)
            {
                return;
            }

            int a = from >> 3, b = to >> 3;
            int first = 0xFF >> (from & 7), last = 0xFF00 >> (to & 7) & 0xFF;
            if (a == b)
            {
                row[a] |= (byte)(first & last);
                continue;
            }

            row[a] |= (byte)first;
            row[(a + 1)..b].Fill(0xFF);
            if (last != 0)
            {
                row[b] |= (byte)last;
            }
        }
    }

    /// <summary>
    /// <paramref name="height"/> rows of T.6 (a JBIG2 MMR region) painted into <paramref name="rows"/> (clear before).
    /// The bytes it read, its end mark included when there is one, or -1 when a row is damaged (the rows before it stay).
    /// </summary>
    public static int Group4(ReadOnlySpan<byte> data, Span<byte> rows, int stride, int width, int height)
    {
        int[] first = ArrayPool<int>.Shared.Rent(Changes(width)), second = ArrayPool<int>.Shared.Rent(Changes(width));
        try
        {
            Span<int> above = first, current = second;
            End(above, 0, width);
            var bits = new FaxBits(data);
            for (int y = 0; y < height; y++)
            {
                if (ReferenceRow(ref bits, above, current, width) == Row.Damaged)
                {
                    return -1;
                }

                Paint(current, rows.Slice(y * stride, stride), width);
                var swap = above;
                above = current;
                current = swap;
            }

            if (bits.Peek(24) == 0x001001)
            {
                bits.Skip(24);
            }

            bits.Align();
            return bits.BytePosition;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(first);
            ArrayPool<int>.Shared.Return(second);
        }
    }

    /// <summary>A row with no changes (white), or the end marks after <paramref name="count"/> of them.</summary>
    public static void End(Span<int> changes, int count, int columns)
    {
        for (int k = 0; k < 5; k++)
        {
            changes[count + k] = columns;
        }
    }

    // A change at `at`; one where the last already is ends a run of no pixels, so neither is a change.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Change(Span<int> changes, ref int count, int at)
    {
        if (count > 0 && changes[count - 1] == at)
        {
            count--;
        }
        else
        {
            changes[count++] = at;
        }
    }

    // A run of `colour` (0 white, 1 black): its make-up codes and its last one; -1 when a code is damaged. A run past the
    // row's end is given as far as it was read.
    private static int Run(ref FaxBits bits, int colour, int columns)
    {
        int total = 0;
        while (true)
        {
            int entry = Runs[(colour << LookBits) + (int)bits.Peek(LookBits)];
            if (entry == 0)
            {
                return -1;
            }

            bits.Skip(entry & 15);
            total += entry >> 4;
            if (entry >> 4 < 64 || total > columns)
            {
                return total;
            }
        }
    }

    private static ushort[] BuildRuns()
    {
        var table = new ushort[2 << LookBits];
        for (int colour = 0; colour < 2; colour++)
        {
            string[] codes = (colour == 0 ? WhiteCodes : BlackCodes).Split(' '), longer = LongCodes.Split(' ');
            for (int k = 0; k < codes.Length; k++)
            {
                Put(table.AsSpan(colour << LookBits, 1 << LookBits), codes[k], k < 64 ? k : (k - 63) * 64);
            }

            for (int k = 0; k < longer.Length; k++)
            {
                Put(table.AsSpan(colour << LookBits, 1 << LookBits), longer[k], 1792 + 64 * k);
            }
        }

        return table;

        static void Put(Span<ushort> table, string code, int run)
        {
            int free = LookBits - code.Length;
            table.Slice(Convert.ToInt32(code, 2) << free, 1 << free).Fill((ushort)(run << 4 | code.Length));
        }
    }

    private static byte[] BuildModes()
    {
        var table = new byte[128];
        Put("0001", Pass);
        Put("001", Horizontal);
        Put("1", Vertical);
        Put("011", Vertical + 1);
        Put("000011", Vertical + 2);
        Put("0000011", Vertical + 3);
        Put("010", Vertical - 1);
        Put("000010", Vertical - 2);
        Put("0000010", Vertical - 3);
        return table;

        void Put(string code, int mode)
        {
            int free = 7 - code.Length;
            table.AsSpan(Convert.ToInt32(code, 2) << free, 1 << free).Fill((byte)(mode << 4 | code.Length));
        }
    }
}

/// <summary>Bits read from bytes, most significant first; past the end they are zeros.</summary>
internal ref struct FaxBits(ReadOnlySpan<byte> data)
{
    private readonly ReadOnlySpan<byte> _data = data;
    private ulong _bits;              // the next bits at the top
    private int _count, _position;    // the bits held (below none once zeros past the end were taken), the byte after them

    /// <summary>Whether bits of the data are left.</summary>
    public readonly bool Any => _count > 0 || _position < _data.Length;

    /// <summary>Whether bits past the end were taken.</summary>
    public readonly bool Overrun => _count < 0;

    /// <summary>To the start of byte <paramref name="position"/> (the end when there is none).</summary>
    public void Seek(int position)
    {
        _position = Math.Clamp(position, 0, _data.Length);
        _bits = 0;
        _count = 0;
    }

    /// <summary>Whether nothing but zeros is left of the data (no row starts there).</summary>
    public bool Ends
    {
        get
        {
            Peek(24);
            return _bits == 0 && _position >= _data.Length;
        }
    }

    /// <summary>The byte the next bit is in (or the one after, at its start).</summary>
    public readonly int BytePosition => Math.Min(_data.Length, _position - (_count + 7 >> 3));

    /// <summary>The next <paramref name="n"/> bits (up to 24), not taken.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public uint Peek(int n)
    {
        if (_count < n)
        {
            Fill();
        }

        return (uint)(_bits >> (64 - n));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Skip(int n)
    {
        _bits <<= n;
        _count -= n;
    }

    /// <summary>The next <paramref name="n"/> bits (up to 24), taken.</summary>
    public uint Read(int n)
    {
        if (n == 0)
        {
            return 0;
        }

        uint value = Peek(n);
        Skip(n);
        return value;
    }

    /// <summary>To the next whole byte.</summary>
    public void Align()
    {
        if (_count > 0)
        {
            Skip(_count & 7);
        }
    }

    /// <summary>Past the end-of-line code that starts here (at least eleven zeros and a one), when one does.</summary>
    public bool TryEndOfLine()
    {
        var ahead = this;
        long zeros = 0;
        while (ahead.Any)
        {
            ahead.Peek(24);
            int n = Math.Min(BitOperations.LeadingZeroCount(ahead._bits), ahead._count);
            zeros += n;
            bool one = n < ahead._count;
            ahead.Skip(one ? n + 1 : n);
            if (one)
            {
                if (zeros < 11)
                {
                    return false;
                }

                this = ahead;
                return true;
            }
        }

        return false;
    }

    /// <summary>To the next end-of-line code, which is left to be read; false when there is none (the bits are then at the end).</summary>
    public bool AtNextEndOfLine()
    {
        while (Any)
        {
            var ahead = this;
            if (ahead.TryEndOfLine())
            {
                return true;
            }

            // Past this run of zeros and the one that ends it.
            while (Any)
            {
                Peek(24);
                int n = Math.Min(BitOperations.LeadingZeroCount(_bits), _count);
                bool one = n < _count;
                Skip(one ? n + 1 : n);
                if (one)
                {
                    break;
                }
            }
        }

        return false;
    }

    private void Fill()
    {
        if (_count is >= 0 and <= 32 && _position + 4 <= _data.Length)
        {
            _bits |= (ulong)BinaryPrimitives.ReadUInt32BigEndian(_data[_position..]) << (32 - _count);
            _position += 4;
            _count += 32;
            return;
        }

        while (_count <= 56 && _position < _data.Length)
        {
            _bits |= (ulong)_data[_position++] << (56 - _count);
            _count += 8;
        }
    }
}
