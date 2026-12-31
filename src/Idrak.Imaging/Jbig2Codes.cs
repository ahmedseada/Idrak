// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// A JBIG2 Huffman table (T.88, Annex B): lines of a prefix, a range's lowest value and its extra bits, with one line for
/// everything below, one for everything above and, in some, one for "out of band". The fifteen standard ones are made on
/// their first use.
/// </summary>
internal sealed class Jbig2HuffmanTable
{
    private const int LongestPrefix = 32;
    private const byte Range = 0, Below = 1, OutOfBand = 2;

    // Tables B.1 to B.15: lines of prefix length, extra bits, lowest value; "<" the line for all below (from its value
    // down), "." out of band. Lines end with ";".
    private static readonly string[] StandardLines =
    [
        "1 4 0;2 8 16;3 16 272;3 32 65808",
        "1 0 0;2 0 1;3 0 2;4 3 3;5 6 11;6 32 75;6 .",
        "8 8 -256;1 0 0;2 0 1;3 0 2;4 3 3;5 6 11;8 < -257;7 32 75;6 .",
        "1 0 1;2 0 2;3 0 3;4 3 4;5 6 12;5 32 76",
        "7 8 -255;1 0 1;2 0 2;3 0 3;4 3 4;5 6 12;7 < -256;6 32 76",
        "5 10 -2048;4 9 -1024;4 8 -512;4 7 -256;5 6 -128;5 5 -64;4 5 -32;2 7 0;3 7 128;3 8 256;4 9 512;4 10 1024;6 < -2049;6 32 2048",
        "4 9 -1024;3 8 -512;4 7 -256;5 6 -128;5 5 -64;4 5 -32;4 5 0;5 5 32;5 6 64;4 7 128;3 8 256;3 9 512;3 10 1024;5 < -1025;5 32 2048",
        "8 3 -15;9 1 -7;8 1 -5;9 0 -3;7 0 -2;4 0 -1;2 1 0;5 0 2;6 0 3;3 4 4;6 1 20;4 4 22;4 5 38;5 6 70;5 7 134;6 7 262;7 8 390;6 10 646;9 < -16;9 32 1670;2 .",
        "8 4 -31;9 2 -15;8 2 -11;9 1 -7;7 1 -5;4 1 -3;3 1 -1;3 1 1;5 1 3;6 1 5;3 5 7;6 2 39;4 5 43;4 6 75;5 7 139;5 8 267;6 8 523;7 9 779;6 11 1291;9 < -32;9 32 3339;2 .",
        "7 4 -21;8 0 -5;7 0 -4;5 0 -3;2 2 -2;5 0 2;6 0 3;7 0 4;8 0 5;2 6 6;5 5 70;6 5 102;6 6 134;6 7 198;6 8 326;6 9 582;6 10 1094;7 11 2118;8 < -22;8 32 4166;2 .",
        "1 0 1;2 1 2;4 0 4;4 1 5;5 1 7;5 2 9;6 2 13;7 2 17;7 3 21;7 4 29;7 5 45;7 6 77;7 32 141",
        "1 0 1;2 0 2;3 1 3;5 0 5;5 1 6;6 1 8;7 0 10;7 1 11;7 2 13;7 3 17;7 4 25;8 5 41;8 32 73",
        "1 0 1;3 0 2;4 0 3;5 0 4;4 1 5;3 3 7;6 1 15;6 2 17;6 3 21;6 4 29;6 5 45;7 6 77;7 32 141",
        "3 0 -2;3 0 -1;1 0 0;3 0 1;3 0 2",
        "7 4 -24;6 2 -8;5 1 -4;4 0 -2;3 0 -1;1 0 0;3 0 1;4 0 2;5 1 3;6 2 5;7 4 9;7 < -25;7 32 25",
    ];

    private static readonly Lazy<Jbig2HuffmanTable>[] Standards =
        [.. StandardLines.Select(lines => new Lazy<Jbig2HuffmanTable>(() => new Jbig2HuffmanTable(Parse(lines))))];

    // The lines in the order of their codes, and by a code's length: its first code, and where its lines start.
    private readonly Line[] _lines;
    private readonly uint[] _firstCode = new uint[LongestPrefix + 2];
    private readonly int[] _start = new int[LongestPrefix + 2];

    private Jbig2HuffmanTable(IReadOnlyList<Line> lines)
    {
        Span<int> counts = stackalloc int[LongestPrefix + 2];
        foreach (var line in lines)
        {
            counts[line.Prefix]++;
        }

        counts[0] = 0;
        ulong code = 0;
        for (int length = 1; length <= LongestPrefix; length++)
        {
            code = code + (ulong)counts[length - 1] << 1;
            if (code + (ulong)counts[length] > 1UL << length)
            {
                throw new InvalidDataException("a JBIG2 Huffman table has more codes than its lengths leave room for.");
            }

            _firstCode[length] = (uint)code;
            _start[length + 1] = _start[length] + counts[length];
        }

        _lines = new Line[_start[LongestPrefix + 1]];
        Span<int> at = stackalloc int[LongestPrefix + 2];
        _start.AsSpan().CopyTo(at);
        foreach (var line in lines)
        {
            if (line.Prefix > 0)
            {
                _lines[at[line.Prefix]++] = line;
            }
        }
    }

    /// <summary>Standard table B.<paramref name="number"/> (1 to 15).</summary>
    public static Jbig2HuffmanTable Standard(int number) => Standards[number - 1].Value;

    /// <summary>A table of codes of these lengths (0: none), each for its own index: a text region's symbols.</summary>
    public static Jbig2HuffmanTable Of(ReadOnlySpan<byte> lengths)
    {
        var lines = new Line[lengths.Length];
        for (int k = 0; k < lengths.Length; k++)
        {
            lines[k] = new Line(lengths[k], 0, k, Range);
        }

        return new Jbig2HuffmanTable(lines);
    }

    /// <summary>The table a segment of type 53 holds (B.2).</summary>
    public static Jbig2HuffmanTable Read(ReadOnlySpan<byte> data)
    {
        if (data.Length < 9)
        {
            throw new InvalidDataException("a JBIG2 table segment that is cut short.");
        }

        int flags = data[0], prefixBits = (flags >> 1 & 7) + 1, rangeBits = (flags >> 4 & 7) + 1;
        int low = System.Buffers.Binary.BinaryPrimitives.ReadInt32BigEndian(data[1..]), high = System.Buffers.Binary.BinaryPrimitives.ReadInt32BigEndian(data[5..]);
        var lines = new List<Line>();
        var bits = new FaxBits(data[9..]);
        long at = low;
        while (at < high)
        {
            int prefix = Prefix(ref bits), extra = (int)bits.Read(rangeBits);
            if (extra > 32 || bits.Overrun)
            {
                throw new InvalidDataException("a JBIG2 table segment that is damaged.");
            }

            lines.Add(new Line((byte)prefix, (byte)extra, (int)at, Range));
            at += 1L << extra;
        }

        lines.Add(new Line((byte)Prefix(ref bits), 32, unchecked(low - 1), Below));
        lines.Add(new Line((byte)Prefix(ref bits), 32, high, Range));
        if ((flags & 1) != 0)
        {
            lines.Add(new Line((byte)Prefix(ref bits), 0, 0, OutOfBand));
        }

        return bits.Overrun ? throw new InvalidDataException("a JBIG2 table segment that is cut short.") : new Jbig2HuffmanTable(lines);

        int Prefix(ref FaxBits bits)
        {
            uint length = bits.Read(prefixBits);
            return length <= LongestPrefix ? (int)length : throw new InvalidDataException($"a JBIG2 table with a prefix of {length} bits.");
        }
    }

    /// <summary>The next value; false for "out of band".</summary>
    public bool Next(ref FaxBits bits, out int value)
    {
        uint code = 0;
        for (int length = 1; length <= LongestPrefix; length++)
        {
            code = code << 1 | bits.Read(1);
            uint index = code - _firstCode[length];
            if (code >= _firstCode[length] && index < (uint)(_start[length + 1] - _start[length]))
            {
                var line = _lines[_start[length] + (int)index];
                long extra = line.Extra == 0 ? 0 : line.Extra <= 24 ? bits.Read(line.Extra) : (long)bits.Read(line.Extra - 16) << 16 | bits.Read(16);
                long found = line.Kind == Below ? line.Low - extra : line.Low + extra;
                if (bits.Overrun)
                {
                    break;
                }

                value = (int)Math.Clamp(found, int.MinValue, int.MaxValue);
                return line.Kind != OutOfBand;
            }
        }

        throw new InvalidDataException(bits.Overrun ? "JBIG2 Huffman data that is cut short." : "JBIG2 Huffman data with a code its table does not have.");
    }

    private static List<Line> Parse(string lines)
    {
        var parsed = new List<Line>();
        foreach (string line in lines.Split(';'))
        {
            var parts = line.Split(' ');
            byte prefix = byte.Parse(parts[0], System.Globalization.CultureInfo.InvariantCulture);
            parsed.Add(parts[1] switch
            {
                "." => new Line(prefix, 0, 0, OutOfBand),
                "<" => new Line(prefix, 32, int.Parse(parts[2], System.Globalization.CultureInfo.InvariantCulture), Below),
                _ => new Line(prefix, byte.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture), int.Parse(parts[2], System.Globalization.CultureInfo.InvariantCulture), Range),
            });
        }

        return parsed;
    }

    private readonly record struct Line(byte Prefix, byte Extra, int Low, byte Kind);
}

/// <summary>
/// The contexts of JBIG2's arithmetic whole-number decoders (T.88, Annex A): one set of 512 for each kind of number, and
/// the symbol numbers' own.
/// </summary>
internal sealed class Jbig2Numbers(int symbolBits)
{
    private readonly byte[] _contexts = new byte[512 * (int)Kind.Count];
    private readonly byte[] _symbols = new byte[1 << symbolBits];

    /// <summary>What is decoded: T.88's names, without the IA.</summary>
    public enum Kind
    {
        Dt,
        Fs,
        Ds,
        It,
        Ri,
        Rdw,
        Rdh,
        Rdx,
        Rdy,
        Dh,
        Dw,
        Ex,
        Ai,
        Count,
    }

    /// <summary>The bits of a symbol's number.</summary>
    public int SymbolBits { get; } = symbolBits;

    /// <summary>The next number of a kind; false for "out of band".</summary>
    public bool Next(ref MqDecoder mq, Kind kind, out int value)
    {
        var contexts = _contexts.AsSpan(512 * (int)kind, 512);
        int previous = 1;
        uint negative = Bit(ref mq, contexts, ref previous);
        (int bits, int from) = Bit(ref mq, contexts, ref previous) == 0 ? (2, 0)
            : Bit(ref mq, contexts, ref previous) == 0 ? (4, 4)
            : Bit(ref mq, contexts, ref previous) == 0 ? (6, 20)
            : Bit(ref mq, contexts, ref previous) == 0 ? (8, 84)
            : Bit(ref mq, contexts, ref previous) == 0 ? (12, 340) : (32, 4436);
        uint read = 0;
        for (int k = 0; k < bits; k++)
        {
            read = read << 1 | Bit(ref mq, contexts, ref previous);
        }

        long number = (long)read + from;
        value = (int)Math.Clamp(negative == 0 ? number : -number, int.MinValue, int.MaxValue);
        return negative == 0 || number != 0;

        static uint Bit(ref MqDecoder mq, Span<byte> contexts, ref int previous)
        {
            uint d = mq.Bit(ref contexts[previous]);
            previous = previous < 256 ? previous << 1 | (int)d : (previous << 1 | (int)d) & 511 | 256;
            return d;
        }
    }

    /// <summary>The next symbol's number.</summary>
    public int Symbol(ref MqDecoder mq)
    {
        int previous = 1;
        for (int k = 0; k < SymbolBits; k++)
        {
            previous = previous << 1 | (int)mq.Bit(ref _symbols[previous]);
        }

        return previous - (1 << SymbolBits);
    }
}
