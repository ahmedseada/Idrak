// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// JPEG 2000's code-block decoding (ITU-T T.800, Annex D): the three passes over each bit plane, by the MQ decoder or as
/// raw bits, into signed values with one more bit below the last plane decoded (its half, where the value most likely
/// lies). One decoder is one thread's: it keeps its working arrays from block to block.
/// <para>
/// The state of four rows of a column stands in one word (as OpenJPEG lays it out), so a column with nothing around it is
/// passed at one look: bits 0 to 17 are the significance of the 3 by 6 samples around the four (rows down from the one
/// above, three columns each), bits 18, 19, 22, 25, 28 and 31 the signs of the column's six, and from bit 20 on, every
/// third, whether a sample was refined, and the bit after it whether this plane's first pass took it.
/// </para>
/// </summary>
internal sealed class Jpeg2000BlockDecoder : IDisposable
{
    /// <summary>The code-block styles (Table A.19).</summary>
    public const int Bypass = 1, Reset = 2, TerminateAll = 4, Causal = 8, Predictable = 16, SegmentMarks = 32, HighThroughput = 64;

    /// <summary>The most bit planes a block may have: its values and their half bit then stay within 32 bits.</summary>
    public const int MostPlanes = 30;

    private const int RunContext = 17, UniformContext = 18;
    private const uint This = 1u << 4, Around = 0x1EF, Taken = 1u << 21, Refined = 1u << 20, AllTaken = Taken * 0x249, AllThis = This * 0x249;

    // By orientation (0 LL, 1 HL, 2 LH, 3 HH) << 9 | the nine samples' significance: the zero-coding context (Table D.1).
    private static readonly byte[] ZeroContexts = BuildZeroContexts();

    // By the four neighbours' significance and signs: the sign context, and in bit 7 what its decision is turned over by (Table D.3).
    private static readonly byte[] SignContexts = BuildSignContexts();

    private uint[] _flags = [];
    private int[] _values = [];
    private byte[] _joined = [];
    private int _stride;

    /// <summary>The last block's values, row by row: twice each sample, its undecoded planes at their middle.</summary>
    public Span<int> Values => _values;

    public void Dispose()
    {
        ArrayPool<uint>.Shared.Return(_flags);
        ArrayPool<int>.Shared.Return(_values);
        ArrayPool<byte>.Shared.Return(_joined);
        (_flags, _values, _joined) = ([], [], []);
    }

    /// <summary>
    /// The block's passes decoded into <see cref="Values"/>. Its data is <paramref name="file"/>'s at the block's chunks;
    /// data that ends early leaves the values at the planes decoded.
    /// </summary>
    public void Decode(ReadOnlySpan<byte> file, List<Jpeg2000Chunk> chunks, in Jpeg2000Block block, int planes, int style, int orientation)
    {
        int w = block.Width, h = block.Height;
        _stride = w + 2;
        Room(ref _values, w * h);
        Room(ref _flags, _stride * ((h + 3) / 4 + 2));
        Span<byte> contexts = stackalloc byte[32];
        Start(contexts);

        // `plane` counts the value's bits with its half bit: 1 is the last plane.
        int plane = planes, pass = 2, done = 0;
        for (int at = block.FirstChunk; at >= 0 && plane >= 1;)
        {
            // One codeword segment: its chunks (one for each layer it got data in) as one run of bytes.
            var chunk = chunks[at];
            int passes = chunk.Passes, length = chunk.Length;
            var data = file.Slice(chunk.Start, chunk.Length);
            int next = chunk.Next;
            bool cut = chunk.Cut;
            if (next >= 0 && chunks[next].Continues)
            {
                for (int k = next; k >= 0 && chunks[k].Continues; k = chunks[k].Next)
                {
                    length += chunks[k].Length;
                }

                if (_joined.Length < length)
                {
                    ArrayPool<byte>.Shared.Return(_joined);
                    _joined = ArrayPool<byte>.Shared.Rent(length);
                }

                data.CopyTo(_joined);
                int filled = data.Length;
                for (; next >= 0 && chunks[next].Continues; next = chunks[next].Next)
                {
                    var more = chunks[next];
                    file.Slice(more.Start, more.Length).CopyTo(_joined.AsSpan(filled));
                    filled += more.Length;
                    passes += more.Passes;
                    cut |= more.Cut;
                }

                data = _joined.AsSpan(0, filled);
            }

            at = next;
            bool raw = (style & Bypass) != 0 && done >= 10 && pass < 2;
            var mq = raw ? default : new MqDecoder(data);
            var bits = new RawBits(raw ? data : default);
            for (; passes > 0 && plane >= 1; passes--, done++)
            {
                if (cut && mq.PastEnd > 6)
                {
                    return;                                 // a file cut short: past here its passes would be noise
                }

                switch (pass)
                {
                    case 0 when raw:
                        RawSignificance(ref bits, w, h, plane, (style & Causal) != 0);
                        break;
                    case 0:
                        Significance(ref mq, contexts, w, h, plane, (style & Causal) != 0, orientation);
                        break;
                    case 1 when raw:
                        RawRefinement(ref bits, w, h, plane);
                        break;
                    case 1:
                        Refinement(ref mq, contexts, w, h, plane);
                        break;
                    default:
                        Cleanup(ref mq, contexts, w, h, plane, (style & Causal) != 0, orientation);
                        if ((style & SegmentMarks) != 0)
                        {
                            for (int k = 0; k < 4; k++)
                            {
                                mq.Bit(ref contexts[UniformContext]);
                            }
                        }

                        break;
                }

                if ((style & Reset) != 0)
                {
                    Start(contexts);
                }

                if (++pass == 3)
                {
                    pass = 0;
                    plane--;
                }
            }
        }
    }

    private static void Room<T>(ref T[] array, int length)
    {
        if (array.Length < length)
        {
            ArrayPool<T>.Shared.Return(array);
            array = ArrayPool<T>.Shared.Rent(length);
        }

        array.AsSpan(0, length).Clear();
    }

    private static void Start(scoped Span<byte> contexts)
    {
        contexts.Clear();
        contexts[0] = 4 << 1;
        contexts[RunContext] = 3 << 1;
        contexts[UniformContext] = 46 << 1;
    }

    // ---------------------------------------------------------------- the passes

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Significance(ref MqDecoder mq, scoped Span<byte> contexts, int w, int h, int plane, bool causal, int orientation)
    {
        int stride = _stride, value = 3 << plane >> 1;
        ref uint flags = ref MemoryMarshal.GetArrayDataReference(_flags);
        ref int values = ref MemoryMarshal.GetArrayDataReference(_values);
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref byte zero = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(ZeroContexts), orientation << 9);
        ref byte signs = ref MemoryMarshal.GetArrayDataReference(SignContexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A;
        int next = mq.Next;
        for (int y = 0; y < h; y += 4)
        {
            int rows = 3 * Math.Min(4, h - y);
            ref uint line = ref Unsafe.Add(ref flags, ((y >> 2) + 1) * stride + 1);
            for (int x = 0; x < w; x++)
            {
                ref uint at = ref Unsafe.Add(ref line, x);
                uint f = at;
                if (f == 0)
                {
                    continue;
                }

                for (int s = 0; s < rows; s += 3)
                {
                    uint here = f >> s;
                    if ((here & (This | Taken)) != 0 || (here & Around) == 0)
                    {
                        continue;
                    }

                    if (MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)Unsafe.Add(ref zero, (nint)(here & Around)))) != 0)
                    {
                        uint sign = Unsafe.Add(ref signs, (nint)SignIndex(ref at, f, s));
                        uint negative = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)(sign & 0x7F))) ^ sign >> 7;
                        Unsafe.Add(ref values, (y + s / 3) * w + x) = negative != 0 ? -value : value;
                        Mark(ref at, s, negative, stride, causal);
                        f |= at;
                    }

                    f |= Taken << s;
                }

                at = f;
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Refinement(ref MqDecoder mq, scoped Span<byte> contexts, int w, int h, int plane)
    {
        int stride = _stride, half = 1 << plane >> 1;
        ref uint flags = ref MemoryMarshal.GetArrayDataReference(_flags);
        ref int values = ref MemoryMarshal.GetArrayDataReference(_values);
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A;
        int next = mq.Next;
        for (int y = 0; y < h; y += 4)
        {
            ref uint line = ref Unsafe.Add(ref flags, ((y >> 2) + 1) * stride + 1);
            for (int x = 0; x < w; x++)
            {
                ref uint at = ref Unsafe.Add(ref line, x);
                uint f = at;
                if ((f & AllThis) == 0)
                {
                    continue;
                }

                for (int s = 0; s < 12; s += 3)
                {
                    uint here = f >> s;
                    if ((here & (This | Taken)) != This)
                    {
                        continue;
                    }

                    int context = (here & Refined) != 0 ? 16 : (here & Around) != 0 ? 15 : 14;
                    uint d = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, context));
                    ref int value = ref Unsafe.Add(ref values, (y + s / 3) * w + x);
                    value += (d != 0) ^ (value < 0) ? half : -half;
                    f |= Refined << s;
                }

                at = f;
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Cleanup(ref MqDecoder mq, scoped Span<byte> contexts, int w, int h, int plane, bool causal, int orientation)
    {
        int stride = _stride, value = 3 << plane >> 1;
        ref uint flags = ref MemoryMarshal.GetArrayDataReference(_flags);
        ref int values = ref MemoryMarshal.GetArrayDataReference(_values);
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref byte zero = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(ZeroContexts), orientation << 9);
        ref byte signs = ref MemoryMarshal.GetArrayDataReference(SignContexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A;
        int next = mq.Next;
        for (int y = 0; y < h; y += 4)
        {
            int rows = 3 * Math.Min(4, h - y);
            ref uint line = ref Unsafe.Add(ref flags, ((y >> 2) + 1) * stride + 1);
            for (int x = 0; x < w; x++)
            {
                ref uint at = ref Unsafe.Add(ref line, x);
                uint f = at;
                int s = 0;
                bool found = false;
                if (f == 0 && rows == 12)
                {
                    // Four samples with nothing around them: one decision for all, then which is the first.
                    if (MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, RunContext)) == 0)
                    {
                        continue;
                    }

                    uint first = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, UniformContext));
                    first = first << 1 | MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, UniformContext));
                    s = 3 * (int)first;
                    found = true;
                }

                for (; s < rows; s += 3)
                {
                    uint here = f >> s;
                    if (!found)
                    {
                        if ((here & (This | Taken)) != 0
                            || MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)Unsafe.Add(ref zero, (nint)(here & Around)))) == 0)
                        {
                            continue;
                        }
                    }

                    found = false;
                    uint sign = Unsafe.Add(ref signs, (nint)SignIndex(ref at, f, s));
                    uint negative = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)(sign & 0x7F))) ^ sign >> 7;
                    Unsafe.Add(ref values, (y + s / 3) * w + x) = negative != 0 ? -value : value;
                    Mark(ref at, s, negative, stride, causal);
                    f |= at;
                }

                at = f & ~AllTaken;
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
    }

    private void RawSignificance(ref RawBits bits, int w, int h, int plane, bool causal)
    {
        int stride = _stride, value = 3 << plane >> 1;
        ref uint flags = ref MemoryMarshal.GetArrayDataReference(_flags);
        for (int y = 0; y < h; y += 4)
        {
            int rows = 3 * Math.Min(4, h - y);
            ref uint line = ref Unsafe.Add(ref flags, ((y >> 2) + 1) * stride + 1);
            for (int x = 0; x < w; x++)
            {
                ref uint at = ref Unsafe.Add(ref line, x);
                for (int s = 0; at != 0 && s < rows; s += 3)
                {
                    uint here = at >> s;
                    if ((here & (This | Taken)) != 0 || (here & Around) == 0)
                    {
                        continue;
                    }

                    if (bits.Next() != 0)
                    {
                        uint negative = bits.Next();
                        _values[(y + s / 3) * w + x] = negative != 0 ? -value : value;
                        Mark(ref at, s, negative, stride, causal);
                    }

                    at |= Taken << s;
                }
            }
        }
    }

    private void RawRefinement(ref RawBits bits, int w, int h, int plane)
    {
        int stride = _stride, half = 1 << plane >> 1;
        for (int y = 0; y < h; y += 4)
        {
            var line = _flags.AsSpan(((y >> 2) + 1) * stride + 1, w);
            for (int x = 0; x < line.Length; x++)
            {
                for (int s = 0; s < 12; s += 3)
                {
                    if ((line[x] >> s & (This | Taken)) != This)
                    {
                        continue;
                    }

                    ref int value = ref _values[(y + s / 3) * w + x];
                    value += (bits.Next() != 0) ^ (value < 0) ? half : -half;
                    line[x] |= Refined << s;
                }
            }
        }
    }

    // A sample made significant: told to the words of the column, the ones beside it, and the stripes above and below.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Mark(ref uint at, int s, uint negative, int stride, bool causal)
    {
        Unsafe.Add(ref at, -1) |= 1u << 5 << s;
        at |= (negative << 19 | This) << s;
        Unsafe.Add(ref at, 1) |= 1u << 3 << s;
        if (s == 0 && !causal)
        {
            ref uint above = ref Unsafe.Add(ref at, -stride);
            Unsafe.Add(ref above, -1) |= 1u << 17;
            above |= negative << 31 | 1u << 16;
            Unsafe.Add(ref above, 1) |= 1u << 15;
        }

        if (s == 9)
        {
            ref uint below = ref Unsafe.Add(ref at, stride);
            Unsafe.Add(ref below, -1) |= 1u << 2;
            below |= negative << 18 | 1u << 1;
            Unsafe.Add(ref below, 1) |= 1u << 0;
        }
    }

    // The sign table's index: bits 1, 3, 5, 7 the significance of the samples above, before, after and below; bits 4, 0, 2, 6 their signs.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint SignIndex(ref uint at, uint f, int s) =>
        f >> s & 0xAA
        | Unsafe.Add(ref at, -1) >> (19 + s) & 0x01
        | Unsafe.Add(ref at, 1) >> (17 + s) & 0x04
        | (s == 0 ? f >> 14 : f >> (12 + s)) & 0x10
        | f >> (16 + s) & 0x40;

    private static byte[] BuildZeroContexts()
    {
        var table = new byte[4 << 9];
        for (int orientation = 0; orientation < 4; orientation++)
        {
            for (int k = 0; k < 512; k++)
            {
                int across = (k >> 3 & 1) + (k >> 5 & 1), down = (k >> 1 & 1) + (k >> 7 & 1);
                int corners = (k & 1) + (k >> 2 & 1) + (k >> 6 & 1) + (k >> 8 & 1);
                if (orientation == 1)
                {
                    (across, down) = (down, across);
                }

                table[orientation << 9 | k] = (byte)(orientation == 3
                    ? corners switch
                    {
                        >= 3 => 8,
                        2 => across + down >= 1 ? 7 : 6,
                        1 => 3 + Math.Min(2, across + down),
                        _ => Math.Min(2, across + down),
                    }
                    : across switch
                    {
                        2 => 8,
                        1 => down >= 1 ? 7 : corners >= 1 ? 6 : 5,
                        _ => down > 0 ? 2 + down : Math.Min(2, corners),
                    });
            }
        }

        return table;
    }

    private static byte[] BuildSignContexts()
    {
        var table = new byte[256];
        for (int k = 0; k < table.Length; k++)
        {
            int across = Side(3, 0) + Side(5, 2), down = Side(1, 4) + Side(7, 6);
            (across, down) = (Math.Clamp(across, -1, 1), Math.Clamp(down, -1, 1));
            bool turned = across < 0 || across == 0 && down < 0;
            if (turned)
            {
                (across, down) = (-across, -down);
            }

            int context = across == 1 ? 12 + down : 9 + down;
            table[k] = (byte)(context | (turned ? 0x80 : 0));

            int Side(int significant, int sign) => (k >> significant & 1) == 0 ? 0 : (k >> sign & 1) == 0 ? 1 : -1;
        }

        return table;
    }

    /// <summary>Bits as the bypassed passes store them: a byte after 0xFF holds seven; ones past the end.</summary>
    private ref struct RawBits(ReadOnlySpan<byte> data)
    {
        private readonly ReadOnlySpan<byte> _data = data;
        private int _position, _left;
        private uint _byte;

        public uint Next()
        {
            if (_left == 0)
            {
                bool stuffed = _byte == 0xFF;
                _byte = _position < _data.Length ? _data[_position++] : 0xFFu;
                _left = stuffed ? 7 : 8;
            }

            return _byte >> --_left & 1;
        }
    }
}
