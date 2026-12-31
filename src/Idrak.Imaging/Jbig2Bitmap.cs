// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace Idrak.Imaging;

/// <summary>How a JBIG2 region's pixels meet the ones under them (T.88's operators, by its numbers).</summary>
internal enum Jbig2Operator : byte
{
    Or,
    And,
    Xor,
    Xnor,
    Replace,
}

/// <summary>
/// What one JBIG2 image may take: bytes of bitmaps made (all of them together, so data of a few bytes cannot ask for
/// memory again and again) and work drawing them (so a few codes cannot place a large symbol without end).
/// </summary>
internal sealed class Jbig2Budget(long most)
{
    private const int SmallestBitmap = 64;            // what a bitmap costs beside its pixels, so empty ones are counted too

    private readonly long _most = most;
    private long _bytes = most, _work = 8 * most;

    /// <summary>The memory of a <paramref name="width"/> by <paramref name="height"/> bitmap taken, or an exception that says what asked for it.</summary>
    public int Take(long width, long height, string what)
    {
        long bytes = width < 0 || height < 0 || width > int.MaxValue || height > int.MaxValue ? long.MaxValue : (width + 7) / 8 * height;
        if (bytes > _bytes || bytes > Array.MaxLength)
        {
            throw new InvalidDataException($"{what} of {width} x {height} pixels passes the {_most.ToString("N0", CultureInfo.InvariantCulture)} bytes a JBIG2 image may take.");
        }

        _bytes -= Math.Max(bytes, SmallestBitmap);
        return (int)bytes;
    }

    /// <summary>Whether <paramref name="count"/> bitmaps of <paramref name="what"/>, however small, still have room; an exception when not.</summary>
    public void Room(long count, string what)
    {
        if (count > _bytes / SmallestBitmap)
        {
            throw new InvalidDataException($"{count.ToString("N0", CultureInfo.InvariantCulture)} {what} are more than a JBIG2 image of the size allowed holds.");
        }
    }

    /// <summary>Drawing work done (bytes touched).</summary>
    public void Work(long bytes)
    {
        _work -= Math.Max(bytes, SmallestBitmap);
        if (_work < 0)
        {
            throw new InvalidDataException("JBIG2 data draws far more than an image of the size allowed holds.");
        }
    }
}

/// <summary>A bitmap of JBIG2 data: 1 for black, rows padded to whole bytes with zeros, the first pixel in a byte's highest bit.</summary>
internal sealed class Jbig2Bitmap
{
    private readonly byte[] _data;
    private readonly int _start;

    /// <summary>A white bitmap of its own array.</summary>
    public Jbig2Bitmap(Jbig2Budget budget, long width, long height, string what)
    {
        _data = new byte[budget.Take(width, height, what)];
        (Width, Height, Stride) = ((int)width, (int)height, (int)((width + 7) / 8));
    }

    private Jbig2Bitmap(byte[] data, int start, int width, int height)
    {
        (_data, _start, Width, Height, Stride) = (data, start, width, height, (width + 7) / 8);
    }

    public int Width { get; }

    public int Height { get; }

    public int Stride { get; }

    /// <summary>The rows, one after another.</summary>
    public Span<byte> Pixels => _data.AsSpan(_start, Stride * Height);

    /// <summary>The rows' array when it is the bitmap's own.</summary>
    public byte[] Data => _start == 0 && _data.Length == Stride * Height ? _data : Pixels.ToArray();

    public Span<byte> Row(int y) => _data.AsSpan(_start + y * Stride, Stride);

    /// <summary>The bitmap with <paramref name="height"/> rows: the ones it has, then rows of <paramref name="black"/>.</summary>
    public Jbig2Bitmap Resized(Jbig2Budget budget, long height, bool black)
    {
        if (height <= Height)
        {
            return new Jbig2Bitmap(_data, _start, Width, (int)height);
        }

        var taller = new Jbig2Bitmap(budget, Width, height, "a page");
        Pixels.CopyTo(taller.Pixels);
        if (black)
        {
            taller.Fill(Height);
        }

        return taller;
    }

    /// <summary>Every row from <paramref name="first"/> black.</summary>
    public void Fill(int first = 0)
    {
        if (Stride == 0)
        {
            return;
        }

        Pixels[(first * Stride)..].Fill(0xFF);
        if ((Width & 7) != 0)
        {
            for (int y = first; y < Height; y++)
            {
                Row(y)[^1] = (byte)(0xFF00 >> (Width & 7));
            }
        }
    }

    /// <summary>The pixel at (x, y); 0 outside the bitmap.</summary>
    public uint this[int x, int y]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (uint)x < (uint)Width && (uint)y < (uint)Height ? (uint)_data[_start + y * Stride + (x >> 3)] >> (7 - (x & 7)) & 1 : 0;
    }

    /// <summary>The part <paramref name="width"/> by <paramref name="height"/> at (x, y), white where it passes the edges.</summary>
    public Jbig2Bitmap Part(Jbig2Budget budget, int x, int y, long width, long height)
    {
        var part = new Jbig2Bitmap(budget, width, height, "a part of a bitmap");
        part.Draw(this, -(long)x, -(long)y, Jbig2Operator.Replace);
        return part;
    }

    /// <summary><paramref name="source"/> drawn with its top left at (x, y), what passes the edges left out.</summary>
    public void Draw(Jbig2Bitmap source, long x, long y, Jbig2Operator how)
    {
        int top = (int)Math.Clamp(-y, 0, source.Height), bottom = (int)Math.Clamp(Height - y, 0, source.Height);
        int left = (int)Math.Clamp(-x, 0, source.Width), right = (int)Math.Clamp(Width - x, 0, source.Width);
        if (left >= right || top >= bottom)
        {
            return;
        }

        int from = (int)(x + left), to = (int)(x + right);               // the columns drawn, here
        int firstByte = from >> 3, lastByte = (to - 1) >> 3, shift = (int)(x & 7);
        uint firstMask = 0xFFu >> (from & 7), lastMask = 0xFFu & 0xFF00u >> (((to - 1) & 7) + 1);
        if (firstByte == lastByte)
        {
            firstMask &= lastMask;
        }

        int behind = (int)(((long)firstByte * 8 - (x - shift)) >> 3);     // the source's byte at the first one's left part
        for (int row = top; row < bottom; row++)
        {
            ReadOnlySpan<byte> s = source.Row(row);
            var d = Row((int)(y + row));
            d[firstByte] = Meet(d[firstByte], At(s, behind, shift), firstMask, how);
            int at = firstByte + 1, k = behind + 1;
            if (k >= 1)
            {
                for (; at + 8 <= lastByte && k + 8 <= s.Length; at += 8, k += 8)
                {
                    ulong word = BinaryPrimitives.ReadUInt64BigEndian(s[k..]);
                    if (shift != 0)
                    {
                        word = word >> shift | (ulong)s[k - 1] << (64 - shift);
                    }

                    ulong under = BinaryPrimitives.ReadUInt64BigEndian(d[at..]);
                    BinaryPrimitives.WriteUInt64BigEndian(d[at..], how switch
                    {
                        Jbig2Operator.Or => under | word,
                        Jbig2Operator.And => under & word,
                        Jbig2Operator.Xor => under ^ word,
                        Jbig2Operator.Xnor => ~(under ^ word),
                        _ => word,
                    });
                }
            }

            for (; at < lastByte; at++, k++)
            {
                d[at] = Meet(d[at], At(s, k, shift), 0xFF, how);
            }

            if (at == lastByte)
            {
                d[at] = Meet(d[at], At(s, k, shift), lastMask, how);
            }
        }

        // Eight pixels of the source's row, moved right by the shift, from its byte k and the one before.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint At(ReadOnlySpan<byte> s, int k, int shift)
        {
            uint high = (uint)(k - 1) < (uint)s.Length ? s[k - 1] : 0u, low = (uint)k < (uint)s.Length ? s[k] : 0u;
            return (high << 8 | low) >> shift & 0xFF;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static byte Meet(uint under, uint over, uint mask, Jbig2Operator how) => how switch
        {
            Jbig2Operator.Or => (byte)(under | over & mask),
            Jbig2Operator.And => (byte)(under & (over | ~mask)),
            Jbig2Operator.Xor => (byte)(under ^ over & mask),
            Jbig2Operator.Xnor => (byte)(under & ~mask | ~(under ^ over) & mask),
            _ => (byte)(under & ~mask | over & mask),
        };
    }
}
