// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>A codec's samples as an image of their own (what a standalone file of them shows), and what the codecs of packed bits share.</summary>
internal static class SampleImages
{
    // By a byte of 1-bit samples: its eight samples as bytes of 0 or 255, the first in the lowest byte.
    private static readonly ulong[] Bits = BuildBits();

    /// <summary>
    /// The image the samples show: one component as grey, three as red, green and blue, four as cyan, magenta, yellow and
    /// black ink (made RGB as Pillow makes it), any other number by its first as grey. Samples of up to 8 bits become 8-bit
    /// planes, 16-bit ones values.
    /// </summary>
    public static ImageData ToImage(ImageSamples samples)
    {
        int w = samples.Width, h = samples.Height, components = samples.Planes.Count is 3 or 4 ? samples.Planes.Count : 1;
        if (samples.Bits == 16)
        {
            return Values(samples, components);
        }

        var planes = new byte[components][];
        for (int c = 0; c < components; c++)
        {
            planes[c] = Bytes(samples.Planes[c], samples.Bits, w, h, samples.RowBytes);
        }

        if (components == 4)
        {
            var (red, green, blue, black) = (planes[0], planes[1], planes[2], planes[3]);
            HostParallel.For(h, Math.Max(1, (1 << 16) / w), (first, last) =>
            {
                for (int i = first * w; i < last * w; i++)
                {
                    int light = 255 - black[i];
                    red[i] = Ink(red[i], light);
                    green[i] = Ink(green[i], light);
                    blue[i] = Ink(blue[i], light);
                }
            });
            planes = [red, green, blue];
        }

        return new ImageData(planes, h, w, ImageLevels.UnitLevels);

        // Pillow's CMYK to RGB: the light the black leaves, less the ink's share of it, rounded.
        static byte Ink(int ink, int light)
        {
            int t = ink * light + 128;
            return (byte)(light - (((t >> 8) + t) >> 8));
        }
    }

    /// <summary>A plane of up to 8 bits a sample as whole bytes, 0 to 255: the plane's own array when it is one of 8 bits.</summary>
    public static byte[] Bytes(ReadOnlyMemory<byte> plane, int bits, int width, int height, int rowBytes)
    {
        if (bits == 8 && MemoryMarshal.TryGetArray(plane, out var whole) && whole.Offset == 0 && whole.Array!.Length == (long)width * height)
        {
            return whole.Array;
        }

        var values = GC.AllocateUninitializedArray<byte>(checked(width * height));
        HostParallel.For(height, Math.Max(1, (1 << 18) / width), (first, last) =>
        {
            var source = plane.Span;
            for (int y = first; y < last; y++)
            {
                Row(source.Slice(y * rowBytes, rowBytes), bits, values.AsSpan(y * width, width));
            }
        });
        return values;
    }

    /// <summary>Every bit turned over (black as 1 to black as 0, and back).</summary>
    public static void Invert(Span<byte> bytes)
    {
        int i = 0;
        for (; i <= bytes.Length - Vector<byte>.Count; i += Vector<byte>.Count)
        {
            (~new Vector<byte>(bytes[i..])).CopyTo(bytes[i..]);
        }

        for (; i < bytes.Length; i++)
        {
            bytes[i] = (byte)~bytes[i];
        }
    }

    private static void Row(ReadOnlySpan<byte> source, int bits, Span<byte> target)
    {
        if (bits == 8)
        {
            source[..target.Length].CopyTo(target);
            return;
        }

        int x = 0;
        if (bits == 1)
        {
            for (; x <= target.Length - 8; x += 8)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(target[x..], Bits[source[x >> 3]]);
            }
        }

        int most = (1 << bits) - 1, scale = 255 / most;
        for (; x < target.Length; x++)
        {
            int at = x * bits;
            target[x] = (byte)((source[at >> 3] >> (8 - bits - (at & 7)) & most) * scale);
        }
    }

    private static ImageData Values(ImageSamples samples, int components)
    {
        int w = samples.Width, h = samples.Height, channels = components == 1 ? 1 : 3, size = checked(w * h);
        var values = GC.AllocateUninitializedArray<float>(checked(channels * size));
        HostParallel.For(h, Math.Max(1, (1 << 16) / (w * components)), (first, last) =>
        {
            for (int c = 0; c < channels; c++)
            {
                var plane = samples.Planes[c].Span;
                var black = components == 4 ? samples.Planes[3].Span : default;
                for (int i = first * w; i < last * w; i++)
                {
                    int sample = BinaryPrimitives.ReadUInt16BigEndian(plane[(2 * i)..]);
                    values[c * size + i] = components == 4
                        ? (65535 - sample) / 65535f * ((65535 - BinaryPrimitives.ReadUInt16BigEndian(black[(2 * i)..])) / 65535f)
                        : sample / 65535f;
                }
            }
        });
        return new ImageData(values, channels, h, w);
    }

    private static ulong[] BuildBits()
    {
        var table = new ulong[256];
        for (int b = 0; b < 256; b++)
        {
            for (int k = 0; k < 8; k++)
            {
                table[b] |= (b >> (7 - k) & 1) == 0 ? 0UL : 0xFFUL << (8 * k);
            }
        }

        return table;
    }
}

/// <summary>A segment's fields read in order, big-endian; one past its end is an exception saying <paramref name="cut"/>.</summary>
internal ref struct ByteFields(ReadOnlySpan<byte> data, string cut = "it is cut short")
{
    private readonly ReadOnlySpan<byte> _data = data;
    private readonly string _cut = cut;
    private int _position;

    /// <summary>What follows the fields read.</summary>
    public readonly ReadOnlySpan<byte> Rest => _data[_position..];

    public ReadOnlySpan<byte> Bytes(int count)
    {
        if (count > _data.Length - _position)
        {
            throw new InvalidDataException(_cut);
        }

        _position += count;
        return _data.Slice(_position - count, count);
    }

    public int U8() => Bytes(1)[0];

    public int U16() => BinaryPrimitives.ReadUInt16BigEndian(Bytes(2));

    public uint U32() => BinaryPrimitives.ReadUInt32BigEndian(Bytes(4));

    public int I32() => BinaryPrimitives.ReadInt32BigEndian(Bytes(4));

    /// <summary><paramref name="count"/> places, x and y in turns, a signed byte each.</summary>
    public sbyte[] Pixels(int count) => MemoryMarshal.Cast<byte, sbyte>(Bytes(2 * count)).ToArray();
}
