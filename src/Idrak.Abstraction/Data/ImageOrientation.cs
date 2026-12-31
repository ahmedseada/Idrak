// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Data;

/// <summary>
/// The turn a camera asks for: a phone stores a photo as its sensor lay and names, in the file's EXIF orientation (1 to 8),
/// how to show it upright. <see cref="ImageCodecs"/> applies it to every image it reads (<see cref="ImageCodecs.Upright"/>);
/// here are its parts: the tag of a file, and the turn of pixels, of a box, and of a sample with its boxes and masks.
/// </summary>
public static class ImageOrientation
{
    /// <summary>
    /// The EXIF orientation of an image file (1 to 8; 1 when it has none): tag 0x0112 of the first IFD, read from a JPEG's
    /// APP1 "Exif" segment or a PNG's eXIf chunk.
    /// </summary>
    public static int Read(ReadOnlySpan<byte> file)
    {
        try
        {
            if (file.Length > 4 && file[0] == 0xFF && file[1] == 0xD8)
            {
                int at = 2;
                while (at + 4 <= file.Length && file[at] == 0xFF)
                {
                    int marker = file[at + 1];
                    if (marker is 0xD8 or 0x01 or >= 0xD0 and <= 0xD7 or 0xFF)
                    {
                        at += marker == 0xFF ? 1 : 2;                               // fill bytes and markers without a length
                        continue;
                    }

                    if (marker is 0xDA or 0xD9)
                    {
                        break;                                                      // the scan: no EXIF after it
                    }

                    int length = BinaryPrimitives.ReadUInt16BigEndian(file[(at + 2)..]);
                    var segment = file.Slice(at + 4, Math.Min(length - 2, file.Length - at - 4));
                    if (marker == 0xE1 && segment.StartsWith("Exif\0\0"u8))
                    {
                        return Tiff(segment[6..]);
                    }

                    at += 2 + length;
                }
            }
            else if (file.StartsWith(PngSignature))
            {
                int at = 8;
                while (at + 8 <= file.Length)
                {
                    int length = (int)BinaryPrimitives.ReadUInt32BigEndian(file[at..]);
                    var type = file.Slice(at + 4, 4);
                    if (length < 0 || at + 8 + length > file.Length || type.SequenceEqual("IEND"u8))
                    {
                        break;
                    }

                    if (type.SequenceEqual("eXIf"u8))
                    {
                        var data = file.Slice(at + 8, length);
                        return Tiff(data.StartsWith("Exif\0\0"u8) ? data[6..] : data);
                    }

                    at += 12 + length;
                }
            }
        }
        catch (ArgumentOutOfRangeException)
        {
            // A damaged segment: no orientation.
        }

        return 1;
    }

    /// <summary>
    /// The image turned upright for EXIF orientation <paramref name="orientation"/>, as Pillow's <c>exif_transpose</c>:
    /// 2 mirrored, 3 turned half a turn, 4 flipped, 5 transposed, 6 turned a quarter clockwise, 7 transversed, 8 turned a
    /// quarter anticlockwise; 1 and anything else unchanged. An image held as 8-bit planes (what the JPEG and 8-bit PNG
    /// decoders give) stays 8-bit: its planes are turned, so a phone's rotated photo is not widened to floats here (a
    /// quarter of the memory); a float image's values are moved the same way. The turns walk the image in tiles, so the
    /// side read across its rows is read a cache line at a time (rule 72), the tiles' rows spread over the cores.
    /// </summary>
    public static ImageData Apply(ImageData image, int orientation)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (orientation is < 2 or > 8)
        {
            return image;
        }

        int c = image.Channels, h = image.Height, w = image.Width, size = h * w;
        bool swap = orientation >= 5;
        int oh = swap ? w : h, ow = swap ? h : w;
        if (image.TryGetPlanes(out var planes, out var levels))
        {
            var turned = new byte[c][];
            for (int k = 0; k < c; k++)
            {
                turned[k] = GC.AllocateUninitializedArray<byte>(size);          // every byte written by the turn
                Turn(planes[k], turned[k], h, w, orientation);
            }

            float[] table = MemoryMarshal.TryGetArray(levels, out var held) && held.Offset == 0 && held.Count == held.Array!.Length ? held.Array : levels.ToArray();
            return new ImageData(turned, oh, ow, table);
        }

        var source = image.Pixels;
        var pixels = GC.AllocateUninitializedArray<float>(source.Length);     // every value written by the turn
        for (int k = 0; k < c; k++)
        {
            Turn(source.AsMemory(k * size, size), pixels.AsMemory(k * size, size), h, w, orientation);
        }

        return new ImageData(pixels, c, oh, ow);
    }

    /// <summary>The box of the same pixels once a <paramref name="width"/> x <paramref name="height"/> image (as stored) is turned upright for <paramref name="orientation"/>.</summary>
    public static BoundingBox Apply(BoundingBox box, int width, int height, int orientation)
    {
        float right = width - box.Right, bottom = height - box.Bottom;      // what is left of the image past the box
        return orientation switch
        {
            2 => new BoundingBox(right, box.Y, box.Width, box.Height),
            3 => new BoundingBox(right, bottom, box.Width, box.Height),
            4 => new BoundingBox(box.X, bottom, box.Width, box.Height),
            5 => new BoundingBox(box.Y, box.X, box.Height, box.Width),
            6 => new BoundingBox(bottom, box.X, box.Height, box.Width),
            7 => new BoundingBox(bottom, right, box.Height, box.Width),
            8 => new BoundingBox(box.Y, right, box.Height, box.Width),
            _ => box,
        };
    }

    /// <summary>The sample turned upright for <paramref name="orientation"/>: its pixels, and its boxes, masks and pixel classes with them.</summary>
    public static AnnotatedImage Apply(AnnotatedImage sample, int orientation)
    {
        ArgumentNullException.ThrowIfNull(sample);
        if (orientation is < 2 or > 8)
        {
            return sample;
        }

        int w = sample.Width, h = sample.Height;
        return new AnnotatedImage(Apply(sample.Image, orientation), [.. sample.Boxes.Select(b => Apply(b, w, h, orientation))], [.. sample.Labels],
            sample.Masks?.Select(Turned).ToArray(), sample.PixelClasses is { } classes ? Turned(classes) : null);

        T[] Turned<T>(T[] plane)
        {
            var turned = new T[plane.Length];
            Turn<T>(plane, turned, h, w, orientation);
            return turned;
        }
    }

    // A PNG may hold its eXIf chunk after its pixels, past the start of the file a size is read from: the signature and that
    // chunk alone, found by the chunks' lengths; null when it has none (or is no PNG).
    internal static byte[]? LatePng(Stream file, ReadOnlySpan<byte> head)
    {
        if (!head.StartsWith(PngSignature))
        {
            return null;
        }

        Span<byte> chunk = stackalloc byte[8];
        for (long at = PngSignature.Length; at + 12 <= file.Length;)
        {
            if (at + 8 <= head.Length)
            {
                head.Slice((int)at, 8).CopyTo(chunk);
            }
            else
            {
                file.Position = at;
                file.ReadExactly(chunk);
            }

            uint length = BinaryPrimitives.ReadUInt32BigEndian(chunk);
            if (at + 12 + length > file.Length || chunk[4..].SequenceEqual("IEND"u8))
            {
                return null;
            }

            if (chunk[4..].SequenceEqual("eXIf"u8) && length <= MaxPngExif)
            {
                var found = new byte[PngSignature.Length + 8 + (int)length];
                PngSignature.CopyTo(found);
                file.Position = at;
                file.ReadExactly(found.AsSpan(PngSignature.Length));
                return found;
            }

            at += 12 + length;
        }

        return null;
    }

    // An eXIf chunk is a few hundred bytes, or with a thumbnail some tens of thousands: a longer one is not read for its tag.
    private const uint MaxPngExif = 1 << 20;

    private static ReadOnlySpan<byte> PngSignature => [0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A];

    // Tag 0x0112 of a TIFF structure's first IFD (a SHORT, or a LONG as some writers store it); 1 when absent or out of range.
    private static int Tiff(ReadOnlySpan<byte> tiff)
    {
        if (tiff.Length < 8)
        {
            return 1;
        }

        bool little = tiff[0] == 'I' && tiff[1] == 'I';
        if (!little && !(tiff[0] == 'M' && tiff[1] == 'M'))
        {
            return 1;
        }

        long ifd = U32(tiff, 4, little);
        if (ifd < 8 || ifd + 2 > tiff.Length)
        {
            return 1;
        }

        int entries = U16(tiff, (int)ifd, little);
        for (int i = 0; i < entries; i++)
        {
            int entry = (int)ifd + 2 + 12 * i;
            if (entry + 12 > tiff.Length)
            {
                break;
            }

            if (U16(tiff, entry, little) != 0x0112)
            {
                continue;
            }

            long value = U16(tiff, entry + 2, little) switch { 3 => U16(tiff, entry + 8, little), 4 => U32(tiff, entry + 8, little), _ => 1 };
            return value is >= 1 and <= 8 ? (int)value : 1;
        }

        return 1;
    }

    private static int U16(ReadOnlySpan<byte> data, int at, bool little) =>
        little ? BinaryPrimitives.ReadUInt16LittleEndian(data[at..]) : BinaryPrimitives.ReadUInt16BigEndian(data[at..]);

    private static long U32(ReadOnlySpan<byte> data, int at, bool little) =>
        little ? BinaryPrimitives.ReadUInt32LittleEndian(data[at..]) : BinaryPrimitives.ReadUInt32BigEndian(data[at..]);

    // The side of a tile of the quarter turns (5 to 8): 64 values a row of it, 64 rows read across.
    private const int TurnTile = 64;

    // One plane (h x w) turned into `to` (w x h for 5 to 8): each output pixel (y, x) takes the source pixel exif_transpose
    // puts there. Mirrors and flips (2 to 4) copy whole rows; the quarter turns go tile by tile.
    private static void Turn<T>(ReadOnlyMemory<T> from, Memory<T> to, int h, int w, int orientation)
    {
        if (orientation <= 4)
        {
            HostParallel.For(h, 64, (first, last) =>
            {
                var source = from.Span;
                var target = to.Span;
                for (int y = first; y < last; y++)
                {
                    int sy = orientation == 2 ? y : h - 1 - y;
                    var row = target.Slice(y * w, w);
                    source.Slice(sy * w, w).CopyTo(row);
                    if (orientation != 4)
                    {
                        row.Reverse();                                          // 2 and 3: the columns reversed
                    }
                }
            });
            return;
        }

        int oh = w, ow = h;
        int tiles = (oh + TurnTile - 1) / TurnTile;
        HostParallel.For(tiles, 1, (firstTile, lastTile) =>
        {
            var source = from.Span;
            var target = to.Span;
            for (int ty = firstTile * TurnTile; ty < Math.Min(oh, lastTile * TurnTile); ty += TurnTile)
            {
                int yEnd = Math.Min(oh, ty + TurnTile);
                for (int tx = 0; tx < ow; tx += TurnTile)
                {
                    int xEnd = Math.Min(ow, tx + TurnTile);
                    for (int y = ty; y < yEnd; y++)
                    {
                        // Output (y, x) reads source column sx = y (5, 6) or w - 1 - y (7, 8), and row x (5, 8) or h - 1 - x (6, 7).
                        int sx = orientation is 5 or 6 ? y : w - 1 - y;
                        var row = target.Slice(y * ow, ow);
                        if (orientation is 5 or 8)
                        {
                            for (int x = tx; x < xEnd; x++)
                            {
                                row[x] = source[x * w + sx];
                            }
                        }
                        else
                        {
                            for (int x = tx; x < xEnd; x++)
                            {
                                row[x] = source[(h - 1 - x) * w + sx];
                            }
                        }
                    }
                }
            }
        });
    }
}
