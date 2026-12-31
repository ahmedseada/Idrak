// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Numerics;

namespace Idrak.Imaging;

// The built-in image codecs of ImageCodecs: PNG, BMP and Netpbm, decoded without dependencies.

/// <summary>
/// PNG (ISO/IEC 15948): grey, grey with alpha, RGB, RGBA and palette images at every allowed bit depth (1, 2, 4, 8 and
/// 16), interlaced (Adam7) or not. The image data is inflated with .NET's <see cref="ZLibStream"/>; ancillary chunks
/// (gamma, colour profiles) are ignored; alpha, a palette's or one colour's transparency are read apart (<see cref="DecodeAlpha"/>).
/// </summary>
internal sealed class PngCodec : IImageCodec
{
    private static ReadOnlySpan<byte> Signature => [0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A];

    // Adam7: the start and step of each pass, in x and in y.
    private static readonly (int X0, int Y0, int Dx, int Dy)[] Adam7 =
        [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

    public string Name => "png";

    public IReadOnlyCollection<string> Extensions { get; } = [".png"];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (header.Length < 26 || !header[..8].SequenceEqual(Signature))
        {
            return null;
        }

        int w = BinaryPrimitives.ReadInt32BigEndian(header[16..]), h = BinaryPrimitives.ReadInt32BigEndian(header[20..]);
        return new ImageInfo(w, h, header[25] is 0 or 4 ? 1 : 3, Name);
    }

    public ImageData Decode(ReadOnlySpan<byte> file) => Read(file, alpha: false)!;

    public ImageData? DecodeAlpha(ReadOnlySpan<byte> file) => Read(file, alpha: true);

    // The file's pixels, or how much each of them shows: null when the file says nothing of that.
    private static ImageData? Read(ReadOnlySpan<byte> file, bool alpha)
    {
        int position = 8, w = 0, h = 0, depth = 0, color = -1, interlace = 0;
        byte[]? palette = null, clear = null;
        using var compressed = new MemoryStream();
        while (position + 8 <= file.Length)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(file[position..]);
            var type = file.Slice(position + 4, 4);
            if (length < 0 || position + 12L + length > file.Length)
            {
                throw new InvalidDataException("a PNG chunk runs past the end of the file.");
            }

            var data = file.Slice(position + 8, length);
            if (type.SequenceEqual("IHDR"u8))
            {
                w = BinaryPrimitives.ReadInt32BigEndian(data);
                h = BinaryPrimitives.ReadInt32BigEndian(data[4..]);
                depth = data[8];
                color = data[9];
                interlace = data[12];
            }
            else if (type.SequenceEqual("PLTE"u8))
            {
                palette = data.ToArray();
            }
            else if (type.SequenceEqual("tRNS"u8))
            {
                clear = data.ToArray();
            }
            else if (type.SequenceEqual("IDAT"u8))
            {
                compressed.Write(data);
            }
            else if (type.SequenceEqual("IEND"u8))
            {
                break;
            }

            position += 12 + length;                                                    // length, type, data, CRC
        }

        int samples = color switch { 0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4, _ => 0 };
        bool depthAllowed = color switch
        {
            0 => depth is 1 or 2 or 4 or 8 or 16,
            3 => depth is 1 or 2 or 4 or 8,
            2 or 4 or 6 => depth is 8 or 16,
            _ => false,
        };
        if (samples == 0 || !depthAllowed || w <= 0 || h <= 0 || interlace > 1)
        {
            throw new InvalidDataException($"PNG colour type {color} at {depth} bits, {w} x {h}, interlace {interlace} is not a valid image.");
        }

        if (color == 3 && palette is null)
        {
            throw new InvalidDataException("a PNG palette image without a palette.");
        }

        if (alpha && color is not (4 or 6) && clear is null)
        {
            return null;
        }

        if (alpha && color is 0 or 2 && clear is not null && clear.Length < 2 * samples)
        {
            throw new InvalidDataException("a PNG transparent colour shorter than its channels.");
        }

        var passes = interlace == 1 ? Adam7 : [(0, 0, 1, 1)];
        int bitsPerPixel = samples * depth, bpp = Math.Max(1, bitsPerPixel / 8);
        long total = 0;
        foreach (var (x0, y0, dx, dy) in passes)
        {
            long pw = (w - x0 + dx - 1) / dx, ph = (h - y0 + dy - 1) / dy;
            total += pw == 0 ? 0 : ph * (1 + (pw * bitsPerPixel + 7) / 8);
        }

        // The inflated rows, in a pooled buffer (returned in finally, used only before).
        int rawLength = checked((int)total);
        byte[] raw = ArrayPool<byte>.Shared.Rent(rawLength);
        int channels = !alpha && color is 2 or 3 or 6 ? 3 : 1;
        // 8-bit files (palette ones too) as 8-bit planes with their values k / 255 (made in floats only if someone reads them);
        // other depths as floats. Every pixel is written below (each pass its own).
        byte[][]? bytePlanes = depth == 8 ? [.. Enumerable.Range(0, channels).Select(_ => GC.AllocateUninitializedArray<byte>(checked(h * w)))] : null;
        float[]? pixels = bytePlanes is null ? GC.AllocateUninitializedArray<float>(checked(channels * h * w)) : null;
        try
        {
            compressed.Position = 0;
            using (var inflate = new ZLibStream(compressed, CompressionMode.Decompress))
            {
                inflate.ReadExactly(raw.AsSpan(0, rawLength));
            }

            float max = (1 << depth) - 1;
            float[]? levels = depth <= 8 ? Levels(depth, max) : null;
            int offset = 0;
            foreach (var (x0, y0, dx, dy) in passes)
            {
                int pw = (w - x0 + dx - 1) / dx, ph = (h - y0 + dy - 1) / dy;
                if (pw == 0 || ph == 0)
                {
                    continue;
                }

                // The rows unfiltered in order (each reads the one above), then turned into samples in parallel: every row of
                // a pass, and every pass, writes pixels of its own.
                int stride = (pw * bitsPerPixel + 7) / 8, first = offset;
                ReadOnlySpan<byte> previous = new byte[stride];
                for (int py = 0; py < ph; py++)
                {
                    var line = raw.AsSpan(offset + 1, stride);
                    Unfilter(raw[offset], line, previous, bpp);
                    previous = line;
                    offset += 1 + stride;
                }

                HostParallel.For(ph, Math.Max(1, (1 << 16) / (pw * channels)), (from, to) =>
                {
                    for (int py = from; py < to; py++)
                    {
                        Samples(raw.AsSpan(first + py * (1 + stride) + 1, stride), y0 + py * dy, x0, dx, pw);
                    }
                });
            }

            // One unfiltered row of a pass into the pixels (row y, columns x0, x0 + dx, …).
            void Samples(ReadOnlySpan<byte> line, int y, int x0, int dx, int pw)
            {
                if (alpha)
                {
                    Showing(line, y, x0, dx, pw);
                    return;
                }

                if (bytePlanes is not null && color != 3 && dx == 1)
                {
                    // A whole row of 8-bit samples (not interlaced): each channel's row copied in order.
                    for (int ch = 0; ch < channels; ch++)
                    {
                        var target = bytePlanes[ch].AsSpan(y * w + x0, pw);
                        for (int px = 0, at = ch; px < target.Length; px++, at += samples)
                        {
                            target[px] = line[at];
                        }
                    }

                    return;
                }

                for (int px = 0; px < pw; px++)
                {
                    int at = y * w + x0 + px * dx;
                    if (color == 3)
                    {
                        int index = SampleAt(line, px, 0, 1, depth);
                        for (int ch = 0; ch < 3; ch++)
                        {
                            byte entry = palette![Math.Min(index * 3 + ch, palette.Length - 1)];
                            if (bytePlanes is not null)
                            {
                                bytePlanes[ch][at] = entry;
                            }
                            else
                            {
                                pixels![ch * h * w + at] = entry / 255f;
                            }
                        }
                    }
                    else if (bytePlanes is not null)
                    {
                        for (int ch = 0; ch < channels; ch++)
                        {
                            bytePlanes[ch][at] = (byte)SampleAt(line, px, ch, samples, depth);
                        }
                    }
                    else
                    {
                        for (int ch = 0; ch < channels; ch++)
                        {
                            int sample = SampleAt(line, px, ch, samples, depth);
                            pixels![ch * h * w + at] = levels is null ? sample / max : levels[sample];
                        }
                    }
                }
            }

            // How much each pixel of such a row shows: its alpha, its palette entry's, or none of it in the one clear colour.
            void Showing(ReadOnlySpan<byte> line, int y, int x0, int dx, int pw)
            {
                for (int px = 0; px < pw; px++)
                {
                    float shown;
                    if (color is 4 or 6)
                    {
                        shown = SampleAt(line, px, samples - 1, samples, depth) / max;
                    }
                    else if (color == 3)
                    {
                        int entry = SampleAt(line, px, 0, 1, depth);
                        shown = entry < clear!.Length ? clear[entry] / 255f : 1;
                    }
                    else
                    {
                        bool same = true;
                        for (int ch = 0; ch < samples; ch++)
                        {
                            same &= SampleAt(line, px, ch, samples, depth) == BinaryPrimitives.ReadUInt16BigEndian(clear.AsSpan(2 * ch));
                        }

                        shown = same ? 0 : 1;
                    }

                    if (bytePlanes is not null)
                    {
                        bytePlanes[0][y * w + x0 + px * dx] = (byte)MathF.Round(shown * 255);
                    }
                    else
                    {
                        pixels![y * w + x0 + px * dx] = shown;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(raw);
        }

        return bytePlanes is not null ? new ImageData(bytePlanes, h, w, ImageLevels.DividedLevels) : new ImageData(pixels!, channels, h, w);
    }

    // Each sample value of a depth as its float (the value over the depth's largest, the same division as per sample),
    // made once: a lookup per sample instead of a division.
    private static float[] Levels(int depth, float max)
    {
        var levels = new float[1 << depth];
        for (int k = 0; k < levels.Length; k++)
        {
            levels[k] = k / max;
        }

        return levels;
    }

    // Sample s of pixel x in an unfiltered line: 16 bits big-endian, a byte, or 1, 2 or 4 bits from the high bits down.
    private static int SampleAt(ReadOnlySpan<byte> line, int x, int s, int samples, int depth)
    {
        int index = x * samples + s;
        return depth switch
        {
            16 => line[index * 2] << 8 | line[index * 2 + 1],
            8 => line[index],
            _ => line[index * depth >> 3] >> (8 - depth - (index * depth & 7)) & ((1 << depth) - 1),
        };
    }

    // The PNG filters (none, sub, up, average, Paeth) undone in place; bpp is the bytes per complete pixel (at least 1).
    private static void Unfilter(byte filter, Span<byte> line, ReadOnlySpan<byte> previous, int bpp)
    {
        if (filter > 4)
        {
            throw new InvalidDataException($"PNG filter {filter} does not exist.");
        }

        // One loop per filter, each byte as the filter defines it (the first bpp bytes have no left neighbour).
        switch (filter)
        {
            case 1:
                for (int i = bpp; i < line.Length; i++)
                {
                    line[i] = (byte)(line[i] + line[i - bpp]);
                }

                break;
            case 2:
                int up = 0;
                for (; up <= line.Length - Vector<byte>.Count; up += Vector<byte>.Count)          // bytes add modulo 256, as the filter does
                {
                    (new Vector<byte>(line[up..]) + new Vector<byte>(previous[up..])).CopyTo(line[up..]);
                }

                for (; up < line.Length; up++)
                {
                    line[up] = (byte)(line[up] + previous[up]);
                }

                break;
            case 3:
                int first = Math.Min(bpp, line.Length);
                for (int i = 0; i < first; i++)
                {
                    line[i] = (byte)(line[i] + previous[i] / 2);
                }

                for (int i = first; i < line.Length; i++)
                {
                    line[i] = (byte)(line[i] + (line[i - bpp] + previous[i]) / 2);
                }

                break;
            case 4:
                int edge = Math.Min(bpp, line.Length);
                for (int i = 0; i < edge; i++)
                {
                    line[i] = (byte)(line[i] + previous[i]);                     // no left neighbours: Paeth gives the one above
                }

                for (int i = edge; i < line.Length; i++)
                {
                    line[i] = (byte)(line[i] + Paeth(line[i - bpp], previous[i], previous[i - bpp]));
                }

                break;
        }
    }

    // The Paeth predictor of the PNG standard (the nearest of a, b, c to a + b - c, ties to a, then b), without branches:
    // the scanned rows' noise makes the choice unpredictable, so the comparisons become selects.
    private static int Paeth(int a, int b, int c)
    {
        int pa = Abs(b - c), pb = Abs(a - c), pc = Abs(a + b - 2 * c);            // |p - a|, |p - b|, |p - c|
        int bOrC = pb <= pc ? b : c;
        return (pa <= pb) & (pa <= pc) ? a : bOrC;

        static int Abs(int x)
        {
            int sign = x >> 31;
            return (x ^ sign) - sign;
        }
    }
}

/// <summary>
/// Windows bitmaps: 1, 4 and 8 bits with a palette (grey when every palette entry is grey), 16 bits (5-5-5 or bit
/// fields), 24 bits, and 32 bits (with or without bit fields), bottom-up or top-down. Run-length compressed bitmaps are
/// not read. Bit fields of up to 8 bits are widened to 8 as Pillow widens them (v * 255 / max, rounded down).
/// </summary>
internal sealed class BmpCodec : IImageCodec
{
    public string Name => "bmp";

    public IReadOnlyCollection<string> Extensions { get; } = [".bmp", ".dib"];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (header.Length < 26 || header[0] != 'B' || header[1] != 'M')
        {
            return null;
        }

        var (w, h, bits, _) = Size(header);
        bool grey = bits <= 8 && header.Length >= 54 && IsGrey(header, bits);
        return new ImageInfo(w, Math.Abs(h), grey ? 1 : 3, Name);
    }

    public ImageData Decode(ReadOnlySpan<byte> file)
    {
        if (file.Length < 54)
        {
            throw new InvalidDataException("a BMP file shorter than its headers.");
        }

        int offset = BinaryPrimitives.ReadInt32LittleEndian(file[10..]);
        var (w, rawHeight, bits, compression) = Size(file);
        int h = Math.Abs(rawHeight);
        if (w <= 0 || h == 0 || bits is not (1 or 4 or 8 or 16 or 24 or 32))
        {
            throw new InvalidDataException($"a BMP of {w} x {h} at {bits} bits is not read.");
        }

        if (compression is not (0 or 3 or 6) || compression != 0 && bits is not (16 or 32))
        {
            throw new InvalidDataException($"BMP compression {compression} (run-length or embedded) is not read; save it uncompressed.");
        }

        var colors = bits <= 8 ? Palette(file, bits) : null;
        bool grey = colors is not null && colors.All(c => c.R == c.G && c.G == c.B);
        int channels = grey ? 1 : 3;
        uint[] masks = compression is 3 or 6
            ? [BinaryPrimitives.ReadUInt32LittleEndian(file[54..]), BinaryPrimitives.ReadUInt32LittleEndian(file[58..]), BinaryPrimitives.ReadUInt32LittleEndian(file[62..])]
            : bits == 16 ? [0x7C00, 0x03E0, 0x001F] : [0xFF0000, 0xFF00, 0xFF];
        int stride = (w * bits + 31) / 32 * 4;
        if (offset < 0 || offset + (long)stride * h > file.Length)
        {
            throw new InvalidDataException("the BMP pixels run past the end of the file.");
        }

        var pixels = new float[checked(channels * h * w)];
        for (int y = 0; y < h; y++)
        {
            var row = file.Slice(offset + (rawHeight > 0 ? h - 1 - y : y) * stride, stride);     // bottom-up unless the height is negative
            for (int x = 0; x < w; x++)
            {
                int at = y * w + x;
                if (colors is not null)
                {
                    int index = bits == 8 ? row[x] : row[x * bits >> 3] >> (8 - bits - (x * bits & 7)) & ((1 << bits) - 1);
                    var (r, g, b) = index < colors.Length ? colors[index] : ((byte)0, (byte)0, (byte)0);
                    if (grey)
                    {
                        pixels[at] = r / 255f;
                        continue;
                    }

                    pixels[at] = r / 255f;
                    pixels[h * w + at] = g / 255f;
                    pixels[2 * h * w + at] = b / 255f;
                }
                else if (bits == 24 || bits == 32 && compression == 0)
                {
                    int p = x * (bits / 8);
                    pixels[at] = row[p + 2] / 255f;                                     // stored as blue, green, red
                    pixels[h * w + at] = row[p + 1] / 255f;
                    pixels[2 * h * w + at] = row[p] / 255f;
                }
                else
                {
                    uint value = bits == 16 ? BinaryPrimitives.ReadUInt16LittleEndian(row[(x * 2)..]) : BinaryPrimitives.ReadUInt32LittleEndian(row[(x * 4)..]);
                    for (int ch = 0; ch < 3; ch++)
                    {
                        pixels[ch * h * w + at] = Field(value, masks[ch]);
                    }
                }
            }
        }

        return new ImageData(pixels, channels, h, w);
    }

    // The width, height (negative for top-down), bits per pixel and compression, from the core (12-byte) or a later info header.
    private static (int Width, int Height, int Bits, int Compression) Size(ReadOnlySpan<byte> b)
    {
        int dib = BinaryPrimitives.ReadInt32LittleEndian(b[14..]);
        return dib == 12
            ? (BinaryPrimitives.ReadInt16LittleEndian(b[18..]), BinaryPrimitives.ReadInt16LittleEndian(b[20..]), BinaryPrimitives.ReadInt16LittleEndian(b[24..]), 0)
            : (BinaryPrimitives.ReadInt32LittleEndian(b[18..]), BinaryPrimitives.ReadInt32LittleEndian(b[22..]), BinaryPrimitives.ReadInt16LittleEndian(b[28..]),
                b.Length >= 34 ? BinaryPrimitives.ReadInt32LittleEndian(b[30..]) : 0);
    }

    // The palette after the info header: 3-byte entries after a core header, 4-byte (blue, green, red, unused) otherwise.
    private static (byte R, byte G, byte B)[] Palette(ReadOnlySpan<byte> b, int bits)
    {
        int dib = BinaryPrimitives.ReadInt32LittleEndian(b[14..]);
        int entry = dib == 12 ? 3 : 4;
        int used = dib >= 40 ? BinaryPrimitives.ReadInt32LittleEndian(b[46..]) : 0;
        int count = used > 0 && used <= 1 << bits ? used : 1 << bits;
        int start = 14 + dib;
        count = Math.Max(0, Math.Min(count, (b.Length - start) / entry));
        var colors = new (byte, byte, byte)[count];
        for (int i = 0; i < count; i++)
        {
            int at = start + i * entry;
            colors[i] = (b[at + 2], b[at + 1], b[at]);
        }

        return colors;
    }

    private static bool IsGrey(ReadOnlySpan<byte> header, int bits)
    {
        var colors = Palette(header, bits);
        return colors.Length > 0 && colors.All(c => c.R == c.G && c.G == c.B);
    }

    private static float Field(uint value, uint mask)
    {
        if (mask == 0)
        {
            return 0f;
        }

        // A field of up to 8 bits is widened to 8 as Pillow widens it (v * 255 / max, rounded down), so its pixels are
        // the bytes transformers' image processors see; a wider field keeps its precision.
        int shift = BitOperations.TrailingZeroCount(mask);
        uint max = mask >> shift, v = (value & mask) >> shift;
        return max <= 255 ? v * 255 / max / 255f : v / (float)max;
    }
}

/// <summary>Netpbm grey and colour images: PGM (P2 text, P5 binary) and PPM (P3 text, P6 binary), 8 or 16 bits. A maximum other than 255 is brought to 8 bits as Pillow does (rounded, halves to even), except in a grey image deeper than 8 bits, which keeps its precision.</summary>
internal sealed class NetpbmCodec : IImageCodec
{
    public string Name => "netpbm";

    public IReadOnlyCollection<string> Extensions { get; } = [".pgm", ".ppm", ".pnm"];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (header.Length < 2 || header[0] != 'P' || header[1] is not ((byte)'2' or (byte)'3' or (byte)'5' or (byte)'6'))
        {
            return null;
        }

        int position = 2;
        int w = Number(header, ref position), h = Number(header, ref position);
        return w > 0 && h > 0 ? new ImageInfo(w, h, Colour(header) ? 3 : 1, Name) : null;
    }

    public ImageData Decode(ReadOnlySpan<byte> file)
    {
        int position = 2;
        int w = Number(file, ref position), h = Number(file, ref position), max = Number(file, ref position);
        if (w <= 0 || h <= 0 || max is <= 0 or > 65535)
        {
            throw new InvalidDataException($"a Netpbm header of {w} x {h} with maximum {max}.");
        }

        int c = Colour(file) ? 3 : 1;
        bool binary = file[1] is (byte)'5' or (byte)'6';
        var pixels = new float[checked(c * h * w)];
        position++;                                                                     // the single whitespace after the maximum
        int wide = max > 255 ? 2 : 1;
        if (binary && position + (long)h * w * c * wide > file.Length)
        {
            throw new InvalidDataException("the Netpbm pixels run past the end of the file.");
        }

        for (int i = 0; i < h * w; i++)
        {
            for (int ch = 0; ch < c; ch++)
            {
                int value;
                if (binary)
                {
                    int at = position + (i * c + ch) * wide;
                    value = wide == 1 ? file[at] : file[at] << 8 | file[at + 1];
                }
                else if ((value = Number(file, ref position)) < 0)
                {
                    throw new InvalidDataException("a Netpbm text image with fewer values than pixels.");
                }

                // Brought to 8 bits as Pillow does (rounded, halves to even), so the pixels are the bytes transformers' image processors
                // see; but a grey image deeper than 8 bits keeps its precision (Pillow reads it as 32-bit integers,
                // which its convert("RGB") clips at 255: no use to copy).
                pixels[ch * h * w + i] = max == 255 || c == 1 && max > 255 ? value / (float)max : (float)(Math.Round(value * 255.0 / max) / 255);
            }
        }

        return new ImageData(pixels, c, h, w);
    }

    private static bool Colour(ReadOnlySpan<byte> b) => b[1] is (byte)'3' or (byte)'6';

    // The next decimal number, after whitespace and # comments; -1 when there is none.
    private static int Number(ReadOnlySpan<byte> b, ref int position)
    {
        while (position < b.Length && (char.IsWhiteSpace((char)b[position]) || b[position] == '#'))
        {
            if (b[position] == '#')
            {
                while (position < b.Length && b[position] != '\n')
                {
                    position++;
                }
            }

            position++;
        }

        int value = 0, start = position;
        while (position < b.Length && b[position] is >= (byte)'0' and <= (byte)'9' && value < 100_000_000)
        {
            value = value * 10 + (b[position++] - '0');
        }

        return position > start ? value : -1;
    }
}
