// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;

namespace Idrak.Data.Pdf;

/// <summary>What <see cref="PdfPixelConverter"/> makes of an image's samples.</summary>
internal enum PdfPixelMode : byte
{
    /// <summary>The pixels.</summary>
    Pixels,

    /// <summary>An image mask's coverage: 255 where it paints.</summary>
    Coverage,

    /// <summary>A colour key's coverage: 0 where every component lies in its range.</summary>
    ColourKey,
}

/// <summary>
/// A colour an image's own colours are blended with already (/Matte, ISO 32000-2, 11.6.5.2), and its soft mask, which says
/// by how much: stored c' = m + a (c - m), so c = m + (c' - m) / a, what is stored staying where the mask is 0. The mask
/// has the image's size by the standard; one of another size gives each pixel the level over its centre.
/// </summary>
internal sealed class PdfMatte
{
    private static readonly float[] Inverse = [1f, .. Enumerable.Range(1, 255).Select(a => 255f / a)];

    private readonly ReadOnlyMemory<byte> _levels;
    private readonly float[]? _values;

    public PdfMatte(double[] colour, ImageData mask)
    {
        (Colour, Mask) = (colour, mask);
        if (mask.TryGetPlanes(out var planes, out _))
        {
            _levels = planes[0];
        }
        else
        {
            _values = mask.Pixels;
        }
    }

    /// <summary>The colour, in the image's own components.</summary>
    public double[] Colour { get; }

    public ImageData Mask { get; }

    /// <summary>Row <paramref name="y"/>'s 1 / a (1 where a is 0), a value a pixel; whether any is not 1.</summary>
    public bool Gains(int y, int height, Span<float> gains)
    {
        int width = gains.Length, across = Mask.Width;
        int row = (Mask.Height == height ? y : (int)((2L * y + 1) * Mask.Height / (2L * height))) * across;
        float least = 0;
        if (_values is { } values)
        {
            var from = values.AsSpan(row, across);
            for (int x = 0; x < width; x++)
            {
                float a = from[across == width ? x : (int)((2L * x + 1) * across / (2L * width))];
                gains[x] = a > 0 && a < 1 ? 1 / a : 1;
                least = Math.Max(least, gains[x]);
            }

            return least > 1;
        }

        var levels = _levels.Span.Slice(row, across);
        if (across == width)
        {
            if (levels.IndexOfAnyExcept((byte)255) < 0)
            {
                return false;   // the whole row is opaque
            }

            for (int x = 0; x < width; x++)
            {
                gains[x] = Inverse[levels[x]];
            }

            return true;
        }

        for (int x = 0; x < width; x++)
        {
            gains[x] = Inverse[levels[(int)((2L * x + 1) * across / (2L * width))]];
            least = Math.Max(least, gains[x]);
        }

        return least > 1;
    }
}

/// <summary>
/// Turns an image's samples into pixels, a row at a time (rows of several chunks at once on the cores): raw rows, each
/// pixel's components together, or a codec's planes, a component each. Samples are mapped through tables made once from
/// /Decode (one component of up to 8 bits straight to its pixels, a packed byte of 1, 2 or 4-bit samples at a time; a
/// 16-bit sample on its own, as 65,536 entries a component would cost more than most such images), then into the colour
/// space's grey or RGB; ink, and colours given through a profile, a row at a time (<see cref="DocumentInks"/>,
/// <see cref="IColourProfile"/>). Rows the data does not hold are read as zeros (a damaged image shows what it has). Rounding
/// follows the samples' reference: half to even, on the same arithmetic in the same order.
/// </summary>
internal sealed class PdfPixelConverter
{
    private static readonly double[] SrgbMatrix = [3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570];
    private static readonly double[] D65 = [0.9505, 1.0, 1.089];

    private readonly PdfFile _file;
    private readonly PdfColourSpace _space;
    private readonly ReadOnlyMemory<byte> _together;                // raw rows, the components of a pixel side by side; or
    private readonly IReadOnlyList<ReadOnlyMemory<byte>>? _apart;   // a plane a component
    private readonly int _width, _height, _components, _bits, _rowBytes, _size;
    private readonly PdfImageColour _colour;
    private readonly PdfPixelMode _mode;
    private readonly byte[][] _single = [];       // one component of up to 8 bits: per channel, sample value to the pixel's byte
    private readonly ulong[][] _spread = [];      // the same of 1, 2 or 4 bits: per channel, a packed byte to the pixels it holds
    private readonly byte[][] _bytes = [];        // several components: each one's sample value to an 8-bit level (RGB, CMYK)
    private readonly double[][] _values = [];     // each one's sample value to what it stands for (Lab, tints)
    private readonly byte[]? _palette;
    private readonly int[]? _key;
    private readonly PdfMatte? _matte;
    private readonly double[] _decode;
    private readonly int _max;
    private readonly bool _identity;              // one 8-bit component whose samples are its pixels: the rows are copied
    private readonly bool _plainDecode;           // /Decode [0 1] for every component
    private readonly IColourProfile? _profile;    // what the space's colours go through, or none
    private readonly IDocumentInks? _inks;        // the same for ink without a profile
    private readonly bool _shows;                 // whether there is either
    private readonly bool _levels;                // 8-bit samples that are their components' levels: the rows go through it as they lie
    private readonly byte[]? _shown;              // a grey profile's 256 levels as light, for the pixels a matte is taken back from first

    public PdfPixelConverter(PdfFile file, PdfImageInfo info, ReadOnlyMemory<byte> together, IReadOnlyList<ReadOnlyMemory<byte>>? apart, PdfPixelMode mode, int[]? key,
                             byte[]? palette, PdfMatte? matte)
    {
        (_file, _space, _together, _apart, _mode, _key, _palette, _matte) = (file, info.Space, together, apart, mode, key, palette, matte);
        (_width, _height, _components, _bits, _colour) = (info.Width, info.Height, info.Components, info.Bits, info.Stencil ? PdfImageColour.Stencil : info.Space.Kind);
        _rowBytes = (int)(((long)_width * (apart is null ? _components : 1) * _bits + 7) / 8);
        _size = _width * info.Height;
        (_decode, _max, _plainDecode, _profile) = (info.Decode, (1 << _bits) - 1, info.PlainDecode, mode == PdfPixelMode.Pixels ? info.Profile : null);
        _inks = mode == PdfPixelMode.Pixels && _colour == PdfImageColour.Cmyk && _profile is null ? DocumentInks.Current : null;
        _shows = _profile is not null || _inks is not null;
        _levels = _shows && _bits == 8 && _plainDecode;

        int channels = mode == PdfPixelMode.Pixels ? info.Channels : 1;
        Sixteen = mode == PdfPixelMode.Pixels && info.Sixteen;
        if (Sixteen)
        {
            Values = GC.AllocateUninitializedArray<float>(channels * _size);   // every value written by the rows
        }
        else
        {
            Planes = new byte[channels][];
            for (int c = 0; c < channels; c++)
            {
                Planes[c] = GC.AllocateUninitializedArray<byte>(_size);   // every byte written by the rows
            }
        }

        if (_colour == PdfImageColour.Tint && mode == PdfPixelMode.Pixels)
        {
            // Once here: what its alternate space reads from the file is read, or refused, before the rows are shared out.
            Span<double> none = stackalloc double[32];
            none.Clear();
            Span<byte> rgb = stackalloc byte[3];
            PdfColours.ToBytes(file, _space, none[.._components], rgb);
        }

        if (_bits == 16)
        {
            return;   // each sample is mapped on its own
        }

        int values = 1 << _bits;
        if (_components == 1 && !(matte is not null && _colour == PdfImageColour.Tint))
        {
            _single = Single(channels, values);
            if (_profile is not null)
            {
                byte[] levels = matte is null ? _single[0] : [.. Enumerable.Range(0, 256).Select(v => (byte)v)], light = new byte[3 * levels.Length];
                _profile.ToLight(levels, light);
                byte[] shown = [.. Enumerable.Range(0, levels.Length).Select(v => light[3 * v])];
                (_single[0], _shown) = matte is null ? (shown, null) : (_single[0], shown);
            }

            _identity = _bits == 8 && channels == 1;
            for (int v = 0; _identity && v < values; v++)
            {
                _identity = _single[0][v] == v;
            }

            if (_bits < 8)
            {
                _spread = [.. _single.Select(table => Spread(table, _bits))];
            }

            return;
        }

        if (mode == PdfPixelMode.ColourKey)
        {
            return;   // the samples themselves are compared
        }

        switch (_colour)
        {
            case PdfImageColour.Rgb or PdfImageColour.Cmyk:
                _bytes = new byte[_components][];
                for (int c = 0; c < _components; c++)
                {
                    _bytes[c] = new byte[values];
                    for (int v = 0; v < values; v++)
                    {
                        _bytes[c][v] = Level(c, v);
                    }
                }

                break;
            case PdfImageColour.Lab or PdfImageColour.Tint:
                _values = new double[_components][];
                for (int c = 0; c < _components; c++)
                {
                    _values[c] = new double[values];
                    for (int v = 0; v < values; v++)
                    {
                        _values[c][v] = Sample(c, v);
                    }
                }

                break;
        }
    }

    /// <summary>Whether the pixels are 16-bit values (<see cref="Values"/>) rather than 8-bit planes (<see cref="Planes"/>).</summary>
    public bool Sixteen { get; }

    public byte[][]? Planes { get; }

    public float[]? Values { get; }

    // What sample v of component c stands for: /Decode's low end plus v of the largest sample's share of the range.
    private double Sample(int c, int v) => _decode[2 * c] + v * (_decode[2 * c + 1] - _decode[2 * c]) / _max;

    // Sample v of component c as an 8-bit level (grey, RGB, CMYK ink), a 16-bit level's value, an index of the palette.
    private byte Level(int c, int v) => (byte)Math.Round(Math.Clamp(Sample(c, v), 0, 1) * 255, MidpointRounding.ToEven);

    private float Wide(int c, int v) =>
        _plainDecode ? v / 65535f : (float)Math.Round(Math.Clamp(Sample(c, v), 0, 1) * 65535, MidpointRounding.ToEven) / 65535f;

    private int Index(int v) => (int)Math.Clamp(Math.Round(Sample(0, v), MidpointRounding.ToEven), 0, _space.Highest);

    // An image mask's sample: of one bit, painted where it stands for 0; of more (a codec's), painted by how near 0 it is.
    private byte StencilLevel(int v)
    {
        int light = _bits == 1 ? Sample(0, v) == 0 ? 0 : 255 : Level(0, v);
        return (byte)(_mode == PdfPixelMode.Coverage ? 255 - light : light);
    }

    private byte KeyLevel(int v) => v >= _key![0] && v <= _key[1] ? (byte)0 : (byte)255;

    // One component's every value to its pixel, a table a channel.
    private byte[][] Single(int channels, int values)
    {
        var tables = new byte[channels][];
        for (int c = 0; c < channels; c++)
        {
            tables[c] = new byte[values];
        }

        Span<double> tint = stackalloc double[1];
        Span<byte> rgb = stackalloc byte[3];
        for (int v = 0; v < values; v++)
        {
            if (_mode == PdfPixelMode.ColourKey)
            {
                tables[0][v] = KeyLevel(v);
                continue;
            }

            switch (_colour)
            {
                case PdfImageColour.Stencil:
                    tables[0][v] = StencilLevel(v);
                    break;
                case PdfImageColour.Indexed:
                    int entry = Index(v) * channels;
                    for (int c = 0; c < channels; c++)
                    {
                        tables[c][v] = _palette![entry + c];
                    }

                    break;
                case PdfImageColour.Tint:
                    tint[0] = Sample(0, v);
                    PdfColours.ToBytes(_file, _space, tint, rgb);
                    for (int c = 0; c < channels; c++)
                    {
                        tables[c][v] = rgb[c];
                    }

                    break;
                default:
                    tables[0][v] = Level(0, v);
                    break;
            }
        }

        return tables;
    }

    // A table of a sample of 1, 2 or 4 bits as one of a whole byte of them: the pixels it holds in order, in an entry's first bytes.
    private static ulong[] Spread(byte[] table, int bits)
    {
        var spread = new ulong[256];
        var bytes = MemoryMarshal.AsBytes(spread.AsSpan());
        int each = 8 / bits, mask = (1 << bits) - 1;
        for (int b = 0; b < 256; b++)
        {
            for (int k = 0; k < each; k++)
            {
                bytes[8 * b + k] = table[(b >> (8 - bits - k * bits)) & mask];
            }
        }

        return spread;
    }

    /// <summary>Rows [first, last), in order: unpacked, then turned into pixels.</summary>
    public void Rows(int first, int last)
    {
        int count = _width * _components;
        bool single = _single.Length > 0, unpacked = _bits != 8 && !single, gathered = _bits == 8 && !single && _apart is not null;
        ushort[] wide = unpacked ? ArrayPool<ushort>.Shared.Rent(count) : [];
        byte[] eight = gathered ? ArrayPool<byte>.Shared.Rent(count) : [];
        float[] gain = _matte is not null ? ArrayPool<float>.Shared.Rent(_width) : [];
        byte[]? padded = null;
        bool tint = _colour == PdfImageColour.Tint && _mode == PdfPixelMode.Pixels && !single;
        var known = tint && _matte is null && _components * _bits <= 64 ? new PdfTintCache() : null;
        try
        {
            for (int y = first; y < last; y++)
            {
                int offset = y * _width;
                ReadOnlySpan<float> gains = _matte is not null && _matte.Gains(y, _height, gain.AsSpan(0, _width)) ? gain.AsSpan(0, _width) : default;
                if (single)
                {
                    OneComponent(Row(_apart is null ? _together : _apart[0], y, ref padded), offset, gains);
                    continue;
                }

                if (_apart is null)
                {
                    var bytes = Row(_together, y, ref padded);
                    if (!unpacked)
                    {
                        if (_levels && gains.IsEmpty)
                        {
                            Light(bytes[..count], offset);
                            continue;
                        }

                        Convert(new Together8(bytes, _components), offset, gains, known);
                        continue;
                    }

                    Unpack(bytes, wide.AsSpan(0, count));
                    Convert(new Together16(wide.AsSpan(0, count), _components), offset, gains, known);
                    continue;
                }

                for (int c = 0; c < _components; c++)
                {
                    var bytes = Row(_apart[c], y, ref padded);
                    if (unpacked)
                    {
                        Unpack(bytes, wide.AsSpan(c * _width, _width));
                    }
                    else
                    {
                        bytes.CopyTo(eight.AsSpan(c * _width, _width));
                    }
                }

                if (unpacked)
                {
                    Convert(new Apart16(wide.AsSpan(0, count), _width), offset, gains, known);
                }
                else
                {
                    Convert(new Apart8(eight.AsSpan(0, count), _width), offset, gains, known);
                }
            }
        }
        finally
        {
            known?.Dispose();
            if (unpacked)
            {
                ArrayPool<ushort>.Shared.Return(wide);
            }

            if (gathered)
            {
                ArrayPool<byte>.Shared.Return(eight);
            }

            if (_matte is not null)
            {
                ArrayPool<float>.Shared.Return(gain);
            }

            if (padded is not null)
            {
                ArrayPool<byte>.Shared.Return(padded);
            }
        }
    }

    // Row y of the data; what the data does not hold of it (or all of it) read as zeros.
    private ReadOnlySpan<byte> Row(ReadOnlyMemory<byte> data, int y, ref byte[]? padded)
    {
        var samples = data.Span;
        long start = (long)y * _rowBytes;
        if (start + _rowBytes <= samples.Length)
        {
            return samples.Slice((int)start, _rowBytes);
        }

        padded ??= ArrayPool<byte>.Shared.Rent(_rowBytes);
        padded.AsSpan(0, _rowBytes).Clear();
        if (start < samples.Length)
        {
            samples[(int)start..].CopyTo(padded);
        }

        return padded.AsSpan(0, _rowBytes);
    }

    // Samples of 1, 2, 4 or 16 bits as numbers, most significant bit first.
    private void Unpack(ReadOnlySpan<byte> bytes, Span<ushort> values)
    {
        if (_bits == 16)
        {
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (ushort)(bytes[2 * i] << 8 | bytes[2 * i + 1]);
            }

            return;
        }

        int bits = _bits, mask = (1 << bits) - 1, perByte = 8 / bits;
        for (int i = 0; i < values.Length; i++)
        {
            int at = i / perByte, shift = 8 - bits - (i % perByte) * bits;
            values[i] = (ushort)((bytes[at] >> shift) & mask);
        }
    }

    // A row of one component of up to 8 bits: through its tables, then the matte taken back from the pixels (grey, or an
    // indexed space's colours: the matte is an entry of its table).
    private void OneComponent(ReadOnlySpan<byte> samples, int offset, ReadOnlySpan<float> gains)
    {
        for (int c = 0; c < Planes!.Length; c++)
        {
            var into = Planes[c].AsSpan(offset, _width);
            if (_bits < 8)
            {
                Expand(samples, _spread[c], _bits, into);
            }
            else if (_identity)
            {
                samples.CopyTo(into);
            }
            else
            {
                var table = _single[c];
                for (int x = 0; x < into.Length; x++)
                {
                    into[x] = table[samples[x]];
                }
            }

            if (!gains.IsEmpty)
            {
                double matte = _colour == PdfImageColour.Indexed ? _palette![(int)Math.Clamp(Math.Round(_matte!.Colour[0]), 0, _space.Highest) * Planes.Length + c] : _matte!.Colour[0] * 255;
                TakeBack(into, gains, (float)matte);
            }

            if (_shown is { } shown)
            {
                foreach (ref byte level in into)
                {
                    level = shown[level];
                }
            }
        }
    }

    // A row's colours, a pixel's components together (as 8-bit levels, the matte taken back from them), into its light.
    private void Light(ReadOnlySpan<byte> parts, int offset)
    {
        byte[] rented = ArrayPool<byte>.Shared.Rent(3 * _width);
        try
        {
            var light = rented.AsSpan(0, 3 * _width);
            if (_profile is { } profile)
            {
                profile.ToLight(parts, light);
            }
            else
            {
                _inks!.ToLight(parts, light);
            }

            Span<byte> red = Planes![0].AsSpan(offset, _width), green = Planes[1].AsSpan(offset, _width), blue = Planes[2].AsSpan(offset, _width);
            for (int x = 0; x < red.Length; x++)
            {
                var pixel = light.Slice(3 * x, 3);
                (red[x], green[x], blue[x]) = (pixel[0], pixel[1], pixel[2]);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    // A row of ink, or of colours with a profile, whose samples are not its levels as they lie: gathered, then shown.
    private void Gathered<T>(T s, int offset, ReadOnlySpan<float> gains) where T : ISamples, allows ref struct
    {
        int components = _components;
        byte[] rented = ArrayPool<byte>.Shared.Rent(components * _width);
        try
        {
            var parts = rented.AsSpan(0, components * _width);
            for (int c = 0; c < components; c++)
            {
                byte[]? table = _bits == 16 ? null : _bytes[c];
                float matte = gains.IsEmpty ? 0 : (float)(_matte!.Colour[c] * 255);
                for (int x = 0, at = c; at < parts.Length; x++, at += components)
                {
                    int v = s.At(x, c);
                    byte level = table is null ? Level(c, v) : table[v];
                    parts[at] = gains.IsEmpty || gains[x] == 1f ? level : TakeBack(level, gains[x], matte);
                }
            }

            Light(parts, offset);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented);
        }
    }

    // A 16-bit row, kept as values, through its profile.
    private void WideLight(int offset)
    {
        int width = _width, components = _components;
        float[] rented = ArrayPool<float>.Shared.Rent((components + 3) * width);
        try
        {
            Span<float> parts = rented.AsSpan(0, components * width), light = rented.AsSpan(components * width, 3 * width);
            for (int c = 0; c < components; c++)
            {
                var plane = Values.AsSpan(c * _size + offset, width);
                for (int x = 0; x < width; x++)
                {
                    parts[components * x + c] = plane[x];
                }
            }

            _profile!.ToLight(parts, light);
            for (int c = 0; c < components; c++)
            {
                var plane = Values.AsSpan(c * _size + offset, width);
                for (int x = 0; x < width; x++)
                {
                    plane[x] = light[3 * x + c];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // Packed samples of 1, 2 or 4 bits to their pixels, a byte of them at a time.
    private static void Expand(ReadOnlySpan<byte> packed, ReadOnlySpan<ulong> spread, int bits, Span<byte> into)
    {
        int each = 8 / bits, whole = into.Length / each;
        if (bits == 1)
        {
            for (int i = 0; i < whole; i++)
            {
                MemoryMarshal.Write(into.Slice(8 * i, 8), in spread[packed[i]]);
            }
        }
        else
        {
            var bytes = MemoryMarshal.AsBytes(spread);
            for (int i = 0; i < whole; i++)
            {
                bytes.Slice(8 * packed[i], each).CopyTo(into.Slice(each * i, each));
            }
        }

        int rest = into.Length - whole * each;
        if (rest > 0)
        {
            MemoryMarshal.AsBytes(spread).Slice(8 * packed[whole], rest).CopyTo(into[(whole * each)..]);
        }
    }

    // c = m + (c' - m) / a on 8-bit levels, clamped.
    private static void TakeBack(Span<byte> levels, ReadOnlySpan<float> gains, float matte)
    {
        for (int x = 0; x < gains.Length && x < levels.Length; x++)
        {
            if (gains[x] != 1f)
            {
                levels[x] = TakeBack(levels[x], gains[x], matte);
            }
        }
    }

    private static byte TakeBack(byte level, float gain, float matte) => (byte)Math.Clamp((int)MathF.Round(matte + (level - matte) * gain), 0, 255);

    private void Convert<T>(T s, int offset, ReadOnlySpan<float> gains, PdfTintCache? known) where T : ISamples, allows ref struct
    {
        int width = _width;
        if (_mode == PdfPixelMode.ColourKey)
        {
            var plane = Planes![0].AsSpan(offset, width);
            var key = _key!;
            for (int x = 0; x < width; x++)
            {
                bool inside = true;
                for (int c = 0; c < _components && inside; c++)
                {
                    int v = s.At(x, c);
                    inside = v >= key[2 * c] && v <= key[2 * c + 1];
                }

                plane[x] = inside ? (byte)0 : (byte)255;
            }

            return;
        }

        if (Sixteen)
        {
            for (int c = 0; c < _components; c++)
            {
                var plane = Values.AsSpan(c * _size + offset, width);
                for (int x = 0; x < width; x++)
                {
                    plane[x] = Wide(c, s.At(x, c));
                }

                float matte = gains.IsEmpty ? 0 : (float)_matte!.Colour[c];
                for (int x = 0; x < gains.Length; x++)
                {
                    plane[x] = gains[x] == 1f ? plane[x] : Math.Clamp(matte + (plane[x] - matte) * gains[x], 0f, 1f);
                }
            }

            if (_profile is not null)
            {
                WideLight(offset);
            }

            return;
        }

        bool wide = _bits == 16;
        Span<byte> first = Planes![0].AsSpan(offset, width), second = Planes.Length == 3 ? Planes[1].AsSpan(offset, width) : default, third = Planes.Length == 3 ? Planes[2].AsSpan(offset, width) : default;
        switch (_colour)
        {
            case PdfImageColour.Stencil:   // of 16 bits: fewer have their table
                for (int x = 0; x < width; x++)
                {
                    first[x] = StencilLevel(s.At(x, 0));
                }

                break;
            case PdfImageColour.Indexed:
            {
                var palette = _palette!;
                int channels = Planes.Length;
                for (int x = 0; x < width; x++)
                {
                    int entry = Index(s.At(x, 0)) * channels;
                    first[x] = palette[entry];
                    if (channels == 3)
                    {
                        (second[x], third[x]) = (palette[entry + 1], palette[entry + 2]);
                    }
                }

                for (int c = 0; c < channels && !gains.IsEmpty; c++)
                {
                    TakeBack(Planes[c].AsSpan(offset, width), gains, palette[(int)Math.Clamp(Math.Round(_matte!.Colour[0]), 0, _space.Highest) * channels + c]);
                }

                break;
            }

            case PdfImageColour.Cmyk or PdfImageColour.Rgb when _shows:
                Gathered(s, offset, gains);
                break;
            case PdfImageColour.Rgb:   // of up to 8 bits: 16 are kept as values above
            {
                byte[] t0 = _bytes[0], t1 = _bytes[1], t2 = _bytes[2];
                for (int x = 0; x < width; x++)
                {
                    first[x] = t0[s.At(x, 0)];
                    second[x] = t1[s.At(x, 1)];
                    third[x] = t2[s.At(x, 2)];
                }

                if (!gains.IsEmpty)
                {
                    TakeBack(first, gains, (float)(_matte!.Colour[0] * 255));
                    TakeBack(second, gains, (float)(_matte.Colour[1] * 255));
                    TakeBack(third, gains, (float)(_matte.Colour[2] * 255));
                }

                break;
            }

            case PdfImageColour.Lab or PdfImageColour.Tint:
            {
                Span<double> values = stackalloc double[32];
                values = values[.._components];
                Span<byte> rgb = stackalloc byte[3];
                for (int x = 0; x < width; x++)
                {
                    ulong key = 0;
                    if (known is not null)
                    {
                        for (int c = 0; c < values.Length; c++)
                        {
                            key = key << _bits | (uint)s.At(x, c);
                        }

                        if (known.TryGet(key, out int packed))
                        {
                            first[x] = (byte)(packed >> 16);
                            if (Planes.Length == 3)
                            {
                                (second[x], third[x]) = ((byte)(packed >> 8), (byte)packed);
                            }

                            continue;
                        }
                    }

                    for (int c = 0; c < values.Length; c++)
                    {
                        int v = s.At(x, c);
                        values[c] = wide ? Sample(c, v) : _values[c][v];
                        if (!gains.IsEmpty && gains[x] != 1f)
                        {
                            var (low, high) = _space.DefaultDecode(c, _bits);
                            values[c] = Math.Clamp(_matte!.Colour[c] + (values[c] - _matte.Colour[c]) * gains[x], Math.Min(low, high), Math.Max(low, high));
                        }
                    }

                    if (_colour == PdfImageColour.Lab)
                    {
                        LabToRgb(values[0], values[1], values[2], _space.White, rgb);
                    }
                    else
                    {
                        PdfColours.ToBytes(_file, _space, values, rgb);
                        known?.Add(key, rgb[0] << 16 | rgb[1] << 8 | rgb[2]);
                    }

                    first[x] = rgb[0];
                    if (Planes.Length == 3)
                    {
                        (second[x], third[x]) = (rgb[1], rgb[2]);
                    }
                }

                break;
            }
        }
    }

    /// <summary>L*a*b* under <paramref name="white"/> to XYZ, scaled to D65 per component, to sRGB (IEC 61966-2-1's matrix and curve), rounded half to even.</summary>
    public static void LabToRgb(double l, double a, double b, double[] white, Span<byte> rgb)
    {
        double fy = (l + 16) / 116, fx = fy + a / 500, fz = fy - b / 200;
        double x = white[0] * Inverse(fx) * D65[0] / white[0];
        double y = white[1] * Inverse(fy) * D65[1] / white[1];
        double z = white[2] * Inverse(fz) * D65[2] / white[2];
        for (int k = 0; k < 3; k++)
        {
            double v = SrgbMatrix[3 * k] * x + SrgbMatrix[3 * k + 1] * y + SrgbMatrix[3 * k + 2] * z;
            v = v <= 0.0031308 ? 12.92 * v : 1.055 * Math.Pow(Math.Max(v, 0), 1 / 2.4) - 0.055;
            rgb[k] = (byte)Math.Clamp(Math.Round(v * 255, MidpointRounding.ToEven), 0, 255);
        }

        static double Inverse(double t) => t > 6.0 / 29 ? Math.Pow(t, 3) : 3 * Math.Pow(6.0 / 29, 2) * (t - 4.0 / 29);
    }

    // A row's samples by pixel and component: 8-bit bytes as they are or other depths unpacked, a pixel's components
    // together or a component's pixels together.
    private interface ISamples
    {
        int At(int x, int c);
    }

    private readonly ref struct Together8(ReadOnlySpan<byte> samples, int components) : ISamples
    {
        private readonly ReadOnlySpan<byte> _samples = samples;

        public int At(int x, int c) => _samples[x * components + c];
    }

    private readonly ref struct Together16(ReadOnlySpan<ushort> samples, int components) : ISamples
    {
        private readonly ReadOnlySpan<ushort> _samples = samples;

        public int At(int x, int c) => _samples[x * components + c];
    }

    private readonly ref struct Apart8(ReadOnlySpan<byte> samples, int width) : ISamples
    {
        private readonly ReadOnlySpan<byte> _samples = samples;

        public int At(int x, int c) => _samples[c * width + x];
    }

    private readonly ref struct Apart16(ReadOnlySpan<ushort> samples, int width) : ISamples
    {
        private readonly ReadOnlySpan<ushort> _samples = samples;

        public int At(int x, int c) => _samples[c * width + x];
    }
}

/// <summary>
/// The colours met last of an image of several colourants, by all their samples in one number (exactly: a slot holds the
/// number it answers for), so that a tint transform runs once for the pixels of one colour near each other. One thread's.
/// </summary>
internal sealed class PdfTintCache : IDisposable
{
    private const int Slots = 1 << 12;

    private ulong[] _keys = ArrayPool<ulong>.Shared.Rent(Slots);
    private int[] _colours = ArrayPool<int>.Shared.Rent(Slots);   // red, green and blue in one number; -1 for none

    public PdfTintCache() => _colours.AsSpan(0, Slots).Fill(-1);

    public bool TryGet(ulong key, out int colour)
    {
        int slot = Slot(key);
        colour = _colours[slot];
        return colour >= 0 && _keys[slot] == key;
    }

    public void Add(ulong key, int colour)
    {
        int slot = Slot(key);
        (_keys[slot], _colours[slot]) = (key, colour);
    }

    public void Dispose()
    {
        ArrayPool<ulong>.Shared.Return(_keys);
        ArrayPool<int>.Shared.Return(_colours);
        (_keys, _colours) = ([], []);
    }

    private static int Slot(ulong key) => (int)((key * 0x9E3779B97F4A7C15UL) >> 52);
}
