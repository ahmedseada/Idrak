// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// JPEG 2000 (ITU-T T.800, ISO/IEC 15444-1): JP2 files and raw codestreams, 1 to 16 bits a sample (deeper ones by their
/// highest 16), signed or not, components sampled apart, palettes, channel definitions, and sRGB, grey, sYCC and CMYK
/// colours. <see cref="Jpeg2000Codestream"/> says what of the coding is read: all of Part 1.
/// <para>
/// For a container's image (<see cref="DecodeSamples"/>) the container's colour space wins over the file's own: with an
/// indexed one the samples stay the indices they are (the file's palette is not applied), any other gets them over the
/// full range of 8 or 16 bits. A profile the file gives instead of a colour space is handed over with the samples
/// (<see cref="ImageSamples.Profile"/>), not applied. The opacity the file holds is given when the parameter SMaskInData asks for it (1: as it
/// is; 2: the colours were multiplied by it, and are divided again).
/// </para>
/// </summary>
internal sealed class Jpeg2000Codec : IImageCodec
{
    private const uint Jp2Header = 0x6A703268, Codestream = 0x6A703263;
    private const int ColourChannel = 0, OpacityChannel = 1, MultipliedChannel = 2;

    // Enumerated colour spaces (T.800, Table I.10, and T.801's).
    private const int Cmyk = 12, Srgb = 16, Grey = 17, Sycc = 18;

    private static ReadOnlySpan<byte> Signature => [0, 0, 0, 12, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A];

    public string Name => "jpeg2000";

    public IReadOnlyCollection<string> Extensions { get; } = [".jp2", ".j2k", ".jpx", ".j2c"];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (header.Length < 4 || !header.StartsWith(Signature) && BinaryPrimitives.ReadUInt32BigEndian(header) != 0xFF4FFF51)
        {
            return null;
        }

        var boxes = Boxes.Read(header);
        if (boxes.Start >= 0 && Jpeg2000Codestream.Size(header[boxes.Start..]) is var (width, height, components))
        {
            return new ImageInfo(width, height, boxes.Channels(components) >= 3 ? 3 : 1, Name);
        }

        return new ImageInfo(boxes.Width, boxes.Height, 3, Name);            // the codestream lies beyond these bytes: the size its box gives, if it did
    }

    public ImageData Decode(ReadOnlySpan<byte> file) => SampleImages.ToImage(DecodeSamples(file, ImageCodecOptions.None));

    public ImageSamples DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var boxes = Boxes.Read(data);
        if (boxes.Start < 0)
        {
            throw new InvalidDataException("not JPEG 2000 data (no codestream in it).");
        }

        // The blocks are decoded on several threads, which cannot share a span.
        byte[] file = ArrayPool<byte>.Shared.Rent(data.Length);
        try
        {
            data.CopyTo(file);
            var stream = new Jpeg2000Codestream(file, boxes.Start, data.Length, options.MaxBytes > 0 ? Math.Min(options.MaxBytes, Array.MaxLength) : Array.MaxLength);
            return Samples(stream, boxes, options);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(file);
        }
    }

    private static ImageSamples Samples(Jpeg2000Codestream stream, Boxes boxes, ImageCodecOptions options)
    {
        bool indexed = string.Equals(options.Colour, ImageSamples.Indexed, StringComparison.OrdinalIgnoreCase);
        var channels = Channels(stream.Components.Count, boxes, indexed);

        // The colour channels in the order of the colours they give, then what stands for opacity.
        var colours = channels.Where(c => c.Kind == ColourChannel).OrderBy(c => c.Colour).ToList();
        var opacity = channels.Find(c => c.Kind is OpacityChannel or MultipliedChannel && c.Colour == 0);
        int own = boxes.Colours, count = options.Components > 0 ? options.Components : own > 0 ? own : colours.Count switch { 1 or 2 => 1, 3 or 4 => 3, var n => n };
        if (colours.Count > count)
        {
            // More than the colour space takes: the first past it is opacity when nothing says which channel is.
            opacity ??= boxes.Definitions is null ? colours[count] : null;
            colours.RemoveRange(count, colours.Count - count);
        }

        int asked = (int)options.Number("SMaskInData", 0);
        if (asked == 0)
        {
            opacity = null;
        }

        var used = new HashSet<int>(colours.Append(opacity ?? colours[0]).Select(c => c.Component));
        var components = stream.Decode(used.Contains);

        // The image's grid: that of its finest components, or the reference grid when the container's size is that one's.
        var (x0, y0, x1, y1) = stream.Area;
        int stepX = used.Min(c => components[c]!.StepX), stepY = used.Min(c => components[c]!.StepY);
        if (options.Width == x1 - x0 && options.Height == y1 - y0)
        {
            (stepX, stepY) = (1, 1);
        }

        var grid = new Grid(x0, y0, stepX, stepY, (int)((x1 + (long)stepX - 1) / stepX - (x0 + (long)stepX - 1) / stepX), (int)((y1 + (long)stepY - 1) / stepY - (y0 + (long)stepY - 1) / stepY));
        long taken = (long)grid.Width * grid.Height * (colours.Count + (opacity is null ? 0 : 1));
        if (taken > (options.MaxBytes > 0 ? options.MaxBytes : 4L * Array.MaxLength) || (long)grid.Width * grid.Height > Array.MaxLength)
        {
            throw new InvalidDataException($"a JPEG 2000 image of {grid.Width} x {grid.Height} pixels takes more than the bytes allowed.");
        }

        bool lightAndColour = colours.Count == 3 && (boxes.Enumerated is Sycc or 1 or 3 or 4
            || boxes.Enumerated is < 0 && boxes.ProfileColours == 0 && components[colours[0].Component]!.StepX == 1 && components[colours[1].Component]!.StepX > 1);
        int deepest = colours.Append(opacity ?? colours[0]).Max(c => Depth(c, components)), bits = deepest > 8 ? 16 : 8;
        var planes = new ReadOnlyMemory<byte>[colours.Count];
        var rows = new ushort[colours.Count][];
        bool wide = bits == 16 || lightAndColour || asked == 2 && opacity is not null;
        for (int c = 0; c < planes.Length; c++)
        {
            if (!wide)
            {
                planes[c] = Narrow(colours[c], components, grid, raw: indexed);
            }
            else
            {
                rows[c] = Wide(colours[c], components, grid, bits, raw: indexed);
            }
        }

        ushort[]? opaque = opacity is null || !wide ? null : Wide(opacity, components, grid, bits, raw: false);
        if (wide)
        {
            if (lightAndColour)
            {
                ToRgb(rows, grid, bits);
            }

            if (asked == 2 && opaque is not null)
            {
                Divide(rows, opaque, grid, bits);
            }

            for (int c = 0; c < planes.Length; c++)
            {
                planes[c] = Packed(rows[c], bits);
            }
        }

        ImageSamples? mask = opacity is null ? null
            : new ImageSamples(grid.Width, grid.Height, bits, [opaque is null ? Narrow(opacity, components, grid, raw: false) : Packed(opaque, bits)]) { Colour = ImageSamples.Grey };
        return new ImageSamples(grid.Width, grid.Height, bits, planes)
        {
            Colour = planes.Length switch { 1 => ImageSamples.Grey, 3 => ImageSamples.Rgb, 4 => ImageSamples.Cmyk, _ => null },
            Opacity = mask,
            Profile = boxes.Profile,
            Damage = stream.Damage,
        };
    }

    // What the image's channels are: its components, or the palette's columns through its component mapping, as the channel definitions say.
    private static List<Channel> Channels(int components, Boxes boxes, bool indexed)
    {
        var channels = new List<Channel>();
        if (boxes.Palette is { } palette && boxes.Mapping is { } mapping && !indexed)
        {
            foreach (var (component, column) in mapping)
            {
                if (component >= components || column >= palette.Columns.Length)
                {
                    throw new InvalidDataException("a JPEG 2000 palette mapped to a component or column that is not there.");
                }

                channels.Add(new Channel(component, column));
            }
        }
        else
        {
            for (int c = 0; c < components; c++)
            {
                channels.Add(new Channel(c, -1));
            }
        }

        for (int k = 0; k < channels.Count; k++)
        {
            channels[k].Colour = k + 1;
        }

        foreach (var (channel, kind, colour) in boxes.Definitions ?? [])
        {
            if (channel < channels.Count)
            {
                channels[channel].Kind = kind;
                channels[channel].Colour = colour == 65535 ? channel + 1 : colour;
            }
        }

        foreach (var channel in channels)
        {
            channel.Palette = channel.Column < 0 ? null : boxes.Palette!.Columns[channel.Column];
        }

        // Colours that all name no place, or none left at all: every channel is a colour in its order.
        return channels.Exists(c => c.Kind == ColourChannel) ? channels : [.. channels.Select((c, k) => new Channel(c.Component, c.Column) { Palette = c.Palette, Colour = k + 1 })];
    }

    private static int Depth(Channel channel, Jpeg2000Component?[] components) => channel.Palette?.Bits ?? components[channel.Component]!.Bits;

    // ---------------------------------------------------------------- channels to planes

    /// <summary>The image's pixels on the reference grid: from where, how far apart, how many.</summary>
    private readonly record struct Grid(int X0, int Y0, int StepX, int StepY, int Width, int Height)
    {
        /// <summary>The component's sample under each column (or row) of the image.</summary>
        public int[] Columns(Jpeg2000Component component) => Under(X0, StepX, component.StepX, Width, component.Width);

        public int[] Rows(Jpeg2000Component component) => Under(Y0, StepY, component.StepY, Height, component.Height);

        private static int[] Under(int start, int step, int componentStep, int count, int samples)
        {
            long first = (start + (long)componentStep - 1) / componentStep, begin = (start + (long)step - 1) / step;
            var under = new int[count];
            for (int k = 0; k < count; k++)
            {
                under[k] = (int)Math.Clamp((begin + k) * step / componentStep - first, 0, samples - 1);
            }

            return under;
        }
    }

    // A channel as bytes over their full range (raw: as they are): the component's own array when that is what they are.
    private static byte[] Narrow(Channel channel, Jpeg2000Component?[] components, Grid grid, bool raw)
    {
        var component = components[channel.Component]!;
        bool alike = component.Width == grid.Width && component.Height == grid.Height;
        if (alike && component.Bytes is { } bytes && channel.Palette is null && (raw || component.Bits == 8))
        {
            return bytes;
        }

        var levels = Levels(channel, component, 8, raw);
        var target = GC.AllocateUninitializedArray<byte>(grid.Width * grid.Height);
        int[]? columns = alike ? null : grid.Columns(component), lines = alike ? null : grid.Rows(component);
        HostParallel.For(grid.Height, Math.Max(1, (1 << 16) / grid.Width), (first, last) =>
        {
            for (int y = first; y < last; y++)
            {
                int from = (lines is null ? y : lines[y]) * component.Width;
                var row = target.AsSpan(y * grid.Width, grid.Width);
                for (int x = 0; x < row.Length; x++)
                {
                    int at = from + (columns is null ? x : columns[x]);
                    row[x] = (byte)levels[component.Bytes is { } narrow ? narrow[at] : component.Words![at]];
                }
            }
        });
        return target;
    }

    // A channel over the full range of `bits` (raw: as its samples are).
    private static ushort[] Wide(Channel channel, Jpeg2000Component?[] components, Grid grid, int bits, bool raw)
    {
        var component = components[channel.Component]!;
        bool alike = component.Width == grid.Width && component.Height == grid.Height;
        if (alike && component.Words is { } words && channel.Palette is null && (raw || component.Bits == bits))
        {
            return words;
        }

        var levels = Levels(channel, component, bits, raw);
        var target = GC.AllocateUninitializedArray<ushort>(grid.Width * grid.Height);
        int[]? columns = alike ? null : grid.Columns(component), lines = alike ? null : grid.Rows(component);
        HostParallel.For(grid.Height, Math.Max(1, (1 << 16) / grid.Width), (first, last) =>
        {
            for (int y = first; y < last; y++)
            {
                int from = (lines is null ? y : lines[y]) * component.Width;
                var row = target.AsSpan(y * grid.Width, grid.Width);
                for (int x = 0; x < row.Length; x++)
                {
                    int at = from + (columns is null ? x : columns[x]);
                    row[x] = levels[component.Bytes is { } narrow ? narrow[at] : component.Words![at]];
                }
            }
        });
        return target;
    }

    // What each sample value of a component stands for in a channel: its palette entry, over the full range of `bits`.
    private static ushort[] Levels(Channel channel, Jpeg2000Component component, int bits, bool raw)
    {
        long most = (1L << bits) - 1, own = (1L << (channel.Palette?.Bits ?? component.Bits)) - 1;
        var levels = new ushort[1 << component.Bits];
        for (int k = 0; k < levels.Length; k++)
        {
            long value = channel.Palette is { } palette ? palette.Entries.Length == 0 ? 0 : palette.Entries[Math.Min(k, palette.Entries.Length - 1)] : k;
            levels[k] = (ushort)(raw ? Math.Min(value, most) : (value * most * 2 + own) / (own * 2));
        }

        return levels;
    }

    private static byte[] Packed(ushort[] samples, int bits)
    {
        if (bits == 16)
        {
            var bytes = GC.AllocateUninitializedArray<byte>(checked(2 * samples.Length));
            if (BitConverter.IsLittleEndian)
            {
                BinaryPrimitives.ReverseEndianness(samples, MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan()));
            }
            else
            {
                samples.CopyTo(MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan()));
            }

            return bytes;
        }

        var narrow = GC.AllocateUninitializedArray<byte>(samples.Length);
        int i = 0;
        for (; i <= samples.Length - Vector<byte>.Count; i += Vector<byte>.Count)
        {
            Vector.Narrow(new Vector<ushort>(samples, i), new Vector<ushort>(samples, i + Vector<ushort>.Count)).CopyTo(narrow, i);
        }

        for (; i < samples.Length; i++)
        {
            narrow[i] = (byte)samples[i];
        }

        return narrow;
    }

    // Light and two colour differences to red, green and blue, as OpenJPEG's tools (and the PDF readers built on it) compute it.
    private static void ToRgb(ushort[][] rows, Grid grid, int bits)
    {
        int middle = 1 << (bits - 1), most = (1 << bits) - 1;
        HostParallel.For(grid.Height, Math.Max(1, (1 << 15) / grid.Width), (first, last) =>
        {
            Span<ushort> red = rows[0].AsSpan(first * grid.Width, (last - first) * grid.Width), green = rows[1].AsSpan(first * grid.Width, red.Length), blue = rows[2].AsSpan(first * grid.Width, red.Length);
            for (int i = 0; i < red.Length; i++)
            {
                int light = red[i], u = green[i] - middle, v = blue[i] - middle;
                red[i] = (ushort)Math.Clamp(light + (int)(1.402 * v), 0, most);
                green[i] = (ushort)Math.Clamp(light - (int)(0.344 * u + 0.714 * v), 0, most);
                blue[i] = (ushort)Math.Clamp(light + (int)(1.772 * u), 0, most);
            }
        });
    }

    // Colours that were multiplied by the opacity divided by it again (left as they are where it is clear).
    private static void Divide(ushort[][] rows, ushort[] opacity, Grid grid, int bits)
    {
        long most = (1L << bits) - 1;
        HostParallel.For(grid.Height, Math.Max(1, (1 << 15) / grid.Width), (first, last) =>
        {
            foreach (var row in rows)
            {
                for (int i = first * grid.Width; i < last * grid.Width; i++)
                {
                    long a = opacity[i];
                    if (a != 0 && a != most)
                    {
                        row[i] = (ushort)Math.Min(most, (row[i] * most * 2 + a) / (2 * a));
                    }
                }
            }
        });
    }

    /// <summary>One channel of the image: a component, or a palette's column looked up by one; what it is, and the colour it gives (from 1; 0 the whole image).</summary>
    private sealed class Channel(int component, int column)
    {
        public int Component => component;

        public int Column => column;

        public int Kind { get; set; }

        public int Colour { get; set; }

        public Column? Palette { get; set; }
    }

    private sealed record Column(int Bits, int[] Entries);

    private sealed record PaletteBox(Column[] Columns);

    /// <summary>What a JP2 file's boxes say (Annex I): where its codestream is, and what its components mean.</summary>
    private sealed class Boxes
    {
        /// <summary>Where the codestream starts; -1 when none was met.</summary>
        public int Start { get; private set; } = -1;

        public int Width { get; private set; }

        public int Height { get; private set; }

        /// <summary>The enumerated colour space, or -1.</summary>
        public int Enumerated { get; private set; } = -1;

        /// <summary>The colours of the ICC profile given instead of one; 0 for none.</summary>
        public int ProfileColours { get; private set; }

        /// <summary>That profile, a copy; empty for none.</summary>
        public byte[] Profile { get; private set; } = [];

        /// <summary>The colours of the file's colour space; 0 when it says none this codec knows.</summary>
        public int Colours => Enumerated switch
        {
            Grey or 0 or 15 => 1,
            Srgb or Sycc or 1 or 3 or 4 or 11 or 14 or 19 or 20 or 21 or 24 => 3,
            Cmyk or 13 => 4,
            _ => ProfileColours,
        };

        public PaletteBox? Palette { get; private set; }

        /// <summary>For each channel: the component, and the palette's column it is looked up in (-1: none).</summary>
        public List<(int Component, int Column)>? Mapping { get; private set; }

        public List<(int Channel, int Kind, int Colour)>? Definitions { get; private set; }

        /// <summary>The colours an image of <paramref name="components"/> components shows.</summary>
        public int Channels(int components) => Colours > 0 ? Colours : Mapping is { } mapping && Palette is not null ? mapping.Count : components;

        public static Boxes Read(ReadOnlySpan<byte> data)
        {
            var boxes = new Boxes();
            if (data.StartsWith(Signature))
            {
                boxes.Read(data, 0);
            }

            if (boxes.Start < 0)
            {
                // A raw codestream, or one whose boxes are damaged: its two first markers.
                boxes.Start = data.IndexOf((ReadOnlySpan<byte>)[0xFF, 0x4F, 0xFF, 0x51]);
            }

            return boxes;
        }

        private void Read(ReadOnlySpan<byte> data, int offset)
        {
            int at = 0;
            while (data.Length - at >= 8 && Start < 0)
            {
                long length = BinaryPrimitives.ReadUInt32BigEndian(data[at..]);
                uint type = BinaryPrimitives.ReadUInt32BigEndian(data[(at + 4)..]);
                int header = 8;
                if (length == 1 && data.Length - at >= 16)
                {
                    (length, header) = (BinaryPrimitives.ReadInt64BigEndian(data[(at + 8)..]), 16);
                }

                length = length == 0 ? data.Length - at : length;
                if (length < header)
                {
                    return;
                }

                int end = (int)Math.Min(data.Length, at + length);
                if (type == Codestream)
                {
                    Start = offset + at + header;
                    return;
                }

                if (end < at + length)
                {
                    return;                                           // it goes on past these bytes
                }

                var box = data[(at + header)..end];
                if (type == Jp2Header)
                {
                    Read(box, offset + at + header);
                }
                else
                {
                    try
                    {
                        Box(type, new ByteFields(box));
                    }
                    catch (InvalidDataException)
                    {
                        // A box cut short says nothing: the codestream still holds the image.
                    }
                }

                at = end;
            }
        }

        private void Box(uint type, ByteFields fields)
        {
            switch (type)
            {
                case 0x69686472:                                      // ihdr
                    (Height, Width) = ((int)Math.Min(int.MaxValue, fields.U32()), (int)Math.Min(int.MaxValue, fields.U32()));
                    break;
                case 0x636F6C72 when Enumerated < 0 && ProfileColours == 0:     // colr: the first one read stands
                    int method = fields.U8();
                    fields.Bytes(2);
                    if (method == 1)
                    {
                        Enumerated = (int)Math.Min(int.MaxValue, fields.U32());
                    }
                    else if (method is 2 or 3 && fields.Rest.Length >= 20)
                    {
                        ProfileColours = BinaryPrimitives.ReadUInt32BigEndian(fields.Rest[16..]) switch
                        {
                            0x47524159 => 1,                          // GRAY
                            0x434D594B => 4,                          // CMYK
                            _ => 3,
                        };
                        Profile = fields.Rest.ToArray();
                    }

                    break;
                case 0x70636C72:                                      // pclr
                    int entries = fields.U16(), columns = fields.U8();
                    var bits = new int[columns];
                    var signed = new bool[columns];
                    for (int c = 0; c < columns; c++)
                    {
                        int depth = fields.U8();
                        (bits[c], signed[c]) = ((depth & 0x7F) + 1, (depth & 0x80) != 0);
                    }

                    var values = new int[columns][];
                    for (int c = 0; c < columns; c++)
                    {
                        values[c] = new int[entries];
                    }

                    for (int e = 0; e < entries; e++)
                    {
                        for (int c = 0; c < columns; c++)
                        {
                            long value = 0;
                            foreach (byte b in fields.Bytes((bits[c] + 7) / 8))
                            {
                                value = value << 8 | b;
                            }

                            value = signed[c] ? value + (1L << (bits[c] - 1)) & (1L << bits[c]) - 1 : value;
                            values[c][e] = (int)(bits[c] > 16 ? value >> (bits[c] - 16) : value);
                        }
                    }

                    Palette = new PaletteBox([.. values.Select((v, c) => new Column(Math.Min(16, bits[c]), v))]);
                    break;
                case 0x636D6170:                                      // cmap
                    Mapping = [];
                    while (fields.Rest.Length >= 4)
                    {
                        int component = fields.U16();
                        bool looked = fields.U8() == 1;
                        int column = fields.U8();
                        Mapping.Add((component, looked ? column : -1));
                    }

                    break;
                case 0x63646566:                                      // cdef
                    Definitions = [];
                    for (int count = fields.U16(); count > 0; count--)
                    {
                        Definitions.Add((fields.U16(), fields.U16(), fields.U16()));
                    }

                    break;
                default:
                    break;
            }
        }
    }
}
