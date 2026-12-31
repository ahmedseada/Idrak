// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;

namespace Idrak.Imaging;

/// <summary>How a component is coded (COD, COC): its decompositions, code-blocks, wavelet and precincts.</summary>
internal sealed record Jpeg2000Coding(int Levels, int BlockX, int BlockY, int Style, bool Reversible, byte[] Precincts);

/// <summary>How a component is quantized (QCD, QCC): 0 not, 1 one step and its halves, 2 a step for each subband.</summary>
internal sealed record Jpeg2000Quantization(int Style, int Guard, ushort[] Steps);

/// <summary>A progression (COD's, or one of POC's): its order over resolutions and components from a first to before an end, up to a layer.</summary>
internal sealed record Jpeg2000Progression(int Order, int FirstResolution, int EndResolution, int FirstComponent, int EndComponent, int Layers);

/// <summary>A tile's component: its samples' place on the component's grid, its resolutions, and its wavelet samples while it is decoded.</summary>
internal sealed class Jpeg2000TileComponent
{
    public required Jpeg2000Coding Coding { get; init; }

    public required Jpeg2000Resolution[] Resolutions { get; init; }

    public required int StepX { get; init; }

    public required int StepY { get; init; }

    /// <summary>The bits a region of interest was moved up by.</summary>
    public required int Raised { get; init; }

    public Jpeg2000Resolution Full => Resolutions[^1];

    public int Width => Full.X1 - Full.X0;

    public int Height => Full.Y1 - Full.Y0;

    /// <summary>Its samples, whole numbers or values by its wavelet: pooled while the tile is decoded.</summary>
    public int[] Whole { get; set; } = [];

    public float[] Values { get; set; } = [];
}

/// <summary>A tile: its place, how it is coded, and where its data stands in the file.</summary>
internal sealed class Jpeg2000Tile
{
    public int X0 { get; set; }

    public int Y0 { get; set; }

    public int X1 { get; set; }

    public int Y1 { get; set; }

    public int Order { get; set; }

    public int Layers { get; set; }

    public int Transform { get; set; }

    public List<Jpeg2000Progression> Changes { get; set; } = [];

    /// <summary>The bytes after each of its parts' headers.</summary>
    public List<(int Start, int Length)> Parts { get; } = [];

    /// <summary>Its packets' headers when they stand apart from the packets (PPM, PPT); null when they do not.</summary>
    public byte[]? PackedHeaders { get; set; }

    public Jpeg2000TileComponent[] Components { get; set; } = [];
}

/// <summary>A decoded component: its samples as unsigned numbers of <see cref="Bits"/> bits (a signed one's raised by half its range).</summary>
internal sealed class Jpeg2000Component
{
    public required int Width { get; init; }

    public required int Height { get; init; }

    /// <summary>The bits of a sample, at most 16 (a deeper one's highest).</summary>
    public required int Bits { get; init; }

    /// <summary>Reference grid units from one sample to the next.</summary>
    public required int StepX { get; init; }

    public required int StepY { get; init; }

    /// <summary>The samples of up to 8 bits, or null.</summary>
    public byte[]? Bytes { get; init; }

    /// <summary>The samples of more, or null.</summary>
    public ushort[]? Words { get; init; }
}

/// <summary>
/// A JPEG 2000 codestream (ITU-T T.800, Annexes A to G): tiles in any number of parts, the five progression orders and
/// changes between them, precincts, layers, packed packet headers, every code-block style, both wavelets, regions of
/// interest and the component transforms. Code-blocks, tiles and wavelet lines are independent, so they are spread over
/// the cores; the samples do not depend on how many.
/// </summary>
internal sealed class Jpeg2000Codestream
{
    private const int MostPrecincts = 1 << 22;                  // of a tile: more would take far more memory than any image's packets

    private readonly byte[] _file;
    private readonly int _fileEnd;
    private readonly long _most;
    private readonly List<string> _damage = [];

    private int _x0, _y0, _x1, _y1, _tileWidth, _tileHeight, _tileX, _tileY, _tilesAcross, _tilesDown;
    private (int Precision, bool Signed, int StepX, int StepY)[] _components = [];

    // The main header's coding and quantization, which a tile's own replace for it.
    private Settings _main = new();
    private readonly SortedDictionary<int, byte[]> _packed = [];
    private readonly Dictionary<int, TileParts> _tiles = [];

    /// <summary>The codestream at <paramref name="start"/> of <paramref name="file"/> (its first <paramref name="end"/> bytes), its headers read; its samples may take <paramref name="most"/> bytes.</summary>
    public Jpeg2000Codestream(byte[] file, int start, int end, long most)
    {
        (_file, _fileEnd, _most) = (file, end, most);
        ReadHeaders(start);
    }

    /// <summary>The image's area on the reference grid.</summary>
    public (int X0, int Y0, int X1, int Y1) Area => (_x0, _y0, _x1, _y1);

    /// <summary>The components: bits a sample, and grid units from one sample to the next.</summary>
    public IReadOnlyList<(int Precision, bool Signed, int StepX, int StepY)> Components => _components;

    /// <summary>What was damaged or missing, for a person; null for nothing.</summary>
    public string? Damage => _damage.Count == 0 ? null
        : _damage.Count == 1 ? _damage[0] : string.Create(CultureInfo.InvariantCulture, $"{_damage[0]}; and {_damage.Count - 1} more of its tiles");

    /// <summary>
    /// The area and components a codestream's first bytes tell, for a file that is only asked its size; null when they are
    /// not a codestream's.
    /// </summary>
    public static (int Width, int Height, int Components)? Size(ReadOnlySpan<byte> data)
    {
        if (data.Length < 45 || BinaryPrimitives.ReadUInt32BigEndian(data) != 0xFF4FFF51)
        {
            return null;
        }

        long x1 = BinaryPrimitives.ReadUInt32BigEndian(data[8..]), y1 = BinaryPrimitives.ReadUInt32BigEndian(data[12..]);
        long x0 = BinaryPrimitives.ReadUInt32BigEndian(data[16..]), y0 = BinaryPrimitives.ReadUInt32BigEndian(data[20..]);
        int components = BinaryPrimitives.ReadUInt16BigEndian(data[40..]);
        int stepX = 255, stepY = 255;
        for (int c = 0; c < components && 42 + 3 * c + 3 <= data.Length; c++)
        {
            (stepX, stepY) = (Math.Min(stepX, data[42 + 3 * c + 1]), Math.Min(stepY, data[42 + 3 * c + 2]));
        }

        if (stepX == 0 || stepY == 0 || x1 <= x0 || y1 <= y0 || x1 > int.MaxValue || y1 > int.MaxValue)
        {
            return (0, 0, components);
        }

        return ((int)(Up(x1, stepX) - Up(x0, stepX)), (int)(Up(y1, stepY) - Up(y0, stepY)), components);
    }

    /// <summary>The components' samples; one <paramref name="wanted"/> says no to is null (its data is not decoded).</summary>
    public Jpeg2000Component?[] Decode(Func<int, bool> wanted)
    {
        var planes = new Jpeg2000Component?[_components.Length];
        var decoded = new bool[_components.Length];
        long bytes = 0;
        for (int c = 0; c < planes.Length; c++)
        {
            var (precision, _, stepX, stepY) = _components[c];
            decoded[c] = wanted(c);
            if (!decoded[c])
            {
                continue;
            }

            int w = Up(_x1, stepX) - Up(_x0, stepX), h = Up(_y1, stepY) - Up(_y0, stepY), bits = Math.Min(16, precision);
            long samples = Math.Max(1, (long)w * h);
            bytes += samples * (bits > 8 ? 2 : 1);
            if (w == 0 || h == 0 || bytes > _most || samples > Array.MaxLength)
            {
                throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture,
                    $"a JPEG 2000 image of {_x1 - _x0} x {_y1 - _y0} pixels and {_components.Length} components: {(w == 0 || h == 0 ? "a component has no samples" : $"it takes more than the {_most:N0} bytes allowed")}."));
            }

            planes[c] = new Jpeg2000Component
            {
                Width = w,
                Height = h,
                Bits = bits,
                StepX = stepX,
                StepY = stepY,
                Bytes = bits <= 8 ? new byte[samples] : null,
                Words = bits > 8 ? new ushort[samples] : null,
            };
        }

        int count = _tilesAcross * _tilesDown;
        var present = new List<int>(_tiles.Count);
        for (int t = 0; t < count; t++)
        {
            if (_tiles.ContainsKey(t))
            {
                present.Add(t);
            }
        }

        // Each tile holds its own samples while it is decoded, so many small ones hold little.
        var problems = new string?[present.Count];
        var packets = new long[present.Count];
        HostParallel.For(present.Count, 1, (first, last) =>
        {
            for (int k = first; k < last; k++)
            {
                try
                {
                    packets[k] = Tile(present[k], planes, decoded, out problems[k]);
                }
                catch (Exception e) when (e is InvalidDataException or OverflowException)
                {
                    problems[k] = e.Message;
                }
            }
        });

        for (int k = 0; k < problems.Length; k++)
        {
            if (problems[k] is { } problem)
            {
                _damage.Add(count == 1 ? $"JPEG 2000 data: {problem}" : string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 tile {present[k]} of {count}: {problem}"));
            }
        }

        if (present.Count < count)
        {
            _damage.Add(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 data: {count - present.Count} of its {count} tiles are missing"));
        }

        if (_damage.Count > 0 && packets.Sum() == 0)
        {
            throw new InvalidDataException(_damage[0] + ".");
        }

        return planes;
    }

    private static int Up(int value, int step) => (int)Up((long)value, step);

    private static long Up(long value, long step) => (value + step - 1) / step;

    // ---------------------------------------------------------------- headers

    /// <summary>What COD, COC, QCD, QCC, RGN and POC say, in the main header or a tile's.</summary>
    private sealed class Settings
    {
        public int Order, Layers = 1, Transform;
        public Jpeg2000Coding? Coding;
        public Jpeg2000Quantization? Quantization;
        public readonly Dictionary<int, Jpeg2000Coding> Codings = [];
        public readonly Dictionary<int, Jpeg2000Quantization> Quantizations = [];
        public readonly Dictionary<int, int> Raised = [];
        public readonly List<Jpeg2000Progression> Changes = [];
        public bool Coded;
    }

    private sealed class TileParts
    {
        public readonly Settings Own = new();
        public readonly List<(int Start, int Length)> Parts = [];
        public MemoryStream? Headers;
        public bool Cut;
    }

    private void ReadHeaders(int start)
    {
        int at = start;
        if (_fileEnd - at < 4 || U16(at) != 0xFF4F || U16(at + 2) != 0xFF51)
        {
            throw new InvalidDataException("not a JPEG 2000 codestream (no start and size markers).");
        }

        at += 2;
        while (true)
        {
            if (_fileEnd - at < 4)
            {
                if (_tiles.Count == 0)
                {
                    throw new InvalidDataException("a JPEG 2000 codestream that ends before its first tile.");
                }

                return;                                             // no end mark: what tiles lack is told with them
            }

            int marker = U16(at);
            if (marker == 0xFFD9)
            {
                break;
            }

            int length = U16(at + 2);
            if (marker < 0xFF00 || length < 2 || length > _fileEnd - at - 2)
            {
                if (_tiles.Count == 0)
                {
                    throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"a JPEG 2000 header that is damaged or cut short at byte {at - start}."));
                }

                _damage.Add(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 data that cannot be read on from byte {at - start}"));
                return;
            }

            if (marker == 0xFF90)
            {
                if (_packedAll.Length == 0 && _packed.Count > 0)
                {
                    _packedAll = [.. _packed.Values.SelectMany(b => b)];
                }

                if (_main.Coding is null || _main.Quantization is null)
                {
                    throw new InvalidDataException("a JPEG 2000 codestream without its coding or quantization defaults.");
                }

                if (!TilePart(ref at))
                {
                    return;
                }

                continue;
            }

            Segment(marker, new ByteFields(_file.AsSpan(at + 4, length - 2), "a JPEG 2000 header segment that is cut short."), _main);
            at += 2 + length;
        }
    }

    private int U16(int at) => _file[at] << 8 | _file[at + 1];

    // The headers of PPM segments joined in their order, and how far the tile-parts have taken theirs from them.
    private byte[] _packedAll = [];
    private int _packedAt;

    // A tile-part from its start marker: its header's segments, and where its packets stand. False when the file ends with it.
    private bool TilePart(ref int at)
    {
        if (_fileEnd - at < 14)
        {
            _damage.Add("JPEG 2000 data that ends in a tile's header");
            return false;
        }

        int index = U16(at + 4);
        long size = BinaryPrimitives.ReadUInt32BigEndian(_file.AsSpan(at + 6));
        long end = size == 0 ? _fileEnd : at + size;
        if (index >= _tilesAcross * _tilesDown || size is > 0 and < 14)
        {
            _damage.Add(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 data with a part of tile {index} that cannot be ({_tilesAcross * _tilesDown} tiles)"));
            if (size < 14)
            {
                return false;
            }

            at = (int)Math.Min(end, _fileEnd);
            return true;
        }

        if (!_tiles.TryGetValue(index, out var tile))
        {
            _tiles[index] = tile = new TileParts();
        }

        int position = at + 12;
        SortedDictionary<int, byte[]>? packed = null;
        while (true)
        {
            if (_fileEnd - position < 2)
            {
                tile.Cut = true;
                return false;
            }

            int marker = U16(position);
            if (marker == 0xFF93)
            {
                position += 2;
                break;
            }

            int length = _fileEnd - position < 4 ? 0 : U16(position + 2);
            if (marker < 0xFF00 || length < 2 || length > _fileEnd - position - 2)
            {
                tile.Cut = true;
                return false;
            }

            try
            {
                var fields = new ByteFields(_file.AsSpan(position + 4, length - 2), "a header segment that is cut short.");
                if (marker == 0xFF61)
                {
                    (packed ??= [])[fields.U8()] = fields.Rest.ToArray();
                }
                else if (marker != 0xFF51)
                {
                    Segment(marker, fields, tile.Own);
                }
            }
            catch (InvalidDataException e)
            {
                _damage.Add(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 tile {index}: {e.Message.TrimEnd('.')}"));
            }

            position += 2 + length;
        }

        if (packed is not null)
        {
            tile.Headers ??= new MemoryStream();
            foreach (var bytes in packed.Values)
            {
                tile.Headers.Write(bytes);
            }
        }
        else if (_packed.Count > 0)
        {
            // This part's own among the main header's: its length, then as many bytes.
            tile.Headers ??= new MemoryStream();
            if (_packedAll.Length - _packedAt >= 4)
            {
                uint bytes = BinaryPrimitives.ReadUInt32BigEndian(_packedAll.AsSpan(_packedAt));
                int here = (int)Math.Min(bytes, _packedAll.Length - _packedAt - 4);
                tile.Headers.Write(_packedAll, _packedAt + 4, here);
                _packedAt += 4 + here;
            }
        }

        tile.Cut |= end > _fileEnd;
        int stop = (int)Math.Min(end, _fileEnd);
        if (size == 0 && stop - position >= 2 && U16(stop - 2) == 0xFFD9)
        {
            stop -= 2;                                              // the end mark after a last part that names no length
        }

        if (stop > position)
        {
            tile.Parts.Add((position, stop - position));
        }

        at = Math.Max(stop, position);
        return true;
    }

    private void Segment(int marker, ByteFields fields, Settings settings)
    {
        switch (marker)
        {
            case 0xFF51:
                ImageSize(ref fields);
                break;
            case 0xFF52:
                {
                    int flags = fields.U8();
                    settings.Order = fields.U8();
                    settings.Layers = Math.Max(1, fields.U16());
                    settings.Transform = fields.U8();
                    settings.Coded = true;
                    if (settings.Transform > 1)
                    {
                        throw new NotSupportedException("a JPEG 2000 component transform of Part 2 is not read.");
                    }

                    if (settings.Order > 4)
                    {
                        throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"a JPEG 2000 codestream of progression order {settings.Order}, which does not exist."));
                    }

                    settings.Coding = Coding(ref fields, (flags & 1) != 0);
                    break;
                }

            case 0xFF53:
                {
                    int component = Component(ref fields);
                    settings.Codings[component] = Coding(ref fields, (fields.U8() & 1) != 0);
                    break;
                }

            case 0xFF5C:
                settings.Quantization = Quantization(ref fields);
                break;
            case 0xFF5D:
                {
                    int component = Component(ref fields);
                    settings.Quantizations[component] = Quantization(ref fields);
                    break;
                }

            case 0xFF5E:
                {
                    int component = Component(ref fields);
                    if (fields.U8() != 0)
                    {
                        throw new NotSupportedException("a JPEG 2000 region of interest of an unknown kind.");
                    }

                    settings.Raised[component] = fields.U8();
                    break;
                }

            case 0xFF5F:
                while (fields.Rest.Length >= (_components.Length < 257 ? 7 : 9))
                {
                    int firstResolution = fields.U8(), firstComponent = Component(ref fields), layers = fields.U16(), endResolution = fields.U8();
                    int endComponent = Component(ref fields), order = fields.U8();
                    settings.Changes.Add(new Jpeg2000Progression(Math.Min(4, order), firstResolution, endResolution, firstComponent,
                        endComponent == 0 ? _components.Length : endComponent, layers));
                }

                break;
            case 0xFF60:
                _packed[fields.U8()] = fields.Rest.ToArray();
                break;
            case 0xFF50:
                throw new NotSupportedException("a high-throughput JPEG 2000 codestream (Part 15) is not read.");
            default:
                break;                                              // lengths, comments, registrations: nothing of the picture
        }
    }

    private void ImageSize(ref ByteFields fields)
    {
        fields.U16();
        long x1 = fields.U32(), y1 = fields.U32(), x0 = fields.U32(), y0 = fields.U32();
        long tileWidth = fields.U32(), tileHeight = fields.U32(), tileX = fields.U32(), tileY = fields.U32();
        int count = fields.U16();
        if (x1 > int.MaxValue || y1 > int.MaxValue || x0 >= x1 || y0 >= y1 || tileWidth == 0 || tileHeight == 0 || tileX > x0 || tileY > y0
            || tileX + tileWidth <= x0 || tileY + tileHeight <= y0 || count is 0 or > 16384)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"a JPEG 2000 image of {x1 - x0} x {y1 - y0} pixels, {count} components, in tiles of {tileWidth} x {tileHeight}, which cannot be."));
        }

        long across = Up(x1 - tileX, tileWidth), down = Up(y1 - tileY, tileHeight);
        if (across * down > 65535)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"a JPEG 2000 image of {across} x {down} tiles, more than a file can name."));
        }

        (_x0, _y0, _x1, _y1) = ((int)x0, (int)y0, (int)x1, (int)y1);
        (_tileWidth, _tileHeight, _tileX, _tileY) = ((int)Math.Min(tileWidth, int.MaxValue), (int)Math.Min(tileHeight, int.MaxValue), (int)tileX, (int)tileY);
        (_tilesAcross, _tilesDown) = ((int)across, (int)down);
        _components = new (int, bool, int, int)[count];
        for (int c = 0; c < count; c++)
        {
            int depth = fields.U8(), stepX = fields.U8(), stepY = fields.U8(), precision = (depth & 0x7F) + 1;
            if (stepX == 0 || stepY == 0 || precision > 38)
            {
                throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"a JPEG 2000 component of {precision} bits, a sample every {stepX} x {stepY}, which cannot be."));
            }

            _components[c] = (precision, (depth & 0x80) != 0, stepX, stepY);
        }
    }

    private int Component(ref ByteFields fields) => _components.Length < 257 ? fields.U8() : fields.U16();

    private static Jpeg2000Coding Coding(ref ByteFields fields, bool precincts)
    {
        int levels = fields.U8(), blockX = (fields.U8() & 15) + 2, blockY = (fields.U8() & 15) + 2, style = fields.U8(), wavelet = fields.U8();
        if (levels > 32 || blockX > 10 || blockY > 10 || blockX + blockY > 12)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 coding of {levels} levels and code-blocks of 2^{blockX} x 2^{blockY}, which cannot be."));
        }

        if ((style & Jpeg2000BlockDecoder.HighThroughput) != 0)
        {
            throw new NotSupportedException("high-throughput JPEG 2000 code-blocks (Part 15) are not read.");
        }

        if (wavelet > 1)
        {
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 wavelet {wavelet} (Part 2) is not read."));
        }

        var sizes = new byte[levels + 1];
        sizes.AsSpan().Fill(0xFF);
        if (precincts)
        {
            fields.Bytes(levels + 1).CopyTo(sizes);
            for (int r = 1; r < sizes.Length; r++)
            {
                if ((sizes[r] & 15) == 0 || sizes[r] >> 4 == 0)
                {
                    throw new InvalidDataException("JPEG 2000 precincts one sample wide or high, which only the lowest resolution may have.");
                }
            }
        }

        return new Jpeg2000Coding(levels, blockX, blockY, style, wavelet == 1, sizes);
    }

    private static Jpeg2000Quantization Quantization(ref ByteFields fields)
    {
        int style = fields.U8(), guard = style >> 5;
        style &= 31;
        if (style > 2)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"JPEG 2000 quantization of kind {style}, which does not exist."));
        }

        var steps = new ushort[style == 0 ? fields.Rest.Length : style == 1 ? 1 : fields.Rest.Length / 2];
        for (int b = 0; b < steps.Length; b++)
        {
            steps[b] = (ushort)(style == 0 ? (fields.U8() & 0xF8) << 8 : fields.U16());          // the exponent in the five high bits either way
        }

        return new Jpeg2000Quantization(style, guard, steps);
    }

    // ---------------------------------------------------------------- tiles

    // A tile's place and components, from the main header's settings and its own.
    private Jpeg2000Tile Layout(int index, TileParts parts)
    {
        var own = parts.Own;
        int column = index % _tilesAcross, row = index / _tilesAcross;
        var tile = new Jpeg2000Tile
        {
            X0 = (int)Math.Max(_tileX + (long)column * _tileWidth, _x0),
            Y0 = (int)Math.Max(_tileY + (long)row * _tileHeight, _y0),
            X1 = (int)Math.Min(_tileX + (column + 1L) * _tileWidth, _x1),
            Y1 = (int)Math.Min(_tileY + (row + 1L) * _tileHeight, _y1),
            Order = own.Coded ? own.Order : _main.Order,
            Layers = own.Coded ? own.Layers : _main.Layers,
            Transform = own.Coded ? own.Transform : _main.Transform,
            Changes = own.Changes.Count > 0 ? own.Changes : _main.Changes,
            PackedHeaders = parts.Headers?.ToArray(),
            Components = new Jpeg2000TileComponent[_components.Length],
        };
        tile.Parts.AddRange(parts.Parts);

        // A tile's own segment for a component, its own default, the main header's for the component, the main default.
        long precincts = 0;
        for (int c = 0; c < _components.Length; c++)
        {
            var coding = own.Codings.GetValueOrDefault(c) ?? own.Coding ?? _main.Codings.GetValueOrDefault(c) ?? _main.Coding!;
            var quantization = own.Quantizations.GetValueOrDefault(c) ?? own.Quantization ?? _main.Quantizations.GetValueOrDefault(c) ?? _main.Quantization!;
            int raised = own.Raised.TryGetValue(c, out int here) ? here : _main.Raised.GetValueOrDefault(c);
            var (precision, _, stepX, stepY) = _components[c];
            long x0 = Up(tile.X0, stepX), y0 = Up(tile.Y0, stepY), x1 = Up(tile.X1, stepX), y1 = Up(tile.Y1, stepY);
            var resolutions = new Jpeg2000Resolution[coding.Levels + 1];
            for (int r = 0; r < resolutions.Length; r++)
            {
                int down = coding.Levels - r;
                int rx0 = Halved(x0, down), ry0 = Halved(y0, down), rx1 = Halved(x1, down), ry1 = Halved(y1, down);
                int sizeX = coding.Precincts[r] & 15, sizeY = coding.Precincts[r] >> 4;
                int across = rx1 > rx0 ? (rx1 - 1 >> sizeX) - (rx0 >> sizeX) + 1 : 0, deep = ry1 > ry0 ? (ry1 - 1 >> sizeY) - (ry0 >> sizeY) + 1 : 0;
                precincts += (long)across * deep;
                if (precincts > MostPrecincts)
                {
                    throw new InvalidDataException("it has more precincts than packets could fill");
                }

                var bands = new Jpeg2000Band[r == 0 ? 1 : 3];
                for (int b = 0; b < bands.Length; b++)
                {
                    // Subband b of the level: LL alone at the lowest resolution, or HL, LH and HH beside the resolution below.
                    int orientation = r == 0 ? 0 : b + 1, level = r == 0 ? coding.Levels : down + 1, gain = orientation == 0 ? 0 : orientation == 3 ? 2 : 1;
                    long shiftX = (orientation & 1) != 0 ? 1L << (level - 1) : 0, shiftY = (orientation & 2) != 0 ? 1L << (level - 1) : 0;
                    int number = r == 0 ? 0 : 3 * (r - 1) + b + 1, step = Step(quantization, number, r);
                    int exponent = step >> 11;
                    bands[b] = new Jpeg2000Band
                    {
                        Orientation = orientation,
                        X0 = Halved(x0 - shiftX, level),
                        Y0 = Halved(y0 - shiftY, level),
                        X1 = Halved(x1 - shiftX, level),
                        Y1 = Halved(y1 - shiftY, level),
                        Left = (orientation & 1) != 0 ? resolutions[r - 1].X1 - resolutions[r - 1].X0 : 0,
                        Top = (orientation & 2) != 0 ? resolutions[r - 1].Y1 - resolutions[r - 1].Y0 : 0,
                        Planes = quantization.Guard + exponent - 1,
                        Step = (float)(Math.ScaleB(1 + (step & 0x7FF) / 2048.0, precision + gain - exponent)),
                    };
                }

                resolutions[r] = new Jpeg2000Resolution
                {
                    X0 = rx0,
                    Y0 = ry0,
                    X1 = rx1,
                    Y1 = ry1,
                    Bands = bands,
                    SizeX = sizeX,
                    SizeY = sizeY,
                    Across = across,
                    Down = deep,
                    Precincts = new Jpeg2000Precinct?[across * deep],
                };
            }

            tile.Components[c] = new Jpeg2000TileComponent { Coding = coding, Resolutions = resolutions, StepX = stepX, StepY = stepY, Raised = raised };
        }

        return tile;

        // Divided by 2^levels and rounded up.
        static int Halved(long value, int levels) => (int)(value + (1L << levels) - 1 >> levels);

        // A subband's step: its own, or the first with an exponent one less for each level up.
        static int Step(Jpeg2000Quantization quantization, int number, int resolution)
        {
            if (quantization.Style != 1)
            {
                return number < quantization.Steps.Length ? quantization.Steps[number] : throw new InvalidDataException("a subband has no quantization step");
            }

            int first = quantization.Steps[0], exponent = Math.Max(0, (first >> 11) - Math.Max(0, resolution - 1));
            return exponent << 11 | first & 0x7FF;
        }
    }

    // One tile into the components' planes: its packets, its code-blocks, its wavelets, its colours. The packets it read, and what it lacked.
    private long Tile(int index, Jpeg2000Component?[] planes, bool[] wanted, out string? problem)
    {
        var parts = _tiles[index];
        var tile = Layout(index, parts);
        var packets = new Jpeg2000PacketReader(_file, tile);
        packets.Read();
        problem = packets.Stopped ?? (parts.Cut ? "it is cut short" : null);

        // The transform makes the first three components of each other, so one of them wants all.
        bool mixed = tile.Transform == 1 && tile.Components.Length >= 3 && Alike(tile.Components[0], tile.Components[1]) && Alike(tile.Components[0], tile.Components[2]);
        bool Needed(int c) => wanted[c] || mixed && c < 3 && (wanted[0] || wanted[1] || wanted[2]);
        try
        {
            var blocks = new List<Work>();
            for (int c = 0; c < tile.Components.Length; c++)
            {
                var component = tile.Components[c];
                int samples = checked(component.Width * component.Height);
                if (!Needed(c) || samples == 0)
                {
                    continue;
                }

                if (component.Coding.Reversible)
                {
                    component.Whole = ArrayPool<int>.Shared.Rent(samples);
                    component.Whole.AsSpan(0, samples).Clear();
                }
                else
                {
                    component.Values = ArrayPool<float>.Shared.Rent(samples);
                    component.Values.AsSpan(0, samples).Clear();
                }

                foreach (var resolution in component.Resolutions)
                {
                    foreach (var precinct in resolution.Precincts)
                    {
                        foreach (var part in precinct?.Parts ?? [])
                        {
                            for (int k = 0; k < part.Blocks.Length; k++)
                            {
                                if (part.Blocks[k].FirstChunk >= 0)
                                {
                                    blocks.Add(new Work(component, part, k));
                                }
                            }
                        }
                    }
                }
            }

            int tooDeep = 0;
            HostParallel.For(blocks.Count, 2, (first, last) =>
            {
                using var decoder = new Jpeg2000BlockDecoder();
                for (int k = first; k < last; k++)
                {
                    if (!Block(decoder, blocks[k], packets.Chunks))
                    {
                        Interlocked.Increment(ref tooDeep);
                    }
                }
            });
            if (tooDeep > 0)
            {
                problem ??= string.Create(CultureInfo.InvariantCulture, $"{tooDeep} of its {blocks.Count} code-blocks say more than {Jpeg2000BlockDecoder.MostPlanes} bit planes, and are left out");
            }

            foreach (var component in tile.Components)
            {
                Synthesize(component);
            }

            if (mixed)
            {
                Unmix(tile.Components);
            }

            for (int c = 0; c < planes.Length; c++)
            {
                if (planes[c] is { } plane && tile.Components[c].Width > 0 && tile.Components[c].Height > 0)
                {
                    Store(tile.Components[c], plane, _components[c].Precision, Up(_x0, plane.StepX), Up(_y0, plane.StepY));
                }
            }

            return packets.Packets;
        }
        finally
        {
            foreach (var component in tile.Components)
            {
                ArrayPool<int>.Shared.Return(component.Whole);
                ArrayPool<float>.Shared.Return(component.Values);
                (component.Whole, component.Values) = ([], []);
            }
        }

        static bool Alike(Jpeg2000TileComponent a, Jpeg2000TileComponent b) =>
            a.Width == b.Width && a.Height == b.Height && a.Coding.Reversible == b.Coding.Reversible;
    }

    private readonly record struct Work(Jpeg2000TileComponent Component, Jpeg2000Part Part, int Index);

    // One code-block decoded and put in its place, its region of interest lowered and its values made whole or dequantized.
    private bool Block(Jpeg2000BlockDecoder decoder, in Work work, List<Jpeg2000Chunk> chunks)
    {
        var (component, part, index) = work;
        ref readonly var block = ref part.Blocks[index];
        int raised = component.Raised, planes = part.Band.Planes + raised - block.ZeroPlanes;
        if (planes > Jpeg2000BlockDecoder.MostPlanes)
        {
            return false;
        }

        if (planes <= 0)
        {
            return true;
        }

        decoder.Decode(_file, chunks, block, planes, component.Coding.Style, part.Band.Orientation);
        int w = block.Width, stride = component.Width;
        var values = decoder.Values[..(w * block.Height)];
        if (raised is > 0 and < 31)
        {
            Lower(values, raised);
        }

        for (int y = 0; y < block.Height; y++)
        {
            var from = values.Slice(y * w, w);
            int at = (block.Y + y) * stride + block.X;
            if (component.Coding.Reversible)
            {
                Halve(from, component.Whole.AsSpan(at, w));
            }
            else
            {
                Scale(from, component.Values.AsSpan(at, w), part.Band.Step / 2);
            }
        }

        return true;
    }

    // The samples of a region of interest were moved above every other's bits: those past them come back down (H.1).
    private static void Lower(Span<int> values, int raised)
    {
        long limit = 2L << raised;
        foreach (ref int value in values)
        {
            int size = Math.Abs(value);
            if (size >= limit)
            {
                value = value < 0 ? -(size >> raised) : size >> raised;
            }
        }
    }

    // Values with their half bit to whole numbers, rounded to zero.
    private static void Halve(ReadOnlySpan<int> from, Span<int> to)
    {
        int i = 0;
        for (; i <= from.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            var v = new Vector<int>(from[i..]);
            ((v + Vector.ShiftRightLogical(v, 31)) >> 1).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] = from[i] / 2;
        }
    }

    private static void Scale(ReadOnlySpan<int> from, Span<float> to, float step)
    {
        var steps = new Vector<float>(step);
        int i = 0;
        for (; i <= from.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            (Vector.ConvertToSingle(new Vector<int>(from[i..])) * steps).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] = from[i] * step;
        }
    }

    private static void Synthesize(Jpeg2000TileComponent component)
    {
        if (component.Whole.Length == 0 && component.Values.Length == 0)
        {
            return;
        }

        for (int r = 1; r < component.Resolutions.Length; r++)
        {
            Jpeg2000Resolution lower = component.Resolutions[r - 1], here = component.Resolutions[r];
            int width = here.X1 - here.X0, height = here.Y1 - here.Y0, lowWidth = lower.X1 - lower.X0, lowHeight = lower.Y1 - lower.Y0;
            bool oddX = (here.X0 & 1) != 0, oddY = (here.Y0 & 1) != 0;
            if (component.Coding.Reversible)
            {
                Jpeg2000Synthesis.Level(component.Whole, component.Width, width, height, lowWidth, lowHeight, oddX, oddY);
            }
            else
            {
                Jpeg2000Synthesis.Level(component.Values, component.Width, width, height, lowWidth, lowHeight, oddX, oddY);
            }
        }
    }

    // The component transforms undone (Annex G): the first three components from a light and two differences.
    private static void Unmix(Jpeg2000TileComponent[] components)
    {
        var (a, b, c) = (components[0], components[1], components[2]);
        int w = a.Width, h = a.Height;
        if (w == 0 || h == 0 || a.Whole.Length == 0 && a.Values.Length == 0)
        {
            return;
        }

        HostParallel.For(h, Math.Max(1, (1 << 16) / w), (first, last) =>
        {
            int start = first * w, length = (last - first) * w;
            if (a.Coding.Reversible)
            {
                Span<int> y = a.Whole.AsSpan(start, length), u = b.Whole.AsSpan(start, length), v = c.Whole.AsSpan(start, length);
                int i = 0;
                for (; i <= length - Vector<int>.Count; i += Vector<int>.Count)
                {
                    Vector<int> vu = new(u[i..]), vv = new(v[i..]), green = new Vector<int>(y[i..]) - ((vu + vv) >> 2);
                    (vv + green).CopyTo(y[i..]);
                    green.CopyTo(u[i..]);
                    (vu + green).CopyTo(v[i..]);
                }

                for (; i < length; i++)
                {
                    int green = y[i] - (u[i] + v[i] >> 2);
                    (y[i], u[i], v[i]) = (v[i] + green, green, u[i] + green);
                }
            }
            else
            {
                Span<float> y = a.Values.AsSpan(start, length), u = b.Values.AsSpan(start, length), v = c.Values.AsSpan(start, length);
                const float RedV = 1.402f, GreenU = 0.344136f, GreenV = 0.714136f, BlueU = 1.772f;
                int i = 0;
                for (; i <= length - Vector<float>.Count; i += Vector<float>.Count)
                {
                    Vector<float> light = new(y[i..]), vu = new(u[i..]), vv = new(v[i..]);
                    (light + vv * RedV).CopyTo(y[i..]);
                    (light - vu * GreenU - vv * GreenV).CopyTo(u[i..]);
                    (light + vu * BlueU).CopyTo(v[i..]);
                }

                for (; i < length; i++)
                {
                    (y[i], u[i], v[i]) = (y[i] + v[i] * RedV, y[i] - u[i] * GreenU - v[i] * GreenV, y[i] + u[i] * BlueU);
                }
            }
        });
    }

    // A tile's samples rounded, raised to start at 0, kept within the precision and written to the component's plane.
    private static void Store(Jpeg2000TileComponent component, Jpeg2000Component plane, int precision, int planeX, int planeY)
    {
        int w = component.Width, h = component.Height, left = component.Full.X0 - planeX, top = component.Full.Y0 - planeY;
        int middle = 1 << Math.Min(30, precision - 1), most = precision >= 31 ? int.MaxValue : (int)((1L << precision) - 1), spare = Math.Max(0, precision - 16);
        HostParallel.For(h, Math.Max(1, (1 << 16) / w), (first, last) =>
        {
            int[] line = ArrayPool<int>.Shared.Rent(w);
            try
            {
                for (int y = first; y < last; y++)
                {
                    var row = line.AsSpan(0, w);
                    if (component.Coding.Reversible)
                    {
                        Raise(component.Whole.AsSpan(y * w, w), row, middle, most);
                    }
                    else
                    {
                        Round(component.Values.AsSpan(y * w, w), row, middle, most);
                    }

                    int at = (top + y) * plane.Width + left;
                    if (plane.Bytes is not null)
                    {
                        Narrow(row, plane.Bytes.AsSpan(at, w));
                    }
                    else
                    {
                        var words = plane.Words.AsSpan(at, w);
                        for (int x = 0; x < words.Length; x++)
                        {
                            words[x] = (ushort)(row[x] >> spare);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(line);
            }
        });
    }

    private static void Raise(ReadOnlySpan<int> from, Span<int> to, int middle, int most)
    {
        var (middles, highest) = (new Vector<int>(middle), new Vector<int>(most));
        int i = 0;
        for (; i <= from.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            Vector.Min(Vector.Max(new Vector<int>(from[i..]) + middles, Vector<int>.Zero), highest).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] = Math.Min(Math.Max(from[i] + middle, 0), most);
        }
    }

    private static void Round(ReadOnlySpan<float> from, Span<int> to, int middle, int most)
    {
        // Half a step up and cut to a whole number: rounded to the nearest, as nothing here is below 0.
        float raise = middle + 0.5f, limit = Math.Min(most, 2147483520f);
        var (raises, limits) = (new Vector<float>(raise), new Vector<float>(limit));
        int i = 0;
        for (; i <= from.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            Vector.ConvertToInt32(Vector.Min(Vector.Max(new Vector<float>(from[i..]) + raises, Vector<float>.Zero), limits)).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] = (int)Math.Min(Math.Max(from[i] + raise, 0), limit);
        }
    }

    // Whole numbers of 0 to 255 as bytes.
    private static void Narrow(ReadOnlySpan<int> from, Span<byte> to)
    {
        int i = 0, count = Vector<int>.Count;
        for (; i <= from.Length - 4 * count; i += 4 * count)
        {
            var low = Vector.Narrow(new Vector<int>(from[i..]), new Vector<int>(from[(i + count)..]));
            var high = Vector.Narrow(new Vector<int>(from[(i + 2 * count)..]), new Vector<int>(from[(i + 3 * count)..]));
            Vector.AsVectorByte(Vector.Narrow(low, high)).CopyTo(to[i..]);
        }

        for (; i < from.Length; i++)
        {
            to[i] = (byte)from[i];
        }
    }
}
