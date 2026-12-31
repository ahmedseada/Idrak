// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>Some bytes of a code-block's data, from one packet and for one codeword segment.</summary>
internal struct Jpeg2000Chunk
{
    /// <summary>Where the bytes start in the file, and how many there are.</summary>
    public int Start, Length;

    /// <summary>The coding passes they add, and the block's next chunk (-1 for none).</summary>
    public int Passes, Next;

    /// <summary>Whether they go on in the segment of the chunk before; whether the file ends inside them.</summary>
    public bool Continues, Cut;
}

/// <summary>A code-block: where its values go in its tile's component, and what its packets have told of it so far.</summary>
internal struct Jpeg2000Block
{
    public int X, Y;

    public int Width, Height;

    /// <summary>Its chunks, a list through <see cref="Jpeg2000Chunk.Next"/>; -1 for none.</summary>
    public int FirstChunk, LastChunk;

    /// <summary>The bit planes missing at its top, and the bits its lengths are coded with.</summary>
    public int ZeroPlanes, LengthBits;

    /// <summary>The passes in its last codeword segment, and how many that takes.</summary>
    public int SegmentPasses, SegmentMost;

    public bool Included;
}

/// <summary>A tag tree (T.800, B.10.2): the least of each two by two values above them, each level coded as its difference from the one above.</summary>
internal sealed class Jpeg2000TagTree
{
    private const int Open = int.MaxValue;

    private readonly int _levels;
    private readonly int[] _starts, _widths, _values, _lows;

    public Jpeg2000TagTree(int width, int height)
    {
        _levels = 1 + 32 - BitOperations.LeadingZeroCount((uint)(Math.Max(width, height) - 1));
        _starts = new int[_levels];
        _widths = new int[_levels];
        int nodes = 0;
        for (int level = 0; level < _levels; level++)
        {
            (_starts[level], _widths[level]) = (nodes, width);
            nodes += width * height;
            (width, height) = (width + 1 >> 1, height + 1 >> 1);
        }

        _values = new int[nodes];
        _values.AsSpan().Fill(Open);
        _lows = new int[nodes];
    }

    /// <summary>Whether the value at (x, y) is less than <paramref name="threshold"/>, read as far as that takes.</summary>
    public bool Less(ref Jpeg2000HeaderBits bits, int x, int y, int threshold)
    {
        int low = 0, node = 0;
        for (int level = _levels - 1; level >= 0; level--)
        {
            node = _starts[level] + (y >> level) * _widths[level] + (x >> level);
            low = Math.Max(low, _lows[node]);
            while (low < threshold && low < _values[node])
            {
                if (bits.Next() != 0)
                {
                    _values[node] = low;
                }
                else
                {
                    low++;
                }
            }

            _lows[node] = low;
        }

        return _values[node] < threshold;
    }
}

/// <summary>A packet header's bits: a byte after 0xFF holds seven.</summary>
internal ref struct Jpeg2000HeaderBits(ReadOnlySpan<byte> data, int position)
{
    private readonly ReadOnlySpan<byte> _data = data;
    private int _left;
    private uint _byte;

    /// <summary>The byte after the ones read.</summary>
    public int Position { get; private set; } = position;

    /// <summary>Whether bits past the data's end were read (as zeros).</summary>
    public bool Overrun { get; private set; }

    public uint Next()
    {
        if (_left == 0)
        {
            _left = _byte == 0xFF ? 7 : 8;
            Load();
        }

        return _byte >> --_left & 1;
    }

    public int Read(int count)
    {
        uint value = 0;
        while (count-- > 0)
        {
            value = value << 1 | Next();
        }

        return (int)value;
    }

    /// <summary>To the header's end: a whole byte, and the one stuffed after a last 0xFF.</summary>
    public void Align()
    {
        if (_byte == 0xFF)
        {
            Load();
        }

        (_left, _byte) = (0, 0);
    }

    private void Load()
    {
        if (Position < _data.Length)
        {
            _byte = _data[Position++];
        }
        else
        {
            (_byte, Overrun) = (0, true);
        }
    }
}

/// <summary>One part of a precinct: its code-blocks in one subband.</summary>
internal sealed class Jpeg2000Part
{
    public required Jpeg2000Band Band { get; init; }

    public required int Across { get; init; }

    public required Jpeg2000Block[] Blocks { get; init; }

    public required Jpeg2000TagTree Inclusion { get; init; }

    public required Jpeg2000TagTree Zeros { get; init; }
}

/// <summary>A precinct, made when its first packet comes: its parts with code-blocks, and the layers it has had.</summary>
internal sealed class Jpeg2000Precinct
{
    public required Jpeg2000Part[] Parts { get; init; }

    public int Layer { get; set; }
}

/// <summary>A subband of one resolution: its place in the wavelet's plane and in its tile's component, its bit planes and step.</summary>
internal sealed class Jpeg2000Band
{
    /// <summary>0 LL, 1 HL, 2 LH, 3 HH.</summary>
    public required int Orientation { get; init; }

    public required int X0 { get; init; }

    public required int Y0 { get; init; }

    public required int X1 { get; init; }

    public required int Y1 { get; init; }

    /// <summary>Where its first sample stands in the component's array.</summary>
    public required int Left { get; init; }

    public required int Top { get; init; }

    /// <summary>The magnitude bit planes its blocks may have (Mb), without a region of interest's.</summary>
    public required int Planes { get; init; }

    /// <summary>What a quantized value is worth.</summary>
    public required float Step { get; init; }
}

/// <summary>A resolution of a tile's component: its subbands and its grid of precincts.</summary>
internal sealed class Jpeg2000Resolution
{
    public required int X0 { get; init; }

    public required int Y0 { get; init; }

    public required int X1 { get; init; }

    public required int Y1 { get; init; }

    public required Jpeg2000Band[] Bands { get; init; }

    /// <summary>The precincts' sizes as powers of two.</summary>
    public required int SizeX { get; init; }

    public required int SizeY { get; init; }

    public required int Across { get; init; }

    public required int Down { get; init; }

    public Jpeg2000Precinct?[] Precincts { get; set; } = [];

    /// <summary>The precinct <paramref name="index"/>, its code-blocks laid out when it is first asked for.</summary>
    public Jpeg2000Precinct Precinct(int index, int blockX, int blockY)
    {
        if (Precincts[index] is { } made)
        {
            return made;
        }

        // In a subband of a level that is halved, a precinct is half as wide and high.
        int halved = Bands[0].Orientation == 0 ? 0 : 1, sizeX = SizeX - halved, sizeY = SizeY - halved;
        int cellX = Math.Min(blockX, sizeX), cellY = Math.Min(blockY, sizeY);
        long px = (X0 >> SizeX) + index % Across, py = (Y0 >> SizeY) + index / Across;
        var parts = new List<Jpeg2000Part>(Bands.Length);
        foreach (var band in Bands)
        {
            int x0 = (int)Math.Max(band.X0, px << sizeX), x1 = (int)Math.Min(band.X1, px + 1 << sizeX);
            int y0 = (int)Math.Max(band.Y0, py << sizeY), y1 = (int)Math.Min(band.Y1, py + 1 << sizeY);
            if (x0 >= x1 || y0 >= y1)
            {
                continue;
            }

            int firstX = x0 >> cellX, firstY = y0 >> cellY, across = (x1 - 1 >> cellX) - firstX + 1, down = (y1 - 1 >> cellY) - firstY + 1;
            var blocks = new Jpeg2000Block[across * down];
            for (int k = 0; k < blocks.Length; k++)
            {
                int cx = firstX + k % across, cy = firstY + k / across;
                int left = Math.Max(x0, cx << cellX), top = Math.Max(y0, cy << cellY);
                blocks[k] = new Jpeg2000Block
                {
                    X = band.Left + left - band.X0,
                    Y = band.Top + top - band.Y0,
                    Width = (int)Math.Min(x1, (long)cx + 1 << cellX) - left,
                    Height = (int)Math.Min(y1, (long)cy + 1 << cellY) - top,
                    FirstChunk = -1,
                    LastChunk = -1,
                    LengthBits = 3,
                };
            }

            parts.Add(new Jpeg2000Part
            {
                Band = band,
                Across = across,
                Blocks = blocks,
                Inclusion = new Jpeg2000TagTree(across, down),
                Zeros = new Jpeg2000TagTree(across, down),
            });
        }

        return Precincts[index] = new Jpeg2000Precinct { Parts = [.. parts] };
    }
}

/// <summary>
/// A tile's packets read in the order its progressions give (T.800, Annex B): which code-blocks each adds data to, as
/// chunks. It stops where the data ends, or at a header that cannot be, and says why.
/// </summary>
internal sealed class Jpeg2000PacketReader(byte[] file, Jpeg2000Tile tile)
{
    private int _part = -1, _position, _end, _headerPosition;
    private long _passedOver;

    /// <summary>The chunks of every block.</summary>
    public List<Jpeg2000Chunk> Chunks { get; } = [];

    /// <summary>The packets read whole.</summary>
    public long Packets { get; private set; }

    /// <summary>Why it stopped before the last packet; null when it did not.</summary>
    public string? Stopped { get; private set; }

    /// <summary>Every packet of the tile, or as many as its data holds.</summary>
    public void Read()
    {
        if (tile.Changes.Count == 0)
        {
            Read(new Jpeg2000Progression(tile.Order, 0, int.MaxValue, 0, int.MaxValue, tile.Layers));
            return;
        }

        foreach (var change in tile.Changes)
        {
            if (!Read(change))
            {
                return;
            }
        }
    }

    // One progression; false when the data ended in it.
    private bool Read(Jpeg2000Progression progression)
    {
        int layers = Math.Min(progression.Layers, tile.Layers);
        var places = Places(progression);
        if (progression.Order >= 2)
        {
            foreach (var place in places)
            {
                for (int layer = Layer(place); layer < layers; layer++)
                {
                    if (!Packet(place, layer))
                    {
                        return false;
                    }
                }
            }

            return true;
        }

        // Layer by layer: over every place, or over each resolution's.
        for (int first = 0; first < places.Length;)
        {
            int end = progression.Order == 0 ? places.Length : first;
            while (end < places.Length && places[end].R == places[first].R)
            {
                end++;
            }

            var together = places.AsSpan(first, end - first);
            int layer = layers;
            foreach (var place in together)
            {
                layer = Math.Min(layer, Layer(place));
            }

            for (; layer < layers; layer++)
            {
                foreach (var place in together)
                {
                    if (Layer(place) > layer)
                    {
                        // Had in an earlier progression. Damaged data must not make this most of the work.
                        if (++_passedOver > 1 << 24 && _passedOver > 64 * Packets)
                        {
                            throw new InvalidDataException("its progressions go over the same packets again and again");
                        }
                    }
                    else if (!Packet(place, layer))
                    {
                        return false;
                    }
                }
            }

            first = end;
        }

        return true;
    }

    // The precincts of a progression in its order, each once.
    private Place[] Places(Jpeg2000Progression progression)
    {
        var places = new List<Place>();
        for (int c = Math.Min(progression.FirstComponent, tile.Components.Length); c < Math.Min(progression.EndComponent, tile.Components.Length); c++)
        {
            var component = tile.Components[c];
            int levels = component.Resolutions.Length - 1;
            for (int r = progression.FirstResolution; r <= levels && r < progression.EndResolution; r++)
            {
                var resolution = component.Resolutions[r];
                int down = levels - r;
                for (int k = 0; k < resolution.Across * resolution.Down; k++)
                {
                    places.Add(progression.Order < 2 ? new Place(c, r, k, 0, 0) : new Place(c, r, k,
                        Reference(resolution.X0, resolution.SizeX, k % resolution.Across, down, component.StepX, tile.X0),
                        Reference(resolution.Y0, resolution.SizeY, k / resolution.Across, down, component.StepY, tile.Y0)));
                }
            }
        }

        var ordered = places.ToArray();
        Array.Sort(ordered, progression.Order switch
        {
            0 or 1 => static (a, b) => Compare(a.R, b.R, a.C, b.C, 0, 0, 0, 0, a.K, b.K),
            2 => static (a, b) => Compare(a.R, b.R, a.Y, b.Y, a.X, b.X, a.C, b.C, a.K, b.K),
            3 => static (a, b) => Compare(a.Y, b.Y, a.X, b.X, a.C, b.C, a.R, b.R, a.K, b.K),
            _ => static (a, b) => Compare(a.C, b.C, a.Y, b.Y, a.X, b.X, a.R, b.R, a.K, b.K),
        });
        return ordered;

        // Where a precinct starts on the reference grid (B.12.1.3): the tile's edge for one the tile cuts.
        static long Reference(int start, int size, int k, int down, int step, int tileStart)
        {
            long at = (long)((start >> size) + k) << size;
            return at < start ? tileStart : (at << down) * step;
        }

        static int Compare(long a0, long b0, long a1, long b1, long a2, long b2, long a3, long b3, long a4, long b4) =>
            a0 != b0 ? a0.CompareTo(b0) : a1 != b1 ? a1.CompareTo(b1) : a2 != b2 ? a2.CompareTo(b2) : a3 != b3 ? a3.CompareTo(b3) : a4.CompareTo(b4);
    }

    private Jpeg2000Precinct Precinct(Place place)
    {
        var component = tile.Components[place.C];
        return component.Resolutions[place.R].Precinct(place.K, component.Coding.BlockX, component.Coding.BlockY);
    }

    // The layers a precinct has had, without making it.
    private int Layer(Place place) => tile.Components[place.C].Resolutions[place.R].Precincts[place.K]?.Layer ?? 0;

    // One packet: its header, then its blocks' bytes. False when the data ends before or inside it.
    private bool Packet(Place place, int layer)
    {
        bool packed = tile.PackedHeaders is not null;
        while (_position >= _end && _part + 1 < tile.Parts.Count)
        {
            (_position, int length) = tile.Parts[++_part];
            _end = _position + length;
        }

        if (packed ? _headerPosition >= tile.PackedHeaders!.Length : _position >= _end)
        {
            Stopped = "the last packets are missing";
            return false;
        }

        var body = file.AsSpan(0, _end);
        if (_end - _position >= 6 && body[_position] == 0xFF && body[_position + 1] == 0x91)
        {
            _position += 6;                                 // a start-of-packet marker, whether the header promised it or not
        }

        ReadOnlySpan<byte> headers = packed ? tile.PackedHeaders : body;
        var bits = new Jpeg2000HeaderBits(headers, packed ? _headerPosition : _position);
        var precinct = Precinct(place);
        int firstChunk = Chunks.Count, style = tile.Components[place.C].Coding.Style;
        bool whole = true;
        if (bits.Next() != 0)
        {
            foreach (var part in precinct.Parts)
            {
                for (int k = 0; k < part.Blocks.Length && whole; k++)
                {
                    whole = Block(ref bits, part, k, layer, style) && !bits.Overrun;
                }
            }
        }

        bits.Align();
        int at = bits.Position;
        if (!whole || bits.Overrun)
        {
            Undo(precinct, firstChunk);
            Stopped = bits.Overrun ? "a packet's header is cut short" : "a packet's header is damaged";
            return false;
        }

        if (headers.Length - at >= 2 && headers[at] == 0xFF && headers[at + 1] == 0x92)
        {
            at += 2;                                        // the end-of-header marker
        }

        if (packed)
        {
            _headerPosition = at;
        }
        else
        {
            _position = at;
        }

        // The bodies follow in the order the header named them.
        foreach (ref var chunk in CollectionsMarshal.AsSpan(Chunks)[firstChunk..])
        {
            int left = _end - _position;
            chunk.Start = _position;
            if (chunk.Length > left)
            {
                (chunk.Length, chunk.Cut) = (left, true);
                Stopped ??= "a packet is cut short";
            }

            _position += chunk.Length;
        }

        precinct.Layer = layer + 1;
        if (Stopped is not null)
        {
            return false;
        }

        Packets++;
        return true;
    }

    // What a packet's header tells of one block (B.10.3 to B.10.7); false when it cannot be.
    private bool Block(ref Jpeg2000HeaderBits bits, Jpeg2000Part part, int k, int layer, int style)
    {
        ref var block = ref part.Blocks[k];
        int x = k % part.Across, y = k / part.Across;
        if (!(block.Included ? bits.Next() != 0 : part.Inclusion.Less(ref bits, x, y, layer + 1)))
        {
            return true;
        }

        if (!block.Included)
        {
            int zeros = 0;
            while (!part.Zeros.Less(ref bits, x, y, zeros + 1))
            {
                if (++zeros > 64 || bits.Overrun)
                {
                    return false;
                }
            }

            (block.Included, block.ZeroPlanes) = (true, zeros);
        }

        int passes = Passes(ref bits);
        while (bits.Next() != 0)
        {
            if (++block.LengthBits > 31)
            {
                return false;
            }
        }

        while (passes > 0)
        {
            bool continues = block.SegmentPasses < block.SegmentMost;
            if (!continues)
            {
                block.SegmentMost = (style & Jpeg2000BlockDecoder.TerminateAll) != 0 ? 1
                    : (style & Jpeg2000BlockDecoder.Bypass) == 0 ? int.MaxValue
                    : block.SegmentMost == 0 ? 10 : block.SegmentMost is 1 or 10 ? 2 : 1;
                block.SegmentPasses = 0;
            }

            int here = Math.Min(passes, block.SegmentMost - block.SegmentPasses);
            int lengthBits = block.LengthBits + BitOperations.Log2((uint)here);
            if (lengthBits > 31)
            {
                return false;
            }

            int length = bits.Read(lengthBits);
            Chunks.Add(new Jpeg2000Chunk { Length = length, Passes = here, Next = -1, Continues = continues });
            int index = Chunks.Count - 1;
            if (block.LastChunk < 0)
            {
                block.FirstChunk = index;
            }
            else
            {
                CollectionsMarshal.AsSpan(Chunks)[block.LastChunk].Next = index;
            }

            block.LastChunk = index;
            block.SegmentPasses += here;
            passes -= here;
        }

        return true;
    }

    // The chunks of a header that ran out are not there: unlinked from their blocks.
    private void Undo(Jpeg2000Precinct precinct, int firstChunk)
    {
        var chunks = CollectionsMarshal.AsSpan(Chunks);
        foreach (var part in precinct.Parts)
        {
            foreach (ref var block in part.Blocks.AsSpan())
            {
                if (block.LastChunk < firstChunk)
                {
                    continue;
                }

                if (block.FirstChunk >= firstChunk)
                {
                    block.FirstChunk = -1;
                    continue;
                }

                int k = block.FirstChunk;
                while (chunks[k].Next < firstChunk)
                {
                    k = chunks[k].Next;
                }

                chunks[k].Next = -1;
            }
        }
    }

    // The number of coding passes (Table B.4).
    private static int Passes(ref Jpeg2000HeaderBits bits)
    {
        if (bits.Next() == 0)
        {
            return 1;
        }

        if (bits.Next() == 0)
        {
            return 2;
        }

        int few = bits.Read(2);
        if (few < 3)
        {
            return 3 + few;
        }

        int more = bits.Read(5);
        return more < 31 ? 6 + more : 37 + bits.Read(7);
    }

    private readonly record struct Place(int C, int R, int K, long X, long Y);
}
