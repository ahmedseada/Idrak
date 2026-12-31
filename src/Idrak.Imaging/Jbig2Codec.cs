// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;

namespace Idrak.Imaging;

/// <summary>
/// JBIG2 (ITU-T T.88, ISO/IEC 14492): bitmaps of generic, refinement, text and halftone regions, arithmetic, Huffman or
/// fax coded, with the symbol and pattern dictionaries, custom tables and combinations between them, on pages of a known
/// height or in stripes. As segments a document holds (its shared ones, a PDF's /JBIG2Globals, in
/// <see cref="ImageCodecOptions.Shared"/>) and as standalone files, sequential or random-access (their first page).
/// <para>
/// A damaged segment is left out and told in <see cref="ImageSamples.Damage"/>, what was read of a region before the
/// damage is drawn, and the segments after it are read on. Not read, and named when met: the colour extensions and the
/// template of twelve adaptive pixels that later editions add.
/// </para>
/// </summary>
internal sealed class Jbig2Codec : IImageCodec
{
    private const long MostWithoutLimit = 1L << 30;       // what a standalone file's bitmaps may take together

    private static ReadOnlySpan<byte> Signature => [0x97, (byte)'J', (byte)'B', (byte)'2', 0x0D, 0x0A, 0x1A, 0x0A];

    public string Name => "jbig2";

    public IReadOnlyCollection<string> Extensions { get; } = [".jb2", ".jbig2"];

    /// <summary>The first page's size: its height as the page says it, or the furthest its stripes reach when it leaves that to them; 0 when it lies beyond these bytes.</summary>
    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (!header.StartsWith(Signature))
        {
            return null;
        }

        var (width, height) = Jbig2Decoder.PageSize(header);
        return new ImageInfo(width, height, 1, Name);
    }

    public ImageData Decode(ReadOnlySpan<byte> file)
    {
        if (!file.StartsWith(Signature))
        {
            throw new InvalidDataException("not a JBIG2 file: its signature is missing.");
        }

        return SampleImages.ToImage(DecodeSamples(file, ImageCodecOptions.None));
    }

    public ImageSamples DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var budget = new Jbig2Budget(options.MaxBytes > 0 ? options.MaxBytes : MostWithoutLimit);
        var decoder = new Jbig2Decoder(budget, options.Width, options.Height);
        if (data.StartsWith(Signature))
        {
            decoder.ReadFile(data);
        }
        else
        {
            decoder.ReadSegments(options.Shared.Span);
            decoder.ReadSegments(data);
        }

        var page = decoder.Page();
        SampleImages.Invert(page.Pixels);                  // black is 0 in samples
        return new ImageSamples(page.Width, page.Height, 1, [page.Data]) { Colour = ImageSamples.Grey, Damage = decoder.Damage };
    }
}

/// <summary>The segments of one JBIG2 page read in order, its regions drawn on it.</summary>
internal sealed class Jbig2Decoder(Jbig2Budget budget, int width, int height)
{
    private const uint Unknown = 0xFFFFFFFF;

    // What segments leave for later ones: symbol dictionaries, patterns, tables, and regions not drawn at once.
    private readonly Dictionary<uint, object> _made = [];
    private Jbig2Bitmap? _page;
    private uint _pageNumber;
    private int _rows;                       // the rows a page of unknown height has so far
    private bool _open, _black, _ended, _drawn;
    private bool _counted;                   // the segment being read ends in its row count
    private int _damaged;
    private Exception? _first;

    /// <summary>What was damaged and left out, for a person; null for nothing.</summary>
    public string? Damage => _first is null ? null
        : _damaged == 1 ? _first.Message : string.Create(CultureInfo.InvariantCulture, $"{_first.Message}; and {_damaged - 1} more of its parts");

    /// <summary>The size of a standalone file's first page, as far as <paramref name="file"/> (its start) tells; (0, 0) when it does not.</summary>
    public static (int Width, int Height) PageSize(ReadOnlySpan<byte> file)
    {
        long rows = 0;
        var (at, sequential) = AfterFileHeader(file);
        var waiting = new List<Header>();
        int width = 0, height = 0;
        while (Header.TryRead(file, ref at, out var segment))
        {
            if (!sequential)
            {
                waiting.Add(segment);
                if (segment.Type != 51)
                {
                    continue;
                }
            }

            long data = at;
            foreach (var next in sequential ? [segment] : waiting)
            {
                if (next.Type == 48 && data + 8 <= file.Length)
                {
                    if (width != 0)
                    {
                        return (width, height);
                    }

                    uint w = BinaryPrimitives.ReadUInt32BigEndian(file[(int)data..]), h = BinaryPrimitives.ReadUInt32BigEndian(file[((int)data + 4)..]);
                    width = (int)Math.Min(w, int.MaxValue);
                    height = h == Unknown ? 0 : (int)Math.Min(h, int.MaxValue);
                    if (h != Unknown)
                    {
                        return (width, height);
                    }
                }
                else if (next.Type == 50 && width != 0 && data + 4 <= file.Length)
                {
                    rows = Math.Max(rows, BinaryPrimitives.ReadUInt32BigEndian(file[(int)data..]) + 1L);
                    height = (int)Math.Min(rows, int.MaxValue);
                }

                if (next.Length == Unknown)
                {
                    return (width, height);
                }

                data += next.Length;
            }

            if (!sequential || data > file.Length)
            {
                break;
            }

            at = (int)data;
        }

        return (width, height);
    }

    /// <summary>A standalone file's segments.</summary>
    public void ReadFile(ReadOnlySpan<byte> file)
    {
        var (at, sequential) = AfterFileHeader(file);
        if (sequential)
        {
            ReadSegments(file[Math.Min(at, file.Length)..]);
            return;
        }

        // Random access: every header first, then every segment's data in the same order.
        var headers = new List<Header>();
        while (Header.TryRead(file, ref at, out var segment))
        {
            headers.Add(segment);
            if (segment.Type == 51)
            {
                break;
            }
        }

        var data = file[Math.Min(at, file.Length)..];
        foreach (var segment in headers)
        {
            Read(segment, ref data);
        }
    }

    /// <summary>Segments one after another, each its header and its data (a document's, or a sequential file's).</summary>
    public void ReadSegments(ReadOnlySpan<byte> data)
    {
        int at = 0;
        while (!_ended && Header.TryRead(data, ref at, out var segment))
        {
            var rest = data[at..];
            Read(segment, ref rest);
            at = data.Length - rest.Length;
        }
    }

    /// <summary>The finished page, at the container's size when it gave one.</summary>
    public Jbig2Bitmap Page()
    {
        if (_first is not null && !_drawn)
        {
            throw _first is NotSupportedException ? new NotSupportedException(_first.Message) : new InvalidDataException(_first.Message);
        }

        if (_page is null)
        {
            throw new InvalidDataException("JBIG2 data that holds no page.");
        }

        int w = width > 0 ? width : _page.Width, h = height > 0 ? height : _open ? _rows : _page.Height;
        if (w == 0 || h == 0)
        {
            throw new InvalidDataException($"a JBIG2 page of {w} x {h} pixels.");
        }

        return w == _page.Width ? h == _page.Height ? _page : _page.Resized(budget, h, _open && _black) : _page.Part(budget, 0, 0, w, h);
    }

    private static (int At, bool Sequential) AfterFileHeader(ReadOnlySpan<byte> file)
    {
        int flags = file.Length > 8 ? file[8] : 1;
        return ((flags & 2) != 0 ? 9 : 13, (flags & 1) != 0);
    }

    // One segment, its data at the start of `data`, which is moved past it. What is damaged in it is noted and left out.
    private void Read(Header segment, ref ReadOnlySpan<byte> data)
    {
        ReadOnlySpan<byte> own;
        bool cut;
        _counted = false;
        if (segment.Length == Unknown)
        {
            own = data[..UnknownLength(data, out cut)];
            _counted = !cut;
        }
        else
        {
            cut = segment.Length > data.Length;
            own = data[..(int)Math.Min(segment.Length, data.Length)];
        }

        data = data[own.Length..];
        if (_ended || segment.Page != 0 && _pageNumber != 0 && segment.Page != _pageNumber && segment.Type != 48)
        {
            return;
        }

        try
        {
            Read(segment, own);
            if (cut && Kind(segment.Type) is not null)
            {
                throw new InvalidDataException("it is cut short");
            }
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or OverflowException)
        {
            string message = string.Create(CultureInfo.InvariantCulture, $"JBIG2 segment {segment.Number} ({Kind(segment.Type) ?? "type " + segment.Type.ToString(CultureInfo.InvariantCulture)}): {e.Message}");
            _first ??= e is NotSupportedException ? new NotSupportedException(message) : new InvalidDataException(message);
            _damaged++;
        }
    }

    private void Read(Header segment, ReadOnlySpan<byte> data)
    {
        switch (segment.Type)
        {
            case 0:
                var dictionaries = Referred<Jbig2SymbolDictionary>(segment);
                _made[segment.Number] = Jbig2SymbolDictionary.Read(data, [.. dictionaries.SelectMany(d => d.Symbols)], new Jbig2Tables(Referred<Jbig2HuffmanTable>(segment)),
                    dictionaries.Count == 0 ? null : dictionaries[^1], budget);
                break;
            case 16:
                _made[segment.Number] = Jbig2Halftone.ReadPatterns(data, budget);
                break;
            case 53:
                _made[segment.Number] = Jbig2HuffmanTable.Read(data);
                break;
            case 48:
                StartPage(segment, data);
                break;
            case 49 or 51:
                _ended = _page is not null;
                break;
            case 50:
                _rows = (int)Math.Max(_rows, Math.Min(int.MaxValue, new ByteFields(data).U32() + 1L));
                break;
            case 4 or 6 or 7 or 20 or 22 or 23 or 36 or 38 or 39 or 40 or 42 or 43:
                Region(segment, data);
                break;
            case 54:
                throw new NotSupportedException("a colour palette is not read");
            default:
                break;                          // profiles, extensions, end marks: nothing of the picture
        }
    }

    private void StartPage(Header segment, ReadOnlySpan<byte> data)
    {
        if (_page is not null)
        {
            _ended |= segment.Page != _pageNumber;               // the next page of a file: the first is whole
            return;
        }

        var fields = new ByteFields(data);
        uint w = fields.U32(), h = fields.U32();
        fields.Bytes(8);
        int flags = fields.U8(), stripes = fields.U16();
        _pageNumber = segment.Page;
        _black = (flags & 4) != 0;
        _open = h == Unknown;
        _page = new Jbig2Bitmap(budget, w, _open ? Math.Max(height, Math.Max(1, stripes & 0x7FFF)) : h, "a page");
        if (_black)
        {
            _page.Fill();
        }
    }

    private void Region(Header segment, ReadOnlySpan<byte> data)
    {
        var fields = new ByteFields(data);
        uint w = fields.U32(), h = fields.U32(), x = fields.U32(), y = fields.U32();
        int how = fields.U8();
        if (_counted)
        {
            h = Math.Min(h, BinaryPrimitives.ReadUInt32BigEndian(data[^4..]));       // the rows that came, told at the end
        }

        if ((how & 8) != 0)
        {
            throw new NotSupportedException("a region in colour is not read");
        }

        var region = new Jbig2Bitmap(budget, w, h, "a region");
        budget.Work(region.Stride * (long)region.Height);
        bool later = segment.Type is 4 or 20 or 36 or 40, whole = false;
        try
        {
            var rest = _counted ? fields.Rest[..^4] : fields.Rest;
            switch (segment.Type)
            {
                case 4 or 6 or 7:
                    Jbig2TextRegion.Read(rest, [.. Referred<Jbig2SymbolDictionary>(segment).SelectMany(d => d.Symbols)], new Jbig2Tables(Referred<Jbig2HuffmanTable>(segment)), region, budget);
                    break;
                case 20 or 22 or 23:
                    var patterns = Referred<Jbig2Bitmap[]>(segment);
                    Jbig2Halftone.Read(rest, patterns.Count == 0 ? [] : patterns[0], region, budget);
                    break;
                case 36 or 38 or 39:
                    Generic(rest, region);
                    break;
                default:
                    var bitmaps = Referred<Jbig2Bitmap>(segment);
                    Refinement(rest, region, bitmaps.Count > 0 ? bitmaps[^1] : (_page ?? throw new InvalidDataException("it refines a page that is not there"))
                        .Part(budget, (int)Math.Min(x, int.MaxValue), (int)Math.Min(y, int.MaxValue), w, h));
                    break;
            }

            whole = true;
        }
        finally
        {
            // Drawn as far as it came when it is damaged too.
            if (later)
            {
                _made[segment.Number] = region;
            }
            else
            {
                Place(segment, region, x, y, (Jbig2Operator)Math.Min(4, how & 7));
                _drawn |= whole || region.Pixels.IndexOfAnyExcept((byte)0) >= 0;
            }
        }
    }

    private void Place(Header segment, Jbig2Bitmap region, uint x, uint y, Jbig2Operator how)
    {
        if (_page is null)
        {
            // No page was described: one of the container's size, or as large as the region needs.
            _pageNumber = segment.Page;
            _page = new Jbig2Bitmap(budget, width > 0 ? width : x + (long)region.Width, height > 0 ? height : y + (long)region.Height, "a page");
        }

        long bottom = y + (long)region.Height;
        if (_open && bottom > _page.Height)
        {
            // At least twice as tall, so a page of many stripes is not copied for each.
            _page = _page.Resized(budget, Math.Max(bottom, Math.Min(2L * _page.Height, bottom + (1 << 16))), _black);
        }

        _rows = (int)Math.Max(_rows, Math.Min(bottom, int.MaxValue));
        _page.Draw(region, x, y, how);
    }

    private static void Generic(ReadOnlySpan<byte> data, Jbig2Bitmap region)
    {
        var fields = new ByteFields(data);
        int flags = fields.U8(), template = flags >> 1 & 3;
        bool whole;
        if ((flags & 1) != 0)
        {
            whole = FaxDecoder.Group4(fields.Rest, region.Pixels, region.Stride, region.Width, region.Height) >= 0;
        }
        else
        {
            if (template == 0 && (flags & 0x10) != 0)
            {
                throw new NotSupportedException("the template of twelve adaptive pixels is not read");
            }

            var pixels = fields.Pixels(template == 0 ? 4 : 1);
            var mq = new MqDecoder(fields.Rest);
            whole = Jbig2Regions.Generic(ref mq, new byte[Jbig2Regions.Contexts(template)], region, template, pixels, (flags & 8) != 0);
        }

        if (!whole)
        {
            throw new InvalidDataException("its rows are damaged, or cut short");
        }
    }

    private static void Refinement(ReadOnlySpan<byte> data, Jbig2Bitmap region, Jbig2Bitmap reference)
    {
        var fields = new ByteFields(data);
        int flags = fields.U8(), template = flags & 1;
        var pixels = template == 0 ? fields.Pixels(2) : [];
        var mq = new MqDecoder(fields.Rest);
        if (!Jbig2Regions.Refine(ref mq, new byte[Jbig2Regions.RefinementContexts(template)], region, reference, 0, 0, template, pixels, (flags & 2) != 0))
        {
            throw new InvalidDataException("its rows are cut short");
        }
    }

    // What the segments it refers to left, of one kind, in the order it names them.
    private List<T> Referred<T>(Header segment)
        where T : class
    {
        var found = new List<T>();
        foreach (uint number in segment.Refers)
        {
            if (!_made.TryGetValue(number, out var made))
            {
                throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"it refers to segment {number}, which is missing"));
            }

            if (made is T one)
            {
                found.Add(one);
            }
        }

        return found;
    }

    // The bytes of a generic region that does not say how long it is: to its data's end mark and the row count after it.
    private static int UnknownLength(ReadOnlySpan<byte> data, out bool cut)
    {
        if (data.Length > 18)
        {
            ReadOnlySpan<byte> mark = (data[17] & 1) != 0 ? [0, 0] : [0xFF, 0xAC];
            int at = data[18..].IndexOf(mark);
            if (at >= 0 && 18 + at + 6 <= data.Length)
            {
                cut = false;
                return 18 + at + 6;
            }
        }

        cut = true;
        return data.Length;
    }

    // What a segment holds, by its type; null for one with nothing of the picture.
    private static string? Kind(int type) => type switch
    {
        0 => "symbol dictionary",
        4 or 6 or 7 => "text region",
        16 => "pattern dictionary",
        20 or 22 or 23 => "halftone region",
        36 or 38 or 39 => "generic region",
        40 or 42 or 43 => "refinement region",
        48 => "page",
        50 => "stripe",
        53 => "Huffman table",
        54 => "colour palette",
        _ => null,
    };

    /// <summary>A segment's header (7.2).</summary>
    private readonly record struct Header(uint Number, int Type, uint Page, uint Length, uint[] Refers)
    {
        /// <summary>The header at <paramref name="at"/>, which is moved past it; false when no whole one is there.</summary>
        public static bool TryRead(ReadOnlySpan<byte> data, ref int at, out Header header)
        {
            header = default;
            if (data.Length - (long)at < 11)
            {
                return false;
            }

            var rest = data[at..];
            uint number = BinaryPrimitives.ReadUInt32BigEndian(rest);
            int flags = rest[4], position = 6;
            long count = rest[5] >> 5;
            if (count == 7)
            {
                count = BinaryPrimitives.ReadUInt32BigEndian(rest[5..]) & 0x1FFFFFFF;
                position = (int)Math.Min(rest.Length, 9 + (count + 8) / 8);
            }

            int size = number <= 256 ? 1 : number <= 65536 ? 2 : 4, page = (flags & 0x40) != 0 ? 4 : 1;
            if (position + count * size + page + 4 > rest.Length)
            {
                return false;
            }

            var refers = new uint[count];
            for (int k = 0; k < refers.Length; k++, position += size)
            {
                refers[k] = size == 1 ? rest[position] : size == 2 ? BinaryPrimitives.ReadUInt16BigEndian(rest[position..]) : BinaryPrimitives.ReadUInt32BigEndian(rest[position..]);
            }

            uint association = page == 4 ? BinaryPrimitives.ReadUInt32BigEndian(rest[position..]) : rest[position];
            uint length = BinaryPrimitives.ReadUInt32BigEndian(rest[(position + page)..]);
            at += position + page + 4;
            header = new Header(number, flags & 0x3F, association, length, refers);
            return true;
        }
    }
}
