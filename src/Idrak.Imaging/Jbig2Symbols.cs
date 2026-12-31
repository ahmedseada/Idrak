// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;

namespace Idrak.Imaging;

/// <summary>The custom tables a segment refers to, taken in turn, and the standard ones by the segment's selection.</summary>
internal sealed class Jbig2Tables(IReadOnlyList<Jbig2HuffmanTable> custom)
{
    private int _taken;

    /// <summary>The table a field selects: its value's among <paramref name="standard"/> (table numbers), or the next custom one at the field's highest value.</summary>
    public Jbig2HuffmanTable Take(int selection, int most, params ReadOnlySpan<int> standard)
    {
        if (selection < standard.Length)
        {
            return Jbig2HuffmanTable.Standard(standard[selection]);
        }

        if (selection != most || _taken >= custom.Count)
        {
            throw new InvalidDataException("it selects a Huffman table it does not refer to");
        }

        return custom[_taken++];
    }
}

/// <summary>A symbol dictionary (T.88, 6.5 and 7.4.2): the bitmaps it exports, and its contexts when a later one goes on from them.</summary>
internal sealed class Jbig2SymbolDictionary
{
    private Jbig2SymbolDictionary(Jbig2Bitmap[] symbols, byte[]? generic, byte[]? refinement)
    {
        (Symbols, Generic, Refinement) = (symbols, generic, refinement);
    }

    public Jbig2Bitmap[] Symbols { get; }

    private byte[]? Generic { get; }

    private byte[]? Refinement { get; }

    /// <summary>The dictionary in a segment's data: <paramref name="imported"/> the symbols of the ones it refers to, <paramref name="before"/> the last of those.</summary>
    public static Jbig2SymbolDictionary Read(ReadOnlySpan<byte> data, Jbig2Bitmap[] imported, Jbig2Tables tables, Jbig2SymbolDictionary? before, Jbig2Budget budget)
    {
        var fields = new ByteFields(data);
        int flags = fields.U16(), template = flags >> 10 & 3, refinementTemplate = flags >> 12 & 1;
        bool huffman = (flags & 1) != 0, aggregates = (flags & 2) != 0;
        Jbig2HuffmanTable? heights = null, widths = null, sizes = null, counts = null;
        if (huffman)
        {
            heights = tables.Take(flags >> 2 & 3, 3, 4, 5);
            widths = tables.Take(flags >> 4 & 3, 3, 2, 3);
            sizes = tables.Take(flags >> 6 & 1, 1, 1);
            counts = tables.Take(flags >> 7 & 1, 1, 1);
        }

        var pixels = huffman ? [] : fields.Pixels(template == 0 ? 4 : 1);
        var refinementPixels = aggregates && refinementTemplate == 0 ? fields.Pixels(2) : [];
        uint exported = fields.U32(), added = fields.U32();
        budget.Room(added, "symbols");
        int total = checked(imported.Length + (int)added), symbolBits = BitsFor(total);
        var symbols = new Jbig2Bitmap[total];
        imported.CopyTo(symbols, 0);

        bool goesOn = (flags & 0x100) != 0;
        if (goesOn && (before is null || !huffman && before.Generic?.Length != Jbig2Regions.Contexts(template)
            || aggregates && before.Refinement?.Length != Jbig2Regions.RefinementContexts(refinementTemplate)))
        {
            throw new InvalidDataException("it goes on from the contexts of a dictionary that kept none like its own");
        }

        byte[] generic = huffman ? [] : goesOn ? [.. before!.Generic!] : new byte[Jbig2Regions.Contexts(template)];
        byte[] refinement = !aggregates ? [] : goesOn ? [.. before!.Refinement!] : new byte[Jbig2Regions.RefinementContexts(refinementTemplate)];
        var numbers = new Jbig2Numbers(huffman ? 0 : symbolBits);
        var rest = fields.Rest;
        var mq = huffman ? default : new MqDecoder(rest);
        var bits = new FaxBits(huffman ? rest : default);
        Jbig2TextRegion? aggregate = null;

        long height = 0;
        int made = imported.Length;
        while (made < total)
        {
            height += Number(ref mq, ref bits, heights, Jbig2Numbers.Kind.Dh);
            long width = 0, wide = 0;
            int first = made;
            var classWidths = huffman && !aggregates ? new List<int>() : null;
            while (true)
            {
                int step;
                if (!(huffman ? widths!.Next(ref bits, out step) : numbers.Next(ref mq, Jbig2Numbers.Kind.Dw, out step)))
                {
                    break;
                }

                if (made + (classWidths?.Count ?? 0) >= total)
                {
                    throw new InvalidDataException("it holds more symbols than it says");
                }

                width += step;
                wide += width;
                if (width is < 0 or > int.MaxValue || height is < 0 or > int.MaxValue || !huffman && mq.PastEnd > Jbig2Regions.Slack)
                {
                    throw new InvalidDataException("it is damaged, or cut short");
                }

                if (classWidths is not null)
                {
                    budget.Room(1, "symbols");
                    classWidths.Add((int)width);
                    continue;
                }

                var symbol = new Jbig2Bitmap(budget, width, height, "a symbol");
                if (!aggregates)
                {
                    Whole(Jbig2Regions.Generic(ref mq, generic, symbol, template, pixels, typical: false));
                }
                else
                {
                    int instances = Number(ref mq, ref bits, counts, Jbig2Numbers.Kind.Ai);
                    if (instances == 1)
                    {
                        // One symbol refined: its number and offsets alone, no strips.
                        var (offsetX, offsetY) = (Jbig2HuffmanTable.Standard(15), Jbig2HuffmanTable.Standard(15));
                        int number = huffman ? (int)bits.Read(symbolBits) : numbers.Symbol(ref mq);
                        int dx = Number(ref mq, ref bits, huffman ? offsetX : null, Jbig2Numbers.Kind.Rdx);
                        int dy = Number(ref mq, ref bits, huffman ? offsetY : null, Jbig2Numbers.Kind.Rdy);
                        if (number >= made)
                        {
                            throw new InvalidDataException("a symbol refines one that is not there yet");
                        }

                        if (huffman)
                        {
                            Jbig2HuffmanTable.Standard(1).Next(ref bits, out int size);
                            Jbig2TextRegion.RefineCoded(ref bits, rest, size, refinement, symbol, symbols[number], dx, dy, refinementTemplate, refinementPixels);
                        }
                        else
                        {
                            Whole(Jbig2Regions.Refine(ref mq, refinement, symbol, symbols[number], dx, dy, refinementTemplate, refinementPixels, typical: false));
                        }
                    }
                    else
                    {
                        aggregate ??= Jbig2TextRegion.Aggregate(huffman, symbolBits, refinementTemplate, refinementPixels);
                        aggregate.Draw(ref mq, ref bits, rest, numbers, refinement, symbols.AsSpan(0, made), Math.Max(0, instances), symbol, budget);
                    }
                }

                symbols[made++] = symbol;
            }

            if (classWidths is { Count: > 0 })
            {
                // The height class's symbols side by side in one bitmap, plain or as fax rows, cut apart.
                sizes!.Next(ref bits, out int size);
                bits.Align();
                var row = new Jbig2Bitmap(budget, wide, height, "a row of symbols");
                int at = bits.BytePosition, bytes = size == 0 ? row.Pixels.Length : size;
                if (bytes < 0 || bytes > rest.Length - at)
                {
                    throw new InvalidDataException("it is cut short");
                }

                var coded = rest.Slice(at, bytes);
                if (size == 0)
                {
                    coded.CopyTo(row.Pixels);
                }
                else
                {
                    Whole(FaxDecoder.Group4(coded, row.Pixels, row.Stride, row.Width, row.Height) >= 0);
                }

                bits.Seek(at + bytes);
                long x = 0;
                foreach (int symbolWidth in classWidths)
                {
                    symbols[made++] = row.Part(budget, (int)x, 0, symbolWidth, height);
                    x += symbolWidth;
                }
            }

            if (first == made && (huffman ? bits.Overrun : mq.PastEnd > Jbig2Regions.Slack))
            {
                throw new InvalidDataException("it is cut short");
            }
        }

        // Which symbols it exports: runs of "not" and "yes" in turn.
        var kept = new List<Jbig2Bitmap>((int)Math.Min(exported, (uint)total));
        int empty = 0;
        for (int index = 0, on = 0; index < total; on ^= 1)
        {
            int run = Number(ref mq, ref bits, huffman ? Jbig2HuffmanTable.Standard(1) : null, Jbig2Numbers.Kind.Ex);
            empty = run == 0 ? empty + 1 : 0;
            if (run < 0 || run > total - index || empty > 4)
            {
                throw new InvalidDataException("its list of exported symbols is damaged");
            }

            if (on == 1)
            {
                kept.AddRange(symbols.AsSpan(index, run));
            }

            index += run;
        }

        bool keep = (flags & 0x200) != 0;
        return new Jbig2SymbolDictionary([.. kept], keep && !huffman ? generic : null, keep && aggregates ? refinement : null);

        int Number(ref MqDecoder mq, ref FaxBits bits, Jbig2HuffmanTable? table, Jbig2Numbers.Kind kind)
        {
            bool found = table is not null ? table.Next(ref bits, out int value) : numbers.Next(ref mq, kind, out value);
            return found ? value : throw new InvalidDataException("a number is missing where one is needed");
        }

        static void Whole(bool whole)
        {
            if (!whole)
            {
                throw new InvalidDataException("a symbol's bitmap is damaged, or cut short");
            }
        }
    }

    /// <summary>The bits that number <paramref name="count"/> things.</summary>
    public static int BitsFor(int count) => count <= 1 ? 0 : 32 - BitOperations.LeadingZeroCount((uint)(count - 1));
}

/// <summary>A text region (T.88, 6.4 and 7.4.3): symbols placed strip by strip, each as it is or refined.</summary>
internal sealed class Jbig2TextRegion
{
    private bool _huffman, _refines, _transposed, _black;
    private int _stripBits, _corner, _gap, _refinementTemplate, _symbolBits;
    private Jbig2Operator _how;
    private sbyte[] _refinementPixels = [];
    private Jbig2HuffmanTable? _firsts, _steps, _strips, _widths, _heights, _xs, _ys, _sizes, _symbols;

    private const int BottomLeft = 0, TopLeft = 1, BottomRight = 2, TopRight = 3;

    /// <summary>The region that makes one symbol of several (6.5.8.2, Table 17).</summary>
    public static Jbig2TextRegion Aggregate(bool huffman, int symbolBits, int refinementTemplate, sbyte[] refinementPixels)
    {
        var region = new Jbig2TextRegion
        {
            _huffman = huffman,
            _refines = true,
            _corner = TopLeft,
            _symbolBits = symbolBits,
            _refinementTemplate = refinementTemplate,
            _refinementPixels = refinementPixels,
        };
        if (huffman)
        {
            region._firsts = Jbig2HuffmanTable.Standard(6);
            region._steps = Jbig2HuffmanTable.Standard(8);
            region._strips = Jbig2HuffmanTable.Standard(11);
            region._widths = region._heights = region._xs = region._ys = Jbig2HuffmanTable.Standard(15);
            region._sizes = Jbig2HuffmanTable.Standard(1);
        }

        return region;
    }

    /// <summary>The region in a segment's data (after its place on the page) drawn into <paramref name="target"/>.</summary>
    public static void Read(ReadOnlySpan<byte> data, Jbig2Bitmap[] symbols, Jbig2Tables tables, Jbig2Bitmap target, Jbig2Budget budget)
    {
        var fields = new ByteFields(data);
        int flags = fields.U16();
        var region = new Jbig2TextRegion
        {
            _huffman = (flags & 1) != 0,
            _refines = (flags & 2) != 0,
            _stripBits = flags >> 2 & 3,
            _corner = flags >> 4 & 3,
            _transposed = (flags & 0x40) != 0,
            _how = (Jbig2Operator)(flags >> 7 & 3),
            _black = (flags & 0x200) != 0,
            _gap = (flags >> 10 & 31) << 27 >> 27,
            _refinementTemplate = flags >> 15 & 1,
        };
        if (region._huffman)
        {
            int chosen = fields.U16();
            region._firsts = tables.Take(chosen & 3, 3, 6, 7);
            region._steps = tables.Take(chosen >> 2 & 3, 3, 8, 9, 10);
            region._strips = tables.Take(chosen >> 4 & 3, 3, 11, 12, 13);
            region._widths = tables.Take(chosen >> 6 & 3, 3, 14, 15);
            region._heights = tables.Take(chosen >> 8 & 3, 3, 14, 15);
            region._xs = tables.Take(chosen >> 10 & 3, 3, 14, 15);
            region._ys = tables.Take(chosen >> 12 & 3, 3, 14, 15);
            region._sizes = tables.Take(chosen >> 14 & 1, 1, 1);
        }

        if (region._refines && region._refinementTemplate == 0)
        {
            region._refinementPixels = fields.Pixels(2);
        }

        uint instances = fields.U32();
        var rest = fields.Rest;
        byte[] refinement = region._refines ? new byte[Jbig2Regions.RefinementContexts(region._refinementTemplate)] : [];
        var bits = new FaxBits(region._huffman ? rest : default);
        if (region._huffman)
        {
            region._symbols = SymbolCodes(ref bits, symbols.Length);
        }

        var numbers = new Jbig2Numbers(region._huffman ? 0 : Jbig2SymbolDictionary.BitsFor(symbols.Length));
        var mq = region._huffman ? default : new MqDecoder(rest);
        region.Draw(ref mq, ref bits, rest, numbers, refinement, symbols, instances, target, budget);
    }

    /// <summary>Every instance placed in <paramref name="target"/>.</summary>
    public void Draw(ref MqDecoder mq, ref FaxBits bits, ReadOnlySpan<byte> data, Jbig2Numbers numbers, byte[] refinement, ReadOnlySpan<Jbig2Bitmap> symbols, long instances,
        Jbig2Bitmap target, Jbig2Budget budget)
    {
        if (_black)
        {
            target.Fill();
        }

        long strip = -((long)Number(ref mq, ref bits, _strips, Jbig2Numbers.Kind.Dt) << _stripBits), first = 0;
        for (long placed = 0; placed < instances;)
        {
            strip += (long)Number(ref mq, ref bits, _strips, Jbig2Numbers.Kind.Dt) << _stripBits;
            first += Number(ref mq, ref bits, _firsts, Jbig2Numbers.Kind.Fs);
            for (long s = first; ; placed++)
            {
                if (!_huffman && mq.PastEnd > Jbig2Regions.Slack)
                {
                    throw new InvalidDataException("its text is cut short");
                }

                if (placed == instances)
                {
                    break;
                }

                int within = _stripBits == 0 ? 0 : _huffman ? (int)bits.Read(_stripBits) : Number(ref mq, ref bits, null, Jbig2Numbers.Kind.It);
                long t = strip + within;
                int number;
                if (_symbols is not null)
                {
                    _symbols.Next(ref bits, out number);
                }
                else
                {
                    number = _huffman ? (int)bits.Read(_symbolBits) : numbers.Symbol(ref mq);
                }

                if ((uint)number >= (uint)symbols.Length)
                {
                    throw new InvalidDataException($"its text uses symbol {number} of {symbols.Length}");
                }

                var symbol = symbols[number];
                if (_refines && (_huffman ? (int)bits.Read(1) : Number(ref mq, ref bits, null, Jbig2Numbers.Kind.Ri)) != 0)
                {
                    symbol = Refined(ref mq, ref bits, data, symbol, refinement, budget);
                }

                int w = symbol.Width, h = symbol.Height;
                s += !_transposed && _corner is TopRight or BottomRight ? w - 1L : _transposed && _corner is BottomLeft or BottomRight ? h - 1L : 0;
                long x = _transposed ? t : s, y = _transposed ? s : t;
                x -= _corner is TopRight or BottomRight ? w - 1L : 0;
                y -= _corner is BottomLeft or BottomRight ? h - 1L : 0;
                budget.Work((long)symbol.Stride * h);
                target.Draw(symbol, x, y, _how);
                s += !_transposed && _corner is TopLeft or BottomLeft ? w - 1L : _transposed && _corner is TopLeft or TopRight ? h - 1L : 0;

                // The next one's place in the strip, or the strip's end.
                if (!(_huffman ? _steps!.Next(ref bits, out int step) : numbers.Next(ref mq, Jbig2Numbers.Kind.Ds, out step)))
                {
                    placed++;
                    break;
                }

                s += (long)step + _gap;
            }
        }

        int Number(ref MqDecoder mq, ref FaxBits bits, Jbig2HuffmanTable? table, Jbig2Numbers.Kind kind)
        {
            bool found = table is not null ? table.Next(ref bits, out int value) : numbers.Next(ref mq, kind, out value);
            return found ? value : throw new InvalidDataException("a number is missing where its text needs one");
        }

        Jbig2Bitmap Refined(ref MqDecoder mq, ref FaxBits bits, ReadOnlySpan<byte> data, Jbig2Bitmap symbol, byte[] refinement, Jbig2Budget budget)
        {
            int wider = Number(ref mq, ref bits, _widths, Jbig2Numbers.Kind.Rdw), taller = Number(ref mq, ref bits, _heights, Jbig2Numbers.Kind.Rdh);
            int right = Number(ref mq, ref bits, _xs, Jbig2Numbers.Kind.Rdx), down = Number(ref mq, ref bits, _ys, Jbig2Numbers.Kind.Rdy);
            var refined = new Jbig2Bitmap(budget, (long)symbol.Width + wider, (long)symbol.Height + taller, "a refined symbol");
            int dx = (wider >> 1) + right, dy = (taller >> 1) + down;
            if (_huffman)
            {
                _sizes!.Next(ref bits, out int size);
                RefineCoded(ref bits, data, size, refinement, refined, symbol, dx, dy, _refinementTemplate, _refinementPixels);
            }
            else if (!Jbig2Regions.Refine(ref mq, refinement, refined, symbol, dx, dy, _refinementTemplate, _refinementPixels, typical: false))
            {
                throw new InvalidDataException("a refined symbol is cut short");
            }

            return refined;
        }
    }

    /// <summary>A refinement whose arithmetic data stands among Huffman codes: <paramref name="size"/> bytes from the next whole one.</summary>
    public static void RefineCoded(ref FaxBits bits, ReadOnlySpan<byte> data, int size, byte[] contexts, Jbig2Bitmap target, Jbig2Bitmap reference, int dx, int dy, int template, sbyte[] pixels)
    {
        bits.Align();
        int at = bits.BytePosition;
        if (size < 0 || size > data.Length - at)
        {
            throw new InvalidDataException("a refined symbol is cut short");
        }

        var mq = new MqDecoder(data.Slice(at, size));
        if (!Jbig2Regions.Refine(ref mq, contexts, target, reference, dx, dy, template, pixels, typical: false))
        {
            throw new InvalidDataException("a refined symbol is cut short");
        }

        bits.Seek(at + size);
    }

    // The symbols' codes (7.4.3.1.7): their lengths, run-length coded by 35 codes whose own lengths come first.
    private static Jbig2HuffmanTable SymbolCodes(ref FaxBits bits, int count)
    {
        Span<byte> runLengths = stackalloc byte[35];
        for (int k = 0; k < runLengths.Length; k++)
        {
            runLengths[k] = (byte)bits.Read(4);
        }

        var runs = Jbig2HuffmanTable.Of(runLengths);
        byte[] lengths = ArrayPool<byte>.Shared.Rent(Math.Max(1, count));
        try
        {
            for (int k = 0; k < count;)
            {
                runs.Next(ref bits, out int code);
                (int repeat, byte length) = code switch
                {
                    < 32 => (1, (byte)code),
                    32 when k > 0 => ((int)bits.Read(2) + 3, lengths[k - 1]),
                    33 => ((int)bits.Read(3) + 3, (byte)0),
                    34 => ((int)bits.Read(7) + 11, (byte)0),
                    _ => (0, (byte)0),
                };
                if (repeat == 0 || repeat > count - k)
                {
                    throw new InvalidDataException("its symbols' codes are damaged");
                }

                lengths.AsSpan(k, repeat).Fill(length);
                k += repeat;
            }

            bits.Align();
            return Jbig2HuffmanTable.Of(lengths.AsSpan(0, count));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(lengths);
        }
    }
}

/// <summary>Pattern dictionaries and the halftone regions drawn with them (T.88, 6.6, 6.7, Annex C).</summary>
internal static class Jbig2Halftone
{
    /// <summary>The patterns in a segment's data.</summary>
    public static Jbig2Bitmap[] ReadPatterns(ReadOnlySpan<byte> data, Jbig2Budget budget)
    {
        var fields = new ByteFields(data);
        int flags = fields.U8(), template = flags >> 1 & 3, width = fields.U8(), height = fields.U8();
        uint last = fields.U32();
        budget.Room(last + 1L, "patterns");
        if (width == 0 || height == 0)
        {
            throw new InvalidDataException("its patterns have no size");
        }

        var row = new Jbig2Bitmap(budget, (last + 1L) * width, height, "a row of patterns");
        bool whole;
        if ((flags & 1) != 0)
        {
            whole = FaxDecoder.Group4(fields.Rest, row.Pixels, row.Stride, row.Width, row.Height) >= 0;
        }
        else
        {
            var pixels = Jbig2Regions.UsualPixels(template).ToArray();
            (pixels[0], pixels[1]) = (unchecked((sbyte)-width), 0);
            if (width > 128)
            {
                throw new NotSupportedException($"patterns {width} pixels wide, which their adaptive pixel cannot reach");
            }

            var mq = new MqDecoder(fields.Rest);
            whole = Jbig2Regions.Generic(ref mq, new byte[Jbig2Regions.Contexts(template)], row, template, pixels, typical: false);
        }

        if (!whole)
        {
            throw new InvalidDataException("its patterns are damaged, or cut short");
        }

        var patterns = new Jbig2Bitmap[last + 1];
        for (int k = 0; k < patterns.Length; k++)
        {
            patterns[k] = row.Part(budget, k * width, 0, width, height);
        }

        return patterns;
    }

    /// <summary>The halftone in a segment's data (after its place on the page) drawn into <paramref name="target"/>.</summary>
    public static void Read(ReadOnlySpan<byte> data, Jbig2Bitmap[] patterns, Jbig2Bitmap target, Jbig2Budget budget)
    {
        if (patterns.Length == 0)
        {
            throw new InvalidDataException("it refers to no patterns");
        }

        var fields = new ByteFields(data);
        int flags = fields.U8(), template = flags >> 1 & 3;
        uint across = fields.U32(), down = fields.U32();
        long left = fields.I32(), top = fields.I32();
        int stepX = fields.U16(), stepY = fields.U16();
        var how = (Jbig2Operator)Math.Min(4, flags >> 4 & 7);
        if ((flags & 0x80) != 0)
        {
            target.Fill();
        }

        int width = patterns[0].Width, height = patterns[0].Height, planes = Jbig2SymbolDictionary.BitsFor(patterns.Length);
        Jbig2Bitmap? skip = null;
        if ((flags & 8) != 0)
        {
            // Cells whose pattern lies outside the region are not coded.
            skip = new Jbig2Bitmap(budget, across, down, "a halftone's grid");
            for (int m = 0; m < skip.Height; m++)
            {
                var row = skip.Row(m);
                for (int n = 0; n < skip.Width; n++)
                {
                    var (x, y) = Place(m, n);
                    if (x + width <= 0 || x >= target.Width || y + height <= 0 || y >= target.Height)
                    {
                        row[n >> 3] |= (byte)(0x80 >> (n & 7));
                    }
                }
            }
        }

        // The grey values' bits, the highest plane first, each coded as its difference from the one above it.
        var grey = new Jbig2Bitmap[planes];
        var rest = fields.Rest;
        bool fax = (flags & 1) != 0;
        byte[] contexts = fax ? [] : new byte[Jbig2Regions.Contexts(template)];
        var mq = fax ? default : new MqDecoder(rest);
        for (int p = planes - 1; p >= 0; p--)
        {
            grey[p] = new Jbig2Bitmap(budget, across, down, "a halftone's grid");
            bool whole;
            if (fax)
            {
                int read = FaxDecoder.Group4(rest, grey[p].Pixels, grey[p].Stride, grey[p].Width, grey[p].Height);
                whole = read >= 0;
                rest = whole ? rest[read..] : rest;
            }
            else
            {
                whole = Jbig2Regions.Generic(ref mq, contexts, grey[p], template, Jbig2Regions.UsualPixels(template), typical: false, skip);
            }

            if (!whole)
            {
                throw new InvalidDataException("its halftone is damaged, or cut short");
            }

            if (p < planes - 1)
            {
                grey[p].Draw(grey[p + 1], 0, 0, Jbig2Operator.Xor);
            }
        }

        if (planes == 0)
        {
            budget.Room((long)across * down / 64, "halftone cells");
        }

        for (int m = 0; m < down; m++)
        {
            for (int n = 0; n < across; n++)
            {
                uint value = 0;
                for (int p = planes - 1; p >= 0; p--)
                {
                    value = value << 1 | grey[p][n, m];
                }

                var (x, y) = Place(m, n);
                budget.Work(0);
                target.Draw(patterns[Math.Min(value, (uint)patterns.Length - 1)], x, y, how);
            }
        }

        (long X, long Y) Place(long m, long n) => (left + m * stepY + n * stepX >> 8, top + m * stepX - n * stepY >> 8);
    }
}
