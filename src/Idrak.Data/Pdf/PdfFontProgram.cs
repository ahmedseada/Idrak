// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;

namespace Idrak.Data.Pdf;

/// <summary>
/// A font program a PDF embeds (Type 1, TrueType, a bare CFF or OpenType), read by the reader its font descriptor's key
/// names (Idrak.Imaging's, reached directly): its face, for drawing (<see cref="DocumentTextRun.Face"/>), and its own <c>cmap</c>
/// read here both ways: each glyph's lowest code point in the best Unicode subtable (what the glyph says when the file
/// gives no other way: the third way to text), and the symbol (3,0) and Macintosh (1,0) subtables a simple TrueType
/// font's codes reach glyphs through. Read once per document, when first needed; immutable after.
/// </summary>
internal sealed class PdfFontProgram
{
    private readonly int[] _codePoints;
    private readonly int[]? _symbol;                                 // a byte code's glyph by the (3,0) subtable (9.6.5.4's order), 0 for none
    private readonly int[]? _macintosh;                              // a byte code's glyph by the (1,0) subtable, 0 for none
    private readonly Lazy<Dictionary<string, int>> _names;
    private string?[]? _glyphNames;   // each glyph's name (the first the names give it), made when first asked

    private PdfFontProgram(IFontFace face, int[] codePoints, int[]? symbol, int[]? macintosh, Dictionary<string, int>? names = null)
    {
        (Face, _codePoints, _symbol, _macintosh) = (face, codePoints, symbol, macintosh);
        _names = names is not null ? new Lazy<Dictionary<string, int>>(() => names) : new Lazy<Dictionary<string, int>>(() => PostNames(face.Table("post").Span, face.GlyphCount));
    }

    /// <summary>A face made here (a Type 3 font's), its glyphs found by <paramref name="names"/>.</summary>
    public static PdfFontProgram Of(IFontFace face, Dictionary<string, int> names) =>
        new(face, new int[Math.Max(0, face.GlyphCount)].Select(_ => -1).ToArray(), null, null, names) { Bytes = 4096 + 64L * names.Count };

    /// <summary>The glyph its own name (the font's "post" names: a PostScript font's, a TrueType font's of its own) gives, or -1.</summary>
    public int GlyphByName(string name) => _names.Value.TryGetValue(name, out int glyph) ? glyph : -1;

    /// <summary>The glyph a name given as its bytes (Latin-1, as a font dictionary's names are read) gives, or -1; nothing is allocated.</summary>
    public int GlyphByName(ReadOnlySpan<byte> name)
    {
        if (name.Length > 255)
        {
            return -1;                                                         // no post name is longer
        }

        Span<char> chars = stackalloc char[name.Length];
        for (int i = 0; i < name.Length; i++)
        {
            chars[i] = (char)name[i];
        }

        return _names.Value.GetAlternateLookup<ReadOnlySpan<char>>().TryGetValue(chars, out int glyph) ? glyph : -1;
    }

    /// <summary>
    /// The glyph name the program's own Macintosh (1,0) subtable gives <paramref name="code"/> (a bare CFF's built-in
    /// encoding: its code's glyph, named by the program's names), or null when it encodes none.
    /// </summary>
    public string? EncodedName(int code)
    {
        if (_macintosh is not { } mac || (uint)code >= (uint)mac.Length || mac[code] is not (> 0 and var glyph))
        {
            return null;
        }

        var names = Volatile.Read(ref _glyphNames);
        if (names is null)
        {
            names = new string?[Math.Max(Face.GlyphCount, 0)];
            foreach (var (name, g) in _names.Value)
            {
                if ((uint)g < (uint)names.Length)
                {
                    names[g] ??= name;
                }
            }

            Volatile.Write(ref _glyphNames, names);
        }

        return (uint)glyph < (uint)names.Length ? names[glyph] : null;
    }

    /// <summary>A CID-keyed program's glyph for <paramref name="cid"/> (its glyphs named "cid" and five digits), or -1.</summary>
    public int CidGlyph(int cid) => cid >= 0 && _names.Value.Count > 0 ? GlyphByName(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"cid{cid:D5}")) : -1;

    // A "post" table's glyph names, each name's first glyph: version 1 names glyphs in the 258 standard Macintosh names'
    // order; version 2 by an index, below 258 one of those names, else one of its own strings.
    private static Dictionary<string, int> PostNames(ReadOnlySpan<byte> post, int glyphCount)
    {
        var names = new Dictionary<string, int>(StringComparer.Ordinal);
        if (post.Length >= 32 && BinaryPrimitives.ReadUInt32BigEndian(post) == 0x00010000)
        {
            for (int g = 0; g < Math.Min(glyphCount, PdfFontTables.MacGlyphCount); g++)
            {
                names.TryAdd(System.Text.Encoding.Latin1.GetString(PdfFontTables.MacGlyphName(g)), g);
            }

            return names;
        }

        if (post.Length < 34 || BinaryPrimitives.ReadUInt32BigEndian(post) != 0x00020000)
        {
            return names;
        }

        int count = Math.Min(BinaryPrimitives.ReadUInt16BigEndian(post[32..]), glyphCount);
        int strings = 34 + 2 * count;
        if (strings > post.Length)
        {
            return names;
        }

        // The strings in order, then each glyph's index into them.
        var list = new List<string>();
        for (int at = strings; at < post.Length;)
        {
            int length = post[at];
            if (at + 1 + length > post.Length)
            {
                break;
            }

            list.Add(System.Text.Encoding.Latin1.GetString(post.Slice(at + 1, length)));
            at += 1 + length;
        }

        for (int g = 0; g < count; g++)
        {
            int index = BinaryPrimitives.ReadUInt16BigEndian(post[(34 + 2 * g)..]);
            if (index < PdfFontTables.MacGlyphCount)
            {
                names.TryAdd(System.Text.Encoding.Latin1.GetString(PdfFontTables.MacGlyphName(index)), g);
            }
            else if (index - PdfFontTables.MacGlyphCount < list.Count)
            {
                names.TryAdd(list[index - PdfFontTables.MacGlyphCount], g);
            }
        }

        return names;
    }

    /// <summary>The program as a face.</summary>
    public IFontFace Face { get; }

    /// <summary>About how many bytes it holds.</summary>
    public long Bytes { get; private init; }

    // The readers of the programs a font descriptor embeds (ISO 32000-2, 9.9), each reached directly: its key
    // says which one reads the program, never its first bytes.
    private static readonly Idrak.Imaging.Type1FontFormat Type1 = new();

    private static readonly Idrak.Imaging.OpenTypeFormat OpenType = new();

    private static readonly Idrak.Imaging.CffFontFormat Cff = new();

    /// <summary>
    /// The Type 1 program a font descriptor's <c>FontFile</c> holds in <paramref name="program"/>'s bytes, or null when it
    /// cannot be read (its first bytes not a Type 1 program's, a damaged file).
    /// </summary>
    public static PdfFontProgram? ReadType1(byte[] program, string name) => Read(Type1, program, name);

    /// <summary>
    /// The TrueType program a font descriptor's <c>FontFile2</c> holds in <paramref name="program"/>'s bytes, or null when
    /// it cannot be read (its first bytes not a TrueType or OpenType font's, a damaged file).
    /// </summary>
    public static PdfFontProgram? ReadTrueType(byte[] program, string name) => Read(OpenType, program, name);

    /// <summary>
    /// The program a font descriptor's <c>FontFile3</c> holds in <paramref name="program"/>'s bytes, as its stream's
    /// <paramref name="subtype"/> says: <c>Type1C</c> and <c>CIDFontType0C</c> a bare CFF program, <c>OpenType</c> an
    /// OpenType font. Null when it cannot be read (its first bytes not that program's, a damaged file), and refused (null)
    /// with no subtype or one PDF does not define.
    /// </summary>
    public static PdfFontProgram? ReadFontFile3(byte[] program, string name, PdfName? subtype) =>
        subtype is null ? null
        : subtype.Is("Type1C"u8) || subtype.Is("CIDFontType0C"u8) ? Read(Cff, program, name)
        : subtype.Is("OpenType"u8) ? Read(OpenType, program, name)
        : null;

    // The program as `reader` reads it (the first face of what it reads), or null when its first bytes are not what the
    // reader takes or it cannot be read: the file gives its text another way, or none.
    private static PdfFontProgram? Read(IFontFormat reader, byte[] program, string name)
    {
        ArgumentNullException.ThrowIfNull(program);
        try
        {
            if (!reader.Accepts(program.AsSpan(0, Math.Min(program.Length, FontFormats.HeaderBytes))))
            {
                return null;
            }

            var faces = reader.Read(program, name);
            if (faces.Count == 0)
            {
                return null;
            }

            var face = faces[0];
            var cmap = face.Table("cmap").Span;
            var (codePoints, symbol, macintosh) = ReadCmap(cmap, face.GlyphCount);
            return new PdfFontProgram(face, codePoints, symbol, macintosh) { Bytes = program.Length + 4L * codePoints.Length + 4096 };
        }
        catch (Exception e) when (e is not (OutOfMemoryException or OperationCanceledException))
        {
            return null;   // a program the reader cannot read: the file gives its text another way, or none
        }
    }

    /// <summary>The lowest code point the program's best Unicode <c>cmap</c> maps to <paramref name="glyph"/>, or -1.</summary>
    public int CodePoint(int glyph) => (uint)glyph < (uint)_codePoints.Length ? _codePoints[glyph] : -1;

    /// <summary>
    /// The glyph a simple symbolic TrueType font's <paramref name="code"/> reaches (ISO 32000-2, 9.6.5.4): the (3,0)
    /// subtable at F000, F100 or F200 plus the code, or the code itself, then the (1,0) subtable; -1 when none maps it.
    /// </summary>
    public int SymbolGlyph(int code)
    {
        if ((uint)code >= ByteCodes)
        {
            return -1;                                                   // a simple font's codes are bytes: no other is asked
        }

        if (_symbol is { } symbol && symbol[code] != 0)
        {
            return symbol[code];
        }

        return _macintosh is { } mac && mac[code] != 0 ? mac[code] : -1;
    }

    // The codes a simple font's (3,0) and (1,0) subtables are asked for: bytes.
    private const int ByteCodes = 256;

    // The cmap's subtables: the best Unicode one ((3,10), (0,6), (0,4), (3,1), (0,3), (0,2), (0,1), (0,0), as font tools
    // pick it) reversed into each glyph's lowest code point; the (3,0) and (1,0) ones forwards.
    private static (int[] CodePoints, int[]? Symbol, int[]? Macintosh) ReadCmap(ReadOnlySpan<byte> cmap, int glyphCount)
    {
        var codePoints = new int[Math.Max(glyphCount, 0)];
        Array.Fill(codePoints, -1);
        if (cmap.Length < 4)
        {
            return (codePoints, null, null);
        }

        int tables = BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]);
        ReadOnlySpan<(int Platform, int Encoding)> preference = [(3, 10), (0, 6), (0, 4), (3, 1), (0, 3), (0, 2), (0, 1), (0, 0)];
        int best = -1, bestRank = int.MaxValue, symbolAt = -1, macAt = -1;
        for (int i = 0; i < tables && 4 + 8 * i + 8 <= cmap.Length; i++)
        {
            var record = cmap.Slice(4 + 8 * i, 8);
            int platform = BinaryPrimitives.ReadUInt16BigEndian(record), encoding = BinaryPrimitives.ReadUInt16BigEndian(record[2..]);
            long offset = BinaryPrimitives.ReadUInt32BigEndian(record[4..]);
            if (offset >= cmap.Length)
            {
                continue;
            }

            for (int rank = 0; rank < preference.Length; rank++)
            {
                if (preference[rank] == (platform, encoding) && rank < bestRank)
                {
                    (best, bestRank) = ((int)offset, rank);
                }
            }

            if (platform == 3 && encoding == 0)
            {
                symbolAt = (int)offset;
            }
            else if (platform == 1 && encoding == 0)
            {
                macAt = (int)offset;
            }
        }

        if (best >= 0)
        {
            Mappings(cmap, best, glyphCount, (code, glyph) =>
            {
                if (codePoints[glyph] < 0 || code < codePoints[glyph])
                {
                    codePoints[glyph] = code;
                }
            });
        }

        return (codePoints, Symbol(cmap, symbolAt, glyphCount), Forward(cmap, macAt, glyphCount));
    }

    // The (3,0) subtable read for byte codes, or null when there is none: each code's glyph the first of F000, F100 and
    // F200 plus the code, then the code itself, that maps to a glyph other than 0 (each code the subtable's first mapping
    // of it); 0 where none does.
    private static int[]? Symbol(ReadOnlySpan<byte> cmap, int at, int glyphCount)
    {
        if (at < 0)
        {
            return null;
        }

        // The first glyph of each code of the four ranges asked (F000, F100 and F200 plus a byte, then the byte), -1 for none.
        var first = new int[4 * ByteCodes];
        Array.Fill(first, -1);
        Mappings(cmap, at, glyphCount, (code, glyph) =>
        {
            int range = (code >> 8) switch { 0xF0 => 0, 0xF1 => 1, 0xF2 => 2, 0 => 3, _ => -1 };
            if (range >= 0 && first[range * ByteCodes + (code & 0xFF)] < 0)
            {
                first[range * ByteCodes + (code & 0xFF)] = glyph;
            }
        });

        var symbol = new int[ByteCodes];
        for (int code = 0; code < ByteCodes; code++)
        {
            for (int range = 0; range < 4 && symbol[code] == 0; range++)
            {
                symbol[code] = Math.Max(first[range * ByteCodes + code], 0);
            }
        }

        return symbol;
    }

    // The (1,0) subtable read for byte codes, or null when there is none: each code's glyph (the subtable's first mapping
    // of it), 0 where none or the missing glyph.
    private static int[]? Forward(ReadOnlySpan<byte> cmap, int at, int glyphCount)
    {
        if (at < 0)
        {
            return null;
        }

        var first = new int[ByteCodes];
        Array.Fill(first, -1);
        Mappings(cmap, at, glyphCount, (code, glyph) =>
        {
            if ((uint)code < ByteCodes && first[code] < 0)
            {
                first[code] = glyph;
            }
        });

        for (int code = 0; code < ByteCodes; code++)
        {
            first[code] = Math.Max(first[code], 0);
        }

        return first;
    }

    // Every (code, glyph) of the subtable at `at` (formats 0, 4, 6 and 12), glyphs within the font only; a damaged
    // subtable gives what it holds up to its damage.
    private static void Mappings(ReadOnlySpan<byte> cmap, int at, int glyphCount, Action<int, int> add)
    {
        var table = cmap[at..];
        if (table.Length < 4)
        {
            return;
        }

        int format = BinaryPrimitives.ReadUInt16BigEndian(table);
        switch (format)
        {
            case 0:
                for (int code = 0; code < 256 && 6 + code < table.Length; code++)
                {
                    Add(code, table[6 + code]);
                }

                break;
            case 4:
                if (table.Length < 14)
                {
                    return;
                }

                int segments = BinaryPrimitives.ReadUInt16BigEndian(table[6..]) / 2;
                int ends = 14, starts = 16 + 2 * segments, deltas = starts + 2 * segments, rangeOffsets = deltas + 2 * segments;
                if (rangeOffsets + 2 * segments > table.Length)
                {
                    return;
                }

                for (int s = 0; s < segments; s++)
                {
                    int end = BinaryPrimitives.ReadUInt16BigEndian(table[(ends + 2 * s)..]), start = BinaryPrimitives.ReadUInt16BigEndian(table[(starts + 2 * s)..]);
                    int delta = BinaryPrimitives.ReadInt16BigEndian(table[(deltas + 2 * s)..]), rangeOffset = BinaryPrimitives.ReadUInt16BigEndian(table[(rangeOffsets + 2 * s)..]);
                    for (int code = start; code <= end && code != 0xFFFF; code++)
                    {
                        int glyph;
                        if (rangeOffset == 0)
                        {
                            glyph = (code + delta) & 0xFFFF;
                        }
                        else
                        {
                            int address = rangeOffsets + 2 * s + rangeOffset + 2 * (code - start);
                            if (address + 2 > table.Length)
                            {
                                break;
                            }

                            glyph = BinaryPrimitives.ReadUInt16BigEndian(table[address..]);
                            if (glyph != 0)
                            {
                                glyph = (glyph + delta) & 0xFFFF;
                            }
                        }

                        Add(code, glyph);
                    }
                }

                break;
            case 6:
                if (table.Length < 10)
                {
                    return;
                }

                int first = BinaryPrimitives.ReadUInt16BigEndian(table[6..]), count = BinaryPrimitives.ReadUInt16BigEndian(table[8..]);
                for (int i = 0; i < count && 10 + 2 * i + 2 <= table.Length; i++)
                {
                    Add(first + i, BinaryPrimitives.ReadUInt16BigEndian(table[(10 + 2 * i)..]));
                }

                break;
            case 12:
                if (table.Length < 16)
                {
                    return;
                }

                long groups = BinaryPrimitives.ReadUInt32BigEndian(table[12..]);
                for (long g = 0; g < groups && 16 + 12 * g + 12 <= table.Length; g++)
                {
                    var group = table.Slice((int)(16 + 12 * g), 12);
                    long start = BinaryPrimitives.ReadUInt32BigEndian(group), end = BinaryPrimitives.ReadUInt32BigEndian(group[4..]), glyph = BinaryPrimitives.ReadUInt32BigEndian(group[8..]);
                    if (start > 0x10FFFF || end < start || glyph >= glyphCount)
                    {
                        continue;
                    }

                    long last = Math.Min(Math.Min(end, 0x10FFFF), start + (glyphCount - 1 - glyph));
                    for (long code = start; code <= last; code++)
                    {
                        Add((int)code, (int)(glyph + (code - start)));
                    }
                }

                break;
        }

        void Add(int code, int glyph)
        {
            if (glyph > 0 && glyph < glyphCount)
            {
                add(code, glyph);
            }
        }
    }
}
