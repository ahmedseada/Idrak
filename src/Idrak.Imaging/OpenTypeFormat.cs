// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;

namespace Idrak.Imaging;

/// <summary>
/// "opentype": OpenType and TrueType fonts (.ttf, .otf, .ttc), single fonts and collections, read in C#, with TrueType
/// outlines (glyf) or CFF outlines (Type 2 charstrings, CID-keyed fonts included). CFF2 (variable fonts' outlines) is
/// refused as not supported yet. Hinting is not run: outlines are drawn as designed, at any size. A font file needs a
/// Unicode character map; a program a document embeds (<see cref="ReadEmbedded"/>) needs none, nor names, nor whole tables:
/// its glyphs are drawn by their numbers, and a table that is missing, short or cut off costs only what it held.
/// </summary>
public sealed class OpenTypeFormat : IFontFormat
{
    /// <summary>The format's name.</summary>
    public const string FormatName = "opentype";

    /// <inheritdoc/>
    public string Name => FormatName;

    /// <inheritdoc/>
    public IReadOnlyCollection<string> Extensions { get; } = [".ttf", ".otf", ".ttc"];

    /// <inheritdoc/>
    public bool Accepts(ReadOnlySpan<byte> header) =>
        header.Length >= 4 && (header[..4].SequenceEqual("\0\u0001\0\0"u8) || header[..4].SequenceEqual("true"u8)
                               || header[..4].SequenceEqual("OTTO"u8) || header[..4].SequenceEqual("ttcf"u8));

    /// <inheritdoc/>
    public IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name) => Faces(file, name, embedded: false);

    /// <inheritdoc/>
    public IReadOnlyList<IFontFace> ReadEmbedded(ReadOnlyMemory<byte> program, string name) => Faces(program, name, embedded: true);

    private static IFontFace[] Faces(ReadOnlyMemory<byte> file, string name, bool embedded)
    {
        var data = file.Span;
        if (data.Length < 12)
        {
            throw new InvalidDataException($"{name}: {data.Length} bytes are too few for a font.");
        }

        if (data[..4].SequenceEqual("ttcf"u8))
        {
            int count = (int)BinaryPrimitives.ReadUInt32BigEndian(data[8..]);
            if (count <= 0 || 12 + 4L * count > data.Length)
            {
                throw new InvalidDataException($"{name}: a font collection of {count} fonts does not fit its {data.Length} bytes.");
            }

            var faces = new IFontFace[count];
            for (int i = 0; i < count; i++)
            {
                faces[i] = new OpenTypeFace(file, (int)BinaryPrimitives.ReadUInt32BigEndian(data[(12 + 4 * i)..]), $"{name} #{i}", embedded);
            }

            return faces;
        }

        return [new OpenTypeFace(file, 0, name, embedded)];
    }
}

/// <summary>
/// One font of an OpenType file (TrueType or CFF outlines): glyphs by character, advances, outlines and raw tables. One a
/// document embeds is read as far as it goes (see <see cref="OpenTypeFormat"/>): its glyph count from what holds the glyphs
/// when "maxp" is not there, its advances and places as far as their tables reach (a glyph past them has none), and, for
/// CFF outlines with no "post" names, the glyphs' names (or CIDs) from the CFF charset.
/// </summary>
internal sealed class OpenTypeFace : IFontFace
{
    private const int MaxComponentDepth = 16;

    private readonly ReadOnlyMemory<byte> _file;
    private readonly Dictionary<string, (int Offset, int Length)> _tables = new(StringComparer.Ordinal);
    private readonly ushort[] _advances;
    private readonly int[]? _locations;                                 // TrueType outlines
    private readonly CffOutlines? _cff;                                 // or CFF outlines
    private ushort[]? _basic;                                           // code point 0 to FFFF to glyph (cmap format 4)
    private (uint Start, uint End, uint Glyph)[]? _groups;               // code point ranges to glyphs (cmap format 12)
    private readonly GlyphOutline?[] _outlines;                          // read once each, on first use
    private readonly string _name;
    private readonly bool _embedded;                                     // read from a document: damage costs what it touches
    private ushort[]? _symbol;                                           // an embedded font's code points F000 to F2FF to glyph (cmap (3, 0))
    private volatile bool _mapped;                                       // whether the character map is read (an embedded font's: when first asked)
    private readonly Lazy<byte[]>? _charsetNames;                        // an embedded CFF font's "post" table, made from its charset

    public OpenTypeFace(ReadOnlyMemory<byte> file, int offset, string name, bool embedded = false)
    {
        _embedded = embedded;
        _file = file;
        _name = name;
        var data = file.Span;
        if (offset < 0 || offset + 12 > data.Length)
        {
            throw new InvalidDataException($"{name}: the table directory at {offset} lies outside the file.");
        }

        int tables = BinaryPrimitives.ReadUInt16BigEndian(data[(offset + 4)..]);
        for (int i = 0; i < tables; i++)
        {
            if (embedded && offset + 12 + 16 * i + 16 > data.Length)
            {
                break;                                                          // a directory cut off: the tables it lists so far
            }

            var record = data.Slice(offset + 12 + 16 * i, 16);
            string name4 = Encoding.ASCII.GetString(record[..4]);
            int at = (int)BinaryPrimitives.ReadUInt32BigEndian(record[8..]), length = (int)BinaryPrimitives.ReadUInt32BigEndian(record[12..]);
            if (at < 0 || length < 0 || (long)at + length > data.Length)
            {
                if (embedded)
                {
                    if (at >= 0 && at < data.Length)
                    {
                        _tables[name4] = (at, data.Length - at);                // cut off by the program's end: what is there
                    }

                    continue;
                }

                throw new InvalidDataException($"{name}: the table '{name4}' ({at}, {length} bytes) lies outside the file.");
            }

            _tables[name4] = (at, length);
        }

        bool trueType = _tables.ContainsKey("glyf") && _tables.ContainsKey("loca");
        if (embedded && (trueType || _tables.ContainsKey("CFF ")))
        {
            (Metrics, GlyphCount, _advances, _locations, _cff) = Embedded(trueType, name);
            _outlines = new GlyphOutline?[GlyphCount];
            (Family, Style) = ReadNames(name);
            if (_cff is { } outlines && NamesNoGlyph(Span("post")))
            {
                _charsetNames = new Lazy<byte[]>(() => PostScriptFontTables.Post(outlines.GlyphNames()));
            }

            return;
        }

        if (embedded && !_tables.ContainsKey("CFF2"))
        {
            throw new InvalidDataException($"{name}: it holds no outlines a drawing can use: no 'glyf' and 'loca' tables, and no 'CFF ' table (its tables: {string.Join(", ", _tables.Keys)}).");
        }

        foreach (string required in (string[])["head", "hhea", "maxp", "hmtx", "cmap"])
        {
            if (!_tables.ContainsKey(required))
            {
                throw new InvalidDataException($"{name}: no '{required}' table.");
            }
        }

        if (!trueType && !_tables.ContainsKey("CFF "))
        {
            throw new NotSupportedException(_tables.ContainsKey("CFF2")
                ? $"{name}: its outlines are CFF2 (a variable font), which are not read yet; use a static .ttf or .otf."
                : $"{name}: no outlines the library reads (glyf, or CFF).");
        }

        var head = Span("head");
        int unitsPerEm = BinaryPrimitives.ReadUInt16BigEndian(head[18..]);
        bool longOffsets = BinaryPrimitives.ReadInt16BigEndian(head[50..]) != 0;
        var hhea = Span("hhea");
        Metrics = new FontMetrics(unitsPerEm, BinaryPrimitives.ReadInt16BigEndian(hhea[4..]), BinaryPrimitives.ReadInt16BigEndian(hhea[6..]),
            BinaryPrimitives.ReadInt16BigEndian(hhea[8..]));
        int metrics = BinaryPrimitives.ReadUInt16BigEndian(hhea[34..]);
        GlyphCount = BinaryPrimitives.ReadUInt16BigEndian(Span("maxp")[4..]);
        if (unitsPerEm == 0 || GlyphCount == 0 || metrics == 0 || metrics > GlyphCount)
        {
            throw new InvalidDataException($"{name}: {unitsPerEm} units per em, {GlyphCount} glyphs, {metrics} horizontal metrics.");
        }

        var hmtx = Span("hmtx");
        _advances = new ushort[GlyphCount];
        for (int g = 0; g < GlyphCount; g++)
        {
            _advances[g] = BinaryPrimitives.ReadUInt16BigEndian(hmtx[(4 * Math.Min(g, metrics - 1))..]);
        }

        if (trueType)
        {
            var loca = Span("loca");
            _locations = new int[GlyphCount + 1];
            for (int g = 0; g <= GlyphCount; g++)
            {
                _locations[g] = longOffsets ? (int)BinaryPrimitives.ReadUInt32BigEndian(loca[(4 * g)..]) : 2 * BinaryPrimitives.ReadUInt16BigEndian(loca[(2 * g)..]);
            }
        }
        else
        {
            _cff = new CffOutlines(Table("CFF "), unitsPerEm, GlyphCount, name);
        }

        (_basic, _groups) = ReadCmap(Span("cmap"));
        _mapped = true;
        _outlines = new GlyphOutline?[GlyphCount];
        (Family, Style) = ReadNames(name);
    }

    public string Family { get; }

    public string Style { get; }

    public string Format => OpenTypeFormat.FormatName;

    public FontMetrics Metrics { get; }

    public int GlyphCount { get; }

    public int Glyph(int codePoint)
    {
        if (!_mapped)
        {
            ReadCharacters();
        }

        if (_groups is { } groups)
        {
            int lo = 0, hi = groups.Length - 1;
            uint c = (uint)codePoint;
            while (lo <= hi)
            {
                int mid = (lo + hi) >>> 1;
                if (c < groups[mid].Start)
                {
                    hi = mid - 1;
                }
                else if (c > groups[mid].End)
                {
                    lo = mid + 1;
                }
                else
                {
                    uint glyph = groups[mid].Glyph + (c - groups[mid].Start);
                    return glyph < GlyphCount ? (int)glyph : 0;
                }
            }

            return 0;
        }

        if (_basic is null)
        {
            // An embedded font with no Unicode map: its symbol map's own code points, or none.
            return _symbol is { } symbol && (uint)(codePoint - SymbolFirst) < (uint)symbol.Length ? symbol[codePoint - SymbolFirst] : 0;
        }

        return (uint)codePoint <= 0xFFFF ? _basic[codePoint] : 0;
    }

    public int Advance(int glyph) => (uint)glyph < (uint)GlyphCount ? _advances[glyph] : 0;

    public GlyphOutline Outline(int glyph)
    {
        if ((uint)glyph >= (uint)GlyphCount)
        {
            return GlyphOutline.Empty;
        }

        var outline = Volatile.Read(ref _outlines[glyph]);
        if (outline is null)
        {
            if (_cff is not null)
            {
                outline = _cff.Outline(glyph);
                Volatile.Write(ref _outlines[glyph], outline);
                return outline;
            }

            var contours = new List<TrueTypeContour>();
            AddGlyph(glyph, 1, 0, 0, 1, 0, 0, contours, 0);
            outline = TrueTypeContour.ToOutline(contours);
            Volatile.Write(ref _outlines[glyph], outline);                // two threads may both read it: the same outline
        }

        return outline;
    }

    public ReadOnlyMemory<byte> Table(string tag) => _charsetNames is { } names && tag == "post" ? names.Value : _tables.TryGetValue(tag, out var t) ? _file.Slice(t.Offset, t.Length) : ReadOnlyMemory<byte>.Empty;

    /// <summary>Whether the outlines are TrueType glyph records (glyf and loca), which a writer can copy as they are.</summary>
    internal bool HasGlyphRecords => _locations is not null;

    /// <summary>Glyph <paramref name="glyph"/>'s record in glyf as loca places it (padding included; empty for a glyph with no outline).</summary>
    /// <exception cref="InvalidDataException">The record lies outside the glyf table.</exception>
    internal ReadOnlySpan<byte> GlyphRecord(int glyph)
    {
        int start = _locations![glyph], end = _locations[glyph + 1];
        var glyf = Span("glyf");
        end = _embedded ? RecordEnd(start, end, glyf) : end;
        if (end <= start)
        {
            return default;
        }

        if (start < 0 || end > glyf.Length)
        {
            throw new InvalidDataException($"{_name}: glyph {glyph} ({start} to {end}) lies outside the glyf table.");
        }

        return glyf[start..end];
    }

    private int[]? _codes;                                                    // the code points the character map lists, once asked for

    /// <summary>The code points the character map lists, ascending (<see cref="Glyph"/> answers each; some may answer 0).</summary>
    public IReadOnlyList<int> Characters => _codes ??= MappedCodes();

    private int[] MappedCodes()
    {
        if (!_mapped)
        {
            ReadCharacters();
        }

        if (_groups is { } groups)
        {
            var codes = new List<int>();
            bool ascending = true;                                             // as the format asks, and a search needs
            foreach (var (start, end, _) in groups)
            {
                ascending &= codes.Count == 0 || start > (uint)codes[^1];
                for (uint c = start; c <= Math.Min(end, 0x10FFFFu); c++)
                {
                    codes.Add((int)c);
                }
            }

            return ascending ? [.. codes] : [.. codes.Distinct().Order()];
        }

        var list = new List<int>();
        var (basic, offset) = _basic is not null ? (_basic, 0) : (_symbol ?? [], SymbolFirst);
        for (int c = 0; c < basic.Length; c++)
        {
            if (basic[c] != 0)
            {
                list.Add(c + offset);
            }
        }

        return [.. list];
    }

    private ReadOnlySpan<byte> Span(string tag) => Table(tag).Span;

    // ---- an embedded program --------------------------------------------------------------------------------------------

    private const int SymbolFirst = 0xF000, SymbolCount = 0x300;

    // What an embedded program holds, whatever of its tables is missing or short: the units per em (its head's, else 1,000
    // for CFF outlines and 2,048 for TrueType's), the ascent and descent, the glyph count (maxp's, within what loca can
    // place, or the glyphs loca or the CFF font has), the advances hmtx reaches (0 past it) and the glyphs' places.
    private (FontMetrics Metrics, int Glyphs, ushort[] Advances, int[]? Locations, CffOutlines? Cff) Embedded(bool trueType, string name)
    {
        var head = Span("head");
        int units = head.Length >= 20 ? BinaryPrimitives.ReadUInt16BigEndian(head[18..]) : 0;
        units = units > 0 ? units : trueType ? 2048 : 1000;
        var maxp = Span("maxp");
        int glyphs = maxp.Length >= 6 ? BinaryPrimitives.ReadUInt16BigEndian(maxp[4..]) : 0;
        int[]? locations = null;
        CffOutlines? cff = null;
        if (trueType)
        {
            // The places are as wide as head says, unless they make sense only at the other width.
            var loca = Span("loca");
            int records = Span("glyf").Length;
            bool declared = head.Length >= 52 && BinaryPrimitives.ReadInt16BigEndian(head[50..]) != 0;
            bool wide = InOrder(loca, declared, glyphs, records) || !InOrder(loca, !declared, glyphs, records) ? declared : !declared;

            int placed = loca.Length / (wide ? 4 : 2) - 1;
            glyphs = glyphs > 0 ? glyphs : placed;
            if (glyphs <= 0 || placed <= 0)
            {
                throw new InvalidDataException($"{name}: no glyph can be found: its 'loca' table holds {loca.Length} bytes.");
            }

            locations = new int[glyphs + 1];
            for (int g = 0; g <= glyphs; g++)
            {
                // A glyph past the table's end has no outline.
                locations[g] = g > placed ? locations[placed]
                    : wide ? (int)Math.Min(BinaryPrimitives.ReadUInt32BigEndian(loca[(4 * g)..]), int.MaxValue) : 2 * BinaryPrimitives.ReadUInt16BigEndian(loca[(2 * g)..]);
            }
        }
        else
        {
            cff = new CffOutlines(Table("CFF "), units, glyphs, name);
            glyphs = glyphs > 0 ? glyphs : cff.Count;
            if (cff.Count == 0)
            {
                throw new InvalidDataException($"{name}: its 'CFF ' table holds no glyph.");
            }
        }

        var hhea = Span("hhea");
        var metrics = hhea.Length >= 10
            ? new FontMetrics(units, BinaryPrimitives.ReadInt16BigEndian(hhea[4..]), BinaryPrimitives.ReadInt16BigEndian(hhea[6..]), BinaryPrimitives.ReadInt16BigEndian(hhea[8..]))
            : new FontMetrics(units, units * 4 / 5, -units / 5, 0);
        var hmtx = Span("hmtx");
        var advances = new ushort[glyphs];
        int given = Math.Min(hhea.Length >= 36 ? BinaryPrimitives.ReadUInt16BigEndian(hhea[34..]) : glyphs, hmtx.Length / 4);
        for (int g = 0; g < glyphs && given > 0; g++)
        {
            advances[g] = BinaryPrimitives.ReadUInt16BigEndian(hmtx[(4 * Math.Min(g, given - 1))..]);
        }

        return (metrics, glyphs, advances, locations, cff);
    }

    // Whether a loca table read at a width holds a place for each glyph and one more, none before the last and none past
    // the glyph records' end (`glyphs` 0: as many as it holds).
    private static bool InOrder(ReadOnlySpan<byte> loca, bool wide, int glyphs, int records)
    {
        int held = loca.Length / (wide ? 4 : 2) - 1, count = glyphs > 0 ? glyphs : held;
        if (count <= 0 || count > held)
        {
            return false;
        }

        long last = 0;
        for (int g = 0; g <= count; g++)
        {
            long at = wide ? BinaryPrimitives.ReadUInt32BigEndian(loca[(4 * g)..]) : 2L * BinaryPrimitives.ReadUInt16BigEndian(loca[(2 * g)..]);
            if (at < last || at > records)
            {
                return false;
            }

            last = at;
        }

        return true;
    }

    // Where an embedded font's glyph record ends: its place's end, or the glyf table's when that lies past it or before the
    // record's start (places out of order: the record says itself where it stops). A record of nothing but a few zero bytes
    // (padding) is no outline.
    private static int RecordEnd(int start, int end, ReadOnlySpan<byte> glyf)
    {
        if (end == start || start < 0 || start >= glyf.Length)
        {
            return end;                                                         // none, or (past the table) refused by the caller
        }

        end = end < start || end > glyf.Length ? glyf.Length : end;
        return end - start < 10 && glyf[start..end].IndexOfAnyExcept((byte)0) < 0 ? start : end;
    }

    // An embedded font's character map, read when a character is first asked of it (most documents name glyphs by number
    // alone): its Unicode map, else its symbol map; a damaged one maps nothing (the document says which glyph each code shows).
    private void ReadCharacters()
    {
        lock (_tables)
        {
            if (_mapped)
            {
                return;
            }

            var characters = Span("cmap");
            try
            {
                (_basic, _groups) = characters.Length >= 4 ? ReadCmap(characters) : (null, null);
            }
            catch (Exception e) when (e is ArgumentException or IndexOutOfRangeException or InvalidDataException)
            {
                (_basic, _groups) = (null, null);
            }

            if (_basic is null && _groups is null)
            {
                _symbol = SymbolCodes(characters);
            }

            _mapped = true;
        }
    }

    // An embedded font's symbol map ((3, 0), format 4) as its code points F000 to F2FF give glyphs; null when it has none.
    private ushort[]? SymbolCodes(ReadOnlySpan<byte> cmap)
    {
        int tables = cmap.Length >= 4 ? BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]) : 0;
        for (int i = 0; i < tables && 4 + 8 * i + 8 <= cmap.Length; i++)
        {
            var record = cmap.Slice(4 + 8 * i, 8);
            long offset = BinaryPrimitives.ReadUInt32BigEndian(record[4..]);
            if (BinaryPrimitives.ReadUInt32BigEndian(record) != 0x00030000 || offset + 16 > cmap.Length || BinaryPrimitives.ReadUInt16BigEndian(cmap[(int)offset..]) != 4)
            {
                continue;
            }

            try
            {
                return Segments(cmap[(int)offset..], SymbolFirst, SymbolCount);
            }
            catch (ArgumentException)
            {
                return null;                                                    // a damaged map
            }
        }

        return null;
    }

    // Whether a "post" table gives no glyph a name (none, too short, or a version that holds none).
    private static bool NamesNoGlyph(ReadOnlySpan<byte> post) => post.Length < 32 || BinaryPrimitives.ReadUInt32BigEndian(post) is not (0x00010000 or 0x00020000);

    // Appends glyph's contours, transformed by [a b; c d] then moved by (dx, dy) (a component of a composite glyph).
    private void AddGlyph(int glyph, float a, float b, float c, float d, float dx, float dy, List<TrueTypeContour> contours, int depth)
    {
        if (depth > MaxComponentDepth)
        {
            throw new InvalidDataException($"{_name}: glyph {glyph}'s components nest deeper than {MaxComponentDepth}.");
        }

        int start = _locations![glyph], end = _locations[glyph + 1];
        var glyf = Span("glyf");
        end = _embedded ? RecordEnd(start, end, glyf) : end;
        if (end <= start)
        {
            return;                                                             // no outline (a space)
        }

        if (end > glyf.Length)
        {
            throw new InvalidDataException($"{_name}: glyph {glyph} ({start} to {end}) lies outside the glyf table.");
        }

        var data = glyf[start..end];
        int count = BinaryPrimitives.ReadInt16BigEndian(data);
        if (count >= 0)
        {
            AddSimple(data, count, a, b, c, d, dx, dy, contours);
        }
        else
        {
            AddComposite(data, a, b, c, d, dx, dy, contours, depth);
        }
    }

    private static void AddSimple(ReadOnlySpan<byte> data, int contourCount, float a, float b, float c, float d, float dx, float dy, List<TrueTypeContour> contours)
    {
        if (contourCount == 0)
        {
            return;
        }

        int at = 10;
        Span<int> ends = contourCount <= 256 ? stackalloc int[contourCount] : new int[contourCount];
        for (int i = 0; i < contourCount; i++, at += 2)
        {
            ends[i] = BinaryPrimitives.ReadUInt16BigEndian(data[at..]);
        }

        int points = ends[^1] + 1;
        at += 2 + BinaryPrimitives.ReadUInt16BigEndian(data[at..]);              // skip the instructions
        var flags = new byte[points];
        for (int i = 0; i < points;)
        {
            byte flag = data[at++];
            flags[i++] = flag;
            if ((flag & 8) != 0)
            {
                for (int repeat = data[at++]; repeat > 0 && i < points; repeat--)
                {
                    flags[i++] = flag;
                }
            }
        }

        var xs = new int[points];
        int value = 0;
        for (int i = 0; i < points; i++)
        {
            byte flag = flags[i];
            if ((flag & 2) != 0)
            {
                int delta = data[at++];
                value += (flag & 16) != 0 ? delta : -delta;
            }
            else if ((flag & 16) == 0)
            {
                value += BinaryPrimitives.ReadInt16BigEndian(data[at..]);
                at += 2;
            }

            xs[i] = value;
        }

        value = 0;
        int first = 0;
        for (int contour = 0, i = 0; contour < contourCount; contour++)
        {
            var points2 = new TrueTypeContour(ends[contour] - first + 1);
            for (; i <= ends[contour]; i++)
            {
                byte flag = flags[i];
                if ((flag & 4) != 0)
                {
                    int delta = data[at++];
                    value += (flag & 32) != 0 ? delta : -delta;
                }
                else if ((flag & 32) == 0)
                {
                    value += BinaryPrimitives.ReadInt16BigEndian(data[at..]);
                    at += 2;
                }

                float x = xs[i], y = value;
                points2.Points.Add((a * x + c * y + dx, b * x + d * y + dy, (flag & 1) != 0));
            }

            first = ends[contour] + 1;
            contours.Add(points2);
        }
    }

    private void AddComposite(ReadOnlySpan<byte> data, float a, float b, float c, float d, float dx, float dy, List<TrueTypeContour> contours, int depth)
    {
        const int ArgsAreWords = 1, ArgsAreXY = 2, HaveScale = 8, MoreComponents = 32, HaveXYScale = 64, HaveTwoByTwo = 128, ScaledOffset = 0x800;
        int at = 10, flags;
        do
        {
            flags = BinaryPrimitives.ReadUInt16BigEndian(data[at..]);
            int component = BinaryPrimitives.ReadUInt16BigEndian(data[(at + 2)..]);
            at += 4;
            int arg1, arg2;
            if ((flags & ArgsAreWords) != 0)
            {
                bool signed = (flags & ArgsAreXY) != 0;
                arg1 = signed ? BinaryPrimitives.ReadInt16BigEndian(data[at..]) : BinaryPrimitives.ReadUInt16BigEndian(data[at..]);
                arg2 = signed ? BinaryPrimitives.ReadInt16BigEndian(data[(at + 2)..]) : BinaryPrimitives.ReadUInt16BigEndian(data[(at + 2)..]);
                at += 4;
            }
            else
            {
                bool signed = (flags & ArgsAreXY) != 0;
                arg1 = signed ? (sbyte)data[at] : data[at];
                arg2 = signed ? (sbyte)data[at + 1] : data[at + 1];
                at += 2;
            }

            float ca = 1, cb = 0, cc = 0, cd = 1;                                // the component's own transform
            if ((flags & HaveScale) != 0)
            {
                ca = cd = F2Dot14(data[at..]);
                at += 2;
            }
            else if ((flags & HaveXYScale) != 0)
            {
                ca = F2Dot14(data[at..]);
                cd = F2Dot14(data[(at + 2)..]);
                at += 4;
            }
            else if ((flags & HaveTwoByTwo) != 0)
            {
                ca = F2Dot14(data[at..]);
                cb = F2Dot14(data[(at + 2)..]);
                cc = F2Dot14(data[(at + 4)..]);
                cd = F2Dot14(data[(at + 6)..]);
                at += 8;
            }

            if ((uint)component >= (uint)GlyphCount)
            {
                throw new InvalidDataException($"{_name}: a composite glyph names component {component} of {GlyphCount} glyphs.");
            }

            // The component in the parent's units: its transform, then its offset (scaled by its transform only when the
            // font says so; unscaled is the Microsoft rule FreeType follows by default).
            var own = new List<TrueTypeContour>();
            AddGlyph(component, ca, cb, cc, cd, 0, 0, own, depth + 1);
            float ox, oy;
            if ((flags & ArgsAreXY) != 0)
            {
                (ox, oy) = (flags & ScaledOffset) != 0 ? (ca * arg1 + cc * arg2, cb * arg1 + cd * arg2) : (arg1, arg2);
            }
            else
            {
                // Point matching: the component's point arg2 lands on the parent's point arg1 (both counted across contours).
                var parent = PointAt(contours, arg1, contours.Count);
                var child = PointAt(own, arg2, own.Count);
                (ox, oy) = (parent.X - child.X, parent.Y - child.Y);
            }

            foreach (var contour in own)
            {
                var moved = new TrueTypeContour(contour.Points.Count);
                foreach (var (x, y, on) in contour.Points)
                {
                    float px = x + ox, py = y + oy;
                    moved.Points.Add((a * px + c * py + dx, b * px + d * py + dy, on));
                }

                contours.Add(moved);
            }
        }
        while ((flags & MoreComponents) != 0);
    }

    private (float X, float Y) PointAt(List<TrueTypeContour> contours, int index, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (index < contours[i].Points.Count)
            {
                var p = contours[i].Points[index];
                return (p.X, p.Y);
            }

            index -= contours[i].Points.Count;
        }

        throw new InvalidDataException($"{_name}: a composite glyph matches a point past its components' points.");
    }

    private static float F2Dot14(ReadOnlySpan<byte> data) => BinaryPrimitives.ReadInt16BigEndian(data) / 16384f;

    // The character map: format 12 (all planes) when the font has it, else format 4 (the basic plane).
    private (ushort[]? Basic, (uint, uint, uint)[]? Groups) ReadCmap(ReadOnlySpan<byte> cmap)
    {
        int tables = BinaryPrimitives.ReadUInt16BigEndian(cmap[2..]);
        int format4 = -1, format12 = -1, format6 = -1;
        for (int i = 0; i < tables; i++)
        {
            var record = cmap.Slice(4 + 8 * i, 8);
            int platform = BinaryPrimitives.ReadUInt16BigEndian(record), encoding = BinaryPrimitives.ReadUInt16BigEndian(record[2..]);
            int offset = (int)BinaryPrimitives.ReadUInt32BigEndian(record[4..]);
            bool unicode = platform == 0 || (platform == 3 && encoding is 1 or 10);
            if (!unicode || offset < 0 || offset + 4 > cmap.Length)
            {
                continue;
            }

            int format = BinaryPrimitives.ReadUInt16BigEndian(cmap[offset..]);
            if (_embedded && format == 6 && format6 < 0)
            {
                format6 = offset;
            }
            else if (format == 12 && format12 < 0)
            {
                format12 = offset;
            }
            else if (format == 4 && format4 < 0)
            {
                format4 = offset;
            }
        }

        if (format12 >= 0)
        {
            var table = cmap[format12..];
            int count = (int)BinaryPrimitives.ReadUInt32BigEndian(table[12..]);
            if (count < 0 || 16 + 12L * count > table.Length)
            {
                throw new InvalidDataException($"{_name}: a character map of {(uint)count} ranges does not fit its {table.Length} bytes.");
            }

            var groups = new (uint, uint, uint)[count];
            for (int i = 0; i < count; i++)
            {
                var g = table.Slice(16 + 12 * i, 12);
                groups[i] = (BinaryPrimitives.ReadUInt32BigEndian(g), BinaryPrimitives.ReadUInt32BigEndian(g[4..]), BinaryPrimitives.ReadUInt32BigEndian(g[8..]));
            }

            return (null, groups);
        }

        if (format4 < 0 && format6 >= 0)
        {
            // An embedded font's trimmed map: one run of codes.
            var trimmed = cmap[format6..];
            var characters = new ushort[65536];
            int from = BinaryPrimitives.ReadUInt16BigEndian(trimmed[6..]), length = BinaryPrimitives.ReadUInt16BigEndian(trimmed[8..]);
            for (int i = 0; i < length && from + i <= 0xFFFF && 12 + 2 * i <= trimmed.Length; i++)
            {
                int glyph = BinaryPrimitives.ReadUInt16BigEndian(trimmed[(10 + 2 * i)..]);
                characters[from + i] = glyph < GlyphCount ? (ushort)glyph : (ushort)0;
            }

            return (characters, null);
        }

        if (format4 < 0)
        {
            if (_embedded)
            {
                return (null, null);                                            // none it can use: the document maps the codes
            }

            throw new NotSupportedException($"{_name}: no Unicode character map of format 4 or 12.");
        }

        return (Segments(cmap[format4..], 0, 65536), null);
    }

    // A format 4 subtable's codes [from, from + count) to glyphs.
    private ushort[] Segments(ReadOnlySpan<byte> t, int from, int count)
    {
        int segments = BinaryPrimitives.ReadUInt16BigEndian(t[6..]) / 2;
        int endAt = 14, startAt = endAt + 2 * segments + 2, deltaAt = startAt + 2 * segments, rangeAt = deltaAt + 2 * segments;
        var map = new ushort[count];
        for (int s = 0; s < segments; s++)
        {
            int last = BinaryPrimitives.ReadUInt16BigEndian(t[(endAt + 2 * s)..]), first = BinaryPrimitives.ReadUInt16BigEndian(t[(startAt + 2 * s)..]);
            int delta = BinaryPrimitives.ReadInt16BigEndian(t[(deltaAt + 2 * s)..]), range = BinaryPrimitives.ReadUInt16BigEndian(t[(rangeAt + 2 * s)..]);
            for (int code = Math.Max(first, from); code <= last && code < from + count && code != 0xFFFF; code++)
            {
                int glyph;
                if (range == 0)
                {
                    glyph = (code + delta) & 0xFFFF;
                }
                else
                {
                    int at = rangeAt + 2 * s + range + 2 * (code - first);
                    glyph = at + 2 <= t.Length ? BinaryPrimitives.ReadUInt16BigEndian(t[at..]) : 0;
                    if (glyph != 0)
                    {
                        glyph = (glyph + delta) & 0xFFFF;
                    }
                }

                map[code - from] = glyph < GlyphCount ? (ushort)glyph : (ushort)0;
            }
        }

        return map;
    }

    // Family and style from the name table: the typographic names (16, 17) when present, else 1 and 2; Windows Unicode
    // (UTF-16 big-endian), else Macintosh Roman read as ASCII.
    private (string Family, string Style) ReadNames(string fallback)
    {
        var name = Span("name");
        if (name.Length < 6)
        {
            return (fallback, "Regular");
        }

        int count = BinaryPrimitives.ReadUInt16BigEndian(name[2..]), storage = BinaryPrimitives.ReadUInt16BigEndian(name[4..]);
        var found = new Dictionary<int, string>();
        for (int i = 0; i < count && 6 + 12 * (i + 1) <= name.Length; i++)
        {
            var r = name.Slice(6 + 12 * i, 12);
            int platform = BinaryPrimitives.ReadUInt16BigEndian(r), language = BinaryPrimitives.ReadUInt16BigEndian(r[4..]);
            int id = BinaryPrimitives.ReadUInt16BigEndian(r[6..]), length = BinaryPrimitives.ReadUInt16BigEndian(r[8..]), offset = BinaryPrimitives.ReadUInt16BigEndian(r[10..]);
            if (id is not (1 or 2 or 16 or 17) || storage + offset + length > name.Length)
            {
                continue;
            }

            var bytes = name.Slice(storage + offset, length);
            if (platform == 3 && (language == 0x409 || !found.ContainsKey(id)))
            {
                found[id] = Encoding.BigEndianUnicode.GetString(bytes);
            }
            else if (platform == 1 && !found.ContainsKey(id))
            {
                found[id] = Encoding.ASCII.GetString(bytes);
            }
        }

        string family = found.GetValueOrDefault(16) ?? found.GetValueOrDefault(1) ?? fallback;
        string style = found.GetValueOrDefault(17) ?? found.GetValueOrDefault(2) ?? "Regular";
        return (family, style);
    }
}
