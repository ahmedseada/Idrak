// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// The outlines of a CFF table (PostScript outlines in OpenType: most .otf fonts and the CJK fonts): its INDEXes and
/// DICTs, the Private DICT's local subroutines, CID-keyed fonts' FDArray and FDSelect, and a Type 2 charstring interpreter
/// (every path operator, hints counted for hint masks, flex, subroutine calls, the arithmetic operators, and an endchar that
/// composes an accented letter of two glyphs). Outlines come out in font units (the FontMatrix applied, a CID-keyed font's
/// own font DICT's too), as cubic curves.
/// </summary>
internal sealed class CffOutlines
{
    private const int MaxStack = 513, MaxCallDepth = 10;

    private readonly ReadOnlyMemory<byte> _data;
    private readonly (int Offset, int Count, int OffSize, int DataStart) _charStrings, _globalSubrs;
    private readonly (int Offset, int Count, int OffSize, int DataStart)[] _localSubrs;   // one per font DICT (one for a plain font)
    private readonly byte[]? _fdSelect;                                                   // the font DICT of each glyph (CID-keyed)
    private readonly (float X, float Skew, float Y)[] _scales;                            // charstring units to font units, one per font DICT: x, y's share of x, y
    private readonly string _name;
    private readonly (int Offset, int Count, int OffSize, int DataStart, int End) _names, _strings;
    private readonly Dictionary<int, double[]> _top;

    public CffOutlines(ReadOnlyMemory<byte> table, int unitsPerEm, int glyphCount, string name)
    {
        _data = table;
        _name = name;
        var t = table.Span;
        if (t.Length < 4 || t[0] != 1)
        {
            throw new NotSupportedException($"{name}: CFF version {(t.Length > 0 ? t[0] : 0)} is not read (CFF2, the variable fonts' outlines, is not supported yet).");
        }

        int at = t[2];
        var names = Index(at);
        var topDicts = Index(names.End);
        var strings = Index(topDicts.End);
        var global = Index(strings.End);
        _globalSubrs = (global.Offset, global.Count, global.OffSize, global.DataStart);
        if (topDicts.Count < 1)
        {
            throw new InvalidDataException($"{name}: the CFF table has no font.");
        }

        var (topStart, topEnd) = Item(topDicts, 0);
        var top = Dict(topStart, topEnd);
        (_names, _strings, _top) = (names, strings, top);
        if (!top.TryGetValue(17, out var charStrings))
        {
            throw new InvalidDataException($"{name}: the CFF font has no CharStrings.");
        }

        if (top.TryGetValue(1206, out var type) && type[0] != 2)
        {
            throw new NotSupportedException($"{name}: Type {type[0]} charstrings are not read (Type 2 only).");
        }

        var cs = Index((int)charStrings[0]);
        _charStrings = (cs.Offset, cs.Count, cs.OffSize, cs.DataStart);

        // FontMatrix (default 0.001 0 0 0.001): charstring units to ems, times units per em to font units. A CID-keyed font's
        // glyphs go through their font DICT's matrix, then the top one when it gives one.
        double[]? matrix = Matrix(top);
        if (top.ContainsKey(1230))                                                  // ROS: CID-keyed
        {
            var fdArray = Index((int)top[1236][0]);
            if (fdArray.Count == 0)
            {
                throw new InvalidDataException($"{name}: the CID-keyed CFF font has no font DICT.");
            }

            _localSubrs = new (int, int, int, int)[fdArray.Count];
            _scales = new (float, float, float)[fdArray.Count];
            for (int i = 0; i < fdArray.Count; i++)
            {
                var (s, e) = Item(fdArray, i);
                var font = Dict(s, e);
                _localSubrs[i] = LocalSubrs(font);
                _scales[i] = Scale(Matrix(font), matrix, unitsPerEm);
            }

            _fdSelect = FdSelect((int)top[1237][0], Math.Max(glyphCount, _charStrings.Count));
        }
        else
        {
            _localSubrs = [LocalSubrs(top)];
            _scales = [Scale(matrix, null, unitsPerEm)];
        }
    }

    // A DICT's FontMatrix (its first four numbers), or null when it gives none that maps the plane.
    private static double[]? Matrix(Dictionary<int, double[]> dict) => dict.TryGetValue(1207, out var m) && m.Length >= 4 && m[0] * m[3] != 0 ? m : null;

    // Charstring units to font units by a font's matrix, then the matrix over it (either may be absent).
    private static (float X, float Skew, float Y) Scale(double[]? own, double[]? over, int unitsPerEm)
    {
        double[] m = own ?? over ?? [0.001, 0, 0, 0.001];
        if (own is not null && over is not null)
        {
            m = [own[0] * over[0], 0, own[2] * over[0] + own[3] * over[2], own[3] * over[3]];
        }

        return ((float)(m[0] * unitsPerEm), (float)(m[2] * unitsPerEm), (float)(m[3] * unitsPerEm));
    }

    /// <summary>Each glyph's name: ".notdef", then the charset's strings, or a CID-keyed font's "cid" and five digits.</summary>
    public string[] GlyphNames()
    {
        var charset = Charset();
        var names = new string[Count];
        for (int g = 0; g < names.Length; g++)
        {
            names[g] = g == 0 ? ".notdef" : CidKeyed ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"cid{charset[g]:D5}") : String(charset[g]);
        }

        return names;
    }

    /// <summary>The number of charstrings.</summary>
    public int Count => _charStrings.Count;

    /// <summary>Whether the font is CID-keyed (its charset gives CIDs, not names).</summary>
    public bool CidKeyed => _top.ContainsKey(1230);

    /// <summary>The font's name (the first of the Name INDEX), or null.</summary>
    public string? FontName => _names.Count > 0 ? Latin1(Item(_names, 0)) : null;

    /// <summary>A Top DICT entry's operands (12 x as 1200 + x), or null.</summary>
    public double[]? Top(int op) => _top.TryGetValue(op, out var value) ? value : null;

    /// <summary>The string a SID names: one of the 391 standard strings, else the String INDEX's.</summary>
    public string String(int sid)
    {
        if ((uint)sid < (uint)PostScriptFontTables.StandardStrings.Length)
        {
            return PostScriptFontTables.StandardStrings[sid];
        }

        int i = sid - PostScriptFontTables.StandardStrings.Length;
        return i < _strings.Count ? Latin1(Item(_strings, i)) : $"sid{sid}";
    }

    /// <summary>
    /// The charset: each glyph's SID (a name-keyed font) or CID (a CID-keyed one), glyph 0 the .notdef; the predefined
    /// charsets: ISOAdobe (0) the SIDs in order, Expert (1) and Expert Subset (2) their lists (a glyph past one: SID 0).
    /// </summary>
    public int[] Charset()
    {
        var t = _data.Span;
        int count = _charStrings.Count;
        var ids = new int[count];
        int at = _top.TryGetValue(15, out var c) && c.Length > 0 ? (int)c[0] : 0;
        if (at <= 2)
        {
            ReadOnlySpan<ushort> expert = at == 1 ? PostScriptFontTables.ExpertCharset : PostScriptFontTables.ExpertSubsetCharset;
            for (int g = 0; g < count; g++)
            {
                ids[g] = at == 0 ? g : g < expert.Length ? expert[g] : 0;
            }

            return ids;
        }

        int format = (uint)at < (uint)t.Length ? t[at] : -1, glyph = 1, i = at + 1;
        while (glyph < count && i < t.Length)
        {
            if (format == 0)
            {
                ids[glyph++] = Bytes(t, i, 2);
                i += 2;
            }
            else if (format is 1 or 2)
            {
                int first = Bytes(t, i, 2), left = format == 1 ? Bytes(t, i + 2, 1) : Bytes(t, i + 2, 2);
                i += format == 1 ? 3 : 4;
                for (int k = 0; k <= left && glyph < count; k++)
                {
                    ids[glyph++] = first + k;
                }
            }
            else
            {
                break;
            }
        }

        return ids;
    }

    /// <summary>Whether the built-in encoding is the predefined Expert encoding (Top DICT Encoding 1).</summary>
    public bool ExpertEncoded => _top.TryGetValue(16, out var e) && e.Length > 0 && e[0] == 1;

    /// <summary>
    /// The built-in encoding as a glyph a code (0: none), or null for a predefined one (the standard encoding, 0, or the
    /// Expert encoding, 1: <see cref="ExpertEncoded"/>; their names are the glyphs' by the charset): a custom encoding's
    /// codes (formats 0 and 1) and its supplements.
    /// </summary>
    public int[]? Encoding(int[] charset)
    {
        var t = _data.Span;
        int at = _top.TryGetValue(16, out var e) && e.Length > 0 ? (int)e[0] : 0;
        if (at <= 1 || (uint)at >= (uint)t.Length)
        {
            return null;
        }

        var glyphs = new int[256];
        int format = t[at], i = at + 1;
        if ((format & 0x7F) == 0)
        {
            int n = Bytes(t, i, 1);
            for (int k = 0; k < n; k++)
            {
                int code = Bytes(t, i + 1 + k, 1);
                glyphs[code] = k + 1;
            }

            i += 1 + n;
        }
        else if ((format & 0x7F) == 1)
        {
            int ranges = Bytes(t, i, 1), glyph = 1;
            for (int r = 0; r < ranges; r++)
            {
                int first = Bytes(t, i + 1 + 2 * r, 1), left = Bytes(t, i + 2 + 2 * r, 1);
                for (int k = 0; k <= left && first + k < 256; k++)
                {
                    glyphs[first + k] = glyph++;
                }
            }

            i += 1 + 2 * ranges;
        }

        if ((format & 0x80) != 0)
        {
            int sups = Bytes(t, i, 1);
            for (int k = 0; k < sups; k++)
            {
                int code = Bytes(t, i + 1 + 3 * k, 1), sid = Bytes(t, i + 2 + 3 * k, 2);
                int glyph = Array.IndexOf(charset, sid);
                if (glyph > 0)
                {
                    glyphs[code] = glyph;
                }
            }
        }

        return glyphs;
    }

    /// <summary>A glyph's advance in font units: its charstring's width (from the nominal width), else the default width.</summary>
    public float Width(int glyph)
    {
        if ((uint)glyph >= (uint)_charStrings.Count)
        {
            return 0;
        }

        var (start, end) = Item((_charStrings.Offset, _charStrings.Count, _charStrings.OffSize, _charStrings.DataStart, 0), glyph);
        int fd = _fdSelect is { } select && glyph < select.Length ? select[glyph] : 0;
        var local = _localSubrs[Math.Min(fd, _localSubrs.Length - 1)];
        var state = new State();
        Run(start, end, local, new PathBuilder((1f, 0f, 1f)), ref state, 0);
        var (defaultWidth, nominalWidth) = Widths(fd);
        return (float)((state.HasWidth ? nominalWidth + state.Width : defaultWidth) * _scales[Math.Min(fd, _scales.Length - 1)].X);
    }

    // The Private DICT's defaultWidthX and nominalWidthX (font DICT `fd` of a CID-keyed font).
    private (double Default, double Nominal) Widths(int fd)
    {
        var dict = _top;
        if (CidKeyed && _top.TryGetValue(1236, out var fdArray) && fdArray.Length > 0)
        {
            var index = Index((int)fdArray[0]);
            if (fd < index.Count)
            {
                var (s, e) = Item(index, fd);
                dict = Dict(s, e);
            }
        }

        if (!dict.TryGetValue(18, out var priv) || priv.Length < 2)
        {
            return (0, 0);
        }

        var p = Dict((int)priv[1], (int)priv[1] + (int)priv[0]);
        return (p.TryGetValue(20, out var d) && d.Length > 0 ? d[0] : 0, p.TryGetValue(21, out var n) && n.Length > 0 ? n[0] : 0);
    }

    private string Latin1((int Start, int End) item)
    {
        var t = _data.Span;
        int start = Math.Clamp(item.Start, 0, t.Length), end = Math.Clamp(item.End, start, t.Length);
        return System.Text.Encoding.Latin1.GetString(t[start..end]);
    }

    /// <summary>A glyph's outline (empty for a glyph out of range or with no path).</summary>
    public GlyphOutline Outline(int glyph)
    {
        if ((uint)glyph >= (uint)_charStrings.Count)
        {
            return GlyphOutline.Empty;
        }

        var (start, end) = Item((_charStrings.Offset, _charStrings.Count, _charStrings.OffSize, _charStrings.DataStart, 0), glyph);
        int fd = _fdSelect is { } select && glyph < select.Length ? select[glyph] : 0;
        var local = _localSubrs[Math.Min(fd, _localSubrs.Length - 1)];
        var path = new PathBuilder(_scales[Math.Min(fd, _scales.Length - 1)]);
        var state = new State();
        Run(start, end, local, path, ref state, 0);
        path.Close();
        return path.Build();
    }

    // ---------------------------------------------------------------- the table's structures

    private (int Offset, int Count, int OffSize, int DataStart, int End) Index(int at)
    {
        var t = _data.Span;
        int count = Bytes(t, at, 2);
        if (count == 0)
        {
            return (at, 0, 1, at + 2, at + 2);
        }

        int offSize = t[at + 2];
        int dataStart = at + 3 + (count + 1) * offSize - 1;
        int last = Bytes(t, at + 3 + count * offSize, offSize);
        return (at, count, offSize, dataStart, dataStart + last);
    }

    private (int Start, int End) Item((int Offset, int Count, int OffSize, int DataStart, int End) index, int i)
    {
        var t = _data.Span;
        int a = Bytes(t, index.Offset + 3 + i * index.OffSize, index.OffSize), b = Bytes(t, index.Offset + 3 + (i + 1) * index.OffSize, index.OffSize);
        return (index.DataStart + a, index.DataStart + b);
    }

    private static int Bytes(ReadOnlySpan<byte> t, int at, int size)
    {
        int v = 0;
        for (int k = 0; k < size; k++)
        {
            v = v << 8 | ((uint)(at + k) < (uint)t.Length ? t[at + k] : 0);
        }

        return v;
    }

    // A DICT's operators (12 x as 1200 + x) and their operands.
    private Dictionary<int, double[]> Dict(int start, int end)
    {
        var t = _data.Span;
        var dict = new Dictionary<int, double[]>();
        var operands = new List<double>();
        for (int i = start; i < end && i < t.Length;)
        {
            int b0 = t[i];
            if (b0 <= 21)
            {
                int op = b0 == 12 ? 1200 + t[i + 1] : b0;
                i += b0 == 12 ? 2 : 1;
                dict[op] = [.. operands];
                operands.Clear();
            }
            else if (b0 == 28)
            {
                operands.Add((short)(t[i + 1] << 8 | t[i + 2]));
                i += 3;
            }
            else if (b0 == 29)
            {
                operands.Add(t[i + 1] << 24 | t[i + 2] << 16 | t[i + 3] << 8 | t[i + 4]);
                i += 5;
            }
            else if (b0 == 30)
            {
                operands.Add(Real(t, ref i));
            }
            else if (b0 >= 32 && b0 <= 246)
            {
                operands.Add(b0 - 139);
                i++;
            }
            else if (b0 >= 247 && b0 <= 250)
            {
                operands.Add((b0 - 247) * 256 + t[i + 1] + 108);
                i += 2;
            }
            else if (b0 >= 251 && b0 <= 254)
            {
                operands.Add(-(b0 - 251) * 256 - t[i + 1] - 108);
                i += 2;
            }
            else
            {
                i++;
            }
        }

        return dict;
    }

    // A DICT real number: nibbles of digits, point, exponent and sign, ending at nibble 0xF.
    private static double Real(ReadOnlySpan<byte> t, ref int i)
    {
        i++;
        var text = new System.Text.StringBuilder();
        while (i < t.Length)
        {
            int b = t[i++];
            foreach (int nibble in (int[])[b >> 4, b & 0xF])
            {
                switch (nibble)
                {
                    case <= 9:
                        text.Append((char)('0' + nibble));
                        break;
                    case 0xA:
                        text.Append('.');
                        break;
                    case 0xB:
                        text.Append('E');
                        break;
                    case 0xC:
                        text.Append("E-");
                        break;
                    case 0xE:
                        text.Append('-');
                        break;
                    case 0xF:
                        return double.TryParse(text.ToString(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double v) ? v : 0;
                }
            }
        }

        return 0;
    }

    private (int, int, int, int) LocalSubrs(Dictionary<int, double[]> fontDict)
    {
        if (!fontDict.TryGetValue(18, out var priv) || priv.Length < 2)
        {
            return (0, 0, 1, 0);
        }

        int size = (int)priv[0], offset = (int)priv[1];
        var p = Dict(offset, offset + size);
        if (!p.TryGetValue(19, out var subrs))
        {
            return (0, 0, 1, 0);
        }

        var index = Index(offset + (int)subrs[0]);
        return (index.Offset, index.Count, index.OffSize, index.DataStart);
    }

    private byte[] FdSelect(int at, int glyphs)
    {
        var t = _data.Span;
        var select = new byte[glyphs];
        int format = t[at];
        if (format == 0)
        {
            for (int g = 0; g < glyphs; g++)
            {
                select[g] = t[at + 1 + g];
            }
        }
        else if (format == 3)
        {
            int ranges = Bytes(t, at + 1, 2);
            for (int r = 0; r < ranges; r++)
            {
                int first = Bytes(t, at + 3 + 3 * r, 2), fd = t[at + 3 + 3 * r + 2], next = Bytes(t, at + 3 + 3 * (r + 1), 2);
                for (int g = first; g < next && g < glyphs; g++)
                {
                    select[g] = (byte)fd;
                }
            }
        }

        return select;
    }

    private static int Bias(int count) => count < 1240 ? 107 : count < 33900 ? 1131 : 32768;

    // ---------------------------------------------------------------- Type 2 charstrings

    private struct State
    {
        public float[] Stack;
        public int Top;
        public int Stems;
        public bool WidthTaken;
        public bool Ended;
        public bool HasWidth;
        public float Width;
        public float[]? Kept;                                                    // what put stored, for get
        public bool Part;                                                        // a glyph drawn as part of an accented letter
    }

    // Runs the charstring [start, end); returns false when it ended (endchar).
    private void Run(int start, int end, (int Offset, int Count, int OffSize, int DataStart) local, PathBuilder path, ref State s, int depth)
    {
        s.Stack ??= new float[MaxStack];
        var t = _data.Span;
        int i = start;
        while (i < end && !s.Ended)
        {
            int b0 = t[i];
            if (b0 >= 32 || b0 == 28)
            {
                float v;
                if (b0 == 28)
                {
                    v = (short)(t[i + 1] << 8 | t[i + 2]);
                    i += 3;
                }
                else if (b0 <= 246)
                {
                    v = b0 - 139;
                    i++;
                }
                else if (b0 <= 250)
                {
                    v = (b0 - 247) * 256 + t[i + 1] + 108;
                    i += 2;
                }
                else if (b0 <= 254)
                {
                    v = -(b0 - 251) * 256 - t[i + 1] - 108;
                    i += 2;
                }
                else
                {
                    v = (t[i + 1] << 24 | t[i + 2] << 16 | t[i + 3] << 8 | t[i + 4]) / 65536f;
                    i += 5;
                }

                if (s.Top < MaxStack)
                {
                    s.Stack[s.Top++] = v;
                }

                continue;
            }

            i++;
            var a = s.Stack;
            int n = s.Top;
            switch (b0)
            {
                case 1 or 3 or 18 or 23:                                         // hstem, vstem, hstemhm, vstemhm
                    TakeWidth(ref s, n % 2 == 1);
                    s.Stems += s.Top / 2;
                    s.Top = 0;
                    break;
                case 19 or 20:                                                   // hintmask, cntrmask (stems before it are vstems)
                    TakeWidth(ref s, n % 2 == 1);
                    s.Stems += s.Top / 2;
                    s.Top = 0;
                    i += (s.Stems + 7) / 8;
                    break;
                case 21:                                                         // rmoveto
                {
                    int o = TakeWidth(ref s, n > 2);
                    path.MoveBy(a[o], a[o + 1]);
                    s.Top = 0;
                    break;
                }

                case 22:                                                         // hmoveto
                {
                    int o = TakeWidth(ref s, n > 1);
                    path.MoveBy(a[o], 0);
                    s.Top = 0;
                    break;
                }

                case 4:                                                          // vmoveto
                {
                    int o = TakeWidth(ref s, n > 1);
                    path.MoveBy(0, a[o]);
                    s.Top = 0;
                    break;
                }

                case 5:                                                          // rlineto
                    for (int k = 0; k + 1 < n; k += 2)
                    {
                        path.LineBy(a[k], a[k + 1]);
                    }

                    s.Top = 0;
                    break;
                case 6 or 7:                                                     // hlineto, vlineto: alternating
                {
                    bool horizontal = b0 == 6;
                    for (int k = 0; k < n; k++, horizontal = !horizontal)
                    {
                        if (horizontal)
                        {
                            path.LineBy(a[k], 0);
                        }
                        else
                        {
                            path.LineBy(0, a[k]);
                        }
                    }

                    s.Top = 0;
                    break;
                }

                case 8:                                                          // rrcurveto
                    for (int k = 0; k + 5 < n; k += 6)
                    {
                        path.CurveBy(a[k], a[k + 1], a[k + 2], a[k + 3], a[k + 4], a[k + 5]);
                    }

                    s.Top = 0;
                    break;
                case 24:                                                         // rcurveline
                {
                    int k = 0;
                    for (; k + 5 < n - 2; k += 6)
                    {
                        path.CurveBy(a[k], a[k + 1], a[k + 2], a[k + 3], a[k + 4], a[k + 5]);
                    }

                    path.LineBy(a[k], a[k + 1]);
                    s.Top = 0;
                    break;
                }

                case 25:                                                         // rlinecurve
                {
                    int k = 0;
                    for (; k + 1 < n - 6; k += 2)
                    {
                        path.LineBy(a[k], a[k + 1]);
                    }

                    path.CurveBy(a[k], a[k + 1], a[k + 2], a[k + 3], a[k + 4], a[k + 5]);
                    s.Top = 0;
                    break;
                }

                case 26:                                                         // vvcurveto
                {
                    int k = 0;
                    float dx1 = 0;
                    if (n % 4 == 1)
                    {
                        dx1 = a[0];
                        k = 1;
                    }

                    for (; k + 3 < n; k += 4)
                    {
                        path.CurveBy(dx1, a[k], a[k + 1], a[k + 2], 0, a[k + 3]);
                        dx1 = 0;
                    }

                    s.Top = 0;
                    break;
                }

                case 27:                                                         // hhcurveto
                {
                    int k = 0;
                    float dy1 = 0;
                    if (n % 4 == 1)
                    {
                        dy1 = a[0];
                        k = 1;
                    }

                    for (; k + 3 < n; k += 4)
                    {
                        path.CurveBy(a[k], dy1, a[k + 1], a[k + 2], a[k + 3], 0);
                        dy1 = 0;
                    }

                    s.Top = 0;
                    break;
                }

                case 30 or 31:                                                   // vhcurveto, hvcurveto: alternating, a last delta at the end
                {
                    bool horizontal = b0 == 31;
                    for (int k = 0; k + 3 < n; k += 4, horizontal = !horizontal)
                    {
                        bool last = k + 4 == n - 1;
                        float extra = last ? a[k + 4] : 0;
                        if (horizontal)
                        {
                            path.CurveBy(a[k], 0, a[k + 1], a[k + 2], extra, a[k + 3]);
                        }
                        else
                        {
                            path.CurveBy(0, a[k], a[k + 1], a[k + 2], a[k + 3], extra);
                        }
                    }

                    s.Top = 0;
                    break;
                }

                case 10 or 29:                                                   // callsubr, callgsubr
                {
                    if (n == 0 || depth >= MaxCallDepth)
                    {
                        s.Top = 0;
                        break;
                    }

                    var subrs = b0 == 10 ? local : _globalSubrs;
                    int index = (int)a[--s.Top] + Bias(subrs.Count);
                    if ((uint)index < (uint)subrs.Count)
                    {
                        var (ss, se) = Item((subrs.Offset, subrs.Count, subrs.OffSize, subrs.DataStart, 0), index);
                        Run(ss, se, local, path, ref s, depth + 1);
                    }

                    break;
                }

                case 11:                                                         // return
                    return;
                case 14:                                                         // endchar: ends the glyph, or composes an accented letter
                    TakeWidth(ref s, n is 1 or 5);
                    if (s.Top >= 4 && !s.Part)
                    {
                        Accented(a[0], a[1], (int)a[2], (int)a[3], local, path, depth);
                    }

                    s.Top = 0;
                    s.Ended = true;
                    return;
                case 12:
                {
                    int op = t[i++];
                    if (Arithmetic(op, ref s))
                    {
                        break;                                                   // its result stays on the stack
                    }

                    switch (op)
                    {
                        case 35:                                                 // flex
                            path.CurveBy(a[0], a[1], a[2], a[3], a[4], a[5]);
                            path.CurveBy(a[6], a[7], a[8], a[9], a[10], a[11]);
                            break;
                        case 34:                                                 // hflex
                            path.CurveBy(a[0], 0, a[1], a[2], a[3], 0);
                            path.CurveBy(a[4], 0, a[5], -a[2], a[6], 0);
                            break;
                        case 36:                                                 // hflex1
                            path.CurveBy(a[0], a[1], a[2], a[3], a[4], 0);
                            path.CurveBy(a[5], 0, a[6], a[7], a[8], -(a[1] + a[3] + a[7]));
                            break;
                        case 37:                                                 // flex1: the last point by the larger of the two sums
                        {
                            float dx = a[0] + a[2] + a[4] + a[6] + a[8], dy = a[1] + a[3] + a[5] + a[7] + a[9];
                            path.CurveBy(a[0], a[1], a[2], a[3], a[4], a[5]);
                            if (Math.Abs(dx) > Math.Abs(dy))
                            {
                                path.CurveBy(a[6], a[7], a[8], a[9], a[10], -dy);
                            }
                            else
                            {
                                path.CurveBy(a[6], a[7], a[8], a[9], -dx, a[10]);
                            }

                            break;
                        }
                    }

                    s.Top = 0;
                    break;
                }

                default:
                    s.Top = 0;                                                    // a reserved or arithmetic operator: its operands go
                    break;
            }
        }
    }

    // An endchar with four operands (Technical Note #5177, appendix C): the glyph the standard encoding gives `letter`, and
    // the one it gives `accent` moved by (dx, dy).
    private void Accented(float dx, float dy, int letter, int accent, (int Offset, int Count, int OffSize, int DataStart) local, PathBuilder path, int depth)
    {
        if (CidKeyed || depth >= MaxCallDepth)
        {
            return;
        }

        var charset = Charset();
        foreach (var (code, x, y) in (ReadOnlySpan<(int, float, float)>)[(letter, 0f, 0f), (accent, dx, dy)])
        {
            string name = (uint)code < 256 ? PostScriptFontTables.StandardEncoding[code] : ".notdef";
            int glyph = 0;
            for (int g = 1; g < charset.Length && glyph == 0 && name != ".notdef"; g++)
            {
                glyph = string.Equals(String(charset[g]), name, StringComparison.Ordinal) ? g : 0;
            }

            if (glyph > 0)
            {
                var (start, end) = Item((_charStrings.Offset, _charStrings.Count, _charStrings.OffSize, _charStrings.DataStart, 0), glyph);
                var state = new State { Part = true };
                path.From(x, y);
                Run(start, end, local, path, ref state, depth + 1);
                path.Close();
            }
        }
    }

    // The arithmetic, storage and conditional operators (Technical Note #5177, 4.5 to 4.7) on the top of the stack: true
    // when `op` is one of them. A program short of operands leaves the stack as it is.
    private static bool Arithmetic(int op, ref State s)
    {
        int needs = op switch
        {
            3 or 4 or 10 or 11 or 12 or 15 or 20 or 24 or 28 or 30 => 2,          // and or add sub div eq put mul exch roll
            5 or 9 or 14 or 18 or 21 or 26 or 27 or 29 => 1,                      // not abs neg drop get sqrt dup index
            22 => 4,                                                             // ifelse
            23 => 0,                                                             // random
            _ => -1,
        };
        if (needs < 0)
        {
            return false;
        }

        var a = s.Stack;
        int n = s.Top;
        if (n < needs || (op == 23 || op == 27) && n >= MaxStack)
        {
            return true;
        }

        float y = n > 0 ? a[n - 1] : 0, x = n > 1 ? a[n - 2] : 0;
        switch (op)
        {
            case 3 or 4 or 10 or 11 or 12 or 15 or 24:
                a[n - 2] = op switch
                {
                    3 => x != 0 && y != 0 ? 1 : 0,
                    4 => x != 0 || y != 0 ? 1 : 0,
                    10 => x + y,
                    11 => x - y,
                    12 => y != 0 ? x / y : 0,
                    15 => x == y ? 1 : 0,
                    _ => x * y,
                };
                s.Top = n - 1;
                break;
            case 5 or 9 or 14 or 26:
                a[n - 1] = op switch { 5 => y == 0 ? 1 : 0, 9 => MathF.Abs(y), 14 => -y, _ => MathF.Sqrt(MathF.Max(0, y)) };
                break;
            case 18:
                s.Top = n - 1;
                break;
            case 20:
                if ((uint)(int)y < 32)
                {
                    (s.Kept ??= new float[32])[(int)y] = x;
                }

                s.Top = n - 2;
                break;
            case 21:
                a[n - 1] = (uint)(int)y < 32 && s.Kept is { } kept ? kept[(int)y] : 0;
                break;
            case 22:
                a[n - 4] = x <= y ? a[n - 4] : a[n - 3];
                s.Top = n - 3;
                break;
            case 23:
                a[n] = 0.5f;                                                     // any number in (0, 1]: the same every time
                s.Top = n + 1;
                break;
            case 27:
                a[n] = y;
                s.Top = n + 1;
                break;
            case 28:
                (a[n - 2], a[n - 1]) = (y, x);
                break;
            case 29:
                a[n - 1] = a[Math.Clamp(n - 2 - Math.Max(0, (int)y), 0, n - 1)];
                break;
            case 30:
            {
                int count = (int)x, by = (int)y;
                s.Top = n - 2;
                if (count > 0 && count <= s.Top)
                {
                    var rolled = a.AsSpan(s.Top - count, count);
                    int shift = (by % count + count) % count;
                    var copy = rolled.ToArray();
                    for (int k = 0; k < count; k++)
                    {
                        rolled[(k + shift) % count] = copy[k];
                    }
                }

                break;
            }
        }

        return true;
    }

    // The first stack-clearing operator may carry the advance width first: skip it.
    private static int TakeWidth(ref State s, bool hasWidth)
    {
        if (s.WidthTaken)
        {
            return 0;
        }

        s.WidthTaken = true;
        if (!hasWidth)
        {
            return 0;
        }

        (s.HasWidth, s.Width) = (true, s.Stack[0]);
        Array.Copy(s.Stack, 1, s.Stack, 0, s.Top - 1);
        s.Top--;
        return 0;
    }

    // Relative path commands to an outline in font units.
    private sealed class PathBuilder((float X, float Skew, float Y) scale)
    {
        private readonly List<OutlineVerb> _verbs = [];
        private readonly List<float> _points = [];
        private float _x, _y;
        private bool _open;

        /// <summary>Starts a part at (<paramref name="x"/>, <paramref name="y"/>), in charstring units.</summary>
        public void From(float x, float y)
        {
            Close();
            (_x, _y) = (x, y);
        }

        public void MoveBy(float dx, float dy)
        {
            Close();
            _x += dx;
            _y += dy;
            _verbs.Add(OutlineVerb.Move);
            Add(_x, _y);
            _open = true;
        }

        public void LineBy(float dx, float dy)
        {
            _x += dx;
            _y += dy;
            Open(dx, dy);
            _verbs.Add(OutlineVerb.Line);
            Add(_x, _y);
        }

        public void CurveBy(float dx1, float dy1, float dx2, float dy2, float dx3, float dy3)
        {
            float x1 = _x + dx1, y1 = _y + dy1, x2 = x1 + dx2, y2 = y1 + dy2;
            Open(0, 0);
            _x = x2 + dx3;
            _y = y2 + dy3;
            _verbs.Add(OutlineVerb.Cubic);
            Add(x1, y1);
            Add(x2, y2);
            Add(_x, _y);
        }

        // A path drawn with no move before it starts where the pen was: `dx`, `dy` back from where it is now.
        private void Open(float dx, float dy)
        {
            if (!_open)
            {
                _verbs.Add(OutlineVerb.Move);
                Add(_x - dx, _y - dy);
                _open = true;
            }
        }

        private void Add(float x, float y)
        {
            _points.Add(scale.Skew == 0f ? x * scale.X : x * scale.X + y * scale.Skew);
            _points.Add(y * scale.Y);
        }

        public void Close()
        {
            if (_open)
            {
                _verbs.Add(OutlineVerb.Close);
                _open = false;
            }
        }

        public GlyphOutline Build() => _verbs.Count == 0 ? GlyphOutline.Empty : new GlyphOutline([.. _verbs], [.. _points]);
    }
}
