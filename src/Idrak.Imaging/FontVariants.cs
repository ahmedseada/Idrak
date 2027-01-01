// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>The styles of a font besides its regular one.</summary>
[Flags]
public enum FontVariant
{
    /// <summary>The font as it is.</summary>
    Regular = 0,

    /// <summary>Its strokes thicker.</summary>
    Bold = 1,

    /// <summary>Its letters leaning to the right.</summary>
    Italic = 2,
}

/// <summary>How a font's bold and italic are made from its regular letters.</summary>
public sealed record FontVariantSettings
{
    private readonly double _bolder = 1.45, _slant = 0.21;

    /// <summary>How thick the strokes of a made bold are, over the font's own (1.45 unless set; 1 to 3).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not within 1 to 3.</exception>
    public double Bolder
    {
        get => _bolder;
        init => _bolder = value is >= 1 and <= 3 ? value : throw new ArgumentOutOfRangeException(nameof(Bolder), value, "How much bolder a made font is goes from 1 to 3.");
    }

    /// <summary>How far a made italic leans: across per unit up, the tangent of the angle (0.21, about 12 degrees, unless set; 0 to 1).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not within 0 to 1.</exception>
    public double Slant
    {
        get => _slant;
        init => _slant = value is >= 0 and <= 1 ? value : throw new ArgumentOutOfRangeException(nameof(Slant), value, "How far a made font leans goes from 0 to 1.");
    }
}

/// <summary>
/// Gives a font the styles it has no file of: its bold, its italic and both, made from its own letters. A made bold has every
/// stroke of the font thicker by the same share of the font's own pen, a made italic leans every letter about the baseline
/// and the places of its marks with them. Characters, widths, joining forms and ligatures are the font's. What is made is a
/// font as any other: text is set in it, and <see cref="Abstraction.Data.FontWriters"/> writes it as a file.
/// </summary>
public static class FontVariants
{
    private static readonly FontVariantSettings Usual = new();

    // One made font for one asked for, so that what is kept by font (glyphs drawn, tables read) is kept once.
    private static readonly ConditionalWeakTable<IFontFace, ConcurrentDictionary<(FontVariant, FontVariantSettings), VariantFontFace>> Made = [];

    /// <summary>What <paramref name="face"/> is already, by its weight and its slant.</summary>
    /// <param name="face">The font.</param>
    public static FontVariant Of(IFontFace face)
    {
        ArgumentNullException.ThrowIfNull(face);
        var os2 = face.Table("OS/2").Span;
        bool leans = FontNameParts.Of($"{face.Family} {face.Style}").Italic || (os2.Length >= 64 && (BinaryPrimitives.ReadUInt16BigEndian(os2[62..]) & 0x201) != 0);
        return (FontLikeness.WeightOf(face) >= 600 ? FontVariant.Bold : 0) | (leans ? FontVariant.Italic : 0);
    }

    /// <summary>
    /// <paramref name="face"/> as <paramref name="variant"/>: the font itself where it is that already, else one made from its
    /// letters, with what it lacks of the two.
    /// </summary>
    /// <param name="face">The font.</param>
    /// <param name="variant">The style wanted.</param>
    /// <param name="settings">How it is made, or null for the usual ways.</param>
    public static IFontFace Make(IFontFace face, FontVariant variant, FontVariantSettings? settings = null)
    {
        ArgumentNullException.ThrowIfNull(face);
        if ((variant & ~(FontVariant.Bold | FontVariant.Italic)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(variant), variant, "A font is made bold, italic or both.");
        }

        var missing = variant & ~Of(face);
        return missing == FontVariant.Regular ? face
            : Made.GetOrCreateValue(face).GetOrAdd((missing, settings ?? Usual), static (key, inner) => new VariantFontFace(inner, key.Item1, key.Item2), face);
    }

    /// <summary>
    /// How thick the strokes of <paramref name="face"/> are on the mean, a share of its size: twice the ink of its letters over
    /// the length of their edges; 0 for a font without letters.
    /// </summary>
    /// <param name="face">The font.</param>
    public static double StrokeOf(IFontFace face)
    {
        ArgumentNullException.ThrowIfNull(face);
        double ink = 0, edges = 0;
        int seen = 0;
        foreach (int letter in face.Characters ?? [.. Enumerable.Range('a', 26), .. Enumerable.Range(0x0620, 43)])
        {
            if (letter <= 0xFFFF && char.IsLetter((char)letter) && face.Glyph(letter) is > 0 and var glyph && GlyphShape.Of(face.Outline(glyph)) is { IsEmpty: false } shape)
            {
                ink += Math.Abs(shape.Area);
                edges += shape.Polygons.Sum(p => p.Select((v, i) => (p[(i + 1) % p.Length] - v).Length).Sum());
                if (++seen == MostSeen)
                {
                    break;
                }
            }
        }

        return edges > 0 && face.Metrics.UnitsPerEm > 0 ? 2 * ink / edges / face.Metrics.UnitsPerEm : 0;
    }

    // As many letters as tell a font's pen.
    private const int MostSeen = 120;
}

/// <summary>A font's bold or italic made from its own letters: outlines thickened and leaned, its tables those of that style.</summary>
internal sealed class VariantFontFace : IFontFace
{
    // A stroke grows no more than this share of the size on each side, however thick the font's pen is; and up and down this
    // much of what it does across: a bold is hardly taller.
    private const double MostGrown = 0.04, Upward = 0.8;

    // Of what an outline is moved out by, strokes gain this much on the mean: less up and down, none at their ends and joins.
    private const double Gained = 0.8;

    private readonly IFontFace _inner;
    private readonly FontVariant _variant;
    private readonly double _grown, _slant;
    private readonly GlyphOutline?[] _outlines;
    private readonly ConcurrentDictionary<string, ReadOnlyMemory<byte>> _tables = new(StringComparer.Ordinal);

    public VariantFontFace(IFontFace inner, FontVariant made, FontVariantSettings settings)
    {
        (_inner, _outlines) = (inner, new GlyphOutline?[inner.GlyphCount]);
        _variant = made | FontVariants.Of(inner);
        _grown = (made & FontVariant.Bold) != 0 ? Math.Min(MostGrown, (settings.Bolder - 1) / 2 * FontVariants.StrokeOf(inner) / Gained) * inner.Metrics.UnitsPerEm : 0;
        _slant = (made & FontVariant.Italic) != 0 ? settings.Slant : 0;
        Style = _variant switch { FontVariant.Bold => "Bold", FontVariant.Italic => "Italic", _ => "Bold Italic" };
    }

    public string Family => _inner.Family;

    public string Style { get; }

    public string Format => _inner.Format;

    public FontMetrics Metrics => _inner.Metrics;

    public int GlyphCount => _inner.GlyphCount;

    public IReadOnlyList<int>? Characters => _inner.Characters;

    /// <summary>The names that are this style's and not the font's own.</summary>
    public IReadOnlyDictionary<FontNameKind, string> Names => new Dictionary<FontNameKind, string>
    {
        [FontNameKind.Style] = Style, [FontNameKind.FullName] = $"{Family} {Style}",
        [FontNameKind.PostScriptName] = string.Concat($"{Family}-{Style}".Where(c => c is > ' ' and < (char)127 and not ('[' or ']' or '(' or ')' or '{' or '}' or '<' or '>' or '/' or '%'))),
    };

    public int Glyph(int codePoint) => _inner.Glyph(codePoint);

    public int Advance(int glyph) => _inner.Advance(glyph);

    public GlyphOutline Outline(int glyph)
    {
        if ((uint)glyph >= (uint)_outlines.Length)
        {
            return GlyphOutline.Empty;
        }

        if (_outlines[glyph] is { } had)
        {
            return had;
        }

        var outline = _inner.Outline(glyph);
        return _outlines[glyph] = outline.IsEmpty ? outline : GlyphShape.Of(outline).Offset(_grown, Upward * _grown).Leaned(_slant).ToOutline();
    }

    public ReadOnlyMemory<byte> Table(string tag) => tag switch
    {
        // The font's own outlines, and the programs and sizes that go with them, are not this one's.
        "glyf" or "loca" or "CFF " or "CFF2" or "gvar" or "fvar" or "avar" or "cvar" or "HVAR" or "MVAR" or "fpgm" or "prep" or "cvt " or "gasp" or "hdmx" or "VDMX" or "LTSH" or "DSIG" => default,
        "OS/2" or "head" or "post" or "GPOS" => _tables.GetOrAdd(tag, Styled),
        _ => _inner.Table(tag),
    };

    private ReadOnlyMemory<byte> Styled(string tag)
    {
        var own = _inner.Table(tag);
        if (own.Length < 46 && tag is "OS/2" or "head" || own.Length < 10)
        {
            return own;
        }

        var table = own.ToArray();
        bool bold = (_variant & FontVariant.Bold) != 0, italic = (_variant & FontVariant.Italic) != 0;
        switch (tag)
        {
            case "OS/2" when table.Length >= 64:
                if (bold)
                {
                    BinaryPrimitives.WriteUInt16BigEndian(table.AsSpan(4), Math.Max((ushort)700, BinaryPrimitives.ReadUInt16BigEndian(table.AsSpan(4))));
                }

                int selection = BinaryPrimitives.ReadUInt16BigEndian(table.AsSpan(62)) & ~0x40;
                BinaryPrimitives.WriteUInt16BigEndian(table.AsSpan(62), (ushort)(selection | (italic ? 0x01 : 0) | (bold ? 0x20 : 0)));
                break;
            case "head":
                BinaryPrimitives.WriteUInt16BigEndian(table.AsSpan(44), (ushort)(BinaryPrimitives.ReadUInt16BigEndian(table.AsSpan(44)) | (bold ? 1 : 0) | (italic ? 2 : 0)));
                break;
            case "post" when _slant > 0:
                BinaryPrimitives.WriteInt32BigEndian(table.AsSpan(4), (int)Math.Round(-Math.Atan(_slant) * 180 / Math.PI * 65536));
                break;
            case "GPOS" when _slant > 0:
                LeanPlaces(table, own);
                break;
        }

        return table;
    }

    // The places marks and joins are attached at lean with the letters: each goes across by how high it is.
    private void LeanPlaces(byte[] table, ReadOnlyMemory<byte> own)
    {
        var t = own.Span;
        var done = new HashSet<int>();
        foreach (var lookup in new LayoutTable(own, positioning: true).Lookups)
        {
            for (int s = 0; s < lookup.Subtables.Length; s++)
            {
                int sub = lookup.Subtables[s], classes = Bytes.U16(t, sub + 6), marks = sub + Bytes.U16(t, sub + 8), targets = sub + Bytes.U16(t, sub + 10);
                switch (lookup.Types[s])
                {
                    case 3:
                        for (int i = 0, count = Bytes.U16(t, sub + 4); i < 2 * count; i++)
                        {
                            Lean(t, sub, sub + 6 + 2 * i);
                        }

                        break;
                    case 4 or 6:
                        Marks(t);
                        for (int i = 0, count = Bytes.U16(t, targets) * classes; i < count; i++)
                        {
                            Lean(t, targets, targets + 2 + 2 * i);
                        }

                        break;
                    case 5:
                        Marks(t);
                        for (int l = 0, count = Bytes.U16(t, targets); l < count; l++)
                        {
                            int attach = targets + Bytes.U16(t, targets + 2 + 2 * l);
                            for (int i = 0, parts = Bytes.U16(t, attach) * classes; i < parts; i++)
                            {
                                Lean(t, attach, attach + 2 + 2 * i);
                            }
                        }

                        break;
                }

                void Marks(ReadOnlySpan<byte> t)
                {
                    for (int i = 0, count = Bytes.U16(t, marks); i < count; i++)
                    {
                        Lean(t, marks, marks + 2 + 4 * i + 2);
                    }
                }
            }
        }

        // The point whose offset from `from` stands at `slot`, moved once however many name it.
        void Lean(ReadOnlySpan<byte> t, int from, int slot)
        {
            int at = from + Bytes.U16(t, slot);
            if (at > from && at + 6 <= t.Length && done.Add(at))
            {
                int x = Bytes.I16(t, at + 2), y = Bytes.I16(t, at + 4);
                BinaryPrimitives.WriteInt16BigEndian(table.AsSpan(at + 2), (short)Math.Clamp((int)Math.Round(x + _slant * y), short.MinValue, short.MaxValue));
            }
        }
    }
}
