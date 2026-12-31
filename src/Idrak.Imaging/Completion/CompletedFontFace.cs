// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;

namespace Idrak.Imaging.Completion;

/// <summary>A glyph added to a face: its outline as a TrueType font holds it, its advance and its name.</summary>
internal readonly record struct AddedGlyph(GlyphOutline Outline, int Advance, string Name);

/// <summary>
/// A face with characters and glyphs added: its own glyphs keep their ids, outlines and advances, the added ones come
/// after them; its characters answer as before but for those given here; GSUB, GDEF and GPOS are those given (null: its
/// own); every other table is its own. The TrueType writer writes it with the inner face's glyph records as they are.
/// </summary>
internal sealed class CompletedFontFace(IFontFace inner, FrozenDictionary<int, int> characters, IReadOnlyList<AddedGlyph> added,
    byte[]? gsub, byte[]? gdef, byte[]? gpos) : IFontFace
{
    private readonly FrozenDictionary<int, int> _characters = characters;

    private readonly int _own = inner.GlyphCount;

    public CompletedFontFace(IFontFace inner, IReadOnlyDictionary<int, int> characters, IReadOnlyList<AddedGlyph> added)
        : this(inner, characters.ToFrozenDictionary(), added, null, null, null)
    {
    }

    /// <summary>The face with these layout tables (null: the inner face's).</summary>
    public CompletedFontFace With(byte[]? substitutions, byte[]? definitions, byte[]? positions) =>
        new(inner, _characters, added, substitutions, definitions, positions) { Missing = Missing };

    /// <summary>The missing glyph (glyph 0) drawn for a face that has none, or null.</summary>
    public AddedGlyph? Missing { get; init; }

    /// <summary>The face completed.</summary>
    public IFontFace Inner => inner;

    /// <summary>The characters given here and the inner face's.</summary>
    public IReadOnlyList<int>? Characters => _listed ?? (inner.Characters is { } own ? _listed = [.. own.Union(_characters.Keys).Order()] : null);

    private int[]? _listed;

    public string Family => inner.Family;

    public string Style => inner.Style;

    public string Format => inner.Format;

    public FontMetrics Metrics => inner.Metrics;

    public int GlyphCount => _own + added.Count;

    public int Glyph(int codePoint) => _characters.TryGetValue(codePoint, out int glyph) ? glyph : inner.Glyph(codePoint);

    public int Advance(int glyph) => glyph == 0 && Missing is { } missing && inner.Advance(0) <= 0 ? missing.Advance : (uint)glyph < (uint)_own ? inner.Advance(glyph) : (uint)(glyph - _own) < (uint)added.Count ? added[glyph - _own].Advance : 0;

    public GlyphOutline Outline(int glyph) =>
        glyph == 0 && Missing is { } missing ? missing.Outline : (uint)glyph < (uint)_own ? inner.Outline(glyph) : (uint)(glyph - _own) < (uint)added.Count ? added[glyph - _own].Outline : GlyphOutline.Empty;

    /// <summary>An added glyph's name, or null for one of the inner face's.</summary>
    public string? NameOf(int glyph) => (uint)(glyph - _own) < (uint)added.Count ? added[glyph - _own].Name : (inner as CompletedFontFace)?.NameOf(glyph);

    public ReadOnlyMemory<byte> Table(string tag) => tag switch
    {
        "GSUB" when gsub is not null => gsub,
        "GDEF" when gdef is not null => gdef,
        "GPOS" when gpos is not null => gpos,
        _ => inner.Table(tag),
    };
}
