// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// "document" (<see cref="DocumentFontSources.Document"/>): a font a page does not embed, or whose program is damaged, is
/// often embedded elsewhere in the same document: by another page, a form or an annotation, whole or as another subset. The
/// font of the same name and style is taken, else one of the same family, weight and slant under another name, and of each
/// only the characters that are certain (<see cref="EmbeddedFace"/>). The document's other fonts are looked at once a font
/// without a face is asked for, and a program is read only when its font's name fits and those before it lack a character.
/// </summary>
internal sealed class DocumentOwnFontSource : IDocumentFontSource
{
    // What each font without a face has elsewhere in its document (a document's fonts live as long as the document).
    private static readonly ConditionalWeakTable<DocumentFont, Lazy<EmbeddedFace?>[]> Known = [];

    public string Name => DocumentFontSources.Document;

    public string Summary => "the same font embedded elsewhere in the document, for the characters whose widths the document confirms";

    public string? Place(DocumentDrawOptions options) => "the document's other fonts";

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Text.Length == 0 || request.DocumentFonts is not { } fonts || request.Font.BareName.Length == 0)
        {
            return null;                                                       // glyph ids are a subset's own: only its characters say what they are
        }

        if (!Known.TryGetValue(request.Font, out var candidates))
        {
            candidates = Known.GetValue(request.Font, font => Candidates(font, fonts()));
        }

        EmbeddedFace? best = null;
        int most = 0;
        foreach (var candidate in candidates)
        {
            if (candidate.Value is not { } face)
            {
                continue;                                                      // named alike, with no program that can be read
            }

            int has = 0, asked = 0;
            foreach (var rune in request.Text.EnumerateRunes())
            {
                if (!Rune.IsWhiteSpace(rune) && !Rune.IsControl(rune) && !UnicodeText.IsDefaultIgnorable(rune.Value))
                {
                    asked++;
                    has += face.Glyph(rune.Value) > 0 ? 1 : 0;
                }
            }

            if (has > most)
            {
                (best, most) = (face, has);
                if (has == asked)
                {
                    break;
                }
            }
        }

        return best is null ? null : new DocumentStandIn(best, SameFont: true);
    }

    // The document's fonts of the same name and style, then those of its family, weight and slant, in the document's order.
    private static Lazy<EmbeddedFace?>[] Candidates(DocumentFont font, IReadOnlyList<DocumentFont> all)
    {
        var name = FontNameParts.Of(font.Name);
        var style = Style(font, name);
        var widths = new Lazy<Dictionary<int, float>>(() => Widths(font), LazyThreadSafetyMode.ExecutionAndPublication);
        List<Lazy<EmbeddedFace?>> same = [], alike = [];
        foreach (var other in all)
        {
            if (!other.Embedded || ReferenceEquals(other, font))
            {
                continue;
            }

            var candidate = FontNameParts.Of(other.Name);
            if (candidate.Family == name.Family && Style(other, candidate) == style)
            {
                (candidate.Key == name.Key ? same : alike).Add(new Lazy<EmbeddedFace?>(
                    () => other.MappedFace() is { } mapped ? new EmbeddedFace(mapped, other.Face!, widths.Value) : null, LazyThreadSafetyMode.ExecutionAndPublication));
            }
        }

        return [.. same, .. alike];

        static (bool Bold, bool Italic) Style(DocumentFont of, FontNameParts named) => (named.Bold || of.Weight >= 600, named.Italic || of.Italic);
    }

    // The width the document gives each character of the font, in ems; NaN for one with glyphs of several widths, whose
    // shape its character does not tell.
    private static Dictionary<int, float> Widths(DocumentFont font)
    {
        var widths = new Dictionary<int, float>();
        foreach (var (_, text, advance) in font.Glyphs)
        {
            if (advance > 0f && text.Length > 0 && Rune.TryGetRuneAt(text, 0, out var rune) && rune.Utf16SequenceLength == text.Length
                && !widths.TryAdd(rune.Value, advance) && !(MathF.Abs(widths[rune.Value] - advance) <= EmbeddedFace.Tolerance))
            {
                widths[rune.Value] = float.NaN;
            }
        }

        return widths;
    }
}

/// <summary>
/// A document's embedded face, standing in for the same font without one, with only the characters whose shape is certain.
/// The program must draw something for the character, its glyph be as wide as the document says the character is in the font
/// it stands for, and its own character map must not name another glyph. Where that map does not know the character (a
/// subset often has none), the document's word for it is taken only when the two fonts' widths agree throughout, and never
/// for a digit, whose widths tell nothing (a document may show digits of another script). A letter that joins, or a mark,
/// has a shape for each place, which its character does not tell: left out.
/// </summary>
internal sealed class EmbeddedFace(IFontFace mapped, IFontFace program, IReadOnlyDictionary<int, float> widths) : IFontFace
{
    /// <summary>How far two widths of one glyph may be apart, in ems: they are written in thousandths.</summary>
    public const float Tolerance = 0.003f;

    // How many characters both fonts must give a width of for the widths to say they are the same font.
    private const int FewestAlike = 4;

    private readonly ConcurrentDictionary<int, int> _certain = new();
    private readonly Lazy<bool> _alike = new(() => Alike(mapped, widths), LazyThreadSafetyMode.ExecutionAndPublication);

    public string Family => mapped.Family;

    public string Style => mapped.Style;

    public string Format => mapped.Format;

    public FontMetrics Metrics => mapped.Metrics;

    public int GlyphCount => mapped.GlyphCount;

    public int Glyph(int codePoint) => _certain.TryGetValue(codePoint, out int glyph) ? glyph : _certain.GetOrAdd(codePoint, Certain(codePoint));

    public int Advance(int glyph) => mapped.Advance(glyph);

    public GlyphOutline Outline(int glyph) => mapped.Outline(glyph);

    public ReadOnlyMemory<byte> Table(string tag) => mapped.Table(tag);

    private int Certain(int codePoint)
    {
        int glyph = mapped.Glyph(codePoint);
        if (glyph <= 0 || !Rune.IsValid(codePoint) || UnicodeText.IsMark(codePoint) || UnicodeText.Joining(codePoint) != JoiningType.U
            || !widths.TryGetValue(codePoint, out float width) || !(MathF.Abs(Ems(mapped, glyph) - width) <= Tolerance))
        {
            return 0;
        }

        int own = program.Glyph(codePoint);
        bool sure = own > 0 ? own == glyph : Rune.GetUnicodeCategory(new Rune(codePoint)) != UnicodeCategory.DecimalDigitNumber && _alike.Value;
        return sure && !mapped.Outline(glyph).Verbs.IsEmpty ? glyph : 0;
    }

    private static float Ems(IFontFace face, int glyph) => face.Advance(glyph) / (float)(face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000);

    // Whether the characters both fonts have are as wide in one as in the other (all but one in twenty), not all of one width.
    private static bool Alike(IFontFace mapped, IReadOnlyDictionary<int, float> widths)
    {
        int compared = 0, same = 0;
        float least = float.PositiveInfinity, most = 0f;
        foreach (var (codePoint, width) in widths)
        {
            if (float.IsNaN(width) || mapped.Glyph(codePoint) is not (> 0 and var glyph))
            {
                continue;
            }

            compared++;
            if (MathF.Abs(Ems(mapped, glyph) - width) <= Tolerance)
            {
                same++;
                (least, most) = (MathF.Min(least, width), MathF.Max(most, width));
            }
        }

        return compared >= FewestAlike && 20 * same >= 19 * compared && most - least > Tolerance;
    }
}

/// <summary>
/// "folders" and "machine" (<see cref="DocumentFontSources.Folders"/>, <see cref="DocumentFontSources.Machine"/>): what the
/// options' matcher finds in the folder given, or among this machine's fonts where the options allow them.
/// </summary>
internal sealed class MatchedFontSource(bool machine) : IDocumentFontSource
{
    public string Name => machine ? DocumentFontSources.Machine : DocumentFontSources.Folders;

    public string Summary => machine ? "this machine's fonts, by the matcher, where MachineFonts allows them" : "the folder of fonts given, by the matcher";

    public string? Place(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Folders(options).Count == 0 ? null : machine ? "this machine's fonts" : options.Fonts;
    }

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var folders = Folders(request.Options);
        return folders.Count == 0 ? null : DocumentFontMatchers.Get(request.Options.FontMatcher).Match(new DocumentStandInRequest(request.Font, request.Text, folders));
    }

    public IReadOnlyList<string> Unread(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Folders(options) is { Count: > 0 } folders ? DocumentFontMatchers.Get(options.FontMatcher).Unread(folders) : [];
    }

    private IReadOnlyList<string> Folders(DocumentDrawOptions options) =>
        machine ? options.MachineFonts ? DocumentFontMatchers.MachineFolders : [] : options.Fonts is { Length: > 0 } given ? [given] : [];
}
