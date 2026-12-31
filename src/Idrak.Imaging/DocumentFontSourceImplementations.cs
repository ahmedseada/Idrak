// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// A document's embedded face, standing in for a font without one, with only the characters a source is certain of: what
/// each character's glyph is (0: not given) is asked once and kept.
/// </summary>
internal sealed class EmbeddedFace(IFontFace face, Func<int, int> glyphOf, bool own) : IFontFace
{
    private readonly ConcurrentDictionary<int, int> _glyphs = new();          // those given: a caller may ask for every code there is

    /// <summary>Whether it is the font the document names, or made from it: drawn as it is, never slanted or made bold.</summary>
    public bool Own => own;

    /// <summary>Why it was chosen, for a font that is not the one named (<see cref="DocumentStandIn.Why"/>).</summary>
    public string Why { get; init; } = "";

    /// <summary>What its look is measured by; null for a font that is not to be completed.</summary>
    public Lazy<FontLook>? Look { get; init; }

    /// <summary>The fonts of its family the document embeds, the most like it first, which a letter it lacks may be taken from; null for none.</summary>
    public Func<IReadOnlyList<IFontFace>>? Kin { get; init; }

    /// <summary>The face it is named after, when not its own: the document's for a completed one, whose program may call itself otherwise.</summary>
    public IFontFace? Named { get; init; }

    public string Family => (Named ?? face).Family;

    public string Style => (Named ?? face).Style;

    public string Format => face.Format;

    public FontMetrics Metrics => face.Metrics;

    public int GlyphCount => face.GlyphCount;

    public int Glyph(int codePoint)
    {
        if (!_glyphs.TryGetValue(codePoint, out int glyph) && (glyph = glyphOf(codePoint)) > 0)
        {
            _glyphs.TryAdd(codePoint, glyph);
        }

        return glyph;
    }

    /// <summary>The face's, some of which are not certain and answer 0.</summary>
    public IReadOnlyList<int>? Characters => face.Characters;

    public int Advance(int glyph) => face.Advance(glyph);

    public GlyphOutline Outline(int glyph) => face.Outline(glyph);

    public ReadOnlyMemory<byte> Table(string tag) => face.Table(tag);
}

/// <summary>
/// An embedded font as it is completed: with the characters its own program names, whatever their widths, and its letters
/// that join, which say how it is drawn and are not given for a character; none whose glyph may be another's.
/// </summary>
/// <param name="Face">The font with those characters.</param>
/// <param name="Measurable">How many characters there are to measure by.</param>
internal sealed record FontLook(IFontFace Face, int Measurable);

/// <summary>
/// The fonts a document embeds that can stand in for one it names without a program, each with the characters whose shape
/// is certain, found once a document: the other fonts are listed when a font without a face is first asked for, and a
/// program is read only when its font's turn comes.
/// </summary>
internal sealed class EmbeddedFonts
{
    /// <summary>Where these fonts are, as a drawing's issues say it.</summary>
    public const string Place = "the document's other fonts";

    /// <summary>How far two widths of one glyph may be apart, in ems: they are written in thousandths.</summary>
    public const float Tolerance = 0.003f;

    // How many characters both fonts must give a width of for the widths to say they are the same font.
    private const int FewestAlike = 4;

    // What each font without a face has elsewhere in its document (a document's fonts live as long as the document).
    private static readonly ConditionalWeakTable<DocumentFont, EmbeddedFonts> Known = [];

    // The widths a document gives a font's characters.
    private static readonly ConditionalWeakTable<DocumentFont, IReadOnlyDictionary<int, float>> KnownWidths = [];

    private readonly DocumentFont _font;
    private readonly string _family;
    private readonly (string Kin, DocumentFont Font, Lazy<EmbeddedFace?> Face)[] _others;   // every font the document embeds, the most like it first
    private readonly Lazy<EmbeddedFace?> _fullest;

    private EmbeddedFonts(DocumentFont font, IReadOnlyList<DocumentFont> all)
    {
        _font = font;
        _fullest = new Lazy<EmbeddedFace?>(Fullest, LazyThreadSafetyMode.ExecutionAndPublication);
        var name = FontNameParts.Of(font.Name);
        var style = Style(font, name);
        List<Lazy<EmbeddedFace?>> same = [], alike = [];
        var like = new List<(int Rank, string Why, DocumentFont Font, string Kin)>();
        foreach (var other in all)
        {
            if (!other.Embedded || ReferenceEquals(other, font))
            {
                continue;
            }

            var candidate = FontNameParts.Of(other.Name);
            var its = Style(other, candidate);
            if (candidate.Family == name.Family && its == style)
            {
                (candidate.Key == name.Key ? same : alike).Add(new Lazy<EmbeddedFace?>(() => Same(other), LazyThreadSafetyMode.ExecutionAndPublication));
            }

            bool family = candidate.Family == name.Family;
            string why = !family ? "the most like it" : its == style ? "its family" : "its family in another style";
            like.Add((Unlikeness(font, name, style, other, candidate, its), why, other, candidate.Family));
        }

        SameFont = [.. same, .. alike];
        _others = [.. like.OrderBy(l => l.Rank).Select(l => (l.Kin, l.Font, new Lazy<EmbeddedFace?>(() => Other(l.Font, l.Why, () => KinOf(l.Kin, l.Font)), LazyThreadSafetyMode.ExecutionAndPublication)))];
        _family = name.Family;
        Family = [.. _others.Where(o => o.Kin == _family).Select(o => o.Face)];
        Like = [.. _others.Where(o => o.Kin != _family).Select(o => o.Face)];
    }

    // The letters and digits of the fonts the document embeds of a family, but for one, the most like the font first. (A
    // sign is drawn to the font's own pen and dot nearer than another's is brought to them.)
    private IReadOnlyList<IFontFace> KinOf(string family, DocumentFont? but) =>
        [.. _others.Where(o => o.Kin == family && !ReferenceEquals(o.Font, but)).Select(o => o.Face.Value).OfType<EmbeddedFace>().Select(f => new EmbeddedFace(f, c => Rune.IsLetterOrDigit(new Rune(c)) ? f.Glyph(c) : 0, own: false))];

    /// <summary>The fonts of the same name and style, then those of its family, weight and slant, in the document's order; null for one whose program cannot be read.</summary>
    public Lazy<EmbeddedFace?>[] SameFont { get; }

    /// <summary>The fonts of its family, the style nearest its own first: by their programs' own maps, whatever the widths.</summary>
    public Lazy<EmbeddedFace?>[] Family { get; }

    /// <summary>Every other font the document embeds, the most like it first.</summary>
    public Lazy<EmbeddedFace?>[] Like { get; }

    /// <summary>The one of <see cref="SameFont"/> with the most characters, then with the most to measure its look by; null when none has any.</summary>
    public EmbeddedFace? FullestSame => _fullest.Value;

    /// <summary>The width the document gives a character of the font (<see cref="WidthsOf"/>).</summary>
    public IReadOnlyDictionary<int, float> Widths => WidthsOf(_font);

    /// <summary>The width the document gives a character of <paramref name="font"/>, in ems; NaN for one with glyphs of several widths, whose shape its character does not tell.</summary>
    public static IReadOnlyDictionary<int, float> WidthsOf(DocumentFont font) => KnownWidths.GetValue(font, ReadWidths);

    /// <summary>What the document of <paramref name="request"/>'s font has for it; null for a font without a name, or of no document.</summary>
    public static EmbeddedFonts? Of(DocumentFontRequest request)
    {
        if (request.DocumentFonts is not { } fonts || request.Font.BareName.Length == 0)
        {
            return null;
        }

        return Known.TryGetValue(request.Font, out var known) ? known : Known.GetValue(request.Font, font => new EmbeddedFonts(font, fonts()));
    }

    /// <summary>The first of <paramref name="faces"/> with every character of <paramref name="text"/> that shows, else the one with the most; null when none has any.</summary>
    public static EmbeddedFace? Best(Lazy<EmbeddedFace?>[] faces, string text)
    {
        EmbeddedFace? best = null;
        int most = 0;
        foreach (var candidate in faces)
        {
            if (candidate.Value is not { } face)
            {
                continue;
            }

            var (has, asked) = Count(face, text);
            if (has > most)
            {
                (best, most) = (face, has);
                if (has == asked)
                {
                    break;
                }
            }
        }

        return best;
    }

    /// <summary>
    /// The first of <paramref name="faces"/>, the most like the font first, with half of the characters of <paramref name="text"/>
    /// that show, else the one with the most, else the first there is anything to measure in: one that is to be completed.
    /// </summary>
    public static EmbeddedFace? Likest(Lazy<EmbeddedFace?>[] faces, string text)
    {
        EmbeddedFace? likest = null;
        int most = -1;
        foreach (var candidate in faces)
        {
            if (candidate.Value is not { Look: { } look } face)
            {
                continue;
            }

            var (has, asked) = Count(face, text);
            if (has > most && (has > 0 || look.Value.Measurable > 0))
            {
                (likest, most) = (face, has);
                if (2 * has >= asked)
                {
                    break;
                }
            }
        }

        return likest;
    }

    /// <summary>How many of the characters of <paramref name="text"/> that show a face has, and how many there are.</summary>
    public static (int Has, int Asked) Count(IFontFace face, string text)
    {
        int has = 0, asked = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            if (Shows(rune))
            {
                asked++;
                has += face.Glyph(rune.Value) > 0 ? 1 : 0;
            }
        }

        return (has, asked);
    }

    /// <summary>Whether a character has a look of its own.</summary>
    public static bool Shows(Rune rune) => !Rune.IsWhiteSpace(rune) && !Rune.IsControl(rune) && rune.Value != 0xFFFD && !UnicodeText.IsDefaultIgnorable(rune.Value);

    /// <summary>Whether a character's shape is the same wherever it stands: not a letter that joins, a joined form or a mark, whose place decides it.</summary>
    public static bool OneShape(int codePoint) => Rune.IsValid(codePoint) && !UnicodeText.IsMark(codePoint) && UnicodeText.Joining(codePoint) == JoiningType.U;

    /// <summary>A glyph's width in ems.</summary>
    public static float Ems(IFontFace face, int glyph) => face.Advance(glyph) / (float)(face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000);

    /// <summary>Whether a glyph is as wide as the document says the character is in the font it stands for.</summary>
    public bool AsWide(IFontFace face, int glyph, int codePoint) => AsWide(Widths, face, glyph, codePoint);

    /// <summary>The same, of the document's <paramref name="widths"/>.</summary>
    public static bool AsWide(IReadOnlyDictionary<int, float> widths, IFontFace face, int glyph, int codePoint) => widths.TryGetValue(codePoint, out float width) && MathF.Abs(Ems(face, glyph) - width) <= Tolerance;

    // The same font: a character's glyph draws something, is as wide as the document says the character is, and is not
    // another's by the program's own map. Where that map does not know the character (a subset often has none), the
    // document's word for it is taken only when the two fonts' widths agree throughout, and never for a digit, whose widths
    // tell nothing (a document may show digits of another script).
    private EmbeddedFace? Same(DocumentFont font)
    {
        if (font.MappedFace() is not { } mapped)
        {
            return null;
        }

        var program = font.Face!;
        var alike = new Lazy<bool>(() => Alike(mapped), LazyThreadSafetyMode.ExecutionAndPublication);
        int Certain(int c)
        {
            int glyph = mapped.Glyph(c);
            if (glyph <= 0 || !OneShape(c) || !AsWide(mapped, glyph, c))
            {
                return 0;
            }

            int own = program.Glyph(c);
            bool sure = own > 0 ? own == glyph : Rune.GetUnicodeCategory(new Rune(c)) != UnicodeCategory.DecimalDigitNumber && alike.Value;
            return sure && !mapped.Outline(glyph).Verbs.IsEmpty ? glyph : 0;
        }

        // A completer gives a glyph it finds: of the characters that are not certain, those the program's own map names too.
        int Named(int c) => mapped.Glyph(c) is > 0 and var glyph && program.Glyph(c) == glyph && !mapped.Outline(glyph).Verbs.IsEmpty ? glyph : 0;
        int Seen(int c) => Certain(c) is > 0 and var sure ? sure : OneShape(c) ? Named(c) : mapped.Glyph(c);
        if (LetterShapes.Of(mapped, Named) is { All: false } shapes)
        {
            // Its codes are not the letters they say: right where the missing font's are the same codes, and no letter is made
            // to stand beside them.
            return new EmbeddedFace(mapped, alike.Value ? Certain : c => shapes.Is(c) ? Certain(c) : 0, own: true);
        }

        return new EmbeddedFace(mapped, Certain, own: true) { Kin = () => KinOf(_family, font), Look = new Lazy<FontLook>(() => LookOf(font, mapped, Seen), LazyThreadSafetyMode.ExecutionAndPublication) };
    }

    // How many of the characters the document gives a font, or its program lists, say how it is drawn.
    private static FontLook LookOf(DocumentFont font, IFontFace mapped, Func<int, int> seen)
    {
        var look = new EmbeddedFace(mapped, seen, own: true);
        var characters = mapped.Characters ?? [.. font.Glyphs.Where(g => g.Text.Length > 0).Select(g => Rune.GetRuneAt(g.Text, 0).Value).Distinct()];
        int measurable = 0;
        foreach (int c in characters)
        {
            measurable += Rune.IsValid(c) && Shows(new Rune(c)) && look.Glyph(c) > 0 ? 1 : 0;
        }

        return new FontLook(look, measurable);
    }

    // Another font: its widths say nothing, so only the characters its program's own map names, as the document does, of a
    // font whose letters are letters.
    private static EmbeddedFace? Other(DocumentFont font, string why, Func<IReadOnlyList<IFontFace>> kin)
    {
        if (font.MappedFace() is not { } mapped)
        {
            return null;
        }

        var program = font.Face!;
        int Named(int c) => mapped.Glyph(c) is > 0 and var glyph && OneShape(c) && program.Glyph(c) == glyph && !mapped.Outline(glyph).Verbs.IsEmpty ? glyph : 0;
        var shapes = LetterShapes.Of(mapped, Named);                           // its codes may not be the letters they say
        int Sure(int c) => shapes.Is(c) ? Named(c) : 0;
        int Seen(int c) => OneShape(c) ? Sure(c) : mapped.Glyph(c);
        return new EmbeddedFace(mapped, Sure, own: false) { Why = why, Kin = kin, Look = new Lazy<FontLook>(() => LookOf(font, mapped, Seen), LazyThreadSafetyMode.ExecutionAndPublication) };
    }

    private EmbeddedFace? Fullest()
    {
        EmbeddedFace? fullest = null;
        var most = (Certain: 0, Measurable: 0);
        foreach (var candidate in SameFont)
        {
            if (candidate.Value is { Look: { } look } face && (Certain: Widths.Keys.Count(c => face.Glyph(c) > 0), look.Value.Measurable) is var has && has.CompareTo(most) > 0)
            {
                (fullest, most) = (face, has);
            }
        }

        return fullest;
    }

    private static (bool Bold, bool Italic) Style(DocumentFont of, FontNameParts named) => (named.Bold || of.Weight >= 600, named.Italic || of.Italic);

    // How unlike a font another is: its family first, then its kind (fixed pitch, serifs, handwriting), its slant and weight.
    private static int Unlikeness(DocumentFont font, FontNameParts name, (bool Bold, bool Italic) style, DocumentFont other, FontNameParts its, (bool Bold, bool Italic) itsStyle)
    {
        int group = FontNameParts.WidthGroup(name.Family);
        return (its.Family == name.Family ? 0 : group >= 0 && FontNameParts.WidthGroup(its.Family) == group ? 64 : 128)
               + (other.FixedPitch == font.FixedPitch ? 0 : 32) + (other.Serif == font.Serif ? 0 : 16) + (other.Script == font.Script ? 0 : 8)
               + (itsStyle.Italic == style.Italic ? 0 : 4) + (itsStyle.Bold == style.Bold ? 0 : 2);
    }

    private static IReadOnlyDictionary<int, float> ReadWidths(DocumentFont font)
    {
        var widths = new Dictionary<int, float>();
        foreach (var (_, text, advance) in font.Glyphs)
        {
            if (advance > 0f && text.Length > 0 && Rune.TryGetRuneAt(text, 0, out var rune) && rune.Utf16SequenceLength == text.Length
                && !widths.TryAdd(rune.Value, advance) && !(MathF.Abs(widths[rune.Value] - advance) <= Tolerance))
            {
                widths[rune.Value] = float.NaN;
            }
        }

        return widths;
    }

    // Whether the characters both fonts have are as wide in one as in the other (all but one in twenty), not all of one width.
    private bool Alike(IFontFace mapped)
    {
        int compared = 0, same = 0;
        float least = float.PositiveInfinity, most = 0f;
        foreach (var (codePoint, width) in Widths)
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
/// "document" (<see cref="DocumentFontSources.Document"/>): a font a page does not embed, or whose program is damaged, is
/// often embedded elsewhere in the same document: by another page, a form or an annotation, whole or as another subset. The
/// font of the same name and style is taken, else one of the same family, weight and slant under another name, and of each
/// only the characters that are certain (<see cref="EmbeddedFonts"/>).
/// </summary>
internal sealed class DocumentOwnFontSource : IDocumentFontSource
{
    public string Name => DocumentFontSources.Document;

    public string Summary => "the same font embedded elsewhere in the document, for the characters whose widths the document confirms";

    public string? Place(DocumentDrawOptions options) => EmbeddedFonts.Place;

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        // Glyph ids are a subset's own ("" asks for the font by them): only its characters say what they are.
        return request.Text.Length > 0 && EmbeddedFonts.Of(request) is { } fonts && EmbeddedFonts.Best(fonts.SameFont, request.Text) is { } face ? new DocumentStandIn(face, SameFont: true) : null;
    }
}

/// <summary>
/// "document-family" and "document-like" (<see cref="DocumentFontSources.DocumentFamily"/>,
/// <see cref="DocumentFontSources.DocumentLike"/>): another font of the same document, of the family of the one named, or
/// any other, the most like it first (one made to its widths, then its kind), for the characters that font's own program names.
/// </summary>
internal sealed class DocumentLikeFontSource(bool family) : IDocumentFontSource
{
    public string Name => family ? DocumentFontSources.DocumentFamily : DocumentFontSources.DocumentLike;

    public string Summary => family ? "a font of its family the document embeds, for the characters that font's own program names"
        : "any other font the document embeds, the most like it first, for the characters that font's own program names";

    public string? Place(DocumentDrawOptions options) => EmbeddedFonts.Place;

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Text.Length == 0 || EmbeddedFonts.Of(request) is not { } fonts)
        {
            return null;
        }

        var faces = family ? fonts.Family : fonts.Like;
        return (request.ToComplete ? EmbeddedFonts.Likest(faces, request.Text) : EmbeddedFonts.Best(faces, request.Text)) is { } face ? new DocumentStandIn(face, SameFont: false) { Why = face.Why } : null;
    }
}

/// <summary>
/// "completed" and "completed-like" (<see cref="DocumentFontSources.Completed"/>, <see cref="DocumentFontSources.CompletedLike"/>):
/// the document's own font (the fullest embedded elsewhere in it), or whichever font stands in, with the characters it lacks
/// made to look like it by the font completer the options name (<see cref="StandInCompletion"/>).
/// </summary>
internal sealed class CompletedFontSource(bool like) : IDocumentFontSource
{
    public string Name => like ? DocumentFontSources.CompletedLike : DocumentFontSources.Completed;

    public string Summary => (like ? "the font that stands in" : "the document's own font") + ", with the characters it lacks made to look like it by a font completer";

    public bool HoldsBack => like;                                             // letters that join

    public string? Place(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (FontCompletionOptions.IsOff(options.FontCompletion))
        {
            return null;
        }

        _ = FontCompleters.Get(options.FontCompleter);                         // not registered: refused here, once a drawing
        return EmbeddedFonts.Place;
    }

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Text.Length == 0)
        {
            return null;
        }

        return like ? request.StandIn?.Invoke() is { } standIn ? StandInCompletion.Of(request, standIn) : null
            : EmbeddedFonts.Of(request) is { FullestSame: { } own } ? StandInCompletion.Of(request, new DocumentStandIn(own, SameFont: true)) : null;
    }
}

/// <summary>
/// "folders", "machine", "folders-like" and "machine-like" (<see cref="DocumentFontSources"/>): what the options' matcher
/// finds in the folder given, or among this machine's fonts where the options allow them: the font itself, or the most
/// like it.
/// </summary>
internal sealed class MatchedFontSource(bool machine, bool like) : IDocumentFontSource
{
    public string Name => machine ? like ? DocumentFontSources.MachineLike : DocumentFontSources.Machine : like ? DocumentFontSources.FoldersLike : DocumentFontSources.Folders;

    public string Summary => (like ? "the font most like it" : "the font itself, by its name and style,") + (machine ? " among this machine's fonts, where MachineFonts allows them" : " in the folder of fonts given") + ", by the matcher";

    public string? Place(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Folders(options).Count == 0 ? null : machine ? "this machine's fonts" : options.Fonts;
    }

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var folders = Folders(request.Options);
        if (folders.Count == 0 || (like && request.Text.Length == 0))
        {
            return null;                                                       // "" asks for the font itself
        }

        // An app's matcher may not know the wish: what it gives is held to it.
        var found = DocumentFontMatchers.Get(request.Options.FontMatcher).Match(new DocumentStandInRequest(request.Font, request.Text, folders) { SameFontOnly = !like, ToComplete = request.ToComplete });
        return like || found is { SameFont: true } ? found : null;
    }

    public IReadOnlyList<string> Unread(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Folders(options) is { Count: > 0 } folders ? DocumentFontMatchers.Get(options.FontMatcher).Unread(folders) : [];
    }

    private IReadOnlyList<string> Folders(DocumentDrawOptions options) =>
        machine ? options.MachineFonts ? DocumentFontMatchers.MachineFolders : [] : options.Fonts is { Length: > 0 } given ? [given] : [];
}
