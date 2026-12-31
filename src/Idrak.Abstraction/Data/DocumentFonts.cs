// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Text;

namespace Idrak.Abstraction.Data;

/// <summary>What the glyph numbers of a document's text are when its font gives no face (<see cref="DocumentFont.Numbers"/>).</summary>
public enum DocumentGlyphNumbers : byte
{
    /// <summary>The document's own codes: what each shows only its font (or its text) says.</summary>
    Codes,

    /// <summary>Glyph ids of the font the document names: the same font, installed or in a folder, draws them as they are.</summary>
    Glyphs,
}

/// <summary>One glyph of a document's font, as the document uses it.</summary>
/// <param name="Glyph">Its id in <see cref="DocumentFont.Face"/> (or, with no face, the document's number for it).</param>
/// <param name="Text">The characters it stands for, or "" when the document gives none.</param>
/// <param name="Advance">Its advance as the document gives it, in units of the font's size; NaN when it gives none.</param>
public readonly record struct DocumentFontGlyph(int Glyph, string Text, float Advance);

/// <summary>
/// A font as a document describes it: its name, its look (the family, weight, slant and kind a stand-in is matched by),
/// whether the document embeds it, the program it embeds as a face, why that could not be read, and the characters the
/// document says its glyphs stand for. The face and the glyphs are read when first asked. Safe from several threads.
/// </summary>
public sealed class DocumentFont
{
    private static readonly SearchValues<char> TagLetters = SearchValues.Create("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    private readonly Lazy<(IFontFace? Face, string? Problem)> _face;
    private readonly Lazy<IReadOnlyList<DocumentFontGlyph>> _glyphs;
    private IFontFace? _mapped;

    /// <summary>The font named <paramref name="name"/>.</summary>
    /// <param name="name">Its name as the document gives it, or null.</param>
    /// <param name="face">Reads its face, and says why when there is none (null: the document embeds none).</param>
    /// <param name="glyphs">Gives the glyphs the document knows of (null: none).</param>
    public DocumentFont(string? name, Func<(IFontFace? Face, string? Problem)>? face = null, Func<IReadOnlyList<DocumentFontGlyph>>? glyphs = null)
    {
        Name = name;
        _face = new Lazy<(IFontFace? Face, string? Problem)>(face ?? (static () => (null, null)), LazyThreadSafetyMode.ExecutionAndPublication);
        _glyphs = new Lazy<IReadOnlyList<DocumentFontGlyph>>(glyphs ?? (static () => []), LazyThreadSafetyMode.ExecutionAndPublication);
    }

    /// <summary>The font's name as the document gives it (a subset's tag included), or null.</summary>
    public string? Name { get; }

    /// <summary>The font's name without the tag a subset's name begins with ("ABCDEF+Serif-Bold" is "Serif-Bold"); "" when it has none.</summary>
    public string BareName => Bare(Name);

    /// <summary>The kind of font, in the document format's own words ("TrueType", "Type 1", "Type 3", "CIDFontType2"), or "".</summary>
    public string Kind { get; init; } = "";

    /// <summary>Whether the document embeds the font (whether or not its program could be read).</summary>
    public bool Embedded { get; init; }

    /// <summary>The family the document names, or null.</summary>
    public string? Family { get; init; }

    /// <summary>The weight the document gives (400 regular, 700 bold), or 0 when it gives none.</summary>
    public int Weight { get; init; }

    /// <summary>Whether the document says its letters lean.</summary>
    public bool Italic { get; init; }

    /// <summary>Whether the document says its glyphs are all as wide; null when it says nothing of the font's look.</summary>
    public bool? FixedPitch { get; init; }

    /// <summary>Whether the document says its letters have serifs; null when it says nothing of the font's look.</summary>
    public bool? Serif { get; init; }

    /// <summary>Whether the document says its letters are like handwriting; null when it says nothing of the font's look.</summary>
    public bool? Script { get; init; }

    /// <summary>
    /// Whether its codes stand for signs only the font itself knows: the document calls it symbolic and gives neither an
    /// encoding nor characters, so its text cannot be drawn with another font.
    /// </summary>
    public bool Symbolic { get; init; }

    /// <summary>What the glyph numbers of its text are when it has no <see cref="Face"/>.</summary>
    public DocumentGlyphNumbers Numbers { get; init; }

    /// <summary>The program the document embeds as a face to draw with, or null when it embeds none or it could not be read (<see cref="Problem"/>).</summary>
    public IFontFace? Face => _face.Value.Face;

    /// <summary>Why the embedded program could not be read, or null.</summary>
    public string? Problem => _face.Value.Problem;

    /// <summary>
    /// What the embedded font's own licence bits say of its use (the OpenType "OS/2" table's fsType: 0 installable, 2
    /// restricted, 4 preview and print, 8 editable; 256 not to be cut into subsets, 512 bitmaps only), or null when there is
    /// no face or it says nothing. Only an installable font may be taken out of the document and used on its own.
    /// </summary>
    public int? EmbeddingRights => Face is { } face && face.Table("OS/2").Span is { Length: >= 10 } os2 ? BinaryPrimitives.ReadUInt16BigEndian(os2[8..]) : null;

    /// <summary>The glyphs the document knows of: those it gives characters or an advance.</summary>
    public IReadOnlyList<DocumentFontGlyph> Glyphs => _glyphs.Value;

    /// <summary>
    /// <see cref="Face"/> with the character map the document supplies (<see cref="Glyphs"/>: a subset in a document often
    /// has none of its own), so it can be shaped with, completed, or written by <see cref="FontWriters"/> as a font file;
    /// null when there is no face. Where several glyphs stand for one character, the one the font's own map gives, else the
    /// first. A glyph the program gives no width has the document's, and one whose outline is damaged is empty.
    /// </summary>
    public IFontFace? MappedFace()
    {
        if (Face is not { } face)
        {
            return null;
        }

        return Volatile.Read(ref _mapped) ?? Interlocked.CompareExchange(ref _mapped, new DocumentFontFace(this, face), null) ?? _mapped;
    }

    /// <summary>A font's name without the tag of six capitals and a plus sign a subset's begins with; "" for null.</summary>
    public static string Bare(string? name)
    {
        if (name is not { Length: > 7 } || name[6] != '+' || name.AsSpan(0, 6).ContainsAnyExcept(TagLetters))
        {
            return name ?? "";
        }

        return name[7..];
    }

    /// <summary>The font as a line for a person: its name, kind and whether it is embedded.</summary>
    public override string ToString() => $"{Name ?? "(no name)"} ({(Kind.Length > 0 ? Kind + ", " : "")}{(Embedded ? "embedded" : "not embedded")})";
}

// A document's embedded face under the character map the document gives it, named as the document names it.
internal sealed class DocumentFontFace : IFontFace
{
    private readonly IFontFace _inner;
    private readonly Dictionary<int, int> _characters = [];
    private readonly Dictionary<int, int> _advances = [];                      // the document's, for glyphs the program gives none
    private int[]? _listed;                                                    // the document's characters and the program's, once asked for

    public DocumentFontFace(DocumentFont font, IFontFace inner)
    {
        _inner = inner;
        foreach (var (glyph, text, advance) in font.Glyphs)
        {
            if (advance > 0f && glyph > 0 && glyph < inner.GlyphCount && inner.Advance(glyph) == 0)
            {
                _advances.TryAdd(glyph, (int)MathF.Round(advance * (inner.Metrics.UnitsPerEm > 0 ? inner.Metrics.UnitsPerEm : 1000)));
            }

            if (glyph <= 0 || glyph >= inner.GlyphCount || !Rune.TryGetRuneAt(text.Length > 0 ? text : "\uD800", 0, out var rune) || rune.Utf16SequenceLength != text.Length
                || rune.Value is 0 or 0xFFFD)
            {
                continue;                                                      // no single character: a ligature, or nothing known
            }

            if (!_characters.TryAdd(rune.Value, glyph) && inner.Glyph(rune.Value) == glyph)
            {
                _characters[rune.Value] = glyph;
            }
        }

        string name = font.BareName;
        int split = name.IndexOfAny([',', '-']);
        (Family, Style) = name.Length == 0 ? (inner.Family, inner.Style) : split > 0 && split < name.Length - 1 ? (name[..split], name[(split + 1)..]) : (name, inner.Style);
    }

    public string Family { get; }

    public string Style { get; }

    public string Format => _inner.Format;

    public FontMetrics Metrics => _inner.Metrics;

    public int GlyphCount => _inner.GlyphCount;

    public int Glyph(int codePoint) => _characters.TryGetValue(codePoint, out int glyph) ? glyph : _inner.Glyph(codePoint);

    public IReadOnlyList<int>? Characters => _listed ?? (_inner.Characters is { } own ? _listed = [.. own.Union(_characters.Keys).Order()] : null);

    public int Advance(int glyph) => _advances.TryGetValue(glyph, out int advance) ? advance : _inner.Advance(glyph);

    public GlyphOutline Outline(int glyph)
    {
        try
        {
            return _inner.Outline(glyph);
        }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException)
        {
            return GlyphOutline.Empty;                                         // a damaged glyph: that one alone is lost
        }
    }

    public ReadOnlyMemory<byte> Table(string tag) => _inner.Table(tag);
}

/// <summary>What a stand-in is asked for: a document's font, the characters to draw, and the folders of fonts to look in.</summary>
/// <param name="Font">The font as the document describes it.</param>
/// <param name="Text">The characters the face should have.</param>
/// <param name="Folders">The folders of font files, the first preferred.</param>
public sealed record DocumentStandInRequest(DocumentFont Font, string Text, IReadOnlyList<string> Folders)
{
    /// <summary>Whether only the font itself is wanted, its name and style, and nothing like it (<see cref="DocumentStandIn.SameFont"/>).</summary>
    public bool SameFontOnly { get; init; }

    /// <summary>Whether the face is to be completed with the characters it lacks: one that has none of them will do, the most like the font.</summary>
    public bool ToComplete { get; init; }
}

/// <summary>A face that stands in for a document's font.</summary>
/// <param name="Face">The face.</param>
/// <param name="SameFont">Whether it is the font the document names (its name and style): the document's glyph ids and symbol codes may be its own.</param>
public sealed record DocumentStandIn(IFontFace Face, bool SameFont)
{
    /// <summary>
    /// The characters whose shapes were made to look like the document's font, not found in it or in a font file (a
    /// completed font's): a drawing counts those it shows. Null when every shape is a font's own.
    /// </summary>
    public IReadOnlySet<int>? Made { get; init; }

    /// <summary>Whether what was made (<see cref="Made"/>) was made with no font to look like: a drawing says so.</summary>
    public bool Unmatched { get; init; }

    /// <summary>Why this face was chosen, as a drawing's issue says it ("its family in another style"); "" when there is nothing to add to <see cref="SameFont"/>.</summary>
    public string Why { get; init; } = "";

    /// <summary>The place the face is from, as a drawing's issue names it, when another than the source that gives it (a font it completed); null for its own.</summary>
    public string? From { get; init; }
}

/// <summary>
/// Finds the face that stands in for a font a document does not give (not embedded, or its program damaged), among
/// folders of font files; register one with <see cref="DocumentFontMatchers.Register"/>. Safe to use from several threads
/// at once.
/// </summary>
public interface IDocumentFontMatcher : IKind
{
    /// <summary>
    /// The face most like <paramref name="request"/>'s font that has its characters, or as many of them as any has (the
    /// drawer asks again for those the face lacks); null when no face has one of them.
    /// </summary>
    DocumentStandIn? Match(DocumentStandInRequest request);

    /// <summary>The font files of <paramref name="folders"/> that cannot be read, each with why, in path order.</summary>
    IReadOnlyList<string> Unread(IReadOnlyList<string> folders) => [];
}

/// <summary>
/// The matchers that find a stand-in for a document's font, by name (ignoring case). Built in (Idrak.Imaging):
/// <see cref="Likeness"/>. Register another with <see cref="Register"/>; one registered under a library name takes its
/// place, which stays behind it (see <see cref="SetPolicy"/>).
/// </summary>
public static class DocumentFontMatchers
{
    /// <summary>"likeness": by the font's name, then the fonts made to its widths, then its look (fixed pitch, serifs, weight, slant), among those that have the characters.</summary>
    public const string Likeness = "likeness";

    private static readonly KindTable<IDocumentFontMatcher> Table = new(nameof(DocumentFontMatchers), "Document font matcher",
        "add it with DocumentFontMatchers.Register, or reference a package that registers one (DocumentDrawOptions.FontMatcher names it)",
        (slot, app, library) => new GuardedMatcher(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static DocumentFontMatchers() => LibraryDefaults.Ensure(typeof(DocumentFontMatchers));

    /// <summary>Registers <paramref name="matcher"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IDocumentFontMatcher matcher) => Table.Register(matcher, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's matcher <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The matcher registered as <paramref name="name"/>, or null.</summary>
    public static IDocumentFontMatcher? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The matcher registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IDocumentFontMatcher Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's matcher <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IDocumentFontMatcher? Default(string name) => Table.Default(name);

    /// <summary>Who registered the matcher <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>What happens when the app's matcher <paramref name="name"/> fails, or whether it only runs beside the library's (see <see cref="SlotPolicy"/>).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered matcher as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>
    /// The folders this machine keeps its installed fonts in, those that exist: what
    /// <see cref="DocumentDrawOptions.MachineFonts"/> adds to a drawing's folders.
    /// </summary>
    public static IReadOnlyList<string> MachineFolders { get; } = Machine();

    private static List<string> Machine()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] places = OperatingSystem.IsWindows()
            ? [Environment.GetFolderPath(Environment.SpecialFolder.Fonts), local.Length > 0 ? Path.Combine(local, "Microsoft", "Windows", "Fonts") : ""]
            : OperatingSystem.IsMacOS() || OperatingSystem.IsMacCatalyst() || OperatingSystem.IsIOS()
                ? ["/System/Library/Fonts", "/Library/Fonts", home.Length > 0 ? Path.Combine(home, "Library", "Fonts") : ""]
                : ["/usr/share/fonts", "/usr/local/share/fonts", "/system/fonts", home.Length > 0 ? Path.Combine(home, ".fonts") : "", home.Length > 0 ? Path.Combine(home, ".local", "share", "fonts") : ""];
        return [.. places.Where(p => p.Length > 0 && Directory.Exists(p))];
    }

    // An app's matcher over the library's: each call falls back on its own, or is compared with the library's choice.
    private sealed class GuardedMatcher(Slot slot, IDocumentFontMatcher app, IDocumentFontMatcher library) : IDocumentFontMatcher
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public DocumentStandIn? Match(DocumentStandInRequest request) =>
            slot.Call(() => app.Match(request), () => library.Match(request), (a, b) => Comparisons.Exact(Shown(a), Shown(b)));

        public IReadOnlyList<string> Unread(IReadOnlyList<string> folders) =>
            slot.Call(() => app.Unread(folders), () => library.Unread(folders), (a, b) => Comparisons.Sequences([.. a], [.. b]));

        private static string Shown(DocumentStandIn? standIn) => standIn is null ? "none" : $"{standIn.Face.Family} {standIn.Face.Style}, the same font: {standIn.SameFont}";
    }
}
