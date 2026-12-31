// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Data;

/// <summary>What a source of fonts is asked for: a document's font with no face of its own, and the characters to draw with it.</summary>
/// <param name="Font">The font as the document describes it.</param>
/// <param name="Text">The characters the face should have; "" asks for the font itself, by its name and style, whose glyph ids the document's may be.</param>
/// <param name="Options">How the page is drawn: the folders, the matcher, whether the machine's fonts may be used.</param>
public sealed record DocumentFontRequest(DocumentFont Font, string Text, DocumentDrawOptions Options)
{
    /// <summary>
    /// The fonts of the whole document the text is of (<see cref="DocumentPage.DocumentFonts"/>), looked for when first
    /// called; null when the page is of no document. A source that does not need them leaves it uncalled.
    /// </summary>
    public Func<IReadOnlyList<DocumentFont>>? DocumentFonts { get; init; }

    /// <summary>
    /// Every character the page shows in the font, each once, for a source that makes the face it gives: once for a page,
    /// not once a run. "" when it is not known.
    /// </summary>
    public string PageText { get; init; } = "";

    /// <summary>Whether the face is to be completed with the characters it lacks: the most like the font is wanted, though it has few of them, or none.</summary>
    public bool ToComplete { get; init; }

    /// <summary>
    /// The font that stands in for this one on the page, looked for in every place when first called, for a source that gives
    /// it with something more (completed); null when no place has any. Null for a request that is itself looking for it.
    /// </summary>
    public Func<DocumentStandIn?>? StandIn { get; init; }

    /// <summary>Whether every place was asked and none has any of the characters: what a source held back for another's own glyphs it may give now (letters that join, made).</summary>
    public bool LastResort { get; init; }
}

/// <summary>
/// One place a face is looked for when a document's text has a font with no face of its own (not embedded, or its program
/// damaged); register one with <see cref="DocumentFontSources.Register"/>, and name it in
/// <see cref="DocumentDrawOptions.FontSources"/> where it is to be asked. Safe to use from several threads at once.
/// </summary>
public interface IDocumentFontSource : IKind
{
    /// <summary>
    /// The place it looks in under <paramref name="options"/>, as a drawing's issues name it ("this machine's fonts", a
    /// folder's path); null when they give it nowhere to look, and it is then not asked.
    /// </summary>
    /// <exception cref="NotRegisteredException">What it works with is not registered (a font completer): the drawing says so, once, and passes it over.</exception>
    string? Place(DocumentDrawOptions options);

    /// <summary>
    /// The face for <paramref name="request"/>'s font with its characters, or as many of them as one face here has (each
    /// character it lacks is then asked for alone, of every source in order); null when nothing here has any, or there is
    /// nothing to look in. Its character map gives only characters it is certain of: a wrong letter is worse than none.
    /// </summary>
    /// <exception cref="NotSupportedException">It may not give a face for this font (a licence that forbids it): the drawing says why, once, and asks the next.</exception>
    DocumentStandIn? Find(DocumentFontRequest request);

    /// <summary>
    /// Whether it holds back something it can give (made without a font that has it), so that every place's own glyphs come
    /// first: it is asked again, in the order's order, when none has any of the characters, with <see cref="DocumentFontRequest.LastResort"/>.
    /// </summary>
    bool HoldsBack => false;

    /// <summary>What it could not read where it looked under <paramref name="options"/> (font files), each with why.</summary>
    IReadOnlyList<string> Unread(DocumentDrawOptions options) => [];
}

/// <summary>
/// The sources of fonts for a document's text whose font has no face, by name (ignoring case). Built in (Idrak.Imaging):
/// for the font itself <see cref="Document"/>, <see cref="Completed"/>, <see cref="Folders"/> and <see cref="Machine"/>; for
/// one like it <see cref="DocumentFamily"/>, <see cref="FoldersLike"/>, <see cref="DocumentLike"/> and
/// <see cref="MachineLike"/>; <see cref="CompletedLike"/>, whichever of them stands in, completed; and last
/// <see cref="Plain"/>, letters of Idrak's own. A drawing asks those <see cref="DocumentDrawOptions.FontSources"/> names, in its order. Register another with <see cref="Register"/>; one
/// registered under a library name takes its place, which stays behind it (see <see cref="SetPolicy"/>).
/// </summary>
public static class DocumentFontSources
{
    /// <summary>"document": the same font embedded elsewhere in the document (another page's, another subset of it), for the characters whose widths the document confirms.</summary>
    public const string Document = "document";

    /// <summary>"completed": that font, with the characters it lacks made to look like it by a font completer (<see cref="DocumentDrawOptions.FontCompleter"/>), in memory; a font whose licence forbids changing it is left as it is.</summary>
    public const string Completed = "completed";

    /// <summary>"folders": the font itself in the folders given (<see cref="DocumentDrawOptions.Fonts"/>), as the matcher (<see cref="DocumentDrawOptions.FontMatcher"/>) finds it by its name and style.</summary>
    public const string Folders = "folders";

    /// <summary>"machine": the font itself among this machine's, the same way, where <see cref="DocumentDrawOptions.MachineFonts"/> allows them.</summary>
    public const string Machine = "machine";

    /// <summary>
    /// "completed-like": the font that stands in, with the characters it lacks made to look like it, so that a word is of one
    /// font: the font itself where a place has it, else the first one like it, in the order of the places, that has half of
    /// the characters the page shows. Asked before the places of fonts like it, it chooses among them, and they give what
    /// cannot be made (letters that join); asked after them, a character is taken from the next font that has it first.
    /// </summary>
    public const string CompletedLike = "completed-like";

    /// <summary>"document-family": the document's other fonts of its family, another style of it, for the characters the font's own program names.</summary>
    public const string DocumentFamily = "document-family";

    /// <summary>"folders-like": what the matcher finds most like it in the folders given: its family, one made to its widths, its look.</summary>
    public const string FoldersLike = "folders-like";

    /// <summary>"document-like": any other font the document embeds, the most like it first (one made to its widths, then its kind), for the characters that font's own program names.</summary>
    public const string DocumentLike = "document-like";

    /// <summary>"machine-like": what the matcher finds most like it among this machine's fonts, where <see cref="DocumentDrawOptions.MachineFonts"/> allows them.</summary>
    public const string MachineLike = "machine-like";

    /// <summary>
    /// "plain": plain letters of Idrak's own, drawn from strokes alone by the font completer in the weight, lean and widths
    /// the document says its font has, joined where letters join: only for characters no other place has, wherever the order
    /// names it, and never for a glyph the document gives no character. Each is counted as made without a font to match.
    /// </summary>
    public const string Plain = "plain";

    /// <summary>
    /// The order a drawing asks in unless it is told another: the font itself in every place, then one like it, completed,
    /// the machine's last, then letters of Idrak's own: "document, completed, folders, machine, completed-like,
    /// document-family, folders-like, document-like, machine-like, plain".
    /// </summary>
    public const string Order = $"{Document}, {Completed}, {Folders}, {Machine}, {CompletedLike}, {DocumentFamily}, {FoldersLike}, {DocumentLike}, {MachineLike}, {Plain}";

    private static readonly KindTable<IDocumentFontSource> Table = new(nameof(DocumentFontSources), "Document font source",
        "add it with DocumentFontSources.Register, or reference a package that registers one (DocumentDrawOptions.FontSources or IDRAK_DOCUMENT_FONT_SOURCES names those asked)",
        (slot, app, library) => new GuardedSource(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static DocumentFontSources() => LibraryDefaults.Ensure(typeof(DocumentFontSources));

    /// <summary>Registers <paramref name="source"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IDocumentFontSource source) => Table.Register(source, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's source <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The source registered as <paramref name="name"/>, or null.</summary>
    public static IDocumentFontSource? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The source registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IDocumentFontSource Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's source <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IDocumentFontSource? Default(string name) => Table.Default(name);

    /// <summary>Who registered the source <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>What happens when the app's source <paramref name="name"/> fails, or whether it only runs beside the library's (see <see cref="SlotPolicy"/>).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered source as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>The names an order lists (<see cref="DocumentDrawOptions.FontSources"/>), separated by commas, each once; none for "" or "none".</summary>
    public static IReadOnlyList<string> Listed(string order)
    {
        ArgumentNullException.ThrowIfNull(order);
        string[] names = order.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        return names is [var only] && only.Equals("none", StringComparison.OrdinalIgnoreCase) ? [] : [.. names.Distinct(StringComparer.OrdinalIgnoreCase)];
    }

    // An app's source over the library's: each call falls back on its own, or is compared with the library's choice.
    private sealed class GuardedSource(Slot slot, IDocumentFontSource app, IDocumentFontSource library) : IDocumentFontSource
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public bool HoldsBack => app.HoldsBack || library.HoldsBack;

        public string? Place(DocumentDrawOptions options) => slot.Call(() => app.Place(options), () => library.Place(options), static (a, b) => Comparisons.Exact(a ?? "none", b ?? "none"));

        public DocumentStandIn? Find(DocumentFontRequest request) =>
            slot.Call(() => app.Find(request), () => library.Find(request), static (a, b) => Comparisons.Exact(Shown(a), Shown(b)));

        public IReadOnlyList<string> Unread(DocumentDrawOptions options) =>
            slot.Call(() => app.Unread(options), () => library.Unread(options), static (a, b) => Comparisons.Sequences([.. a], [.. b]));

        private static string Shown(DocumentStandIn? standIn) => standIn is null ? "none" : $"{standIn.Face.Family} {standIn.Face.Style}, the same font: {standIn.SameFont}";
    }
}
