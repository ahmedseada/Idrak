// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A font completer's settings, read once from its options (<see cref="IFontCompleter.Read"/>) and used for every font
/// completed with them: the options as given, and whatever a completer parses them into (a completer's own settings
/// derive from this class).
/// </summary>
public class FontCompleterSettings
{
    /// <summary>Settings of <paramref name="options"/> (none when null).</summary>
    public FontCompleterSettings(IReadOnlyDictionary<string, string>? options = null) => Options = options ?? PageOptions.None;

    /// <summary>No options: a completer's defaults.</summary>
    public static FontCompleterSettings None { get; } = new();

    /// <summary>The options as given, by key.</summary>
    public IReadOnlyDictionary<string, string> Options { get; }
}

/// <summary>How a wanted character of a completed font came to be there (<see cref="CompletedCharacter.Way"/>).</summary>
public enum FontCompletionWay
{
    /// <summary>The font already answers for it: nothing was changed.</summary>
    Present,

    /// <summary>The font had its glyph under another name or character: it now answers for this character too.</summary>
    Found,

    /// <summary>A new glyph with no ink, as the character has none: a space of its width, or a format character of no width.</summary>
    Blank,

    /// <summary>A new glyph put together from the font's own glyphs (a letter and its mark, a form, a turned or scaled character).</summary>
    Composed,

    /// <summary>A new glyph taken from a donor font and restyled to the font's measures.</summary>
    Taken,

    /// <summary>A new glyph drawn from pen strokes with the font's measured pen and heights.</summary>
    Drawn,

    /// <summary>Not made: <see cref="CompletedCharacter.How"/> says why.</summary>
    LeftOut,
}

/// <summary>One glyph a completed font answers a character (or a sequence) with: its joining form, its id and how it came to be there.</summary>
/// <param name="Form">The joining form ("isol", "init", "medi", "fina"), or null for a character that has none.</param>
/// <param name="Glyph">Its glyph id in the completed face.</param>
/// <param name="Way">How it came to be there.</param>
public readonly record struct CompletedGlyph(string? Form, int Glyph, FontCompletionWay Way);

/// <summary>What became of one wanted character: how the completed font answers for it, and how that was made or why it was not.</summary>
/// <param name="Text">The character, or the characters of a ligature.</param>
/// <param name="Way">How it came to be there; of a character with several forms, the last of their ways in the order <see cref="FontCompletionWay"/> lists them.</param>
/// <param name="Glyph">The glyph the completed face answers with (0 when left out).</param>
/// <param name="How">How it was made ("from e and its acute"), or why it was left out; empty for a character the font had whole.</param>
public sealed record CompletedCharacter(string Text, FontCompletionWay Way, int Glyph, string How)
{
    /// <summary>The character's code point (a ligature's first).</summary>
    public int CodePoint => Rune.TryGetRuneAt(Text, 0, out var rune) ? rune.Value : 0;

    /// <summary>Each form's glyph, for a character that joins its neighbours; one entry with no form for any other.</summary>
    public IReadOnlyList<CompletedGlyph> Glyphs { get; init; } = [];

    /// <summary>"U+00E9: composed, from e and its acute".</summary>
    public override string ToString()
    {
        var text = new StringBuilder();
        foreach (var rune in Text.EnumerateRunes())
        {
            text.Append(text.Length > 0 ? " " : "").Append(CultureInfo.InvariantCulture, $"U+{rune.Value:X4}");
        }

        text.Append(": ").Append(Way.ToString().ToLowerInvariant());
        return How.Length > 0 ? text.Append(", ").Append(How).ToString() : text.ToString();
    }
}

/// <summary>What a completer added to a font's layout tables, so that the text in it shapes with the new glyphs and its marks sit where they belong.</summary>
/// <param name="Forms">Glyphs given a joining form's substitution.</param>
/// <param name="Ligatures">Ligatures added.</param>
/// <param name="BaseAnchors">Pairs of a letter's glyph and a mark that had no place for the mark and have one now.</param>
/// <param name="MarkAnchors">Pairs of two marks that had no place for the second over (or under) the first and have one now.</param>
public readonly record struct FontLayoutAdditions(int Forms, int Ligatures, int BaseAnchors, int MarkAnchors)
{
    /// <summary>Whether nothing was added.</summary>
    public bool IsEmpty => this == default;
}

/// <summary>
/// What a font completer is asked: the face to complete, the characters it is wanted to have, the donor fonts glyphs may
/// be taken from, and the completer's settings.
/// </summary>
/// <param name="Face">The face to complete: any face (read from a file, embedded in a document, mapped or made), one with few characters and no layout tables too.</param>
/// <param name="Characters">The wanted characters as code points (<see cref="CharacterList.CodePoints"/>); repeated ones count once.</param>
/// <param name="Settings">The completer's settings (<see cref="IFontCompleter.Read"/>).</param>
public sealed record FontCompletionRequest(IFontFace Face, IReadOnlyList<int> Characters, FontCompleterSettings Settings)
{
    /// <summary>The face to complete.</summary>
    public IFontFace Face { get; init; } = Face ?? throw new ArgumentNullException(nameof(Face));

    /// <summary>The wanted characters.</summary>
    public IReadOnlyList<int> Characters { get; init; } = Characters is { Count: > 0 } ? Characters
        : throw new ArgumentException("A completion names the characters it wants: none was given.", nameof(Characters));

    /// <summary>The completer's settings.</summary>
    public FontCompleterSettings Settings { get; init; } = Settings ?? throw new ArgumentNullException(nameof(Settings));

    /// <summary>The fonts glyphs may be taken from, the first that has a character giving it; none unless given.</summary>
    public IReadOnlyList<IFontFace> Donors { get; init; } = [];

    /// <summary>
    /// Characters whose glyph in <see cref="Face"/> the caller knows and the face does not say (a document's embedded font
    /// whose text the document gives): code point to glyph id. Null for none.
    /// </summary>
    public IReadOnlyDictionary<int, int>? Known { get; init; }

    /// <summary>Told how many of the wanted characters are done, as they are done (from any thread); null for nobody.</summary>
    public IProgress<int>? Progress { get; init; }
}

/// <summary>
/// A completed font: the face (every glyph the given face had, unchanged and under its id, then the new ones), what became
/// of each wanted character, the ligatures made for them, what its layout tables gained, and anything else worth saying.
/// </summary>
/// <param name="Face">The completed face, used like any face and written through <see cref="FontWriters"/>; the given face itself when nothing was added.</param>
/// <param name="Characters">Each wanted character once, in code point order.</param>
public sealed record FontCompletion(IFontFace Face, IReadOnlyList<CompletedCharacter> Characters)
{
    /// <summary>The completed face.</summary>
    public IFontFace Face { get; init; } = Face ?? throw new ArgumentNullException(nameof(Face));

    /// <summary>Each wanted character once, in code point order.</summary>
    public IReadOnlyList<CompletedCharacter> Characters { get; init; } = Characters ?? throw new ArgumentNullException(nameof(Characters));

    /// <summary>The ligatures the wanted characters need: those the font had, and those made.</summary>
    public IReadOnlyList<CompletedCharacter> Ligatures { get; init; } = [];

    /// <summary>What the layout tables gained.</summary>
    public FontLayoutAdditions Layout { get; init; }

    /// <summary>What else the caller should know (what could not be measured, a table that was left as it was), a sentence each.</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>How many of the wanted characters came to be there <paramref name="way"/>.</summary>
    public int Count(FontCompletionWay way)
    {
        int count = 0;
        foreach (var c in Characters)
        {
            count += c.Way == way ? 1 : 0;
        }

        return count;
    }

    /// <summary>"812 wanted: 95 present, 24 found, 3 blank, 210 composed, 0 taken, 480 drawn, 0 left out".</summary>
    public override string ToString() => string.Create(CultureInfo.InvariantCulture,
        $"{Characters.Count} wanted: {Count(FontCompletionWay.Present)} present, {Count(FontCompletionWay.Found)} found, {Count(FontCompletionWay.Blank)} blank, {Count(FontCompletionWay.Composed)} composed, {Count(FontCompletionWay.Taken)} taken, {Count(FontCompletionWay.Drawn)} drawn, {Count(FontCompletionWay.LeftOut)} left out");
}

/// <summary>
/// Completes a font: gives a face a glyph for every character asked for that it lacks, in the font's own look, and says of
/// every one how it came to be there or why it is not. What the face has is never changed: its glyphs keep their ids,
/// outlines and advances, its layout tables their rules, and each character that has a glyph with ink keeps it; new glyphs
/// come after its own and join its layout (joining forms, required ligatures, anchors for marks). Which characters there
/// are, and how each is made, is data: nothing here names a script. A font whose licence bits forbid changing it is
/// refused unless a setting says the caller has the right. The same request makes the same face, from any thread and on
/// any number of them. Register one with <see cref="FontCompleters.Register"/>.
/// </summary>
public interface IFontCompleter : IConfigurableKind
{
    /// <summary>The completer's settings from <paramref name="options"/> (its own keys, <see cref="IConfigurableKind.Keys"/>; defaults for those not given).</summary>
    /// <exception cref="ArgumentException">A key it does not take (the message names its keys), or a bad value.</exception>
    FontCompleterSettings Read(IReadOnlyDictionary<string, string> options);

    /// <summary>The font of <paramref name="request"/>, completed.</summary>
    /// <exception cref="NotSupportedException">The font's licence bits (or a donor's) forbid it and no setting says the caller has the right, or it cannot hold the glyphs; the message says which.</exception>
    FontCompletion Complete(FontCompletionRequest request);
}

/// <summary>
/// How fonts are completed where a caller gives only fonts and settings (<see cref="FontCompleters.Complete(IFontFace, FontCompletionOptions)"/>,
/// the synthetic pages, the command line): the wanted characters, the completer and its settings, and the donor fonts.
/// </summary>
/// <param name="Characters">The wanted characters: set names, characters and ranges between ',' (as <see cref="CharacterList.Parse"/> reads them).</param>
public sealed record FontCompletionOptions(string Characters)
{
    /// <summary>The variable holding the completer's settings where none are given (<c>KEY=VALUE,...</c>): "IDRAK_FONT_COMPLETION".</summary>
    public const string SettingsVariable = "IDRAK_FONT_COMPLETION";

    /// <summary>What turns completion off, in place of settings, wherever fonts are completed without being asked to: "off".</summary>
    public const string Off = "off";

    /// <summary>Whether <paramref name="settings"/> is <see cref="Off"/>.</summary>
    public static bool IsOff(string? settings) => string.Equals(settings?.Trim(), Off, StringComparison.OrdinalIgnoreCase);

    /// <summary>The wanted characters.</summary>
    public string Characters { get; init; } = !string.IsNullOrWhiteSpace(Characters) ? Characters
        : throw new ArgumentException("A completion names the characters it wants (a set's name, or characters as U+XXXX).", nameof(Characters));

    /// <summary>The completer, by name (<see cref="FontCompleters.Matched"/> unless set).</summary>
    public string Completer { get; init; } = FontCompleters.Matched;

    /// <summary>The completer's settings, by key: the variable <see cref="SettingsVariable"/>'s unless set.</summary>
    public IReadOnlyDictionary<string, string> Settings { get; init; } = FromEnvironment();

    /// <summary>The fonts glyphs may be taken from, in order; none unless given.</summary>
    public IReadOnlyList<IFontFace> Donors { get; init; } = [];

    /// <summary>Settings written <c>KEY=VALUE,...</c> as options (the last of a key given twice wins); none for <see cref="Off"/>.</summary>
    public static IReadOnlyDictionary<string, string> Parse(string? settings)
    {
        var pairs = PageOptions.Split(IsOff(settings) ? null : settings);
        if (pairs.Count == 0)
        {
            return PageOptions.None;
        }

        var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (key, value) in pairs)
        {
            options[key] = value;
        }

        return options;
    }

    /// <summary>The settings the variable <see cref="SettingsVariable"/> gives (none when it is not set).</summary>
    public static IReadOnlyDictionary<string, string> FromEnvironment() => Parse(Environment.GetEnvironmentVariable(SettingsVariable));
}

/// <summary>
/// The fonts a text is set in, with what they lack made (<see cref="FontCompleters.ForText"/>): those given, and one of them
/// completed behind them when none has some of its characters.
/// </summary>
/// <param name="Fonts">The fonts given, in their order, then <see cref="Completed"/> when there is one.</param>
public sealed record TextFonts(IReadOnlyList<IFontFace> Fonts)
{
    /// <summary>The font of <see cref="Fonts"/> that <see cref="Completed"/> was made from; null when nothing was made.</summary>
    public IFontFace? From { get; init; }

    /// <summary>The one of them with the most of the text's characters (the first of equals), with those no font has made to look like it; null when nothing was made.</summary>
    public IFontFace? Completed { get; init; }

    /// <summary>The characters made, ascending: none of the fonts has them.</summary>
    public IReadOnlyList<int> Made { get; init; } = [];

    /// <summary>Whether what was made was made with no font to look like: there is none, or none may be changed (<see cref="FontCompleters.Plain"/>).</summary>
    public bool Unmatched => From is PlainFace;

    /// <summary>The characters no font has that were not made (completion is off, no completer has a way, no font may be changed), ascending.</summary>
    public IReadOnlyList<int> Left { get; init; } = [];

    /// <summary>Why a font was used as it is, a sentence each: its licence forbids changing it, no completer is registered.</summary>
    public IReadOnlyList<string> Refused { get; init; } = [];
}

/// <summary>
/// The font completers, by name (ignoring case). Built in (Idrak.Imaging): "matched" (<see cref="Matched"/>: the font's own
/// glyphs reached another way, then glyphs composed from its parts, taken from donor fonts and restyled, and drawn from
/// strokes, each to the font's measured pen, heights and slant). A package registers its own with <see cref="Register"/>,
/// and one registered under a library name shadows the library's, which <see cref="Unregister"/> brings back, guarded by
/// its <see cref="SetPolicy">policy</see>.
/// </summary>
public static class FontCompleters
{
    /// <summary>The library's completer (Idrak.Imaging): glyphs found, composed, taken and drawn to match the font.</summary>
    public const string Matched = "matched";

    private static readonly KindTable<IFontCompleter> Table = new(nameof(FontCompleters), "Font completer",
        "add it with FontCompleters.Register, or reference a package that registers it (Idrak.Imaging registers matched)",
        (slot, app, library) => new GuardedCompleter(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static FontCompleters() => LibraryDefaults.Ensure(typeof(FontCompleters));

    /// <summary>Registers <paramref name="completer"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IFontCompleter completer) => Table.Register(completer, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's completer <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The completer registered as <paramref name="name"/>, or null.</summary>
    public static IFontCompleter? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The completer registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IFontCompleter Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's completer <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IFontCompleter? Default(string name) => Table.Default(name);

    /// <summary>Who registered the completer <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>
    /// What happens when the app's completer <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/> completes the font with the library's; <see cref="SlotPolicy.Shadow"/> lets the
    /// library's complete it and compares the app's (each wanted character's way and advance) on a sample of requests).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered completer as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>The keys of every registered completer, each once, in registration order.</summary>
    public static IReadOnlyList<string> AllKeys() => [.. Table.Kinds.SelectMany(m => m.Keys).Distinct(StringComparer.OrdinalIgnoreCase)];

    // The faces completed for texts, by what was made in them: for as long as the face lives, the last ones.
    private static readonly ConditionalWeakTable<IFontFace, ConcurrentDictionary<(string Completer, string Settings, string Characters), Lazy<FontCompletion>>> ForTexts = [];

    private const int MostKept = 64;

    /// <summary>
    /// The fonts <paramref name="text"/> can be set in: <paramref name="fonts"/> themselves when each of its characters is in
    /// one of them, or completion is off; else with one of them completed behind them, with the characters none has and no
    /// others, in memory, or, when none may be changed, those characters in plain letters (<see cref="Plain"/>). A mark is one with its letter: the font that has the letter must have it. The same fonts and text
    /// give the same completed face, kept while its font is.
    /// </summary>
    /// <param name="fonts">The fonts, the preferred first.</param>
    /// <param name="text">The text.</param>
    /// <param name="completer">What makes the characters: a registered completer (null: <see cref="Matched"/>).</param>
    /// <param name="settings">Its settings, <c>KEY=VALUE,...</c>, or <see cref="FontCompletionOptions.Off"/> (null: the variable <see cref="FontCompletionOptions.SettingsVariable"/>'s).</param>
    /// <param name="whole">The longer text <paramref name="text"/> is a part of (a page's, for one of its lines): what it lacks is made too, so that its parts share one completed face; null for none.</param>
    /// <exception cref="ArgumentException">A setting the completer does not take.</exception>
    public static TextFonts ForText(IReadOnlyList<IFontFace> fonts, string text, string? completer = null, string? settings = null, string? whole = null)
    {
        ArgumentNullException.ThrowIfNull(fonts);
        ArgumentNullException.ThrowIfNull(text);
        var needed = new HashSet<int>();
        var lacking = Lacking(fonts, text, needed);
        if (lacking.Count == 0 || fonts.Count == 0)
        {
            return new TextFonts(fonts) { Left = [.. lacking] };
        }

        settings ??= Environment.GetEnvironmentVariable(FontCompletionOptions.SettingsVariable) ?? "";
        if (FontCompletionOptions.IsOff(settings))
        {
            return new TextFonts(fonts) { Left = [.. lacking] };
        }

        completer ??= Matched;
        if (Find(completer) is not { } maker)
        {
            return new TextFonts(fonts) { Left = [.. lacking], Refused = [$"No font completer \"{completer}\" is registered (registered: {string.Join(", ", Names)})."] };
        }

        var refused = new List<string>();
        var wanted = whole is null ? lacking : Lacking(fonts, whole, []);
        wanted.UnionWith(lacking);
        foreach (var font in fonts.Distinct().OrderByDescending(f => needed.Count(c => f.Glyph(c) > 0)))
        {
            if (Completed(fonts, font, wanted, lacking, whole ?? text, maker, completer, settings, refused) is { } given)
            {
                return given;
            }
        }

        // None may be changed: what they lack in plain letters, as heavy and leaning as the first of them.
        return Completed(fonts, PlainLike(fonts[0]), wanted, lacking, whole ?? text, maker, completer, settings, refused) ?? new TextFonts(fonts) { Left = [.. lacking], Refused = refused };
    }

    // The fonts with `font` completed behind them with what is wanted; null, and why, when it may not be changed.
    private static TextFonts? Completed(IReadOnlyList<IFontFace> fonts, IFontFace font, SortedSet<int> wanted, SortedSet<int> lacking, string text, IFontCompleter maker, string completer, string settings, List<string> refused)
    {
        // A mark is made on its letter: a face with no letters of its own needs that one too.
        SortedSet<int> asked = font is PlainFace ? [.. wanted, .. Bases(text, wanted)] : wanted;
        string characters = string.Concat(asked.Select(char.ConvertFromUtf32));
        try
        {
            var kept = ForTexts.GetValue(font, static _ => new());
            if (kept.Count >= MostKept)
            {
                kept.Clear();
            }

            var done = kept.GetOrAdd((completer.ToLowerInvariant(), settings, characters), key => new Lazy<FontCompletion>(
                () => maker.Complete(new FontCompletionRequest(font, [.. asked], maker.Read(Leaning(font, maker, FontCompletionOptions.Parse(key.Settings))))), LazyThreadSafetyMode.ExecutionAndPublication)).Value;
            int[] left = [.. done.Characters.Where(c => c.Way == FontCompletionWay.LeftOut && lacking.Contains(c.CodePoint)).Select(c => c.CodePoint)];
            return left.Length == lacking.Count ? new TextFonts(fonts) { Left = left, Refused = refused } : new TextFonts([.. fonts, done.Face])
            {
                Completed = done.Face, From = font, Left = left, Refused = refused,
                Made = [.. done.Characters.Where(c => c.Way is FontCompletionWay.Composed or FontCompletionWay.Taken or FontCompletionWay.Drawn && lacking.Contains(c.CodePoint)).Select(c => c.CodePoint)],
            };
        }
        catch (NotSupportedException e)
        {
            refused.Add(e.Message);
            return null;
        }
    }

    // The letters the marks of `characters` stand on in a text.
    private static HashSet<int> Bases(string text, SortedSet<int> characters)
    {
        var bases = new HashSet<int>();
        int letter = -1;
        foreach (var rune in text.EnumerateRunes())
        {
            if (Rune.GetUnicodeCategory(rune) is not (UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark or UnicodeCategory.SpacingCombiningMark))
            {
                letter = Rune.IsControl(rune) || Rune.GetUnicodeCategory(rune) == UnicodeCategory.Format ? letter : rune.Value;
            }
            else if (letter >= 0 && characters.Contains(rune.Value))
            {
                bases.Add(letter);
            }
        }

        return bases;
    }

    // A plain face as heavy as a font, leaning where its style does.
    private static IFontFace PlainLike(IFontFace font)
    {
        string name = $"{font.Family} {font.Style}";
        var os2 = font.Table("OS/2").Span;
        int weight = os2.Length >= 6 && BinaryPrimitives.ReadUInt16BigEndian(os2[4..]) is >= 100 and <= 1000 and var stated ? stated : 0;
        return Plain(name, weight, name.Contains("italic", StringComparison.OrdinalIgnoreCase) || name.Contains("oblique", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>
    /// A face with no glyph, only a weight and a lean, for letters made with no font to match: completed, or among the fonts
    /// of <see cref="ForText"/> (last: a font with something to match is taken before it), it has plain letters of Idrak's own.
    /// </summary>
    /// <param name="name">The name of the font it stands in for, whose end may say its weight ("Sans-Light"), or null.</param>
    /// <param name="weight">Its weight where it is known (400 regular, 700 bold), or 0: by the name.</param>
    /// <param name="italic">Whether its letters lean.</param>
    public static IFontFace Plain(string? name = null, int weight = 0, bool italic = false) => PlainFace.Of(PlainFace.WeightOf(name, weight), italic);

    // A plain face that leans says so to a completer that takes a lean, unless the settings give one.
    private static IReadOnlyDictionary<string, string> Leaning(IFontFace font, IFontCompleter completer, IReadOnlyDictionary<string, string> settings) =>
        font is not PlainFace { Leans: true } || !completer.Keys.Contains("slant") || settings.ContainsKey("slant") ? settings
            : new Dictionary<string, string>(settings, StringComparer.OrdinalIgnoreCase) { ["slant"] = "12" };

    // The characters of a text no font has, ascending; those it needs go into `needed`.
    private static SortedSet<int> Lacking(IReadOnlyList<IFontFace> fonts, string text, HashSet<int> needed)
    {
        var lacking = new SortedSet<int>();
        int letter = -1;
        foreach (var rune in text.EnumerateRunes())
        {
            int c = rune.Value;
            var category = Rune.GetUnicodeCategory(rune);
            if (category is UnicodeCategory.Control or UnicodeCategory.Format or UnicodeCategory.LineSeparator or UnicodeCategory.ParagraphSeparator or UnicodeCategory.PrivateUse
                || c is (>= 0xFE00 and <= 0xFE0F) or (>= 0xE0100 and <= 0xE01EF) or 0x034F or 0xFFFD)
            {
                continue;                                                      // nothing to draw, or nothing anyone could make
            }

            bool mark = category is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark or UnicodeCategory.SpacingCombiningMark;
            letter = mark ? letter : c;
            if ((needed.Add(c) || mark) && !Has(fonts, c, mark && letter >= 0 ? letter : c))
            {
                lacking.Add(c);
            }
        }

        return lacking;
    }

    // Whether a font has a character, and the letter it stands on.
    private static bool Has(IReadOnlyList<IFontFace> fonts, int character, int letter)
    {
        for (int i = 0; i < fonts.Count; i++)
        {
            if (fonts[i].Glyph(character) > 0 && (letter == character || fonts[i].Glyph(letter) > 0))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// <paramref name="face"/> completed with the characters of <paramref name="options"/>: the one call that completes any
    /// face, wherever it was read (<c>FontCompleters.Complete(face, new("latin-digits,punctuation")).Face</c>).
    /// </summary>
    /// <exception cref="NotSupportedException">The font's licence bits (or a donor's) forbid it and no setting says the caller has the right.</exception>
    /// <exception cref="ArgumentException">A setting that does not exist, or no character asked for.</exception>
    /// <exception cref="NotRegisteredException">No completer, or no character set, of that name.</exception>
    public static FontCompletion Complete(IFontFace face, FontCompletionOptions options)
    {
        ArgumentNullException.ThrowIfNull(face);
        ArgumentNullException.ThrowIfNull(options);
        var completer = Get(options.Completer);
        return completer.Complete(new FontCompletionRequest(face, CharacterList.Parse(options.Characters).CodePoints, completer.Read(options.Settings)) { Donors = options.Donors });
    }

    /// <summary>Each of <paramref name="faces"/> completed (<see cref="Complete(IFontFace, FontCompletionOptions)"/>), in order: the faces alone.</summary>
    /// <exception cref="NotSupportedException">A font's licence bits (or a donor's) forbid it and no setting says the caller has the right.</exception>
    /// <exception cref="ArgumentException">A setting that does not exist, or no character asked for.</exception>
    /// <exception cref="NotRegisteredException">No completer, or no character set, of that name.</exception>
    public static IReadOnlyList<IFontFace> Complete(IReadOnlyList<IFontFace> faces, FontCompletionOptions options)
    {
        ArgumentNullException.ThrowIfNull(faces);
        ArgumentNullException.ThrowIfNull(options);
        var completer = Get(options.Completer);
        var settings = completer.Read(options.Settings);
        var characters = CharacterList.Parse(options.Characters).CodePoints;
        var completed = new IFontFace[faces.Count];
        for (int i = 0; i < completed.Length; i++)
        {
            completed[i] = completer.Complete(new FontCompletionRequest(faces[i], characters, settings) { Donors = options.Donors }).Face;
        }

        return completed;
    }

    // The app's settings and the library's, read from the same options (the library's null when it refuses them).
    private sealed class GuardedSettings(FontCompleterSettings app, FontCompleterSettings? library, IReadOnlyDictionary<string, string> options) : FontCompleterSettings(options)
    {
        public FontCompleterSettings App => app;

        public FontCompleterSettings? Library => library;
    }

    // An app's completer over the library's: a failed font is completed by the library's, or both are compared on a sample.
    private sealed class GuardedCompleter(Slot slot, IFontCompleter app, IFontCompleter library) : IFontCompleter
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public IReadOnlySet<string> Keys => app.Keys;

        public FontCompleterSettings Read(IReadOnlyDictionary<string, string> options)
        {
            var own = app.Read(options);
            FontCompleterSettings? theirs;
            try
            {
                theirs = library.Read(PageOptions.Only(options, library.Keys));
            }
            catch (ArgumentException)
            {
                theirs = null;
            }

            return new GuardedSettings(own, theirs, options);
        }

        public FontCompletion Complete(FontCompletionRequest request)
        {
            ArgumentNullException.ThrowIfNull(request);
            var (own, theirs) = request.Settings is GuardedSettings g ? (g.App, g.Library) : (request.Settings, request.Settings);
            var mine = request with { Settings = own };
            if (theirs is null)
            {
                return app.Complete(mine);
            }

            var forLibrary = request with { Settings = theirs };
            return slot.Call(() => app.Complete(mine), () => library.Complete(forLibrary), (a, b) => Comparisons.Exact(Described(a), Described(b)));
        }

        // Each wanted character's way and advance (ids may differ between completers).
        private static string Described(FontCompletion made) =>
            string.Join("; ", made.Characters.Select(c => string.Create(CultureInfo.InvariantCulture, $"{c.CodePoint:X4} {c.Way} {made.Face.Advance(c.Glyph)}")));
    }
}
