// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>
/// "matched": a font completed to its own look. What a font looks like is read from its own ink (<see cref="FontStyle"/>:
/// heights, pen, lean, dots, stroke ends, spacing), and each character it lacks is, in this order, found (its glyph under
/// a name, a symbol font's code, a presentation form or a character that looks the same), composed from the font's own
/// glyphs, taken from a donor and restyled, or drawn from strokes (<see cref="GlyphMaker"/>), each way switched by a
/// setting. New glyphs follow the font's own, which are never changed, and join its layout tables
/// (<see cref="LayoutExtension"/>). How each character is made is data (<see cref="CompletionData"/>), which
/// <see cref="DataKey"/> replaces key by key. Characters are made on several threads and numbered in their own order, so
/// the font is the same on any number of them. The completer holds no state.
/// </summary>
internal sealed class MatchedFontCompleter : IFontCompleter
{
    /// <summary>Whether a character may be answered by a glyph the font has under another name or character (on unless set).</summary>
    internal const string FoundKey = "found";

    /// <summary>Whether glyphs are put together from the font's own (on unless set).</summary>
    internal const string ComposedKey = "composed";

    /// <summary>Whether glyphs are taken from the donors given (on unless set).</summary>
    internal const string TakenKey = "taken";

    /// <summary>Whether glyphs are drawn from strokes (on unless set).</summary>
    internal const string DrawnKey = "drawn";

    /// <summary>Whether a symbol font's codes (U+F000 and on) answer for the characters below U+0100, as renderers read them (on unless set).</summary>
    internal const string SymbolKey = "symbol";

    /// <summary>Whether marks that have no place on a letter, or over another mark, are given one (on unless set).</summary>
    internal const string AnchorsKey = "anchors";

    /// <summary>Whether the caller has the right to change a font whose licence bits forbid it (off unless set).</summary>
    internal const string RightsKey = "rights";

    /// <summary>The missing glyph (glyph 0) of a font that has none drawn: "auto" (drawn when U+FFFD is wanted; the default), "draw" or "keep".</summary>
    internal const string MissingKey = "notdef";

    /// <summary>How drawn strokes end: "auto" (as the font's do; the default), "round" or "flat".</summary>
    internal const string EndsKey = "ends";

    /// <summary>How far drawn glyphs lean to the right: "auto" (as the font does; the default) or degrees from -40 to 40.</summary>
    internal const string SlantKey = "slant";

    /// <summary>The pen new strokes are drawn with, a share of the font's (0.2 to 5; 1 unless set).</summary>
    internal const string PenKey = "pen";

    /// <summary>The space between a letter and its mark, a share of the font's own (0 to 5; 1 unless set).</summary>
    internal const string GapKey = "gap";

    /// <summary>How far a new glyph's curves may stray as TrueType's, in font units ("auto": as fonts are written, <see cref="FontWriteOptions.CurveTolerance"/>; the default).</summary>
    internal const string ToleranceKey = "tolerance";

    /// <summary>A file of glyph data over the library's own, key by key (none unless set).</summary>
    internal const string DataKey = "data";

    /// <summary>The threads characters are made on: "auto" (<see cref="ComputeResources.MaxCpuThreads"/>; the default) or 1 to 1,024 (1: one thread).</summary>
    internal const string ThreadsKey = "threads";

    private static readonly OptionKeys Own = new(FoundKey, ComposedKey, TakenKey, DrawnKey, SymbolKey, AnchorsKey, RightsKey, MissingKey, EndsKey, SlantKey, PenKey, GapKey,
        ToleranceKey, DataKey, ThreadsKey);

    private static readonly Settings Defaults = new(PageOptions.None);

    /// <inheritdoc/>
    public string Name => FontCompleters.Matched;

    /// <inheritdoc/>
    public string Summary => "each lacking character found under another name, composed from the font's own glyphs, taken from a donor and restyled, or drawn from strokes, to the "
                             + "heights, pen, lean, dots and spacing read from the font's ink; joining forms, ligatures and marks' places added to its layout tables";

    /// <inheritdoc/>
    public IReadOnlySet<string> Keys => Own;

    /// <inheritdoc/>
    public FontCompleterSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? Defaults : new Settings(options);
    }

    // One wanted character: itself, or the joining form (of a letter or a ligature) its code stands for.
    private readonly record struct Unit(int Character, int Letter, RequiredLigature? Ligature, string? Form);

    // One glyph a unit came to: its form, how it was made and its outline as the font holds it.
    private readonly record struct Piece(string? Form, MadeShape Made, GlyphOutline Outline);

    // What a unit came to: its glyphs, or a blank, or why there is none.
    private sealed record Outcome(Piece[] Pieces, (int Own, int Advance, string How)? Blank, string? Lacking);

    /// <inheritdoc/>
    public FontCompletion Complete(FontCompletionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var own = request.Settings as Settings ?? (Settings)Read(request.Settings.Options);
        CheckRights(request.Face, own, "The font");
        foreach (var donor in request.Donors)
        {
            CheckRights(donor, own, "The donor font");
        }

        var data = own.Data;
        int[] wanted = [.. request.Characters.Distinct().Order()];
        var notes = new List<string>();
        var font = new SourceFont(request.Face, data, request.Known, names: own.Found, symbol: own.Found && own.Symbol);
        var style = new FontStyle(font, data, new StyleChoice(own.Pen, own.Round, own.Slope));
        var donors = own.Taken
            ? request.Donors.Select(d => new FontStyle(new SourceFont(d, data, null, names: true, symbol: true), data, new StyleChoice(1, null, null))).ToArray()
            : [];
        var maker = new GlyphMaker(font, style, data, donors, new MakerSteps(own.Composed, donors.Length > 0, own.Drawn), own.Gap);
        double tolerance = own.Tolerance ?? new FontWriteOptions().CurveTolerance;

        // Each wanted character on its own, then the ligatures their letters need.
        var codes = FormCodes(data);
        var asked = wanted.ToFrozenSet();
        var units = new List<Unit>(wanted.Length);
        foreach (int c in wanted)
        {
            units.Add(codes.TryGetValue(c, out var coded) && !font.Has(c) ? coded with { Character = c } : new Unit(c, c, null, null));
        }

        var joining = data.Ligatures.Where(l => l.Components.All(c => asked.Contains(c) || font.Has(c)) && (l.Components.Any(asked.Contains))).ToList();
        var outcomes = new Outcome[units.Count + joining.Count];
        int done = 0;
        void Make(int i)
        {
            outcomes[i] = i < units.Count ? MakeUnit(units[i], font, maker, data, own, tolerance) : MakeLigature(joining[i - units.Count], maker, tolerance);
            if (i < units.Count)
            {
                request.Progress?.Report(Interlocked.Increment(ref done));
            }
        }

        int threads = own.Threads > 0 ? own.Threads : ComputeResources.MaxCpuThreads;
        if (threads > 1 && outcomes.Length > 1)
        {
            Parallel.For(0, outcomes.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, Make);
        }
        else
        {
            for (int i = 0; i < outcomes.Length; i++)
            {
                Make(i);
            }
        }

        // The new glyphs numbered in the characters' order, one for every outline and advance alike.
        var added = new List<AddedGlyph>();
        var numbered = new Dictionary<string, int>(StringComparer.Ordinal);
        var names = (PostNames.Each(request.Face.Table("post").Span, request.Face.GlyphCount) ?? []).Where(n => n is not null).ToHashSet(StringComparer.Ordinal);
        int first = request.Face.GlyphCount;
        int Number(GlyphOutline outline, double advance, bool mark, string name)
        {
            int whole = (int)Math.Clamp(Math.Round(advance), 0, MadeFontFaceBuilder.MostAdvance);
            string key = Key(outline, whole, mark);
            if (!numbered.TryGetValue(key, out int glyph))
            {
                numbered[key] = glyph = first + added.Count;
                while (!names.Add(name))
                {
                    name += ".new";
                }

                added.Add(new AddedGlyph(outline, whole, name));
            }

            return glyph;
        }

        var characters = new Dictionary<int, int>();
        var forms = new Dictionary<(int Letter, string Form), int>();
        var report = new List<CompletedCharacter>(wanted.Length);
        for (int i = 0; i < units.Count; i++)
        {
            report.Add(Settle(units[i], outcomes[i], font, Number, characters, forms));
        }

        Separate(font, report, characters, forms, added, names, tolerance);
        var written = new List<(RequiredLigature Ligature, string Form, int Glyph)>();
        var ligatures = new List<CompletedCharacter>();
        for (int i = 0; i < joining.Count; i++)
        {
            ligatures.Add(SettleLigature(joining[i], outcomes[units.Count + i], Number, written));
        }

        if (first + added.Count > 0xFFFF)
        {
            throw new NotSupportedException($"{font.Name} has {first} glyphs and would need {added.Count} more: a font holds 65,535 at most. Ask for fewer characters.");
        }

        AddedGlyph? missing = null;
        if (own.Missing != "keep" && data.Missing >= 0 && first > 0 && font.Shape(0).IsEmpty)
        {
            if ((own.Missing == "draw" || asked.Contains(0xFFFD)) && maker.Make(data.Missing, null) is { } box)
            {
                missing = new AddedGlyph(GlyphEncoder.Whole(box.Shape.ToOutline(), tolerance), (int)Math.Round(box.Advance), ".notdef");
                notes.Add("The font's missing glyph (glyph 0) had no ink: it is drawn.");
            }
            else
            {
                notes.Add("The font's missing glyph (glyph 0) has no ink: a character the font lacks shows as nothing.");
            }
        }

        if (font.Foreign.Keys.Where(asked.Contains).ToList() is { Count: > 0 } foreign)
        {
            notes.Add($"The font writes {string.Join(", ", foreign.Select(c => $"{GlyphMaker.Named(c)} as {GlyphMaker.Named(font.Foreign[c])}"))}: they are left as they are.");
        }

        var face = new CompletedFontFace(request.Face, characters, added) { Missing = missing };
        var rules = FormRules(face, font, data, asked, forms);
        var joined = LigatureRules(font, written, forms, asked, notes);
        var layout = new LayoutExtension(font, style, data, asked, own.Anchors, own.Gap).Extend(face, rules, joined, notes);
        if (added.Count == 0 && characters.Count == 0 && missing is null && layout is { Gsub: null, Gdef: null, Gpos: null })
        {
            return new FontCompletion(request.Face, report) { Ligatures = ligatures, Notes = notes };
        }

        foreach (int c in wanted)
        {
            if (IsBlank(data, c) && UnicodeText.IsDefaultIgnorable(c) && font.Has(c))
            {
                notes.Add($"{GlyphMaker.Named(c)} has ink in this font, which renderers do not show.");
            }
        }

        return new FontCompletion(face.With(layout.Gsub, layout.Gdef, layout.Gpos), report) { Ligatures = ligatures, Layout = layout.Added, Notes = notes };
    }

    // Licence bits that forbid any change without the owner's leave: the restricted bit alone.
    private static void CheckRights(IFontFace face, Settings own, string what)
    {
        var os2 = face.Table("OS/2").Span;
        if (!own.Rights && os2.Length >= 10 && (Bytes.U16(os2, 8) & 0xF) == 2)
        {
            throw new NotSupportedException($"{what} {face.Family} {face.Style} may not be changed: its licence bits (OS/2 fsType 0x0002, restricted) forbid it without its owner's "
                + $"permission. Set {RightsKey}=on if you have it.");
        }
    }

    private static string Key(GlyphOutline outline, int advance, bool mark)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(MemoryMarshal.AsBytes(outline.Verbs.Span));
        hash.AppendData(MemoryMarshal.AsBytes(outline.Points.Span));
        return string.Create(CultureInfo.InvariantCulture, $"{advance} {(mark ? 1 : 0)} {Convert.ToHexString(hash.GetHashAndReset())}");
    }

    // The characters that stand for a joining form of a letter or a ligature.
    private static Dictionary<int, Unit> FormCodes(CompletionData data)
    {
        var codes = new Dictionary<int, Unit>();
        string[] order = ["isol", "fina", "init", "medi"];
        foreach (var letter in data.Letters.Values)
        {
            for (int i = 0; i < order.Length; i++)
            {
                if (UnicodeText.PresentationForm(letter.Character, i) is { } code && letter.Skeleton.Forms.ContainsKey(order[i]))
                {
                    codes.TryAdd(code, new Unit(code, letter.Character, null, order[i]));
                }
            }
        }

        foreach (var ligature in data.Ligatures)
        {
            foreach (var (form, code) in ligature.Codes)
            {
                codes.TryAdd(code, new Unit(code, ligature.Components[0], ligature, form));
            }
        }

        return codes;
    }

    // ---- making ----

    private static bool IsBlank(CompletionData data, int character, int depth = 0) =>
        depth < 8 && data.Glyphs.TryGetValue(character, out var recipes) && Array.Exists(recipes, r => r.Blank is not null || (r.Same >= 0 && IsBlank(data, r.Same, depth + 1)));

    private static Outcome MakeUnit(Unit unit, SourceFont font, GlyphMaker maker, CompletionData data, Settings own, double tolerance)
    {
        int c = unit.Character;
        if (IsBlank(data, c))
        {
            return new Outcome([], BlankOf(c, font, maker, data, own, 0), "a space or format character with no width to give it");
        }

        string?[] forms = unit.Form is not null ? [unit.Form]
            : data.Letters.TryGetValue(c, out var letter) ? [.. CompletionData.Forms.Where(letter.Skeleton.Forms.ContainsKey)] : [null];
        var pieces = new List<Piece>(forms.Length);
        string? lacking = null;
        foreach (string? form in forms)
        {
            var made = unit.Ligature is { } ligature ? maker.Ligature(ligature, form!) : maker.Make(unit.Letter, form);
            if (unit.Form is not null && made is { Way: FontCompletionWay.Present })
            {
                // The font writes the form, though not under this character: its glyph, or its glyphs as one.
                string of = $"the font's {form} form of {(unit.Ligature is { } joined ? string.Join(" ", joined.Components.Select(GlyphMaker.Named)) : GlyphMaker.Named(unit.Letter))}";
                made = made.Own > 0 ? made with { Way = FontCompletionWay.Found, How = of } : made with { Way = FontCompletionWay.Composed, How = of + ", its glyphs as one" };
            }

            if (made is null && form is null && !font.Hidden.ContainsKey(c) && font.Given.Glyph(c) is > 0 and var blank)
            {
                made = new MadeShape(GlyphShape.Empty, font.Given.Advance(blank), FontCompletionWay.Present, "its glyph has no ink", blank);
            }

            if (made is null)
            {
                lacking ??= (form is null ? "" : $"no {form} form: ") + Why(c, data, own);
                continue;
            }

            pieces.Add(new Piece(form, made, Outlined(made, tolerance)));
        }

        // What a font map had drawn in stays where no way of making the character is on.
        if (lacking is not null && font.StandIn(c) is > 0 and var drawn)
        {
            return new Outcome([new Piece(null, new MadeShape(font.Shape(drawn), font.Given.Advance(drawn), FontCompletionWay.Found, "the glyph the font map drew in", drawn), GlyphOutline.Empty)], null, null);
        }

        return new Outcome([.. pieces], null, lacking);
    }

    private static Outcome MakeLigature(RequiredLigature ligature, GlyphMaker maker, double tolerance)
    {
        var pieces = new List<Piece>();
        string? lacking = null;
        foreach (string form in CompletionData.Forms)
        {
            if (!ligature.Skeleton.Forms.ContainsKey(form))
            {
                continue;
            }

            if (maker.Ligature(ligature, form) is { } made)
            {
                pieces.Add(new Piece(form, made, Outlined(made, tolerance)));
            }
            else
            {
                lacking ??= $"no {form} form: the ways that would make it are switched off";
            }
        }

        return new Outcome([.. pieces], null, lacking);
    }

    // The outline of a new glyph, as a TrueType font gives it back.
    private static GlyphOutline Outlined(MadeShape made, double tolerance) =>
        made.Own > 0 || made.Way == FontCompletionWay.Present ? GlyphOutline.Empty : GlyphEncoder.Whole(made.Shape.ToOutline(), tolerance);

    private static string Why(int character, CompletionData data, Settings own)
    {
        bool known = data.Glyphs.ContainsKey(character) || data.Letters.ContainsKey(character) || Decomposes(character);
        return !known ? "the glyph data has no way to make it and no donor has it"
            : own.Drawn ? "its parts are neither in the font nor in the glyph data" : "the ways that would make it are switched off, and no donor has it";
    }

    private static bool Decomposes(int character)
    {
        Span<int> parts = stackalloc int[UnicodeNormalization.MaxDecompositionLength(false)];
        return UnicodeNormalization.Decompose(character, parts, compatibility: false) > 1;
    }

    // A character with no ink: the font's own glyph for it (or for one as wide), else a new one of its width.
    private static (int Own, int Advance, string How)? BlankOf(int character, SourceFont font, GlyphMaker maker, CompletionData data, Settings own, int depth)
    {
        if (font.Glyph(character) is > 0 and var glyph)
        {
            return (glyph, font.Face.Advance(glyph), font.Reached.TryGetValue(character, out var reached) ? reached.How : "");
        }

        foreach (var recipe in data.Glyphs.GetValueOrDefault(character) ?? [])
        {
            if (recipe.Same >= 0 && own.Found && depth < 8 && BlankOf(recipe.Same, font, maker, data, own, depth + 1) is { } same && (same.Own > 0 || depth > 0 || recipe.Same != character))
            {
                return same with { How = same.Own > 0 ? $"the same glyph as {GlyphMaker.Named(recipe.Same)}" : $"as wide as {GlyphMaker.Named(recipe.Same)}" };
            }

            if (recipe.Blank is { } blank)
            {
                double width = blank.Em * font.Units;
                if (blank.Of >= 0)
                {
                    width = (maker.Make(blank.Of, null)?.Advance ?? 0.5 * font.Units) * blank.Factor;
                }

                return (0, (int)Math.Round(width), width > 0 ? string.Create(CultureInfo.InvariantCulture, $"{Math.Round(width)} units wide") : "no width");
            }
        }

        return null;
    }

    // ---- numbering ----

    private static string NameOf(int character, string? form) =>
        (character <= 0xFFFF ? $"uni{character:X4}" : $"u{character:X}") + (form is null or "isol" ? "" : "." + form);

    private static CompletedCharacter Settle(Unit unit, Outcome outcome, SourceFont font, Func<GlyphOutline, double, bool, string, int> number,
        Dictionary<int, int> characters, Dictionary<(int, string), int> forms)
    {
        int c = unit.Character;
        string text = Rune.IsValid(c) ? char.ConvertFromUtf32(c) : "\uFFFD";
        void Answer(int glyph)
        {
            if (font.Given.Glyph(c) != glyph)
            {
                characters[c] = glyph;
            }
        }

        if (outcome.Blank is { } blank)
        {
            bool present = blank.Own > 0 && font.Given.Glyph(c) == blank.Own;
            int glyph = blank.Own > 0 ? blank.Own : number(GlyphOutline.Empty, blank.Advance, UnicodeText.IsMark(c), NameOf(c, null));
            Answer(glyph);
            var way = present ? FontCompletionWay.Present : blank.Own > 0 ? FontCompletionWay.Found : FontCompletionWay.Blank;
            return new CompletedCharacter(text, way, glyph, blank.How) { Glyphs = [new CompletedGlyph(null, glyph, way)] };
        }

        if (outcome.Pieces.Length == 0)
        {
            return new CompletedCharacter(text, FontCompletionWay.LeftOut, 0, string.Join("; ", new[] { outcome.Lacking, font.Hidden.GetValueOrDefault(c) }.Where(s => s is { Length: > 0 })));
        }

        var last = FontCompletionWay.Present;
        var glyphs = new List<CompletedGlyph>(outcome.Pieces.Length);
        var how = new List<string>();
        bool mark = UnicodeText.IsMark(c);
        foreach (var piece in outcome.Pieces)
        {
            var (form, made, outline) = piece;
            int glyph = made.Own > 0 ? made.Own : made.Way == FontCompletionWay.Present ? Math.Max(0, font.Glyph(c)) : number(outline, made.Advance, mark, NameOf(c, form));
            glyphs.Add(new CompletedGlyph(form, glyph, made.Way));
            last = made.Way > last ? made.Way : last;
            if (made.How.Length > 0 && !how.Contains(made.How))
            {
                how.Add(made.How);
            }

            // (A letter the font writes alone through its rules, by another glyph than the one it is mapped to, stays mapped to its own.)
            if ((unit.Form is not null || form is null or "isol") && (made.Way != FontCompletionWay.Present || font.Given.Glyph(c) <= 0))
            {
                Answer(made.Own == 0 && made.Way == FontCompletionWay.Present ? Math.Max(0, font.Glyph(c)) : glyph);
            }

            if (form is not null && unit.Form is null && (made.Own > 0 || made.Way != FontCompletionWay.Present))
            {
                forms[(c, form)] = glyph;
            }
        }

        if (outcome.Lacking is { } lacking)
        {
            last = FontCompletionWay.LeftOut;
            how.Add(lacking);
        }

        if (forms.ContainsKey((c, "isol")) && font.Glyph(c) > 0 && font.Stands(c) is not "isol" and var stands)
        {
            how.Add($"the font's glyph for it is its {stands} form");
        }

        if (last != FontCompletionWay.Found && font.Hidden.TryGetValue(c, out string? hidden))
        {
            how.Add(hidden);
        }

        return new CompletedCharacter(text, last, characters.TryGetValue(c, out int to) ? to : Math.Max(0, font.Given.Glyph(c)), string.Join("; ", how)) { Glyphs = glyphs };
    }

    // A new letter that looks like another alone but joins otherwise gets a glyph of its own for it: a font's rules know a
    // letter by its glyph, so of two letters on one glyph only one would find its forms.
    private static void Separate(SourceFont font, List<CompletedCharacter> report, Dictionary<int, int> characters, Dictionary<(int Letter, string Form), int> forms,
        List<AddedGlyph> added, HashSet<string?> names, double tolerance)
    {
        int first = font.Given.GlyphCount;
        var owners = new Dictionary<int, int>();
        ReadOnlySpan<int> FormOf(int letter, string form) => forms.TryGetValue((letter, form), out int glyph) ? new[] { glyph } : font.Draw(letter, form)?.Glyphs;
        bool Alike(int a, int b) => FormOf(a, "init").SequenceEqual(FormOf(b, "init")) && FormOf(a, "medi").SequenceEqual(FormOf(b, "medi")) && FormOf(a, "fina").SequenceEqual(FormOf(b, "fina"));
        for (int i = 0; i < report.Count; i++)
        {
            int letter = report[i].CodePoint;
            if (UnicodeText.Joining(letter) is not (JoiningType.D or JoiningType.R) || !characters.TryGetValue(letter, out int glyph) || !forms.ContainsKey((letter, "isol")))
            {
                continue;
            }

            if (owners.Count == 0)
            {
                foreach (int c in font.Joiners)
                {
                    owners.TryAdd(font.Given.Glyph(c), c);
                }
            }

            if (owners.TryAdd(glyph, letter) || Alike(owners[glyph], letter))
            {
                continue;
            }

            string name = NameOf(letter, null);
            while (!names.Add(name))
            {
                name += ".new";
            }

            int own = first + added.Count, like = owners[glyph];
            added.Add(glyph >= first ? added[glyph - first] with { Name = name }
                : new AddedGlyph(GlyphEncoder.Whole(font.Shape(glyph).ToOutline(), tolerance), font.Given.Advance(glyph), name));
            characters[letter] = forms[(letter, "isol")] = own;
            owners[own] = letter;
            var was = report[i];
            var way = was.Way == FontCompletionWay.Found ? FontCompletionWay.Composed : was.Way;
            string how = $"a glyph of its own, as it joins otherwise than {GlyphMaker.Named(like)}";
            report[i] = was with
            {
                Way = way, Glyph = own, How = was.How.Length > 0 ? was.How + "; " + how : how,
                Glyphs = [.. was.Glyphs.Select(g => g.Form is null or "isol" ? g with { Glyph = own, Way = g.Way == FontCompletionWay.Found ? FontCompletionWay.Composed : g.Way } : g)],
            };
        }
    }

    private static CompletedCharacter SettleLigature(RequiredLigature ligature, Outcome outcome, Func<GlyphOutline, double, bool, string, int> number,
        List<(RequiredLigature, string, int)> written)
    {
        string text = string.Concat(ligature.Components.Select(char.ConvertFromUtf32)), name = string.Join('_', ligature.Components.Select(c => NameOf(c, null)));
        var last = FontCompletionWay.Present;
        var glyphs = new List<CompletedGlyph>();
        var how = new List<string>();
        foreach (var (form, made, outline) in outcome.Pieces)
        {
            int glyph = made.Own;
            if (made.Way != FontCompletionWay.Present)
            {
                glyph = made.Own > 0 ? made.Own : number(outline, made.Advance, false, name + (form == "isol" ? "" : "." + form));
                written.Add((ligature, form!, glyph));
            }

            glyphs.Add(new CompletedGlyph(form, glyph, made.Way));
            last = made.Way > last ? made.Way : last;
            if (made.How.Length > 0 && !how.Contains(made.How))
            {
                how.Add(made.How);
            }
        }

        if (outcome.Lacking is { } lacking)
        {
            last = FontCompletionWay.LeftOut;
            how.Add(lacking);
        }

        return new CompletedCharacter(text, last, glyphs.Count > 0 ? glyphs[0].Glyph : 0, string.Join("; ", how)) { Glyphs = glyphs };
    }

    // ---- rules ----

    // The forms no rule of the font gives yet: the new glyphs', and, in a font that joined its letters by their forms' own
    // characters alone, every letter's (renderers leave that off once a font has rules).
    private static List<FormRule> FormRules(CompletedFontFace face, SourceFont font, CompletionData data, FrozenSet<int> asked, Dictionary<(int Letter, string Form), int> forms)
    {
        var rules = new List<FormRule>();
        void Rule(int letter, string form, int to)
        {
            int from = face.Glyph(letter);
            if (from <= 0 || to <= 0)
            {
                return;
            }

            // Nothing to add where the font's rules give the glyph already (or no rule touches the letter's own).
            var given = from == font.Glyph(letter) ? font.Shape(char.ConvertFromUtf32(letter), form) : null;
            bool gives = given is { Length: 1 } && given[0].Glyph == to && (to == from || font.Joins(letter));
            if (!gives && !(given is null && to == from))
            {
                rules.Add(new FormRule(letter, form, from, to));
            }
        }

        var scripts = new HashSet<string>(StringComparer.Ordinal);
        foreach (var ((letter, form), glyph) in forms.OrderBy(f => f.Key.Letter).ThenBy(f => Array.IndexOf(CompletionData.Forms, f.Key.Form)))
        {
            if (form != "isol")
            {
                Rule(letter, form, glyph);
            }

            if (!font.Joins(letter))
            {
                scripts.Add(UnicodeText.Script(letter));
            }
        }

        if (rules.Count > 0 && scripts.Count > 0)
        {
            foreach (int c in font.Joiners)
            {
                // Without rules renderers show a letter alone by its form's own character, where the font has one.
                if (scripts.Contains(UnicodeText.Script(c)) && font.Presentation(c, "isol") is > 0 and var alone && alone != face.Glyph(c))
                {
                    Rule(c, "isol", alone);
                }

                if (asked.Contains(c) || !scripts.Contains(UnicodeText.Script(c)))
                {
                    continue;
                }

                foreach (string form in CompletionData.Forms)
                {
                    if (form != "isol" && font.Draw(c, form) is { Glyphs: [var glyph] } && glyph != face.Glyph(c))
                    {
                        Rule(c, form, glyph);
                    }
                }
            }
        }

        return rules;
    }

    private static List<LigatureRule> LigatureRules(SourceFont font, List<(RequiredLigature Ligature, string Form, int Glyph)> written,
        Dictionary<(int Letter, string Form), int> forms, FrozenSet<int> asked, List<string> notes)
    {
        var rules = new List<LigatureRule>();
        foreach (var (ligature, form, glyph) in written)
        {
            int[] parts = ligature.Components;
            var components = new int[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                bool before = i > 0 || form is "medi" or "fina", after = i < parts.Length - 1 || form is "init" or "medi";
                string of = before ? after ? "medi" : "fina" : after ? "init" : "isol";
                components[i] = forms.TryGetValue((parts[i], of), out int known) ? known : font.Draw(parts[i], of) is { Glyphs: [var one] } ? one : 0;
            }

            if (Array.TrueForAll(components, g => g > 0))
            {
                if (!rules.Exists(r => r.Components.AsSpan().SequenceEqual(components)))
                {
                    rules.Add(new LigatureRule(ligature, components, glyph));
                }
            }
            else
            {
                notes.Add($"{string.Join(" ", parts.Select(GlyphMaker.Named))} ({form}) is made, but the font writes one of its letters with several glyphs, so no rule joins them.");
            }
        }

        return rules;
    }

    // ---- settings ----

    private sealed class Settings : FontCompleterSettings
    {
        private readonly CompletionData? _data;

        public Settings(IReadOnlyDictionary<string, string> options)
            : base(options)
        {
            foreach (var (raw, value) in options)
            {
                string key = raw.ToLowerInvariant();
                string what = $"The font completer matched's {key}";
                switch (key)
                {
                    case FoundKey: Found = PageOptions.Switch(what, value); break;
                    case ComposedKey: Composed = PageOptions.Switch(what, value); break;
                    case TakenKey: Taken = PageOptions.Switch(what, value); break;
                    case DrawnKey: Drawn = PageOptions.Switch(what, value); break;
                    case SymbolKey: Symbol = PageOptions.Switch(what, value); break;
                    case AnchorsKey: Anchors = PageOptions.Switch(what, value); break;
                    case RightsKey: Rights = PageOptions.Switch(what, value); break;
                    case MissingKey: Missing = PageOptions.Choice(what, value, "auto", "draw", "keep"); break;
                    case EndsKey: Round = PageOptions.Choice(what, value, "auto", "round", "flat") switch { "round" => true, "flat" => false, _ => null }; break;
                    case SlantKey: Slope = IsAuto(value) ? null : PortableMath.Tan(PageOptions.Number(what, value, -40, 40) * Math.PI / 180); break;
                    case PenKey: Pen = PageOptions.Number(what, value, 0.2f, 5f); break;
                    case GapKey: Gap = PageOptions.Number(what, value, 0f, 5f); break;
                    case ToleranceKey: Tolerance = IsAuto(value) ? null : PageOptions.Number(what, value, 1e-3f, 1000f); break;
                    case DataKey: _data = Load(what, value); break;
                    case ThreadsKey: Threads = IsAuto(value) ? 0 : PageOptions.Integer(what, value, 1, 1024); break;
                    default: throw new ArgumentException($"The font completer matched does not take '{raw}'; it takes: {Own}.", nameof(options));
                }
            }
        }

        public bool Found { get; } = true;

        public bool Composed { get; } = true;

        public bool Taken { get; } = true;

        public bool Drawn { get; } = true;

        public bool Symbol { get; } = true;

        public bool Anchors { get; } = true;

        public bool Rights { get; }

        public string Missing { get; } = "auto";

        public bool? Round { get; }

        public double? Slope { get; }

        public double Pen { get; } = 1;

        public double Gap { get; } = 1;

        public double? Tolerance { get; }

        public CompletionData Data => _data ?? CompletionData.Library;

        public int Threads { get; }

        private static bool IsAuto(string value) => value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase);

        private static CompletionData Load(string what, string path)
        {
            try
            {
                return CompletionData.With(path.Trim());
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException)
            {
                throw new ArgumentException($"{what}: {e.Message}", nameof(path), e);
            }
        }
    }
}
