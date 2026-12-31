// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>A joining form's substitution a font needs: the letter's glyph becomes the form's.</summary>
internal readonly record struct FormRule(int Letter, string Form, int From, int To);

/// <summary>A ligature's substitution a font needs: the glyphs of its letters' forms become one.</summary>
internal readonly record struct LigatureRule(RequiredLigature Ligature, int[] Components, int Glyph);

/// <summary>The layout tables of a completed font (null: the font's own do) and what they gained.</summary>
internal readonly record struct ExtendedLayout(byte[]? Gsub, byte[]? Gdef, byte[]? Gpos, FontLayoutAdditions Added);

/// <summary>
/// Joins new glyphs to a font's layout: the substitutions of their joining forms and ligatures, and a place for every
/// mark on every letter (and part of a ligature) and over (or under) every other mark that has none: where the font puts
/// a mark like it on that letter, else by the ink, as far off it as the font's own marks stand. A place the font has is
/// never changed.
/// </summary>
internal sealed class LayoutExtension(SourceFont font, FontStyle style, CompletionData data, IReadOnlySet<int> wanted, bool anchors, double gapScale)
{
    private enum MarkSide
    {
        Above, Below, Touching, Around,
    }

    private sealed record MarkGlyph(int Glyph, int Character, Extent Box, MarkSide Side, double Share, bool Wanted)
    {
        /// <summary>For two marks in one glyph, one over the letter and one under it: the space between them, where the letter goes.</summary>
        public (double Low, double High) Open { get; init; }
    }

    /// <summary>A glyph marks sit on: its ink, a text that shows it (none where only a word does), and how many letters it stands for.</summary>
    private sealed record Seat(int Glyph, GlyphShape Shape, string Text, string? Form, int Parts, bool Wanted);

    /// <summary>A letter with a part of its own written in its bowl (a hamza, dots): a mark set on the part would run into the letter, so it goes over the two.</summary>
    private sealed record Bowl(Seat Whole, SortedSet<int> Parts);

    public ExtendedLayout Extend(CompletedFontFace face, IReadOnlyList<FormRule> forms, IReadOnlyList<LigatureRule> ligatures, List<string> notes)
    {
        var layout = FontLayout.For(font.Given);
        byte[]? gsub = null, gpos = null;
        var added = default(FontLayoutAdditions);
        if (forms.Count + ligatures.Count > 0)
        {
            var editor = new LayoutEditor(layout.Substitutions, positioning: false);
            foreach (var group in forms.GroupBy(f => string.Join(' ', TagsOf(f.Letter))).OrderBy(g => g.Key, StringComparer.Ordinal))
            {
                foreach (string form in CompletionData.Forms)
                {
                    var rules = new SortedDictionary<int, int>();
                    foreach (var rule in group)
                    {
                        if (rule.Form == form && !rules.TryAdd(rule.From, rule.To) && rules[rule.From] != rule.To)
                        {
                            notes.Add($"{GlyphMaker.Named(rule.Letter)} joins as another letter does ({form}): the font draws the two with one glyph.");
                        }
                    }

                    if (rules.Count > 0)
                    {
                        editor.Add(TagsOf(group.First().Letter), form, new LayoutEditor.AddedLookup(1, 0, -1, [LayoutEditor.Single(rules)], editor.OwnLookups));
                        added = added with { Forms = added.Forms + rules.Count };
                    }
                }
            }

            foreach (var group in ligatures.GroupBy(l => (Tags: string.Join(' ', TagsOf(l.Ligature.Components[0])), l.Ligature.Feature)))
            {
                var rules = group.Select(l => (l.Components, l.Glyph)).ToList();
                editor.Add(TagsOf(group.First().Ligature.Components[0]), group.Key.Feature,
                    new LayoutEditor.AddedLookup(4, Lookup.IgnoreMarks, -1, [LayoutEditor.Ligatures(rules)], editor.OwnLookups));
                added = added with { Ligatures = added.Ligatures + rules.Count };
            }

            gsub = Written(editor, "GSUB", notes);
            if (gsub is null)
            {
                added = default;
            }
        }

        // The glyphs' classes first (shaping reads them), then the marks' places on what shaping gives, then the sets the
        // new places filter marks by.
        var marks = AllMarks(face);
        int old = font.Given.GlyphCount;
        int[] ligatureGlyphs = [.. ligatures.Select(l => l.Glyph).Where(g => g >= old)];
        bool classed = NeedsDefinitions(face, layout, marks, gsub is not null);
        byte[]? gdef = classed ? Definitions(face, layout, marks, ligatureGlyphs, [], notes) : null;
        if (anchors && marks.Count > 0)
        {
            var sets = new List<List<int>>();
            var editor = new LayoutEditor(layout.Positions, positioning: true);
            var view = new SourceFont(face.With(gsub, gdef, null), data, null, names: false, symbol: false);
            int ownSets = OwnSets().Count;
            foreach (var group in data.Layouts)
            {
                if (marks.TryGetValue(group, out var own) && own.Count > 0)
                {
                    var (bases, stacked) = Places(editor, view, group, own, sets, ownSets);
                    added = added with { BaseAnchors = added.BaseAnchors + bases, MarkAnchors = added.MarkAnchors + stacked };
                }
            }

            if (editor.Changed)
            {
                gpos = Written(editor, "GPOS", notes);
                if (gpos is null)
                {
                    added = added with { BaseAnchors = 0, MarkAnchors = 0 };
                }
                else
                {
                    gdef = Definitions(face, layout, marks, ligatureGlyphs, sets, notes);
                }
            }
        }

        return new ExtendedLayout(gsub, gdef, gpos, added);
    }

    private static byte[]? Written(LayoutEditor editor, string table, List<string> notes)
    {
        try
        {
            return editor.Write();
        }
        catch (OverflowException)
        {
            notes.Add($"The font's {table} table is left as it is: with the new glyphs' rules its lists would not fit the table's 16-bit offsets.");
            return null;
        }
    }

    private string[] TagsOf(int character)
    {
        if (data.GroupOf(character) is { } group)
        {
            return group.Tags;
        }

        string script = UnicodeText.Script(character);
        return data.Layouts.Find(l => l.Letters.Any(c => UnicodeText.Script(c) == script))?.Tags ?? [.. OpenTypeTags.Scripts(script)];
    }

    // ---- marks and letters ----

    private Dictionary<LayoutGroup, List<MarkGlyph>> AllMarks(CompletedFontFace face)
    {
        var all = new Dictionary<LayoutGroup, List<MarkGlyph>>(ReferenceEqualityComparer.Instance);
        foreach (var group in data.Layouts)
        {
            var list = new List<MarkGlyph>();
            var seen = new HashSet<int>();
            IEnumerable<int> characters = group.Marks.Order();
            if (Fresh(group))
            {
                characters = characters.Concat(font.Marks.Where(c => Belongs(group, c)));
            }

            foreach (int c in characters)
            {
                int glyph = face.Glyph(c);
                if (glyph > 0 && Side(c) is { } side && GlyphShape.Of(face.Outline(glyph)) is { IsEmpty: false } shape && seen.Add(glyph))
                {
                    double share = data.MarksAside.GetValueOrDefault(c, 0.5);
                    list.Add(new MarkGlyph(glyph, c, shape.Bounds, side, share, wanted.Contains(c)));
                }
            }

            Variants(face, list);
            all[group] = list;
        }

        return all;
    }

    // What the font's rules write in a mark's place (another shape of it by what is around, one glyph for two marks) is a
    // mark as it is.
    private void Variants(CompletedFontFace face, List<MarkGlyph> marks)
    {
        var definitions = FontLayout.For(font.Given).Definitions;
        _steps ??= LayoutClosure.Steps(FontLayout.For(font.Given).Substitutions);
        if (_steps.Count == 0 || marks.Count == 0)
        {
            return;
        }

        _spelled ??= [.. font.Characters.Where(c => Rune.IsValid(c) && Rune.IsLetterOrDigit(new Rune(c)) && !OfMarks(c)).Select(font.Given.Glyph)];
        var known = marks.ToDictionary(m => m.Glyph);
        for (int count = -1; count != known.Count;)
        {
            count = known.Count;
            foreach (var (from, to) in _steps)
            {
                if (!known.TryGetValue(from[0], out var like) || !Array.TrueForAll(from, known.ContainsKey))
                {
                    continue;
                }

                foreach (int glyph in to)
                {
                    if (glyph > 0 && glyph < font.Given.GlyphCount && !known.ContainsKey(glyph) && !_spelled.Contains(glyph) && definitions.Kind(glyph) is GlyphKind.Mark or GlyphKind.Unclassified
                        && GlyphShape.Of(face.Outline(glyph)) is { IsEmpty: false } shape)
                    {
                        var mark = like with { Glyph = glyph, Box = shape.Bounds };
                        bool over = Array.Exists(from, g => known[g].Side == MarkSide.Above), under = Array.Exists(from, g => known[g].Side == MarkSide.Below);
                        if (over && under && Opening(shape) is { } open)
                        {
                            mark = mark with { Side = MarkSide.Around, Open = open };
                        }

                        marks.Add(known[glyph] = mark);
                    }
                }
            }
        }
    }

    // The widest level gap between the pieces of a glyph, when a letter fits in it.
    private (double Low, double High)? Opening(GlyphShape shape)
    {
        (double Low, double High) widest = default;
        double top = double.NegativeInfinity;
        foreach (var piece in shape.Pieces().OrderBy(p => p.Bounds.MinY))
        {
            if (top > double.NegativeInfinity && piece.Bounds.MinY - top > widest.High - widest.Low)
            {
                widest = (top, piece.Bounds.MinY);
            }

            top = Math.Max(top, piece.Bounds.MaxY);
        }

        return widest.High - widest.Low > 0.3 * font.Units ? widest : null;
    }

    // Whether a character only shows marks alone (their presentation forms, which Unicode counts as letters).
    private static bool OfMarks(int character)
    {
        Span<int> parts = stackalloc int[Abstraction.Text.UnicodeNormalization.MaxDecompositionLength(true)];
        parts = parts[..Abstraction.Text.UnicodeNormalization.Decompose(character, parts, compatibility: true)];
        bool marks = false;
        foreach (int part in parts)
        {
            if (part is ' ' or 0x640)
            {
                continue;                                                            // what such a form stands on
            }

            if (!UnicodeText.IsMark(part))
            {
                return false;
            }

            marks = true;
        }

        return marks;
    }

    private List<(int[] From, int[] To)>? _steps;
    private HashSet<int>? _spelled;

    // Whether the font has no rule that places marks for the group's scripts: then every mark and letter it has is placed,
    // as renderers leave off guessing once a font has such rules.
    private bool Fresh(LayoutGroup group) => MarkLookups(new LayoutEditor(FontLayout.For(font.Given).Positions, positioning: true), group).Count == 0;

    private static SortedSet<int> MarkLookups(LayoutEditor editor, LayoutGroup group) =>
        [.. editor.LookupsOf(group.Tags, "mark"), .. editor.LookupsOf(group.Tags, "abvm"), .. editor.LookupsOf(group.Tags, "blwm")];

    // A character no group names goes to the group of its script, else to the one that serves the default script.
    private bool Belongs(LayoutGroup group, int character)
    {
        if (data.GroupOf(character) is { } named)
        {
            return ReferenceEquals(named, group);
        }

        string script = UnicodeText.Script(character);
        var own = data.Layouts.Find(l => l.Letters.Any(c => UnicodeText.Script(c) == script));
        return ReferenceEquals(own ?? data.Layouts.Find(l => l.Tags.Contains("DFLT")), group);
    }

    private MarkSide? Side(int character)
    {
        if (data.MarksTouching.Contains(character))
        {
            return MarkSide.Touching;
        }

        if (data.MarksBelow.Contains(character))
        {
            return MarkSide.Below;
        }

        return data.Layouts.Exists(l => l.Marks.Contains(character)) ? MarkSide.Above
            : UnicodeText.CombiningClass(character) switch
            {
                202 => MarkSide.Touching,
                220 => MarkSide.Below,
                230 => MarkSide.Above,
                _ => null,
            };
    }

    // Every glyph the group's letters are drawn with, in each of their joining forms, and its required ligatures'.
    // Marks the font writes parts of its letters with (a hamza or dots apart from the body) go to `parted`: a new mark
    // stacks on them as on any mark, unless the part is in the letter's bowl, where a mark as wide as `widest` (above,
    // below) would meet the letter: those letters go to `bowls` (above, below).
    private List<Seat> Seats(SourceFont view, LayoutGroup group, HashSet<int> marks, bool fresh, SortedDictionary<int, MarkGlyph> parted, double[] widest, SortedDictionary<int, Bowl>[] bowls)
    {
        var seats = new Dictionary<int, Seat>();
        var sides = new SortedDictionary<int, (int Above, int Below, bool Asked)>();
        void Add(string text, string? form, int parts, bool asked)
        {
            var glyphs = view.Shape(text, form);
            var bases = new List<(int Glyph, double From, double To, double Y, GlyphShape Shape)>();
            var others = new List<(int Glyph, GlyphShape Shape)>();
            double pen = 0;
            var definitions = FontLayout.For(view.Face).Definitions;
            foreach (var g in glyphs)
            {
                if (g.Glyph <= 0)
                {
                    return;
                }

                double x = pen + g.XOffset;
                var shape = view.Shape(g.Glyph);
                if (marks.Contains(g.Glyph) || definitions.Kind(g.Glyph) == GlyphKind.Mark)
                {
                    if (!shape.IsEmpty)
                    {
                        others.Add((g.Glyph, shape.Moved(x, g.YOffset)));
                    }
                }
                else
                {
                    bases.Add((g.Glyph, x, x + g.XAdvance, g.YOffset, shape));
                }

                pen += g.XAdvance;
            }

            foreach (var (glyph, shape) in others)
            {
                var box = shape.Bounds;
                if (bases.Count > 0)
                {
                    var on = bases.MinBy(b => box.CenterX < b.From ? b.From - box.CenterX : box.CenterX > b.To ? box.CenterX - b.To : 0);
                    for (int s = 0; s < bowls.Length; s++)
                    {
                        double half = Math.Max(box.Width, widest[s]) / 2, middle = box.CenterX - on.From;
                        if (on.Shape.Reach(middle - half, middle + half) is { } around && (s == 0 ? on.Y + around.High > box.MaxY : on.Y + around.Low < box.MinY))
                        {
                            var part = shape.Moved(-on.From, -on.Y);
                            var bowl = bowls[s].TryGetValue(on.Glyph, out var b) ? b : new Bowl(new Seat(on.Glyph, on.Shape, text, form, 1, asked), []);
                            bowls[s][on.Glyph] = bowl.Parts.Add(glyph) ? bowl with { Whole = bowl.Whole with { Shape = GlyphShape.Of(bowl.Whole.Shape, part) } } : bowl;
                        }
                    }

                    if (marks.Contains(glyph))
                    {
                        continue;                                                    // a mark of the group already
                    }

                    var (above, below, known) = sides.GetValueOrDefault(glyph);
                    if (on.Shape.Reach(box.MinX - on.From, box.MaxX - on.From) is { } reach)
                    {
                        // Over the letter's ink there, under it, or in it (a dot in a bowl), which a mark has no need to clear.
                        above += box.CenterY > on.Y + reach.High ? 1 : 0;
                        below += box.CenterY < on.Y + reach.Low ? 1 : 0;
                    }

                    sides[glyph] = (above, below, known || asked);
                }
            }

            foreach (var b in bases)
            {
                if (!b.Shape.IsEmpty)
                {
                    seats[b.Glyph] = seats.TryGetValue(b.Glyph, out var known) ? known with { Wanted = known.Wanted || asked } : new Seat(b.Glyph, b.Shape, text, form, bases.Count == 1 ? parts : 1, asked);
                }
            }
        }

        IEnumerable<int> letters = group.Letters.Order();
        if (fresh)
        {
            letters = letters.Concat(font.Characters.Where(c => Rune.IsValid(c) && Rune.IsLetter(new Rune(c)) && Belongs(group, c))).Distinct();
        }

        foreach (var ligature in data.Ligatures)
        {
            if (group.Letters.Contains(ligature.Components[0]) && ligature.Components.All(c => view.Glyph(c) > 0))
            {
                foreach (string form in ligature.Skeleton.Forms.Keys)
                {
                    Add(string.Concat(ligature.Components.Select(char.ConvertFromUtf32)), form, ligature.Components.Length, ligature.Components.Any(wanted.Contains));
                }
            }
        }

        foreach (int c in letters)
        {
            if (view.Glyph(c) <= 0)
            {
                continue;
            }

            string text = char.ConvertFromUtf32(c);
            foreach (string? form in UnicodeText.Joining(c) switch { JoiningType.D => CompletionData.Forms, JoiningType.R => (string?[])["isol", "fina"], _ => [null] })
            {
                Add(text, form, 1, wanted.Contains(c));
            }
        }

        // What the font's rules write in a letter's place within a word: another shape by what is around it, a ligature.
        var kinds = FontLayout.For(view.Face).Definitions;
        var steps = LayoutClosure.Steps(FontLayout.For(view.Face).Substitutions);
        for (bool more = true; more;)
        {
            more = false;
            foreach (var (from, to) in steps)
            {
                int parts = 0;
                bool asked = false, known = true;
                foreach (int g in from)
                {
                    if (marks.Contains(g))
                    {
                        continue;
                    }

                    if (!seats.TryGetValue(g, out var seat))
                    {
                        known = false;
                        break;
                    }

                    parts += seat.Parts;
                    asked |= seat.Wanted;
                }

                if (!known || parts == 0)
                {
                    continue;
                }

                foreach (int g in to)
                {
                    if (seats.TryGetValue(g, out var there))
                    {
                        if (asked && !there.Wanted)
                        {
                            seats[g] = there with { Wanted = true };
                            more = true;
                        }
                    }
                    else if (g > 0 && !marks.Contains(g) && kinds.Kind(g) != GlyphKind.Mark && view.Shape(g) is { IsEmpty: false } shape)
                    {
                        seats[g] = new Seat(g, shape, "", null, to.Length == 1 ? parts : 1, asked);
                        more = true;
                    }
                }
            }
        }

        foreach (var (glyph, (above, below, asked)) in sides)
        {
            if (above + below > 0)
            {
                parted[glyph] = new MarkGlyph(glyph, -1, view.Shape(glyph).Bounds, above >= below ? MarkSide.Above : MarkSide.Below, 0.5, asked);
            }
        }

        return [.. seats.Values.OrderBy(s => s.Glyph)];
    }

    // ---- places ----

    // The font's own rules that place marks: the step from the origin of a letter (a ligature's last part, a mark) to the mark's.
    private sealed class OwnPlaces(LayoutTable table, IEnumerable<int> lookups)
    {
        private readonly List<(int Type, int At)> _subtables = [.. lookups.SelectMany(l => table.Lookups[l].Subtables.Select((at, s) => (table.Lookups[l].Types[s], at)))];

        /// <summary>Whether some rules place marks by what is around them.</summary>
        public bool Contextual => _subtables.Exists(s => s.Type is 7 or 8);

        /// <summary>Its step on a letter or a ligature, whichever of the two kinds of rule the font puts marks on the glyph with.</summary>
        public Vec? OnLetter(int target, int mark) => Step(4, target, mark) ?? Step(5, target, mark);

        public Vec? Step(int type, int target, int mark)
        {
            var t = table.Data.Span;
            foreach (var (kind, at) in _subtables)
            {
                if (kind != type || Bytes.U16(t, at) != 1)
                {
                    continue;
                }

                int m = Bytes.Coverage(t, at + Bytes.U16(t, at + 2), mark), b = m < 0 ? -1 : Bytes.Coverage(t, at + Bytes.U16(t, at + 4), target);
                if (b < 0)
                {
                    continue;
                }

                int classes = Bytes.U16(t, at + 6), markArray = at + Bytes.U16(t, at + 8), targets = at + Bytes.U16(t, at + 10);
                int c = Bytes.U16(t, markArray + 2 + 4 * m), own = Bytes.U16(t, markArray + 4 + 4 * m);
                int start = targets, slot = targets + 2 + 2 * (b * classes + c);
                if (type == 5)
                {
                    start = targets + Bytes.U16(t, targets + 2 + 2 * b);
                    slot = start + 2 + 2 * ((Bytes.U16(t, start) - 1) * classes + c);
                }

                int anchor = Bytes.U16(t, slot);
                if (c < classes && anchor != 0 && own != 0)
                {
                    int p = start + anchor, q = markArray + own;
                    return new Vec(Bytes.I16(t, p + 2) - Bytes.I16(t, q + 2), Bytes.I16(t, p + 4) - Bytes.I16(t, q + 4));
                }
            }

            return null;
        }
    }

    // How far off the ink the font's own marks stand on one side, and how near the letter's line at the nearest.
    private readonly record struct Habit(double Gap, double Line);

    private (int Bases, int Marks) Places(LayoutEditor editor, SourceFont view, LayoutGroup group, List<MarkGlyph> marks, List<List<int>> sets, int ownSets)
    {
        bool fresh = MarkLookups(editor, group).Count == 0;
        var stacks = editor.LookupsOf(group.Tags, "mkmk");
        var positions = FontLayout.For(font.Given).Positions;
        var own = new OwnPlaces(positions, MarkLookups(editor, group).Concat(stacks).Distinct());
        if (!fresh && !marks.Exists(m => m.Wanted) && !group.Letters.Overlaps(wanted))
        {
            return default;
        }

        var parted = new SortedDictionary<int, MarkGlyph>();
        var bowls = new SortedDictionary<int, Bowl>[] { [], [] };
        double[] widest = [.. ((MarkSide[])[MarkSide.Above, MarkSide.Below]).Select(s => marks.Where(m => m.Side == s).Select(m => m.Box.Width).DefaultIfEmpty(0).Max())];
        var seats = Seats(view, group, [.. marks.Select(m => m.Glyph)], fresh, parted, widest, bowls);
        void Add(string feature, LayoutEditor.AddedLookup lookup)
        {
            editor.Add(group.Tags, feature, lookup);
            if (group.Also.Length > 0)
            {
                editor.Add(group.Also, feature, lookup);
            }
        }

        int before = editor.OwnLookups;
        foreach (int l in stacks)
        {
            if (positions.Lookups[l].Types.Contains(6))
            {
                before = Math.Min(before, l);
            }
        }

        var habits = new Habit[4];
        for (int s = 0; s < habits.Length; s++)
        {
            habits[s] = Read((MarkSide)s, group, marks, seats, own);
        }

        // Marks as wide alike share a class: a letter's place for the class clears its widest.
        double em = font.Units;
        double Room(MarkGlyph m) => m.Box.Width <= 0.2 * em ? 0.2 : m.Box.Width <= 0.32 * em ? 0.32 : m.Box.Width <= 0.5 * em ? 0.5 : 9;
        int bases = 0;
        foreach (bool several in (bool[])[false, true])
        {
            int type = several ? 5 : 4;
            var on = seats.FindAll(s => s.Parts > 1 == several);
            var classes = new Dictionary<string, (int Index, List<MarkGlyph> Marks, bool[] Needs)>(StringComparer.Ordinal);
            foreach (var mark in marks)
            {
                var needs = new bool[on.Count];
                bool any = false;
                for (int i = 0; i < needs.Length; i++)
                {
                    needs[i] = (fresh || mark.Wanted || on[i].Wanted) && own.OnLetter(on[i].Glyph, mark.Glyph) is null && !(own.Contextual && Placed(view, on[i], mark));
                    any |= needs[i];
                }

                if (!any)
                {
                    continue;
                }

                string key = string.Create(CultureInfo.InvariantCulture, $"{mark.Side} {(mark.Side == MarkSide.Around ? mark.Glyph : 0)} {mark.Share} {Room(mark)} {Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes(needs.AsSpan()))}");
                if (!classes.TryGetValue(key, out var one))
                {
                    classes[key] = one = (classes.Count, [], needs);
                }

                one.Marks.Add(mark);
                bases += needs.Count(n => n);
            }

            if (classes.Count == 0)
            {
                continue;
            }

            var anchored = new SortedDictionary<int, (int, int, int)>();
            foreach (var (index, list, _) in classes.Values)
            {
                foreach (var mark in list)
                {
                    var at = Own(mark, group);
                    anchored[mark.Glyph] = (index, Whole(at.X), Whole(at.Y));
                }
            }

            var each = new List<(int Glyph, (int X, int Y)?[][] Parts)>();
            for (int i = 0; i < on.Count; i++)
            {
                var parts = new (int X, int Y)?[on[i].Parts][];
                bool any = false;
                for (int p = 0; p < parts.Length; p++)
                {
                    parts[p] = new (int X, int Y)?[classes.Count];
                    foreach (var (index, list, needs) in classes.Values)
                    {
                        if (needs[i])
                        {
                            var at = Point(on[i], p, list[0], list.Max(m => m.Box.Width), group, habits, marks, own);
                            parts[p][index] = (Whole(at.X), Whole(at.Y));
                            any = true;
                        }
                    }
                }

                if (any)
                {
                    each.Add((on[i].Glyph, parts));
                }
            }

            // As many letters to a subtable as its 16-bit offsets reach over.
            int size = Math.Max(1, 48000 / (8 * classes.Count * (several ? 3 : 1)));
            var subtables = new List<byte[]>();
            for (int from = 0; from < each.Count; from += size)
            {
                var some = new SortedDictionary<int, (int X, int Y)?[][]>();
                foreach (var (glyph, parts) in each.Skip(from).Take(size))
                {
                    some[glyph] = parts;
                }

                subtables.Add(LayoutEditor.Attach(anchored, classes.Count, some, several));
            }

            Add("mark", new LayoutEditor.AddedLookup(type, 0, -1, subtables, before));
        }

        // Marks over (or under) marks, one side at a time: a filter leaves the other side's out of it.
        int stacked = 0;
        foreach (var side in (MarkSide[])[MarkSide.Above, MarkSide.Below])
        {
            var on = marks.FindAll(m => m.Side == side);
            on.AddRange(parted.Values.Where(p => p.Side == side && !on.Exists(m => m.Glyph == p.Glyph)));
            var needs = new Dictionary<string, (int Index, List<MarkGlyph> Marks, bool[] Needs)>(StringComparer.Ordinal);
            foreach (var mark in on)
            {
                if (mark.Character < 0)
                {
                    continue;                                                        // a part of the font's letters: marks go on it, it goes nowhere
                }

                var pairs = new bool[on.Count];
                bool any = false;
                for (int i = 0; i < pairs.Length; i++)
                {
                    pairs[i] = (fresh || mark.Wanted || on[i].Wanted) && own.Step(6, on[i].Glyph, mark.Glyph) is null;
                    any |= pairs[i];
                }

                if (!any)
                {
                    continue;
                }

                string key = Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes(pairs.AsSpan()));
                if (!needs.TryGetValue(key, out var one))
                {
                    needs[key] = one = (needs.Count, [], pairs);
                }

                one.Marks.Add(mark);
                stacked += pairs.Count(n => n);
            }

            if (needs.Count == 0)
            {
                continue;
            }

            var anchored = new SortedDictionary<int, (int, int, int)>();
            var targets = new SortedDictionary<int, (int X, int Y)?[][]>();
            foreach (var (index, list, _) in needs.Values)
            {
                foreach (var mark in list)
                {
                    var at = Own(mark, group);
                    anchored[mark.Glyph] = (index, Whole(at.X), Whole(at.Y));
                }
            }

            double apart = Math.Max(0.016 * em, 0.45 * habits[(int)side].Gap);
            for (int i = 0; i < on.Count; i++)
            {
                var points = new (int X, int Y)?[needs.Count];
                foreach (var (index, _, pairs) in needs.Values)
                {
                    if (pairs[i])
                    {
                        points[index] = (Whole(on[i].Box.CenterX), Whole(side == MarkSide.Above ? on[i].Box.MaxY + apart : on[i].Box.MinY - apart));
                    }
                }

                targets[on[i].Glyph] = [points];
            }

            sets.Add([.. on.Select(m => m.Glyph).Distinct().Order()]);
            int set = ownSets + sets.Count - 1;
            Add("mkmk", new LayoutEditor.AddedLookup(6, Lookup.UseMarkSet, set, [LayoutEditor.Attach(anchored, needs.Count, targets, ligatures: false)], editor.OwnLookups));

            // A mark just set on a part in a letter's bowl is set again, over the letter.
            var held = new SortedDictionary<int, SortedSet<int>>();                  // the letters each such part is in
            foreach (var (letter, bowl) in bowls[(int)side])
            {
                foreach (int part in bowl.Parts)
                {
                    if (!held.TryGetValue(part, out var letters))
                    {
                        held[part] = letters = [];
                    }

                    letters.Add(letter);
                }
            }

            var rules = new List<byte[]>();
            var runsAt = new List<int>();
            var over = new SortedDictionary<int, MarkGlyph>();
            foreach (var (part, letters) in held)
            {
                int i = on.FindIndex(m => m.Glyph == part);
                var stacking = i < 0 ? [] : needs.Values.Where(n => n.Needs[i]).SelectMany(n => n.Marks).ToList();
                if (stacking.Count > 0)
                {
                    rules.Add(LayoutEditor.Follow([.. letters], part, [.. stacking.Select(m => m.Glyph).Distinct().Order()], out int slot));
                    runsAt.Add(slot);
                    stacking.ForEach(m => over[m.Glyph] = m);
                }
            }

            if (rules.Count > 0)
            {
                var widths = over.Values.GroupBy(Room).OrderBy(g => g.Key).Select(g => g.ToList()).ToList();
                var feet = new SortedDictionary<int, (int, int, int)>();
                for (int c = 0; c < widths.Count; c++)
                {
                    foreach (var mark in widths[c])
                    {
                        var at = Own(mark, group);
                        feet[mark.Glyph] = (c, Whole(at.X), Whole(at.Y));
                    }
                }

                var places = new SortedDictionary<int, (int X, int Y)?[][]>();
                foreach (int letter in held.Values.SelectMany(l => l).Distinct())
                {
                    places[letter] = [[.. widths.Select(w =>
                    {
                        var at = Point(bowls[(int)side][letter].Whole, 0, w[0], w.Max(m => m.Box.Width), group, habits, marks, own);
                        return ((int X, int Y)?)(Whole(at.X), Whole(at.Y));
                    })]];
                    bases += widths.Count;
                }

                var inner = new LayoutEditor.AddedLookup(4, 0, -1, [LayoutEditor.Attach(feet, widths.Count, places, ligatures: false)], editor.OwnLookups);
                editor.AddInner(inner);
                Add("mkmk", new LayoutEditor.AddedLookup(8, Lookup.UseMarkSet, set, rules, editor.OwnLookups) { Runs = inner, RunsAt = runsAt });
            }
        }

        return (bases, stacked);
    }

    private static int Whole(double v) => (int)Math.Clamp(Math.Round(v), short.MinValue, short.MaxValue);

    // Whether the font's contextual rules move the mark on the letter (taken as so for a mark of its own on a glyph only a
    // word shows).
    private bool Placed(SourceFont view, Seat seat, MarkGlyph mark)
    {
        if (seat.Text.Length == 0)
        {
            return mark.Glyph < font.Given.GlyphCount;
        }

        var glyphs = view.Shape(seat.Text + char.ConvertFromUtf32(mark.Character), seat.Form);
        return !Array.Exists(glyphs, g => g.Glyph == mark.Glyph && g.XOffset == 0 && g.YOffset == 0);
    }

    // The point of a mark its places are given for: the middle of its foot (its head, for one below; for one that touches
    // the letter, a little inside it).
    private Vec Own(MarkGlyph mark, LayoutGroup group) => mark.Side switch
    {
        MarkSide.Above => new Vec(mark.Box.CenterX, mark.Box.MinY),
        MarkSide.Below => new Vec(mark.Box.CenterX, mark.Box.MaxY),
        MarkSide.Around => new Vec(mark.Box.CenterX, 0),
        _ => new Vec(mark.Box.CenterX, mark.Box.MaxY - 0.45 * Pen(group).Bar),
    };

    private FontPen Pen(LayoutGroup group) => style.Page(group.Page).Pen;

    private Vec Point(Seat seat, int part, MarkGlyph mark, double width, LayoutGroup group, Habit[] habits, List<MarkGlyph> marks, OwnPlaces own)
    {
        var ink = seat.Shape.Bounds;
        if (seat.Parts > 1)
        {
            // A ligature's part: its share of the ink, from the side the text begins at.
            int at = group.RightToLeft ? seat.Parts - 1 - part : part;
            double share = ink.Width / seat.Parts;
            ink = ink with { MinX = ink.MinX + at * share, MaxX = ink.MinX + (at + 1) * share };
        }

        var habit = habits[(int)mark.Side];
        double small = 0.018 * font.Units;
        if (mark.Side == MarkSide.Touching)
        {
            return seat.Shape.Foot(ink.MinX + mark.Share * ink.Width, 0.01 * font.Units);
        }

        if (mark.Side == MarkSide.Around)
        {
            // Where the font draws the two, moved only as far as the letter's ink between them needs.
            double x = ink.MinX + mark.Share * ink.Width;
            var (low, high) = seat.Shape.Reach(x - width / 2, x + width / 2) ?? (0, 0);
            double up = high + habits[(int)MarkSide.Above].Gap - mark.Open.High, down = low - habits[(int)MarkSide.Below].Gap - mark.Open.Low;
            return new Vec(x, up <= down ? Math.Clamp(0, up, down) : (up + down) / 2);
        }

        bool above = mark.Side == MarkSide.Above;
        double Clear(double x, double gap)
        {
            var reach = seat.Shape.Reach(x - width / 2 - gap / 2, x + width / 2 + gap / 2) ?? (0, 0);
            return above ? reach.High + gap : Math.Min(reach.Low, 0) - gap;
        }

        if (seat.Parts == 1)
        {
            // Where the font puts another mark of this side on this letter.
            foreach (var other in marks)
            {
                if (other.Side == mark.Side && other.Share == mark.Share && own.OnLetter(seat.Glyph, other.Glyph) is { } step)
                {
                    double x = other.Box.CenterX + step.X, y = (above ? other.Box.MinY : other.Box.MaxY) + step.Y, clear = Clear(x, small);
                    return new Vec(x, above ? Math.Max(y, clear) : Math.Min(y, clear));
                }
            }
        }

        // Over the middle, or beside it (as far as the group lets marks slide) where that is nearer the letter's line.
        double middle = ink.MinX + mark.Share * ink.Width, slope = Pen(group).Slope;
        var best = new Vec(middle, 0);
        double least = double.MaxValue;
        int steps = group.Slide > 0 ? 8 : 0;
        for (int i = -steps; i <= steps; i++)
        {
            double x = middle + (steps == 0 ? 0 : (double)i / steps * group.Slide * ink.Width), y = Clear(x, habit.Gap);
            y = above ? Math.Max(y, habit.Line) : Math.Min(y, habit.Line);
            double cost = Math.Abs(y) + 0.8 * Math.Abs(x - middle);
            if (cost < least - 1e-6)
            {
                (least, best) = (cost, new Vec(x, y));
            }
        }

        return above ? best with { X = best.X + slope * (best.Y - ink.CenterY) } : best with { X = best.X + slope * (best.Y - ink.CenterY) };
    }

    private Habit Read(MarkSide side, LayoutGroup group, List<MarkGlyph> marks, List<Seat> seats, OwnPlaces own)
    {
        bool above = side == MarkSide.Above;
        double gap = style.Gap(group) * gapScale, line = above ? (group.Floor is { } floor ? style[floor] + gap : double.NegativeInfinity) : -gap;
        var gaps = new List<double>();
        var lines = new List<double>();
        int read = 0;
        foreach (var mark in marks)
        {
            if (mark.Side != side || side is MarkSide.Touching or MarkSide.Around || read == 4)
            {
                continue;
            }

            int count = gaps.Count;
            foreach (var seat in seats)
            {
                if (seat.Parts == 1 && own.OnLetter(seat.Glyph, mark.Glyph) is { } step)
                {
                    var box = mark.Box.Moved(step.X, step.Y);
                    if (seat.Shape.Reach(box.MinX, box.MaxX) is { } reach)
                    {
                        gaps.Add(above ? box.MinY - reach.High : reach.Low - box.MaxY);
                        lines.Add(above ? box.MinY : -box.MaxY);
                    }
                }
            }

            read += gaps.Count > count ? 1 : 0;
        }

        if (gaps.Count < 4)
        {
            return new Habit(gap, line);
        }

        lines.Sort();
        double near = lines[lines.Count / 10];
        return new Habit(Math.Clamp(InkMeasure.Median(gaps), 0.012 * font.Units, 0.2 * font.Units) * gapScale, above ? near : -near);
    }

    // ---- glyph definitions ----

    private bool NeedsDefinitions(CompletedFontFace face, FontLayout layout, Dictionary<LayoutGroup, List<MarkGlyph>> marks, bool rules)
    {
        if (rules || (layout.Definitions.HasClasses && face.GlyphCount > font.Given.GlyphCount))
        {
            return true;
        }

        return layout.Definitions.HasClasses && marks.Values.Any(l => l.Exists(m => layout.Definitions.Kind(m.Glyph) == GlyphKind.Unclassified));
    }

    private List<List<int>> OwnSets()
    {
        var sets = new List<List<int>>();
        var t = font.Given.Table("GDEF").Span;
        int at = t.Length >= 14 && Bytes.U16(t, 2) >= 2 ? Bytes.U16(t, 12) : 0;
        for (int i = 0; at != 0 && i < Bytes.U16(t, at + 2); i++)
        {
            int offset = Bytes.U32(t, at + 4 + 4 * i);
            sets.Add(offset == 0 ? [] : LayoutEditor.Covered(t, at + offset));
        }

        return sets;
    }

    private byte[]? Definitions(CompletedFontFace face, FontLayout layout, Dictionary<LayoutGroup, List<MarkGlyph>> marks, int[] ligatures, List<List<int>> added, List<string> notes)
    {
        int old = font.Given.GlyphCount;
        var own = layout.Definitions;
        int[] classes = new int[face.GlyphCount], attach = new int[face.GlyphCount];
        for (int g = 0; g < classes.Length; g++)
        {
            (classes[g], attach[g]) = g >= old ? (1, 0) : own.HasClasses ? ((int)own.Kind(g), own.MarkClass(g)) : (g == 0 ? 0 : 1, own.MarkClass(g));
        }

        if (!own.HasClasses)
        {
            foreach (int c in font.Marks)
            {
                if (font.Given.Glyph(c) is > 0 and var g && g < old)
                {
                    classes[g] = 3;
                }
            }

            foreach (var (from, to) in _steps ?? [])
            {
                if (from.Length > 1 && to[0] > 0 && to[0] < old)
                {
                    classes[to[0]] = 2;                                              // as shapers take it where nothing says
                }
            }
        }

        foreach (int g in ligatures)
        {
            classes[g] = 2;
        }

        // A new mark is seen by the font's own rules as the first of its own marks on the same side is.
        var sets = OwnSets();
        foreach (var list in marks.Values)
        {
            foreach (var mark in list)
            {
                if (mark.Glyph < old)
                {
                    classes[mark.Glyph] = classes[mark.Glyph] == 0 || !own.HasClasses ? 3 : classes[mark.Glyph];
                    continue;
                }

                classes[mark.Glyph] = 3;
                if (list.Find(m => m.Side == mark.Side && m.Glyph < old && own.Kind(m.Glyph) == GlyphKind.Mark) is { } like)
                {
                    attach[mark.Glyph] = attach[like.Glyph];
                    foreach (var set in sets)
                    {
                        if (set.Contains(like.Glyph))
                        {
                            set.Add(mark.Glyph);
                        }
                    }
                }
            }
        }

        sets.AddRange(added);
        try
        {
            return LayoutEditor.Definitions(font.Given.Table("GDEF").Span, classes, attach, [.. sets.Select(s => s.Distinct().Order().ToList())]);
        }
        catch (OverflowException)
        {
            notes.Add("The font's GDEF table is left as it is: with the new glyphs its lists would not fit the table's 16-bit offsets.");
            return null;
        }
    }
}
