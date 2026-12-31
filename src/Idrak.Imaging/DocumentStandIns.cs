// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// A glyph of a stand-in, placed: the face it is of, its id, its origin on the page (points, y down), how far it is
/// stretched along the line, and which of the run's glyphs it draws.
/// </summary>
internal readonly record struct StandInGlyph(IFontFace Face, int Glyph, float X, float Y, float Stretch, int Of);

/// <summary>What stands in for a run's font: its glyphs placed where the document's stand, and what is left out.</summary>
/// <param name="Primary">The face most of them are of; null when nothing stands in.</param>
/// <param name="Glyphs">The glyphs.</param>
/// <param name="Lost">The characters no font found has (all of them, when nothing stands in for want of a font).</param>
/// <param name="Unknown">How many of the run's glyphs have no character the document gives.</param>
internal sealed record StandInRun(IFontFace? Primary, IReadOnlyList<StandInGlyph> Glyphs, IReadOnlyList<int> Lost, int Unknown)
{
    /// <summary>The characters drawn with a shape made to look like the font, not found (<see cref="DocumentStandIn.Made"/>).</summary>
    public IReadOnlyList<int> Made { get; init; } = [];

    /// <summary>The characters drawn with a shape made with no font to look like (<see cref="DocumentStandIn.Unmatched"/>).</summary>
    public IReadOnlyList<int> Unmatched { get; init; } = [];

    /// <summary>Nothing can stand in (a font of signs of its own): the run is left out.</summary>
    public static StandInRun None { get; } = new(null, [], [], 0);

    /// <summary>Nothing to draw: the run is of spaces alone.</summary>
    public static StandInRun Blank { get; } = new(null, [], [], 0);
}

/// <summary>
/// Draws a page's runs that have no face of their own with others', looked for in the places
/// <see cref="DocumentDrawOptions.FontSources"/> names, each for the characters those before it do not have. The very font
/// the document names, when it is found and its widths are the ones the document gives, draws the document's glyph ids as
/// they are, and a font of signs its codes; any other face draws each glyph's characters, each character its
/// face lacks from the next one that has it. Letters written right to left are shaped as they join across the glyphs and
/// runs they were stored in (many writers store a run a letter), each then placed where the document's glyph stands. A
/// glyph is fitted to the width the document gives it: stretched within the options' bounds and centred in what is left,
/// a sign (a dot, a dash, a bullet) never widened, so a line of dots stays one. One thread's: a scene is built by one.
/// </summary>
internal sealed class DocumentStandIns(DocumentPage page, DrawContext context)
{
    // How far apart, in ems, two runs of one line may stand and still join.
    private const float JoinGap = 0.1f, JoinOverlap = 0.15f;

    private Dictionary<DocumentTextRun, StandInGlyph[]?[]>? _joined;            // the shaped glyphs each of a run's glyphs draws (null: by its character)

    private enum Way : byte
    {
        None,          // nothing can stand in
        Numbers,       // the document's glyph ids, in the font it names
        Codes,         // its codes, in the font of signs it names
        Characters,    // its characters, in any face
    }

    /// <summary>What stands in for <paramref name="run"/>'s font.</summary>
    public StandInRun Of(DocumentTextRun run)
    {
        _made.Clear();
        _unmatched.Clear();
        var font = context.FontOf(run);
        var glyphs = run.Glyphs.Span;
        if (glyphs.IsEmpty)
        {
            return Written(run, font);
        }

        var texts = Texts(run);
        var (way, own) = WayOf(run, font, texts);
        var placed = new List<StandInGlyph>(glyphs.Length);
        switch (way)
        {
            case Way.None:
                return StandInRun.None;
            case Way.Numbers or Way.Codes:
                for (int i = 0; i < glyphs.Length; i++)
                {
                    int glyph = way == Way.Numbers ? glyphs[i].Glyph : SymbolGlyph(own!, glyphs[i].Glyph);
                    placed.Add(new StandInGlyph(own!, glyph, glyphs[i].X, glyphs[i].Y, 1f, i));
                }

                return new StandInRun(own, placed, [], 0);
        }

        string all = string.Concat(texts);
        if (!Shows(all) && !Array.Exists(texts, t => t.Length == 0))
        {
            return StandInRun.Blank;
        }

        var primary = StandIn(font, all)?.Face;
        if (primary is null)
        {
            return new StandInRun(null, [], Shown(all), texts.Count(t => t.Length == 0));
        }

        var joined = Joined(run, texts);
        var lost = new List<int>();
        int unknown = 0;
        float across = Across(run);
        for (int i = 0; i < glyphs.Length; i++)
        {
            if (joined?[i] is { } shaped)
            {
                placed.AddRange(shaped);
                if (shaped.Length > 0)
                {
                    string letters = UnicodeNormalization.Normalize(texts[i], NormalizationForm.FormKC);
                    foreach (var rune in (letters == texts[i] ? letters : texts[i] + letters).EnumerateRunes())
                    {
                        Count(shaped[0].Face, rune.Value);                     // the form it is stored as, or its letter: what was made
                    }
                }
            }
            else if (texts[i].Length == 0)
            {
                unknown++;
            }
            else
            {
                Characters(run, font, primary, i, texts[i], across, placed, lost);
            }
        }

        return new StandInRun(Main(primary, placed), placed, lost, unknown) { Made = [.. _made], Unmatched = [.. _unmatched] };
    }

    private readonly List<int> _made = [], _unmatched = [];                    // what the run being placed shows with a made shape: like a font's, like none

    private void Count(IFontFace face, int character)
    {
        if (context.IsMade(face, character))
        {
            (context.IsUnmatched(face) ? _unmatched : _made).Add(character);
        }
    }

    // The face the first place gives for a font's text, and every character the page shows in the font, worked out once.
    private DrawContext.FoundFace? Found(DocumentFont font, string text) => context.Found(font, text, PageText(font));

    private DocumentStandIn? StandIn(DocumentFont font, string text) => Found(font, text)?.StandIn;

    private readonly Dictionary<DocumentFont, string> _pageTexts = new(ReferenceEqualityComparer.Instance);

    private string PageText(DocumentFont font)
    {
        if (_pageTexts.TryGetValue(font, out string? known))
        {
            return known;
        }

        var characters = new SortedSet<int>();
        foreach (var run in page.Runs)
        {
            if (run.Face is null && ReferenceEquals(context.FontOf(run), font))
            {
                foreach (string text in run.GlyphTexts.Count > 0 ? run.GlyphTexts : [run.Text])
                {
                    foreach (var rune in text.EnumerateRunes())
                    {
                        if (Seen(rune))
                        {
                            characters.Add(rune.Value);
                        }
                    }
                }
            }
        }

        return _pageTexts[font] = string.Concat(characters.Select(char.ConvertFromUtf32));
    }

    // The face most of the glyphs are of (the characters of one run may come from several places).
    private static IFontFace Main(IFontFace primary, List<StandInGlyph> placed)
    {
        int own = 0;
        foreach (var g in placed)
        {
            own += ReferenceEquals(g.Face, primary) ? 1 : 0;
        }

        return 2 * own >= placed.Count ? primary : placed.GroupBy(g => g.Face, ReferenceEqualityComparer.Instance).MaxBy(g => g.Count())!.First().Face;
    }

    // How a run is drawn: by the document's numbers when the font itself is there and is the document's, unless a place asked
    // before the one it is in has all the run's characters; else by characters.
    private (Way Way, IFontFace? Own) WayOf(DocumentTextRun run, DocumentFont font, string[] texts)
    {
        if (Found(font, "") is { StandIn: { SameFont: true } same } itself && !(itself.Place > 0 && !font.Symbolic && Before(font, texts, itself.Place)))
        {
            if (font.Numbers == DocumentGlyphNumbers.Glyphs && context.Agrees(font, same.Face))
            {
                return (Way.Numbers, same.Face);
            }

            if (font.Numbers == DocumentGlyphNumbers.Codes && Signs(run, same.Face, font.Symbolic, texts))
            {
                return (Way.Codes, same.Face);
            }
        }

        if (font.Symbolic)
        {
            return (Way.None, null);                                            // its codes are its own: no other font's letters say what they do
        }

        return (Way.Characters, null);
    }

    // Whether a place before the `place`th has a face with every character of a run (each of its glyphs has one).
    private bool Before(DocumentFont font, string[] texts, int place)
    {
        if (Array.Exists(texts, t => t.Length == 0) || Found(font, string.Concat(texts)) is not { } first || first.Place >= place)
        {
            return false;
        }

        foreach (string text in texts)
        {
            foreach (var rune in text.EnumerateRunes())
            {
                if (Seen(rune) && first.StandIn.Face.Glyph(rune.Value) <= 0)
                {
                    return false;
                }
            }
        }

        return true;
    }

    // Whether a face of signs draws the run's codes: it has a sign for each, and the document's characters are not its own.
    private static bool Signs(DocumentTextRun run, IFontFace face, bool symbolic, string[] texts)
    {
        bool has = false;
        var glyphs = run.Glyphs.Span;
        for (int i = 0; i < glyphs.Length; i++)
        {
            bool blank = string.IsNullOrWhiteSpace(texts[i]) && texts[i].Length > 0;
            if (SymbolGlyph(face, glyphs[i].Glyph) > 0)
            {
                has |= symbolic || (texts[i].Length > 0 && !blank && Rune.GetRuneAt(texts[i], 0) is var rune && face.Glyph(rune.Value) == 0);
            }
            else if (!blank)
            {
                return false;
            }
        }

        return has;
    }

    // A code's glyph in a font of signs (its map's code points F000 on), or 0.
    private static int SymbolGlyph(IFontFace face, int code) => (uint)code < 256 ? face.Glyph(0xF000 + code) : 0;

    // Each glyph's characters: as the document gives them, or the run's characters one by one when they pair up.
    private static string[] Texts(DocumentTextRun run)
    {
        int count = run.Glyphs.Length;
        if (run.GlyphTexts.Count == count)
        {
            return run.GlyphTexts as string[] ?? [.. run.GlyphTexts];
        }

        var texts = new string[count];
        int at = 0;
        foreach (var rune in run.Text.EnumerateRunes())
        {
            if (at < count)
            {
                texts[at++] = rune.Value == 0xFFFD ? "" : rune.ToString();
            }
        }

        Array.Fill(texts, "", at, count - at);
        return texts;
    }

    // Text with no glyphs placed (a format that gives text alone): its characters one after another along its baseline.
    private StandInRun Written(DocumentTextRun run, DocumentFont font)
    {
        if (!Shows(run.Text))
        {
            return StandInRun.Blank;
        }

        if (font.Symbolic)
        {
            return StandInRun.None;
        }

        var primary = StandIn(font, run.Text)?.Face;
        if (primary is null)
        {
            return new StandInRun(null, [], Shown(run.Text), 0);
        }

        var placed = new List<StandInGlyph>();
        var lost = new List<int>();
        var m = Map(run);
        float x = run.Box.X, y = run.Baseline ?? run.Box.Bottom;
        foreach (var rune in run.Text.EnumerateRunes())
        {
            var (face, glyph) = Find(font, primary, rune.Value);
            if (glyph == 0 && Seen(rune))
            {
                lost.Add(rune.Value);
                continue;
            }

            Count(face, rune.Value);
            placed.Add(new StandInGlyph(face, glyph, x, y, 1f, 0));
            float advance = face.Advance(glyph) / (float)Units(face);
            x += m.A * advance;
            y += m.B * advance;
        }

        return new StandInRun(primary, placed, lost, 0) { Made = [.. _made], Unmatched = [.. _unmatched] };
    }

    // The characters of glyph `i` drawn one after another from its origin, fitted to its width.
    private void Characters(DocumentTextRun run, DocumentFont font, IFontFace primary, int i, string text, float across, List<StandInGlyph> placed, List<int> lost)
    {
        var g = run.Glyphs.Span[i];
        int from = placed.Count;
        float own = 0f, ink = 0f;
        bool sign = true;
        foreach (var rune in text.EnumerateRunes())
        {
            if (!Seen(rune))
            {
                continue;
            }

            var (face, glyph) = Find(font, primary, rune.Value);
            if (glyph == 0)
            {
                lost.Add(rune.Value);
                continue;
            }

            Count(face, rune.Value);
            sign &= !Rune.IsLetterOrDigit(rune) && !UnicodeText.IsMark(rune.Value);
            placed.Add(new StandInGlyph(face, glyph, own, 0f, 1f, i));           // where it stands in the glyph's own text, for now
            float advance = face.Advance(glyph) / (float)Units(face);
            ink = sign ? Math.Max(ink, Ink(face, glyph)) : 0f;
            own += advance;
        }

        if (placed.Count == from)
        {
            return;
        }

        float width = context.Width(font, g.Glyph) is { } given ? given : across > 0f ? g.Advance / across : 0f;
        var (stretch, left) = Fit(own, width, sign ? ink : null);
        var m = Map(run);
        for (int k = from; k < placed.Count; k++)
        {
            float dx = left + placed[k].X * stretch;
            placed[k] = placed[k] with { X = g.X + m.A * dx, Y = g.Y + m.B * dx, Stretch = stretch };
        }
    }

    // How far a glyph `own` ems wide is stretched to be `width` ems wide, within the options' bounds, and how far it is
    // moved to stand in the middle of what is left (neither, when they are the same width to the thousandths it is written in). A sign (`ink`: how wide what it draws is) keeps its shape, narrowed only
    // when its ink is wider than its place.
    private (float Stretch, float Left) Fit(float own, float width, float? ink)
    {
        if (!(own > 0f) || !(width > 0f) || MathF.Abs(own - width) <= EmbeddedFonts.Tolerance)
        {
            return (1f, 0f);
        }

        float stretch = ink is { } wide ? wide <= width ? 1f : Math.Max(width / wide, context.Options.MinSubstituteStretch)
            : Math.Clamp(width / own, context.Options.MinSubstituteStretch, context.Options.MaxSubstituteStretch);
        return (stretch, (width - own * stretch) / 2f);
    }

    // How wide what a glyph draws is, in ems (0: nothing, or a damaged one).
    private static float Ink(IFontFace face, int glyph)
    {
        float least = float.PositiveInfinity, most = float.NegativeInfinity;
        try
        {
            var points = face.Outline(glyph).Points.Span;
            for (int i = 0; i < points.Length; i += 2)
            {
                (least, most) = (Math.Min(least, points[i]), Math.Max(most, points[i]));
            }
        }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException)
        {
            return 0f;
        }

        return most > least ? (most - least) / Units(face) : 0f;
    }

    // The glyph of a character in the run's face, else in the next one that has it (glyph 0: none has).
    private (IFontFace Face, int Glyph) Find(DocumentFont font, IFontFace primary, int codePoint)
    {
        if (primary.Glyph(codePoint) is > 0 and var glyph)
        {
            return (primary, glyph);                                           // the face the run's own text was found in, which comes first
        }

        if (!Seen(new Rune(codePoint)))
        {
            return (primary, 0);
        }

        string text = char.ConvertFromUtf32(codePoint);
        if (StandIn(font, text)?.Face is { } other && other.Glyph(codePoint) is > 0 and var found)
        {
            return (other, found);
        }

        // A form of a character that only its own code point holds (a letter's joined form, a wide digit): the character.
        string plain = UnicodeNormalization.Normalize(text, NormalizationForm.FormKC);
        if (plain != text && Rune.TryGetRuneAt(plain, 0, out var rune) && rune.Utf16SequenceLength == plain.Length)
        {
            if (primary.Glyph(rune.Value) is > 0 and var same)
            {
                return (primary, same);
            }

            if (StandIn(font, plain)?.Face is { } last && last.Glyph(rune.Value) is > 0 and var lastGlyph)
            {
                return (last, lastGlyph);
            }
        }

        return (primary, 0);
    }

    // Whether a character shows anything: not a space, a control or one with no look of its own.
    private static bool Seen(Rune rune) => !Rune.IsWhiteSpace(rune) && !Rune.IsControl(rune) && rune.Value != 0xFFFD && !UnicodeText.IsDefaultIgnorable(rune.Value);

    // The characters of a text that show anything.
    private static int[] Shown(string text) => [.. text.EnumerateRunes().Where(Seen).Select(r => r.Value)];

    private static bool Shows(string text)
    {
        foreach (var rune in text.EnumerateRunes())
        {
            if (Seen(rune))
            {
                return true;
            }
        }

        return false;
    }

    private static int Units(IFontFace face) => face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000;

    private static DocumentMatrix Map(DocumentTextRun run) => run.GlyphMatrix ?? new DocumentMatrix(run.FontSize, 0f, 0f, -run.FontSize, 0f, 0f);

    private static float Across(DocumentTextRun run)
    {
        var m = Map(run);
        return MathF.Sqrt(m.A * m.A + m.B * m.B);
    }

    // ---- letters that join ---------------------------------------------------------------------------------------------

    private static bool RightToLeft(string text) => text.Length > 0 && Rune.TryGetRuneAt(text, 0, out var rune) && UnicodeText.Bidi(rune.Value) is BidiClass.R or BidiClass.AL && Rune.IsLetter(rune);

    private static bool Mark(string text) => text.Length > 0 && Rune.TryGetRuneAt(text, 0, out var rune) && UnicodeText.IsMark(rune.Value);

    // The shaped glyphs of a run with letters written right to left, or null when it has none.
    private StandInGlyph[]?[]? Joined(DocumentTextRun run, string[] texts)
    {
        bool any = false;
        foreach (string text in texts)
        {
            any |= RightToLeft(text);
        }

        if (!any)
        {
            return null;
        }

        _joined ??= Join();
        return _joined.TryGetValue(run, out var glyphs) ? glyphs : null;
    }

    // A run on its line: how far along it starts and ends, how far across it stands (points, turned with its text).
    private sealed record Piece(DocumentTextRun Run, DocumentFont Font, string[] Texts, StandInGlyph[]?[] Shaped, float Size, float Angle, float Across, float Start, float End, int Index);

    // A glyph of a chain of runs, in the order they stand from left to right.
    private readonly record struct Cell(Piece Piece, int Glyph, string Text, float Start, float End);

    // Every run of the page drawn by characters that has letters written right to left, shaped with the runs beside it.
    private Dictionary<DocumentTextRun, StandInGlyph[]?[]> Join()
    {
        var joined = new Dictionary<DocumentTextRun, StandInGlyph[]?[]>(ReferenceEqualityComparer.Instance);
        var pieces = new List<Piece>();
        for (int r = 0; r < page.Runs.Count; r++)
        {
            var run = page.Runs[r];
            if (run.Face is not null || run.Glyphs.IsEmpty || joined.ContainsKey(run))
            {
                continue;
            }

            var texts = Texts(run);
            if (!Array.Exists(texts, t => RightToLeft(t) || Mark(t)))
            {
                continue;
            }

            var font = context.FontOf(run);
            float size = Across(run);
            if (!(size > 0f) || WayOf(run, font, texts).Way != Way.Characters)
            {
                continue;
            }

            var m = Map(run);
            var (ux, uy) = (m.A / size, m.B / size);
            float start = float.PositiveInfinity, end = float.NegativeInfinity;
            foreach (var g in run.Glyphs.Span)
            {
                float along = g.X * ux + g.Y * uy;
                (start, end) = (Math.Min(start, along), Math.Max(end, along + g.Advance));
            }

            var first = run.Glyphs.Span[0];
            var shaped = new StandInGlyph[]?[run.Glyphs.Length];
            joined.Add(run, shaped);
            pieces.Add(new Piece(run, font, texts, shaped, size, MathF.Round(MathF.Atan2(uy, ux) * 200f) / 200f, first.Y * ux - first.X * uy, start, end, r));
        }

        // Line by line: a run goes after the one whose end it stands at (the nearest, when text is drawn over itself).
        pieces.Sort(static (a, b) => a.Angle != b.Angle ? a.Angle.CompareTo(b.Angle) : a.Across != b.Across ? a.Across.CompareTo(b.Across) : a.Index.CompareTo(b.Index));
        for (int i = 0; i < pieces.Count;)
        {
            int j = i + 1;
            while (j < pieces.Count && pieces[j].Angle == pieces[i].Angle && pieces[j].Across - pieces[j - 1].Across <= 0.05f * pieces[i].Size)
            {
                j++;
            }

            Line(pieces.GetRange(i, j - i));
            i = j;
        }

        return joined;
    }

    private void Line(List<Piece> line)
    {
        line.Sort(static (a, b) => a.Start != b.Start ? a.Start.CompareTo(b.Start) : a.Index.CompareTo(b.Index));
        var chains = new List<List<Piece>>();
        foreach (var piece in line)
        {
            List<Piece>? nearest = null;
            float least = float.PositiveInfinity;
            for (int c = chains.Count - 1; c >= 0 && c >= chains.Count - 8; c--)
            {
                var last = chains[c][^1];
                float gap = (piece.Start - last.End) / piece.Size;
                if (gap is >= -JoinOverlap and <= JoinGap && Math.Abs(gap) < least && Math.Abs(last.Size - piece.Size) <= 0.1f * piece.Size)
                {
                    (nearest, least) = (chains[c], Math.Abs(gap));
                }
            }

            if (nearest is null)
            {
                chains.Add([piece]);
            }
            else
            {
                nearest.Add(piece);
            }
        }

        foreach (var chain in chains)
        {
            Chain(chain);
        }
    }

    // A chain of runs: its glyphs from left to right, each stretch of letters written right to left (their marks with them) shaped.
    private void Chain(List<Piece> chain)
    {
        var cells = new List<Cell>();
        foreach (var piece in chain)
        {
            var m = Map(piece.Run);
            var (ux, uy) = (m.A / piece.Size, m.B / piece.Size);
            int from = cells.Count;
            var glyphs = piece.Run.Glyphs.Span;
            for (int i = 0; i < glyphs.Length; i++)
            {
                float along = glyphs[i].X * ux + glyphs[i].Y * uy;
                cells.Add(new Cell(piece, i, piece.Texts[i], along, along + glyphs[i].Advance));
            }

            // Nearly every run's glyphs stand in order already.
            for (int i = from + 1; i < cells.Count; i++)
            {
                if (cells[i].Start < cells[i - 1].Start)
                {
                    var sorted = cells.GetRange(from, cells.Count - from).OrderBy(c => c.Start).ToArray();
                    for (int k = 0; k < sorted.Length; k++)
                    {
                        cells[from + k] = sorted[k];
                    }

                    break;
                }
            }
        }

        for (int i = 0; i < cells.Count;)
        {
            if (!RightToLeft(cells[i].Text) && !Mark(cells[i].Text))
            {
                i++;
                continue;
            }

            int j = i;
            bool letters = false;
            while (j < cells.Count && (RightToLeft(cells[j].Text) || Mark(cells[j].Text)) && (j == i || cells[j].Start - cells[j - 1].End <= JoinGap * cells[j].Piece.Size))
            {
                letters |= RightToLeft(cells[j].Text);
                j++;
            }

            if (letters)
            {
                Word(cells.GetRange(i, j - i));
            }

            i = j;
        }
    }

    // A stretch of right-to-left letters standing from left to right: its text in the order it is read, shaped, and each
    // cluster's glyphs placed over the document's glyphs it stands for.
    private void Word(List<Cell> cells)
    {
        // Letters stored as their joined forms are drawn as they are when the face has those forms (its own: letters made
        // with no font to match are shaped, below).
        string stored = string.Concat(cells.Select(c => c.Text));
        bool forms = Array.Exists(stored.ToCharArray(), Form);
        if (forms && cells.All(c => Mark(c.Text) || c.Text.All(Form))
            && StandIn(cells[0].Piece.Font, stored)?.Face is { } holds && !context.IsUnmatched(holds) && stored.EnumerateRunes().All(r => holds.Glyph(r.Value) > 0))
        {
            Forms(cells, holds);
            return;
        }

        // Each mark goes after the letter it stands over; the letters from right to left.
        var marks = new List<int>?[cells.Count];
        for (int i = 0; i < cells.Count; i++)
        {
            if (Mark(cells[i].Text) && Base(cells, i) is >= 0 and var over)
            {
                (marks[over] ??= []).Add(i);
            }
        }

        var text = new StringBuilder();
        var cellOf = new List<int>();                                          // each character's cell
        void Append(int cell)
        {
            string characters = forms ? UnicodeNormalization.Normalize(cells[cell].Text, NormalizationForm.FormKC) : cells[cell].Text;
            text.Append(characters);
            for (int k = 0; k < characters.Length; k++)
            {
                cellOf.Add(cell);
            }
        }

        for (int i = cells.Count - 1; i >= 0; i--)
        {
            if (!Mark(cells[i].Text))
            {
                Append(i);
                foreach (int mark in marks[i] ?? [])
                {
                    Append(mark);
                }
            }
        }

        // One font at a time, the rest of the word its context.
        string word = text.ToString();
        var placed = new Dictionary<int, PlacedLetter>();                      // by where each is in the word
        for (int start = 0; start < word.Length;)
        {
            var font = cells[cellOf[start]].Piece.Font;
            int end = start + 1;
            while (end < word.Length && ReferenceEquals(cells[cellOf[end]].Piece.Font, font))
            {
                end++;
            }

            if (StandIn(font, word[start..end])?.Face is { } face)
            {
                Shape(cells, cellOf, word, start, end - start, face, placed);
            }

            start = end;
        }

        Fill(cells, word, placed);
    }

    // A letter of a word as it is drawn: its cell, the last letter it stands for (a ligature's), where it begins and ends (in
    // ems, from the left of its place), how far it is stretched, and its glyphs in the face, each with where it stands (null:
    // not known to join along one line).
    private readonly record struct PlacedLetter(int Cell, int Last, float Left, float End, float Stretch, IFontFace Face, (int Glyph, int X)[]? Glyphs);

    // The stroke that joins two letters, how far it may run on between them, how far it goes into each and how near a
    // letter's edge its own stroke ends when it joins there, in ems.
    private const int Tatweel = 0x640;
    private const float MostFill = 2f, FillOverlap = 0.01f, Reach = 0.02f;

    // A face's stroke that joins letters: its glyph, where its ink begins and ends at the middle of its height, and that height, in the font's units.
    private readonly record struct JoinStroke(int Glyph, double From, double To, double Height);

    private readonly Dictionary<IFontFace, JoinStroke?> _strokes = new(ReferenceEqualityComparer.Instance);

    private JoinStroke? StrokeOf(IFontFace face)
    {
        if (!_strokes.TryGetValue(face, out var stroke))
        {
            int glyph = face.Glyph(Tatweel);
            if (glyph > 0 && ShapeOf(face, glyph) is { IsEmpty: false } shape && shape.Bounds.CenterY is var height && shape.Runs(height) is { Count: > 0 } runs)
            {
                stroke = new JoinStroke(glyph, runs.Min(r => r.From), runs.Max(r => r.To), height);     // at that height: its ends may lean
            }

            _strokes[face] = stroke;
        }

        return stroke;
    }

    // A glyph's shape; empty for a damaged one, which the drawing counts where it draws it.
    private static GlyphShape ShapeOf(IFontFace face, int glyph)
    {
        try
        {
            return GlyphShape.Of(face.Outline(glyph));
        }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException)
        {
            return GlyphShape.Of(GlyphOutline.Empty);
        }
    }

    // Where a letter's ink begins and ends at the height its face's stroke joins at, in ems from the left of its place; null for none there.
    private (float From, float To)? InkOf(in PlacedLetter letter)
    {
        if (letter.Glyphs is not { } glyphs || StrokeOf(letter.Face) is not { } stroke)
        {
            return null;
        }

        double from = double.PositiveInfinity, to = double.NegativeInfinity;
        foreach (var (glyph, x) in glyphs)
        {
            foreach (var (low, high) in ShapeOf(letter.Face, glyph).Runs(stroke.Height))
            {
                (from, to) = (Math.Min(from, x + low), Math.Max(to, x + high));
            }
        }

        double scale = letter.Stretch / Units(letter.Face);
        return from < to ? (letter.Left + (float)(from * scale), letter.Left + (float)(to * scale)) : null;
    }

    // What is left open between two letters that join, `right` read first, in ems from the left of the other's place; null
    // when their strokes meet, or do not run to where they would.
    private (float From, float To)? Open(List<Cell> cells, in PlacedLetter right, in PlacedLetter left)
    {
        var (a, b) = (cells[right.Cell], cells[left.Cell]);
        float Place(float x) => (a.Start + (x * a.Piece.Size) - b.Start) / b.Piece.Size;
        float from = left.End, to = Place(right.Left);
        if (to - from <= EmbeddedFonts.Tolerance || to - from >= MostFill)
        {
            return null;                                                       // side by side, as nearly every pair is: their ink is not looked at
        }

        if (!context.IsUnmatched(right.Face) || !context.IsUnmatched(left.Face))
        {
            if (InkOf(right) is not { } first || InkOf(left) is not { } second || first.From > right.Left + Reach || second.To < left.End - Reach)
            {
                return null;
            }

            (from, to) = (second.To, Place(first.From));
        }

        return to - from > EmbeddedFonts.Tolerance ? (from, to) : null;
    }

    // Letters keep their shape in the place the document gives them: the stroke that joins two of them runs on over what is
    // left open between them.
    private void Fill(List<Cell> cells, string word, Dictionary<int, PlacedLetter> placed)
    {
        foreach (var right in placed.Values)
        {
            if (JoinsNext(word, right.Last, out int next) && placed.TryGetValue(next, out var left) && Open(cells, right, left) is var (from, to) && StrokeOf(left.Face) is { } stroke
                && cells[left.Cell] is var b && b.Piece.Shaped[b.Glyph] is { } glyphs)
            {
                var m = Map(b.Piece.Run);
                var origin = b.Piece.Run.Glyphs.Span[b.Glyph];
                int units = Units(left.Face);
                float stretch = (to - from + (2 * FillOverlap)) * units / (float)(stroke.To - stroke.From), dx = from - FillOverlap - ((float)stroke.From * stretch / units);
                b.Piece.Shaped[b.Glyph] = [.. glyphs, new StandInGlyph(left.Face, stroke.Glyph, origin.X + m.A * dx, origin.Y + m.B * dx, stretch, b.Glyph)];
            }
        }
    }

    // The letters at an opening (Open), and, of those joined on one side only, where they go: to the free edge of their
    // place, so that what is left of it is all where the stroke fills it. Each is by where it is in the word.
    private Dictionary<int, float> Moved(List<Cell> cells, string word, Dictionary<int, PlacedLetter> placed)
    {
        var moved = new Dictionary<int, float>();
        foreach (var (at, right) in placed)
        {
            if (JoinsNext(word, right.Last, out int next) && placed.TryGetValue(next, out var left) && Open(cells, right, left) is not null)
            {
                bool first = !JoinsBefore(word, at), last = !JoinsNext(word, left.Last, out _);
                moved[at] = first && right.Left > 0f ? 2 * right.Left : right.Left;
                moved[next] = last && left.Left > 0f ? 0f : left.Left;
            }
        }

        return moved;
    }

    // Letters stored as their joined forms, in a face that has those forms: drawn as they are, but for those whose strokes do
    // not meet over the places the document gives them.
    private void Forms(List<Cell> cells, IFontFace face)
    {
        var word = new StringBuilder();
        var placed = new Dictionary<int, PlacedLetter>();
        bool marks = false;
        for (int i = cells.Count - 1; i >= 0; i--)
        {
            var cell = cells[i];
            if (Mark(cell.Text) || !Rune.TryGetRuneAt(cell.Text, 0, out var form) || form.Utf16SequenceLength != cell.Text.Length)
            {
                marks = true;
                continue;
            }

            string letters = UnicodeNormalization.Normalize(cell.Text, NormalizationForm.FormKC);
            int glyph = face.Glyph(form.Value), last = letters.Length - 1;
            while (last > 0 && UnicodeText.IsMark(letters[last]))
            {
                last--;
            }

            float own = face.Advance(glyph) / (float)Units(face), width = context.Width(cell.Piece.Font, cell.Piece.Run.Glyphs.Span[cell.Glyph].Glyph) ?? (cell.End - cell.Start) / cell.Piece.Size;
            var (stretch, left) = Fit(own, width, null);
            placed[word.Length] = new PlacedLetter(i, word.Length + last, left, left + (own * stretch), stretch, face, [(glyph, 0)]);
            word.Append(letters);
        }

        string read = word.ToString();
        foreach (var (at, to) in Moved(cells, read, placed))
        {
            var letter = placed[at];
            float left = marks ? letter.Left : to;                             // a mark stands where the document has it, over its letter
            placed[at] = letter with { Left = left, End = letter.End + left - letter.Left };
            var cell = cells[letter.Cell];
            var m = Map(cell.Piece.Run);
            var origin = cell.Piece.Run.Glyphs.Span[cell.Glyph];
            cell.Piece.Shaped[cell.Glyph] = [new StandInGlyph(face, letter.Glyphs![0].Glyph, origin.X + m.A * left, origin.Y + m.B * left, letter.Stretch, cell.Glyph)];
        }

        Fill(cells, read, placed);
    }

    // Whether a letter read before the one at `at` joins it, marks between them or not.
    private static bool JoinsBefore(string word, int at)
    {
        int before = at - 1;
        while (before > 0 && (char.IsLowSurrogate(word[before]) || UnicodeText.Joining(UnicodeText.CodePointAt(word, before, out _)) == JoiningType.T))
        {
            before--;
        }

        return before >= 0 && JoinsNext(word, before, out int next) && next == at;
    }

    // Whether the letter at `at` joins the one read after it, and where that one is (-1 when it joins none): marks may stand between them.
    private static bool JoinsNext(string word, int at, out int next)
    {
        next = -1;
        if (UnicodeText.Joining(UnicodeText.CodePointAt(word, at, out int width)) is not (JoiningType.D or JoiningType.C or JoiningType.L))
        {
            return false;
        }

        for (int after = at + width; after < word.Length; after += width)
        {
            var joining = UnicodeText.Joining(UnicodeText.CodePointAt(word, after, out width));
            if (joining != JoiningType.T)
            {
                next = joining is JoiningType.D or JoiningType.C or JoiningType.R ? after : -1;
                break;
            }
        }

        return next >= 0;
    }

    private static bool Form(char c) => c is >= '\uFB1D' and <= '\uFDFF' or >= '\uFE70' and <= '\uFEFC';

    // The letter a mark stands over: the one whose width its origin is in (the nearest in the order stored), else the next one.
    private static int Base(List<Cell> cells, int mark)
    {
        int best = -1, nearest = int.MaxValue;
        float at = cells[mark].Start, slack = 0.02f * cells[mark].Piece.Size;
        for (int i = 0; i < cells.Count; i++)
        {
            if (!Mark(cells[i].Text) && at >= cells[i].Start - slack && at <= cells[i].End + slack && Math.Abs(i - mark) < nearest)
            {
                (best, nearest) = (i, Math.Abs(i - mark));
            }
        }

        for (int step = 1; best < 0 && step < cells.Count; step++)
        {
            best = mark + step < cells.Count && !Mark(cells[mark + step].Text) ? mark + step : mark - step >= 0 && !Mark(cells[mark - step].Text) ? mark - step : -1;
        }

        return best;
    }

    private void Shape(List<Cell> cells, List<int> cellOf, string word, int start, int length, IFontFace face, Dictionary<int, PlacedLetter> placed)
    {
        string script = "Arab";
        foreach (var rune in word.AsSpan(start, length).EnumerateRunes())
        {
            if (!UnicodeText.IsMark(rune.Value))
            {
                script = UnicodeText.Script(rune.Value);
                break;
            }
        }

        ShapedGlyph[] shaped;
        try
        {
            shaped = TextShapers.Shape(face, word, new TextRun(start, length, script, RightToLeft: true) { Clusters = TextClusters.Characters });
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or ArgumentException or IndexOutOfRangeException)
        {
            context.Issue(DocumentIssue.NotDrawn, $"page {page.Index + 1}: letters of {face.Family} are drawn unjoined: its layout tables could not be read ({e.Message})");
            return;
        }

        // Where each glyph stands by the shaper's own advances, and the clusters in the text's order.
        var pens = new int[shaped.Length];
        var clusters = new SortedSet<int>();
        for (int g = 0, pen = 0; g < shaped.Length; g++)
        {
            pens[g] = pen;
            pen += shaped[g].XAdvance;
            clusters.Add(shaped[g].Cluster);
        }

        int[] starts = [.. clusters];
        var placement = new Dictionary<int, (int Cell, float Stretch, float Left, int Origin)>();     // each letter's cluster, as placed
        var drawn = new Dictionary<int, List<StandInGlyph>>();
        int units = Units(face);
        bool alone = context.IsUnmatched(face);
        var its = new Dictionary<int, PlacedLetter>();
        for (int c = 0; c < starts.Length; c++)
        {
            int from = starts[c], to = c + 1 < starts.Length ? starts[c + 1] : start + length, leftmost = -1, last = from;
            float left = float.PositiveInfinity, right = float.NegativeInfinity;
            for (int k = from; k < to; k++)
            {
                var cell = cells[cellOf[k]];
                if (Mark(cell.Text))
                {
                    continue;
                }

                if (cell.Start < left)
                {
                    (left, leftmost) = (cell.Start, cellOf[k]);
                }

                right = Math.Max(right, cell.End);
                last = UnicodeText.IsMark(word[k]) || char.IsLowSurrogate(word[k]) ? last : k;
            }

            int total = 0, origin = int.MaxValue;
            bool missing = false, level = true;                                // whether it stands on the line, where the stroke that joins letters does
            for (int g = 0; g < shaped.Length; g++)
            {
                if (shaped[g].Cluster == from)
                {
                    total += shaped[g].XAdvance;
                    origin = Math.Min(origin, pens[g]);
                    missing |= shaped[g].Glyph == 0;
                    level &= shaped[g].YOffset == 0 || shaped[g].XAdvance == 0;
                }
            }

            if (missing)
            {
                continue;                                                      // the face lacks it: its characters are looked for elsewhere
            }

            for (int k = from; k < to; k++)
            {
                drawn.TryAdd(cellOf[k], []);                                   // its glyphs are drawn by the cluster's (a ligature's by one)
            }

            if (leftmost >= 0)
            {
                var (stretch, shift) = Fit(total / (float)units, (right - left) / cells[leftmost].Piece.Size, null);
                if (alone)
                {
                    // Joined on one side only: what is left of its place is all there, where the stroke fills it.
                    bool before = JoinsBefore(word, from), after = JoinsNext(word, last, out _);
                    shift = before == after ? shift : after ? 2 * shift : 0f;
                }

                placement[from] = (leftmost, stretch, shift, origin);
                its[from] = new PlacedLetter(leftmost, last, shift, shift + total * stretch / units, stretch, face,
                    level ? [.. shaped.Select((g, i) => (Shaped: g, Pen: pens[i])).Where(g => g.Shaped.Cluster == from && g.Shaped.YOffset == 0).Select(g => (g.Shaped.Glyph, g.Pen + g.Shaped.XOffset - origin))] : null);
            }
        }

        if (!alone)
        {
            foreach (var (at, to) in Moved(cells, word, its))
            {
                var letter = its[at];
                its[at] = letter with { Left = to, End = letter.End + to - letter.Left };
                placement[at] = placement[at] with { Left = to };
            }
        }

        foreach (var (at, letter) in its)
        {
            placed[at] = letter;
        }

        for (int g = 0; g < shaped.Length; g++)
        {
            // A mark on its own is placed with the letter it follows in the text.
            int at = Array.BinarySearch(starts, shaped[g].Cluster);
            while (at > 0 && !placement.ContainsKey(starts[at]) && Mark(cells[cellOf[starts[at]]].Text))
            {
                at--;
            }

            if (!drawn.TryGetValue(cellOf[shaped[g].Cluster], out var list))
            {
                continue;
            }

            if (at < 0 || !placement.TryGetValue(starts[at], out var letter))
            {
                drawn.Remove(cellOf[shaped[g].Cluster]);                       // over a letter the face lacks: drawn where the document has it
                continue;
            }

            var cell = cells[letter.Cell];
            var m = Map(cell.Piece.Run);
            var origin = cell.Piece.Run.Glyphs.Span[cell.Glyph];
            float dx = letter.Left + (pens[g] + shaped[g].XOffset - letter.Origin) * letter.Stretch / units, dy = shaped[g].YOffset / (float)units;
            list.Add(new StandInGlyph(face, shaped[g].Glyph, origin.X + m.A * dx + m.C * dy, origin.Y + m.B * dx + m.D * dy, letter.Stretch, cells[cellOf[shaped[g].Cluster]].Glyph));
        }

        foreach (var (cell, glyphs) in drawn)
        {
            cells[cell].Piece.Shaped[cells[cell].Glyph] = [.. glyphs];
        }
    }
}
