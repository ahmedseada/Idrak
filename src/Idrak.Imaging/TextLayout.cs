// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>How the lines of a block sit between its edges.</summary>
public enum TextAlignment
{
    /// <summary>At the paragraph's start: right for right-to-left text, left for left-to-right.</summary>
    Start,

    /// <summary>At the paragraph's end.</summary>
    End,

    /// <summary>Against the left edge.</summary>
    Left,

    /// <summary>Against the right edge.</summary>
    Right,

    /// <summary>Centred.</summary>
    Center,

    /// <summary>Both edges, the spaces widened (a paragraph's last line at its start).</summary>
    Justify,
}

/// <summary>How text is set: its font and size, the fonts for characters the font lacks, the line spacing, the language and features.</summary>
/// <param name="Font">The font.</param>
/// <param name="Size">The size in pixels per em.</param>
public sealed record TextStyle(IFontFace Font, float Size)
{
    /// <summary>Fonts for a run whose characters the font does not all have, tried in order (Latin or digits in an Arabic font, say).</summary>
    public IReadOnlyList<IFontFace> Fallbacks { get; init; } = [];

    /// <summary>What makes a character none of the fonts has: a <see cref="FontCompleters"/> name (null: <see cref="FontCompleters.Matched"/>).</summary>
    public string? FontCompleter { get; init; }

    /// <summary>
    /// That completer's settings, <c>KEY=VALUE,...</c>, or <see cref="FontCompletionOptions.Off"/> for the font's sign of a
    /// missing glyph instead (null: the variable <see cref="FontCompletionOptions.SettingsVariable"/>'s, its defaults unless set).
    /// </summary>
    public string? FontCompletion { get; init; }

    /// <summary>The distance between baselines as a multiple of the font's line height (1: as the font says).</summary>
    public float LineSpacing { get; init; } = 1f;

    /// <summary>The lines drawn with the text: under each of its lines, through it, both or none.</summary>
    public TextDecoration Decoration { get; init; }

    /// <summary>The text's language, a BCP 47 tag ("ar"), or null.</summary>
    public string? Language { get; init; }

    /// <summary>
    /// OpenType features turned on ("+smcp") or off ("-liga") over the shapers' defaults, or given a value as HarfBuzz
    /// reads it ("salt=2": for an alternate substitution, the second alternate; 1, the default, the first; 0 off); null
    /// for the defaults.
    /// </summary>
    public IReadOnlyCollection<string>? Features { get; init; }

    /// <summary>
    /// The seed of the features given the value "random" ("ALTS=random": each glyph an alternate substitution covers takes
    /// itself or one of its alternates): mixed with each paragraph's place in the text into its runs' seeds
    /// (<see cref="TextRun.Seed"/>), so the same seed and text give the same picks (0 unless set).
    /// </summary>
    public int Seed { get; init; }

    /// <summary>The page this text is a part of: what its texts lack is made together, and what was made is gathered there; null for a text by itself.</summary>
    internal PageLetters? Page { get; init; }

    /// <summary>Pixels per font unit of <paramref name="font"/> at this size.</summary>
    public float Scale(IFontFace font) => Size / font.Metrics.UnitsPerEm;
}

/// <summary>The characters made while a page's texts are set: made for the page's whole text at once, so its lines share a completed font.</summary>
/// <param name="text">The page's text, read when a character is lacking.</param>
internal sealed class PageLetters(Func<string> text)
{
    private readonly SortedSet<int> _made = [], _unmatched = [];
    private readonly List<string> _refused = [];
    private string? _text;

    public string Text => _text ??= text();

    public IReadOnlyList<int> Made => _made.Count == 0 ? [] : [.. _made];

    public IReadOnlyList<int> Unmatched => _unmatched.Count == 0 ? [] : [.. _unmatched];

    public IReadOnlyList<string> Refused => _refused;

    public void Add(TextFonts given)
    {
        _made.UnionWith(given.Made);
        _unmatched.UnionWith(given.Unmatched ? given.Made : []);
        _refused.AddRange(given.Refused.Where(r => !_refused.Contains(r)));
    }
}

/// <summary>A glyph placed on a line: its font, glyph, pen position (the baseline at y, pixels) and scale (pixels per font unit).</summary>
public readonly record struct PlacedGlyph(IFontFace Font, int Glyph, float X, float Y, float Scale)
{
    /// <summary>Its cluster: the index in its paragraph of the first character it was shaped from (a mark shares its base's).</summary>
    public int Cluster { get; init; }
}

/// <summary>One line of a laid-out block: its text (in reading order), where it sits and its glyphs in drawing order.</summary>
public sealed class TextLine
{
    /// <summary>The line's text in reading (logical) order, trailing spaces left out.</summary>
    public required string Text { get; init; }

    /// <summary>Its first index in the block's text, and its length (with its trailing spaces).</summary>
    public required int Start { get; init; }

    /// <inheritdoc cref="Start"/>
    public required int Length { get; init; }

    /// <summary>The width of its ink advance, in pixels (trailing spaces left out).</summary>
    public required float Width { get; init; }

    /// <summary>Its baseline, in pixels from the block's top.</summary>
    public required float Baseline { get; init; }

    /// <summary>Whether its paragraph reads right to left.</summary>
    public required bool RightToLeft { get; init; }

    /// <summary>The glyphs, left to right as drawn, positions relative to the block's top-left corner.</summary>
    public required IReadOnlyList<PlacedGlyph> Glyphs { get; init; }

    /// <summary>The left edge of its ink advance, in pixels from the block's left.</summary>
    public required float Left { get; init; }
}

/// <summary>Text laid out in lines within a width.</summary>
public sealed class TextBlock
{
    /// <summary>The lines, top to bottom.</summary>
    public required IReadOnlyList<TextLine> Lines { get; init; }

    /// <summary>The width it was laid out in (pixels).</summary>
    public required float Width { get; init; }

    /// <summary>Its height: the last line's bottom (pixels).</summary>
    public required float Height { get; init; }

    /// <summary>The style it was set in.</summary>
    public required TextStyle Style { get; init; }

    /// <summary>The text it was laid out from (each line of it a paragraph; its lines' starts index into it); "" for a block made otherwise.</summary>
    public string Text { get; init; } = "";

    /// <summary>The characters none of the style's fonts has, whose shapes were made to look like the font of their run, ascending.</summary>
    public IReadOnlyList<int> Made { get; init; } = [];

    /// <summary>Those of <see cref="Made"/> made without a font to match, since none of the style's may be changed: plain letters.</summary>
    public IReadOnlyList<int> Unmatched { get; init; } = [];

    /// <summary>Why a font was used as it is where it lacks a character, a sentence each (its licence forbids changing it).</summary>
    public IReadOnlyList<string> Refused { get; init; } = [];
}

/// <summary>
/// Lays out text in any script: each paragraph (lines of the text) through the Unicode bidirectional algorithm, cut into
/// runs of one script and direction, each shaped by its script's shaper (<see cref="TextShapers"/>) with the style's font
/// or the first fallback that has its characters (a run no one font has is set in several, a character none has made to
/// look like the font with the most of the run: <see cref="FontCompleters.ForText"/>); lines broken at spaces (between CJK characters, and inside a word too
/// long for a line), each line's runs in visual order, aligned or justified.
/// </summary>
public static class TextLayout
{
    /// <summary>Lays <paramref name="text"/> out in lines no wider than <paramref name="maxWidth"/> pixels.</summary>
    /// <param name="text">The text; each line of it ('\n') is a paragraph.</param>
    /// <param name="style">The font, size and the rest.</param>
    /// <param name="maxWidth">The widest a line may be (pixels); <see cref="float.PositiveInfinity"/> for one line per paragraph.</param>
    /// <param name="alignment">Where lines sit.</param>
    /// <param name="rightToLeft">The paragraphs' direction, or null for each one's first strong character's.</param>
    public static TextBlock Layout(string text, TextStyle style, float maxWidth = float.PositiveInfinity, TextAlignment alignment = TextAlignment.Start,
        bool? rightToLeft = null)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(style);
        if (!(maxWidth > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(maxWidth), maxWidth, "A line's width must be above 0.");
        }

        var metrics = style.Font.Metrics;
        float scale = style.Scale(style.Font);
        float lineHeight = metrics.LineHeight * scale * style.LineSpacing;
        float ascent = metrics.Ascender * scale;
        var lines = new List<TextLine>();
        var made = new Lacking(style, text);
        float baseline = ascent;
        int paragraphStart = 0;
        foreach (string paragraph in text.Split('\n'))
        {
            string p = paragraph.TrimEnd('\r');
            if (p.Length == 0)
            {
                baseline += lineHeight;
                paragraphStart += paragraph.Length + 1;
                continue;
            }

            var (levels, classes, rtl) = Bidi.Resolve(p, rightToLeft);
            int seed = PageDrawing.Mix(style.Seed, paragraphStart);
            var breaks = BreakLines(p, levels, style, maxWidth, seed, made);
            for (int b = 0; b < breaks.Count; b++)
            {
                var (start, end) = breaks[b];
                bool last = b == breaks.Count - 1;
                lines.Add(SetLine(p, paragraphStart, start, end, levels, classes, rtl, style, maxWidth, alignment, last, baseline, seed, made));
                baseline += lineHeight;
            }

            paragraphStart += paragraph.Length + 1;
        }

        float height = lines.Count == 0 ? 0 : baseline - lineHeight - metrics.Descender * scale;
        return new TextBlock { Lines = lines, Width = float.IsFinite(maxWidth) ? maxWidth : lines.Count == 0 ? 0 : lines.Max(l => l.Width), Height = height, Style = style, Text = text, Made = made.Made, Unmatched = made.Unmatched, Refused = made.Refused };
    }

    /// <summary>The width of <paramref name="text"/> set on one line (pixels).</summary>
    public static float Measure(string text, TextStyle style) => Layout(text, style).Lines.Sum(l => l.Width);

    /// <summary>Whether <paramref name="text"/> runs right to left: the way of its first character that has one (left to right when none has).</summary>
    public static bool IsRightToLeft(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return text.Length > 0 && Bidi.Resolve(text.Replace('\n', ' ')).RightToLeft;
    }

    // The shaped runs of [start, end) of a paragraph with its levels, in text order, each with the font that shapes it and
    // the paragraph's seed.
    private static List<(TextRun Run, byte Level, IFontFace Font, ShapedGlyph[] Glyphs)> Shape(string p, byte[] levels, int start, int end, TextStyle style, int seed, Lacking made)
    {
        var shaped = new List<(TextRun, byte, IFontFace, ShapedGlyph[])>();
        foreach (var (run, level) in Itemizer.Runs(p, levels, start, end, style.Language))
        {
            var font = FontFor(p, run, style);
            var glyphs = TextShapers.Shape(font, p, run with { Seed = seed }, style.Features);
            if (!Array.Exists(glyphs, g => g.Glyph == 0 && !char.IsControl(p[g.Cluster])) || made.IsOff)
            {
                shaped.Add((run, level, font, glyphs));
                continue;
            }

            // The font has no glyph for some of it: in parts, each in a font that has it, or that is given it.
            foreach (var (part, other) in made.Parts(p, run, font))
            {
                if (part == run && ReferenceEquals(other, font))
                {
                    shaped.Add((run, level, font, glyphs));
                    continue;
                }

                shaped.Add((part, level, other, TextShapers.Shape(other, p, part with { Seed = seed }, style.Features)));
            }
        }

        return shaped;
    }

    // What sets the characters a run's font has no glyph for: made when the first is met, for one layout's text (or its page's).
    private sealed class Lacking(TextStyle style, string text)
    {
        private readonly PageLetters _letters = new(() => text);
        private string? _settings;

        public bool IsOff => FontCompletionOptions.IsOff(_settings ??= style.FontCompletion ?? Environment.GetEnvironmentVariable(FontCompletionOptions.SettingsVariable) ?? "");

        public IReadOnlyList<int> Made => _letters.Made;

        public IReadOnlyList<int> Unmatched => _letters.Unmatched;

        public IReadOnlyList<string> Refused => _letters.Refused;

        // A run in one font where one has it all, else each word in the first font that has all of it, else each letter with
        // its marks; the space after a word in the word's font; what no font has stays in `first`, the run's font.
        public IReadOnlyList<(TextRun Part, IFontFace Font)> Parts(string p, TextRun run, IFontFace first)
        {
            var given = FontCompleters.ForText([style.Font, .. style.Fallbacks], p.Substring(run.Start, run.Length), style.FontCompleter, _settings, (style.Page ?? _letters).Text);
            _letters.Add(given);
            style.Page?.Add(given);
            int end = run.Start + run.Length;
            if (given.Fonts.FirstOrDefault(f => Has(f, p, run.Start, end)) is { } whole)
            {
                return [(run, whole)];
            }

            var parts = new List<(TextRun, IFontFace)>();
            int from = run.Start;
            IFontFace? font = null;
            for (int at = run.Start, stop; at < end; at = stop)
            {
                bool space = char.IsWhiteSpace(p[at]);
                for (stop = at + 1; stop < end && char.IsWhiteSpace(p[stop]) == space;)
                {
                    stop++;
                }

                if (space && font is not null && Has(font, p, at, stop))
                {
                    continue;
                }

                if (given.Fonts.FirstOrDefault(f => Has(f, p, at, stop)) is { } word)
                {
                    Put(at, word);
                    continue;
                }

                for (int i = at, next; i < stop; i = next)
                {
                    int letter = UnicodeText.CodePointAt(p, i, out next);
                    next += i;
                    while (next < stop && UnicodeText.CodePointAt(p, next, out int width) is var c && (UnicodeText.IsMark(c) || UnicodeText.IsDefaultIgnorable(c)))
                    {
                        next += width;
                    }

                    int start = i, until = next;
                    Put(i, given.Fonts.FirstOrDefault(f => Has(f, p, start, until)) ?? given.Fonts.FirstOrDefault(f => f.Glyph(letter) > 0) ?? first);
                }
            }

            parts.Add((run with { Start = from, Length = end - from }, font!));
            return parts;

            // What starts at `at` is in `other`: a new part unless the one before is too.
            void Put(int at, IFontFace other)
            {
                if (font is not null && !ReferenceEquals(other, font))
                {
                    parts.Add((run with { Start = from, Length = at - from }, font));
                    from = at;
                }

                font = other;
            }
        }

        private static bool Has(IFontFace font, string p, int start, int end)
        {
            for (int i = start; i < end;)
            {
                int c = UnicodeText.CodePointAt(p, i, out int width);
                i += width;
                if (font.Glyph(c) == 0 && !UnicodeText.IsDefaultIgnorable(c) && c is not ('\t' or '\r'))
                {
                    return false;
                }
            }

            return true;
        }
    }

    // The style's font when it has every visible character of the run, else the first fallback that has them all.
    private static IFontFace FontFor(string p, TextRun run, TextStyle style)
    {
        if (Covers(style.Font, p, run) || style.Fallbacks.Count == 0)
        {
            return style.Font;
        }

        foreach (var fallback in style.Fallbacks)
        {
            if (Covers(fallback, p, run))
            {
                return fallback;
            }
        }

        return style.Font;
    }

    private static bool Covers(IFontFace font, string p, TextRun run)
    {
        for (int i = run.Start; i < run.Start + run.Length;)
        {
            int cp = UnicodeText.CodePointAt(p, i, out int w);
            i += w;
            if (cp is ' ' or '\t' or 0xA0 || UnicodeText.IsDefaultIgnorable(cp) || UnicodeText.IsMark(cp))
            {
                continue;
            }

            if (font.Glyph(cp) == 0)
            {
                return false;
            }
        }

        return true;
    }

    // Greedy breaks: the widths of each character's clusters from one shaping of the whole paragraph, a line ending after
    // the last space (or between CJK characters) that keeps it within the width, inside a word when no such place fits.
    private static List<(int Start, int End)> BreakLines(string p, byte[] levels, TextStyle style, float maxWidth, int seed, Lacking made)
    {
        var widths = new float[p.Length];
        foreach (var (_, _, font, glyphs) in Shape(p, levels, 0, p.Length, style, seed, made))
        {
            float s = style.Scale(font);
            foreach (var g in glyphs)
            {
                widths[g.Cluster] += g.XAdvance * s;
            }
        }

        var lines = new List<(int, int)>();
        int lineStart = 0;
        while (lineStart < p.Length)
        {
            float width = 0;
            int lastBreak = -1, i = lineStart;
            for (; i < p.Length; i++)
            {
                bool space = p[i] is ' ' or '\t';
                if (!space && width + widths[i] > maxWidth && i > lineStart)
                {
                    break;
                }

                width += widths[i];
                if (space ? !IsInNumber(p, i + 1) : IsBreakAfter(p, i))
                {
                    lastBreak = i + 1;
                }
            }

            if (i >= p.Length)
            {
                lines.Add((lineStart, p.Length));
                break;
            }

            int end = lastBreak > lineStart ? lastBreak : Math.Max(i, lineStart + 1);
            if (char.IsLowSurrogate(p[Math.Min(end, p.Length - 1)]) && end < p.Length)
            {
                end++;
            }

            lines.Add((lineStart, end));
            lineStart = end;
        }

        return lines;
    }

    /// <summary>
    /// Whether a text parted before <paramref name="at"/> would be parted inside a date or a number written with strokes and
    /// spaces ("17 /3 /2026"): a digit or a stroke on both sides of the spaces there, a stroke on one at least.
    /// </summary>
    public static bool IsInNumber(string p, int at)
    {
        ArgumentNullException.ThrowIfNull(p);
        int before = at - 1, after = at;
        while (before >= 0 && char.IsWhiteSpace(p[before]))
        {
            before--;
        }

        while (after < p.Length && char.IsWhiteSpace(p[after]))
        {
            after++;
        }

        return before >= 0 && after < p.Length && (char.IsDigit(p[before]) || p[before] == '/') && (char.IsDigit(p[after]) || p[after] == '/') && (p[before] == '/' || p[after] == '/');
    }

    // Whether a text may be parted before `at`, its halves set apart: at its ends, beside a space, or in a script written without them.
    internal static bool IsBetweenWords(string p, int at) => at <= 0 || at >= p.Length || char.IsWhiteSpace(p[at]) || char.IsWhiteSpace(p[at - 1]) || (p[at - 1] is not ('-' or '/') && IsBreakAfter(p, at - 1));

    // A line may end after a CJK character, or after a hyphen or slash between letters.
    private static bool IsBreakAfter(string p, int i)
    {
        char c = p[i];
        if (c is '-' or '/' && i + 1 < p.Length && char.IsLetterOrDigit(p[i + 1]))
        {
            return true;
        }

        string script = UnicodeText.Script(c);
        return script is "Hani" or "Hira" or "Kana" or "Hang" or "Bopo" || c is '、' or '。';
    }

    private static TextLine SetLine(string p, int paragraphStart, int start, int end, byte[] paragraphLevels, BidiClass[] classes, bool rtl, TextStyle style,
        float maxWidth, TextAlignment alignment, bool lastOfParagraph, float baseline, int seed, Lacking made)
    {
        // Trailing spaces stay in the line but are not drawn or counted.
        int inkEnd = end;
        while (inkEnd > start && p[inkEnd - 1] is ' ' or '\t')
        {
            inkEnd--;
        }

        var levels = (byte[])paragraphLevels.Clone();
        Bidi.Reorder(paragraphLevels, classes, start, inkEnd, rtl, Span<int>.Empty, levels.AsSpan(start, inkEnd - start));   // the line's levels after L1, in place
        var runs = Shape(p, levels, start, inkEnd, style, seed, made);

        // L2 over runs: from the highest level down to the lowest odd one, each sequence at or above it reversed.
        var order = Enumerable.Range(0, runs.Count).ToArray();
        if (runs.Count > 1)
        {
            int highest = runs.Max(r => r.Level), lowestOdd = runs.Where(r => r.Level % 2 == 1).Select(r => (int)r.Level).DefaultIfEmpty(int.MaxValue).Min();
            var runLevels = runs.Select(r => (int)r.Level).ToArray();
            for (int level = highest; level >= lowestOdd && level > 0; level--)
            {
                for (int i = 0; i < order.Length; i++)
                {
                    if (runLevels[i] < level)
                    {
                        continue;
                    }

                    int j = i;
                    while (j < order.Length && runLevels[j] >= level)
                    {
                        j++;
                    }

                    Array.Reverse(order, i, j - i);
                    Array.Reverse(runLevels, i, j - i);
                    i = j;
                }
            }
        }

        // Pen positions left to right; spaces counted for justification.
        var placed = new List<(PlacedGlyph Glyph, bool Space, float Advance)>();
        float x = 0;
        foreach (int r in order)
        {
            var (_, _, font, glyphs) = runs[r];
            float s = style.Scale(font);
            foreach (var g in glyphs)
            {
                bool space = g.Cluster < p.Length && p[g.Cluster] is ' ' or '\t' or ' ';
                placed.Add((new PlacedGlyph(font, g.Glyph, x + g.XOffset * s, baseline - g.YOffset * s, s) { Cluster = g.Cluster }, space, g.XAdvance * s));
                x += g.XAdvance * s;
            }
        }

        float width = x;
        var align = alignment switch
        {
            TextAlignment.Start => rtl ? TextAlignment.Right : TextAlignment.Left,
            TextAlignment.End => rtl ? TextAlignment.Left : TextAlignment.Right,
            TextAlignment.Justify when lastOfParagraph || !float.IsFinite(maxWidth) => rtl ? TextAlignment.Right : TextAlignment.Left,
            _ => alignment,
        };

        float shift = 0, extra = 0;
        if (float.IsFinite(maxWidth))
        {
            switch (align)
            {
                case TextAlignment.Right:
                    shift = maxWidth - width;
                    break;
                case TextAlignment.Center:
                    shift = (maxWidth - width) / 2;
                    break;
                case TextAlignment.Justify:
                    int spaces = placed.Count(g => g.Space);
                    extra = spaces > 0 && width < maxWidth ? (maxWidth - width) / spaces : 0;
                    break;
            }
        }

        var glyphsOut = new List<PlacedGlyph>(placed.Count);
        float added = 0;
        foreach (var (g, space, _) in placed)
        {
            glyphsOut.Add(g with { X = g.X + shift + added });
            if (space)
            {
                added += extra;
            }
        }

        return new TextLine
        {
            Text = p[start..inkEnd], Start = paragraphStart + start, Length = end - start, Width = width + added, Baseline = baseline, RightToLeft = rtl,
            Glyphs = glyphsOut, Left = shift,
        };
    }
}

/// <summary>Draws laid-out text as ink coverage (0 none, 1 full) with an outline rasterizer.</summary>
public static class TextRenderer
{
    /// <summary>
    /// Adds the glyphs of <paramref name="block"/>, its top-left corner at (<paramref name="x"/>, <paramref name="y"/>), to
    /// <paramref name="ink"/> (<paramref name="height"/> rows of <paramref name="width"/>).
    /// </summary>
    public static void Draw(TextBlock block, float x, float y, Span<float> ink, int width, int height, string rasterizer = OutlineRasterizers.Coverage)
    {
        ArgumentNullException.ThrowIfNull(block);
        var fill = OutlineRasterizers.Get(rasterizer);
        foreach (var line in block.Lines)
        {
            foreach (var g in line.Glyphs)
            {
                fill.Fill(g.Font.Outline(g.Glyph), g.Scale, x + g.X, y + g.Y, ink, width, height);
            }
        }

        TextDecorations.Draw(block, x, y, fill, ink, width, height);
    }
}
