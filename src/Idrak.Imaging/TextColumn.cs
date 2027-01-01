// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>A paragraph set in a column: its lines, which of the column's paragraphs it is, and where its block's top-left corner lies from the column's.</summary>
/// <param name="Block">The lines.</param>
/// <param name="Paragraph">The paragraph's place among those given.</param>
/// <param name="X">From the column's left edge, in pixels.</param>
/// <param name="Y">From the column's top, in pixels.</param>
public readonly record struct ColumnParagraph(TextBlock Block, int Paragraph, float X, float Y);

/// <summary>
/// Paragraphs of several kinds set under each other in a column (<see cref="PageParagraph"/>: each its font, size, alignment
/// and distance from the one before): the lines of all stand at the page's line distance, those of a larger size at one as
/// much larger. The column starts at the top of its first line's letters and ends at its last baseline, so a column as high as
/// a measured one, from the first line to the last, holds as many lines. It says how much of the text it holds, so that a text
/// can go on in the next one.
/// </summary>
public sealed class TextColumn
{
    // The top of a line's letters over its baseline, in sizes.
    private const float LetterTop = 0.7f;

    private TextColumn(IReadOnlyList<ColumnParagraph> blocks, int paragraphs, int characters, int lines, float height, (int, int)? broken) =>
        (Blocks, Paragraphs, Characters, Lines, Height, Broken) = (blocks, paragraphs, characters, lines, height, broken);

    /// <summary>The paragraphs set, down the column.</summary>
    public IReadOnlyList<ColumnParagraph> Blocks { get; }

    /// <summary>The paragraphs that stand in it whole.</summary>
    public int Paragraphs { get; }

    /// <summary>The characters of the next paragraph that still have room, up to the end of one of its lines and never to the middle of a word; 0 when none has. They are not among <see cref="Blocks"/>.</summary>
    public int Characters { get; }

    /// <summary>
    /// The first word wider than the column, which a line parts: its paragraph, and how many of that paragraph's characters
    /// stand before it. Null where every line ends between words.
    /// </summary>
    public (int Paragraph, int Characters)? Broken { get; }

    /// <summary>The lines set.</summary>
    public int Lines { get; }

    /// <summary>From the column's top to its last baseline, in pixels.</summary>
    public float Height { get; }

    /// <summary>The distance between the lines of <paramref name="body"/>, in pixels.</summary>
    public static float LineDistance(TextStyle body)
    {
        ArgumentNullException.ThrowIfNull(body);
        return body.Font.Metrics.LineHeight * body.Scale(body.Font) * body.LineSpacing;
    }

    /// <summary>Sets <paramref name="paragraphs"/> in a column <paramref name="width"/> pixels wide.</summary>
    /// <param name="paragraphs">The texts, each one paragraph.</param>
    /// <param name="styles">How each is set (as many as the paragraphs, or none: all as <paramref name="body"/>).</param>
    /// <param name="body">The page's text: what a paragraph's own style does not say.</param>
    /// <param name="width">The column's width in pixels.</param>
    /// <param name="alignment">How a paragraph lies that does not say.</param>
    /// <param name="rightToLeft">The paragraphs' direction; null: each its text's.</param>
    /// <param name="height">The lowest a baseline may stand (pixels from the top); unlimited unless given.</param>
    /// <param name="lines">The most lines it holds; unlimited unless given.</param>
    public static TextColumn Set(IReadOnlyList<string> paragraphs, IReadOnlyList<PageParagraph> styles, TextStyle body, float width, PageAlignment alignment = PageAlignment.Start, bool? rightToLeft = null,
        float height = float.PositiveInfinity, int lines = int.MaxValue)
    {
        ArgumentNullException.ThrowIfNull(paragraphs);
        ArgumentNullException.ThrowIfNull(styles);
        ArgumentNullException.ThrowIfNull(body);
        if (styles.Count > 0 && styles.Count != paragraphs.Count)
        {
            throw new ArgumentException($"{styles.Count} styles are given for {paragraphs.Count} paragraphs.", nameof(styles));
        }

        float distance = LineDistance(body), at = 0;
        var blocks = new List<ColumnParagraph>(paragraphs.Count);
        int whole = 0, characters = 0, count = 0;
        (int, int)? broken = null;
        for (int k = 0; k < paragraphs.Count; k++)
        {
            var own = styles.Count > 0 ? styles[k] : new PageParagraph();
            var style = StyleOf(own, body, distance);
            var block = TextLayout.Layout(paragraphs[k], style, width, (own.Alignment ?? alignment) switch
            {
                PageAlignment.Justify => TextAlignment.Justify, PageAlignment.Center => TextAlignment.Center, PageAlignment.End => TextAlignment.End, _ => TextAlignment.Start,
            }, rightToLeft);
            if (block.Lines.Count == 0)
            {
                whole++;
                continue;
            }

            // Its first baseline, and how many of its lines still stand in the column.
            float first = count == 0 ? LetterTop * style.Size : at + Math.Max(own.Before, 1e-3f) * distance, top = first - block.Lines[0].Baseline;
            int hold = 0;
            while (hold < block.Lines.Count && count + hold < lines && top + block.Lines[hold].Baseline <= height + 0.5f)
            {
                hold++;
            }

            for (int line = 1; line < block.Lines.Count && line <= hold && broken is null; line++)
            {
                if (!TextLayout.IsBetweenWords(paragraphs[k], block.Lines[line].Start))
                {
                    broken = (k, WordStart(paragraphs[k], block.Lines[line].Start));
                }
            }

            if (hold < block.Lines.Count)
            {
                characters = hold > 0 ? WordStart(paragraphs[k], block.Lines[hold].Start) : 0;
                break;
            }

            blocks.Add(new ColumnParagraph(block, k, 0, top));
            (at, count, whole) = (top + block.Lines[^1].Baseline, count + hold, whole + 1);
        }

        return new TextColumn(blocks, whole, characters, count, at, broken);
    }

    // Where the word that `at` stands in starts; `at` itself between words.
    private static int WordStart(string text, int at)
    {
        while (!TextLayout.IsBetweenWords(text, at))
        {
            at--;
        }

        return at;
    }

    // A paragraph's text style: its lines as far apart as it says, else as the page's, or as much further as its size is larger.
    private static TextStyle StyleOf(PageParagraph own, TextStyle body, float distance)
    {
        if (own.Font is null && own.Size is null && own.Spacing is null)
        {
            return own.Decoration == TextDecoration.None ? body : body with { Decoration = own.Decoration };
        }

        var font = own.Font ?? body.Font;
        float size = own.Size ?? body.Size;
        var style = body with { Font = font, Size = size, LineSpacing = 1, Decoration = own.Decoration, Features = ReferenceEquals(font, body.Font) ? body.Features : null };
        return style with { LineSpacing = distance * (own.Spacing ?? size / body.Size) / Math.Max(1e-3f, LineDistance(style)) };
    }
}
