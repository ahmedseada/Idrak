// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using Idrak.Imaging.Shaping;
using static Idrak.Imaging.PageDrawing;

namespace Idrak.Imaging;

/// <summary>
/// Where a page is drawn: an ink layer (text and rules) and a blue layer (signatures and stamps) of coverage, composed
/// on tinted paper into 8-bit planes. The layers are pooled and given back when the page is made.
/// </summary>
internal sealed class PageCanvas : IDisposable
{
    private float[]? _ink, _blue;
    private readonly List<((float R, float G, float B) Colour, float[] Layer)> _coloured = [];
    private readonly List<Action<PageGround>> _under = [], _over = [];

    public PageCanvas(int width, int height)
    {
        Width = width;
        Height = height;
        _ink = ArrayPool<float>.Shared.Rent(width * height);
        Ink.Clear();
    }

    public int Width { get; }

    public int Height { get; }

    public Span<float> Ink => _ink.AsSpan(0, Width * Height);

    public Span<float> Blue
    {
        get
        {
            if (_blue is null)
            {
                _blue = ArrayPool<float>.Shared.Rent(Width * Height);
                _blue.AsSpan(0, Width * Height).Clear();
            }

            return _blue.AsSpan(0, Width * Height);
        }
    }

    /// <summary>The colours that have a layer of their own.</summary>
    public IEnumerable<(float R, float G, float B)> Colours => _coloured.Select(c => c.Colour);

    /// <summary>The layer of what is drawn in a colour of its own (a heading), laid on after the ink.</summary>
    public Span<float> Coloured((float R, float G, float B) colour)
    {
        foreach (var (of, layer) in _coloured)
        {
            if (of == colour)
            {
                return layer.AsSpan(0, Width * Height);
            }
        }

        float[] made = ArrayPool<float>.Shared.Rent(Width * Height);
        made.AsSpan(0, Width * Height).Clear();
        _coloured.Add((colour, made));
        return made.AsSpan(0, Width * Height);
    }

    /// <summary>
    /// Has <paramref name="draw"/> draw on the page's ground, in its own colours, when the page is composed: before its ink and
    /// text (after what was asked before), or, with <paramref name="over"/>, after them.
    /// </summary>
    public void Ground(Action<PageGround> draw, bool over = false) => (over ? _over : _under).Add(draw);

    /// <summary>A filled rectangle of ink (a rule).</summary>
    public void Rectangle(Span<float> layer, float x, float y, float w, float h)
    {
        var rect = new GlyphOutline([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, 0, w, 0, w, h, 0, h]);
        OutlineRasterizers.Get().Fill(rect, 1f, x, y + h, layer, Width, Height);
    }

    /// <summary>
    /// An outline (pixels, y up as outlines are: points (x, -y)) laid on <paramref name="layer"/> at <paramref name="share"/>
    /// of full ink (a pen's pressure, a tint's tone): ink over ink, as the rasterizer composites.
    /// </summary>
    public void Fill(Span<float> layer, GlyphOutline outline, float share)
    {
        if (outline.IsEmpty || !(share > 0))
        {
            return;
        }

        var fill = OutlineRasterizers.Get();
        if (share >= 1f)
        {
            fill.Fill(outline, 1f, 0, 0, layer, Width, Height);
            return;
        }

        // Its coverage in a box of its own first (pooled), then laid on at the share, row by row.
        var (minX, minY, maxX, maxY) = outline.Bounds();
        int left = Math.Max(0, (int)MathF.Floor(minX) - 1), right = Math.Min(Width, (int)MathF.Ceiling(maxX) + 2);
        int top = Math.Max(0, (int)MathF.Floor(-maxY) - 1), bottom = Math.Min(Height, (int)MathF.Ceiling(-minY) + 2);
        if (right <= left || bottom <= top)
        {
            return;
        }

        int w = right - left, h = bottom - top;
        float[] own = ArrayPool<float>.Shared.Rent(w * h);
        try
        {
            var coverage = own.AsSpan(0, w * h);
            coverage.Clear();
            fill.Fill(outline, 1f, -left, -top, coverage, w, h);
            for (int row = 0; row < h; row++)
            {
                var source = coverage.Slice(row * w, w);
                var target = layer.Slice((top + row) * Width + left, w);
                for (int x = 0; x < w; x++)
                {
                    float c = source[x] * share, t = target[x];
                    target[x] = t + c - t * c;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(own);
        }
    }

    /// <summary>The page: paper of the given colour, the ink layer laid on at its darkness, the blue layer in its colour.</summary>
    public ImageData Compose((float R, float G, float B) paper, float darkness, (float R, float G, float B) blue, bool color)
    {
        if (_under.Count + _over.Count > 0)
        {
            return Laid(paper, darkness, blue, color);
        }

        int size = Width * Height;
        int channels = color ? 3 : 1;
        var planes = new byte[channels][];
        for (int c = 0; c < channels; c++)
        {
            planes[c] = new byte[size];
        }

        var ink = Ink;
        var blueLayer = _blue is null ? default : _blue.AsSpan(0, size);
        float[] paperOf = color ? [paper.R, paper.G, paper.B] : [(paper.R + paper.G + paper.B) / 3];
        float[] blueOf = color ? [blue.R, blue.G, blue.B] : [(blue.R + blue.G + blue.B) / 3];
        (float[] Tone, float[] Layer)[] tones = [.. _coloured.Select(l => (color ? [l.Colour.R, l.Colour.G, l.Colour.B] : new[] { PageDrawing.Luma(l.Colour) }, l.Layer))];
        for (int c = 0; c < channels; c++)
        {
            var plane = planes[c];
            float p = paperOf[c], inkTone = p * (1 - darkness), b = blueOf[c];
            for (int i = 0; i < size; i++)
            {
                float v = p + (inkTone - p) * ink[i];
                foreach (var (tone, layer) in tones)
                {
                    v += (tone[c] - v) * layer[i];
                }

                if (!blueLayer.IsEmpty)
                {
                    v += (b - v) * blueLayer[i];
                }

                plane[i] = (byte)Math.Clamp((int)MathF.Round(v * 255f), 0, 255);
            }
        }

        var levels = new float[256];
        for (int k = 0; k < 256; k++)
        {
            levels[k] = k / 255f;
        }

        return new ImageData(planes, Height, Width, levels);
    }

    // The page with a ground of its own colours: the paper, what is drawn on it, the ink, the colours and the second ink as
    // above, then what lies over them.
    private ImageData Laid((float R, float G, float B) paper, float darkness, (float R, float G, float B) blue, bool color)
    {
        static (float, float, float) Grey((float R, float G, float B) of) => ((of.R + of.G + of.B) / 3) is var mean ? (mean, mean, mean) : default;
        (paper, blue) = color ? (paper, blue) : (Grey(paper), Grey(blue));
        var ink = (paper.R * (1 - darkness), paper.G * (1 - darkness), paper.B * (1 - darkness));
        using var ground = new PageGround(Width, Height, paper, ink, blue, color);
        foreach (var draw in _under)
        {
            draw(ground);
        }

        ground.Lay(Ink, ink);
        foreach (var (colour, layer) in _coloured)
        {
            ground.Lay(layer.AsSpan(0, Width * Height), colour);
        }

        if (_blue is not null)
        {
            ground.Lay(Blue, blue);
        }

        foreach (var draw in _over)
        {
            draw(ground);
        }

        var planes = new byte[ground.Channels][];
        for (int c = 0; c < planes.Length; c++)
        {
            var values = ground.Plane(c);
            var plane = planes[c] = GC.AllocateUninitializedArray<byte>(values.Length);
            for (int i = 0; i < plane.Length; i++)
            {
                plane[i] = (byte)Math.Clamp((int)MathF.Round(values[i] * 255f), 0, 255);
            }
        }

        return new ImageData(planes, Height, Width, ImageLevels.DividedLevels);
    }

    public void Dispose()
    {
        if (_ink is not null)
        {
            ArrayPool<float>.Shared.Return(_ink);
            _ink = null;
        }

        if (_blue is not null)
        {
            ArrayPool<float>.Shared.Return(_blue);
            _blue = null;
        }

        foreach (var (_, layer) in _coloured)
        {
            ArrayPool<float>.Shared.Return(layer);
        }

        _coloured.Clear();
    }
}

/// <summary>What the built-in layouts share: the page's choices from its seed, text blocks, and the composition.</summary>
internal static class PageDrawing
{
    internal sealed class Choices(PageStyle style, int seed)
    {
        public readonly Random Random = new(seed);

        public float Between((float Min, float Max) range) => range.Min + (float)Random.NextDouble() * (range.Max - range.Min);

        public float Between(float min, float max) => min + (float)Random.NextDouble() * (max - min);

        public bool Chance(float p) => Random.NextDouble() < p;

        public IFontFace Font() => style.Fonts[Random.Next(style.Fonts.Count)];
    }

    internal static bool Direction(PageContent content) =>
        content.RightToLeft ?? Bidi.Resolve(content.ReadingOrder().Replace('\n', ' ')).RightToLeft;

    internal static TextStyle Style(PageStyle style, IFontFace font, float size, float spacing, string? language, PageLetters? letters = null, IReadOnlyList<string>? hand = null, int seed = 0) =>
        new(font, size) { Fallbacks = style.Fallbacks, FontCompleter = style.FontCompleter, FontCompletion = style.FontCompletion, Page = letters, LineSpacing = spacing, Language = language, Features = Asked(font, hand), Seed = Mix(seed, AlternateSeed) };

    // The hand's features a page asks for that the font's own GSUB lists, each turned on ("+PAIR"), the hand's alternates
    // picked per glyph ("ALTS=random"); null for none. Read from the font, not from the map that made it, so a mapped face
    // and the font converted from it (FontCache), or a made font and the file written from it, ask the same.
    internal static string[]? Asked(IFontFace font, IReadOnlyList<string>? hand)
    {
        if (hand is null || hand.Count == 0)
        {
            return null;
        }

        var substitutions = FontLayout.For(font).Substitutions;
        var on = hand.Where(substitutions.HasFeature).Select(tag => tag == FontMap.AlternatesFeature ? tag + "=random" : "+" + tag).ToArray();
        return on.Length == 0 ? null : on;
    }

    // The part numbers of a page's second-style and whole-word choices (Mix), as PairSeed is the pairs'; of its alternates'
    // chance and of the seed its glyphs' alternates are picked from.
    internal const int SecondStyleSeed = 7, WordSeed = 8, AlternatesSeed = 9, AlternateSeed = 10;

    // The hand's features of the page of `seed`: letter pairs, their second style and whole words, each at its own chance
    // (FontMapDrawing.Pairs, SecondStyle, Words) from its own part of the seed, the same for the same seed.
    internal static string[] Hand(int seed)
    {
        var drawing = FontMaps.Drawing;
        var on = new List<string>(3);
        if (Pairs(seed))
        {
            on.Add(FontMap.PairFeature);
        }

        if (drawing.SecondStyle > 0 && Mix(seed, SecondStyleSeed) / (double)int.MaxValue < drawing.SecondStyle)
        {
            on.Add(FontMap.SecondStyleFeature);
        }

        if (drawing.Words > 0 && Mix(seed, WordSeed) / (double)int.MaxValue < drawing.Words)
        {
            on.Add(FontMap.WordFeature);
        }

        if (drawing.Alternates >= 1 || drawing.Alternates > 0 && Mix(seed, AlternatesSeed) / (double)int.MaxValue < drawing.Alternates)
        {
            on.Add(FontMap.AlternatesFeature);
        }

        return [.. on];
    }

    // The part number of a page's letter-pair choice (Mix): hashed from the layout's seed, never drawn from its Random.
    internal const int PairSeed = 6;

    // Whether the page of `seed` joins letter pairs: at the font maps' chance (FontMapDrawing.Pairs), the same for the same seed.
    internal static bool Pairs(int seed)
    {
        double chance = FontMaps.Drawing.Pairs;
        return chance > 0 && Mix(seed, PairSeed) / (double)int.MaxValue < chance;
    }

    // A page whose text joins letter pairs, writes their second style or whole words says so in its description; one that
    // does none says nothing more.
    internal static string Paired(TextStyle style) => style.Features is null ? "" : string.Concat(style.Features.Select(f => f[1..] switch
    {
        FontMap.PairFeature => ", pairs",
        FontMap.SecondStyleFeature => ", second style",
        FontMap.WordFeature => ", words",
        _ when f.StartsWith(FontMap.AlternatesFeature, StringComparison.Ordinal) => ", alternates",
        _ => "",
    }));

    // The most pixels a page is high: what an image file of one holds.
    private const int Tallest = 65_535;

    // A page's height, where it is one that can be drawn.
    internal static int Height(double height) => height <= Tallest ? (int)Math.Ceiling(height)
        : throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"Its text needs a page {height:N0} pixels high, and one holds {Tallest:N0}: give it as plain text, which goes on to next pages, or in shorter records."));

    // A page's content parted where its page is full: the paragraphs before `full` and the first `characters` of that one; the page
    // before the last has no signature, and the pages after the first go on without its title.
    internal static (PageContent Page, PageContent? Left) Parted(PageContent content, int full, int characters)
    {
        var (held, left) = (content.Body.Take(full).ToList(), content.Body.Skip(full).ToList());
        if (characters > 0 && left.Count > 0)
        {
            held.Add(left[0][..characters].Trim());
            left[0] = left[0][characters..].Trim();
        }

        if (left.Count == 0 && content.Signature.Count > 0 && held.Count > 1)
        {
            (held, left) = (held[..^1], held[^1..]);                             // a signature does not stand on a page by itself
        }

        return left.Count == 0 ? (content, null) : (content with { Body = held, Signature = [] }, content with { Body = left, Page = content.Page + 1 });
    }

    // Kept free under a full page's text, in pixels: its height is a whole number of them, rounded up.
    internal const float Rounding = 0.5f;

    // How many lines of a block stand whole over `bottom`, its top at `top`.
    internal static int LinesOver(TextBlock block, float top, float bottom)
    {
        float under = -block.Style.Font.Metrics.Descender * block.Style.Scale(block.Style.Font);
        int count = 0;
        while (count < block.Lines.Count && top + block.Lines[count].Baseline + under <= bottom)
        {
            count++;
        }

        return count;
    }

    // What a paragraph of a letter's or a plain page's block is.
    internal static string KindOf(string block, string text) => block switch
    {
        "header" => PageParts.HeadLine, "title" or "subject" => PageParts.Heading, "signature" => PageParts.SignOff, "footer" => PageParts.FootLine, _ => PageParts.OfParagraph(text),
    };

    // A block of lines laid out in `width`, each line a paragraph.
    internal static TextBlock Block(IEnumerable<string> lines, TextStyle style, float width, TextAlignment alignment, bool rtl) =>
        TextLayout.Layout(string.Join("\n", lines), style, width, alignment, rtl);

    internal static string Describe(TextStyle style) =>
        string.Create(CultureInfo.InvariantCulture, $"{style.Font.Family} {style.Font.Style} {style.Size:F1}px");

    // The paper: a tint of its own on a colour page (drawn whatever is asked, so that a page's other choices stay), or the
    // colour its style asks (paper=RRGGBB).
    internal static (float R, float G, float B) Paper(Choices c, PageStyle style)
    {
        var tint = style.Color ? (1f, c.Between(0.97f, 1f), c.Between(0.92f, 1f)) : (1f, 1f, 1f);
        return style.Options.TryGetValue("paper", out var asked) && asked.Length > 0 ? PageOptions.Colour("Page setting paper", asked) : tint;
    }

    // How light a colour is, as a grey page shows it.
    internal static float Luma((float R, float G, float B) colour) => 0.299f * colour.R + 0.587f * colour.G + 0.114f * colour.B;

    internal static (float R, float G, float B) BlueInk(Choices c) => (c.Between(0.05f, 0.2f), c.Between(0.15f, 0.3f), c.Between(0.45f, 0.7f));

    // The mark a page's settings give it (PageMarks), drawn on the canvas' ground when the page is composed, and kept in its
    // record; its blocks are in `marks` then. What the description says of it; "" for none.
    internal static string Mark(PageCanvas canvas, PageRecord? record, PageStyle style, int seed, int width, int height, bool rtl, TextStyle body, out List<PageBlock> marks)
    {
        marks = [];
        if (PageMarks.Of(style, seed, width, height, rtl, body.Size) is not { Count: > 0 } drawn)
        {
            return "";
        }

        // Its words are its own: none of the page's, and no character of them counted as one the page's text made.
        var lettering = new ShapeLettering(body with { Page = null, Features = null }, null, rtl);
        float stroke = Math.Max(1, 0.05f * body.Size);
        var pen = Pens.Get(Pens.Ideal);
        record?.Shapes(drawn, stroke, lettering, blue: false, first: true);
        ShapeDrawing.Lay(canvas, false, drawn, pen, pen.Read(PageOptions.None), 0, stroke, marks, lettering);
        return $", {string.Join(" + ", drawn.Select(d => d.Step.ToString()))}";
    }

    // The part number of a page's glyph poses (Mix): their seed is hashed from the layout's, never drawn from its Random.
    internal const int GlyphSeed = 5;

    // The part numbers of a letter's emblem, stamp and signature choices (Mix): hashed from the layout's seed, never drawn
    // from its Random, so a page without them is drawn as it was.
    internal const int EmblemSeed = 11, StampSeed = 12, SignatureSeed = 13;

    // A posed page's description names its pose; a page as set says nothing more.
    internal static string Posed(GlyphPainter glyphs) => glyphs.IsIdentity ? "" : $", pose {glyphs.Name}";

    // A seed of its own for each part of a page's choices, from the page's seed and the part's number (SplitMix64; the
    // same in every process), so one part's draws never move another's.
    internal static int Mix(int seed, int part)
    {
        ulong z = ((ulong)(uint)seed << 32 | (uint)part) + 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return (int)((z ^ (z >> 31)) & int.MaxValue);
    }
}

/// <summary>
/// "letter": an official letter. A header of three places (the start side's organisation lines, an emblem or centre
/// lines, the end side's number, date and attachments), a rule, an optional centred title, the subject line, the body
/// (justified or at its start), a signature block at the end side with a pen-drawn signature over its name (blue ink or
/// black), an optional stamp over it, and a footer under a rule. Every size, margin and spacing is drawn from the
/// style's ranges. The emblem, the stamp and the signature are shape profiles (<see cref="ShapeProfiles"/>: one of the
/// page's <c>emblem-shapes</c>, <c>stamp-shapes</c> and <c>signature-shapes</c> options, the library's by default; the
/// user's own emblem where <c>emblem-pictures</c> gives one)
/// drawn through the shape pipeline by a pen (<c>emblem-pen</c>, <c>stamp-pen</c>, <c>signature-pen</c>); their texts
/// (the page's first header line, a stamp's generic word) are ornament, not the page's text. Their choices come from
/// seeds of their own, so a page without them is drawn as it was.
/// </summary>
internal sealed class LetterLayout : IPageLayout
{
    public string Name => "letter";

    public string Summary => "an official letter: three-place header with an optional emblem, rule, title, subject, body, signature block with a pen-drawn signature, optional stamp, footer";

    public RenderedPage Render(PageContent content, PageStyle style, int seed) => Lay(content, style, seed, 0, out _)!;

    public (PageContent Page, PageContent? Left) Split(PageContent content, PageStyle style, int seed, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        Lay(content, style, seed, height, out var full);
        return full is var (paragraphs, characters) ? Parted(content, paragraphs, characters) : (content, null);
    }

    // The page; or, where it may be no higher than `most` pixels, no page, and how much of the body it holds then: whole paragraphs
    // and characters of the next (null: all of it, with what stands under it).
    private static RenderedPage? Lay(PageContent content, PageStyle style, int seed, int most, out (int Paragraphs, int Characters)? full)
    {
        ArgumentNullException.ThrowIfNull(content);
        ArgumentNullException.ThrowIfNull(style);
        if (style.Fonts.Count == 0)
        {
            throw new ArgumentException("A page needs at least one font.", nameof(style));
        }

        full = null;
        var glyphs = GlyphPainter.Read(style.Options, Mix(seed, GlyphSeed));
        var ornaments = LetterOrnaments.Read(style.Options);
        var c = new Choices(style, seed);
        bool rtl = Direction(content);
        int width = style.Width;
        float margin = width * c.Between(style.Margin);
        float inner = width - 2 * margin;
        var bodyFont = c.Font();
        var headerFont = c.Chance(style.OtherHeaderFont) ? c.Font() : bodyFont;
        float bodySize = c.Between(style.BodySize), spacing = c.Between(style.LineSpacing);
        var pairs = Hand(seed);
        var letters = new PageLetters(content.ReadingOrder);
        var body = Style(style, bodyFont, bodySize, spacing, content.Language, letters, pairs, seed);
        var header = Style(style, headerFont, bodySize * c.Between(0.8f, 1.0f), c.Between(1.0f, 1.3f), content.Language, letters, pairs, seed);
        var title = Style(style, headerFont, bodySize * c.Between(1.1f, 1.4f), 1.1f, content.Language, letters, pairs, seed);
        var footer = Style(style, bodyFont, bodySize * c.Between(0.6f, 0.8f), 1.1f, content.Language, letters, pairs, seed);
        bool justify = c.Chance(style.Justify);

        // The parts, laid out first so the page's height follows from them.
        var placed = new List<(string Kind, string Text, TextBlock Block, float X, float Y, bool Blue)>();
        float y = margin * c.Between(0.5f, 0.9f);
        float side = inner * c.Between(0.32f, 0.4f), centre = inner - 2 * side;
        float startX = rtl ? width - margin - side : margin, endX = rtl ? margin : width - margin - side;
        float headerBottom = y;
        bool emblem = content.HeaderCenter.Count == 0 && c.Chance(style.Emblem);
        foreach (var (lines, x, w) in ((IReadOnlyList<string>, float, float)[])[(content.HeaderStart, startX, side), (content.HeaderCenter, margin + side, centre), (content.HeaderEnd, endX, side)])
        {
            if (lines.Count == 0)
            {
                continue;
            }

            var alignment = ReferenceEquals(lines, content.HeaderEnd) && c.Chance(0.5f) ? TextAlignment.Start : TextAlignment.Center;
            var block = Block(lines, header, w, alignment, rtl);
            placed.Add(("header", string.Join("\n", lines), block, x, y, false));
            headerBottom = Math.Max(headerBottom, y + block.Height);
        }

        float emblemRadius = Math.Min(centre * 0.3f, bodySize * 2.2f);
        if (emblem)
        {
            headerBottom = Math.Max(headerBottom, y + 2 * emblemRadius + 4);
        }

        y = headerBottom + bodySize * c.Between(0.4f, 1.0f);
        bool rule = c.Chance(style.Rule);
        float ruleY = y, ruleThickness = c.Between(1f, 3f);
        if (rule)
        {
            y += ruleThickness + bodySize * c.Between(0.5f, 1.0f);
        }

        void Add(string kind, IReadOnlyList<string> lines, TextStyle s, float x, float w, TextAlignment alignment, float gapAfter, bool blue = false)
        {
            if (lines.Count == 0)
            {
                return;
            }

            var block = Block(lines, s, w, alignment, rtl);
            placed.Add((kind, string.Join("\n", lines), block, x, y, blue));
            y += block.Height + gapAfter;
        }

        // (On the pages after the first they are not drawn, and the page's other choices stay the same.)
        if (content.Title is { } t)
        {
            float after = bodySize * c.Between(0.6f, 1.2f);
            Add("title", content.Page > 1 ? [] : [t], title, margin, inner, TextAlignment.Center, after);
        }

        if (content.Subject is { } subject)
        {
            float after = bodySize * c.Between(0.5f, 1.0f);
            Add("subject", content.Page > 1 ? [] : [subject], body, margin, inner, TextAlignment.Start, after);
        }

        float paragraphGap = bodySize * c.Between(0.1f, 0.7f);
        int bodyFrom = placed.Count;
        foreach (string paragraph in content.Body)
        {
            Add("body", [paragraph], body, margin, inner, justify ? TextAlignment.Justify : TextAlignment.Start, paragraphGap);
            if (most > 0 && y > most)
            {
                break;                                                           // the page is full: what comes after is another page's
            }
        }

        float beforeSignature = bodySize * c.Between(0.8f, 2.0f);
        y += beforeSignature;
        float signatureWidth = inner * c.Between(0.3f, 0.45f);
        float signatureX = rtl ? margin + inner * c.Between(0f, 0.1f) : width - margin - signatureWidth - inner * c.Between(0f, 0.1f);
        bool blueSignature = style.Color && c.Chance(style.BlueSignature);
        float signatureTop = y;

        // The pen-drawn signature over the name: its box and stroke from a seed of its own (every draw made, taken or not).
        int signing = Mix(seed, SignatureSeed);
        var signatureChoices = new Random(Mix(signing, 1));
        bool signed = content.Signature.Count > 0 && signatureChoices.NextDouble() < ornaments.Signature;
        float signedWidth = signatureWidth * (0.55f + 0.35f * (float)signatureChoices.NextDouble());
        float signedX = signatureX + (signatureWidth - signedWidth) * (0.25f + 0.5f * (float)signatureChoices.NextDouble());
        float signedHeight = bodySize * (1.5f + 1.1f * (float)signatureChoices.NextDouble());
        float signedStroke = Math.Max(1f, bodySize * (0.045f + 0.04f * (float)signatureChoices.NextDouble()));
        float signedGap = signedHeight * (0.85f + 0.15f * (float)signatureChoices.NextDouble());
        if (signed)
        {
            y += signedGap;
        }

        Add("signature", content.Signature, body, signatureX, signatureWidth, TextAlignment.Center, bodySize, blueSignature && !signed);
        bool stamp = c.Chance(style.Stamp) && content.Signature.Count > 0;
        float stampRadius = bodySize * c.Between(2.0f, 3.2f);

        float footerHeight = 0;
        TextBlock? footerBlock = null;
        if (content.Footer.Count > 0)
        {
            footerBlock = Block(content.Footer, footer, inner, TextAlignment.Center, rtl);
            footerHeight = footerBlock.Height + bodySize;
        }

        if (most > 0)
        {
            if (y + footerHeight + margin * 0.6f <= most)
            {
                return null;
            }

            // Down to its foot: whole paragraphs, then the lines of the next that still stand on the page; at least one line.
            var (held, lines) = (0, 0);
            var paragraphs = placed.Skip(bodyFrom).TakeWhile(b => b.Kind == "body").ToList();
            float foot = most - footerHeight - margin * 0.6f - paragraphGap - beforeSignature - Rounding;
            while (held < paragraphs.Count && (lines = LinesOver(paragraphs[held].Block, paragraphs[held].Y, foot)) == paragraphs[held].Block.Lines.Count)
            {
                held++;
            }

            lines = held == 0 ? Math.Max(1, lines) : lines;
            full = held == paragraphs.Count ? (held, 0) : lines >= paragraphs[held].Block.Lines.Count ? (held + 1, 0) : (held, lines == 0 ? 0 : paragraphs[held].Block.Lines[lines].Start);
            return null;
        }

        int height = Height(Math.Max(style.Height, y + footerHeight + margin * 0.6f));
        using var canvas = new PageCanvas(width, height);
        var record = style.Vectors ? new PageRecord() : null;
        var blocks = new List<PageBlock>();
        foreach (var (kind, text, block, x, top, blue) in placed)
        {
            blocks.Add(TextInk.Block(kind, text, TextInk.Parts(block, TextInk.Lines(block, x, top, glyphs), t => KindOf(kind, t)), new DocumentBox(x, top, block.Width, block.Height)));
            record?.Text(block, x, top, blue, glyphs, glyphs.Line);
            glyphs.Draw(block, x, top, blue ? canvas.Blue : canvas.Ink, width, height);
        }

        // The ornaments' texts: the page's first header line (or its title), in the header's font.
        string? name = content.HeaderStart.FirstOrDefault(l => l.Trim().Length > 0) ?? content.Title;
        TextStyle Lettering(float size) => new(headerFont, size) { Fallbacks = style.Fallbacks, FontCompleter = style.FontCompleter, FontCompletion = style.FontCompletion, Page = letters, Language = content.Language };
        string? emblemName = null;
        if (emblem)
        {
            int e = Mix(seed, EmblemSeed);
            var profile = ornaments.Emblems[new Random(Mix(e, 1)).Next(ornaments.Emblems.Count)];
            float cx = width / 2f, cy = margin * 0.7f + emblemRadius + 2;
            var box = new ShapeContext
            {
                X = cx - emblemRadius, Y = cy - emblemRadius, Width = 2 * emblemRadius, Height = 2 * emblemRadius, RightToLeft = rtl,
                TextSize = header.Size, LineHeight = header.Size * 1.2f, StrokeWidth = Math.Max(1f, emblemRadius * 0.05f), Settings = style.Options,
            };
            var (drawn, _) = ShapesLayout.Plan(profile.Sample(Mix(e, 2)), box, Mix(e, 3));
            var lettering = new ShapeLettering(Lettering(header.Size), name, rtl);
            record?.Shapes(drawn, box.StrokeWidth, lettering, blue: false);
            var ink = new InkHull();
            if (drawn.Exists(d => d.Plan.Pictures.Count > 0))
            {
                ShapeDrawing.Lay(canvas, blue: false, drawn, ornaments.EmblemPen, ornaments.EmblemPenSettings, Mix(e, 4), box.StrokeWidth, [], lettering);
                foreach (var picture in drawn.SelectMany(d => d.Plan.Pictures))
                {
                    if (lettering.Placed(picture) is { } shown)
                    {
                        ink.Add(shown, null);
                    }
                }
            }
            else
            {
                ink = ShapeDrawing.Print(canvas, blue: false, drawn, ornaments.EmblemPen, ornaments.EmblemPenSettings, Mix(e, 4), box.StrokeWidth, lettering);
            }

            blocks.Add(Ornament("emblem", box, ink, width, height));
            emblemName = Named(profile);
        }

        if (rule)
        {
            record?.Rule(margin, ruleY, inner, ruleThickness);
            canvas.Rectangle(canvas.Ink, margin, ruleY, inner, ruleThickness);
            blocks.Add(PageBlock.Of("rule", "", [new PagePart("rule", [new PartInk(new DocumentBox(margin, ruleY, inner, ruleThickness))])]));
        }

        string? signatureName = null;
        if (signed)
        {
            var profile = ornaments.Signatures[signatureChoices.Next(ornaments.Signatures.Count)];
            var box = new ShapeContext
            {
                X = signedX, Y = signatureTop, Width = signedWidth, Height = signedHeight, RightToLeft = rtl, TextSize = bodySize, LineHeight = bodySize * 1.2f, StrokeWidth = signedStroke,
            };
            var (drawn, _) = ShapesLayout.Plan(profile.Sample(Mix(signing, 2)), box, Mix(signing, 3));
            var lettering = new ShapeLettering(Lettering(bodySize), name, rtl);
            record?.Shapes(drawn, signedStroke, lettering, blueSignature);
            var ink = ShapeDrawing.Print(canvas, blueSignature, drawn, ornaments.SignaturePen, ornaments.SignaturePenSettings, Mix(signing, 4), signedStroke, lettering);
            blocks.Add(Ornament("scribble", box, ink, width, height));
            signatureName = $"{Named(profile)} with {ornaments.SignaturePen.Name}";
        }

        string? stampName = null;
        if (stamp)
        {
            float cx = signatureX + signatureWidth * c.Between(0.2f, 0.8f), cy = signatureTop + c.Between(-0.5f, 1.0f) * stampRadius;
            int st = Mix(seed, StampSeed);
            var stampChoices = new Random(Mix(st, 1));
            var profile = ornaments.Stamps[stampChoices.Next(ornaments.Stamps.Count)];
            float turn = Between(stampChoices, ornaments.StampTurn) * MathF.PI / 180, uneven = Between(stampChoices, ornaments.StampInk);
            bool black = stampChoices.NextDouble() < ornaments.StampBlack;
            float stroke = Math.Max(1.5f, stampRadius * 0.045f);
            var box = new ShapeContext
            {
                X = cx - stampRadius, Y = cy - stampRadius, Width = 2 * stampRadius, Height = 2 * stampRadius, RightToLeft = rtl, TextSize = bodySize, LineHeight = bodySize * 1.2f,
                StrokeWidth = stroke,
            };
            var (drawn, _) = ShapesLayout.Plan(profile.Sample(Mix(st, 2)), box, Mix(st, 3));

            // Drawn turned in a canvas of its own (its square turned, its widest stroke and the pen's reach inside it), then
            // laid on the page with a stamp's uneven ink.
            float reach = stampRadius * 1.415f + 3 * stroke + ornaments.StampPen.Stray(ornaments.StampPenSettings, 3 * stroke) + 2;
            int left = (int)MathF.Floor(cx - reach), top = (int)MathF.Floor(cy - reach), extent = (int)MathF.Ceiling(2 * reach) + 1;
            var lettering = new ShapeLettering(Lettering(bodySize), name, rtl);
            record?.Shapes(ShapeDrawing.Turned(drawn, cx, cy, turn, 0, 0), stroke, lettering, blue: style.Color && !black);
            using (var own = new PageCanvas(extent, extent))
            {
                var ink = ShapeDrawing.Print(own, blue: false, ShapeDrawing.Turned(drawn, cx, cy, turn, -left, -top), ornaments.StampPen, ornaments.StampPenSettings, Mix(st, 4), stroke, lettering);
                var patches = new UnevenInk(Mix(st, 5), uneven, extent, extent, stampRadius * 0.35f, Math.Max(1.5f, stampRadius * 0.06f));
                ShapeDrawing.LayUneven(style.Color && !black ? canvas.Blue : canvas.Ink, width, height, own.Ink, left, top, extent, extent, patches);
                foreach (var colour in own.Colours)
                {
                    ShapeDrawing.LayUneven(canvas.Coloured(colour), width, height, own.Coloured(colour), left, top, extent, extent, patches);
                }

                var pressed = new InkHull();
                pressed.Add(ink, left, top);
                blocks.Add(Ornament("stamp", box, pressed, width, height));
            }

            stampName = Named(profile) + (style.Color && black ? " black" : "");
        }

        if (footerBlock is not null)
        {
            float footerTop = height - margin * 0.6f - footerBlock.Height;
            record?.Rule(margin, footerTop - bodySize * 0.5f, inner, 1.5f);
            canvas.Rectangle(canvas.Ink, margin, footerTop - bodySize * 0.5f, inner, 1.5f);
            blocks.Add(PageBlock.Of("rule", "", [new PagePart("rule", [new PartInk(new DocumentBox(margin, footerTop - bodySize * 0.5f, inner, 1.5f))])]));
            blocks.Add(TextInk.Block("footer", string.Join("\n", content.Footer), TextInk.Parts(footerBlock, TextInk.Lines(footerBlock, margin, footerTop, glyphs), t => KindOf("footer", t)), new DocumentBox(margin, footerTop, inner, footerBlock.Height)));
            record?.Text(footerBlock, margin, footerTop, false, glyphs, glyphs.Line);
            glyphs.Draw(footerBlock, margin, footerTop, canvas.Ink, width, height);
        }

        string marked = Mark(canvas, record, style, seed, width, height, rtl, body, out var marks);

        // The page's colours drawn in the order Compose takes them (its arguments, left to right).
        var paper = Paper(c, style);
        float darkness = c.Between(style.Ink);
        var blueInk = BlueInk(c);
        var image = canvas.Compose(paper, darkness, blueInk, style.Color);
        blocks.InsertRange(0, marks);
        string description = string.Create(CultureInfo.InvariantCulture,
            $"letter: body {Describe(body)}, header {Describe(header)}, spacing {spacing:F2}, margin {margin:F0}px, {(justify ? "justified" : "start")}{(emblem ? $", emblem {emblemName}" : "")}{(rule ? ", rule" : "")}{(stamp ? $", stamp {stampName}" : "")}{(blueSignature ? ", blue signature" : "")}{(signed ? $", signed {signatureName}" : "")}{marked}{Paired(body)}{Posed(glyphs)}");
        return new RenderedPage(image, content.ReadingOrder(), blocks, description)
        {
            Vectors = record?.Finish(width, height, paper, darkness, blueInk, style.Color), Made = letters.Made, Unmatched = letters.Unmatched, Refused = letters.Refused,
        };
    }

    // A profile's name in a description ("written" for one written as text).
    private static string Named(IShapeProfile profile) => profile.Name == "custom" ? "written" : profile.Name;

    private static float Between(Random random, (float Min, float Max) range) => range.Min + (float)random.NextDouble() * (range.Max - range.Min);

    // An ornament's block: what it drew, inside the page, and the place it had for it; that place when it drew nothing.
    private static PageBlock Ornament(string kind, ShapeContext box, InkHull drew, int width, int height)
    {
        float x0 = Math.Max(0, box.X), y0 = Math.Max(0, box.Y), x1 = Math.Min(width, box.Right), y1 = Math.Min(height, box.Bottom);
        var place = new DocumentBox(x0, y0, Math.Max(0, x1 - x0), Math.Max(0, y1 - y0));
        var block = drew.Ink(width, height) is { } ink ? PageBlock.Of(kind, "", [new PagePart(kind == "scribble" ? "signature" : kind, [ink])]) : new PageBlock(kind, "", place.X, place.Y, place.Width, place.Height);
        return block with { Place = place };
    }
}

/// <summary>
/// A letter's ornament settings, read once per page from its options (<see cref="PageStyle.Options"/>): the emblems,
/// stamps and signatures it draws one of (<c>emblem-shapes</c>, <c>stamp-shapes</c>, <c>signature-shapes</c>: shape
/// profiles between '|'), their pens (<c>emblem-pen</c> and <c>stamp-pen</c>, ideal; <c>signature-pen</c>, ballpoint;
/// each with the pens' own keys), how far a stamp is turned (<c>stamp-turn</c>, degrees, -12..12), how uneven its ink is
/// (<c>stamp-ink</c>, 0 to 1, 0.2..0.65), the chance a colour page's stamp is black (<c>stamp-black</c>, 0.2), and the
/// chance a signature block has a signature drawn over its name (<c>signature</c>, 1).
/// </summary>
internal sealed class LetterOrnaments
{
    public required IReadOnlyList<IShapeProfile> Emblems { get; init; }

    public required IReadOnlyList<IShapeProfile> Stamps { get; init; }

    public required IReadOnlyList<IShapeProfile> Signatures { get; init; }

    public required IPen EmblemPen { get; init; }

    public required PenSettings EmblemPenSettings { get; init; }

    public required IPen StampPen { get; init; }

    public required PenSettings StampPenSettings { get; init; }

    public required IPen SignaturePen { get; init; }

    public required PenSettings SignaturePenSettings { get; init; }

    public required (float Min, float Max) StampTurn { get; init; }

    public required (float Min, float Max) StampInk { get; init; }

    public required float StampBlack { get; init; }

    public required float Signature { get; init; }

    /// <summary>The settings <paramref name="options"/> give, the defaults for those not given.</summary>
    /// <exception cref="ArgumentException">A bad value; the message names the setting.</exception>
    /// <exception cref="NotSupportedException">A shape profile or a pen that is not registered.</exception>
    public static LetterOrnaments Read(IReadOnlyDictionary<string, string> options)
    {
        string? Given(string key) => options.TryGetValue(key, out var value) && value.Length > 0 ? value : null;
        (IPen, PenSettings) Pen(string key, string otherwise)
        {
            var pen = Pens.Get(Given(key) ?? otherwise);
            return (pen, pen.Read(PageOptions.Only(options, pen.Keys)));
        }

        var (emblemPen, emblemSettings) = Pen("emblem-pen", Pens.Ideal);
        var (stampPen, stampSettings) = Pen("stamp-pen", Pens.Ideal);
        var (signaturePen, signatureSettings) = Pen("signature-pen", "ballpoint");
        return new LetterOrnaments
        {
            Emblems = ShapeProfiles.Choices(Given("emblem-shapes") ?? (Given("emblem-pictures") is null ? Ornaments.Emblems : "picture=emblem")),
            Stamps = ShapeProfiles.Choices(Given("stamp-shapes") ?? Ornaments.Stamps),
            Signatures = ShapeProfiles.Choices(Given("signature-shapes") ?? Ornaments.Signature),
            EmblemPen = emblemPen, EmblemPenSettings = emblemSettings, StampPen = stampPen, StampPenSettings = stampSettings, SignaturePen = signaturePen,
            SignaturePenSettings = signatureSettings,
            StampTurn = Given("stamp-turn") is { } turn ? PageOptions.Range("Page setting stamp-turn", turn, -180, 180) : (-12, 12),
            StampInk = Given("stamp-ink") is { } ink ? PageOptions.Range("Page setting stamp-ink", ink, 0, 1) : (0.2f, 0.65f),
            StampBlack = Given("stamp-black") is { } black ? PageOptions.Chance("Page setting stamp-black", black) : 0.2f,
            Signature = Given("signature") is { } signature ? PageOptions.Chance("Page setting signature", signature) : 1,
        };
    }
}

/// <summary>"plain": header lines at the start, a centred title, the subject, the body, centred footer lines; no rule or ornament.</summary>
internal sealed class PlainLayout : IPageLayout
{
    public string Name => "plain";

    public string Summary => "a plain page: header lines, title, subject, body, footer; no rule or ornament";

    public RenderedPage Render(PageContent content, PageStyle style, int seed) => Lay(content, style, seed, 0, out _)!;

    public (PageContent Page, PageContent? Left) Split(PageContent content, PageStyle style, int seed, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        Lay(content, style, seed, height, out var full);
        return full is var (paragraphs, characters) ? Parted(content, paragraphs, characters) : (content, null);
    }

    // The page, or what a page no higher than `most` holds of the body (see LetterLayout.Lay): of a body longer than a page only as
    // much is set as fills one, twice as much again while it does not.
    private static RenderedPage? Lay(PageContent content, PageStyle style, int seed, int most, out (int Paragraphs, int Characters)? full)
    {
        const double Letter = 0.5, Line = 1.4;                                   // about how wide a letter is and how high a line, shares of its size
        for (double more = 0.75; most > 0; more *= 2)
        {
            double holds = more * most / (Line * style.BodySize.Min) * (style.Width / (Letter * style.BodySize.Min)), taken = 0;
            int count = 0;
            for (; count < content.Body.Count && taken <= holds; count++)
            {
                taken += content.Body[count].Length;
            }

            if (count == content.Body.Count)
            {
                break;
            }

            _ = Lay(content with { Body = [.. content.Body.Take(count)] }, style, seed, most, true, out full);
            if (full is { } filled && filled.Paragraphs < count)
            {
                return null;
            }
        }

        return Lay(content, style, seed, most, false, out full);
    }

    // `some`: the body given is a part of one.
    private static RenderedPage? Lay(PageContent content, PageStyle style, int seed, int most, bool some, out (int Paragraphs, int Characters)? full)
    {
        ArgumentNullException.ThrowIfNull(content);
        ArgumentNullException.ThrowIfNull(style);
        if (style.Fonts.Count == 0)
        {
            throw new ArgumentException("A page needs at least one font.", nameof(style));
        }

        full = null;
        var glyphs = GlyphPainter.Read(style.Options, Mix(seed, GlyphSeed));
        var c = new Choices(style, seed);
        bool rtl = Direction(content);
        int width = style.Width;
        float margin = width * c.Between(style.Margin), inner = width - 2 * margin;
        var font = c.Font();
        float size = c.Between(style.BodySize), spacing = c.Between(style.LineSpacing);
        var letters = new PageLetters(content.ReadingOrder);
        var body = Style(style, font, size, spacing, content.Language, letters, Hand(seed), seed);
        bool justify = c.Chance(style.Justify);

        var parts = new List<(string Kind, IReadOnlyList<string> Lines, TextStyle Style, TextAlignment Alignment)>
        {
            ("header", [.. content.HeaderStart, .. content.HeaderCenter, .. content.HeaderEnd], body with { Size = size * 0.9f }, TextAlignment.Start),
            ("title", content.Title is { } titleText ? [titleText] : [], body with { Size = size * 1.25f }, TextAlignment.Center),
            ("subject", content.Subject is { } subjectText ? [subjectText] : [], body, TextAlignment.Start),
            ("body", content.Body, body, justify ? TextAlignment.Justify : TextAlignment.Start),
            ("signature", content.Signature, body, TextAlignment.End),
            ("footer", content.Footer, body with { Size = size * 0.75f }, TextAlignment.Center),
        };

        var placed = new List<(string Kind, string Text, TextBlock Block, float Y, float After)>();
        float y = margin * c.Between(0.5f, 1.0f);
        foreach (var (kind, lines, s, alignment) in parts)
        {
            if (lines.Count == 0)
            {
                continue;
            }

            float after = size * c.Between(0.4f, 1.0f);
            if (kind is "title" or "subject" && content.Page > 1)
            {
                continue;                                                        // the first page's alone: drawn there, and the other choices stay the same
            }

            var block = Block(lines, s, inner, alignment, rtl);
            placed.Add((kind, string.Join("\n", lines), block, y, after));
            y += block.Height + after;
        }

        if (most > 0)
        {
            int at = placed.FindIndex(p => p.Kind == "body");
            if (at < 0 || (y + margin * 0.6f <= most && !some))
            {
                return null;
            }

            // The lines of the body over the footer, which stands under them; at least one.
            var (_, all, text, top, afterBody) = placed[at];
            // (What comes after the footer is drawn anew on a page without a signature: at most the text's size.)
            float under = afterBody + placed.Skip(at + 1).Where(p => p.Kind == "footer").Sum(p => p.Block.Height + size);
            int lines = Math.Max(1, LinesOver(text, top, most - margin * 0.6f - under - Rounding));
            if (lines >= text.Lines.Count)
            {
                full = (content.Body.Count, 0);
                return null;
            }

            // Its next line's paragraph, and where in that it starts.
            int start = text.Lines[lines].Start, paragraph = all.AsSpan(0, start).Count('\n');
            full = (paragraph, start - (all.AsSpan(0, start).LastIndexOf('\n') + 1));
            return null;
        }

        int height = Height(Math.Max(style.Height, y + margin * 0.6f));
        using var canvas = new PageCanvas(width, height);
        var record = style.Vectors ? new PageRecord() : null;
        var blocks = new List<PageBlock>();
        foreach (var (kind, text, block, top, _) in placed)
        {
            blocks.Add(TextInk.Block(kind, text, TextInk.Parts(block, TextInk.Lines(block, margin, top, glyphs), t => KindOf(kind, t)), new DocumentBox(margin, top, inner, block.Height)));
            record?.Text(block, margin, top, false, glyphs, glyphs.Line);
            glyphs.Draw(block, margin, top, canvas.Ink, width, height);
        }

        string marked = Mark(canvas, record, style, seed, width, height, rtl, body, out var marks);

        // The page's colours drawn in the order Compose takes them (its arguments, left to right).
        var paper = Paper(c, style);
        float darkness = c.Between(style.Ink);
        var blueInk = BlueInk(c);
        var image = canvas.Compose(paper, darkness, blueInk, style.Color);
        blocks.InsertRange(0, marks);
        return new RenderedPage(image, content.ReadingOrder(), blocks,
            string.Create(CultureInfo.InvariantCulture, $"plain: {Describe(body)}, spacing {spacing:F2}, margin {margin:F0}px, {(justify ? "justified" : "start")}{marked}{Paired(body)}{Posed(glyphs)}"))
        {
            Vectors = record?.Finish(width, height, paper, darkness, blueInk, style.Color), Made = letters.Made, Unmatched = letters.Unmatched, Refused = letters.Refused,
        };
    }
}
