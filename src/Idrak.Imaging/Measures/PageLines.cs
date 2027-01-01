// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The lines of text of a measured page, found once for every measure that asks (<see cref="Of"/>): from the runs a document
/// says it draws, where it draws them (points), or from the page's ink, where the page is an image (pixels). Lines that
/// follow each other across the page at one height are one; the columns they stand in, the distance from line to line and
/// the gaps between paragraphs follow from their places.
/// </summary>
internal sealed class PageLines
{
    /// <summary>One line, or its part in one column.</summary>
    /// <param name="Left">Its left end.</param>
    /// <param name="Right">Its right end.</param>
    /// <param name="Top">The top of its letters.</param>
    /// <param name="Base">What it stands on: the baseline a document gives, or the bottom most of its letters stand at.</param>
    /// <param name="Size">The size of its text: the font's size, or its letters' height.</param>
    /// <param name="Column">The part of the page it stands in (<see cref="Parts"/>): lines of one follow each other down the page.</param>
    internal readonly record struct Line(float Left, float Right, float Top, float Base, float Size, int Column)
    {
        /// <summary>The run of a document most of the line is (<see cref="Runs"/>), or -1.</summary>
        public int Run { get; init; } = -1;

        public float Width => Right - Left;
    }

    // Pieces of one line follow each other within this many letters (sizes of a document's font, heights of an image's
    // letters), and stand within this share of a letter of one another's base. Pieces further apart are joined after the page
    // is cut into its parts: a table's cells stand no further apart than the words of a justified line may.
    private const float WordsApart = 0.6f, LettersApart = 1.8f, SameBase = 0.35f;

    // The letters of an image's writing, told from its other marks, follow each other within this many of their heights.
    private const float WritingApart = 2.6f;

    /// <summary>The height in pixels under which an image's letters cannot be told from specks.</summary>
    public const int LeastLetter = 4;

    // A page's ink says the page is turned only where a line is at least this many letters long, up to this slope.
    private const float LongLine = 8;
    private const double MostSlope = 0.27;

    // Rows of lines on each side of a gap between columns, at least, and how wide it is (in sizes of a document's font, in
    // heights of an image's letters: about half of those). A side whose middle line is narrower than so many sizes is a list's
    // numbers, and no column, where the gap is no wider than so many: a bullet or one number may hang further out.
    private const int ColumnRows = 3;
    private const float LeastGap = 0.9f, Numbers = 2.5f, NumbersGap = 2.2f, Bullet = 1.2f, BulletGap = 3.5f;

    /// <summary>About how high most of the letters stand: an image's as found, a document's from the size of its font.</summary>
    public float LetterHeight => Exact ? 0.45f * Size : Size;

    // The size of the text's font, or about it.
    private float Letter => Size * (Exact ? 1f : 2.1f);

    // A line that ends this share of its column's width before the edge ends a paragraph. A paragraph starts at the edge this
    // share of its lines keep; it is justified where this share keep the other one too (ragged lines end at one place by
    // chance, a third of them at most; and a paragraph's last line may end close enough to the edge to be taken for a full one).
    private const float ShortLine = 0.2f, OnEdge = 0.75f, OnFarEdge = 0.6f;

    // A paragraph's first line is set in, or hangs out, by this many letters at most.
    private const float FirstLine = 3f;

    // A line at the head or the foot stands apart from the page's text by this many line distances, and inside this share of
    // the page.
    private const float ApartGap = 2f, ApartShare = 0.13f;

    // Distances from line to line within this share of each other are one distance; from this many of it on a gap parts
    // paragraphs, and from the second on it parts more than paragraphs.
    private const float SamePitch = 0.07f, ParagraphGap = 1.2f, SectionGap = 3.5f;

    private PageLines(float width, float height, bool exact) => (Width, Height, Exact) = (width, height, exact);

    /// <summary>The page's width, in the lines' unit.</summary>
    public float Width { get; }

    /// <summary>Its height, in the lines' unit.</summary>
    public float Height { get; }

    /// <summary>Whether the lines are the document's own (points); else they were found in the page's ink (pixels).</summary>
    public bool Exact { get; }

    /// <summary>Whether the page is drawn and its writing with it, as shapes: the document gives next to no text of what is read on it, so its lines are its ink's.</summary>
    public bool Outlined { get; private init; }

    /// <summary>The lines, by column, from the top (their places after the page's turn is taken out).</summary>
    public IReadOnlyList<Line> Lines { get; private set; } = [];

    /// <summary>The page's parts, each a column of lines or lines that stand beside none, with the edges most of its lines keep.</summary>
    public IReadOnlyList<(float Left, float Right)> Parts { get; private set; } = [];

    /// <summary>
    /// Where each part stands among the others, by the cuts that made it, the first cut first: 'a' above, 'l' left, 'r' right,
    /// 'u' under; "" for a page of one part. Sorted by it the parts come from the top down, those side by side from the left; with
    /// 'l' and 'r' changed over, from the right.
    /// </summary>
    public IReadOnlyList<string> Cuts { get; private set; } = [];

    /// <summary>A document's runs the lines are made of; none for an image's.</summary>
    public IReadOnlyList<DocumentTextRun> Runs { get; private init; } = [];

    /// <summary>The most columns of lines that stand beside each other in any part of the page.</summary>
    public int Columns { get; private set; } = 1;

    /// <summary>The share of the text (by its lines' widths) that stands in columns beside each other.</summary>
    public double InColumns { get; private set; }

    /// <summary>The paragraphs, in the lines' order: the first line of each and how many it has.</summary>
    public IReadOnlyList<(int First, int Count)> Paragraphs { get; private set; } = [];

    /// <summary>The left and right edges of the text, those of the lines that stand out alone aside.</summary>
    public (float Left, float Right) Edges { get; private set; }

    /// <summary>The space between a line that stands apart at the head of the page and the text under it, or 0 where none does; the same at the foot.</summary>
    public (float Head, float Foot) Apart { get; private set; }

    /// <summary>The size most of the text is set at: a document's font size, or the letters' height of the most lines.</summary>
    public float Size { get; private set; }

    /// <summary>The distance from line to line most lines have, or 0 when too few follow each other.</summary>
    public float Pitch { get; private set; }

    /// <summary>The distance between paragraphs over the pitch, the middle one, or 0 when no two paragraphs are apart.</summary>
    public float Paragraph { get; private set; }

    /// <summary>How the lines climb to the right, as a slope (0 for a document's lines; ink's as found).</summary>
    public double Slope { get; private set; }

    /// <summary>The lines of <paramref name="page"/>, found on the first call and the same after it; none for a page with no text.</summary>
    public static PageLines Of(MeasuredPage page) => page.Shared(p => p.Source == MeasuredPageSource.Blank || (p.Source == MeasuredPageSource.Drawn && !IsOutlined(p)) ? FromRuns(p) : FromInk(p));

    // A page with fewer letters of text than this and something else drawn on it is looked at: its writing is drawn as shapes
    // or as pictures where it shows this many times as many letters as the document gives, and at least so many.
    private const int FewLetters = 300, MoreSeen = 2, LeastSeen = 40;

    private static bool IsOutlined(MeasuredPage page)
    {
        var content = page.Content!;
        if (content.Paths.Count + content.Images.Count + content.Shadings.Count == 0)
        {
            return false;
        }

        int letters = 0;
        foreach (var run in DocumentPagePixels.Shown(page))
        {
            foreach (char c in run.Text)
            {
                letters += char.IsWhiteSpace(c) ? 0 : 1;
            }

            if (letters >= FewLetters)
            {
                return false;
            }
        }

        return page.HasPixels && LettersIn(page).Count >= Math.Max(LeastSeen, MoreSeen * letters);
    }

    // A piece of a line before lines are made: a run, or a letter.
    private readonly record struct Piece(float Left, float Right, float Top, float Base, float Size, int Run = -1);

    private static PageLines FromRuns(MeasuredPage page)
    {
        var content = page.Content!;
        var runs = new List<DocumentTextRun>(content.Runs.Count);
        var lines = new PageLines(content.Width, content.Height, exact: true) { Runs = runs };
        var pieces = new List<Piece>(content.Runs.Count);
        foreach (var run in DocumentPagePixels.Shown(page))
        {
            // Upright lines alone: a turned one is no line of the page's text.
            float size = run.FontSize;
            if (run.GlyphMatrix is { } map)
            {
                if (!(map.A > 0) || Math.Abs(map.B) > 0.1f * map.A)
                {
                    continue;
                }

                size = Math.Abs(map.A * map.D - map.B * map.C) / MathF.Sqrt(map.A * map.A + map.B * map.B);
            }

            float at = run.Baseline ?? run.Box.Bottom;
            if (size > 0 && run.Box.Width > 0)
            {
                pieces.Add(new Piece(run.Box.X, run.Box.Right, at - 0.7f * size, at, size, runs.Count));
                runs.Add(run);
            }
        }

        lines.Make(Chained(pieces, WordsApart, turned: false));
        return lines;
    }

    private static PageLines FromInk(MeasuredPage page)
    {
        var ink = PageInk.Reading(page).Ink;
        var lines = new PageLines(ink.Width, ink.Height, exact: false) { Outlined = page.Source == MeasuredPageSource.Drawn };
        ReadOnlySpan<InkParts.Part> parts = ink.Parts.Parts;
        var owner = ink.Parts.Owner;
        int letter = ink.Parts.LetterHeight;
        var pieces = new List<Piece>(parts.Length);
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            if (owner[i] < 0 && ink.Parts.IsText(i) && 2 * p.Height >= letter)
            {
                pieces.Add(new Piece(p.Left, p.End, p.Top, p.Bottom, p.Height));
            }
        }

        if (letter < LeastLetter || pieces.Count == 0)
        {
            return lines;
        }

        var chains = Chained(pieces, LettersApart, turned: true);
        lines.Slope = SlopeOf(chains, letter);
        lines.Make([.. chains.Select(c => Straightened(c, lines))]);
        return lines;
    }

    /// <summary>
    /// The letters of an image that stand in lines of writing: a few of about one height, one after another, with paper between
    /// one line and the next. A photograph's or an ornament's dark spots seldom do.
    /// </summary>
    public static IReadOnlyList<InkParts.Part> LettersIn(MeasuredPage page)
    {
        var ink = PageInk.Of(page);
        ReadOnlySpan<InkParts.Part> parts = ink.Parts.Parts;
        var owner = ink.Parts.Owner;
        var pieces = new List<Piece>(parts.Length);
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            if (owner[i] < 0 && ink.Parts.IsText(i) && p.Height >= LeastLetter && p.Width <= 20 * p.Height)
            {
                pieces.Add(new Piece(p.Left, p.End, p.Top, p.Bottom, p.Height));
            }
        }

        var letters = new List<InkParts.Part>();
        var places = new List<(float Left, float Right, float Top, float Bottom)>();
        foreach (var line in Chained(pieces, WritingApart, turned: true))
        {
            float middle = line.Select(p => p.Size).Order().ElementAt(line.Count / 2);
            var alike = line.Where(p => p.Size >= 0.5f * middle && p.Size <= 2 * middle).ToList();
            if (alike.Count >= InALine && alike.Count >= 0.7 * line.Count && line[^1].Right - line[0].Left >= InALine * middle)
            {
                letters.AddRange(alike.Select(p => new InkParts.Part((int)p.Left, (int)p.Top, (int)p.Right, (int)p.Base, 0)));
                places.Add((alike.Min(p => p.Left), alike.Max(p => p.Right), (float)Middle([.. alike.Select(p => ((double)p.Top, 1.0))]), (float)Middle([.. alike.Select(p => ((double)p.Base, 1.0))])));
            }
        }

        // Writing has paper between its lines; lines that lie into each other are a texture's.
        places.Sort((a, b) => a.Top.CompareTo(b.Top));
        int into = 0;
        for (int k = 0; k < places.Count; k++)
        {
            for (int n = k + 1; n < places.Count && places[n].Top < places[k].Bottom; n++)
            {
                var (a, b) = (places[k], places[n]);
                float shared = Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left), high = Math.Min(a.Bottom, b.Bottom) - b.Top;
                if (shared >= 0.5f * Math.Min(a.Right - a.Left, b.Right - b.Left) && high >= 0.3f * Math.Min(a.Bottom - a.Top, b.Bottom - b.Top))
                {
                    into++;
                    break;
                }
            }
        }

        return into > MostInto * places.Count ? [] : letters;
    }

    // The share of an image's lines that may lie into another before they are no lines of writing.
    private const double MostInto = 0.25;

    // The letters that follow each other in a line of writing, at least.
    private const int InALine = 5;

    // The pieces that follow each other from left to right at one height. Of lines still near enough, a piece goes on with
    // the one whose base (a document's) or rows (ink's: a turned line's climb with its letters) it shares most.
    private static List<List<Piece>> Chained(List<Piece> pieces, float apart, bool turned)
    {
        pieces.Sort((a, b) => a.Left != b.Left ? a.Left.CompareTo(b.Left) : a.Base.CompareTo(b.Base));
        var lines = new List<List<Piece>>();
        var open = new List<(int Line, float Top, float Base, float Size, float Right)>();
        foreach (var piece in pieces)
        {
            int best = -1;
            float most = float.MinValue;
            for (int k = open.Count - 1; k >= 0; k--)
            {
                var line = open[k];
                if (piece.Left - line.Right > apart * Math.Max(piece.Size, line.Size))
                {
                    open.RemoveAt(k);                                          // left behind: pieces come from the left
                    best -= best > k ? 1 : 0;
                    continue;
                }

                float fit = turned
                    ? (Math.Min(piece.Base, line.Base) - Math.Max(piece.Top, line.Top)) / Math.Max(1e-3f, Math.Min(piece.Base - piece.Top, line.Base - line.Top)) - 0.5f
                    : SameBase * Math.Max(piece.Size, line.Size) - Math.Abs(piece.Base - line.Base);
                if (fit >= 0 && fit > most)
                {
                    (best, most) = (k, fit);
                }
            }

            if (best < 0)
            {
                open.Add((lines.Count, piece.Top, piece.Base, piece.Size, piece.Right));
                lines.Add([piece]);
                continue;
            }

            // An ink line's rows follow its letters, small ones (a comma, a dash) aside.
            var on = open[best];
            bool follows = turned && piece.Size >= 0.6f * (on.Base - on.Top);
            open[best] = (on.Line, follows ? 0.5f * (on.Top + piece.Top) : on.Top, follows ? 0.5f * (on.Base + piece.Base) : on.Base, Math.Max(on.Size, piece.Size), Math.Max(on.Right, piece.Right));
            lines[on.Line].Add(piece);
        }

        return lines;
    }

    // How the page's lines climb: each long line's slope through its letters' middles, the middle one by length.
    private static double SlopeOf(List<List<Piece>> lines, float letter)
    {
        var slopes = new List<(double Slope, double Weight)>();
        foreach (var line in lines)
        {
            double wide = line[^1].Right - line[0].Left;
            if (line.Count < 4 || wide < LongLine * letter)
            {
                continue;
            }

            double sx = 0, sy = 0, sxx = 0, sxy = 0;
            foreach (var p in line)
            {
                double x = 0.5 * (p.Left + p.Right), y = 0.5 * (p.Top + p.Base);
                (sx, sy, sxx, sxy) = (sx + x, sy + y, sxx + x * x, sxy + x * y);
            }

            double n = line.Count, spread = sxx - sx * sx / n;
            if (spread > 0 && (sxy - sx * sy / n) / spread is var slope && Math.Abs(slope) <= MostSlope)
            {
                slopes.Add((slope, wide));
            }
        }

        return slopes.Count == 0 ? 0 : Middle(slopes);
    }

    private static double Middle(List<(double Value, double Weight)> values)
    {
        values.Sort((a, b) => a.Value.CompareTo(b.Value));
        double half = values.Sum(v => v.Weight) / 2, seen = 0;
        foreach (var (value, weight) in values)
        {
            seen += weight;
            if (seen >= half)
            {
                return value;
            }
        }

        return values[^1].Value;
    }

    // A line's pieces where they stood before the page was turned (about its middle).
    private static List<Piece> Straightened(List<Piece> line, PageLines page)
    {
        if (page.Slope == 0)
        {
            return line;
        }

        float slope = (float)page.Slope, cx = page.Width / 2, cy = page.Height / 2;
        return [.. line.Select(p =>
        {
            float x = 0.5f * (p.Left + p.Right), y = 0.5f * (p.Top + p.Base), down = -slope * (x - cx), aside = slope * (y - cy);
            return new Piece(p.Left + aside, p.Right + aside, p.Top + down, p.Base + down, p.Size);
        })];
    }

    private void Make(List<List<Piece>> chains)
    {
        if (chains.Count == 0)
        {
            return;
        }

        // Each chain's ends, base and size: the middle ones of its pieces (by width), so that one odd letter moves none.
        var lines = new List<Line>(chains.Count);
        foreach (var chain in chains)
        {
            var bases = chain.Select(p => ((double)p.Base, (double)(p.Right - p.Left + 1e-3f))).ToList();
            var sizes = chain.Select(p => ((double)p.Size, (double)(p.Right - p.Left + 1e-3f))).ToList();
            var tops = chain.Select(p => ((double)p.Top, (double)(p.Right - p.Left + 1e-3f))).ToList();
            lines.Add(new Line(chain.Min(p => p.Left), chain.Max(p => p.Right), (float)Middle(tops), (float)Middle(bases), (float)Middle(sizes), 0) { Run = chain.MaxBy(p => p.Right - p.Left).Run });
        }

        // What is narrower than a letter is high is no line (a speck, the dark edge of a scan), where there are real ones.
        float widest = lines.Max(l => l.Width);
        Size = (float)Middle([.. lines.Select(l => ((double)l.Size, (double)l.Width))]);
        if (!Exact && widest > LongLine * Size)
        {
            lines.RemoveAll(l => l.Width < Size);
        }

        lines.Sort((a, b) => a.Base != b.Base ? a.Base.CompareTo(b.Base) : a.Left.CompareTo(b.Left));
        Edges = (Edge(lines.Select(l => l.Left), 0.05), Edge(lines.Select(l => l.Right), 0.95));
        var parts = new List<List<Line>>();
        var cuts = new List<string>();
        double beside = 0;
        Columns = Split(lines, parts, cuts, "", ref beside);
        Cuts = cuts;
        InColumns = beside / Math.Max(1e-6, lines.Sum(l => (double)l.Width));
        Lines = [.. parts.SelectMany((p, k) => Joined(p, k))];
        Parts = [.. Enumerable.Range(0, parts.Count).Select(k => Lines.Where(l => l.Column == k).ToList()).Select(p => (Most(p, l => l.Left), Most(p, l => l.Right)))];
        Distances();
        InParagraphs();
        StandingApart();
    }

    // The parts of a stretch of the page, in order, and the most columns side by side in it: it is cut where a gap runs down
    // between lines on both sides, into what is above, each side, and what is below, and each of those again.
    private int Split(List<Line> lines, List<List<Line>> parts, List<string> cuts, string cut, ref double beside)
    {
        if (lines.Count == 0)
        {
            return 0;
        }

        if (Gap(lines) is not var (at, top, bottom))
        {
            parts.Add(lines);
            cuts.Add(cut);
            return 1;
        }

        List<Line> above = [], left = [], right = [], below = [];
        foreach (var line in lines)
        {
            (line.Base <= top ? above : line.Top >= bottom ? below : (line.Left + line.Right) / 2 < at ? left : right).Add(line);
        }

        int most = Split(above, parts, cuts, cut + 'a', ref beside);
        double inside = 0;
        int side = Split(left, parts, cuts, cut + 'l', ref inside) + Split(right, parts, cuts, cut + 'r', ref inside);
        beside += left.Concat(right).Sum(l => (double)l.Width);
        return Math.Max(Math.Max(most, side), Split(below, parts, cuts, cut + 'u', ref beside));
    }

    // The gap down a stretch of the page with the most lines beside it on both sides: its place across, and from where to
    // where it runs; null when there is none. Lines come from the top.
    private (float At, float Top, float Bottom)? Gap(List<Line> lines)
    {
        const int Places = 256;
        (float At, float Top, float Bottom)? best = null;
        int most = 0, first = -1;
        for (int k = 1; k < Places; k++)
        {
            float x = Width * k / Places, slack = Size / 4;
            int from = 0, found = 0;
            (float Top, float Bottom) range = default;
            for (int n = 0; n <= lines.Count; n++)
            {
                bool crosses = n < lines.Count && lines[n].Left < x - slack && lines[n].Right > x + slack;
                if (n < lines.Count && !crosses)
                {
                    continue;
                }

                if (Beside(lines, from, n, x) is var (fewer, top, bottom) && fewer > found)
                {
                    (found, range) = (fewer, (top, bottom));
                }

                from = n + 1;
            }

            // Of the places one gap takes, the middle one.
            if (found > most)
            {
                (most, first, best) = (found, k, (x, range.Top, range.Bottom));
            }
            else if (found == most && best is { } same && found > 0 && same.Top == range.Top && same.Bottom == range.Bottom)
            {
                best = same with { At = Width * (first + k) / 2 / Places };
            }
        }

        return best;
    }

    // The lines `from` to `to`, none of which crosses x, as columns beside it: how many the shorter side has, and the heights
    // between which both have some. Null when they are none.
    private (int Fewer, float Top, float Bottom)? Beside(List<Line> lines, int from, int to, float x)
    {
        if (to - from < 2 * ColumnRows)
        {
            return null;
        }

        (float Top, float Bottom) left = (float.MaxValue, float.MinValue), right = left;
        for (int n = from; n < to; n++)
        {
            var line = lines[n];
            ref var side = ref (line.Left + line.Right) / 2 < x ? ref left : ref right;
            side = (Math.Min(side.Top, line.Top), Math.Max(side.Bottom, line.Base));
        }

        float top = Math.Max(left.Top, right.Top), bottom = Math.Min(left.Bottom, right.Bottom), leftEdge = float.MinValue, rightEdge = float.MaxValue;
        var (leftWidths, rightWidths) = (new List<float>(), new List<float>());
        float leftBase = float.MinValue, rightBase = float.MinValue;
        int leftRows = 0, rightRows = 0;
        for (int n = from; n < to; n++)
        {
            var line = lines[n];
            if (line.Base <= top || line.Top >= bottom)
            {
                continue;
            }

            if ((line.Left + line.Right) / 2 < x)
            {
                Count(leftWidths, ref leftRows, ref leftBase, line);
                leftEdge = Math.Max(leftEdge, line.Right);
            }
            else
            {
                Count(rightWidths, ref rightRows, ref rightBase, line);
                rightEdge = Math.Min(rightEdge, line.Left);
            }
        }

        int fewer = Math.Min(leftRows, rightRows);
        float gap = (rightEdge - leftEdge) / Letter, narrow = fewer == 0 ? 0 : Math.Min(Edge(leftWidths, 0.5), Edge(rightWidths, 0.5)) / Letter;
        if (fewer < ColumnRows || gap < LeastGap || (narrow < Numbers && gap < NumbersGap) || (narrow < Bullet && gap < BulletGap))
        {
            return null;
        }

        return (fewer, top, bottom);

        // The widths of the lines on a side, those of one row together.
        static void Count(List<float> widths, ref int rows, ref float last, Line line)
        {
            if (rows > 0 && Math.Abs(line.Base - last) <= SameBase * line.Size)
            {
                widths[^1] += line.Width;
                return;
            }

            widths.Add(line.Width);
            (rows, last) = (rows + 1, line.Base);
        }
    }

    // The pieces of one line in a part are one: words of a justified line may stand far apart.
    private static List<Line> Joined(List<Line> part, int number)
    {
        var joined = new List<Line>(part.Count);
        foreach (var line in part)
        {
            if (joined.Count > 0 && joined[^1] is var on && Math.Abs(on.Base - line.Base) <= SameBase * Math.Max(on.Size, line.Size))
            {
                bool wider = on.Width >= line.Width;
                joined[^1] = new Line(Math.Min(on.Left, line.Left), Math.Max(on.Right, line.Right), wider ? on.Top : line.Top, wider ? on.Base : line.Base, wider ? on.Size : line.Size, number) { Run = wider ? on.Run : line.Run };
            }
            else
            {
                joined.Add(line with { Column = number });
            }
        }

        return joined;
    }

    // The place most of the lines' ends lie at, half a letter to each side.
    private float Most(List<Line> lines, Func<Line, float> end)
    {
        float[] ends = [.. lines.Select(end).Order()];
        int most = 0;
        float place = 0;
        for (int a = 0, b = 0; a < ends.Length; a++)
        {
            for (; b < ends.Length && ends[b] <= ends[a] + Size; b++)
            {
            }

            if (b - a > most)
            {
                (most, place) = (b - a, ends[(a + b - 1) / 2]);
            }
        }

        return place;
    }

    // The value a share of the values lies at or under.
    private static float Edge(IEnumerable<float> values, double share)
    {
        float[] sorted = [.. values.Order()];
        return sorted[(int)Math.Round(share * (sorted.Length - 1))];
    }

    // From line to line: the distance most have, and the gaps between paragraphs.
    private void Distances()
    {
        // Lines closer than their letters are high stand beside each other (a table's cells, set a little apart).
        float least = Size * (Exact ? 0.8f : 1.2f);
        var gaps = new List<float>();
        for (int k = 1; k < Lines.Count; k++)
        {
            if (Lines[k].Column == Lines[k - 1].Column && Lines[k].Base - Lines[k - 1].Base >= least)
            {
                gaps.Add(Lines[k].Base - Lines[k - 1].Base);
            }
        }

        // The mean of the most that are one distance: an image's are whole pixels, a part of one more or less from line to line.
        gaps.Sort();
        int most = 0;
        for (int a = 0, b = 0; a < gaps.Count; a++)
        {
            for (; b < gaps.Count && gaps[b] <= gaps[a] * (1 + SamePitch); b++)
            {
            }

            if (b - a > most)
            {
                (most, Pitch) = (b - a, gaps.Skip(a).Take(b - a).Average());
            }
        }

        if (most < 2)
        {
            Pitch = 0;
            return;
        }

        float[] between = [.. gaps.Where(g => g > ParagraphGap * Pitch && g < SectionGap * Pitch)];
        Paragraph = between.Length == 0 ? 0 : between[between.Length / 2] / Pitch;
    }

    // A paragraph goes on while its lines follow each other at the pitch in one size, until one ends well before the edge.
    private void InParagraphs()
    {
        var paragraphs = new List<(int, int)>();
        int first = 0;
        for (int k = 1; k <= Lines.Count; k++)
        {
            if (k < Lines.Count && Follows(Lines[k - 1], Lines[k]))
            {
                continue;
            }

            paragraphs.Add((first, k - first));
            first = k;
        }

        Paragraphs = Lines.Count == 0 ? [] : paragraphs;
    }

    private bool Follows(Line line, Line next)
    {
        if (line.Column != next.Column || Pitch <= 0 || next.Base - line.Base > ParagraphGap * Pitch || Math.Abs(next.Size - line.Size) > (Exact ? 0.12f : 0.35f) * line.Size)
        {
            return false;
        }

        // How far short of the edge the line ends, on the side it does not start at: that of the next line's nearer end.
        var (left, right) = Parts[line.Column];
        bool startsLeft = Math.Abs(line.Left - next.Left) <= Math.Abs(line.Right - next.Right);
        return (startsLeft ? right - line.Right : line.Left - left) <= ShortLine * (right - left);
    }

    /// <summary>
    /// How most of the text lies between its edges: "justified", "left", "right" (the edge its lines start at) or "centred",
    /// each paragraph judged by its own lines, its last one ending anywhere; "mixed" where no kind has half of it, null where
    /// too little can be told. <paramref name="near"/> is how far from an edge a line still lies on it.
    /// </summary>
    public string? Alignment(float near, int fewest)
    {
        var kinds = new Dictionary<string, double>(StringComparer.Ordinal);
        int judged = 0;
        foreach (var (first, count) in Paragraphs)
        {
            if (count >= 2 && Kind(first, count, near) is { } kind)
            {
                CollectionsMarshal.GetValueRefOrAddDefault(kinds, kind, out _) += Enumerable.Range(first, count).Sum(k => (double)Lines[k].Width);
                judged += count;
            }
        }

        // A page of single lines: by the edges they keep together.
        if (judged < fewest)
        {
            return Lines.Count >= fewest ? Singles(near) : null;
        }

        var most = kinds.MaxBy(k => k.Value);
        return most.Value >= 0.5 * kinds.Values.Sum() ? most.Key : "mixed";
    }

    /// <summary>How a paragraph lies between the edges of its part: as <see cref="Alignment"/> says a page's do; a line alone by the edge it keeps, "centred" where it keeps neither and stands in the middle; null where it is not told.</summary>
    public string? Lies(int paragraph, float near)
    {
        var (first, count) = Paragraphs[paragraph];
        if (count >= 2)
        {
            return Kind(first, count, near);
        }

        var line = Lines[first];
        var (from, to) = Parts[line.Column];
        float left = Math.Abs(line.Left - from), right = Math.Abs(line.Right - to);
        return left <= near && right <= near ? "justified" : left <= near ? "left" : right <= near ? "right" : Math.Abs(line.Left + line.Right - Edges.Left - Edges.Right) <= 3 * near ? "centred" : left < right ? "left" : "right";
    }

    private string? Kind(int first, int count, float near)
    {
        double At(Func<Line, float> end, int from, int to, float place) => Enumerable.Range(first + from, to - from).Count(k => Math.Abs(end(Lines[k]) - place) <= near) / (double)(to - from);
        float Middle(Func<Line, float> end, int from, int to) => Edge(Enumerable.Range(first + from, to - from).Select(k => end(Lines[k])), 0.5);
        static float FromLeft(Line l) => l.Left;
        static float FromRight(Line l) => l.Right;
        static float Centre(Line l) => (l.Left + l.Right) / 2;

        // The edge it starts at is kept by every line but, maybe, the first: that is set in, or hangs out with its number.
        bool left, right;
        if (count > 2)
        {
            left = At(FromLeft, 1, count, Middle(FromLeft, 1, count)) >= OnEdge;
            right = At(FromRight, 1, count, Middle(FromRight, 1, count)) >= OnEdge;
        }
        else
        {
            var (one, two) = (Lines[first], Lines[first + 1]);
            float atLeft = Math.Abs(one.Left - two.Left), atRight = Math.Abs(one.Right - two.Right), set = FirstLine * Size;
            bool even = Math.Abs(Centre(one) - Centre(two)) <= near / 2 && atLeft > near;
            left = !even && (atLeft <= near || (atLeft <= set && atLeft < atRight));
            right = !even && (atRight <= near || (atRight <= set && atRight < atLeft));
        }

        if (left && right)
        {
            return "justified";
        }

        // The other edge is kept by all but the last.
        if (left || right)
        {
            Func<Line, float> other = left ? FromRight : FromLeft;
            var part = Parts[Lines[first].Column];
            bool kept = At(other, 0, count - 1, left ? part.Right : part.Left) >= OnFarEdge || (count > 3 && At(other, 0, count - 1, Middle(other, 0, count - 1)) >= OnFarEdge);
            return kept ? "justified" : left ? "left" : "right";
        }

        return At(Centre, 0, count, Middle(Centre, 0, count)) >= OnEdge ? "centred" : null;
    }

    /// <summary>The share of the lines that are a paragraph of their own (headings) which stand in the middle of their column; null where there are fewer than <paramref name="fewest"/>.</summary>
    public double? Centred(float near, int fewest)
    {
        int centred = 0, all = 0;
        foreach (var (first, count) in Paragraphs)
        {
            var line = Lines[first];
            var (from, to) = Parts[line.Column];
            if (count > 1 || line.Width > 0.9f * (to - from))
            {
                continue;                                                      // a line across all of it says nothing
            }

            all++;
            float left = line.Left - Edges.Left, right = Edges.Right - line.Right;
            centred += left > 2 * near && right > 2 * near && Math.Abs(left - right) <= 3 * near ? 1 : 0;
        }

        return all < fewest ? null : centred / (double)all;
    }

    private string? Singles(float near)
    {
        int left = 0, right = 0, centred = 0;
        foreach (var line in Lines)
        {
            var (from, to) = Parts[line.Column];
            (left, right) = (left + (Math.Abs(line.Left - from) <= near ? 1 : 0), right + (Math.Abs(line.Right - to) <= near ? 1 : 0));
            centred += Math.Abs(line.Left + line.Right - Edges.Left - Edges.Right) <= 2 * near ? 1 : 0;
        }

        double all = Lines.Count;
        return left >= OnEdge * all && right >= OnEdge * all ? "justified" : centred >= OnEdge * all ? "centred" : left >= 0.6 * all && left > right ? "left" : right >= 0.6 * all ? "right" : "mixed";
    }

    // A line at the head or the foot of the page with more space between it and the text than lines and paragraphs have.
    private void StandingApart()
    {
        if (Lines.Count < 4)
        {
            return;
        }

        var down = Lines.OrderBy(l => l.Base).ToList();
        float step = Pitch > 0 ? Pitch : 2 * Size, apart = ApartGap * step;

        // Up to three lines, that near the page's edge.
        float Space(Func<int, Line> at, Func<Line, bool> near, Func<Line, Line, float> between)
        {
            for (int k = 0; k < 3 && near(at(k)); k++)
            {
                if (between(at(k), at(k + 1)) is var space && space >= apart)
                {
                    return space;
                }
            }

            return 0;
        }

        Apart = (Space(k => down[k], l => l.Base <= ApartShare * Height, (a, b) => b.Base - a.Base), Space(k => down[^(k + 1)], l => l.Top >= (1 - ApartShare) * Height, (a, b) => a.Base - b.Base));
    }
}
