// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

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
    /// <param name="Column">The column it stands in, from 0 at the left.</param>
    internal readonly record struct Line(float Left, float Right, float Top, float Base, float Size, int Column)
    {
        public float Width => Right - Left;
    }

    // Pieces of one line are no further apart than this many letters (sizes of a document's font, heights of an image's
    // letters), and stand within this share of a letter of one another's base.
    private const float WordsApart = 1.6f, LettersApart = 2.6f, SameBase = 0.35f;

    /// <summary>The height in pixels under which an image's letters cannot be told from specks.</summary>
    public const int LeastLetter = 4;

    // A page's ink says the page is turned only where a line is at least this many letters long, up to this slope.
    private const float LongLine = 8;
    private const double MostSlope = 0.27;

    // Lines on each side of a gap between columns, at least; how many may cross it, a share of the fewer.
    // A column's lines are wider than this many letters, the middle one.
    private const int ColumnLines = 4;
    private const float NarrowColumn = 2.5f;
    private const float Crossing = 0.15f;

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

    /// <summary>The columns' ends, from the left.</summary>
    public IReadOnlyList<(float Left, float Right)> Columns { get; private set; } = [];

    /// <summary>The size most of the text is set at: a document's font size, or the letters' height of the most lines.</summary>
    public float Size { get; private set; }

    /// <summary>The distance from line to line most lines have, or 0 when too few follow each other.</summary>
    public float Pitch { get; private set; }

    /// <summary>The gap between paragraphs over the pitch, the middle one, or 0 when no two paragraphs are apart.</summary>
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
    private readonly record struct Piece(float Left, float Right, float Top, float Base, float Size);

    private static PageLines FromRuns(MeasuredPage page)
    {
        var content = page.Content!;
        var lines = new PageLines(content.Width, content.Height, exact: true);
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
                pieces.Add(new Piece(run.Box.X, run.Box.Right, at - 0.7f * size, at, size));
            }
        }

        lines.Make(Chained(pieces, WordsApart, turned: false));
        return lines;
    }

    private static PageLines FromInk(MeasuredPage page)
    {
        var ink = PageInk.Of(page);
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
        foreach (var line in Chained(pieces, LettersApart, turned: true))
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
            lines.Add(new Line(chain.Min(p => p.Left), chain.Max(p => p.Right), (float)Middle(tops), (float)Middle(bases), (float)Middle(sizes), 0));
        }

        // What is narrower than a letter is high is no line (a speck, the dark edge of a scan), where there are real ones.
        float widest = lines.Max(l => l.Width);
        Size = (float)Middle([.. lines.Select(l => ((double)l.Size, (double)l.Width))]);
        if (!Exact && widest > LongLine * Size)
        {
            lines.RemoveAll(l => l.Width < Size);
        }

        InColumns(lines);
        Distances();
    }

    // The columns: gaps down the page with lines on both sides beside each other and next to none across.
    private void InColumns(List<Line> lines)
    {
        const int Places = 256;
        var gaps = new List<float>();
        float from = float.NaN;
        for (int k = 1; k < Places; k++)
        {
            float x = Width * k / Places, half = Size / 2;
            int left = 0, right = 0, across = 0;
            (float Top, float Bottom) first = (float.MaxValue, 0), second = (float.MaxValue, 0);
            foreach (var line in lines)
            {
                if (line.Right <= x + half && line.Left < x)
                {
                    left++;
                    first = (Math.Min(first.Top, line.Top), Math.Max(first.Bottom, line.Base));
                }
                else if (line.Left >= x - half)
                {
                    right++;
                    second = (Math.Min(second.Top, line.Top), Math.Max(second.Bottom, line.Base));
                }
                else
                {
                    across++;
                }
            }

            int fewer = Math.Min(left, right);
            float together = Math.Min(first.Bottom, second.Bottom) - Math.Max(first.Top, second.Top);
            bool gap = fewer >= ColumnLines && across <= Crossing * fewer && together >= 0.5f * Math.Min(first.Bottom - first.Top, second.Bottom - second.Top);
            if (gap && float.IsNaN(from))
            {
                from = x;
            }
            else if (!gap && !float.IsNaN(from))
            {
                gaps.Add((from + Width * (k - 1) / Places) / 2);
                from = float.NaN;
            }
        }

        // What is no wider than a list's numbers or a mark is no column: its pieces are the lines' beside it.
        for (int g = 0; g < gaps.Count;)
        {
            float before = g == 0 ? float.MinValue : gaps[g - 1], at = gaps[g], after = g + 1 < gaps.Count ? gaps[g + 1] : float.MaxValue;
            if (WidthOf(lines, before, at) < NarrowColumn * Size || WidthOf(lines, at, after) < NarrowColumn * Size)
            {
                gaps.RemoveAt(g);
                g = Math.Max(0, g - 1);                                        // the one before it has another column beside it now
                continue;
            }

            g++;
        }

        // The pieces of one line in one column are one: words of a justified line may stand far apart.
        var placed = new List<Line>();
        foreach (var column in lines.GroupBy(l => gaps.Count(g => g < (l.Left + l.Right) / 2)).OrderBy(g => g.Key))
        {
            int start = placed.Count;
            foreach (var line in column.OrderBy(l => l.Base).ThenBy(l => l.Left))
            {
                int same = placed.FindLastIndex(p => Math.Abs(p.Base - line.Base) <= SameBase * Math.Max(p.Size, line.Size));
                if (same >= start)
                {
                    var on = placed[same];
                    bool wider = on.Width >= line.Width;
                    placed[same] = new Line(Math.Min(on.Left, line.Left), Math.Max(on.Right, line.Right), wider ? on.Top : line.Top, wider ? on.Base : line.Base, wider ? on.Size : line.Size, column.Key);
                }
                else
                {
                    placed.Add(line with { Column = column.Key });
                }
            }

            placed.Sort(start, placed.Count - start, Comparer<Line>.Create((a, b) => a.Base.CompareTo(b.Base)));
        }

        Lines = placed;
        Columns = [.. placed.GroupBy(l => l.Column).Select(c => (Edge(c.Select(l => l.Left), 0.05), Edge(c.Select(l => l.Right), 0.95)))];
    }

    // The middle width of the lines between two places across the page.
    private static float WidthOf(List<Line> lines, float from, float to) => Edge(lines.Where(l => (l.Left + l.Right) / 2 is var at && at >= from && at < to).Select(l => l.Width).DefaultIfEmpty(0), 0.5);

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
}
