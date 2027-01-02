// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// Which of many boxes stand on a row of the page: each is kept, by its number, in every band of the page's height that it touches, so that a
/// look for what stands beside something asks the boxes of its rows and not those of the whole page.
/// </summary>
internal sealed class RowBands
{
    private readonly List<int>[] _bands;
    private readonly double _high;
    private readonly List<int> _some = [];

    public RowBands(int pageHeight, double high)
    {
        _high = Math.Max(4, high);
        _bands = new List<int>[(int)(pageHeight / _high) + 1];
        for (int b = 0; b < _bands.Length; b++)
        {
            _bands[b] = [];
        }
    }

    /// <summary>Keeps a box from one row to another; one that grew is kept again.</summary>
    public void Add(int number, double top, double bottom)
    {
        for (int b = Band(top), last = Band(bottom); b <= last; b++)
        {
            var band = _bands[b];
            if (band.Count == 0 || band[^1] < number)
            {
                band.Add(number);
            }
            else if (band.BinarySearch(number) is int at and < 0)
            {
                band.Insert(~at, number);
            }
        }
    }

    /// <summary>The boxes that may stand on a row, the smallest number first.</summary>
    public ReadOnlySpan<int> At(double row) => CollectionsMarshal.AsSpan(_bands[Band(row)]);

    /// <summary>The boxes of some numbers that may stand on any row from one to another, the smallest number first; good until the next call.</summary>
    public ReadOnlySpan<int> Between(double top, double bottom, int from = 0, int to = int.MaxValue)
    {
        int first = Band(top), last = Band(bottom);
        if (first >= last)
        {
            return Of(first, from, to);
        }

        _some.Clear();
        for (int b = first; b <= last; b++)
        {
            _some.AddRange(Of(b, from, to));
        }

        _some.Sort();
        int count = 0, before = -1;
        foreach (int number in _some)
        {
            if (number != before)
            {
                CollectionsMarshal.AsSpan(_some)[count++] = before = number;
            }
        }

        return CollectionsMarshal.AsSpan(_some)[..count];
    }

    /// <summary>The boxes of a band with numbers from one to another.</summary>
    public ReadOnlySpan<int> Of(int band, int from, int to)
    {
        var all = CollectionsMarshal.AsSpan(_bands[band]);
        int start = from <= 0 ? 0 : all.BinarySearch(from), end = to == int.MaxValue ? all.Length : all.BinarySearch(to);
        start = start < 0 ? ~start : start;
        end = end < 0 ? ~end : to == int.MaxValue ? end : end + 1;
        return start < end ? all[start..end] : [];
    }

    /// <summary>The band a row of the page lies in.</summary>
    public int Band(double row) => (int)Math.Clamp(row / _high, 0, _bands.Length - 1);
}

/// <summary>A piece of a line of text: its box (columns [Left, End), rows [Top, Bottom)), its ink and how many letters' parts it holds (marks are not counted).</summary>
internal sealed class LinePiece
{
    public int Left, Top, End, Bottom, Ink, Count;

    /// <summary>Whether the words run up (or down) the page instead of across it.</summary>
    public bool Turned;

    public int Width => End - Left;

    public int Height => Bottom - Top;

    public float Middle => (Top + Bottom) / 2f;

    public void Take(int left, int top, int end, int bottom, int ink, int count)
    {
        (Left, Top, End, Bottom) = (Math.Min(Left, left), Math.Min(Top, top), Math.Max(End, end), Math.Max(Bottom, bottom));
        Ink += ink;
        Count += count;
    }

    public void Take(LinePiece p) => Take(p.Left, p.Top, p.End, p.Bottom, p.Ink, p.Count);
}

/// <summary>
/// Makes lines of text out of a page's parts of ink (<see cref="LineInk"/>): parts of one size that stand beside each other
/// on one row are linked; the pieces of a row are joined unless the gap between them is a column's (a wall stands in it, or
/// the rows over and under it leave the same gap free); what is smaller makes lines of its own where it stands in rows (small
/// print beside large), or is a mark of the line it stands at (dots, vowel marks, points). Every length is relative to the
/// letters' height, so a page of any resolution reads alike.
/// </summary>
internal sealed class LineLinker
{
    // A part this much taller than the letters is no letter (a frame, a picture); one that is also wide or hardly filled,
    // from fewer letters on.
    private const double TallestLetter = 4.2, TallWide = 2.6, TallEmpty = 3;

    // A stroke of a pen through two rows is no taller than this many letters.
    private const double TallestStroke = 7;

    // Parts at least this share of the letters' height are letters, lower ones marks.
    private const double LetterShare = 0.45;

    // A tilt is as good as the sharpest when its rows are at least PeakShare as sharp, counted from the least sharp one, and
    // between the two they blur to less than Valley of its own.
    private const double PeakShare = 0.5, Valley = 0.92;

    // A tilt that lifts a row by less than this share of a letter's height from one side of the page to the other is no more
    // than the letters' feet tell apart; rows are followed without undoing it, and undoing one that is not there blurs them.
    private const double LeastRise = 0.5;

    // A mark belongs to a line when it is no further over or under it than this share of the line's height.
    private const double MarkReach = 0.42, MarkAside = 0.9, MarkMiddle = 0.12, MostFar = MarkAside + MarkReach + MarkMiddle * (0.5 + MarkReach);

    // A point is about as wide as high, one side at least LongestPoint of the other, filled by more than PointFill and no lower
    // than LeastPoint of its line; it belongs to a line on whose row it stands no further off than PointReach of the line's height.
    private const double LongestPoint = 0.6, PointFill = 0.6, LeastPoint = 0.1, PointReach = 0.9;

    // A bar code has at least this many bars.
    private const int FewestBars = 12;

    // More points than this beside each other are a dotted row, no zeros.
    private const int MostZeros = 6;

    // The middles of two rows are at least this share of the letters' height apart.
    private const double RowShare = 0.72;

    // Two rows of one chain are told apart where no more of it stands than ValleyShare of the less wide row, which is at least
    // HillShare as wide as the other.
    private const double ValleyShare = 0.35, HillShare = 0.15, ThroughShare = 0.62;

    // A chain whose parts climb more than this is written along a curve (the ring of a stamp): no line.
    private const double CurveSlope = 0.16;

    // Two pieces of one row are less than this many times as high as each other.
    private const double Unequal = 2.3;

    private readonly List<InkPart> _parts;
    private readonly InkWall[] _walls;
    private readonly int[] _firstWall;
    private readonly int _width, _height;
    private readonly LineSegmentationOptions _options;

    private RowBands? _partRows;                                                           // the parts by the rows they stand on, when first asked for

    public LineLinker(List<InkPart> parts, InkWall[] walls, int width, int height, float letter, LineSegmentationOptions options)
    {
        (_parts, _walls, _width, _height, _options, Letter) = (parts, walls, width, height, options, letter);
        _firstWall = new int[width + 2];
        int at = 0;
        for (int x = 0; x < _firstWall.Length; x++)
        {
            while (at < walls.Length && walls[at].Column < x)
            {
                at++;
            }

            _firstWall[x] = at;
        }
    }

    /// <summary>The letters' height the lines were made with.</summary>
    public float Letter { get; }

    /// <summary>
    /// The height most of the ink has: the middle of the parts' heights, each weighing as much as its ink, so that neither
    /// many dots nor a scanner's noise moves it (12 when there is nothing to tell it from). Parts lower than
    /// <paramref name="least"/> pixels do not count.
    /// </summary>
    public static float TypicalHeight(ReadOnlySpan<InkPart> parts, int pageHeight, int least = 6)
    {
        var heights = new List<(int Height, int Ink)>(parts.Length);
        long ink = 0;
        foreach (ref readonly var p in parts)
        {
            int h = p.Height, w = p.Width;
            if (h >= least && w >= 0.25 * h && w < 12 * h)
            {
                heights.Add((h, p.Ink));
                ink += p.Ink;
            }
        }

        if (heights.Count == 0)
        {
            return 12;
        }

        // Letters are low for a page, so a picture's parts do not count; on a small picture (a cut of a page, one line) they
        // are not: the limit grows until it holds a fair share of the ink.
        heights.Sort((a, b) => a.Height.CompareTo(b.Height));
        int count = 0;
        long within = 0;
        for (double limit = 0.06 * pageHeight; ; limit *= 2)
        {
            while (count < heights.Count && heights[count].Height < limit)
            {
                within += heights[count++].Ink;
            }

            if (count == heights.Count || count >= 20 || within >= 0.05 * ink)
            {
                break;
            }
        }

        long seen = 0;
        foreach (var (height, own) in heights)
        {
            seen += own;
            if (seen >= 0.4 * within)
            {
                return height;
            }
        }

        return heights[count - 1].Height;
    }

    /// <summary>
    /// The slope of the page's rows (rows down a column to the right), from the feet of its parts (the dots of a dotted line
    /// with them): of the slopes up to <paramref name="most"/>, in steps of <paramref name="step"/> and finer around the one
    /// taken, one that gathers them into few rows; 0 unless it is <paramref name="gain"/> times sharper than none and lifts a row by
    /// half a letter from side to side. What stands
    /// far apart on a row (a name at one side of the page, its number at the other) meets the next row's too when the page is
    /// turned a little, often a trifle more sharply. Then both slopes are peaks, where a page that is really turned has none
    /// at the smaller one; so the smallest slope wins that is a peak of its own, not far below the highest.
    /// </summary>
    public static double Slope(ReadOnlySpan<InkPart> parts, int width, int pageHeight, double most, double step, double gain)
    {
        float letter = TypicalHeight(parts, pageHeight);
        var feet = new List<(float X, float Y, float Weight)>(parts.Length);
        int letters = 0;
        foreach (ref readonly var p in parts)
        {
            bool tall = p.Height > LetterShare * letter;
            if (tall ? p.Height < 2.5 * letter : p.Height > 1 && p.Width < 3 * letter)
            {
                feet.Add((p.MiddleX - width / 2f, p.Bottom, MathF.Sqrt(p.Width)));
                letters += tall ? 1 : 0;
            }
        }

        if (letters < 30 || most <= 0)
        {
            return 0;
        }

        int reach = (int)Math.Ceiling((most + step) * width) + 2;
        var rows = new float[(pageHeight + 2 * reach) / 2 + 2];
        double Sharpness(double slope)
        {
            rows.AsSpan().Clear();
            foreach (var (x, y, weight) in CollectionsMarshal.AsSpan(feet))
            {
                rows[(int)(y - slope * x + reach) / 2] += weight;
            }

            double sum = 0, before = 0;
            foreach (float r in rows)
            {
                sum += (double)r * r + 2 * before * r;                                  // a row whose feet fall on two neighbours counts as one
                before = r;
            }

            return sum;
        }

        int steps = (int)Math.Round(most / step);
        double[] sharp = new double[2 * steps + 1];
        for (int k = 0; k < sharp.Length; k++)
        {
            sharp[k] = Sharpness((k - steps) * step);
        }

        double flat = sharp[steps], least = sharp.Min(), highest = sharp.Max(), enough = least + PeakShare * (highest - least);
        int top = Array.IndexOf(sharp, highest), peak = top;
        for (int k = 0; k < sharp.Length; k++)
        {
            int at = steps + (k % 2 == 0 ? k / 2 : -(k + 1) / 2);                           // none first, then ever further either way
            if (at == top)
            {
                break;
            }

            // A peak of its own: the rows blur on the way to the highest. A tooth on the slope up to it does not.
            if (sharp[at] >= enough && (at == 0 || sharp[at] >= sharp[at - 1]) && (at == sharp.Length - 1 || sharp[at] >= sharp[at + 1])
                && sharp[Math.Min(at, top)..(Math.Max(at, top) + 1)].Min() <= least + Valley * (sharp[at] - least))
            {
                peak = at;
                break;
            }
        }

        // The top of that peak, past the small teeth on its side.
        for (int k = Math.Max(0, peak - 2), last = Math.Min(sharp.Length - 1, peak + 2); k <= last; k++)
        {
            peak = sharp[k] > sharp[peak] ? k : peak;
        }

        double rough = (peak - steps) * step, slope = rough, best = sharp[peak];
        for (int k = -6; k <= 6; k++)
        {
            double s = Sharpness(rough + k * step / 6);
            if (s > best)
            {
                (best, slope) = (s, rough + k * step / 6);
            }
        }

        return best > gain * flat && Math.Abs(slope) * width >= LeastRise * letter ? slope : 0;
    }

    /// <summary>The lines, in no order.</summary>
    public List<LinePiece> Lines()
    {
        var parts = new List<InkPart>(_parts.Count);
        var codes = BarCodes();
        foreach (var p in _parts)
        {
            if (codes.Exists(c => p.MiddleX > c.Left && p.MiddleX < c.End && p.MiddleY > c.Top && p.MiddleY < c.Bottom))
            {
                continue;                                                                  // the bars hold no words; the number under them is a line of its own
            }

            if (!IsUpright(p) || (p.Height < 2.2 * Letter && StandsInWord(p)))            // otherwise it is what is left of a rule
            {
                parts.Add(p);
            }
        }

        int n = parts.Count;
        var all = CollectionsMarshal.AsSpan(parts);
        bool[] body = new bool[n], free = new bool[n];
        RowBands? partRows = null;
        for (int i = 0; i < n; i++)
        {
            ref readonly var p = ref all[i];
            double h = p.Height, w = p.Width, fill = p.Ink / Math.Max(1, h * w);
            bool big = h > TallestLetter * Letter || (h > TallWide * Letter && w > 5 * Letter && fill < 0.25) || (h > TallEmpty * Letter && fill < 0.12);
            if (h > TallestLetter * Letter && fill > 0.15 && h < Math.Max(0.09 * _height, 8 * Letter) && w < 12 * h && HasCompany(all, i, partRows ??= Rows(parts)))
            {
                big = false;                                                               // a letter of a larger print: others of its size stand beside it
            }

            if (p.Left <= 1 || p.Top <= 1 || p.End >= _width - 1 || p.Bottom >= _height - 1)
            {
                big = true;                                                                // the page's edge (a scanner's shadow), or cut off there
            }

            body[i] = !big && (h >= Math.Max(5, LetterShare * Letter) || (w >= 0.8 * Letter && h >= Math.Max(2, 0.1 * Letter) && w < 3 * Letter));   // a dash too
            free[i] = !big && !body[i];
        }

        var lines = Chain(Select(parts, body), Letter, _walls.Length > 0);
        SmallPrint(parts, free, lines);
        GiveStrokes(lines, parts.FindAll(p => p.Height > TallestLetter * Letter && p.Height < TallestStroke * Letter));
        if (_options.SideText)
        {
            SideText(parts, body, free, lines);
        }

        if (lines.Count == 0)
        {
            return lines;
        }

        // Against the rows as their letters make them: a line that took a mark over it reaches no further up for the next one.
        var rows = new (int Top, int Bottom)[lines.Count];
        for (int k = 0; k < rows.Length; k++)
        {
            rows[k] = (lines[k].Top, lines[k].Bottom);
        }

        // A mark that goes to a line is less than MostFar of its row's height away from it, as GiveMark measures it.
        RowBands near = new(_height, 2 * Letter), on = new(_height, 2 * Letter);
        for (int k = 0; k < rows.Length; k++)
        {
            if (!lines[k].Turned)
            {
                double reach = MostFar * (rows[k].Bottom - rows[k].Top);
                near.Add(k, rows[k].Top - reach, rows[k].Bottom + reach);
                on.Add(k, rows[k].Top, rows[k].Bottom);
            }
        }

        for (int i = 0; i < n; i++)
        {
            if (free[i])
            {
                free[i] = !GiveMark(all[i], lines, rows, near);
            }
        }

        GivePoints(all, free, lines, rows, on);
        JoinRows(lines, Letter, _walls.Length > 0);                                       // again: points and round zeros between figures are marks, and close the gaps
        Hang(lines);
        lines = Inside(lines);
        var tops = new RowBands(_height, 2 * Letter);                                      // the parts by their upper edges
        for (int i = 0; i < n; i++)
        {
            tops.Add(i, parts[i].Top, parts[i].Top);
        }

        lines.RemoveAll(l => l.Ink < 14 || l.Height < 6 || l.Width < 3 || IsOutline(l) || IsEdge(l) || IsBarCode(l, CollectionsMarshal.AsSpan(parts), tops));
        return lines;
    }

    // Tall and hardly inked: the remains of a frame or of a stamp's outline.
    private bool IsOutline(LinePiece l) => !l.Turned && l.Height > 2.6 * Letter && l.Ink < 0.06 * l.Width * l.Height;

    // A speck at the page's left or right edge, where nothing is printed: a scanner's shadow in pieces.
    private bool IsEdge(LinePiece l) => !l.Turned && l.Width < 1.5 * Letter && (l.Left + l.End < 0.04 * _width || l.Left + l.End > 1.96 * _width);

    // Much taller than the letters and as thin as a stroke: what is left of a rule, or a letter of one tall stroke.
    private bool IsUpright(in InkPart p) => p.Height > 1.5 * Letter && p.Width <= Math.Max(3, 0.14 * p.Height);

    private RowBands Rows(List<InkPart> parts)
    {
        var rows = new RowBands(_height, 2 * Letter);
        for (int i = 0; i < parts.Count; i++)
        {
            rows.Add(i, parts[i].Top, parts[i].Bottom);
        }

        return rows;
    }

    // Whether a letter stands close beside an upright stroke, as in a word.
    private bool StandsInWord(in InkPart p)
    {
        double near = 0.45 * Letter;
        var all = CollectionsMarshal.AsSpan(_parts);
        foreach (int k in (_partRows ??= Rows(_parts)).Between(p.Top, p.Bottom))
        {
            ref readonly var q = ref all[k];
            if (q.Height >= LetterShare * Letter && q.Height < 2.2 * Letter && !IsUpright(q) && q.Left < p.End + near && q.End > p.Left - near
                && Math.Min(p.Bottom, q.Bottom) - Math.Max(p.Top, q.Top) > 0.5 * q.Height)
            {
                return true;
            }
        }

        return false;
    }

    // Whether a part of about the same height stands beside part i, on its row.
    private static bool HasCompany(ReadOnlySpan<InkPart> parts, int i, RowBands rows)
    {
        var p = parts[i];
        double h = p.Height;
        foreach (int k in rows.Between(p.Top, p.Bottom))
        {
            ref readonly var q = ref parts[k];
            if (k != i && q.Height > 0.45 * h && q.Height < 2.2 * h && (Math.Abs(q.Left - p.End) < 1.2 * h || Math.Abs(q.End - p.Left) < 1.2 * h)
                && Math.Min(p.Bottom, q.Bottom) - Math.Max(p.Top, q.Top) > 0.3 * h)
            {
                return true;
            }
        }

        return false;
    }

    private static List<InkPart> Select(List<InkPart> parts, bool[] which)
    {
        var some = new List<InkPart>();
        for (int i = 0; i < which.Length; i++)
        {
            if (which[i])
            {
                some.Add(parts[i]);
            }
        }

        return some;
    }

    // Lines of smaller print, size after size: the small parts outside the lines found so far that stand in rows of their
    // own are no marks of a larger line.
    private void SmallPrint(List<InkPart> parts, bool[] free, List<LinePiece> lines)
    {
        float letter = Letter;
        var outside = new bool[free.Length];
        for (int pass = 0; pass < _options.SmallPrintPasses; pass++)
        {
            int count = 0;
            var bands = new RowBands(_height, 2 * Letter);
            for (int k = 0; k < lines.Count; k++)
            {
                double slack = 0.05 * lines[k].Height;
                bands.Add(k, lines[k].Top - slack, lines[k].Bottom + slack);
            }

            for (int i = 0; i < free.Length; i++)
            {
                var p = parts[i];
                outside[i] = free[i] && p.Height >= 5;
                var here = outside[i] ? bands.At(p.MiddleY) : [];
                for (int k = 0; outside[i] && k < here.Length; k++)
                {
                    var l = lines[here[k]];
                    double slack = 0.05 * l.Height;
                    outside[i] = !(p.MiddleX > l.Left - 2 && p.MiddleX < l.End + 2 && p.MiddleY > l.Top - slack && p.MiddleY < l.Bottom + slack);
                }

                count += outside[i] ? 1 : 0;
            }

            if (count < 4)
            {
                return;
            }

            letter = Math.Min(0.62f * letter, TypicalHeight(CollectionsMarshal.AsSpan(Select(parts, outside)), _height));
            if (letter < 5)
            {
                return;
            }

            for (int i = 0; i < outside.Length; i++)
            {
                outside[i] &= parts[i].Height >= Math.Max(5, LetterShare * letter) && parts[i].Height < 2.6 * letter;
            }

            var found = Chain(Select(parts, outside), letter, _walls.Length > 0);
            var rowsOfPrint = found.FindAll(l => l.Count >= 4 && l.Width >= 3.2 * l.Height && l.Ink > 0.06 * l.Width * l.Height);
            var taken = new HashSet<LinePiece>(rowsOfPrint);
            for (int k = 0; k < rowsOfPrint.Count; k++)
            {
                var more = found.FindAll(l => !taken.Contains(l) && GoesOn(rowsOfPrint[k], l));
                rowsOfPrint.AddRange(more);
                taken.UnionWith(more);
            }

            found = rowsOfPrint;
            if (found.Count == 0)
            {
                continue;
            }

            // Letters of this print that were tall enough for the larger one (capitals) go over to it.
            var print = new RowBands(_height, 2 * Letter);
            for (int k = 0; k < found.Count; k++)
            {
                print.Add(k, found[k].Top, found[k].Bottom);
            }

            lines.RemoveAll(l =>
            {
                foreach (int k in print.Between(l.Top, l.Bottom))
                {
                    var f = found[k];
                    if (Math.Min(l.Bottom, f.Bottom) - Math.Max(l.Top, f.Top) > 0.6 * Math.Min(l.Height, f.Height) && l.Left > f.Left - 1.6 * f.Height
                        && l.End < f.End + 1.6 * f.Height && l.Height < 2.2 * f.Height)
                    {
                        if (l.Width >= 0.7 * f.Width)
                        {
                            return false;
                        }

                        f.Take(l);
                        print.Add(k, f.Top, f.Bottom);
                        return true;
                    }
                }

                return false;
            });
            lines.AddRange(found);
            for (int i = 0; i < free.Length; i++)
            {
                var p = parts[i];
                foreach (int k in free[i] ? print.At(p.MiddleY) : [])
                {
                    var f = found[k];
                    free[i] &= !(p.MiddleX > f.Left - 1 && p.MiddleX < f.End + 1 && p.MiddleY > f.Top && p.MiddleY < f.Bottom);
                }
            }
        }
    }

    // Whether a short piece (two figures between round zeros or points, which are marks) goes on the row of a longer one of the same print.
    private bool GoesOn(LinePiece row, LinePiece piece)
    {
        int gap = Math.Max(piece.Left - row.End, row.Left - piece.End);
        return gap < _options.ColumnGap * row.Height && Math.Min(row.Bottom, piece.Bottom) - Math.Max(row.Top, piece.Top) > 0.6 * Math.Min(row.Height, piece.Height)
            && piece.Height > 0.5 * row.Height && piece.Height < 1.4 * row.Height
            && !(_walls.Length > 0 && gap > 2 && Walled(Math.Min(row.End, piece.End), Math.Max(row.Left, piece.Left), Math.Max(row.Top, piece.Top), Math.Min(row.Bottom, piece.Bottom)));
    }

    // Words up the side of the page: what made no line across it, seen with rows and columns changed over.
    private void SideText(List<InkPart> parts, bool[] body, bool[] free, List<LinePiece> lines)
    {
        var rest = new List<InkPart>();
        var bands = new RowBands(_height, 2 * Letter);
        for (int k = 0; k < lines.Count; k++)
        {
            if (lines[k].Count > 3)
            {
                bands.Add(k, lines[k].Top - 1, lines[k].Bottom + 1);
            }
        }

        for (int i = 0; i < parts.Count; i++)
        {
            var p = parts[i];
            if (!body[i] && !free[i])
            {
                continue;
            }

            bool alone = true;
            foreach (int k in bands.At(p.MiddleY))
            {
                var l = lines[k];
                if (p.MiddleX > l.Left - 1 && p.MiddleX < l.End + 1 && p.MiddleY > l.Top - 1 && p.MiddleY < l.Bottom + 1)
                {
                    alone = false;
                    break;
                }
            }

            if (alone)
            {
                rest.Add(new InkPart(p.Top, p.Left, p.Bottom, p.End, p.Ink, p.Strong));
            }
        }

        if (rest.Count < 6)
        {
            return;
        }

        float letter = Math.Min(Letter * 1.5f, TypicalHeight(CollectionsMarshal.AsSpan(rest), _width));
        rest.RemoveAll(p => p.Height < Math.Max(5, LetterShare * letter) || p.Height > 2.6 * letter);
        var found = Chain(rest, letter, walls: false);
        foreach (var f in found)
        {
            // A row of its own: many parts close together and a length of several letters; a column of short numbers is none.
            if (f.Count < 6 || f.Width < 5 * f.Height || f.Ink <= 0.08 * f.Width * f.Height)
            {
                continue;
            }

            var side = new LinePiece { Left = f.Top, Top = f.Left, End = f.Bottom, Bottom = f.End, Ink = f.Ink, Count = f.Count, Turned = true };
            // Letters of a word stand close: a column of numbers has the gap of a row between each and the next.
            int close = 0, gaps = 0, end = int.MinValue;
            foreach (var p in rest)                                                        // from the top of the page: Chain sorted them
            {
                if (p.MiddleX > f.Left && p.MiddleX < f.End && p.MiddleY > f.Top && p.MiddleY < f.Bottom)
                {
                    if (end != int.MinValue)
                    {
                        gaps++;
                        close += p.Left - end <= 0.4 * f.Height ? 1 : 0;
                    }

                    end = Math.Max(end, p.End);
                }
            }

            if (close < 0.6 * gaps)
            {
                continue;
            }

            lines.RemoveAll(l => Math.Min(l.End, side.End) - Math.Max(l.Left, side.Left) > 0.5 * l.Width && Math.Min(l.Bottom, side.Bottom) - Math.Max(l.Top, side.Top) > 0.5 * l.Height);
            lines.Add(side);
        }
    }

    // Parts of one size linked beside each other into chains, a chain that climbed to another row cut in two, one along a
    // curve left out, and the pieces of a row joined.
    private List<LinePiece> Chain(List<InkPart> parts, float letter, bool walls)
    {
        int n = parts.Count;
        if (n == 0)
        {
            return [];
        }

        parts.Sort((a, b) => a.Left != b.Left ? a.Left.CompareTo(b.Left) : a.Top.CompareTo(b.Top));
        var p = CollectionsMarshal.AsSpan(parts);
        var parent = new int[n];
        double tallest = letter;
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
            tallest = Math.Max(tallest, p[i].Height);
        }

        double far = tallest * _options.WordGap;
        for (int a = 0; a < n; a++)
        {
            var q = p[a];
            double h = q.Height;
            for (int b = a + 1; b < n && p[b].Left <= q.End + far; b++)
            {
                ref readonly var r = ref p[b];
                double low = Math.Min(h, r.Height), high = Math.Max(h, r.Height), gap = r.Left - q.End;
                double over = Math.Min(q.Bottom, r.Bottom) - Math.Max(q.Top, r.Top);
                if (over <= (low < LetterShare * letter ? 0.9 : 0.5) * low || high >= 2.8 * Math.Max(low, 0.55 * letter)
                    || gap > _options.WordGap * Math.Min(Math.Max(high, 0.6 * letter), 2.2 * Math.Max(low, 0.6 * letter)))
                {
                    continue;
                }

                int ra = Root(a), rb = Root(b);
                if (ra == rb || (walls && gap > 2 && Walled(q.End, r.Left, Math.Max(q.Top, r.Top), Math.Min(q.Bottom, r.Bottom))))
                {
                    continue;
                }

                parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
            }
        }

        var chains = new Dictionary<int, List<InkPart>>();
        var order = new List<int>();
        for (int i = 0; i < n; i++)
        {
            int root = Root(i);
            if (!chains.TryGetValue(root, out var chain))
            {
                chains.Add(root, chain = []);
                order.Add(root);
            }

            chain.Add(p[i]);
        }

        var pieces = new List<LinePiece>();
        foreach (int root in order)
        {
            CutRows(chains[root], letter, pieces);
        }

        JoinRows(pieces, letter, walls);
        return pieces;

        int Root(int i)
        {
            while (parent[i] != i)
            {
                i = parent[i] = parent[parent[i]];
            }

            return i;
        }
    }

    // Whether a wall stands between the columns [from, to) over most of the rows [top, bottom).
    private bool Walled(int from, int to, int top, int bottom)
    {
        if (to <= from || bottom <= top)
        {
            return false;
        }

        double need = 0.75 * (bottom - top);
        int last = Math.Min(_width - 1, to);
        for (int x = Math.Max(0, from - 1); x <= last; x++)
        {
            int covered = 0;
            for (int k = _firstWall[x]; k < _firstWall[x + 1]; k++)
            {
                covered += Math.Max(0, Math.Min(bottom, _walls[k].Bottom) - Math.Max(top, _walls[k].Top));
            }

            if (covered >= need)
            {
                return true;
            }
        }

        return false;
    }

    // A chain as pieces: in one, or, when the middles of its parts stand in two heaps a row apart, each heap by itself.
    private static void CutRows(List<InkPart> chain, float letter, List<LinePiece> pieces)
    {
        int n = chain.Count, top = int.MaxValue, bottom = 0;
        var heights = new int[n];
        for (int i = 0; i < n; i++)
        {
            (top, bottom, heights[i]) = (Math.Min(top, chain[i].Top), Math.Max(bottom, chain[i].Bottom), chain[i].Height);
        }

        Array.Sort(heights);
        double middle = n % 2 == 1 ? heights[n / 2] : (heights[n / 2 - 1] + heights[n / 2]) / 2.0, tall = bottom - top;
        // A stroke, a picture or a deep letter that touches both rows, or a row of smaller print under a large one: the middles
        // of the parts leave no gap, their ink does.
        if (n >= 4 && tall >= 1.3 * Math.Max(middle, 0.8 * letter) && CutAtValley(chain, middle, letter, pieces))
        {
            return;
        }

        if (n >= 4 && tall >= 1.9 * Math.Max(middle, 0.8 * letter))
        {
            var rows = new List<InkPart>(chain);
            if (Cut(rows))
            {
                return;
            }
        }

        if (n >= 4 && tall >= 1.9 * Math.Max(middle, 0.8 * letter))
        {
            // A tall part beside two rows (a mark next to an address, a frame's side) holds them together: without it they part.
            var rows = chain.FindAll(p => p.Height <= 1.6 * middle);
            if (rows.Count >= 4 && rows.Count < n && Cut(rows))
            {
                foreach (var p in chain)
                {
                    if (p.Height > 1.6 * middle)
                    {
                        pieces.Add(new LinePiece { Left = p.Left, Top = p.Top, End = p.End, Bottom = p.Bottom, Ink = p.Ink, Count = 1 });
                    }
                }

                return;
            }
        }

        if (n >= 4)
        {
            // Drawings beside a row of words: parts that stand out of its low letters by over half their height (a tall letter
            // does by a third at most).
            int over = int.MaxValue, under = 0, low = 0;
            foreach (var p in chain)
            {
                if (p.Height <= 1.6 * middle)
                {
                    (over, under) = (Math.Min(over, p.Top), Math.Max(under, p.Bottom));
                    low++;
                }
            }

            double most = Math.Max(0.55 * (under - over), 0.55 * letter);
            var words = low >= 0.6 * n ? chain.FindAll(p => Math.Max(0, over - p.Top) + Math.Max(0, p.Bottom - under) <= most) : chain;
            if (words.Count < n)
            {
                foreach (var p in chain)
                {
                    if (Math.Max(0, over - p.Top) + Math.Max(0, p.Bottom - under) > most)
                    {
                        pieces.Add(new LinePiece { Left = p.Left, Top = p.Top, End = p.End, Bottom = p.Bottom, Ink = p.Ink, Count = 1 });
                    }
                }

                CutRows(words, letter, pieces);
                return;
            }
        }

        var piece = new LinePiece { Left = int.MaxValue, Top = int.MaxValue };
        double x = 0, y = 0;
        foreach (var p in chain)
        {
            piece.Take(p.Left, p.Top, p.End, p.Bottom, p.Ink, 1);
            x += p.MiddleX / n;
            y += p.MiddleY / n;
        }

        if (n >= 4 && piece.Height > 1.9 * middle && piece.Width > 1.5 * letter)
        {
            double across = 0, climb = 0;
            foreach (var p in chain)
            {
                across += (p.MiddleX - x) * (p.MiddleX - x);
                climb += (p.MiddleX - x) * (p.MiddleY - y);
            }

            if (Math.Abs(climb) > CurveSlope * Math.Max(1e-6, across))
            {
                return;
            }
        }

        pieces.Add(piece);

        // Cuts the parts at the widest gap between their middles, when the two heaps are a row apart.
        bool Cut(List<InkPart> rows)
        {
            rows.Sort((a, b) => a.MiddleY != b.MiddleY ? a.MiddleY.CompareTo(b.MiddleY) : a.Left.CompareTo(b.Left));
            int count = rows.Count, at = 0;
            double widest = -1;
            for (int i = 0; i + 1 < count; i++)
            {
                double gap = rows[i + 1].MiddleY - rows[i].MiddleY;
                if (gap > widest)
                {
                    (widest, at) = (gap, i);
                }
            }

            if (!(widest > 0.28 * middle && at >= 1 && count - at - 1 >= 2 && MeanMiddle(rows, at + 1, count) - MeanMiddle(rows, 0, at + 1) > RowShare * Math.Max(middle, 0.7 * letter)))
            {
                return false;
            }

            CutRows(rows.GetRange(0, at + 1), letter, pieces);
            CutRows(rows.GetRange(at + 1, count - at - 1), letter, pieces);
            return true;
        }
    }

    // Cuts a chain in two at the rows of the page where hardly any of its parts stand, between two rows of words where many do.
    // A part that reaches well into both belongs to neither and is a piece of its own.
    private static bool CutAtValley(List<InkPart> chain, double middle, float letter, List<LinePiece> pieces)
    {
        int top = int.MaxValue, bottom = 0;
        foreach (var p in chain)
        {
            (top, bottom) = (Math.Min(top, p.Top), Math.Max(bottom, p.Bottom));
        }

        // How much of the chain's width stands on each row of the page; what goes through most of the chain's height holds its
        // rows together and is left out.
        var across = new double[bottom - top];
        foreach (var p in chain)
        {
            if (p.Height <= ThroughShare * (bottom - top))
            {
                for (int y = p.Top - top; y < p.Bottom - top; y++)
                {
                    across[y] += p.Width;
                }
            }
        }

        // The cut with the deepest valley: the least there against the lower one of the two hills beside it.
        var over = new double[across.Length];
        for (int y = 0; y < across.Length; y++)
        {
            over[y] = Math.Max(y > 0 ? over[y - 1] : 0, across[y]);
        }

        double under = 0, best = ValleyShare;
        int cut = -1;
        for (int y = across.Length - 1; y > 0; y--)
        {
            double share = across[y] / Math.Max(1, Math.Min(over[y], under));
            if (share < best && Math.Min(over[y], under) >= HillShare * Math.Max(over[y], under))
            {
                (best, cut) = (share, y + top);
            }

            under = Math.Max(under, across[y]);
        }

        if (cut < 0)
        {
            return false;
        }

        List<InkPart> upper = [], lower = [], both = [];
        foreach (var p in chain)
        {
            (Math.Min(cut - p.Top, p.Bottom - cut) > 0.5 * middle ? both : p.MiddleY < cut ? upper : lower).Add(p);
        }

        if (upper.Count < 2 || lower.Count < 2 || MeanMiddle(lower, 0, lower.Count) - MeanMiddle(upper, 0, upper.Count) <= RowShare * Math.Max(middle, 0.7 * letter))
        {
            return false;
        }

        foreach (var p in both)
        {
            pieces.Add(new LinePiece { Left = p.Left, Top = p.Top, End = p.End, Bottom = p.Bottom, Ink = p.Ink, Count = 1 });
        }

        CutRows(upper, letter, pieces);
        CutRows(lower, letter, pieces);
        return true;
    }

    // The mean of the parts' middles, each weighing as much as it is wide.
    private static double MeanMiddle(List<InkPart> rows, int from, int to)
    {
        double sum = 0, weight = 0;
        for (int i = from; i < to; i++)
        {
            sum += rows[i].MiddleY * (double)rows[i].Width;
            weight += rows[i].Width;
        }

        return sum / Math.Max(1, weight);
    }

    // Joins the pieces of a row. A gap wider than a word's stays open when it is a column's: a wall in it, or no row over or
    // under it with words across its middle.
    private void JoinRows(List<LinePiece> pieces, float letter, bool walls)
    {
        bool again = true;
        while (again)
        {
            again = false;
            pieces.Sort((a, b) => a.Left != b.Left ? a.Left.CompareTo(b.Left) : a.Top.CompareTo(b.Top));
            var bands = new RowBands(Math.Max(_width, _height), 2 * letter);               // of text up the side the rows are the page's columns
            for (int i = 0; i < pieces.Count; i++)
            {
                bands.Add(i, pieces[i].Top, pieces[i].Bottom);
            }

            var gone = new bool[pieces.Count];
            for (int i = 0; i < pieces.Count; i++)
            {
                while (!gone[i] && Next(pieces, gone, bands, i, letter, walls) is int next and >= 0)
                {
                    pieces[i].Take(pieces[next]);
                    bands.Add(i, pieces[i].Top, pieces[i].Bottom);
                    gone[next] = again = true;
                }
            }

            int left = 0;
            for (int i = 0; i < gone.Length; i++)
            {
                if (!gone[i])
                {
                    pieces[left++] = pieces[i];
                }
            }

            pieces.RemoveRange(left, pieces.Count - left);
        }
    }

    // The last of the pieces, which stand sorted by their left edges, that begins at a column or before it; -1 when none does.
    private static int UpTo(List<LinePiece> pieces, double column)
    {
        int from = 0, to = pieces.Count;
        while (from < to)
        {
            int middle = (from + to) / 2;
            (from, to) = pieces[middle].Left <= column ? (middle + 1, to) : (from, middle);
        }

        return from - 1;
    }

    // The piece that goes on the row of pieces[i] to its right, or -1; the pieces stand sorted by their left edges, and some are gone.
    private int Next(List<LinePiece> pieces, bool[] gone, RowBands bands, int i, float letter, bool walls)
    {
        var a = pieces[i];
        double h = a.Height, nearest = double.MaxValue;
        int next = -1;
        if (a.Turned)
        {
            return -1;
        }

        // The gap to one that fits is under ColumnGap times the height of the taller of the two.
        double reach = a.End + _options.ColumnGap * Unequal * Math.Max(h, 0.5 * letter);
        foreach (int k in bands.Between(a.Top, a.Bottom, UpTo(pieces, a.Left - 1) + 1, UpTo(pieces, reach)))
        {
            var b = pieces[k];
            if (k == i || gone[k] || b.Turned || b.Top >= a.Bottom || b.Bottom <= a.Top)
            {
                continue;
            }

            double low = Math.Min(h, b.Height), high = Math.Max(h, b.Height), gap = b.Left - a.End, hull = Math.Max(a.Bottom, b.Bottom) - Math.Min(a.Top, b.Top);
            if (gap < nearest && gap < _options.ColumnGap * high && Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top) > 0.5 * low && (gap > -0.7 * high || hull < 1.45 * high)
                && high < Unequal * Math.Max(low, 0.5 * letter) && !IsMarkBeside(a, b) && !IsBesideTwoRows(pieces, gone, bands, a, b))
            {
                (next, nearest) = (k, gap);
            }
        }

        if (next < 0)
        {
            return -1;
        }

        var c = pieces[next];
        double tall = Math.Max(h, c.Height);
        if (nearest > 2 && walls && Walled(a.End, c.Left, Math.Max(a.Top, c.Top), Math.Min(a.Bottom, c.Bottom)))
        {
            return -1;
        }

        if (nearest > _options.SpaceGap * Math.Min(tall, 1.6 * Math.Min(h, c.Height)))
        {
            double x = (a.End + c.Left) / 2.0, y = (a.Middle + c.Middle) / 2;
            int before = UpTo(pieces, x - 0.4 * tall);
            for (int band = bands.Band(y - 2.7 * tall), last = bands.Band(y + 2.7 * tall); band <= last; band++)
            {
                foreach (int k in bands.Of(band, 0, before))
                {
                    var r = pieces[k];
                    double away = Math.Abs(r.Middle - y);
                    if (r.End > x + 0.4 * tall && !gone[k] && away > 0.6 * tall && away < 2.7 * tall && r.Left < x - 0.4 * tall && r.Height > 0.5 * tall && r.Height < 2 * tall && r.Width > 6 * tall)
                    {
                        return next;                                                       // words run across this gap in the next row: it is a wide space
                    }
                }
            }

            return -1;
        }

        return next;
    }

    // A drawing of a few parts, much taller than the row of words beside it, is no part of that row.
    private static bool IsMarkBeside(LinePiece a, LinePiece b)
    {
        var (tall, low) = a.Height >= b.Height ? (a, b) : (b, a);
        return tall.Count <= 3 && low.Count >= 4 && tall.Height > 1.6 * low.Height;
    }

    // What stands beside two rows at once (a drawing, a large sign, a stroke) is no part of either: another piece over or under
    // the lower one of the two is as much beside the taller one.
    private bool IsBesideTwoRows(List<LinePiece> pieces, bool[] gone, RowBands bands, LinePiece a, LinePiece b)
    {
        var (tall, low) = a.Height >= b.Height ? (a, b) : (b, a);
        if (tall.Height < 1.3 * low.Height || low.Count < 2)
        {
            return false;
        }

        int before = UpTo(pieces, low.End);
        for (int band = bands.Band(tall.Top), last = bands.Band(tall.Bottom); band <= last; band++)
        {
            foreach (int k in bands.Of(band, 0, before))
            {
                var r = pieces[k];
                if (!gone[k] && r != tall && r != low && r.Count >= 2 && !r.Turned && Math.Min(r.End, low.End) - Math.Max(r.Left, low.Left) > 0.5 * Math.Min(r.Width, low.Width)
                    && Math.Min(r.Bottom, low.Bottom) - Math.Max(r.Top, low.Top) < 0.2 * Math.Min(r.Height, low.Height)
                    && Math.Min(r.Bottom, tall.Bottom) - Math.Max(r.Top, tall.Top) > 0.5 * r.Height)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // A stroke through two rows (a tick, a crossing out, a long tail) that touches letters of theirs holds those letters in one
    // part with it: both rows go on over that part, which is no line of its own then. The part is a line of a few parts so far, or
    // one of those too tall for a letter.
    private void GiveStrokes(List<LinePiece> lines, List<InkPart> tall)
    {
        foreach (var p in tall)
        {
            Give(new LinePiece { Left = p.Left, Top = p.Top, End = p.End, Bottom = p.Bottom, Ink = p.Ink, Count = 1 });
        }

        lines.RemoveAll(s => s.Count <= 3 && !s.Turned && s.Height > 1.6 * Letter && Give(s));

        bool Give(LinePiece s)
        {
            if (s.Width > 4 * Letter)
            {
                return false;
            }

            var rows = lines.FindAll(r => r.Count > 3 && !r.Turned && r.Height < s.Height && Math.Min(r.Bottom, s.Bottom) - Math.Max(r.Top, s.Top) > 0.6 * r.Height
                && Math.Max(r.Left, s.Left) - Math.Min(r.End, s.End) < 0.8 * Letter);
            bool letters = s.Width > 0.8 * s.Height || rows.Exists(r => Math.Min(r.End, s.End) - Math.Max(r.Left, s.Left) > 0.3 * Letter);
            if (!letters || !rows.Exists(r => rows.Exists(q => q.Top > r.Middle && r.Bottom - q.Top < 0.2 * Math.Min(r.Height, q.Height))))
            {
                return false;
            }

            foreach (var r in rows)
            {
                r.Take(s.Left, r.Top, s.End, r.Bottom, (int)((long)s.Ink * r.Height / s.Height), 1);
            }

            return true;
        }
    }

    // A mark goes to the line it stands nearest to, measured in the height of that line's letters (rows: their top and bottom).
    private static bool GiveMark(in InkPart p, List<LinePiece> lines, (int Top, int Bottom)[] rows, RowBands near)
    {
        int best = -1;
        double least = double.MaxValue, aside = 0, away = 0;
        foreach (int k in near.At(p.MiddleY))
        {
            var l = lines[k];
            var (top, bottom) = rows[k];
            double h = bottom - top, dx = Math.Max(0, Math.Max(l.Left - p.MiddleX, p.MiddleX - l.End)), dy = Math.Max(0, Math.Max(top - p.MiddleY, p.MiddleY - bottom));
            double far = dy / h + dx / h + MarkMiddle * Math.Abs(p.MiddleY - (top + bottom) / 2f) / h;
            if (far < least)
            {
                (least, best, aside, away) = (far, k, dx, dy);
            }
        }

        if (best >= 0 && aside < MarkAside * (rows[best].Bottom - rows[best].Top) && away < MarkReach * (rows[best].Bottom - rows[best].Top))
        {
            lines[best].Take(p.Left, p.Top, p.End, p.Bottom, p.Ink, 0);
            return true;
        }

        return false;
    }

    // The points on a line's row that no line took stand too far from its letters: the round zeros of a number past the first one.
    // Each goes to the nearest line, which then reaches to the next, until no more comes. Long rows of points (fields to fill in,
    // contents) are no numbers and stay out.
    private void GivePoints(ReadOnlySpan<InkPart> parts, bool[] free, List<LinePiece> lines, (int Top, int Bottom)[] rows, RowBands on)
    {
        var points = new List<InkPart>();
        for (int i = 0; i < free.Length; i++)
        {
            ref readonly var p = ref parts[i];
            if (free[i] && p.Width >= LongestPoint * p.Height && p.Height >= LongestPoint * p.Width && p.Ink > PointFill * p.Width * p.Height && Nearest(p, double.MaxValue) >= 0)
            {
                points.Add(p);
            }
        }

        points = NoRows(points);
        for (bool again = true; again;)
        {
            again = false;
            for (int i = 0; i < points.Count; i++)
            {
                var p = points[i];
                if (Nearest(p, PointReach) is int line and >= 0)
                {
                    lines[line].Take(p.Left, p.Top, p.End, p.Bottom, p.Ink, 0);
                    points.RemoveAt(i--);
                    again = true;
                }
            }
        }

        // The line on whose row a point stands that reaches nearest to it, no further off than most of the row's height; or -1.
        int Nearest(in InkPart p, double most)
        {
            int nearest = -1;
            foreach (int k in on.At(p.MiddleY))
            {
                var l = lines[k];
                var (top, bottom) = rows[k];
                double h = bottom - top, far = Math.Max(0, Math.Max(l.Left - p.End, p.Left - l.End)) / h;
                if (far < most && p.MiddleY > top && p.MiddleY < bottom && p.Height >= LeastPoint * h
                    && !(_walls.Length > 0 && far > 0 && Walled(Math.Min(l.End, p.End), Math.Max(l.Left, p.Left), top, bottom)))
                {
                    (most, nearest) = (far, k);
                }
            }

            return nearest;
        }
    }

    // The points that stand in no row of more than MostZeros of them.
    private List<InkPart> NoRows(List<InkPart> points)
    {
        points.Sort((a, b) => a.Left != b.Left ? a.Left.CompareTo(b.Left) : a.Top.CompareTo(b.Top));
        var row = new int[points.Count];                                                  // the first point of each one's row
        var count = new int[points.Count];
        row.AsSpan().Fill(-1);
        for (int i = 0; i < row.Length; i++)
        {
            row[i] = row[i] < 0 ? i : row[i];
            count[row[i]]++;
            for (int k = i + 1; k < row.Length && points[k].Left - points[i].End < Letter; k++)
            {
                if (row[k] < 0 && Math.Abs(points[i].MiddleY - points[k].MiddleY) < Math.Max(points[i].Height, points[k].Height))
                {
                    row[k] = row[i];
                    break;
                }
            }
        }

        var few = new List<InkPart>();
        for (int i = 0; i < row.Length; i++)
        {
            if (count[row[i]] <= MostZeros)
            {
                few.Add(points[i]);
            }
        }

        return few;
    }

    // A small piece that hangs at a line (the bowl of a letter under it, a lone mark) joins it.
    private void Hang(List<LinePiece> lines)
    {
        lines.Sort((a, b) => a.Width != b.Width ? a.Width.CompareTo(b.Width) : a.Top != b.Top ? a.Top.CompareTo(b.Top) : a.Left.CompareTo(b.Left));
        var gone = new HashSet<LinePiece>();
        var bands = new RowBands(_height, 2 * Letter);
        for (int k = 0; k < lines.Count; k++)
        {
            bands.Add(k, lines[k].Top, lines[k].Bottom);
        }

        foreach (var small in lines)
        {
            if (small.Count > 3 || small.Width > 2.2 * Letter || small.Height > 1.6 * Letter || small.Turned)
            {
                continue;
            }

            LinePiece? to = null;
            int most = int.MinValue, number = -1;
            foreach (int k in bands.Between(small.Top, small.Bottom))
            {
                var l = lines[k];
                int across = Math.Min(l.End, small.End) - Math.Max(l.Left, small.Left), down = Math.Min(l.Bottom, small.Bottom) - Math.Max(l.Top, small.Top);
                if (l != small && !l.Turned && down > most && l.Width > 2 * small.Width && across > 0.6 * small.Width && down > 0.18 * small.Height
                    && l.Height < 3.2 * Letter && l.Height > 0.8 * small.Height && !gone.Contains(l))
                {
                    (to, most, number) = (l, down, k);
                }
            }

            if (to is not null && Math.Max(to.Bottom, small.Bottom) - Math.Min(to.Top, small.Top) <= 1.5 * to.Height)
            {
                to.Take(small);
                bands.Add(number, to.Top, to.Bottom);
                gone.Add(small);
            }
        }

        lines.RemoveAll(gone.Contains);
    }

    // A piece that lies inside a line of about its height is part of it.
    private List<LinePiece> Inside(List<LinePiece> lines)
    {
        lines.Sort((a, b) => a.Width != b.Width ? b.Width.CompareTo(a.Width) : a.Top != b.Top ? a.Top.CompareTo(b.Top) : a.Left.CompareTo(b.Left));
        var keep = new List<LinePiece>(lines.Count);
        var bands = new RowBands(_height, 2 * Letter);
        foreach (var l in lines)
        {
            LinePiece? holds = null;
            int number = keep.Count;
            foreach (int k in bands.Between(l.Top, l.Bottom))
            {
                var m = keep[k];
                if (m.Turned == l.Turned && Math.Min(l.End, m.End) - Math.Max(l.Left, m.Left) > 0.7 * l.Width && Math.Min(l.Bottom, m.Bottom) - Math.Max(l.Top, m.Top) > 0.6 * l.Height && m.Height < 2.1 * l.Height)
                {
                    (holds, number) = (m, k);
                    break;
                }
            }

            if (holds is null)
            {
                keep.Add(l);
                bands.Add(number, l.Top, l.Bottom);
            }
            else if (Math.Max(l.Bottom, holds.Bottom) - Math.Min(l.Top, holds.Top) < 1.35 * holds.Height)
            {
                holds.Take(l);
                bands.Add(number, holds.Top, holds.Bottom);
            }
        }

        return keep;
    }

    // The boxes of the page's bar codes: FewestBars or more parts of one height on one row (which may rise or fall), most of them
    // upright bars, none a word's space from the next.
    private List<LinePiece> BarCodes()
    {
        var bars = _parts.FindAll(p => p.Height > 1.2 * Letter && p.Width < 1.2 * p.Height);
        bars.Sort((a, b) => a.Left != b.Left ? a.Left.CompareTo(b.Left) : a.Top.CompareTo(b.Top));
        var codes = new List<(LinePiece Box, InkPart Last, int Narrow)>();
        var tops = new RowBands(_height, 2 * Letter);                                      // the codes by the upper edges of their last bars
        foreach (var p in bars)
        {
            double slack = 0.1 * p.Height;
            int narrow = p.Width < 0.35 * p.Height ? 1 : 0, k = -1;
            foreach (int i in tops.Between(p.Top - slack, p.Top + slack))
            {
                var c = codes[i];
                if (Math.Abs(c.Last.Top - p.Top) <= slack && Math.Abs(c.Last.Bottom - p.Bottom) <= slack && p.Left - c.Box.End < 0.3 * p.Height)
                {
                    k = i;
                    break;
                }
            }

            tops.Add(k < 0 ? codes.Count : k, p.Top, p.Top);
            if (k < 0)
            {
                codes.Add((new LinePiece { Left = p.Left, Top = p.Top, End = p.End, Bottom = p.Bottom, Ink = p.Ink, Count = 1 }, p, narrow));
                continue;
            }

            codes[k].Box.Take(p.Left, p.Top, p.End, p.Bottom, p.Ink, 1);
            codes[k] = (codes[k].Box, p, codes[k].Narrow + narrow);
        }

        return [.. codes.Where(c => c.Box.Count >= FewestBars && c.Narrow > 0.6 * c.Box.Count).Select(c => c.Box)];
    }

    // Bars of one height side by side without the space of a word between them.
    private static bool IsBarCode(LinePiece line, ReadOnlySpan<InkPart> parts, RowBands tops)
    {
        int count = 0, bars = 0, end = int.MinValue, widest = 0;
        double sum = 0, squares = 0, h = line.Height;
        var beside = tops.Between(line.Top - 1, line.Bottom + 1);
        foreach (int k in beside)
        {
            ref readonly var p = ref parts[k];
            if (p.Left >= line.Left && p.End <= line.End && p.Top >= line.Top - 1 && p.Bottom <= line.Bottom + 1)
            {
                count++;
            }
        }

        if (count < 10 || line.Turned)
        {
            return false;
        }

        var inside = new List<InkPart>(count);
        foreach (int k in beside)
        {
            ref readonly var p = ref parts[k];
            if (p.Left >= line.Left && p.End <= line.End && p.Top >= line.Top - 1 && p.Bottom <= line.Bottom + 1 && p.Height > 0.75 * h && p.Width < 0.3 * p.Height)
            {
                inside.Add(p);
            }
        }

        inside.Sort((a, b) => a.Left.CompareTo(b.Left));
        foreach (var p in inside)
        {
            bars++;
            sum += p.Height;
            squares += (double)p.Height * p.Height;
            widest = end == int.MinValue ? 0 : Math.Max(widest, p.Left - end);
            end = Math.Max(end, p.End);
        }

        double mean = sum / Math.Max(1, bars);
        return bars > 0.6 * count && Math.Sqrt(Math.Max(0, squares / Math.Max(1, bars) - mean * mean)) < 0.08 * h && widest < 0.3 * h;
    }
}
