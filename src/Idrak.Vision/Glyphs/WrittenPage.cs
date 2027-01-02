// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>A written line of a page: its ink pieces, by whether they are letters' bodies or dots and marks once its size is known.</summary>
internal sealed class InkRow
{
    /// <summary>The pieces of ink on it.</summary>
    public required IReadOnlyList<int> Pieces { get; init; }

    /// <summary>The box around them.</summary>
    public required PixelBox Box { get; init; }
}

/// <summary>
/// A page of writing as its ink: the page upright (the skew its line segmenter measured undone), ruled lines taken out,
/// the rest in connected pieces, each piece in the line it belongs to. Boxes are in the upright page's pixels.
/// </summary>
internal sealed class WrittenPage : IDisposable
{
    private byte[] _ink;

    private WrittenPage(byte[] ink, int width, int height) => (_ink, Width, Height) = (ink, width, height);

    public int Width { get; }

    public int Height { get; }

    /// <summary>The ink, 0 to 255, row by row (longer than the page).</summary>
    public byte[] Ink => _ink;

    /// <summary>The skew undone, in degrees.</summary>
    public double Skew { get; private init; }

    /// <summary>How dark the pen is, 0 to 255.</summary>
    public byte Tone { get; private set; }

    /// <summary>The ink that counts as writing, 0 to 255.</summary>
    public byte Level { get; private set; }

    /// <summary>The pen's width, in pixels.</summary>
    public double Pen { get; private set; } = 1;

    /// <summary>How far the hand leans: how many pixels to the right its strokes run for each pixel up. The ink is held upright, each row moved by a whole number of pixels (<see cref="Shift"/>).</summary>
    public double Slant { get; private set; }

    /// <summary>How far row <paramref name="y"/> was moved to the right to take the slant out.</summary>
    public int Shift(int y) => Slant == 0 ? 0 : (int)Math.Round(Slant * (y - Height / 2.0));

    /// <summary>How many ruled lines were taken out.</summary>
    public int Rulings { get; private set; }

    public InkPieces Pieces { get; private set; } = null!;

    /// <summary>The written lines, top to bottom.</summary>
    public List<InkRow> Rows { get; private set; } = [];

    /// <summary>The page of <paramref name="image"/>, its ink in lines: <paramref name="rows"/> of them where they cannot be told apart otherwise.</summary>
    public static WrittenPage Read(ImageData image, WrittenGlyphSource.Settings own, int rows)
    {
        var segmenter = TextLineSegmenters.Get(own.Lines);
        var lines = segmenter.Find(image, new LineSegmentationOptions());
        var bands = lines.Lines;
        using var ink = InkPage.Of(image);
        using var tint = own.Ink == InkKind.Any ? null : InkPage.Of(image, InkKind.Coloured);
        byte[] upright = Upright(ink.Array, ink.Width, ink.Height, lines.Skew);
        byte[]? tinted = tint is null ? null : Upright(tint.Array, ink.Width, ink.Height, lines.Skew);
        var page = new WrittenPage(upright, ink.Width, ink.Height) { Skew = lines.Skew };
        try
        {
            page.Tone = PenTone(upright.AsSpan(0, ink.Width * ink.Height));
            byte level = (byte)Math.Clamp((int)(own.Level * page.Tone), 1, 255), strong = (byte)Math.Clamp((int)(own.Strong * page.Tone), 1, 255);
            if (own.Rulings)
            {
                page.LiftRulings(level, bands.Count > 0 ? bands.Select(l => (double)l.Height).Order().ElementAt(bands.Count / 2) : 0);

                // Borders and ruled lines stand between the lines of writing and join them: the lines are found again without them.
                if (page.Rulings > 0)
                {
                    bands = segmenter.Find(page.Clean(), new LineSegmentationOptions { MaxSkew = 0 }).Lines;
                }
            }

            page.Level = level;
            page.TakeSlant(own.Slant, level, tinted);
            page.Pieces = InkPieces.Find(page._ink.AsSpan(0, ink.Width * ink.Height), ink.Width, new PixelBox(0, 0, ink.Width, ink.Height), level);
            page.Pen = InkShapes.PenWidth(page.Pieces);
            double least = Math.Max(2, own.Speck * page.Pen * page.Pen);
            var kept = new List<int>();
            for (int p = 0; p < page.Pieces.Count; p++)
            {
                if (page.Pieces.Areas[p] >= least && page.Counts(p, strong, tinted, own.Ink))
                {
                    kept.Add(p);
                }
            }

            page.Rows = page.InRows(kept, bands, rows);
            return page;
        }
        catch
        {
            page.Dispose();
            throw;
        }
        finally
        {
            if (tinted is not null)
            {
                ArrayPool<byte>.Shared.Return(tinted);
            }
        }
    }

    // The ink as the segmenter's upright page has it: each column moved by its share of the skew, read between rows.
    private static byte[] Upright(byte[] ink, int width, int height, double skew)
    {
        byte[] upright = ArrayPool<byte>.Shared.Rent(width * height);
        if (skew == 0)
        {
            ink.AsSpan(0, width * height).CopyTo(upright);
            return upright;
        }

        double slope = PortableMath.Tan(skew * Math.PI / 180);
        HostParallel.For(height, Math.Max(1, (1 << 15) / width), (first, last) =>
        {
            for (int y = first; y < last; y++)
            {
                var row = upright.AsSpan(y * width, width);
                for (int x = 0; x < width; x++)
                {
                    double at = y + (x - width / 2.0) * slope;
                    int above = (int)Math.Floor(at);
                    int share = (int)((at - above) * 256);
                    int a = above >= 0 && above < height ? ink[above * width + x] : 0, b = above + 1 >= 0 && above + 1 < height ? ink[(above + 1) * width + x] : 0;
                    row[x] = (byte)((a * (256 - share) + b * share + 128) >> 8);
                }
            }
        });
        return upright;
    }

    // The page's ink as an image, dark on white.
    private ImageData Clean()
    {
        var plane = new byte[Width * Height];
        for (int i = 0; i < plane.Length; i++)
        {
            plane[i] = (byte)(255 - _ink[i]);
        }

        return new ImageData([plane], Height, Width, InkLevels);
    }

    private static readonly float[] InkLevels = [.. Enumerable.Range(0, 256).Select(v => v / 255f)];

    // The hand's slant taken out: measured where none is given (NaN), and left where it is small.
    private void TakeSlant(float given, byte level, byte[]? tint)
    {
        double slant = float.IsNaN(given) ? Lean(level) : given;
        if (Math.Abs(slant) < (float.IsNaN(given) ? 0.08 : 0.001))
        {
            return;
        }

        Slant = slant;
        Moved(_ink);
        if (tint is not null)
        {
            Moved(tint);
        }

        // Each row moved; what leaves the page at a side was a margin's width from it at the least, or is lost.
        void Moved(byte[] plane) => HostParallel.For(Height, Math.Max(1, (1 << 16) / Width), (first, last) =>
        {
            for (int y = first; y < last; y++)
            {
                int by = Math.Clamp(Shift(y), -Width, Width);
                var row = plane.AsSpan(y * Width, Width);
                if (by > 0)
                {
                    row[..^by].CopyTo(row[by..]);
                    row[..by].Clear();
                }
                else if (by < 0)
                {
                    row[-by..].CopyTo(row);
                    row[^-by..].Clear();
                }
            }
        });
    }

    // How far the strokes lean: the lean at which the ink, its rows moved back by it, stands in the fewest columns (the sum
    // of the columns' squares is greatest: upright strokes pile up), each piece taller than most for itself: dots and marks,
    // which lean their own way, do not count.
    private double Lean(byte level)
    {
        const int Steps = 14;
        const double Step = 0.05;
        var pieces = InkPieces.Find(_ink.AsSpan(0, Width * Height), Width, new PixelBox(0, 0, Width, Height), level);
        if (pieces.Count == 0)
        {
            return 0;
        }

        // Tall against the pieces half of the ink is in.
        var byHeight = Enumerable.Range(0, pieces.Count).OrderBy(p => pieces.Boxes[p].Height).ToList();
        long half = pieces.Areas.Sum(a => (long)a) / 2;
        int middle = 0;
        while (middle < byHeight.Count - 1 && (half -= pieces.Areas[byHeight[middle]]) > 0)
        {
            middle++;
        }

        double tall = 0.6 * pieces.Boxes[byHeight[middle]].Height;
        var counted = byHeight.Where(p => pieces.Boxes[p].Height >= tall && pieces.Boxes[p].Height < Height / 2).ToList();
        if (counted.Count == 0)
        {
            return 0;
        }

        var scores = new double[2 * Steps + 1];
        int widest = counted.Max(p => pieces.Boxes[p].Width + 2 * pieces.Boxes[p].Height) + 4;
        HostParallel.For(scores.Length, 1, (first, last) =>
        {
            int[] columns = ArrayPool<int>.Shared.Rent(widest);
            try
            {
                for (int k = first; k < last; k++)
                {
                    double lean = (k - Steps) * Step, sum = 0;
                    foreach (int p in counted)
                    {
                        // Each run adds one to its columns: kept as where counts rise and fall.
                        var box = pieces.Boxes[p];
                        var steps = columns.AsSpan(0, box.Width + 2 * box.Height + 4);
                        steps.Clear();
                        foreach (var run in pieces.Runs(p))
                        {
                            int by = box.Height + (int)Math.Round(lean * (run.Y - box.Y - box.Height / 2.0)) - box.X;
                            steps[run.X0 + by]++;
                            steps[run.X1 + by]--;
                        }

                        long count = 0;
                        foreach (int step in steps)
                        {
                            count += step;
                            sum += count * count;
                        }
                    }

                    scores[k] = sum;
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(columns);
            }
        });

        int best = Steps;
        for (int k = 0; k < scores.Length; k++)
        {
            best = scores[k] > scores[best] ? k : best;
        }

        // Upright writing piles up nearly as well a little to each side: a lean is one only when it is clearly better.
        return scores[best] > 1.04 * scores[Steps] ? (best - Steps) * Step : 0;
    }

    /// <summary>A plane of the image given, made upright as the page is (the straightened page the boxes are in).</summary>
    public ImageData Straight(ImageData image)
    {
        if (Skew == 0)
        {
            return image;
        }

        int channels = image.Channels >= 3 ? 3 : 1;
        var planes = InkPage.Planes(image, channels, out var rented);
        var output = new byte[channels][];
        for (int c = 0; c < channels; c++)
        {
            byte[] own = planes[c].ToArray(), paper = own;
            for (int i = 0; i < own.Length; i++)
            {
                paper[i] = (byte)(255 - own[i]);                               // what comes in from outside is white
            }

            byte[] upright = Upright(paper, image.Width, image.Height, Skew);
            output[c] = new byte[own.Length];
            for (int i = 0; i < own.Length; i++)
            {
                output[c][i] = (byte)(255 - upright[i]);
            }

            ArrayPool<byte>.Shared.Return(upright);
        }

        rented.ForEach(plane => ArrayPool<byte>.Shared.Return(plane));
        var levels = new float[256];
        for (int k = 0; k < 256; k++)
        {
            levels[k] = k / 255f;
        }

        return new ImageData(output, image.Height, image.Width, levels);
    }

    // How dark the pen is: the level a tenth of the ink is over (ink being whatever is a fifth of black or more).
    private static byte PenTone(ReadOnlySpan<byte> ink)
    {
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        foreach (byte v in ink)
        {
            histogram[v]++;
        }

        long total = 0;
        for (int v = 50; v < 256; v++)
        {
            total += histogram[v];
        }

        long above = total / 10;
        int level = 255;
        while (level > 50 && (above -= histogram[level]) >= 0)
        {
            level--;
        }

        return (byte)Math.Max(48, level);
    }

    /// <summary>The darkest that some pieces' ink gets (a line's, which may be fainter than the others), 0 to 255: what a fiftieth of it is over.</summary>
    public byte DarkestOf(IEnumerable<int> pieces)
    {
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        long total = 0;
        foreach (int p in pieces)
        {
            foreach (var run in Pieces.Runs(p))
            {
                foreach (byte v in _ink.AsSpan(run.Y * Width + run.X0, run.Length))
                {
                    histogram[v]++;
                    total++;
                }
            }
        }

        long above = total / 50;
        int level = 255;
        while (level > 0 && (above -= histogram[level]) >= 0)
        {
            level--;
        }

        return (byte)Math.Clamp(level, 24, 255);
    }

    // Whether a piece is writing: dark enough somewhere, and of the ink asked for by most of its dark pixels.
    private bool Counts(int piece, byte strong, byte[]? tint, InkKind kind)
    {
        int dark = 0, coloured = 0;
        foreach (var run in Pieces.Runs(piece))
        {
            for (int i = run.Y * Width + run.X0, end = i + run.Length; i < end; i++)
            {
                if (_ink[i] >= strong)
                {
                    dark++;
                    coloured += tint is not null && 2 * tint[i] >= _ink[i] ? 1 : 0;
                }
            }
        }

        return dark > 0 && (tint is null || 2 * coloured > dark == (kind == InkKind.Coloured));
    }

    // Ruled lines and a table's borders: straight runs far longer than any stroke, thin, taken out where no stroke
    // passes through them (a SheetGuide follows a line that is not quite straight).
    private void LiftRulings(byte level, double lineHeight)
    {
        // Borders may have joined several lines into one: no line is taken taller than 2.5 times the pieces half of the
        // ink is in, those that reach over much of the page (the borders) left out.
        var pieces = InkPieces.Find(_ink.AsSpan(0, Width * Height), Width, new PixelBox(0, 0, Width, Height), level);
        var letters = Enumerable.Range(0, pieces.Count).Where(p => pieces.Boxes[p].Height < Height / 3 && pieces.Boxes[p].Width < Width / 2).OrderBy(p => pieces.Boxes[p].Height).ToList();
        long half = letters.Sum(p => (long)pieces.Areas[p]) / 2;
        foreach (int p in letters)
        {
            if ((half -= pieces.Areas[p]) <= 0)
            {
                lineHeight = Math.Min(lineHeight, 2.5 * pieces.Boxes[p].Height);
                break;
            }
        }

        int across = Math.Max(80, Math.Max((int)(4 * lineHeight), Width / 10)), down = Math.Max(80, Math.Max((int)(2.2 * lineHeight), Height / 20));
        var found = new List<SheetGuide>();
        const double Loose = 3;
        const int Piece = 12;

        // Across: long runs row by row, those on touching rows one line.
        var open = new List<(int X0, int X1, int Top, int Bottom)>();
        for (int y = 0; y <= Height; y++)
        {
            var row = y < Height ? _ink.AsSpan(y * Width, Width) : default;
            var runs = new List<(int X0, int X1)>();
            for (int x = 0; x < row.Length;)
            {
                if (row[x] < level)
                {
                    x++;
                    continue;
                }

                int start = x, end = x;
                while (x < row.Length && (row[x] >= level || x - end <= 2))
                {
                    end = row[x] >= level ? x : end;
                    x++;
                }

                if (end + 1 - start >= across)
                {
                    runs.Add((start, end + 1));
                }
            }

            for (int i = open.Count - 1; i >= 0; i--)
            {
                var line = open[i];
                int k = runs.FindIndex(r => r.X0 < line.X1 + 8 && r.X1 > line.X0 - 8);
                if (k >= 0)
                {
                    open[i] = (Math.Min(line.X0, runs[k].X0), Math.Max(line.X1, runs[k].X1), line.Top, y + 1);
                    runs.RemoveAt(k);
                    continue;
                }

                if (y > line.Bottom + 1)
                {
                    Close(GuideKind.Across, line.X0, line.X1, line.Top, line.Bottom);
                    open.RemoveAt(i);
                }
            }

            open.AddRange(runs.Select(r => (r.X0, r.X1, y, y + 1)));
        }

        foreach (var line in open)
        {
            Close(GuideKind.Across, line.X0, line.X1, line.Top, line.Bottom);
        }

        // Down: each column's run so far, kept row by row.
        var length = new int[Width];
        var ended = new List<(int X, int Y0, int Y1)>();
        for (int y = 0; y <= Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                if (y < Height && _ink[y * Width + x] >= level)
                {
                    length[x]++;
                }
                else
                {
                    if (length[x] >= down)
                    {
                        ended.Add((x, y - length[x], y));
                    }

                    length[x] = 0;
                }
            }
        }

        ended.Sort();
        for (int i = 0; i < ended.Count;)
        {
            var (x0, top, bottom) = ended[i];
            int x1 = x0 + 1;
            for (i++; i < ended.Count && ended[i].X <= x1 && ended[i].Y0 < bottom && ended[i].Y1 > top; i++)
            {
                (x1, top, bottom) = (ended[i].X + 1, Math.Min(top, ended[i].Y0), Math.Max(bottom, ended[i].Y1));
            }

            Close(GuideKind.Down, top, bottom, x0, x1);
        }

        Rulings = found.Count;
        if (found.Count == 0)
        {
            return;
        }

        byte[] raw = ArrayPool<byte>.Shared.Rent(Width * Height);
        try
        {
            // Measured on the page as it is, taken out where nothing is written on them, then where something is.
            var tones = new InkTones(PenTone(_ink.AsSpan(0, Width * Height)), level, InkShapes.PenWidth(pieces, letters.Contains));
            _ink.AsSpan(0, Width * Height).CopyTo(raw);
            found.ForEach(line => line.Measure(raw, tones));
            found.ForEach(line => line.LiftBare(_ink, tones));
            _ink.AsSpan(0, Width * Height).CopyTo(raw);
            found.ForEach(line => line.LiftCovered(raw, _ink, tones));
        }
        finally
        {
            found.ForEach(line => line.Dispose());
            ArrayPool<byte>.Shared.Return(raw);
        }

        void Close(GuideKind kind, int from, int to, int first, int last)
        {
            // No thicker than a line is: a filled bar or a picture is not one.
            if (last - first <= Math.Max(8, 0.02 * (to - from) + 4))
            {
                double middle = (first + last) / 2.0;
                var line = new SheetGuide(kind, kind == GuideKind.Down, (last - first) / 2.0, Loose, Piece, 0, Width, Height);
                line.Add(from - 1, middle, to + 1, middle);
                found.Add(line);
            }
        }
    }

    // The pieces in lines: the segmenter's bands, a band that holds several lines divided until there are as many as the
    // text has; dots and marks go with the letter they are nearest to.
    private List<InkRow> InRows(List<int> pieces, IReadOnlyList<PageLine> bands, int rows)
    {
        if (pieces.Count == 0)
        {
            return [];
        }

        // Each band's middle rows (its padding left out), by the pieces that lie in it.
        double[] heights = [.. pieces.Select(p => (double)Pieces.Boxes[p].Height).Order()];
        double tall = heights[(int)(0.8 * (heights.Length - 1))];
        var large = pieces.Where(p => Pieces.Boxes[p].Height >= 0.4 * tall).ToList();
        double Middle(int p) => Pieces.Boxes[p].Y + Pieces.Boxes[p].Height / 2.0;
        var groups = new List<List<int>>();
        foreach (var band in bands)
        {
            var inside = large.Where(p => Middle(p) >= band.Y && Middle(p) < band.Y + band.Height).ToList();
            if (inside.Count > 0)
            {
                groups.Add(inside);
            }

            large.RemoveAll(inside.Contains);
        }

        if (groups.Count == 0)
        {
            groups.Add([.. pieces]);
            large.Clear();
        }

        var whole = new HashSet<List<int>>();
        while (groups.Count < rows)
        {
            // The band whose pieces stand furthest apart up and down, against a line's height, is divided in two, where
            // the two stand over each other: one line's tall and low letters stand side by side.
            int worst = -1;
            double most = 1.35 * tall;
            for (int g = 0; g < groups.Count; g++)
            {
                double spread = groups[g].Max(p => Pieces.Boxes[p].Bottom) - groups[g].Min(p => Pieces.Boxes[p].Y);
                if (spread > most && groups[g].Count > 1 && !whole.Contains(groups[g]))
                {
                    (worst, most) = (g, spread);
                }
            }

            if (worst < 0)
            {
                break;
            }

            var (upper, lower) = Divided(groups[worst], Middle);
            if (lower.Count == 0 || !Stacked(upper, lower))
            {
                whole.Add(groups[worst]);
                continue;
            }

            groups[worst] = upper;
            groups.Insert(worst + 1, lower);
        }

        // Every other piece with the line of the nearest piece, the largest first so that a low letter's body goes before
        // its dots: above or below it counts less than beside it, and out of the height a line's letters stand in counts more.
        var heightOf = groups.Select(g => (Top: Median(g, p => Pieces.Boxes[p].Y), Bottom: Median(g, p => Pieces.Boxes[p].Bottom))).ToList();
        foreach (int p in pieces.Except(groups.SelectMany(g => g)).OrderByDescending(p => Pieces.Areas[p]).ThenBy(p => p).ToList())
        {
            var box = Pieces.Boxes[p];
            int best = 0;
            double nearest = double.MaxValue;
            for (int g = 0; g < groups.Count; g++)
            {
                double off = Math.Max(0, Math.Max(heightOf[g].Top - Middle(p), Middle(p) - heightOf[g].Bottom));
                if (off >= nearest)
                {
                    continue;
                }

                foreach (int q in groups[g])
                {
                    var other = Pieces.Boxes[q];
                    double dx = Math.Max(0, Math.Max(box.X, other.X) - Math.Min(box.Right, other.Right)), dy = Math.Max(0, Math.Max(box.Y, other.Y) - Math.Min(box.Bottom, other.Bottom));
                    double apart = 2 * dx + dy + off;
                    if (apart < nearest)
                    {
                        (best, nearest) = (g, apart);
                    }
                }
            }

            groups[best].Add(p);
        }

        static double Median(List<int> group, Func<int, int> of) => group.Select(of).Order().ElementAt(group.Count / 2);

        return [.. groups.Select(g => new InkRow { Pieces = [.. g.Order()], Box = g.Select(p => Pieces.Boxes[p]).Aggregate((a, b) => a.Union(b)) }).OrderBy(r => r.Pieces.Average(Middle))];
    }

    // Whether two groups of pieces stand over each other: they share a good part of the shorter one's columns.
    private bool Stacked(List<int> upper, List<int> lower)
    {
        var above = Columns(upper);
        var below = Columns(lower);
        int both = 0, a = 0, b = 0;
        for (int x = 0; x < Width; x++)
        {
            (both, a, b) = (both + (above[x] && below[x] ? 1 : 0), a + (above[x] ? 1 : 0), b + (below[x] ? 1 : 0));
        }

        return both >= 0.5 * Math.Min(a, b);

        bool[] Columns(List<int> pieces)
        {
            var covered = new bool[Width];
            foreach (int p in pieces)
            {
                covered.AsSpan(Pieces.Boxes[p].X, Pieces.Boxes[p].Width).Fill(true);
            }

            return covered;
        }
    }

    // Pieces in an upper and a lower line, by the two middles that hold them closest (each weighed by its ink).
    private (List<int> Upper, List<int> Lower) Divided(List<int> pieces, Func<int, double> middle)
    {
        double a = pieces.Min(middle), b = pieces.Max(middle);
        for (int round = 0; round < 32; round++)
        {
            double sumA = 0, countA = 0, sumB = 0, countB = 0, between = (a + b) / 2;
            foreach (int p in pieces)
            {
                double m = middle(p), w = Pieces.Areas[p];
                if (m <= between)
                {
                    (sumA, countA) = (sumA + w * m, countA + w);
                }
                else
                {
                    (sumB, countB) = (sumB + w * m, countB + w);
                }
            }

            if (countA == 0 || countB == 0)
            {
                break;
            }

            var next = (sumA / countA, sumB / countB);
            if (next == (a, b))
            {
                break;
            }

            (a, b) = next;
        }

        double line = (a + b) / 2;
        return ([.. pieces.Where(p => middle(p) <= line)], [.. pieces.Where(p => middle(p) > line)]);
    }

    public void Dispose()
    {
        if (_ink.Length > 0)
        {
            ArrayPool<byte>.Shared.Return(_ink);
            _ink = [];
        }
    }
}
