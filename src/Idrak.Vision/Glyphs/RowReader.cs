// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision;

/// <summary>A letter of the known text found in a line's ink.</summary>
internal sealed class ReadLetter
{
    /// <summary>Which of its row's letters it is.</summary>
    public required int Index { get; init; }

    /// <summary>Where its body starts and ends across the page, in pixels.</summary>
    public required int X0 { get; set; }

    /// <inheritdoc cref="X0"/>
    public required int X1 { get; set; }

    /// <summary>Its body's ink.</summary>
    public required List<InkRun> Body { get; init; }

    /// <summary>Its dots and strokes apart from the body: pieces of the page.</summary>
    public List<int> Dots { get; } = [];

    /// <summary>The pieces of each of its marks.</summary>
    public required List<int>[] Marks { get; init; }

    /// <summary>How sure each mark is, 0 to 1: how near it is to where it should stand, and how much it looks like itself.</summary>
    public double[] Sure => _sure ??= new double[Marks.Length];

    private double[]? _sure;

    /// <summary>How much its ink looks like the letter it is taken for, and like the page's other letters, 0 to 1.</summary>
    public double Likeness { get; set; }

    /// <inheritdoc cref="Likeness"/>
    public double Others { get; set; }

    /// <summary>The share of the page's other letters it looks less like than the one it is taken for.</summary>
    public double Rank { get; set; }

    /// <summary>How sure the letters around it in its line are, 0 to 1: in a row matched in order, a letter between two right ones is right.</summary>
    public double Around { get; set; }

    /// <summary>How clean its cuts, dots and pieces are, 0 to 1.</summary>
    public double Quality { get; set; } = 1;

    public string? Doubt { get; set; }

    /// <summary>Whether a dot or stroke of its own was not found: neither apart from its body nor run together with it.</summary>
    public bool Bare { get; set; }

    /// <summary>How many of its own dots and strokes stand apart from its body, of those it should have; null where that is not known.</summary>
    public int? Loose { get; set; }

    /// <summary>How many it should have; null where that is not known.</summary>
    public int? Parts { get; set; }

    /// <summary>Whether it was cut from joined ink.</summary>
    public bool Cut { get; init; }

    /// <summary>The ink it was found in: its own, or the joined letters it was cut from.</summary>
    public required PixelBox Region { get; init; }

    public void Mind(double quality, string doubt)
    {
        Quality *= quality;
        Doubt ??= doubt;
    }
}

/// <summary>
/// One line of a page's known text read off the line's ink: the size and the line it is written on are fitted, the text's
/// letters are matched with the pieces of ink in order (one to one, several pieces to a letter, or joined letters to a
/// piece) at the least cost of what does not agree (width, height, shape, gaps), joined letters are cut where the stroke
/// between them is thinnest and both sides look most like what they should be, and the dots and marks go to the letters
/// whose place for them they are nearest to. A word may be stretched: the stroke that joins two letters drawn out, as typed
/// and printed lines are filled with. What such a stroke is longer than a join needs is passed over where the text's letters
/// do not reach that far, and belongs to neither letter.
/// </summary>
internal sealed class RowReader(WrittenPage page, WrittenRow row, InkRow ink, bool cutting)
{
    // What does not agree, in one measure: a letter that looks nothing like its ink costs about 1.
    private const double SkipLetter = 1.3, SkipSmall = 0.35, Touching = 0.4, BrokenJoin = 0.3, AcrossSpace = 0.3;
    private const int MostItems = 4, MostTouching = 3;

    // A level stroke with nothing else over or under it is one that may have been drawn out from this length on, in ems: what
    // it is longer than LeastJoin may be passed over.
    private const double LeastLevel = 0.2, LeastJoin = 0.12;

    // What passing over a drawn-out stroke costs, and for each em of it.
    private const double PassedOver = 0.04, PassedEach = 0.03;

    // A piece of ink letters are matched with: one body, or dots that stand by themselves. Level: its strokes that may have
    // been drawn out, by columns of the page.
    private sealed record Item(int[] Pieces, PixelBox Box, bool Small, IReadOnlyList<(int X0, int X1)> Level);

    private readonly record struct Match(int Letter, int Letters, int Item, int Items, double Cost);

    private LetterShape?[] _shapes = [];
    private double[] _at = [];
    private IReadOnlyList<LetterPart?>[] _marks = [];
    private bool _parts;
    private List<Item> _items = [];
    private List<int> _small = [];                                             // dots and marks over and under the bodies
    private List<Match> _matches = [];
    private Dictionary<(int, int, int, int), float[]> _grids = [];
    private bool _held;                                                        // the size is the page's: the letters change the line alone

    /// <summary>The size it is written at, in pixels an em.</summary>
    public double Size { get; private set; }

    /// <summary>The line it is written on.</summary>
    public WritingLine Line { get; private set; }

    public WrittenRow Row => row;

    public InkRow Ink => ink;

    /// <summary>What did not agree, a letter: 0 for a perfect match, about 1 for ink of something else.</summary>
    public double Cost { get; private set; }

    /// <summary>The letters found, by <see cref="ReadLetter.Index"/> (null: not found, <see cref="Why"/>).</summary>
    public ReadLetter?[] Found { get; private set; } = [];

    /// <summary>Why a letter was not found.</summary>
    public string?[] Why { get; private set; } = [];

    /// <summary>What the letters look like and where they stand along the row; <paramref name="parts"/>: their dots and marks are known too (a reference font's are).</summary>
    public void Expect(LetterShape?[] shapes, double[] at, IReadOnlyList<LetterPart?>[] marks, bool parts) => (_shapes, _at, _marks, _parts) = (shapes, at, marks, parts);

    /// <summary>Fits the size (around <paramref name="size"/>) and the line by where the row's ink is up and down, then matches the letters; then both again from what was matched.</summary>
    public void Fit(double size)
    {
        Size = size;
        FitProfile(size);
        Arrange();
        Align();
        for (int round = 0; round < 2; round++)
        {
            Refit(size);
            Arrange();
            Align();
        }
    }

    /// <summary>What other letters in the places of the row's own would cost (<see cref="Cost"/>), at the size and line fitted; what was matched stays.</summary>
    public double CostOf(ReferenceRow other)
    {
        var (shapes, at, marks, matches, cost) = (_shapes, _at, _marks, _matches, Cost);
        (_shapes, _at, _marks) = (other.Shapes, other.At, other.Marks);
        Align();
        double theirs = Cost;
        (_shapes, _at, _marks, _matches, Cost) = (shapes, at, marks, matches, cost);
        return theirs;
    }

    /// <summary>Takes <paramref name="size"/> for the size the line is written at, whatever its own letters say of it.</summary>
    public void Hold(double size)
    {
        bool other = Math.Abs(Math.Log(size / Size)) > 0.03;
        (Size, _held) = (size, true);
        if (other)
        {
            Fit(size);
        }
    }

    /// <summary>The size the line's own letters and words say, and how many say it; the one fitted where none do.</summary>
    public (double Size, int Of) OwnSize() => Ratios() is { Count: > 0 } ratios ? (InkShapes.Median([.. ratios]), ratios.Count) : (Size, 0);

    /// <summary>Matches the letters again, at the size and line already fitted.</summary>
    public void Again()
    {
        Refit(Size);
        Arrange();
        Align();
    }

    // The size and line at which the ink's rows look most like the text's: how much ink each height above the line has.
    private void FitProfile(double size)
    {
        var rows = new double[ink.Box.Height + 1];                             // the ink above each row of the box
        foreach (int p in ink.Pieces)
        {
            foreach (var run in page.Pieces.Runs(p))
            {
                rows[run.Y - ink.Box.Y + 1] += run.Length;
            }
        }

        for (int y = 1; y < rows.Length; y++)
        {
            rows[y] += rows[y - 1];
        }

        var expected = new double[LetterGrid.Rows];
        for (int i = 0; i < _shapes.Length; i++)
        {
            if (_shapes[i] is { } shape)
            {
                for (int r = 0; r < LetterGrid.Rows; r++)
                {
                    float sum = 0;
                    foreach (float v in shape.Grid.AsSpan(r * LetterGrid.Columns, LetterGrid.Columns))
                    {
                        sum += v;
                    }

                    expected[r] += sum / LetterGrid.Columns * shape.Width;
                }

                // Its dots and marks, about two thirds of their boxes ink.
                foreach (var part in shape.Parts.Concat(_marks[i].OfType<LetterPart>()))
                {
                    double upper = (LetterGrid.Top - part.Y - part.Height / 2) / LetterGrid.RowHeight, lower = upper + part.Height / LetterGrid.RowHeight;
                    for (int r = Math.Max(0, (int)upper); r < Math.Min(LetterGrid.Rows, lower); r++)
                    {
                        expected[r] += 0.65 * part.Width * (Math.Min(lower, r + 1) - Math.Max(upper, r));
                    }
                }
            }
        }

        if (expected.Sum() <= 0)
        {
            // Nothing is known of the letters: they stand on the line, half of the ink's pieces at least.
            double[] feet = [.. ink.Pieces.Where(p => page.Pieces.Boxes[p].Width > 0.4 * size || page.Pieces.Boxes[p].Height > 0.3 * size).Select(p => (double)page.Pieces.Boxes[p].Bottom).Order()];
            Line = new WritingLine(feet.Length > 0 ? feet[feet.Length / 2] : ink.Box.Bottom, 0);
            return;
        }

        double Above(double y)
        {
            double at = Math.Clamp(y - ink.Box.Y, 0, rows.Length - 1);
            int k = Math.Min(rows.Length - 2, (int)at);
            return k < 0 ? 0 : rows[k] + (rows[k + 1] - rows[k]) * (at - k);
        }

        double best = double.MinValue, foot = ink.Box.Bottom, chosen = size;
        Span<double> seen = stackalloc double[LetterGrid.Rows];
        double step = Math.Max(1, size / 50);
        for (int k = _held ? 0 : -6; k <= (_held ? 0 : 6); k++)
        {
            double s = size * PortableMath.Pow(1.05, k);
            for (double line = ink.Box.Y; line <= ink.Box.Bottom + 0.1 * s; line += step)
            {
                double top = line - LetterGrid.Top * s, height = LetterGrid.RowHeight * s, before = Above(top);
                for (int r = 0; r < seen.Length; r++)
                {
                    double next = Above(top + (r + 1) * height);
                    (seen[r], before) = (next - before, next);
                }

                double score = Correlation(seen, expected) - 0.02 * Math.Abs(k);
                if (score > best)
                {
                    (best, foot, chosen) = (score, line, s);
                }
            }
        }

        (Size, Line) = (chosen, new WritingLine(foot, 0));
    }

    private static double Correlation(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double ma = 0, mb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            (ma, mb) = (ma + a[i], mb + b[i]);
        }

        (ma, mb) = (ma / a.Length, mb / b.Length);
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double x = a[i] - ma, y = b[i] - mb;
            (ab, aa, bb) = (ab + x * y, aa + x * x, bb + y * y);
        }

        return aa > 0 && bb > 0 ? ab / Math.Sqrt(aa * bb) : 0;
    }

    // The size and the line again, from the letters matched: how tall they are, and where each says its line is.
    private void Refit(double size)
    {
        var at = new List<(double X, double Y)>();
        if (!_held && Ratios() is { Count: >= 3 } ratios)
        {
            // Between what the letters say and what the page does: a line of few letters says little.
            double own = InkShapes.Median([.. ratios]), weight = ratios.Count / (ratios.Count + 4.0);
            Size = Math.Clamp(PortableMath.Exp(weight * Math.Log(own) + (1 - weight) * Math.Log(size)), 0.7 * size, 1.4 * size);
        }

        foreach (var m in _matches)
        {
            var (top, bottom, _) = Expected(m.Letter, m.Letters);
            if (m.Cost <= 0.9 * m.Letters && top - bottom > 0.2)
            {
                var box = Box(m.Item, m.Items);
                at.Add((box.X + box.Width / 2.0, (box.Bottom + bottom * Size + box.Y + top * Size) / 2));
            }
        }

        if (at.Count == 0)
        {
            return;
        }

        // The slope most pairs of letters agree on, then the middle of what is left.
        double slope = 0;
        if (at.Count >= 4)
        {
            var slopes = new List<double>();
            for (int i = 0; i < at.Count; i++)
            {
                for (int j = i + 1; j < at.Count; j++)
                {
                    if (Math.Abs(at[j].X - at[i].X) > 2 * Size)
                    {
                        slopes.Add((at[j].Y - at[i].Y) / (at[j].X - at[i].X));
                    }
                }
            }

            slope = slopes.Count >= 3 ? Math.Clamp(InkShapes.Median([.. slopes]), -0.1, 0.1) : 0;
        }

        // The page lies straight already: a line runs up or down only where that makes its letters stand clearly better on it.
        var (level, off) = Middle(at, 0);
        var (tilted, less) = Middle(at, slope);
        Line = less < 0.7 * off && off > 0.02 * Size ? new WritingLine(tilted, slope) : new WritingLine(level, 0);
    }

    // What size each matched letter or word says the line is written at: how tall it is against how tall it should be.
    private List<double> Ratios()
    {
        var ratios = new List<double>();
        foreach (var m in _matches)
        {
            var (top, bottom, _) = Expected(m.Letter, m.Letters);
            if (m.Cost <= 0.9 * m.Letters && top - bottom > 0.3)
            {
                ratios.Add(Box(m.Item, m.Items).Height / (top - bottom));
            }
        }

        return ratios;
    }

    // The middle of where the letters say the line is at a slope, and how far they are from it (their middle distance).
    private static (double At, double Off) Middle(List<(double X, double Y)> at, double slope)
    {
        double middle = InkShapes.Median([.. at.Select(p => p.Y - slope * p.X)]);
        return (middle, InkShapes.Median([.. at.Select(p => Math.Abs(p.Y - slope * p.X - middle))]));
    }

    // The pieces as items left to right: a body each, dots over and under a body apart, dots by themselves together when
    // they stand over each other.
    private void Arrange()
    {
        var boxes = page.Pieces.Boxes;
        var large = new List<int>();
        var small = new List<int>();
        var (highest, lowest) = Reach();
        foreach (int p in ink.Pieces)
        {
            double foot = Line.Row(boxes[p].X + boxes[p].Width / 2.0);
            if ((foot - boxes[p].Bottom) / Size > highest || (foot - boxes[p].Y) / Size < lowest)
            {
                continue;                                                      // over or under all of the line: a bit of another's
            }

            (LetterShape.IsSmall(boxes[p].Width / Size, (foot - boxes[p].Y) / Size, (foot - boxes[p].Bottom) / Size) ? small : large).Add(p);
        }

        _small = [];
        double near = 0.08 * Size;
        var alone = new List<List<int>>();
        foreach (int p in small)
        {
            double middle = boxes[p].X + boxes[p].Width / 2.0;
            if (large.Any(q => middle > boxes[q].X - near && middle < boxes[q].Right + near && (boxes[q].Bottom - boxes[p].Bottom > 0.12 * Size || boxes[p].Y - boxes[q].Y > 0.12 * Size)))
            {
                _small.Add(p);
                continue;
            }

            var with = alone.Find(g => g.Any(q => Math.Min(boxes[q].Right, boxes[p].Right) - Math.Max(boxes[q].X, boxes[p].X) >= 0.4 * Math.Min(boxes[q].Width, boxes[p].Width)));
            if (with is null)
            {
                alone.Add([p]);
            }
            else
            {
                with.Add(p);
            }
        }

        // Of a small letter with its dots, the dots go with the others; pieces about as large (a colon's) stay together.
        foreach (var group in alone)
        {
            int most = group.Max(p => page.Pieces.Areas[p]);
            _small.AddRange(group.Where(p => 2 * page.Pieces.Areas[p] < most));
            group.RemoveAll(p => 2 * page.Pieces.Areas[p] < most);
        }

        _items = [.. large.Select(p => new Item([p], boxes[p], false, Level(p))).Concat(alone.Select(g => new Item([.. g], g.Select(p => boxes[p]).Aggregate((a, b) => a.Union(b)), true, [])))
            .OrderBy(i => i.Box.X + i.Box.Width / 2.0).ThenBy(i => i.Box.X)];
        _grids = [];
    }

    // Between which heights, in ems, the row's letters, dots and marks stand, with a little to spare; all of them where a
    // letter's shape is not known.
    private (double Highest, double Lowest) Reach()
    {
        const double Spare = 0.12;
        double highest = double.MinValue, lowest = double.MaxValue;
        for (int i = 0; i < _shapes.Length; i++)
        {
            if (_shapes[i] is not { } shape || !_parts)
            {
                return (double.MaxValue, double.MinValue);
            }

            (highest, lowest) = (Math.Max(highest, shape.Top), Math.Min(lowest, shape.Bottom));
            foreach (var part in shape.Parts.Concat(_marks[i].OfType<LetterPart>()))
            {
                (highest, lowest) = (Math.Max(highest, part.Y + part.Height / 2), Math.Min(lowest, part.Y - part.Height / 2));
            }
        }

        return (highest + Spare, lowest - Spare);
    }

    // A piece's level strokes.
    private List<(int X0, int X1)> Level(int piece)
    {
        var box = page.Pieces.Boxes[piece];
        if (box.Width < LeastLevel * Size)
        {
            return [];
        }

        var thick = new int[box.Width];
        var strokes = new int[box.Width];
        var middle = new double[box.Width];
        var last = new int[box.Width];                                         // the row each column's ink was last met in
        foreach (var run in page.Pieces.Runs(piece))
        {
            for (int x = run.X0 - box.X; x < run.X1 - box.X; x++)
            {
                strokes[x] += thick[x] == 0 || last[x] != run.Y - 1 ? 1 : 0;
                thick[x]++;
                middle[x] += run.Y + 0.5;
                last[x] = run.Y;
            }
        }

        for (int x = 0; x < middle.Length; x++)
        {
            middle[x] = thick[x] > 0 ? middle[x] / thick[x] : 0;
        }

        return Level(thick, strokes, middle, box.X);
    }

    // The runs of columns with one stroke alone in them, no thicker than the pen and at one height, long enough to have been
    // drawn out. Heights in pixels, up or down.
    private List<(int X0, int X1)> Level(int[] thick, int[] strokes, double[] middle, int left)
    {
        var level = new List<(int, int)>();
        double most = 1.6 * Math.Max(1, page.Pen), off = Math.Max(0.75, 0.3 * page.Pen);
        for (int x = 0; x < thick.Length;)
        {
            if (strokes[x] != 1 || thick[x] > most)
            {
                x++;
                continue;
            }

            int start = x;
            double sum = 0;
            while (x < thick.Length && strokes[x] == 1 && thick[x] <= most && (x - start < 3 || Math.Abs(middle[x] - sum / (x - start)) <= off))
            {
                sum += middle[x++];
            }

            if (x - start >= LeastLevel * Size)
            {
                level.Add((left + start, left + x));
            }
        }

        return level;
    }

    // How much of items may be passed over, in ems, and how much is where their letters should be `expected` wide.
    private double Folded(int item, int items, int letter, int letters, double width, double expected)
    {
        if (width <= expected || letters == 1 && !row.Letters[letter].JoinsLeft && !row.Letters[letter].JoinsRight)
        {
            return 0;
        }

        double spare = 0;
        for (int k = item; k < item + items; k++)
        {
            foreach (var (x0, x1) in _items[k].Level)
            {
                spare += (x1 - x0) / Size - LeastJoin;
            }
        }

        return Math.Min(spare, width - expected);
    }

    private PixelBox Box(int item, int items)
    {
        var box = _items[item].Box;
        for (int k = 1; k < items; k++)
        {
            box = box.Union(_items[item + k].Box);
        }

        return box;
    }

    // The heights and width of letters set together, in ems.
    private (double Top, double Bottom, double Width) Expected(int letter, int letters)
    {
        double top = double.MinValue, bottom = double.MaxValue, left = double.MaxValue, right = double.MinValue;
        for (int i = letter; i < letter + letters; i++)
        {
            if (_shapes[i] is { } shape)
            {
                (top, bottom) = (Math.Max(top, shape.Top), Math.Min(bottom, shape.Bottom));
                (left, right) = (Math.Min(left, _at[i] + shape.Left), Math.Max(right, _at[i] + shape.Right));
            }
        }

        return top > bottom ? (top, bottom, right - left) : (0, 0, 0);
    }

    // Items on a grid, spread, `folded` ems of their level strokes passed over.
    private float[] Grid(int item, int items, int columns, double folded)
    {
        int eighths = (int)Math.Round(8 * folded);                             // to an eighth of an em: near enough to compare by
        if (_grids.TryGetValue((item, items, columns, eighths), out float[]? grid))
        {
            return grid;
        }

        var box = Box(item, items);
        var place = Places(item, items, box, folded);
        double width = place[^1];
        grid = new float[LetterGrid.Rows * columns];
        for (int k = item; k < item + items; k++)
        {
            foreach (int p in _items[k].Pieces)
            {
                foreach (var run in page.Pieces.Runs(p))
                {
                    LetterGrid.Add(grid, columns, run.Y, place[run.X0 - box.X], place[run.X1 - box.X], width, Line.Row((run.X0 + run.X1) / 2.0), Size);
                }
            }
        }

        return _grids[(item, items, columns, eighths)] = LetterGrid.Spread(grid, columns);
    }

    // Where each column of a box stands once `folded` ems of its items' level strokes are passed over, every one of them
    // shortened by its share.
    private double[] Places(int item, int items, PixelBox box, double folded)
    {
        var step = new double[box.Width + 1];
        Array.Fill(step, 1);
        if (folded > 0)
        {
            double spare = 0;
            for (int k = item; k < item + items; k++)
            {
                spare += _items[k].Level.Sum(l => l.X1 - l.X0 - LeastJoin * Size);
            }

            double part = Math.Min(1, folded * Size / spare);
            for (int k = item; k < item + items; k++)
            {
                foreach (var (x0, x1) in _items[k].Level)
                {
                    step.AsSpan(x0 - box.X, x1 - x0).Fill(1 - part * (x1 - x0 - LeastJoin * Size) / (x1 - x0));
                }
            }
        }

        double at = 0;
        for (int x = 0; x < step.Length; x++)
        {
            (step[x], at) = (at, at + step[x]);
        }

        return step;
    }

    // Letters set together on a wide grid, spread (null when one of them has no shape).
    private float[]? Together(int letter, int letters, double width)
    {
        var grid = new float[LetterGrid.Rows * LetterGrid.WideColumns];
        double left = double.MaxValue;
        for (int i = letter; i < letter + letters; i++)
        {
            if (_shapes[i] is null)
            {
                return null;
            }

            left = Math.Min(left, _at[i] + _shapes[i]!.Left);
        }

        for (int i = letter; i < letter + letters; i++)
        {
            var shape = _shapes[i]!;
            double from = _at[i] + shape.Left - left;
            for (int c = 0; c < LetterGrid.WideColumns; c++)
            {
                double x = ((c + 0.5) * width / LetterGrid.WideColumns - from) / shape.Width * LetterGrid.Columns;
                if (x >= 0 && x < LetterGrid.Columns)
                {
                    for (int r = 0; r < LetterGrid.Rows; r++)
                    {
                        ref float to = ref grid[r * LetterGrid.WideColumns + c];
                        to = Math.Max(to, shape.Grid[r * LetterGrid.Columns + (int)x]);
                    }
                }
            }
        }

        return LetterGrid.Spread(grid, LetterGrid.WideColumns);
    }

    // Letters [letter, letter + letters) and items [item, item + items): the least cost of matching them all in order.
    private void Align()
    {
        int n = row.Letters.Length, m = _items.Count;
        var cost = new double[(n + 1) * (m + 1)];
        var from = new (byte Letters, byte Items, double Own)[cost.Length];
        Array.Fill(cost, double.MaxValue);
        cost[0] = 0;
        var wide = new Dictionary<(int, int), float[]?>();
        double slack = 0.25 + 5.0 / Math.Max(1, Math.Min(n, m));
        for (int i = 0; i <= n; i++)
        {
            for (int j = 0; j <= m; j++)
            {
                double here = cost[i * (m + 1) + j];
                if (here == double.MaxValue || Math.Abs((double)i / Math.Max(1, n) - (double)j / Math.Max(1, m)) > slack)
                {
                    continue;
                }

                void Step(int letters, int items, double own)
                {
                    int to = (i + letters) * (m + 1) + j + items;
                    if (here + own < cost[to])
                    {
                        (cost[to], from[to]) = (here + own, ((byte)letters, (byte)items, own));
                    }
                }

                if (i < n)
                {
                    Step(1, 0, SkipLetter);
                }

                if (j < m)
                {
                    Step(0, 1, _items[j].Small ? SkipSmall : SkipSmall + Math.Min(1.2, _items[j].Box.Width / Size));
                }

                if (i == n || j == m)
                {
                    continue;
                }

                double before = Boundary(i, j);
                int touching = 0, spaces = 0;
                for (int a = 1; i + a <= n && a <= 60; a++)
                {
                    // One more letter on the run: joined to the one before it, or touching it.
                    if (a > 1)
                    {
                        touching += row.Letters[i + a - 1].JoinsLeft ? 0 : 1;
                        spaces += row.Letters[i + a - 1].SpaceLeft ? 1 : 0;
                    }

                    // Two words may run into each other, hardly three.
                    if (touching > (cutting ? 24 : MostTouching) || spaces > 1)
                    {
                        break;
                    }

                    // Joined letters come apart where the pen was lifted, but rarely more than once in a run.
                    bool broken = row.Letters[i + a - 1].JoinsRight;
                    var expected = Expected(i, a);
                    for (int b = 1; j + b <= m && b <= MostItems; b++)
                    {
                        double own = Pair(i, a, j, b, expected, wide);
                        if (own < double.MaxValue)
                        {
                            var box = Box(j, b);
                            Step(a, b, before + a * own + touching * Touching + spaces * AcrossSpace + (broken ? BrokenJoin : 0) + Dotted(i, a, box.X, box.Right, 0.5));
                        }
                    }
                }
            }
        }

        _matches = [];
        for (int i = n, j = m; i > 0 || j > 0;)
        {
            var (letters, items, own) = from[i * (m + 1) + j];
            if (letters == 0 && items == 0)
            {
                break;                                                         // out of the band: nothing matched further back
            }

            (i, j) = (i - letters, j - items);
            if (letters > 0 && items > 0)
            {
                _matches.Add(new Match(i, letters, j, items, own));
            }
        }

        _matches.Reverse();
        Cost = cost[^1] == double.MaxValue ? 2 : cost[^1] / Math.Max(1, n);
    }

    // The gap before a run against what the text has there: a word's space, or none.
    private double Boundary(int letter, int item)
    {
        if (letter == 0 || item == 0)
        {
            return 0;
        }

        double gap = (_items[item].Box.X - _items[item - 1].Box.Right) / Size;
        return row.Letters[letter].SpaceLeft ? 0.4 * Math.Clamp((0.15 - gap) / 0.15, 0, 1) : 0.4 * Math.Clamp((gap - 0.35) / 0.35, 0, 1);
    }

    // How little letters and items agree, a letter: their widths, where they stand, their shape.
    private double Pair(int letter, int letters, int item, int items, (double Top, double Bottom, double Width) expected, Dictionary<(int, int), float[]?> wide)
    {
        double apart = 0;
        for (int k = 1; k < items; k++)
        {
            var (a, b) = (_items[item + k - 1].Box, _items[item + k].Box);
            double gap = (b.X - a.Right) / Size;
            apart += gap <= -0.5 * Math.Min(a.Width, b.Width) / Size ? 0.03 : 0.25 + Math.Max(0, gap);
        }

        if (apart > 1.2)
        {
            return double.MaxValue;
        }

        var box = Box(item, items);
        double width = box.Width / Size;
        if (expected.Width <= 0)
        {
            // Nothing known of the letter: of a common width, or no wider than several of them.
            return 0.25 + apart + 0.3 * Math.Abs(Math.Log((width / letters + 0.1) / 0.6));
        }

        double folded = Folded(item, items, letter, letters, width, expected.Width), wider = Math.Abs(Math.Log((width - folded + 0.06) / (expected.Width + 0.06)));
        if (wider > (letters > 1 ? 0.9 : 1.3))
        {
            return double.MaxValue;
        }

        double foot = Line.Row(box.X + box.Width / 2.0), top = (foot - box.Y) / Size, bottom = (foot - box.Bottom) / Size;
        double stands = Math.Min(1.2, 0.9 * (Math.Abs(top - expected.Top) + Math.Abs(bottom - expected.Bottom)));
        double unlike;
        if (letters == 1)
        {
            unlike = 1 - LetterGrid.Likeness(Grid(item, items, LetterGrid.Columns, folded), _shapes[letter]!.Spread);
        }
        else
        {
            if (!wide.TryGetValue((letter, letters), out float[]? grid))
            {
                wide[(letter, letters)] = grid = Together(letter, letters, expected.Width);
            }

            unlike = grid is null ? 0.7 : 1 - LetterGrid.Likeness(Grid(item, items, LetterGrid.WideColumns, folded), grid);
        }

        return (apart + 0.5 * wider + 0.4 * stands + unlike) / 1.6 + (folded > 0 ? (PassedOver + PassedEach * folded) / letters : 0);
    }

    /// <summary>The letters from the matches: each match's ink its letter's, joined letters cut apart; then the dots and marks given out.</summary>
    public void Read()
    {
        Found = new ReadLetter?[row.Letters.Length];
        Why = new string?[Found.Length];
        for (int i = 0; i < Why.Length; i++)
        {
            Why[i] = "no ink of its own was found for it";
        }

        foreach (var m in _matches)
        {
            if (m.Letters == 1)
            {
                var box = Box(m.Item, m.Items);
                var body = new List<InkRun>();
                for (int k = m.Item; k < m.Item + m.Items; k++)
                {
                    foreach (int p in _items[k].Pieces)
                    {
                        body.AddRange(page.Pieces.Runs(p));
                    }
                }

                var letter = new ReadLetter { Index = m.Letter, X0 = box.X, X1 = box.Right, Body = body, Marks = NoMarks(m.Letter), Region = box };
                var own = row.Letters[m.Letter];
                if (own.JoinsLeft || own.JoinsRight)
                {
                    letter.Mind(0.8, "it is joined in the text and stands apart on the page");
                }

                Found[m.Letter] = letter;
                continue;
            }

            string joined = string.Concat(Enumerable.Range(m.Letter, m.Letters).Select(i => row.Letters[i]).OrderBy(l => l.Start).Select(l => l.Text));
            if (!cutting || Enumerable.Range(m.Letter, m.Letters).Any(i => _shapes[i] is null))
            {
                bool touching = Enumerable.Range(m.Letter + 1, m.Letters - 1).Any(i => !row.Letters[i].JoinsLeft);
                for (int i = m.Letter; i < m.Letter + m.Letters; i++)
                {
                    Why[i] = cutting ? $"the reference font lacks a letter it is joined to in '{joined}'" : touching ? "its ink touches its neighbour's" : "it is written joined to its neighbour: the source words cuts joined letters";
                }

                continue;
            }

            if (!Cut(m))
            {
                for (int i = m.Letter; i < m.Letter + m.Letters; i++)
                {
                    Why[i] = $"no place to cut '{joined}' apart was found";
                }
            }
        }

        GiveParts();
    }

    private List<int>[] NoMarks(int letter)
    {
        var marks = new List<int>[row.Letters[letter].Marks.Count];
        for (int k = 0; k < marks.Length; k++)
        {
            marks[k] = [];
        }

        return marks;
    }

    // Joined ink cut into its letters: at the places where one thin stroke runs on (or none does), chosen together so that
    // every piece looks as much as it can like its letter.
    private bool Cut(Match match)
    {
        var box = Box(match.Item, match.Items);
        int width = box.Width, height = box.Height, letters = match.Letters;
        var mask = new byte[width * height];
        var thick = new int[width];
        var middle = new double[width];
        var strokes = new int[width];
        var sums = new float[LetterGrid.Rows * (width + 1)];                   // each grid row's ink left of each column
        for (int k = match.Item; k < match.Item + match.Items; k++)
        {
            foreach (int p in _items[k].Pieces)
            {
                foreach (var run in page.Pieces.Runs(p))
                {
                    mask.AsSpan((run.Y - box.Y) * width + run.X0 - box.X, run.Length).Fill(1);
                }
            }
        }

        for (int x = 0; x < width; x++)
        {
            double foot = Line.Row(box.X + x + 0.5);
            bool inside = false;
            for (int y = 0; y < height; y++)
            {
                if (mask[y * width + x] == 0)
                {
                    inside = false;
                    continue;
                }

                strokes[x] += inside ? 0 : 1;
                inside = true;
                thick[x]++;
                double above = (foot - (box.Y + y + 0.5)) / Size;
                middle[x] += above;
                int r = (int)Math.Floor((LetterGrid.Top - above) / LetterGrid.RowHeight);
                if ((uint)r < LetterGrid.Rows)
                {
                    sums[r * (width + 1) + x + 1]++;
                }
            }

            middle[x] = thick[x] > 0 ? middle[x] / thick[x] : 0;
        }

        for (int r = 0; r < LetterGrid.Rows; r++)
        {
            for (int x = 0; x < width; x++)
            {
                sums[r * (width + 1) + x + 1] += sums[r * (width + 1) + x];
            }
        }

        // What a cut at each column costs before what it leaves is looked at: a stroke thicker than the pen, more than one.
        double pen = Math.Max(1, page.Pen);
        var price = new double[width];
        for (int x = 0; x < width; x++)
        {
            price[x] = thick[x] == 0 ? 0 : 0.35 * Math.Max(0, thick[x] / pen - 1) + 0.5 * (strokes[x] - 1);
        }

        var places = new List<int> { 0 };
        int reach = Math.Max(1, (int)(pen / 2));
        for (int x = reach; x < width - reach; x++)
        {
            bool least = price[x] < 1.4;
            for (int k = x - reach; k <= x + reach && least; k++)
            {
                least = price[k] > price[x] || price[k] == price[x] && (k >= x || (x - places[^1]) > 2 * reach || price[places[^1]] > price[x]);
            }

            if (least && x - places[^1] >= reach)
            {
                places.Add(x);
            }
        }

        places.Add(width);

        // The level strokes' two ends, a join's length in from them: what lies between is passed over where a word is stretched.
        var level = Level(thick, strokes, [.. middle.Select(m => m * Size)], 0);
        int left = Math.Max(1, (int)Math.Round(LeastJoin / 2 * Size));
        foreach (var (x0, x1) in level)
        {
            places.AddRange([x0 + left, x1 - left]);
        }

        places = [.. places.Distinct().Order()];
        if (places.Count - 1 < letters)
        {
            return false;
        }

        var (_, _, whole) = Expected(match.Letter, letters);
        double folded = Folded(match.Item, match.Items, match.Letter, letters, width / Size, whole), stretch = Math.Clamp((width / Size - folded) / whole, 0.5, 2);
        var best = new double[(letters + 1) * places.Count];
        var from = new int[best.Length];
        var passed = new int[best.Length];                                     // where the letter before ended: further back than this one starts where a stroke is passed over
        Array.Fill(best, double.MaxValue);
        best[0] = 0;
        var grid = new float[LetterGrid.Rows * LetterGrid.Columns];
        for (int k = 0; k < letters; k++)
        {
            int index = match.Letter + k;
            var shape = _shapes[index]!;
            double wide = Math.Max(0.05, shape.Width) * Size * stretch;

            // How high the stroke between this letter and the next should be, where the text joins them.
            double join = k + 1 < letters && row.Letters[index].JoinsRight ? (shape.RightEdge + _shapes[index + 1]!.LeftEdge) / 2 : double.NaN;
            if (k > 0 && row.Letters[index].JoinsLeft)
            {
                PassOver(k);
            }

            for (int a = 0; a < places.Count - 1; a++)
            {
                double before = best[k * places.Count + a];
                if (before == double.MaxValue)
                {
                    continue;
                }

                for (int b = a + 1; b < places.Count; b++)
                {
                    if (b == places.Count - 1 != (k == letters - 1))
                    {
                        continue;
                    }

                    double own = places[b] - places[a], wider = Math.Abs(Math.Log((own + 0.05 * Size) / (wide + 0.05 * Size)));
                    if (wider > 1.3)
                    {
                        continue;
                    }

                    double cost = before + 0.45 * wider + 1 - LetterGrid.Likeness(Slice(sums, width, places[a], places[b], grid), shape.Spread) + Dotted(index, 1, box.X + places[a], box.X + places[b], 0);
                    if (b < places.Count - 1)
                    {
                        cost += price[places[b]] + (thick[places[b]] > 0 && !double.IsNaN(join) ? 1.2 * Math.Min(0.5, Math.Abs(middle[places[b]] - join)) : 0);
                    }

                    if (cost < best[(k + 1) * places.Count + b])
                    {
                        (best[(k + 1) * places.Count + b], from[(k + 1) * places.Count + b]) = (cost, a);
                    }
                }
            }
        }

        int end = places.Count - 1;
        if (best[letters * places.Count + end] == double.MaxValue)
        {
            return false;
        }

        // Each letter's first column and the one after its last.
        var cuts = new (int X0, int X1)[letters];
        for (int k = letters; k > 0; k--)
        {
            int start = from[k * places.Count + end];
            cuts[k - 1] = (places[start], places[end]);
            end = k > 1 && passed[(k - 1) * places.Count + start] is > 0 and var ended ? ended - 1 : start;
        }

        var bodies = Bodies(mask, box, cuts);
        for (int k = 0; k < letters; k++)
        {
            if (bodies[k].Count == 0)
            {
                Why[match.Letter + k] = "nothing was left of it when its word was cut";
                continue;
            }

            var letter = new ReadLetter
            {
                Index = match.Letter + k, X0 = box.X + cuts[k].X0, X1 = box.X + cuts[k].X1, Body = bodies[k], Marks = NoMarks(match.Letter + k), Cut = true, Region = box,
            };

            // A cut through a thick place or through several strokes takes something of the letter with it.
            double rough = Math.Max(k > 0 ? price[cuts[k].X0] : 0, k + 1 < letters ? price[cuts[k].X1] : 0);
            if (rough > 0.35)
            {
                letter.Mind(Math.Max(0.4, 1 - 0.7 * rough), "it is cut where its stroke is not thin");
            }

            // A cut far from where the letter should end leaves it much narrower or wider than it is.
            double wide = Math.Max(0.05, _shapes[letter.Index]!.Width) * Size * stretch, off = Math.Abs(Math.Log((cuts[k].X1 - cuts[k].X0 + 0.05 * Size) / (wide + 0.05 * Size)));
            if (off > 0.55)
            {
                letter.Mind(Math.Max(0.4, 1 - 1.2 * (off - 0.55)), "its cuts leave it much narrower or wider than the letter is");
            }

            Found[letter.Index] = letter;
        }

        return true;

        // Letter k may start further on than the one before it ended, in the same level stroke: what lies between is neither's.
        void PassOver(int k)
        {
            var ends = best.AsSpan(k * places.Count, places.Count).ToArray();
            foreach (var (x0, x1) in level)
            {
                for (int b = 0; b < places.Count; b++)
                {
                    for (int a = 0; a < b && places[b] <= x1 - left && places[b] > x0; a++)
                    {
                        if (places[a] >= x0 + left && ends[a] < double.MaxValue && ends[a] + PassedOver + PassedEach * (places[b] - places[a]) / Size is var cost && cost < best[k * places.Count + b])
                        {
                            (best[k * places.Count + b], passed[k * places.Count + b]) = (cost, a + 1);
                        }
                    }
                }
            }
        }
    }

    // Columns [x0, x1) of the ink on a letter's grid, spread.
    private float[] Slice(float[] sums, int width, int x0, int x1, float[] grid)
    {
        double wide = (double)(x1 - x0) / LetterGrid.Columns;
        for (int r = 0; r < LetterGrid.Rows; r++)
        {
            var row = sums.AsSpan(r * (width + 1), width + 1);
            double before = row[x0];
            for (int c = 0; c < LetterGrid.Columns; c++)
            {
                double at = x0 + (c + 1) * wide;
                int k = Math.Min(width - 1, (int)at);
                double next = row[k] + (row[k + 1] - row[k]) * (at - k);
                grid[r * LetterGrid.Columns + c] = (float)((next - before) / wide);
                before = next;
            }
        }

        // A place's ink as a share of the pixel rows it holds.
        float scale = (float)(1 / Math.Max(1, LetterGrid.RowHeight * Size));
        for (int i = 0; i < grid.Length; i++)
        {
            grid[i] *= scale;
        }

        return LetterGrid.Spread(grid, LetterGrid.Columns);
    }

    // What it costs that the dots and marks over and under columns [x0, x1) are not those the letters should have (`loose`:
    // each one more or less costs less, as marks stand over their neighbours too).
    private double Dotted(int letter, int letters, int x0, int x1, double loose)
    {
        if (!_parts)
        {
            return 0;
        }

        int above = 0, below = 0, wantAbove = 0, wantBelow = 0;
        foreach (int p in _small)
        {
            var box = page.Pieces.Boxes[p];
            double middle = box.X + box.Width / 2.0;
            if (middle >= x0 && middle < x1)
            {
                if (Line.Row(middle) - box.Y - box.Height / 2.0 > 0.12 * Size)
                {
                    above++;
                }
                else
                {
                    below++;
                }
            }
        }

        int marked = 0;
        for (int i = letter; i < letter + letters; i++)
        {
            if (_shapes[i] is null)
            {
                return 0;
            }

            marked += _marks[i].Count;
            foreach (var part in _shapes[i]!.Parts.Concat(_marks[i].OfType<LetterPart>()))
            {
                if (part.Y > 0.12)
                {
                    wantAbove += part.Pieces;
                }
                else
                {
                    wantBelow += part.Pieces;
                }
            }
        }

        // Dots are often run together (two or three as one), marks hardly ever.
        double each = marked > 0 ? 0.05 : 0.08;
        double Off(int have, int want) => have == want ? 0 : (have == 0 || want == 0 ? 0.3 : each) * (letters == 1 ? 1 : 1 + loose * Math.Min(3, Math.Abs(have - want) - 1));
        return Off(above, wantAbove) + Off(below, wantBelow);
    }

    // Each letter's ink between its cuts; a scrap that only touches its neighbour across the cut goes to the neighbour.
    private static List<InkRun>[] Bodies(byte[] mask, PixelBox box, (int X0, int X1)[] cuts)
    {
        int letters = cuts.Length;
        var bodies = new List<InkRun>[letters];
        var pieces = new InkPieces[letters];
        var largest = new int[letters];
        for (int k = 0; k < letters; k++)
        {
            bodies[k] = [];
            pieces[k] = InkPieces.Find(mask, box.Width, new PixelBox(cuts[k].X0, 0, cuts[k].X1 - cuts[k].X0, box.Height), 1);
            for (int p = 0; p < pieces[k].Count; p++)
            {
                largest[k] = Math.Max(largest[k], pieces[k].Areas[p]);
            }
        }

        for (int k = 0; k < letters; k++)
        {
            for (int p = 0; p < pieces[k].Count; p++)
            {
                var own = pieces[k].Boxes[p];
                int to = k;
                if (pieces[k].Areas[p] < 0.3 * largest[k])
                {
                    to = k > 0 && own.X == cuts[k - 1].X1 && Touches(mask, box.Width, pieces[k].Runs(p), cuts[k].X0, -1) ? k - 1
                        : k + 1 < letters && own.Right == cuts[k + 1].X0 && Touches(mask, box.Width, pieces[k].Runs(p), cuts[k].X1 - 1, 1) ? k + 1 : k;
                }

                foreach (var run in pieces[k].Runs(p))
                {
                    bodies[to].Add(new InkRun(run.Y + box.Y, run.X0 + box.X, run.X1 + box.X));
                }
            }
        }

        return bodies;
    }

    // Whether ink runs on from column `x` to the one beside it.
    private static bool Touches(byte[] mask, int width, ReadOnlySpan<InkRun> runs, int x, int side)
    {
        foreach (var run in runs)
        {
            if (run.X0 <= x && run.X1 > x && (uint)(x + side) < (uint)width && mask[run.Y * width + x + side] != 0)
            {
                return true;
            }
        }

        return false;
    }

    // The dots and marks given to the letters: each to the place it is nearest to, then a place left empty takes one from
    // a place with several.
    private void GiveParts()
    {
        if (!_parts)
        {
            // Nothing is known of what stands apart from the letters: whatever is over or under one is its own.
            foreach (int p in _small)
            {
                var box = page.Pieces.Boxes[p];
                double middle = box.X + box.Width / 2.0;
                Found.Where(l => l is not null).MinBy(l => Math.Max(0, Math.Max(l!.X0 - middle, middle - l.X1)))?.Dots.Add(p);
            }

            foreach (var letter in Found)
            {
                if (letter is { Marks.Length: > 0 })
                {
                    letter.Mind(0.3, "its marks cannot be told from its dots without a reference font");
                }
            }

            return;
        }

        var places = new List<(ReadLetter Letter, LetterPart Part, int Mark, List<int> Pieces)>();
        foreach (var letter in Found)
        {
            if (letter is null || _shapes[letter.Index] is not { } shape)
            {
                continue;
            }

            (letter.Loose, letter.Parts) = (0, shape.Bodies - 1 + shape.Parts.Sum(p => p.Pieces));
            places.AddRange(shape.Parts.Select(part => (letter, part, -1, new List<int>())));
            for (int m = 0; m < _marks[letter.Index].Count; m++)
            {
                if (_marks[letter.Index][m] is { } part)
                {
                    places.Add((letter, part, m, letter.Marks[m]));
                }
            }
        }

        double Off(int piece, int place)
        {
            var (letter, part, _, _) = places[place];
            var box = page.Pieces.Boxes[piece];
            double x = box.X + box.Width / 2.0, y = Height(piece), wide = Math.Max(0.05, _shapes[letter.Index]!.Width);
            double dx = (x - letter.X0) / Size - part.X / wide * ((letter.X1 - letter.X0) / Size);
            double unlike = part.Pieces == 1 ? 1 - InkShapes.Likeness(ShapeOf(piece), part.Shape) : 0.5;
            double size = Math.Abs(Math.Log((Math.Max(box.Width, box.Height) / Size + 0.05) / (Math.Max(part.Width, part.Height) / Math.Max(1, part.Pieces > 1 ? 1.5 : 1) + 0.05)));

            // Over a letter and under it are not the same place, however near.
            double side = y > 0.12 != part.Y > 0.12 ? 0.8 : 0;

            // Marks are told from each other by their shape, a letter's dots by their place alone.
            return Math.Abs(dx) / 0.4 + Math.Abs(y - part.Y) / 0.55 + (part.Text is null ? 0.5 : 1) * unlike + 0.4 * size + side;
        }

        // Every piece to a place, all together at the least cost: a place takes as many pieces as it is drawn with, a place
        // left empty costs, and a piece too far from every place belongs to none.
        const double Furthest = 3.6, Empty = 1.6, More = 0.1, Over = 0.3;
        var stray = new List<int>();
        var slots = places.SelectMany((p, k) => Enumerable.Range(0, p.Part.Pieces + 1).Select(n => (Place: k, First: n == 0, More: n == p.Part.Pieces ? Over : n > 0 ? More : 0))).ToList();
        int columns = slots.Count + _small.Count;
        if (_small.Count > 0)
        {
            var cost = new double[(_small.Count + 1) * (columns + 1)];
            for (int i = 0; i < _small.Count; i++)
            {
                var costs = cost.AsSpan((i + 1) * (columns + 1) + 1, columns);
                for (int c = 0; c < columns; c++)
                {
                    costs[c] = c >= slots.Count ? Furthest - Empty : !slots[c].First ? costs[c - 1] + slots[c].More - slots[c - 1].More + (slots[c - 1].First ? Empty : 0) : Off(_small[i], slots[c].Place) - Empty;
                }
            }

            int[] assigned = BoxMatching.Assign(cost, _small.Count, columns);
            for (int c = 1; c <= columns; c++)
            {
                if (assigned[c] > 0)
                {
                    (c <= slots.Count ? places[slots[c - 1].Place].Pieces : stray).Add(_small[assigned[c] - 1]);
                }
            }
        }

        // What stands over (or under) a letter keeps its order: a dot found further out than the mark that stands outside
        // it is the mark, and the mark the dot.
        for (int a = 0; a < places.Count; a++)
        {
            for (int b = a + 1; b < places.Count && places[b].Letter == places[a].Letter; b++)
            {
                var (one, other) = (places[a], places[b]);
                double apart = one.Part.Y - other.Part.Y;
                if (one.Pieces.Count == 0 || other.Pieces.Count == 0 || one.Part.Y > 0.12 != other.Part.Y > 0.12 || Math.Abs(apart) < 0.05)
                {
                    continue;
                }

                double found = one.Pieces.Average(Height) - other.Pieces.Average(Height);
                int kept = Math.Abs(one.Pieces.Count - one.Part.Pieces) + Math.Abs(other.Pieces.Count - other.Part.Pieces), changed = Math.Abs(one.Pieces.Count - other.Part.Pieces) + Math.Abs(other.Pieces.Count - one.Part.Pieces);
                if (Math.Sign(found) != Math.Sign(apart) && Math.Abs(found) > 0.03 && changed <= kept)
                {
                    int[] pieces = [.. one.Pieces];
                    one.Pieces.Clear();
                    one.Pieces.AddRange(other.Pieces);
                    other.Pieces.Clear();
                    other.Pieces.AddRange(pieces);
                }
            }
        }

        double Height(int piece)
        {
            var box = page.Pieces.Boxes[piece];
            return (Line.Row(box.X + box.Width / 2.0) - box.Y - box.Height / 2.0) / Size;
        }

        for (int k = 0; k < places.Count; k++)
        {
            var (letter, part, mark, pieces) = places[k];
            if (mark >= 0)
            {
                letter.Sure[mark] = pieces.Count > 0 ? Math.Clamp(1.5 - 0.25 * pieces.Average(p => Off(p, k)), 0.1, 1) : 0;
            }
            else
            {
                letter.Dots.AddRange(pieces);
                letter.Loose += Math.Min(pieces.Count(p => Beside(p, letter, part)), part.Pieces);
                if (pieces.Count == 0)
                {
                    letter.Bare |= !Holds(letter, part);
                }
                else if (pieces.Count > part.Pieces && Spread(pieces) > 1.6 * Math.Max(part.Width, part.Height) + 0.05)
                {
                    letter.Mind(0.7, "it has more dots or strokes than the letter has");
                }
            }
        }

        // Ink that belongs nowhere spoils the letter it stands at: it is a dot or mark the text does not have, or part of the letter.
        foreach (int p in stray)
        {
            var box = page.Pieces.Boxes[p];
            double middle = box.X + box.Width / 2.0;
            if (Found.Where(l => l is not null).MinBy(l => Math.Max(0, Math.Max(l!.X0 - middle, middle - l.X1))) is { } letter && middle > letter.X0 - 0.15 * Size && middle < letter.X1 + 0.15 * Size)
            {
                letter.Mind(0.5, "a dot or mark stands at it that its text does not have");
            }
        }
    }

    /// <summary>What a letter without a dot or stroke of its own is worth, where the page's other copies of it have one.</summary>
    public static void MindBare(ReadLetter letter) => letter.Mind(0.5, "a dot or stroke of its own was not found");

    // Whether a piece of ink stands where a letter's dot or stroke should, and is not a bit of another line or letter.
    private bool Beside(int piece, ReadLetter letter, LetterPart part)
    {
        const double Near = 0.12;
        var box = page.Pieces.Boxes[piece];
        double x = letter.X0 + part.X / Math.Max(0.05, _shapes[letter.Index]!.Width) * (letter.X1 - letter.X0), middle = box.X + box.Width / 2.0;
        double up = (Line.Row(middle) - box.Y - box.Height / 2.0) / Size;
        return Math.Abs(middle - x) / Size <= part.Width / 2 + Near && Math.Abs(up - part.Y) <= part.Height / 2 + Near;
    }

    // Whether a letter's body has ink where a part that stands apart from it should be: the two run together, as in small or
    // spread print. A part over the body or under it shows as ink past where the body ends, one beside or inside it in its place.
    private bool Holds(ReadLetter letter, LetterPart part)
    {
        const double Least = 0.35, Past = 0.06;
        var shape = _shapes[letter.Index]!;
        double x = letter.X0 + part.X / Math.Max(0.05, shape.Width) * (letter.X1 - letter.X0), foot = Line.Row(x);
        double left = x - part.Width / 2 * Size, right = left + part.Width * Size, top = foot - (part.Y + part.Height / 2) * Size, bottom = top + part.Height * Size;
        bool over = part.Y > shape.Top, under = part.Y < shape.Bottom;
        if (over)
        {
            (left, right, top, bottom) = (letter.X0, letter.X1, double.MinValue, foot - (shape.Top + Past) * Size);
        }
        else if (under)
        {
            (left, right, top, bottom) = (letter.X0, letter.X1, foot - (shape.Bottom - Past) * Size, double.MaxValue);
        }

        double held = 0;
        foreach (var run in letter.Body)
        {
            double down = Math.Min(run.Y + 1, bottom) - Math.Max(run.Y, top);
            held += down > 0 ? down * Math.Max(0, Math.Min(run.X1, right) - Math.Max(run.X0, left)) : 0;
        }

        return held >= Least * part.Width * part.Height * Size * Size;
    }

    // How far pieces reach together, in ems.
    private double Spread(List<int> pieces)
    {
        var box = pieces.Select(p => page.Pieces.Boxes[p]).Aggregate((a, b) => a.Union(b));
        return Math.Max(box.Width, box.Height) / Size;
    }

    private readonly Dictionary<int, float[]> _pieceShapes = [];

    private float[] ShapeOf(int piece)
    {
        if (!_pieceShapes.TryGetValue(piece, out float[]? shape))
        {
            _pieceShapes[piece] = shape = InkShapes.Shape(LetterShape.Cut(page.Ink, page.Width, page.Pieces, [piece], page.Tone));
        }

        return shape;
    }

    /// <summary>A found letter's body on its grid, not spread, with its box in ems from its own left edge.</summary>
    public (float[] Grid, PixelBox Box) Shape(ReadLetter letter)
    {
        int x0 = int.MaxValue, x1 = int.MinValue, y0 = int.MaxValue, y1 = int.MinValue;
        foreach (var run in letter.Body)
        {
            (x0, x1, y0, y1) = (Math.Min(x0, run.X0), Math.Max(x1, run.X1), Math.Min(y0, run.Y), Math.Max(y1, run.Y + 1));
        }

        var grid = new float[LetterGrid.Rows * LetterGrid.Columns];
        foreach (var run in letter.Body)
        {
            LetterGrid.Add(grid, LetterGrid.Columns, run, x0, x1, Line, Size);
        }

        return (grid, new PixelBox(x0, y0, x1 - x0, y1 - y0));
    }
}
