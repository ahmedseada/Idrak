// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// The dark ink of an image as its connected parts (pixels joined by a side or a corner): letters, joined letters, dots and
/// marks, in any script, found from the pixels alone. Held as rows' runs of ink pixels, so a page costs its ink and not its
/// pixels; parts are numbered in raster order of their first pixel, whatever the number of threads, so what a seed draws for
/// each is the same everywhere. From the parts: how tall the letters are (<see cref="LetterHeight"/>), how thick their
/// strokes are (<see cref="Stroke"/>), which small part belongs to which letter (<see cref="Owner"/>) and the words
/// (<see cref="Words"/>).
/// </summary>
internal sealed class InkParts
{
    /// <summary>A run of ink pixels: its row, its columns [First, End) and its part.</summary>
    internal readonly record struct Run(int Row, int First, int End, int Part);

    /// <summary>A part's box, columns [Left, End) and rows [Top, Bottom), and how many ink pixels it has.</summary>
    internal readonly record struct Part(int Left, int Top, int End, int Bottom, int Ink)
    {
        public int Width => End - Left;

        public int Height => Bottom - Top;
    }

    /// <summary>A word: its columns [Left, End) and the height of its line's letters.</summary>
    internal readonly record struct Word(int Left, int End, int Height);

    // Fewer runs than this say nothing about the strokes' width.
    private const int FewestRuns = 5;

    // A part taller than this many letters is a frame, a drawing or a dark region, not a letter; a dark strip along the
    // image's border is one from twice as many letters' length on, and so is a rule (a line under or between text).
    private const int TallestLetter = 4;

    private readonly List<Run> _runs;
    private readonly Part[] _parts;
    private readonly bool[] _text;
    private readonly int _width, _height;
    private int[]? _owner;

    private InkParts(List<Run> runs, Part[] parts, int width, int height)
    {
        _runs = runs;
        _parts = parts;
        (_width, _height) = (width, height);
        LetterHeight = FindLetterHeight();
        _text = FindText();
        Stroke = FindStroke();
    }

    /// <summary>The ink, row by row, left to right.</summary>
    public ReadOnlySpan<Run> Runs => CollectionsMarshal.AsSpan(_runs);

    /// <summary>The parts' boxes, in raster order of their first pixel.</summary>
    public ReadOnlySpan<Part> Parts => _parts;

    /// <summary>
    /// The letters' height in pixels: half of all the parts' height stands in parts at least this tall, so neither many
    /// dots and marks nor one large drawing moves it (0 without ink).
    /// </summary>
    public int LetterHeight { get; }

    /// <summary>The strokes' width in pixels: the middle length of the runs (0 when there is too little ink to tell).</summary>
    public int Stroke { get; }

    /// <summary>The parts of <paramref name="grey"/> darker than <paramref name="dark"/>.</summary>
    public static InkParts Find(ReadOnlySpan<byte> grey, int width, int height, int dark)
    {
        var runs = new List<Run>(height * 4);
        var parent = new List<int>();                                            // union-find: a set's root is its first run's number
        Span<byte> levels = stackalloc byte[Math.Clamp(dark, 1, 256)];
        for (int v = 0; v < levels.Length; v++)
        {
            levels[v] = (byte)v;
        }

        var ink = SearchValues.Create(levels);                                   // one search over the ink's range of levels for the whole page
        int above = 0, aboveEnd = 0;                                             // the runs of the row above
        for (int y = 0; y < height && dark > 0; y++)
        {
            var row = grey.Slice(y * width, width);
            int start = runs.Count, near = above;
            for (int x = 0; x < width;)
            {
                int skip = row[x..].IndexOfAny(ink);
                if (skip < 0)
                {
                    break;
                }

                int first = x + skip, length = row[first..].IndexOfAnyExcept(ink);
                int end = length < 0 ? width : first + length, part = -1;
                while (near < aboveEnd && runs[near].End < first)
                {
                    near++;                                                      // wholly left of this run and of the next ones
                }

                for (int k = near; k < aboveEnd && runs[k].First <= end; k++)
                {
                    part = part < 0 ? Root(parent, runs[k].Part) : Join(parent, part, runs[k].Part);
                }

                if (part < 0)
                {
                    part = parent.Count;
                    parent.Add(part);
                }

                runs.Add(new Run(y, first, end, part));
                x = end + 1;                                                     // the pixel at `end` is paper
            }

            (above, aboveEnd) = (start, runs.Count);
        }

        // Each set's number, in one sweep: a root (the smallest number of its set) takes the next; any other's parent is
        // smaller, already numbered.
        var number = new int[parent.Count];
        int count = 0;
        for (int k = 0; k < number.Length; k++)
        {
            number[k] = parent[k] == k ? count++ : number[parent[k]];
        }

        var boxes = new Part[count];
        Array.Fill(boxes, new Part(int.MaxValue, int.MaxValue, 0, 0, 0));
        foreach (ref var run in CollectionsMarshal.AsSpan(runs))
        {
            run = run with { Part = number[run.Part] };
            ref var box = ref boxes[run.Part];
            box = new Part(Math.Min(box.Left, run.First), Math.Min(box.Top, run.Row), Math.Max(box.End, run.End), run.Row + 1, box.Ink + run.End - run.First);
        }

        return new InkParts(runs, boxes, width, height);
    }

    /// <summary>
    /// Whether a part can be a letter or a mark: not a frame, a drawing or a dark region many letters tall, a box drawn
    /// round text, a rule, nor a dark strip along the image's border (a scanner's bed, a photograph's desk).
    /// </summary>
    public bool IsText(int part) => _text[part];

    private bool[] FindText()
    {
        var text = new bool[_parts.Length];
        int letter = LetterHeight, longest = 2 * TallestLetter * letter;
        for (int i = 0; i < text.Length; i++)
        {
            var p = _parts[i];
            bool border = p.Left == 0 || p.Top == 0 || p.End == _width || p.Bottom == _height, rule = 3 * p.Height < letter;
            text[i] = p.Height <= TallestLetter * letter && !(p.Width > longest && (border || rule)) && !IsBox(p);
        }

        return text;

        // A box no taller than a few letters: mostly empty, with letters inside.
        bool IsBox(in Part p)
        {
            if (p.Width < 2 * letter || 5L * p.Ink > (long)p.Width * p.Height)
            {
                return false;
            }

            foreach (ref readonly var q in _parts.AsSpan())
            {
                if (2 * q.Height >= letter && q.Left > p.Left && q.End < p.End && q.Top > p.Top && q.Bottom < p.Bottom)
                {
                    return true;
                }
            }

            return false;
        }
    }

    /// <summary>
    /// Each part's letter: for a dot or a mark (a part much smaller than a letter it stands on, over, under or right beside)
    /// that letter's part, for any other part -1. Found from the sizes and places of the two alone, so small print and large
    /// titles on one page each keep their own dots; small parts that follow each other in a row are small print, not a
    /// larger line's marks.
    /// </summary>
    public ReadOnlySpan<int> Owner => _owner ??= FindOwners();

    // A part is a mark of a letter when it is lower than this share of the letter's height, narrower than the second share
    // of it, and its middle is no further from the letter's box than the third share (columns) and the fourth (rows), or
    // the fifth right over or under it (vowel marks stand high over short letters). Measured on drawn text in six faces of
    // two scripts: marks are within 0.9, a full stop or a colon starts at 0.27 aside, so it is no letter's mark.
    private const float MarkHeight = 0.45f, MarkWidth = 0.7f, MarkAside = 0.25f, MarkAway = 0.6f, MarkOver = 0.95f;

    // More parts than this side by side, no further apart than a share of their height, are a row of their own (three dots
    // of one letter are not).
    private const int MostMarksInARow = 3;

    private const float RowGap = 0.75f;

    private int[] FindOwners()
    {
        var owner = new int[_parts.Length];
        Array.Fill(owner, -1);
        if (_parts.Length < 2)
        {
            return owner;
        }

        // The letters, listed in every square of a coarse grid their reach touches: a mark looks only in its own square.
        int side = Math.Max(4, 2 * LetterHeight), across = _width / side + 1, down = _height / side + 1;
        var starts = new int[across * down + 1];
        var letters = new List<int>();
        for (int i = 0; i < _parts.Length; i++)
        {
            if (4 * _parts[i].Height >= LetterHeight && _text[i])
            {
                letters.Add(i);
                var (x0, y0, x1, y1) = Squares(i);
                for (int y = y0; y <= y1; y++)
                {
                    for (int x = x0; x <= x1; x++)
                    {
                        starts[y * across + x + 1]++;
                    }
                }
            }
        }

        for (int k = 1; k < starts.Length; k++)
        {
            starts[k] += starts[k - 1];
        }

        var listed = new int[starts[^1]];
        var next = starts.AsSpan(0, starts.Length - 1).ToArray();
        foreach (int i in letters)
        {
            var (x0, y0, x1, y1) = Squares(i);
            for (int y = y0; y <= y1; y++)
            {
                for (int x = x0; x <= x1; x++)
                {
                    listed[next[y * across + x]++] = i;
                }
            }
        }

        var rows = FindRows();
        for (int m = 0; m < _parts.Length; m++)
        {
            if (rows[m] > MostMarksInARow)
            {
                continue;
            }

            var mark = _parts[m];
            float cx = 0.5f * (mark.Left + mark.End), cy = 0.5f * (mark.Top + mark.Bottom), nearest = float.MaxValue;
            int square = (int)cy / side * across + (int)cx / side;
            for (int k = starts[square]; k < starts[square + 1]; k++)
            {
                var letter = _parts[listed[k]];
                if (mark.Height >= MarkHeight * letter.Height || mark.Width >= MarkWidth * letter.Height)
                {
                    continue;
                }

                float dx = Math.Max(0, Math.Max(letter.Left - cx, cx - letter.End)), dy = Math.Max(0, Math.Max(letter.Top - cy, cy - letter.Bottom));
                float away = dx * dx + dy * dy;
                if (dx <= MarkAside * letter.Height && dy <= (dx == 0 ? MarkOver : MarkAway) * letter.Height && away < nearest)
                {
                    (nearest, owner[m]) = (away, listed[k]);
                }
            }
        }

        // A mark of a mark (a small part beside one that is itself a letter's) belongs to the letter; heights only grow
        // along the way, so it ends.
        for (int m = 0; m < owner.Length; m++)
        {
            while (owner[m] >= 0 && owner[owner[m]] >= 0)
            {
                owner[m] = owner[owner[m]];
            }
        }

        return owner;

        (int X0, int Y0, int X1, int Y1) Squares(int part)
        {
            var p = _parts[part];
            float aside = MarkAside * p.Height, away = MarkOver * p.Height;
            return (Math.Max(0, (int)(p.Left - aside)) / side, Math.Max(0, (int)(p.Top - away)) / side,
                Math.Min(across - 1, (int)(p.End + aside) / side), Math.Min(down - 1, (int)(p.Bottom + away) / side));
        }
    }

    // How many parts stand in each part's row: parts of about one height that follow each other closely, each met by the
    // next one's ink in a row of pixels through the middle of both.
    private int[] FindRows()
    {
        var parent = new List<int>(_parts.Length);
        for (int i = 0; i < _parts.Length; i++)
        {
            parent.Add(i);
        }

        var runs = Runs;
        for (int k = 1; k < runs.Length; k++)
        {
            var (a, b) = (runs[k - 1], runs[k]);
            if (a.Row != b.Row || a.Part == b.Part)
            {
                continue;
            }

            Part p = _parts[a.Part], q = _parts[b.Part];
            int low = Math.Min(p.Height, q.Height), high = Math.Max(p.Height, q.Height);
            if (b.First - a.End <= RowGap * low && high <= 2 * low && Middle(p, a.Row) && Middle(q, a.Row))
            {
                Join(parent, a.Part, b.Part);
            }
        }

        var count = new int[_parts.Length];
        for (int i = 0; i < count.Length; i++)
        {
            count[Root(parent, i)]++;
        }

        for (int i = count.Length - 1; i >= 0; i--)
        {
            count[i] = count[Root(parent, i)];                                   // a root is its set's smallest number: read last
        }

        return count;

        // The middle half of a part's rows.
        static bool Middle(in Part p, int row) => 4 * (row - p.Top) >= p.Height - 4 && 4 * (p.Bottom - 1 - row) >= p.Height - 4;
    }

    /// <summary>
    /// The words of every text line, and each part's word (-1 for none: frames, rules, specks). A line is letters that
    /// follow each other across the page at one height, so a page's lines and columns, a turned page's too, stay apart;
    /// a word ends where the gap to the next letter is one of the line's wide ones. Marks go with their letters.
    /// </summary>
    public (Word[] Words, int[] Of) Words()
    {
        var owner = Owner;
        var of = new int[_parts.Length];
        Array.Fill(of, -1);
        var letters = new List<int>();
        for (int i = 0; i < _parts.Length; i++)
        {
            var p = _parts[i];
            bool speck = 4 * Math.Max(p.Width, p.Height) < LetterHeight;
            if (owner[i] < 0 && !speck && _text[i])
            {
                letters.Add(i);
            }
        }

        var parts = _parts;
        letters.Sort((a, b) => parts[a].Left != parts[b].Left ? parts[a].Left.CompareTo(parts[b].Left) : a.CompareTo(b));

        // Left to right, each letter goes on with the line whose last letters it stands beside (the most rows shared), or
        // starts one. `open` holds the lines still near enough to go on.
        var lines = new List<List<int>>();
        var open = new List<(int Line, float Top, float Bottom, int End)>();
        foreach (int i in letters)
        {
            var p = parts[i];
            int best = -1;
            float most = 0;
            for (int k = open.Count - 1; k >= 0; k--)
            {
                var line = open[k];
                float tall = line.Bottom - line.Top;
                if (p.Left - line.End > 2.5f * Math.Max(LetterHeight, tall))
                {
                    open.RemoveAt(k);                                            // left behind: letters come left to right
                    best -= best > k ? 1 : 0;
                    continue;
                }

                float shared = (Math.Min(p.Bottom, line.Bottom) - Math.Max(p.Top, line.Top)) / Math.Min(p.Height, tall);
                if (shared >= 0.5f && shared > most)
                {
                    (best, most) = (k, shared);
                }
            }

            if (best < 0)
            {
                open.Add((lines.Count, p.Top, p.Bottom, p.End));
                lines.Add([i]);
                continue;
            }

            // The line's rows follow its letters (a turned page's climb or fall), small ones (a comma, a dash) aside.
            var on = open[best];
            bool full = p.Height >= 0.6f * (on.Bottom - on.Top);
            open[best] = (on.Line, full ? 0.5f * (on.Top + p.Top) : on.Top, full ? 0.5f * (on.Bottom + p.Bottom) : on.Bottom, Math.Max(on.End, p.End));
            lines[on.Line].Add(i);
        }

        var words = new List<Word>();
        var sizes = new List<int>();
        foreach (var line in lines)
        {
            sizes.Clear();
            foreach (int i in line)
            {
                sizes.Add(parts[i].Height);
            }

            sizes.Sort();
            int tall = Math.Max(4, sizes[sizes.Count * 3 / 4]), middle = Math.Max(4, sizes[sizes.Count / 2]);
            sizes.Clear();
            for (int k = 1, end = parts[line[0]].End; k < line.Count; k++)
            {
                sizes.Add(parts[line[k]].Left - end);
                end = Math.Max(end, parts[line[k]].End);
            }

            sizes.Sort();
            float gap = WordGap(sizes, tall, middle);
            int left = parts[line[0]].Left, right = parts[line[0]].End;
            foreach (int i in line)
            {
                if (parts[i].Left - right > gap)
                {
                    words.Add(new Word(left, right, tall));
                    left = parts[i].Left;
                }

                right = Math.Max(right, parts[i].End);
                of[i] = words.Count;
            }

            words.Add(new Word(left, right, tall));
        }

        for (int i = 0; i < of.Length; i++)
        {
            of[i] = owner[i] >= 0 ? of[owner[i]] : of[i];
        }

        return ([.. words], of);
    }

    // The gap a word ends at, of a line's gaps in order and its tall and middle letters' heights: where the gaps part best
    // into narrow and wide ones (the most variance between the two groups), as faces set their words from a fifth of the
    // letters' height apart to more than half of it. A line whose gaps are all of one kind has no such place: then a gap
    // wide for the height and for the line's middle gap.
    private static float WordGap(List<int> gaps, int tall, int middle)
    {
        int n = gaps.Count;
        long all = 0;
        foreach (int g in gaps)
        {
            all += Math.Clamp(g, 0, tall);                                       // a hole in the line is no wider than a wide gap
        }

        double most = 0, apart = 0;
        float at = 0;
        long narrow = 0;
        for (int k = 1; k < n; k++)
        {
            int before = Math.Clamp(gaps[k - 1], 0, tall), next = Math.Clamp(gaps[k], 0, tall);
            narrow += before;
            double between = (double)(all - narrow) / (n - k) - (double)narrow / k, variance = between * between * k * (n - k);
            if (next > before && variance > most)
            {
                (most, apart, at) = (variance, between, 0.5f * (before + next));
            }
        }

        return apart >= 0.18 * middle ? at : Math.Max(0.3f * tall, n == 0 ? 0 : 1.8f * gaps[n / 2]);
    }

    private int FindLetterHeight()
    {
        var tall = new long[_height + 1];
        long all = 0;
        foreach (var part in _parts)
        {
            tall[part.Height] += part.Height;
            all += part.Height;
        }

        long seen = 0;
        for (int k = 0; k < tall.Length; k++)
        {
            seen += tall[k];
            if (2 * seen >= all && seen > 0)
            {
                return k;
            }
        }

        return 0;
    }

    private int FindStroke()
    {
        if (_runs.Count < FewestRuns)
        {
            return 0;
        }

        var lengths = new int[_width + 1];
        foreach (var run in Runs)
        {
            lengths[run.End - run.First]++;
        }

        int length = 0;
        for (int seen = 0; (seen += lengths[length]) <= _runs.Count / 2;)
        {
            length++;
        }

        return length;
    }

    private static int Root(List<int> parent, int k)
    {
        while (parent[k] != k)
        {
            parent[k] = parent[parent[k]];
            k = parent[k];
        }

        return k;
    }

    private static int Join(List<int> parent, int a, int b)
    {
        int ra = Root(parent, a), rb = Root(parent, b);
        parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
        return Math.Min(ra, rb);
    }
}
