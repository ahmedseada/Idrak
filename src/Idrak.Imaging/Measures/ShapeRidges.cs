// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The straight lines printed or drawn on a page, found on its pixels: a line's pixels are darker than those a few pixels
/// away on both sides of it, so lines are found by the contrast right at them, whatever the tone around them is (a line on
/// tinted ground too), and the inside of a dark area is none. Such pixels in long runs, row after row, make a line that may
/// climb and sag a little, as on a scan laid askew or a photographed page. How wide a line is comes from how dark it is
/// across, which tells widths finer than a pixel.
/// </summary>
internal sealed class ShapeRidges
{
    /// <summary>A line on the page: its ends, how wide it is, and its colour.</summary>
    internal readonly record struct Ridge(float X0, float Y0, float X1, float Y1, float Width, ShapeColour Ink, bool Level)
    {
        public float Length => Level ? X1 - X0 : Y1 - Y0;

        /// <summary>How far it leans from its direction (level or upright): the tangent, as the page is turned clockwise.</summary>
        public float Lean => Level ? (Y1 - Y0) / Math.Max(1, X1 - X0) : -(X1 - X0) / Math.Max(1, Y1 - Y0);
    }

    // A run of a line's pixels: its row, its columns [First, End). Of an upright line: its column and its rows.
    private readonly record struct Run(int Row, int First, int End);

    // How much darker than both sides a line's pixel is, in grey levels.
    private const int Contrast = 16;

    // A run may miss this many pixels and still go on, and goes on through ink (another line crossing it), as wide as two
    // of the widest lines at most.
    private const int Miss = 2;
    private const int Inked = 255 - 2 * Contrast;

    // A line leans this much at most (the tangent).
    private const float MostLean = 0.12f;

    // The places a line's width and colour are read at, at most; the share of them where it is about as wide as in the
    // middle of all (no letter hangs on it), and the share of all places along it that are dark: letters in a row are neither.
    private const int Samples = 96;
    private const float Clean = 0.68f, Unbroken = 0.93f;

    private readonly ShapeGround _ground;
    private readonly int _width, _height, _near, _far, _shortest;
    private readonly float _least;

    private ShapeRidges(ShapeGround ground, ShapeSettings settings)
    {
        (_ground, _width, _height) = (ground, ground.Width, ground.Height);
        _near = Math.Max(2, (int)MathF.Round(0.0025f * _width));
        _far = Math.Max(_near + 1, (int)MathF.Ceiling(settings.LineMost * _width) + 1);
        _shortest = Math.Max(8, _width / 110);
        _least = 0.5f * settings.LineLeast * _width;
    }

    /// <summary>The level and upright lines of <paramref name="ground"/>.</summary>
    public static List<Ridge> Find(ShapeGround ground, ShapeSettings settings)
    {
        var find = new ShapeRidges(ground, settings);
        var lines = new List<Ridge>();
        if (ground.Width > 4 * find._far && ground.Height > 4 * find._far)
        {
            find.Chains(find.LevelRuns(), true, lines);
            find.Chains(find.UprightRuns(), false, lines);
        }

        return lines;
    }

    // Marks the pixels of a row that are a line's: darker by the contrast than both `a` and `b`, at either distance.
    private static void Mark(ReadOnlySpan<byte> row, ReadOnlySpan<byte> a, ReadOnlySpan<byte> b, ReadOnlySpan<byte> c, ReadOnlySpan<byte> d, Span<byte> marks)
    {
        int x = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var contrast = new Vector<byte>(Contrast - 1);
            for (; x <= row.Length - Vector<byte>.Count; x += Vector<byte>.Count)
            {
                var here = new Vector<byte>(row[x..]);
                var near = Vector.Min(new Vector<byte>(a[x..]), new Vector<byte>(b[x..]));
                var far = Vector.Min(new Vector<byte>(c[x..]), new Vector<byte>(d[x..]));
                var most = Vector.Max(near, far);
                // Saturating subtraction: the larger of the two less this one, 0 where this one is brighter.
                Vector.GreaterThan(Vector.Max(most, here) - here, contrast).CopyTo(marks[x..]);
            }
        }

        for (; x < row.Length; x++)
        {
            marks[x] = Math.Max(Math.Min(a[x], b[x]), Math.Min(c[x], d[x])) - row[x] >= Contrast ? (byte)255 : (byte)0;
        }
    }

    private List<Run> LevelRuns()
    {
        var runs = new List<Run>();
        var marks = new byte[_width];
        var grey = _ground.Grey;
        ReadOnlySpan<byte> Row(ReadOnlySpan<byte> all, int y) => all.Slice(Math.Clamp(y, 0, _height - 1) * _width, _width);
        for (int y = 1; y < _height - 1; y++)
        {
            var row = Row(grey, y);
            Mark(row, Row(grey, y - _near), Row(grey, y + _near), Row(grey, y - _far), Row(grey, y + _far), marks);
            for (int x = 0; x < _width;)
            {
                int skip = marks.AsSpan(x).IndexOf((byte)255);
                if (skip < 0)
                {
                    break;
                }

                int first = x + skip, end = first;
                while (true)
                {
                    int length = marks.AsSpan(end).IndexOf((byte)0);
                    end = length < 0 ? _width : end + length;
                    int through = end;
                    while (through < _width && through - end < 2 * _far && row[through] < Inked)
                    {
                        through++;
                    }

                    int gap = through + 1 >= _width ? -1 : marks.AsSpan(through, Math.Min(Miss + 1, _width - through)).IndexOf((byte)255);
                    if (gap < 0)
                    {
                        break;
                    }

                    end = through + gap;
                }

                if (end - first >= _shortest)
                {
                    runs.Add(new Run(y, first, end));
                }

                x = end + 1;
            }
        }

        return runs;
    }

    // Runs down the columns, gathered row by row: each column keeps where its run began and when it was last a line's.
    private List<Run> UprightRuns()
    {
        var runs = new List<Run>();
        var marks = new byte[_width];
        var from = new int[_width];
        var last = new int[_width];
        var inked = new int[_width];
        Array.Fill(from, -1);
        // A row with its edges repeated on both sides, so that every pixel has its neighbours.
        var padded = new byte[_width + 2 * _far];
        for (int y = 0; y <= _height; y++)
        {
            ReadOnlySpan<byte> row = y < _height ? _ground.Grey.Slice(y * _width, _width) : [];
            if (y < _height)
            {
                row.CopyTo(padded.AsSpan(_far));
                padded.AsSpan(0, _far).Fill(row[0]);
                padded.AsSpan(_far + _width).Fill(row[^1]);
                Mark(row, padded.AsSpan(_far - _near, _width), padded.AsSpan(_far + _near, _width), padded.AsSpan(0, _width), padded.AsSpan(2 * _far, _width), marks);
            }
            else
            {
                marks.AsSpan().Clear();
            }

            for (int x = 0; x < marks.Length; x++)
            {
                if (marks[x] != 0)
                {
                    from[x] = from[x] < 0 ? y : from[x];
                    last[x] = inked[x] = y;
                }
                else if (from[x] >= 0)
                {
                    inked[x] = !row.IsEmpty && row[x] < Inked && inked[x] == y - 1 && y - last[x] <= 2 * _far ? y : inked[x];
                    if (y - inked[x] <= Miss && y < _height)
                    {
                        continue;
                    }

                    if (last[x] + 1 - from[x] >= _shortest)
                    {
                        runs.Add(new Run(x, from[x], last[x] + 1));
                    }

                    from[x] = -1;
                }
            }
        }

        runs.Sort((a, b) => a.Row != b.Row ? a.Row.CompareTo(b.Row) : a.First.CompareTo(b.First));
        return runs;
    }

    // Runs of neighbouring rows that touch, as lines.
    private void Chains(List<Run> runs, bool level, List<Ridge> lines)
    {
        var all = CollectionsMarshal.AsSpan(runs);
        var set = new int[all.Length];
        int above = 0;
        for (int i = 0; i < all.Length; i++)
        {
            set[i] = i;
            while (all[above].Row < all[i].Row - 1)
            {
                above++;
            }

            for (int k = above; k < i && all[k].Row < all[i].Row && all[k].First <= all[i].End + 1; k++)
            {
                if (all[k].End >= all[i].First - 1)
                {
                    int a = Root(set, i), b = Root(set, k);
                    set[Math.Max(a, b)] = Math.Min(a, b);
                }
            }
        }

        // Each line's sums: how many pixels, their middle and how they spread, from which its way follows.
        var sums = new Dictionary<int, (double N, double X, double Y, double XX, double XY, double YY, int First, int End, int Top, int Bottom)>();
        for (int i = 0; i < all.Length; i++)
        {
            var run = all[i];
            double n = run.End - run.First, x = (run.First + run.End) / 2.0, y = run.Row + 0.5;
            ref var s = ref CollectionsMarshal.GetValueRefOrAddDefault(sums, Root(set, i), out bool known);
            s = known ? (s.N + n, s.X + n * x, s.Y + n * y, s.XX + n * (x * x + n * n / 12), s.XY + n * x * y, s.YY + n * y * y, Math.Min(s.First, run.First), Math.Max(s.End, run.End), s.Top, run.Row)
                : (n, n * x, n * y, n * (x * x + n * n / 12), n * x * y, n * y * y, run.First, run.End, run.Row, run.Row);
        }

        foreach (var s in sums.Values)
        {
            float length = s.End - s.First;
            if (length < _least)
            {
                continue;
            }

            double mx = s.X / s.N, my = s.Y / s.N, xx = s.XX / s.N - mx * mx, xy = s.XY / s.N - mx * my, yy = s.YY / s.N - my * my;
            double lean = xx > 0 ? xy / xx : 0, off = Math.Sqrt(Math.Max(0, yy - lean * xy)), thick = s.N / length;
            if (Math.Abs(lean) > MostLean || s.N < 0.8 * length || thick > 1.6 * _far || off > 0.4 * thick + Math.Max(0.8, 0.004 * length))
            {
                continue;
            }

            if (Read(s.First, s.End, (float)(my - lean * mx), (float)lean, level) is { } line)
            {
                lines.Add(line);
            }
        }
    }

    // A line's width and colour, read across it at places along it; null when most of them show more than a line (a letter's
    // long stroke, with the rest of the letter on it).
    private Ridge? Read(int first, int end, float at, float lean, bool level)
    {
        int count = Math.Min(Samples, end - first);
        Span<float> areas = stackalloc float[Samples], darks = stackalloc float[Samples], grounds = stackalloc float[Samples];
        Span<int> places = stackalloc int[Samples];
        var grey = _ground.Grey;
        int across = level ? _height : _width, step = level ? _width : 1, along = level ? 1 : _width, read = 0, crossed = 0, reach = _far;
        for (int k = 0; k < count; k++)
        {
            int place = first + (int)((k + 0.5f) * (end - first) / count), middle = (int)(at + lean * (place + 0.5f));
            // The darkest pixel within the line's own spread of its way: it sags a little.
            int best = -1, darkest = 256;
            for (int d = -_near; d <= _near; d++)
            {
                int c = middle + d;
                if (c >= 0 && c < across && grey[place * along + c * step] < darkest)
                {
                    (best, darkest) = (c, grey[place * along + c * step]);
                }
            }

            if (best < 0)
            {
                continue;
            }

            // Out to both sides until the tone no longer rises: what is there is the ground the line lies on.
            int low = best, high = best;
            while (low > 0 && best - low < reach && grey[place * along + (low - 1) * step] > grey[place * along + low * step] || low > 0 && best - low < reach && grey[place * along + (low - 1) * step] < darkest + Contrast)
            {
                low--;
            }

            while (high < across - 1 && high - best < reach && grey[place * along + (high + 1) * step] > grey[place * along + high * step] || high < across - 1 && high - best < reach && grey[place * along + (high + 1) * step] < darkest + Contrast)
            {
                high++;
            }

            if (best - low >= reach && high - best >= reach)
            {
                crossed++;                                                       // another line crosses it here
                continue;
            }

            float ground = Math.Min(grey[place * along + low * step], grey[place * along + high * step]), area = 0;
            for (int c = low; c <= high; c++)
            {
                area += Math.Max(0, ground - grey[place * along + c * step]);
            }

            if (ground - darkest < Contrast / 2)
            {
                continue;                                                        // a gap in the line, or no ground on one side
            }

            (areas[read], darks[read], grounds[read], places[read]) = (area, ground - darkest, ground, place * along + best * step);
            read++;
        }

        if (read < 0.6f * (count - crossed) || read < 0.4f * count || read == 0)
        {
            return null;
        }

        Span<float> order = stackalloc float[Samples];
        darks[..read].CopyTo(order);
        order[..read].Sort();
        float dark = order[(int)(0.85f * (read - 1))];                           // the line where a pixel lies whole on it
        areas[..read].CopyTo(order);
        order[..read].Sort();
        float whole = order[read / 2], width = whole / dark;
        grounds[..read].CopyTo(order);
        order[..read].Sort();
        if (Dark(first, end, at, lean, level, order[read / 2] - 0.45f * dark) < Unbroken)
        {
            return null;
        }

        int clean = 0;
        double red = 0, green = 0, blue = 0;
        int seen = 0;
        for (int k = 0; k < read; k++)
        {
            clean += areas[k] <= 1.5f * whole + 0.4f * dark && areas[k] >= 0.45f * whole ? 1 : 0;
            if (darks[k] >= 0.75f * dark)
            {
                var colour = _ground[places[k] % _width, places[k] / _width];
                (red, green, blue, seen) = (red + colour.Red, green + colour.Green, blue + colour.Blue, seen + 1);
            }
        }

        if (clean < Clean * (count - crossed) || width > _far)
        {
            return null;
        }

        var ink = seen == 0 ? new ShapeColour(0, 0, 0) : new ShapeColour((float)(red / seen), (float)(green / seen), (float)(blue / seen));
        float y0 = at + lean * first, y1 = at + lean * end;
        return level ? new Ridge(first, y0, end, y1, width, ink, true) : new Ridge(y0, first, y1, end, width, ink, false);
    }

    // The share of a line's places that are as dark as `tone`.
    private float Dark(int first, int end, float at, float lean, bool level, float tone)
    {
        var grey = _ground.Grey;
        int across = level ? _height : _width, step = level ? _width : 1, along = level ? 1 : _width, every = Math.Max(1, (end - first) / 400), hits = 0, all = 0;
        for (int place = first; place < end; place += every, all++)
        {
            int middle = (int)(at + lean * (place + 0.5f)), least = 255;
            for (int d = -_near; d <= _near; d++)
            {
                least = Math.Min(least, grey[place * along + Math.Clamp(middle + d, 0, across - 1) * step]);
            }

            hits += least <= tone ? 1 : 0;
        }

        return hits / (float)Math.Max(1, all);
    }

    private static int Root(int[] set, int k)
    {
        while (set[k] != k)
        {
            set[k] = set[set[k]];
            k = set[k];
        }

        return k;
    }
}
