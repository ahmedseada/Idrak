// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>A connected part of a page's ink: its columns [Left, End), its rows [Top, Bottom), its pixels and how many of them are well inked.</summary>
internal readonly record struct InkPart(int Left, int Top, int End, int Bottom, int Ink, int Strong)
{
    public int Width => End - Left;

    public int Height => Bottom - Top;

    public float MiddleX => (Left + End) / 2f;

    public float MiddleY => (Top + Bottom) / 2f;
}

/// <summary>A straight run of ink kept as a wall: its column and its rows [Top, Bottom).</summary>
internal readonly record struct InkWall(int Column, int Top, int Bottom);

/// <summary>
/// A page's ink as the line segmenter "linked" sees it: each pixel against the ground around it, not against one level for
/// the whole page, so print on a tint, pale print and light words on a dark bar are ink too. Two masks, a byte a pixel
/// (<see cref="Weak"/>: part of a stroke, <see cref="Strong"/>: surely ink, 0: ground): darker than the ground everywhere,
/// and, where the ground is tinted or dark, lighter than it.
/// </summary>
internal static class LineInk
{
    /// <summary>A mask's value for a pixel that belongs to a stroke only beside strong ones.</summary>
    public const byte Weak = 1;

    /// <summary>A mask's value for a pixel that is surely ink.</summary>
    public const byte Strong = 2;

    // The paper's brightness is the level most of a block's lighter pixels reach: this share of them is darker.
    private const double PaperShare = 0.85;

    // A page is this many blocks across its shorter side; the blocks that tell a tint from paper are half as wide.
    private const int BlocksAcross = 39;

    // A dark ground never counts as darker than this, so the noise of a black area is no ink.
    private const float DarkestGround = 0.3f;

    // Strokes thinner than a pixel of a small page are paler than the same strokes on a large one: once it is enlarged, this share
    // of the contrast is asked for, or letters fall to pieces.
    private const double PaleStrokes = 0.87;

    // A ground darker than this is dark on any page, also on one without any lighter paper.
    private const float DarkGround = 0.42f;

    /// <summary>
    /// Fills <paramref name="dark"/> (and <paramref name="light"/>, when the page has a tinted or dark place) with the ink of
    /// <paramref name="grey"/>; false when nothing on the page is tinted or dark, and <paramref name="light"/> is left as it was.
    /// <paramref name="paper"/> is the page's own brightness; <paramref name="enlarged"/> how many times larger than the page this
    /// picture of it is, and as much larger the surroundings a pixel is held against are.
    /// </summary>
    public static bool Fill(ReadOnlySpan<byte> grey, int width, int height, LineSegmentationOptions options, Span<byte> dark, Span<byte> light, out float paper, double enlarged = 1)
    {
        int block = Math.Max((int)Math.Round(16 * enlarged), (int)Math.Round(Math.Min(width, height) / (double)BlocksAcross)), small = Math.Max(8, block / 2);
        var ground = Smooth(Levels(grey, width, height, block, PaperShare, out int across, out int down), across, down);
        var middle = Levels(grey, width, height, small, 0.5, out int wide, out int tall);
        var lower = Levels(grey, width, height, small, 0.25, out _, out _);
        paper = Upper(ground);
        float tintBelow = Math.Max((float)options.TintedGround * paper, DarkGround);
        var tint = Tints(middle, Solid(grey, width, height, small, tintBelow), lower, wide, tall, tintBelow, out var tintLevel, out bool any);
        if (paper < options.TintedGround)
        {
            // No paper at all: the page is coloured all over, and no place of it is darker than the page itself. Every place is
            // then a tint, its level the page's own tone: a block's middle would be pulled down by heavy letters, and the
            // ground between their strokes would pass for light words.
            any = true;
            for (int i = 0; i < tint.Length; i++)
            {
                if (!tint[i])
                {
                    int here = Math.Min(i / wide * small / block, down - 1) * across + Math.Min(i % wide * small / block, across - 1);
                    (tint[i], tintLevel[i]) = (true, Math.Min(paper, ground[here]));
                }
            }
        }

        double pale = enlarged > 1 ? PaleStrokes : 1;
        float strong = (float)(pale * options.InkContrast), weak = (float)(pale * Math.Min(options.StrokeContrast, options.InkContrast)), lighter = (float)options.LightContrast;
        var rowGround = ArrayPool<float>.Shared.Rent(across);
        var left = ArrayPool<int>.Shared.Rent(width);
        var share = ArrayPool<float>.Shared.Rent(width);
        try
        {
            for (int x = 0; x < width; x++)
            {
                float at = Math.Clamp((x + 0.5f) / block - 0.5f, 0, across - 1);
                left[x] = (int)at;
                share[x] = at - left[x];
            }

            for (int y = 0; y < height; y++)
            {
                float at = Math.Clamp((y + 0.5f) / block - 0.5f, 0, down - 1), down1 = at - (int)at;
                int above = (int)at * across, below = Math.Min((int)at + 1, down - 1) * across, tints = Math.Min(y / small, tall - 1) * wide;
                for (int k = 0; k < across; k++)
                {
                    rowGround[k] = ground[above + k] * (1 - down1) + ground[below + k] * down1;
                }

                var source = grey.Slice(y * width, width);
                var darkRow = dark.Slice(y * width, width);
                for (int x = 0; x < width; x++)
                {
                    int k = left[x];
                    float g = rowGround[k] * (1 - share[x]) + rowGround[Math.Min(k + 1, across - 1)] * share[x], v = source[x] / 255f;
                    if (any && tint[tints + Math.Min(x / small, wide - 1)])
                    {
                        g = tintLevel[tints + Math.Min(x / small, wide - 1)];
                        light[y * width + x] = v > g + lighter ? Strong : v > g + 0.8f * lighter ? Weak : (byte)0;
                    }
                    else if (any)
                    {
                        light[y * width + x] = 0;
                    }

                    float below1 = g - v, scale = Math.Max(g, DarkestGround);
                    darkRow[x] = below1 > strong * scale ? Strong : below1 > weak * scale ? Weak : (byte)0;
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowGround);
            ArrayPool<int>.Shared.Return(left);
            ArrayPool<float>.Shared.Return(share);
        }

        return any;
    }

    /// <summary>
    /// The connected parts of <paramref name="mask"/> (the eight neighbours join), in raster order of their first pixel: runs
    /// joined with union-find. Parts of fewer than <paramref name="least"/> pixels, and those with hardly a strong one, are left out.
    /// </summary>
    public static List<InkPart> Parts(ReadOnlySpan<byte> mask, int width, int height, int least)
    {
        var joined = new RunJoiner();
        for (int y = 0; y < height; y++)
        {
            var row = mask.Slice(y * width, width);
            for (int x = 0; x < width;)
            {
                int skip = row[x..].IndexOfAnyExcept((byte)0);
                if (skip < 0)
                {
                    break;
                }

                int first = x + skip, length = row[first..].IndexOf((byte)0), end = length < 0 ? width : first + length;
                joined.Add(y, first, end, row[first..end].Count(Strong));
                x = end;
            }
        }

        var parts = new List<InkPart>();
        foreach (var p in joined.Finish())
        {
            if (p.Ink >= least && p.Strong >= Math.Max(2, 0.12 * p.Ink))
            {
                parts.Add(p);
            }
        }

        return parts;
    }

    /// <summary>
    /// The straight lines of <paramref name="mask"/> that are rules, not strokes: long for the letters (<paramref name="tall"/>
    /// rows, <paramref name="wide"/> columns) and thin for their length. Erased from the mask with a pixel on either side; the
    /// upright ones are given back, column by column, as walls no line of text passes. A stretched stroke of a word (not long
    /// for the page, as thick as the letters' strokes) stays.
    /// </summary>
    public static InkWall[] TakeRules(Span<byte> mask, int width, int height, int tall, int wide, float letter)
    {
        // Upright runs: every column's run is followed down the page, row by row (the array's order).
        var upright = new List<InkWall>();
        var start = ArrayPool<int>.Shared.Rent(width);
        try
        {
            start.AsSpan(0, width).Fill(-1);
            for (int y = 0; y <= height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    bool ink = y < height && mask[y * width + x] != 0;
                    if (ink)
                    {
                        if (start[x] < 0)
                        {
                            start[x] = y;
                        }
                    }
                    else if (start[x] >= 0)
                    {
                        if (y - start[x] >= tall)
                        {
                            upright.Add(new InkWall(x, start[x], y));
                        }

                        start[x] = -1;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(start);
        }

        var level = new List<(int Row, int First, int End)>();
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> row = mask.Slice(y * width, width);
            for (int x = 0; x < width;)
            {
                int skip = row[x..].IndexOfAnyExcept((byte)0);
                if (skip < 0)
                {
                    break;
                }

                int first = x + skip, length = row[first..].IndexOf((byte)0), end = length < 0 ? width : first + length;
                if (end - first >= wide)
                {
                    level.Add((y, first, end));
                }

                x = end;
            }
        }

        upright.Sort((a, b) => a.Column != b.Column ? a.Column.CompareTo(b.Column) : a.Top.CompareTo(b.Top));
        var walls = new List<InkWall>();
        var joined = new RunJoiner();
        foreach (var r in upright)
        {
            joined.Add(r.Column, r.Top, r.Bottom, 0);
        }

        var groups = joined.Finish();
        for (int i = 0; i < upright.Count; i++)
        {
            var g = groups[joined.PartOf(i)];                                        // a group's columns are its rows here
            if (Thin(g.Ink, g.Width, letter))
            {
                walls.Add(upright[i]);
            }
        }

        joined = new RunJoiner();
        foreach (var (row, first, end) in level)
        {
            joined.Add(row, first, end, 0);
        }

        groups = joined.Finish();
        var erase = new List<(int Row, int First, int End)>();
        var keep = new List<(int Row, int First, int End, byte[] Was)>();
        for (int i = 0; i < level.Count; i++)
        {
            var g = groups[joined.PartOf(i)];
            if (!Thin(g.Ink, g.Width, letter))
            {
                continue;
            }

            if (g.Width < 0.25 * width && g.Width < 9 * letter && g.Height >= Math.Max(2, 0.14 * letter))
            {
                keep.Add((level[i].Row, level[i].First, level[i].End, mask.Slice(level[i].Row * width + level[i].First, level[i].End - level[i].First).ToArray()));
            }
            else
            {
                erase.Add(level[i]);
            }
        }

        foreach (var w in walls)
        {
            int from = Math.Max(0, w.Column - 1), to = Math.Min(width, w.Column + 2);
            for (int y = w.Top; y < w.Bottom; y++)
            {
                mask[(y * width + from)..(y * width + to)].Clear();
            }
        }

        foreach (var (row, first, end) in erase)
        {
            for (int y = Math.Max(0, row - 1); y <= Math.Min(height - 1, row + 1); y++)
            {
                mask.Slice(y * width + first, end - first).Clear();
            }
        }

        foreach (var (row, first, end, was) in keep)
        {
            was.CopyTo(mask.Slice(row * width + first, end - first));
        }

        return [.. walls];

        static bool Thin(int ink, int length, float letter)
        {
            double thick = ink / (double)Math.Max(1, length);
            return thick <= Math.Max(3.5, 0.09 * length) && thick <= Math.Max(4, 0.35 * letter);
        }
    }

    // Whether two or more of a block's rows are darker than `below` from side to side.
    private static bool[] Solid(ReadOnlySpan<byte> grey, int width, int height, int block, float below)
    {
        int across = (width + block - 1) / block, down = (height + block - 1) / block;
        byte limit = (byte)Math.Clamp(below * 255, 0, 255);
        var rows = new int[across * down];
        for (int y = 0; y < height; y++)
        {
            var row = grey.Slice(y * width, width);
            int at = y / block * across;
            for (int k = 0; k < across; k++)
            {
                int whole = 1;
                foreach (byte v in row[(k * block)..Math.Min(width, (k + 1) * block)])
                {
                    whole &= v < limit ? 1 : 0;
                }

                rows[at + k] += whole;
            }
        }

        return Array.ConvertAll(rows, r => r >= 2);
    }

    // The blocks with a tinted or dark ground, and its level. Blocks that are mostly dark make a tint when they fill the place
    // around them, a part of a larger such place, or a stretch of their row (a bar), and enough of them have rows without any
    // gap (a tint goes on over and under its words; heavy letters have gaps in every row). The blocks a tint's edge runs
    // through belong to it.
    private static bool[] Tints(float[] middle, bool[] solid, float[] lower, int across, int down, float below, out float[] level, out bool any)
    {
        int n = middle.Length;
        double[] dark = new double[n], levels = new double[n], whole = new double[n];
        any = false;
        for (int i = 0; i < n; i++)
        {
            if (middle[i] < below)
            {
                (dark[i], levels[i], whole[i]) = (1, middle[i], solid[i] ? 1 : 0);
                any = true;
            }
        }

        var tint = new bool[n];
        level = new float[n];
        if (!any)
        {
            return tint;
        }

        double[] near = Mean(dark, across, down, 2, 2), far = Mean(dark, across, down, 8, 8), along = Mean(dark, across, down, 6, 0);
        double[] wholeNear = Mean(whole, across, down, 2, 2), wholeAlong = Mean(whole, across, down, 6, 0);
        double[] levelNear = Mean(levels, across, down, 2, 2), darkAround = Mean(dark, across, down, 6, 6), levelAround = Mean(levels, across, down, 6, 6), levelAlong = Mean(levels, across, down, 6, 0);
        any = false;
        for (int i = 0; i < n; i++)
        {
            bool bar = along[i] > 0.75 && wholeAlong[i] > 0.7 * along[i];
            tint[i] = ((near[i] > 0.6 || (far[i] > 0.5 && near[i] > 0.2)) && wholeNear[i] > 0.6 * near[i]) || bar;
            level[i] = (float)(bar ? levelAlong[i] / along[i] : near[i] < 0.3 ? levelAround[i] / Math.Max(darkAround[i], 1e-3) : levelNear[i] / near[i]);
            any |= tint[i];
        }

        if (any)
        {
            var inner = tint.AsSpan().ToArray();
            for (int i = 0; i < n; i++)
            {
                if (!inner[i] && lower[i] < below)
                {
                    int from = i >= across && inner[i - across] ? i - across : i + across < n && inner[i + across] ? i + across : -1;
                    if (from >= 0)
                    {
                        (tint[i], level[i]) = (true, level[from]);
                    }
                }
            }
        }

        return tint;
    }

    // The level a share of each block's pixels is darker than, in [0, 1]: one histogram a block, filled row by row.
    private static float[] Levels(ReadOnlySpan<byte> grey, int width, int height, int block, double share, out int across, out int down)
    {
        (across, down) = ((width + block - 1) / block, (height + block - 1) / block);
        var levels = new float[across * down];
        var counts = new int[across * 256];
        for (int b = 0; b < down; b++)
        {
            counts.AsSpan().Clear();
            int from = b * block, to = Math.Min(height, from + block);
            for (int y = from; y < to; y++)
            {
                var row = grey.Slice(y * width, width);
                for (int k = 0; k < across; k++)
                {
                    var bins = counts.AsSpan(k * 256, 256);
                    foreach (byte v in row[(k * block)..Math.Min(width, (k + 1) * block)])
                    {
                        bins[v]++;
                    }
                }
            }

            for (int k = 0; k < across; k++)
            {
                var bins = counts.AsSpan(k * 256, 256);
                int pixels = (to - from) * (Math.Min(width, (k + 1) * block) - k * block), need = Math.Max(1, (int)Math.Ceiling(share * pixels)), seen = 0, v = 0;
                while (v < 255 && (seen += bins[v]) < need)
                {
                    v++;
                }

                levels[b * across + k] = v / 255f;
            }
        }

        return levels;
    }

    // Each block the middle of itself and its eight neighbours (the border's blocks repeated outwards): a block that a
    // picture or a large letter fills takes the paper's level around it.
    private static float[] Smooth(float[] q, int across, int down)
    {
        var smooth = new float[q.Length];
        Span<float> nine = stackalloc float[9];
        for (int y = 0; y < down; y++)
        {
            for (int x = 0; x < across; x++)
            {
                int n = 0;
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        nine[n++] = q[Math.Clamp(y + dy, 0, down - 1) * across + Math.Clamp(x + dx, 0, across - 1)];
                    }
                }

                nine.Sort();
                smooth[y * across + x] = nine[4];
            }
        }

        return smooth;
    }

    // The mean over the blocks up to r columns and q rows away (the border's repeated outwards), along rows, then columns.
    private static double[] Mean(double[] values, int across, int down, int r, int q)
    {
        var rows = new double[values.Length];
        var mean = new double[values.Length];
        for (int y = 0; y < down; y++)
        {
            for (int x = 0; x < across; x++)
            {
                double sum = 0;
                for (int d = -r; d <= r; d++)
                {
                    sum += values[y * across + Math.Clamp(x + d, 0, across - 1)];
                }

                rows[y * across + x] = sum;
            }
        }

        double all = (2 * r + 1) * (2 * q + 1);
        for (int y = 0; y < down; y++)
        {
            for (int d = -q; d <= q; d++)
            {
                int from = Math.Clamp(y + d, 0, down - 1) * across;
                for (int x = 0; x < across; x++)
                {
                    mean[y * across + x] += rows[from + x] / all;
                }
            }
        }

        return mean;
    }

    // The page's paper: three quarters of its blocks are no lighter.
    private static float Upper(float[] q)
    {
        var sorted = q.AsSpan().ToArray();
        Array.Sort(sorted);
        return sorted[(int)((sorted.Length - 1) * 0.75)];
    }

    // Joins runs of ink given in order of their row, then of their first pixel, into connected parts (union-find; a set's
    // root is its smallest number, so parts come out in the order of their first runs).
    private sealed class RunJoiner
    {
        private readonly List<(int Row, int First, int End, int Strong, int Part)> _runs = [];
        private readonly List<int> _parent = [];
        private int[] _number = [];
        private int _row = int.MinValue, _above, _aboveEnd, _here;

        public void Add(int row, int first, int end, int strong)
        {
            if (row != _row)
            {
                (_above, _aboveEnd) = row == _row + 1 ? (_here, _runs.Count) : (_runs.Count, _runs.Count);
                (_row, _here) = (row, _runs.Count);
            }

            var runs = CollectionsMarshal.AsSpan(_runs);
            while (_above < _aboveEnd && runs[_above].End < first)
            {
                _above++;                                                                // wholly before this run and the next ones
            }

            int part = -1;
            for (int k = _above; k < _aboveEnd && runs[k].First <= end; k++)
            {
                int other = Root(runs[k].Part);
                if (part < 0)
                {
                    part = other;
                }
                else if (part != other)
                {
                    int small = Math.Min(part, other);
                    _parent[Math.Max(part, other)] = small;
                    part = small;
                }
            }

            if (part < 0)
            {
                part = _parent.Count;
                _parent.Add(part);
            }

            _runs.Add((row, first, end, strong, part));
        }

        /// <summary>The parts, numbered; <see cref="PartOf"/> then tells a run's.</summary>
        public InkPart[] Finish()
        {
            _number = new int[_parent.Count];
            int count = 0;
            for (int k = 0; k < _number.Length; k++)
            {
                _number[k] = _parent[k] == k ? count++ : _number[_parent[k]];            // a parent is smaller: already numbered
            }

            var parts = new InkPart[count];
            Array.Fill(parts, new InkPart(int.MaxValue, int.MaxValue, 0, 0, 0, 0));
            foreach (var (row, first, end, strong, part) in _runs)
            {
                ref var p = ref parts[_number[part]];
                p = new InkPart(Math.Min(p.Left, first), Math.Min(p.Top, row), Math.Max(p.End, end), Math.Max(p.Bottom, row + 1), p.Ink + end - first, p.Strong + strong);
            }

            return parts;
        }

        public int PartOf(int run) => _number[_runs[run].Part];

        private int Root(int part)
        {
            while (_parent[part] != part)
            {
                part = _parent[part] = _parent[_parent[part]];
            }

            return part;
        }
    }
}
