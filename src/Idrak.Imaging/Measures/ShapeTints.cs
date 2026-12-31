// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The areas of a page that are neither paper nor ink, from its blocks: rectangles of one tint (with their edges to the
/// pixel), pictures (rectangles of many tones), and pale marks over a good part of the page.
/// </summary>
internal sealed class ShapeTints
{
    // A tinted block is this much darker than the paper; blocks this alike are of one tint.
    private const int Tinted = 9, Alike = 12;

    // An area no darker than this is one only when it is several blocks wide: the paper's own shade changes by as much.
    private const int Faint = 18;

    // Bars: how much the tone changes from a pixel to the next across them, on average, and how many times as much as down them.
    private const int BarContrast = 14, BarSame = 7;

    // A broad bar or space of a code fills so many blocks at most, whose tone changes by no more than this down them.
    private const int BroadBlocks = 2, EvenDown = 2, LowBars = 4;

    // A pale mark is this much darker than the paper around it, and four times the paper's grain more.
    private const int Finest = 4;

    // A pale mark's strokes are no wider than twice this many blocks; a block is one's when this share of it is pale.
    private const int Around = 6;
    private const float PaleShare = 0.22f;

    // Its strokes are broad: this share of its blocks lies whole in them, or nearly (thin pale print has none such).
    private const float WholeShare = 0.8f, BroadShare = 0.12f;

    // The share of its box a tinted area covers from which on it is a rectangle.
    private const float Rectangular = 0.78f;

    private readonly ShapeView _view;
    private readonly ShapeGround _ground;
    private readonly ShapeSettings _settings;
    private readonly int _width, _height;
    private readonly List<FoundShape> _found;
    private readonly int _grain;

    private ShapeTints(ShapeView view, List<FoundShape> found, bool grained)
    {
        (_view, _ground, _settings, _width, _height, _found) = (view, view.Ground, view.Settings, view.Width, view.Height, found);
        _grain = grained ? Grain() : 0;
    }

    /// <summary>
    /// Adds the areas of one tint to <paramref name="fills"/> (those that lie on one there already left out), and the
    /// pictures and pale marks to <paramref name="found"/>. Gives how grainy the paper is: the change of tone
    /// from one pixel to the next, which a pale mark must stand out of.
    /// </summary>
    public static int Find(ShapeView view, List<FilledArea> fills, List<FoundShape> found)
    {
        var tints = new ShapeTints(view, found, true);
        tints.Tints(fills);
        return tints._grain;
    }

    /// <summary>Adds the rows of bars to <paramref name="found"/>.</summary>
    public static void FindBars(ShapeView view, List<FoundShape> found) => new ShapeTints(view, found, false).Bars();

    // Rows of upright bars: blocks whose tone changes much across them and hardly down them, side by side.
    private void Bars()
    {
        const int Side = ShapeGround.Block;
        int across = _width / Side, down = _height / Side;
        var bars = new bool[across * down];
        var even = new bool[across * down];
        var bridged = new bool[across * down];
        for (int by = 0; by < down; by++)
        {
            for (int bx = 0; bx < across; bx++)
            {
                int wide = 0, high = 0;
                for (int y = by * Side; y < (by + 1) * Side - 1; y++)
                {
                    var row = _ground.Grey.Slice(y * _width + bx * Side, Side);
                    var next = _ground.Grey.Slice((y + 1) * _width + bx * Side, Side);
                    for (int x = 0; x + 1 < Side; x++)
                    {
                        wide += Math.Abs(row[x] - row[x + 1]);
                        high += Math.Abs(row[x] - next[x]);
                    }
                }

                bars[by * across + bx] = wide >= BarContrast * (Side - 1) * (Side - 1) && BarSame * high <= wide;
                even[by * across + bx] = high < EvenDown * (Side - 1) * (Side - 1);
            }

            // A broad bar, or a broad space, fills blocks of its own between those of the others.
            var line = bars.AsSpan(by * across, across);
            for (int bx = 1; bx + 1 < across; bx++)
            {
                if (!line[bx] && line[bx - 1])
                {
                    int to = bx;
                    while (to < across && to < bx + BroadBlocks && !line[to] && even[by * across + to])
                    {
                        to++;
                    }

                    if (to < across && line[to])
                    {
                        line[bx..to].Fill(true);
                        bridged.AsSpan(by * across + bx, to - bx).Fill(true);
                    }
                }
            }
        }

        foreach (var area in Regions(across, down, i => bars[i], (_, _) => true))
        {
            // A row few of its blocks are in, where the bars only begin or end, is not one of them.
            // Strokes of small letters are bars as high as the letters: what is so low is bars only by the blocks that show them.
            var rows = new int[area.High];
            foreach (int block in area.Blocks)
            {
                rows[block / across - area.Top] += area.High < LowBars && bridged[block] ? 0 : 1;
            }

            int above = 0, under = 0, inRows = rows.Sum();
            for (; above < rows.Length && 2 * rows[above] < area.Wide; above++)
            {
                inRows -= rows[above];
            }

            for (; under < rows.Length - above && 2 * rows[^(under + 1)] < area.Wide; under++)
            {
                inRows -= rows[^(under + 1)];
            }

            (area.Top, area.Bottom) = (area.Top + above, area.Bottom - under);
            float covered = inRows / Math.Max(1f, area.Wide * area.High);
            if (area.Wide < 8 || area.High < 2 || area.Wide < 1.5f * area.High || covered < 0.7f || area.High * Side > 0.1f * _height)
            {
                continue;
            }

            // To the pixel: on over the rows, and the columns, that change as much as those of the blocks do.
            int left = area.Left * Side, top = area.Top * Side, right = area.Right * Side, bottom = area.Bottom * Side;
            float row = Change(top, left, right, bottom - top) * 0.5f;
            for (int k = 0; k < Side && top > 0 && Change(top - 1, left, right, 1) >= row; k++)
            {
                top--;
            }

            for (int k = 0; k < Side && bottom + 1 < _height && Change(bottom, left, right, 1) >= row; k++)
            {
                bottom++;
            }

            for (int k = 0; k < 2 * Side && left > 1 && _ground.Grey.Slice((top + bottom) / 2 * _width + left - Side / 2, Side / 2).ContainsAny(Dark); k++)
            {
                left--;
            }

            for (int k = 0; k < 2 * Side && right + Side < _width && _ground.Grey.Slice((top + bottom) / 2 * _width + right, Side / 2).ContainsAny(Dark); k++)
            {
                right++;
            }

            if (!SameDown(left, top, right, bottom))
            {
                continue;                                                        // a line of letters
            }

            var (x0, y0) = _view.Upright(left, top);
            _found.Add(new FoundShape(ShapeKinds.Bars, ShapeCertainty.Seen, x0, y0, right - left, bottom - top) { Line = "solid", Ink = new ShapeColour(0, 0, 0) });
        }
    }

    // A stroke of a pale mark's letters with text over it reads dark: it is told by being this broad (a share of the page's
    // width) and no longer than this many times that.
    private const float MarkStroke = 0.004f, MarkStrokeLength = 22;

    /// <summary>
    /// Takes out of <paramref name="found"/>, on a page <paramref name="width"/> wide, what are the strokes of a pale mark: pale
    /// lines and what they make, inside it, and short broad ones, whose tone the text over them hides.
    /// </summary>
    public static void Clear(List<FoundShape> found, float pale, float width)
    {
        var marks = found.FindAll(f => f.Kind == ShapeKinds.Watermark);
        Spots(found, marks, pale);
        found.RemoveAll(f => f.Kind is ShapeKinds.Line or ShapeKinds.Underline or ShapeKinds.Box or ShapeKinds.Grid && f.Ink is { } ink
            && (ink.Darkness <= pale || f.Stroke >= MarkStroke * width && Math.Max(f.Width, f.Height) < MarkStrokeLength * f.Stroke)
            && marks.Exists(m => m.Shared(f) > 0.9f && m.Width * m.Height > f.Width * f.Height));
    }

    /// <summary>
    /// Takes out of <paramref name="found"/> the spots of <paramref name="marks"/>: small pale areas inside one, with round corners
    /// or without, where a stroke of it shows between the text's lines.
    /// </summary>
    public static void Spots(List<FoundShape> found, List<FoundShape> marks, float pale) =>
        found.RemoveAll(f => (f.Kind == ShapeKinds.Fill || f is { Kind: ShapeKinds.Box, Line: "none" }) && f.Fill is { } fill && fill.Darkness <= pale
            && marks.Exists(m => m.Shared(f) > 0.9f && m.Width * m.Height > 20 * f.Width * f.Height));

    // The levels that are ink for sure.
    private static readonly System.Buffers.SearchValues<byte> Dark = System.Buffers.SearchValues.Create([.. Enumerable.Range(0, 128).Select(v => (byte)v)]);

    // Whether a place looks the same across near its top and near its foot, as bars do.
    private bool SameDown(int left, int top, int right, int bottom)
    {
        const float From = 0.15f, To = 0.85f, Unlike = 0.5f;                       // where it is looked at; how far the two may differ, over how far each does from its own middle tone
        var one = _ground.Grey.Slice((int)(top + From * (bottom - top)) * _width + left, right - left);
        var other = _ground.Grey.Slice((int)(top + To * (bottom - top)) * _width + left, right - left);
        long sum = 0;
        foreach (byte grey in one)
        {
            sum += grey;
        }

        float middle = sum / (float)Math.Max(1, one.Length), apart = 0, spread = 0;
        for (int x = 0; x < one.Length; x++)
        {
            apart += Math.Abs(one[x] - other[x]);
            spread += Math.Abs(one[x] - middle);
        }

        return apart <= Unlike * spread;
    }

    // How much the tone changes from a pixel to the next along `rows` rows from `top` on, on average.
    private float Change(int top, int left, int right, int rows)
    {
        long sum = 0;
        for (int y = top; y < top + rows; y++)
        {
            var row = _ground.Grey.Slice(y * _width + left, right - left);
            for (int x = 0; x + 1 < row.Length; x++)
            {
                sum += Math.Abs(row[x] - row[x + 1]);
            }
        }

        return sum / (float)Math.Max(1, rows * (right - left - 1));
    }

    // Areas of a tint, pictures and pale marks, from the page's blocks.
    private void Tints(List<FilledArea> fills)
    {
        var (blocks, across, down) = _ground.Blocks();
        const int Side = ShapeGround.Block;
        var taken = new bool[blocks.Length];
        var areas = Regions(across, down, i => blocks[i].Level <= 255 - Tinted, (i, k) => Math.Abs(blocks[i].Level - blocks[k].Level) <= Alike);
        foreach (var area in areas)
        {
            float covered = area.Blocks.Count / (float)(area.Wide * area.High);
            if (Math.Min(area.Wide, area.High) < 2 || Math.Max(area.Wide, area.High) * Side < _settings.Least * _width || covered < Rectangular)
            {
                continue;
            }

            area.Blocks.ForEach(b => taken[b] = true);
            if (area.Wide >= 0.95f * across && area.High >= 0.95f * down)
            {
                continue;                                                        // the paper itself
            }

            // The tone most of its blocks have, and its edges to the pixel.
            var tones = area.Blocks.ConvertAll(b => (int)blocks[b].Level);
            tones.Sort();
            int level = tones[tones.Count / 2];
            var (left, a) = Edge(area.Left * Side, area.Top * Side, area.Bottom * Side, level, true, -1);
            var (right, b) = Edge(area.Right * Side, area.Top * Side, area.Bottom * Side, level, true, 1);
            var (top, c) = Edge(area.Top * Side, area.Left * Side, area.Right * Side, level, false, -1);
            var (bottom, d) = Edge(area.Bottom * Side, area.Left * Side, area.Right * Side, level, false, 1);
            if ((a ? 1 : 0) + (b ? 1 : 0) + (c ? 1 : 0) + (d ? 1 : 0) < 3)
            {
                area.Blocks.ForEach(k => taken[k] = false);
                continue;                                                        // a shadow: its tone comes and goes
            }

            var (x0, y0) = _view.Upright(left, top);
            if (Math.Min(area.Wide, area.High) < (level > 255 - Faint ? 5 : 2) || Even((int)left, (int)top, (int)right, (int)bottom, level) < (Math.Min(area.Wide, area.High) < 4 ? 0.7f : 0.35f))
            {
                area.Blocks.ForEach(b => taken[b] = false);
                continue;                                                        // where strokes meet, not an area
            }

            var fill = new FilledArea(x0, y0, x0 + right - left, y0 + bottom - top, _ground.Mean((int)left, (int)top, (int)right, (int)bottom, level)) { Radius = Round(left, top, right, bottom, level) };
            if (!fills.Exists(f => Overlap(f, fill) > 0.7f))
            {
                fills.Add(fill);
            }
        }

        // What is left of the tinted blocks, whatever their tones: a picture when it is a rectangle of many tones.
        foreach (var area in Regions(across, down, i => !taken[i] && blocks[i].Level <= 255 - Tinted, (_, _) => true))
        {
            float covered = area.Blocks.Count / (float)(area.Wide * area.High), size = area.Wide * area.High / (float)(across * down);
            if (covered < Rectangular || size < 0.004f || Math.Min(area.Wide, area.High) < 5)
            {
                continue;
            }

            area.Blocks.ForEach(b => taken[b] = true);
            var (x0, y0) = _view.Upright(area.Left * Side, area.Top * Side);
            var tones = ShapeTones.Of((dx, dy) => _ground[Math.Min(area.Left * Side + dx, _width - 1), Math.Min(area.Top * Side + dy, _height - 1)], area.Wide * Side, area.High * Side);
            _found.Add(new FoundShape(ShapeKinds.Picture, ShapeCertainty.Seen, x0, y0, area.Wide * Side, area.High * Side) { Tones = tones, Shows = tones is { IsCode: true } ? "code" : null });
        }

        Pale(blocks, taken, across, down);
    }

    // Pale marks over a good part of the page: blocks with neither ink nor clean paper, one after another; those under text
    // cannot say, and do not part them.
    private void Pale(ShapeGround.Tone[] blocks, bool[] taken, int across, int down)
    {
        const int Side = ShapeGround.Block, Reach = 6;
        var pale = new bool[blocks.Length];
        int all = 0;
        var shown = Shown(blocks, across, down);
        for (int i = 0; i < pale.Length; i++)
        {
            // A block beside an area told already holds that area's edge.
            bool beside = taken[i] || i >= across && taken[i - across] || i + across < taken.Length && taken[i + across] || i % across > 0 && taken[i - 1] || (i + 1) % across > 0 && taken[i + 1];
            pale[i] = !beside && blocks[i].Dark < 10 && shown[i] >= PaleShare;
            all += pale[i] ? 1 : 0;
        }

        if (all > 0.6f * pale.Length)
        {
            return;                                                              // the paper's own grain, not a mark on it
        }

        // Each pale block reaches a few blocks far, so that a mark of several pieces is one.
        var reached = new bool[blocks.Length];
        for (int y = 0; y < down; y++)
        {
            for (int x = 0; x < across; x++)
            {
                if (!pale[y * across + x])
                {
                    continue;
                }

                for (int dy = Math.Max(0, y - Reach); dy <= Math.Min(down - 1, y + Reach); dy++)
                {
                    reached.AsSpan(dy * across + Math.Max(0, x - Reach), Math.Min(across, x + Reach + 1) - Math.Max(0, x - Reach)).Fill(true);
                }
            }
        }

        foreach (var area in Regions(across, down, i => reached[i], (_, _) => true))
        {
            int own = area.Blocks.Count(b => pale[b]), whole = area.Blocks.Count(b => pale[b] && shown[b] >= WholeShare);
            float size = area.Wide * area.High / (float)(across * down);
            if (size < _settings.Watermark || area.Wide >= 0.93f * across && area.High >= 0.9f * down || own < 0.08f * area.Wide * area.High || whole < BroadShare * own || Math.Min(area.Wide, area.High) * Side < 0.06f * _width)
            {
                continue;
            }

            var (x0, y0) = _view.Upright((area.Left + Reach) * Side, (area.Top + Reach) * Side);
            _found.Add(new FoundShape(ShapeKinds.Watermark, ShapeCertainty.Likely, x0, y0, Math.Max(Side, (area.Wide - 2 * Reach) * Side), Math.Max(Side, (area.High - 2 * Reach) * Side)) { Ink = Ink(blocks, area.Blocks.FindAll(b => pale[b]), across) });
        }
    }

    // The colour of a pale mark as it would be on white paper: of the pixels of its blocks darker than the paper beside them, less
    // the paper's own.
    private ShapeColour? Ink(ShapeGround.Tone[] blocks, List<int> pale, int across)
    {
        const int Side = ShapeGround.Block;
        int least = Finest + 4 * _grain;
        var (ink, paper) = (new ShapeInkMix(), new ShapeInkMix());
        int step = Math.Max(1, pale.Count / 600);                                // enough of a large one
        for (int k = 0; k < pale.Count; k += step)
        {
            int left = pale[k] % across * Side, top = pale[k] / across * Side, bright = blocks[pale[k]].Bright;
            for (int y = top; y < Math.Min(_height, top + Side); y++)
            {
                for (int x = left; x < Math.Min(_width, left + Side); x++)
                {
                    int level = _ground.Grey[y * _width + x];
                    if (level < bright - least)
                    {
                        ink.Add(_ground[x, y], 1);
                    }
                    else
                    {
                        paper.Add(_ground[x, y], 1);
                    }
                }
            }
        }

        var (own, under) = (ink.Colour, paper.Colour);
        return own == default ? null : new ShapeColour(Part(own.Red, under.Red), Part(own.Green, under.Green), Part(own.Blue, under.Blue));

        static float Part(float of, float paper) => Math.Clamp(of / Math.Max(0.05f, paper), 0, 1);
    }

    // How round an area's corners are: how far in from each, along the diagonal, its tone begins (0.293 of the radius both ways).
    private float Round(float left, float top, float right, float bottom, int level)
    {
        Span<float> corners = stackalloc float[4];
        float most = 0.5f * Math.Min(right - left, bottom - top);
        for (int k = 0; k < 4; k++)
        {
            int dx = k % 2 == 0 ? 1 : -1, dy = k < 2 ? 1 : -1;
            float x = dx > 0 ? left : right - 1, y = dy > 0 ? top : bottom - 1;
            for (corners[k] = 0; corners[k] < most; corners[k]++)
            {
                int px = (int)(x + dx * corners[k]), py = (int)(y + dy * corners[k]);
                if (px >= 0 && px < _width && py >= 0 && py < _height && Math.Abs(_ground.Grey[py * _width + px] - level) < Math.Max(6, (255 - level) / 2))
                {
                    break;
                }
            }
        }

        corners.Sort();
        float radius = (corners[1] + corners[2]) / 2 / 0.293f;
        return radius >= Math.Max(5, 0.04f * 2 * most) && radius <= 1.05f * most && corners[3] <= 2 * corners[0] + 2 ? radius : 0;
    }

    // The share of a box's pixels that have a tone.
    private float Even(int left, int top, int right, int bottom, int level)
    {
        int hits = 0, all = 0, step = Math.Max(1, Math.Min(right - left, bottom - top) / 32);
        for (int y = Math.Max(0, top); y < Math.Min(_height, bottom); y += step)
        {
            for (int x = Math.Max(0, left); x < Math.Min(_width, right); x += step)
            {
                all++;
                hits += Math.Abs(_ground.Grey[y * _width + x] - level) <= 14 ? 1 : 0;
            }
        }

        return hits / (float)Math.Max(1, all);
    }

    // The share of each block that is paler than ink and darker than the paper right around it: a shadow or the light over
    // the page changes slowly, and the paper around a place has changed with it; a mark's strokes have paper beside them.
    private float[] Shown(ShapeGround.Tone[] blocks, int across, int down)
    {
        var paper = new byte[blocks.Length];
        for (int i = 0; i < paper.Length; i++)
        {
            paper[i] = blocks[i].Bright;
        }

        // The paper around: the brightest tone within a few blocks, then the darkest of those (narrow dark places filled up,
        // a slope left as it is).
        paper = Spread(Spread(paper, across, down, true), across, down, false);
        int least = Finest + 4 * _grain;
        const int Side = ShapeGround.Block;
        var shown = new float[blocks.Length];
        var under = new byte[across * Side];                                     // per pixel of a row of blocks, the tone a pale one is under
        var hits = new byte[across * Side];                                      // and how many of the column's eight are
        for (int by = 0; by < down; by++)
        {
            for (int bx = 0; bx < across; bx++)
            {
                int i = by * across + bx;
                under.AsSpan(bx * Side, Side).Fill(blocks[i].Dark >= 10 ? (byte)0 : (byte)Math.Max(0, paper[i] - least));
            }

            Array.Clear(hits);
            for (int y = by * Side; y < (by + 1) * Side; y++)
            {
                Count(_ground.Grey.Slice(y * _width, under.Length), under, hits);
            }

            for (int bx = 0; bx < across; bx++)
            {
                int count = 0;
                foreach (byte column in hits.AsSpan(bx * Side, Side))
                {
                    count += column;
                }

                shown[by * across + bx] = count / (float)(Side * Side);
            }
        }

        return shown;
    }

    // Adds one to each of `hits` where a row is darker than `under`.
    private static void Count(ReadOnlySpan<byte> row, ReadOnlySpan<byte> under, Span<byte> hits)
    {
        int x = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; x <= row.Length - Vector<byte>.Count; x += Vector<byte>.Count)
            {
                // A true lane is 255: less it is one more.
                (new Vector<byte>(hits[x..]) - Vector.LessThan(new Vector<byte>(row[x..]), new Vector<byte>(under[x..]))).CopyTo(hits[x..]);
            }
        }

        for (; x < row.Length; x++)
        {
            hits[x] += row[x] < under[x] ? (byte)1 : (byte)0;
        }
    }

    // Each block's largest (or least) value within Around blocks, along the rows and then along the columns.
    private static byte[] Spread(byte[] values, int across, int down, bool largest)
    {
        var rows = new byte[values.Length];
        var both = new byte[values.Length];
        for (int pass = 0; pass < 2; pass++)
        {
            var (from, to) = pass == 0 ? (values, rows) : (rows, both);
            for (int y = 0; y < down; y++)
            {
                for (int x = 0; x < across; x++)
                {
                    byte best = from[y * across + x];
                    for (int d = -Around; d <= Around; d++)
                    {
                        int k = pass == 0 ? y * across + Math.Clamp(x + d, 0, across - 1) : Math.Clamp(y + d, 0, down - 1) * across + x;
                        best = largest ? Math.Max(best, from[k]) : Math.Min(best, from[k]);
                    }

                    to[y * across + x] = best;
                }
            }
        }

        return both;
    }

    // How much the paper's tone changes from one pixel to the next but one, in the middle: its grain and the scan's noise.
    private int Grain()
    {
        Span<int> steps = stackalloc int[64];
        int all = 0;
        for (int i = 0; i + 2 < _ground.Grey.Length; i += 11)
        {
            if (_ground.Grey[i] > 200 && _ground.Grey[i + 2] > 200)
            {
                steps[Math.Min(63, Math.Abs(_ground.Grey[i] - _ground.Grey[i + 2]))]++;
                all++;
            }
        }

        int seen = 0, step = 0;
        while (step < 63 && (seen += steps[step]) < all / 2)
        {
            step++;
        }

        return step;
    }

    private static float Overlap(FilledArea a, FilledArea b)
    {
        float w = Math.Min(a.Right, b.Right) - Math.Max(a.X, b.X), h = Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Y, b.Y);
        return w <= 0 || h <= 0 ? 0 : w * h / Math.Max(1e-3f, Math.Min(a.Size, b.Size));
    }

    // A tinted area's edge near a block's: the middle of the places, along it, where the tone turns from outside's to its own,
    // and whether it turns there within a few pixels (or the page ends there).
    private (float At, bool Sharp) Edge(int near, int from, int to, int level, bool upright, int outward)
    {
        const int Reach = ShapeGround.Block + 2, Lines = 32;
        int size = upright ? _width : _height, length = to - from;
        Span<float> places = stackalloc float[Lines];
        int count = 0, sharp = 0;
        for (int k = 0; k < Lines; k++)
        {
            int along = from + (int)((k + 0.5f) * length / Lines);
            if (along < 0 || along >= (upright ? _height : _width))
            {
                continue;
            }

            int start = Math.Clamp(near + outward * Reach, 0, size - 1), outside = Tone(start, along);
            if (Math.Abs(outside - level) < Tinted - 3)
            {
                continue;                                                        // the same tone goes on, or the page ends
            }

            for (int d = Reach; d >= -Reach; d--)
            {
                int at = near + outward * d;
                if (at < 0 || at >= size)
                {
                    continue;
                }

                int tone = Tone(at, along);
                if (Math.Abs(tone - level) <= Math.Abs(outside - level) / 2 && Math.Abs(tone - level) < 40)
                {
                    places[count++] = outward > 0 ? at + 1 : at;
                    int off = Tone(Math.Clamp(at + 3 * outward, 0, size - 1), along);
                    sharp += Math.Abs(off - tone) >= 0.4f * Math.Abs(outside - level) ? 1 : 0;
                    break;
                }
            }
        }

        bool end = near + outward * ShapeGround.Block <= 0 || near + outward * ShapeGround.Block >= size;
        if (count < Lines / 4)
        {
            return (Math.Clamp(near, 0, size), end);
        }

        places[..count].Sort();
        return (places[count / 2], end || sharp >= count / 2);

        int Tone(int at, int along) => upright ? _ground.Grey[along * _width + at] : _ground.Grey[at * _width + along];
    }

    private sealed class Region
    {
        public List<int> Blocks { get; } = [];

        public int Left { get; set; } = int.MaxValue;

        public int Top { get; set; } = int.MaxValue;

        public int Right { get; set; }

        public int Bottom { get; set; }

        public int Wide => Right - Left;

        public int High => Bottom - Top;
    }

    // The blocks `of` says that touch by a side and are `alike`, in regions, in the order of their first block.
    private static List<Region> Regions(int across, int down, Func<int, bool> of, Func<int, int, bool> alike)
    {
        var regions = new List<Region>();
        var seen = new bool[across * down];
        var next = new Stack<int>();
        for (int first = 0; first < seen.Length; first++)
        {
            if (seen[first] || !of(first))
            {
                continue;
            }

            var region = new Region();
            seen[first] = true;
            next.Push(first);
            while (next.TryPop(out int i))
            {
                int x = i % across, y = i / across;
                region.Blocks.Add(i);
                (region.Left, region.Top, region.Right, region.Bottom) = (Math.Min(region.Left, x), Math.Min(region.Top, y), Math.Max(region.Right, x + 1), Math.Max(region.Bottom, y + 1));
                if (x > 0)
                {
                    Visit(i, i - 1);
                }

                if (x + 1 < across)
                {
                    Visit(i, i + 1);
                }

                if (y > 0)
                {
                    Visit(i, i - across);
                }

                if (y + 1 < down)
                {
                    Visit(i, i + across);
                }
            }

            regions.Add(region);
        }

        return regions;

        void Visit(int from, int to)
        {
            if (!seen[to] && of(to) && alike(from, to))
            {
                seen[to] = true;
                next.Push(to);
            }
        }
    }
}
