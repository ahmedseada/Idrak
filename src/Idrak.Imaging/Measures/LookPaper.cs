// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The paper of a measured page as a map of square cells: how light it is in each, and which hold nothing but paper. Found
/// once from the page's grey pixels (<see cref="Find"/>); every look that is told from the paper (its colour, light, grain, dust,
/// streaks, folds, what shows through) and every one told from the ink on it (which is as dark as it differs from the paper
/// beside it) starts here.
/// </summary>
internal sealed class LookPaper
{
    /// <summary>A cell's side is a number of these pixels: the blocks a JPEG is made of.</summary>
    public const int Block = 8;

    // Cells across the shorter side, about, and a cell's least and most pixels a side.
    private const int CellsAcross = 64, LeastSide = 16, MostSide = 64;

    // Pixels this near the cell's middle level are its paper, whatever the grain.
    private const int LeastSpread = 6;

    private LookPaper(int side, int across, int down)
    {
        (Side, Across, Down) = (side, across, down);
        Level = new float[across * down];
        Mean = new float[across * down];
        Firm = new float[across * down];
        Blank = new bool[across * down];
        Clear = new bool[across * down];
        Own = new byte[across * down];
        Printed = new bool[across * down];
        Pale = new bool[across * down];
    }

    /// <summary>A cell's side in pixels.</summary>
    public int Side { get; }

    /// <summary>The whole cells across the page.</summary>
    public int Across { get; }

    /// <summary>The whole cells down the page.</summary>
    public int Down { get; }

    /// <summary>The paper's grey level in each cell, row by row; 0 where a cell shows none (a picture, a dark region).</summary>
    public float[] Level { get; }

    /// <summary>The mean of a clear cell's pixels but for its specks, however the light falls on it; 0 for the others.</summary>
    public float[] Mean { get; }

    /// <summary>The mean of its lightest pixels alone: what is faint on the paper does not move it, the light does.</summary>
    public float[] Firm { get; }

    /// <summary>The spread of each cell's own pixels: its grain, and the light where it changes across the cell.</summary>
    public byte[] Own { get; }

    /// <summary>Whether a cell holds nothing but paper (its grain and dust with it).</summary>
    public bool[] Blank { get; }

    /// <summary>Whether no ink touches a cell: a blank one, and one with a stain, a fold or something faint on it.</summary>
    public bool[] Clear { get; }

    /// <summary>Whether a clear cell holds the edge of something pale that is printed (a watermark, a tinted field): a sharp step, which no light, fold or ink from the back makes.</summary>
    public bool[] Printed { get; }

    /// <summary>The share of the cells that are the even middle grey a reader leaves where an image was cut short.</summary>
    public double Missing { get; private set; }

    // Of pale print's cells most show an edge (seven in ten and more on real pages with a watermark); of those of ink showing
    // through, soft as it is, few do (four in ten at most on drawn ones).
    private const double Sharp = 0.55;

    // On this much of the clear paper sharp edges are print, however much else is pale there.
    private const double Much = 0.02;

    /// <summary>Whether a clear cell has something pale on it, sharp or not.</summary>
    public bool[] Pale { get; }

    /// <summary>Whether something pale is printed on more than <paramref name="least"/> of the clear paper (a share), a watermark or a tinted field, but for the places <paramref name="marked"/> says are another mark's.</summary>
    public bool HasPalePrint(double least, Func<int, int, bool> marked, out double sharp)
    {
        int clear = 0, printed = 0, pale = 0;
        for (int c = 0; c < Clear.Length; c++)
        {
            clear += Clear[c] ? 1 : 0;
            if (Pale[c] && !marked((int)((c % Across + 0.5) * Side), (int)((c / Across + 0.5) * Side)))
            {
                pale++;
                printed += Printed[c] ? 1 : 0;
            }
        }

        sharp = printed > least * clear ? (double)printed / pale : 0;
        return printed > least * clear && (printed > Sharp * pale || printed > Much * clear);
    }

    /// <summary>
    /// How many cells lie round the paper, on what it lies on: those between it and the page's edges, where three sides at
    /// least have something other than paper along most of them. 0 for a sheet that fills its page.
    /// </summary>
    public int Round()
    {
        const int Sides = 3;
        var round = new bool[Level.Length];
        int sides = 0;
        for (int side = 0; side < 4; side++)
        {
            bool rows = side < 2;
            int lines = rows ? Down : Across, length = rows ? Across : Down, before = 0;
            for (int line = 0; line < lines; line++)
            {
                int k = 0;
                for (; k < length; k++)
                {
                    int along = side % 2 == 0 ? k : length - 1 - k, cell = rows ? line * Across + along : along * Across + line;
                    if (Level[cell] > 0)
                    {
                        break;
                    }

                    round[cell] = true;
                }

                before += k > 0 ? 1 : 0;
            }

            sides += 2 * before > lines ? 1 : 0;
        }

        return sides >= Sides ? round.AsSpan().Count(true) : 0;
    }

    /// <summary>How many cells are blank.</summary>
    public int Blanks { get; private set; }

    /// <summary>The share of the page's cells that show paper.</summary>
    public double Share { get; private set; }

    /// <summary>The paper's grey level: the middle one of its blank cells.</summary>
    public float Middle { get; private set; }

    /// <summary>The spread of the paper's pixels round their cell's level (the middle cell's, in grey levels, about a normal grain's sigma).</summary>
    public float Spread { get; private set; }

    /// <summary>The paper's level at a pixel, between the cells round it that show paper (the middle level where none does).</summary>
    public float At(int x, int y)
    {
        float u = (x + 0.5f) / Side - 0.5f, v = (y + 0.5f) / Side - 0.5f;
        int cx = Math.Clamp((int)MathF.Floor(u), 0, Across - 1), cy = Math.Clamp((int)MathF.Floor(v), 0, Down - 1);
        float fx = Math.Clamp(u - cx, 0, 1), fy = Math.Clamp(v - cy, 0, 1), sum = 0, weight = 0;
        for (int k = 0; k < 4; k++)
        {
            int px = Math.Min(Across - 1, cx + (k & 1)), py = Math.Min(Down - 1, cy + (k >> 1));
            float level = Level[py * Across + px], share = ((k & 1) == 0 ? 1 - fx : fx) * (k < 2 ? 1 - fy : fy) + 1e-6f;
            if (level > 0)
            {
                sum += level * share;
                weight += share;
            }
        }

        return weight > 0 ? sum / weight : Middle;
    }

    /// <summary>The paper of a page of <paramref name="grey"/> with <paramref name="ink"/> on it.</summary>
    public static LookPaper Find(ReadOnlySpan<byte> grey, LookInk ink)
    {
        int width = ink.Width, height = ink.Height;
        int side = Math.Clamp((Math.Min(width, height) / CellsAcross + Block / 2) / Block * Block, LeastSide, MostSide);
        var paper = new LookPaper(side, Math.Max(1, width / side), Math.Max(1, height / side));

        // Each cell's histogram, from every pixel (every other row of a large cell): its middle level, and how far down
        // most of its pixels reach.
        int step = side >= 2 * LeastSide ? 2 : 1;
        var middle = new byte[paper.Level.Length];
        var top = new byte[middle.Length];
        var low = new byte[middle.Length];
        Span<int> counts = stackalloc int[256];
        for (int cy = 0; cy < paper.Down; cy++)
        {
            for (int cx = 0; cx < paper.Across; cx++)
            {
                counts.Clear();
                int total = 0;
                for (int y = cy * side, end = Math.Min(height, (cy + 1) * side); y < end; y += step)
                {
                    int from = y * width + cx * side, wide = Math.Min(side, width - cx * side);
                    foreach (byte v in grey.Slice(from, wide))
                    {
                        counts[v]++;
                    }

                    total += wide;
                }

                int c = cy * paper.Across + cx, seen = 0, v0 = 255;
                for (; v0 > 0 && (seen += counts[v0]) < total / 5; v0--)
                {
                }

                top[c] = (byte)v0;
                for (; v0 > 0 && seen < total / 2; seen += counts[--v0])
                {
                }

                middle[c] = (byte)v0;
                for (; v0 > 0 && seen < total * 0.84; seen += counts[--v0])
                {
                }

                low[c] = (byte)v0;

                // The means of the pixels near the middle, finer than a whole level: within three spreads of the darker ones, and
                // those about its lighter fifth alone.
                paper.Mean[c] = Near(counts, middle[c], Math.Max(LeastSpread, 3 * (middle[c] - v0)));
                paper.Firm[c] = Near(counts, top[c], LeastSpread);
            }
        }

        // Ink's cells: those a letter, a drawing or a frame's lines touch; dust and specks do not count.
        var touched = Touched(ink, paper);

        // The grain: how far under its middle a paper cell's pixels lie, in the middle one of the cells no ink touches.
        var spreads = new List<int>();
        for (int c = 0; c < middle.Length; c++)
        {
            if (!touched[c] && middle[c] >= ink.Dark)
            {
                spreads.Add(middle[c] - low[c]);
            }
        }

        spreads.Sort();
        paper.Spread = spreads.Count == 0 ? 0 : spreads[spreads.Count / 2];
        int reach = Math.Max(LeastSpread, (int)(3 * paper.Spread));
        var levels = new List<float>();
        int shown = 0;
        for (int c = 0; c < middle.Length; c++)
        {
            bool blank = !touched[c] && middle[c] - low[c] <= reach && middle[c] >= ink.Dark / 2;
            paper.Blank[c] = blank;
            paper.Own[c] = (byte)(middle[c] - low[c]);
            paper.Clear[c] = !touched[c] && middle[c] >= ink.Dark / 2;
            (paper.Mean[c], paper.Firm[c]) = paper.Clear[c] ? (paper.Mean[c], paper.Firm[c]) : (0, 0);

            // Beside ink the paper is the cell's lighter pixels, a grain's half spread above their middle.
            float level = blank ? paper.Mean[c] : top[c] - 0.84f * paper.Spread;
            paper.Level[c] = blank || level >= ink.Dark ? Math.Max(1, level) : 0;
            shown += paper.Level[c] > 0 ? 1 : 0;
            if (blank)
            {
                levels.Add(level);
            }
        }

        int missing = 0;
        for (int c = 0; c < middle.Length; c++)
        {
            missing += middle[c] is >= 127 and <= 129 && low[c] == middle[c] && top[c] == middle[c] ? 1 : 0;
            if (paper.Clear[c])
            {
                // The cell's own grain: the lesser of its spreads to either side of its middle, as print spreads it to one alone.
                float grain = Math.Max(paper.Spread, Math.Min(top[c] - middle[c], middle[c] - low[c]));
                paper.Printed[c] = HasStep(grey, width, c % paper.Across * side, c / paper.Across * side, side, top[c], grain, out paper.Pale[c]);
            }
        }

        paper.Missing = (double)missing / middle.Length;
        levels.Sort();
        paper.Blanks = levels.Count;
        paper.Share = (double)shown / middle.Length;
        paper.Middle = levels.Count > 0 ? levels[levels.Count / 2] : ink.Paper;
        return paper;
    }

    // The mean of the levels no further than `near` from the middle one.
    private static float Near(ReadOnlySpan<int> counts, int middle, int near)
    {
        long sum = 0, count = 0;
        for (int v = Math.Max(0, middle - near), last = Math.Min(255, middle + near); v <= last; v++)
        {
            sum += (long)v * counts[v];
            count += counts[v];
        }

        return (float)sum / Math.Max(1, count);
    }

    // Pale print is darker than the paper by this many levels, or this many spreads of the grain; its edge makes this share of
    // that within two pixels; and most of that covers this share of the cell, which a
    // speck and a JPEG's ripples do not.
    private const float PrintDark = 8, PrintSpreads = 6, PrintStep = 0.55f, PrintShare = 0.08f;

    // Whether a cell has a sharp step from the paper to something pale: rows and columns taken three together, so that grain
    // does not make one, and none across the edges of a JPEG's blocks; and whether there is anything pale on it.
    private static bool HasStep(ReadOnlySpan<byte> grey, int width, int x0, int y0, int side, int top, float spread, out bool marked)
    {
        marked = false;
        const int Three = 3;
        float least = Math.Max(PrintDark, PrintSpreads * spread);
        int darkest = top * Three;
        Span<int> sums = stackalloc int[side];
        for (int y = 0; y + Three <= side; y += Three)
        {
            Sum(grey, sums, y);
            foreach (int v in sums)
            {
                darkest = Math.Min(darkest, v);
            }
        }

        float dark = top - (float)darkest / Three;
        if (dark < least)
        {
            return false;
        }

        float step = PrintStep * dark * Three, deep = (top - 0.6f * dark) * Three;
        int steps = 0, under = 0;
        for (int y = 0; y + Three <= side; y += Three)
        {
            Sum(grey, sums, y);
            for (int x = 2; x < side; x++)
            {
                steps += x % Block >= 2 && Math.Abs(sums[x] - sums[x - 2]) >= step ? 1 : 0;
                under += sums[x] <= deep ? 1 : 0;
            }
        }

        if (under < PrintShare * (side / Three) * side)
        {
            return false;
        }

        marked = true;
        if (steps >= Three)
        {
            return true;
        }

        for (int x = 0; x + Three <= side; x += Three)
        {
            for (int y = 0; y < side; y++)
            {
                int at = (y0 + y) * width + x0 + x;
                sums[y] = grey[at] + grey[at + 1] + grey[at + 2];
            }

            for (int y = 2; y < side; y++)
            {
                steps += y % Block >= 2 && Math.Abs(sums[y] - sums[y - 2]) >= step ? 1 : 0;
            }
        }

        return steps >= Three;

        void Sum(ReadOnlySpan<byte> pixels, Span<int> to, int y)
        {
            int at = (y0 + y) * width + x0;
            for (int x = 0; x < to.Length; x++)
            {
                to[x] = pixels[at + x] + pixels[at + width + x] + pixels[at + 2 * width + x];
            }
        }
    }

    // The cells the page's ink touches: the runs of every part larger than a speck.
    private static bool[] Touched(LookInk ink, LookPaper paper)
    {
        var touched = new bool[paper.Across * paper.Down];
        var parts = ink.Parts.Parts;
        int least = SpeckSide(ink), side = paper.Side;
        foreach (ref readonly var run in ink.Parts.Runs)
        {
            ref readonly var part = ref parts[run.Part];
            if (part.Width <= least && part.Height <= least)
            {
                continue;
            }

            int cy = run.Row / side;
            if (cy >= paper.Down)
            {
                break;
            }

            for (int cx = run.First / side, last = Math.Min(paper.Across - 1, (run.End - 1) / side); cx <= last; cx++)
            {
                touched[cy * paper.Across + cx] = true;
            }
        }

        return touched;
    }

    /// <summary>The widest a speck of dust is, in pixels: a third of the letters' height, 3 at least, and no more than a two hundredth of the page's shorter side.</summary>
    public static int SpeckSide(LookInk ink) => Math.Max(3, Math.Min(ink.Parts.LetterHeight / 3, Math.Min(ink.Width, ink.Height) / 200));
}
