// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The dark ink of a measured page as its connected parts (<see cref="InkParts"/>), found once for every measure that asks
/// (<see cref="Of"/>), by the rule the scan effects find it: what is darker than a share of the paper's own level. So what is
/// measured is what the effects act on.
/// </summary>
internal sealed class PageInk
{
    private PageInk(int width, int height, byte paper, int dark, InkParts parts) => (Width, Height, Paper, Dark, Parts) = (width, height, paper, dark, parts);

    /// <summary>The page's width in pixels.</summary>
    public int Width { get; }

    /// <summary>Its height in pixels.</summary>
    public int Height { get; }

    /// <summary>The paper's grey level (nine pixels in ten are at it or darker).</summary>
    public byte Paper { get; }

    /// <summary>Pixels of a grey level under this are ink.</summary>
    public int Dark { get; }

    /// <summary>The ink: its runs row by row, its parts' boxes, the letters' height and the strokes' width.</summary>
    public InkParts Parts { get; }

    /// <summary>The ink of <paramref name="page"/> (one with pixels), found on the first call and the same after it.</summary>
    public static PageInk Of(MeasuredPage page) => page.Shared(Find);

    /// <summary>Whether the page is dark all over: even the lightest of its paper is.</summary>
    public bool IsDark => Paper < DarkPaper;

    /// <summary>
    /// The ink of <paramref name="page"/> as text is read on it: where a part of the page is dark and even (a bar behind a
    /// heading, a table's head, a dark page), what is lighter there is the ink and the dark is its paper. The same as
    /// <see cref="Of"/> for a page without such a part.
    /// </summary>
    public static ReadInk Reading(MeasuredPage page) => page.Shared(Read);

    /// <summary>The ink of a page as text is read on it, and the grey it was found on: light words on a dark part turned to dark ones on paper.</summary>
    public sealed record ReadInk(PageInk Ink, ReadOnlyMemory<byte> Grey);

    // Gaps in a dark part up to this wide are its light letters' strokes; a dark part is at least this high, a letter's own
    // strokes are not; both in letters' heights. And how much of it lies within so many levels of its own, to be even.
    private const double Gap = 0.5, LeastBar = 1.5, Even = 0.6;
    private const int Alike = 24;

    // Paper darker than this is a dark page's ground.
    private const int DarkPaper = 110;

    // Light letters are at least this much lighter than the dark they stand on.
    private const int LeastLighter = 50;

    private static ReadInk Read(MeasuredPage page)
    {
        var own = Of(page);
        int width = own.Width, height = own.Height, letter = own.Parts.LetterHeight;
        var grey = page.Grey;
        if (own.IsDark)
        {
            byte[] turned = new byte[width * height];
            var level = grey.Span;
            for (int i = 0; i < turned.Length; i++)
            {
                turned[i] = (byte)(255 - level[i]);
            }

            byte paper = ScanImageOps.PaperLevels([turned], turned.Length)[0];
            int dark = (int)(paper * InkImageOps.InkShare);
            return new ReadInk(new PageInk(width, height, paper, dark, InkParts.Find(turned, width, height, dark)), turned);
        }

        if (letter < 4)
        {
            return new ReadInk(own, grey);
        }

        // The dark parts: the ink with its narrow gaps closed, less what is thinner than a bar.
        byte[] mask = new byte[width * height];
        foreach (ref readonly var run in own.Parts.Runs)
        {
            mask.AsSpan(run.Row * width + run.First, run.End - run.First).Fill(1);
        }

        int close = Math.Max(1, (int)(Gap * letter / 2)), open = Math.Max(2, (int)(LeastBar * letter / 2));
        Widen(mask, width, height, close, 1);
        Widen(mask, width, height, close + open, 0);
        Widen(mask, width, height, open, 1);
        if (!mask.AsSpan().Contains((byte)1))
        {
            return new ReadInk(own, grey);
        }

        byte[] regions = Array.ConvertAll(mask, m => (byte)(1 - m)), made = grey.ToArray();
        var source = grey.Span;
        bool any = false;
        var parts = InkParts.Find(regions, width, height, 1);
        var runs = parts.Runs;
        var counts = new int[parts.Parts.Length, 256];
        foreach (ref readonly var run in runs)
        {
            foreach (byte level in source.Slice(run.Row * width + run.First, run.End - run.First))
            {
                counts[run.Part, level]++;
            }
        }

        // Each part's own level, the one most of its ink has, where it is even and light letters can stand on it.
        var fills = new int[parts.Parts.Length];
        for (int k = 0; k < fills.Length; k++)
        {
            int all = 0, half = 0, near = 0, light = 0;
            for (int v = 0; v < 256; v++)
            {
                all += v < own.Dark ? counts[k, v] : 0;
            }

            int fill = 0;
            for (; fill < own.Dark && (half += counts[k, fill]) < (all + 1) / 2; fill++)
            {
            }

            for (int v = 0; v < 256; v++)
            {
                near += Math.Abs(v - fill) <= Alike ? counts[k, v] : 0;
                light += v >= fill + LeastLighter ? counts[k, v] : 0;
            }

            fills[k] = all > 0 && near >= Even * (near + light) && light > 0 ? fill : -1;
            any |= fills[k] >= 0;
        }

        if (!any)
        {
            return new ReadInk(own, grey);
        }

        foreach (ref readonly var run in runs)
        {
            if (fills[run.Part] is >= 0 and var fill)
            {
                for (int at = run.Row * width + run.First, end = run.Row * width + run.End; at < end; at++)
                {
                    int over = source[at] - fill;
                    made[at] = (byte)(over < LeastLighter / 2 ? own.Paper : Math.Clamp(own.Paper - over * own.Paper / Math.Max(1, own.Paper - fill), 0, 255));
                }
            }
        }

        return new ReadInk(new PageInk(width, height, own.Paper, own.Dark, InkParts.Find(made, width, height, own.Dark)), made);
    }

    // Every pixel within `by` of one that holds `value`, across and down, holds it too.
    private static void Widen(byte[] mask, int width, int height, int by, byte value)
    {
        Parallel.For(0, height, y => Line(mask.AsSpan(y * width, width), by, value));
        Parallel.For(0, width, x =>
        {
            var column = new byte[height];
            for (int y = 0; y < height; y++)
            {
                column[y] = mask[y * width + x];
            }

            Line(column, by, value);
            for (int y = 0; y < height; y++)
            {
                mask[y * width + x] = column[y];
            }
        });

        static void Line(Span<byte> line, int by, byte value)
        {
            byte[] was = line.ToArray();
            for (int i = 0, last = int.MinValue / 2; i < was.Length; i++)
            {
                last = was[i] == value ? i : last;
                line[i] = i - last <= by ? value : line[i];
            }

            for (int i = was.Length - 1, last = int.MaxValue / 2; i >= 0; i--)
            {
                last = was[i] == value ? i : last;
                line[i] = last - i <= by ? value : line[i];
            }
        }
    }

    private static PageInk Find(MeasuredPage page)
    {
        var image = page.Pixels;
        int width = image.Width, height = image.Height;
        byte[] grey = MemoryMarshal.TryGetArray(page.Grey, out var held) && held is { Offset: 0, Array: { } array } ? array : page.Grey.ToArray();
        byte paper = ScanImageOps.PaperLevels([grey], width * height)[0];
        int dark = (int)(paper * InkImageOps.InkShare);
        return new PageInk(width, height, paper, dark, InkParts.Find(grey, width, height, dark));
    }
}
