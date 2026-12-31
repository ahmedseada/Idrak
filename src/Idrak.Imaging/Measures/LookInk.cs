// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The ink a page's look is told from: the page's own (<see cref="PageInk"/>), or, where the ink is so pale that the usual rule
/// does not see it, what is darker than half way between the paper and the ink.
/// </summary>
/// <param name="Width">The page's width in pixels.</param>
/// <param name="Height">Its height in pixels.</param>
/// <param name="Paper">The paper's grey level.</param>
/// <param name="Dark">Pixels of a grey level under this are ink.</param>
/// <param name="Parts">The ink.</param>
internal sealed record LookInk(int Width, int Height, byte Paper, int Dark, InkParts Parts)
{
    // The share of a page's pixels its text is at least: how dark they are is how dark its ink is.
    private const double LeastInk = 0.002;

    // An ink paler than this share of the paper is looked for by its own threshold, which is never nearer to the paper than
    // the second share.
    private const double Pale = 0.45, Nearest = 0.93;

    /// <summary>The share of the page's pixels it covers.</summary>
    public double Share
    {
        get
        {
            long pixels = 0;
            foreach (ref readonly var part in Parts.Parts)
            {
                pixels += part.Ink;
            }

            return (double)pixels / ((long)Width * Height);
        }
    }

    /// <summary>The ink of <paramref name="page"/>.</summary>
    public static LookInk Of(MeasuredPage page)
    {
        var ink = PageInk.Of(page);
        var grey = page.Grey.Span;
        Span<int> counts = stackalloc int[256];
        counts.Clear();
        int read = 0;
        for (int y = 0; y < ink.Height; y += 3, read += ink.Width)
        {
            foreach (byte v in grey.Slice(y * ink.Width, ink.Width))
            {
                counts[v]++;
            }
        }

        int level = 0;
        for (int seen = counts[0]; level < 255 && seen < LeastInk * read; seen += counts[++level])
        {
        }

        if (level <= Pale * ink.Paper)
        {
            return new LookInk(ink.Width, ink.Height, ink.Paper, ink.Dark, ink.Parts);
        }

        int dark = Math.Min((ink.Paper + level) / 2, (int)(Nearest * ink.Paper));
        return new LookInk(ink.Width, ink.Height, ink.Paper, dark, InkParts.Find(grey, ink.Width, ink.Height, dark));
    }
}
