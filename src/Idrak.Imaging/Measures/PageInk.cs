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
