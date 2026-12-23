// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision.Abstractions;

/// <summary>A text line found on a page: its place (in the deskewed page's pixels) and its pixels (grey, as on the page).</summary>
/// <param name="Index">1 for the top line, then down the page.</param>
/// <param name="X">The line's left edge (padding included).</param>
/// <param name="Y">The line's top edge (padding included).</param>
/// <param name="Width">Its width in pixels.</param>
/// <param name="Height">Its height in pixels.</param>
/// <param name="Image">Its pixels: one grey channel, cut from the deskewed page.</param>
public sealed record PageLine(int Index, int X, int Y, int Width, int Height, ImageData Image);

/// <summary>The lines of a page, top to bottom, and the skew undone before they were cut.</summary>
/// <param name="Lines">The lines, top to bottom.</param>
/// <param name="Skew">The skew undone, in degrees (0 when none was).</param>
public sealed record PageLines(IReadOnlyList<PageLine> Lines, double Skew);

/// <summary>
/// How lines are found (<see cref="TextLineSegmenters"/>). Every size is relative to the page or the line except
/// <see cref="MinPadding"/>; each segmenter reads those it has (the library's "projection" reads them all), and one of
/// its own reads <see cref="Parameters"/>.
/// </summary>
public sealed record LineSegmentationOptions
{
    /// <summary>The largest skew corrected, in degrees either way (0: no deskew). Default 3.</summary>
    public double MaxSkew { get; init; } = 3;

    /// <summary>The step between the skews tried, in degrees. Default 0.2.</summary>
    public double SkewStep { get; init; } = 0.2;

    /// <summary>
    /// How much sharper (the sum of squared row counts) a skewed profile must be than the straight one to be taken, as a
    /// factor. Default 1.02.
    /// </summary>
    public double MinSkewGain { get; init; } = 1.02;

    /// <summary>The most ink pixels the skew is measured on (every n-th ink pixel when the page has more). Default 200,000.</summary>
    public int MaxSkewSamples { get; init; } = 200_000;

    /// <summary>Padding around a line, as a share of its height. Default 0.2.</summary>
    public double Padding { get; init; } = 0.2;

    /// <summary>The least padding around a line, in pixels. Default 2.</summary>
    public int MinPadding { get; init; } = 2;

    /// <summary>A row has ink when at least this share of the page's width is ink (and at least one pixel). Default 0.001.</summary>
    public double RowInk { get; init; } = 0.001;

    /// <summary>A band with less ink than this share of a typical line's is a speck and left out. Default 0.05.</summary>
    public double SpeckShare { get; init; } = 0.05;

    /// <summary>
    /// A band shorter than this share of a typical line's height (dots, marks, a broken stroke) joins its nearer neighbour
    /// when the gap is under a typical line's height. Default 0.5.
    /// </summary>
    public double MarkShare { get; init; } = 0.5;

    /// <summary>Settings of a segmenter of one's own, by name (empty for the library's).</summary>
    public IReadOnlyDictionary<string, double> Parameters { get; init; } = Idrak.Abstraction.OrderedNames<double>.Empty;
}

/// <summary>
/// Cuts a page image into its text lines: each line's place and pixels, top to bottom, with the page's skew undone. The
/// library's is "projection" (<see cref="ProjectionLineSegmenter"/>); another (a learned layout model, a column-aware
/// one) is an app's, handed over in a list and asked by its <see cref="Name"/> (<see cref="TextLineSegmenters.Of"/>).
/// </summary>
public interface ITextLineSegmenter
{
    /// <summary>Its name in <see cref="TextLineSegmenters"/>.</summary>
    string Name { get; }

    /// <summary>The lines of <paramref name="page"/>, top to bottom, and the skew undone (degrees); no lines for a blank page.</summary>
    PageLines Find(ImageData page, LineSegmentationOptions options);
}

/// <summary>
/// The text line segmenters by name, case ignored. The library's: <see cref="Projection"/> (the page binarized, its skew
/// measured by the sharpest row profile and undone, rows with ink grouped into bands, marks joined to their line, each band
/// cut out with padding). A segmenter of one's own is handed over in a list, asked by its
/// <see cref="ITextLineSegmenter.Name"/> before the library's; another name is not registered.
/// </summary>
public static class TextLineSegmenters
{
    /// <summary>"projection": lines by horizontal projection of the binarized, deskewed page.</summary>
    public const string Projection = "projection";

    private static readonly ITextLineSegmenter Library = new ProjectionLineSegmenter();

    /// <summary>The library's segmenters' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [Projection];

    /// <summary>The segmenter <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static ITextLineSegmenter Of(string name, IReadOnlyList<ITextLineSegmenter>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var segmenter in own)
            {
                if (segmenter.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    return segmenter;
                }
            }
        }

        return name.Equals(Projection, StringComparison.OrdinalIgnoreCase) ? Library
            : throw new NotSupportedException($"The text line segmenter '{name}' is not registered (the library's: {Projection}; handed over: {HandedOver.Names(own, s => s.Name)}).");
    }

    /// <summary>The lines of <paramref name="page"/>, cut by the segmenter <paramref name="name"/> (see <see cref="Of"/>; the library's projection unless given).</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    public static PageLines Segment(ImageData page, LineSegmentationOptions? options = null, string name = Projection, IReadOnlyList<ITextLineSegmenter>? own = null)
    {
        ArgumentNullException.ThrowIfNull(page);
        return Of(name, own).Find(page, options ?? new LineSegmentationOptions());
    }
}
