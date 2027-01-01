// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;

namespace Idrak.Imaging;

/// <summary>The lines drawn with a text (<see cref="TextStyle.Decoration"/>): under each of its lines, through it, or both, as thick and where its font says.</summary>
internal static class TextDecorations
{
    // Where a font says nothing of them, shares of its size: how thick the lines are, and how far under and over the baseline.
    private const float Thick = 0.06f, Under = 0.11f, Through = 0.27f;

    // A line under the text stands at least this far from the baseline, a share of the size.
    private const float Clear = 0.07f;

    /// <summary>The lines of <paramref name="block"/>, each its left edge, top, width and height in pixels from the block's top-left corner.</summary>
    public static IEnumerable<(float X, float Y, float Width, float Height)> Of(TextBlock block)
    {
        var style = block.Style;
        if (style.Decoration == TextDecoration.None)
        {
            yield break;
        }

        var (under, underThick, through, throughThick) = Places(style);
        foreach (var line in block.Lines)
        {
            if (line.Glyphs.Count == 0)
            {
                continue;
            }

            if ((style.Decoration & TextDecoration.Underline) != 0)
            {
                yield return (line.Left, line.Baseline + under, line.Width, underThick);
            }

            if ((style.Decoration & TextDecoration.LineThrough) != 0)
            {
                yield return (line.Left, line.Baseline - through, line.Width, throughThick);
            }
        }
    }

    /// <summary>Adds the lines of <paramref name="block"/>, its top-left corner at (<paramref name="x"/>, <paramref name="y"/>), to <paramref name="ink"/>.</summary>
    public static void Draw(TextBlock block, float x, float y, IOutlineRasterizer fill, Span<float> ink, int width, int height)
    {
        foreach (var (left, top, wide, tall) in Of(block))
        {
            fill.Fill(new GlyphOutline([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, 0, 0, -tall, wide, -tall, wide, 0]), 1, x + left, y + top, ink, width, height);
        }
    }

    // The tops of the two lines from the baseline (down, and up) and how thick they are, in pixels.
    private static (float Under, float UnderThick, float Through, float ThroughThick) Places(TextStyle style)
    {
        float scale = style.Scale(style.Font), size = style.Size;
        ReadOnlySpan<byte> post = style.Font.Table("post").Span, os2 = style.Font.Table("OS/2").Span;
        float at = post.Length >= 12 ? -BinaryPrimitives.ReadInt16BigEndian(post[8..]) * scale : 0, thick = post.Length >= 12 ? BinaryPrimitives.ReadInt16BigEndian(post[10..]) * scale : 0;
        float over = os2.Length >= 30 ? BinaryPrimitives.ReadInt16BigEndian(os2[28..]) * scale : 0, strong = os2.Length >= 30 ? BinaryPrimitives.ReadInt16BigEndian(os2[26..]) * scale : 0;
        bool Sane(float value, float least, float most) => value >= least * size && value <= most * size;
        return (Sane(at, 0.01f, 0.4f) ? Math.Max(at, Clear * size) : Under * size, Sane(thick, 0.01f, 0.2f) ? thick : Thick * size,
            Sane(over, 0.1f, 0.6f) ? over : Through * size, Sane(strong, 0.01f, 0.2f) ? strong : Thick * size);
    }
}
