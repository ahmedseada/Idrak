// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;

namespace Idrak.Imaging;

/// <summary>
/// A page's ground in its own colours: the paper, and what is drawn on it in the order it is drawn (coloured shapes, pictures,
/// marks), each laid over what is there. The page's text is laid on it afterwards, so that nothing hides a word; what lies
/// over the text is laid on last, and shows it through. Made by <see cref="PageCanvas.Compose"/>, its planes pooled.
/// </summary>
internal sealed class PageGround : IDisposable
{
    private readonly float[][] _planes;

    public PageGround(int width, int height, (float R, float G, float B) paper, (float R, float G, float B) ink, (float R, float G, float B) blue, bool color)
    {
        (Width, Height, IsColour, Ink, Blue) = (width, height, color, ink, blue);
        _planes = new float[color ? 3 : 1][];
        for (int c = 0; c < _planes.Length; c++)
        {
            _planes[c] = ArrayPool<float>.Shared.Rent(width * height);
            Plane(c).Fill(Of(paper, c));
        }
    }

    public int Width { get; }

    public int Height { get; }

    public bool IsColour { get; }

    /// <summary>The page's ink on its paper, and its second ink: what a shape with no colour of its own is drawn in. (Each as the page shows it: three equal parts on a grey page.)</summary>
    public (float R, float G, float B) Ink { get; }

    /// <summary>The page's second ink.</summary>
    public (float R, float G, float B) Blue { get; }

    public int Channels => _planes.Length;

    public Span<float> Plane(int channel) => _planes[channel].AsSpan(0, Width * Height);

    // A colour's part of a plane: its own on a colour page, how light it is on a grey one.
    private float Of((float R, float G, float B) colour, int channel) => !IsColour ? PageDrawing.Luma(colour) : channel switch { 0 => colour.R, 1 => colour.G, _ => colour.B };

    /// <summary>An outline (pixels, y up as outlines are: points (x, -y)) filled in <paramref name="colour"/>, at <paramref name="share"/> of it over what is there.</summary>
    public void Fill(GlyphOutline outline, float share, (float R, float G, float B) colour)
    {
        if (outline.IsEmpty || !(share > 0))
        {
            return;
        }

        var (minX, minY, maxX, maxY) = outline.Bounds();
        int left = Math.Max(0, (int)MathF.Floor(minX) - 1), right = Math.Min(Width, (int)MathF.Ceiling(maxX) + 2);
        int top = Math.Max(0, (int)MathF.Floor(-maxY) - 1), bottom = Math.Min(Height, (int)MathF.Ceiling(-minY) + 2);
        if (right <= left || bottom <= top)
        {
            return;
        }

        int w = right - left, h = bottom - top;
        float[] own = ArrayPool<float>.Shared.Rent(w * h);
        try
        {
            var coverage = own.AsSpan(0, w * h);
            coverage.Clear();
            OutlineRasterizers.Get().Fill(outline, 1f, -left, -top, coverage, w, h);
            for (int c = 0; c < Channels; c++)
            {
                float tone = Of(colour, c);
                var plane = Plane(c);
                for (int row = 0; row < h; row++)
                {
                    Lay(plane.Slice((top + row) * Width + left, w), coverage.Slice(row * w, w), tone, Math.Min(share, 1f));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(own);
        }
    }

    /// <summary>A placed picture over what is there, as much as its mask says; what stands over the page's edges is left out.</summary>
    public void Lay(PlacedPicture picture)
    {
        int fromX = Math.Max(0, -picture.X), toX = Math.Min(picture.Width, Width - picture.X), fromY = Math.Max(0, -picture.Y), toY = Math.Min(picture.Height, Height - picture.Y);
        if (toX <= fromX)
        {
            return;
        }

        for (int y = fromY; y < toY; y++)
        {
            int from = y * picture.Width + fromX, at = (picture.Y + y) * Width + picture.X + fromX, count = toX - fromX;
            var mask = picture.Mask.AsSpan(from, count);
            Span<byte> red = picture.Red.AsSpan(from, count), green = picture.Green.AsSpan(from, count), blue = picture.Blue.AsSpan(from, count);
            for (int c = 0; c < Channels; c++)
            {
                var row = Plane(c).Slice(at, count);
                for (int x = 0; x < row.Length; x++)
                {
                    int shown = mask[x];
                    if (shown == 0)
                    {
                        continue;
                    }

                    float tone = IsColour ? (c == 0 ? red[x] : c == 1 ? green[x] : blue[x]) / 255f : PageDrawing.Luma((red[x] / 255f, green[x] / 255f, blue[x] / 255f));
                    row[x] += (tone - row[x]) * (shown / 255f);
                }
            }
        }
    }

    /// <summary>A whole layer of coverage laid on in one colour.</summary>
    public void Lay(ReadOnlySpan<float> coverage, (float R, float G, float B) colour)
    {
        for (int c = 0; c < Channels; c++)
        {
            Lay(Plane(c), coverage, Of(colour, c), 1f);
        }
    }

    // v + (tone - v) * coverage * share, a vector at a time and the rest one by one.
    private static void Lay(Span<float> row, ReadOnlySpan<float> coverage, float tone, float share)
    {
        int i = 0;
        var wide = new Vector<float>(tone);
        for (; i <= row.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            var v = new Vector<float>(row[i..]);
            (v + (wide - v) * (new Vector<float>(coverage[i..]) * share)).CopyTo(row[i..]);
        }

        for (; i < row.Length; i++)
        {
            row[i] += (tone - row[i]) * (coverage[i] * share);
        }
    }

    public void Dispose()
    {
        for (int c = 0; c < _planes.Length; c++)
        {
            if (_planes[c] is { } plane)
            {
                ArrayPool<float>.Shared.Return(plane);
                _planes[c] = null!;
            }
        }
    }
}
