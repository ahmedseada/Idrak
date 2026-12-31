// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// A picture a shape places (<see cref="ShapePicture"/>), as the page shows it: drawn by its source, fitted into its box,
/// turned, in the colour and as pale as asked; its pixels and how much each shows, a byte each, where they lie on the page.
/// The same for the page's image and for a document's vector page, which holds it as an image with its mask.
/// </summary>
internal sealed class PlacedPicture
{
    private PlacedPicture(int x, int y, int width, int height)
    {
        (X, Y, Width, Height) = (x, y, width, height);
        int size = checked(width * height);
        (Red, Green, Blue, Mask) = (new byte[size], new byte[size], new byte[size], new byte[size]);
    }

    /// <summary>Its left edge on the page, in pixels.</summary>
    public int X { get; }

    /// <summary>Its top edge.</summary>
    public int Y { get; }

    public int Width { get; }

    public int Height { get; }

    public byte[] Red { get; }

    public byte[] Green { get; }

    public byte[] Blue { get; }

    /// <summary>How much of each pixel shows: 0 none, 255 all.</summary>
    public byte[] Mask { get; }

    // What is darker than this over white is on the picture, not its ground.
    private const float Ground = 0.02f;

    // A picture's side on a page, at most: more than any page's.
    private const float Largest = 32768;

    /// <summary><paramref name="picture"/> as <paramref name="fonts"/>' page shows it; null when its source has none, or nothing of it shows.</summary>
    /// <exception cref="NotSupportedException">Its source is not registered.</exception>
    public static PlacedPicture? Of(ShapePicture picture, IReadOnlyList<IFontFace> fonts, bool rightToLeft)
    {
        float width = Math.Min(picture.Width, Largest), height = Math.Min(picture.Height, Largest);
        double angle = picture.Turn * Math.PI / 180;
        float cos = (float)PortableMath.Cos(angle), sin = (float)PortableMath.Sin(angle), across = Math.Abs(cos), up = Math.Abs(sin);

        // The upright frame the source draws for: as large as its turned corners stay in the box.
        float inside = Math.Min(width / (width * across + height * up), height / (width * up + height * across));
        var context = new PagePictureContext(Math.Max(1, (int)MathF.Round(width * inside)), Math.Max(1, (int)MathF.Round(height * inside))) { Fonts = fonts, RightToLeft = rightToLeft };
        if (PagePictures.Get(picture.Source).Draw(picture, context) is not { } drawn)
        {
            return null;
        }

        int iw = drawn.Image.Width, ih = drawn.Image.Height;
        float fw, fh;                                                          // the size it is drawn at, upright
        float left = 0, top = 0, cutWidth = iw, cutHeight = ih;                // the part of it that is drawn
        switch (picture.Fit)
        {
            case PictureFit.Contain:
                float whole = Math.Min(width / (iw * across + ih * up), height / (iw * up + ih * across));
                (fw, fh) = (iw * whole, ih * whole);
                break;
            case PictureFit.Cover:
                (fw, fh) = (width * inside, height * inside);
                float most = Math.Max(fw / iw, fh / ih);
                (cutWidth, cutHeight) = (Math.Min(iw, fw / most), Math.Min(ih, fh / most));
                (left, top) = ((iw - cutWidth) / 2, (ih - cutHeight) / 2);
                break;
            default:
                (fw, fh) = (width * inside, height * inside);
                break;
        }

        int w = Math.Max(1, (int)MathF.Round(fw)), h = Math.Max(1, (int)MathF.Round(fh));
        float middleX = picture.X + picture.Width / 2, middleY = picture.Y + picture.Height / 2;
        if (drawn.Mask is null && picture is { Tone: null, Colour: null } && picture.Turn % 360 == 0)
        {
            var whole = new PlacedPicture((int)MathF.Round(middleX - w / 2f), (int)MathF.Round(middleY - h / 2f), w, h);
            whole.Take(drawn.Image, (int)left, (int)top, Math.Max(1, (int)cutWidth), Math.Max(1, (int)cutHeight));
            return whole;
        }

        var upright = Upright(drawn, (int)left, (int)top, Math.Max(1, (int)cutWidth), Math.Max(1, (int)cutHeight), w, h);
        if (!Shade(upright, picture))
        {
            return null;
        }

        if (picture.Turn % 360 == 0)
        {
            var flat = new PlacedPicture((int)MathF.Round(middleX - w / 2f), (int)MathF.Round(middleY - h / 2f), w, h);
            flat.Take(upright);
            return flat;
        }

        return Turned(upright, w, h, middleX, middleY, cos, sin);
    }

    /// <summary>Its pixels as an RGB image, or how light they are on a page that is <paramref name="grey"/>, and what shows of them as its mask.</summary>
    public (ImageData Image, ImageData Mask) Images(bool grey)
    {
        byte[][] planes = [Red, Green, Blue];
        if (grey)
        {
            byte[] light = new byte[Red.Length];
            for (int i = 0; i < light.Length; i++)
            {
                light[i] = (byte)Math.Clamp((int)MathF.Round(PageDrawing.Luma((Red[i], Green[i], Blue[i]))), 0, 255);
            }

            planes = [light];
        }

        return (new ImageData(planes, Height, Width, ImageLevels.DividedLevels), new ImageData([Mask], Height, Width, ImageLevels.DividedLevels));
    }

    // The part of a picture asked for at w x h: four planes, each colour times what shows of it, then that share itself
    // (averaged that way, a clear pixel's colour never comes into its neighbours').
    private static float[] Upright(PagePictureImage drawn, int left, int top, int cutWidth, int cutHeight, int w, int h)
    {
        var (image, mask) = drawn;
        int size = cutWidth * cutHeight, all = image.Width * image.Height;
        var pixels = image.Pixels;
        var shown = mask?.Pixels;
        var part = new float[4 * size];
        for (int y = 0; y < cutHeight; y++)
        {
            int from = (top + y) * image.Width + left, to = y * cutWidth;
            for (int x = 0; x < cutWidth; x++)
            {
                float share = shown is null ? 1 : shown[from + x];
                part[3 * size + to + x] = share;
                for (int c = 0; c < 3; c++)
                {
                    part[c * size + to + x] = pixels[(image.Channels == 1 ? 0 : c * all) + from + x] * share;
                }
            }
        }

        return cutWidth == w && cutHeight == h ? part : new ImageData(part, 4, cutHeight, cutWidth).Resize(4, h, w);
    }

    // The colour and the paleness asked for; false when nothing of it shows.
    private static bool Shade(float[] planes, ShapePicture picture)
    {
        int size = planes.Length / 4;
        Span<float> shown = planes.AsSpan(3 * size, size), red = planes.AsSpan(0, size), green = planes.AsSpan(size, size), blue = planes.AsSpan(2 * size, size);
        if (picture.Colour is { } one)
        {
            // Its dark parts printed in one colour, its light ones clear.
            for (int i = 0; i < size; i++)
            {
                float dark = Math.Clamp(shown[i] - PageDrawing.Luma((red[i], green[i], blue[i])), 0, 1);
                (shown[i], red[i], green[i], blue[i]) = (dark, one.Red * dark, one.Green * dark, one.Blue * dark);
            }
        }

        double all = 0;
        long count = 0;
        bool any = false;
        for (int i = 0; i < size; i++)
        {
            any |= shown[i] > 0;
            float dark = shown[i] - PageDrawing.Luma((red[i], green[i], blue[i]));      // over white: what shows of it less its light
            if (dark > Ground)
            {
                (all, count) = (all + dark, count + 1);
            }
        }

        if (picture.Tone is { } tone && count > 0 && tone * count < all)
        {
            float share = (float)(tone * count / all);
            for (int i = 0; i < planes.Length; i++)
            {
                planes[i] *= share;
            }
        }

        return any && picture.Tone is not 0f;
    }

    // The part of an image that shows all over, a plane at a time: a page's whole picture is large.
    private void Take(ImageData image, int left, int top, int cutWidth, int cutHeight)
    {
        Array.Fill(Mask, (byte)255);
        byte[][] planes = [Red, Green, Blue];
        var pixels = image.Pixels;
        var part = new float[cutWidth * cutHeight];
        for (int c = 0; c < 3; c++)
        {
            if (c > 0 && image.Channels == 1)
            {
                Red.CopyTo(planes[c], 0);
                continue;
            }

            for (int y = 0; y < cutHeight; y++)
            {
                pixels.AsSpan((c * image.Height + top + y) * image.Width + left, cutWidth).CopyTo(part.AsSpan(y * cutWidth));
            }

            float[] sized = cutWidth == Width && cutHeight == Height ? part : new ImageData(part, 1, cutHeight, cutWidth).Resize(1, Height, Width);
            for (int i = 0; i < sized.Length; i++)
            {
                planes[c][i] = (byte)Math.Clamp((int)MathF.Round(sized[i] * 255f), 0, 255);
            }
        }
    }

    private void Take(ReadOnlySpan<float> planes)
    {
        int size = Width * Height;
        for (int i = 0; i < size; i++)
        {
            Set(i, planes[i], planes[size + i], planes[2 * size + i], planes[3 * size + i]);
        }
    }

    // A pixel from its colour times its share, and that share.
    private void Set(int at, float red, float green, float blue, float shown)
    {
        static byte Level(float value) => (byte)Math.Clamp((int)MathF.Round(value * 255f), 0, 255);
        Mask[at] = Level(shown);
        if (shown > 0)
        {
            (Red[at], Green[at], Blue[at]) = (Level(red / shown), Level(green / shown), Level(blue / shown));
        }
    }

    // The picture turned about its middle, which stands at (middleX, middleY): each pixel of the box around it is read where it
    // was before the turn, between its four neighbours.
    private static PlacedPicture Turned(float[] planes, int w, int h, float middleX, float middleY, float cos, float sin)
    {
        int size = w * h;
        float wide = w * Math.Abs(cos) + h * Math.Abs(sin), high = w * Math.Abs(sin) + h * Math.Abs(cos);
        int x0 = (int)MathF.Floor(middleX - wide / 2), y0 = (int)MathF.Floor(middleY - high / 2);
        var turned = new PlacedPicture(x0, y0, (int)MathF.Ceiling(middleX + wide / 2) - x0, (int)MathF.Ceiling(middleY + high / 2) - y0);
        Span<float> mean = stackalloc float[4];
        for (int y = 0; y < turned.Height; y++)
        {
            for (int x = 0; x < turned.Width; x++)
            {
                // Counterclockwise as seen, y down: back by the same angle.
                float dx = x0 + x + 0.5f - middleX, dy = y0 + y + 0.5f - middleY;
                float sx = dx * cos - dy * sin + w / 2f - 0.5f, sy = dx * sin + dy * cos + h / 2f - 0.5f;
                int ix = (int)MathF.Floor(sx), iy = (int)MathF.Floor(sy);
                if (ix < -1 || iy < -1 || ix >= w || iy >= h)
                {
                    continue;
                }

                float ax = sx - ix, ay = sy - iy;
                mean.Clear();
                for (int k = 0; k < 4; k++)
                {
                    int px = ix + (k & 1), py = iy + (k >> 1);
                    float share = ((k & 1) == 0 ? 1 - ax : ax) * (k < 2 ? 1 - ay : ay);
                    if (px >= 0 && py >= 0 && px < w && py < h && share > 0)
                    {
                        for (int c = 0; c < 4; c++)
                        {
                            mean[c] += planes[c * size + py * w + px] * share;
                        }
                    }
                }

                turned.Set(y * turned.Width + x, mean[0], mean[1], mean[2], mean[3]);
            }
        }

        return turned;
    }
}
