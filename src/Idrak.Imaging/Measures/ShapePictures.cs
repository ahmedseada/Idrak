// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace Idrak.Imaging.Measures;

/// <summary>What a picture shows on white paper: the mean colour of what is on it, whether that is of several hues, and the part of it that lies on (shares of its width and height).</summary>
internal readonly record struct PictureShown(ShapeColour Ink, bool Several, float Left, float Top, float Right, float Bottom);

/// <summary>
/// What a document's pictures look like (pale all over, cut out by a mask, their strokes), each decoded once: a mark at the
/// head of every page, or behind it, is one picture stored once and shown on all of them. Known by its size, its encoding
/// and its stored bytes. Gone with the document.
/// </summary>
internal sealed class ShapePictures
{
    // A picture, by what the document stores of it.
    private readonly record struct Key(string Encoding, int Width, int Height, int Length, long Bytes);

    private sealed class Known
    {
        public Lazy<bool>? Whole;
        public Lazy<float>? Darkest;
        public Lazy<MarkLook?>? Look;
        public Lazy<PictureShown?>? Shown;
        public Lazy<ShapeTones?>? Tones;
    }

    // The bytes a picture is known by, at most.
    private const int MostBytes = 4096;

    // A picture stored in fewer bytes than one for this many pixels is of one colour, or nearly.
    private const int Plain = 24;

    private static readonly ConditionalWeakTable<IDocument, ShapePictures> Documents = [];

    private readonly ConcurrentDictionary<Key, Known> _known = new();

    /// <summary>The pictures of <paramref name="document"/>; for a page of none, some of its own.</summary>
    public static ShapePictures Of(IDocument? document) => document is null ? new ShapePictures() : Documents.GetValue(document, _ => new ShapePictures());

    private Known Of(DocumentImage image)
    {
        ReadOnlySpan<byte> bytes;
        ImageData? mask = null;
        try
        {
            bytes = image.Bytes().Span;
            // A picture of one colour is stored as next to nothing, the same for every picture of its size: what it shows is
            // its mask.
            mask = bytes.Length * (long)Plain < image.PixelWidth * (long)image.PixelHeight ? image.Mask() : null;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return new Known();
        }

        // Bytes spread over all of it: two pictures of one size differ somewhere among them.
        long hash = 17;
        int step = Math.Max(1, bytes.Length / MostBytes);
        for (int i = 0; i < bytes.Length; i += step)
        {
            hash = hash * 1_000_003 + bytes[i];
        }

        if (mask is not null)
        {
            var shown = new ShapePixelReader(mask);
            int all = mask.Width * mask.Height;
            for (int i = 0; i < all; i += Math.Max(1, all / MostBytes))
            {
                hash = hash * 1_000_003 + (int)(shown[i % mask.Width, i / mask.Width].Red * 255);
            }
        }

        return _known.GetOrAdd(new Key(image.Encoding, image.PixelWidth, image.PixelHeight, bytes.Length, hash), _ => new Known());
    }

    private static T Once<[DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicParameterlessConstructor)] T>(ref Lazy<T>? value, Func<T> make) =>
        (Volatile.Read(ref value) ?? Interlocked.CompareExchange(ref value, new Lazy<T>(make, LazyThreadSafetyMode.ExecutionAndPublication), null) ?? Volatile.Read(ref value)!).Value;

    /// <summary>Whether a picture shows all over: it has no mask, or one that leaves nothing out.</summary>
    public bool IsWhole(DocumentImage image) => Once(ref Of(image).Whole, () =>
    {
        try
        {
            if (image.Mask() is not { } mask)
            {
                return true;
            }

            var shown = new ShapePixelReader(mask);
            int all = mask.Width * mask.Height, step = Math.Max(1, all / 4096), hidden = 0, seen = 0;
            for (int i = 0; i < all; i += step, seen++)
            {
                hidden += shown[i % mask.Width, i / mask.Width].Red < 0.5f ? 1 : 0;
            }

            return hidden < 0.05f * seen;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return true;
        }
    });

    /// <summary>Whether a picture is pale all over: something is on it, and next to nothing darker than <paramref name="most"/>.</summary>
    public bool IsPale(DocumentImage image, float most) => image.Stencil is null && Once(ref Of(image).Darkest, () =>
    {
        try
        {
            var pixels = new ShapePixelReader(image.Decode());
            var mask = image.Mask();
            var shown = mask is null ? null : new ShapePixelReader(mask);
            const int Steps = 48;
            var tones = new float[Steps * Steps];
            for (int i = 0; i < tones.Length; i++)
            {
                int x = i % Steps, y = i / Steps;
                var colour = pixels[x * image.PixelWidth / Steps, y * image.PixelHeight / Steps];
                tones[i] = (shown is null ? colour : colour.Over(ShapeColour.White, shown[x * mask!.Width / Steps, y * mask.Height / Steps].Red)).Darkness;
            }

            // The tone all but a few of its places are lighter than; none when there is nothing on it.
            Array.Sort(tones);
            return tones[^1] > 0.03f ? tones[(int)(0.98f * (tones.Length - 1))] : float.MaxValue;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return float.MaxValue;
        }
    }) <= most;

    /// <summary>The main colours of a picture on white paper, how much they cover and whether it is a code; null when nothing is on it or it cannot be read.</summary>
    public ShapeTones? Tones(DocumentImage image) => Once(ref Of(image).Tones, () =>
    {
        try
        {
            var pixels = image.Stencil is null ? new ShapePixelReader(image.Decode()) : null;
            var stencil = image.Stencil is { } paint ? ShapeDrawn.Of(paint) : default;
            var mask = image.Mask();
            var shown = mask is null ? null : new ShapePixelReader(mask);
            return ShapeTones.Of((x, y) =>
            {
                var colour = pixels is null ? stencil : pixels[x, y];
                return shown is null ? colour : colour.Over(ShapeColour.White, shown[x * mask!.Width / image.PixelWidth, y * mask.Height / image.PixelHeight].Red);
            }, image.PixelWidth, image.PixelHeight);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return null;
        }
    });

    /// <summary>
    /// What a picture shows on white paper, its light places left out: their mean colour, and where they lie in it, as shares of
    /// its width and height; null when nothing is on it or it cannot be read.
    /// </summary>
    public PictureShown? Shown(DocumentImage image) => Once(ref Of(image).Shown, () =>
    {
        const int Steps = 160;
        const float Paper = 0.02f, OneHue = 0.75f;                               // lighter is paper; colours that lie further apart than this are several
        try
        {
            var pixels = image.Stencil is null ? new ShapePixelReader(image.Decode()) : null;
            var stencil = image.Stencil is { } paint ? ShapeDrawn.Of(paint) : default;
            var mask = image.Mask();
            var shown = mask is null ? null : new ShapePixelReader(mask);
            var (ink, hues) = (new ShapeInkMix(), new ShapeInkMix());
            int x0 = Steps, y0 = Steps, x1 = -1, y1 = -1;
            for (int y = 0; y < Steps; y++)
            {
                for (int x = 0; x < Steps; x++)
                {
                    var colour = pixels is null ? stencil : pixels[x * image.PixelWidth / Steps, y * image.PixelHeight / Steps];
                    colour = shown is null ? colour : colour.Over(ShapeColour.White, shown[x * mask!.Width / Steps, y * mask.Height / Steps].Red);
                    if (colour.Darkness > Paper)
                    {
                        ink.Add(colour, 1);
                        hues.Add(colour.Full(), colour.Darkness);                 // a pale mark's hues as they are at their full strength
                        (x0, y0, x1, y1) = (Math.Min(x0, x), Math.Min(y0, y), Math.Max(x1, x), Math.Max(y1, y));
                    }
                }
            }

            return x1 < 0 ? null : (PictureShown?)new PictureShown(ink.Colour, hues.OneHue < OneHue, x0 / (float)Steps, y0 / (float)Steps, (x1 + 1) / (float)Steps, (y1 + 1) / (float)Steps);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return null;
        }
    });

    /// <summary>The look of a picture in a box whose longer side is 1, its place left out; null when it cannot be read.</summary>
    public MarkLook? Look(DocumentImage image) => Once(ref Of(image).Look, () =>
    {
        float longer = Math.Max(image.PixelWidth, image.PixelHeight), width = image.PixelWidth / longer, height = image.PixelHeight / longer;
        try
        {
            return (MarkLook?)(image.Stencil is { } paint && image.Mask() is { } stencil ? ShapeMarks.Of(Painted(stencil, ShapeDrawn.Of(paint)), null, 0, 0, width, height)
                : ShapeMarks.Of(image.Decode(), image.Mask(), 0, 0, width, height));
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return null;
        }
    });

    /// <summary>The colour of a picture of a few pixels, or null when it cannot be read.</summary>
    public static ShapeColour? Small(DocumentImage image)
    {
        if (image.PixelWidth * (long)image.PixelHeight > 1 << 20)
        {
            return new ShapeColour(0.5f, 0.5f, 0.5f);
        }

        try
        {
            var pixels = image.Decode();
            return new ShapePixelReader(pixels)[pixels.Width / 2, pixels.Height / 2];
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return null;
        }
    }

    // A stencil as a picture: its colour where it paints, white elsewhere.
    private static ImageData Painted(ImageData stencil, ShapeColour colour)
    {
        var reader = new ShapePixelReader(stencil);
        int size = stencil.Width * stencil.Height;
        var pixels = new float[3 * size];
        for (int i = 0; i < size; i++)
        {
            var over = colour.Over(ShapeColour.White, reader[i % stencil.Width, i / stencil.Width].Red);
            (pixels[i], pixels[size + i], pixels[2 * size + i]) = (over.Red, over.Green, over.Blue);
        }

        return new ImageData(pixels, 3, stencil.Height, stencil.Width);
    }
}
