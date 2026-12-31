// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Imaging;

/// <summary>
/// A chat message's image (<see cref="ChatImage"/>: the encoded bytes as a client sent them) read the way transformers'
/// <c>load_image</c> reads a file: decoded by the registered codecs and turned upright by its EXIF orientation
/// (<c>ImageOps.exif_transpose</c>; an 8-bit image stays 8-bit), as <see cref="ImageCodecs"/> gives every image. The command
/// line's images and the server's uploads and data URLs come through here.
/// </summary>
public static class ChatImageDecoder
{
    /// <summary>The image's pixels: decoded by the codec that reads its bytes and turned by its EXIF orientation (<see cref="ImageCodecs.Upright"/>).</summary>
    /// <exception cref="InvalidDataException">No registered codec reads it, or its data is damaged.</exception>
    public static ImageData Decode(ChatImage image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return Decode(image.Data.Span);
    }

    /// <summary>An image file held in memory, decoded and turned upright (see <see cref="Decode(ChatImage)"/>).</summary>
    /// <exception cref="InvalidDataException">No registered codec reads it, or its data is damaged.</exception>
    public static ImageData Decode(ReadOnlySpan<byte> file) => ImageCodecs.Decode(file);

    /// <summary>
    /// The width and height of an image file held in memory as <see cref="Decode(ReadOnlySpan{byte})"/> gives it (turned
    /// upright: swapped for the EXIF orientations 5 to 8), read from its header without decoding it; null when no
    /// registered codec knows its format or its header gives no size.
    /// </summary>
    public static (int Width, int Height)? Size(ReadOnlySpan<byte> file) =>
        ImageCodecs.ReadInfo(file) is { Width: > 0, Height: > 0 } info ? (info.Width, info.Height) : null;

    /// <summary>
    /// The name of the registered codec that reads the image's bytes (for example "png" or "jpeg"), or null when none
    /// does (a GIF or WebP file, or bytes that are no image): a check of the header, before anything is decoded.
    /// </summary>
    public static string? FormatOf(ChatImage image)
    {
        ArgumentNullException.ThrowIfNull(image);
        var header = image.Data.Span[..Math.Min(image.Data.Length, ImageCodecs.HeaderBytes)];
        foreach (string name in ImageCodecs.Names)
        {
            if (ImageCodecs.Get(name).ReadInfo(header) is not null)
            {
                return name;
            }
        }

        return null;
    }

    /// <summary>
    /// The image upright and grey, as an 8-bit binary PGM: each pixel Pillow's <c>convert("L")</c> of its 8-bit red, green
    /// and blue ((19595 R + 38470 G + 7471 B + 32768) &gt;&gt; 16; a grey image keeps its values). A preprocessor reads it
    /// exactly as it reads the original with <see cref="ImagePreprocessor.Grayscale"/> on, so a server can turn one
    /// request's images grey without changing the model's preprocessing.
    /// </summary>
    /// <exception cref="InvalidDataException">No registered codec reads it, or its data is damaged.</exception>
    public static ChatImage Grayscale(ChatImage image)
    {
        var pixels = Decode(image);
        var grey = ImagePreprocessor.ToBytes(pixels, grayscale: true)[0];
        byte[] header = Encoding.ASCII.GetBytes($"P5\n{pixels.Width} {pixels.Height}\n255\n");
        var file = new byte[header.Length + grey.Length];
        header.CopyTo(file, 0);
        grey.CopyTo(file, header.Length);
        return ChatImage.FromBytes(file, "image/x-portable-graymap");
    }

    /// <summary>
    /// The image grey, as Pillow's <c>convert("L")</c> of its 8-bit red, green and blue ((19595 R + 38470 G + 7471 B +
    /// 32768) &gt;&gt; 16; a grey image keeps its values), one channel: the library's <c>grayscale</c> image transform.
    /// </summary>
    public static ImageData Grayscale(ImageData image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return image.Channels == 1 ? image : PillowImageOps.FromBytes(ImagePreprocessor.ToBytes(image, grayscale: true), image.Height, image.Width);
    }

    /// <summary>The EXIF orientation of an image file (1 to 8; 1 when it has none): <see cref="ImageOrientation.Read"/>.</summary>
    public static int Orientation(ReadOnlySpan<byte> file) => ImageOrientation.Read(file);

    /// <summary>The image turned upright for EXIF orientation <paramref name="orientation"/>: <see cref="ImageOrientation.Apply(ImageData, int)"/>.</summary>
    public static ImageData Orient(ImageData image, int orientation) => ImageOrientation.Apply(image, orientation);
}
