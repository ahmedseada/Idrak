// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Imaging;

/// <summary>
/// Image files read and written by their format. The library's codecs (<see cref="Codecs"/>: png, jpeg, bmp, netpbm) and
/// encoders (<see cref="Encoders"/>: png, jpeg, netpbm), each reached directly; codecs and encoders a caller hands over
/// are asked first and in order. A file is decoded by the first codec whose <see cref="IImageCodec.ReadInfo"/> knows
/// its first bytes (<see cref="ImageCodecs.HeaderBytes"/>); an encoder is chosen by its name or by the extension of the
/// path it writes. Anything else is not registered.
/// </summary>
public static class ImageFileFormats
{
    private static readonly IImageCodec[] LibraryCodecs = [new PngCodec(), new JpegCodec(), new BmpCodec(), new NetpbmCodec()];
    private static readonly IImageEncoder[] LibraryEncoders = [new PngEncoder(), new JpegImageEncoder(), new NetpbmEncoder()];

    /// <summary>The library's codecs, in the order a file is offered to them: png, jpeg, bmp, netpbm.</summary>
    public static IReadOnlyList<IImageCodec> Codecs { get; } = Array.AsReadOnly(LibraryCodecs);

    /// <summary>The library's encoders: png, jpeg, netpbm.</summary>
    public static IReadOnlyList<IImageEncoder> Encoders { get; } = Array.AsReadOnly(LibraryEncoders);

    /// <summary>The extensions the codecs read (<paramref name="own"/>'s first, then the library's), lower-case with the dot, each once.</summary>
    public static IReadOnlyList<string> Extensions(IReadOnlyList<IImageCodec>? own = null)
    {
        var extensions = new List<string>();
        IEnumerable<IImageCodec> codecs = own is null ? LibraryCodecs : own.Concat(LibraryCodecs);
        foreach (var codec in codecs)
        {
            foreach (string extension in codec.Extensions)
            {
                string lower = extension.ToLowerInvariant();
                if (!extensions.Contains(lower))
                {
                    extensions.Add(lower);
                }
            }
        }

        return extensions;
    }

    /// <summary>Whether a codec (<paramref name="own"/>'s, then the library's) lists the extension of <paramref name="path"/>.</summary>
    public static bool CanDecode(string path, IReadOnlyList<IImageCodec>? own = null)
    {
        ArgumentNullException.ThrowIfNull(path);
        var extension = Path.GetExtension(path.AsSpan());
        if (extension.IsEmpty)
        {
            return false;
        }

        if (own is not null)
        {
            foreach (var codec in own)
            {
                if (Lists(codec.Extensions, extension))
                {
                    return true;
                }
            }
        }

        foreach (var codec in LibraryCodecs)
        {
            if (Lists(codec.Extensions, extension))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The name of the codec that reads a file starting with <paramref name="header"/> (for example "png" or "jpeg"), or
    /// null when none does: a check of the header, before anything is decoded.
    /// </summary>
    public static string? FormatOf(ReadOnlySpan<byte> header, IReadOnlyList<IImageCodec>? own = null) => CodecOf(header, own)?.Name;

    /// <summary>The size and channels of an image file, read from its start; null when no codec knows its format.</summary>
    public static ImageInfo? ReadInfo(string path, IReadOnlyList<IImageCodec>? own = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        byte[] head = ArrayPool<byte>.Shared.Rent(ImageCodecs.HeaderBytes);  // one per file of a folder: pooled, not allocated
        try
        {
            int length;
            using (var stream = File.OpenRead(path))
            {
                length = stream.ReadAtLeast(head.AsSpan(0, ImageCodecs.HeaderBytes), ImageCodecs.HeaderBytes, throwOnEndOfStream: false);
            }

            if (CodecOf(head.AsSpan(0, length), own) is not { } codec)
            {
                return null;
            }

            var info = codec.ReadInfo(head.AsSpan(0, length));

            // The size lies past the first bytes (a JPEG's frame header after long EXIF and ICC segments): ask with all of them.
            return info is { Width: 0 } && length == ImageCodecs.HeaderBytes ? codec.ReadInfo(File.ReadAllBytes(path)) : info;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(head);
        }
    }

    /// <summary>The size and channels of an image file held in memory; null when no codec knows its format.</summary>
    public static ImageInfo? ReadInfo(ReadOnlySpan<byte> file, IReadOnlyList<IImageCodec>? own = null)
    {
        var header = file[..Math.Min(file.Length, ImageCodecs.HeaderBytes)];
        if (CodecOf(header, own) is not { } codec)
        {
            return null;
        }

        var info = codec.ReadInfo(header);
        return info is { Width: 0 } && file.Length > header.Length ? codec.ReadInfo(file) : info;
    }

    /// <summary>Decodes the image file <paramref name="path"/> with the codec that knows its first bytes.</summary>
    /// <exception cref="InvalidDataException">No codec reads it, or it is damaged (the message names the file).</exception>
    /// <exception cref="NotSupportedException">A variant of its format the codec does not read.</exception>
    public static ImageData Decode(string path, IReadOnlyList<IImageCodec>? own = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        // The file's bytes in a pooled buffer: a data loader decodes one file per sample, most past the large-object size.
        using var stream = File.OpenRead(path);
        long size = stream.Length;
        if (size > Array.MaxLength)
        {
            throw new IOException($"{path}: {size} bytes is too large for an image file.");
        }

        byte[] bytes = ArrayPool<byte>.Shared.Rent((int)size);
        try
        {
            int length = stream.ReadAtLeast(bytes.AsSpan(0, (int)size), (int)size, throwOnEndOfStream: false);
            return Decode(bytes.AsSpan(0, length), path, own);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(bytes);
        }
    }

    /// <summary>Decodes an image file held in memory with the codec that knows its first bytes.</summary>
    /// <exception cref="InvalidDataException">No codec reads it, or it is damaged.</exception>
    /// <exception cref="NotSupportedException">A variant of its format the codec does not read.</exception>
    public static ImageData Decode(ReadOnlySpan<byte> file, IReadOnlyList<IImageCodec>? own = null) => Decode(file, "image", own);

    /// <summary>Decodes an image file and resizes it to <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/> (<see cref="ImageData.Resize(int, int, int)"/>).</summary>
    public static float[] Load(string path, int channels, int height, int width, IReadOnlyList<IImageCodec>? own = null) =>
        Decode(path, own).Resize(channels, height, width);

    /// <summary>The encoder named <paramref name="name"/> (ignoring case): the first of <paramref name="own"/> with that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Another name: not registered.</exception>
    public static IImageEncoder EncoderNamed(string name, IReadOnlyList<IImageEncoder>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        var trimmed = name.AsSpan().Trim();
        if (own is not null)
        {
            foreach (var encoder in own)
            {
                if (trimmed.Equals(encoder.Name, StringComparison.OrdinalIgnoreCase))
                {
                    return encoder;
                }
            }
        }

        foreach (var encoder in LibraryEncoders)
        {
            if (trimmed.Equals(encoder.Name, StringComparison.OrdinalIgnoreCase))
            {
                return encoder;
            }
        }

        throw new NotSupportedException($"The image encoder '{name}' is not registered (the library's: {string.Join(", ", LibraryEncoders.Select(e => e.Name))}{Handed(own)}).");
    }

    /// <summary>The encoder that writes files of <paramref name="path"/>'s extension: the first of <paramref name="own"/> that lists it, else the library's.</summary>
    /// <exception cref="NotSupportedException">No encoder lists the extension: not registered.</exception>
    public static IImageEncoder EncoderFor(string path, IReadOnlyList<IImageEncoder>? own = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var extension = Path.GetExtension(path.AsSpan());
        if (!extension.IsEmpty)
        {
            if (own is not null)
            {
                foreach (var encoder in own)
                {
                    if (Lists(encoder.Extensions, extension))
                    {
                        return encoder;
                    }
                }
            }

            foreach (var encoder in LibraryEncoders)
            {
                if (Lists(encoder.Extensions, extension))
                {
                    return encoder;
                }
            }
        }

        var written = new List<string>();
        IEnumerable<IImageEncoder> encoders = own is null ? LibraryEncoders : own.Concat(LibraryEncoders);
        foreach (var encoder in encoders)
        {
            written.AddRange(encoder.Extensions);
        }

        throw new NotSupportedException($"No image encoder writes '{extension}' files: not registered ({string.Join(", ", written.Distinct(StringComparer.OrdinalIgnoreCase))}).");
    }

    /// <summary>Writes <paramref name="image"/> to <paramref name="path"/> in the format of its extension (<see cref="EncoderFor"/>), making its folder.</summary>
    /// <exception cref="NotSupportedException">No encoder writes the extension.</exception>
    public static void Save(string path, ImageData image, IReadOnlyList<IImageEncoder>? own = null)
    {
        ArgumentNullException.ThrowIfNull(image);
        var bytes = EncoderFor(path, own).Encode(image);
        if (Path.GetDirectoryName(Path.GetFullPath(path)) is { Length: > 0 } folder)
        {
            Directory.CreateDirectory(folder);
        }

        File.WriteAllBytes(path, bytes);
    }

    // The first codec (one's own, then the library's) whose ReadInfo knows the header.
    private static IImageCodec? CodecOf(ReadOnlySpan<byte> header, IReadOnlyList<IImageCodec>? own)
    {
        header = header[..Math.Min(header.Length, ImageCodecs.HeaderBytes)];
        if (own is not null)
        {
            foreach (var codec in own)
            {
                if (codec.ReadInfo(header) is not null)
                {
                    return codec;
                }
            }
        }

        foreach (var codec in LibraryCodecs)
        {
            if (codec.ReadInfo(header) is not null)
            {
                return codec;
            }
        }

        return null;
    }

    private static ImageData Decode(ReadOnlySpan<byte> bytes, string path, IReadOnlyList<IImageCodec>? own)
    {
        var codec = CodecOf(bytes, own)
                    ?? throw new InvalidDataException($"{path}: not an image format of the codecs (the library's: {string.Join(", ", LibraryCodecs.Select(c => c.Name))}"
                                                      + $"{(own is { Count: > 0 } ? $"; handed over: {string.Join(", ", own.Select(c => c.Name))}" : "")}): not registered.");
        try
        {
            return codec.Decode(bytes);
        }
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentOutOfRangeException or ArgumentException or EndOfStreamException)
        {
            throw new InvalidDataException($"{path}: a damaged {codec.Name} file ({e.Message}).", e);
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"{path}: {e.Message}", e);
        }
        catch (NotSupportedException e)
        {
            throw new NotSupportedException($"{path}: {e.Message}", e);
        }
    }

    // Whether `extensions` holds `extension` (with the dot, case ignored).
    private static bool Lists(IReadOnlyCollection<string> extensions, ReadOnlySpan<char> extension)
    {
        foreach (string listed in extensions)
        {
            if (extension.Equals(listed, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static string Handed(IReadOnlyList<IImageEncoder>? own) => own is { Count: > 0 } ? $"; handed over: {string.Join(", ", own.Select(e => e.Name))}" : "";
}
