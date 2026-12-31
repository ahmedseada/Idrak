// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Data;

/// <summary>What an image file's header says (from <see cref="ImageCodecs"/>: of the upright image, <see cref="ImageCodecs.Upright"/>).</summary>
/// <param name="Width">Pixels per row.</param>
/// <param name="Height">Rows.</param>
/// <param name="Channels">Channels once decoded: 1 for grey, 3 for colour (alpha is not counted).</param>
/// <param name="Format">The codec's name, e.g. "png".</param>
public readonly record struct ImageInfo(int Width, int Height, int Channels, string Format);

/// <summary>
/// Reads one image format; register it with <see cref="ImageCodecs.Register"/>. A codec decides from a file's first
/// bytes whether the file is in its format, so the extension only decides which files a folder source picks up.
/// </summary>
public interface IImageCodec
{
    /// <summary>The format's name, e.g. "png" (names ignore case).</summary>
    string Name { get; }

    /// <summary>The file extensions of the format, with the dot, e.g. ".png".</summary>
    IReadOnlyCollection<string> Extensions { get; }

    /// <summary>
    /// The size and channels from the start of a file (its first 64 KiB, or all of a smaller file), or null when the
    /// bytes are not this format. A file of the format whose size lies further in (a JPEG with long EXIF and ICC
    /// segments before its frame header) answers a width and height of 0; <see cref="ImageCodecs.ReadInfo(string)"/> (and its in-memory sibling) then asks
    /// again with the whole file.
    /// </summary>
    ImageInfo? ReadInfo(ReadOnlySpan<byte> header);

    /// <summary>
    /// Decodes a whole file, its pixels as stored (<see cref="Orientation"/> says how to turn them): a damaged file is an <see cref="InvalidDataException"/>, a valid file in a variant the codec
    /// does not read (a CMYK JPEG, say) an <see cref="InvalidDataException"/> or a <see cref="NotSupportedException"/>.
    /// </summary>
    ImageData Decode(ReadOnlySpan<byte> file);

    /// <summary>
    /// How much each pixel of <see cref="Decode"/> shows (one channel of the same size, 0 clear to 1 opaque), where the file
    /// says it; null when it says nothing (every pixel opaque) or the codec does not read it, the default.
    /// </summary>
    ImageData? DecodeAlpha(ReadOnlySpan<byte> file) => null;

    /// <summary>
    /// How the file asks for the pixels of <see cref="Decode"/> to be turned to stand upright (an EXIF orientation, 1 to 8;
    /// 1: as they are), from a whole file or its start. By default the EXIF tag of a JPEG or a PNG
    /// (<see cref="ImageOrientation.Read"/>); a codec whose <see cref="Decode"/> turns the picture itself answers 1.
    /// </summary>
    int Orientation(ReadOnlySpan<byte> file) => ImageOrientation.Read(file);

    /// <summary>
    /// The samples of image data a container holds (a PDF's image) as the data stores them, no colour made of them, read
    /// with what the container says beside it (<paramref name="options"/>): the container then applies its own colour
    /// space, ranges and masks. Null, the default, when the codec reads whole files only: the container then takes the
    /// pixels of <see cref="Decode"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">The data is damaged so that nothing of the image can be read, or takes more than <see cref="ImageCodecOptions.MaxBytes"/>.</exception>
    /// <exception cref="NotSupportedException">The data is a variant the codec does not read (named).</exception>
    ImageSamples? DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options) => null;
}

/// <summary>
/// The image formats that <c>ImageFolderSource</c> and the command-line tool read, by name (ignoring case). Built
/// in, without dependencies: "png" (every bit depth and colour type, interlaced or not, inflated with the zlib in .NET),
/// "jpeg" (baseline and progressive, grey, YCbCr, RGB, CMYK and YCCK, any whole sampling ratio, decoded to Pillow's RGB; not
/// 12-bit or arithmetic-coded), "bmp" (1, 4, 8, 16, 24 and 32 bits, uncompressed or with bit fields), "netpbm"
/// (PGM and PPM, text or binary), "jpeg2000" (JP2 files and raw codestreams, 1 to 16 bits), "jbig2" (standalone files, and
/// the segments a document holds) and "ccitt" (fax data a document holds: it has no file of its own). Alpha is no part of the pixels: <see cref="DecodeAlpha"/> gives it for the formats whose codec reads it (png).
/// Register a codec for another format with <see cref="Register"/>.
/// </summary>
public static class ImageCodecs
{
    /// <summary>The bytes of a file's start that <see cref="IImageCodec.ReadInfo"/> receives.</summary>
    public const int HeaderBytes = 64 * 1024;

    /// <summary>The variable that has images read as stored when "0", "false", "off" or "no": "IDRAK_IMAGE_UPRIGHT".</summary>
    public const string UprightVariable = "IDRAK_IMAGE_UPRIGHT";

    // The most recently registered first; the built-ins png, jpeg, bmp, netpbm, jpeg2000, jbig2, ccitt in that order (core
    // registers them, as library defaults, on the registry's first use: Idrak.Abstraction cannot name its codecs).
    private static readonly SlotTable<string, IImageCodec> Registry =
        new(nameof(ImageCodecs), (slot, app, library) => new GuardedCodec(slot, app, library), StringComparer.OrdinalIgnoreCase, newestFirst: true);

    static ImageCodecs() => LibraryDefaults.Ensure(typeof(ImageCodecs));

    /// <summary>
    /// Whether images are read upright (default true, or what <see cref="UprightVariable"/> says): the pixels turned, and the
    /// size told, by the orientation the file asks for (a phone's photo: <see cref="IImageCodec.Orientation"/>). False: as
    /// stored. An image inside a document is its page's to place and is never turned.
    /// </summary>
    public static bool Upright { get; set; } = !ComputeResources.SwitchedOff(Environment.GetEnvironmentVariable(UprightVariable));

    /// <summary>
    /// Registers <paramref name="codec"/>: one of a registered name takes its place (a built-in stays behind it as its
    /// fallback, see <see cref="SetPolicy"/>), a new one is asked first.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IImageCodec codec)
    {
        ArgumentNullException.ThrowIfNull(codec);
        ArgumentException.ThrowIfNullOrWhiteSpace(codec.Name);
        Registry.Register(codec.Name, codec, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's codec <paramref name="name"/> (a built-in name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered codec names, the first asked first.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The extensions of the registered codecs (with the dot, lower case).</summary>
    public static IReadOnlyCollection<string> Extensions => [.. Registry.Values.SelectMany(c => c.Extensions).Select(e => e.ToLowerInvariant()).Distinct()];

    /// <summary>The codec registered as <paramref name="name"/> (any case).</summary>
    public static IImageCodec Get(string name) => Registry.Find(name)
        ?? throw new NotRegisteredException(nameof(ImageCodecs), name, Names,
            $"No image codec '{name}' is registered ({string.Join(", ", Names)}); add it with ImageCodecs.Register.");

    /// <summary>The library's codec <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IImageCodec? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the codec <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>What happens when the app's codec <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set: the error reaches the caller; <see cref="SlotPolicy.FallBack"/> retries on the library's).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    /// <summary>Whether a registered codec lists the extension of <paramref name="path"/>.</summary>
    public static bool CanDecode(string path)
    {
        string extension = Path.GetExtension(path);
        return extension.Length > 0 && Registry.Values.Any(c => c.Extensions.Contains(extension, StringComparer.OrdinalIgnoreCase));
    }

    /// <summary>The size (of the image as <see cref="Decode(string)"/> gives it) and channels of an image file, or null when no registered codec knows its format.</summary>
    public static ImageInfo? ReadInfo(string path)
    {
        byte[] head = ArrayPool<byte>.Shared.Rent(HeaderBytes);              // one per file of a folder: pooled, not allocated
        try
        {
            using var stream = File.OpenRead(path);
            int length = stream.ReadAtLeast(head.AsSpan(0, HeaderBytes), HeaderBytes, throwOnEndOfStream: false);
            foreach (var codec in Codecs())
            {
                if (codec.ReadInfo(head.AsSpan(0, length)) is { } info)
                {
                    // The size lies past the first bytes (a JPEG's frame header after long EXIF and ICC segments): ask with all of them.
                    if (info.Width == 0 && length == HeaderBytes)
                    {
                        byte[] all = File.ReadAllBytes(path);
                        return Shown(codec.ReadInfo(all), codec, all);
                    }

                    return length == HeaderBytes && Upright && codec.Orientation(head.AsSpan(0, length)) == 1 && ImageOrientation.LatePng(stream, head.AsSpan(0, length)) is { } late
                        ? Shown(info, codec, late) : Shown(info, codec, head.AsSpan(0, length));
                }
            }

            return null;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(head);
        }
    }

    /// <summary>
    /// The size and channels of an image file held in memory, or null when no registered codec knows its format: from its
    /// first bytes, or all of them when the size lies further on (a JPEG's frame header after long EXIF and ICC
    /// segments). Nothing is decoded.
    /// </summary>
    public static ImageInfo? ReadInfo(ReadOnlySpan<byte> file)
    {
        var header = file[..Math.Min(file.Length, HeaderBytes)];
        foreach (var codec in Codecs())
        {
            if (codec.ReadInfo(header) is { } info)
            {
                return Shown(info.Width == 0 && file.Length > header.Length ? codec.ReadInfo(file) : info, codec, file);
            }
        }

        return null;
    }

    // The header's size as the image is shown: its sides swapped for a quarter turn.
    private static ImageInfo? Shown(ImageInfo? info, IImageCodec codec, ReadOnlySpan<byte> file) =>
        info is { } stored && Upright && codec.Orientation(file) is >= 5 and <= 8 ? stored with { Width = stored.Height, Height = stored.Width } : info;

    /// <summary>Decodes an image file with the codec that knows its format, upright (<see cref="Upright"/>).</summary>
    /// <exception cref="InvalidDataException">No registered codec reads the file; the message names the file and the codecs.</exception>
    public static ImageData Decode(string path)
    {
        var stored = Decode(path, out int orientation);
        return Upright ? ImageOrientation.Apply(stored, orientation) : stored;
    }

    /// <summary>Decodes an image file, its pixels as stored whatever <see cref="Upright"/> says, and tells how the file asks for them to be turned (<see cref="ImageOrientation.Apply(ImageData, int)"/>).</summary>
    /// <exception cref="InvalidDataException">No registered codec reads the file; the message names the file and the codecs.</exception>
    public static ImageData Decode(string path, out int orientation)
    {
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
            return Decode(bytes.AsSpan(0, length), path, out orientation);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(bytes);
        }
    }

    /// <summary>Decodes an image file held in memory (a chat message's image, a download) with the codec that knows its format, upright (<see cref="Upright"/>).</summary>
    /// <exception cref="InvalidDataException">No registered codec reads the bytes, or they are damaged.</exception>
    public static ImageData Decode(ReadOnlySpan<byte> file)
    {
        var stored = Decode(file, out int orientation);
        return Upright ? ImageOrientation.Apply(stored, orientation) : stored;
    }

    /// <summary>Decodes an image file held in memory, its pixels as stored whatever <see cref="Upright"/> says, and tells how the file asks for them to be turned.</summary>
    /// <exception cref="InvalidDataException">No registered codec reads the bytes, or they are damaged.</exception>
    public static ImageData Decode(ReadOnlySpan<byte> file, out int orientation) => Decode(file, "image", out orientation);

    private static ImageData Decode(ReadOnlySpan<byte> bytes, string path, out int orientation)
    {
        var header = bytes[..Math.Min(bytes.Length, HeaderBytes)];
        foreach (var codec in Codecs())
        {
            if (codec.ReadInfo(header) is not null)
            {
                try
                {
                    orientation = codec.Orientation(bytes);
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
        }

        throw new InvalidDataException($"{path}: not an image format of the registered codecs ({string.Join(", ", Names)}); register one with ImageCodecs.Register.");
    }

    /// <summary>
    /// How much each pixel of an image file held in memory shows, as <see cref="Decode(ReadOnlySpan{byte})"/> gives the pixels
    /// (one channel, 0 clear to 1 opaque); null when the file does not say, or its codec does not read it: all of it shows.
    /// </summary>
    /// <exception cref="InvalidDataException">No registered codec reads the bytes, or they are damaged.</exception>
    public static ImageData? DecodeAlpha(ReadOnlySpan<byte> file)
    {
        var header = file[..Math.Min(file.Length, HeaderBytes)];
        foreach (var codec in Codecs())
        {
            if (codec.ReadInfo(header) is null)
            {
                continue;
            }

            try
            {
                return codec.DecodeAlpha(file) is not { } stored ? null : Upright ? ImageOrientation.Apply(stored, codec.Orientation(file)) : stored;
            }
            catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or EndOfStreamException)
            {
                throw new InvalidDataException($"a damaged {codec.Name} file ({e.Message}).", e);
            }
        }

        throw new InvalidDataException($"not an image format of the registered codecs ({string.Join(", ", Names)}); register one with ImageCodecs.Register.");
    }

    /// <summary>Decodes an image file and resizes it to <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/> (<see cref="ImageData.Resize(int, int, int)"/>).</summary>
    public static float[] Load(string path, int channels, int height, int width) => Decode(path).Resize(channels, height, width);

    private static IReadOnlyList<IImageCodec> Codecs() => Registry.Values;

    // An app's codec over a built-in: each call falls back on its own, or is compared with the built-in's.
    private sealed class GuardedCodec(Slot slot, IImageCodec app, IImageCodec library) : IImageCodec
    {
        public string Name => app.Name;

        public IReadOnlyCollection<string> Extensions => app.Extensions;

        public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.ReadInfo(header);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        run.Done(Comparisons.Exact(answer, app.ReadInfo(header)));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return app.ReadInfo(header);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.ReadInfo(header);
            }
        }

        public ImageData Decode(ReadOnlySpan<byte> file)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.Decode(file);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        var other = app.Decode(file);
                        run.Done(Comparisons.Exact((answer.Channels, answer.Height, answer.Width), (other.Channels, other.Height, other.Width))
                                 ?? Comparisons.Difference(answer.Pixels, other.Pixels, 1e-5f));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return app.Decode(file);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Decode(file);
            }
        }

        public ImageData? DecodeAlpha(ReadOnlySpan<byte> file)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                return library.DecodeAlpha(file);                           // the pixels given are the library's
            }

            try
            {
                return app.DecodeAlpha(file);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.DecodeAlpha(file);
            }
        }

        public int Orientation(ReadOnlySpan<byte> file)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                return library.Orientation(file);                           // the pixels given are the library's
            }

            try
            {
                return app.Orientation(file);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Orientation(file);
            }
        }

        public ImageSamples? DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.DecodeSamples(data, options);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        run.Done(Difference(answer, app.DecodeSamples(data, options)));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return app.DecodeSamples(data, options);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.DecodeSamples(data, options);
            }
        }

        // What differs between two codecs' samples (null: nothing): their sizes, then their planes' rows.
        private static string? Difference(ImageSamples? answer, ImageSamples? other)
        {
            if (answer is null || other is null)
            {
                return Comparisons.Exact(answer is null, other is null);
            }

            string? found = Comparisons.Exact((answer.Width, answer.Height, answer.Bits, answer.Planes.Count), (other.Width, other.Height, other.Bits, other.Planes.Count));
            for (int c = 0; found is null && c < answer.Planes.Count; c++)
            {
                int bytes = answer.RowBytes * answer.Height;
                found = Comparisons.Exact(true, answer.Planes[c].Span[..bytes].SequenceEqual(other.Planes[c].Span[..bytes]));
            }

            return found;
        }
    }
}
