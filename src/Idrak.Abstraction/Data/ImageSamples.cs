// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Data;

/// <summary>
/// What a container (a document, a file format around the image data) says about image data it holds, for
/// <see cref="IImageCodec.DecodeSamples"/>: its size, its colour space's kind and components, the parameters it stores
/// beside the data, data several images share, and how much memory the samples may take. A codec reads what it knows and
/// ignores the rest; each has a default that says nothing.
/// </summary>
public sealed record ImageCodecOptions
{
    /// <summary>A container that says nothing.</summary>
    public static ImageCodecOptions None { get; } = new();

    /// <summary>The image's width in pixels as the container states it; 0 when it does not.</summary>
    public int Width { get; init; }

    /// <summary>The image's height in pixels as the container states it; 0 when it does not.</summary>
    public int Height { get; init; }

    /// <summary>
    /// The kind of colour space the container gives, which wins over what the data says of itself: one of
    /// <see cref="ImageSamples"/>' names, or the container's own; null when it gives none (the data's own stands).
    /// </summary>
    public string? Colour { get; init; }

    /// <summary>The components of the container's colour space; 0 when it gives none.</summary>
    public int Components { get; init; }

    /// <summary>Data several images share, stored once beside them (a JBIG2 image's global segments); empty when there is none.</summary>
    public ReadOnlyMemory<byte> Shared { get; init; }

    /// <summary>The parameters stored beside the data, by the container's names for them (any case), a truth value as 1 or 0.</summary>
    public IReadOnlyDictionary<string, double> Parameters { get; init; } = new Dictionary<string, double>(0);

    /// <summary>The most bytes the samples, or anything a codec makes on the way to them, may take; 0 for no limit but an array's.</summary>
    public long MaxBytes { get; init; }

    /// <summary>The parameter <paramref name="name"/> (any case), or <paramref name="otherwise"/> when the container gives none.</summary>
    public double Number(string name, double otherwise)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (Parameters.TryGetValue(name, out double value))
        {
            return value;
        }

        foreach (var (key, given) in Parameters)
        {
            if (string.Equals(key, name, StringComparison.OrdinalIgnoreCase))
            {
                return given;
            }
        }

        return otherwise;
    }

    /// <summary>The parameter <paramref name="name"/> as a truth value (any number but 0 is true).</summary>
    public bool Flag(string name, bool otherwise) => Number(name, otherwise ? 1 : 0) != 0;
}

/// <summary>
/// An image's samples as its data stores them, before any colour is made of them: what a container that has its own colour
/// space, ranges and masks (a PDF's image) needs from a codec. Each component is a plane of its own, its rows padded to
/// whole bytes, its samples packed most significant bit first (16-bit samples big-endian), 0 to the largest value of
/// <see cref="Bits"/>.
/// </summary>
public sealed class ImageSamples
{
    /// <summary>One component, light: 0 black.</summary>
    public const string Grey = "grey";

    /// <summary>Red, green and blue.</summary>
    public const string Rgb = "rgb";

    /// <summary>Cyan, magenta, yellow and black ink: 0 none.</summary>
    public const string Cmyk = "cmyk";

    /// <summary>One component, an index into a table of colours the container holds.</summary>
    public const string Indexed = "indexed";

    /// <summary>Samples of <paramref name="bits"/> bits, a plane a component (used directly, not copied).</summary>
    /// <exception cref="ArgumentException">A plane does not hold its rows, or the bits are not 1, 2, 4, 8 or 16.</exception>
    public ImageSamples(int width, int height, int bits, IReadOnlyList<ReadOnlyMemory<byte>> planes)
    {
        ArgumentNullException.ThrowIfNull(planes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (bits is not (1 or 2 or 4 or 8 or 16) || planes.Count == 0)
        {
            throw new ArgumentException($"{planes.Count} components of {bits} bits: samples have at least one component, of 1, 2, 4, 8 or 16 bits.", nameof(bits));
        }

        long rowBytes = ((long)width * bits + 7) / 8;
        foreach (var plane in planes)
        {
            if (plane.Length < rowBytes * height)
            {
                throw new ArgumentException($"A plane of {plane.Length} bytes does not hold {height} rows of {rowBytes}.", nameof(planes));
            }
        }

        (Width, Height, Bits, Planes) = (width, height, bits, planes);
    }

    /// <summary>Samples a row.</summary>
    public int Width { get; }

    /// <summary>Rows.</summary>
    public int Height { get; }

    /// <summary>Bits a sample: 1, 2, 4, 8 or 16.</summary>
    public int Bits { get; }

    /// <summary>The bytes of a plane's row.</summary>
    public int RowBytes => (int)(((long)Width * Bits + 7) / 8);

    /// <summary>The components, each a plane of <see cref="Height"/> rows of <see cref="RowBytes"/> bytes (at least).</summary>
    public IReadOnlyList<ReadOnlyMemory<byte>> Planes { get; }

    /// <summary>What the data says its components are (<see cref="Grey"/>, <see cref="Rgb"/>, <see cref="Cmyk"/>), or null when it does not say.</summary>
    public string? Colour { get; init; }

    /// <summary>The colour profile the data says its components are given in, as it holds it (a <see cref="ColourProfiles"/> reader reads it); empty when it gives none.</summary>
    public ReadOnlyMemory<byte> Profile { get; init; }

    /// <summary>The opacity the data holds with its colours: one component of the same size, 0 clear to the largest value opaque; null when it holds none or none was asked for.</summary>
    public ImageSamples? Opacity { get; init; }

    /// <summary>What of the data was damaged and read around (rows left white, a part left out), for a person; null when nothing was.</summary>
    public string? Damage { get; init; }
}
