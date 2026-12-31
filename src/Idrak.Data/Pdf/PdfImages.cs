// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;

namespace Idrak.Data.Pdf;

/// <summary>How an image's samples become pixels: its colour space by what is done with it.</summary>
internal enum PdfImageColour : byte
{
    /// <summary>One component, grey (DeviceGray, CalGray, ICCBased with one).</summary>
    Grey,

    /// <summary>Three components, red, green and blue (DeviceRGB, CalRGB, ICCBased with three).</summary>
    Rgb,

    /// <summary>Four components, inks (DeviceCMYK, ICCBased with four).</summary>
    Cmyk,

    /// <summary>One index into a table of a base space's colours.</summary>
    Indexed,

    /// <summary>CIE L*a*b*, under the space's white point.</summary>
    Lab,

    /// <summary>An image mask: one bit, painted or not.</summary>
    Stencil,

    /// <summary>Separation or DeviceN: its components through a tint transform into an alternate space (<see cref="PdfColourSpace.Base"/>).</summary>
    Tint,

    /// <summary>A space an image cannot be painted in (Pattern): named, not decoded.</summary>
    Unsupported,

    /// <summary>Not a colour space (damaged).</summary>
    Unknown,
}

/// <summary>
/// A colour space as an image uses it (ISO 32000-2, 8.6): its kind, its components, and for an indexed space its base,
/// highest index and table, for Lab its white point and ranges. An ICC-based space's colours go through its profile
/// (<see cref="Profile"/>); calibrations are not applied: a calibrated space is read by its component count.
/// </summary>
internal sealed class PdfColourSpace
{
    public static PdfColourSpace Grey { get; } = new() { Kind = PdfImageColour.Grey, Components = 1, Name = "DeviceGray" };

    public static PdfColourSpace Rgb { get; } = new() { Kind = PdfImageColour.Rgb, Components = 3, Name = "DeviceRGB" };

    public static PdfColourSpace Cmyk { get; } = new() { Kind = PdfImageColour.Cmyk, Components = 4, Name = "DeviceCMYK" };

    public PdfImageColour Kind { get; init; }

    public int Components { get; init; }

    /// <summary>Its name as the file gives it ("DeviceRGB", "ICCBased", "Separation").</summary>
    public string Name { get; init; } = "";

    /// <summary>An indexed space's base (grey, RGB, CMYK, Lab or a tint), or a tint's alternate space.</summary>
    public PdfColourSpace? Base { get; init; }

    /// <summary>A Separation's or DeviceN's tint transform (its components to the alternate space's).</summary>
    public PdfFunction? Function { get; init; }

    /// <summary>What an ICC-based space's grey, RGB or ink means as light; null where its colours are read as the kind says (a profile whose colours are light already, or none applied).</summary>
    public IColourProfile? Profile { get; init; }

    private readonly string? _note;

    /// <summary>What of it (or of the space under it) could not be read, and how its colours are read instead; null when nothing.</summary>
    public string? Note
    {
        get => _note ?? Base?.Note;
        init => _note = value;
    }

    private byte[]? _table;

    /// <summary>An indexed space's table read once ((highest + 1) x the base's components bytes, zeros past what the file holds).</summary>
    public byte[] Table(PdfFile file)
    {
        if (Volatile.Read(ref _table) is { } known)
        {
            return known;
        }

        byte[] table = new byte[(Highest + 1) * (Base?.Components ?? 1)];
        var lookup = file.Resolve(Lookup);
        if (lookup.AsString is { } text)
        {
            text.Bytes.AsSpan(0, Math.Min(text.Bytes.Length, table.Length)).CopyTo(table);
        }
        else if (lookup.AsStream is { } stream)
        {
            using var decoded = file.Decode(stream);
            decoded.Span[..Math.Min(decoded.Length, table.Length)].CopyTo(table);
        }
        else
        {
            throw new InvalidDataException($"it is {lookup}, not a string or a stream");
        }

        Volatile.Write(ref _table, table);
        return table;
    }

    /// <summary>Whether this is an indexed space whose table the file does not hold: its samples are places in it and tell no colour, so even encoded data cannot be read by its own.</summary>
    public bool TableMissing { get; private init; }

    /// <summary>An indexed space's highest index (0-255).</summary>
    public int Highest { get; init; }

    /// <summary>An indexed space's table: a string or a stream of (highest + 1) x the base's components bytes.</summary>
    public PdfValue Lookup { get; init; }

    /// <summary>Lab's white point (X, Y, Z).</summary>
    public double[] White { get; init; } = [0.9505, 1, 1.089];

    /// <summary>Lab's ranges of a* and b* (amin, amax, bmin, bmax).</summary>
    public double[] Range { get; init; } = [-100, 100, -100, 100];

    /// <summary>Why it cannot be decoded, or null.</summary>
    public string? Problem { get; init; }

    /// <summary>The channels its pixels have: 1 for grey (and an index into grey), else 3.</summary>
    public int Channels => Kind switch
    {
        PdfImageColour.Grey => 1,
        PdfImageColour.Indexed or PdfImageColour.Tint => Base?.Channels ?? 3,
        _ => 3,
    };

    /// <summary>The default /Decode of one component at <paramref name="bits"/> bits (8.9.5.2, table 89).</summary>
    public (double Low, double High) DefaultDecode(int component, int bits) => Kind switch
    {
        PdfImageColour.Indexed => (0, (1 << bits) - 1),
        PdfImageColour.Lab when component == 0 => (0, 100),
        PdfImageColour.Lab => (Range[2 * (component - 1)], Range[2 * (component - 1) + 1]),
        _ => (0, 1),
    };

    /// <summary>
    /// The colour space <paramref name="value"/> names: a device space (or an inline image's abbreviation), an array
    /// (ICCBased, CalGray, CalRGB, Lab, Indexed, and the spaces read later), or a name from the resources' /ColorSpace.
    /// </summary>
    public static PdfColourSpace Read(PdfFile file, PdfValue value, PdfDictionary? resources, int depth = 0)
    {
        if (depth > 4)
        {
            return Damaged("colour spaces that name each other");
        }

        var resolved = file.Resolve(value);
        if (resolved.AsName is { } name)
        {
            return Named(file, name, resources, depth);
        }

        if (resolved.AsArray is not { Count: > 0 } array || file.Resolve(array[0]).AsName is not { } family)
        {
            return Damaged(resolved.IsNull ? "no /ColorSpace" : $"the colour space {resolved}");
        }

        if (family.Is("ICCBased"u8))
        {
            return Profiled(file, array.Count > 1 ? array[1] : PdfValue.Null, resources, depth);
        }

        if (family.Is("CalGray"u8))
        {
            return new PdfColourSpace { Kind = PdfImageColour.Grey, Components = 1, Name = "CalGray" };
        }

        if (family.Is("CalRGB"u8))
        {
            return new PdfColourSpace { Kind = PdfImageColour.Rgb, Components = 3, Name = "CalRGB" };
        }

        if (family.Is("Lab"u8))
        {
            var parameters = array.Count > 1 ? file.Dictionary(array[1]) : null;
            double[] white = Numbers(file, parameters?["WhitePoint"u8] ?? PdfValue.Null, 3) ?? [0.9505, 1, 1.089];
            double[] range = Numbers(file, parameters?["Range"u8] ?? PdfValue.Null, 4) ?? [-100, 100, -100, 100];
            return white[0] > 0 && white[1] > 0 && white[2] > 0
                ? new PdfColourSpace { Kind = PdfImageColour.Lab, Components = 3, Name = "Lab", White = white, Range = range }
                : Damaged("a Lab space whose white point is not positive");
        }

        if (family.Is("Indexed"u8) || family.Is("I"u8))
        {
            if (array.Count < 4)
            {
                return Damaged("an Indexed space without its base, highest index and table");
            }

            var baseSpace = Read(file, array[1], resources, depth + 1);
            if (baseSpace.Kind is not (PdfImageColour.Grey or PdfImageColour.Rgb or PdfImageColour.Cmyk or PdfImageColour.Lab or PdfImageColour.Tint))
            {
                return baseSpace.Kind == PdfImageColour.Unsupported
                    ? new PdfColourSpace { Kind = PdfImageColour.Unsupported, Components = 1, Name = $"Indexed over {baseSpace.Name}", Problem = baseSpace.Problem }
                    : Damaged($"an Indexed space over {baseSpace.Name}");
            }

            long highest = file.Resolve(array[2]).TryInteger(out long h) ? h : -1;
            if (highest < 0)
            {
                return Damaged("an Indexed space whose highest index is not a number");
            }

            var table = file.Resolve(array[3]);
            return table.AsString is not null || table.AsStream is not null
                ? new PdfColourSpace { Kind = PdfImageColour.Indexed, Components = 1, Name = "Indexed", Base = baseSpace, Highest = (int)Math.Min(highest, 255), Lookup = array[3] }
                : new PdfColourSpace
                {
                    Kind = PdfImageColour.Unknown, Components = 1, Name = "Indexed", TableMissing = true,
                    Problem = table.IsNull && array[3].IsReference
                        ? string.Create(CultureInfo.InvariantCulture, $"its Indexed colour space's table, object {array[3].AsReference.Number}, is not in the file")
                        : $"its Indexed colour space's table is {table}, not a string or a stream",
                };
        }

        if (array.Count == 1)
        {
            return Named(file, family, resources, depth);
        }

        if (family.Is("Separation"u8) || family.Is("DeviceN"u8))
        {
            return Tint(file, array, resources, depth, family.ToString(), family.Is("DeviceN"u8));
        }

        return family.Is("Pattern"u8) ? Later(family.ToString()) : Damaged($"the colour space /{family}");
    }

    // [/ICCBased profile]: the profile's colours where it can be read and has the /N components the space says; else the
    // space its /Alternate names, when that has as many, or the device's of as many, with a note of why.
    private static PdfColourSpace Profiled(PdfFile file, PdfValue value, PdfDictionary? resources, int depth)
    {
        var dictionary = file.Dictionary(value);
        long n = dictionary is not null && file.Resolve(dictionary["N"u8]).TryInteger(out long given) ? given : 0;
        var read = dictionary is null ? null : file.Profile(value);
        string? problem = read?.Problem;
        if (read?.Applied is { } applied)
        {
            if (n == 0 || n == applied.Components)
            {
                return Of(applied);
            }

            problem = string.Create(CultureInfo.InvariantCulture, $"it is of {applied.Components} components, the space of {n}");
        }

        PdfColourSpace? instead = null;
        if (dictionary is not null && dictionary.Contains("Alternate"u8))
        {
            var alternate = Read(file, dictionary["Alternate"u8], resources, depth + 1);
            instead = alternate.Kind is PdfImageColour.Grey or PdfImageColour.Rgb or PdfImageColour.Cmyk or PdfImageColour.Lab && (n == 0 || n == alternate.Components) ? alternate : null;
        }

        instead ??= n switch { 1 => Grey, 3 => Rgb, 4 => Cmyk, _ => null };
        return instead is null ? Damaged(n == 0 ? "an ICCBased space without /N" : $"an ICC profile of {n} components")
            : new PdfColourSpace
            {
                Kind = instead.Kind, Components = instead.Components, Name = "ICCBased", White = instead.White, Range = instead.Range, Profile = instead.Profile,
                Note = problem is null ? instead.Note : $"its ICC profile cannot be used ({problem}): its colours are read as {instead.Name}",
            };
    }

    /// <summary>The space of <paramref name="profile"/>'s colours.</summary>
    /// <exception cref="InvalidDataException">They are not of one, three or four components (a reader's mistake).</exception>
    public static PdfColourSpace Of(IColourProfile profile) => new()
    {
        Kind = profile.Components switch
        {
            1 => PdfImageColour.Grey,
            3 => PdfImageColour.Rgb,
            4 => PdfImageColour.Cmyk,
            _ => throw new InvalidDataException($"a colour profile of {profile.Components} components"),
        },
        Components = profile.Components, Name = "ICCBased", Profile = profile.IsLight ? null : profile,
    };

    // [/Separation name alternate tintTransform] or [/DeviceN names alternate tintTransform attributes]: one component a
    // colourant, through the transform into the alternate space (a device, ICC-based, calibrated, Lab or indexed one).
    private static PdfColourSpace Tint(PdfFile file, PdfArray array, PdfDictionary? resources, int depth, string family, bool deviceN)
    {
        if (array.Count < 4)
        {
            return Damaged($"a {family} space without its alternate space and tint transform");
        }

        int components = deviceN ? file.Resolve(array[1]).AsArray?.Count ?? 0 : 1;
        if (components is < 1 or > 32)
        {
            return Damaged($"a DeviceN space of {components} colourants");
        }

        var alternate = Read(file, array[2], resources, depth + 1);
        if (alternate.Kind is not (PdfImageColour.Grey or PdfImageColour.Rgb or PdfImageColour.Cmyk or PdfImageColour.Lab or PdfImageColour.Indexed))
        {
            return Damaged($"a {family} space over {alternate.Name}");
        }

        PdfFunction function;
        try
        {
            function = PdfFunction.Read(file, array[3]);
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            return Damaged($"a {family} space's tint transform: {e.Message}");
        }

        return new PdfColourSpace { Kind = PdfImageColour.Tint, Components = components, Name = family, Base = alternate, Function = function };
    }

    private static PdfColourSpace Named(PdfFile file, PdfName name, PdfDictionary? resources, int depth)
    {
        if (name.Is("DeviceGray"u8) || name.Is("G"u8) || name.Is("CalGray"u8))
        {
            return Grey;
        }

        if (name.Is("DeviceRGB"u8) || name.Is("RGB"u8) || name.Is("CalRGB"u8))
        {
            return Rgb;
        }

        if (name.Is("DeviceCMYK"u8) || name.Is("CMYK"u8))
        {
            return Cmyk;
        }

        if (name.Is("Pattern"u8))
        {
            return Later(name.ToString());
        }

        if (name.Is("Separation"u8) || name.Is("DeviceN"u8))
        {
            return Damaged($"the colour space /{name} without its colourants, alternate space and tint transform");
        }

        // A name the resources give (an inline image's colour space, or a writer's habit).
        if (resources is not null && file.Dictionary(resources["ColorSpace"u8]) is { } spaces && spaces.TryGet(name.Bytes, out var named) && !named.IsNull)
        {
            return Read(file, named, resources, depth + 1);
        }

        return Damaged($"the colour space /{name}, which is neither a device space nor in the page's resources");
    }

    private static PdfColourSpace Later(string name) => new()
    {
        Kind = PdfImageColour.Unsupported, Components = 1, Name = name,
        Problem = $"a raw image in the colour space {name}, which images are not painted in (a pattern paints a path)",
    };

    private static PdfColourSpace Damaged(string what) => new() { Kind = PdfImageColour.Unknown, Components = 1, Name = "unknown", Problem = what };

    // An array of exactly `count` numbers, or null.
    private static double[]? Numbers(PdfFile file, PdfValue value, int count)
    {
        if (file.Resolve(value).AsArray is not { } array || array.Count != count)
        {
            return null;
        }

        var numbers = new double[count];
        for (int i = 0; i < count; i++)
        {
            if (!file.Resolve(array[i]).TryNumber(out numbers[i]) || !double.IsFinite(numbers[i]))
            {
                return null;
            }
        }

        return numbers;
    }
}

/// <summary>
/// An image's dictionary read (ISO 32000-2, 8.9.5; an inline image's with its keys spelled out): its size, bits a
/// component, colour space, /Decode, encoding (the first image filter in its chain, else raw) and masks. Nothing is
/// decoded.
/// </summary>
internal sealed record PdfImageInfo
{
    public int Width { get; init; }

    public int Height { get; init; }

    public int Bits { get; init; }

    /// <summary>The encoding as <see cref="DocumentImage.Encoding"/> names it.</summary>
    public string Encoding { get; init; } = DocumentImage.Raw;

    public PdfColourSpace Space { get; init; } = PdfColourSpace.Grey;

    /// <summary>Whether the dictionary gives a colour space (a JPEG 2000 image may leave it to its data).</summary>
    public bool SpaceWritten { get; init; }

    public bool Stencil { get; init; }

    /// <summary>Whether it is another image's soft mask: its samples say how much shows, not a colour, so no profile is applied to them.</summary>
    public bool IsMask { get; init; }

    /// <summary>What its samples go through to be light, or null (see <see cref="PdfColourSpace.Profile"/>).</summary>
    public IColourProfile? Profile => IsMask || Stencil ? null : Space.Profile;

    /// <summary>/Interpolate: drawn smoothly however much it is magnified.</summary>
    public bool Interpolate { get; init; }

    /// <summary>Two numbers a component: what sample 0 and the largest sample stand for.</summary>
    public double[] Decode { get; init; } = [];

    /// <summary>/Decode as written, not a number where it gives none; empty when it is absent.</summary>
    public double[] Written { get; init; } = [];

    /// <summary>/SMaskInData: 1 when the encoded data holds the image's opacity, 2 when its colours are multiplied by it already, else 0.</summary>
    public int OpacityInData { get; init; }

    /// <summary>/SMask (a stream) and /Mask (a stream or a colour key array), as written.</summary>
    public PdfValue SoftMask { get; init; }

    public PdfValue Mask { get; init; }

    /// <summary>Why a raw image cannot be decoded (null when it can), and whether that is a feature not read yet rather than damage.</summary>
    public string? Problem { get; init; }

    public bool NotSupported { get; init; }

    /// <summary>The components each pixel's samples hold.</summary>
    public int Components => Stencil ? 1 : Space.Components;

    /// <summary>The channels of the decoded pixels (1 grey, 3 RGB).</summary>
    public int Channels => Stencil ? 1 : Space.Channels;

    /// <summary>Whether the pixels are kept at 16 bits (grey and RGB of 16 bits: float values, not 8-bit planes).</summary>
    public bool Sixteen => Bits == 16 && !Stencil && Space.Kind is (PdfImageColour.Grey or PdfImageColour.Rgb);

    /// <summary>Whether every component's samples run from 0 to 1.</summary>
    public bool PlainDecode
    {
        get
        {
            for (int i = 0; i < Decode.Length; i += 2)
            {
                if (Decode[i] != 0 || Decode[i + 1] != 1)
                {
                    return false;
                }
            }

            return true;
        }
    }

    /// <summary>
    /// Reads an image's dictionary (an inline image's after <see cref="Spelled"/>); null, with <paramref name="skipped"/>
    /// saying why, when its size cannot be read. <paramref name="stencil"/> reads it as an image mask whatever it says (an
    /// explicit /Mask).
    /// </summary>
    public static PdfImageInfo? Read(PdfFile file, PdfDictionary dictionary, PdfDictionary? resources, bool stencil, out string? skipped)
    {
        skipped = null;
        if (!Whole(file, dictionary["Width"u8], out long width) || !Whole(file, dictionary["Height"u8], out long height) || width <= 0 || height <= 0
            || width > int.MaxValue || height > int.MaxValue)
        {
            skipped = $"its size is not two whole numbers above 0 (/Width {dictionary["Width"u8]}, /Height {dictionary["Height"u8]})";
            return null;
        }

        string encoding = DocumentImage.Raw;
        string? problem = null;
        try
        {
            foreach (var filter in file.Filters(dictionary))
            {
                if (PdfFilters.ImageEncoding(filter.Name) is { } image)
                {
                    encoding = image;
                    break;
                }
            }
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            problem = $"its filters: {e.Message}";
        }

        stencil |= file.Resolve(dictionary["ImageMask"u8]).AsBoolean;
        var space = stencil ? PdfColourSpace.Grey : PdfColourSpace.Read(file, dictionary["ColorSpace"u8], resources);
        int bits = stencil ? 1 : Whole(file, dictionary["BitsPerComponent"u8], out long b) && b is 1 or 2 or 4 or 8 or 16 ? (int)b : 0;
        bool notSupported = false;
        if (problem is null && (encoding == DocumentImage.Raw || space.TableMissing))
        {
            if (space.Problem is { } spaceProblem)
            {
                (problem, notSupported) = (spaceProblem, space.Kind == PdfImageColour.Unsupported);
            }
            else if (bits == 0)
            {
                problem = $"/BitsPerComponent {dictionary["BitsPerComponent"u8]}, not 1, 2, 4, 8 or 16";
            }
        }

        var given = file.Resolve(dictionary["Decode"u8]).AsArray;
        double[] written = given is { Count: <= 64 } ? new double[given.Count] : [];
        for (int i = 0; i < written.Length; i++)
        {
            written[i] = file.Resolve(given![i]).TryNumber(out double number) && double.IsFinite(number) ? number : double.NaN;
        }

        // Of JPEG 2000 images only (table 87): the other encodings hold no opacity.
        int opacity = Whole(file, dictionary["SMaskInData"u8], out long inData) && inData is 1 or 2 && encoding == DocumentImage.Jpeg2000 && !stencil ? (int)inData : 0;
        return new PdfImageInfo
        {
            Width = (int)width, Height = (int)height, Bits = bits, Encoding = encoding, Space = space, SpaceWritten = dictionary.Contains("ColorSpace"u8), Stencil = stencil,
            Interpolate = file.Resolve(dictionary["Interpolate"u8]).AsBoolean,
            Written = written, Decode = Ranges(space, stencil, Math.Max(bits, 1), written), OpacityInData = opacity,
            SoftMask = dictionary["SMask"u8], Mask = dictionary["Mask"u8], Problem = problem, NotSupported = notSupported,
        };
    }

    // /Decode as written when it gives two numbers a component, else the default.
    private static double[] Ranges(PdfColourSpace space, bool stencil, int bits, double[] written)
    {
        int components = stencil ? 1 : space.Components;
        var decode = new double[2 * components];
        for (int c = 0; c < components; c++)
        {
            var (low, high) = stencil ? (0.0, 1.0) : space.DefaultDecode(c, bits);
            if (written.Length == decode.Length && double.IsFinite(written[2 * c]) && double.IsFinite(written[2 * c + 1]))
            {
                (low, high) = (written[2 * c], written[2 * c + 1]);
            }

            (decode[2 * c], decode[2 * c + 1]) = (low, high);
        }

        return decode;
    }

    /// <summary>
    /// This image of the samples a codec read from its data: their bits, and the dictionary's colour space where it takes
    /// as many components, else the one they are by themselves (one grey, three RGB, four inks), which
    /// <paramref name="damage"/> is told when the dictionary names another; where the dictionary names none, the one of the
    /// profile the data holds.
    /// </summary>
    /// <exception cref="InvalidDataException">An image mask of several components.</exception>
    public PdfImageInfo Of(PdfFile file, ImageSamples samples, ref string? damage)
    {
        int planes = samples.Planes.Count;
        if (Stencil)
        {
            return planes == 1
                ? this with { Bits = samples.Bits, Decode = Ranges(Space, stencil: true, samples.Bits, Written) }
                : throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture, $"an image mask of {planes} components"));
        }

        var space = Space;
        if (space.Problem is not null || space.Components != planes)
        {
            space = planes < 3 ? PdfColourSpace.Grey : planes == 3 ? PdfColourSpace.Rgb : PdfColourSpace.Cmyk;
            if (Space.Problem is null)
            {
                string told = string.Create(CultureInfo.InvariantCulture, $"its data holds {planes} components, its colour space {Space.Name} takes {Space.Components}: read as {space.Name}");
                damage = damage is null ? told : $"{damage}; {told}";
            }
            else if (!SpaceWritten && !samples.Profile.IsEmpty)
            {
                var (profile, problem) = file.Profile(samples.Profile);
                if (profile is not null && profile.Components == planes)
                {
                    space = PdfColourSpace.Of(profile);
                }
                else if (profile is not null || problem is not null)
                {
                    string told = $"the ICC profile its data holds cannot be used ({problem ?? string.Create(CultureInfo.InvariantCulture, $"it is of {profile!.Components} components, the data of {planes}")}): read as {space.Name}";
                    damage = damage is null ? told : $"{damage}; {told}";
                }
            }
        }

        return this with { Bits = samples.Bits, Space = space, Decode = Ranges(space, stencil: false, samples.Bits, Written) };
    }

    private static bool Whole(PdfFile file, PdfValue value, out long number) => file.Resolve(value).TryInteger(out number);

    /// <summary>An inline image's entries (8.9.7) with their keys spelled out, so they read as an image XObject's.</summary>
    public static PdfDictionary Spelled(PdfDictionary inline)
    {
        var keys = new PdfName[inline.Count];
        var values = new PdfValue[inline.Count];
        for (int i = 0; i < keys.Length; i++)
        {
            var key = inline.KeyAt(i);
            keys[i] = key.Bytes switch
            {
                [(byte)'W'] => PdfName.From("Width"u8),
                [(byte)'H'] => PdfName.From("Height"u8),
                [(byte)'B', (byte)'P', (byte)'C'] => PdfName.From("BitsPerComponent"u8),
                [(byte)'C', (byte)'S'] => PdfName.From("ColorSpace"u8),
                [(byte)'D'] => PdfName.From("Decode"u8),
                [(byte)'D', (byte)'P'] => PdfName.From("DecodeParms"u8),
                [(byte)'F'] => PdfName.From("Filter"u8),
                [(byte)'I', (byte)'M'] => PdfName.From("ImageMask"u8),
                [(byte)'I'] => PdfName.From("Interpolate"u8),
                [(byte)'L'] => PdfName.From("Length"u8),
                _ => key,
            };
            values[i] = inline.ValueAt(i);
        }

        return new PdfDictionary(keys, values);
    }
}

/// <summary>
/// One image of a page (an XObject, or an inline image's entries and data): its bytes as stored, its pixels and its mask,
/// each read when asked, bounded by <see cref="DocumentOptions.MaxStreamBytes"/>. Its samples come raw (1 to 16 bits, rows
/// padded to whole bytes) or from the image codec registered by its encoding's name (JPEG, JPEG 2000, CCITT fax, JBIG2,
/// through <see cref="IImageCodec.DecodeSamples"/>), and mean the same either way: what the dictionary's /ColorSpace and
/// /Decode say (<see cref="PdfPixelConverter"/>). Grey and RGB (and the calibrated spaces by their component count) become
/// 8-bit planes, or values at 16 bits; CMYK turns to RGB by the ink conversion in use (<see cref="DocumentInks.Current"/>);
/// an ICC-based space's colours go through its profile, as those of a JPEG 2000 file that brings its own and has no
/// /ColorSpace; indexed colours go through their table, Separation and DeviceN through their tint
/// transform; Lab through XYZ (its white point scaled to D65) into sRGB; an image mask is grey (0 where it paints, 255
/// where it does not). Colours a soft mask says were blended with its /Matte are taken back first. A codec that reads whole
/// files only (it gives no samples) gives its own pixels, used as samples when they are as many as the space's components.
/// What was damaged and read around is told in <see cref="ImageData.Damage"/>. Safe from several threads.
/// </summary>
internal sealed class PdfImage
{
    private const int RowsGrain = 1 << 16;   // pixels a chunk of rows spread over the cores holds at least

    private static readonly float[] Levels = [.. Enumerable.Range(0, 256).Select(k => k * (1f / 255f))];   // as the image codecs give 8-bit values

    private readonly PdfFile _file;
    private readonly PdfStream? _stream;
    private readonly byte[]? _inline;
    private readonly PdfFilter[] _inlineFilters = [];
    private readonly string _where;

    // The mask that decoding the pixels read on its way (a soft mask with a /Matte, a JPEG 2000 file's opacity), given to
    // the next caller of Mask, once (its values are that caller's to change); weak, so that a page kept keeps no pixels.
    private WeakReference<ImageData>? _maskRead;

    private PdfImage(PdfFile file, PdfImageInfo info, PdfStream? stream, byte[]? inline, PdfFilter[] inlineFilters, string where)
    {
        (_file, Info, _stream, _inline, _inlineFilters, _where) = (file, info, stream, inline, inlineFilters, where);
    }

    public PdfImageInfo Info { get; }

    /// <summary>The image XObject <paramref name="stream"/>, or null (with <paramref name="skipped"/>) when its size cannot be read.</summary>
    public static PdfImage? FromStream(PdfFile file, PdfStream stream, PdfDictionary? resources, string where, bool stencil, out string? skipped)
    {
        var info = PdfImageInfo.Read(file, stream.Dictionary, resources, stencil, out skipped);
        return info is null ? null : new PdfImage(file, info, stream, null, [], where);
    }

    /// <summary>An inline image: its entries (keys spelled out) and its data as the content holds it (a copy, now the image's).</summary>
    public static PdfImage? FromInline(PdfFile file, PdfDictionary entries, byte[] data, PdfDictionary? resources, string where, out string? skipped)
    {
        var info = PdfImageInfo.Read(file, entries, resources, stencil: false, out skipped);
        if (info is null)
        {
            return null;
        }

        PdfFilter[] filters = [];
        try
        {
            filters = file.Filters(entries);
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            // Read already counted it among the image's problems.
        }

        return new PdfImage(file, info, null, data, filters, where);
    }

    /// <summary>
    /// The image placed by <paramref name="ctm"/> (its unit square in the file's user space, mapped onto the page as
    /// shown): its matrix from its top-left corner, the box around it, its place in the content.
    /// </summary>
    public DocumentImage Place(PdfMatrix ctm, int order, PdfPartStyle style)
    {
        // The image's rows run down from its top: (u, v) from its top-left corner is (u, 1 - v) of its unit square.
        var m = new PdfMatrix(1, 0, 0, -1, 0, 1).Then(ctm);
        double minX = Math.Min(Math.Min(m.E, m.A + m.E), Math.Min(m.C + m.E, m.A + m.C + m.E));
        double maxX = Math.Max(Math.Max(m.E, m.A + m.E), Math.Max(m.C + m.E, m.A + m.C + m.E));
        double minY = Math.Min(Math.Min(m.F, m.B + m.F), Math.Min(m.D + m.F, m.B + m.D + m.F));
        double maxY = Math.Max(Math.Max(m.F, m.B + m.F), Math.Max(m.D + m.F, m.B + m.D + m.F));
        bool finite = double.IsFinite(minX) && double.IsFinite(maxX) && double.IsFinite(minY) && double.IsFinite(maxY) && maxX - minX < float.MaxValue && maxY - minY < float.MaxValue;
        return new DocumentImage(Info.Encoding, Info.Width, Info.Height, Bytes, Decode, Mask)
        {
            Box = finite ? new DocumentBox((float)minX, (float)minY, (float)(maxX - minX), (float)(maxY - minY)) : DocumentBox.Empty,
            Matrix = finite ? new DocumentMatrix((float)m.A, (float)m.B, (float)m.C, (float)m.D, (float)m.E, (float)m.F) : null,
            Order = order,
            Clip = style.Clip, Alpha = style.Alpha, Stencil = Info.Stencil ? style.Colour : null, Interpolate = Info.Interpolate, Blend = style.Blend, Group = style.Group, SoftMask = style.SoftMask,
        };
    }

    /// <summary>The bytes as stored, through every filter before the image encoding: a raw image's samples, a JPEG's file.</summary>
    public ReadOnlyMemory<byte> Bytes() => Guard(() =>
    {
        using var data = Data();
        return (ReadOnlyMemory<byte>)data.Span.ToArray();
    });

    /// <summary>The pixels (see the class).</summary>
    public ImageData Decode() => Guard(() => Pixels(PdfPixelMode.Pixels, null)!);

    /// <summary>
    /// The mask as grey, how much of the image shows at each of its pixels (255 fully, 0 not at all), at its own size: an
    /// image mask 255 where it paints; the opacity its own data holds, when /SMaskInData says so; a soft mask's levels; an
    /// explicit mask 255 where it paints; a colour key 0 where every component falls in its range. Null when the image has none.
    /// </summary>
    /// <exception cref="InvalidDataException">The mask is damaged, or lost from a damaged file (the message names both objects).</exception>
    public ImageData? Mask() => Guard<ImageData?>(() =>
    {
        if (Info.Stencil)
        {
            return Pixels(PdfPixelMode.Coverage, null);
        }

        if (Info.OpacityInData != 0)
        {
            if (TakeMask() is { } read)
            {
                return read;
            }

            Pixels(PdfPixelMode.Pixels, null);   // reads the opacity on its way
            if (TakeMask() is { } opacity)
            {
                return opacity;
            }
        }

        if (MaskOf(Info.SoftMask, "SMask").AsStream is { } soft)
        {
            return TakeMask() ?? SoftMask(soft);
        }

        var mask = MaskOf(Info.Mask, "Mask");
        if (mask.AsStream is { } explicitMask)
        {
            string where = $"{_where}'s mask (object {explicitMask.Number})";
            var image = FromStream(_file, explicitMask, null, where, stencil: true, out string? skipped) ?? throw new InvalidDataException($"{where}: {skipped}");
            return image.Guard(() => image.Pixels(PdfPixelMode.Coverage, null));
        }

        if (mask.AsArray is { Count: > 0 } key && key.Count % 2 == 0)
        {
            var ranges = new int[key.Count];
            for (int i = 0; i < ranges.Length; i++)
            {
                ranges[i] = _file.Resolve(key[i]).TryInteger(out long v) ? (int)Math.Clamp(v, -1, 65536) : -1;
            }

            return Pixels(PdfPixelMode.ColourKey, ranges);
        }

        return null;
    });

    // ---- masks -----------------------------------------------------------------------------------------------------

    // What /SMask or /Mask names. A reference to an object the file does not hold is null, which is no mask (7.3.10); but
    // where the file was damaged and rebuilt, the mask was lost with the part that is missing: the image without it would
    // cover what it only tints, so it is refused.
    private PdfValue MaskOf(PdfValue written, string key)
    {
        var mask = _file.Resolve(written);
        if (mask.IsNull && written.IsReference && _file.Repaired)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture,
                $"{_where}: its /{key} names object {written.AsReference.Number}, which is missing from the damaged file: how much of the image shows is not known"));
        }

        return mask;
    }

    // A soft mask's levels, one component.
    private ImageData SoftMask(PdfStream soft)
    {
        string where = $"{_where}'s soft mask (object {soft.Number})";
        var image = FromStream(_file, soft, null, where, stencil: false, out string? skipped) ?? throw new InvalidDataException($"{where}: {skipped}");
        var grey = new PdfImage(_file, image.Info with { IsMask = true }, soft, null, [], where).Decode();
        return grey.Channels == 1 ? grey : new ImageData(grey.Resize(1, grey.Height, grey.Width), 1, grey.Height, grey.Width) { Damage = grey.Damage };
    }

    private void KeepMask(ImageData mask) => Volatile.Write(ref _maskRead, new WeakReference<ImageData>(mask));

    private ImageData? TakeMask() => Interlocked.Exchange(ref _maskRead, null) is { } kept && kept.TryGetTarget(out var mask) ? mask : null;

    // The colour the image's own colours are blended with already (its soft mask's /Matte, 11.6.5.2) and the mask that says
    // by how much; null when there is none, or it is not the space's components.
    private PdfMatte? Matte(PdfImageInfo info, ref string? damage)
    {
        if (!Blended(info, out var soft, out var written))
        {
            return null;
        }

        var colour = new double[written.Count];
        for (int i = 0; i < colour.Length; i++)
        {
            if (!_file.Resolve(written[i]).TryNumber(out colour[i]) || !double.IsFinite(colour[i]))
            {
                colour = [];
                break;
            }
        }

        if (colour.Length != info.Components)
        {
            Tell(ref damage, $"its soft mask's /Matte of {written.Count} values is not a colour of {info.Components} components: its colours are left as they are");
            return null;
        }

        ImageData mask;
        try
        {
            mask = SoftMask(soft);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException && !PdfLimit.Is(e))
        {
            Tell(ref damage, $"its soft mask cannot be read ({e.Message}): its colours are left blended with its /Matte");
            return null;
        }

        return new PdfMatte(colour, mask);
    }

    private bool Blended(PdfImageInfo info, [NotNullWhen(true)] out PdfStream? soft, [NotNullWhen(true)] out PdfArray? matte)
    {
        (soft, matte) = (null, null);
        if (info.Stencil || info.OpacityInData != 0 || info.SoftMask.IsNull)
        {
            return false;
        }

        soft = _file.Resolve(info.SoftMask).AsStream;
        matte = soft is null ? null : _file.Resolve(soft.Dictionary["Matte"u8]).AsArray;
        return soft is not null && matte is not null;
    }

    private static void Tell(ref string? damage, string? more) => damage = damage is null ? more : more is null ? damage : $"{damage}; {more}";

    // ---- reading ---------------------------------------------------------------------------------------------------

    // The stored data through every filter before the image encoding (decrypted first), bounded by MaxStreamBytes.
    private PdfDecoded Data()
    {
        if (_stream is { } stream)
        {
            try
            {
                return _file.Decode(stream);
            }
            catch (InvalidDataException e) when (!PdfLimit.Is(e))
            {
                string said = e.Message, file = $"{_file.Name}: ";              // which names the file as well
                throw new InvalidDataException($"{_where}: its data: {(said.StartsWith(file, StringComparison.Ordinal) ? said[file.Length..] : said)}", e);
            }
        }

        return PdfFilters.Decode(_inline, null, _inlineFilters, _file.MaxStreamBytes,
            string.Create(CultureInfo.InvariantCulture,
                $"{_where}: its data decodes to more than the limit {nameof(DocumentOptions.MaxStreamBytes)} allows (DocumentOptions.MaxStreamBytes, or {DocumentOptions.MaxStreamBytesVariable})."));
    }

    // The pixels' bytes within MaxStreamBytes, checked before anything is decoded.
    private void CheckPixels(long width, long height, long channels, long bytesEach)
    {
        long bytes = width * height * channels * bytesEach;
        if (bytes > _file.MaxStreamBytes || bytes > Array.MaxLength || width * channels > Array.MaxLength)
        {
            throw PdfLimit.Error(string.Create(CultureInfo.InvariantCulture,
                $"{_where}: {width:N0} x {height:N0} pixels decode to {bytes:N0} bytes, more than the limit {nameof(DocumentOptions.MaxStreamBytes)} allows (DocumentOptions.MaxStreamBytes, or {DocumentOptions.MaxStreamBytesVariable}); raise it to decode this image."));
        }
    }

    private void CheckPixels(PdfImageInfo info, PdfPixelMode mode)
    {
        bool pixels = mode == PdfPixelMode.Pixels;
        CheckPixels(info.Width, info.Height, pixels ? info.Channels : 1, pixels && info.Sixteen ? sizeof(float) : 1);
        CheckPixels(info.Width, 1, info.Components, sizeof(ushort));   // a row's samples, unpacked
    }

    // The pixels, or a mask made of the samples; null for a colour key of another number of components than the samples have.
    private ImageData? Pixels(PdfPixelMode mode, int[]? key) =>
        Info.Problem is { } problem ? throw (Info.NotSupported ? new NotSupportedException($"{_where}: {problem}.") : new InvalidDataException($"{_where}: {problem}."))
        : Info.Encoding == DocumentImage.Raw ? DecodeRaw(mode, key) : DecodeEncoded(mode, key);

    private ImageData? DecodeRaw(PdfPixelMode mode, int[]? key)
    {
        CheckPixels(Info, mode);
        using var data = Data();
        long needed = ((long)Info.Width * Info.Components * Info.Bits + 7) / 8 * Info.Height;
        string? damage = data.Length < needed ? string.Create(CultureInfo.InvariantCulture, $"its data holds {data.Length:N0} of its {needed:N0} bytes: the rest is read as zeros")
            : data.Damaged ? "a filter of its data is damaged: what it decoded is used" : null;
        return Make(Info, data.Memory, null, mode, key, damage);
    }

    // The samples of `info` (raw rows, each pixel's components together, or a codec's planes) as pixels or as a mask.
    private ImageData? Make(PdfImageInfo info, ReadOnlyMemory<byte> together, IReadOnlyList<ReadOnlyMemory<byte>>? apart, PdfPixelMode mode, int[]? key, string? damage)
    {
        if (key is not null && key.Length != 2 * info.Components)
        {
            return null;
        }

        CheckPixels(info, mode);
        bool pixels = mode == PdfPixelMode.Pixels;
        var matte = pixels ? Matte(info, ref damage) : null;
        if (pixels && matte is null && apart is not null && AsTheyAre(info, apart) is { } planes)
        {
            return new ImageData(planes, info.Height, info.Width, Levels) { Damage = damage };
        }

        byte[]? palette = pixels && info.Space.Kind == PdfImageColour.Indexed && !info.Stencil ? Palette(info) : null;
        var converter = new PdfPixelConverter(_file, info, together, apart, mode, key, palette, matte);
        long size = (long)info.Width * info.Height;
        int grain = (int)Math.Max(1, RowsGrain / Math.Max(1, info.Width));
        HostParallel.For(info.Height, size >= 2 * RowsGrain ? grain : info.Height, converter.Rows);
        if (matte is not null)
        {
            KeepMask(matte.Mask);
        }

        return converter.Sixteen
            ? new ImageData(converter.Values!, info.Channels, info.Height, info.Width) { Damage = damage }
            : new ImageData(converter.Planes!, info.Height, info.Width, Levels) { Damage = damage };
    }

    // A codec's planes as the image's own when they are its levels already (8-bit grey or RGB, the default /Decode), else null.
    private static byte[][]? AsTheyAre(PdfImageInfo info, IReadOnlyList<ReadOnlyMemory<byte>> apart)
    {
        if (info.Bits != 8 || info.Stencil || info.Space.Kind is not (PdfImageColour.Grey or PdfImageColour.Rgb) || info.Profile is not null || !info.PlainDecode)
        {
            return null;
        }

        var planes = new byte[info.Components][];
        for (int c = 0; c < planes.Length; c++)
        {
            if (!MemoryMarshal.TryGetArray(apart[c], out var plane) || plane.Offset != 0 || plane.Array!.Length != info.Width * info.Height)
            {
                return null;
            }

            planes[c] = plane.Array;
        }

        return planes;
    }

    // An indexed space's colours, each as the decoded pixels hold it (one byte, or three), (highest + 1) of them.
    private byte[] Palette(PdfImageInfo info)
    {
        var space = info.Space;
        var baseSpace = space.Base!;
        int count = space.Highest + 1, components = baseSpace.Components, channels = space.Channels;
        byte[] table;
        try
        {
            table = space.Table(_file);
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            throw new InvalidDataException($"{_where}: an Indexed space's table: {e.Message}.", e);
        }

        byte[] palette = new byte[count * channels];
        if (baseSpace.Kind is PdfImageColour.Grey or PdfImageColour.Rgb or PdfImageColour.Cmyk)
        {
            byte[] light = new byte[3 * count];
            PdfColours.ToLight(baseSpace, table, light);
            for (int i = 0; i < palette.Length; i++)
            {
                palette[i] = light[channels == 1 ? 3 * i : i];
            }

            return palette;
        }

        Span<double> tint = stackalloc double[32];
        Span<byte> rgb = stackalloc byte[3];
        for (int i = 0; i < count; i++)
        {
            var entry = table.AsSpan(i * components, components);
            var colour = palette.AsSpan(i * channels, channels);
            switch (baseSpace.Kind)
            {
                case PdfImageColour.Lab:
                    PdfPixelConverter.LabToRgb(entry[0] * 100.0 / 255,
                        baseSpace.Range[0] + entry[1] * (baseSpace.Range[1] - baseSpace.Range[0]) / 255,
                        baseSpace.Range[2] + entry[2] * (baseSpace.Range[3] - baseSpace.Range[2]) / 255, baseSpace.White, colour);
                    break;
                case PdfImageColour.Tint:
                {
                    for (int c = 0; c < components; c++)
                    {
                        tint[c] = entry[c] / 255.0;
                    }

                    PdfColours.ToBytes(_file, baseSpace, tint[..components], rgb);
                    if (channels == 1)
                    {
                        colour[0] = rgb[0];
                    }
                    else
                    {
                        rgb.CopyTo(colour);
                    }

                    break;
                }
            }
        }

        return palette;
    }

    // ---- encoded images --------------------------------------------------------------------------------------------

    // The codec registered by the encoding's name.
    private IImageCodec Codec()
    {
        try
        {
            return ImageCodecs.Get(Info.Encoding);
        }
        catch (NotRegisteredException e)
        {
            throw new NotRegisteredException(e.Registry, e.Name, e.Registered,
                $"{_where} is {Info.Encoding}, which no registered image codec reads (registered: {string.Join(", ", e.Registered)}); register one named \"{Info.Encoding}\" with ImageCodecs.Register (DocumentImage.Bytes gives its data as stored).");
        }
    }

    // A JPEG, JPEG 2000, CCITT or JBIG2 image's samples through the codec registered by its encoding's name, bounded by its
    // header's size, which must be the dictionary's; then what the dictionary says they mean, as for raw samples.
    private ImageData? DecodeEncoded(PdfPixelMode mode, int[]? key)
    {
        var codec = Codec();
        using var data = Data();
        CheckHeader(codec, data.Span);
        ImageSamples? samples;
        ImageData? whole = null;
        try
        {
            samples = codec.DecodeSamples(data.Span, Options());
            whole = samples is null ? codec.Decode(data.Span) : null;
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            throw new InvalidDataException($"{_where}: its {Info.Encoding} data: {e.Message}", e);
        }
        catch (NotSupportedException e) when (e is not NotRegisteredException)
        {
            throw new NotSupportedException($"{_where}: its {Info.Encoding} data: {e.Message}", e);
        }

        CheckSize("decodes to", samples?.Width ?? whole!.Width, samples?.Height ?? whole!.Height);
        if (whole is not null)
        {
            // Pixels in colours the codec made: the image's own, unless they are its space's components one for one and
            // something is still to be made of them.
            if (mode == PdfPixelMode.Pixels && (whole.Channels != Info.Components || Info.Space.Problem is not null
                                                || Info.Space.Kind is (PdfImageColour.Grey or PdfImageColour.Rgb) && Info.Profile is null && Info.PlainDecode && !Blended(Info, out _, out _)))
            {
                return whole;
            }

            samples = Eight(whole, Info.Stencil ? 1 : whole.Channels);
        }

        string? damage = samples!.Damage;
        if (data.Damaged)
        {
            Tell(ref damage, "a filter of its data is damaged: what it decoded is used");
        }

        if (mode == PdfPixelMode.Pixels && Info.OpacityInData != 0 && samples.Opacity is { } opacity)
        {
            var grey = new PdfImageInfo { Width = opacity.Width, Height = opacity.Height, Bits = opacity.Bits, Space = PdfColourSpace.Grey, Decode = [0, 1] };
            KeepMask(Make(grey, default, opacity.Planes, PdfPixelMode.Pixels, null, null)!);
        }

        var info = Info.Of(_file, samples, ref damage);
        return Make(info, default, samples.Planes, mode, key, damage);
    }

    // The size the data states against the dictionary's, and within the limits, before the data is decoded.
    private void CheckHeader(IImageCodec codec, ReadOnlySpan<byte> bytes)
    {
        var header = codec.ReadInfo(bytes[..Math.Min(bytes.Length, ImageCodecs.HeaderBytes)]);
        if (header is { Width: 0 } && bytes.Length > ImageCodecs.HeaderBytes)
        {
            header = codec.ReadInfo(bytes);
        }

        if (header is { Width: > 0, Height: > 0 } stated)
        {
            CheckSize("is", stated.Width, stated.Height);
            CheckPixels(stated.Width, stated.Height, Math.Max(1, stated.Channels), 1);
        }
        else
        {
            CheckPixels(Info.Width, Info.Height, Math.Max(1, Info.Channels), 1);
        }
    }

    private void CheckSize(string what, int width, int height)
    {
        if (width != Info.Width || height != Info.Height)
        {
            throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture,
                $"{_where}: its {Info.Encoding} data {what} {width} x {height} pixels, its dictionary says {Info.Width} x {Info.Height}."));
        }
    }

    // What the dictionary says beside the data: its size and colour space, its filter's /DecodeParms, the /JBIG2Globals.
    private ImageCodecOptions Options()
    {
        var parameters = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        ReadOnlyMemory<byte> shared = default;
        foreach (var filter in _stream is { } stream ? _file.Filters(stream.Dictionary) : _inlineFilters)
        {
            if (PdfFilters.ImageEncoding(filter.Name) is null)
            {
                continue;
            }

            for (int i = 0; filter.Parameters is { } given && i < given.Count; i++)
            {
                var value = given.ValueAt(i);
                if (value.TryNumber(out double number))
                {
                    parameters[given.KeyAt(i).ToString()] = number;
                }
                else if (value.Kind == PdfKind.Boolean)
                {
                    parameters[given.KeyAt(i).ToString()] = value.AsBoolean ? 1 : 0;
                }
                else if (value.AsStream is { } globals && given.KeyAt(i).Is("JBIG2Globals"u8))
                {
                    using var decoded = _file.Decode(globals);
                    shared = decoded.Span.ToArray();
                }
            }

            break;
        }

        if (Info.OpacityInData != 0)
        {
            parameters["SMaskInData"] = Info.OpacityInData;
        }

        bool known = Info.Stencil || Info.Space.Problem is null;
        return new ImageCodecOptions
        {
            Width = Info.Width, Height = Info.Height, Components = known ? Info.Components : 0, Shared = shared, Parameters = parameters, MaxBytes = _file.MaxStreamBytes,
            Colour = !known ? null : Info.Stencil ? ImageSamples.Grey : Info.Space.Kind switch
            {
                PdfImageColour.Grey => ImageSamples.Grey,
                PdfImageColour.Rgb => ImageSamples.Rgb,
                PdfImageColour.Cmyk => ImageSamples.Cmyk,
                PdfImageColour.Indexed => ImageSamples.Indexed,
                _ => Info.Space.Name,
            },
        };
    }

    // A whole-file codec's pixels as 8-bit samples of `channels` components (its own, or one).
    private static ImageSamples Eight(ImageData image, int channels)
    {
        int size = image.Width * image.Height;
        if (channels != image.Channels || !image.TryGetPlanes(out var planes, out _))
        {
            float[] values = channels == image.Channels ? image.Pixels : image.Resize(channels, image.Height, image.Width);
            planes = new ReadOnlyMemory<byte>[channels];
            for (int c = 0; c < channels; c++)
            {
                byte[] plane = GC.AllocateUninitializedArray<byte>(size);
                var from = values.AsSpan(c * size, size);
                for (int i = 0; i < size; i++)
                {
                    plane[i] = (byte)Math.Clamp((int)MathF.Round(from[i] * 255f), 0, 255);
                }

                planes[c] = plane;
            }
        }

        return new ImageSamples(image.Width, image.Height, 8, planes) { Colour = channels == 1 ? ImageSamples.Grey : ImageSamples.Rgb, Damage = image.Damage };
    }

    // What a damaged image may throw that is not an InvalidDataException becomes one naming the image; a limit, an
    // encoding no codec reads and a disposed document pass as they are.
    private T Guard<T>(Func<T> read)
    {
        try
        {
            return read();
        }
        catch (InvalidDataException e) when (!e.Message.StartsWith(_file.Name, StringComparison.Ordinal))
        {
            string message = $"{_where}: {e.Message}";
            throw PdfLimit.Is(e) ? PdfLimit.Error(message) : new InvalidDataException(message, e);
        }
        catch (Exception e) when (e is not (InvalidDataException or NotSupportedException or OperationCanceledException or OutOfMemoryException or ObjectDisposedException
                                      or InsufficientExecutionStackException))
        {
            throw new InvalidDataException($"{_where}: damaged ({e.GetType().Name}: {e.Message}).", e);
        }
    }
}

/// <summary>
/// The images of one page as its content draws them (<c>Do</c> of an image XObject, at any depth of forms, and inline
/// images), each placed by the CTM in the content's order; an XObject drawn again is read once. What cannot be read is
/// counted in the page's issues: an image whose size is not given (left out), a colour space read later or damaged, an
/// encoding no registered codec reads.
/// </summary>
internal sealed class PdfPageImages(PdfFile file, int page, PdfIssues issues)
{
    private readonly Dictionary<int, PdfImage?> _byObject = [];

    private delegate PdfImage? ImageReader(out string? skipped);

    public List<DocumentImage> Images { get; } = [];

    /// <summary>The image XObject <paramref name="stream"/>, drawn by the name <paramref name="name"/>.</summary>
    public void Add(PdfStream stream, ReadOnlySpan<byte> name, PdfDictionary? resources, PdfMatrix ctm, int order, PdfPartStyle style)
    {
        if (!_byObject.TryGetValue(stream.Number, out var image))
        {
            string label = string.Create(CultureInfo.InvariantCulture, $"/{PdfText.Utf8OrLatin1(name)} (object {stream.Number})");
            image = Read(label, (out string? skipped) => PdfImage.FromStream(file, stream, resources, Where(label), stencil: false, out skipped));
            _byObject[stream.Number] = image;
        }

        if (image is not null)
        {
            Images.Add(image.Place(ctm, order, style));
        }
    }

    /// <summary>An inline image: the bytes of its entries (between BI and ID) and of its data (between ID and EI).</summary>
    public void AddInline(ReadOnlySpan<byte> entries, ReadOnlySpan<byte> data, PdfDictionary? resources, PdfMatrix ctm, int order, PdfPartStyle style)
    {
        string label = string.Create(CultureInfo.InvariantCulture, $"inline image {order}");
        PdfDictionary dictionary;
        try
        {
            dictionary = PdfImageInfo.Spelled(Entries(entries));
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            issues.Add(DocumentIssue.DamagedStream, $"page {page}: the {label}: its entries: {e.Message}");
            return;
        }

        byte[] copy = data.ToArray();   // the content's buffer is the reader's
        var image = Read(label, (out string? skipped) => PdfImage.FromInline(file, dictionary, copy, resources, Where(label), out skipped));
        if (image is not null)
        {
            Images.Add(image.Place(ctm, order, style));
        }
    }

    private string Where(string label) => string.Create(CultureInfo.InvariantCulture, $"{file.Name}: page {page}: the image {label}");

    // An image read, with what is wrong with it counted (a limit fails the page).
    private PdfImage? Read(string label, ImageReader read)
    {
        PdfImage? image;
        string? skipped;
        try
        {
            image = read(out skipped);
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
            (image, skipped) = (null, e.Message);
        }

        if (image is null)
        {
            issues.Add(DocumentIssue.DamagedStream, $"page {page}: the image {label} is left out: {skipped}");
            return null;
        }

        var info = image.Info;
        if (info.Space.Note is { } note)
        {
            issues.Add(DocumentIssue.ColourProfile, $"page {page}: the image {label}: {note}");
        }

        if (info.Problem is { } problem)
        {
            if (info.NotSupported)
            {
                issues.Add(DocumentIssue.NotSupported, $"page {page}: images in the colour space {info.Space.Name}, which images are not painted in: DocumentImage.Decode refuses them");
            }
            else
            {
                issues.Add(DocumentIssue.DamagedStream, $"page {page}: the image {label} cannot be decoded: {problem}");
            }
        }
        else if (info.Encoding != DocumentImage.Raw)
        {
            if (!info.Stencil && info.SpaceWritten && info.Space.Problem is { } spaceProblem)
            {
                issues.Add(DocumentIssue.DamagedStream, $"page {page}: the image {label}: {spaceProblem}: its colours are read as its {info.Encoding} data's own");
            }

            if (!ImageCodecs.Names.Contains(info.Encoding, StringComparer.OrdinalIgnoreCase))
            {
                issues.Add(DocumentIssue.ImageEncoding,
                    $"page {page}: {info.Encoding} images, which no registered image codec reads (register one named \"{info.Encoding}\" with ImageCodecs.Register; DocumentImage.Bytes gives their data as stored)");
            }
        }

        return image;
    }

    // The entries between BI and ID: names and values, as a dictionary's body.
    private PdfDictionary Entries(ReadOnlySpan<byte> entries)
    {
        var parser = new PdfParser(entries, file.MaxDepth, complete: true);
        var keys = new List<PdfName>(8);
        var values = new List<PdfValue>(8);
        while (true)
        {
            parser.SkipWhitespaceToEnd();
            if (parser.Position >= entries.Length)
            {
                break;
            }

            if (parser.ReadValue().AsName is not { } key)
            {
                throw new InvalidDataException("an entry whose key is not a name");
            }

            keys.Add(key);
            values.Add(parser.ReadValue());
        }

        return new PdfDictionary([.. keys], [.. values]);
    }
}
