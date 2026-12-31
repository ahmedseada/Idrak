// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Data;

/// <summary>
/// "icc" (<see cref="ColourProfiles.Icc"/>): ICC.1 profiles of grey, RGB and CMYK. A profile's way to its connection space
/// (XYZ or L*a*b* under D50) is its table where it has one (A2B0, the perceptual one, else A2B1 or A2B2; types mft1, mft2
/// and mAB), else its curves (a grey's one, an RGB's three with their matrix); from there sRGB's matrix and curve. A
/// profile whose darkest colour is not black has it shown as black and the rest between it and white in proportion (black
/// point compensation), as the usual viewers do. Plain arithmetic in one order: the same light on every processor.
/// </summary>
internal sealed class IccProfileReader : IColourProfileReader
{
    private const int HeaderBytes = 128, TagBytes = 12;

    // The connection space's white, D50.
    private const double WhiteX = 0.9642, WhiteZ = 0.8249;

    // The part of white the reference medium's black is (ICC.1:2010, 6.3.4.3).
    private const double ReferenceBlack = 0.0034731;

    // XYZ under D50 to sRGB's linear red, green and blue: the inverse of the colorants an sRGB profile gives.
    private static readonly double[] ToLinear = Inverse([0.43607, 0.38515, 0.14307, 0.22249, 0.71687, 0.06061, 0.01392, 0.09708, 0.71410]);

    public string Name => ColourProfiles.Icc;

    public string Summary => "ICC profiles of grey, RGB and CMYK, by their curves and matrix or their tables";

    public IColourProfile Read(ReadOnlyMemory<byte> data)
    {
        var bytes = data.Span;
        if (bytes.Length < HeaderBytes + 4 || !bytes.Slice(36, 4).SequenceEqual("acsp"u8))
        {
            throw new InvalidDataException($"not an ICC profile ({bytes.Length:N0} bytes without its signature)");
        }

        var kind = bytes.Slice(12, 4);
        if (kind.SequenceEqual("link"u8) || kind.SequenceEqual("abst"u8) || kind.SequenceEqual("nmcl"u8))
        {
            throw new NotSupportedException($"an ICC profile of the class '{Text(kind)}', which is not a device's");
        }

        int components = bytes.Slice(16, 4) switch
        {
            [(byte)'G', (byte)'R', (byte)'A', (byte)'Y'] => 1,
            [(byte)'R', (byte)'G', (byte)'B', (byte)' '] => 3,
            [(byte)'C', (byte)'M', (byte)'Y', (byte)'K'] => 4,
            var other => throw new NotSupportedException($"an ICC profile of the colour space '{Text(other)}', not grey, RGB or CMYK"),
        };
        bool lab = bytes.Slice(20, 4) switch
        {
            [(byte)'L', (byte)'a', (byte)'b', (byte)' '] => true,
            [(byte)'X', (byte)'Y', (byte)'Z', (byte)' '] => false,
            var other => throw new InvalidDataException($"an ICC profile whose connection space is '{Text(other)}', not XYZ or Lab"),
        };
        if (Tag(bytes, "A2B0"u8) is { IsEmpty: false } perceptual)
        {
            // From version 4 on, a perceptual table's black is the reference medium's, whatever its darkest colour.
            return new IccTables(perceptual, components, lab, bytes[8] >= 4 && Tag(bytes, "rXYZ"u8).IsEmpty ? ReferenceBlack : null);
        }

        if ((Tag(bytes, "A2B1"u8) is { IsEmpty: false } relative ? relative : Tag(bytes, "A2B2"u8)) is { IsEmpty: false } table)
        {
            return new IccTables(table, components, lab, null);
        }

        return components switch
        {
            1 => new IccCurves([IccCurve.Read(Needed(bytes, "kTRC"u8), out _)], null, lab),
            3 when !lab => new IccCurves([IccCurve.Read(Needed(bytes, "rTRC"u8), out _), IccCurve.Read(Needed(bytes, "gTRC"u8), out _), IccCurve.Read(Needed(bytes, "bTRC"u8), out _)],
                [Colorant(Needed(bytes, "rXYZ"u8)), Colorant(Needed(bytes, "gXYZ"u8)), Colorant(Needed(bytes, "bXYZ"u8))], lab),
            _ => throw new InvalidDataException("an ICC profile without its table (A2B0)"),
        };
    }

    /// <summary>XYZ under D50 as sRGB's linear red, green and blue (not cut off).</summary>
    public static (double Red, double Green, double Blue) Linear(double x, double y, double z)
    {
        double[] m = ToLinear;
        return (m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z);
    }

    /// <summary>L*a*b* under D50 as XYZ.</summary>
    public static (double X, double Y, double Z) FromLab(double l, double a, double b)
    {
        double fy = (l + 16) / 116;
        return (WhiteX * Cube(fy + a / 500), Cube(fy), WhiteZ * Cube(fy - b / 200));

        static double Cube(double t) => t > 6.0 / 29 ? t * t * t : 108.0 / 841 * (t - 4.0 / 29);
    }

    /// <summary>What black stands for: the part of white <paramref name="darkest"/> (a Y) that is taken off and the rest spread again; 0 where the darkest colour is no black at all.</summary>
    public static double Black(double darkest) => darkest is > 0 and < 0.184 ? darkest : 0;   // half way from black to white, L* 50

    public static double Fixed(ReadOnlySpan<byte> at) => BinaryPrimitives.ReadInt32BigEndian(at) / 65536.0;

    public static string Text(ReadOnlySpan<byte> signature) => Encoding.Latin1.GetString(signature).TrimEnd(' ', '\0');

    // A tag's bytes, or none; a tag that goes on past the data is what the data holds of it.
    private static ReadOnlySpan<byte> Tag(ReadOnlySpan<byte> data, ReadOnlySpan<byte> signature)
    {
        uint count = BinaryPrimitives.ReadUInt32BigEndian(data[HeaderBytes..]);
        for (int at = HeaderBytes + 4; count > 0 && at + TagBytes <= data.Length; at += TagBytes, count--)
        {
            if (data.Slice(at, 4).SequenceEqual(signature))
            {
                uint offset = BinaryPrimitives.ReadUInt32BigEndian(data[(at + 4)..]), size = BinaryPrimitives.ReadUInt32BigEndian(data[(at + 8)..]);
                return offset < data.Length ? data.Slice((int)offset, (int)Math.Min(size, data.Length - offset))
                    : throw new InvalidDataException($"an ICC profile whose '{Text(signature)}' lies past its end");
            }
        }

        return default;
    }

    private static ReadOnlySpan<byte> Needed(ReadOnlySpan<byte> data, ReadOnlySpan<byte> signature) =>
        Tag(data, signature) is { IsEmpty: false } tag ? tag : throw new InvalidDataException($"an ICC profile without its '{Text(signature)}'");

    private static (double X, double Y, double Z) Colorant(ReadOnlySpan<byte> tag) =>
        tag.Length >= 20 && tag.StartsWith("XYZ "u8) ? (Fixed(tag[8..]), Fixed(tag[12..]), Fixed(tag[16..])) : throw new InvalidDataException("an ICC profile whose colorant is not an XYZ value");

    private static double[] Inverse(ReadOnlySpan<double> m)
    {
        double a = m[4] * m[8] - m[5] * m[7], b = m[5] * m[6] - m[3] * m[8], c = m[3] * m[7] - m[4] * m[6], d = m[0] * a + m[1] * b + m[2] * c;
        return
        [
            a / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
            b / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
            c / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d,
        ];
    }
}

/// <summary>sRGB's curve (IEC 61966-2-1) as tables: linear light, 0 to 1, to its value.</summary>
internal static class SrgbCurve
{
    /// <summary>Linear light's steps: a table holds one entry more.</summary>
    public const int Steps = 65535;

    // For each step of linear light its 8-bit level, half to even: filled between the light each level begins at.
    private static readonly Lazy<byte[]> LevelTable = new(static () =>
    {
        var table = new byte[Steps + 1];
        int from = 0;
        for (int level = 0; level < 255; level++)
        {
            int end = (int)(Linear((level + 0.5) / 255) * Steps) + 1;       // the first step past the middle between two levels
            table.AsSpan(from, end - from).Fill((byte)level);
            from = end;
        }

        table.AsSpan(from).Fill(255);
        return table;
    });

    private static readonly Lazy<float[]> ValueTable = new(static () =>
    {
        var table = new float[Steps + 2];
        for (int i = 0; i < table.Length; i++)
        {
            table[i] = (float)Value(Math.Min(1, i / (double)Steps));
        }

        return table;
    });

    /// <summary>The 8-bit level of each step of linear light.</summary>
    public static byte[] Levels => LevelTable.Value;

    /// <summary>The value of each step of linear light, and one entry more, to read between two.</summary>
    public static float[] Values => ValueTable.Value;

    /// <summary><paramref name="linear"/> light (cut off to 0 to 1) as sRGB's value, read between <see cref="Values"/>' entries.</summary>
    public static float Read(float[] values, double linear)
    {
        double at = Math.Clamp(linear, 0, 1) * Steps;
        int i = (int)at;
        return values[i] + (values[i + 1] - values[i]) * (float)(at - i);
    }

    private static double Value(double linear) => linear <= 0.0031308 ? 12.92 * linear : 1.055 * PortableMath.Pow(linear, 1 / 2.4) - 0.055;

    private static double Linear(double value) => value <= 0.04045 ? value / 12.92 : PortableMath.Pow((value + 0.055) / 1.055, 2.4);
}

/// <summary>A curve of an ICC profile (ICC.1:2010, 10.5 'curv' and 10.15 'para'), 0 to 1 onto 0 to 1.</summary>
internal sealed class IccCurve
{
    private readonly float[]? _table;
    private readonly double _gamma = 1, _a = 1, _b, _c, _from = double.NegativeInfinity, _e, _f;   // (a x + b)^gamma + e from _from on, else c x + f

    public IccCurve(float[] table) => _table = table;

    private IccCurve(double gamma) => _gamma = gamma;

    private IccCurve(int type, ReadOnlySpan<double> p)
    {
        (_gamma, _a, _b) = (p[0], p[1], p[2]);
        (_c, _from, _e, _f) = type switch
        {
            1 => (0, _a == 0 ? double.PositiveInfinity : -_b / _a, 0, 0),
            2 => (0, _a == 0 ? double.PositiveInfinity : -_b / _a, p[3], p[3]),
            3 => (p[3], p[4], 0, 0),
            _ => (p[3], p[4], p[5], p[6]),
        };
    }

    /// <summary>The curve <paramref name="tag"/> begins with, and the <paramref name="length"/> of its bytes.</summary>
    /// <exception cref="InvalidDataException">It is not one, or its data is cut short.</exception>
    public static IccCurve Read(ReadOnlySpan<byte> tag, out int length)
    {
        length = 0;
        if (tag.Length >= 12 && tag.StartsWith("curv"u8))
        {
            uint count = BinaryPrimitives.ReadUInt32BigEndian(tag[8..]);
            if (count > (tag.Length - 12) / 2)
            {
                throw new InvalidDataException($"an ICC profile's curve of {count:N0} values, more than its data holds");
            }

            length = 12 + 2 * (int)count;
            return count switch { 0 => new IccCurve(1), 1 => new IccCurve(BinaryPrimitives.ReadUInt16BigEndian(tag[12..]) / 256.0), _ => new IccCurve(Values(tag.Slice(12, 2 * (int)count), 2)) };
        }

        if (tag.Length >= 12 && tag.StartsWith("para"u8))
        {
            int type = BinaryPrimitives.ReadUInt16BigEndian(tag[8..]), count = type switch { 0 => 1, 1 => 3, 2 => 4, 3 => 5, 4 => 7, _ => 0 };
            length = 12 + 4 * count;
            if (count == 0 || tag.Length < length)
            {
                throw new InvalidDataException($"an ICC profile's parametric curve of type {type}, {(count == 0 ? "which is none" : "cut short")}");
            }

            Span<double> p = stackalloc double[7];
            for (int i = 0; i < count; i++)
            {
                p[i] = IccProfileReader.Fixed(tag[(12 + 4 * i)..]);
            }

            return count == 1 ? new IccCurve(p[0]) : new IccCurve(type, p);
        }

        throw new InvalidDataException($"an ICC profile's curve of type '{IccProfileReader.Text(tag[..Math.Min(4, tag.Length)])}'");
    }

    /// <summary>Numbers of <paramref name="size"/> bytes (1 or 2) as parts of the largest.</summary>
    public static float[] Values(ReadOnlySpan<byte> data, int size)
    {
        var values = new float[data.Length / size];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = size == 1 ? data[i] / 255f : BinaryPrimitives.ReadUInt16BigEndian(data[(2 * i)..]) / 65535f;
        }

        return values;
    }

    /// <summary>The curve at <paramref name="x"/>, cut off to 0 to 1.</summary>
    public double At(double x)
    {
        x = x > 0 ? Math.Min(x, 1) : 0;
        if (_table is { } table)
        {
            double at = x * (table.Length - 1);
            int i = Math.Min((int)at, table.Length - 2);
            return table[i] + (table[i + 1] - (double)table[i]) * (at - i);
        }

        double y = x >= _from ? (_gamma == 1 ? _a * x + _b : PortableMath.Pow(Math.Max(0, _a * x + _b), _gamma)) + _e : _c * x + _f;
        return y > 0 ? Math.Min(y, 1) : 0;                                  // not a number: 0
    }
}

/// <summary>A grey profile by its curve, or an RGB one by its three curves and the XYZ of its colorants.</summary>
internal sealed class IccCurves : IColourProfile
{
    private readonly IccCurve[] _curves;
    private readonly bool _lightness;                                       // a grey whose curve gives L*, not Y
    private readonly (double Red, double Green, double Blue)[] _colorants;  // each component's linear light where it is full (a grey's: white)
    private readonly double _black;                                         // the darkest colour's Y
    private readonly Vector128<float>[] _parts;                             // each component's 8-bit levels: 256 of what it adds, in steps of linear light

    public IccCurves(IccCurve[] curves, (double X, double Y, double Z)[]? colorants, bool lab)
    {
        (_curves, _lightness) = (curves, lab);
        _colorants = colorants is null ? [(1, 1, 1)] : [.. colorants.Select(c => IccProfileReader.Linear(c.X, c.Y, c.Z))];
        double darkest = 0;
        for (int c = 0; c < curves.Length; c++)
        {
            darkest += Amount(c, 0) * (colorants?[c].Y ?? 1);
        }

        _black = IccProfileReader.Black(darkest);
        _parts = new Vector128<float>[256 * curves.Length];
        for (int c = 0; c < curves.Length; c++)
        {
            var (red, green, blue) = _colorants[c];
            for (int v = 0; v < 256; v++)
            {
                double amount = Amount(c, v / 255.0) * SrgbCurve.Steps / (1 - _black), add = c == 0 ? 0.5 - _black * SrgbCurve.Steps / (1 - _black) : 0;
                _parts[256 * c + v] = Vector128.Create((float)(amount * red + add), (float)(amount * green + add), (float)(amount * blue + add), 0f);
            }
        }

        IsLight = AsItIs();
    }

    public int Components => _curves.Length;

    public bool IsLight { get; }

    public void ToLight(ReadOnlySpan<float> colours, Span<float> light)
    {
        int components = Components, count = LightBytes.Colours(components, colours.Length, light.Length);
        float[] values = SrgbCurve.Values;
        for (int i = 0; i < count; i++)
        {
            double red = -_black, green = red, blue = red;
            for (int c = 0; c < components; c++)
            {
                double amount = Amount(c, colours[components * i + c]);
                red += amount * _colorants[c].Red;
                green += amount * _colorants[c].Green;
                blue += amount * _colorants[c].Blue;
            }

            double rest = 1 - _black;
            (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = (SrgbCurve.Read(values, red / rest), SrgbCurve.Read(values, green / rest), SrgbCurve.Read(values, blue / rest));
        }
    }

    public void ToLight(ReadOnlySpan<byte> colours, Span<byte> light)
    {
        int count = LightBytes.Colours(Components, colours.Length, light.Length);
        ReadOnlySpan<Vector128<float>> parts = _parts;
        ReadOnlySpan<byte> levels = SrgbCurve.Levels;
        var most = Vector128.Create((float)SrgbCurve.Steps);
        light = light[..(3 * count)];
        if (Components == 1)
        {
            for (int i = 0; i < count; i++)
            {
                light[3 * i] = light[3 * i + 1] = light[3 * i + 2] = levels[(int)Math.Clamp(parts[colours[i]][0], 0f, SrgbCurve.Steps)];
            }

            return;
        }

        for (int i = 0; i < count; i++)
        {
            var ink = colours.Slice(3 * i, 3);
            var sum = parts[ink[0]] + parts[256 + ink[1]] + parts[512 + ink[2]];
            var step = Vector128.ConvertToInt32(Vector128.Min(Vector128.Max(sum, Vector128<float>.Zero), most));
            (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = (levels[step[0]], levels[step[1]], levels[step[2]]);
        }
    }

    // What component c at `value` gives of its colorant: linear light.
    private double Amount(int c, double value)
    {
        double y = _curves[c].At(value);
        return _lightness ? IccProfileReader.FromLab(100 * y, 0, 0).Y : y;
    }

    // Whether every grey and every mix of none, half and full of each component is shown as it is, to within a level.
    private bool AsItIs()
    {
        int components = Components, mixes = components == 1 ? 0 : 27;
        Span<byte> colours = stackalloc byte[3 * (256 + mixes)], light = stackalloc byte[colours.Length];
        colours = colours[..(components * (256 + mixes))];
        for (int i = 0; i < 256; i++)
        {
            colours.Slice(components * i, components).Fill((byte)i);
        }

        ReadOnlySpan<byte> steps = [0, 128, 255];
        for (int m = 0; m < mixes; m++)
        {
            (colours[3 * (256 + m)], colours[3 * (256 + m) + 1], colours[3 * (256 + m) + 2]) = (steps[m % 3], steps[m / 3 % 3], steps[m / 9]);
        }

        ToLight(colours, light);
        for (int i = 0; i < light.Length; i++)
        {
            if (Math.Abs(light[i] - colours[components == 1 ? i / 3 : i]) > 1)
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>
/// A profile by its table (ICC.1:2010, 10.8 'mft2', 10.9 'mft1', 10.10 'mAB '): a curve for each component, a lattice of
/// colours, then curves (and for mAB a matrix) into the connection space. The light of colours spread evenly over all that
/// can be given is worked out once, when a colour is first asked for, and every colour read between those.
/// </summary>
internal sealed class IccTables : IColourProfile
{
    private readonly IccCurve[] _in;                                        // each component onto the lattice
    private readonly Lattice? _own;                                         // the profile's own colours; null: three components straight on
    private readonly IccCurve[]? _middle;                                   // mAB's M curves and matrix, or none
    private readonly double[]? _matrix;
    private readonly IccCurve[] _out;
    private readonly bool _lab;
    private readonly double _lightness, _colour, _zero;                     // how L*a*b* is written: L* = lightness v, a* = colour v - zero
    private readonly double? _black;                                        // what is shown as black; null: the darkest colour
    private readonly Lazy<Shown> _shown;

    public IccTables(ReadOnlySpan<byte> tag, int components, bool lab, double? black)
    {
        if (tag.Length < 32)
        {
            throw new InvalidDataException("an ICC profile's table cut short");
        }

        if (!tag.StartsWith("mft1"u8) && !tag.StartsWith("mft2"u8) && !tag.StartsWith("mAB "u8))
        {
            throw new NotSupportedException($"an ICC profile's table of type '{IccProfileReader.Text(tag[..4])}'");
        }

        (Components, _lab, _black) = (components, lab, black);
        int inputs = tag[8], outputs = tag[9];
        if (inputs != components || outputs != 3)
        {
            throw new InvalidDataException($"an ICC profile's table from {inputs} components to {outputs}, not from {components} to 3");
        }

        if (tag.StartsWith("mft1"u8) || tag.StartsWith("mft2"u8))
        {
            // Entries of one byte, 256 a curve; or of two, as many as it says. A matrix (at 12) is only for XYZ given in.
            int size = tag.StartsWith("mft1"u8) ? 1 : 2, at = size == 1 ? 48 : 52;
            int entries = size == 1 ? 256 : tag.Length < at ? 0 : BinaryPrimitives.ReadUInt16BigEndian(tag[48..]);
            int exits = size == 1 ? 256 : tag.Length < at ? 0 : BinaryPrimitives.ReadUInt16BigEndian(tag[50..]);
            if (entries < 2 || exits < 2)
            {
                throw new InvalidDataException($"an ICC profile's table with curves of {entries} and {exits} values");
            }

            _in = Tables(tag, ref at, inputs, entries, size);
            Span<int> sizes = stackalloc int[inputs];
            sizes.Fill(tag[10]);
            _own = Lattice.Read(tag, ref at, sizes, size);
            _out = Tables(tag, ref at, 3, exits, size);
            // Sixteen-bit L*a*b* is written so that 0xFF00 is 100 and 0x8000 no colour, whatever the profile's version (10.8).
            (_lightness, _colour, _zero) = size == 1 ? (100, 255, 128) : (100 * 65535.0 / 65280, 65535.0 / 256, 128);
        }
        else
        {
            int curvesOut = Offset(tag, 12), matrix = Offset(tag, 16), middle = Offset(tag, 20), lattice = Offset(tag, 24), curvesIn = Offset(tag, 28);
            _out = curvesOut == 0 ? throw new InvalidDataException("an ICC profile's mAB table without its B curves") : Curves(tag, curvesOut, 3);
            _middle = middle == 0 ? null : Curves(tag, middle, 3);
            if (matrix != 0)
            {
                var at = Part(tag, matrix, 48);
                _matrix = new double[12];
                for (int i = 0; i < 12; i++)
                {
                    _matrix[i] = IccProfileReader.Fixed(at[(4 * i)..]);
                }
            }

            if (lattice != 0)
            {
                var head = Part(tag, lattice, 20);
                Span<int> sizes = stackalloc int[inputs];
                for (int c = 0; c < inputs; c++)
                {
                    sizes[c] = head[c];
                }

                int at = lattice + 20;
                _own = Lattice.Read(tag, ref at, sizes, head[16] is 1 or 2 ? head[16] : throw new InvalidDataException($"an ICC profile's lattice of {head[16]}-byte values"));
            }
            else if (components != 3)
            {
                throw new InvalidDataException("an ICC profile's mAB table without its lattice");
            }

            _in = curvesIn == 0 ? [.. Enumerable.Repeat(new IccCurve([0f, 1f]), components)] : Curves(tag, curvesIn, components);
            (_lightness, _colour, _zero) = (100, 255, 128);
        }

        _shown = new Lazy<Shown>(() => new Shown(this));
    }

    public int Components { get; }

    public bool IsLight => false;

    public void ToLight(ReadOnlySpan<float> colours, Span<float> light) => _shown.Value.ToLight(colours, light);

    public void ToLight(ReadOnlySpan<byte> colours, Span<byte> light) => _shown.Value.ToLight(colours, light);

    // The linear light of a place in the lattice (each 0 to 1), black not taken off.
    private (double Red, double Green, double Blue, double Y) Linear(ReadOnlySpan<double> place)
    {
        double a = place[0], b = Components > 1 ? place[1] : 0, c = Components > 2 ? place[2] : 0;
        if (_own is { } own)
        {
            Span<int> cell = stackalloc int[4];
            Span<float> part = stackalloc float[4];
            for (int k = 0; k < place.Length; k++)
            {
                (cell[k], part[k]) = own.Place(k, place[k]);
            }

            var v = own.At(cell, part);
            (a, b, c) = (v[0], v[1], v[2]);
        }

        if (_middle is { } middle)
        {
            (a, b, c) = (middle[0].At(a), middle[1].At(b), middle[2].At(c));
        }

        if (_matrix is { } m)
        {
            (a, b, c) = (m[0] * a + m[1] * b + m[2] * c + m[9], m[3] * a + m[4] * b + m[5] * c + m[10], m[6] * a + m[7] * b + m[8] * c + m[11]);
        }

        (a, b, c) = (_out[0].At(a), _out[1].At(b), _out[2].At(c));
        const double Xyz = 1 + 32767.0 / 32768;                             // what 1 stands for in an XYZ connection space
        var (x, y, z) = _lab ? IccProfileReader.FromLab(_lightness * a, _colour * b - _zero, _colour * c - _zero) : (Xyz * a, Xyz * b, Xyz * c);
        var (red, green, blue) = IccProfileReader.Linear(x, y, z);
        return (red, green, blue, y);
    }

    private static IccCurve[] Tables(ReadOnlySpan<byte> tag, ref int at, int count, int entries, int size)
    {
        var curves = new IccCurve[count];
        for (int c = 0; c < count; c++)
        {
            curves[c] = new IccCurve(IccCurve.Values(Part(tag, at, entries * size)[..(entries * size)], size));
            at += entries * size;
        }

        return curves;
    }

    // Curves one after another, each from a multiple of four bytes.
    private static IccCurve[] Curves(ReadOnlySpan<byte> tag, int at, int count)
    {
        var curves = new IccCurve[count];
        for (int c = 0; c < count; c++)
        {
            curves[c] = IccCurve.Read(Part(tag, at, 12), out int length);
            at += (length + 3) & ~3;
        }

        return curves;
    }

    private static int Offset(ReadOnlySpan<byte> tag, int at) =>
        BinaryPrimitives.ReadUInt32BigEndian(tag[at..]) is var offset && offset <= tag.Length ? (int)offset : throw new InvalidDataException("an ICC profile's table whose parts lie past its end");

    private static ReadOnlySpan<byte> Part(ReadOnlySpan<byte> tag, int at, int needed) =>
        at <= tag.Length - needed ? tag[at..] : throw new InvalidDataException("an ICC profile's table cut short");

    /// <summary>Colours at the points of a lattice of one, three or four components (the first varying slowest), read between them.</summary>
    private sealed class Lattice
    {
        private readonly int[] _size, _step;                                // each component's points, and how far apart two of them are
        private readonly Vector128<float>[] _points;

        public Lattice(ReadOnlySpan<int> size)
        {
            _size = [.. size];
            _step = new int[size.Length];
            long points = 1;
            for (int c = size.Length - 1; c >= 0; c--)
            {
                _step[c] = (int)points;
                points *= size[c];
                if (size[c] < 1 || points > Array.MaxLength)
                {
                    throw new InvalidDataException($"an ICC profile's lattice of {string.Join(" x ", size.ToArray())} points");
                }
            }

            _points = new Vector128<float>[points];
        }

        public ReadOnlySpan<int> Size => _size;

        public Span<Vector128<float>> Points => _points;

        /// <summary>The lattice of three values a point, of <paramref name="bytes"/> bytes each, at <paramref name="at"/>, which moves past it.</summary>
        public static Lattice Read(ReadOnlySpan<byte> tag, ref int at, ReadOnlySpan<int> size, int bytes)
        {
            long points = 1;
            foreach (int s in size)
            {
                points *= s;                                                // up to 255 each, four at most
            }

            if (points < 1 || at > tag.Length || points * 3 * bytes > tag.Length - at)
            {
                throw new InvalidDataException($"an ICC profile's lattice of {string.Join(" x ", size.ToArray())} points, more than its data holds");
            }

            var lattice = new Lattice(size);
            var values = tag[at..];
            for (int i = 0; i < lattice._points.Length; i++)
            {
                int from = 3 * bytes * i;
                lattice._points[i] = bytes == 1
                    ? Vector128.Create(values[from] / 255f, values[from + 1] / 255f, values[from + 2] / 255f, 0f)
                    : Vector128.Create(BinaryPrimitives.ReadUInt16BigEndian(values[from..]) / 65535f, BinaryPrimitives.ReadUInt16BigEndian(values[(from + 2)..]) / 65535f,
                        BinaryPrimitives.ReadUInt16BigEndian(values[(from + 4)..]) / 65535f, 0f);
            }

            at += 3 * bytes * lattice._points.Length;
            return lattice;
        }

        /// <summary>Where <paramref name="value"/> (0 to 1) of component <paramref name="c"/> lies: what the point before it adds to the place, and how far it is to the next.</summary>
        public (int Cell, float Part) Place(int c, double value)
        {
            double at = Math.Clamp(value, 0, 1) * (_size[c] - 1);
            int cell = Math.Max(0, Math.Min((int)at, _size[c] - 2));
            return (cell * _step[c], (float)(at - cell));
        }

        /// <summary>The colour at a place: between the four points of the tetrahedron it lies in, and of four components, between two such along the first.</summary>
        public Vector128<float> At(ReadOnlySpan<int> cell, ReadOnlySpan<float> part)
        {
            ReadOnlySpan<Vector128<float>> points = _points;
            switch (_size.Length)
            {
                case 1:
                    return Between(points[cell[0]], points[cell[0] + Step(0, part[0])], part[0]);
                case 3:
                    return Within(points[(cell[0] + cell[1] + cell[2])..], Step(0, part[0]), Step(1, part[1]), Step(2, part[2]), part[0], part[1], part[2]);
                default:
                {
                    int at = cell[0] + cell[1] + cell[2] + cell[3], x = Step(1, part[1]), y = Step(2, part[2]), z = Step(3, part[3]);
                    var here = Within(points[at..], x, y, z, part[1], part[2], part[3]);
                    return part[0] == 0f ? here : Between(here, Within(points[(at + _step[0])..], x, y, z, part[1], part[2], part[3]), part[0]);
                }
            }
        }

        // How far the next point is; none where the place is on this one (it may be the last).
        private int Step(int c, float part) => part > 0f ? _step[c] : 0;

        private static Vector128<float> Between(Vector128<float> a, Vector128<float> b, float part) => a + (b - a) * part;

        // From the cell's first point to its last by the component furthest along, then the next: the four corners on the way.
        private static Vector128<float> Within(ReadOnlySpan<Vector128<float>> from, int xStep, int yStep, int zStep, float x, float y, float z)
        {
            if (x < y)
            {
                (x, y, xStep, yStep) = (y, x, yStep, xStep);
            }

            if (y < z)
            {
                (y, z, yStep, zStep) = (z, y, zStep, yStep);
            }

            if (x < y)
            {
                (x, y, xStep, yStep) = (y, x, yStep, xStep);
            }

            return from[0] * (1f - x) + from[xStep] * (x - y) + from[xStep + yStep] * (y - z) + from[xStep + yStep + zStep] * z;
        }
    }

    /// <summary>
    /// The profile's colours as light, 0 to 255, at the points of a lattice, evenly over the colours as they are given (17
    /// points a component of ink, 33 of red, green or blue, as the usual colour management has): those of light are about
    /// even to the eye, where the profile's own lattice may be even in linear light, far too coarse for what is dark. White
    /// (no ink, or all the light) is shown as white, however near it the table comes: paper stays paper.
    /// </summary>
    private sealed class Shown
    {
        private readonly Lattice _light;
        private readonly int[] _cell;                                       // each component's 8-bit levels: 256 of their places in it
        private readonly float[] _part;

        public Shown(IccTables profile)
        {
            int components = profile.Components, size = components switch { 1 => 256, 3 => 33, _ => 17 };
            Span<int> sizes = stackalloc int[components];
            sizes.Fill(size);
            _light = new Lattice(sizes);
            Span<double> darkest = stackalloc double[components];
            for (int c = 0; c < components; c++)
            {
                darkest[c] = profile._in[c].At(components == 4 ? 1 : 0);
            }

            double black = profile._black ?? IccProfileReader.Black(profile.Linear(darkest).Y), rest = 1 - black;
            float[] values = SrgbCurve.Values;
            int each = _light.Points.Length / size;
            HostParallel.For(size, 1, (first, last) =>
            {
                Span<double> place = stackalloc double[components];
                var points = _light.Points;
                for (int i = first * each; i < last * each; i++)
                {
                    int left = i;
                    for (int c = components - 1; c >= 0; c--)
                    {
                        (left, int at) = Math.DivRem(left, size);
                        place[c] = profile._in[c].At((double)at / (size - 1));
                    }

                    var (red, green, blue, _) = profile.Linear(place);
                    points[i] = Vector128.Create(SrgbCurve.Read(values, (red - black) / rest), SrgbCurve.Read(values, (green - black) / rest), SrgbCurve.Read(values, (blue - black) / rest), 0f) * 255f;
                }
            });

            ref var white = ref _light.Points[components == 4 ? 0 : ^1];
            if (Math.Min(white[0], Math.Min(white[1], white[2])) > 16f)     // a table that has it near black means something else
            {
                white = Vector128.Create(255f, 255f, 255f, 0f);
            }

            _cell = new int[256 * components];
            _part = new float[256 * components];
            for (int i = 0; i < _cell.Length; i++)
            {
                (_cell[i], _part[i]) = _light.Place(i >> 8, (i & 255) / 255.0);
            }
        }

        public void ToLight(ReadOnlySpan<float> colours, Span<float> light)
        {
            int components = _light.Size.Length, count = LightBytes.Colours(components, colours.Length, light.Length);
            Span<int> cell = stackalloc int[4];
            Span<float> part = stackalloc float[4];
            for (int i = 0; i < count; i++)
            {
                for (int c = 0; c < components; c++)
                {
                    (cell[c], part[c]) = _light.Place(c, colours[components * i + c]);
                }

                var shown = _light.At(cell, part) / 255f;
                (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = (shown[0], shown[1], shown[2]);
            }
        }

        public void ToLight(ReadOnlySpan<byte> colours, Span<byte> light)
        {
            int components = _light.Size.Length, count = LightBytes.Colours(components, colours.Length, light.Length);
            Span<int> cell = stackalloc int[4];
            Span<float> part = stackalloc float[4];
            ReadOnlySpan<int> cells = _cell;
            ReadOnlySpan<float> parts = _part;
            ReadOnlySpan<byte> before = default;
            for (int i = 0; i < count; i++)
            {
                var colour = colours.Slice(components * i, components);
                var target = light.Slice(3 * i, 3);
                if (colour.SequenceEqual(before))                           // a pixel like the one before it is that pixel's light
                {
                    light.Slice(3 * i - 3, 3).CopyTo(target);
                    continue;
                }

                before = colour;
                for (int c = 0; c < colour.Length; c++)
                {
                    int at = 256 * c + colour[c];
                    (cell[c], part[c]) = (cells[at], parts[at]);
                }

                var level = Vector128.ConvertToInt32(Vector128.Round(_light.At(cell, part)));
                (target[0], target[1], target[2]) = ((byte)level[0], (byte)level[1], (byte)level[2]);
            }
        }
    }
}
