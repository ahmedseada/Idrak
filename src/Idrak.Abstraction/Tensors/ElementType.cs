// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Formats;

namespace Idrak.Abstraction;

/// <summary>Widens stored values to float32: <paramref name="source"/> holds the bytes of <paramref name="destination"/>.Length values (whole blocks for a block format).</summary>
/// <param name="source">The stored bytes.</param>
/// <param name="destination">Where the values go.</param>
public delegate void ElementDecoder(ReadOnlySpan<byte> source, Span<float> destination);

/// <summary>Stores float32 values in a type: <paramref name="destination"/> receives the bytes of <paramref name="source"/>.Length values (whole blocks for a block format).</summary>
/// <param name="source">The values.</param>
/// <param name="destination">Where the stored bytes go.</param>
public delegate void ElementEncoder(ReadOnlySpan<float> source, Span<byte> destination);

/// <summary>
/// The scales of a block format: each block's <paramref name="PerBlock"/> scales of type
/// <paramref name="Type"/> (float16, float32, a 6-bit code, an 8-bit exponent), whether it has zero points (a minimum or
/// an offset per block or sub-block), and how they sit in the block, for people.
/// </summary>
/// <param name="Type">The scales' own type.</param>
/// <param name="PerBlock">Scales per block.</param>
/// <param name="ZeroPoints">Whether a block also has zero points (minimums).</param>
/// <param name="Layout">How the scales sit in a block, or null.</param>
public sealed record BlockScales(string Type, int PerBlock, bool ZeroPoints, string? Layout = null);

/// <summary>
/// An element type: how a tensor's values are stored, as data a registry holds (<see cref="ElementTypes"/>),
/// never a C# type parameter. A per-element type (float32, bfloat16, int32, int4, ...) has a block of one value; a block
/// format (ggml's Q4_K, IQ2_XXS, MXFP4, a block-scaled FP8) stores <see cref="BlockSize"/> values in
/// <see cref="BlockBits"/> bits with its <see cref="Scales"/>, so its bits per value may be fractional. Each entry carries
/// its values' decoding described once for every device (<see cref="Decoder"/>, optionally <see cref="LaneDecoder"/>), its
/// conversions to and from float32 on the CPU (<see cref="ToFloat32"/>, <see cref="FromFloat32"/>) and names the
/// operations that read it natively (<see cref="Kernels"/>); any other operation reads it through a conversion the
/// dispatcher makes and counts (<see cref="ElementTypes.Conversions"/>). A new format is registered, never coded into
/// <see cref="Tensor"/>.
/// <para>
/// How it is written is its own to say too, and optional: a program every device runs (<see cref="Encoder"/>), or a method on
/// the CPU (<see cref="Writer"/>), whole or with one step changed. A type that says neither is written by the general method
/// (<see cref="BlockWriters.Generic"/>), which works from the decoder, and the one a user chose by name
/// (<see cref="BlockWriters.Choice"/>) comes before all. To have a library type behave otherwise, register a copy with the part changed; <see cref="ElementTypes.Unregister"/>
/// gives the library's back.
/// </para>
/// </summary>
/// <example>
/// <code>
/// ElementTypes.Register(new ElementType(ElementTypes.Get("q4_0"))
/// {
///     Writer = new BlockWriter("careful", "a longer search", (type, values, weights, effort, bytes) => …),
/// });
/// </code>
/// </example>
public sealed class ElementType : IKind
{
    /// <summary>A type described part by part.</summary>
    public ElementType()
    {
    }

    /// <summary>
    /// A copy of <paramref name="type"/>, to change a part of: what an app registers over a library type. Parts that say the same
    /// thing go together. Giving one way to write (<see cref="Encoder"/>, <see cref="Writer"/>, <see cref="FromFloat32"/>) drops
    /// the copied ones, so no device goes on writing the old bytes. Giving another block (<see cref="BlockSize"/>,
    /// <see cref="BlockBits"/>) or another way to read (<see cref="Decoder"/>, <see cref="ToFloat32"/>) drops all that was copied
    /// of the reading, the writing and the <see cref="Kernels"/>, which were made for the old bytes.
    /// </summary>
    /// <param name="type">The type copied, which stays as it is.</param>
    [SetsRequiredMembers]
    public ElementType(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        (Name, Summary, BlockSize, BlockBits) = (type.Name, type.Summary, type.BlockSize, type.BlockBits);
        (IsFloat, IsSigned, IsInteger, Scales, Codes, Kernels) = (type.IsFloat, type.IsSigned, type.IsInteger, type.Scales, type.Codes, type.Kernels);
        (_decoder, _decode, _laneDecoder, _toFloat32) = (type._decoder, type._decode, type._laneDecoder, type._toFloat32);
        (_encoder, _fromFloat32, _writer, _quick) = (type._encoder, type._fromFloat32, type._writer, type._quick);
        _copied = Copied.Reading | Copied.Writing | Copied.Kernels | Copied.Quick;
    }

    // What is still the copied type's: a part given anew drops the copied ones that said the same thing.
    [Flags]
    private enum Copied
    {
        None = 0,
        Reading = 1,
        Writing = 2,
        Kernels = 4,
        Quick = 8,
    }

    private Copied _copied;

    private void NewWriting()
    {
        if ((_copied & Copied.Writing) != 0)
        {
            (_encoder, _fromFloat32, _writer) = (null, null, null);
            _copied &= ~Copied.Writing;
        }

        if ((_copied & Copied.Quick) != 0)
        {
            (_quick, _copied) = (false, _copied & ~Copied.Quick);              // said of the writing just dropped
        }
    }

    private void NewReading()
    {
        NewWriting();                                                          // it wrote what the old reading read
        if ((_copied & Copied.Reading) != 0)
        {
            (_decoder, _decode, _laneDecoder, _toFloat32) = (null, null, null, null);
            _copied &= ~Copied.Reading;
        }

        if ((_copied & Copied.Kernels) != 0)
        {
            (_kernels, _copied) = ([], _copied & ~Copied.Kernels);
        }
    }

    /// <summary>32-bit IEEE float: what every operation computes in.</summary>
    public static readonly ElementType Float32 = new()
    {
        Name = "float32", Summary = "32-bit IEEE float, what every operation computes in", BlockBits = 32, IsFloat = true, IsSigned = true, Kernels = ["*"],
        ToFloat32 = ElementConversions.Float32ToFloat32, FromFloat32 = ElementConversions.Float32FromFloat32,
        Decoder = BlockProgram.Create(1, 4, (b, i) => b.Single(0)),
        Encoder = BlockProgram.CreateEncoder(1, 4, b => [b.Value(0).AsInt()]),
    };

    /// <summary>bfloat16: float32's high 16 bits (8 exponent bits, 7 mantissa bits).</summary>
    public static readonly ElementType BFloat16 = new()
    {
        Name = "bfloat16", Summary = "bfloat16: float32's high 16 bits (rounded to nearest, ties to even)", BlockBits = 16, IsFloat = true, IsSigned = true,
        Kernels = ["BFloat16MatMul", "GatherBFloat16", "GatherBFloat16Columns", "PackBFloat16"],
        ToFloat32 = ElementConversions.BFloat16ToFloat32, FromFloat32 = ElementConversions.BFloat16FromFloat32,
        Decoder = BlockProgram.Create(1, 2, (b, i) => b.UInt16(0).BFloat16ToFloat()),
        Encoder = BlockProgram.CreateEncoder(1, 2, b =>
        {
            var bits = b.Value(0).AsInt();
            var nearest = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16;
            return [b.Select((bits & int.MaxValue) > 0x7F800000, (bits >> 16) | 0x40, nearest)];   // a NaN stays one
        }),
    };

    /// <summary>IEEE half (5 exponent bits, 10 mantissa bits).</summary>
    public static readonly ElementType Float16 = new()
    {
        Name = "float16", Summary = "16-bit IEEE half (rounded to nearest, ties to even)", BlockBits = 16, IsFloat = true, IsSigned = true, Kernels = [],
        ToFloat32 = ElementConversions.Float16ToFloat32, FromFloat32 = ElementConversions.Float16FromFloat32,
        Decoder = BlockProgram.Create(1, 2, (b, i) => b.Half(0)),
        Encoder = BlockProgram.CreateEncoder(1, 2, b => [b.Value(0).ToHalf()]),
    };

    /// <summary>fp8 E4M3 (the "fn" form: no infinity, ±448 at most, one NaN code a sign).</summary>
    public static readonly ElementType Float8E4M3 = new()
    {
        Name = "float8_e4m3", Summary = "8-bit float E4M3fn: 4 exponent bits, 3 mantissa bits, no infinity, ±448 at most (an overflow gives NaN)", BlockBits = 8,
        IsFloat = true, IsSigned = true, Kernels = [],
        ToFloat32 = ElementConversions.E4M3ToFloat32, FromFloat32 = ElementConversions.E4M3FromFloat32,
        Encoder = Float8Encoder(mantissa: 3, bias: 7, overflow: 0x7F),
    };

    /// <summary>fp8 E5M2 (a half's high byte: infinities and NaNs as a half's).</summary>
    public static readonly ElementType Float8E5M2 = new()
    {
        Name = "float8_e5m2", Summary = "8-bit float E5M2: a half's high byte, 5 exponent bits, 2 mantissa bits, with infinities", BlockBits = 8,
        IsFloat = true, IsSigned = true, Kernels = [],
        ToFloat32 = ElementConversions.E5M2ToFloat32, FromFloat32 = ElementConversions.E5M2FromFloat32,
        Encoder = Float8Encoder(mantissa: 2, bias: 15, overflow: 0x7C),
    };

    // An 8-bit float of the sign, 7 - mantissa exponent bits and the mantissa, rounded to nearest (ties to even): float32's
    // bits rounded at the mantissa and its exponent moved to the type's bias, or whole steps below its smallest normal value;
    // past the largest value the code `overflow` (a NaN or infinity), and a NaN the code 0x7F.
    private static BlockProgram Float8Encoder(int mantissa, int bias, int overflow) => BlockProgram.CreateEncoder(1, 1, b =>
    {
        int shift = 23 - mantissa;
        var bits = b.Value(0).AsInt();
        var size = bits & int.MaxValue;
        var normal = ((size + ((1 << (shift - 1)) - 1) + ((size >> shift) & 1)) >> shift) - ((127 - bias) << mantissa);
        var small = (b.Value(0).Abs() * (float)(1L << (bias - 1 + mantissa))).Round();
        var code = b.Select(size < (128 - bias) << 23, small, b.Min(normal, b.Int(overflow)));
        return [b.Select(size > 0x7F800000, b.Int(0x7F), code) | ((bits >> 24) & 0x80)];
    });

    /// <summary>64-bit signed integer (indices past 2³¹, read through int32 kernels by a counted conversion).</summary>
    public static readonly ElementType Int64 = new()
    {
        Name = "int64", Summary = "64-bit signed integer (indices; read by the index kernels through an int32 conversion)", BlockBits = 64, IsSigned = true, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.Int64ToFloat32, FromFloat32 = ElementConversions.Int64FromFloat32,
    };

    /// <summary>32-bit signed integer: indices, token ids and offsets, exact past 2²⁴.</summary>
    public static readonly ElementType Int32 = new()
    {
        Name = "int32", Summary = "32-bit signed integer: indices, token ids and offsets, exact past 2^24", BlockBits = 32, IsSigned = true, IsInteger = true,
        Kernels = ["Gather", "GatherBFloat16", "GatherBFloat16Columns", "OneHot", "ScatterAdd", "LogSoftmaxTopK", "SampleRows", "PenalizeRows", "HistoryPush",
            "RouteTopK", "ExpertGatedPair", "ExpertMatMul", "ConvertElements"],
        ToFloat32 = ElementConversions.Int32ToFloat32, FromFloat32 = ElementConversions.Int32FromFloat32,
        Decoder = BlockProgram.Create(1, 4, (b, i) => b.UInt32(0).ToFloat()),
    };

    /// <summary>8-bit signed integer.</summary>
    public static readonly ElementType Int8 = new()
    {
        Name = "int8", Summary = "8-bit signed integer", BlockBits = 8, IsSigned = true, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.Int8ToFloat32, FromFloat32 = ElementConversions.Int8FromFloat32,
        Decoder = BlockProgram.Create(1, 1, (b, i) => b.SByte(i).ToFloat()),
    };

    /// <summary>8-bit unsigned integer.</summary>
    public static readonly ElementType UInt8 = new()
    {
        Name = "uint8", Summary = "8-bit unsigned integer", BlockBits = 8, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.UInt8ToFloat32, FromFloat32 = ElementConversions.UInt8FromFloat32,
        Decoder = BlockProgram.Create(1, 1, (b, i) => b.Byte(0).ToFloat()),
    };

    /// <summary>4-bit signed integer, two a byte (the first in the low nibble).</summary>
    public static readonly ElementType Int4 = new()
    {
        Name = "int4", Summary = "4-bit signed integer in [-8, 7], two a byte, the first value in the low nibble", BlockBits = 4, IsSigned = true, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.Int4ToFloat32, FromFloat32 = ElementConversions.Int4FromFloat32,
        Decoder = BlockProgram.Create(2, 1, (b, i) => (b.Byte(0) >> (i * 4)).SignExtend(4).ToFloat()),
    };

    /// <summary>2-bit signed integer, four a byte (the first in the low bits).</summary>
    public static readonly ElementType Int2 = new()
    {
        Name = "int2", Summary = "2-bit signed integer in [-2, 1], four a byte, the first value in the lowest bits", BlockBits = 2, IsSigned = true, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.Int2ToFloat32, FromFloat32 = ElementConversions.Int2FromFloat32,
        Decoder = BlockProgram.Create(4, 1, (b, i) => (b.Byte(0) >> (i * 2)).SignExtend(2).ToFloat()),
    };

    /// <summary>A truth value, one byte each (0 or 1, as PyTorch's bool).</summary>
    public static readonly ElementType Bool = new()
    {
        Name = "bool", Summary = "a truth value, one byte each (0 false, 1 true; any value not 0 reads true)", BlockBits = 8, Kernels = [],
        ToFloat32 = ElementConversions.BoolToFloat32, FromFloat32 = ElementConversions.BoolFromFloat32,
    };

    /// <summary>16-bit signed integer: audio's 16-bit samples kept as stored; storage and conversions only.</summary>
    public static readonly ElementType Int16 = new()
    {
        Name = "int16", Summary = "16-bit signed integer (audio's 16-bit samples kept as stored; storage and conversions only)", BlockBits = 16, IsSigned = true, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.Int16ToFloat32, FromFloat32 = ElementConversions.Int16FromFloat32,
        Decoder = BlockProgram.Create(1, 2, (b, i) => b.UInt16(0).SignExtend(16).ToFloat()),
    };

    /// <summary>16-bit unsigned integer: token ids of vocabularies under 65,536 in datasets; storage and conversions only.</summary>
    public static readonly ElementType UInt16 = new()
    {
        Name = "uint16", Summary = "16-bit unsigned integer (token ids of vocabularies under 65,536, half of int32's memory; storage and conversions only)", BlockBits = 16, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.UInt16ToFloat32, FromFloat32 = ElementConversions.UInt16FromFloat32,
        Decoder = BlockProgram.Create(1, 2, (b, i) => b.UInt16(0).ToFloat()),
    };

    /// <summary>64-bit IEEE float: values kept for checks against a reference; storage and conversions only.</summary>
    public static readonly ElementType Float64 = new()
    {
        Name = "float64", Summary = "64-bit IEEE float (values kept for checks against a reference; storage and conversions only, narrowed to float32 rounded to nearest)",
        BlockBits = 64, IsFloat = true, IsSigned = true, Kernels = [],
        ToFloat32 = ElementConversions.Float64ToFloat32, FromFloat32 = ElementConversions.Float64FromFloat32,
        Decoder = BlockProgram.Create(1, 8, (b, _) =>
        {
            // The 24 bits a float32 keeps, and the 29 below them: rounded once, to nearest with ties to even, where the result's
            // last bit is (higher for one below float32's normal range).
            BlockValue low = b.UInt32(0), high = b.UInt32(4), top = ((high & 0xFFFFF) << 3) | (low >> 29), rest = low & 0x1FFFFFFF;
            BlockValue stored = (high >> 20) & 0x7FF, exponent = stored - 896, whole = top | 0x800000;
            var normal = (exponent << 23) + top + b.Select(b.Int(0x10000000) < rest + (top & 1), b.Int(1), b.Int(0));    // a carry goes into the exponent
            var drop = b.Min(b.Max(b.Int(1) - exponent, b.Int(1)), b.Int(25));
            var kept = whole >> drop;
            var dropped = ((whole & ((b.Int(1) << drop) - 1)) << 1) + b.Select(rest.Is(0), b.Int(0), b.Int(1));
            var small = kept + b.Select((b.Int(1) << drop) < dropped + (kept & 1), b.Int(1), b.Int(0));
            var beyond = b.Select(stored.Is(0x7FF), b.Select((top | rest).Is(0), b.Int(0x7F800000), top | 0x7FC00000), b.Int(0x7F800000));
            var bits = b.Select(b.Int(254) < exponent, beyond, b.Select(exponent < b.Int(1), small, normal));
            return (bits | (high & int.MinValue)).AsFloat();
        }),
        Encoder = BlockProgram.CreateEncoder(1, 8, b =>
        {
            // Exact: a subnormal float32 is its fraction, a small integer, times 2^-149.
            BlockValue value = b.Value(0).AsInt(), fraction = value & 0x7FFFFF, stored = (value >> 23) & 0xFF, integer = fraction.ToFloat().AsInt();
            var exponent = b.Select(stored.Is(0), b.Select(fraction.Is(0), b.Int(0), (integer >> 23) + 747), b.Select(stored.Is(0xFF), b.Int(0x7FF), stored + 896));
            var kept = b.Select(stored.Is(0), b.Select(fraction.Is(0), b.Int(0), integer & 0x7FFFFF), b.Select(stored.Is(0xFF), b.Select(fraction.Is(0), fraction, fraction | 0x400000), fraction));
            return [kept << 29, (value & int.MinValue) | (exponent << 20) | (kept >> 3)];
        }),
    };

    /// <summary>32-bit unsigned integer: ids and indices past int32's range in half of int64's memory.</summary>
    public static readonly ElementType UInt32 = new()
    {
        Name = "uint32", Summary = "32-bit unsigned integer (ids and indices up to 4,294,967,295)", BlockBits = 32, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.UInt32ToFloat32, FromFloat32 = ElementConversions.UInt32FromFloat32,
    };

    /// <summary>64-bit unsigned integer.</summary>
    public static readonly ElementType UInt64 = new()
    {
        Name = "uint64", Summary = "64-bit unsigned integer", BlockBits = 64, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.UInt64ToFloat32, FromFloat32 = ElementConversions.UInt64FromFloat32,
    };

    /// <summary>2-bit unsigned integer, four a byte (the first in the low bits).</summary>
    public static readonly ElementType UInt2 = new()
    {
        Name = "uint2", Summary = "2-bit unsigned integer in [0, 3], four a byte, the first value in the lowest bits", BlockBits = 2, IsInteger = true, Kernels = [],
        ToFloat32 = ElementConversions.UInt2ToFloat32, FromFloat32 = ElementConversions.UInt2FromFloat32,
        Decoder = BlockProgram.Create(4, 1, (b, i) => ((b.Byte(0) >> (i * 2)) & 3).ToFloat()),
    };

    /// <inheritdoc />
    public required string Name { get; init; }

    /// <inheritdoc />
    public required string Summary { get; init; }

    /// <summary>Values a block holds: 1 for a per-element type.</summary>
    public int BlockSize
    {
        get;
        init
        {
            if (field != value)
            {
                NewReading();
            }

            field = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(BlockSize), value, "A block holds at least one value.");
        }
    } = 1;

    /// <summary>The bits a block takes, its scales and zero points included.</summary>
    public required int BlockBits
    {
        get;
        init
        {
            if (field != value)
            {
                NewReading();
            }

            field = value >= 1 ? value : throw new ArgumentOutOfRangeException(nameof(BlockBits), value, "A block takes at least one bit.");
        }
    }

    /// <summary>The bits a value takes on average: <see cref="BlockBits"/> / <see cref="BlockSize"/> (fractional for most block formats).</summary>
    public double BitsPerValue => (double)BlockBits / BlockSize;

    /// <summary>Whether values are floating point (false for integers, truth values and integer codes with scales).</summary>
    public bool IsFloat { get; init; }

    /// <summary>Whether values may be negative.</summary>
    public bool IsSigned { get; init; }

    /// <summary>
    /// Whether values are whole numbers of <see cref="BlockBits"/> bits, two's complement when <see cref="IsSigned"/> (int64
    /// down to int2, uint64 down to uint2): ids and indices may be stored in one (<see cref="ElementTypes.ChooseIds"/>).
    /// </summary>
    public bool IsInteger { get; init; }

    /// <summary>The smallest value an integer type holds (0 for an unsigned one).</summary>
    /// <exception cref="InvalidOperationException">Not an integer type.</exception>
    public Int128 MinValue => IsInteger ? IsSigned ? -((Int128)1 << (BlockBits - 1)) : 0 : throw NotInteger();

    /// <summary>The largest value an integer type holds.</summary>
    /// <exception cref="InvalidOperationException">Not an integer type.</exception>
    public Int128 MaxValue => IsInteger ? ((Int128)1 << (IsSigned ? BlockBits - 1 : BlockBits)) - 1 : throw NotInteger();

    /// <summary>Whether an integer type holds every value in [<paramref name="smallest"/>, <paramref name="largest"/>]; false for any other type.</summary>
    public bool Holds(long smallest, long largest) => IsInteger && smallest >= MinValue && largest <= MaxValue;

    private InvalidOperationException NotInteger() => new($"{Name} is not an integer type: it has no range of whole numbers.");

    /// <summary>Whether it is a block format: more than one value a block, or scales.</summary>
    public bool IsBlock => BlockSize > 1 || Scales is not null;

    /// <summary>A block format's scales and zero points, or null (a per-element type, or a format that does not describe them).</summary>
    public BlockScales? Scales { get; init; }

    // The plain integer type a scaled form holds the codes of (ScaledTypes): a method chosen for it by name is chosen for this.
    internal ElementType? Codes { get; init; }

    /// <summary>
    /// The operations that read or write the type natively, by name (<c>Operation.Name</c>; "*" for every one): any other
    /// reads it through a counted conversion.
    /// </summary>
    public IReadOnlyList<string> Kernels
    {
        get => _kernels;
        init => (_kernels, _copied) = (value, _copied & ~Copied.Kernels);
    }

    private IReadOnlyList<string> _kernels = [];

    /// <summary>
    /// How a stored block gives its float32 values, described once for every device: each makes its kernels from it, so
    /// the type's weights stay stored on all of them. A type of one-byte codes that gives only <see cref="ToFloat32"/> has the
    /// table of its 256 values; null for any other type that gives none (its weights stay stored on the CPU, and on a device
    /// whose registered kernel reads it).
    /// </summary>
    public BlockProgram? Decoder
    {
        get => _decoder ?? CodeTable();
        init
        {
            if (value is { Encodes: true } or { Lanes: not 1 })
            {
                throw new ArgumentException($"A type's decoder gives one value at a time ({value}); one of several lanes is its {nameof(LaneDecoder)}.", nameof(value));
            }

            NewReading();
            _decoder = value;
            _decode = value is null ? null : value.Decode;
        }
    }

    /// <summary>
    /// How a block's values are stored, described once for every device (<see cref="BlockProgram.CreateEncoder"/>): what the CPU
    /// and each device write the type with, so they write the same bytes. Read, it is the program devices write the type with now,
    /// at every step (<see cref="BlockWriters.StepEffort"/>): this one, or the one made by the method that writes the type
    /// (<see cref="IBlockWriter.Program"/>), so a type that says nothing of its writing is written on devices too. Null when the
    /// type is only read, or written on the CPU alone: by a method that makes no program for it (or none within
    /// <see cref="BlockWriters.ProgramSize"/>) or by a conversion (<see cref="FromFloat32"/>). A device then writes it there,
    /// counted and named (<see cref="Diagnostics.HostFallback"/>).
    /// </summary>
    /// <remarks>
    /// A NaN or an infinity must not spoil the values that share its block: one may count as zero, as in the library's own programs.
    /// </remarks>
    /// <exception cref="ArgumentException">The program decodes, or the type also has a <see cref="Writer"/>.</exception>
    public BlockProgram? Encoder
    {
        get => Now.ForDevices();
        init
        {
            NewWriting();
            _encoder = value is null || value.Encodes ? value
                : throw new ArgumentException($"The program decodes ({value}): an encoder is made with {nameof(BlockProgram)}.{nameof(BlockProgram.CreateEncoder)}.", nameof(value));
            OneWriting();
        }
    }

    /// <summary>
    /// Its own method of storing values, on the CPU, taking how much each value counts and how hard to search: the whole of it,
    /// or a general method made with one step changed (how codes are picked from a table, say). Null (the default) where the type
    /// has a program (<see cref="Encoder"/>) or a conversion (<see cref="FromFloat32"/>), or leaves it to the general method
    /// (<see cref="BlockWriters.Generic"/>). <see cref="BlockWriters.For"/> tells which method writes a type now.
    /// </summary>
    /// <exception cref="ArgumentException">The type also has an <see cref="Encoder"/> or a <see cref="FromFloat32"/>: two ways to write would give two sets of bytes.</exception>
    public IBlockWriter? Writer
    {
        get => _writer;
        init
        {
            NewWriting();
            _writer = value;
            OneWriting();
        }
    }

    private void OneWriting()
    {
        if (_writer is not null && (_encoder is not null || _fromFloat32 is not null))
        {
            throw new ArgumentException($"{Name} is given a {nameof(Writer)} and {(_encoder is not null ? $"an {nameof(Encoder)}" : $"a {nameof(FromFloat32)}")}: a type is written one way, "
                + "or its bytes would depend on what writes them.");
        }
    }

    /// <summary>
    /// Whether its own way to write (<see cref="Encoder"/>, <see cref="Writer"/> or <see cref="FromFloat32"/>) is its quick form: a
    /// formula faster than a search and not as near. It then writes what is written at effort 0 (caches, activations:
    /// <see cref="BlockWriters.StepEffort"/>), and the general method (<see cref="BlockWriters.Generic"/>) searches at effort 1 and
    /// up (weights stored to stay: <see cref="BlockWriters.Effort"/>), where each value has a weight, and nowhere if it does not
    /// write the type. False (the default) has its own way write always.
    /// </summary>
    public bool QuickWriting
    {
        get => _quick;
        init => (_quick, _copied) = (value, _copied & ~Copied.Quick);
    }

    private bool _quick;
    private BlockProgram? _decoder, _laneDecoder, _encoder;
    private ElementDecoder? _toFloat32;
    private ElementEncoder? _fromFloat32;
    private IBlockWriter? _writer;

    /// <summary>
    /// How several values at a time come out of a block, when the type knows a faster way than its <see cref="Decoder"/>
    /// widened; null (the default) widens the decoder for whatever lanes a kernel asks for. The values must be the decoder's.
    /// </summary>
    public BlockProgram? LaneDecoder
    {
        get => _laneDecoder;
        init => _laneDecoder = value;
    }

    /// <summary>
    /// The program a kernel decoding <paramref name="lanes"/> values at a time is made from: <see cref="LaneDecoder"/> where it
    /// takes them, else the <see cref="Decoder"/> widened, else the decoder as it is; null when the type has none. Its own
    /// <see cref="BlockProgram.Lanes"/> and <see cref="BlockProgram.BlockValues"/> say what it gives. The first call checks the
    /// type's programs against its <see cref="ToFloat32"/> and <see cref="FromFloat32"/> on sample blocks, so no device computes
    /// other values, or writes other bytes, than the CPU.
    /// </summary>
    /// <exception cref="InvalidOperationException">The type's programs and its own conversions give different values or bytes.</exception>
    public BlockProgram? DecoderFor(int lanes)
    {
        if (Decoder is not { } plain)
        {
            return null;
        }

        if (!_checked)
        {
            CheckPrograms(plain);
            CheckEncoder();
            _checked = true;
        }

        return LaneDecoder is { } own && own.CanWiden(lanes) ? own.Widen(lanes) : plain.CanWiden(lanes) ? plain.Widen(lanes) : plain;
    }

    private volatile bool _checked;
    private BlockProgram? _codes;
    private ElementDecoder? _decode;

    // A one-byte code's values, looked up: the decoder of a type that gives only its conversion.
    private BlockProgram? CodeTable()
    {
        if (BlockSize != 1 || BlockBits != 8 || ToFloat32 is not { } convert)
        {
            return null;
        }

        if (_codes is null)
        {
            Span<byte> codes = stackalloc byte[256];
            for (int c = 0; c < codes.Length; c++)
            {
                codes[c] = (byte)c;
            }

            Span<float> values = stackalloc float[256];
            convert(codes, values);
            var table = new BlockTable(values);
            Interlocked.CompareExchange(ref _codes, BlockProgram.Create(1, 1, (b, i) => b.Table(table, b.Byte(0))), null);
        }

        return _codes;
    }

    // Whether the program's blocks are whole blocks of this type.
    private bool Describes(BlockProgram program) =>
        program.BlockValues % BlockSize == 0 && (long)program.BlockValues / BlockSize * BlockBits == 8L * program.BlockBytes;

    private void CheckPrograms(BlockProgram plain)
    {
        if (!Describes(plain) || LaneDecoder is { } wrong && !Describes(wrong))
        {
            throw new InvalidOperationException($"{Name}: a decoder's blocks are not this type's {BlockSize} values in {BlockBits} bits.");
        }

        int values = Math.Max(plain.BlockValues, LaneDecoder?.BlockValues ?? 1);
        values = values / plain.BlockValues * plain.BlockValues * Math.Max(4, 1024 / values);
        var bytes = new byte[ByteCount(values)];
        new Random(BlockBits).NextBytes(bytes);
        float[] expected = new float[values], given = new float[values];
        ToFloat32!(bytes, expected);                                       // the type's own, whichever the CPU decodes with
        foreach (var (program, what) in (ReadOnlySpan<(BlockProgram?, string)>)[(plain, nameof(Decoder)), (LaneDecoder, nameof(LaneDecoder))])
        {
            if (program is null || values % program.BlockValues != 0)
            {
                continue;
            }

            program.Decode(bytes, given);
            for (int i = 0; i < values; i++)
            {
                if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(given[i]) && !(float.IsNaN(expected[i]) && float.IsNaN(given[i])))
                {
                    throw new InvalidOperationException(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{Name}: its {what} gives {given[i]} where {nameof(ToFloat32)} gives {expected[i]} (value {i} of a sample): a type's decoders must give the same values bit for bit."));
                }
            }
        }
    }

    // The program devices write with against the conversion the CPU does, where a type gives both.
    private void CheckEncoder()
    {
        if (_encoder is { } program && _fromFloat32 is { } convert)
        {
            CheckProgram(program, $"its {nameof(Encoder)}", convert, nameof(FromFloat32));
        }
    }

    // A program against what the CPU writes the type with, on sample blocks: no device writes other bytes.
    private void CheckProgram(BlockProgram program, string what, ElementEncoder writes, string writer)
    {
        if (!program.Encodes || !Describes(program))
        {
            throw new InvalidOperationException($"{Name}: {what} is {program}, not the storing of this type's {BlockSize} values in {BlockBits} bits.");
        }

        int values = program.BlockValues * Math.Max(4, 1024 / program.BlockValues);
        var random = new Random(BlockBits);
        float[] sample = new float[values];
        for (int i = 0; i < values; i++)
        {
            sample[i] = (random.NextSingle() * 2 - 1) * MathF.ScaleB(1f, random.Next(-12, 6));
        }

        byte[] expected = new byte[ByteCount(values)], given = new byte[expected.Length];
        writes(sample, expected);
        program.Encode(sample, given);
        int at = expected.AsSpan().CommonPrefixLength(given);
        if (at < expected.Length)
        {
            throw new InvalidOperationException($"{Name}: {what} writes {given[at]} where {writer} writes {expected[at]} (byte {at} of a sample): a type's ways to write must give the same bytes.");
        }
    }

    /// <summary>
    /// Its widening to float32 on the CPU, or null when it has none: the one the type gives, else its
    /// <see cref="Decoder"/> run with vectors.
    /// </summary>
    public ElementDecoder? ToFloat32
    {
        get => _toFloat32 ?? _decode;
        init
        {
            NewReading();
            _toFloat32 = value;
        }
    }

    /// <summary>
    /// Its storing from float32 on the CPU, whatever writes it now: the method chosen for it by name
    /// (<see cref="BlockWriters.Choice"/>), else the conversion the type gives here, its <see cref="Encoder"/> run with vectors or
    /// its <see cref="Writer"/>, else the general method (<see cref="BlockWriters.Generic"/>). Null when nothing writes it: a type
    /// read only. It stores to stay (<see cref="BlockWriters.Effort"/>); <see cref="Write"/> takes another effort. Given together
    /// with an <see cref="Encoder"/> it is the same bytes made faster.
    /// </summary>
    /// <exception cref="ArgumentException">The type also has a <see cref="Writer"/>.</exception>
    public ElementEncoder? FromFloat32
    {
        get => Now.Encode;
        init
        {
            NewWriting();
            _fromFloat32 = value;
            OneWriting();
        }
    }

    // What writes the type at the moment, kept until a method is registered or chosen: `method` (null for the type's own program
    // or conversion, `formula`; for nothing when that is null too), or, where that is the type's quick form, the general method
    // for what is searched.
    private sealed class Writing(ElementType type, int version, IBlockWriter? method, ElementEncoder? formula, bool quick, bool chosen)
    {
        private readonly Lazy<IBlockWriter?>? _search = quick ? new(() => BlockWriters.Default(type) ?? method) : null;
        private volatile Program? _program;

        // The program devices write with, for the settings it was made with.
        private sealed record Program(int Effort, int Most, BlockProgram? Made);

        public int Version => version;

        public bool Chosen => chosen;

        public ElementEncoder? Formula => formula;

        public ElementEncoder? Encode { get; } = method is null && !quick ? formula : (source, destination) => type.Write(source, destination, default);

        public IBlockWriter? At(int effort, bool weighted) => _search is null || effort == 0 && (!weighted || method is not null) ? method : _search.Value;

        public BlockProgram? ForDevices()
        {
            int effort = BlockWriters.StepEffort, most = BlockWriters.ProgramSize;
            if (At(effort, weighted: false) is not { } writer)
            {
                return type._encoder;
            }

            return _program is { } program && program.Effort == effort && program.Most == most ? program.Made : Make(writer, effort, most);
        }

        // Apart from ForDevices, which every write of a cache asks: what the lambda holds is made at the method's first line.
        private BlockProgram? Make(IBlockWriter writer, int effort, int most)
        {
            var made = writer.Program(type, effort);
            if (made is not null)
            {
                type.CheckProgram(made, $"the program '{writer.Name}' makes for devices", (source, destination) => writer.Write(type, source, default, effort, destination), $"'{writer.Name}'");
            }

            _program = new Program(effort, most, made);
            return made;
        }
    }

    private volatile Writing? _writing;

    private Writing Now
    {
        get
        {
            int version = BlockWriters.Rules.Version;                          // read first: a change after this is found by the next call
            return _writing is { } found && found.Version == version ? found : _writing = Find(version);
        }
    }

    private Writing Find(int version)
    {
        var formula = _fromFloat32 ?? (_encoder is { } program ? program.Encode : null);
        bool own = formula is not null || _writer is not null;
        bool chosen = BlockWriters.Chosen(this, own, out var method);
        if (method is not null)
        {
            return new Writing(this, version, method, formula, quick: false, chosen: true);
        }

        if (_writer is { } mine && !mine.Writes(this))
        {
            throw new NotSupportedException($"The element type {Name} is given the {nameof(Writer)} '{mine.Name}', which does not write it.");
        }

        // Chosen without a method ("none"): what the type says itself, or nothing.
        return new Writing(this, version, own ? _writer : chosen ? null : BlockWriters.Default(this), formula, quick: own && _quick && !chosen, chosen: false);
    }

    // The method that writes it now at an effort, or null when its own program or conversion does, or nothing (BlockWriters.For).
    internal IBlockWriter? WrittenBy(int effort) => Now.At(effort, weighted: false);

    // Whether a method the user chose by name writes it in place of its own writing: kernels and formats made for the type's
    // own bytes do not write it then.
    internal bool WritingChosen => Now.Chosen;

    /// <summary>The bytes <paramref name="values"/> values take: whole blocks, a last partial byte rounded up.</summary>
    /// <exception cref="ArgumentException">A block format given a count that is not whole blocks.</exception>
    public long ByteCount(long values)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(values);
        if (BlockSize > 1 && values % BlockSize != 0)
        {
            throw new ArgumentException($"{Name} stores whole blocks of {BlockSize} values; {values} is not.", nameof(values));
        }

        return checked((values / BlockSize * BlockBits + 7) / 8);
    }

    /// <summary>The 4-byte words a row of <paramref name="values"/> values takes when it starts on a word and holds whole blocks (a cached key's or value's row).</summary>
    public int RowWords(int values) => checked((int)StorageWords(RowValues(values)));

    /// <summary>The values <see cref="RowWords"/> stores for a row of <paramref name="values"/>: whole blocks on whole bytes.</summary>
    public int RowValues(int values)
    {
        int unit = BlockSize;
        while ((long)unit / BlockSize * BlockBits % 8 != 0)
        {
            unit *= 2;
        }

        return checked((values + unit - 1) / unit * unit);
    }

    /// <summary>The 4-byte words a storage of <paramref name="values"/> values of this type takes (what <c>Backend.Allocate</c> gives).</summary>
    public long StorageWords(long values) => (ByteCount(values) + 3) / 4;

    /// <summary>Widens <paramref name="destination"/>.Length stored values from <paramref name="source"/> to float32.</summary>
    /// <exception cref="NotSupportedException">The type has no conversion to float32.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Decode(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var decode = ToFloat32 ?? throw new NotSupportedException($"The element type {Name} has no conversion to float32.");
        if (source.Length < ByteCount(destination.Length))
        {
            throw new ArgumentException($"{destination.Length} {Name} values take {ByteCount(destination.Length)} bytes; {source.Length} given.", nameof(source));
        }

        if (Decoder is { } program && UsesProgram(program, decode, destination.Length) && destination.Length % program.BlockValues == 0)
        {
            program.Decode(source, destination);
            return;
        }

        decode(source, destination);
    }

    // Whether the CPU decodes with the type's program rather than its ToFloat32: the two give the same values (checked), and
    // the faster one on this machine is kept, timed once the type has decoded enough to be worth it.
    private bool UsesProgram(BlockProgram program, ElementDecoder own, int values)
    {
        if (_faster != 0)
        {
            return _faster > 0;
        }

        if (Interlocked.Add(ref _decoded, values) >= TimeAfter && Interlocked.Exchange(ref _timed, 1) == 0)
        {
            _faster = ReferenceEquals(own.Target, program) || Agrees(program) && program.IsFasterThan(own) ? 1 : -1;
        }

        return false;
    }

    private const int TimeAfter = 1 << 18;
    private long _decoded;
    private int _timed;
    private volatile int _faster;                                          // 1: the program, -1: ToFloat32, 0: not known yet

    private bool Agrees(BlockProgram program)
    {
        try
        {
            CheckPrograms(program);
            return true;
        }
        catch (InvalidOperationException)
        {
            return false;                                                  // a device's kernel refuses it (DecoderFor); here the type's own decoder is right
        }
    }

    /// <summary>Stores <paramref name="source"/> in this type into <paramref name="destination"/>, to stay (<see cref="BlockWriters.Effort"/>).</summary>
    /// <exception cref="NotSupportedException">Nothing writes the type.</exception>
    public void Encode(ReadOnlySpan<float> source, Span<byte> destination) => Write(source, destination, default);

    // As UsesProgram, for storing: the type's encoder rather than its own FromFloat32, where it writes the same bytes and is the
    // faster on this machine.
    private bool StoresFaster(BlockProgram program, ElementEncoder own, int values)
    {
        if (_storesFaster != 0)
        {
            return _storesFaster > 0;
        }

        if (Interlocked.Add(ref _encoded, values) >= TimeAfter && Interlocked.Exchange(ref _storingTimed, 1) == 0)
        {
            _storesFaster = program.IsFasterThan(own) ? 1 : -1;
        }

        return false;
    }

    private long _encoded;
    private int _storingTimed;
    private volatile int _storesFaster;                                    // 1: the encoder, -1: FromFloat32, 0: not known yet

    /// <summary>
    /// <see cref="Encode"/> telling how much each value counts and how hard to search. A method that writes the type
    /// (<see cref="BlockWriters.For"/>) takes both; a type written by its own program or conversion follows its formula, whatever
    /// they are, unless that is its quick form (<see cref="QuickWriting"/>).
    /// </summary>
    /// <param name="source">The values.</param>
    /// <param name="destination">Where the stored bytes go.</param>
    /// <param name="weights">How much each value's error counts (none negative), as many as the values, or empty.</param>
    /// <param name="effort">
    /// 0 for the first guess, 1 for the method's own search, more for a finer one. <see cref="BlockWriters.Effort"/> when null, for
    /// what is stored to stay; what is written at every step gives <see cref="BlockWriters.StepEffort"/>, as a device does.
    /// </param>
    /// <exception cref="NotSupportedException">Nothing writes the type.</exception>
    /// <exception cref="ArgumentException">Another number of weights than values, or too few bytes.</exception>
    public void Write(ReadOnlySpan<float> source, Span<byte> destination, ReadOnlySpan<float> weights, int? effort = null)
    {
        if (!weights.IsEmpty && weights.Length != source.Length)
        {
            throw new ArgumentException($"{weights.Length} weights for {source.Length} values: one each, or none.", nameof(weights));
        }

        ArgumentOutOfRangeException.ThrowIfNegative(effort ?? 0, nameof(effort));
        var now = Now;
        if (now.Encode is null)
        {
            throw new NotSupportedException($"Values cannot be stored in the element type {Name}: {BlockWriters.Refusal(this)}");
        }

        long bytes = ByteCount(source.Length);
        if (destination.Length < bytes)
        {
            throw new ArgumentException($"{source.Length} {Name} values take {bytes} bytes; {destination.Length} given.", nameof(destination));
        }

        int hard = effort ?? BlockWriters.Effort;
        if (now.At(hard, !weights.IsEmpty) is { } method)
        {
            method.Write(this, source, weights, hard, destination[..checked((int)bytes)]);
        }
        else
        {
            var formula = now.Formula!;                                        // it follows no weights and searches nothing
            if (_encoder is { } program && !ReferenceEquals(formula.Target, program) && source.Length % program.BlockValues == 0 && StoresFaster(program, formula, source.Length))
            {
                program.Encode(source, destination);
                return;
            }

            formula(source, destination);
        }
    }

    /// <summary>"int32 (32 bits a value)", "q4_k (4.5 bits a value, blocks of 256)".</summary>
    public string Describe() => BlockSize > 1
        ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{Name} ({BitsPerValue:0.###} bits a value, blocks of {BlockSize})")
        : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{Name} ({BitsPerValue:0.###} bits a value)");

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>Which element type a run computes in on a device and how it was chosen (<see cref="ElementTypes.Choose"/>).</summary>
/// <param name="Type">The type.</param>
/// <param name="Picked">Whether "auto" picked it (else the user selected it).</param>
/// <param name="Source">Where the choice came from when the user made it ("--dtype", "IDRAK_DEFAULT_DTYPE", an option's name), else null.</param>
public sealed record ElementTypeChoice(ElementType Type, bool Picked, string? Source)
{
    /// <summary>The device the run computes on ("cuda:0"), or null when the choice names none.</summary>
    public string? Device { get; init; }

    /// <summary>
    /// What the device reported: the types it computes natively and why, "bfloat16, float8_e4m3, float32
    /// (compute capability 8.9: ...)"; null when the choice names no device.
    /// </summary>
    public string? Native { get; init; }

    /// <summary>Whether the device computes <see cref="Type"/> natively (else its operations compute in float32 over it).</summary>
    public bool IsNative { get; init; } = true;

    /// <summary>
    /// What the type is chosen for, as the report names it: "element type" (the values a run computes in,
    /// <see cref="ElementTypes.Choose"/>), "id type" (ids and indices, <see cref="ElementTypes.ChooseIds"/>) or "sum type
    /// for MatMul" (an operation's sums, <see cref="SumTypes.Choose"/>).
    /// </summary>
    public string Role { get; init; } = "element type";

    /// <summary>
    /// What auto measured or found that the pick follows from ("ids from 0 to 151,935 fit uint32", the sum types' times
    /// and errors), said in place of the device's report; null for a pick from what the device reports.
    /// </summary>
    public string? Measured { get; init; }

    /// <summary>
    /// "picked by auto: cuda:0 computes bfloat16, float32 natively (...)", or "selected by the user (IDRAK_DEFAULT_DTYPE)"
    /// (with "; cpu computes it in float32" where the device has no arithmetic of the type).
    /// </summary>
    public string How => Picked
        ? Measured is not null ? $"picked by auto: {Measured}" : Native is null ? "picked by auto" : $"picked by auto: {Device} computes {Native}"
        : IsNative ? $"selected by the user ({Source})" : $"selected by the user ({Source}); {Device} computes it in float32 (it computes {Native})";

    /// <summary>"element type: bfloat16 on cuda:0 (picked by auto: ...)": the line a load's report shows (its <see cref="Role"/> first).</summary>
    public override string ToString() => Device is null ? $"{Role}: {Type.Name} ({How})" : $"{Role}: {Type.Name} on {Device} ({How})";
}

/// <summary>
/// The element types, by name (ignoring case): the per-element types float32, bfloat16, float16, float8_e4m3,
/// float8_e5m2, int64, int32, int8, uint8, int4, int2, bool, int16, uint16, float64, uint32, uint64 and uint2, which Idrak.Abstraction
/// registers, and the block formats the packages register (Idrak adds ggml's, from its GGUF types). The short names
/// bf16, f16, fp16, half, f32, fp32, f64, fp64, double and fp8 find their types too. A name nobody registered is refused
/// with "not registered". The type a run computes in on a device comes from a run's option (<c>--dtype</c>), else
/// <see cref="EnvironmentVariable"/> (IDRAK_DEFAULT_DTYPE), else <see cref="Auto"/> (the default), which
/// picks what the device computes natively as its backend reports it (<see cref="Devices.BackendCapabilities.NativeTypes"/>,
/// measured at run time): bfloat16 where native, float16 where only it is, float32 otherwise; float32 selected keeps every
/// result in float32. The conversions the dispatcher makes for an operation whose kernel takes another type are counted
/// here (<see cref="Conversions"/>) and published to telemetry (<see cref="Diagnostics.ElementsConverted"/>).
/// </summary>
public static class ElementTypes
{
    /// <summary>The variable naming the default element type: "IDRAK_DEFAULT_DTYPE".</summary>
    public const string EnvironmentVariable = "IDRAK_DEFAULT_DTYPE";

    /// <summary>The choice that picks the type per device (the default): what the device computes natively, best first.</summary>
    public const string Auto = "auto";

    private static readonly KindTable<ElementType> Table = new(nameof(ElementTypes), "Element type", "add it with ElementTypes.Register",
        comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a type decides how stored bytes read: another type cannot stand in for it");

    // The short names people write for the built-ins ("bf16"), resolved before the registry (rule 15: no string made).
    private static readonly Dictionary<string, string> ShortNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["f32"] = "float32", ["fp32"] = "float32", ["bf16"] = "bfloat16", ["f16"] = "float16", ["fp16"] = "float16", ["half"] = "float16",
        ["f64"] = "float64", ["fp64"] = "float64", ["double"] = "float64", ["fp8"] = "float8_e4m3", ["e4m3"] = "float8_e4m3", ["e5m2"] = "float8_e5m2",
    };

    private static readonly Dictionary<string, string>.AlternateLookup<ReadOnlySpan<char>> ShortLookup = ShortNames.GetAlternateLookup<ReadOnlySpan<char>>();

    private static long s_conversions, s_convertedElements;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> s_byOperation = new(StringComparer.Ordinal);

    static ElementTypes()
    {
        foreach (var type in (ReadOnlySpan<ElementType>)[ElementType.Float32, ElementType.BFloat16, ElementType.Float16, ElementType.Float8E4M3, ElementType.Float8E5M2,
                     ElementType.Int64, ElementType.Int32, ElementType.Int8, ElementType.UInt8, ElementType.Int4, ElementType.Int2, ElementType.Bool,
                     ElementType.Int16, ElementType.UInt16, ElementType.Float64, ElementType.UInt32, ElementType.UInt64, ElementType.UInt2])
        {
            Table.RegisterDefault(type);
        }

        LibraryDefaults.Ensure(typeof(ElementTypes));                     // the packages' block formats (Idrak: ggml's)
    }

    /// <summary>Registers <paramref name="type"/> under its name (over the library's of that name, which stays behind it).</summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentException.ThrowIfNullOrWhiteSpace(type.Name);
        Table.Register(type, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's type <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>
    /// The type registered under <paramref name="type"/>'s name: the app's version of a library type where one is registered over
    /// it, else <paramref name="type"/> itself. What code that means "the type of that name" asks, where a built-in such as
    /// <see cref="ElementType.BFloat16"/> is always the library's own.
    /// </summary>
    public static ElementType Registered(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return Table.Find(type.Name) ?? type;
    }

    /// <summary>
    /// Whether <paramref name="type"/> is the library's, with no app's version registered over it and no method chosen by name to
    /// write it (<see cref="BlockWriters.Choice"/>): what code with a faster way of its own for a built-in (a kernel, a file's
    /// bytes read as they are) asks where the type was named, before it takes that way.
    /// </summary>
    public static bool IsUnchanged(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        bool library = Table.Find(type.Name) is { } registered ? ReferenceEquals(registered, type) && ReferenceEquals(Table.Default(type.Name), type)
            : type.Codes is { } codes && ReferenceEquals(ScaledTypes.Of(codes, type.BlockSize), type) && IsUnchanged(codes);   // a scaled form is made, not registered
        return library && !type.WritingChosen;
    }

    // The full name a short one stands for ("bf16"), any other as it is.
    internal static string FullName(string name) => ShortNames.GetValueOrDefault(name, name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyList<string> Names => Table.Names;

    /// <summary>The registered types, in the order of <see cref="Names"/>.</summary>
    public static IReadOnlyList<ElementType> All => Table.Kinds;

    /// <summary>
    /// The type registered as <paramref name="name"/> (or a built-in's short name: bf16, f16, fp32, ...; or an integer type's
    /// scaled form, "int4_x32": <see cref="ScaledTypes"/>), or null.
    /// </summary>
    public static ElementType? Find(ReadOnlySpan<char> name) =>
        Table.Find(name) ?? (ShortLookup.TryGetValue(name.Trim(), out var full) ? Table.Find(full) : ScaledTypes.Find(name));

    /// <summary>The type registered as <paramref name="name"/> (or a built-in's short name: bf16, f16, fp32, ...).</summary>
    /// <exception cref="NotRegisteredException">None is: the message names it and the registered ones.</exception>
    public static ElementType Get(ReadOnlySpan<char> name) => Find(name) ?? Table.Get(name);

    /// <summary>The library's type <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ElementType? Default(string name) => Table.Default(name);

    /// <summary>Who registered the type <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered type as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>The types a run may compute in, best first as <see cref="Auto"/> prefers them: bfloat16, float16, float32.</summary>
    public static IReadOnlyList<ElementType> ComputeTypes { get; } = [ElementType.BFloat16, ElementType.Float16, ElementType.Float32];

    /// <summary>The values <see cref="Choose"/> accepts: auto and the <see cref="ComputeTypes"/> (with their short names, bf16, f16, fp32, ...).</summary>
    public static IReadOnlyList<string> Accepted { get; } = [Auto, .. ComputeTypes.Select(t => t.Name)];

    /// <summary>
    /// The type <see cref="Auto"/> picks on a device whose backend reports <paramref name="capabilities"/>: the first of
    /// <see cref="ComputeTypes"/> it computes natively (<see cref="Devices.BackendCapabilities.NativeTypes"/>), float32 when
    /// it computes none of the others.
    /// </summary>
    public static ElementType Pick(Devices.BackendCapabilities capabilities)
    {
        ArgumentNullException.ThrowIfNull(capabilities);
        foreach (var type in ComputeTypes)
        {
            if (IsNative(capabilities, type))
            {
                return type;
            }
        }

        return ElementType.Float32;
    }

    // Whether the device computes `type` natively (float32 always: every backend's kernels compute it).
    private static bool IsNative(Devices.BackendCapabilities capabilities, ElementType type)
    {
        if (ReferenceEquals(type, ElementType.Float32))
        {
            return true;
        }

        foreach (var native in capabilities.NativeTypes)
        {
            if (ReferenceEquals(native, type))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The type a run computes in on <paramref name="device"/> (the CPU when null): <paramref name="asked"/> (a run's
    /// option, named <paramref name="source"/> in the choice and in a refusal) when given, else
    /// <see cref="EnvironmentVariable"/>, else <see cref="Auto"/>, which picks what the device computes natively
    /// (<see cref="Pick"/>, from what its backend measured at run time). The choice says how it was made and what the
    /// device reported; a type the device has no arithmetic for is stored in it and computed in float32 (said so).
    /// </summary>
    /// <exception cref="ArgumentException">A value other than those <see cref="Accepted"/> lists (the message names them).</exception>
    public static ElementTypeChoice Choose(string? asked = null, string source = "--dtype", Device? device = null)
    {
        device ??= Device.Cpu;
        var capabilities = device.Backend.Capabilities;
        string native = $"{string.Join(", ", capabilities.NativeTypes.Select(t => t.Name))} natively ({capabilities.NativeReport})";
        string? value = asked, from = source;
        if (string.IsNullOrWhiteSpace(value))
        {
            value = Environment.GetEnvironmentVariable(EnvironmentVariable);
            from = EnvironmentVariable;
        }

        if (string.IsNullOrWhiteSpace(value) || value.Trim().Equals(Auto, StringComparison.OrdinalIgnoreCase))
        {
            return new ElementTypeChoice(Pick(capabilities), Picked: true, Source: null) { Device = device.ToString(), Native = native };
        }

        // What a run computes in is the arithmetic of the library's type, whatever an app's version of it stores.
        var type = Find(value.AsSpan().Trim()) is { } named ? ComputeTypes.FirstOrDefault(t => t.Name.Equals(named.Name, StringComparison.OrdinalIgnoreCase)) : null;
        if (type is null)
        {
            throw new ArgumentException($"{from} '{value}': the element type a run computes in is one of {string.Join(", ", Accepted)} (bf16, f16 and fp32 for short; auto picks what the device computes natively).");
        }

        return new ElementTypeChoice(type, Picked: false, Source: from) { Device = device.ToString(), Native = native, IsNative = IsNative(capabilities, type) };
    }

    /// <summary>The variable naming the type ids and indices are stored in: "IDRAK_ID_DTYPE".</summary>
    public const string IdEnvironmentVariable = "IDRAK_ID_DTYPE";

    /// <summary>
    /// The types ids and indices may be stored in, as auto tries them: every registered integer type of whole bytes
    /// (<see cref="ElementType.IsInteger"/>: uint8, int8, uint16, int16, uint32, int32, uint64, int64 and any an app
    /// registers), fewest bits first, unsigned before signed.
    /// </summary>
    public static IReadOnlyList<ElementType> IdTypes =>
        [.. All.Where(t => t.IsInteger && t.BlockSize == 1 && t.BlockBits % 8 == 0).OrderBy(t => t.BlockBits).ThenBy(t => t.IsSigned)];

    /// <summary>
    /// The type ids or indices in [<paramref name="smallest"/>, <paramref name="largest"/>] are stored in on
    /// <paramref name="device"/> (the CPU when null), from the data: <paramref name="asked"/> (a run's option, named
    /// <paramref name="source"/>) when given, else <see cref="IdEnvironmentVariable"/>, else <see cref="Auto"/>, which picks
    /// the smallest of <see cref="IdTypes"/> that holds them (a vocabulary of 50,000 tokens: uint16; an expert index:
    /// uint8). A kernel that reads another index type (<see cref="Devices.BackendCapabilities.IndexType"/>) gets them
    /// through the dispatcher's counted conversion.
    /// </summary>
    /// <exception cref="ArgumentException">A value that is no integer type, or a type that does not hold the data (the message names both).</exception>
    public static ElementTypeChoice ChooseIds(long largest, long smallest = 0, string? asked = null, string source = "--id-dtype", Device? device = null)
    {
        if (smallest > largest)
        {
            throw new ArgumentException($"Ids from {smallest} to {largest}: the smallest is past the largest.", nameof(smallest));
        }

        device ??= Device.Cpu;
        var capabilities = device.Backend.Capabilities;
        string range = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"ids from {smallest:N0} to {largest:N0}");
        string native = $"its index kernels read {capabilities.IndexType.Name}";
        string? value = asked, from = source;
        if (string.IsNullOrWhiteSpace(value))
        {
            value = Environment.GetEnvironmentVariable(IdEnvironmentVariable);
            from = IdEnvironmentVariable;
        }

        if (string.IsNullOrWhiteSpace(value) || value.Trim().Equals(Auto, StringComparison.OrdinalIgnoreCase))
        {
            var fits = IdTypes.FirstOrDefault(t => t.Holds(smallest, largest)) ?? throw new ArgumentException($"No registered integer type holds {range}.");
            return new ElementTypeChoice(fits, Picked: true, Source: null) { Device = device.ToString(), Native = native, Role = "id type", Measured = $"{range} fit {fits.Name}" };
        }

        var type = Find(value.AsSpan().Trim());
        if (type is null || !IdTypes.Contains(type))
        {
            throw new ArgumentException($"{from} '{value}': ids are stored in one of {Auto}, {string.Join(", ", IdTypes.Select(t => t.Name))} (auto picks the smallest that holds them).");
        }

        if (!type.Holds(smallest, largest))
        {
            throw new ArgumentException($"{from} '{value}': {type.Name} holds [{type.MinValue}, {type.MaxValue}], not the data's {range}.");
        }

        return new ElementTypeChoice(type, Picked: false, Source: from) { Device = device.ToString(), Native = native, Role = "id type" };
    }

    /// <summary>
    /// The registered type of the C# type <typeparamref name="T"/>: float32 for <see cref="float"/>, float64 for
    /// <see cref="double"/>, float16 for <see cref="Half"/>, int8 to int64 and uint8 to uint64 for the integers, bool for
    /// <see cref="bool"/>; null for a C# type no built-in stores (bfloat16, fp8, int4 and the block formats have none:
    /// their bytes are read with <c>Tensor.ToBytes</c>). Tested on <c>typeof(T)</c>, which the JIT folds (rule 89: no box).
    /// </summary>
    public static ElementType? Of<T>()
        where T : unmanaged =>
        typeof(T) == typeof(float) ? ElementType.Float32
        : typeof(T) == typeof(double) ? ElementType.Float64
        : typeof(T) == typeof(Half) ? ElementType.Float16
        : typeof(T) == typeof(sbyte) ? ElementType.Int8
        : typeof(T) == typeof(byte) ? ElementType.UInt8
        : typeof(T) == typeof(short) ? ElementType.Int16
        : typeof(T) == typeof(ushort) ? ElementType.UInt16
        : typeof(T) == typeof(int) ? ElementType.Int32
        : typeof(T) == typeof(uint) ? ElementType.UInt32
        : typeof(T) == typeof(long) ? ElementType.Int64
        : typeof(T) == typeof(ulong) ? ElementType.UInt64
        : typeof(T) == typeof(bool) ? ElementType.Bool
        : null;

    /// <summary>
    /// Publishes <paramref name="choice"/> for a run on <paramref name="device"/> to telemetry
    /// (<see cref="Diagnostics.ElementTypeChosen"/>, at <see cref="Diagnostics.TelemetryLevel.Devices"/>): a load says which type
    /// it computes in on each device, how it was chosen and what the device reported.
    /// </summary>
    public static void Report(ElementTypeChoice choice, Device device)
    {
        ArgumentNullException.ThrowIfNull(choice);
        ArgumentNullException.ThrowIfNull(device);
        if (Diagnostics.Telemetry.IsEnabled(Diagnostics.TelemetryLevel.Devices))
        {
            Diagnostics.Telemetry.ElementTypeChosen(new Diagnostics.ElementTypeChosen(device.ToString(), choice.Type.Name, choice.How, choice.Native ?? "", choice.Role));
        }
    }

    /// <summary>Conversions the dispatcher made so far for an operation whose kernel takes another type (<see cref="ConvertedElements"/> elements).</summary>
    public static long Conversions => Interlocked.Read(ref s_conversions);

    /// <summary>The elements those conversions moved.</summary>
    public static long ConvertedElements => Interlocked.Read(ref s_convertedElements);

    /// <summary>The conversions so far by operation ("Gather", "RouteTopK", ...).</summary>
    public static IReadOnlyDictionary<string, long> ConversionsByOperation => new Dictionary<string, long>(s_byOperation, StringComparer.Ordinal);

    /// <summary>
    /// Counts one conversion <paramref name="backend"/> made for <paramref name="operation"/> because its kernel takes
    /// another type than its operand's (the brief: never widened silently): <paramref name="elements"/>
    /// elements of <paramref name="from"/> converted to <paramref name="to"/>, in <see cref="Conversions"/>,
    /// <see cref="ConversionsByOperation"/> and the telemetry (<see cref="Diagnostics.ElementsConverted"/>), as the
    /// dispatcher counts its own. A backend whose kernel for a type is missing and that runs the operation through another
    /// type (bfloat16 values computed as float32) counts each such conversion here.
    /// </summary>
    public static void CountConversion(Devices.Backend backend, Operations.Operation operation, ElementType from, ElementType to, long elements)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentNullException.ThrowIfNull(from);
        ArgumentNullException.ThrowIfNull(to);
        ArgumentOutOfRangeException.ThrowIfNegative(elements);
        Converted(backend.Kind, operation.Name, from, to, elements);
    }

    // Counts one conversion for `operation` and publishes it while someone listens at TelemetryLevel.Devices.
    internal static void Converted(string device, string operation, ElementType from, ElementType to, long elements)
    {
        Interlocked.Increment(ref s_conversions);
        Interlocked.Add(ref s_convertedElements, elements);
        s_byOperation.AddOrUpdate(operation, 1, static (_, n) => n + 1);
        if (Diagnostics.Telemetry.IsEnabled(Diagnostics.TelemetryLevel.Devices))
        {
            Diagnostics.Telemetry.ElementsConverted(new Diagnostics.ElementsConverted(device, operation, from.Name, to.Name, elements));
        }
    }
}

// The built-in types' conversions on the CPU: whole vectors where the type is a plain number (a scalar tail for the rest),
// value by value where it is packed or coded.
internal static class ElementConversions
{
    public static void Float32ToFloat32(ReadOnlySpan<byte> source, Span<float> destination) =>
        MemoryMarshal.Cast<byte, float>(source)[..destination.Length].CopyTo(destination);

    public static void Float32FromFloat32(ReadOnlySpan<float> source, Span<byte> destination) =>
        MemoryMarshal.AsBytes(source).CopyTo(destination);

    public static void BFloat16ToFloat32(ReadOnlySpan<byte> source, Span<float> destination) =>
        HalfFloats.WidenBFloat16(MemoryMarshal.Cast<byte, ushort>(source)[..destination.Length], destination);

    public static void BFloat16FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        Devices.BFloat16Bits.Round(source, MemoryMarshal.Cast<byte, ushort>(destination));
    }

    public static void Float16ToFloat32(ReadOnlySpan<byte> source, Span<float> destination) =>
        HalfFloats.WidenFloat16(MemoryMarshal.Cast<byte, ushort>(source)[..destination.Length], destination);

    public static void Float16FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var halves = MemoryMarshal.Cast<byte, ushort>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            halves[i] = BitConverter.HalfToUInt16Bits((Half)source[i]);   // round to nearest, ties to even
        }
    }

    // Every fp8 code's value (a NaN code as the quiet NaN of its sign), as PyTorch and ml_dtypes widen them.
    private static readonly float[] E4M3 = Float8Table(e4m3: true), E5M2 = Float8Table(e4m3: false);

    private static float[] Float8Table(bool e4m3)
    {
        var table = new float[256];
        for (int code = 0; code < 256; code++)
        {
            uint sign = (uint)(code >> 7) << 31;
            float value;
            if (e4m3)
            {
                int e = (code >> 3) & 15, m = code & 7;
                value = e == 15 && m == 7 ? float.NaN
                    : e == 0 ? m * (1f / 512f)
                    : BitConverter.UInt32BitsToSingle((uint)(e - 7 + 127) << 23 | (uint)m << 20);
            }
            else
            {
                value = (float)BitConverter.UInt16BitsToHalf((ushort)((code & 0x7F) << 8));
            }

            table[code] = float.IsNaN(value) ? BitConverter.UInt32BitsToSingle(sign | 0x7FC00000u)
                : BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(value) | sign);
        }

        return table;
    }

    public static void E4M3ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = E4M3[source[i]];
        }
    }

    public static void E5M2ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = E5M2[source[i]];
        }
    }

    // E4M3fn: codes 0..126 finite (0x7E = 448), 0x7F NaN; past 448 + half a step (464, ties to the even 448) is NaN.
    public static void E4M3FromFloat32(ReadOnlySpan<float> source, Span<byte> destination) => Float8From(source, destination, E4M3, 0x7E, 0x7F);

    // E5M2: codes 0..123 finite (0x7B = 57344), 0x7C infinity; past 57344 + half a step (61440, ties to the even 0x7C) is infinity.
    public static void E5M2FromFloat32(ReadOnlySpan<float> source, Span<byte> destination) => Float8From(source, destination, E5M2, 0x7B, 0x7C);

    // Round to the nearest code (ties to the even code), the codes' values ascending from 0 to `max`; past the largest the
    // code `overflow` (NaN or infinity), NaN to the NaN code (0x7F for both).
    private static void Float8From(ReadOnlySpan<float> source, Span<byte> destination, float[] table, int max, int overflow)
    {
        float top = table[max], next = max == 0x7E ? 480f : 65536f;
        for (int i = 0; i < source.Length; i++)
        {
            float x = source[i];
            byte sign = (byte)(BitConverter.SingleToUInt32Bits(x) >> 24 & 0x80);
            float a = MathF.Abs(x);
            int code;
            if (float.IsNaN(x))
            {
                code = 0x7F;
            }
            else if (a > top)
            {
                float mid = (top + next) / 2f;
                code = a < mid || a == mid && (max & 1) == 0 ? max : overflow;
            }
            else
            {
                int lo = 0, hi = max;                                       // the largest code whose value is at most a
                while (lo < hi)
                {
                    int m = (lo + hi + 1) >> 1;
                    if (table[m] <= a)
                    {
                        lo = m;
                    }
                    else
                    {
                        hi = m - 1;
                    }
                }

                code = lo;
                if (lo < max)
                {
                    float below = a - table[lo], above = table[lo + 1] - a;
                    if (above < below || above == below && (lo & 1) == 1)
                    {
                        code = lo + 1;
                    }
                }
            }

            destination[i] = (byte)(code | sign);
        }
    }

    public static void Int64ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, long>(source);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    public static void Int64FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, long>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            values[i] = float.IsNaN(source[i]) ? 0 : (long)Math.Clamp(MathF.Round(source[i]), long.MinValue, long.MaxValue);
        }
    }

    public static void Int32ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, int>(source)[..destination.Length];
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i <= values.Length - Vector<int>.Count; i += Vector<int>.Count)
            {
                Vector.ConvertToSingle(new Vector<int>(values[i..])).CopyTo(destination[i..]);
            }
        }

        for (; i < values.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    // Rounded to nearest (ties to even) and saturated to the type's range; NaN gives 0.
    public static void Int32FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, int>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            float x = MathF.Round(source[i]);
            values[i] = float.IsNaN(x) ? 0 : x >= 2147483648f ? int.MaxValue : x <= -2147483648f ? int.MinValue : (int)x;
        }
    }

    public static void Int8ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, sbyte>(source);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    public static void Int8FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        for (int i = 0; i < source.Length; i++)
        {
            destination[i] = (byte)(sbyte)Saturate(source[i], -128, 127);
        }
    }

    public static void UInt8ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = source[i];
        }
    }

    public static void UInt8FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        for (int i = 0; i < source.Length; i++)
        {
            destination[i] = (byte)Saturate(source[i], 0, 255);
        }
    }

    public static void Int4ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            int nibble = source[i >> 1] >> ((i & 1) * 4) & 0xF;
            destination[i] = (nibble ^ 8) - 8;                                  // sign-extend 4 bits
        }
    }

    public static void Int4FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        destination[..(int)((source.Length + 1L) / 2)].Clear();
        for (int i = 0; i < source.Length; i++)
        {
            destination[i >> 1] |= (byte)((Saturate(source[i], -8, 7) & 0xF) << ((i & 1) * 4));
        }
    }

    public static void Int2ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            int bits = source[i >> 2] >> ((i & 3) * 2) & 0x3;
            destination[i] = (bits ^ 2) - 2;                                    // sign-extend 2 bits
        }
    }

    public static void Int2FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        destination[..(int)((source.Length + 3L) / 4)].Clear();
        for (int i = 0; i < source.Length; i++)
        {
            destination[i >> 2] |= (byte)((Saturate(source[i], -2, 1) & 0x3) << ((i & 3) * 2));
        }
    }

    public static void BoolToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = source[i] != 0 ? 1f : 0f;
        }
    }

    public static void BoolFromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        for (int i = 0; i < source.Length; i++)
        {
            destination[i] = source[i] != 0f && !float.IsNaN(source[i]) ? (byte)1 : (byte)0;
        }
    }

    // Widened a vector at a time (the halves of each 16-bit vector to int32, then to float32), a scalar tail for the rest.
    public static void Int16ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, short>(source)[..destination.Length];
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i <= values.Length - Vector<short>.Count; i += Vector<short>.Count)
            {
                Vector.Widen(new Vector<short>(values[i..]), out var low, out var high);
                Vector.ConvertToSingle(low).CopyTo(destination[i..]);
                Vector.ConvertToSingle(high).CopyTo(destination[(i + Vector<int>.Count)..]);
            }
        }

        for (; i < values.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    public static void Int16FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, short>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            values[i] = (short)Saturate(source[i], short.MinValue, short.MaxValue);
        }
    }

    public static void UInt16ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, ushort>(source)[..destination.Length];
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i <= values.Length - Vector<ushort>.Count; i += Vector<ushort>.Count)
            {
                Vector.Widen(new Vector<ushort>(values[i..]), out var low, out var high);
                Vector.ConvertToSingle(Vector.AsVectorInt32(low)).CopyTo(destination[i..]);     // at most 65,535: exact as int32
                Vector.ConvertToSingle(Vector.AsVectorInt32(high)).CopyTo(destination[(i + Vector<int>.Count)..]);
            }
        }

        for (; i < values.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    public static void UInt16FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, ushort>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            values[i] = (ushort)Saturate(source[i], ushort.MinValue, ushort.MaxValue);
        }
    }

    // Rounded to the nearest float32 (exact up to 2^24, as int32's).
    public static void UInt32ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, uint>(source);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    // Rounded to nearest (ties to even) and saturated to [0, 2^32 - 1]; NaN gives 0.
    public static void UInt32FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, uint>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            float x = MathF.Round(source[i]);
            values[i] = float.IsNaN(x) || x <= 0f ? 0u : x >= 4294967296f ? uint.MaxValue : (uint)x;
        }
    }

    public static void UInt64ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, ulong>(source);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = values[i];
        }
    }

    // Rounded to nearest (ties to even) and saturated to [0, 2^64 - 1]; NaN gives 0.
    public static void UInt64FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, ulong>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            float x = MathF.Round(source[i]);
            values[i] = float.IsNaN(x) || x <= 0f ? 0ul : x >= 18446744073709551616f ? ulong.MaxValue : (ulong)x;
        }
    }

    public static void UInt2ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = source[i >> 2] >> ((i & 3) * 2) & 0x3;
        }
    }

    public static void UInt2FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        destination[..(int)((source.Length + 3L) / 4)].Clear();
        for (int i = 0; i < source.Length; i++)
        {
            destination[i >> 2] |= (byte)((Saturate(source[i], 0, 3) & 0x3) << ((i & 3) * 2));
        }
    }

    // Narrowed to the nearest float32 (ties to even; past float32's range an infinity, as a cast does).
    public static void Float64ToFloat32(ReadOnlySpan<byte> source, Span<float> destination)
    {
        var values = MemoryMarshal.Cast<byte, double>(source);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = (float)values[i];
        }
    }

    // Exact: every float32 is a float64.
    public static void Float64FromFloat32(ReadOnlySpan<float> source, Span<byte> destination)
    {
        var values = MemoryMarshal.Cast<byte, double>(destination);
        for (int i = 0; i < source.Length; i++)
        {
            values[i] = source[i];
        }
    }

    // Rounded to nearest (ties to even), clamped to [low, high]; NaN gives 0.
    private static int Saturate(float x, int low, int high) => float.IsNaN(x) ? 0 : (int)Math.Clamp(MathF.Round(x), low, high);

    /// <summary>
    /// Converts <paramref name="count"/> elements of <paramref name="from"/> in <paramref name="source"/> to
    /// <paramref name="to"/> in <paramref name="destination"/>. Indices between float32, int32 and int64 are exact or
    /// refused (an index that is not a whole number, or past what the other type holds exactly: float32 holds integers up
    /// to 2²⁴); between any two integer types of whole bytes (uint8, uint16, int16, uint32, ...) exact, or refused for a
    /// value past the destination's range; any other pair goes through float32 with the types' own conversions.
    /// </summary>
    /// <exception cref="ArgumentException">A value the destination type cannot hold exactly (integers), naming it.</exception>
    public static void Convert(ElementType from, ReadOnlySpan<byte> source, ElementType to, Span<byte> destination, int count)
    {
        if (ReferenceEquals(from, to))
        {
            int bytes = (int)from.ByteCount(count);
            source[..bytes].CopyTo(destination);
            return;
        }

        if (ReferenceEquals(to, ElementType.Int32) && ReferenceEquals(from, ElementType.Float32))
        {
            FloatsToInt32(MemoryMarshal.Cast<byte, float>(source)[..count], MemoryMarshal.Cast<byte, int>(destination)[..count]);
            return;
        }

        if (ReferenceEquals(to, ElementType.Float32) && ReferenceEquals(from, ElementType.Int32))
        {
            Int32ToFloats(MemoryMarshal.Cast<byte, int>(source)[..count], MemoryMarshal.Cast<byte, float>(destination)[..count]);
            return;
        }

        if (ReferenceEquals(to, ElementType.Int32) && ReferenceEquals(from, ElementType.Int64))
        {
            var longs = MemoryMarshal.Cast<byte, long>(source);
            var ints = MemoryMarshal.Cast<byte, int>(destination);
            for (int i = 0; i < count; i++)
            {
                long v = longs[i];
                ints[i] = v is >= int.MinValue and <= int.MaxValue ? (int)v : throw new ArgumentException($"Index {v} (element {i}) is past what int32 holds: the index kernels read int32.");
            }

            return;
        }

        if (ReferenceEquals(to, ElementType.Int64) && ReferenceEquals(from, ElementType.Int32))
        {
            var ints = MemoryMarshal.Cast<byte, int>(source);
            var longs = MemoryMarshal.Cast<byte, long>(destination);
            for (int i = 0; i < count; i++)
            {
                longs[i] = ints[i];
            }

            return;
        }

        if (ReferenceEquals(to, ElementType.Float32) && ReferenceEquals(from, ElementType.Int64))
        {
            var longs = MemoryMarshal.Cast<byte, long>(source);
            var floats = MemoryMarshal.Cast<byte, float>(destination);
            for (int i = 0; i < count; i++)
            {
                long v = longs[i];
                floats[i] = Math.Abs(v) <= 1L << 24 ? v : throw PastFloat(v, i);
            }

            return;
        }

        if (ReferenceEquals(to, ElementType.Int64) && ReferenceEquals(from, ElementType.Float32))
        {
            var floats = MemoryMarshal.Cast<byte, float>(source);
            var longs = MemoryMarshal.Cast<byte, long>(destination);
            for (int i = 0; i < count; i++)
            {
                float v = floats[i];
                longs[i] = MathF.Truncate(v) == v && MathF.Abs(v) < 9.2e18f ? (long)v : throw NotWhole(v, i);
            }

            return;
        }

        // Between two integer types of whole bytes (ids and indices: uint8, uint16, int32, ...): exact, or refused for a
        // value the destination does not hold.
        if (from.IsInteger && to.IsInteger && from.BlockBits % 8 == 0 && to.BlockBits % 8 == 0)
        {
            for (int i = 0; i < count; i++)
            {
                var v = ReadInteger(from, source, i);
                if (v < to.MinValue || v > to.MaxValue)
                {
                    throw new ArgumentException($"Index {v} (element {i}) is past what {to.Name} holds ([{to.MinValue}, {to.MaxValue}]).");
                }

                WriteInteger(to, destination, i, v);
            }

            return;
        }

        // Any other pair through float32, a chunk at a time (whole blocks).
        int chunk = Math.Max(from.BlockSize, to.BlockSize) * Math.Max(1, 65536 / Math.Max(from.BlockSize, to.BlockSize));
        float[] values = ArrayPool<float>.Shared.Rent(Math.Min(count, chunk));
        try
        {
            for (int at = 0; at < count; at += chunk)
            {
                int n = Math.Min(chunk, count - at);
                var part = values.AsSpan(0, n);
                from.Decode(source[(int)from.ByteCount(at)..], part);
                to.Write(part, destination[(int)to.ByteCount(at)..], default, BlockWriters.StepEffort);   // as a device's kernels write it
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(values);
        }
    }

    // Element i of an integer type of whole bytes, little-endian.
    private static Int128 ReadInteger(ElementType type, ReadOnlySpan<byte> source, int i) => (type.BlockBits, type.IsSigned) switch
    {
        (8, true) => (sbyte)source[i],
        (8, false) => source[i],
        (16, true) => System.Buffers.Binary.BinaryPrimitives.ReadInt16LittleEndian(source[(2 * i)..]),
        (16, false) => System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(source[(2 * i)..]),
        (32, true) => System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(source[(4 * i)..]),
        (32, false) => System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(source[(4 * i)..]),
        (64, true) => System.Buffers.Binary.BinaryPrimitives.ReadInt64LittleEndian(source[(8 * i)..]),
        (64, false) => System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(source[(8 * i)..]),
        _ => throw new NotSupportedException($"{type.Name}: an integer of {type.BlockBits} bits is not read as whole bytes."),
    };

    // Writes v (held by the type) as element i, little-endian.
    private static void WriteInteger(ElementType type, Span<byte> destination, int i, Int128 v)
    {
        switch (type.BlockBits)
        {
            case 8:
                destination[i] = (byte)v;
                break;
            case 16:
                System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(destination[(2 * i)..], (ushort)v);
                break;
            case 32:
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(destination[(4 * i)..], (uint)v);
                break;
            case 64:
                System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(destination[(8 * i)..], (ulong)v);
                break;
            default:
                throw new NotSupportedException($"{type.Name}: an integer of {type.BlockBits} bits is not written as whole bytes.");
        }
    }

    // float32 indices to int32: whole numbers only (every float32 whole number in int32's range is exact).
    private static void FloatsToInt32(ReadOnlySpan<float> source, Span<int> destination)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i <= source.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                var v = new Vector<float>(source[i..]);
                var whole = Vector.ConvertToSingle(Vector.ConvertToInt32(v));
                if (!Vector.EqualsAll(whole, v))
                {
                    break;                                                  // a fraction, NaN or a value out of range: checked one by one
                }

                Vector.ConvertToInt32(v).CopyTo(destination[i..]);
            }
        }

        for (; i < source.Length; i++)
        {
            float v = source[i];
            destination[i] = MathF.Truncate(v) == v && v >= -2147483648f && v < 2147483648f ? (int)v : throw NotWhole(v, i);
        }
    }

    // int32 indices to float32: exact only up to 2²⁴.
    private static void Int32ToFloats(ReadOnlySpan<int> source, Span<float> destination)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var limit = new Vector<int>(1 << 24);
            for (; i <= source.Length - Vector<int>.Count; i += Vector<int>.Count)
            {
                var v = new Vector<int>(source[i..]);
                if (Vector.GreaterThanAny(Vector.Abs(v), limit) || Vector.LessThanAny(v, -limit))
                {
                    break;                                                  // past 2^24 (or int.MinValue): checked one by one
                }

                Vector.ConvertToSingle(v).CopyTo(destination[i..]);
            }
        }

        for (; i < source.Length; i++)
        {
            int v = source[i];
            destination[i] = v is >= -(1 << 24) and <= 1 << 24 ? v : throw PastFloat(v, i);
        }
    }

    private static ArgumentException NotWhole(float value, int at) =>
        new($"Index {value.ToString(System.Globalization.CultureInfo.InvariantCulture)} (element {at}) is not a whole number an integer index type holds.");

    private static ArgumentException PastFloat(long value, int at) =>
        new($"Index {value} (element {at}) is past 2^24: a kernel that reads indices as float32 cannot read it exactly (that device's integer index kernel is not built yet; run it on a device whose index type is int32, such as the CPU).");
}
